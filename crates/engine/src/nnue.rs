//! Quantized `(768 -> 128) x 2 -> 1` dual-perspective SCReLU NNUE inference.
//!
//! Weight layout matches bullet's `SavedFormat` exactly:
//!   - `l0w`: column-major `768 x 128`, quantized with `QA = 255` (i16)
//!   - `l0b`: `128`, quantized with `QA = 255` (i16)
//!   - `l1w`: `256`, quantized with `QB = 64` (i16)
//!   - `l1b`: `1`, quantized with `QA * QB` (i16)
//!
//! The struct is `#[repr(C)]` with 64-byte aligned accumulators so it can be
//! loaded directly from bullet's padded `quantised.bin`.

use std::alloc::{alloc, Layout};
use std::ptr;
use std::sync::Arc;

use cozy_chess::{Board, Color, Piece, Square};

pub const HIDDEN_SIZE: usize = 128;
pub const SCALE: i32 = 400;
pub const QA: i16 = 255;
pub const QB: i16 = 64;
pub const INPUTS: usize = 768;

/// Column of the feature-weight matrix (`768` columns of `HIDDEN_SIZE` i16s).
#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub struct Accumulator {
    pub vals: [i16; HIDDEN_SIZE],
}

impl Accumulator {
    #[inline(always)]
    pub fn new(net: &Network) -> Self {
        net.feature_bias
    }

    #[inline(always)]
    pub fn add_feature(&mut self, feature_idx: usize, net: &Network) {
        let w = &net.feature_weights[feature_idx].vals;
        for (dst, src) in self.vals.iter_mut().zip(w.iter()) {
            *dst = dst.wrapping_add(*src);
        }
    }

    #[inline(always)]
    pub fn remove_feature(&mut self, feature_idx: usize, net: &Network) {
        let w = &net.feature_weights[feature_idx].vals;
        for (dst, src) in self.vals.iter_mut().zip(w.iter()) {
            *dst = dst.wrapping_sub(*src);
        }
    }
}

impl Default for Accumulator {
    fn default() -> Self {
        Self { vals: [0; HIDDEN_SIZE] }
    }
}

#[repr(C)]
pub struct Network {
    /// Column-major `HIDDEN_SIZE x 768`, quantized with QA.
    pub feature_weights: [Accumulator; INPUTS],
    /// Feature bias, quantized with QA.
    pub feature_bias: Accumulator,
    /// Output weights (own half then opponent half), quantized with QB.
    pub output_weights: [i16; 2 * HIDDEN_SIZE],
    /// Output bias, quantized with QA * QB.
    pub output_bias: i16,
}

/// Exactly matches the size of bullet's 64-byte padded `quantised.bin`.
pub const NETWORK_SIZE: usize = std::mem::size_of::<Network>();

const _: () = assert!(NETWORK_SIZE == 197_440);

impl Network {
    /// Loads a quantized network written by bullet (`quantised.bin`).
    pub fn from_file(path: &str) -> Result<Arc<Self>, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("failed to read EvalFile '{path}': {e}"))?;
        Self::from_bytes(&bytes).map(Arc::new)
    }

    /// Copies a quantized buffer into a 64-byte aligned `Network`.
    /// Accepts buffers at least `NETWORK_SIZE` bytes long (bullet pads to 64).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < NETWORK_SIZE {
            return Err(format!(
                "EvalFile too small: got {} bytes, expected at least {NETWORK_SIZE}",
                bytes.len()
            ));
        }
        let layout = Layout::new::<Network>();
        // SAFETY: layout is non-zero sized; we check for null and fully
        // initialize the allocation via copy_nonoverlapping below.
        let raw = unsafe { alloc(layout) as *mut u8 };
        if raw.is_null() {
            return Err("failed to allocate network".to_string());
        }
        let net = unsafe {
            ptr::copy_nonoverlapping(bytes.as_ptr(), raw, NETWORK_SIZE);
            let net = ptr::read(raw as *const Network);
            std::alloc::dealloc(raw, layout);
            net
        };
        Ok(net)
    }

    /// Feature index for one piece, from the given perspective.
    ///
    /// Equivalent to bullet's `Chess768` mapping: per perspective the board is
    /// rank-mirrored for Black; own pieces occupy `0..384`, opponent pieces
    /// `384..768`; within a half the order is piece type (P,N,B,R,Q,K) * 64 + square.
    #[inline(always)]
    pub fn feature_index(perspective: Color, own: bool, piece: Piece, sq: Square) -> usize {
        let sq = sq as usize;
        let mirrored = if perspective == Color::Black { sq ^ 56 } else { sq };
        let half = if own { 0 } else { 384 };
        half + (piece as usize) * 64 + mirrored
    }

    /// Builds both perspective accumulators from scratch for `board`.
    #[inline]
    pub fn init_accumulators(&self, board: &Board, out: &mut [Accumulator; 2]) {
        for perspective in [Color::White, Color::Black] {
            let mut acc = self.feature_bias;
            for color in [Color::White, Color::Black] {
                let own = color == perspective;
                for piece in [
                    Piece::Pawn,
                    Piece::Knight,
                    Piece::Bishop,
                    Piece::Rook,
                    Piece::Queen,
                    Piece::King,
                ] {
                    for sq in board.colored_pieces(color, piece) {
                        let idx = Self::feature_index(perspective, own, piece, sq);
                        acc.add_feature(idx, self);
                    }
                }
            }
            out[perspective as usize] = acc;
        }
    }

    /// Quantized forward pass matching bullet's reference inference.
    #[inline]
    pub fn evaluate(&self, us: &Accumulator, them: &Accumulator) -> i32 {
        let mut output: i32 = 0;

        for (&input, &weight) in us.vals.iter().zip(&self.output_weights[..HIDDEN_SIZE]) {
            output += screlu(input) * i32::from(weight);
        }
        for (&input, &weight) in them.vals.iter().zip(&self.output_weights[HIDDEN_SIZE..]) {
            output += screlu(input) * i32::from(weight);
        }

        output /= i32::from(QA);
        output += i32::from(self.output_bias);
        output *= SCALE;
        output /= i32::from(QA) * i32::from(QB);
        output
    }
}

#[inline(always)]
fn screlu(x: i16) -> i32 {
    let y = i32::from(x).clamp(0, i32::from(QA));
    y * y
}

/// Reference evaluation computed from scratch from `board` rather than from
/// incremental accumulators. Used in parity/consistency tests.
pub fn reference_eval(net: &Network, board: &Board) -> i32 {
    let mut acc = [Accumulator::default(); 2];
    net.init_accumulators(board, &mut acc);
    let stm = board.side_to_move() as usize;
    net.evaluate(&acc[stm], &acc[1 - stm])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic synthetic network used for consistency tests.
    pub fn synthetic_network(seed: i64) -> Network {
        let mut buf = vec![0u8; NETWORK_SIZE];
        let mut state = seed as u64 ^ 0x9E37_79B9_7F4A_7C15;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 32) as i32
        };
        // Small i16 weights so accumulation cannot overflow.
        let mut write_i16 = |offset: usize, val: i16| {
            let le = val.to_le_bytes();
            buf[offset] = le[0];
            buf[offset + 1] = le[1];
        };
        let l0w_end = INPUTS * HIDDEN_SIZE * 2;
        let l0b_end = l0w_end + HIDDEN_SIZE * 2;
        let l1w_end = l0b_end + 2 * HIDDEN_SIZE * 2;
        for off in (0..l0w_end).step_by(2) {
            let v = (next() % 401 - 200) as i16;
            write_i16(off, v);
        }
        for off in (l0w_end..l0b_end).step_by(2) {
            let v = (next() % 401 - 200) as i16;
            write_i16(off, v);
        }
        for off in (l0b_end..l1w_end).step_by(2) {
            let v = (next() % 121 - 60) as i16;
            write_i16(off, v);
        }
        write_i16(l1w_end, (next() % 2001 - 1000) as i16);
        Network::from_bytes(&buf).unwrap()
    }

    #[test]
    fn network_layout_matches_export_size() {
        assert_eq!(NETWORK_SIZE, 768 * 128 * 2 + 128 * 2 + 256 * 2 + 2 + 62);
        assert_eq!(std::mem::align_of::<Network>(), 64);
        assert_eq!(std::mem::align_of::<Accumulator>(), 64);
    }

    #[test]
    fn incremental_matches_reference() {
        let net = synthetic_network(42);
        let mut board: Board =
            "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 4 4".parse().unwrap();
        let mut acc = [Accumulator::default(); 2];
        net.init_accumulators(&board, &mut acc);

        // Play a short sequence and verify from-scratch parity after each move.
        let line = ["g1f3", "g8f6", "f3g5", "d7d5", "e4d5", "c6d4", "g5f7", "e8f7"];
        for uci in line {
            let mv = cozy_chess::util::parse_uci_move(&board, uci).unwrap();
            let parent = board.clone();
            // Incremental update of both accumulators, mirroring search.rs.
            board.play_unchecked(mv);
            // Recompute by updating features manually for the two changed sides.
            let us = parent.side_to_move();
            let them = !us;
            let moved = parent.piece_on(mv.from).unwrap();
            let is_castle = parent.color_on(mv.to) == Some(us);
            let change = |acc: &mut [Accumulator; 2], color: Color, piece: Piece, sq: Square, add: bool| {
                for p in [Color::White, Color::Black] {
                    let idx = Network::feature_index(p, color == p, piece, sq);
                    if add {
                        acc[p as usize].add_feature(idx, &net);
                    } else {
                        acc[p as usize].remove_feature(idx, &net);
                    }
                }
            };
            if is_castle {
                let (kf, rf) = if mv.from.file() < mv.to.file() {
                    (cozy_chess::File::G, cozy_chess::File::F)
                } else {
                    (cozy_chess::File::C, cozy_chess::File::D)
                };
                let rank = mv.from.rank();
                change(&mut acc, us, Piece::King, mv.from, false);
                change(&mut acc, us, Piece::King, Square::new(kf, rank), true);
                change(&mut acc, us, Piece::Rook, mv.to, false);
                change(&mut acc, us, Piece::Rook, Square::new(rf, rank), true);
            } else {
                if let Some(victim) = parent.piece_on(mv.to) {
                    change(&mut acc, them, victim, mv.to, false);
                } else if moved == Piece::Pawn && mv.from.file() != mv.to.file() {
                    let cap = Square::new(mv.to.file(), mv.from.rank());
                    change(&mut acc, them, Piece::Pawn, cap, false);
                }
                let placed = mv.promotion.unwrap_or(moved);
                change(&mut acc, us, moved, mv.from, false);
                change(&mut acc, us, placed, mv.to, true);
            }
            let stm = board.side_to_move() as usize;
            assert_eq!(net.evaluate(&acc[stm], &acc[1 - stm]), reference_eval(&net, &board), "after {uci}");
        }
    }

    /// Regression check for a capture line from a sharp middlegame position.
    #[test]
    fn incremental_matches_reference_sharp_capture() {
        let net = synthetic_network(11);
        let mut board: Board =
            "r3kb1r/2p1qppp/p1npbn2/1p2p1B1/4P3/1B1P1N1P/PPP2PP1/RN1QK2R w KQkq - 3 9"
                .parse()
                .unwrap();
        let mut acc = [Accumulator::default(); 2];
        net.init_accumulators(&board, &mut acc);
        for uci in ["b3d5", "e6d5", "g5f6", "e7f6"] {
            let mv = cozy_chess::util::parse_uci_move(&board, uci).unwrap();
            let parent = board.clone();
            board.play_unchecked(mv);
            let us = parent.side_to_move();
            let them = !us;
            let moved = parent.piece_on(mv.from).unwrap();
            let change = |acc: &mut [Accumulator; 2], color: Color, piece: Piece, sq: Square, add: bool| {
                for p in [Color::White, Color::Black] {
                    let idx = Network::feature_index(p, color == p, piece, sq);
                    if add {
                        acc[p as usize].add_feature(idx, &net);
                    } else {
                        acc[p as usize].remove_feature(idx, &net);
                    }
                }
            };
            if let Some(victim) = parent.piece_on(mv.to) {
                change(&mut acc, them, victim, mv.to, false);
            }
            let placed = mv.promotion.unwrap_or(moved);
            change(&mut acc, us, moved, mv.from, false);
            change(&mut acc, us, placed, mv.to, true);
            let stm = board.side_to_move() as usize;
            assert_eq!(
                net.evaluate(&acc[stm], &acc[1 - stm]),
                reference_eval(&net, &board),
                "after {uci}"
            );
        }
    }

    /// Same incremental check, but exercising castling, en passant and promotion.
    #[test]
    fn incremental_matches_reference_special_moves() {
        let net = synthetic_network(7);
        let lines: [(&str, &[&str]); 4] = [
            // White and Black both castle.
            (
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                &["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5", "e1g1", "d7d6", "d2d3", "c8g4", "e8g8"],
            ),
            // En passant capture.
            (
                "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
                &["e5f6"],
            ),
            // Promotion (queen) and promotion with capture.
            (
                "8/P6k/8/8/8/8/8/K7 w - - 0 1",
                &["a7a8q"],
            ),
            (
                "1r5k/P7/8/8/8/8/8/K7 w - - 0 1",
                &["a7b8n"],
            ),
        ];
        for (fen, line) in lines {
            let mut board: Board = fen.parse().unwrap();
            let mut acc = [Accumulator::default(); 2];
            net.init_accumulators(&board, &mut acc);
            for uci in line {
                let mv = cozy_chess::util::parse_uci_move(&board, uci).unwrap();
                let parent = board.clone();
                board.play_unchecked(mv);
                let us = parent.side_to_move();
                let them = !us;
                let moved = parent.piece_on(mv.from).unwrap();
                let is_castle = parent.color_on(mv.to) == Some(us);
                let change = |acc: &mut [Accumulator; 2], color: Color, piece: Piece, sq: Square, add: bool| {
                    for p in [Color::White, Color::Black] {
                        let idx = Network::feature_index(p, color == p, piece, sq);
                        if add {
                            acc[p as usize].add_feature(idx, &net);
                        } else {
                            acc[p as usize].remove_feature(idx, &net);
                        }
                    }
                };
                if is_castle {
                    let (kf, rf) = if mv.from.file() < mv.to.file() {
                        (cozy_chess::File::G, cozy_chess::File::F)
                    } else {
                        (cozy_chess::File::C, cozy_chess::File::D)
                    };
                    let rank = mv.from.rank();
                    change(&mut acc, us, Piece::King, mv.from, false);
                    change(&mut acc, us, Piece::King, Square::new(kf, rank), true);
                    change(&mut acc, us, Piece::Rook, mv.to, false);
                    change(&mut acc, us, Piece::Rook, Square::new(rf, rank), true);
                } else {
                    if let Some(victim) = parent.piece_on(mv.to) {
                        change(&mut acc, them, victim, mv.to, false);
                    } else if moved == Piece::Pawn && mv.from.file() != mv.to.file() {
                        let cap = Square::new(mv.to.file(), mv.from.rank());
                        change(&mut acc, them, Piece::Pawn, cap, false);
                    }
                    let placed = mv.promotion.unwrap_or(moved);
                    change(&mut acc, us, moved, mv.from, false);
                    change(&mut acc, us, placed, mv.to, true);
                }
                let stm = board.side_to_move() as usize;
                assert_eq!(
                    net.evaluate(&acc[stm], &acc[1 - stm]),
                    reference_eval(&net, &board),
                    "after {uci} in {fen}"
                );
            }
        }
    }
}
