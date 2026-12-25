//! Stockfish `FullThreats`-style threat features (59,808 inputs).
//!
//! A threat relation is `(attacker piece, attacked piece, from, to)` where the
//! attacker attacks the target square with a non-excluded piece-type pair.
//! Feature indices follow Stockfish's `FullThreats` layout:
//! `lut1[attacker][attacked][from < to] + lut2[attacker_type][from][to]`,
//! where `lut2` ranks `to` among the squares attacked from `from` and each
//! `(attacker color/type, attacked color, target category)` has its own block.
//!
//! Differences from Stockfish:
//! - Same-type non-pawn attacks are kept in both directions (Stockfish
//!   semi-excludes one direction by square order). This keeps the active
//!   feature count identical for both perspectives, which bullet's paired
//!   stm/ntm `SparseInputType` API requires.
//! - Orientation depends only on the perspective (rank flip for Black plus
//!   Stockfish's horizontal king mirror `OrientTBL`), so there is no separate
//!   input bucket: each perspective's features are normalized to its own view.
//!
//! Piece codes are perspective-normalized 4-bit values: bits 0..2 are the
//! piece type (`0=P .. 5=K`) and bit 3 is the color (`0` = the perspective's
//! own pieces, `8` = opponent pieces). Squares are 0..63 in perspective
//! orientation (rank-flipped for Black).

use std::sync::OnceLock;

use cozy_chess::{
    get_bishop_moves, get_king_moves, get_knight_moves, get_pawn_attacks, get_rook_moves,
    BitBoard, Board, Color, Piece, Square,
};

/// Piece-square inputs preceding the threat block.
pub const PIECE_INPUTS: usize = 768;
/// Number of threat feature dimensions (matches Stockfish `FullThreats`).
pub const DIMENSIONS: usize = 59_808;
/// Offset of the threat block in the combined input vector.
pub const OFFSET: usize = PIECE_INPUTS;
/// Total inputs of a threat-augmented network.
pub const TOTAL_INPUTS: usize = PIECE_INPUTS + DIMENSIONS;
/// Compact threat block: attacked piece type (6) x square (64) x color (2)
/// x attacker type (P,N,B,R,Q = 5).
pub const COMPACT_DIMENSIONS: usize = 3_840;
/// Total inputs of a compact-threat network.
pub const COMPACT_TOTAL_INPUTS: usize = PIECE_INPUTS + COMPACT_DIMENSIONS;
/// Upper bound on simultaneously active threat features per perspective.
pub const MAX_ACTIVE: usize = 384;

/// Stockfish's `numValidTargets` per piece type (P, N, B, R, Q, K).
const VALID_TARGETS: [usize; 6] = [4, 10, 8, 8, 10, 0];

/// Stockfish's target-category map: `MAP[attacker_type][attacked_type]`,
/// `-1` means the pair is excluded.
const MAP: [[i8; 6]; 6] = [
    [-1, 0, -1, 1, -1, -1],
    [0, 1, 2, 3, 4, -1],
    [0, 1, 2, 3, -1, -1],
    [0, 1, 2, 3, -1, -1],
    [0, 1, 2, 3, 4, -1],
    [-1, -1, -1, -1, -1, -1],
];

struct Luts {
    lut1: [[[u32; 2]; 16]; 16],
    lut2: [[[u16; 64]; 64]; 6],
}

static LUTS: OnceLock<Luts> = OnceLock::new();

#[inline]
fn attacks(pt: usize, from: usize, occ: u64, color: Color) -> u64 {
    let sq = Square::index(from);
    let bb = match pt {
        0 => get_pawn_attacks(sq, color),
        1 => get_knight_moves(sq),
        2 => get_bishop_moves(sq, BitBoard(occ)),
        3 => get_rook_moves(sq, BitBoard(occ)),
        4 => get_bishop_moves(sq, BitBoard(occ)) | get_rook_moves(sq, BitBoard(occ)),
        5 => get_king_moves(sq),
        _ => BitBoard::EMPTY,
    };
    bb.0
}

fn build_luts() -> Luts {
    let mut luts = Luts {
        lut1: [[[DIMENSIONS as u32; 2]; 16]; 16],
        lut2: [[[0u16; 64]; 64]; 6],
    };
    let mut offsets = [0usize; 6];
    for pt in 0..6 {
        let mut offset = 0usize;
        for from in 0..64 {
            let below = attacks(pt, from, 0, Color::Black);
            let above = attacks(pt, from, 0, Color::White);
            for to in 0..64 {
                let att = if to < from { below } else { above };
                let lower = (1u64 << to) - 1;
                luts.lut2[pt][from][to] = (offset + (att & lower).count_ones() as usize) as u16;
            }
            if pt != 0 || (8..=55).contains(&from) {
                offset += above.count_ones() as usize;
            }
        }
        offsets[pt] = offset;
    }

    let dim = DIMENSIONS as u32;
    let mut cumulative = 0usize;
    for theirs in [false, true] {
        for at in 0..6 {
            let base = cumulative;
            for attacked_theirs in [false, true] {
                for dt in 0..6 {
                    let map = MAP[at][dt];
                    let attacker = (usize::from(theirs) << 3) | at;
                    let attacked = (usize::from(attacked_theirs) << 3) | dt;
                    let feature = if map < 0 {
                        dim
                    } else {
                        let color_idx = usize::from(attacked_theirs);
                        let category = color_idx * (VALID_TARGETS[at] / 2) + map as usize;
                        (base + category * offsets[at]) as u32
                    };
                    luts.lut1[attacker][attacked][0] = feature;
                    luts.lut1[attacker][attacked][1] = feature;
                }
            }
            cumulative += VALID_TARGETS[at] * offsets[at];
        }
    }
    debug_assert_eq!(cumulative, DIMENSIONS);
    luts
}

#[inline]
fn luts() -> &'static Luts {
    LUTS.get_or_init(build_luts)
}

/// Feature index for a threat relation in perspective-normalized coordinates.
/// Returns `DIMENSIONS` when the attacker/attacked piece-type pair is excluded.
#[inline]
pub fn index_normalized(attacker: u8, attacked: u8, from: u8, to: u8, king: u8) -> usize {
    let luts = luts();
    let orient = if (king & 7) < 4 { 7u8 } else { 0 };
    let f = from ^ orient;
    let t = to ^ orient;
    let base = luts.lut1[(attacker as usize) & 15][(attacked as usize) & 15][usize::from(f < t)];
    if base as usize >= DIMENSIONS {
        return DIMENSIONS;
    }
    base as usize + luts.lut2[(attacker & 7) as usize][f as usize][t as usize] as usize
}

/// Feature index of a physical threat relation for `perspective`, using the
/// perspective's absolute king square. Relations encode absolute piece codes
/// (bit 3 = Black) and absolute squares.
#[inline]
pub fn index_for_perspective(rel: u32, perspective: Color, king_sq: Square) -> usize {
    let flip: u8 = if perspective == Color::Black { 56 } else { 0 };
    let swap: u8 = if perspective == Color::Black { 8 } else { 0 };
    let from = ((rel & 63) as u8) ^ flip;
    let to = (((rel >> 6) & 63) as u8) ^ flip;
    let attacker = (((rel >> 12) & 15) as u8) ^ swap;
    let attacked = (((rel >> 16) & 15) as u8) ^ swap;
    let king = (king_sq as u8) ^ flip;
    index_normalized(attacker, attacked, from, to, king)
}

/// Compact threat feature index: `((attacked_type * 64 + oriented_to) * 2 +
/// attacked_color) * 5 + attacker_type`, where `attacker_type` is 0..4 for
/// pawn/knight/bishop/rook/queen (king attackers are never generated) and
/// `attacked_color` is 0 for the perspective's own pieces and 1 for opponents.
/// Returns `COMPACT_DIMENSIONS` for an invalid (king) attacker.
#[inline]
pub fn index_compact_normalized(attacker: u8, attacked: u8, _from: u8, to: u8, king: u8) -> usize {
    let orient = if (king & 7) < 4 { 7u8 } else { 0 };
    let to_o = (to ^ orient) as usize;
    let at = (attacker & 7) as usize;
    if at >= 5 {
        return COMPACT_DIMENSIONS;
    }
    let dt = (attacked & 7) as usize;
    let color = ((attacked >> 3) & 1) as usize;
    ((dt * 64 + to_o) * 2 + color) * 5 + at
}

/// Compact threat index of a physical relation for `perspective`.
#[inline]
pub fn index_compact_for_perspective(rel: u32, perspective: Color, king_sq: Square) -> usize {
    let flip: u8 = if perspective == Color::Black { 56 } else { 0 };
    let swap: u8 = if perspective == Color::Black { 8 } else { 0 };
    let from = ((rel & 63) as u8) ^ flip;
    let to = (((rel >> 6) & 63) as u8) ^ flip;
    let attacker = (((rel >> 12) & 15) as u8) ^ swap;
    let attacked = (((rel >> 16) & 15) as u8) ^ swap;
    let king = (king_sq as u8) ^ flip;
    index_compact_normalized(attacker, attacked, from, to, king)
}

/// Piece occupancy of a position as raw bitboards: `pieces[color][type]`,
/// where color 0 is White (or the side to move in stm-normalized boards) and
/// color 1 is Black (or the opponent).
#[derive(Clone, Copy, Default)]
pub struct BoardView {
    pub occ: u64,
    pub pieces: [[u64; 6]; 2],
}

impl BoardView {
    pub fn from_board(board: &Board) -> Self {
        let mut view = BoardView { occ: board.occupied().0, pieces: [[0; 6]; 2] };
        for color in [Color::White, Color::Black] {
            let ci = color as usize;
            for piece in [
                Piece::Pawn,
                Piece::Knight,
                Piece::Bishop,
                Piece::Rook,
                Piece::Queen,
                Piece::King,
            ] {
                view.pieces[ci][piece as usize] = board.colored_pieces(color, piece).0;
            }
        }
        view
    }
}

/// Packs a relation: `from | to << 6 | attacker << 12 | attacked << 16`.
#[inline]
fn pack(attacker: u32, attacked: u32, from: usize, to: usize) -> u32 {
    (from as u32) | ((to as u32) << 6) | (attacker << 12) | (attacked << 16)
}

/// Enumerates all included threat relations of `view` (in `view`'s own
/// coordinates), sorted ascending. Panics if more than `MAX_ACTIVE` relations
/// are active (never observed in legal positions).
pub fn relations_into(view: &BoardView, out: &mut [u32]) -> usize {
    // Piece code at each square (0 = empty).
    let mut at = [0u8; 64];
    for c in 0..2 {
        for pt in 0..6 {
            let mut bb = view.pieces[c][pt];
            while bb != 0 {
                let sq = bb.trailing_zeros() as usize;
                bb &= bb - 1;
                at[sq] = ((c as u8) << 3) | pt as u8;
            }
        }
    }

    let pawn_targets = (view.pieces[0][1] | view.pieces[1][1])
        | (view.pieces[0][3] | view.pieces[1][3]);
    let minor_slider_targets = (view.pieces[0][0] | view.pieces[1][0])
        | (view.pieces[0][1] | view.pieces[1][1])
        | (view.pieces[0][2] | view.pieces[1][2])
        | (view.pieces[0][3] | view.pieces[1][3]);
    let queen_targets = minor_slider_targets | view.pieces[0][4] | view.pieces[1][4];

    let mut n = 0usize;
    let mut push = |out: &mut [u32], rel: u32| {
        assert!(n < out.len(), "threat relation count exceeded MAX_ACTIVE");
        out[n] = rel;
        n += 1;
    };

    // Pawn attacks: only knights and rooks are valid targets.
    for c in 0..2 {
        let color = if c == 0 { Color::White } else { Color::Black };
        let mut pawns = view.pieces[c][0];
        while pawns != 0 {
            let from = pawns.trailing_zeros() as usize;
            pawns &= pawns - 1;
            let mut att = attacks(0, from, view.occ, color) & pawn_targets;
            while att != 0 {
                let to = att.trailing_zeros() as usize;
                att &= att - 1;
                let attacked = at[to] as u32;
                push(out, pack((c as u32) << 3, attacked, from, to));
            }
        }
    }

    // Non-pawn, non-king attacks.
    for c in 0..2 {
        let color = if c == 0 { Color::White } else { Color::Black };
        for pt in 1..5usize {
            let targets = if pt == 1 || pt == 4 { queen_targets } else { minor_slider_targets };
            let mut pieces = view.pieces[c][pt];
            while pieces != 0 {
                let from = pieces.trailing_zeros() as usize;
                pieces &= pieces - 1;
                let mut att = attacks(pt, from, view.occ, color) & targets;
                while att != 0 {
                    let to = att.trailing_zeros() as usize;
                    att &= att - 1;
                    let attacked = at[to] as u32;
                    if MAP[pt][(attacked & 7) as usize] < 0 {
                        continue;
                    }
                    push(out, pack(((c as u32) << 3) | pt as u32, attacked, from, to));
                }
            }
        }
    }

    out[..n].sort_unstable();
    n
}

/// Convenience wrapper returning a sorted `Vec` of relations.
pub fn relations(board: &Board) -> Vec<u32> {
    let view = BoardView::from_board(board);
    let mut buf = [0u32; MAX_ACTIVE];
    let n = relations_into(&view, &mut buf);
    buf[..n].to_vec()
}

/// Appends the active compact threat feature indices (without the 768 offset)
/// for `perspective` to `out`.
pub fn perspective_indices_compact(board: &Board, perspective: Color, out: &mut Vec<usize>) {
    let view = BoardView::from_board(board);
    let mut rels = [0u32; MAX_ACTIVE];
    let n = relations_into(&view, &mut rels);
    let king = board.king(perspective);
    for &rel in &rels[..n] {
        let idx = index_compact_for_perspective(rel, perspective, king);
        if idx < COMPACT_DIMENSIONS {
            out.push(idx);
        }
    }
}

/// Appends the active threat feature indices (without the 768 offset) for
/// `perspective` to `out`.
pub fn perspective_indices(board: &Board, perspective: Color, out: &mut Vec<usize>) {
    let view = BoardView::from_board(board);
    let mut rels = [0u32; MAX_ACTIVE];
    let n = relations_into(&view, &mut rels);
    let king = board.king(perspective);
    for &rel in &rels[..n] {
        let idx = index_for_perspective(rel, perspective, king);
        if idx < DIMENSIONS {
            out.push(idx);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dimensions_match_stockfish() {
        let luts = luts();
        // Every non-excluded lut1 base leaves room for a full valid (from,to)
        // block of its piece type.
        for attacker in 0..16u8 {
            for attacked in 0..16u8 {
                if (attacker & 7) > 5 || (attacked & 7) > 5 {
                    continue;
                }
                let base = luts.lut1[attacker as usize][attacked as usize][0];
                if base >= DIMENSIONS as u32 {
                    continue;
                }
                let pt = (attacker & 7) as usize;
                let mut max_lut2 = 0usize;
                for f in 0..64usize {
                    for color in [Color::White, Color::Black] {
                        let mut att = attacks(pt, f, 0, color);
                        while att != 0 {
                            let t = att.trailing_zeros() as usize;
                            att &= att - 1;
                            max_lut2 = max_lut2.max(luts.lut2[pt][f][t] as usize);
                        }
                    }
                }
                assert!(
                    base as usize + max_lut2 < DIMENSIONS,
                    "base {base} + lut2 {max_lut2} >= {DIMENSIONS}"
                );
            }
        }
        assert_eq!(TOTAL_INPUTS, 768 + 59_808);
    }

    #[test]
    fn excluded_pairs() {
        // Pawn attacking a queen is excluded; knight attacking a queen is included.
        let luts = luts();
        assert_eq!(luts.lut1[0][4][0] as usize, DIMENSIONS); // our pawn -> their queen
        assert!((luts.lut1[0][3][0] as usize) < DIMENSIONS); // our pawn -> their rook
        assert!((luts.lut1[1][4][0] as usize) < DIMENSIONS); // our knight -> their queen
        assert_eq!(luts.lut1[4][5][0] as usize, DIMENSIONS); // queen -> king excluded
        assert!((luts.lut1[1][1][0] as usize) < DIMENSIONS); // same-type kept both ways
    }

    #[test]
    fn compact_indices_are_in_range_and_paired() {
        let fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        ];
        for fen in fens {
            let board: Board = fen.parse().unwrap();
            let mut w = Vec::new();
            let mut b = Vec::new();
            perspective_indices_compact(&board, Color::White, &mut w);
            perspective_indices_compact(&board, Color::Black, &mut b);
            assert_eq!(w.len(), b.len(), "compact counts differ for {fen}");
            assert!(w.iter().all(|&i| i < COMPACT_DIMENSIONS));
            assert!(b.iter().all(|&i| i < COMPACT_DIMENSIONS));
        }
        assert_eq!(COMPACT_TOTAL_INPUTS, 768 + 3840);
    }

    #[test]
    fn relations_and_indices_are_symmetric() {
        // White knight on c3 attacks black knight on d5 and black pawn on b5?
        // c3 knight attacks: a2,a4,b1,b5,d1,d5,e2,e4.
        let board: Board = "4k3/8/8/1p1n4/8/2N5/8/4K3 w - - 0 1".parse().unwrap();
        let rels = relations(&board);
        // c3N -> b5p, c3N -> d5n; d5N -> c3n; b5p -> c4? no (c4 empty).
        assert_eq!(rels.len(), 3, "rels: {rels:?}");
        let ksq = board.king(Color::White);
        let mut w: Vec<usize> = rels
            .iter()
            .map(|&r| index_for_perspective(r, Color::White, ksq))
            .collect();
        w.sort_unstable();
        assert!(w.iter().all(|&i| i < DIMENSIONS));
        // Same count for Black's perspective (pairing requirement).
        let bsq = board.king(Color::Black);
        let b: Vec<usize> = rels
            .iter()
            .map(|&r| index_for_perspective(r, Color::Black, bsq))
            .collect();
        assert!(b.iter().all(|&i| i < DIMENSIONS));
        assert_eq!(w.len(), b.len());
        // Every active index is distinct.
        let mut wu = w.clone();
        wu.dedup();
        assert_eq!(wu.len(), w.len());
    }

    #[test]
    fn perspective_indices_match_board_view() {
        let fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        ];
        for fen in fens {
            let board: Board = fen.parse().unwrap();
            let mut white = Vec::new();
            perspective_indices(&board, Color::White, &mut white);
            let mut black = Vec::new();
            perspective_indices(&board, Color::Black, &mut black);
            assert_eq!(white.len(), black.len(), "counts differ for {fen}");
            assert!(white.len() <= MAX_ACTIVE);
        }
    }
}
