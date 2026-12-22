//! Baseline handcrafted evaluation: material + piece-square tables.
//!
//! Used for Generation 0 bootstrapping and as a fallback whenever no NNUE
//! `EvalFile` is loaded. Scores are in centipawns from the side-to-move's
//! perspective, matching the NNUE evaluation convention.

use cozy_chess::{Board, Color, Piece};

pub const PAWN_VALUE: i32 = 100;
pub const KNIGHT_VALUE: i32 = 320;
pub const BISHOP_VALUE: i32 = 330;
pub const ROOK_VALUE: i32 = 500;
pub const QUEEN_VALUE: i32 = 900;
pub const KING_VALUE: i32 = 0;

pub const MATERIAL: [i32; 6] = [
    PAWN_VALUE,
    KNIGHT_VALUE,
    BISHOP_VALUE,
    ROOK_VALUE,
    QUEEN_VALUE,
    KING_VALUE,
];

/// Tables are written rank 8 first (index 0 = a8, index 63 = h1), the usual
/// layout for published piece-square tables. For a white piece on square `sq`
/// the lookup index is `sq ^ 56`; for a black piece it is `sq`.
const PAWN_PST: [i32; 64] = [
    0, 0, 0, 0, 0, 0, 0, 0,
    50, 50, 50, 50, 50, 50, 50, 50,
    10, 10, 20, 30, 30, 20, 10, 10,
    5, 5, 10, 25, 25, 10, 5, 5,
    0, 0, 0, 20, 20, 0, 0, 0,
    5, -5, -10, 0, 0, -10, -5, 5,
    5, 10, 10, -20, -20, 10, 10, 5,
    0, 0, 0, 0, 0, 0, 0, 0,
];

const KNIGHT_PST: [i32; 64] = [
    -50, -40, -30, -30, -30, -30, -40, -50,
    -40, -20, 0, 0, 0, 0, -20, -40,
    -30, 0, 10, 15, 15, 10, 0, -30,
    -30, 5, 15, 20, 20, 15, 5, -30,
    -30, 0, 15, 20, 20, 15, 0, -30,
    -30, 5, 10, 15, 15, 10, 5, -30,
    -40, -20, 0, 5, 5, 0, -20, -40,
    -50, -40, -30, -30, -30, -30, -40, -50,
];

const BISHOP_PST: [i32; 64] = [
    -20, -10, -10, -10, -10, -10, -10, -20,
    -10, 0, 0, 0, 0, 0, 0, -10,
    -10, 0, 5, 10, 10, 5, 0, -10,
    -10, 5, 5, 10, 10, 5, 5, -10,
    -10, 0, 10, 10, 10, 10, 0, -10,
    -10, 10, 10, 10, 10, 10, 10, -10,
    -10, 5, 0, 0, 0, 0, 5, -10,
    -20, -10, -10, -10, -10, -10, -10, -20,
];

const ROOK_PST: [i32; 64] = [
    0, 0, 0, 0, 0, 0, 0, 0,
    5, 10, 10, 10, 10, 10, 10, 5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    0, 0, 0, 5, 5, 0, 0, 0,
];

const QUEEN_PST: [i32; 64] = [
    -20, -10, -10, -5, -5, -10, -10, -20,
    -10, 0, 0, 0, 0, 0, 0, -10,
    -10, 0, 5, 5, 5, 5, 0, -10,
    -5, 0, 5, 5, 5, 5, 0, -5,
    0, 0, 5, 5, 5, 5, 0, -5,
    -10, 5, 5, 5, 5, 5, 0, -10,
    -10, 0, 5, 0, 0, 0, 0, -10,
    -20, -10, -10, -5, -5, -10, -10, -20,
];

const KING_MG_PST: [i32; 64] = [
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -20, -30, -30, -40, -40, -30, -30, -20,
    -10, -20, -20, -20, -20, -20, -20, -10,
    20, 20, 0, 0, 0, 0, 20, 20,
    20, 30, 10, 0, 0, 10, 30, 20,
];

const KING_EG_PST: [i32; 64] = [
    -50, -40, -30, -20, -20, -30, -40, -50,
    -30, -20, -10, 0, 0, -10, -20, -30,
    -30, -10, 20, 30, 30, 20, -10, -30,
    -30, -10, 30, 40, 40, 30, -10, -30,
    -30, -10, 30, 40, 40, 30, -10, -30,
    -30, -10, 20, 30, 30, 20, -10, -30,
    -30, -30, 0, 0, 0, 0, -30, -30,
    -50, -30, -30, -30, -30, -30, -30, -50,
];

const PST: [&[i32; 64]; 6] = [
    &PAWN_PST,
    &KNIGHT_PST,
    &BISHOP_PST,
    &ROOK_PST,
    &QUEEN_PST,
    &KING_MG_PST,
];

const MAX_PHASE: i32 = 24;

/// Static evaluation in centipawns, relative to the side to move.
#[inline]
pub fn evaluate(board: &Board) -> i32 {
    let mut phase = 0i32;
    for color in [Color::White, Color::Black] {
        for (pt, weight) in [
            (Piece::Knight, 1),
            (Piece::Bishop, 1),
            (Piece::Rook, 2),
            (Piece::Queen, 4),
        ] {
            phase += weight * board.colored_pieces(color, pt).len() as i32;
        }
    }
    phase = phase.min(MAX_PHASE);

    let mut score = [0i32; 2];
    for color in [Color::White, Color::Black] {
        let c = color as usize;
        let flip = if color == Color::White { 56 } else { 0 };

        for pt in [Piece::Pawn, Piece::Knight, Piece::Bishop, Piece::Rook, Piece::Queen] {
            let pt_idx = pt as usize;
            for sq in board.colored_pieces(color, pt) {
                let idx = (sq as usize) ^ flip;
                score[c] += MATERIAL[pt_idx] + PST[pt_idx][idx];
            }
        }

        // Tapered king evaluation, using the total board phase.
        let ksq = board.king(color) as usize;
        let kidx = ksq ^ flip;
        let king_value = (KING_MG_PST[kidx] * phase + KING_EG_PST[kidx] * (MAX_PHASE - phase))
            / MAX_PHASE;
        score[c] += king_value;

        // Small bishop-pair bonus.
        if board.colored_pieces(color, Piece::Bishop).len() >= 2 {
            score[c] += 25;
        }
    }

    let white_eval = score[Color::White as usize] - score[Color::Black as usize];
    let relative = if board.side_to_move() == Color::White {
        white_eval
    } else {
        -white_eval
    };
    relative + 10
}

/// Material count excluding kings, used for simple phase detection.
pub fn non_pawn_material(board: &Board) -> i32 {
    let mut total = 0;
    for color in [Color::White, Color::Black] {
        for (pt, weight) in [(Piece::Knight, 1), (Piece::Bishop, 1), (Piece::Rook, 2), (Piece::Queen, 4)] {
            total += weight * board.colored_pieces(color, pt).len() as i32;
        }
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn startpos_is_symmetric_except_tempo() {
        let b: Board = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1".parse().unwrap();
        assert_eq!(evaluate(&b), 10);
        let b2: Board = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1".parse().unwrap();
        assert_eq!(evaluate(&b2), 10);
    }
}
