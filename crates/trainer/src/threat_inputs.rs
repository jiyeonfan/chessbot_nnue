//! Custom bullet sparse input type: `Chess768` piece-square features plus
//! Stockfish `FullThreats`-style threat features (59,808 inputs).
//!
//! `ChessBoard` is normalized to the side to move (color bit 0 = stm, 8 =
//! opponent; squares in the stm's orientation), so the stm feature index is
//! computed directly and the ntm feature index by swapping colors and
//! flipping squares vertically, using the opponent's own-oriented king square.

use bullet_lib::game::formats::bulletformat::ChessBoard;
use bullet_lib::game::inputs::SparseInputType;
use engine::threats::{self, BoardView};

/// 768 piece-square inputs followed by 59,808 threat inputs.
#[derive(Clone, Copy, Debug, Default)]
pub struct Chess768Threats;

impl SparseInputType for Chess768Threats {
    type RequiredDataType = ChessBoard;

    fn num_inputs(&self) -> usize {
        threats::TOTAL_INPUTS
    }

    fn max_active(&self) -> usize {
        32 + threats::MAX_ACTIVE
    }

    fn map_features<F: FnMut(usize, usize)>(&self, pos: &ChessBoard, mut f: F) {
        // Piece-square inputs (identical to bullet's Chess768).
        for (piece, square) in *pos {
            let c = usize::from(piece & 8 > 0);
            let pc = 64 * usize::from(piece & 7);
            let sq = usize::from(square);
            let stm = [0, 384][c] + pc + sq;
            let ntm = [384, 0][c] + pc + (sq ^ 56);
            f(stm, ntm);
        }

        // Threat inputs.
        let mut view = BoardView::default();
        view.occ = pos.occ();
        for (piece, square) in *pos {
            let c = usize::from((piece >> 3) & 1);
            let pt = usize::from(piece & 7);
            view.pieces[c][pt] |= 1u64 << square;
        }
        let mut rels = [0u32; threats::MAX_ACTIVE];
        let n = threats::relations_into(&view, &mut rels);
        let ksq = pos.our_ksq();
        let opp_ksq = pos.opp_ksq();
        for &rel in &rels[..n] {
            let from = (rel & 63) as u8;
            let to = ((rel >> 6) & 63) as u8;
            let attacker = ((rel >> 12) & 15) as u8;
            let attacked = ((rel >> 16) & 15) as u8;
            let stm_idx = threats::index_normalized(attacker, attacked, from, to, ksq);
            if stm_idx >= threats::DIMENSIONS {
                continue;
            }
            let ntm_idx =
                threats::index_normalized(attacker ^ 8, attacked ^ 8, from ^ 56, to ^ 56, opp_ksq);
            debug_assert!(ntm_idx < threats::DIMENSIONS);
            f(threats::OFFSET + stm_idx, threats::OFFSET + ntm_idx);
        }
    }

    fn shorthand(&self) -> String {
        "768+threats".to_string()
    }

    fn description(&self) -> String {
        "Chess768 plus Stockfish-style FullThreats inputs".to_string()
    }
}

/// 768 piece-square inputs followed by 3,840 compact threat inputs
/// (attacked piece type x square x color x attacker type).
#[derive(Clone, Copy, Debug, Default)]
pub struct Chess768CompactThreats;

impl SparseInputType for Chess768CompactThreats {
    type RequiredDataType = ChessBoard;

    fn num_inputs(&self) -> usize {
        threats::COMPACT_TOTAL_INPUTS
    }

    fn max_active(&self) -> usize {
        32 + threats::MAX_ACTIVE
    }

    fn map_features<F: FnMut(usize, usize)>(&self, pos: &ChessBoard, mut f: F) {
        for (piece, square) in *pos {
            let c = usize::from(piece & 8 > 0);
            let pc = 64 * usize::from(piece & 7);
            let sq = usize::from(square);
            let stm = [0, 384][c] + pc + sq;
            let ntm = [384, 0][c] + pc + (sq ^ 56);
            f(stm, ntm);
        }
        let mut view = BoardView::default();
        view.occ = pos.occ();
        for (piece, square) in *pos {
            let c = usize::from((piece >> 3) & 1);
            let pt = usize::from(piece & 7);
            view.pieces[c][pt] |= 1u64 << square;
        }
        let mut rels = [0u32; threats::MAX_ACTIVE];
        let n = threats::relations_into(&view, &mut rels);
        let ksq = pos.our_ksq();
        let opp_ksq = pos.opp_ksq();
        for &rel in &rels[..n] {
            let from = (rel & 63) as u8;
            let to = ((rel >> 6) & 63) as u8;
            let attacker = ((rel >> 12) & 15) as u8;
            let attacked = ((rel >> 16) & 15) as u8;
            let stm_idx = threats::index_compact_normalized(attacker, attacked, from, to, ksq);
            if stm_idx >= threats::COMPACT_DIMENSIONS {
                continue;
            }
            let ntm_idx = threats::index_compact_normalized(
                attacker ^ 8,
                attacked ^ 8,
                from ^ 56,
                to ^ 56,
                opp_ksq,
            );
            debug_assert!(ntm_idx < threats::COMPACT_DIMENSIONS);
            f(threats::OFFSET + stm_idx, threats::OFFSET + ntm_idx);
        }
    }

    fn shorthand(&self) -> String {
        "768+compact_threats".to_string()
    }

    fn description(&self) -> String {
        "Chess768 plus compact threat inputs (3840)".to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine::cozy_chess::{Board, Color, Piece};
    use engine::nnue::Network;

    fn chessboard_from_fen(fen: &str) -> ChessBoard {
        format!("{fen} | 0 | 0.0").parse().unwrap()
    }

    /// Collects the full engine feature list (piece-square + threat) for a
    /// perspective, sorted.
    fn engine_features(board: &Board, perspective: Color) -> Vec<usize> {
        let mut out = Vec::new();
        for color in [Color::White, Color::Black] {
            for piece in [
                Piece::Pawn,
                Piece::Knight,
                Piece::Bishop,
                Piece::Rook,
                Piece::Queen,
                Piece::King,
            ] {
                for sq in board.colored_pieces(color, piece) {
                    out.push(Network::feature_index(perspective, color == perspective, piece, sq));
                }
            }
        }
        let mut tidx = Vec::new();
        threats::perspective_indices(board, perspective, &mut tidx);
        out.extend(tidx.into_iter().map(|i| threats::OFFSET + i));
        out.sort_unstable();
        out
    }

    fn engine_features_compact(board: &Board, perspective: Color) -> Vec<usize> {
        let mut out = Vec::new();
        for color in [Color::White, Color::Black] {
            for piece in [
                Piece::Pawn,
                Piece::Knight,
                Piece::Bishop,
                Piece::Rook,
                Piece::Queen,
                Piece::King,
            ] {
                for sq in board.colored_pieces(color, piece) {
                    out.push(Network::feature_index(perspective, color == perspective, piece, sq));
                }
            }
        }
        let mut tidx = Vec::new();
        threats::perspective_indices_compact(board, perspective, &mut tidx);
        out.extend(tidx.into_iter().map(|i| threats::OFFSET + i));
        out.sort_unstable();
        out
    }

    #[test]
    fn compact_trainer_features_match_engine_perspectives() {
        let fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 b - - 0 1",
        ];
        for fen in fens {
            let cb = chessboard_from_fen(fen);
            let mut stm = Vec::new();
            let mut ntm = Vec::new();
            Chess768CompactThreats.map_features(&cb, |a, b| {
                stm.push(a);
                ntm.push(b);
            });
            assert_eq!(stm.len(), ntm.len(), "paired counts differ for {fen}");
            stm.sort_unstable();
            ntm.sort_unstable();
            let board: Board = fen.parse().unwrap();
            assert_eq!(
                stm,
                engine_features_compact(&board, board.side_to_move()),
                "stm differ for {fen}"
            );
            assert_eq!(
                ntm,
                engine_features_compact(&board, !board.side_to_move()),
                "ntm differ for {fen}"
            );
        }
    }

    #[test]
    fn trainer_features_match_engine_perspectives() {
        let fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 b - - 0 1",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
            "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P3/2NP1N2/PPPQ1PPP/R4RK1 b - - 0 10",
            "8/8/8/3pP3/8/8/8/K6k w - d6 0 1",
            "4k3/8/8/8/8/8/4P3/4K3 b - - 0 1",
        ];
        for fen in fens {
            let cb = chessboard_from_fen(fen);
            let mut stm = Vec::new();
            let mut ntm = Vec::new();
            Chess768Threats.map_features(&cb, |a, b| {
                stm.push(a);
                ntm.push(b);
            });
            assert_eq!(stm.len(), ntm.len(), "paired counts differ for {fen}");
            assert!(stm.len() <= Chess768Threats.max_active(), "too many features for {fen}");
            stm.sort_unstable();
            ntm.sort_unstable();

            let board: Board = fen.parse().unwrap();
            let us = board.side_to_move();
            let them = !us;
            assert_eq!(stm, engine_features(&board, us), "stm features differ for {fen}");
            assert_eq!(ntm, engine_features(&board, them), "ntm features differ for {fen}");
        }
    }
}
