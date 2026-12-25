//! Optional Syzygy tablebase probing (WDL/DTZ, up to 5 pieces).
//!
//! Loaded lazily from a directory of `.rtbw`/`.rtbz` files via the `SYZYGY_PATH`
//! environment variable or the UCI `SyzygyPath` option. Probing converts the
//! cozy-chess board to a shakmaty position; it is only attempted for positions
//! with 3..=5 pieces.

use std::path::Path;
use std::sync::Arc;

use cozy_chess::{Board, Piece};
use shakmaty::fen::Fen;
use shakmaty::{CastlingMode, Chess};
use shakmaty_syzygy::Tablebase;

/// Score returned for a tablebase-proven win (below mate scores, above normal evals).
pub const TB_WIN: i32 = 25_000;
/// Maximum piece count supported by the 3-4-5 tablebases.
pub const TB_MAX_PIECES: usize = 5;

pub struct Syzygy {
    tables: Tablebase<Chess>,
    pub max_pieces: usize,
}

impl std::fmt::Debug for Syzygy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Syzygy").field("max_pieces", &self.max_pieces).finish()
    }
}

impl Syzygy {
    /// Loads all tablebase files found in `dir` (missing files are simply
    /// unavailable at probe time). Returns an error if the directory cannot be
    /// read or contains no usable tables.
    pub fn load(dir: &str) -> Result<Arc<Self>, String> {
        let mut tables = Tablebase::new();
        let n = tables
            .add_directory(Path::new(dir))
            .map_err(|e| format!("Syzygy add_directory '{dir}': {e}"))?;
        if n == 0 {
            return Err(format!("Syzygy: no tablebase files found in '{dir}'"));
        }
        Ok(Arc::new(Self { tables, max_pieces: TB_MAX_PIECES }))
    }

    /// Probes the WDL signum for the side to move: `+1` win, `0` draw,
    /// `-1` loss. Returns `None` if the position is not covered.
    pub fn probe_wdl_signum(&self, board: &Board) -> Option<i32> {
        let pieces = board.occupied().len() as usize;
        if pieces < 3 || pieces > self.max_pieces {
            return None;
        }
        let pos = board_to_chess(board)?;
        match self.tables.probe_wdl(&pos) {
            Ok(wdl) => Some(wdl.signum()),
            Err(_) => None,
        }
    }
}

/// Converts a cozy-chess board into a shakmaty `Chess` position via its FEN
/// representation (cozy's `Display` prints a complete standard FEN).
pub fn board_to_chess(board: &Board) -> Option<Chess> {
    let fen = format!("{board}");
    let parsed: Fen = fen.parse().ok()?;
    parsed.into_position(CastlingMode::Standard).ok()
}

/// Helper for tests and callers: true when a board is within tablebase range.
#[inline]
pub fn in_tablebase_range(board: &Board) -> bool {
    let n = board.occupied().len() as usize;
    (3..=TB_MAX_PIECES).contains(&n)
}

#[allow(dead_code)]
fn _assert_piece_enum_used(_: Piece) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn board_to_chess_roundtrip() {
        for fen in [
            "8/8/8/8/8/8/7k/KQ6 w - - 0 1",
            "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        ] {
            let board: Board = fen.parse().unwrap();
            assert!(board_to_chess(&board).is_some(), "conversion failed for {fen}");
        }
    }

    #[test]
    fn probe_kqk_when_tables_present() {
        let Ok(dir) = std::env::var("SYZYGY_PATH") else { return; };
        let Ok(sy) = Syzygy::load(&dir) else { return; };
        let win: Board = "8/8/8/8/8/8/7k/KQ6 w - - 0 1".parse().unwrap();
        assert_eq!(sy.probe_wdl_signum(&win), Some(1));
        let loss: Board = "8/8/8/8/8/8/7k/KQ6 b - - 0 1".parse().unwrap();
        assert_eq!(sy.probe_wdl_signum(&loss), Some(-1));
        // K+B vs K is a 3-piece tablebase draw (2-piece K vs K is out of range).
        let draw: Board = "8/8/8/8/8/8/7k/KB6 w - - 0 1".parse().unwrap();
        assert_eq!(sy.probe_wdl_signum(&draw), Some(0));
        let kk: Board = "8/8/8/8/8/8/7k/K7 w - - 0 1".parse().unwrap();
        assert_eq!(sy.probe_wdl_signum(&kk), None);
        // 6+ pieces are out of range.
        let big: Board = Board::startpos();
        assert_eq!(sy.probe_wdl_signum(&big), None);
    }
}
