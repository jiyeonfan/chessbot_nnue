//! Dump `fen|eval_white` lines from a .vf shard (debug helper).
//! Usage: vf_dump <shard.vf> [count]

use std::fs::File;
use std::io::BufReader;

use engine::cozy_chess::Board;
use viriformat::dataformat::Game;

fn main() {
    let path = std::env::args().nth(1).expect("shard path");
    let n: usize = std::env::args().nth(2).and_then(|s| s.parse().ok()).unwrap_or(10);
    let mut reader = BufReader::new(File::open(&path).expect("open shard"));
    let mut printed = 0usize;
    'outer: loop {
        let game = match Game::deserialise_from(&mut reader, Vec::new()) {
            Ok(g) => g,
            Err(_) => break,
        };
        let mut ply = 0usize;
        let mut per_game = 0usize;
        let mut out = Vec::new();
        game.visit_positions(|vb, eval_white| {
            ply += 1;
            if ply < 16 || per_game >= 2 {
                return;
            }
            let fen = vb.to_string();
            if let Ok(b) = fen.parse::<Board>() {
                if b.checkers().is_empty() {
                    out.push(format!("{fen}|{eval_white}"));
                    per_game += 1;
                }
            }
        });
        for line in out {
            println!("{line}");
            printed += 1;
            if printed >= n {
                break 'outer;
            }
        }
    }
}
