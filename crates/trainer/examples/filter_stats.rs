//! Reports how many recorded positions pass the harness training filter and
//! why the rest are rejected.
//! Usage: filter_stats <shard-or-dir> [max_eval]

use std::fs::{self, File};
use std::io::BufReader;

use viriformat::dataformat::Game;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let path = args.first().expect("data path");
    let max_eval: i32 = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(1000);
    let min_pieces: u32 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(4);

    let mut files = Vec::new();
    let p = std::path::Path::new(path);
    if p.is_file() {
        files.push(path.clone());
    } else {
        for entry in fs::read_dir(p).expect("read dir").flatten() {
            let ep = entry.path();
            if ep.extension().and_then(|s| s.to_str()) == Some("vf") {
                files.push(ep.to_string_lossy().into_owned());
            }
        }
    }
    files.sort();

    let mut total = 0u64;
    let mut pass = 0u64;
    let mut rej_ply = 0u64;
    let mut rej_eval = 0u64;
    let mut rej_pieces = 0u64;
    let mut rej_tactical = 0u64;
    let mut rej_check = 0u64;
    let mut games = 0u64;
    for f in &files {
        let mut reader = BufReader::new(File::open(f).expect("open shard"));
        loop {
            let Ok(game) = Game::deserialise_from(&mut reader, Vec::new()) else {
                break;
            };
            games += 1;
            total += game.len() as u64;
            pass += game.filter_pass_count_with_filter_callback(|mv, eval, board, _outcome, _rng| {
                if board.ply() < 16 {
                    rej_ply += 1;
                    true
                } else if eval.abs() >= max_eval {
                    rej_eval += 1;
                    true
                } else if u32::from(board.n_men()) < min_pieces {
                    rej_pieces += 1;
                    true
                } else if board.is_tactical(mv) {
                    rej_tactical += 1;
                    true
                } else if board.in_check() {
                    rej_check += 1;
                    true
                } else {
                    false
                }
            });
        }
    }
    println!(
        "files={} games={} positions={} pass={} pass_rate={:.1}% (max_eval={})",
        files.len(),
        games,
        total,
        pass,
        100.0 * pass as f64 / total.max(1) as f64,
        max_eval
    );
    println!(
        "rejected: ply<16={:.1}% |eval|>={}={:.1}% pieces<4={:.1}% tactical={:.1}% check={:.1}%",
        100.0 * rej_ply as f64 / total as f64,
        max_eval,
        100.0 * rej_eval as f64 / total as f64,
        100.0 * rej_pieces as f64 / total as f64,
        100.0 * rej_tactical as f64 / total as f64,
        100.0 * rej_check as f64 / total as f64,
    );
}
