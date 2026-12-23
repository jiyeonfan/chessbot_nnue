//! Compares exported NNUE evaluations against recorded .vf search scores.
//! Usage: vf_validate <net.bin> <shard-or-dir> [max_games]

use std::fs::{self, File};
use std::io::BufReader;

use engine::cozy_chess::{Board, Color};
use engine::nnue::{reference_eval, Network};
use viriformat::dataformat::Game;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let net_path = args.first().expect("net path");
    let data_path = args.get(1).expect("data path");
    let max_games: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(usize::MAX);
    let net = Network::from_file(net_path).expect("load net");

    let mut files = Vec::new();
    let path = std::path::Path::new(data_path);
    if path.is_file() {
        files.push(data_path.clone());
    } else {
        for entry in fs::read_dir(path).expect("read dir").flatten() {
            let p = entry.path();
            if p.extension().and_then(|s| s.to_str()) == Some("vf") {
                files.push(p.to_string_lossy().into_owned());
            }
        }
        files.sort();
    }

    #[derive(Default)]
    struct Stats {
        n: usize,
        sum_abs: f64,
        sum_sq: f64,
        sum_target_sq: f64,
        sum_pred_sq: f64,
        sum_tp: f64,
        sign_agree: usize,
        sum_target: f64,
        sum_pred: f64,
        max_abs: i32,
        w_abs: f64,
        b_abs: f64,
        w_n: usize,
        b_n: usize,
    }
    impl Stats {
        fn add(&mut self, target: i32, pred: i32, stm: Color) {
            let diff = (pred - target) as f64;
            self.n += 1;
            self.sum_abs += diff.abs();
            self.sum_sq += diff * diff;
            self.sum_target_sq += (target as f64) * (target as f64);
            self.sum_pred_sq += (pred as f64) * (pred as f64);
            self.sum_tp += (target as f64) * (pred as f64);
            self.sum_target += target as f64;
            self.sum_pred += pred as f64;
            if (pred > 0) == (target > 0) || (pred == 0 && target == 0) {
                self.sign_agree += 1;
            }
            self.max_abs = self.max_abs.max((pred - target).abs());
            if stm == Color::White {
                self.w_abs += diff.abs();
                self.w_n += 1;
            } else {
                self.b_abs += diff.abs();
                self.b_n += 1;
            }
        }
        fn report(&self, label: &str) {
            let nf = self.n.max(1) as f64;
            let mean_t = self.sum_target / nf;
            let mean_p = self.sum_pred / nf;
            let cov = self.sum_tp / nf - mean_t * mean_p;
            let var_t = self.sum_target_sq / nf - mean_t * mean_t;
            let var_p = self.sum_pred_sq / nf - mean_p * mean_p;
            let corr = if var_t > 0.0 && var_p > 0.0 {
                cov / (var_t * var_p).sqrt()
            } else {
                f64::NAN
            };
            println!(
                "  {label}: positions={} mae={:.1} rmse={:.1} max_abs={} corr={corr:.3} sign_agree={}/{} mean_pred={mean_p:.1} mean_target={mean_t:.1} white_mae={:.1} black_mae={:.1}",
                self.n,
                self.sum_abs / nf,
                (self.sum_sq / nf).sqrt(),
                self.max_abs,
                self.sign_agree,
                self.n,
                self.w_abs / self.w_n.max(1) as f64,
                self.b_abs / self.b_n.max(1) as f64
            );
        }
    }

    let mut all = Stats::default();
    let mut bounded = Stats::default();
    let mut games = 0usize;

    'outer: for f in &files {
        let mut reader = BufReader::new(File::open(f).expect("open shard"));
        loop {
            let game = match Game::deserialise_from(&mut reader, Vec::new()) {
                Ok(g) => g,
                Err(_) => break,
            };
            games += 1;
            let mut ply = 0usize;
            game.visit_positions(|vb, eval_white| {
                ply += 1;
                if ply < 16 {
                    return;
                }
                let fen = vb.to_string();
                let Ok(board) = fen.parse::<Board>() else {
                    return;
                };
                // Trainer's builtin filters: skip checks and tactical positions.
                if !board.checkers().is_empty() {
                    return;
                }
                let stm = board.side_to_move();
                let target = if stm == Color::White { eval_white } else { -eval_white };
                let pred = reference_eval(&net, &board);
                all.add(target, pred, stm);
                if target.abs() <= 1000 {
                    bounded.add(target, pred, stm);
                }
            });
            if games >= max_games {
                break 'outer;
            }
            if all.n > 2_000_000 {
                break 'outer;
            }
        }
    }
    println!("{net_path} vs {data_path}: games={games}");
    all.report("all");
    bounded.report("|target|<=1000");
}
