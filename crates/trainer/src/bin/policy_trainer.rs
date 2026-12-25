//! Trains the linear move-ordering policy (policy.bin) from self-play `.vf`
//! shards: for every sampled position the recorded (search best) move is
//! ranked above randomly sampled other legal moves using a pairwise logistic
//! (RankNet-style) loss over move features.
//!
//! Usage:
//!   policy_trainer --data data/replay --out nets/policy.bin
//!                  [--max-games N] [--negatives K] [--lr F] [--seed N]
//!                  [--stride N] [--scale F]

use std::fs::{self, File};
use std::io::{BufReader, Write};
use std::path::Path;

use viriformat::chess::board::Board as VBoard;
use viriformat::chess::piece::Piece as VPiece;
use viriformat::dataformat::Game;

const FEATURES: usize = 6 * 4096 + 4096 + 6 * 64 + 6 * 64;
const MAGIC: &[u8; 8] = b"CBOTPOL1";

struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64) -> Self {
        Self { state: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03 }
    }
    #[inline]
    fn next(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    #[inline]
    fn range(&mut self, n: usize) -> usize {
        if n <= 1 {
            0
        } else {
            (self.next() % n as u64) as usize
        }
    }
}

#[inline]
fn piece_type_index(p: VPiece) -> usize {
    // viriformat Piece order: WP,WN,WB,WR,WQ,WK, BP,BN,BB,BR,BQ,BK.
    (p as usize) % 6
}

#[inline]
fn active(pt: usize, from: usize, to: usize) -> [usize; 4] {
    [
        pt * 4096 + from * 64 + to,
        6 * 4096 + from * 64 + to,
        6 * 4096 + 4096 + pt * 64 + to,
        6 * 4096 + 4096 + 384 + pt * 64 + from,
    ]
}

fn vmove_feats(board: &VBoard, mv: viriformat::chess::chessmove::Move) -> [usize; 4] {
    let from = mv.from().index();
    let to = mv.to().index();
    let pt = board.piece_at(mv.from()).map(piece_type_index).unwrap_or(0);
    active(pt, from, to)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut data = "data/replay".to_string();
    let mut out = "nets/policy.bin".to_string();
    let mut max_games: usize = usize::MAX;
    let mut negatives: usize = 2;
    let mut lr: f32 = 0.05;
    let mut seed: u64 = 1;
    let mut stride: usize = 1;
    let mut scale: f32 = 2000.0;
    let mut i = 0;
    while i < args.len() {
        let arg = args[i].clone();
        let mut next = || -> String {
            i += 1;
            args.get(i).cloned().unwrap_or_else(|| {
                eprintln!("missing value for {}", args[i - 1]);
                std::process::exit(2);
            })
        };
        match arg.as_str() {
            "--data" => data = next(),
            "--out" => out = next(),
            "--max-games" => max_games = next().parse().unwrap_or(usize::MAX),
            "--negatives" => negatives = next().parse().unwrap_or(2).max(1),
            "--lr" => lr = next().parse().unwrap_or(0.05),
            "--seed" => seed = next().parse().unwrap_or(1),
            "--stride" => stride = next().parse().unwrap_or(1).max(1),
            "--scale" => scale = next().parse().unwrap_or(2000.0),
            "--help" | "-h" => {
                eprintln!("usage: policy_trainer --data PATH --out PATH [--max-games N] [--negatives K] [--lr F] [--seed N] [--stride N] [--scale F]");
                return;
            }
            other => {
                eprintln!("unknown argument: {other}");
                std::process::exit(2);
            }
        }
        i += 1;
    }

    let p = Path::new(&data);
    let mut files = Vec::new();
    if p.is_file() {
        files.push(data.clone());
    } else {
        for entry in fs::read_dir(p).unwrap_or_else(|e| panic!("read_dir {data}: {e}")).flatten() {
            let ep = entry.path();
            if ep.extension().and_then(|s| s.to_str()) == Some("vf") {
                files.push(ep.to_string_lossy().into_owned());
            }
        }
    }
    files.sort();
    if files.is_empty() {
        eprintln!("error: no .vf shards in {data}");
        std::process::exit(1);
    }

    let mut w = vec![0f32; FEATURES];
    let mut rng = Rng::new(seed);
    let mut games = 0usize;
    let mut sampled = 0u64;
    let mut skipped = 0u64;
    let mut seen = 0u64;
    let start = std::time::Instant::now();

    'outer: for f in &files {
        let mut reader = BufReader::new(File::open(f).expect("open shard"));
        loop {
            let Ok(game) = Game::deserialise_from(&mut reader, Vec::new()) else {
                break;
            };
            games += 1;
            let (mut vb, _, _, _) = game.initial_position.unpack();
            for (pos_idx, (mv, _eval)) in game.moves.iter().enumerate() {
                seen += 1;
                if pos_idx % stride == 0 && vb.piece_at(mv.from()).is_some() {
                    let legal = vb.legal_moves();
                    if legal.len() > 1 && legal.contains(mv) {
                        let pos_f = vmove_feats(&vb, *mv);
                        // Pairwise logistic updates against random other legal moves.
                        for _ in 0..negatives {
                            let mut neg = legal[rng.range(legal.len())];
                            let mut tries = 0;
                            while neg == *mv && tries < 4 {
                                neg = legal[rng.range(legal.len())];
                                tries += 1;
                            }
                            if neg == *mv {
                                continue;
                            }
                            let neg_f = vmove_feats(&vb, neg);
                            let mut s_pos = 0f32;
                            for &k in &pos_f {
                                s_pos += w[k];
                            }
                            let mut s_neg = 0f32;
                            for &k in &neg_f {
                                s_neg += w[k];
                            }
                            let d = (s_pos - s_neg).clamp(-30.0, 30.0);
                            let g = lr * (1.0 - 1.0 / (1.0 + (-d).exp()));
                            for &k in &pos_f {
                                w[k] += g;
                            }
                            for &k in &neg_f {
                                w[k] -= g;
                            }
                        }
                        sampled += 1;
                    } else {
                        skipped += 1;
                    }
                }
                vb.make_move_simple(*mv);
            }
            if games >= max_games {
                break 'outer;
            }
        }
    }

    let wmax = w.iter().fold(0f32, |a, &b| a.max(b.abs()));
    let mut bytes = Vec::with_capacity(12 + FEATURES * 2);
    bytes.extend_from_slice(MAGIC);
    bytes.extend_from_slice(&(FEATURES as u32).to_le_bytes());
    let mut nonzero = 0usize;
    for &v in &w {
        let q = (v * scale).round().clamp(-32768.0, 32767.0) as i16;
        if q != 0 {
            nonzero += 1;
        }
        bytes.extend_from_slice(&q.to_le_bytes());
    }
    if let Some(parent) = Path::new(&out).parent() {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(parent);
        }
    }
    File::create(&out).expect("create policy file").write_all(&bytes).expect("write policy file");
    println!(
        "policy: files={} games={} seen={} sampled={} skipped={} nonzero={} max_raw={:.3} time={}ms out={}",
        files.len(),
        games,
        seen,
        sampled,
        skipped,
        nonzero,
        wmax,
        start.elapsed().as_millis(),
        out
    );
}
