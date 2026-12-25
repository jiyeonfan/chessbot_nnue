//! CUDA trainer for the `(768 -> 128) x 2 -> 1` SCReLU NNUE using bullet_lib.
//!
//! Training mode streams `.vf` viriformat shards via `ViriBinpackLoader`,
//! trains with AdamW + WDL blending, and exports the final 64-byte padded
//! quantised network (`l0w,l0b,l1w,l1b` i16) to `--out`.
//!
//! `trainer parity <checkpoint_dir> [--net path]` loads a saved checkpoint and
//! compares bullet's float network output against the engine's quantized
//! inference on a set of sample FENs.

use std::fs;
use std::path::{Path, PathBuf};

use bullet_lib::{
    game::{
        inputs::{get_num_buckets, Chess768, ChessBucketsMirrored},
        outputs::MaterialCount,
    },
    nn::{
        optimiser::{AdamW, AdamWParams},
        InitSettings, ModelNode, Shape,
    },
    trainer::{
        save::SavedFormat,
        schedule::{lr::CosineDecayLR, wdl::ConstantWDL, TrainingSchedule, TrainingSteps},
        settings::LocalSettings,
    },
    value::{
        loader::viribinpack::{Filter, ViriBinpackLoader, ViriFilter},
        ValueTrainerBuilder,
    },
};
use engine::cozy_chess::Board;
use engine::nnue::{
    Network, NETWORK_SIZE, NETWORK_SIZE_BUCKETED, NETWORK_SIZE_COMPACT_THREATS,
    NETWORK_SIZE_HUGE, NETWORK_SIZE_INPUT_BUCKETED, NETWORK_SIZE_LARGE, NETWORK_SIZE_THREATS,
    NETWORK_SIZE_THREATS_LARGE, OUTPUT_BUCKETS,
};
use engine::threats;
use threat_inputs::{Chess768CompactThreats, Chess768Threats};
use viriformat::chess::board::Board as VBoard;
use viriformat::chess::chessmove::Move as VMove;

mod threat_inputs;

const DEFAULT_HIDDEN_SIZE: usize = 128;
const SCALE: i32 = 400;
const QA: i16 = 255;
const QB: i16 = 64;

/// Stockfish nnue-pytorch win-probability mapping constants (`LossParams`).
const SF_IN_OFFSET: f32 = 285.2706341467852;
const SF_IN_SCALING: f32 = 295.6539508488627;

#[derive(Debug, Clone, Copy, PartialEq)]
enum LossKind {
    /// Plain squared error on `sigmoid(net)` vs `sigmoid(eval / SCALE)`.
    Mse,
    /// Stockfish nnue-pytorch style: power-law error with smooth asymmetry
    /// penalty, using the offset/scaled win-probability output mapping.
    Sf,
}

/// Parameters for the `sf` loss (set once from CLI args; bullet's LossFn is a
/// plain function pointer, so the values live in a OnceLock).
static SF_LOSS_PARAMS: std::sync::OnceLock<(f32, f32)> = std::sync::OnceLock::new();

fn sf_loss_params() -> (f32, f32) {
    *SF_LOSS_PARAMS.get().unwrap_or(&(2.434, 0.2287))
}

fn loss_mse<'a>(output: ModelNode<'a>, target: ModelNode<'a>) -> ModelNode<'a> {
    output.sigmoid().squared_error(target)
}

fn loss_sf<'a>(output: ModelNode<'a>, target: ModelNode<'a>) -> ModelNode<'a> {
    let (pow_exp, asymmetry) = sf_loss_params();
    // qf = 0.5 * (1 + sigmoid((s - off)/scale) - sigmoid((-s - off)/scale))
    let s = output * SCALE as f32;
    let q = (s - SF_IN_OFFSET) / SF_IN_SCALING;
    let qm = ((s * -1.0) - SF_IN_OFFSET) / SF_IN_SCALING;
    let qf = (q.sigmoid() - qm.sigmoid() + 1.0) * 0.5;
    let err = qf.power_error(target, pow_exp);
    if asymmetry != 0.0 {
        // Smooth step approximating Stockfish's (qf > pt) indicator.
        let over = ((qf - target) * 20.0).sigmoid();
        err * (over * asymmetry + 1.0)
    } else {
        err
    }
}

/// 10 king buckets matching the engine's `ChessBucketsMirrored` layout.
#[rustfmt::skip]
const INPUT_BUCKET_LAYOUT: [usize; 32] = [
    0, 1, 2, 3,
    4, 4, 5, 5,
    6, 6, 6, 6,
    7, 7, 7, 7,
    8, 8, 8, 8,
    8, 8, 8, 8,
    9, 9, 9, 9,
    9, 9, 9, 9,
];

fn usage() {
    println!(
        "trainer - bullet_lib CUDA NNUE trainer\n\
         \n\
         Train mode:\n\
           --data PATH             .vf shard or directory of shards (default data/)\n\
           --out PATH              exported quantised network (default nets/candidate.bin)\n\
           --superbatches N        number of superbatches (default 16)\n\
           --batches-per-superbatch N  default: auto (~1 pass over data per superbatch)\n\
           --passes-per-superbatch F   multiplier on the auto batches-per-superbatch (~passes over data per superbatch) (default 1.0)\n\
           --batch-size N          default 16384\n\
           --lr F                  initial learning rate (default 0.001)\n\
           --wdl F                 WDL blend lambda (default 0.0)\n\
           --threads N             dataloader threads (default 4)\n\
           --buffer-mb N           shuffle buffer in MiB (default 256)\n\
           --checkpoints DIR       checkpoint output directory (default checkpoints)\n\
           --net-id ID             checkpoint name prefix (default chessbot)\n\
           --seed N                RNG seed (default 1)\n\
           --device N              CUDA device ordinal (default 0)\n\
           --min-ply N             filter: minimum ply (default 16)\n\
           --filter-check BOOL     filter: skip positions in check (default true)\n\
           --filter-tactical BOOL  filter: skip positions after captures/promotions (default true)\n\
           --max-eval CP           filter: skip positions with |eval| >= CP (default 31339)\n\
           --min-pieces N          filter: skip positions with fewer than N pieces (default 4)\n\
           --random-skip PROB      filter: randomly skip positions with probability PROB (default 0)\n\
           --loss KIND             loss: mse (default) or sf (Stockfish-style power/asymmetric)\n\
           --loss-pow F            sf loss power exponent (default 2.434)\n\
           --loss-asym F           sf loss asymmetry (default 0.2287)\n\
           --smart-skip BOOL       use Stockfish-style soft skip curves (piececount/ply/decided) (default false)\n\
           --decided-accept F      smart-skip acceptance for |eval| >= max-eval (default 0.3)\n\
           --aux-frac F            keep this fraction of tactical/check/high-eval positions the filter would drop (default 0)\n\
           --entry-weight-contested F  entry weight boost for low-|eval| positions: w = 1 + F*exp(-(eval/sigma)^2) (default 0)\n\
           --entry-weight-sigma CP     sigma for the contestedness weight (default 150)\n\
           --save-rate N           checkpoint every N superbatches (default: only at the end)\n\
           --init-from DIR         warm-start weights + optimiser from a checkpoint dir\n\
           --qat BOOL             quantisation-aware training (fake quant + STE; plain output only) (default false)\n\
           --hidden N             hidden layer width: 128 (default) or 256 (plain output only)\n\
           --threats BOOL         add Stockfish FullThreats-style threat inputs (768 + 59808 inputs; plain output only) (default false)\n\
           --compact-threats BOOL add compact threat inputs (768 + 3840 inputs; hidden 128 plain output only) (default false)\n\
           --input-buckets BOOL    10 king-bucket inputs (ChessBucketsMirrored); requires --output-buckets 8 (default false)\n\
           --output-buckets N      output head architecture: 1 (plain) or 8 (MaterialCount::<8>) (default 1)\n\
         \n\
         Parity mode:\n\
           trainer parity <checkpoint_dir> [--net quantised.bin]\n\
           (architecture is auto-detected from the quantized net size)\n\
         \n\
         --help"
    );
}

/// Configuration for the opt-in Stockfish nnue-pytorch-style soft skip
/// filter (piece-count spline, soft early-ply ramp, decided-position
/// acceptance). Passed via `ViriFilter::Custom`, which must be a plain fn
/// pointer, hence the OnceLock.
#[derive(Clone, Copy)]
struct SmartSkipCfg {
    min_ply: u32,
    max_eval: u32,
    min_pieces: u32,
    filter_check: bool,
    filter_tactical: bool,
    random_skip: f32,
    decided_accept: f32,
    salt: u64,
}

static SMART_SKIP_CFG: std::sync::OnceLock<SmartSkipCfg> = std::sync::OnceLock::new();

#[inline]
fn skip_mix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Piecewise-linear interpolation over sorted `(x, y)` points, clamped.
fn interp(points: &[(f64, f64)], x: f64) -> f64 {
    if x <= points[0].0 {
        return points[0].1;
    }
    for w in points.windows(2) {
        let (x0, y0) = w[0];
        let (x1, y1) = w[1];
        if x <= x1 {
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0);
        }
    }
    points[points.len() - 1].1
}

/// Stockfish nnue-pytorch-style soft skip filter. Returns `true` to skip.
fn smart_skip_filter(board: &VBoard, mv: VMove, eval: i16, _wdl: f32) -> bool {
    let cfg = SMART_SKIP_CFG.get().unwrap();
    let ply = board.ply();
    if ply < cfg.min_ply as usize {
        return true;
    }
    let pieces = board.pieces.occupied().count();
    if pieces < cfg.min_pieces {
        return true;
    }
    if cfg.filter_tactical && board.is_tactical(mv) {
        return true;
    }
    if cfg.filter_check && board.in_check() {
        return true;
    }
    let abs_eval = (i32::from(eval)).unsigned_abs();
    let base = board.pieces.occupied().inner()
        ^ ((eval as u16 as u64) << 32)
        ^ ((ply as u64) << 48)
        ^ ((mv.from().index() as u64) << 8)
        ^ ((mv.to().index() as u64) << 16)
        ^ cfg.salt;
    let h = skip_mix64(base);
    // Decided positions (|eval| >= max_eval): keep only decided_accept fraction.
    if abs_eval >= cfg.max_eval && abs_eval < 31_000 {
        let r = (h & 0xFFFF) as f64 / 65_536.0;
        if r > f64::from(cfg.decided_accept) {
            return true;
        }
    }
    // Piece-count acceptance spline (Stockfish defaults y at x=0,8,16,24,32).
    let pc_accept = interp(
        &[(0.0, -0.2), (8.0, 0.45), (16.0, 1.0), (24.0, 0.95), (32.0, 0.75)],
        pieces as f64,
    )
    .clamp(0.0, 1.0);
    if ((h >> 16) & 0xFFFF) as f64 / 65_536.0 > pc_accept {
        return true;
    }
    // Soft early-ply acceptance ramp: 2.5% at ply 0 rising to 100% by ply 32.
    if ply < 32 {
        let ply_accept = interp(
            &[(0.0, 0.025), (22.0, 0.05), (25.5, 0.2), (29.5, 0.8), (32.0, 1.0)],
            ply as f64,
        )
        .clamp(0.0, 1.0);
        if ((h >> 32) & 0xFFFF) as f64 / 65_536.0 > ply_accept {
            return true;
        }
    }
    if cfg.random_skip > 0.0 {
        let r = ((h >> 48) & 0xFFFF) as f64 / 65_536.0;
        if r < f64::from(cfg.random_skip) {
            return true;
        }
    }
    false
}

/// Configuration for the auxiliary subset filter (`--aux-frac`): mirrors the
/// builtin filter but deterministically keeps a fraction of the otherwise
/// rejected tactical, in-check, and high-eval positions.
#[derive(Clone, Copy)]
struct AuxFilterCfg {
    min_ply: u32,
    min_pieces: u32,
    max_eval: u32,
    filter_check: bool,
    filter_tactical: bool,
    random_skip: f32,
    aux_frac: f32,
    salt: u64,
}

static AUX_FILTER_CFG: std::sync::OnceLock<AuxFilterCfg> = std::sync::OnceLock::new();

fn aux_filter(board: &VBoard, mv: VMove, eval: i16, _wdl: f32) -> bool {
    // NOTE: bullet's `ViriFilter::Custom` expects `true` = keep (it negates
    // the callback before passing it to viriformat's `should_filter`).
    let cfg = AUX_FILTER_CFG.get().unwrap();
    let ply = board.ply();
    if ply < cfg.min_ply as usize {
        return false;
    }
    let pieces = board.pieces.occupied().count();
    if pieces < cfg.min_pieces {
        return false;
    }
    let base = board.pieces.occupied().inner()
        ^ ((eval as u16 as u64) << 32)
        ^ ((ply as u64) << 48)
        ^ ((mv.from().index() as u64) << 8)
        ^ ((mv.to().index() as u64) << 16)
        ^ cfg.salt;
    let h = skip_mix64(base);
    let keep = |bits: u64| ((bits & 0xFFFF) as f64 / 65_536.0) < f64::from(cfg.aux_frac);
    let abs_eval = i32::from(eval).unsigned_abs();
    if abs_eval >= cfg.max_eval {
        return keep(h);
    }
    if cfg.filter_tactical && board.is_tactical(mv) {
        return keep(h >> 16);
    }
    if cfg.filter_check && board.in_check() {
        return keep(h >> 32);
    }
    if cfg.random_skip > 0.0 && ((h >> 48) & 0xFFFF) as f64 / 65_536.0 < f64::from(cfg.random_skip) {
        return false;
    }
    true
}

/// Adapter for bullet's `ViriFilter::Custom` (expects `true` = keep):
/// `smart_skip_filter` returns `true` = skip.
fn smart_skip_keep(board: &VBoard, mv: VMove, eval: i16, wdl: f32) -> bool {
    !smart_skip_filter(board, mv, eval, wdl)
}

/// Priority entry weights (`--entry-weight-contested`): positions near equal
/// get a higher loss weight, w = 1 + contested * exp(-(score/sigma)^2).
static PRIORITY_WEIGHT: std::sync::OnceLock<(f32, f32)> = std::sync::OnceLock::new();

fn priority_weight(pos: &bullet_lib::game::formats::bulletformat::ChessBoard) -> f32 {
    let &(contested, sigma) = PRIORITY_WEIGHT.get().unwrap_or(&(0.0, 150.0));
    if contested <= 0.0 {
        return 1.0;
    }
    let x = f32::from(pos.score) / sigma.max(1.0);
    1.0 + contested * (-x * x).exp()
}

struct TrainArgs {
    data: String,
    out: String,
    superbatches: usize,
    batches_per_superbatch: Option<usize>,
    passes_per_sb: f32,
    batch_size: usize,
    lr: f32,
    wdl: f32,
    threads: usize,
    buffer_mb: usize,
    checkpoints: String,
    net_id: String,
    seed: u64,
    device: i32,
    min_ply: u32,
    filter_check: bool,
    filter_tactical: bool,
    max_eval: u32,
    min_pieces: u32,
    random_skip: f32,
    loss: (LossKind, f32, f32),
    smart_skip: bool,
    decided_accept: f32,
    aux_frac: f32,
    weight_contested: f32,
    weight_sigma: f32,
    save_rate: Option<usize>,
    init_from: Option<String>,
    input_buckets: bool,
    hidden: usize,
    qat: bool,
    output_buckets: usize,
    threats: bool,
    compact_threats: bool,
}

impl Default for TrainArgs {
    fn default() -> Self {
        Self {
            data: "data/".to_string(),
            out: "nets/candidate.bin".to_string(),
            superbatches: 16,
            batches_per_superbatch: None,
            passes_per_sb: 1.0,
            batch_size: 16_384,
            lr: 0.001,
            wdl: 0.0,
            threads: 4,
            buffer_mb: 256,
            checkpoints: "checkpoints".to_string(),
            net_id: "chessbot".to_string(),
            seed: 1,
            device: 0,
            min_ply: 16,
            filter_check: true,
            filter_tactical: true,
            max_eval: 31_339,
            min_pieces: 4,
            random_skip: 0.0,
            loss: (LossKind::Mse, 2.434f32, 0.2287f32),
            smart_skip: false,
            decided_accept: 0.3,
            aux_frac: 0.0,
            weight_contested: 0.0,
            weight_sigma: 150.0,
            save_rate: None,
            init_from: None,
            input_buckets: false,
            hidden: DEFAULT_HIDDEN_SIZE,
            qat: false,
            output_buckets: 1,
            threats: false,
            compact_threats: false,
        }
    }
}

fn parse_bool(value: &str) -> bool {
    matches!(value.to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on")
}

fn parse_train_args(args: &[String]) -> TrainArgs {
    let mut cfg = TrainArgs::default();
    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        let mut next = || -> String {
            i += 1;
            args.get(i).cloned().unwrap_or_else(|| {
                eprintln!("missing value for {arg}");
                std::process::exit(2);
            })
        };
        match arg {
            "--data" => cfg.data = next(),
            "--out" => cfg.out = next(),
            "--superbatches" => cfg.superbatches = next().parse().unwrap_or(16).max(1),
            "--batches-per-superbatch" => cfg.batches_per_superbatch = next().parse().ok(),
            "--passes-per-superbatch" => {
                cfg.passes_per_sb = next().parse::<f32>().unwrap_or(1.0).max(0.01)
            }
            "--batch-size" => cfg.batch_size = next().parse().unwrap_or(16384).max(1),
            "--lr" => cfg.lr = next().parse().unwrap_or(0.001),
            "--wdl" => cfg.wdl = next().parse().unwrap_or(0.0),
            "--threads" => cfg.threads = next().parse().unwrap_or(4).max(1),
            "--buffer-mb" => cfg.buffer_mb = next().parse().unwrap_or(256).max(1),
            "--checkpoints" => cfg.checkpoints = next(),
            "--net-id" => cfg.net_id = next(),
            "--seed" => cfg.seed = next().parse().unwrap_or(1),
            "--device" => cfg.device = next().parse().unwrap_or(0),
            "--min-ply" => cfg.min_ply = next().parse().unwrap_or(16),
            "--filter-check" => cfg.filter_check = parse_bool(&next()),
            "--filter-tactical" => cfg.filter_tactical = parse_bool(&next()),
            "--max-eval" => cfg.max_eval = next().parse().unwrap_or(31_339),
            "--min-pieces" => cfg.min_pieces = next().parse().unwrap_or(4),
            "--random-skip" => cfg.random_skip = next().parse().unwrap_or(0.0),
            "--loss" => {
                cfg.loss.0 = match next().as_str() {
                    "mse" => LossKind::Mse,
                    "sf" => LossKind::Sf,
                    other => {
                        eprintln!("error: --loss must be 'mse' or 'sf', got '{other}'");
                        std::process::exit(2);
                    }
                }
            }
            "--loss-pow" => cfg.loss.1 = next().parse().unwrap_or(2.434),
            "--loss-asym" => cfg.loss.2 = next().parse().unwrap_or(0.2287),
            "--smart-skip" => cfg.smart_skip = parse_bool(&next()),
            "--decided-accept" => cfg.decided_accept = next().parse().unwrap_or(0.3),
            "--aux-frac" => cfg.aux_frac = next().parse::<f32>().unwrap_or(0.0).clamp(0.0, 1.0),
            "--entry-weight-contested" => {
                cfg.weight_contested = next().parse::<f32>().unwrap_or(0.0).max(0.0)
            }
            "--entry-weight-sigma" => cfg.weight_sigma = next().parse::<f32>().unwrap_or(150.0).max(1.0),
            "--save-rate" => cfg.save_rate = next().parse().ok(),
            "--init-from" => cfg.init_from = Some(next()),
            "--input-buckets" => cfg.input_buckets = parse_bool(&next()),
            "--hidden" => cfg.hidden = next().parse().unwrap_or(DEFAULT_HIDDEN_SIZE),
            "--qat" => cfg.qat = parse_bool(&next()),
            "--output-buckets" => cfg.output_buckets = next().parse().unwrap_or(1),
            "--threats" => cfg.threats = parse_bool(&next()),
            "--compact-threats" => cfg.compact_threats = parse_bool(&next()),
            "--help" | "-h" => {
                usage();
                std::process::exit(0);
            }
            other => {
                eprintln!("unknown argument: {other}");
                usage();
                std::process::exit(2);
            }
        }
        i += 1;
    }
    cfg
}

fn collect_vf_files(path: &str) -> Vec<String> {
    let p = Path::new(path);
    if p.is_file() {
        return vec![path.to_string()];
    }
    let mut files: Vec<PathBuf> = Vec::new();
    match fs::read_dir(p) {
        Ok(entries) => {
            for entry in entries.flatten() {
                let ep = entry.path();
                if ep.is_file() && ep.extension().and_then(|s| s.to_str()) == Some("vf") {
                    files.push(ep);
                }
            }
        }
        Err(e) => {
            eprintln!("error: cannot read data path '{path}': {e}");
            std::process::exit(1);
        }
    }
    files.sort();
    files.into_iter().map(|f| f.to_string_lossy().into_owned()).collect()
}

fn run_train(args: &[String]) {
    let cfg = parse_train_args(args);
    if cfg.output_buckets != 1 && cfg.output_buckets != OUTPUT_BUCKETS {
        eprintln!(
            "error: --output-buckets must be 1 (plain) or {OUTPUT_BUCKETS} (MaterialCount::<{OUTPUT_BUCKETS}>), got {}",
            cfg.output_buckets
        );
        std::process::exit(2);
    }
    if cfg.input_buckets && cfg.output_buckets != OUTPUT_BUCKETS {
        eprintln!(
            "error: --input-buckets requires --output-buckets {OUTPUT_BUCKETS}"
        );
        std::process::exit(2);
    }
    if cfg.hidden != 128 && cfg.hidden != 256 && cfg.hidden != 512 {
        eprintln!("error: --hidden must be 128, 256 or 512, got {}", cfg.hidden);
        std::process::exit(2);
    }
    if cfg.hidden >= 256 && (cfg.input_buckets || cfg.output_buckets != 1) {
        eprintln!("error: --hidden >= 256 is only supported for plain output (no input/output buckets)");
        std::process::exit(2);
    }
    if cfg.hidden == 512 && cfg.threats {
        eprintln!("error: --hidden 512 is not supported with --threats");
        std::process::exit(2);
    }
    if cfg.qat && (cfg.input_buckets || cfg.output_buckets != 1) {
        eprintln!("error: --qat is currently only supported for plain output (no input/output buckets)");
        std::process::exit(2);
    }
    if cfg.threats && (cfg.input_buckets || cfg.output_buckets != 1 || cfg.qat) {
        eprintln!(
            "error: --threats is only supported for plain output without --input-buckets or --qat"
        );
        std::process::exit(2);
    }
    if cfg.compact_threats {
        if cfg.threats || cfg.input_buckets || cfg.output_buckets != 1 || cfg.qat {
            eprintln!(
                "error: --compact-threats cannot be combined with --threats, input buckets, output buckets or --qat"
            );
            std::process::exit(2);
        }
        if cfg.hidden != 128 {
            eprintln!("error: --compact-threats currently supports --hidden 128 only");
            std::process::exit(2);
        }
    }
    let files = collect_vf_files(&cfg.data);
    if files.is_empty() {
        eprintln!("error: no .vf shards found in '{}'", cfg.data);
        std::process::exit(1);
    }
    let total_bytes: u64 = files
        .iter()
        .filter_map(|f| fs::metadata(f).ok())
        .map(|m| m.len())
        .sum();
    // ~4 bytes per recorded position plus small per-game header overhead.
    let est_positions = (total_bytes / 4).max(1);
    // Default to roughly one pass over the recorded positions per superbatch.
    // (An earlier floor of 64 batches repeated a small replay window 10-15x
    // per superbatch, which overfit the network and made its eval noisy.)
    let bps = cfg.batches_per_superbatch.unwrap_or_else(|| {
        ((est_positions as f64 * f64::from(cfg.passes_per_sb) / cfg.batch_size as f64).round()
            as usize)
            .max(1)
    });
    let end_superbatch = cfg.superbatches;

    println!(
        "trainer: shards={} bytes={} est_positions={} batch_size={} batches_per_superbatch={} passes_per_sb={} superbatches={} hidden={} qat={} output_buckets={} filter_check={} filter_tactical={} max_eval={} min_pieces={} random_skip={} smart_skip={} aux_frac={} weight_contested={} loss={:?} init_from={}",
        files.len(),
        total_bytes,
        est_positions,
        cfg.batch_size,
        bps,
        cfg.passes_per_sb,
        end_superbatch,
        cfg.hidden,
        cfg.qat,
        cfg.output_buckets,
        cfg.filter_check,
        cfg.filter_tactical,
        cfg.max_eval,
        cfg.min_pieces,
        cfg.random_skip,
        cfg.smart_skip,
        cfg.aux_frac,
        cfg.weight_contested,
        cfg.loss.0,
        cfg.init_from.as_deref().unwrap_or("-")
    );

    let schedule = TrainingSchedule {
        net_id: cfg.net_id.clone(),
        eval_scale: SCALE as f32,
        steps: TrainingSteps {
            batch_size: cfg.batch_size,
            batches_per_superbatch: bps,
            start_superbatch: 1,
            end_superbatch,
        },
        wdl_scheduler: ConstantWDL { value: cfg.wdl },
        lr_scheduler: CosineDecayLR {
            initial_lr: cfg.lr,
            final_lr: cfg.lr * 0.03,
            final_superbatch: end_superbatch,
        },
        save_rate: cfg.save_rate.unwrap_or(end_superbatch).max(1),
    };

    let settings = LocalSettings {
        threads: cfg.threads,
        test_set: None,
        output_directory: &cfg.checkpoints,
        batch_queue_size: 64,
    };

    let filter = if cfg.smart_skip {
        let _ = SMART_SKIP_CFG.set(SmartSkipCfg {
            min_ply: cfg.min_ply,
            max_eval: cfg.max_eval,
            min_pieces: cfg.min_pieces,
            filter_check: cfg.filter_check,
            filter_tactical: cfg.filter_tactical,
            random_skip: cfg.random_skip,
            decided_accept: cfg.decided_accept,
            salt: 0x5EED_1234_ABCD_0001,
        });
        ViriFilter::Custom(smart_skip_keep)
    } else if cfg.aux_frac > 0.0 {
        let _ = AUX_FILTER_CFG.set(AuxFilterCfg {
            min_ply: cfg.min_ply,
            min_pieces: cfg.min_pieces,
            max_eval: cfg.max_eval,
            filter_check: cfg.filter_check,
            filter_tactical: cfg.filter_tactical,
            random_skip: cfg.random_skip,
            aux_frac: cfg.aux_frac,
            salt: 0xA5A5_1234_5678_9ABC,
        });
        ViriFilter::Custom(aux_filter)
    } else {
        let mut filter = Filter::default();
        filter.min_ply = cfg.min_ply;
        // Self-play experiments (see docs/RESULTS.md) showed that training only on
        // quiet, non-check positions is clearly better for pure eval distillation:
        // including tactical/check positions cost 15-70 Elo, so the defaults keep
        // them filtered out (overridable with --filter-check/--filter-tactical).
        filter.filter_check = cfg.filter_check;
        filter.filter_tactical = cfg.filter_tactical;
        filter.max_eval = cfg.max_eval;
        filter.min_pieces = cfg.min_pieces;
        if cfg.random_skip > 0.0 {
            filter.random_fen_skipping = true;
            filter.random_fen_skip_probability = f64::from(cfg.random_skip);
        }
        ViriFilter::Builtin(filter)
    };
    let _ = SF_LOSS_PARAMS.set((cfg.loss.1, cfg.loss.2));
    let _ = PRIORITY_WEIGHT.set((cfg.weight_contested, cfg.weight_sigma));
    let use_sf_loss = cfg.loss.0 == LossKind::Sf;
    let hidden = cfg.hidden;
    let qat = cfg.qat;

    let file_refs: Vec<&str> = files.iter().map(|s| s.as_str()).collect();
    let loader = ViriBinpackLoader::new_concat_multiple(
        &file_refs,
        cfg.buffer_mb,
        cfg.threads,
        filter,
    );

    if cfg.compact_threats {
        // 768 piece-square + 3,840 compact threat inputs.
        let mut trainer = ValueTrainerBuilder::default()
            .dual_perspective()
            .optimiser(AdamW)
            .inputs(Chess768CompactThreats)
            .seed(cfg.seed)
            .use_device(cfg.device)
            .datapoint_weight_function(priority_weight)
            .save_format(&[
                SavedFormat::id("l0w").round().quantise::<i16>(QA),
                SavedFormat::id("l0b").round().quantise::<i16>(QA),
                SavedFormat::id("l1w").round().quantise::<i16>(QB),
                SavedFormat::id("l1b").round().quantise::<i16>(QA * QB),
            ])
            .loss_fn(if use_sf_loss { loss_sf } else { loss_mse })
            .build(|builder, stm_inputs, ntm_inputs| {
                let l0 = builder.new_affine("l0", threats::COMPACT_TOTAL_INPUTS, hidden);
                let l1 = builder.new_affine("l1", 2 * hidden, 1);
                let stm_hidden = l0.forward(stm_inputs).screlu();
                let ntm_hidden = l0.forward(ntm_inputs).screlu();
                let hidden_layer = stm_hidden.concat(ntm_hidden);
                l1.forward(hidden_layer)
            });
        if let Some(path) = &cfg.init_from {
            println!("trainer: warming from checkpoint {path}");
            trainer.load_from_checkpoint(path);
        }
        trainer.run(&schedule, &settings, &loader);
    } else if cfg.threats {
        // 768 piece-square + 59,808 threat inputs (Stockfish FullThreats-style).
        let mut trainer = ValueTrainerBuilder::default()
            .dual_perspective()
            .optimiser(AdamW)
            .inputs(Chess768Threats)
            .seed(cfg.seed)
            .use_device(cfg.device)
            .datapoint_weight_function(priority_weight)
            .save_format(&[
                SavedFormat::id("l0w").round().quantise::<i16>(QA),
                SavedFormat::id("l0b").round().quantise::<i16>(QA),
                SavedFormat::id("l1w").round().quantise::<i16>(QB),
                SavedFormat::id("l1b").round().quantise::<i16>(QA * QB),
            ])
            .loss_fn(if use_sf_loss { loss_sf } else { loss_mse })
            .build(|builder, stm_inputs, ntm_inputs| {
                let l0 = builder.new_affine("l0", threats::TOTAL_INPUTS, hidden);
                let l1 = builder.new_affine("l1", 2 * hidden, 1);
                let stm_hidden = l0.forward(stm_inputs).screlu();
                let ntm_hidden = l0.forward(ntm_inputs).screlu();
                let hidden_layer = stm_hidden.concat(ntm_hidden);
                l1.forward(hidden_layer)
            });
        if let Some(path) = &cfg.init_from {
            println!("trainer: warming from checkpoint {path}");
            trainer.load_from_checkpoint(path);
        }
        trainer.run(&schedule, &settings, &loader);
    } else if cfg.input_buckets {
        // 10 king-bucket inputs (ChessBucketsMirrored) with factorised l0f
        // merged into l0w at export time, plus 8 material output buckets.
        let num_input_buckets = get_num_buckets(&INPUT_BUCKET_LAYOUT);
        let mut trainer = ValueTrainerBuilder::default()
            .dual_perspective()
            .optimiser(AdamW)
            .inputs(ChessBucketsMirrored::new(INPUT_BUCKET_LAYOUT))
            .output_buckets(MaterialCount::<OUTPUT_BUCKETS>)
            .seed(cfg.seed)
            .use_device(cfg.device)
            .datapoint_weight_function(priority_weight)
            .save_format(&[
                SavedFormat::id("l0w")
                    .transform(move |store, weights| {
                        let factoriser =
                            store.get("l0f").values.f32().repeat(num_input_buckets);
                        weights.into_iter().zip(factoriser).map(|(a, b)| a + b).collect()
                    })
                    .round()
                    .quantise::<i16>(QA),
                SavedFormat::id("l0b").round().quantise::<i16>(QA),
                SavedFormat::id("l1w").round().quantise::<i16>(QB).transpose(),
                SavedFormat::id("l1b").round().quantise::<i16>(QA * QB),
            ])
            .loss_fn(if use_sf_loss { loss_sf } else { loss_mse })
            .build(|builder, stm_inputs, ntm_inputs, output_buckets| {
                let l0f = builder.new_weights(
                    "l0f",
                    Shape::new(hidden, 768),
                    InitSettings::Zeroed,
                );
                let expanded_factoriser = l0f.repeat(num_input_buckets);
                let mut l0 = builder.new_affine("l0", 768 * num_input_buckets, hidden);
                l0.weights = l0.weights + expanded_factoriser;
                let l1 = builder.new_affine("l1", 2 * hidden, OUTPUT_BUCKETS);
                let stm_hidden = l0.forward(stm_inputs).screlu();
                let ntm_hidden = l0.forward(ntm_inputs).screlu();
                let hidden_layer = stm_hidden.concat(ntm_hidden);
                l1.forward(hidden_layer).select(output_buckets)
            });
        let stricter_clipping =
            AdamWParams { max_weight: 0.99, min_weight: -0.99, ..Default::default() };
        trainer.optimiser.set_params_for_weight("l0w", stricter_clipping);
        trainer.optimiser.set_params_for_weight("l0f", stricter_clipping);
        if let Some(path) = &cfg.init_from {
            println!("trainer: warming from checkpoint {path}");
            trainer.load_from_checkpoint(path);
        }
        trainer.run(&schedule, &settings, &loader);
    } else if cfg.output_buckets == OUTPUT_BUCKETS {
        let mut trainer = ValueTrainerBuilder::default()
            .dual_perspective()
            .optimiser(AdamW)
            .inputs(Chess768)
            .output_buckets(MaterialCount::<OUTPUT_BUCKETS>)
            .seed(cfg.seed)
            .use_device(cfg.device)
            .datapoint_weight_function(priority_weight)
            .save_format(&[
                SavedFormat::id("l0w").round().quantise::<i16>(QA),
                SavedFormat::id("l0b").round().quantise::<i16>(QA),
                SavedFormat::id("l1w").round().quantise::<i16>(QB).transpose(),
                SavedFormat::id("l1b").round().quantise::<i16>(QA * QB),
            ])
            .loss_fn(if use_sf_loss { loss_sf } else { loss_mse })
            .build(|builder, stm_inputs, ntm_inputs, output_buckets| {
                let l0 = builder.new_affine("l0", 768, hidden);
                let l1 = builder.new_affine("l1", 2 * hidden, OUTPUT_BUCKETS);
                let stm_hidden = l0.forward(stm_inputs).screlu();
                let ntm_hidden = l0.forward(ntm_inputs).screlu();
                let hidden_layer = stm_hidden.concat(ntm_hidden);
                l1.forward(hidden_layer).select(output_buckets)
            });
        if let Some(path) = &cfg.init_from {
            println!("trainer: warming from checkpoint {path}");
            trainer.load_from_checkpoint(path);
        }
        trainer.run(&schedule, &settings, &loader);
    } else {
        let mut trainer = ValueTrainerBuilder::default()
            .dual_perspective()
            .optimiser(AdamW)
            .inputs(Chess768)
            .seed(cfg.seed)
            .use_device(cfg.device)
            .datapoint_weight_function(priority_weight)
            .save_format(&[
                SavedFormat::id("l0w").round().quantise::<i16>(QA),
                SavedFormat::id("l0b").round().quantise::<i16>(QA),
                SavedFormat::id("l1w").round().quantise::<i16>(QB),
                SavedFormat::id("l1b").round().quantise::<i16>(QA * QB),
            ])
            .loss_fn(if use_sf_loss { loss_sf } else { loss_mse })
            .build(|builder, stm_inputs, ntm_inputs| {
                let mut l0 = builder.new_affine("l0", 768, hidden);
                let mut l1 = builder.new_affine("l1", 2 * hidden, 1);
                if qat {
                    // Fake-quantise weights/biases (straight-through estimator) so the
                    // forward pass matches the exported integer network.
                    l0.weights = l0.weights.faux_quantise(QA as f32, true);
                    l0.bias = l0.bias.faux_quantise(QA as f32, true);
                    l1.weights = l1
                        .weights
                        .clip_pass_through_grad(-2.0, 2.0)
                        .faux_quantise(QB as f32, true);
                    l1.bias = l1.bias.faux_quantise((QA * QB) as f32, true);
                }
                let stm_hidden = l0.forward(stm_inputs).screlu();
                let ntm_hidden = l0.forward(ntm_inputs).screlu();
                let hidden_layer = stm_hidden.concat(ntm_hidden);
                l1.forward(hidden_layer)
            });
        if let Some(path) = &cfg.init_from {
            println!("trainer: warming from checkpoint {path}");
            trainer.load_from_checkpoint(path);
        }
        trainer.run(&schedule, &settings, &loader);
    }

    let ckpt = Path::new(&cfg.checkpoints)
        .join(format!("{}-{}", cfg.net_id, end_superbatch))
        .join("quantised.bin");
    if let Some(parent) = Path::new(&cfg.out).parent() {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(parent);
        }
    }
    let expected_size = if cfg.compact_threats {
        NETWORK_SIZE_COMPACT_THREATS
    } else if cfg.threats {
        if cfg.hidden == 256 {
            NETWORK_SIZE_THREATS_LARGE
        } else {
            NETWORK_SIZE_THREATS
        }
    } else if cfg.hidden == 512 {
        NETWORK_SIZE_HUGE
    } else if cfg.hidden == 256 {
        NETWORK_SIZE_LARGE
    } else if cfg.input_buckets {
        NETWORK_SIZE_INPUT_BUCKETED
    } else if cfg.output_buckets == OUTPUT_BUCKETS {
        NETWORK_SIZE_BUCKETED
    } else {
        NETWORK_SIZE
    };
    match fs::copy(&ckpt, &cfg.out) {
        Ok(bytes) => println!(
            "exported {} ({bytes} bytes, expected {expected_size})",
            cfg.out
        ),
        Err(e) => {
            eprintln!("error: failed to copy quantised checkpoint {} -> {}: {e}", ckpt.display(), cfg.out);
            std::process::exit(1);
        }
    }
}

const PARITY_FENS: [&str; 14] = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1",
    "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 4 4",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P3/2NP1N2/PPPQ1PPP/R4RK1 w - - 0 10",
    "8/8/8/8/5k2/8/5K2/6R1 w - - 0 1",
    "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1",
    "8/8/8/3pP3/8/8/8/K6k w - d6 0 1",
    "r1bq1rk1/pp2ppbp/2np1np1/8/2BNP3/2N1BP2/PPPQ2PP/R3K2R w KQ - 1 10",
    "2r2rk1/pp1b1ppp/1q2pn2/3p4/3P4/2NBBN2/PPQ2PPP/2R2RK1 w - - 4 16",
    "8/P7/8/8/8/8/8/k6K w - - 0 1",
];

fn run_parity(args: &[String]) {
    let mut checkpoint: Option<String> = None;
    let mut net_path: Option<String> = None;
    let mut extra_fens: Vec<String> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--net" => {
                i += 1;
                net_path = args.get(i).cloned();
            }
            "--fen" => {
                i += 1;
                if let Some(fen) = args.get(i) {
                    extra_fens.push(fen.clone());
                }
            }
            "--help" | "-h" => {
                usage();
                return;
            }
            other if !other.starts_with("--") && checkpoint.is_none() => {
                checkpoint = Some(other.to_string());
            }
            other => {
                eprintln!("unknown parity argument: {other}");
                std::process::exit(2);
            }
        }
        i += 1;
    }
    let checkpoint = checkpoint.unwrap_or_else(|| {
        eprintln!("usage: trainer parity <checkpoint_dir> [--net quantised.bin]");
        std::process::exit(2);
    });
    let net_file = net_path.unwrap_or_else(|| Path::new(&checkpoint).join("quantised.bin").to_string_lossy().into_owned());
    let net = match Network::from_file(&net_file) {
        Ok(n) => n,
        Err(e) => {
            eprintln!("error loading quantised net '{net_file}': {e}");
            std::process::exit(1);
        }
    };
    let hidden = net.hidden_size();

    if net.compact_threats() {
        let mut trainer = ValueTrainerBuilder::default()
            .dual_perspective()
            .optimiser(AdamW)
            .inputs(Chess768CompactThreats)
            .save_format(&[
                SavedFormat::id("l0w").round().quantise::<i16>(QA),
                SavedFormat::id("l0b").round().quantise::<i16>(QA),
                SavedFormat::id("l1w").round().quantise::<i16>(QB),
                SavedFormat::id("l1b").round().quantise::<i16>(QA * QB),
            ])
            .loss_fn(|output, target| output.sigmoid().squared_error(target))
            .build(|builder, stm_inputs, ntm_inputs| {
                let l0 = builder.new_affine("l0", threats::COMPACT_TOTAL_INPUTS, hidden);
                let l1 = builder.new_affine("l1", 2 * hidden, 1);
                let stm_hidden = l0.forward(stm_inputs).screlu();
                let ntm_hidden = l0.forward(ntm_inputs).screlu();
                let hidden_layer = stm_hidden.concat(ntm_hidden);
                l1.forward(hidden_layer)
            });
        trainer.load_from_checkpoint(&checkpoint);
        report_parity(&net, &extra_fens, |fen| trainer.eval(fen) * SCALE as f32);
    } else if net.has_threats() {
        let mut trainer = ValueTrainerBuilder::default()
            .dual_perspective()
            .optimiser(AdamW)
            .inputs(Chess768Threats)
            .save_format(&[
                SavedFormat::id("l0w").round().quantise::<i16>(QA),
                SavedFormat::id("l0b").round().quantise::<i16>(QA),
                SavedFormat::id("l1w").round().quantise::<i16>(QB),
                SavedFormat::id("l1b").round().quantise::<i16>(QA * QB),
            ])
            .loss_fn(|output, target| output.sigmoid().squared_error(target))
            .build(|builder, stm_inputs, ntm_inputs| {
                let l0 = builder.new_affine("l0", threats::TOTAL_INPUTS, hidden);
                let l1 = builder.new_affine("l1", 2 * hidden, 1);
                let stm_hidden = l0.forward(stm_inputs).screlu();
                let ntm_hidden = l0.forward(ntm_inputs).screlu();
                let hidden_layer = stm_hidden.concat(ntm_hidden);
                l1.forward(hidden_layer)
            });
        trainer.load_from_checkpoint(&checkpoint);
        report_parity(&net, &extra_fens, |fen| trainer.eval(fen) * SCALE as f32);
    } else if net.has_input_buckets() {
        let num_input_buckets = get_num_buckets(&INPUT_BUCKET_LAYOUT);
        let mut trainer = ValueTrainerBuilder::default()
            .dual_perspective()
            .optimiser(AdamW)
            .inputs(ChessBucketsMirrored::new(INPUT_BUCKET_LAYOUT))
            .output_buckets(MaterialCount::<OUTPUT_BUCKETS>)
            .save_format(&[
                SavedFormat::id("l0w")
                    .transform(move |store, weights| {
                        let factoriser =
                            store.get("l0f").values.f32().repeat(num_input_buckets);
                        weights.into_iter().zip(factoriser).map(|(a, b)| a + b).collect()
                    })
                    .round()
                    .quantise::<i16>(QA),
                SavedFormat::id("l0b").round().quantise::<i16>(QA),
                SavedFormat::id("l1w").round().quantise::<i16>(QB).transpose(),
                SavedFormat::id("l1b").round().quantise::<i16>(QA * QB),
            ])
            .loss_fn(|output, target| output.sigmoid().squared_error(target))
            .build(|builder, stm_inputs, ntm_inputs, output_buckets| {
                let l0f = builder.new_weights(
                    "l0f",
                    Shape::new(hidden, 768),
                    InitSettings::Zeroed,
                );
                let expanded_factoriser = l0f.repeat(num_input_buckets);
                let mut l0 = builder.new_affine("l0", 768 * num_input_buckets, hidden);
                l0.weights = l0.weights + expanded_factoriser;
                let l1 = builder.new_affine("l1", 2 * hidden, OUTPUT_BUCKETS);
                let stm_hidden = l0.forward(stm_inputs).screlu();
                let ntm_hidden = l0.forward(ntm_inputs).screlu();
                let hidden_layer = stm_hidden.concat(ntm_hidden);
                l1.forward(hidden_layer).select(output_buckets)
            });
        trainer.load_from_checkpoint(&checkpoint);
        report_parity(&net, &extra_fens, |fen| trainer.eval(fen) * SCALE as f32);
    } else if net.output_buckets() == OUTPUT_BUCKETS {
        let mut trainer = ValueTrainerBuilder::default()
            .dual_perspective()
            .optimiser(AdamW)
            .inputs(Chess768)
            .output_buckets(MaterialCount::<OUTPUT_BUCKETS>)
            .save_format(&[
                SavedFormat::id("l0w").round().quantise::<i16>(QA),
                SavedFormat::id("l0b").round().quantise::<i16>(QA),
                SavedFormat::id("l1w").round().quantise::<i16>(QB).transpose(),
                SavedFormat::id("l1b").round().quantise::<i16>(QA * QB),
            ])
            .loss_fn(|output, target| output.sigmoid().squared_error(target))
            .build(|builder, stm_inputs, ntm_inputs, output_buckets| {
                let l0 = builder.new_affine("l0", 768, hidden);
                let l1 = builder.new_affine("l1", 2 * hidden, OUTPUT_BUCKETS);
                let stm_hidden = l0.forward(stm_inputs).screlu();
                let ntm_hidden = l0.forward(ntm_inputs).screlu();
                let hidden_layer = stm_hidden.concat(ntm_hidden);
                l1.forward(hidden_layer).select(output_buckets)
            });
        trainer.load_from_checkpoint(&checkpoint);
        report_parity(&net, &extra_fens, |fen| trainer.eval(fen) * SCALE as f32);
    } else {
        let mut trainer = ValueTrainerBuilder::default()
            .dual_perspective()
            .optimiser(AdamW)
            .inputs(Chess768)
            .save_format(&[
                SavedFormat::id("l0w").round().quantise::<i16>(QA),
                SavedFormat::id("l0b").round().quantise::<i16>(QA),
                SavedFormat::id("l1w").round().quantise::<i16>(QB),
                SavedFormat::id("l1b").round().quantise::<i16>(QA * QB),
            ])
            .loss_fn(|output, target| output.sigmoid().squared_error(target))
            .build(|builder, stm_inputs, ntm_inputs| {
                let l0 = builder.new_affine("l0", 768, hidden);
                let l1 = builder.new_affine("l1", 2 * hidden, 1);
                let stm_hidden = l0.forward(stm_inputs).screlu();
                let ntm_hidden = l0.forward(ntm_inputs).screlu();
                let hidden_layer = stm_hidden.concat(ntm_hidden);
                l1.forward(hidden_layer)
            });
        trainer.load_from_checkpoint(&checkpoint);
        report_parity(&net, &extra_fens, |fen| trainer.eval(fen) * SCALE as f32);
    }
}

fn report_parity(net: &Network, extra_fens: &[String], mut eval_cp: impl FnMut(&str) -> f32) {
    let mut max_diff = 0f32;
    let mut sum_abs = 0f32;
    let mut fens: Vec<&str> = PARITY_FENS.to_vec();
    fens.extend(extra_fens.iter().map(|s| s.as_str()));
    for (idx, fen) in fens.iter().enumerate() {
        let trainer_cp = eval_cp(fen);
        let board: Board = fen.parse().expect("valid parity FEN");
        let engine_cp = engine::nnue::reference_eval(net, &board) as f32;
        let diff = (engine_cp - trainer_cp).abs();
        max_diff = max_diff.max(diff);
        sum_abs += diff;
        println!(
            "parity[{idx:02}] engine={engine_cp:8.2} trainer={trainer_cp:8.2} abs_diff={diff:6.2} fen={fen}"
        );
    }
    let mean_diff = sum_abs / fens.len() as f32;
    println!(
        "parity summary: samples={} max_abs_diff_cp={max_diff:.2} mean_abs_diff_cp={mean_diff:.2} buckets={}",
        fens.len(),
        net.output_buckets()
    );
    // Quantization of l0/l1 weights to i16 introduces small rounding differences.
    let tolerance_cp = 50.0f32;
    if max_diff > tolerance_cp {
        eprintln!("PARITY FAILED: max diff {max_diff:.2} cp exceeds tolerance {tolerance_cp} cp");
        std::process::exit(1);
    }
    println!("PARITY OK (tolerance {tolerance_cp} cp)");
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(|s| s.as_str()) == Some("parity") {
        run_parity(&args[1..]);
    } else if args.iter().any(|a| a == "--help" || a == "-h") {
        usage();
    } else {
        run_train(&args);
    }
}
