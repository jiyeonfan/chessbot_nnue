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
    game::{inputs::Chess768, outputs::MaterialCount},
    nn::optimiser::AdamW,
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
use engine::nnue::{Network, OUTPUT_BUCKETS, NETWORK_SIZE, NETWORK_SIZE_BUCKETED};

const HIDDEN_SIZE: usize = 128;
const SCALE: i32 = 400;
const QA: i16 = 255;
const QB: i16 = 64;

fn usage() {
    println!(
        "trainer - bullet_lib CUDA NNUE trainer\n\
         \n\
         Train mode:\n\
           --data PATH             .vf shard or directory of shards (default data/)\n\
           --out PATH              exported quantised network (default nets/candidate.bin)\n\
           --superbatches N        number of superbatches (default 16)\n\
           --batches-per-superbatch N  default: auto (~1 pass over data per superbatch)\n\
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
           --output-buckets N      output head architecture: 1 (plain) or 8 (MaterialCount::<8>) (default 1)\n\
         \n\
         Parity mode:\n\
           trainer parity <checkpoint_dir> [--net quantised.bin]\n\
           (architecture is auto-detected from the quantized net size)\n\
         \n\
         --help"
    );
}

struct TrainArgs {
    data: String,
    out: String,
    superbatches: usize,
    batches_per_superbatch: Option<usize>,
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
    output_buckets: usize,
}

impl Default for TrainArgs {
    fn default() -> Self {
        Self {
            data: "data/".to_string(),
            out: "nets/candidate.bin".to_string(),
            superbatches: 16,
            batches_per_superbatch: None,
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
            output_buckets: 1,
        }
    }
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
            "--output-buckets" => cfg.output_buckets = next().parse().unwrap_or(1),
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
    let bps = cfg
        .batches_per_superbatch
        .unwrap_or_else(|| (est_positions as usize / cfg.batch_size).max(1));
    let end_superbatch = cfg.superbatches;

    println!(
        "trainer: shards={} bytes={} est_positions={} batch_size={} batches_per_superbatch={} superbatches={} output_buckets={}",
        files.len(),
        total_bytes,
        est_positions,
        cfg.batch_size,
        bps,
        end_superbatch,
        cfg.output_buckets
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
        save_rate: end_superbatch.max(1),
    };

    let settings = LocalSettings {
        threads: cfg.threads,
        test_set: None,
        output_directory: &cfg.checkpoints,
        batch_queue_size: 64,
    };

    let mut filter = Filter::default();
    filter.min_ply = cfg.min_ply;
    // Retrievability/tactical filtering: skip checks and tactical moves (captures, promotions).
    filter.filter_check = true;
    filter.filter_tactical = true;
    let filter = ViriFilter::Builtin(filter);

    let file_refs: Vec<&str> = files.iter().map(|s| s.as_str()).collect();
    let loader = ViriBinpackLoader::new_concat_multiple(
        &file_refs,
        cfg.buffer_mb,
        cfg.threads,
        filter,
    );

    if cfg.output_buckets == OUTPUT_BUCKETS {
        let mut trainer = ValueTrainerBuilder::default()
            .dual_perspective()
            .optimiser(AdamW)
            .inputs(Chess768)
            .output_buckets(MaterialCount::<OUTPUT_BUCKETS>)
            .seed(cfg.seed)
            .use_device(cfg.device)
            .save_format(&[
                SavedFormat::id("l0w").round().quantise::<i16>(QA),
                SavedFormat::id("l0b").round().quantise::<i16>(QA),
                SavedFormat::id("l1w").round().quantise::<i16>(QB).transpose(),
                SavedFormat::id("l1b").round().quantise::<i16>(QA * QB),
            ])
            .loss_fn(|output, target| output.sigmoid().squared_error(target))
            .build(|builder, stm_inputs, ntm_inputs, output_buckets| {
                let l0 = builder.new_affine("l0", 768, HIDDEN_SIZE);
                let l1 = builder.new_affine("l1", 2 * HIDDEN_SIZE, OUTPUT_BUCKETS);
                let stm_hidden = l0.forward(stm_inputs).screlu();
                let ntm_hidden = l0.forward(ntm_inputs).screlu();
                let hidden_layer = stm_hidden.concat(ntm_hidden);
                l1.forward(hidden_layer).select(output_buckets)
            });
        trainer.run(&schedule, &settings, &loader);
    } else {
        let mut trainer = ValueTrainerBuilder::default()
            .dual_perspective()
            .optimiser(AdamW)
            .inputs(Chess768)
            .seed(cfg.seed)
            .use_device(cfg.device)
            .save_format(&[
                SavedFormat::id("l0w").round().quantise::<i16>(QA),
                SavedFormat::id("l0b").round().quantise::<i16>(QA),
                SavedFormat::id("l1w").round().quantise::<i16>(QB),
                SavedFormat::id("l1b").round().quantise::<i16>(QA * QB),
            ])
            .loss_fn(|output, target| output.sigmoid().squared_error(target))
            .build(|builder, stm_inputs, ntm_inputs| {
                let l0 = builder.new_affine("l0", 768, HIDDEN_SIZE);
                let l1 = builder.new_affine("l1", 2 * HIDDEN_SIZE, 1);
                let stm_hidden = l0.forward(stm_inputs).screlu();
                let ntm_hidden = l0.forward(ntm_inputs).screlu();
                let hidden_layer = stm_hidden.concat(ntm_hidden);
                l1.forward(hidden_layer)
            });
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
    let expected_size = if cfg.output_buckets == OUTPUT_BUCKETS {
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
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--net" => {
                i += 1;
                net_path = args.get(i).cloned();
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

    if net.output_buckets() == OUTPUT_BUCKETS {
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
                let l0 = builder.new_affine("l0", 768, HIDDEN_SIZE);
                let l1 = builder.new_affine("l1", 2 * HIDDEN_SIZE, OUTPUT_BUCKETS);
                let stm_hidden = l0.forward(stm_inputs).screlu();
                let ntm_hidden = l0.forward(ntm_inputs).screlu();
                let hidden_layer = stm_hidden.concat(ntm_hidden);
                l1.forward(hidden_layer).select(output_buckets)
            });
        trainer.load_from_checkpoint(&checkpoint);
        report_parity(&net, |fen| trainer.eval(fen) * SCALE as f32);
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
                let l0 = builder.new_affine("l0", 768, HIDDEN_SIZE);
                let l1 = builder.new_affine("l1", 2 * HIDDEN_SIZE, 1);
                let stm_hidden = l0.forward(stm_inputs).screlu();
                let ntm_hidden = l0.forward(ntm_inputs).screlu();
                let hidden_layer = stm_hidden.concat(ntm_hidden);
                l1.forward(hidden_layer)
            });
        trainer.load_from_checkpoint(&checkpoint);
        report_parity(&net, |fen| trainer.eval(fen) * SCALE as f32);
    }
}

fn report_parity(net: &Network, mut eval_cp: impl FnMut(&str) -> f32) {
    let mut max_diff = 0f32;
    let mut sum_abs = 0f32;
    for (idx, fen) in PARITY_FENS.iter().enumerate() {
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
    let mean_diff = sum_abs / PARITY_FENS.len() as f32;
    println!(
        "parity summary: samples={} max_abs_diff_cp={max_diff:.2} mean_abs_diff_cp={mean_diff:.2} buckets={}",
        PARITY_FENS.len(),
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
