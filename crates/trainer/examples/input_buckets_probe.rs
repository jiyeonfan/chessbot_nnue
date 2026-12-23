//! Exploration probe for bullet's input/output bucket progression features.
//!
//! Trains a small `ChessBucketsMirrored` (10 king buckets, factorised input
//! weights) + `MaterialCount::<8>` output-head network on the rolling replay
//! window and writes the quantised export to `nets/input10_test.bin`. The
//! current engine only implements the plain and 8-output-bucket architectures,
//! so this probe exists to measure export size/training plumbing before any
//! engine support is considered.

use std::fs;
use std::path::Path;

use bullet_lib::{
    game::{
        inputs::{get_num_buckets, ChessBucketsMirrored},
        outputs::MaterialCount,
    },
    nn::{
        optimiser::{AdamW, AdamWParams},
        InitSettings, Shape,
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

const HIDDEN_SIZE: usize = 128;
const SCALE: i32 = 400;
const QA: i16 = 255;
const QB: i16 = 64;
const NUM_OUTPUT_BUCKETS: usize = 8;

#[rustfmt::skip]
const BUCKET_LAYOUT: [usize; 32] = [
    0, 1, 2, 3,
    4, 4, 5, 5,
    6, 6, 6, 6,
    7, 7, 7, 7,
    8, 8, 8, 8,
    8, 8, 8, 8,
    9, 9, 9, 9,
    9, 9, 9, 9,
];

fn main() {
    let data = std::env::args().nth(1).unwrap_or_else(|| "data/replay".to_string());
    let out = std::env::args().nth(2).unwrap_or_else(|| "nets/input10_test.bin".to_string());
    let checkpoints = "checkpoints_input10";

    let mut files: Vec<String> = fs::read_dir(&data)
        .expect("read replay directory")
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("vf"))
        .map(|p| p.to_string_lossy().into_owned())
        .collect();
    files.sort();
    assert!(!files.is_empty(), "no .vf shards in {data}");
    let refs: Vec<&str> = files.iter().map(|s| s.as_str()).collect();

    let num_input_buckets = get_num_buckets(&BUCKET_LAYOUT);
    let mut trainer = ValueTrainerBuilder::default()
        .dual_perspective()
        .optimiser(AdamW)
        .inputs(ChessBucketsMirrored::new(BUCKET_LAYOUT))
        .output_buckets(MaterialCount::<NUM_OUTPUT_BUCKETS>)
        .seed(1001)
        .use_device(0)
        .save_format(&[
            SavedFormat::id("l0w")
                .transform(move |store, weights| {
                    let factoriser = store.get("l0f").values.f32().repeat(num_input_buckets);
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
                Shape::new(HIDDEN_SIZE, 768),
                InitSettings::Zeroed,
            );
            let expanded_factoriser = l0f.repeat(num_input_buckets);
            let mut l0 = builder.new_affine("l0", 768 * num_input_buckets, HIDDEN_SIZE);
            l0.weights = l0.weights + expanded_factoriser;
            let l1 = builder.new_affine("l1", 2 * HIDDEN_SIZE, NUM_OUTPUT_BUCKETS);
            let stm_hidden = l0.forward(stm_inputs).screlu();
            let ntm_hidden = l0.forward(ntm_inputs).screlu();
            let hidden_layer = stm_hidden.concat(ntm_hidden);
            l1.forward(hidden_layer).select(output_buckets)
        });
    let stricter_clipping =
        AdamWParams { max_weight: 0.99, min_weight: -0.99, ..Default::default() };
    trainer.optimiser.set_params_for_weight("l0w", stricter_clipping);
    trainer.optimiser.set_params_for_weight("l0f", stricter_clipping);

    let superbatches = 2;
    let schedule = TrainingSchedule {
        net_id: "in10".to_string(),
        eval_scale: SCALE as f32,
        steps: TrainingSteps {
            batch_size: 16_384,
            batches_per_superbatch: 64,
            start_superbatch: 1,
            end_superbatch: superbatches,
        },
        wdl_scheduler: ConstantWDL { value: 0.75 },
        lr_scheduler: CosineDecayLR {
            initial_lr: 0.001,
            final_lr: 0.001 * 0.03,
            final_superbatch: superbatches,
        },
        save_rate: superbatches,
    };
    let settings = LocalSettings {
        threads: 4,
        test_set: None,
        output_directory: checkpoints,
        batch_queue_size: 64,
    };
    let mut filter = Filter::default();
    filter.min_ply = 16;
    filter.filter_check = true;
    filter.filter_tactical = true;
    let loader = ViriBinpackLoader::new_concat_multiple(
        &refs,
        256,
        4,
        ViriFilter::Builtin(filter),
    );
    trainer.run(&schedule, &settings, &loader);

    let ckpt = Path::new(checkpoints).join("in10-2").join("quantised.bin");
    if let Some(parent) = Path::new(&out).parent() {
        let _ = fs::create_dir_all(parent);
    }
    let bytes = fs::copy(&ckpt, &out).expect("copy quantised net");
    println!(
        "input10 probe exported {} ({bytes} bytes), input_buckets={num_input_buckets}",
        out
    );
}
