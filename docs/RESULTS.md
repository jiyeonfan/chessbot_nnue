# Benchmark & Verification Results

Host: Intel Core i5-10400 (6C/12T, AVX2/POPCNT/BMI2), 16 GB DDR4 (WSL2 cap ~7.8 GB),
NVIDIA RTX 3050 8 GB (Ampere, SM 8.6). Repo lives on WSL2 ext4 at `/home/angelo/chessbot`.

Toolchain: `rustc 1.100.1`, `cargo 1.100.1`, CUDA Toolkit 12.4 (`nvcc`), fastchess
`alpha 1.8.3 20261221-ae8f4a8`. Opening book: `UHO_Lichess_4852_v1.epd`
(`data/book.epd`, 2,632,036 positions).

## Milestone 1 — Engine / Perft / Compliance / Baseline NPS

- `cargo test --release -p engine`: all 7 perft positions pass
  (startpos, kiwipete, position 3–6, promotions/castling, en passant/pins), plus
  eval, TT, search, NNUE layout/incremental tests.
- `./fastchess --compliance ./target/release/engine`: passed all steps with zero errors.
- Baseline NPS (handcrafted PST eval, single thread, `target-cpu=native`, 64 MB TT):

  | Position | Depth | Nodes | Time | NPS |
  |---|---|---:|---:|---:|
  | Startpos | 12 | 825,216,585 | 171,803 ms | **4,803,272** |

  (`./target/release/engine bench 12`)

## Milestone 2 — Datagen Throughput (6 vs 12 threads)

Command (same seed, 600 games, soft node limit 5,000 ±25%, handcrafted eval):

```bash
./target/release/datagen --threads 6  --games 600 --nodes 5000 --out data/bench6.vf  --book data/book.epd --seed 11
./target/release/datagen --threads 12 --games 600 --nodes 5000 --out data/bench12.vf --book data/book.epd --seed 11
```

| Threads | Games | Positions | Nodes | Wall time | Positions/s | Games/s | W/D/L |
|---:|---:|---:|---:|---:|---:|---:|---|
| 6 | 600 | 63,836 | 813,398,510 | 32,921 ms | 1,939 | 18.23 | 257/81/262 |
| 12 | 600 | 65,279 | 831,109,216 | 25,312 ms | **2,578** | **23.70** | 258/83/259 |

On this i5-10400 workload 12 SMT threads are ~33% faster than 6 threads. Each
thread writes its own `BufWriter`-buffered `.vf` shard
(`gen-<N>-seed<S>-t0.vf`, …) in `data/replay/`; no locks are taken in the game
loop. `datagen` unit tests verify move conversion (castling/EP/promotions) and
viriformat round-trip/legality.

## Milestone 3 — NNUE Trainer & Parity

- Trainer architecture: `(768 -> 128) x 2 -> 1` dual-perspective SCReLU,
  `SCALE=400`, `QA=255`, `QB=64`, AdamW + WDL blend, `ViriBinpackLoader` with
  minimal/tactical/check filtering, `CosineDecayLR`. Trains on CUDA device
  `NVIDIA GeForce RTX 3050 (sm_86)` without OOM; exports 197,440-byte
  `quantised.bin`.
- Parity command: `./target/release/trainer parity <checkpoint_dir> --net <net>`
  compares bullet float eval (`trainer.eval(fen) * SCALE`) with engine quantized
  inference on 14 FENs (startpos, en passant, castling, promotions, middlegames,
  endgames).
  - Sample checkpoint result: `max_abs_diff_cp=8.06`, `mean_abs_diff_cp=2.14`,
    tolerance 50 cp (`PARITY OK`).
  - Harness runs this parity gate on every trained candidate before SPRT.
- Engine `EvalFile` loads any quantized `.bin` at runtime; `Hash` and `Threads`
  are exposed as UCI options (Threads option accepted/stored, search currently
  single-threaded). `crates/engine/examples/eval.rs` is a debugging helper for
  evaluating FENs with or without a net.

## Milestone 4 — Automated Gating Loop (`harness.sh`)

`./harness.sh` performs: build → datagen with incumbent (or PST for gen 1) →
rolling replay-window prune (`HARNESS_MAX_SHARDS`, `HARNESS_MAX_DATA_MB`) →
train `nets/candidate.bin` → parity gate → `fastchess` SPRT over `data/book.epd`
→ promote to `nets/incumbent.bin` (archiving the old incumbent) only when
`H1 was accepted`, otherwise discard the candidate and continue. SPRT bounds
start at `[0, 15]` and automatically tighten to `[0, 5]` after 3 promotions
(`HARNESS_SPRT_ELO1` overrides); state is persisted in `logs/harness_state.env`.

Verified runs:

- Smoke iteration in isolated dirs (`scripts/harness_smoke.sh`, 120 games @ 1200
  nodes, 1 superbatch, 60 SPRT rounds @ 800 nodes): completed autonomously in
  11 s, trained/exported/parity-checked candidate, ran 94 games and logged
  `SPRT ([0.00, 15.00]) completed - H0 was accepted`, discarded candidate.
- Default iteration (`./harness.sh`, 600 games @ 6500 nodes, 4 superbatches,
  200 SPRT rounds @ 5000 nodes): completed autonomously in 53 s and logged
  `SPRT ([0.00, 15.00]) completed - H0 was accepted` (candidate discarded).
  Logs are in `logs/gen-1.log` and `logs/sprt-gen-1.log` with PGN
  `logs/sprt-gen-1.pgn`.

Note on Generation 1 strength: a 600-game shard is only ~65k positions, far
below the roadmap's own scaling threshold (~1M positions per hidden neuron).
With 256 optimizer steps the starter net overfits noisy low-depth WDL/eval
targets and loses to the handcrafted baseline; SPRT correctly rejects it. The
replay window is designed to grow across generations until enough positions
exist for the policy to promote.

## Milestone 5 — Scaling & Optimizations

Recorded in this file as experiments complete (pext, search improvements,
bucket/architecture scaling decisions).
