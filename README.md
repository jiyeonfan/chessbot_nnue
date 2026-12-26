# chessbot

A lightweight, self-contained **alpha-beta + NNUE** chess engine and autonomous
self-play training harness written in Rust. It runs end-to-end on a single
desktop workstation: self-play datagen → rolling replay window → CUDA NNUE
training → parity verification → `fastchess` SPRT gating → promotion.

Current status: milestones M0–M6 are complete; the harness has run through
generation 58 (12 promotions). After the gen-51 plateau (~2100–2150 Elo),
gens 52–57 adopted H=256 nets, horizontal-mirror datagen, SWA, max_eval 1000
and Syzygy tablebases, but candidates stayed flat (gen 56 +2.3 ± 7.6, gen 57
−10.0 ± 7.5 vs incumbent). Gen 58 — tiered deep/cheap datagen, aux
tactical/high-eval subset, priority entry weights, 2× passes/superbatch,
warm start, learned move-ordering policy, DTZ tablebase scoring and tuned
LMP/RFP search parameters — **beat the incumbent by +33.03 ± 13.04 Elo**
(1,994 games, SPRT H1 accepted) and was promoted. Gen 59 is next.

## Current state

| Item | Value |
|---|---|
| Incumbent network | `nets/incumbent.bin` (gen-58, plain `(768 -> 256)x2 -> 1`, 394,816 bytes, SWA of last 2 checkpoints) |
| Incumbent SHA-256 | `7ac99fae4227b689fa5491f16cf67ee527798eadbe54f90331b059f001ea966b` |
| Harness state | `NEXT_GEN=59`, `PROMOTIONS=12`, `LAST_GEN=58` (`logs/harness_state.env`) |
| Replay window | up to 576 shards / 1,024 MB (~22.7M positions after gen-58; target ~70M trainable once full) |
| SPRT bounds | `[0, 15]` for the first 3 promotions, then `[0, 5]` (currently `[0, 5]`); 3,000-round cap (6,000 games max, ~±8 Elo) |
| Next run | `./auto_harness.sh -auto` (trains and gates from gen-59) |

Generation history (`logs/sprt-gen-*.log`):

| Gen | Candidate vs | Result | SPRT | Outcome |
|---:|---|---|---|---|
| 1 | PST | 0W/0D/94L | rejected | tiny 65k-position shard, bad WDL blend |
| 2 | PST | 49.31% | `-4.8 ±22.5` Elo | rejected at 800-game cap |
| 3 | PST | 62.50% | `+88.7 ±40.1` Elo | **promoted** (H1 at 308 games) |
| 4 | NNUE gen-3 | 55.56% | `+38.8 ±23.2` Elo | **promoted** (H1 at 666 games) |
| 5 | NNUE gen-4 | 62.41% | `+88.1 ±37.5` Elo | **promoted** (H1 at 278 games) |
| 6 | NNUE gen-5 | 53.62% | `+25.2 ±20.7` Elo | rejected at 800-game cap (tightened `[0,5]`) |
| 7 | NNUE gen-5 | 56.44% | `+45.0 ±20.8` Elo | rejected at 800-game cap (LLR 1.61) |
| 8 | NNUE gen-5 | 56.81% | `+47.6 ±21.3` Elo | rejected at 800-game cap (LLR 1.68) |
| 9 | NNUE gen-5 | 58.56% | `+60.1 ±22.5` Elo | rejected at 800-game cap (LLR 2.03) |
| 10 | NNUE gen-5 | 60.12% | `+71.3 ±21.7` Elo | rejected at 800-game cap (LLR 2.49) |
| 11 | NNUE gen-5 | 60.69% | `+75.4 ±22.2` Elo | rejected at 800-game cap (LLR 2.57) |
| 12 | NNUE gen-5 | 62.12% | `+86.0 ±22.3` Elo | rejected at 800-game cap (LLR 2.89) |
| 13 | NNUE gen-5 | 58.94% | `+62.8 ±21.5` Elo | rejected at 800-game cap (LLR 2.20) |
| 14 | NNUE gen-5 | 58.17% | `+57.3 ±18.0` Elo | **promoted** (H1 at 1,194 games, LLR 2.95) |

Gens 6–13 all scored positively against the gen-5 incumbent but were rejected
because the `[0, 5]` SPRT bound needs ~1,200–1,500 games to certify a +60 Elo
edge; the cap was raised to 1,200 rounds (2,400 games) for gen-14 onward, and
gen 14 promoted on the first attempt. Gens 15–55 added promotions at gens 15,
17, 18, 21, 27, 35 and 51 (11 total). From gen 36 the eval loop converged to
a self-distillation fixed point (mean candidate gain dropped from +21 to
+5.6 Elo; gen-51 was a noise-tail promotion and subsequent candidates scored
−24.5, −22.3, −11.9, +3.5, +3.5 against it); gen 55 was rejected at H0 after
2,344 games (`−24.5 ± 12.2` Elo), gen 56 at the 6,000-game cap
(`+2.3 ± 7.6`), and gen 57 at H0 after 4,378 games (`−10.0 ± 7.5`). Gen 58
promoted on the first attempt (`+33.03 ± 13.04` Elo at 1,994 games, LLR 2.97).
See `docs/RESULTS.md` ("Plateau diagnosis" and "Experiments: datagen CPU
allocation, data quality, trainer options, search tuning") for the evidence
and the search v2 / trainer / datagen updates.

Full benchmarks, experiments, and diagnostics are in
[`docs/RESULTS.md`](docs/RESULTS.md); the milestone roadmap and scaling notes
are in [`plan.md`](plan.md); development conventions are in [`agents.md`](agents.md).

## Architecture

```text
chessbot/
├── .cargo/config.toml      # target-cpu=native, CUDA_PATH
├── Cargo.toml              # workspace: engine, datagen, trainer
├── crates/
│   ├── engine/             # cozy-chess board, alpha-beta search, NNUE inference, UCI
│   ├── datagen/            # multithreaded self-play -> viriformat (.vf) shards
│   └── trainer/            # bullet_lib CUDA trainer (.vf -> quantized .bin)
├── harness.sh              # datagen -> prune -> train -> parity -> SPRT -> promote
├── auto_harness.sh         # run harness.sh N times (-10) or forever (-auto)
├── h2h.sh                  # local engine vs Stockfish Elo ladder (YAML config)
├── h2h.yaml                # head-to-head ladder/match configuration
├── scripts/                # setup, benchmark, experiment, smoke-test, and h2h helpers
├── docs/RESULTS.md         # benchmark and experiment log
├── docs/H2H.md             # head-to-head harness plan/usage/config reference
├── data/                   # ignored: replay shards, book.epd
├── nets/                   # ignored: incumbent.bin, candidate.bin, archive/
├── checkpoints/            # ignored: bullet checkpoints
└── logs/                   # ignored: harness logs, PGNs, state file
```

- **Engine** (`crates/engine`): `cozy-chess` move generation (fancy magics by
  default, optional BMI2 `pext`), iterative-deepening alpha-beta search with
  TT, quiescence (SEE + delta pruning), PVS, aspiration windows, log-LMR,
  late-move/futility pruning, NMP, RFP, check extensions, killers, history and
  countermove ordering, plus a handcrafted PST bootstrap eval and quantized
  NNUE inference. NNUE is `(768 -> 128) x 2 -> 1` dual-perspective SCReLU
  (`SCALE=400`, `QA=255`, `QB=64`), with an incremental accumulator stack
  verified against reference evaluation at every search node. Three export
  architectures are auto-detected from file size: plain (197,440 bytes),
  8 material-output-buckets (`--output-buckets 8`, 201,024 bytes) and
  10 king-input-buckets (`ChessBucketsMirrored`) + 8 output buckets
  (`--input-buckets true --output-buckets 8`, 1,970,496 bytes).
- **Datagen** (`crates/datagen`): embeds the engine directly (no UCI pipes),
  plays self-play games from `data/book.epd` with randomized openings and a
  per-move soft node limit, records quiet/tactical positions in viriformat
  shards, and writes thread-local shard files with per-thread `BufWriter`s.
  Search v2 reaches ~depth 4–5 at the default 6,500-node budget where the
  earlier search stopped at depth 3.
- **Trainer** (`crates/trainer`): `bullet_lib` CUDA backend (RTX 3050 / SM 8.6)
  streaming `.vf` shards, AdamW + cosine decay, eval-score distillation
  (`--wdl 0` default, quiet-position filter on by default), exports quantized
  `.bin` weights and can run a parity check against the engine on 14
  representative FENs (plus any `--fen` extras).
- **Harness** (`harness.sh`): fully automated self-play loop with rolling replay
  pruning, a mandatory parity gate, and `fastchess` SPRT promotion gating.

## Requirements

- WSL2 (Ubuntu) with the repository on native ext4 (not `/mnt/c/`).
- Rust toolchain (`rustc`/`cargo`; verified with 1.100.1). `rustup` lives under
  `~/.cargo/bin`.
- NVIDIA GPU + CUDA Toolkit (verified with RTX 3050 8 GB, CUDA 12.4). Keep
  training, replay buffers, and `fastchess` concurrency within the WSL2 RAM cap
  (8 GB by default).
- Native build tools (`gcc`, `g++`, `make`, `cmake`, `ninja`, `git`, `curl`,
  `python3`) for `fastchess` and dependencies.
- `fastchess` binary at `./fastchess` and an EPD opening book at `data/book.epd`
  (UHO Lichess, 2,632,036 positions).

## Setup

Inside WSL2, from the repository root:

```bash
# 1. Fetch/bundle dependencies and build fastchess + opening book
scripts/env_check.sh           # check toolchain, CPU, memory, GPU
scripts/clone_deps.sh          # clone bullet / fastchess references as needed
scripts/build_fastchess_book.sh # build ./fastchess and download/extract data/book.epd

# 2. Build release binaries
cargo build --release --workspace
```

`fastchess` can also be obtained from its releases or built via
`scripts/build_fastchess_book.sh`. The trainer's `bullet_lib` dependency is a
pinned git revision in `crates/trainer/Cargo.toml` (CUDA feature enabled), so
the first build requires network access and CUDA headers/libraries.

## Quick start

### Run the autonomous harness

```bash
./harness.sh
```

This starts from the state in `logs/harness_state.env`, builds the workspace,
generates 12,000 self-play games with the incumbent (or PST for gen 1), prunes
the replay window to its size limits, trains a candidate for 16 superbatches,
verifies engine/trainer parity, runs an SPRT match against the incumbent over
`data/book.epd`, and promotes the candidate only on `H1 was accepted`
(archiving the old incumbent under `nets/archive/`). The generation counter,
promotion count, and last generation are then written back to the state file.

Key harness defaults (all overridable via environment variables):

| Stage | Default | Environment override |
|---|---|---|
| Datagen | 16,000 games, 12 threads, 13,000 deep nodes with tiered search (2,000 cheap nodes for labels the filter discards, score-stop at max_eval), hash 16 MB, UHO Lichess 4852 opening book (same as `data/book.epd`), search-verified top-k random openings (8 moves, 20-ply window, 50 cp, 4 candidates), suffix mirroring, store-trainable-only runs, TB samples off by default | `HARNESS_GAMES`, `HARNESS_DATAGEN_THREADS`, `HARNESS_NODES`, `HARNESS_CHEAP_NODES`, `HARNESS_TIERED`, `HARNESS_STORE_TRAINABLE`, `HARNESS_TB_SAMPLES`, `HARNESS_TB_LABEL_CP`, `HARNESS_DATAGEN_BOOK`, `HARNESS_DATAGEN_HASH`, `HARNESS_WIN_STREAK`, `HARNESS_OPENING_RANDOM_MOVES`, `HARNESS_OPENING_RANDOM_MAX_PLY`, `HARNESS_OPENING_MARGIN`, `HARNESS_OPENING_CANDIDATES`, `HARNESS_MIRROR` |
| Replay window | 576 shards / 1,024 MB (~70M trainable positions once full) | `HARNESS_MAX_SHARDS`, `HARNESS_MAX_DATA_MB` |
| Training | 16 superbatches, 2.0 passes/superbatch, batch 16,384, buffer 256 MB, 4 threads, hidden 256, lr 1e-3, wdl 0, min ply 16, quiet filter + aux-frac 0.1, max eval 1000, entry-weight-contested 1.0 (sigma 150), plain output, SWA of last 2 checkpoints (saved every 4 superbatches), warm start `auto` (incumbent or newest size-matching `g*` checkpoint) | `HARNESS_SUPERBATCHES`, `HARNESS_BATCHES_PER_SB`, `HARNESS_BATCH_SIZE`, `HARNESS_TRAIN_BUFFER_MB`, `HARNESS_TRAIN_THREADS`, `HARNESS_HIDDEN`, `HARNESS_QAT`, `HARNESS_THREATS`, `HARNESS_COMPACT_THREATS`, `HARNESS_LR`, `HARNESS_WDL`, `HARNESS_MIN_PLY`, `HARNESS_FILTER_CHECK`, `HARNESS_FILTER_TACTICAL`, `HARNESS_MAX_EVAL`, `HARNESS_MIN_PIECES`, `HARNESS_TRAIN_RANDOM_SKIP`, `HARNESS_AUX_FRAC`, `HARNESS_WEIGHT_CONTESTED`, `HARNESS_WEIGHT_SIGMA`, `HARNESS_LOSS`, `HARNESS_LOSS_POW`, `HARNESS_LOSS_ASYM`, `HARNESS_SWA`, `HARNESS_SWA_LAST`, `HARNESS_INPUT_BUCKETS`, `HARNESS_OUTPUT_BUCKETS`, `HARNESS_INIT_FROM` |
| SPRT | 3,000 rounds (6,000 games max, ~±8 Elo), 6 concurrent, 5,000 nodes, `tc=10+0.1`, hash 32 MB, `[0,15]` → `[0,5]` after 3 promotions | `HARNESS_SPRT_ROUNDS`, `HARNESS_SPRT_CONCURRENCY`, `HARNESS_SPRT_NODES`, `HARNESS_SPRT_TC`, `HARNESS_SPRT_HASH`, `HARNESS_SPRT_ELO0`, `HARNESS_SPRT_ELO1`, `HARNESS_SPRT_ALPHA`, `HARNESS_SPRT_BETA` |
| Paths | `data/replay`, `nets`, `logs`, `checkpoints`, `data/book.epd` | `HARNESS_REPLAY_DIR`, `HARNESS_NETS_DIR`, `HARNESS_LOG_DIR`, `HARNESS_CHECKPOINT_DIR`, `HARNESS_BOOK`, `HARNESS_STATE_FILE` |
| Seed/gen | seed `1000 + gen`, gen from state | `HARNESS_SEED`, `HARNESS_GEN` |
| Syzygy | 3-4-5 piece tables in `third_party/syzygy/`; auto-enabled when present (`SYZYGY_PATH` exported to engines and datagen); DTZ-aware tablebase scoring (`SyzygyDtz` UCI option, default on) | `SYZYGY_PATH`, `SYZYGY_DIR` (downloader) |
| Policy | Learned move-ordering policy (`$NETS_DIR/policy.bin`, `policy_trainer`); exported as `POLICY_FILE` by default when the file exists (+18.5 +/- 13.9 Elo); harness trains it from the replay window when missing | `HARNESS_POLICY`, `HARNESS_POLICY_FILE`, `HARNESS_TRAIN_POLICY`, `POLICY_FILE` |

Every generation logs to `logs/gen-<N>.log` and `logs/sprt-gen-<N>.log`
(PGN alongside). The harness logs `replay-window` and `scale:` lines with
estimated positions and positions per hidden neuron using the configured
hidden width (`H=256` needs 256M positions for 1M positions/neuron).

### Datagen efficiency, relabeling, and auxiliary tools

- **Tiered search** (`datagen --tiered --cheap-nodes N`, harness
  `HARNESS_TIERED=1`): positions whose labels the training filter discards
  (ply < min-ply, in check, low material) get a cheap search; quiet trainable
  positions get the deep `--nodes` budget with a soft `score_stop` once
  `|score| >= --max-eval`. Measured filter pass rate on the old window:
  56.6% (rejected: 20.4% |eval|>=1000, 16.7% tactical, 4.9% check).
- **Filter-aware storage** (`--store-trainable`): only positions passing the
  training filter are written, split into contiguous runs so each game's
  initial position preserves ply/fullmove; the same replay bytes hold ~1.8x
  more trainable positions, and the harness window is 576 shards / 1 GB.
- **Suffix mirroring**: horizontal mirroring now starts at the first position
  where neither side has castling rights (standard castling needs the king on
  the e-file), so most games contribute mirrored suffixes, not just the ~21%
  without castling moves.
- **UHO opening book**: `data/UHO_Lichess_4852_v1.epd` (extract from the zip)
  is used for datagen when present (`HARNESS_DATAGEN_BOOK`), while SPRT keeps
  `data/book.epd`.
- **TB samples** (`--tb-samples N`): at game end in <=5-piece range, append an
  N-ply random-move sample game with exact Syzygy WDL labels (+/-`--tb-label-cp`,
  default 900, draws 0; no search cost).
- **Relabel mode** (`datagen --relabel-in DIR --out DIR --nodes N
  [--relabel-contested CP]`): deep-search trainable positions from existing
  shards and write updated evals (parallel over files/threads, TT reuse).
- **Two-pass relabeling** is the cheap-play + deep-relabel alternative to
  tiered search: generate cheaply, then relabel the filtered subset.
- **Search tuning knobs** (defaults now `lmp1/2/3 = 8/13/20` and `rfp_margin = 90`, +71.1 +/- 14.8 Elo vs old defaults): `SEARCH_RFP_MARGIN`, `SEARCH_RFP_DEPTH`,
  `SEARCH_FUT_MARGIN`, `SEARCH_FUT_BASE`, `SEARCH_FUT_DEPTH`,
  `SEARCH_NMP_BASE`, `SEARCH_NMP_DIV`, `SEARCH_NMP_MIN_DEPTH`,
  `SEARCH_LMR_A`, `SEARCH_LMR_B`, `SEARCH_LMP1/2/3`, `SEARCH_ASP_DELTA`,
  `SEARCH_DELTA_MARGIN` override search parameters via the environment.
- **Policy trainer** (`trainer/src/bin/policy_trainer.rs`): trains the linear
  move-ordering policy `nets/policy.bin` from recorded best moves; the engine
  loads it via `PolicyFile`/`POLICY_FILE` and adds its bonus to quiet moves.
  `harness.sh` exports `$NETS_DIR/policy.bin` when present and trains it from
  the replay window when missing (`HARNESS_TRAIN_POLICY=auto`; `1` retrains
  every generation, `0` disables).
- **H=512** plain nets (`--hidden 512`, 789,568-byte export) and compact
  threat inputs (`--compact-threats true`, 768 + 3,840 inputs, 1,180,480-byte
  export) are implemented and parity-tested.

Quick isolated smoke test (uses throwaway dirs, overrides sizes via
`scripts/harness_smoke.sh`):

```bash
scripts/harness_smoke.sh
```

### Continuous training loop (`auto_harness.sh`)

`auto_harness.sh` invokes `harness.sh` repeatedly, continuing from the current
state in `logs/harness_state.env` (one full generation per invocation):

```bash
./auto_harness.sh -10      # run 10 generations starting at NEXT_GEN
./auto_harness.sh -auto    # keep training until stopped
./auto_harness.sh -stop    # stop a running auto_harness.sh instance
./auto_harness.sh -status  # state, incumbent sha256, running pid, last SPRT Elo
./auto_harness.sh --help
```

After every generation `auto_harness.sh` logs whether it was promoted and the
SPRT `Elo:` line from `logs/sprt-gen-<N>.log`.

Safety kill / stop controls:

- **Ctrl-C / `SIGTERM` / `SIGHUP`** stops the loop, terminates the running
  `harness.sh` and its whole process group (datagen, trainer, fastchess), and
  removes the PID file.
- **`touch logs/harness.stop`** (or `$AUTO_HARNESS_STOP_FILE`) is polled every
  second; when seen, the loop kills the running harness, deletes the stop file,
  and exits with code 130.
- **`./auto_harness.sh -stop`** reads `logs/auto_harness.pid`, sends `SIGTERM`
  to the loop (which performs the child cleanup), and falls back to `SIGKILL`
  after 5 seconds.
- **Non-zero harness exit** stops the loop immediately (no silent retries).
- Only one `auto_harness.sh` instance can run at a time (PID file guard).

Loop activity is logged to `logs/auto_harness.log` (and stdout). Control files:
`logs/auto_harness.pid`, `logs/harness.stop`; all are removed on clean exit.
Paths are overridable via `AUTO_HARNESS_STOP_FILE`, `AUTO_HARNESS_PID_FILE`,
`AUTO_HARNESS_LOG`, and the usual `HARNESS_*` variables.

### Head-to-head vs Stockfish

`h2h.sh` runs chessbot against a Stockfish binary across an Elo ladder using
`UCI_LimitStrength`/`UCI_Elo`, configured in `h2h.yaml` (bands, games per band,
node/time limits, book, concurrency). It writes per-band PGN/logs and a summary
with score and implied Elo per band.

```bash
scripts/fetch_stockfish.sh     # download Stockfish 19 into third_party/stockfish/stockfish
scripts/fetch_syzygy.sh        # download Lichess 3-4-5 Syzygy WDL/DTZ tables into third_party/syzygy/
./h2h.sh                       # run full ladder from h2h.yaml
./h2h.sh --dry-run             # print planned fastchess commands
./h2h.sh --elo 1500,1800       # run selected bands only
```

See [`docs/H2H.md`](docs/H2H.md) for the config schema, output format,
smoke-test recipe, and troubleshooting.

### Syzygy tablebases (<= 5 pieces)

`scripts/fetch_syzygy.sh` downloads the 145 WDL (`.rtbw`) and 145 DTZ (`.rtbz`)
Lichess 3-4-5 tables (~940 MB) into `third_party/syzygy/` (resumable, safe to
re-run). When `third_party/syzygy/KQvK.rtbw` and `KQvK.rtbz` exist, `harness.sh`
exports `SYZYGY_PATH` so both the engines (including fastchess) and datagen
pick it up; it can also be set manually.

- Engine: `SyzygyPath` UCI option or `SYZYGY_PATH` env. Positions with 3–5
  pieces are probed in negamax and qsearch (`±(25000 − ply)` for wins/losses,
  `0` for draws).
- Datagen: `--syzygy DIR` (or `SYZYGY_PATH`) adjudicates a game as soon as it
  enters <= 5-piece range using the exact tablebase outcome.
- Tests: `SYZYGY_PATH=$PWD/third_party/syzygy cargo test --release -p engine syzygy`
  checks FEN conversion and KQK/KBK win/loss/draw probes (skipped when no
  tables are present).

### Threat features (opt-in, tested negative)

`trainer --threats true` (harness `HARNESS_THREATS=1`) appends Stockfish
`FullThreats`-style threat inputs (59,808 inputs; `crates/engine/src/threats.rs`,
trainer `Chess768Threats`) to the 768 piece-square inputs. The engine supports
128- and 256-wide threat nets with incremental relation-diff accumulator
updates (full refresh when the side to move moves its king). Feature lists and
quantized inference match the trainer (unit tests + `trainer parity`). At the
current data scale it was strongly negative: **-104.9 +/- 20.5 Elo** vs the
plain same-recipe/same-seed candidate (H=128, 16 superbatches), and ~4-5x
slower in search/datagen, so it stays opt-in and off by default. See
`docs/RESULTS.md`.

### Build, test, and verify

```bash
cargo build --release --workspace
cargo test --release --workspace
cargo test --release -p engine --features pext
./fastchess --compliance ./target/release/engine
```

### Engine

```bash
# UCI mode (stdin/stdout)
./target/release/engine

# Fixed-depth benchmark on three positions (optional NNUE via EVALFILE)
EVALFILE=nets/incumbent.bin ./target/release/engine bench 10 64

# Evaluate sample FENs with a net (or "-" for handcrafted PST)
cargo run --release -p engine --example eval -- nets/incumbent.bin "<FEN>"
```

UCI options: `Hash` (MB, default 64), `Threads` (accepted/stored; search is
single-threaded), `EvalFile` (path to quantized `.bin`; empty falls back to
handcrafted PST eval), `Move Overhead`. The engine supports `uci`, `isready`,
`ucinewgame`, `position`, `go` (depth, nodes, movetime, time controls), `stop`,
and `quit`.

### Datagen

```bash
./target/release/datagen \
  --threads 12 --games 12000 --nodes 6500 --hash 16 \
  --out data/replay/gen-7-seed1007.vf \
  --book data/book.epd --seed 1007 \
  --eval nets/incumbent.bin
```

Options: `--threads`, `--games`, `--nodes` (soft node limit centered ±25%),
`--out` (shard path/prefix; threads append `-t<N>`), `--book`, `--seed`,
`--hash` (MB per thread), `--eval` (optional NNUE `.bin`), `--max-plies`,
`--win-adj`, `--draw-adj`, `--quiet`.

### Trainer

```bash
# Train a candidate (defaults shown)
./target/release/trainer \
  --data data/replay --out nets/candidate.bin \
  --superbatches 16 --batch-size 16384 \
  --threads 4 --buffer-mb 256 \
  --checkpoints checkpoints --net-id g7 --seed 1007 \
  --min-ply 16 --lr 0.001 --wdl 0.0 \
  --filter-check true --filter-tactical true

# Parity gate: quantized engine eval vs bullet trainer eval on 14 FENs
./target/release/trainer parity checkpoints/g7-16 --net nets/candidate.bin

# Optional: validate an exported net against recorded search scores in a .vf shard
cargo run --release -p trainer --example vf_validate -- nets/candidate.bin data/replay [max_games]
```

Trainer options: `--data` (`.vf` shard or directory), `--out`, `--superbatches`
(default 16), `--batches-per-superbatch` (default: auto ~one pass over the data
per superbatch), `--batch-size` (16384), `--lr` (0.001), `--wdl` (0.0; pure
eval-score distillation), `--threads` (4), `--buffer-mb` (256), `--checkpoints`,
`--net-id`, `--seed`, `--device`, `--min-ply` (16), `--filter-check` (true),
`--filter-tactical` (true), `--init-from` (warm start from a checkpoint dir),
`--input-buckets` (false; 10 king buckets, requires `--output-buckets 8`),
`--output-buckets` (1 or 8). The trainer filters tactical/check/min-ply
positions and exports plain 197,440-byte, 8-output-bucket 201,024-byte or
10-input-bucket 1,970,496-byte networks; the engine auto-detects the
architecture from file size.

## Generated files and state

These directories/files are intentionally git-ignored and hold live training state:

- `data/replay/` — rolling window of `.vf` self-play shards (12 shards / ~1.3M
  positions per generation). `harness.sh` prunes the oldest shards beyond 192
  shards (~87 MB) or 512 MB.
- `data/book.epd` — UHO Lichess opening book used by datagen and `fastchess`.
- `nets/incumbent.bin` — current promoted network (gen-14); `nets/candidate.bin`
  exists only during a run; `nets/archive/` holds promoted nets.
- `logs/harness_state.env` — persisted `NEXT_GEN`, `PROMOTIONS`, `LAST_GEN`.
- `logs/gen-*.log`, `logs/sprt-gen-*.log(.pgn)` — per-generation evidence.
- `logs/auto_harness.log`, `logs/auto_harness.pid`, `logs/harness.stop` — loop
  log, single-instance PID file, and stop-file flag (control files are
  transient).
- `checkpoints/` — bullet training checkpoints used by the parity gate.
- `fastchess`, `third_party/`, `target/`, `engines/`, `config.json` — local
  tools/build artifacts.

## Notes and troubleshooting

- **Repo filesystem:** keep everything on WSL2 ext4; building/running on
  `/mnt/c/` is much slower and can break file permissions.
- **CUDA:** the trainer needs the CUDA toolkit and a working `nvidia-smi` in
  WSL2 (`CUDA_PATH=/usr` is set via `.cargo/config.toml`). Use `--device 0` for
  the RTX 3050.
- **Memory:** WSL2 defaults to ~8 GB. The harness defaults (256 MB shuffle
  buffer, 16 MB datagen hash/thread, 32 MB SPRT hash, 6 concurrent games) are
  sized to fit; adjust `HARNESS_*` variables if you change hardware.
- **No promotion without evidence:** the harness only replaces
  `nets/incumbent.bin` when `fastchess` reports `H1 was accepted`; rejected or
  capped candidates are deleted and the incumbent is retained.
- **Replay window recovery:** if `data/replay` is empty, run datagen or let
  `harness.sh` generate the first shard; if `nets/incumbent.bin` is missing,
  the harness starts from the handcrafted PST eval and bootstraps gen 1.
- **Parity failures:** if `trainer parity` fails, confirm the checkpoint
  directory (`checkpoints/g<N>-<superbatches>`) matches the candidate and that
  the trainer/engine `HIDDEN_SIZE`/`QA`/`QB`/`SCALE` constants are in sync.
- **Experiments:** benchmark/experiment scripts under `scripts/` reproduce the
  measurements in `docs/RESULTS.md` (PEXT, search SPRT, output buckets, etc.).
