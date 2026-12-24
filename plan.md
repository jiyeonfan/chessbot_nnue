# PLAN.md — `chessbot` Self-Play Training Harness Roadmap

Target Hardware: **Core i5-10400 (6C/12T), 16 GB DDR4 (8 GB WSL2 cap), RTX 3050 8 GB, Win11/WSL2**  
Architecture: **Rust workspace (`engine` + `datagen` + `trainer`) + `viriformat` + `bullet_lib` (CUDA) + `fastchess` SPRT**

---

## Milestone 0: Workspace & Environment Setup
- [x] Verify WSL2 repo resides on native `ext4` (not `/mnt/c/`).
- [x] Verify `rustc`/`cargo` toolchain and CUDA Toolkit (`nvcc`) inside WSL2.
- [x] Initialize Cargo workspace (`Cargo.toml` with members `crates/engine`, `crates/datagen`, `crates/trainer`).
- [x] Add `.cargo/config.toml` with `rustflags = ["-C", "target-cpu=native"]`.
- [x] Clone and compile `fastchess` natively inside WSL2 (`make -j`).
- [x] Place a balanced EPD opening book at `data/book.epd` (e.g., `UHO_Lichess_4852_v1.epd`).

**Acceptance Criteria:**
- `cargo check --workspace` succeeds.
- `./fastchess --version` runs cleanly.

---

## Milestone 1: Core Engine, Search & UCI (`crates/engine`)
- [x] Wire up `cozy-chess` board representation with zero-allocation move buffers (`moves[MAX_PLY][256]`) and undo stack.
- [x] Implement a clean baseline handcrafted evaluation (material + piece-square tables) for Generation 0 bootstrapping.
- [x] Implement iterative-deepening alpha-beta search with:
  - Transposition Table (TT) with cache-friendly entries.
  - Quiescence search (captures/promotions).
  - Basic move ordering (TT move → MVV-LVA captures → killer moves → quiets).
  - Time management and fixed-node (`go nodes N`) support.
- [x] Implement minimal UCI protocol supporting `uci`, `isready`, `ucinewgame`, `position`, `go`, `stop`, `quit`, plus options `EvalFile`, `Hash`, and `Threads`.
- [x] Add `perft` verification tests on standard edge-case positions (startpos, kiwipete, en passant discovered checks, castling, promotions).

**Acceptance Criteria:**
- `cargo test --release -p engine` passes all `perft` tests.
- `./fastchess --compliance ./target/release/engine` passes with zero errors.
- Benchmark baseline NPS is recorded.

---

## Milestone 2: Embedded Self-Play Datagen (`crates/datagen`)
- [x] Add `viriformat` dependency to `crates/datagen`.
- [x] Implement multithreaded self-play loop using `engine` directly (no UCI/GUI pipes).
- [x] Opening diversity: start from `data/book.epd` plus 2–3 random legal plies.
- [x] Game loop settings: configurable soft node limit (default **5,000–8,000 nodes/move**), early win/draw adjudication, and checkmate/stalemate/insufficient-material/50-move/repetition detection.
- [x] Quiet-position recording with compact `viriformat` (`marlinformat` `PackedBoard` + 16-bit move/score pairs + 4-byte zero terminator).
- [x] Thread-local `BufWriter` flushing completed games to per-thread shard files in `data/` (merge or pass shard list cleanly without lock contention).
- [x] Benchmark throughput (games/sec and positions/sec) at **6 threads vs. 12 threads** on the i5-10400.

**Acceptance Criteria:**
- `datagen` produces valid `.vf` shards without panics or leaks.
- Recorded throughput comparison (6 vs. 12 threads) is documented.

---

## Milestone 3: NNUE Inference (`engine`) & CUDA Trainer (`crates/trainer`)
- [x] Add `bullet_lib` (`https://github.com/jw1912/bullet`) to `crates/trainer/Cargo.toml` with CUDA support.
- [x] Implement `(768 -> 128)x2 -> 1` dual-perspective `SCReLU` trainer using `ViriBinpackLoader` / `ViriFilter` to stream `.vf` shards directly to the RTX 3050 (filtering checks, captures, and unstable tactical positions).
- [x] Export quantized network weights (`l0w`, `l0b`, `l1w`, `l1b`) to `.bin` format.
- [x] Implement matching `#[repr(C)]` NNUE inference struct and `#[repr(align(64))]` incremental accumulator stack in `crates/engine`.
- [x] Wire `EvalFile` UCI option to load `.bin` weights at runtime (falling back to PST eval if no file is set).
- [x] Write a parity test comparing `engine` eval vs. `trainer` eval on 10+ sample FENs to verify exact quantization alignment.

**Acceptance Criteria:**
- `trainer` compiles and trains a starter `768 -> 128 x 2 -> 1` net on the RTX 3050 without OOM.
- Parity test passes within expected quantization rounding.
- Engine loads `nets/candidate.bin` and plays valid games via `fastchess`.

---

## Milestone 4: Automated Gating Loop (`harness.sh`)
- [x] Write `harness.sh` to automate:
  1. Generate a self-play shard with `nets/incumbent.bin` (or PST eval for Generation 0).
  2. Maintain a rolling replay window of recent `.vf` shards in `data/` (staying within disk/RAM budget).
  3. Train `nets/candidate.bin` on the RTX 3050 via `crates/trainer`.
  4. Run `fastchess` SPRT match (`candidate.bin` vs. `incumbent.bin`) over `data/book.epd`.
  5. Promote `candidate.bin` -> `incumbent.bin` (archiving the previous net) **only** if SPRT passes; otherwise discard and continue.
- [x] Support clean early-generation SPRT bounds (`elo0=0 elo1=15`) tightening to `elo0=0 elo1=5` once gains slow down.
- [x] Add `auto_harness.sh` to loop `harness.sh` for N generations (`-<N>`) or indefinitely (`-auto`), with safety kill via Ctrl-C/SIGTERM, `logs/harness.stop`, `-stop` (PID file), and stop-on-nonzero-exit.

**Acceptance Criteria:**
- One full end-to-end iteration of `harness.sh` completes autonomously and logs SPRT results.

---

## Milestone 5: Post-Harness Scaling & Optimization
- [x] Scale hidden layer size (`128` -> `256` -> `512`) once replay buffer reaches ~1M positions per hidden neuron.
  - Deferred by design: the 192-shard replay window (512 MB cap) holds ~18.3M positions (~143k/neuron at 128); the 128M-position threshold is not met. `harness.sh` logs `positions_per_neuron` and a ready/deferred `scale:` line every generation; `HIDDEN_SIZE`/`NETWORK_SIZE` and trainer constants must change together with a fresh parity run when triggered. A 10-king-bucket input-feature architecture (+8 output buckets, 1.97 MB net) was implemented end-to-end (`Network::InputBucketed`, trainer `--input-buckets`) and is parity-exact, but under the current data/training recipe it is weaker (see `docs/RESULTS.md`, "Plateau diagnosis").
- [x] Explore `bullet` progression features (input buckets, output buckets).
  - Output buckets (`MaterialCount::<8>`) implemented in trainer + engine with auto-detected 201,024-byte export and 14-FEN parity pass; 10-king-bucket `ChessBucketsMirrored` trainer probe exported 1,970,496 bytes (~10×) without OOM; engine input-bucket support deferred (needs king-move accumulator refresh and much more data).
- [x] Benchmark `cozy-chess` with and without `pext` (BMI2) feature on the i5-10400.
  - Default `bench 10`: 4,941,126 NPS; `--features pext`: 4,945,733 NPS (+0.09%, noise); pext tests pass, default kept.
- [x] Add targeted search improvements (LMR, NMP, RFP, check extensions) validated via `fastchess` SPRT.
  - SPRT vs baseline at 5,000 nodes: +73.67 ± 31.85 Elo over 292 games (60.45%), H1 accepted (`logs/sprt_search_vs_baseline.log`); depth-12 startpos 1.59M nodes / 346 ms vs baseline 825M nodes / 171.8 s.

All benchmark logs, commands, parity outputs and SPRT summaries are recorded in
`docs/RESULTS.md`. Run `cargo test --release --workspace` (green) and
`cargo test --release -p engine --features pext` (green) after M5 changes.

---

## Milestone 6: Head-to-Head Evaluation vs Stockfish
- [x] Design YAML-driven Elo ladder (`h2h.yaml`): local engine/net, Stockfish
  binary path, node/time limits, opening book, concurrency, and per-band
  `games` / limit / seed overrides.
- [x] Add `h2h.sh` + `scripts/h2h.py`: one fastchess match per Stockfish
  `UCI_LimitStrength`/`UCI_Elo` band, PGN parsing, per-band score/implied Elo
  table, `summary.md` + `summary.json`.
- [x] Add `scripts/fetch_stockfish.sh` to install the prebuilt Stockfish 19
  binary under `third_party/stockfish/stockfish` (ignored by Git).
- [x] Document config schema, outputs, smoke recipe and troubleshooting in
  `docs/H2H.md` and README.

**Acceptance Criteria:**
- `./h2h.sh --dry-run` prints valid fastchess commands for every ladder band.
- A small smoke run produces PGNs, logs, `summary.md`, and `summary.json`.
- `cargo test --release --workspace` and pext tests remain green.