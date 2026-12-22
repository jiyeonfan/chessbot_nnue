# PLAN.md — `chessbot` Self-Play Training Harness Roadmap

Target Hardware: **Core i5-10400 (6C/12T), 16 GB DDR4 (8 GB WSL2 cap), RTX 3050 8 GB, Win11/WSL2**  
Architecture: **Rust workspace (`engine` + `datagen` + `trainer`) + `viriformat` + `bullet_lib` (CUDA) + `fastchess` SPRT**

---

## Milestone 0: Workspace & Environment Setup
- [ ] Verify WSL2 repo resides on native `ext4` (not `/mnt/c/`).
- [ ] Verify `rustc`/`cargo` toolchain and CUDA Toolkit (`nvcc`) inside WSL2.
- [ ] Initialize Cargo workspace (`Cargo.toml` with members `crates/engine`, `crates/datagen`, `crates/trainer`).
- [ ] Add `.cargo/config.toml` with `rustflags = ["-C", "target-cpu=native"]`.
- [ ] Clone and compile `fastchess` natively inside WSL2 (`make -j`).
- [ ] Place a balanced EPD opening book at `data/book.epd` (e.g., `UHO_Lichess_4852_v1.epd`).

**Acceptance Criteria:**
- `cargo check --workspace` succeeds.
- `./fastchess --version` runs cleanly.

---

## Milestone 1: Core Engine, Search & UCI (`crates/engine`)
- [ ] Wire up `cozy-chess` board representation with zero-allocation move buffers (`moves[MAX_PLY][256]`) and undo stack.
- [ ] Implement a clean baseline handcrafted evaluation (material + piece-square tables) for Generation 0 bootstrapping.
- [ ] Implement iterative-deepening alpha-beta search with:
  - Transposition Table (TT) with cache-friendly entries.
  - Quiescence search (captures/promotions).
  - Basic move ordering (TT move → MVV-LVA captures → killer moves → quiets).
  - Time management and fixed-node (`go nodes N`) support.
- [ ] Implement minimal UCI protocol supporting `uci`, `isready`, `ucinewgame`, `position`, `go`, `stop`, `quit`, plus options `EvalFile`, `Hash`, and `Threads`.
- [ ] Add `perft` verification tests on standard edge-case positions (startpos, kiwipete, en passant discovered checks, castling, promotions).

**Acceptance Criteria:**
- `cargo test --release -p engine` passes all `perft` tests.
- `./fastchess --compliance ./target/release/engine` passes with zero errors.
- Benchmark baseline NPS is recorded.

---

## Milestone 2: Embedded Self-Play Datagen (`crates/datagen`)
- [ ] Add `viriformat` dependency to `crates/datagen`.
- [ ] Implement multithreaded self-play loop using `engine` directly (no UCI/GUI pipes).
- [ ] Opening diversity: start from `data/book.epd` plus 2–3 random legal plies.
- [ ] Game loop settings: configurable soft node limit (default **5,000–8,000 nodes/move**), early win/draw adjudication, and checkmate/stalemate/insufficient-material/50-move/repetition detection.
- [ ] Quiet-position recording with compact `viriformat` (`marlinformat` `PackedBoard` + 16-bit move/score pairs + 4-byte zero terminator).
- [ ] Thread-local `BufWriter` flushing completed games to per-thread shard files in `data/` (merge or pass shard list cleanly without lock contention).
- [ ] Benchmark throughput (games/sec and positions/sec) at **6 threads vs. 12 threads** on the i5-10400.

**Acceptance Criteria:**
- `datagen` produces valid `.vf` shards without panics or leaks.
- Recorded throughput comparison (6 vs. 12 threads) is documented.

---

## Milestone 3: NNUE Inference (`engine`) & CUDA Trainer (`crates/trainer`)
- [ ] Add `bullet_lib` (`https://github.com/jw1912/bullet`) to `crates/trainer/Cargo.toml` with CUDA support.
- [ ] Implement `(768 -> 128)x2 -> 1` dual-perspective `SCReLU` trainer using `ViriBinpackLoader` / `ViriFilter` to stream `.vf` shards directly to the RTX 3050 (filtering checks, captures, and unstable tactical positions).
- [ ] Export quantized network weights (`l0w`, `l0b`, `l1w`, `l1b`) to `.bin` format.
- [ ] Implement matching `#[repr(C)]` NNUE inference struct and `#[repr(align(64))]` incremental accumulator stack in `crates/engine`.
- [ ] Wire `EvalFile` UCI option to load `.bin` weights at runtime (falling back to PST eval if no file is set).
- [ ] Write a parity test comparing `engine` eval vs. `trainer` eval on 10+ sample FENs to verify exact quantization alignment.

**Acceptance Criteria:**
- `trainer` compiles and trains a starter `768 -> 128 x 2 -> 1` net on the RTX 3050 without OOM.
- Parity test passes within expected quantization rounding.
- Engine loads `nets/candidate.bin` and plays valid games via `fastchess`.

---

## Milestone 4: Automated Gating Loop (`harness.sh`)
- [ ] Write `harness.sh` to automate:
  1. Generate a self-play shard with `nets/incumbent.bin` (or PST eval for Generation 0).
  2. Maintain a rolling replay window of recent `.vf` shards in `data/` (staying within disk/RAM budget).
  3. Train `nets/candidate.bin` on the RTX 3050 via `crates/trainer`.
  4. Run `fastchess` SPRT match (`candidate.bin` vs. `incumbent.bin`) over `data/book.epd`.
  5. Promote `candidate.bin` -> `incumbent.bin` (archiving the previous net) **only** if SPRT passes; otherwise discard and continue.
- [ ] Support clean early-generation SPRT bounds (`elo0=0 elo1=15`) tightening to `elo0=0 elo1=5` once gains slow down.

**Acceptance Criteria:**
- One full end-to-end iteration of `harness.sh` completes autonomously and logs SPRT results.

---

## Milestone 5: Post-Harness Scaling & Optimization
- [ ] Scale hidden layer size (`128` -> `256` -> `512`) once replay buffer reaches ~1M positions per hidden neuron.
- [ ] Explore `bullet` progression features (input buckets, output buckets).
- [ ] Benchmark `cozy-chess` with and without `pext` (BMI2) feature on the i5-10400.
- [ ] Add targeted search improvements (LMR, NMP, RFP, check extensions) validated via `fastchess` SPRT.