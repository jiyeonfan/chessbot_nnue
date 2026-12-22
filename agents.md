# AGENTS.md — `chessbot` Development Guide

This repository contains a lightweight, high-throughput **alpha-beta + NNUE** self-play chessbot training harness written in **Rust**. It is designed to run autonomously on a single desktop workstation (**Intel Core i5-10400, 16 GB DDR4, RTX 3050 8 GB, Windows 11 / WSL2**).

## 1. Environment & Hardware Constraints
- **Filesystem:** Keep the repo, Cargo `target/`, replay shards (`data/`), and `fastchess` inside **WSL2 ext4** (never `/mnt/c/`).
- **CPU:** i5-10400 (6C/12T, 32 KB L1d/L1i, 256 KB L2 per core, 12 MB L3, AVX2 + POPCNT + BMI2). Always benchmark **6 vs. 12 threads**; do not assume 12 threads beats 6.
- **GPU:** RTX 3050 8 GB (Ampere, CUDA Compute Capability 8.6). Use the GPU **only** for training in `crates/trainer` (`bullet_lib` CUDA backend). Never run alpha-beta search or move generation on the GPU.
- **Memory:** Default WSL2 RAM cap is **8 GB** (50% of 16 GB host RAM). Keep transposition tables (TT), replay buffers, and `fastchess` concurrency comfortably within this limit.
- **Compiler Flags:** Maintain `.cargo/config.toml` with:
  ```toml
  [build]
  rustflags = ["-C", "target-cpu=native"]
  ```

## 2. Repository Structure
```text
chessbot/
├── .cargo/config.toml   # target-cpu=native
├── Cargo.toml           # workspace members: engine, datagen, trainer
├── AGENTS.md            # this file
├── PLAN.md              # milestone checklist & acceptance criteria
├── crates/
│   ├── engine/          # board, alpha-beta search, NNUE inference, UCI binary
│   ├── datagen/         # multithreaded self-play loop writing viriformat shards
│   └── trainer/         # bullet_lib CUDA trainer reading .vf -> .bin weights
├── data/                # rolling replay shards (.vf) + EPD opening book
├── nets/                # incumbent.bin, candidate.bin, archive/
└── harness.sh           # datagen -> train -> fastchess SPRT -> promote
```

## 3. Coding Conventions & Architecture Rules
- **Zero Heap Allocations in Hot Paths:** Inside `crates/engine` search, move generation, and evaluation, use fixed stack arrays (e.g., `moves[MAX_PLY][256]`, `UndoState`), never `Vec` allocations per node.
- **Board & Move Generation:** Use `cozy-chess` (fixed-shift fancy black magic bitboards, optional `pext` feature) unless explicitly instructed to replace it with custom movegen. Represent castling internally as king-captures-rook to align with `viriformat` encoding.
- **NNUE Layout & Quantization:**
  - Architecture: `(768 -> N)x2 -> 1` dual-perspective `SCReLU` (`HIDDEN_SIZE = 128`, `SCALE = 400`, quantized `QA`/`QB`).
  - Use `#[repr(C)]` on network structs and `#[repr(align(64))]` on `i16` accumulators.
  - Maintain an incremental accumulator stack indexed by search ply (`add_feature` / `remove_feature` on `make_move`).
  - **Strict parity check:** Whenever changing `QA`, `QB`, `SCALE`, or `HIDDEN_SIZE`, verify that `engine` evaluation matches `trainer` evaluation on sample FENs within quantization rounding.
- **Data Storage:** Write self-play games directly to compact binary `viriformat` (`.vf`) shards using thread-local `BufWriter`s to avoid mutex contention. Do **not** use PGN/FEN text parsing in the training hot loop.
- **Search / UCI:** Support the `EvalFile` and `Threads` UCI options cleanly so `fastchess` can run SPRT matches without recompiling.

## 4. Standard Commands
```bash
# Build all release binaries (inside WSL2 ext4)
cargo build --release --workspace

# Run unit tests & perft verification
cargo test --release -p engine

# Verify UCI compliance (requires fastchess built natively in WSL2)
./fastchess --compliance ./target/release/engine

# Run datagen benchmark (adjust threads 6 vs 12)
./target/release/datagen --threads 6 --games 1000 --nodes 5000 --out data/bench.vf

# Train a candidate net on the RTX 3050 via bullet_lib CUDA backend
cargo run --release -p trainer -- --data data/ --out nets/candidate.bin

# Run gating loop
./harness.sh
```

## 5. Long-Horizon Agent Safety & Verification Rules
1. **Work incrementally by milestone:** Follow `PLAN.md` sequentially. Do not skip ahead to trainer or harness automation before Milestone 1 (`perft` + `fastchess --compliance`) passes.
2. **Never promote on loss alone:** A new network (`nets/candidate.bin`) only replaces `nets/incumbent.bin` if it passes a `fastchess` SPRT match.
3. **Avoid breaking hot-loop performance:** After modifying search or NNUE inference, benchmark NPS with `engine` (`go depth 12` or fixed nodes) and record the change.
4. **Keep commits small and green:** Ensure `cargo test --release --workspace` passes (or document why a CUDA-only test is skipped) before marking any `PLAN.md` task complete.
5. **Respect `viriformat` / `bullet` versions:** Pin `viriformat` and `bullet_lib` cleanly in `Cargo.toml` so API drift does not break long-running sessions.