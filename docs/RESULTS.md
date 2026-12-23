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

### 5.1 `cozy-chess` PEXT (BMI2) benchmark

Built with `cargo build --release -p engine --features pext` (tests pass: 9 lib
tests + 7 perft). Both binaries ran `bench 10` on the same three positions:

| Build | Nodes | Time | Total NPS |
|---|---:|---:|---:|
| Default fancy magic bitboards | 238,695,959 | 48,308 ms | 4,941,126 |
| `--features pext` | 238,695,959 | 48,263 ms | **4,945,733** |

Difference is +0.09% (within run-to-run noise); the engine is dominated by
search/eval rather than magic vs. PEXT attack lookups on the i5-10400. Default
build (portable fancy magics) is kept as the release binary; `pext` remains an
optional feature and both builds are tested.

### 5.2 Search improvements validated by SPRT

Added to `crates/engine/src/search.rs` with fixed-size state (no hot-path
allocations):

- **Late move reductions (LMR)** for late quiet moves, with full-depth re-search
  when a reduced move beats alpha.
- **Null move pruning (NMP)** using `cozy_chess::Board::null_move`, disabled in
  check, near mate scores, low halfmove clock, and pawn-only endgames.
- **Reverse futility pruning (RFP)** at shallow depth in non-check nodes.
- **Check extensions** (+1 ply when in check, capped at `MAX_PLY - 2`).

Benchmarks (`engine bench`):

| Build | Position set | Depth | Nodes | Time | NPS |
|---|---|---:|---:|---:|---:|
| Baseline | 3 bench FENs | 10 | 238,695,959 | 48,308 ms | 4,941,126 |
| Search-improved | 3 bench FENs | 10 | 13,892,088 | 3,056 ms | 4,545,840 |
| Search-improved | 3 bench FENs | 12 | 40,696,172 | 9,072 ms | 4,485,909 |
| Search-improved | Startpos | 12 | 1,594,952 | 346 ms | 4,609,687 |

Depth-12 startpos drops from 825,216,585 nodes / 171,803 ms (baseline) to
1,594,952 nodes / 346 ms while improving the reported score ordering. NPS is
~6–8% lower than baseline because of extra check/eval work per node, but the
tree reduction is >99%.

SPRT validation (`engines/engine-search` vs saved `engines/engine-baseline`,
`tc=10+0.1 nodes=5000`, `data/book.epd`, bounds `[0, 15]`, 200 rounds cap):

- Result: 292 games, 156 wins / 95 losses / 41 draws (60.45%), **Elo
  +73.67 ± 31.85**, LLR 2.98, `SPRT ([0.00, 15.00]) completed - H1 was
  accepted` (`logs/sprt_search_vs_baseline.log`).

### 5.3 Bullet progression features: output buckets and input buckets

**Output buckets (implemented and parity-checked):**
`trainer --output-buckets 8` builds bullet's `MaterialCount::<8>` output head
(`l1w` shape `8 x 256`, saved transposed; `l1b` 8 biases). Engine
`Network::from_file` auto-detects the architecture from padded file size
(plain 197,440 bytes vs. bucketed 201,024 bytes) and selects
`bucket = (pieces - 2) / ceil(32/8)`, matching bullet's `MaterialCount::<8>`.
`trainer parity` auto-detects the net type and checks 14 FENs; both variants
pass within the 50 cp tolerance.

Controlled run on the current 65k-position replay window (4 superbatches ×
64 batches, batch 16,384, seed 1001, RTX 3050):

| Architecture | Export size | Train wall time | Final running loss | Parity max / mean diff |
|---|---:|---:|---:|---:|
| Plain (`--output-buckets 1`) | 197,440 B | 1.794 s | 0.001781 | 19.90 / 6.62 cp |
| Output buckets (`--output-buckets 8`) | 201,024 B (+1.82%) | 1.834 s | 0.002019 | 11.11 / 3.67 cp |

NNUE `bench 8` with the exported nets: plain 3,826,340 NPS (3,768,945 nodes)
vs. output-bucketed 3,808,443 NPS (3,857,953 nodes), ~0.5% difference
(noise-level; one extra bucket-index calculation per eval). Output buckets are
therefore cheap and ready for future harness experiments, but no promotion is
claimed from the tiny 65k-position replay window.

**Input buckets (probe):**
`crates/trainer/examples/input_buckets_probe.rs` trains bullet's
`ChessBucketsMirrored` (10 king buckets based on the progression example's
`BUCKET_LAYOUT`) with an `l0f` factorised input layer merged into `l0w` at save
time, plus `MaterialCount::<8>` output buckets. It trains 2 superbatches on the
RTX 3050 without OOM and exports 1,970,496 bytes (~9.98× the plain net). Full
engine support is not wired in yet: it needs the king-bucket feature mapping in
`feature_index` plus accumulator rebuilds on king moves (bucket/flip changes for
all pieces), and the 10× input parameter count needs far more replay data than
available now. Kept as an exploration probe; not used by `harness.sh`.

### 5.4 Hidden-layer scaling readiness

The roadmap gates `128 -> 256 -> 512` scaling on ~1M positions per hidden
neuron, so scaling is intentionally deferred:

- Current default replay window: 6 shards, 282,580 bytes, ~65,716 recorded
  positions (`.vf` ≈ 4.3 bytes/position), i.e. **~513 positions per neuron** at
  `HIDDEN_SIZE=128`.
- Threshold for 1M positions/neuron at 128 hidden neurons: **128,000,000
  positions** (~550 MB of `.vf` data), above the current 512 MB replay budget
  (the budget would also need to grow for `H=256`).
- `harness.sh` now logs `est_positions`, `positions_per_neuron`, and a
  `scale: ... deferred/ready` line after pruning every generation so the
  trigger is observable. Smoke run example:
  `shards=12 bytes=108264 est_positions=25177 positions_per_neuron=196` →
  `scaling deferred (need 128000000 positions for 1M/neuron, have 25177)`.
- No `HIDDEN_SIZE`/parity change was made because the trigger is not met; when
  reached, `HIDDEN_SIZE` and `NETWORK_SIZE` in `crates/engine/src/nnue.rs` must
  be updated together with the trainer constants and parity re-run.
