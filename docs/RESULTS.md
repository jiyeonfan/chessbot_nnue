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
- Initial default iteration (before the NNUE tuning below; 600 games @ 6500
  nodes, 4 superbatches, 200 SPRT rounds @ 5000 nodes): completed autonomously
  in 53 s and logged `SPRT ([0.00, 15.00]) completed - H0 was accepted`
  (candidate discarded).
  Logs are in `logs/gen-1.log` and `logs/sprt-gen-1.log` with PGN
  `logs/sprt-gen-1.pgn`.

Note on Generation 1 strength: a 600-game shard is only ~65k positions, far
below the roadmap's own scaling threshold (~1M positions per hidden neuron).
With 256 optimizer steps the starter net overfits noisy low-depth WDL/eval
targets and loses to the handcrafted baseline; SPRT correctly rejects it. The
replay window is designed to grow across generations until enough positions
exist for the policy to promote.

### NNUE strength diagnosis and fix

Initial candidates lost catastrophically to PST (gen-1: 0-94; a diagnosis net
trained with 4 superbatches × 64 batches on the same 65k positions: 3W/2D/93L,
Elo -548). Investigation ruled out inference/search bugs:

- `reference_eval` parity passes for plain and 8-output-bucket nets (max diff
  6.7 cp on 14 FENs).
- New regression tests in `crates/engine/src/search.rs` verify incremental
  accumulators against `reference_eval` across castling, en passant and
  promotions, and at every evaluated node during an actual node-limited search
  with a synthetic net (`search_eval_matches_reference_at_every_node`).
- Large static-eval correlation with PST (r≈0.97) did not imply playing
  strength: held-out eval error was still ~170 cp RMSE.

The root cause was data scale plus trainer defaults. The 65k-position shard is
far too small for a ~198k-parameter net, and the trainer's old
`batches_per_superbatch = max(64, ...)` rule repeated that shard ~60 times over
4 superbatches (and even more after tactical/check filtering). Held-out
evaluation on the gen-1 shard gave `wdl=0` MAE 114 cp / RMSE 172 cp on
`|target|<=1000` (training-data MAE 61 cp), confirming overfitting; `wdl=0.75`
and `0.5` were even worse and lost -365 to -478 Elo.

On a 12,000-game self-play set (1,297,986 positions, 6 threads, 1744 pos/s,
744 s) trained on 5 shards and validated on the 6th, held-out MAE dropped to
~85 cp (RMSE ~154 cp). SPRT vs PST (5000 nodes, `[0,15]`, 400-round cap):

| Trainer config | Held-out RMSE | SPRT result |
|---|---:|---|
| 4 sb × 64 batches, `wdl=0` | 157.2 cp | 47.1%, -20.0 Elo (400 games) |
| 8 sb × 64 batches, `wdl=0` | 153.8 cp | 53.0%, +20.9 Elo (400 games) |
| 12 sb × 64 batches, `wdl=0` | 155.4 cp | 54.8%, +33.1 Elo (400 games) |
| 16 sb × 64 batches, `wdl=0` | 153.6 cp | **57.6%, +53.5 Elo, H1 accepted (484 games)** |
| 24 sb × 64 batches, `wdl=0` | 154.0 cp | **56.2%, +43.1 Elo, H1 accepted (632 games)** |
| 32 sb × 64 batches, `wdl=0` | 154.9 cp | 49.8%, -1.7 Elo (800 games) |
| 8 sb × 64 batches, 8 output buckets | 155.5 cp | 49.9%, -0.9 Elo (400 games) |

Fixes applied:

- `crates/trainer`: default `batches_per_superbatch` is now ~one pass over the
  data (`max(1, est_positions / batch_size)`) instead of flooring at 64;
  defaults changed to 16 superbatches and `wdl=0` (pure eval distillation of
  the stored self-play search scores). Added
  `crates/trainer/examples/vf_validate.rs` to compare an exported net against
  recorded `.vf` search scores on a held-out shard.
- `harness.sh`: defaults now generate 12,000 games on 12 datagen threads (12
  shards/gen, ~1.3M positions), keep up to 48 shards (~4 generations, ~5.2M
  positions) in the replay window, train for 16 superbatches with `wdl=0`, and
  allow 400 SPRT rounds (800 games) before hitting the cap. Smoke runs still
  override all of these via `scripts/harness_smoke.sh`.

End-to-end harness validation after the fixes:

- Gen-2 (`HARNESS_GAMES=6000`, 18 replay shards, 723,430 estimated positions,
  auto 47 batches/superbatch × 16 superbatches): held-out eval on the big
  validation shard MAE 86.4 cp / RMSE 154.2 cp; SPRT vs PST 49.31%
  (326W/137D/337L), -4.8 ±22.5 Elo over 800 games. H1 not reached within cap;
  candidate correctly discarded.
- Gen-3 (`HARNESS_GAMES=12000`, 30 replay shards, 2,032,019 estimated
  positions, auto 133 batches/superbatch × 16 superbatches): parity
  `max_abs_diff_cp=6.26`, `PARITY OK`; SPRT vs PST **62.50% (172W/41D/95L),
  +88.7 ±40.1 Elo, LLR 2.95**, **H1 accepted after 308 games**. Candidate
  promoted to `nets/incumbent.bin`
  (`sha256=b0b361f44ce859eff7298fcba6135a203597241b87556e93dcfaedc107ac0b39`);
  persisted state `NEXT_GEN=4 PROMOTIONS=1`.
- Gen-4 (datagen with NNUE incumbent, 42 replay shards, 3,314,154 estimated
  positions, auto 217 batches/superbatch × 16 superbatches): parity
  `max_abs_diff_cp=24.31`, `PARITY OK`; SPRT vs NNUE incumbent **55.56%
  (302W/136D/228L), +38.8 ±23.2 Elo, LLR 2.99**, **H1 accepted after 666
  games**. Previous incumbent archived and candidate promoted
  (`sha256=5dce46c678352ada00eb867fac96387ef2a88cd46fc80f70179fdbc5a98975c2`);
  persisted state `NEXT_GEN=5 PROMOTIONS=2`.
- Gen-5 (datagen with gen-4 NNUE incumbent, 48 replay shards after pruning
  the six gen-1 PST shards, 4,514,440 estimated positions, auto 296
  batches/superbatch × 16 superbatches): parity `max_abs_diff_cp=9.49`,
  `PARITY OK`; SPRT vs NNUE incumbent **62.41% (149W/49D/80L), +88.1 ±37.5
  Elo, LLR 2.96**, **H1 accepted after 278 games**. Previous incumbent
  archived and candidate promoted
  (`sha256=5ecf89bc0fe767ae9bf069a7182eb516c563246ae04e3c52fecb54a4e4864a72`);
  persisted state `NEXT_GEN=6 PROMOTIONS=3`. The next iteration automatically
  uses the tightened SPRT bounds `[0, 5]`.
- Gen-6 (datagen with gen-5 NNUE incumbent, tightened SPRT **`[0, 5]`**, 48
  replay shards after pruning gen-2, 5,124,827 estimated positions, auto 336
  batches/superbatch × 16 superbatches): parity `max_abs_diff_cp=8.26`,
  `PARITY OK`; SPRT vs NNUE incumbent 53.62% (357W/144D/299L), +25.2 ±20.7
  Elo, LLR 0.89 at the 800-game cap — H1 not reached, candidate correctly
  discarded. State remains `NEXT_GEN=7 PROMOTIONS=3`; the gen-5 incumbent is
  retained.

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

Retest on the 42-shard gen-4 replay window (3.31M positions, seed 1004, 16
superbatches × auto 217 batches): plain held-out `big_val` RMSE 154.0 cp vs.
output-bucketed 154.3 cp; both passed 14-FEN parity (max diff 13.35 / 16.70
cp). Direct head-to-head SPRT (`exp_b8` vs `exp_plain`, 5000 nodes, 400-round
cap): 800 games, 50.69% (325W/161D/314L), **+4.8 ±21.2 Elo** — neutral, so the
default remains plain (`--output-buckets 1`). Retraining the plain config also
scored +27.0 ±21.0 Elo over the saved gen-4 incumbent without reaching H1,
indicating roughly ±20 Elo of retrain/luck variance at this sample size.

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

- Current default replay window after gen-6 (48 shards, 22,036,760 bytes):
  **~5,124,827 positions** (`.vf` ≈ 4.3 bytes/position), i.e. **~40,037
  positions per neuron** at `HIDDEN_SIZE=128`. With 12,000 games/gen the
  48-shard window holds roughly four generations (~5.2M positions).
- Threshold for 1M positions/neuron at 128 hidden neurons: **128,000,000
  positions** (~550 MB of `.vf` data), above the current 512 MB replay budget
  (the budget would also need to grow for `H=256`).
- `harness.sh` now logs `est_positions`, `positions_per_neuron`, and a
  `scale: ... deferred/ready` line after pruning every generation so the
  trigger is observable. Smoke run example:
  `shards=6 bytes=55444 est_positions=12893 positions_per_neuron=100` →
  `scaling deferred (need 128000000 positions for 1M/neuron, have 12893)`.
- No `HIDDEN_SIZE`/parity change was made because the trigger is not met; when
  reached, `HIDDEN_SIZE` and `NETWORK_SIZE` in `crates/engine/src/nnue.rs` must
  be updated together with the trainer constants and parity re-run.

### 5.5 NNUE inference SIMD probe

A manual AVX2 `SCReLU` dot-product path (8-lane i16->i32 clamp/square/multiply
with scalar fallback and an equality test) was benchmarked against the scalar
implementation using `EVALFILE=nets/incumbent.bin engine bench 8 64`, three
alternating runs each:

| Implementation | Depth-8 total NPS (3 runs) |
|---|---|
| Scalar loop | 3,810,063 / 3,876,626 / 3,857,755 (mean ~3.85M) |
| Manual AVX2 | 3,812,682 / 3,857,755 / 3,735,658 (mean ~3.80M) |

No speedup was observed: with `target-cpu=native` LLVM already auto-vectorizes
the scalar accumulators/eval loop, and the search/movegen overhead dominates.
The manual intrinsics were reverted, keeping the simpler scalar code (same
decision as the `pext` probe).

### 5.6 Datagen search optimizations (v1–v6)

Datagen throughput optimizations were validated with alternating 12-thread
runs (300 games, 6500 nodes/move, `--hash 16`, seed 9999, incumbent net,
`data/book.epd`), measuring nodes/CPU-second and wall time over three
rounds. Single-thread 20-game output (seed 42) is SHA-256 pinned against the
v2 reference `ae379da5a57762fbc26ceda9990e082ceffd34e0a1d07b836365ba81f6843729`
after every change (`--threads 1 --games 20 --nodes 6500 --hash 16`).

| Snapshot | Changes | Mean nodes/s | Mean wall |
|---|---|---:|---:|
| v1 baseline | pre-`2ae5ad5` | 2.63M | 12.33 s |
| v2 (`2ae5ad5`) | root-repetition set, fewer board clones, single TT probe/node, history aging, lazy book parse, dynamic scheduling, datagen TT reuse | 3.08M | 10.25 s |
| v3 (`f89da80`) | fused accumulator feature updates (single add/sub pass per move, copy-make) | 3.12M | 10.25 s |
| v4 | intermediate move-metadata / inlining build (before `e954b36` was finalized) | 3.17M | 9.98 s |
| v5 (`e954b36`) | per-ply move metadata, tactical-only qsearch filtering, score-move from metadata, inlined hot primitives, bitboard material check | 3.39M | 9.31 s |
| v6 | Lizard SCReLU AVX2 dot product (`vpmullw`+`vpmaddwd`, exact for `|l1w| <= 128`), halfmove-bounded repetition scan, TT prefetch after make-move | 3.98M | 7.99 s |

v6 is **1.51×** the baseline in nodes/s and 1.54× in wall time. Ablating the TT
prefetch alone gave a small ~0.5–1% CPU-time improvement (within run-to-run
noise), while the fast NNUE forward pass accounts for most of the v5→v6 gain.
The fast eval is gated by `Network::can_fast_eval()` (all output weights within
±128 and AVX2 enabled); networks outside that range fall back to the generic
`evaluate()` loop. `nnue::tests::fast_eval_matches_generic_eval` verifies
bit-exact equality for plain and bucketed networks at the ±128 boundary.

Unit tests also cover incremental accumulator parity for legal castling,
en-passant, promotion and capture lines after fixing test fixtures that
previously encoded moves onto own pieces (interpreted as castling by
`play_unchecked`).

### 5.7 Datagen search optimizations (v7–v12)

Continuation of §5.6 with the same validation protocol: alternating 12-thread
runs (300 games, 6500 nodes/move, `--hash 16`, seed 9999) and SHA-256-pinned
single-thread output (`ae379da5a57762fbc26ceda9990e082ceffd34e0a1d07b836365ba81f6843729`,
unchanged through every step). All changes are exact: they preserve search
semantics, move ordering and tie-breaking bit-for-bit.

| Snapshot | Changes | Wall vs previous (same-run) |
|---|---|---:|
| v7 | TT huge pages: `#[repr(C, align(16))]` entries, 2 MiB-aligned base + `madvise(MADV_HUGEPAGE)` before faulting in; ~0.7% | −0.7% |
| v8 | Capture-only quiescence movegen when not in check (`generate_tactical_moves`): generates captures/ep/promotions only, in the exact order of the full legal generator filtered to those moves | −13.6% |
| v9 | Vendored `cozy-chess` 0.3.4 (`vendor/cozy-chess`) adding `Board::play_unchecked_known(mv, moved, victim, is_castle)` — search passes the moved/victim pieces from move metadata instead of re-scanning piece bitboards; workspace switched to fat LTO (`lto = "fat"`, `codegen-units = 1`) | −4.6% |
| v10 | `score_move_meta`: quiet-move fast path (skip victim/promotion decoding), side-to-move passed in instead of re-read from the board, redundant history clamp dropped (history is maintained within `[0, 800_000]`) | ~0% (kept; simplifies hot path) |
| v11 | Move-metadata decode via lookup tables (`MOVED_LUT`/`VICTIM_LUT`) instead of branchy matches; selection sort keeps the running best in a register (one load per comparison) | −6.2% |
| v12 | Fixed TT prefetch indexing bug: `prefetch` warmed `entries[index]` while `probe` reads `entries[start + index]`; ever since the v7 huge-page alignment introduced `start > 0`, every prefetch targeted the wrong line. TT probe samples dropped 14% → 6.5% of profile | −5.8% |

Final same-run comparison (6 alternating rounds, trimmed means, measured on a
busier host than §5.6 so absolute values are inflated): v6 9.16 s vs v12
6.63 s — **1.38× wall time** (≈1.38× nodes/s), consistent with the product of
the per-step deltas above.

v8 correctness is covered by `search::tests::tactical_move_gen_matches_filtered_legal_gen`:
`generate_tactical_moves` output (moves and metadata) is asserted equal to the
filtered legal generator on six handcrafted positions (en passant, pins,
promotions, checks, castling rights) plus 4,000 random play positions. The
vendored cozy-chess passes its own upstream suite (63 tests) with the
`play_unchecked_known` patch.

Rejected experiments (all parity-exact, all measured slower or neutral):

- cozy-chess `pext` feature (BMI2 move encoding): ~1.2% slower, likely larger
  tables/cache pressure.
- Skipping the TT prefetch for quiescence children (they never probe): ~3.7%
  slower — two `make_move` instantiations hurt more than the wasted prefetch.
- Issuing the prefetch from the caller after `make_move`: ~3.6% slower — loses
  the overlap with the accumulator update.
- Moving the TT probe ahead of the draw/repetition checks: ~4% slower —
  shortens the prefetch-to-probe cover window.

After v12 the SIGPROF profile is flat: TT probe 6.5%, NNUE weight-row loads
~6%, vectorized accumulator add/sub ~6.5%, zobrist hashing ~2%, fast-eval
ScreLU/output SIMD ~4%, movegen (magic index, square iteration) ~6%, no single
hotspot above 7%. Remaining ideas (undo records instead of board clones,
deferred accumulator updates for TT-cutoff children) are estimated at 1–2%
each with meaningful parity risk and were not pursued.
