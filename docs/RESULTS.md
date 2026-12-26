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

## Plateau diagnosis (gen 14–54) and search v2

### Diagnosis summary

The automated loop reached 11 promotions by gen-54 (`NEXT_GEN=55`), but true
strength stalled at ~2100–2150 Elo (Stockfish `UCI_Elo` ladder, 5000 nodes):

- SPRT final Elo per candidate dropped from **+21.0 mean (gen 16–35, 6/20
  promotions)** to **+5.6 mean / +5.8 median (gen 36–54, 1/19 promotions;
  SD 13.0)**. The only late promotion (gen-51, `+32.07 ± 12.92`) was followed
  by candidates at `-22.32`, `-11.88`, `+3.47` against it — a winner's-curse
  tail of retrain/gating noise, not a real jump.
- H2H ladder by incumbent: g5 55.5% → g15 56.8% → g15 58.8% (same-net rerun,
  2.0 pts run noise) → g27 65.3% → g35 66.1% (+0.8%, noise). Flat at
  ~2080–2150 since g27; latest band estimates 74% vs SF-1800, 54% vs SF-2100,
  19.5% vs SF-2400.
- Held-out eval fit (`vf_validate` on the gen-48 shard, |target| <= 1000):
  RMSE fell gen-3 248.4 → gen-14 221.4 → gen-27 214.3 → gen-35 212.5, then
  stayed flat for gen-50/51/52/53 (214.8 / 218.0 / 223.5 / 222.2), incumbent
  gen-51: 111.6 MAE, 218.0 RMSE, corr 0.866. Training loss flat at
  0.0031–0.0032.
- Root causes: (1) self-distillation fixed point — datagen labels are the
  incumbent's own 6500-node search scores, `wdl=0` discards game outcomes,
  quiet-only filter, same book → student reproduces teacher; (2) at 5000
  nodes (`go nodes 5000`) the old search completed only **depth 2.83 mean**
  on 60 book positions (startpos depth 3 = 1,403 nodes, depth 4 = 5,584),
  and the same 6500±25% node budget was the datagen teacher; (3) the
  `[0,5]` SPRT over 2400 games resolves ±12.6 Elo, below retrain noise
  (~7–10 Elo), so promotions were noise tails (winner's curse).

### Search v2 (PVS, aspiration, LMR, pruning, SEE, countermove)

`crates/engine/src/search.rs`:

- Principal variation search (null-window scouts + full re-search) at root
  and interior nodes; aspiration windows (±30 cp, widened 4x on fail).
- Log-based late move reductions (PV gets one ply less), exempting TT/killer
  moves; late move pruning of quiets at depth ≤ 3 on non-PV nodes; futility
  pruning of quiets at depth ≤ 4; RFP extended to depth ≤ 5.
- Static exchange evaluation (`see`) + delta pruning in quiescence search
  (skips losing captures and captures that cannot reach alpha), plus a
  countermove heuristic in move ordering (and countermove table update on
  quiet cutoffs).

SPRT at 5000 nodes vs the previous engine (`engines/engine-presearch`), both
with the incumbent net, 332 games (17 s):

| Engine | Depth-10 bench nodes (3 FENs) | Bench wall | Mean depth @ 5000 nodes (60 book FENs) |
|---|---:|---:|---:|
| pre-search | 6,362,634 | 780 ms | 2.83 (max 5) |
| search v2 | 985,513 | 223 ms | **4.35** (max 6) |

- Result: **61.0% (171W/98L/63D), Elo +77.66 ± 35.75, LLR 3.02 — H1 accepted**
  (`logs/sprt_search1_vs_baseline.log`). Startpos depth 7: 23,564 nodes (was
  55,063 at depth 6).
- H2H ladder after search v2 (`logs/h2h/20261225-011040`): 98.5% / 93.5% /
  74.0% / 60.5% / 25.0% vs SF-1320/1500/1800/2100/2400 (previous: 96.5 / 86.5
  / 74.0 / 54.0 / 19.5), i.e. ~**+36 Elo** over 500 games and ~2174–2209
  estimated at the top bands.

### Training-signal experiments (current 204-shard window, new engine)

Candidates trained on `data/replay` (21.1M est. positions, including the 12
gen-55 shards generated by the new search) and measured against the gen-51
incumbent in fixed-length 1600-game matches at 5000 nodes unless noted
(`logs/exp-sprt-*.log`, `logs/exp-train-*.log`):

| Experiment | Result vs incumbent |
|---|---:|
| Reference (filters on, wdl 0, 16 sb, lr 1e-3) | −0.2 ± 14.9 |
| Filters off (checks + tactical) | −66.8 ± 15.0 |
| Tactical filter off only (check filter kept) | −70.7 ± 17.4 (1200 g) |
| Check filter off only | −14.8 ± 17.6 (1200 g) |
| wdl 0.05 / 0.10 / 0.25 | −9.4 ± 16.1 / −24.4 ± 15.6 / −75.9 ± 16.4 (1400 g) |
| 32 superbatches | −3.0 ± 14.8 |
| Warm start from `checkpoints/g51-16`, lr 3e-4 | +4.1 ± 14.8 |
| New-search labels vs old-search labels (12 shards each, 1.23M pos) | −8.0 ± 14.4 |
| 10 king-bucket inputs, 16 sb / 8 sb / 4 sb / 16 sb lr 5e-4 | −71.1 / −37.5 / −46.1 / −42.3 (all ± ~15) |

Conclusions: quiet-position filtering and pure eval targets remain clearly
best; WDL blends, unfiltered data, more epochs and from-scratch warm starts
did not help. Deeper labels at equal tiny data volume were neutral. The
input-bucket network is implemented and parity-exact (engine
`Network::InputBucketed`, `ChessBucketsMirrored` 10 buckets, 1,970,496-byte
export) but under this training recipe it fits labels slightly better (MAE
110.9 vs 111.6 on gen-48) and plays 37–71 Elo worse — parked as opt-in
(`--input-buckets true`, `HARNESS_INPUT_BUCKETS=1`) for more data /
regularisation work.

### Training pipeline / harness updates

- Trainer: `--filter-check`, `--filter-tactical` (default true),
  `--init-from <checkpoint>` warm start, `--input-buckets` (requires
  `--output-buckets 8`), `parity --fen` extra FENs; `vf_dump` debug example.
- Harness: default SPRT cap raised 1200 → **3000 rounds (6000 games, ~±8 Elo)**
  for the `[0,5]` gate; env knobs `HARNESS_FILTER_CHECK`,
  `HARNESS_FILTER_TACTICAL`, `HARNESS_INPUT_BUCKETS`, `HARNESS_OUTPUT_BUCKETS`,
  `HARNESS_INIT_FROM`; promoted checkpoints are copied to
  `checkpoints/incumbent` for warm starts.
- `scripts/exp_candidate.sh` runs train + fixed-length SPRT for experiments.

## Gen-55 harness run (search v2 + 6,000-game SPRT cap) and Stockfish-style filters

### Gen-55 end-to-end run (12,000 games, new search, 3,000-round SPRT cap)

- Datagen: 12,000 games, 12 threads, 6,500 nodes, 15.23B nodes, **450.9 s**
  (7.5 min), 1,229,253 positions (2,726 pos/s, 26.6 games/s), w/d/l
  4886/2347/4767. Search v2 is ~1.9× slower per node than pre-v2 at fixed
  nodes but reaches ~depth 4.3–5 instead of ~2.8–3.4.
- Window: 192 shards, 79.3 MB, 18,435,902 est. positions (144k/neuron).
- Train: 19,818,595 est. positions, 1,209 batches/superbatch × 16, filters
  quiet on, ~40 s. Parity OK (max 19.14 cp, mean 10.90).
- SPRT `[0,5]`, 6,000-game cap: **H0 accepted at 2,344 games**,
  46.48% (829W/994L/521D), **Elo −24.50 ± 12.18**, LLR −2.97 → candidate
  rejected (115 s). State: `NEXT_GEN=56, PROMOTIONS=11, LAST_GEN=55`.

### Stockfish-inspired trainer filters, loss and datagen experiments

All candidates trained on the current 192-shard window (gen 40–55, 19.8M
est. positions) with the search-v2 engine; matches are 1,600 games at 5,000
nodes, same opening seed (`srand 4001`), vs the gen-51 incumbent unless noted.
`ref55` = current defaults (mse loss, quiet filter, max-eval 31339).

| Candidate / config | vs incumbent | vs other |
|---|---:|---:|
| `ref55` defaults | −14.34 ± 15.29 | — |
| `--max-eval 1000` | −4.99 ± 15.07 | **+26.54 ± 14.81 vs ref55** |
| `--max-eval 1500` | — | +6.08 ± 14.58 vs ref55; +11.95 ± 14.47 vs me1000 |
| `--max-eval 600` | — | +1.95 ± 14.52 vs me1000 |
| `--max-eval 2000` | — | −24.36 ± 14.79 vs me1500 |
| `--max-eval 1000 --random-skip 0.33` | −8.04 ± 14.58 | — |
| `--max-eval 1000 --min-pieces 6 --min-ply 20` | — | −0.22 ± 14.65 vs me1000 |
| `--loss sf` (defaults) | −17.39 ± 15.56 | — |
| `--loss sf --max-eval 1000` | −1.09 ± 15.09 | +14.56 ± 14.81 vs ref55 |
| `--max-eval 1000 --wdl 0.05` | — | +4.78 ± 14.11 vs me1000 |
| `--max-eval 1000 --init-from checkpoints/g51-16 --lr 3e-4` | — | +11.73 ± 14.24 vs me1000 |
| `--max-eval 1500 --init-from checkpoints/g51-16 --lr 3e-4` | — | +4.99 ± 14.94 vs me1500 |
| 10 king-bucket inputs + `--max-eval 1000` | — | **−96.43 ± 15.82** vs me1000 |

Conclusions: the Stockfish-style decided-position filter (`max_eval≈1000`) is
the one consistent positive change (~+10–20 Elo vs the old default; 1000–1500
is the sweet spot, 2000 and unfiltered are worse). Random skipping, min-pieces,
`--loss sf` (power-law + asymmetric win-prob loss) and warm starts were neutral
or noisy-positive on top of it; WDL remains neutral; the 10-bucket input net is
still far weaker at this recipe. Adopted: `HARNESS_MAX_EVAL=1000` default;
SF loss/warm-start/random-skip remain opt-in flags.

### Datagen throughput sweep (1,200 games, 6,500 nodes, seed 9001, incumbent net)

| Config | Wall | Positions | pos/s | Notes |
|---|---:|---:|---:|---|
| hash 16 MB, 12 threads (old openings off) | 53.4 s | 143,160 | 2,682 | baseline |
| hash 64 MB, 12 threads | 53.1 s | 141,361 | 2,663 | no change |
| hash 128 MB, 12 threads | 53.2 s | 137,412 | 2,583 | no change |
| hash 64 MB, 6 threads | 75.1 s | 141,986 | 1,889 | 12 threads still ~29% faster |
| `--nodes 4000` (new openings) | 19.9 s | 90,038 | 4,529 | shallow-label option |
| old uniform random opening plies | 53.4 s | 143,160 | 2,682 | 25.9% draws, 99.7% unique |
| new top-k openings, static-eval only | 34.0 s | 93,579 | 2,754 | 9.8% draws, 78 pos/game (too decisive) |
| new top-k openings, 256-node search verified | 44.1 s | 118,505 | 2,688 | 16.4% draws, 98.8 pos/game |

Hash size does not matter at this search depth; 12 threads remains better than
6. HyperLogLog unique-position stats show recorded positions are ~99.7% unique
with the opening book, so deduplication is unnecessary. The search-verified
top-k random openings (8 moves in first 20 plies, 50 cp window, 4 candidates,
256-node candidate search) are enabled by default; the static-eval-only variant
made games too short/decisive and was replaced.

### Gen-56 harness run (updated defaults: max-eval 1000 + random top-k openings)

- Datagen: 12,000 games, 12 threads, 6,500 nodes, 14.58B nodes, **427.5 s**,
  1,184,330 positions (2,770 pos/s, 28.1 games/s), w/d/l 5007/2121/4872,
  unique_pos~=1,182,368 (99.8%).
- Window: 192 shards, 79.5 MB, 18.49M est. positions. Train: 19.88M positions,
  16 sb, `max_eval=1000`, quiet filters, 42 s; parity OK (max 22.24 cp).
- SPRT `[0,5]`, full 6,000 games: 50.33% (2346W/2306L/1348D),
  **Elo +2.32 ± 7.63**, LLR 0.04 → not promoted at the cap (candidate
  discarded). State: `NEXT_GEN=57, PROMOTIONS=11, LAST_GEN=56`.
- This is the best candidate vs the gen-51 incumbent since the plateau (vs
  −24.5, −22.3, −11.9, +3.5 earlier), consistent with the filter change
  recovering ~+10–15 Elo of recipe quality, but the true gain is still within
  the `[0,5]` gate's noise floor.

### SWA and soft-skip follow-ups

- `scripts/swa.py` averages raw bullet checkpoints (`raw.bin` = 98,689 f32
  weights in export order) and quantises them to a plain 128-hidden `.bin`
  (`QA=255`, `QB=64`). `swa.py --check raw.bin quantised.bin` reproduces
  bullet's exported weight region byte-identically (the 62 trailing padding
  bytes in bullet's export are ignored).
- Trained with `--save-rate 4` on the current window (`max_eval=1000`,
  seed 2001): averaging checkpoints {4,8,12,16} vs the final single net gave
  **+11.51 ± 14.73 Elo**; averaging the last two {12,16} gave
  **+13.47 ± 14.06 Elo** (1,600 games each). Adopted: harness trains with
  `--save-rate 4`, runs the parity gate, verifies `swa.py --check` against the
  final checkpoint, then averages the last `HARNESS_SWA_LAST` (2) checkpoints
  into the candidate (`HARNESS_SWA=1` default; skipped for non-plain or
  `SUPERBATCHES < 8`).
- `--smart-skip true` (soft piece-count spline + early-ply acceptance ramp +
  `--decided-accept 0.3`, using `ViriFilter::Custom`) scored
  **−203.53 ± 18.12 Elo** vs `max_eval=1000` (1,600 games). **Correction
  (later):** bullet's `ViriFilter::Custom` expects `true` = keep (it negates
  the callback before viriformat's `should_filter`), while `smart_skip_filter`
  (and the new `aux_filter`) returned `true` = skip — so the old `--smart-skip`
  run was inverted (it kept the early/decided positions and dropped the quiet
  ones), which explains the huge loss. Fixed with a `smart_skip_keep` adapter
  (and `aux_filter` returns keep semantics); the old number is invalid for the
  intended filter and smart-skip remains opt-in/untested after the fix.
- `--save-rate N` is a trainer option; `HARNESS_SWA` / `HARNESS_SWA_LAST`
  control the harness averaging.

### Wider plain network H=256 (node-limited matches make the extra width free)

- Engine supports `Network::PlainLarge` (`(768 -> 256) x 2 -> 1`, boxed,
  394,816-byte export) alongside all 128-wide variants, auto-detected by file
  size; `AccumulatorLarge`, `init_accumulators_large`, `evaluate_large`,
  `evaluate_fast_large`, and a dedicated 256-wide incremental update path
  (`update_accumulators_large`). `dot_screlu_avx2` now takes slices.
- Found and fixed a real bug while validating: null-move pruning copied the
  128-wide accumulator stack but not the 256-wide one (`acc_stack_large`),
  which made the net lose every game (−856 Elo) until fixed; the synthetic
  large-net search parity test was strengthened to depth 4 so NMP is covered.
- Trainer: `--hidden 128|256` (plain output only), runtime hidden width in all
  builders and parity. `scripts/swa.py` now handles both widths.
- Trained `--hidden 256 --max-eval 1000` (16 sb, 51 s, 394,816 bytes, parity OK
  max 18.5 cp, mean 7.67 cp; `vf_validate` gen-55 shard MAE 108.2 / RMSE
  199.8 / corr 0.890). 1,600-game matches at 5,000 nodes: **+17.39 ± 14.79**
  vs the 128-wide `max_eval=1000` net, **+6.73 ± 14.85** vs the gen-51
  incumbent. Harness default is now `HARNESS_HIDDEN=256`; H=512 not
  implemented.

### Datagen NPS / 4k-node labels, QAT, pentanomial SPRT

- **LMR lookup table**: replaced the per-candidate `f64::ln` calls in
  `lmr()` with a precomputed table (clamped depth 1..32, move 1..63). Datagen
  benchmark (1,200 games, 6,500 nodes, 12 threads, hash 16, seed 9001):
  53.4 s → **51.7 s** (~+3% nodes/s). No profiler (`perf`) is available in
  this WSL image, so deeper hot-path work was not done.
- **4k-node label test**: 12,000 games at 4,000 nodes took 255.3 s and
  produced 1,183,735 positions (4,636 pos/s) vs 427.5 s / 1,184,330 positions
  (2,770 pos/s) for 6,500 nodes — **1.67× faster generation**. Training on
  12 shards from each (16 sb, `max_eval=1000`, 128 hidden) and matching the
  two nets (1,600 games, 5,000 nodes): 4,000-node labels scored
  **−22.40 ± 15.24 Elo** vs 6,500-node labels at equal data volume. Decision:
  keep 6,500 nodes.
- **QAT** (`--qat true`): fake-quantised l0/l1 weights and biases with
  straight-through gradients (`faux_quantise(QA/QB)`, l1 weights clipped to
  ±2.0). Trained H=256 QAT net (54.4 s, parity OK) vs the non-QAT H=256 net
  (same seed/config): **−25.02 ± 14.30 Elo** → QAT stays opt-in/off by default
  (`HARNESS_QAT=0`).
- **Pentanomial SPRT**: `scripts/pentanomial_sprt.py` reduces a fastchess PGN
  to colour-reversed pairs (Round+FEN), reports pentanomial counts, pair-score
  Elo CI and the normal-approximation paired SPRT LLR. Validated on
  `logs/sprt-gen-56.pgn`: 6,000 games → 3,000 pairs, counts
  `[408, 564, 1058, 520, 450]`, Elo **+2.32 ± 7.63** (identical to fastchess),
  LLR −0.06.

### Horizontal-mirroring data augmentation (datagen)

- `datagen --mirror-augment` writes a horizontally mirrored copy of every game
  that contains no castling move (files a↔h, castling K↔Q/k↔q, ep file flipped;
  games with castling are skipped because mirrored castling from a non-e-file
  king is not legal standard chess). `mirror_fen`/`mirror_viri_move`/
  `make_mirrored_game` with a roundtrip legality test.
- Because ~79% of self-play games contain castling, the augmentation adds
  ~21% extra positions (12,000-game run: 1,188,801 originals → 6.0 MB shards
  vs 5.0 MB plain, 418.5 s). Training on this augmented 12k-game set (128
  hidden, `max_eval=1000`, 16 sb) beat the plain gen-56 12-shard candidate
  (same recipe/seed) by **+24.58 ± 15.14 Elo** (1,600 games) — note the two
  sets are different games, so part of this is game-sampling noise, but it is
  consistent with the CPW mirroring benefit. Harness default:
  `HARNESS_MIRROR=1`.
- Bucket-net retry: the 10-king-bucket input net was re-tested with
  `max_eval=1000` and remains strongly negative (−96.4 ± 15.8 Elo); it stays
  parked as opt-in. Threat features and Syzygy tablebases remain future work
  (not implemented).


### Syzygy tablebases (<= 5 pieces)

- `scripts/fetch_syzygy.sh` downloads the Lichess 3-4-5 WDL (`.rtbw`) and DTZ
  (`.rtbz`) tables (145 + 145 files) from
  `https://tablebase.lichess.ovh/tables/standard/3-4-5-{wdl,dtz}/` into
  `third_party/syzygy/` (resumable; background job). Completed: 290 files,
  939 MB, `SYZYGY_DOWNLOAD_DONE rc=0`.
- Engine (`crates/engine/src/syzygy.rs`): `shakmaty` + `shakmaty-syzygy`
  probing, loaded from `SYZYGY_PATH` or the UCI `SyzygyPath` option. Positions
  with 3–5 pieces are probed in `negamax` and `qsearch`: a proven win/loss
  returns `±(TB_WIN - ply)` (`TB_WIN = 25_000`), draws return 0.
- Datagen: `--syzygy DIR` (or `SYZYGY_PATH`) adjudicates games as soon as they
  enter <= 5-piece tablebase range, ending endgames early with exact outcomes.
- Harness: exports `SYZYGY_PATH` automatically when `third_party/syzygy`
  contains the tables (both fastchess engines and datagen inherit it).
- Unit tests cover FEN→shakmaty conversion and KQK win/loss/draw probes
  (`cargo test --release -p engine syzygy` with `SYZYGY_PATH` set: both pass);
  UCI smoke on KQK/KRK reports `score cp 24999`; datagen `--syzygy` 40-game
  smoke run adjudicated without error.
- `Wdl::signum()` maps cursed wins / blessed losses to ±1, so datagen
  adjudication is WDL-based (not 50-move-rule DTZ-exact).

### Threat features (Stockfish `FullThreats`-style, opt-in)

- Engine `crates/engine/src/threats.rs`: 59,808 threat inputs following
  Stockfish's layout (`lut1[attacker][attacked][from<to] + lut2[pt][from][to]`,
  king-file horizontal mirror orientation, valid target categories). Same-type
  non-pawn attacks are kept in both directions (Stockfish semi-excludes one
  direction) so the active count is identical for both perspectives, which
  bullet's paired stm/ntm `SparseInputType` API requires.
- `NetworkThreats` / `NetworkThreatsLarge` (768+59,808 inputs, 128/256 hidden,
  plain output; 15,508,288 / 31,016,512-byte exports) with incremental
  relation-diff accumulator updates and a full refresh of the moving side's
  perspective on king moves. Unit tests verify the relation diff against
  from-scratch reference eval on castling, en passant, promotion, captures and
  a 300-ply random playout, and trainer/engine feature-list equality on 10
  FENs (both perspectives).
- Trainer: `--threats true` selects `Chess768Threats`; `trainer parity`
  auto-detects threat nets (smoke net max diff 14.17 cp, mean 3.68 cp;
  16-superbatch nets `PARITY OK`). `scripts/swa.py` extended to threat layouts
  (raw→quantised weight region byte-identical). Harness knob
  `HARNESS_THREATS` (default 0).
- **Result: negative at this data scale.** Same replay window, same seed,
  same recipe (H=128, 16 sb, max_eval 1000, SWA last 2):
  - threat vs plain candidate: **−104.87 ± 20.45 Elo** (1,000 games, 5000
    nodes); training loss much lower (0.00103 vs 0.00299) → overfits.
  - with bullet `init_with_effective_input_size(768)`: −161.92 ± 23.56 Elo
    (800 games), worse.
  - 4-superbatch threat net vs 16-superbatch plain: −47.63 ± 21.79 Elo (800
    games), still negative.
  - Cost: 16-sb training 205.7 s vs 41.6 s plain (~5×); engine bench
    1.05M nps vs 4.19M (~4× slower) due to per-move relation enumeration/diff.
  - The plain control itself scored −32.23 ± 20.81 Elo vs the incumbent on
    this replay window (seed/window noise), so the same-data threat-vs-plain
    comparison is the meaningful one. Kept opt-in, not adopted.

### DTZ tablebase scoring

- `Syzygy::probe_score(board)` probes DTZ and converts with
  `Wdl::from_dtz(dtz + halfmove_clock)`: winning positions score
  `TB_WIN - |dtz|` (so the search prefers faster zeroing), losing positions
  `-(TB_WIN - |dtz|)`, draws and 50-move-cursed/blessed positions score `0`.
  Falls back to the old WDL `TB_WIN - ply` scoring if DTZ is unavailable.
- UCI option `SyzygyDtz` (default true) toggles DTZ vs WDL-only scoring for A/B
  SPRT testing.

### Datagen efficiency and data quality

- Training-filter pass rate measured on the old 192-shard replay window
  (18.32M positions) with `trainer/examples/filter_stats.rs`: **56.6% pass**;
  rejected: 20.4% `|eval| >= 1000`, 16.7% tactical, 4.9% in check, 1.4%
  `ply < 16`, 0.1% `pieces < 4`. 43% of old datagen search CPU produced
  labels the trainer discarded.
- **Tiered search** (`datagen --tiered --cheap-nodes 1500`): positions whose
  labels the filter discards (ply < min-ply, in check, low material) get the
  cheap budget; quiet trainable positions get the deep `--nodes` budget.
- **Score stop**: `SearchLimits.score_stop` soft-stops iterative deepening
  after depth >= 4 once `|score| >= max_eval` (used by tiered datagen and
  relabeling) so decided labels do not consume the full deep budget.
- **Relabel mode**: `datagen --relabel-in DIR --out DIR --nodes N
  [--relabel-contested CP]` deep-searches trainable positions in existing
  shards (parallel over files, TT reused within a game) and writes updated
  evals; supports two-pass "cheap play, deep relabel" workflows.
- **Filter-aware storage** (`--store-trainable`): only positions passing the
  training filter are written. Games are split into maximal contiguous runs,
  each stored as a `Game` whose initial position keeps the original
  ply/fullmove, so the loader reconstructs boards exactly and ~99.9% of stored
  positions pass the filter. Same bytes hold ~1.8x more trainable positions.
- **Suffix mirroring**: mirroring now starts at the first position where
  neither side has castling rights (standard castling requires the king on the
  e-file), so nearly every game contributes mirrored suffix positions (plus
  full mirrors when castling rights are already gone, e.g. many UHO openings).
- **Opening diversity**: `data/UHO_Lichess_4852_v1.epd` (extracted from the
  zip; 2.63M lines) is loaded for datagen when present
  (`HARNESS_DATAGEN_BOOK`), while SPRT keeps `data/book.epd`. Note:
  `data/book.epd` was already byte-identical to the UHO Lichess 4852 book, so
  opening diversity was effectively already in use; this item is plumbing.
- **Exact TB samples** (`--tb-samples N --tb-label-cp 900`): when a game ends
  in <=5-piece range, an N-ply random-move sample game is appended with each
  position labeled by its exact Syzygy WDL signum times 900 (draws 0), no
  search cost; mirrored suffix included.
- Harness defaults updated: 24,000 games, 576 shards / 1024 MB window, UHO
  datagen book, tiered search, trainable-only storage, 4-ply TB samples,
  suffix mirror, warm start `auto`; the scale log now reports the configured
  `$HIDDEN` (was hardcoded 128).

### Training / architecture options

- `--entry-weight-contested F --entry-weight-sigma CP`: bullet
  `datapoint_weight_function` weighting `1 + F * exp(-(score/sigma)^2)`
  (emphasizes contested positions).
- `--aux-frac F`: custom filter that deterministically keeps fraction F of
  positions the builtin filter would drop for tactical/check/high-eval
  reasons (hash-based sampling).
- `--hidden 512`: `NetworkPlainHuge` (789,568-byte export), `AccumulatorHuge`,
  huge accumulator stack and AVX2/scalar parity; `swa.py` supports the layout.
- `--compact-threats true`: compact 3,840-input threat block (attacked piece
  type x square x color x attacker type) via `Chess768CompactThreats` /
  `NetworkCompactThreats` (1,180,480-byte export), parity + accumulator tests
  and SWA support.
- **Learned move-ordering policy**: `engine::policy::Policy` (linear model,
  29,440 weights over piece/from/to, from/to, piece/to, piece/from features,
  magic `CBOTPOL1`), trained by `policy_trainer` from the recorded best moves
  of `.vf` games (pairwise logistic loss). Loaded via UCI `PolicyFile` /
  `POLICY_FILE` (harness `HARNESS_POLICY=1` exports `nets/policy.bin`); the
  engine adds its bonus (clamped to +/-50k) to non-killer/counter/TT quiet
  moves. Full replay training: 18.2M sampled positions, 6,494 nonzero weights;
  bench depth-12 nodes 2.67M -> 2.09M (-22%).
- **Search tuning knobs**: environment variables (`SEARCH_RFP_MARGIN`,
  `SEARCH_RFP_DEPTH`, `SEARCH_FUT_MARGIN`, `SEARCH_FUT_BASE`,
  `SEARCH_FUT_DEPTH`, `SEARCH_NMP_BASE`, `SEARCH_NMP_DIV`,
  `SEARCH_NMP_MIN_DEPTH`, `SEARCH_LMR_A`, `SEARCH_LMR_B`,
  `SEARCH_LMP1/2/3`, `SEARCH_ASP_DELTA`, `SEARCH_DELTA_MARGIN`) allowing
  SPRT/SPSA tuning without recompiling; defaults reproduce the old constants.

### Experiments: datagen CPU allocation, data quality, trainer options, search tuning

**Methodology note.** Initial single-generation trainings (16 superbatches on
one fresh 16k-game dataset alone, ~1.5M positions, 16-32 epochs) had ~13x
fewer training samples than the harness recipe (the 192-shard replay window
holds ~10.4M trainable positions and the trainer auto-batches-per-superbatch
gives ~2 passes/superbatch, ~330M samples over 16 superbatches). Those nets
were badly undertrained (-200 Elo vs incumbent) and are not used for
conclusions. All results below use the harness-realistic protocol: replay
window + new generation dataset, 16 superbatches, auto batches/superbatch,
SWA of the last 2 checkpoints. Screening matches are 1,000 games at 5,000
nodes on `data/book.epd` unless noted; vs-incumbent matches are 1,600 games
(CI ~+/-19 Elo for 1,000 games, ~+/-15 Elo for 1,600).

Datasets (12 threads, incumbent eval, `data/book.epd` = UHO Lichess 4852):

| set | games | search | stored positions | nodes | time |
|---|---|---|---|---|---|
| D0 old-style control | 16,000 | uniform 6,500 | 1,450,037 (55.5% pass -> 804,895 trainable) | 17.83B | 859 s |
| D1 free wins (suffix mirror + store-trainable + 4-ply TB samples) | 16,000 | uniform 6,500 | 1,475,760 (99.9% pass) | 17.85B | 802 s |
| D2 deep, half quantity | 8,000 | uniform 13,000 | 737,385 | 17.69B | 816 s |
| D3 tiered (cheap 2,000 / deep 13,000, score-stop) | 16,000 | tiered | 1,468,897 | 25.90B | 1,111 s |

D1 composition: 804,895 original trainable positions + ~656,600 mirrored
suffix duplicates (~44%) + 12,586 TB-sample positions (0.85%, <=5 pieces).
`data/book.epd` was already byte-identical to the UHO Lichess 4852 book.

Results (positive = first option stronger):

- **Free data-quality wins (D1 vs D0)**: c1 vs c0 **-39.78 +/- 18.51**;
  removing <=5-piece TB samples (`--min-pieces 6`) gained **+26.81 +/- 18.94**
  vs c1 and was +7.99 +/- 19.10 vs c0 -> TB samples likely hurt (0.85% of data
  with +/-900 extreme labels). Default `HARNESS_TB_SAMPLES=0`; mirroring stays
  on (earlier isolated tests: +24.6 +/- 15.1 and single-generation +36.6 +/- 19.7).
- **Depth vs quantity at equal datagen nodes (D2 vs D1)**: **+6.25 +/- 18.56**
  (neutral; deeper labels on half the positions are not better).
- **Tiered budget (D3 vs D1)**: **+22.27 +/- 18.64** (D3 used 45% more nodes
  because iteration completion overshoots around deep searches); combined with
  the other winning knobs it produced the best candidate.
- **Aux tactical/high-eval subset (`--aux-frac 0.1`)**: **+33.81 +/- 19.39**.
- **Priority entry weighting (`--entry-weight-contested 1.0`)**: **+31.70 +/- 19.30**.
- **2x passes/superbatch (`--passes-per-superbatch 2.0`)**: **+32.41 +/- 18.34**
  vs c1; **+31.57 +/- 14.82 vs incumbent** (c1pass2).
- **Warm start (`--init-from checkpoints/g57-16`)**: +22.62 +/- 18.93 vs c1;
  **+24.36 +/- 14.58 vs incumbent** (c1warm). Harness `INIT_FROM=auto` falls
  back to the newest size-matching `checkpoints/g*` checkpoint.
- **WDL retest (`--wdl 0.05`)**: +14.60 +/- 18.73 vs c1 (not significant;
  stays opt-in, default 0).
- **H=512 vs H=256**: -2.78 +/- 19.62 (neutral at this data scale; opt-in).
- **H=128 vs H=256**: +10.77 +/- 18.52 (within noise).
- **Compact threats (768+3,840 inputs) vs plain H=128**: **-60.00 +/- 19.60**
  (negative, like FullThreats; opt-in).
- **Combined best knobs** (aux 0.1 + weight 1.0 + 2x passes + warm start):
  - on D1: cbest_d1 **-19.78 +/- 14.61 vs incumbent** (-21.92 +/- 18.63 vs
    c1pass2) — TB samples appear to poison the aux/weight combination.
  - on D3: **cbest_d3 +43.22 +/- 15.30 vs incumbent** (1,600 games) and
    +44.72 +/- 18.03 vs cbest_d1 — best candidate; adopted as the harness
    default recipe (16k games, tiered deep 13k / cheap 2k, suffix mirror,
    store-trainable, TB samples off, aux 0.1, weight 1.0, passes 2.0, warm
    start auto, H=256, policy on).
- **Learned move-ordering policy**: **+18.47 +/- 13.94** (1,600 games, same
  incumbent net, policy on vs off); bench depth-12 nodes 2.67M -> 2.09M.
  Enabled by default when `nets/policy.bin` exists (`HARNESS_POLICY=1`).
- **DTZ tablebase scoring**: **+55.00 +/- 5.17** (2,000 games, DTZ vs WDL-only,
  same net, Syzygy active). Default on (`SyzygyDtz=true`).
- **Search tuning** (env-overridden engine vs default, incumbent net, 5,000
  nodes; 800 games unless noted): lmr_b18 +0.43 +/- 19.41; lmr_b28 -7.82 +/-
  19.24; rfp90 +22.18 +/- 20.93; rfp150 -3.91 +/- 18.92; fut90 +4.34 +/- 18.31;
  fut150 +15.65 +/- 17.39; nmp1 -21.31 +/- 20.08; lmp_hi (6/10/16) +52.51 +/-
  20.33; lmp_lo (3/5/9) -73.16 +/- 19.82; delta150 +2.17 +/- 18.80.
  Confirmations: lmp_hi **+47.55 +/- 13.15** (2,000 games); lmp_hi2 (8/13/20)
  +52.51 +/- 17.18 (1,000); lmp_hi+rfp90 +66.46 +/- 18.37 (1,000);
  lmp_hi+fut150 +57.86 +/- 18.76 (1,000); lmp+rfp90+fut150 +64.80 +/- 14.46
  (1,600); **lmp2+rfp90 (8/13/20, RFP 90) +71.12 +/- 14.81** (1,600);
  lmp2+rfp90+fut150 +51.85 +/- 14.77 (1,600, worse than without futility).
  Adopted as search defaults: `lmp1/2/3 = 8/13/20`, `rfp_margin = 90`
  (futility margins unchanged).

### Generation 58: plateau broken (promotion)

Harness run with the adopted stack: 16,000-game tiered datagen (13,000 deep /
2,000 cheap, score-stop, suffix mirror, store-trainable, TB samples off, UHO
book = book.epd, Syzygy DTZ on), window 204 shards / 97.7 MB (22.7M stored
positions), H=256 training with aux-frac 0.1, entry-weight-contested 1.0,
2.0 passes/superbatch (trainer auto bps), SWA last 2 checkpoints, warm start
auto from `checkpoints/g57-16`, parity OK (394,816 bytes), SPRT with policy
enabled (+18.5 Elo both sides) and DTZ default:

- **candidate vs incumbent: +33.03 +/- 13.04 Elo**, 1,994 games, W/D/L
  837/509/648 (54.74%), LLR 2.97 -> **H1 accepted** (first promotion since
  gen-51; `PROMOTIONS=12`).
- New incumbent: `nets/incumbent.bin`, sha256
  `7ac99fae4227b689fa5491f16cf67ee527798eadbe54f90331b059f001ea966b`
  (H=256, 394,816 bytes, SWA); state now `NEXT_GEN=59, PROMOTIONS=12,
  LAST_GEN=58`; `checkpoints/incumbent` holds the gen-58 checkpoint for
  automatic warm starts.

**Post-gen-58 default change:** the harness deep budget `HARNESS_NODES` was
lowered from 13,000 to **6,500** (cheap nodes kept at 2,000) to trade back
datagen CPU: tiered at 6.5k/2k averages ~0.57*6.5k + 0.43*2k = ~4.5k nodes per
position (about 30% fewer nodes than the old uniform 6.5k baseline, versus
+45% for the 13k deep default), while still giving trainable positions the
full 6.5k deep search and score-stop. Gen-59 onward uses tiered 6.5k / 2k;
the gen-58 promotion used 13k deep.
