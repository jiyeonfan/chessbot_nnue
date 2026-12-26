#!/usr/bin/env bash
# End-to-end self-play gating loop:
#   datagen (incumbent or PST) -> rolling replay window -> bullet CUDA trainer
#   -> fastchess SPRT (candidate vs incumbent) -> promote only on H1.
#
# Every stage is configurable through environment variables so a quick smoke
# iteration can run without touching the default replay window / nets.
set -euo pipefail
export PATH="$HOME/.cargo/bin:$PATH"

cd "$(dirname "$0")"
ROOT="$(pwd)"

# Optional Syzygy tablebases (<=5 pieces): engines and datagen pick up
# SYZYGY_PATH from the environment when the 3-4-5 tables are present.
if [ -z "${SYZYGY_PATH:-}" ] && [ -s "$ROOT/third_party/syzygy/KQvK.rtbw" ] && [ -s "$ROOT/third_party/syzygy/KQvK.rtbz" ]; then
  export SYZYGY_PATH="$ROOT/third_party/syzygy"
fi

# ---- Paths -----------------------------------------------------------------
REPLAY_DIR="${HARNESS_REPLAY_DIR:-$ROOT/data/replay}"
NETS_DIR="${HARNESS_NETS_DIR:-$ROOT/nets}"
LOG_DIR="${HARNESS_LOG_DIR:-$ROOT/logs}"
CHECKPOINT_DIR="${HARNESS_CHECKPOINT_DIR:-$ROOT/checkpoints}"
STATE_FILE="${HARNESS_STATE_FILE:-$LOG_DIR/harness_state.env}"
CANDIDATE="$NETS_DIR/candidate.bin"
INCUMBENT="$NETS_DIR/incumbent.bin"
ARCHIVE_DIR="$NETS_DIR/archive"
BOOK="${HARNESS_BOOK:-$ROOT/data/book.epd}"
ENGINE="$ROOT/target/release/engine"
DATAGEN="$ROOT/target/release/datagen"
TRAINER="$ROOT/target/release/trainer"
POLICY_TRAINER="$ROOT/target/release/policy_trainer"
FASTCHESS="$ROOT/fastchess"

mkdir -p "$REPLAY_DIR" "$NETS_DIR" "$LOG_DIR" "$ARCHIVE_DIR" "$CHECKPOINT_DIR"

# Learned move-ordering policy: enabled by default when $NETS_DIR/policy.bin
# exists (or HARNESS_POLICY_FILE points to one); the engines pick it up via
# POLICY_FILE. Set HARNESS_POLICY=0 to disable.
POLICY="${HARNESS_POLICY:-1}"
POLICY_FILE_CFG="${HARNESS_POLICY_FILE:-}"
export_policy_if_present() {
  if [ -z "${POLICY_FILE:-}" ] && [ "$POLICY" = "1" ]; then
    if [ -n "$POLICY_FILE_CFG" ] && [ -s "$POLICY_FILE_CFG" ]; then
      export POLICY_FILE="$POLICY_FILE_CFG"
    elif [ -s "$NETS_DIR/policy.bin" ]; then
      export POLICY_FILE="$NETS_DIR/policy.bin"
    fi
  fi
}
export_policy_if_present

# ---- State -----------------------------------------------------------------
NEXT_GEN=1
PROMOTIONS=0
if [ -f "$STATE_FILE" ]; then
  # shellcheck disable=SC1090
  source "$STATE_FILE"
  NEXT_GEN="${NEXT_GEN:-1}"
  PROMOTIONS="${PROMOTIONS:-0}"
fi
GEN="${HARNESS_GEN:-$NEXT_GEN}"

# ---- Tunables --------------------------------------------------------------
SEED="${HARNESS_SEED:-$((1000 + GEN))}"
DATAGEN_THREADS="${HARNESS_DATAGEN_THREADS:-12}"
DATAGEN_GAMES="${HARNESS_GAMES:-16000}"
DATAGEN_NODES="${HARNESS_NODES:-13000}"
DATAGEN_HASH="${HARNESS_DATAGEN_HASH:-16}"
WIN_STREAK="${HARNESS_WIN_STREAK:-6}"
OPENING_RANDOM_MOVES="${HARNESS_OPENING_RANDOM_MOVES:-8}"
OPENING_RANDOM_MAX_PLY="${HARNESS_OPENING_RANDOM_MAX_PLY:-20}"
OPENING_MARGIN="${HARNESS_OPENING_MARGIN:-50}"
OPENING_CANDIDATES="${HARNESS_OPENING_CANDIDATES:-4}"
MIRROR="${HARNESS_MIRROR:-1}"
# Tiered search: cheap search for positions whose labels the training filter
# discards, deep (--nodes) search with score-stop for trainable positions.
TIERED="${HARNESS_TIERED:-1}"
CHEAP_NODES="${HARNESS_CHEAP_NODES:-2000}"
# Write only positions passing the training filter (splits games into runs).
STORE_TRAINABLE="${HARNESS_STORE_TRAINABLE:-1}"
# Append N-ply Syzygy-labeled sample games at <=5-piece game end. Default off:
# a 0.85%-of-data ablation showed removing them gained +26.8 +/- 18.9 Elo.
TB_SAMPLES="${HARNESS_TB_SAMPLES:-0}"
TB_LABEL_CP="${HARNESS_TB_LABEL_CP:-900}"
# Datagen opening book: UHO Lichess 4852 EPD when present (data/book.epd is
# byte-identical to it), else the SPRT book.
DATAGEN_BOOK="${HARNESS_DATAGEN_BOOK:-}"
if [ -z "$DATAGEN_BOOK" ]; then
  if [ -f "$ROOT/data/UHO_Lichess_4852_v1.epd" ]; then
    DATAGEN_BOOK="$ROOT/data/UHO_Lichess_4852_v1.epd"
  else
    DATAGEN_BOOK="$BOOK"
  fi
fi
# With 12 datagen threads, each 16,000-game generation writes 12 shards
# (~1.45M trainable positions with --store-trainable); 576 shards keeps ~48
# generations (~70M trainable positions) under the 1 GB byte cap.
MAX_SHARDS="${HARNESS_MAX_SHARDS:-576}"
MAX_DATA_MB="${HARNESS_MAX_DATA_MB:-1024}"
# Learned move-ordering policy training: "auto" trains $NETS_DIR/policy.bin
# from the replay window when it is missing, "1" retrains every generation,
# "0" never trains (an existing policy file is still exported when POLICY=1).
TRAIN_POLICY="${HARNESS_TRAIN_POLICY:-auto}"

TRAIN_THREADS="${HARNESS_TRAIN_THREADS:-4}"
TRAIN_BUFFER_MB="${HARNESS_TRAIN_BUFFER_MB:-256}"
TRAIN_BATCH_SIZE="${HARNESS_BATCH_SIZE:-16384}"
SUPERBATCHES="${HARNESS_SUPERBATCHES:-16}"
BATCHES_PER_SB="${HARNESS_BATCHES_PER_SB:-}"
# Multiplier on the auto batches-per-superbatch. Filter-aware storage removes
# the ~44% filtered positions the old byte heuristic counted, which halved the
# effective training epochs; 2.0 restores the old ~2 passes/superbatch.
PASSES_PER_SB="${HARNESS_PASSES_PER_SB:-2.0}"
MIN_PLY="${HARNESS_MIN_PLY:-16}"
LR="${HARNESS_LR:-0.001}"
# Pure eval distillation (the self-play shards already store search eval);
# blending in noisy low-depth self-play WDL targets hurt held-out accuracy.
WDL="${HARNESS_WDL:-0.0}"
# Keep the quiet-position filter: including checks/tactical positions cost
# 15-70 Elo in pure-eval distillation experiments (docs/RESULTS.md).
FILTER_CHECK="${HARNESS_FILTER_CHECK:-1}"
FILTER_TACTICAL="${HARNESS_FILTER_TACTICAL:-1}"
# Optional alternative architectures: 10 king-bucket inputs (needs more data
# / tuning; see docs/RESULTS.md) and 8 material output buckets.
HIDDEN="${HARNESS_HIDDEN:-256}"
QAT="${HARNESS_QAT:-0}"
# Opt-in Stockfish FullThreats-style threat inputs (768 + 59808 inputs).
# Tested negative at this data scale (-104.9 +/- 20.5 Elo vs plain, same data/seed).
THREATS="${HARNESS_THREATS:-0}"
# Opt-in compact threat inputs (768 + 3840 inputs, hidden 128 plain only).
COMPACT_THREATS="${HARNESS_COMPACT_THREATS:-0}"
INPUT_BUCKETS="${HARNESS_INPUT_BUCKETS:-0}"
OUTPUT_BUCKETS="${HARNESS_OUTPUT_BUCKETS:-1}"
if [ "$INPUT_BUCKETS" = "1" ]; then
  OUTPUT_BUCKETS=8
fi
# Auxiliary subset filter and priority entry weighting (trainer options).
AUX_FRAC="${HARNESS_AUX_FRAC:-0.1}"
WEIGHT_CONTESTED="${HARNESS_WEIGHT_CONTESTED:-1.0}"
WEIGHT_SIGMA="${HARNESS_WEIGHT_SIGMA:-150}"
# Warm start: "auto" (default) uses checkpoints/incumbent when its exported net
# matches the candidate architecture, else the newest size-matching
# checkpoints/g*/quantised.bin, else trains from scratch; empty disables.
INIT_FROM="${HARNESS_INIT_FROM:-auto}"
# Data-selection filters (Stockfish nnue-pytorch style): skip decided
# positions / low-material positions / random fraction, and loss function.
# Stockfish-style decided-position filter: drop |eval| >= 1000 cp. Direct
# paired matches on the 192-shard window: max_eval 1000 beat the old 31339
# default by +26.5 +/- 14.8 Elo (and 1500 by +12 +/- 14.5 over 1000).
MAX_EVAL="${HARNESS_MAX_EVAL:-1000}"
MIN_PIECES="${HARNESS_MIN_PIECES:-4}"
RANDOM_SKIP="${HARNESS_TRAIN_RANDOM_SKIP:-0.0}"
LOSS="${HARNESS_LOSS:-mse}"
LOSS_POW="${HARNESS_LOSS_POW:-2.434}"
LOSS_ASYM="${HARNESS_LOSS_ASYM:-0.2287}"
# Stochastic weight averaging: save checkpoints every SWA_SAVE_RATE
# superbatches and average the last SWA_LAST checkpoints into the candidate
# (supported for plain 128/256/512 and threat/compact nets; skipped for
# input-bucket nets, SUPERBATCHES < 8, or non-divisible save rates).
SWA="${HARNESS_SWA:-1}"
SWA_LAST="${HARNESS_SWA_LAST:-2}"
SWA_SAVE_RATE=4

if [ "$INIT_FROM" = "auto" ]; then
  INIT_FROM=""
  want_size=""
  if [ "$THREATS" = "1" ]; then
    if [ "$HIDDEN" = "256" ]; then want_size=31016512; else want_size=15508288; fi
  elif [ "$COMPACT_THREATS" = "1" ]; then want_size=1180480
  elif [ "$INPUT_BUCKETS" = "1" ]; then want_size=1970496
  elif [ "$OUTPUT_BUCKETS" = "8" ]; then want_size=201024
  elif [ "$HIDDEN" = "512" ]; then want_size=789568
  elif [ "$HIDDEN" = "256" ]; then want_size=394816
  else want_size=197440; fi
  if [ -f "$CHECKPOINT_DIR/incumbent/quantised.bin" ] \
    && [ "$(stat -c %s "$CHECKPOINT_DIR/incumbent/quantised.bin")" = "$want_size" ]; then
    INIT_FROM="$CHECKPOINT_DIR/incumbent"
  else
    # Fallback: newest checkpoint whose exported net matches the candidate size.
    while IFS= read -r q; do
      if [ "$(stat -c %s "$q")" = "$want_size" ]; then
        INIT_FROM="$(dirname "$q")"
        break
      fi
    done < <(ls -1t "$CHECKPOINT_DIR"/g*-*/quantised.bin 2>/dev/null)
  fi
fi

# rounds * 2 games (colour reversed). Retrain noise across seeds is ~7-10
# Elo and the [0, 5] SPRT has ~+-12.6 Elo resolution at 2400 games, so the
# cap is 3000 rounds (6000 games, ~+-8 Elo) to avoid promoting noise.
SPRT_ROUNDS="${HARNESS_SPRT_ROUNDS:-3000}"
SPRT_CONCURRENCY="${HARNESS_SPRT_CONCURRENCY:-6}"
SPRT_NODES="${HARNESS_SPRT_NODES:-5000}"
SPRT_TC="${HARNESS_SPRT_TC:-10+0.1}"
SPRT_HASH="${HARNESS_SPRT_HASH:-32}"
SPRT_ELO0="${HARNESS_SPRT_ELO0:-0}"
# Tighten once gains slow down: first 3 promotions use [0, 15], afterwards [0, 5].
if [ -n "${HARNESS_SPRT_ELO1:-}" ]; then
  SPRT_ELO1="$HARNESS_SPRT_ELO1"
elif [ "$PROMOTIONS" -ge 3 ]; then
  SPRT_ELO1=5
else
  SPRT_ELO1=15
fi
SPRT_ALPHA="${HARNESS_SPRT_ALPHA:-0.05}"
SPRT_BETA="${HARNESS_SPRT_BETA:-0.05}"

GEN_LOG="$LOG_DIR/gen-${GEN}.log"
SPRT_LOG="$LOG_DIR/sprt-gen-${GEN}.log"
SPRT_PGN="$LOG_DIR/sprt-gen-${GEN}.pgn"

log() {
  printf '[harness gen=%s %s] %s\n' "$GEN" "$(date +%Y-%m-%dT%H:%M:%S)" "$*" | tee -a "$GEN_LOG"
}

log "starting iteration: promotions=$PROMOTIONS sprt=[$SPRT_ELO0, $SPRT_ELO1] incumbent=$([ -f "$INCUMBENT" ] && echo yes || echo pst)"

# ---- Build (cheap if up to date) ------------------------------------------
cargo build --release -p engine -p datagen -p trainer >>"$GEN_LOG" 2>&1

# ---- 1. Self-play datagen --------------------------------------------------
eval_args=()
if [ -f "$INCUMBENT" ]; then
  eval_args=(--eval "$INCUMBENT")
fi
mirror_args=()
if [ "$MIRROR" = "1" ]; then
  mirror_args=(--mirror-augment)
fi
tier_args=()
if [ "$TIERED" = "1" ]; then
  tier_args=(--tiered --cheap-nodes "$CHEAP_NODES")
fi
store_args=()
if [ "$STORE_TRAINABLE" = "1" ]; then
  store_args=(--store-trainable)
fi
tb_args=()
if [ "$TB_SAMPLES" != "0" ]; then
  tb_args=(--tb-samples "$TB_SAMPLES" --tb-label-cp "$TB_LABEL_CP")
fi
SHARD_PREFIX="$REPLAY_DIR/gen-${GEN}-seed${SEED}"
rm -f "${SHARD_PREFIX}.vf" "${SHARD_PREFIX}"-t*.vf
log "datagen: games=$DATAGEN_GAMES nodes=$DATAGEN_NODES cheap_nodes=$CHEAP_NODES tiered=$TIERED store_trainable=$STORE_TRAINABLE tb_samples=$TB_SAMPLES mirror=$MIRROR threads=$DATAGEN_THREADS book=$DATAGEN_BOOK eval=$([ -f "$INCUMBENT" ] && echo "$INCUMBENT" || echo pst)"
"$DATAGEN" \
  --threads "$DATAGEN_THREADS" \
  --games "$DATAGEN_GAMES" \
  --nodes "$DATAGEN_NODES" \
  --hash "$DATAGEN_HASH" \
  --out "${SHARD_PREFIX}.vf" \
  --book "$DATAGEN_BOOK" \
  --seed "$SEED" \
  --win-streak "$WIN_STREAK" \
  --opening-random-moves "$OPENING_RANDOM_MOVES" \
  --opening-random-max-ply "$OPENING_RANDOM_MAX_PLY" \
  --opening-margin "$OPENING_MARGIN" \
  --opening-candidates "$OPENING_CANDIDATES" \
  --max-eval "$MAX_EVAL" \
  --min-ply "$MIN_PLY" \
  --min-pieces "$MIN_PIECES" \
  --filter-check "$FILTER_CHECK" \
  --filter-tactical "$FILTER_TACTICAL" \
  "${tier_args[@]}" \
  "${store_args[@]}" \
  "${tb_args[@]}" \
  "${mirror_args[@]}" \
  "${eval_args[@]}" >>"$GEN_LOG" 2>&1

# ---- 2. Rolling replay window ---------------------------------------------
# Keep at most MAX_SHARDS newest shards and at most MAX_DATA_MB total bytes.
mapfile -t shards < <(ls -1t "$REPLAY_DIR"/*.vf 2>/dev/null || true)
total_bytes=0
kept=0
for f in "${shards[@]}"; do
  [ -f "$f" ] || continue
  size=$(stat -c %s "$f")
  kept=$((kept + 1))
  if [ "$kept" -gt "$MAX_SHARDS" ] || [ $((total_bytes + size)) -gt $((MAX_DATA_MB * 1024 * 1024)) ]; then
    log "replay-window: pruning $(basename "$f") (${size} bytes)"
    rm -f "$f"
  else
    total_bytes=$((total_bytes + size))
  fi
done
shard_count=$(ls -1 "$REPLAY_DIR"/*.vf 2>/dev/null | wc -l)
# .vf shards are ~4.3 bytes per recorded position (32-byte game header + 4-byte pairs).
est_positions=$((total_bytes * 10 / 43))
threshold_positions=$((HIDDEN * 1000000))
log "replay-window: shards=$shard_count bytes=$total_bytes est_positions=$est_positions positions_per_neuron=$((est_positions / HIDDEN)) hidden=$HIDDEN max_shards=$MAX_SHARDS max_mb=$MAX_DATA_MB"
if [ "$est_positions" -ge "$threshold_positions" ]; then
  log "scale: replay meets 1M positions/neuron at hidden=$HIDDEN ($threshold_positions positions); ready to scale hidden layer"
else
  log "scale: hidden=$HIDDEN scaling deferred (need $threshold_positions positions for 1M/neuron, have $est_positions)"
fi

if [ "$shard_count" -eq 0 ]; then
  log "ERROR: no .vf shards in $REPLAY_DIR"
  exit 1
fi

# ---- 2b. Learned move-ordering policy (optional) ---------------------------
if [ "$TRAIN_POLICY" = "1" ] || { [ "$TRAIN_POLICY" = "auto" ] && [ ! -s "$NETS_DIR/policy.bin" ]; }; then
  log "policy: training $NETS_DIR/policy.bin from $REPLAY_DIR"
  if pol_out=$("$POLICY_TRAINER" --data "$REPLAY_DIR" --out "$NETS_DIR/policy.bin" \
      --negatives 2 --lr 0.05 --scale 2000 --seed "$SEED" 2>&1 | tee -a "$GEN_LOG" | tail -1); then
    log "policy: ${pol_out#policy: }"
  else
    log "WARN: policy_trainer failed; continuing without a new policy"
  fi
  export_policy_if_present
fi

# ---- 3. Train candidate ----------------------------------------------------
rm -f "$CANDIDATE"
train_extra=()
if [ -n "$BATCHES_PER_SB" ]; then
  train_extra=(--batches-per-superbatch "$BATCHES_PER_SB")
fi
if [ -n "$INIT_FROM" ]; then
  train_extra+=(--init-from "$INIT_FROM")
fi
swa_active=0
if [ "$SWA" = "1" ] && [ "$INPUT_BUCKETS" != "1" ] && [ "$OUTPUT_BUCKETS" = "1" ] \
  && [ "$SUPERBATCHES" -ge 8 ] && [ $((SUPERBATCHES % SWA_SAVE_RATE)) -eq 0 ] \
  && [ "$SWA_LAST" -ge 1 ]; then
  swa_active=1
  train_extra+=(--save-rate "$SWA_SAVE_RATE")
fi
log "train: superbatches=$SUPERBATCHES passes_per_sb=$PASSES_PER_SB batch_size=$TRAIN_BATCH_SIZE buffer_mb=$TRAIN_BUFFER_MB threads=$TRAIN_THREADS hidden=$HIDDEN qat=$QAT threats=$THREATS compact_threats=$COMPACT_THREATS filters=$FILTER_CHECK/$FILTER_TACTICAL max_eval=$MAX_EVAL min_pieces=$MIN_PIECES random_skip=$RANDOM_SKIP aux_frac=$AUX_FRAC weight_contested=$WEIGHT_CONTESTED loss=$LOSS input_buckets=$INPUT_BUCKETS output_buckets=$OUTPUT_BUCKETS init_from=${INIT_FROM:-scratch}"
"$TRAINER" \
  --data "$REPLAY_DIR" \
  --out "$CANDIDATE" \
  --superbatches "$SUPERBATCHES" \
  --passes-per-superbatch "$PASSES_PER_SB" \
  --batch-size "$TRAIN_BATCH_SIZE" \
  --threads "$TRAIN_THREADS" \
  --buffer-mb "$TRAIN_BUFFER_MB" \
  --checkpoints "$CHECKPOINT_DIR" \
  --net-id "g${GEN}" \
  --seed "$SEED" \
  --min-ply "$MIN_PLY" \
  --lr "$LR" \
  --wdl "$WDL" \
  --filter-check "$FILTER_CHECK" \
  --filter-tactical "$FILTER_TACTICAL" \
  --max-eval "$MAX_EVAL" \
  --min-pieces "$MIN_PIECES" \
  --random-skip "$RANDOM_SKIP" \
  --loss "$LOSS" \
  --loss-pow "$LOSS_POW" \
  --loss-asym "$LOSS_ASYM" \
  --hidden "$HIDDEN" \
  --qat "$QAT" \
  --aux-frac "$AUX_FRAC" \
  --entry-weight-contested "$WEIGHT_CONTESTED" \
  --entry-weight-sigma "$WEIGHT_SIGMA" \
  --input-buckets "$INPUT_BUCKETS" \
  --output-buckets "$OUTPUT_BUCKETS" \
  --threats "$THREATS" \
  --compact-threats "$COMPACT_THREATS" \
  "${train_extra[@]}" >>"$GEN_LOG" 2>&1

if [ ! -s "$CANDIDATE" ]; then
  log "ERROR: trainer did not produce $CANDIDATE"
  exit 1
fi
cand_sha=$(sha256sum "$CANDIDATE" | awk '{print $1}')
log "train: exported $CANDIDATE sha256=$cand_sha size=$(stat -c %s "$CANDIDATE")"

# Parity gate: engine quantized inference must match bullet's trainer eval.
CKPT_DIR="$CHECKPOINT_DIR/g${GEN}-${SUPERBATCHES}"
log "parity: checking $CANDIDATE against $CKPT_DIR"
"$TRAINER" parity "$CKPT_DIR" --net "$CANDIDATE" >>"$GEN_LOG" 2>&1

# ---- 3b. Optional SWA: average the last few checkpoints into the candidate ---
if [ "$swa_active" = "1" ]; then
  # Verify that our Python quantisation reproduces bullet's export exactly
  # (the weight region must be byte-identical; padding bytes are ignored).
  if ! python3 "$ROOT/scripts/swa.py" --check "$CKPT_DIR/raw.bin" "$CKPT_DIR/quantised.bin" >>"$GEN_LOG" 2>&1; then
    log "ERROR: SWA quantisation check failed"
    exit 1
  fi
  swa_args=()
  for ((k = SUPERBATCHES - (SWA_LAST - 1) * SWA_SAVE_RATE; k <= SUPERBATCHES; k += SWA_SAVE_RATE)); do
    swa_args+=("$CHECKPOINT_DIR/g${GEN}-${k}/raw.bin")
  done
  python3 "$ROOT/scripts/swa.py" --out "$CANDIDATE" "${swa_args[@]}" >>"$GEN_LOG" 2>&1
  cand_sha=$(sha256sum "$CANDIDATE" | awk '{print $1}')
  log "swa: averaged $(printf '%s ' "${swa_args[@]}") -> $CANDIDATE sha256=$cand_sha"
fi

# ---- 4. SPRT match: candidate vs incumbent (or PST for gen 1) -------------
if [ -f "$INCUMBENT" ]; then
  incumbent_opt=(option.EvalFile="$INCUMBENT")
  incumbent_name="incumbent"
else
  incumbent_opt=()
  incumbent_name="pst"
fi

log "sprt: candidate vs $incumbent_name rounds=$SPRT_ROUNDS nodes=$SPRT_NODES concurrency=$SPRT_CONCURRENCY bounds=[$SPRT_ELO0,$SPRT_ELO1] alpha=$SPRT_ALPHA beta=$SPRT_BETA policy=${POLICY_FILE:-off} syzygy=${SYZYGY_PATH:-off}"
set +e
"$FASTCHESS" \
  -engine cmd="$ENGINE" name=candidate option.Hash="$SPRT_HASH" option.EvalFile="$CANDIDATE" \
  -engine cmd="$ENGINE" name="$incumbent_name" option.Hash="$SPRT_HASH" "${incumbent_opt[@]}" \
  -each proto=uci tc="$SPRT_TC" nodes="$SPRT_NODES" \
  -rounds "$SPRT_ROUNDS" -games 2 -concurrency "$SPRT_CONCURRENCY" \
  -openings file="$BOOK" format=epd order=random \
  -sprt elo0="$SPRT_ELO0" elo1="$SPRT_ELO1" alpha="$SPRT_ALPHA" beta="$SPRT_BETA" \
  -srand "$SEED" -maxmoves 300 -recover -pgnout file="$SPRT_PGN" \
  2>&1 | tee "$SPRT_LOG" | tail -30
fc_status=${PIPESTATUS[0]}
set -e
if [ "$fc_status" -ne 0 ]; then
  log "ERROR: fastchess exited with status $fc_status"
  exit 1
fi

# ---- 5. Promote only on SPRT H1 -------------------------------------------
if grep -q "H1 was accepted" "$SPRT_LOG"; then
  if [ -f "$INCUMBENT" ]; then
    archive="$ARCHIVE_DIR/incumbent-gen${GEN}-$(date +%Y%m%d-%H%M%S).bin"
    cp "$INCUMBENT" "$archive"
    log "promote: archived previous incumbent -> $archive"
  fi
  cp "$CANDIDATE" "$INCUMBENT"
  cp "$CANDIDATE" "$ARCHIVE_DIR/incumbent-gen${GEN}.bin"
  # Keep the promoted checkpoint available for optional warm starts.
  rm -rf "$CHECKPOINT_DIR/incumbent"
  cp -r "$CKPT_DIR" "$CHECKPOINT_DIR/incumbent"
  PROMOTIONS=$((PROMOTIONS + 1))
  log "promote: H1 accepted, candidate -> $INCUMBENT (sha256=$cand_sha), total promotions=$PROMOTIONS"
else
  if grep -q "H0 was accepted" "$SPRT_LOG"; then
    log "reject: SPRT H0 accepted; candidate discarded"
  else
    log "reject: SPRT did not reach H1 within cap; candidate discarded"
  fi
  rm -f "$CANDIDATE"
fi

# ---- 6. Persist generation state ------------------------------------------
NEXT_GEN=$((GEN + 1))
cat >"$STATE_FILE" <<EOF
NEXT_GEN=$NEXT_GEN
PROMOTIONS=$PROMOTIONS
LAST_GEN=$GEN
EOF
log "done: next_gen=$NEXT_GEN promotions=$PROMOTIONS"
