#!/usr/bin/env bash
# Train an experiment candidate on the current replay window and measure it
# against the incumbent with a fixed-length fastchess match at 5000 nodes.
#
# Usage: scripts/exp_candidate.sh <tag> <rounds> <superbatches> <lr> <wdl> <filter_check> <filter_tactical> <init_from|->
set -euo pipefail
export PATH="$HOME/.cargo/bin:$PATH"
cd "$(dirname "$0")/.."

TAG="$1"
ROUNDS="$2"
SB="$3"
LR="$4"
WDL="$5"
FC="$6"
FT="$7"
INIT="$8"
shift 8
EXTRA_TRAIN_ARGS=("$@")

NET="nets/exp-${TAG}.bin"
TRAIN_LOG="logs/exp-train-${TAG}.log"
SPRT_LOG="logs/exp-sprt-${TAG}.log"

init_args=()
if [ "$INIT" != "-" ]; then
  init_args=(--init-from "$INIT")
fi

./target/release/trainer \
  --data data/replay \
  --out "$NET" \
  --superbatches "$SB" \
  --batch-size 16384 \
  --threads 4 \
  --buffer-mb 256 \
  --checkpoints checkpoints/exp \
  --net-id "$TAG" \
  --seed 2001 \
  --min-ply 16 \
  --lr "$LR" \
  --wdl "$WDL" \
  --filter-check "$FC" \
  --filter-tactical "$FT" \
  "${init_args[@]}" "${EXTRA_TRAIN_ARGS[@]}" >"$TRAIN_LOG" 2>&1

sed 's/\x1b\[[0-9;]*m//g' "$TRAIN_LOG" | grep -E "^trainer:|superbatch [0-9]+ \||exported" | tail -3

./fastchess \
  -engine cmd=./target/release/engine name=candidate option.Hash=32 option.EvalFile="$NET" \
  -engine cmd=./target/release/engine name=incumbent option.Hash=32 option.EvalFile=nets/incumbent.bin \
  -each proto=uci tc=10+0.1 nodes=5000 \
  -rounds "$ROUNDS" -games 2 -concurrency 6 \
  -openings file=data/book.epd format=epd order=random \
  -srand 4001 -maxmoves 300 -recover \
  -pgnout file="logs/exp-sprt-${TAG}.pgn" \
  2>&1 | tee "$SPRT_LOG" | grep -E "^Elo:|^Games:|^LOS:" | tail -3
