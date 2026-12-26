#!/usr/bin/env bash
# Follow-up trainings: equal-step and longer-training controls for the
# data/label/warm-start comparisons.
set -uo pipefail
cd /home/angelo/chessbot
ROOT=$(pwd)

train_bps() { # name data seed bps extra...
  local name=$1 data=$2 seed=$3 bps=$4; shift 4
  local out="$ROOT/nets/exp-$name"
  local ck="$ROOT/checkpoints/exp-$name"
  local log="$ROOT/logs/exp-train-$name.log"
  rm -rf "$ck" "$out.bin" "${out}-raw.bin"
  ./target/release/trainer \
    --data "$data" --out "${out}-raw.bin" \
    --superbatches 16 --batches-per-superbatch "$bps" --batch-size 16384 --threads 4 --buffer-mb 256 \
    --checkpoints "$ck" --net-id "$name" --seed "$seed" \
    --min-ply 16 --lr 0.001 --wdl 0.0 --filter-check true --filter-tactical true \
    --max-eval 1000 --min-pieces 4 --loss mse --hidden 256 --save-rate 4 \
    "$@" > "$log" 2>&1
  local par
  par=$(./target/release/trainer parity "$ck/$name-16" --net "${out}-raw.bin" 2>&1 | tail -1)
  python3 scripts/swa.py --out "$out.bin" "$ck/$name-12/raw.bin" "$ck/$name-16/raw.bin" >/dev/null 2>&1
  local loss
  loss=$(sed 's/\x1b\[[0-9;]*m//g' "$log" | grep -oE 'superbatch 16 \|.*running loss [0-9.]+' | tail -1 | sed -E 's/.*running loss ([0-9.]+)/\1/')
  echo "TRAINED $name data=$(basename "$data") bps=$bps loss=$loss parity=[$par]"
}

D=$ROOT/data/exp-data
train_bps e0b "$D/d0" 5801 90
train_bps e2b "$D/d2" 5801 90
train_bps e1b "$D/d1" 5801 180
echo "EXP_TRAIN_FOLLOWUP_DONE"
