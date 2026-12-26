#!/usr/bin/env bash
# Trains all experiment candidates on the D0-D3 datasets (16 superbatches,
# SWA of last two checkpoints, parity checked on the raw export).
# Batches per superbatch is set from the measured trainable position count so
# each superbatch is ~one pass over the dataset's trainable positions (the
# trainer's byte-based auto heuristic overcounts unfiltered shards).
set -uo pipefail
cd /home/angelo/chessbot
ROOT=$(pwd)
export PATH="$HOME/.cargo/bin:$PATH"
cargo build --release -p trainer --example filter_stats >/dev/null 2>&1

BPS_CACHE="$ROOT/logs/exp-bps.txt"
: > "$BPS_CACHE"

bps_for() { # dataset dir -> batches per superbatch (>=1)
  local data=$1 pass bps
  pass=$(./target/release/examples/filter_stats "$data" 1000 | head -1 | grep -oE 'pass=[0-9]+' | cut -d= -f2)
  bps=$(( (pass + 16383) / 16384 ))
  if [ "$bps" -lt 1 ]; then bps=1; fi
  echo "$bps"
}

train_cand() {
  local name=$1 data=$2 seed=$3; shift 3
  local out="$ROOT/nets/exp-$name"
  local ck="$ROOT/checkpoints/exp-$name"
  local log="$ROOT/logs/exp-train-$name.log"
  local bps
  bps=$(bps_for "$data")
  rm -rf "$ck" "$out.bin" "${out}-raw.bin"
  ./target/release/trainer \
    --data "$data" --out "${out}-raw.bin" \
    --superbatches 16 --batches-per-superbatch "$bps" --batch-size 16384 --threads 4 --buffer-mb 256 \
    --checkpoints "$ck" --net-id "$name" --seed "$seed" \
    --min-ply 16 --lr 0.001 --wdl 0.0 --filter-check true --filter-tactical true \
    --max-eval 1000 --min-pieces 4 --loss mse --hidden 256 --save-rate 4 \
    "$@" > "$log" 2>&1
  local raw_size
  raw_size=$(stat -c %s "${out}-raw.bin" 2>/dev/null || echo 0)
  local par
  par=$(./target/release/trainer parity "$ck/$name-16" --net "${out}-raw.bin" 2>&1 | tail -1)
  python3 scripts/swa.py --out "$out.bin" "$ck/$name-12/raw.bin" "$ck/$name-16/raw.bin" >/dev/null 2>&1
  local swa_size
  swa_size=$(stat -c %s "$out.bin" 2>/dev/null || echo 0)
  local loss
  loss=$(sed 's/\x1b\[[0-9;]*m//g' "$log" | grep -oE 'superbatch 16 \|.*running loss [0-9.]+' | tail -1 | sed -E 's/.*running loss ([0-9.]+)/\1/')
  echo "TRAINED $name data=$(basename "$data") bps=$bps raw=$raw_size swa=$swa_size loss=$loss parity=[$par]" | tee -a "$BPS_CACHE"
}

D=$ROOT/data/exp-data
train_cand e0 "$D/d0" 5801
train_cand e1 "$D/d1" 5801
train_cand e2 "$D/d2" 5801
train_cand e3 "$D/d3" 5801
train_cand vwdl "$D/d1" 5801 --wdl 0.05
train_cand vaux "$D/d1" 5801 --aux-frac 0.1
train_cand vweight "$D/d1" 5801 --entry-weight-contested 1.0 --entry-weight-sigma 150
train_cand vwarm "$D/d1" 5801 --init-from "$ROOT/checkpoints/g57-16"
train_cand plain128 "$D/d1" 5801 --hidden 128
train_cand compact "$D/d1" 5801 --hidden 128 --compact-threats true
train_cand h512 "$D/d1" 5801 --hidden 512
echo "EXP_TRAIN_ALL_DONE"
