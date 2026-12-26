#!/usr/bin/env bash
# Retrains the experiment matrix with the harness-realistic protocol: the
# current 192-shard replay window plus the new generation dataset, 16
# superbatches at the trainer's auto batches-per-superbatch (~2 passes over
# trainable positions per superbatch, ~320M samples), SWA last 2, parity gate.
set -uo pipefail
cd /home/angelo/chessbot
ROOT=$(pwd)
COMB="$ROOT/data/exp-comb"
mkdir -p "$COMB"

mk_comb() { # name dataset-dir
  local name=$1 ds=$2 dir="$COMB/$1"
  rm -rf "$dir"
  mkdir -p "$dir"
  for f in "$ROOT"/data/replay/*.vf; do
    ln -sf "$f" "$dir/$(basename "$f")"
  done
  if [ -n "$ds" ]; then
    for f in "$ds"/*.vf; do
      ln -sf "$f" "$dir/$(basename "$f")"
    done
  fi
}

train_cand() { # name comb-dir extra...
  local name=$1 data=$2; shift 2
  local out="$ROOT/nets/exp-$name"
  local ck="$ROOT/checkpoints/exp-$name"
  local log="$ROOT/logs/exp-train-$name.log"
  rm -rf "$ck" "$out.bin" "${out}-raw.bin"
  ./target/release/trainer \
    --data "$data" --out "${out}-raw.bin" \
    --superbatches 16 --batch-size 16384 --threads 4 --buffer-mb 256 \
    --checkpoints "$ck" --net-id "$name" --seed 5801 \
    --min-ply 16 --lr 0.001 --wdl 0.0 --filter-check true --filter-tactical true \
    --max-eval 1000 --min-pieces 4 --loss mse --hidden 256 --save-rate 4 \
    "$@" > "$log" 2>&1
  local par
  par=$(./target/release/trainer parity "$ck/$name-16" --net "${out}-raw.bin" 2>&1 | tail -1)
  python3 scripts/swa.py --out "$out.bin" "$ck/$name-12/raw.bin" "$ck/$name-16/raw.bin" >/dev/null 2>&1
  local loss bps
  loss=$(sed 's/\x1b\[[0-9;]*m//g' "$log" | grep -oE 'superbatch 16 \|.*running loss [0-9.]+' | tail -1 | sed -E 's/.*running loss ([0-9.]+)/\1/')
  bps=$(sed 's/\x1b\[[0-9;]*m//g' "$log" | grep -oE 'batches_per_superbatch=[0-9]+' | head -1)
  echo "TRAINED $name data=$(basename "$data") $bps loss=$loss parity=[$par]" | tee -a "$ROOT/logs/exp-comb-trained.txt"
}

D=$ROOT/data/exp-data
mk_comb c0 "$D/d0"
mk_comb c1 "$D/d1"
mk_comb c2 "$D/d2"
mk_comb c3 "$D/d3"
: > "$ROOT/logs/exp-comb-trained.txt"

train_cand c0 "$COMB/c0"
train_cand c1 "$COMB/c1"
train_cand c2 "$COMB/c2"
train_cand c3 "$COMB/c3"
train_cand c1wdl "$COMB/c1" --wdl 0.05
train_cand c1aux "$COMB/c1" --aux-frac 0.1
train_cand c1weight "$COMB/c1" --entry-weight-contested 1.0 --entry-weight-sigma 150
train_cand c1warm "$COMB/c1" --init-from "$ROOT/checkpoints/g57-16"
train_cand c1p128 "$COMB/c1" --hidden 128
train_cand c1compact "$COMB/c1" --hidden 128 --compact-threats true
train_cand c1h512 "$COMB/c1" --hidden 512
train_cand c1pass2 "$COMB/c1" --passes-per-superbatch 2.0
echo "EXP_TRAIN_COMBINED_DONE"
