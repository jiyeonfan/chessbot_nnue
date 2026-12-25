#!/usr/bin/env bash
# TB-sample ablation and combined best-knob candidates (replay window + new data).
set -uo pipefail
cd /home/angelo/chessbot
ROOT=$(pwd)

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
  local loss
  loss=$(sed 's/\x1b\[[0-9;]*m//g' "$log" | grep -oE 'superbatch 16 \|.*running loss [0-9.]+' | tail -1 | sed -E 's/.*running loss ([0-9.]+)/\1/')
  echo "TRAINED $name data=$(basename "$data") loss=$loss parity=[$par]" | tee -a "$ROOT/logs/exp-best-trained.txt"
}

COMB="$ROOT/data/exp-comb"
: > "$ROOT/logs/exp-best-trained.txt"
# Ablation: exclude <=5-piece TB sample positions via min-pieces 6.
train_cand c1notb "$COMB/c1" --min-pieces 6
# Combined best knobs on D1 and D3 data.
train_cand cbest_d1 "$COMB/c1" --aux-frac 0.1 --entry-weight-contested 1.0 --entry-weight-sigma 150 --passes-per-superbatch 2.0 --init-from "$ROOT/checkpoints/g57-16"
train_cand cbest_d3 "$COMB/c3" --aux-frac 0.1 --entry-weight-contested 1.0 --entry-weight-sigma 150 --passes-per-superbatch 2.0 --init-from "$ROOT/checkpoints/g57-16"
echo "EXP_TRAIN_BEST_DONE"
