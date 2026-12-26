#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.cargo/bin:$PATH"
cd /home/angelo/chessbot
cargo build --release -p trainer 2>&1 | tail -2
rm -rf checkpoints_buckets8
./target/release/trainer \
  --data data/replay \
  --out nets/bucket8_test.bin \
  --superbatches 2 \
  --batch-size 16384 \
  --threads 4 \
  --buffer-mb 256 \
  --checkpoints checkpoints_buckets8 \
  --net-id b8 \
  --seed 1001 \
  --min-ply 16 \
  --lr 0.001 \
  --wdl 0.75 \
  --output-buckets 8 2>&1 | tail -8
ls -l nets/bucket8_test.bin
./target/release/trainer parity checkpoints_buckets8/b8-2 --net nets/bucket8_test.bin 2>&1 | tail -4
