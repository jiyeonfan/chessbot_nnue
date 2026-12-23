#!/usr/bin/env bash
export PATH="$HOME/.cargo/bin:$PATH"
cd /home/angelo/chessbot
rm -rf checkpoints_test
time ./target/release/trainer --data data --out nets/candidate_test.bin --superbatches 1 --batches-per-superbatch 16 --batch-size 4096 --buffer-mb 32 --threads 2 --checkpoints checkpoints_test --net-id testnet --min-ply 16 2>&1 | tail -40
ls -la nets/candidate_test.bin checkpoints_test/testnet-1/ 2>&1
