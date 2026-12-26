#!/usr/bin/env bash
cd /home/angelo/chessbot
export HARNESS_REPLAY_DIR="$PWD/data/smoke_replay"
export HARNESS_NETS_DIR="$PWD/nets/smoke"
export HARNESS_LOG_DIR="$PWD/logs/smoke"
export HARNESS_CHECKPOINT_DIR="$PWD/checkpoints_smoke"
export HARNESS_GAMES=120
export HARNESS_NODES=1200
export HARNESS_DATAGEN_THREADS=6
export HARNESS_SUPERBATCHES=1
export HARNESS_BATCHES_PER_SB=8
export HARNESS_BATCH_SIZE=2048
export HARNESS_TRAIN_THREADS=2
export HARNESS_TRAIN_BUFFER_MB=32
export HARNESS_SPRT_ROUNDS=60
export HARNESS_SPRT_NODES=800
export HARNESS_SPRT_CONCURRENCY=6
START=$(date +%s)
./harness.sh
echo "harness smoke elapsed: $(( $(date +%s) - START ))s"
