#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.cargo/bin:$PATH"
cd /home/angelo/chessbot
cargo build --release -p engine 2>&1 | tail -2
cp target/release/engine engines/engine-search
echo "=== bench new depth 10 ==="
./engines/engine-search bench 10 2>&1 | tee logs/bench_search_d10.log
echo "=== SPRT search-improved vs baseline (equal nodes) ==="
./fastchess \
  -engine cmd=./engines/engine-search name=search option.Hash=32 \
  -engine cmd=./engines/engine-baseline name=baseline option.Hash=32 \
  -each proto=uci tc=10+0.1 nodes=5000 \
  -rounds 200 -games 2 -concurrency 6 \
  -openings file=data/book.epd format=epd order=random \
  -sprt elo0=0 elo1=15 alpha=0.05 beta=0.05 \
  -srand 21 -maxmoves 300 -recover \
  2>&1 | tee logs/sprt_search_vs_baseline.log | tail -25
