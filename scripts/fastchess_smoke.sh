#!/usr/bin/env bash
cd /home/angelo/chessbot
START=$(date +%s)
./fastchess \
  -engine cmd=./target/release/engine name=candidate option.Hash=16 option.EvalFile=nets/candidate_test.bin \
  -engine cmd=./target/release/engine name=baseline option.Hash=16 \
  -each proto=uci tc=10+0.1 nodes=5000 \
  -rounds 1 -games 2 -concurrency 2 \
  -openings file=data/book.epd format=epd order=random \
  -srand 1 -maxmoves 200 -recover 2>&1 | tail -40
echo "elapsed: $(( $(date +%s) - START ))s"
