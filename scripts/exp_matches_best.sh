#!/usr/bin/env bash
# Matches for the TB-sample ablation and combined best-knob candidates.
set -uo pipefail
cd /home/angelo/chessbot
ROOT=$(pwd)
export SYZYGY_PATH="$ROOT/third_party/syzygy"
OUT="$ROOT/logs/exp-results-best.txt"
: > "$OUT"

fc() {
  local label=$1 rounds=$2 srand=$3; shift 3
  local log="$ROOT/logs/exp-match-$label.log"
  ./fastchess "$@" \
    -each proto=uci tc=10+0.1 nodes=5000 \
    -rounds "$rounds" -games 2 -concurrency 6 \
    -openings file=data/book.epd format=epd order=random \
    -srand "$srand" -maxmoves 300 -recover > "$log" 2>&1
  local elo games
  elo=$(grep -E "^Elo:" "$log" | tail -1)
  games=$(grep -E "^Games:" "$log" | tail -1)
  printf '%-24s | %s | %s\n' "$label" "$elo" "$games" | tee -a "$OUT"
}

m() {
  local label=$1 rounds=$2 srand=$3 a=$4 b=$5
  fc "$label" "$rounds" "$srand" \
    -engine cmd="$ROOT/target/release/engine" name=A option.Hash=32 option.EvalFile="$a" \
    -engine cmd="$ROOT/target/release/engine" name=B option.Hash=32 option.EvalFile="$b"
}

m c1notb_vs_c1 500 6601 nets/exp-c1notb.bin nets/exp-c1.bin
m c1notb_vs_c0 500 6602 nets/exp-c1notb.bin nets/exp-c0.bin
m cbest_d1_vs_incumbent 800 6603 nets/exp-cbest_d1.bin nets/incumbent.bin
m cbest_d3_vs_incumbent 800 6604 nets/exp-cbest_d3.bin nets/incumbent.bin
m cbest_d1_vs_c1pass2 500 6605 nets/exp-cbest_d1.bin nets/exp-c1pass2.bin
m cbest_d3_vs_cbest_d1 500 6606 nets/exp-cbest_d3.bin nets/exp-cbest_d1.bin
echo "EXP_MATCHES_BEST_DONE"
