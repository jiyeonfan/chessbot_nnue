#!/usr/bin/env bash
# Follow-up screening matches: equal-step data comparison, depth-vs-quantity at
# equal training steps, long scratch training, and warm start vs incumbent.
set -uo pipefail
cd /home/angelo/chessbot
ROOT=$(pwd)
export SYZYGY_PATH="$ROOT/third_party/syzygy"
OUT="$ROOT/logs/exp-results-followup.txt"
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
  printf '%-22s | %s | %s\n' "$label" "$elo" "$games" | tee -a "$OUT"
}

m() { # label rounds srand netA netB
  local label=$1 rounds=$2 srand=$3 a=$4 b=$5
  fc "$label" "$rounds" "$srand" \
    -engine cmd="$ROOT/target/release/engine" name=A option.Hash=32 option.EvalFile="$a" \
    -engine cmd="$ROOT/target/release/engine" name=B option.Hash=32 option.EvalFile="$b"
}

m e1_vs_e0b 500 6401 nets/exp-e1.bin nets/exp-e0b.bin
m e2b_vs_e1 500 6402 nets/exp-e2b.bin nets/exp-e1.bin
m e1b_vs_e1 500 6403 nets/exp-e1b.bin nets/exp-e1.bin
m e1b_vs_vwarm 500 6404 nets/exp-e1b.bin nets/exp-vwarm.bin
m vwarm_vs_incumbent 800 6405 nets/exp-vwarm.bin nets/incumbent.bin
m e1b_vs_incumbent 800 6406 nets/exp-e1b.bin nets/incumbent.bin
echo "EXP_MATCHES_FOLLOWUP_DONE"
