#!/usr/bin/env bash
# Screening matches for the combined-window retrain (replay window + new data).
set -uo pipefail
cd /home/angelo/chessbot
ROOT=$(pwd)
export SYZYGY_PATH="$ROOT/third_party/syzygy"
OUT="$ROOT/logs/exp-results-combined.txt"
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

m() { # label rounds srand netA netB
  local label=$1 rounds=$2 srand=$3 a=$4 b=$5
  fc "$label" "$rounds" "$srand" \
    -engine cmd="$ROOT/target/release/engine" name=A option.Hash=32 option.EvalFile="$a" \
    -engine cmd="$ROOT/target/release/engine" name=B option.Hash=32 option.EvalFile="$b"
}

m c1_vs_c0 500 6501 nets/exp-c1.bin nets/exp-c0.bin
m c2_vs_c1 500 6502 nets/exp-c2.bin nets/exp-c1.bin
m c3_vs_c1 500 6503 nets/exp-c3.bin nets/exp-c1.bin
m c1wdl_vs_c1 500 6504 nets/exp-c1wdl.bin nets/exp-c1.bin
m c1aux_vs_c1 500 6505 nets/exp-c1aux.bin nets/exp-c1.bin
m c1weight_vs_c1 500 6506 nets/exp-c1weight.bin nets/exp-c1.bin
m c1warm_vs_c1 500 6507 nets/exp-c1warm.bin nets/exp-c1.bin
m c1compact_vs_p128 500 6508 nets/exp-c1compact.bin nets/exp-c1p128.bin
m c1p128_vs_c1 500 6509 nets/exp-c1p128.bin nets/exp-c1.bin
m c1h512_vs_c1 500 6510 nets/exp-c1h512.bin nets/exp-c1.bin
m c1pass2_vs_c1 500 6511 nets/exp-c1pass2.bin nets/exp-c1.bin
m c1_vs_incumbent 800 6512 nets/exp-c1.bin nets/incumbent.bin
m c0_vs_incumbent 800 6513 nets/exp-c0.bin nets/incumbent.bin
m c1warm_vs_incumbent 800 6514 nets/exp-c1warm.bin nets/incumbent.bin
m c1pass2_vs_incumbent 800 6515 nets/exp-c1pass2.bin nets/incumbent.bin
echo "EXP_MATCHES_COMBINED_DONE"
