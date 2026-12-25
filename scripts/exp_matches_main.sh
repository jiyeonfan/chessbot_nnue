#!/usr/bin/env bash
# SPRT-style screening matches for the training experiments (5000 nodes,
# 6 concurrent, book.epd openings). Results are appended to logs/exp-results.txt.
set -uo pipefail
cd /home/angelo/chessbot
ROOT=$(pwd)
export SYZYGY_PATH="$ROOT/third_party/syzygy"
OUT="$ROOT/logs/exp-results.txt"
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
  printf '%-18s | %s | %s\n' "$label" "$elo" "$games" | tee -a "$OUT"
}

eng() { echo "-engine cmd=./target/release/engine name=$1 option.Hash=32 option.EvalFile=$2 ${3:-}"; }

m() { # label rounds srand netA netB
  local label=$1 rounds=$2 srand=$3 a=$4 b=$5
  fc "$label" "$rounds" "$srand" \
    -engine cmd="$ROOT/target/release/engine" name=A option.Hash=32 option.EvalFile="$a" \
    -engine cmd="$ROOT/target/release/engine" name=B option.Hash=32 option.EvalFile="$b"
}

# --- Data / label experiments (all vs E1 baseline unless noted) ---
m e1_vs_e0 500 6101 nets/exp-e1.bin nets/exp-e0.bin
m e2_vs_e1 500 6102 nets/exp-e2.bin nets/exp-e1.bin
m e2_vs_e0 500 6103 nets/exp-e2.bin nets/exp-e0.bin
m e3_vs_e1 500 6104 nets/exp-e3.bin nets/exp-e1.bin
m e3_vs_e0 500 6105 nets/exp-e3.bin nets/exp-e0.bin
m vwdl_vs_e1 500 6106 nets/exp-vwdl.bin nets/exp-e1.bin
m vaux_vs_e1 500 6107 nets/exp-vaux.bin nets/exp-e1.bin
m vweight_vs_e1 500 6108 nets/exp-vweight.bin nets/exp-e1.bin
m vwarm_vs_e1 500 6109 nets/exp-vwarm.bin nets/exp-e1.bin
m compact_vs_p128 500 6110 nets/exp-compact.bin nets/exp-plain128.bin
m p128_vs_e1 500 6111 nets/exp-plain128.bin nets/exp-e1.bin
m h512_vs_e1 500 6112 nets/exp-h512.bin nets/exp-e1.bin

# --- Learned move-ordering policy: incumbent net with vs without policy ---
fc policy_vs_nopolicy 800 6201 \
  -engine cmd="$ROOT/target/release/engine" name=policy option.Hash=32 option.EvalFile="$ROOT/nets/incumbent.bin" option.PolicyFile="$ROOT/nets/policy.bin" \
  -engine cmd="$ROOT/target/release/engine" name=base option.Hash=32 option.EvalFile="$ROOT/nets/incumbent.bin"

# --- DTZ tablebase scoring: default (DTZ) vs WDL-only ---
fc dtz_vs_wdl 1000 6202 \
  -engine cmd="$ROOT/target/release/engine" name=dtz option.Hash=32 option.EvalFile="$ROOT/nets/incumbent.bin" \
  -engine cmd="$ROOT/target/release/engine" name=wdl option.Hash=32 option.EvalFile="$ROOT/nets/incumbent.bin" option.SyzygyDtz=false

echo "EXP_MATCHES_MAIN_DONE"
