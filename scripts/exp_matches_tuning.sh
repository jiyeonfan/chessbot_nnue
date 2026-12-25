#!/usr/bin/env bash
# Search parameter screening: each variant engine (env overrides via wrapper
# scripts) vs the default engine, same incumbent net, 5000 nodes.
set -uo pipefail
cd /home/angelo/chessbot
ROOT=$(pwd)
export SYZYGY_PATH="$ROOT/third_party/syzygy"
OUT="$ROOT/logs/exp-tuning.txt"
: > "$OUT"
WRAP="$ROOT/logs/eng_wrappers"
mkdir -p "$WRAP"

mk_wrapper() { # name env-assignments...
  local name=$1; shift
  local w="$WRAP/eng_$name.sh"
  {
    echo '#!/bin/sh'
    echo "export $*"
    echo "exec $ROOT/target/release/engine"
  } > "$w"
  chmod +x "$w"
  echo "$w"
}

tv() { # label wrapper rounds srand
  local label=$1 wrap=$2 rounds=$3 srand=$4
  local log="$ROOT/logs/exp-tune-$label.log"
  ./fastchess \
    -engine cmd="$wrap" name=var option.Hash=32 option.EvalFile="$ROOT/nets/incumbent.bin" \
    -engine cmd="$ROOT/target/release/engine" name=base option.Hash=32 option.EvalFile="$ROOT/nets/incumbent.bin" \
    -each proto=uci tc=10+0.1 nodes=5000 \
    -rounds "$rounds" -games 2 -concurrency 6 \
    -openings file=data/book.epd format=epd order=random \
    -srand "$srand" -maxmoves 300 -recover > "$log" 2>&1
  local elo games
  elo=$(grep -E "^Elo:" "$log" | tail -1)
  games=$(grep -E "^Games:" "$log" | tail -1)
  printf '%-14s | %s | %s\n' "$label" "$elo" "$games" | tee -a "$OUT"
}

tv lmr_b18 "$(mk_wrapper lmr_b18 SEARCH_LMR_B=1.8)" 400 6301
tv lmr_b28 "$(mk_wrapper lmr_b28 SEARCH_LMR_B=2.8)" 400 6302
tv rfp90 "$(mk_wrapper rfp90 SEARCH_RFP_MARGIN=90)" 400 6303
tv rfp150 "$(mk_wrapper rfp150 SEARCH_RFP_MARGIN=150)" 400 6304
tv fut90 "$(mk_wrapper fut90 SEARCH_FUT_MARGIN=90 SEARCH_FUT_BASE=40)" 400 6305
tv fut150 "$(mk_wrapper fut150 SEARCH_FUT_MARGIN=150 SEARCH_FUT_BASE=80)" 400 6306
tv nmp1 "$(mk_wrapper nmp1 SEARCH_NMP_BASE=1)" 400 6307
tv lmp_hi "$(mk_wrapper lmp_hi SEARCH_LMP1=6 SEARCH_LMP2=10 SEARCH_LMP3=16)" 400 6308
tv lmp_lo "$(mk_wrapper lmp_lo SEARCH_LMP1=3 SEARCH_LMP2=5 SEARCH_LMP3=9)" 400 6309
tv delta150 "$(mk_wrapper delta150 SEARCH_DELTA_MARGIN=150)" 400 6310
echo "EXP_MATCHES_TUNING_DONE"
