#!/usr/bin/env bash
# Confirmation matches for the search-tuning winners.
set -uo pipefail
cd /home/angelo/chessbot
ROOT=$(pwd)
export SYZYGY_PATH="$ROOT/third_party/syzygy"
OUT="$ROOT/logs/exp-tuning-confirm.txt"
: > "$OUT"
WRAP="$ROOT/logs/eng_wrappers"
mkdir -p "$WRAP"

mk_wrapper() {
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
  printf '%-16s | %s | %s\n' "$label" "$elo" "$games" | tee -a "$OUT"
}

LMPHI="SEARCH_LMP1=6 SEARCH_LMP2=10 SEARCH_LMP3=16"
tv lmp_hi_confirm "$(mk_wrapper lmp_hi_c $LMPHI)" 1000 6701
tv lmp_hi2 "$(mk_wrapper lmp_hi2 SEARCH_LMP1=8 SEARCH_LMP2=13 SEARCH_LMP3=20)" 500 6702
tv lmp_hi_rfp90 "$(mk_wrapper lmp_hi_rfp90 $LMPHI SEARCH_RFP_MARGIN=90)" 500 6703
tv lmp_hi_fut150 "$(mk_wrapper lmp_hi_fut150 $LMPHI SEARCH_FUT_MARGIN=150 SEARCH_FUT_BASE=80)" 500 6704
echo "EXP_TUNING_CONFIRM_DONE"
