#!/usr/bin/env bash
# Generates experiment datasets D0-D3 for depth-vs-quantity, tiered-budget,
# and free-data-quality-wins experiments.
set -uo pipefail
cd /home/angelo/chessbot
ROOT=$(pwd)
OUT=$ROOT/data/exp-data
mkdir -p "$OUT"
COMMON=(--threads 12 --hash 16 --eval nets/incumbent.bin --syzygy third_party/syzygy
  --max-eval 1000 --min-ply 16 --min-pieces 4 --filter-check true --filter-tactical true)
NEW=(--book data/UHO_Lichess_4852_v1.epd --mirror-augment --store-trainable --tb-samples 4 --tb-label-cp 900)

run() {
  local name=$1; shift
  local log="$ROOT/logs/exp-datagen-$name.log"
  rm -rf "$OUT/$name"
  mkdir -p "$OUT/$name"
  echo "=== $name start $(date -u +%H:%M:%S)"
  ./target/release/datagen "$@" --out "$OUT/$name/gen-$name.vf" > "$log" 2>&1
  grep -E "^TOTAL" "$log" | tail -1
  echo "=== $name done $(date -u +%H:%M:%S)"
}

# D0: old-style control (uniform 6500, book.epd, no mirror, no trainable
# storage, no TB samples), 16000 games.
run d0 "${COMMON[@]}" --games 16000 --nodes 6500 --seed 5801 --book data/book.epd
# D1: new free wins (UHO book, suffix mirror, store-trainable, TB samples),
# uniform 6500, 16000 games (baseline for A/B/D).
run d1 "${COMMON[@]}" "${NEW[@]}" --games 16000 --nodes 6500 --seed 5801
# D2: deep labels, half the games (equal total search nodes to D1).
run d2 "${COMMON[@]}" "${NEW[@]}" --games 8000 --nodes 13000 --seed 5801
# D3: tiered budget (cheap 2000 for discarded labels, deep 13000 for trainable),
# 16000 games.
run d3 "${COMMON[@]}" "${NEW[@]}" --games 16000 --nodes 13000 --cheap-nodes 2000 --tiered --seed 5801
echo "EXP_DATA_GEN_DONE"
