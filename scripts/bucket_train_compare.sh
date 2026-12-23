#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.cargo/bin:$PATH"
cd /home/angelo/chessbot
cargo build --release -p trainer 2>&1 | tail -1
rm -rf checkpoints_plain4 checkpoints_bucket8_4 nets/plain4.bin nets/bucket8_4.bin

run_one() {
  local label="$1"
  shift
  local start end elapsed
  start=$(date +%s%N)
  ./target/release/trainer \
    --data data/replay \
    --out "nets/${label}.bin" \
    --superbatches 4 \
    --batch-size 16384 \
    --threads 4 \
    --buffer-mb 256 \
    --checkpoints "checkpoints_${label}" \
    --net-id "$label" \
    --seed 1001 \
    --min-ply 16 \
    --lr 0.001 \
    --wdl 0.75 \
    "$@" >"logs/train_${label}.log" 2>&1
  end=$(date +%s%N)
  elapsed=$(( (end - start) / 1000000 ))
  echo "=== $label elapsed_ms=$elapsed size=$(stat -c %s nets/${label}.bin) ==="
  python3 - "$label" <<'PY'
import re, sys
label = sys.argv[1]
text = open(f"logs/train_{label}.log", errors="replace").read()
text = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", text)
matches = re.findall(r"superbatch (\d+) \|[^\n]*running loss ([0-9.]+)", text)
for sb, loss in matches:
    print(f"  superbatch {sb}: running_loss={loss}")
PY
  ./target/release/trainer parity "checkpoints_${label}/${label}-4" --net "nets/${label}.bin" 2>&1 | tail -2
}

run_one plain4 --output-buckets 1
run_one bucket8_4 --output-buckets 8
