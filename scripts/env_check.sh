#!/usr/bin/env bash
set -u
echo "== user/host"; whoami; uname -a
echo "== repo fs"; df -hT /home/angelo/chessbot | tail -1
echo "== tools"
for t in rustc cargo nvcc gcc g++ make cmake ninja git curl; do
  printf "%-8s %s\n" "$t" "$(command -v "$t" || echo MISSING)"
done
"$HOME/.cargo/bin/rustc" --version 2>/dev/null || true
"$HOME/.cargo/bin/cargo" --version 2>/dev/null || true
nvcc --version 2>/dev/null | tail -2 || true
echo "== cpu"; nproc; lscpu | grep -E "Model name|Flags" | cut -c1-220
echo "== mem"; free -h
echo "== gpu"; nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv,noheader 2>/dev/null || nvidia-smi -L
