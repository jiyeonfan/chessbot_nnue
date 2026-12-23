#!/usr/bin/env bash
export PATH="$HOME/.cargo/bin:$PATH"
echo "--- tools ---"
for t in gcc g++ make cmake nvcc cargo rustc; do
  printf '%-8s %s\n' "$t" "$(command -v "$t" || echo MISSING)"
done
echo "--- apt/dpkg running ---"
ps aux | grep -E 'apt-get|dpkg|unpack' | grep -v grep || true
echo "--- repo ---"
ls -la /home/angelo/chessbot
