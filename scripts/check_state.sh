#!/usr/bin/env bash
export PATH="$HOME/.cargo/bin:$PATH"
echo "--- ps ---"
ps aux | grep -E 'apt|dpkg|unpack' | grep -v grep || true
echo "--- tools ---"
for t in cc gcc g++ make cmake nvcc ld; do
  printf '%-8s %s\n' "$t" "$(command -v "$t" || echo MISSING)"
done
ls -la /usr/bin/cc /etc/alternatives/cc 2>&1
echo "--- nvcc ---"
ls -d /usr/local/cuda* /usr/lib/nvidia-cuda-toolkit 2>&1
echo "--- dpkg ---"
dpkg --audit 2>&1 | head -30
