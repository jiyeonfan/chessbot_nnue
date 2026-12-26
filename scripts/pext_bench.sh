#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.cargo/bin:$PATH"
cd /home/angelo/chessbot
mkdir -p engines logs
echo "=== build default ==="
cargo build --release -p engine 2>&1 | tail -2
cp target/release/engine engines/engine-default
echo "=== bench default depth 10 ==="
./engines/engine-default bench 10 2>&1 | tee logs/bench_default_d10.log
echo "=== build pext ==="
cargo build --release -p engine --features pext 2>&1 | tail -2
cp target/release/engine engines/engine-pext
echo "=== tests pext ==="
cargo test --release -p engine --features pext 2>&1 | grep -E "test result|FAILED"
echo "=== bench pext depth 10 ==="
./engines/engine-pext bench 10 2>&1 | tee logs/bench_pext_d10.log
