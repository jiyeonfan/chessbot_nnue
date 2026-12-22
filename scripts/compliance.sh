#!/usr/bin/env bash
export PATH="$HOME/.cargo/bin:$PATH"
cd /home/angelo/chessbot
cargo build --release -p engine -p datagen 2>&1 | tail -20
ls -la target/release/engine target/release/datagen
./fastchess --compliance ./target/release/engine 2>&1 | tail -40
