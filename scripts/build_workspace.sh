#!/usr/bin/env bash
export PATH="$HOME/.cargo/bin:$PATH"
cd /home/angelo/chessbot
cargo build --release --workspace 2>&1 | tail -80
