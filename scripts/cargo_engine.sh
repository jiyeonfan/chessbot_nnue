#!/usr/bin/env bash
export PATH="$HOME/.cargo/bin:$PATH"
cd /home/angelo/chessbot
cargo check -p engine -p datagen 2>&1 | tail -80
