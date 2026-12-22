#!/usr/bin/env bash
export PATH="$HOME/.cargo/bin:$PATH"
cd /home/angelo/chessbot
time ./target/release/datagen --threads 1 --games 4 --nodes 3000 --out data/smoke.vf --book data/book.epd --seed 7
ls -la data/smoke.vf
