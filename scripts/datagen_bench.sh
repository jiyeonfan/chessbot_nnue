#!/usr/bin/env bash
export PATH="$HOME/.cargo/bin:$PATH"
cd /home/angelo/chessbot
rm -f data/bench6*.vf data/bench12*.vf
echo "=== 6 threads ==="
./target/release/datagen --threads 6 --games 600 --nodes 5000 --out data/bench6.vf --book data/book.epd --seed 11
echo "=== 12 threads ==="
./target/release/datagen --threads 12 --games 600 --nodes 5000 --out data/bench12.vf --book data/book.epd --seed 11
ls -la data/bench6*.vf data/bench12*.vf
