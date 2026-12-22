#!/usr/bin/env bash
set -e
export PATH="$HOME/.cargo/bin:$PATH"
cd /home/angelo/chessbot
echo "--- build fastchess ---"
if [ -d fastchess ] && [ -f fastchess/Makefile ]; then
  # Move the source tree alongside the other dependencies so the binary can
  # live at the repo root as ./fastchess.
  mkdir -p third_party
  mv fastchess third_party/fastchess
fi
if [ ! -f third_party/fastchess/Makefile ]; then
  echo "third_party/fastchess/Makefile missing"; ls third_party; exit 1
fi
if [ ! -x third_party/fastchess/fastchess ]; then
  make -C third_party/fastchess -j"$(nproc)" 2>&1 | tail -10
fi
cp third_party/fastchess/fastchess ./fastchess
chmod +x ./fastchess
echo "--- book ---"
mkdir -p data
if [ ! -s data/book.epd ]; then
  if [ ! -s data/UHO_Lichess_4852_v1.epd ]; then
    curl -fsSL -o data/UHO_Lichess_4852_v1.epd.zip https://github.com/official-stockfish/books/raw/master/UHO_Lichess_4852_v1.epd.zip || \
    curl -fsSL -o data/UHO_Lichess_4852_v1.epd.zip https://github.com/official-stockfish/books/raw/master/UHO_Lichess_4852_v1.epd.zip
    python3 -m zipfile -e data/UHO_Lichess_4852_v1.epd.zip data/
  fi
  mv data/UHO_Lichess_4852_v1.epd data/book.epd
fi
wc -l data/book.epd
head -2 data/book.epd
./fastchess --version || true
