#!/usr/bin/env bash
set -euo pipefail
cd /home/angelo/chessbot
mkdir -p third_party data nets
if [ ! -d third_party/bullet/.git ]; then
  git clone --depth 1 https://github.com/jw1912/bullet third_party/bullet
fi
if [ ! -d fastchess/.git ]; then
  git clone --depth 1 https://github.com/Disservin/fastchess fastchess
fi
echo "== bullet HEAD"; git -C third_party/bullet log -1 --format='%H %cd %s' --date=short
echo "== bullet tree"; ls third_party/bullet
echo "== bullet examples"; find third_party/bullet -maxdepth 3 -name "*.rs" | head -40
echo "== fastchess HEAD"; git -C fastchess log -1 --format='%H %cd %s' --date=short
