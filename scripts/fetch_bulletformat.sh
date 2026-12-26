#!/usr/bin/env bash
set -euo pipefail
mkdir -p /tmp/refs
cd /tmp/refs
for spec in bulletformat/1.8.0; do
  name=${spec%/*}; ver=${spec#*/}
  if [ ! -d "$name-$ver" ]; then
    curl -sSL "https://static.crates.io/crates/$name/$name-$ver.crate" -o "$name-$ver.crate"
    tar xzf "$name-$ver.crate"
  fi
done
grep -rn "IntoIterator\|fn into_iter\|struct ChessBoard\|impl.*ChessBoard" bulletformat-1.8.0/src | head -30
sed -n 1,180p bulletformat-1.8.0/src/lib.rs
