#!/usr/bin/env bash
set -euo pipefail
mkdir -p /tmp/refs
cd /tmp/refs
for spec in cozy-chess/0.3.4 viriformat/2.0.1 viriformat/3.0.0; do
  name=${spec%/*}; ver=${spec#*/}
  if [ ! -d "$name-$ver" ]; then
    curl -sSL "https://static.crates.io/crates/$name/$name-$ver.crate" -o "$name-$ver.crate"
    tar xzf "$name-$ver.crate"
  fi
done
echo "== cozy-chess files"; find cozy-chess-0.3.4/src -maxdepth 2 -type f
echo "== viriformat 2.0.1 files"; find viriformat-2.0.1/src -type f
echo "== viriformat 3.0.0 files"; find viriformat-3.0.0/src -type f
