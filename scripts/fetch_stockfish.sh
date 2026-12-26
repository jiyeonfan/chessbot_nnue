#!/usr/bin/env bash
# Fetch a prebuilt Stockfish binary into third_party/stockfish/stockfish.
# Usage: scripts/fetch_stockfish.sh [--force]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST_DIR="$ROOT/third_party/stockfish"
DEST="$DEST_DIR/stockfish"
TAG="${STOCKFISH_TAG:-sf_19}"
ASSET="stockfish-linux-x86-64-universal.tar.gz"
URL="https://github.com/official-stockfish/Stockfish/releases/download/${TAG}/${ASSET}"
FORCE=0

if [ "${1:-}" = "--force" ]; then
  FORCE=1
elif [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then
  echo "usage: scripts/fetch_stockfish.sh [--force]"
  echo "env: STOCKFISH_TAG (default sf_19)"
  exit 0
fi

if [ -x "$DEST" ] && [ "$FORCE" -eq 0 ]; then
  echo "stockfish already present: $DEST"
  printf 'uci\nquit\n' | "$DEST" | head -2
  exit 0
fi

mkdir -p "$DEST_DIR"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

echo "downloading Stockfish ${TAG}: ${URL}"
curl -fsSL -o "$TMP/${ASSET}" "$URL"
tar -xzf "$TMP/${ASSET}" -C "$TMP"

BIN="$(find "$TMP" -type f -executable -name 'stockfish-linux-x86-64-universal' | head -1)"
if [ -z "$BIN" ]; then
  echo "error: didn't find stockfish-linux-x86-64-universal in archive" >&2
  exit 1
fi
install -m 0755 "$BIN" "$DEST"

echo "installed: $DEST"
printf 'uci\nquit\n' | "$DEST" | head -2
