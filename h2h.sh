#!/usr/bin/env bash
# Head-to-head matches: local chessbot vs Stockfish over an Elo ladder from YAML.
# Usage: ./h2h.sh [config.yaml] [--dry-run] [--elo 1500,1800] [--out-dir DIR]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

if ! command -v python3 >/dev/null 2>&1; then
  echo "h2h: error: python3 is required" >&2
  exit 2
fi
if ! python3 -c "import yaml" >/dev/null 2>&1; then
  echo "h2h: error: Python package PyYAML is required (pip install pyyaml or apt-get install python3-yaml)" >&2
  exit 2
fi

exec python3 "$ROOT/scripts/h2h.py" "$@"
