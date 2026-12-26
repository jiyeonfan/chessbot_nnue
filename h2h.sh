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

# Auto-enable Syzygy tablebases (<=5 pieces, DTZ scoring on by default) and
# the learned move-ordering policy for the local engine, mirroring harness.sh.
# Set SYZYGY_PATH / POLICY_FILE explicitly, or H2H_POLICY=0 to disable policy.
if [ -z "${SYZYGY_PATH:-}" ] && [ -s "$ROOT/third_party/syzygy/KQvK.rtbw" ] && [ -s "$ROOT/third_party/syzygy/KQvK.rtbz" ]; then
  export SYZYGY_PATH="$ROOT/third_party/syzygy"
fi
if [ -z "${POLICY_FILE:-}" ] && [ "${H2H_POLICY:-1}" = "1" ]; then
  if [ -n "${H2H_POLICY_FILE:-}" ] && [ -s "$H2H_POLICY_FILE" ]; then
    export POLICY_FILE="$H2H_POLICY_FILE"
  elif [ -s "$ROOT/nets/policy.bin" ]; then
    export POLICY_FILE="$ROOT/nets/policy.bin"
  fi
fi

exec python3 "$ROOT/scripts/h2h.py" "$@"
