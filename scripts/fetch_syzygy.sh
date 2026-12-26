#!/usr/bin/env bash
# Download Lichess Syzygy tablebases for positions with <= 5 pieces
# (3-4-5 piece WDL .rtbw + DTZ .rtbz files) into third_party/syzygy.
# Resumable: existing non-empty files are skipped; partial files use curl -C -.
set -uo pipefail
cd "$(dirname "$0")/.."

DEST="${SYZYGY_DIR:-third_party/syzygy}"
BASE_WDL="https://tablebase.lichess.ovh/tables/standard/3-4-5-wdl"
BASE_DTZ="https://tablebase.lichess.ovh/tables/standard/3-4-5-dtz"
mkdir -p "$DEST"

fetch_dir() {
  local base="$1" ext="$2"
  local listing names name total=0 ok=0 fail=0
  listing="$(curl -fsSL --retry 5 --retry-delay 2 "$base/")" || {
    echo "ERROR: cannot list $base"
    return 1
  }
  names="$(printf '%s' "$listing" | grep -oE "href=\"[^\"]+\\${ext}\"" | sed 's/href="//;s/"$//' | sort -u)"
  total="$(printf '%s\n' "$names" | grep -c . || true)"
  echo "== $base: $total files ($ext)"
  for name in $names; do
    local out="$DEST/$name"
    if [ -s "$out" ]; then
      ok=$((ok + 1))
      continue
    fi
    if curl -fsSL --retry 5 --retry-delay 3 -C - -o "$out.part" "$base/$name" && [ -s "$out.part" ]; then
      mv "$out.part" "$out"
      ok=$((ok + 1))
      if [ $((ok % 10)) -eq 0 ]; then
        echo "progress: $ok/$total ($name)"
      fi
    else
      fail=$((fail + 1))
      echo "WARN: failed $base/$name"
    fi
  done
  echo "done $base: ok=$ok fail=$fail total=$total"
  [ "$fail" -eq 0 ]
}

rc=0
fetch_dir "$BASE_WDL" ".rtbw" || rc=1
fetch_dir "$BASE_DTZ" ".rtbz" || rc=1
echo "files=$(ls -1 "$DEST" | grep -cE '\.rtb[ wz]' || true) bytes=$(du -sb "$DEST" | awk '{print $1}')"
echo "SYZYGY_DOWNLOAD_DONE rc=$rc"
exit $rc
