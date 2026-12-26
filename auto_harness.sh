#!/usr/bin/env bash
# auto_harness.sh - run harness.sh repeatedly.
#
# Usage:
#   ./auto_harness.sh -<N>     run N generations starting at the current state
#   ./auto_harness.sh -auto    run until stopped (Ctrl-C, stop file, or -stop)
#   ./auto_harness.sh -stop    stop a running auto_harness.sh instance
#   ./auto_harness.sh -status  print state, incumbent, running pid and last SPRT
#
# Each generation is one harness.sh run with the current defaults (tiered
# datagen, trainable-only storage, mirroring, aux subset + priority weights,
# 2x passes, warm start auto, SWA, learned policy, Syzygy DTZ, tuned search).
# After every run the promotion outcome and the SPRT Elo line are logged.
#
# Safety kill:
#   - Ctrl-C / SIGTERM / SIGHUP terminate the running harness and its children.
#   - `touch logs/harness.stop` (or $AUTO_HARNESS_STOP_FILE) stops the loop and
#     terminates any running harness, then removes the stop file.
#   - `./auto_harness.sh -stop` sends SIGTERM to the instance recorded in the
#     PID file (default logs/auto_harness.pid).
#   - A non-zero harness.sh exit stops the loop (no silent retries).
#   - Only one auto_harness instance may run at a time.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

LOG_DIR="${HARNESS_LOG_DIR:-$ROOT/logs}"
STATE_FILE="${HARNESS_STATE_FILE:-$LOG_DIR/harness_state.env}"
STOP_FILE="${AUTO_HARNESS_STOP_FILE:-$LOG_DIR/harness.stop}"
PID_FILE="${AUTO_HARNESS_PID_FILE:-$LOG_DIR/auto_harness.pid}"
AUTO_LOG="${AUTO_HARNESS_LOG:-$LOG_DIR/auto_harness.log}"

CHILD_PID=""
PIDFILE_OWNED=0
STOP_REQUESTED=0
USE_SETSID=0

mkdir -p "$LOG_DIR" "$(dirname "$STOP_FILE")" "$(dirname "$PID_FILE")" "$(dirname "$AUTO_LOG")"

log() {
  printf '[auto_harness %s] %s\n' "$(date +%Y-%m-%dT%H:%M:%S)" "$*" | tee -a "$AUTO_LOG"
}

usage() {
  cat <<EOF
Usage: ./auto_harness.sh MODE

Modes:
  -<N>       Run N generations starting at the current NEXT_GEN in
             ${STATE_FILE} (e.g. -10).
  -auto      Run generations forever until stopped.
  -stop      Stop a running auto_harness.sh instance (via PID file).
  -status    Print the harness state, incumbent net, running pid, and the
             last SPRT Elo line.
  -h, --help Show this help.

Environment overrides:
  AUTO_HARNESS_STOP_FILE  stop-flag path (default: ${STOP_FILE})
  AUTO_HARNESS_PID_FILE   PID file path (default: ${PID_FILE})
  AUTO_HARNESS_LOG        auto_harness log path (default: ${AUTO_LOG})
  HARNESS_LOG_DIR / HARNESS_STATE_FILE  used to locate state/logs
  HARNESS_NETS_DIR        used by -status to locate incumbent.bin

Safety kill:
  Ctrl-C/SIGTERM or \`touch ${STOP_FILE}\` terminates the running
  harness.sh and its child processes. A non-zero harness exit stops the loop.
EOF
}

state_value() {
  local key="$1"
  if [ ! -f "$STATE_FILE" ]; then
    return 0
  fi
  awk -F= -v k="$key" '
    /^[[:space:]]*#/ { next }
    {
      gsub(/^[[:space:]]+|[[:space:]]+$/, "", $1)
      gsub(/^[[:space:]]+|[[:space:]]+$/, "", $2)
      if ($1 == k) { print $2; exit }
    }
  ' "$STATE_FILE"
}

current_gen() {
  local g
  g="$(state_value NEXT_GEN)"
  if [[ "$g" =~ ^[0-9]+$ ]]; then
    echo "$g"
  else
    echo 1
  fi
}

state_summary() {
  local next promotions last
  next="$(state_value NEXT_GEN)"
  promotions="$(state_value PROMOTIONS)"
  last="$(state_value LAST_GEN)"
  printf 'NEXT_GEN=%s PROMOTIONS=%s LAST_GEN=%s' \
    "${next:-?}" "${promotions:-?}" "${last:-?}"
}

# Last "Elo: ..." line from a generation's SPRT log (empty if missing).
sprt_summary() {
  local gen="$1" log="$LOG_DIR/sprt-gen-${gen}.log"
  if [ -f "$log" ]; then
    grep -E '^Elo:' "$log" | tail -1
  fi
}

do_status() {
  echo "state: $(state_summary) (${STATE_FILE})"
  local nets="${HARNESS_NETS_DIR:-$ROOT/nets}"
  local inc="$nets/incumbent.bin"
  if [ -f "$inc" ]; then
    echo "incumbent: $inc size=$(stat -c %s "$inc") sha256=$(sha256sum "$inc" | awk '{print $1}')"
  else
    echo "incumbent: none"
  fi
  if [ -f "$PID_FILE" ]; then
    local pid
    pid="$(cat "$PID_FILE" 2>/dev/null || true)"
    if [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null; then
      echo "running: pid $pid"
    else
      echo "running: no (stale pidfile $PID_FILE)"
    fi
  else
    echo "running: no"
  fi
  local last log elo
  last="$(state_value LAST_GEN)"
  log="$LOG_DIR/sprt-gen-${last}.log"
  if [ -n "$last" ] && [ -f "$log" ]; then
    elo="$(grep -E '^Elo:' "$log" | tail -1)"
    echo "last SPRT (gen $last): ${elo:-no result}"
  fi
}

signal_child() {
  local sig="$1"
  [ -n "$CHILD_PID" ] || return 0
  if [ "$USE_SETSID" -eq 1 ]; then
    kill -s "$sig" -- "-$CHILD_PID" 2>/dev/null || true
  else
    kill -s "$sig" "$CHILD_PID" 2>/dev/null || true
  fi
}

stop_child() {
  local pid="$CHILD_PID"
  [ -n "$pid" ] || return 0
  signal_child TERM
  local i
  for i in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15; do
    if ! kill -0 "$pid" 2>/dev/null; then
      break
    fi
    sleep 0.2
  done
  if kill -0 "$pid" 2>/dev/null; then
    log "harness pid $pid did not exit after SIGTERM; sending SIGKILL"
  fi
  # Sweep any remaining members of the process group (setsid mode).
  signal_child KILL
  wait "$pid" 2>/dev/null || true
  CHILD_PID=""
}

cleanup_pidfile() {
  if [ "$PIDFILE_OWNED" -eq 1 ] && [ -f "$PID_FILE" ]; then
    local p
    p="$(cat "$PID_FILE" 2>/dev/null || true)"
    if [ "$p" = "$$" ]; then
      rm -f "$PID_FILE"
    fi
  fi
}

on_signal() {
  local sig="$1" code="$2"
  trap - INT TERM HUP
  if [ "$STOP_REQUESTED" -eq 0 ]; then
    STOP_REQUESTED=1
    log "received SIG$sig; stopping running harness${CHILD_PID:+ (pid $CHILD_PID)}"
    stop_child
  fi
  cleanup_pidfile
  exit "$code"
}

on_exit() {
  local rc=$?
  cleanup_pidfile
  exit "$rc"
}

trap 'on_signal INT 130' INT
trap 'on_signal TERM 143' TERM
trap 'on_signal HUP 129' HUP
trap 'on_exit' EXIT

acquire_pidfile() {
  if [ -f "$PID_FILE" ]; then
    local old
    old="$(cat "$PID_FILE" 2>/dev/null || true)"
    if [[ "$old" =~ ^[0-9]+$ ]] && kill -0 "$old" 2>/dev/null; then
      echo "auto_harness: already running (pid $old, pidfile $PID_FILE)" >&2
      exit 1
    fi
    rm -f "$PID_FILE"
  fi
  printf '%s\n' "$$" >"$PID_FILE"
  PIDFILE_OWNED=1
}

do_stop() {
  if [ ! -f "$PID_FILE" ]; then
    echo "auto_harness: not running (no pidfile at $PID_FILE)"
    return 1
  fi
  local pid
  pid="$(cat "$PID_FILE" 2>/dev/null || true)"
  if [[ ! "$pid" =~ ^[0-9]+$ ]] || ! kill -0 "$pid" 2>/dev/null; then
    echo "auto_harness: stale pidfile $PID_FILE; removing"
    rm -f "$PID_FILE"
    return 1
  fi
  echo "auto_harness: stopping pid $pid"
  kill -TERM "$pid" 2>/dev/null || true
  local i
  for i in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20; do
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "auto_harness: stopped pid $pid"
      return 0
    fi
    sleep 0.25
  done
  echo "auto_harness: pid $pid still alive after 5s; sending SIGKILL"
  kill -KILL "$pid" 2>/dev/null || true
  return 0
}

run_harness() {
  if command -v setsid >/dev/null 2>&1; then
    USE_SETSID=1
    setsid "$ROOT/harness.sh" &
  else
    USE_SETSID=0
    "$ROOT/harness.sh" &
  fi
  CHILD_PID=$!

  local rc
  while kill -0 "$CHILD_PID" 2>/dev/null; do
    if [ -f "$STOP_FILE" ]; then
      log "stop file detected ($STOP_FILE); terminating harness pid $CHILD_PID"
      rm -f "$STOP_FILE"
      STOP_REQUESTED=1
      stop_child
      return 130
    fi
    sleep 1
  done
  wait "$CHILD_PID"
  rc=$?
  CHILD_PID=""
  return "$rc"
}

stop_file_requested() {
  if [ -f "$STOP_FILE" ]; then
    log "stop file present ($STOP_FILE); removing and stopping"
    rm -f "$STOP_FILE"
    return 0
  fi
  return 1
}

# ---- Argument parsing -------------------------------------------------------
MODE=""
COUNT=0
if [ "$#" -gt 1 ]; then
  echo "auto_harness: error: expected exactly one mode argument" >&2
  usage >&2
  exit 2
fi
arg="${1:-}"
case "$arg" in
  -auto|--auto)
    MODE="auto"
    ;;
  -stop|--stop|-kill|--kill)
    MODE="stop"
    ;;
  -status|--status)
    do_status
    exit 0
    ;;
  -h|--help)
    usage
    exit 0
    ;;
  -[0-9]*)
    spec="${arg#-}"
    if [[ ! "$spec" =~ ^[0-9]+$ ]] || [ "$spec" -lt 1 ]; then
      echo "auto_harness: error: invalid generation count '$arg'" >&2
      usage >&2
      exit 2
    fi
    MODE="count"
    COUNT="$spec"
    ;;
  *)
    echo "auto_harness: error: missing or invalid mode '$arg'" >&2
    usage >&2
    exit 2
    ;;
esac

if [ "$MODE" = "stop" ]; then
  if do_stop; then
    exit 0
  else
    exit 1
  fi
fi

acquire_pidfile

if [ "$MODE" = "count" ]; then
  start_gen="$(current_gen)"
  end_gen=$((start_gen + COUNT - 1))
  log "count mode: $COUNT generation(s), gen $start_gen..$end_gen (state: $STATE_FILE)"
  done=0
  while [ "$done" -lt "$COUNT" ]; do
    if stop_file_requested; then
      log "stopped before generation $((done + 1))"
      cleanup_pidfile
      exit 130
    fi
    gen="$(current_gen)"
    promotions_before="$(state_value PROMOTIONS)"
    log "generation $((done + 1))/$COUNT starting (NEXT_GEN=$gen)"
    run_harness
    rc=$?
    if [ "$STOP_REQUESTED" -eq 1 ] || [ "$rc" -eq 130 ]; then
      log "stopped during generation $((done + 1)) (state: $(state_summary))"
      cleanup_pidfile
      exit 130
    fi
    if [ "$rc" -ne 0 ]; then
      log "ERROR: harness.sh exited $rc at gen $gen; stopping (safety)"
      cleanup_pidfile
      exit "$rc"
    fi
    done=$((done + 1))
    promotions_after="$(state_value PROMOTIONS)"
    result="$(sprt_summary "$gen")"
    if [ -n "$promotions_before" ] && [ -n "$promotions_after" ] \
      && [ "$promotions_after" -gt "$promotions_before" ] 2>/dev/null; then
      log "generation $done/$COUNT result: PROMOTED (promotions $promotions_before -> $promotions_after)${result:+ | $result}"
    else
      log "generation $done/$COUNT result: not promoted${result:+ | $result}"
    fi
    log "generation $done/$COUNT finished ($(state_summary))"
  done
  log "completed $COUNT generation(s); $(state_summary)"
  cleanup_pidfile
  exit 0
fi

# auto mode
log "auto mode: training until stopped (Ctrl-C, touch $STOP_FILE, or ./auto_harness.sh -stop)"
run_no=0
while true; do
  if stop_file_requested; then
    log "stopped after $run_no run(s) (state: $(state_summary))"
    cleanup_pidfile
    exit 130
  fi
  run_no=$((run_no + 1))
  gen="$(current_gen)"
  promotions_before="$(state_value PROMOTIONS)"
  log "auto run $run_no starting (NEXT_GEN=$gen)"
  run_harness
  rc=$?
  if [ "$STOP_REQUESTED" -eq 1 ] || [ "$rc" -eq 130 ]; then
    log "stopped during auto run $run_no (state: $(state_summary))"
    cleanup_pidfile
    exit 130
  fi
  if [ "$rc" -ne 0 ]; then
    log "ERROR: harness.sh exited $rc at gen $gen; stopping (safety)"
    cleanup_pidfile
    exit "$rc"
  fi
  promotions_after="$(state_value PROMOTIONS)"
  result="$(sprt_summary "$gen")"
  if [ -n "$promotions_before" ] && [ -n "$promotions_after" ] \
    && [ "$promotions_after" -gt "$promotions_before" ] 2>/dev/null; then
    log "auto run $run_no result: PROMOTED (promotions $promotions_before -> $promotions_after)${result:+ | $result}"
  else
    log "auto run $run_no result: not promoted${result:+ | $result}"
  fi
  log "auto run $run_no finished ($(state_summary))"
done
