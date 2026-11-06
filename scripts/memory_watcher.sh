#!/bin/bash
# memory_watcher.sh <pid>
# Kill the watched process (and its process group) if:
#   - available system memory (free + purgeable + inactive pages) drops below
#     10% of physical memory, OR
#   - swap activity grows by more than 3 GB since start (memory_pressure Swapouts delta).
# Exits silently when the watched pid dies. Intended to be launched before any
# model-run through the engine so an OOM/swap storm can't take the machine down.
set -u
PID="${1:-}"
if [ -z "$PID" ]; then
  echo "usage: memory_watcher.sh <pid>" >&2
  exit 2
fi

SWAP_LIMIT_BYTES=$((3 * 1024 * 1024 * 1024))   # 3 GB
FREE_PCT_LIMIT=10                              # kill if available < 10%

trim() { echo "$1" | sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//'; }

# Header line: "The system has <BYTES> (<PAGES> pages with a page size of 16384)."
# Page size is parsed, not hardcoded: it is 4096 on Intel Macs and 16384 on
# Apple Silicon.
HDR=$(memory_pressure 2>/dev/null | head -1)
PAGES=$(echo "$HDR" | sed -n 's/.*(\([0-9]*\) pages.*/\1/p')
PAGE_SIZE=$(echo "$HDR" | sed -n 's/.*page size of \([0-9]*\).*/\1/p')
if [ -z "$PAGES" ]; then
  echo "[memwatch] cannot read physical pages from memory_pressure; aborting" >&2
  exit 3
fi
if [ -z "$PAGE_SIZE" ]; then
  # Fallback: vm_stat header "Mach Virtual Memory Statistics: (page size of 16384 bytes)"
  PAGE_SIZE=$(vm_stat 2>/dev/null | head -1 | sed -n 's/.*page size of \([0-9]*\) bytes.*/\1/p')
fi
if [ -z "$PAGE_SIZE" ]; then
  echo "[memwatch] cannot determine page size (memory_pressure/vm_stat headers); aborting" >&2
  exit 3
fi
PHYS_BYTES=$((PAGES * PAGE_SIZE))
FREE_LIMIT_BYTES=$((PHYS_BYTES * FREE_PCT_LIMIT / 100))

# Baseline cumulative swapouts (page count).
STATS0=$(memory_pressure 2>/dev/null)
BASE_SWAPOUTS=$(trim "$(echo "$STATS0" | sed -n 's/^Swapouts:[[:space:]]*\([0-9]*\).*/\1/p')")
[ -z "$BASE_SWAPOUTS" ] && BASE_SWAPOUTS=0

echo "[memwatch] watching pid=$PID phys=$((PHYS_BYTES/1073741824))GiB free_limit=${FREE_PCT_LIMIT}% swap_delta_limit=$((SWAP_LIMIT_BYTES/1073741824))GiB"

while kill -0 "$PID" 2>/dev/null; do
  sleep 2
  kill -0 "$PID" 2>/dev/null || break

  STATS=$(memory_pressure 2>/dev/null)
  FREE_PAGES=$(trim "$(echo "$STATS" | sed -n 's/^Pages free:[[:space:]]*\([0-9]*\).*/\1/p')")
  PURGEABLE_PAGES=$(trim "$(echo "$STATS" | sed -n 's/^Pages purgeable:[[:space:]]*\([0-9]*\).*/\1/p')")
  INACTIVE_PAGES=$(trim "$(echo "$STATS" | sed -n 's/^Pages inactive:[[:space:]]*\([0-9]*\).*/\1/p')")
  SWAPOUTS=$(trim "$(echo "$STATS" | sed -n 's/^Swapouts:[[:space:]]*\([0-9]*\).*/\1/p')")
  [ -z "$FREE_PAGES" ] && FREE_PAGES=0
  [ -z "$PURGEABLE_PAGES" ] && PURGEABLE_PAGES=0
  [ -z "$INACTIVE_PAGES" ] && INACTIVE_PAGES=0
  [ -z "$SWAPOUTS" ] && SWAPOUTS=0

  # "Available" = free + purgeable + inactive. macOS reclaims inactive/purgeable
  # pages under pressure, so counting only 'free' false-positives on a healthy
  # but busy system (it would report near-zero free even with ~10GiB reclaimable).
  FREE_PAGES=$((FREE_PAGES + PURGEABLE_PAGES + INACTIVE_PAGES))
  FREE_BYTES=$((FREE_PAGES * PAGE_SIZE))
  SWAP_DELTA_BYTES=$(( (SWAPOUTS - BASE_SWAPOUTS) * PAGE_SIZE ))

  if [ "$FREE_BYTES" -lt "$FREE_LIMIT_BYTES" ]; then
    echo "[memwatch] AVAILABLE LOW: $((FREE_BYTES/1073741824))GiB < $((FREE_LIMIT_BYTES/1073741824))GiB (limit ${FREE_PCT_LIMIT}%) — killing pid=$PID" >&2
    kill -TERM "-$PID" 2>/dev/null || kill -TERM "$PID" 2>/dev/null || true
    sleep 3
    kill -KILL "-$PID" 2>/dev/null || kill -KILL "$PID" 2>/dev/null || true
    exit 4
  fi
  if [ "$SWAP_DELTA_BYTES" -gt "$SWAP_LIMIT_BYTES" ]; then
    echo "[memwatch] SWAP HIGH: +$((SWAP_DELTA_BYTES/1073741824))GiB since start (limit 3GiB) — killing pid=$PID" >&2
    kill -TERM "-$PID" 2>/dev/null || kill -TERM "$PID" 2>/dev/null || true
    sleep 3
    kill -KILL "-$PID" 2>/dev/null || kill -KILL "$PID" 2>/dev/null || true
    exit 5
  fi
done
echo "[memwatch] pid=$PID exited; watcher done." >&2
exit 0
