#!/bin/zsh
# Keeps a long detector training run healthy on an Apple-chip Mac.
#  - Resumes training from last.pt if it stops before the final epoch (gives up after 3 quick failures).
#  - Restarts it at an epoch boundary if its memory passes SOFT_GB, or mid-epoch if it passes HARD_GB
#    (past that point macOS is swapping and each step gets many times slower).
#  - Writes a status line to runs_watchdog.log every 10 minutes so you can see it is working.
# Usage: training/watchdog.sh [run_name] [total_epochs]

cd "$(dirname "$0")/.."
NAME=${1:-bird_detector}
EPOCHS=${2:-25}
CSV=runs/detect/runs/$NAME/results.csv
LOG=runs_watchdog.log
SOFT_GB=${SOFT_GB:-20}
HARD_GB=${HARD_GB:-60}
LOCK=/tmp/altamont_watchdog_$NAME.pid

log() { echo "$(date '+%m-%d %H:%M') $*" >> $LOG; }

# Only one watchdog per run.
if [ -f $LOCK ] && kill -0 "$(cat $LOCK)" 2>/dev/null; then
  echo "watchdog already running (pid $(cat $LOCK))"; exit 1
fi
echo $$ > $LOCK
trap 'rm -f $LOCK' EXIT

# The Python process doing the training (not the shell that launched it).
train_pid() {
  for p in $(pgrep -f "training/train.py.*$NAME"); do
    ps -o comm= -p $p | grep -qi python && { echo $p; return; }
  done
}

# Memory footprint of a process in whole GB (0 if it can't be read).
footprint_gb() {
  footprint -p $1 2>/dev/null | awk '/Footprint:/ {
    for (i = 1; i <= NF; i++) if ($i == "Footprint:") { v = $(i+1); u = $(i+2) }
    if (u == "GB") g = v; else if (u == "MB") g = v / 1024; else g = 0
    printf "%d", g; exit }' || echo 0
}

epochs_done() { [ -f $CSV ] && echo $(( $(wc -l < $CSV) - 1 )) || echo 0; }
speed() { tail -c 300 runs_detector.log | tr '\r' '\n' | grep -o '[0-9.]*s/it' | tail -1; }

stop() {
  kill $1 2>/dev/null
  for _ in {1..60}; do kill -0 $1 2>/dev/null || return; sleep 2; done
  kill -9 $1 2>/dev/null
}

# Self-check: make sure we can actually see the training process and read its memory.
pid=$(train_pid)
if [ -n "$pid" ]; then
  log "watchdog started: watching pid $pid ($(ps -o comm= -p $pid | xargs basename)), $(footprint_gb $pid) GB, epoch $(epochs_done)/$EPOCHS done"
else
  log "watchdog started: no training running yet"
fi

failures=0
last_epoch=$(epochs_done)
last_status=0
hard_epoch=""

while true; do
  pid=$(train_pid)
  done_now=$(epochs_done)

  if [ -z "$pid" ]; then
    if [ $done_now -ge $EPOCHS ]; then log "training finished ($done_now epochs)"; exit 0; fi
    if [ $failures -ge 3 ]; then log "ERROR: training failed to resume 3 times, giving up. See runs_detector.log"; exit 1; fi
    log "training not running at epoch $done_now/$EPOCHS, resuming"
    nohup .venv/bin/python training/train.py --name $NAME --resume >> runs_detector.log 2>&1 &
    started=$(date +%s)
    sleep 90
    if [ -z "$(train_pid)" ] && [ $(( $(date +%s) - started )) -lt 300 ]; then failures=$((failures + 1)); else failures=0; fi
    last_epoch=$(epochs_done)
    continue
  fi

  gb=$(footprint_gb $pid)

  if [ $done_now -gt $last_epoch ]; then
    sleep 20  # let last.pt finish saving
    log "epoch $done_now/$EPOCHS done, memory ${gb} GB"
    last_epoch=$done_now
    if [ $done_now -lt $EPOCHS ] && [ $gb -ge $SOFT_GB ]; then
      log "memory over ${SOFT_GB} GB at an epoch boundary, restarting to free it"
      stop $pid; continue
    fi
  elif [ $gb -ge $HARD_GB ] && [ "$hard_epoch" != "$done_now" ]; then
    hard_epoch=$done_now  # only once per epoch, so a big run can't loop forever restarting the same epoch
    log "memory ${gb} GB mid-epoch (over ${HARD_GB} GB), restarting now; epoch $((done_now + 1)) starts over"
    stop $pid; continue
  fi

  if [ $(( $(date +%s) - last_status )) -ge 600 ]; then
    log "ok: epoch $((done_now + 1))/$EPOCHS running, memory ${gb} GB, $(speed)"
    last_status=$(date +%s)
  fi
  sleep 60
done
