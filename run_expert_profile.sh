#!/bin/zsh
# Experiment #4: measure coding expert concentration on Flash via ds4's --expert-profile
# (enabled by env var DS4_EXPERT_PROFILE; the server reads it in ds4_engine_open).
# Serve Flash baseline (q2) with SSD streaming, drive a coding mix, SIGINT to flush JSON, parse.
set -u
LOGDIR=~/Beep/expert_profile
mkdir -p $LOGDIR
STATUS=$LOGDIR/status.txt
PROFILE=$LOGDIR/coding_flash.json
note() { echo "$(date '+%F %T') $1" | tee -a $STATUS; }

DS4_DIR=~/Beep/ds4
GGUF=~/Beep/ds4-models/DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix.gguf
PY=/usr/bin/python3
N=${1:-180}

note "=== serving Flash baseline with expert profiler -> $PROFILE ==="
cd $DS4_DIR || exit 1
DS4_EXPERT_PROFILE=$PROFILE ./ds4-server -m "$GGUF" --port 8011 -c 16384 \
    --ssd-streaming --ssd-streaming-cache-experts 40GB > $LOGDIR/server.log 2>&1 &
SPID=$!
note "server pid=$SPID"
for i in $(seq 1 360); do
  code=$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8011/v1/models 2>/dev/null || true)
  [ "$code" = "200" ] && { note "server ready (${i}x5s)"; break; }
  kill -0 $SPID 2>/dev/null || { note "FATAL server died during startup (see server.log)"; exit 1; }
  sleep 5
done
grep -qi "expert locality profiler active" $LOGDIR/server.log && note "profiler ACTIVE" \
  || note "WARN: profiler-active line not seen in server.log"

note "=== driving $N coding prompts ==="
$PY ~/Beep/forgequant/expert_profile_drive.py drive http://127.0.0.1:8011 $N > $LOGDIR/drive.log 2>&1
note "drive finished"

note "=== SIGINT server (flush profile JSON) ==="
kill -INT $SPID 2>/dev/null
for i in $(seq 1 60); do
  kill -0 $SPID 2>/dev/null || { note "server stopped, profile flushed"; break; }
  sleep 2
done
kill -0 $SPID 2>/dev/null && { note "WARN server slow to stop, SIGKILL"; kill -9 $SPID 2>/dev/null; }

[ -f "$PROFILE" ] && note "PROFILE WRITTEN: $PROFILE ($(wc -c < $PROFILE) bytes)" \
  || note "FATAL: profile JSON not written"
note "=== DONE — parse with: python3 expert_profile_drive.py parse $PROFILE ==="
