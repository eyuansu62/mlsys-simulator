#!/usr/bin/env bash
# Phase C orchestrator — run on 395-4. Starts the monitor, runs the profiler,
# stops the monitor, and marks completion.
set -u
cd "$HOME"
STAMP="$(date +%Y%m%d-%H%M%S)"
mkdir -p "phase1-395/out"
MON="phase1-395/out/monitor_${STAMP}.tsv"
RES="phase1-395/out/results_${STAMP}.json"

# Confirm the server is up before spending minutes on it.
if ! curl -sf http://localhost:8000/health >/dev/null 2>&1; then
  echo "PHASE1-ABORT: vLLM /health not OK" >&2
  exit 1
fi

bash phase_c_monitor.sh "$MON" 2 &
MON_PID=$!
sleep 3

python3 phase_c_profile.py \
  --base http://127.0.0.1:8000 \
  --out "$RES" \
  --prompt-lens 128,512,2048,4096 \
  --concurrencies 1,2,4,8,16,32 \
  --sweep-prompt 512 \
  --sweep-tokens 128 \
  > "phase1-395/out/run_${STAMP}.stdout" 2> "phase1-395/out/run_${STAMP}.stderr"
RC=$?

kill "$MON_PID" 2>/dev/null || true
wait "$MON_PID" 2>/dev/null || true

echo "PHASE1-DONE rc=$RC stamp=$STAMP"
ls -la "phase1-395/out/"
