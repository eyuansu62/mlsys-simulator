#!/usr/bin/env bash
# Phase C monitor — sample iGPU power/clock/DRAM + GTT usage every 2s while the
# profiler runs. Emits one TSV line per sample:
#   ts  socket_w  gfx_w  gfx_act_pct  dram_read_mbps  dram_write_mbps  gtt_used_bytes
set -u
OUT="${1:-phase_c_monitor.tsv}"
INTERVAL="${2:-2}"
: > "$OUT"
while true; do
  ts="$(date +%s.%N)"
  sample="$(amd-smi metric 2>/dev/null)"
  socket_w="$(printf '%s' "$sample" | awk '/SOCKET_POWER:/{print $2; exit}')"
  gfx_w="$(printf '%s' "$sample" | awk '/APU_AVERAGE_GFX_POWER:/{print $2; exit}')"
  gfx_act="$(printf '%s' "$sample" | awk '/GFX_ACTIVITY:/{print $2; exit}')"
  dram_r="$(printf '%s' "$sample" | awk '/APU_AVERAGE_DRAM_READS:/{print $2; exit}')"
  dram_w="$(printf '%s' "$sample" | awk '/APU_AVERAGE_DRAM_WRITES:/{print $2; exit}')"
  gtt="$(cat /sys/class/drm/card0/device/mem_info_gtt_used 2>/dev/null || echo 0)"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$ts" "${socket_w:-0}" "${gfx_w:-0}" "${gfx_act:-0}" "${dram_r:-0}" "${dram_w:-0}" "$gtt" >> "$OUT"
  sleep "$INTERVAL"
done
