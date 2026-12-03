#!/usr/bin/env python3
"""Summarize amd-smi metric samples taken during the sustained GEMM load.

Usage: analyze_sustained.py sustained_samples_<stamp>.txt
Prints min/avg/max of socket power, GFX power, GFX clock and activity.
"""
import re
import sys
from pathlib import Path

text = Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace")

def series(pattern):
    return [float(m) for m in re.findall(pattern, text)]

def summarize(name, values):
    if not values:
        print(f"{name}: <no samples>")
        return
    print(f"{name}: min={min(values):.2f} avg={sum(values)/len(values):.2f} "
          f"max={max(values):.2f} n={len(values)}")

summarize("socket_power_W",  series(r"SOCKET_POWER:\s+([\d.]+) W"))
summarize("gfx_power_W",     series(r"APU_AVERAGE_GFX_POWER:\s+([\d.]+) W"))
summarize("sys_power_W",     series(r"APU_AVERAGE_SYS_POWER:\s+([\d.]+) W"))
summarize("gfx_activity_pct",series(r"GFX_ACTIVITY:\s+([\d.]+) %"))
summarize("mem_activity_pct",series(r"MEM_ACTIVITY:\s+([\d.]+) %"))
summarize("gfx_clock_MHz", series(r"APU_AVERAGE_GFXCLK_FREQUENCY:\s+([\d.]+) MHz"))
summarize("uclk_MHz", series(r"APU_AVERAGE_UCLK_FREQUENCY:\s+([\d.]+) MHz"))
summarize("socclk_MHz", series(r"APU_AVERAGE_SOCCLK_FREQUENCY:\s+([\d.]+) MHz"))
core_clock = series(r"APU_CURRENT_CORECLK: \[([\d.]+)")
summarize("core0_clock_MHz", core_clock)
summarize("gfx_temp_C", series(r"APU_TEMPERATURE_GFX:\s+([\d.]+) °C"))
summarize("soc_temp_C", series(r"APU_TEMPERATURE_SOC:\s+([\d.]+) °C"))
