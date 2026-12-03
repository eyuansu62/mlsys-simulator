#!/usr/bin/env python3
"""Diagnostic: capture the caller stack of scheduler.schedule to find the real step driver."""
import os
import sys

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

import traceback
from vllm import LLM, SamplingParams
from vllm.v1.core.sched import scheduler as sched_mod

MODEL = os.environ.get("MODEL", "/models/qwen3-4b")
_dumps = []

_orig_sched = sched_mod.Scheduler.schedule


def _patched_sched(self, *a, **k):
    out = _orig_sched(self, *a, **k)
    if len(_dumps) < 2:
        _dumps.append("".join(traceback.format_stack()))
    return out


sched_mod.Scheduler.schedule = _patched_sched

llm = LLM(model=MODEL, max_num_batched_tokens=8192, max_num_seqs=8,
          gpu_memory_utilization=0.5, enforce_eager=True, dtype="bfloat16",
          trust_remote_code=False)

toks = [100 + (i % 97) for i in range(128)]
llm.generate(prompts=[toks],
             sampling_params=SamplingParams(max_tokens=4, temperature=0.0, ignore_eos=True))

print("=== STACK DUMPS (schedule callers) ===", file=sys.stderr)
for i, d in enumerate(_dumps):
    print(f"--- dump {i} (relevant frames) ---", file=sys.stderr)
    for line in d.splitlines():
        if "vllm/" in line and ("engine" in line or "client" in line or "step" in line
                                or "llm_engine" in line or "model_runner" in line
                                or "executor" in line or "core" in line):
            print(line, file=sys.stderr)
