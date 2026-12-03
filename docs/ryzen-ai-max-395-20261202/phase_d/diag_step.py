#!/usr/bin/env python3
"""Diagnostic: find where the step/schedule monkey-patch chain breaks."""
import os
import sys

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

import time
import torch
from vllm import LLM, SamplingParams
import vllm.v1.engine.core as core
from vllm.v1.core.sched import scheduler as sched_mod

MODEL = os.environ.get("MODEL", "/models/qwen3-4b")

print("=== patch liveness (before LLM) ===", file=sys.stderr)
print("EngineCore in module:", core.EngineCore.__module__, file=sys.stderr)
print("EngineCore.step name:", getattr(core.EngineCore.step, "__name__", core.EngineCore.step), file=sys.stderr)
print("EngineCore has 'step' attr:", hasattr(core.EngineCore, "step"), file=sys.stderr)
print("Scheduler in module:", sched_mod.Scheduler.__module__, file=sys.stderr)
print("Scheduler.schedule name:", getattr(sched_mod.Scheduler.schedule, "__name__", sched_mod.Scheduler.schedule), file=sys.stderr)

_orig_step = core.EngineCore.step


def _patched_step(self):
    print("[STEP] _patched_step FIRED self.type=", type(self).__name__, file=sys.stderr)
    try:
        sch = self.scheduler
        print("[STEP]   self.scheduler type=", type(sch).__name__, file=sys.stderr)
        print("[STEP]   has _last_sched_out=", hasattr(sch, "_last_sched_out"), file=sys.stderr)
    except Exception as e:
        print("[STEP]   self.scheduler access ERR:", type(e).__name__, e, file=sys.stderr)
    t0 = time.perf_counter()
    result = _orig_step(self)
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    so = getattr(getattr(self, "scheduler", None), "_last_sched_out", None)
    print("[STEP]   after: so is None=", so is None, "dt_ms=", (t1 - t0) * 1000, file=sys.stderr)
    return result


core.EngineCore.step = _patched_step

_orig_sched = sched_mod.Scheduler.schedule


def _patched_sched(self, *a, **k):
    print("[SCHED] _patched_sched FIRED self.type=", type(self).__name__, file=sys.stderr)
    out = _orig_sched(self, *a, **k)
    print("[SCHED]   out.num_scheduled_tokens=", dict(getattr(out, "num_scheduled_tokens", {})), file=sys.stderr)
    self._last_sched_out = out
    return out


sched_mod.Scheduler.schedule = _patched_sched

print("=== create LLM ===", file=sys.stderr)
llm = LLM(model=MODEL, max_num_batched_tokens=8192, max_num_seqs=8,
          gpu_memory_utilization=0.5, enforce_eager=True, dtype="bfloat16",
          trust_remote_code=False)

print("=== inspect LLM internal engine ===", file=sys.stderr)
eng = llm.llm_engine
print("llm_engine type=", type(eng).__name__, file=sys.stderr)
for attr in ("engine_core", "engine", "_engine_core", "client"):
    if hasattr(eng, attr):
        print("  llm_engine.%s type=" % attr, type(getattr(eng, attr)).__name__, file=sys.stderr)
# dig for the EngineCore object
def find_engine_core(obj, depth=0, seen=None):
    if seen is None:
        seen = set()
    if depth > 3 or id(obj) in seen:
        return
    seen.add(id(obj))
    t = type(obj).__name__
    if "EngineCore" in t:
        print("FOUND EngineCore object:", t, file=sys.stderr)
        print("  .scheduler type=", type(getattr(obj, "scheduler", None)).__name__, file=sys.stderr)
        print("  .step is patched?", getattr(getattr(obj, "step", None), "__name__", None), file=sys.stderr)
    for name in dir(obj):
        if name.startswith("__"):
            continue
        try:
            v = getattr(obj, name)
        except Exception:
            continue
        if isinstance(v, (object,)) and not callable(v):
            find_engine_core(v, depth + 1, seen)

find_engine_core(eng)

print("=== run tiny generate ===", file=sys.stderr)
toks = [100 + (i % 97) for i in range(128)]
out = llm.generate(prompts=[toks],
                   sampling_params=SamplingParams(max_tokens=4, temperature=0.0, ignore_eos=True))
print("=== generate done, outputs=", len(out), file=sys.stderr)
