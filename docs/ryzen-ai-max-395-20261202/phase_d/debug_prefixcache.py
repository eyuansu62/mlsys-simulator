#!/usr/bin/env python3
"""Verify enable_prefix_caching=False makes every prefill a fresh full S-token step."""
import os
import sys

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

import time

import torch
from vllm import LLM, SamplingParams
from vllm.v1.core.sched import scheduler as sched_mod

MODEL = os.environ.get("MODEL", "/models/qwen3-4b")
S = 128
N = 5

_orig_sched = sched_mod.Scheduler.schedule
SEEN = []


def _patched_sched(self, *a, **k):
    out = _orig_sched(self, *a, **k)
    SEEN.append(dict(out.num_scheduled_tokens))
    self._last_sched_out = out
    return out


sched_mod.Scheduler.schedule = _patched_sched


def main():
    # Confirm the kwarg is accepted.
    try:
        llm = LLM(model=MODEL, max_num_batched_tokens=8192, max_num_seqs=8,
                  gpu_memory_utilization=0.5, enforce_eager=True, dtype="bfloat16",
                  enable_prefix_caching=False, trust_remote_code=False)
        print("enable_prefix_caching=False ACCEPTED", file=sys.stderr)
    except TypeError as e:
        print("enable_prefix_caching kwarg REJECTED:", e, file=sys.stderr)
        return

    core_obj = llm.llm_engine.engine_core.engine_core
    orig_step = core_obj.step

    def wrapped():
        r = orig_step()
        return r

    core_obj.step_fn = wrapped

    tokens = [100 + (i % 97) for i in range(S)]
    params = SamplingParams(max_tokens=1, temperature=0.0, ignore_eos=True)
    for i in range(N):
        SEEN.clear()
        llm.generate(prompts=[tokens], sampling_params=params)
        print(f"prefill sample {i}: schedule events = {SEEN}", file=sys.stderr)


if __name__ == "__main__":
    main()
