#!/usr/bin/env python3
"""Smoke test: per-step wall time + shape capture on the in-process vLLM 0.29 engine.

Approach (validated against this build's LLM/EngineArgs signature, which has NO
scheduler_config kwarg):
  * VLLM_ENABLE_V1_MULTIPROCESSING=0  -> engine core runs in-process so the
    main-process hook below takes effect.
  * After LLM() creation, force EngineCore.step_fn to wrap the *synchronous*
    EngineCore.step (schedule -> execute -> future.result() -> sample ->
    update, no batch queue). The offline loop calls engine_core.step_fn()
    each iteration, so wrapping that exact attribute gives one clean model
    step per call. The batch-queue step_with_batch_queue (whose per-call wall
    time is polluted by submit-only steps) is bypassed.
  * Patch Scheduler.schedule to capture num_scheduled_tokens -> shape.
"""
import json
import os
import sys

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

import time

import torch
from vllm import LLM, SamplingParams
from vllm.v1.core.sched import scheduler as sched_mod

MODEL = os.environ.get("MODEL", "/models/qwen3-4b")
OBS = []
CUR = {"mode": None, "prompt_len": None, "batch": None}


def make_prompt_tokens(n):
    return [100 + (i % 97) for i in range(n)]


_orig_sched = sched_mod.Scheduler.schedule


def _patched_sched(self, *a, **k):
    out = _orig_sched(self, *a, **k)
    self._last_sched_out = out
    return out


sched_mod.Scheduler.schedule = _patched_sched


def main():
    llm = LLM(model=MODEL, max_num_batched_tokens=8192, max_num_seqs=8,
              gpu_memory_utilization=0.5, enforce_eager=True, dtype="bfloat16",
              trust_remote_code=False)

    # Navigate to the in-process EngineCore object.
    engine = llm.llm_engine                       # LLMEngine
    client = getattr(engine, "engine_core", None)  # InprocClient
    core_obj = getattr(client, "engine_core", None)  # EngineCore
    print("engine type :", type(engine).__name__, file=sys.stderr)
    print("client type :", type(client).__name__ if client is not None else None, file=sys.stderr)
    print("core_obj    :", type(core_obj).__name__ if core_obj is not None else None, file=sys.stderr)
    print("step_fn     :", getattr(core_obj.step_fn, "__name__", core_obj.step_fn) if core_obj else None, file=sys.stderr)
    assert core_obj is not None, "could not locate in-process EngineCore"

    orig_step = core_obj.step                     # synchronous method

    def wrapped():
        t0 = time.perf_counter()
        r = orig_step()
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        so = getattr(core_obj.scheduler, "_last_sched_out", None)
        if so is not None and CUR["mode"] is not None:
            ns = list(so.num_scheduled_tokens.values())
            if CUR["mode"] == "prefill" and ns == [CUR["prompt_len"]]:
                OBS.append({"phase": "prefill", "S": CUR["prompt_len"],
                            "step_ms": (t1 - t0) * 1000.0, "ns": ns})
            elif CUR["mode"] == "decode" and ns == [1] * CUR["batch"]:
                OBS.append({"phase": "decode", "B": CUR["batch"],
                            "step_ms": (t1 - t0) * 1000.0, "ns": ns})
        return r

    core_obj.step_fn = wrapped

    CUR.update(mode="prefill", prompt_len=128, batch=1)
    llm.generate(prompts=[make_prompt_tokens(128)],
                 sampling_params=SamplingParams(max_tokens=1, temperature=0.0, ignore_eos=True))

    CUR.update(mode="decode", prompt_len=64, batch=1)
    llm.generate(prompts=[make_prompt_tokens(64)],
                 sampling_params=SamplingParams(max_tokens=8, temperature=0.0, ignore_eos=True))

    print(f"captured {len(OBS)} steps", file=sys.stderr)
    print(json.dumps(OBS, indent=1))


if __name__ == "__main__":
    main()
