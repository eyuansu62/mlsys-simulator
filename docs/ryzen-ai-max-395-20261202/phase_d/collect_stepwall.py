#!/usr/bin/env python3
"""Phase D collector — step-wall observations of Qwen3-4B on the Ryzen 395 iGPU.

Runs inside the rocm/vllm container (vLLM 0.29.1.dev0). Loads the model once
(offline LLM), then captures one clean per-step wall time + shape per iteration.

Hook (validated by smoke_stepwall.py against this build):
  * VLLM_ENABLE_V1_MULTIPROCESSING=0  -> in-process engine core so the hook
    below takes effect.
  * After LLM() creation, force EngineCore.step_fn to wrap the *synchronous*
    EngineCore.step (schedule -> execute -> future.result() -> sample ->
    update; no batch queue). This bypasses step_with_batch_queue, whose
    per-call wall time is polluted by submit-only steps.
  * Patch Scheduler.schedule to capture num_scheduled_tokens -> the shape.

Grid:
  prefill: S=128/512/2048  (B=1, single request, max_tokens=1, 100 samples)
  decode:  B=1/4/16, C=1024 (max_tokens=128 -> ~127 decode samples per call)
Sessions: rep1/rep2/rep3 (3 re-acquisitions per shape).

Context convention (matches import_cost_trace.reconstruct_contexts):
  prefill context_lengths = [0];  decode step p (0-based) context = C + p.

Output JSON: {run_context, observations:[{phase, shape, session, step_ms,
num_scheduled, context_lengths, sample_index}]}
"""
import json
import os
import sys

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

import time

import torch
import vllm
from vllm import LLM, SamplingParams
from vllm.v1.core.sched import scheduler as sched_mod

MODEL = os.environ.get("MODEL", "/models/qwen3-4b")
OUT = os.environ.get("OUT", "/workspace/phase_d_stepwall.json")

PREFILL_SHAPES = [128, 512, 2048]
PREFILL_SAMPLES = 100
DECODE_SHAPES = [(1, 1024), (4, 1024), (16, 1024)]
DECODE_TOKENS = 128
SESSIONS = ["rep1", "rep2", "rep3"]

LLM_KWARGS = {"max_num_batched_tokens": 16384, "max_num_seqs": 64,
              "gpu_memory_utilization": 0.9, "enforce_eager": False,
              "dtype": "bfloat16", "enable_prefix_caching": False}

OBS = []
CUR = {"mode": None, "session": None, "prompt_len": None, "batch": None,
       "n_pref": 0, "n_dec": 0}


def make_prompt_tokens(n):
    return [100 + (i % 97) for i in range(n)]


_orig_sched = sched_mod.Scheduler.schedule


def _patched_sched(self, *a, **k):
    out = _orig_sched(self, *a, **k)
    self._last_sched_out = out
    return out


sched_mod.Scheduler.schedule = _patched_sched


def _run_context(llm) -> dict:
    ctx = {"environment": {}, "engine": {}, "llm_kwargs": dict(LLM_KWARGS)}
    import platform
    ctx["environment"]["vllm"] = vllm.__version__
    ctx["environment"]["torch"] = torch.__version__
    ctx["environment"]["python"] = platform.python_version()
    try:
        ctx["environment"]["device"] = torch.cuda.get_device_name(0)
    except Exception as e:
        ctx["environment"]["device"] = f"err {type(e).__name__}"
    try:
        cfg = llm.llm_engine.vllm_config
        comp = getattr(cfg, "compilation_config", None)
        if comp is not None:
            ctx["engine"]["compilation_mode"] = str(getattr(comp, "mode", ""))
            ctx["engine"]["cudagraph_mode"] = str(getattr(comp, "cudagraph_mode", ""))
        sc = getattr(cfg, "scheduler_config", None)
        if sc is not None:
            ctx["engine"]["async_scheduling"] = bool(getattr(sc, "async_scheduling", None))
        par = getattr(cfg, "parallel_config", None)
        ctx["engine"]["tensor_parallel_size"] = getattr(par, "tensor_parallel_size", 1)
    except Exception as e:
        ctx["engine"]["note"] = f"config access: {type(e).__name__}: {e}"
    return ctx


def main():
    print("loading model...", file=sys.stderr)
    llm = LLM(model=MODEL, **LLM_KWARGS, trust_remote_code=False)
    ctx = _run_context(llm)
    print(f"run_context: {json.dumps(ctx, default=str)[:400]}", file=sys.stderr)

    # Navigate to the in-process EngineCore and force the synchronous step.
    core_obj = llm.llm_engine.engine_core.engine_core
    assert type(core_obj).__name__ == "EngineCore", type(core_obj).__name__
    orig_step = core_obj.step

    def wrapped():
        t0 = time.perf_counter()
        r = orig_step()
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        so = getattr(core_obj.scheduler, "_last_sched_out", None)
        if so is None or CUR["mode"] is None:
            return r
        ns = list(so.num_scheduled_tokens.values())
        if CUR["mode"] == "prefill" and ns == [CUR["prompt_len"]]:
            OBS.append({"phase": "prefill", "shape": f"S={CUR['prompt_len']}",
                        "session": CUR["session"], "step_ms": (t1 - t0) * 1000.0,
                        "num_scheduled": ns, "context_lengths": [0],
                        "sample_index": CUR["n_pref"]})
            CUR["n_pref"] += 1
        elif CUR["mode"] == "decode" and ns == [1] * CUR["batch"]:
            c = CUR["prompt_len"] + CUR["n_dec"]
            OBS.append({"phase": "decode",
                        "shape": f"B={CUR['batch']},C={CUR['prompt_len']}",
                        "session": CUR["session"], "step_ms": (t1 - t0) * 1000.0,
                        "num_scheduled": ns, "context_lengths": [c] * CUR["batch"],
                        "sample_index": CUR["n_dec"]})
            CUR["n_dec"] += 1
        return r

    core_obj.step_fn = wrapped

    # Warmup (not recorded): trigger JIT / graph dispatch / detokenizer.
    CUR.update(mode=None, session=None)
    llm.generate(prompts=[make_prompt_tokens(64)],
                 sampling_params=SamplingParams(max_tokens=2, temperature=0.0, ignore_eos=True))
    CUR.update(mode=None, session=None)

    pref_params = SamplingParams(max_tokens=1, temperature=0.0, ignore_eos=True)
    dec_params = SamplingParams(max_tokens=DECODE_TOKENS, temperature=0.0, ignore_eos=True)

    for session in SESSIONS:
        for S in PREFILL_SHAPES:
            CUR.update(mode="prefill", session=session, prompt_len=S, batch=1,
                       n_pref=0, n_dec=0)
            for _ in range(PREFILL_SAMPLES):
                llm.generate(prompts=[make_prompt_tokens(S)], sampling_params=pref_params)
            print(f"prefill S={S} {session}: {CUR['n_pref']} obs", file=sys.stderr)
        for (B, CL) in DECODE_SHAPES:
            CUR.update(mode="decode", session=session, prompt_len=CL, batch=B,
                       n_pref=0, n_dec=0)
            prompts = [make_prompt_tokens(CL) for _ in range(B)]
            llm.generate(prompts=prompts, sampling_params=dec_params)
            print(f"decode B={B} C={CL} {session}: {CUR['n_dec']} obs", file=sys.stderr)

    out = {"run_context": ctx, "observations": OBS}
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"wrote {OUT}: {len(OBS)} observations", file=sys.stderr)
    from collections import Counter
    c = Counter((o["phase"], o["shape"], o["session"]) for o in OBS)
    for k in sorted(c):
        print(f"  {k}: {c[k]}", file=sys.stderr)


if __name__ == "__main__":
    main()
