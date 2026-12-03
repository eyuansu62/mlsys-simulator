#!/usr/bin/env python3
"""Inspect the vLLM 0.29 engine API to design a step-hook + profiler collector."""
import importlib
import inspect
import json
import textwrap

out = {}

def safe(fn, key):
    try:
        out[key] = fn()
    except Exception as e:
        out[key] = f"ERROR: {type(e).__name__}: {e}"

# 1. LLM / LLMEngine offline API
safe(lambda: (importlib.import_module("vllm").LLM is not None) and "vllm.LLM exists", "has_LLM")
safe(lambda: "vllm.LLMEngine" in dir(importlib.import_module("vllm")), "has_LLMEngine")

# 2. V1 engine core step
def v1_engine():
    import vllm.v1.engine.core as core
    names = [n for n in dir(core) if "EngineCore" in n or "core" in n.lower()]
    return {"module": core.__name__, "classes": names}
safe(v1_engine, "v1_engine_core")

# 3. EngineCore.step signature
def step_sig():
    import vllm.v1.engine.core as core
    for name in ("EngineCore",):
        cls = getattr(core, name, None)
        if cls and hasattr(cls, "step"):
            return {"class": name, "step_sig": str(inspect.signature(cls.step)),
                    "step_src_head": textwrap.dedent(inspect.getsource(cls.step)).splitlines()[:25]}
    # try other candidates
    return {n: str(getattr(core, n)) for n in dir(core) if "step" in n.lower()}
safe(step_sig, "enginecore_step")

# 4. SchedulerOutput structure
def sched_out():
    from vllm.v1.core.sched.output import SchedulerOutput
    return {"fields": [f for f in getattr(SchedulerOutput, "__dataclass_fields__", {})],
            "src_head": textwrap.dedent(inspect.getsource(SchedulerOutput)).splitlines()[:40]}
safe(sched_out, "scheduler_output")

# 5. Model runner execute_model (where a step actually runs the model)
def model_runner():
    import vllm.v1.worker.gpu_model_runner as m
    names = [n for n in dir(m) if "ModelRunner" in n]
    cls = getattr(m, "GPUModelRunner", None)
    return {"module": m.__name__, "classes": names,
            "has_execute_model": bool(cls and hasattr(cls, "execute_model"))}
safe(model_runner, "gpu_model_runner")

# 6. Profiler options (vLLM built-in)
def profiler():
    import vllm
    cands = []
    for n in dir(vllm):
        if "prof" in n.lower():
            cands.append(n)
    try:
        from vllm.config import ProfilerConfig  # noqa: F401
        cands.append("vllm.config.ProfilerConfig")
    except Exception:
        pass
    return cands
safe(profiler, "profiler_options")

# 7. LLM kwargs for offline (to know max_num_seqs, max_num_batched_tokens, profiler_config)
def llm_params():
    from vllm import LLM
    return [p for p in inspect.signature(LLM.__init__).parameters]
safe(llm_params, "llm_init_params")

print(json.dumps(out, indent=2, default=str))
