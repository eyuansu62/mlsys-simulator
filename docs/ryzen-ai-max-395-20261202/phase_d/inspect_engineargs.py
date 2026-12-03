#!/usr/bin/env python3
"""How does LLM() forward kwargs to EngineArgs, and does EngineArgs accept scheduler_config?"""
import inspect
import textwrap

print("=== LLM.__init__ tail (how kwargs -> EngineArgs) ===")
from vllm import LLM  # noqa: E402
src = textwrap.dedent(inspect.getsource(LLM.__init__))
lines = src.splitlines()
# print the last ~30 lines (where EngineArgs is constructed)
for ln in lines[-30:]:
    print(ln)

print("\n=== EngineArgs.__init__ has scheduler_config? ===")
try:
    from vllm.engine.arg_utils import EngineArgs
    params = list(inspect.signature(EngineArgs.__init__).parameters)
    print("scheduler_config in EngineArgs:", "scheduler_config" in params)
    cfg = [p for p in params if "config" in p]
    print("config-like EngineArgs params:", cfg)
except Exception as e:
    print("EngineArgs import err:", type(e).__name__, e)

print("\n=== SchedulerConfig fields ===")
try:
    from vllm.config import SchedulerConfig
    flds = list(SchedulerConfig.__dataclass_fields__)
    print("async_scheduling in SchedulerConfig:", "async_scheduling" in flds)
    print("all fields:", flds)
except Exception as e:
    print("SchedulerConfig err:", type(e).__name__, e)
