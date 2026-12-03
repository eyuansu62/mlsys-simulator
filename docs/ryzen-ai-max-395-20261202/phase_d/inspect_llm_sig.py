#!/usr/bin/env python3
"""Print the real LLM.__init__ signature in this vLLM build (no model load)."""
import inspect
import vllm

print("vllm.__version__ =", vllm.__version__)
from vllm import LLM  # noqa: E402

sig = inspect.signature(LLM.__init__)
print("LLM.__init__ params:")
for name, p in sig.parameters.items():
    d = "<required>" if p.default is inspect._empty else p.default
    kind = {
        inspect.Parameter.POSITIONAL_ONLY: "posonly",
        inspect.Parameter.POSITIONAL_OR_KEYWORD: "pos_or_kw",
        inspect.Parameter.KEYWORD_ONLY: "kw_only",
        inspect.Parameter.VAR_POSITIONAL: "var_pos(*args)",
        inspect.Parameter.VAR_KEYWORD: "var_kw(**kwargs)",
    }[p.kind]
    print(f"  [{kind}] {name} = {d}")
