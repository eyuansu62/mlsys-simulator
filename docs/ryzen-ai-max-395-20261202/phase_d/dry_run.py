#!/usr/bin/env python3
"""Local dry-run: validate 395 experiment build + nominal features + identity (no data needed)."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent.parent))

from build_and_fit import build_experiment  # noqa: E402
from mlsys_sim.analytical_cost import nominal_cost_features, analytical_cost_identity  # noqa: E402

exp, dev, exp_dict = build_experiment()
print(f"395 DeviceSpec: {dev.memory_bytes/1024**3:.2f} GiB / {dev.compute_tflops} TFLOPS / {dev.memory_bandwidth_gbps} GB/s")
print(f"num_layers: {exp.strategy.model.num_layers}")
print(f"identity: {analytical_cost_identity(exp)}")
print(f"calibration boundary: {exp.calibration.analytical_cost_timing_boundary}")

for (phase, q, c) in [("prefill", [128], [0]), ("prefill", [2048], [0]),
                      ("decode", [1], [1024]), ("decode", [1] * 16, [1024] * 16)]:
    f = nominal_cost_features(exp, phase, q, c)
    whole = f["nonattention_ms"] + f["attention_ms"]
    print(f"{phase:8s} {str(q):8s} c={c[0]:5d}  nonatt={f['nonattention_ms']:8.3f}ms  "
          f"att={f['attention_ms']:8.3f}ms  whole={whole:8.3f}ms  layers={f['layers']}")
print("\nOK — experiment + nominal features + identity all compute.")
