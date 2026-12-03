#!/usr/bin/env python3
"""Phase D — does the calibrated model predict the 395 better than the raw baselines?

Compares, per shape, four predictions against the collected measured median:
  nominal   — efficiency 1.0, no overhead (physics lower bound)
  default   — out-of-box efficiency (tuned on the 9070 XT, not the 395)
  calibrated— Phase D whole-step fit (nominal macros x scale + intercept)
  measured  — collection per-shape/session median

Run: PYTHONPATH=<repo> python3 .../phase_d/compare_calibration.py
"""
import json
import statistics
from dataclasses import replace
from pathlib import Path

from mlsys_sim.schema import AnalyticalCostSpec
from mlsys_sim.analytical_cost import corrected_analytical_step
from mlsys_sim.performance import AnalyticalModel
from build_and_fit import build_experiment, EXEC_MODE, BACKEND

HERE = Path(__file__).resolve().parent
OBS = json.load(open(HERE / "phase_d_stepwall.json"))
fit = json.load(open(HERE / "out/fit.json"))

SHAPES = [
    ("prefill", [128], [0], "S=128"),
    ("prefill", [512], [0], "S=512"),
    ("prefill", [2048], [0], "S=2048"),
    ("decode", [1], [1024], "B=1,C=1024"),
    ("decode", [1] * 4, [1024] * 4, "B=4,C=1024"),
    ("decode", [1] * 16, [1024] * 16, "B=16,C=1024"),
]


def measured_median(phase, shape):
    vals = [o["step_ms"] for o in OBS["observations"]
            if o["phase"] == phase and o["shape"] == shape]
    return statistics.median(vals) if vals else None


def main():
    exp, dev, _ = build_experiment()
    nominal_model = AnalyticalModel(replace(exp, calibration=replace(
        exp.calibration, analytical_costs=(), compute_efficiency=1.0,
        bandwidth_efficiency=1.0, launch_overhead_us=0.0, framework_overhead_us=0.0)))
    default_model = AnalyticalModel(exp)  # dataset default efficiencies

    costs = tuple(AnalyticalCostSpec(**c) for c in fit["cost_specs"])
    exp_cal = replace(exp, calibration=replace(exp.calibration,
                  analytical_costs=costs, backend="analytical",
                  prefill_execution_mode=EXEC_MODE, decode_execution_mode=EXEC_MODE,
                  prefill_attention_backend=BACKEND, decode_attention_backend=BACKEND))

    print(f"# Calibrated vs baselines — Qwen3-4B on {dev.name}\n")
    print(f"{'shape':14s} {'nominal':>9s} {'default':>9s} {'calib':>9s} {'measured':>9s} "
          f"{'cal/meas':>9s} {'nom/meas':>9s}")
    rows = []
    for (phase, q, c, label) in SHAPES:
        nom = nominal_model.estimate_step(phase, q, c).duration_ms
        default = default_model.estimate_step(phase, q, c).duration_ms
        cal = corrected_analytical_step(exp_cal, phase, q, c).duration_ms
        meas = measured_median(phase, label)
        rows.append({"phase": phase, "shape": label, "nominal_ms": nom, "default_ms": default,
                     "calibrated_ms": cal, "measured_ms": meas,
                     "cal_over_meas": cal / meas, "default_over_meas": default / meas,
                     "nom_over_meas": nom / meas})
        print(f"{label:14s} {nom:9.2f} {default:9.2f} {cal:9.2f} {meas:9.2f} "
              f"{(cal/meas):9.3f} {(nom/meas):9.3f}")

    def mape(key):
        return statistics.mean(abs(r[key] - 1) for r in rows)

    print(f"\nmean |pred/meas - 1| over 6 shapes:  calibrated={mape('cal_over_meas'):.3f}  "
          f"default={mape('default_over_meas'):.3f}  nominal={mape('nom_over_meas'):.3f}")
    json.dump({"rows": rows}, open(HERE / "out/compare_results.json", "w"), indent=1)
    print(f"wrote {HERE/'out'/'compare_results.json'}")


if __name__ == "__main__":
    main()
