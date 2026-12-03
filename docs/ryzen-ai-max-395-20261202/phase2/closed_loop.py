#!/usr/bin/env python3
"""Phase E — closed-loop validation: does the simulator predict the 395?

Builds a Qwen3-4B experiment on the Ryzen AI MAX+ 395 DeviceSpec (resolved from
catalog v2), predicts step times with two analytical baselines, and compares
point-by-point against the Phase C (phase1) real-hardware measurements.

Baselines:
  nominal  — efficiency 1.0, no launch/framework overhead (pure physics on the
             395's measured 210 GB/s + 24 TFLOPS); a time lower bound.
  default  — the out-of-box calibration (0.5 compute/bandwidth efficiency),
             which was tuned on the 9070 XT, not the 395.

Output: a comparison table on stdout + JSON in out/closed_loop_results.json.
"""
import gzip
import json
from pathlib import Path

from mlsys_sim.config import experiment_from_dict
from mlsys_sim.agent_catalog import resolve_agent_device
from mlsys_sim.analytical_cost import _nominal_experiment
from mlsys_sim.performance import AnalyticalModel

HERE = Path(__file__).resolve().parent
DATASET = HERE.parent.parent.parent / "examples/runtime_cost_20261116/dataset.json.gz"
PHASE1 = HERE.parent / "phase1"


def build_experiment():
    with gzip.open(DATASET, "rt") as fh:
        ds = json.load(fh)
    for eid, exp in ds["experiments"].items():
        if "4b" in eid:
            exp_dict = dict(exp)
            break
    dev = resolve_agent_device("ryzen-ai-max-395", "gpu0")
    exp_dict["infra"]["devices"] = [{
        "id": dev.id, "name": dev.name, "memory_bytes": dev.memory_bytes,
        "compute_tflops": dev.compute_tflops, "memory_bandwidth_gbps": dev.memory_bandwidth_gbps,
    }]
    return experiment_from_dict(exp_dict), dev


def predict(model, phase, batch, query, context):
    est = model.estimate_step(phase, [query] * batch, [context] * batch)
    return est


def load_phase1():
    # latest phase1 results
    res_files = sorted((PHASE1 / "out").glob("results_*.json"))
    with open(res_files[-1]) as fh:
        return json.load(fh)


def main():
    exp, dev = build_experiment()
    nominal = AnalyticalModel(_nominal_experiment(exp))
    default = AnalyticalModel(exp)
    p1 = load_phase1()

    # Phase C measurements keyed for lookup
    dec_meas = {r["concurrency"]: r for r in p1["concurrency_sweep"]}
    prefill_meas = p1["prefill_sweep"]  # list with actual_prompt_tokens, ttft_s

    print(f"# Closed-loop validation — Qwen3-4B on {dev.name}")
    print(f"DeviceSpec: {dev.memory_bytes/1024**3:.2f} GiB, {dev.compute_tflops} TFLOPS, "
          f"{dev.memory_bandwidth_gbps} GB/s\n")

    rows = []

    # ---- Decode: sweep batch, representative context 1024 ----
    print("## Decode (query=1/seq, context=1024) — nominal vs default vs measured")
    print(f"{'B':>4} {'nom_ms':>8} {'nom_tps':>9} {'def_ms':>8} {'meas_tpot_ms':>12} {'meas_agg_tps':>13} "
          f"{'meas/nom':>9}")
    for B in (1, 2, 4, 8, 16, 32):
        n = predict(nominal, "decode", B, 1, 1024)
        d = predict(default, "decode", B, 1, 1024)
        m = dec_meas.get(B)
        m_tpot_ms = m["per_req_tpot_mean_s"] * 1000 if m else None
        m_agg = m["aggregate_output_tok_s"] if m else None
        ratio = (m_tpot_ms / n.duration_ms) if (m and m_tpot_ms) else None
        rows.append({"phase": "decode", "batch": B, "context": 1024,
                     "nominal_ms": n.duration_ms, "default_ms": d.duration_ms,
                     "meas_tpot_ms": m_tpot_ms, "meas_agg_tok_s": m_agg,
                     "meas_over_nominal": ratio})
        print(f"{B:>4} {n.duration_ms:>8.2f} {B/(n.duration_ms/1000):>9.1f} {d.duration_ms:>8.2f} "
              f"{(m_tpot_ms if m_tpot_ms else 0):>12.1f} {(m_agg if m_agg else 0):>13.1f} "
              f"{(ratio if ratio else 0):>9.3f}")

    # ---- Prefill: measured prompt lengths, batch=1 ----
    print("\n## Prefill (B=1) — nominal vs default vs measured TTFT")
    print(f"{'S':>6} {'nom_ms':>9} {'nom_tflops':>11} {'def_ms':>9} {'meas_ttft_ms':>13} "
          f"{'meas_over_nom':>13} {'implied_tflops':>14}")
    for pm in prefill_meas:
        S = pm["actual_prompt_tokens"]
        n = predict(nominal, "prefill", 1, S, 0)
        d = predict(default, "prefill", 1, S, 0)
        tt = pm["ttft_s"] * 1000
        # implied effective TFLOPS from measured (2*params per token approx)
        params = 4.0e9
        implied = (2 * params * S) / (pm["ttft_s"]) / 1e12
        ratio = tt / n.duration_ms
        rows.append({"phase": "prefill", "batch": 1, "query": S,
                     "nominal_ms": n.duration_ms, "default_ms": d.duration_ms,
                     "meas_ttft_ms": tt, "meas_over_nominal": ratio,
                     "implied_tflops": implied})
        print(f"{S:>6} {n.duration_ms:>9.2f} {(2*params*S)/(n.duration_ms/1000)/1e12:>11.1f} "
              f"{d.duration_ms:>9.2f} {tt:>13.1f} {ratio:>13.3f} {implied:>14.1f}")

    out = {"device": {"id": dev.id, "name": dev.name, "memory_bytes": dev.memory_bytes,
                      "compute_tflops": dev.compute_tflops, "memory_bandwidth_gbps": dev.memory_bandwidth_gbps},
           "rows": rows}
    with open(HERE / "out/closed_loop_results.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nwrote {HERE/'out'/'closed_loop_results.json'}")


if __name__ == "__main__":
    main()
