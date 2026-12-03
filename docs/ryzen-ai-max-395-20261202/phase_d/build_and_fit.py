#!/usr/bin/env python3
"""Phase D — build the 395 step-wall dataset and run the whole-step fit + validate.

Pipeline (all local, no GPU):
  1. Build the Qwen3-4B experiment on the Ryzen AI MAX+ 395 DeviceSpec (catalog v2).
  2. For each collected observation, compute nominal_cost_features (nominal macros)
     and emit a step_wall record with the configured 395 runtime domain.
  3. Retrospective group holdout split:
       training = rep1+rep2 x ENDPOINT shapes
       holdout  = rep3 x MIDDLE shapes   (session-disjoint AND shape-disjoint)
       repeat   = rep3 x ENDPOINT shapes
       unused   = rep1+rep2 x MIDDLE shapes
  4. freeze_step_fit_spec -> fit_step_costs -> validate_analytical_costs.

Run: PYTHONPATH=<repo> python3 .../phase_d/build_and_fit.py
"""
import gzip
import json
import sys
from dataclasses import replace
from pathlib import Path

from mlsys_sim.config import experiment_from_dict
from mlsys_sim.agent_catalog import resolve_agent_device
from mlsys_sim.analytical_cost import nominal_cost_features, analytical_cost_identity
from mlsys_sim import cost_calibration as base
from mlsys_sim import step_cost_calibration as stepcal

HERE = Path(__file__).resolve().parent
OBS = json.load(open(HERE / "phase_d_stepwall.json"))
REPO = HERE.parent.parent.parent
DATASET = REPO / "examples/runtime_cost_20261116/dataset.json.gz"

MODEL_ID = "qwen3-4b"
TIMING_BOUNDARY = "ryzen395_step_hook_wall_v1"
EXEC_MODE = "graph_full_and_piecewise_configured"
BACKEND = "ROCM_ATTN"
CALIBRATION_ID = "ryzen395-qwen3-4b-v1"

ENDPOINTS = {"S=128", "S=2048", "B=1,C=1024", "B=16,C=1024"}
MIDDLES = {"S=512", "B=4,C=1024"}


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
        "compute_tflops": dev.compute_tflops,
        "memory_bandwidth_gbps": dev.memory_bandwidth_gbps,
    }]
    exp = experiment_from_dict(exp_dict)
    exp = replace(exp, calibration=replace(exp.calibration,
                                           analytical_cost_timing_boundary=TIMING_BOUNDARY))
    return exp, dev, exp_dict


def role(run, shape):
    if run in ("rep1", "rep2") and shape in ENDPOINTS:
        return "training"
    if run == "rep3" and shape in MIDDLES:
        return "holdout"
    if run == "rep3":
        return "repeat"
    return "unused"


def main():
    exp, dev, exp_dict = build_experiment()
    identity = analytical_cost_identity(exp)
    domain = {"identity_sha256": identity, "execution_mode": EXEC_MODE,
              "attention_backend": BACKEND, "timing_boundary": TIMING_BOUNDARY}
    print(f"395 DeviceSpec: {dev.memory_bytes/1024**3:.2f} GiB / "
          f"{dev.compute_tflops} TFLOPS / {dev.memory_bandwidth_gbps} GB/s")
    print(f"domain identity_sha256: {identity}")

    records, split_map = [], {"training": [], "holdout": [], "repeat": [], "unused": []}
    for o in OBS["observations"]:
        phase, shape, session = o["phase"], o["shape"], o["session"]
        queries, contexts = o["num_scheduled"], o["context_lengths"]
        feat = nominal_cost_features(exp, phase, queries, contexts)
        rec = {
            "record_id": f"{MODEL_ID}:{session}:{phase}:{shape}:{o['sample_index']}",
            "model_id": MODEL_ID, "phase": phase, "shape": shape,
            "session_id": f"ryzen395:{session}", "group_id": f"{MODEL_ID}:{phase}:{shape}",
            "query_tokens": queries, "context_lengths": contexts, "layers": feat["layers"],
            "nominal_nonattention_ms": feat["nonattention_ms"],
            "nominal_attention_ms": feat["attention_ms"], "domain": domain,
            "kind": "step_wall", "observed_ms": o["step_ms"],
        }
        records.append(rec)
        split_map[role(session, shape)].append(rec["record_id"])

    dataset = {"schema_version": 1, "kind": "analytical_cost_dataset_v1", "records": records,
               "experiments": {MODEL_ID: exp_dict},
               "source": {"kind": "measured", "device_id": dev.id, "device_name": dev.name,
                          "vllm": OBS["run_context"]["environment"]["vllm"],
                          "torch": OBS["run_context"]["environment"]["torch"],
                          "study": "Ryzen AI MAX+ 395 iGPU step-hook wall collection (Phase D 20261203)"}}

    split = base.freeze_cost_split(dataset, training_record_ids=split_map["training"],
                                   holdout_record_ids=split_map["holdout"],
                                   repeat_record_ids=split_map["repeat"], max_relative_error=0.3)
    print(f"\nsplit: training={len(split['training_record_ids'])} "
          f"holdout={len(split['holdout_record_ids'])} repeat={len(split['repeat_record_ids'])} "
          f"unused={len(split['unused_record_ids'])}")

    fit_spec = stepcal.freeze_step_fit_spec(split, max_training_process_ratio=1.25)
    fit = stepcal.fit_step_costs(dataset, split, calibration_id=CALIBRATION_ID, fit_spec=fit_spec)

    out = HERE / "out"
    out.mkdir(exist_ok=True)
    if fit.get("status") == "REJECTED":
        print(f"\nFIT REJECTED: {fit.get('rejections')}")
        json.dump(fit, open(out / "fit_rejected.json", "w"), indent=1)
        return 1

    val = base.validate_analytical_costs(dataset, fit)

    # ---- summary ----
    print("\n=== whole-step fit ===")
    for cost, diag in zip(fit["cost_specs"], fit["diagnostics"]):
        aff = diag["whole_step_affine"]
        print(f"{cost['phase']:8s} scale={cost['nonattention_scale']:.4f} "
              f"intercept={cost['runtime_fixed_us']:.1f}us "
              f"cells={len(diag['training_cells'])}")
    print(f"\nvalidation verdict: {val['verdict']}")
    for label in ("holdout", "repeats"):
        part = val[label]
        print(f"  {label:8s} verdict={part['verdict']} coverage={part['coverage']} "
              f"cell_mape={part['calibrated'].get('cell_mape')}")

    json.dump({"run_context": OBS["run_context"], "source": dataset["source"],
               "domain": domain, "identity_sha256": identity},
              open(out / "dataset_meta.json", "w"), indent=1)
    json.dump(dataset, open(out / "dataset.json", "w"), indent=1, sort_keys=True)
    json.dump(split, open(out / "split.json", "w"), indent=1, sort_keys=True)
    json.dump(fit_spec, open(out / "fit_spec.json", "w"), indent=1, sort_keys=True)
    json.dump(fit, open(out / "fit.json", "w"), indent=1, sort_keys=True)
    json.dump(val, open(out / "validation.json", "w"), indent=1, sort_keys=True)
    print(f"\nwrote {len(records)} records + split/fit_spec/fit/validation to {out}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
