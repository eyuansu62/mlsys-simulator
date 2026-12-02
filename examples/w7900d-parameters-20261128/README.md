# W7900D parameters for the existing analytical model

This replaces the withdrawn lookup-based proposal with a fit of **six existing
main parameters**. Communication and computation formulas are unchanged from
main commit `557a77598b679d73769b4b3fdbe6994cf6642ebd`. The only simulator code
extension resolves a hardware parameter file into the existing configuration.

- [Hardware parameters](hardware/w7900d.json): physical inventory plus fitted scalars.
- [Experiment](experiment.json): selects that file and four devices for TP2 x PP2.
- [Baseline experiment](baseline-experiment.json): identical model/workload/placement,
  referencing the original parameter file.
- [Report](results/report.html): same-data baseline, communication-only and fully
  fitted predictions, including independent repeats and held-out stage shapes.
- [Validation JSON](results/validation.json): complete metrics, including regressions.
- [Fitting protocol](protocol.json): frozen split and objective, before fitting.

From the repository root:

```sh
python -m mlsys_sim simulate --experiment examples/w7900d-parameters-20261128/experiment.json --out runs/w7900d-fitted
python -m mlsys_sim simulate --experiment examples/w7900d-parameters-20261128/baseline-experiment.json --out runs/w7900d-baseline
```

The reference form needs the configuration-loading extension in this branch.
The fully expanded equivalents in `results/experiments/` run on original main
without that extension. No SciPy, GPU, vLLM or model weights are needed for
simulation. `experiments/` contains references for all ten main-supported
layouts, with both original and fitted parameters. TP8 remains unsupported.

## What was fitted

| Parameter | Original | Fitted |
| --- | ---: | ---: |
| `infra.link_latency_us` | 5 | 52.4503 |
| `infra.link_bandwidth_gbps` (GB/s) | 20 | 22.1410 |
| `calibration.compute_efficiency` | 0.5 | 1.0 (upper bound) |
| `calibration.bandwidth_efficiency` | 0.5 | 0.472283 |
| `calibration.launch_overhead_us` | 2 | approximately 0 (lower bound) |
| `calibration.framework_overhead_us` | 5 | approximately 0 (lower bound) |

The nominal device specifications remain 61.3 TFLOP/s and 864 GB/s, as in the
acquisition configuration. These are not additional fitted degrees of freedom.
There is one shared communication pair across operations and placements, and
one shared set of four execution coefficients across layouts and phases.

## Accuracy and the remaining model problem

Unseen-size communication MAPE, equally weighted across GPU groups:

| Primitive | Original % | Fitted % |
| --- | ---: | ---: |
| P2P | 59.91 | 33.63 |
| AllReduce | 54.73 | 16.76 |
| AllGather | 61.05 | 30.60 |

The average improvement hides an important regression: **four-rank AllReduce
on GPUs 0-3 worsens from 56.82% to 94.04% MAPE** on unseen sizes. GPUs 4-7 also
worsen. A single ring latency/bandwidth pair is not an adequate model for all
the measured primitive and rank-count domains.

Whole-stage validation MAPE improves from 22.53%-62.75% across layouts to
11.71%-47.09%, but TP4 remains at 47.09%. Its held-out-shape decode MAPE remains
57.11%. End-to-end throughput MAPE improves in each tested layout but still
reaches 51.90% for TP2 x PP4. These are experimental parameters, not a generally
validated hardware preset.

The optimizer pushes compute efficiency to its upper bound and both overhead
parameters to their lower bounds. This is a diagnostic about this model and
timing data, **not evidence that actual launch/framework overhead is zero**.
It is not legitimate to keep adjusting these scalars until the validation
looks better or to silently substitute measured stage times.

## What to investigate next

1. Separate host call/synchronization overhead from rank-dependent link latency.
   The current ring formula multiplies one latency by the number of rounds,
   whereas the measured interval also includes host-visible completion costs.
   A possible next model is `host_fixed + rounds * link_latency + traffic / bw`;
   this is a hypothesis, not an implemented or validated improvement.
2. Examine per-primitive and rank-count residuals before deciding whether
   different collective algorithms or placements require distinct parameters.
3. Check that nominal compute throughput matches the BF16 kernel execution
   path, and investigate prefill/decode and PP residuals. Boundary-hitting
   coefficients alone do not identify the underlying cause.
4. Validate any equation change on shapes excluded from fitting and, when data
   becomes available, another model. This study contains only Qwen3-4B.

## Data and reproduction

`observations.json.gz` contains the previously collected primitive samples,
formal stage records, and validation request cohorts. Source paths, byte sizes
and hashes are retained inside it. Data is from separate original training and
validation processes. Additionally, batch 4 and input 512 are excluded from
stage parameter fitting. Previously viewed validation data makes this a
**retrospective analysis, not a new blind experiment**. No new GPU jobs ran.

Offline fitting needs NumPy and SciPy (run used NumPy/SciPy versions are saved
in `results/fit.json`); these are not simulator runtime dependencies:

```sh
python scripts/fit_w7900d_parameters.py --data examples/w7900d-parameters-20261128/observations.json.gz --protocol examples/w7900d-parameters-20261128/protocol.json --out runs/w7900d-refit
python scripts/export_w7900d_hardware.py --data examples/w7900d-parameters-20261128/observations.json.gz --results runs/w7900d-refit --out runs/w7900d-package
```

Use new output locations. The fitter checks the observation SHA256 and rejects
changes to main's model equations or configuration validation. It fits only
training data, writes frozen parameters before scoring validation, and checks
its optimization features against the actual `AnalyticalModel` implementation.
The exporter verifies all 20 reference configurations equal their fully inline
counterparts after loading.

Validation of the configuration extension: 36 configuration/CLI/serialization
tests run, 1 optional-PyYAML test skipped, the rest passed; Ruff and Mypy passed.
Both the hardware-reference baseline and fitted CLI examples completed.
