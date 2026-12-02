# W7900D TP / PP calibration, 2026-11-28

Frozen Qwen3-4B BF16 stage and communication profiles for eight W7900D GPUs.
The collection covers 11 layouts: TP1/2/4/8, local and cross-NUMA TP2 and PP2,
PP4, TP2 x PP2, TP4 x PP2, and TP2 x PP4. GPU 0-3 and GPU 4-7 occupy separate
NUMA nodes. Profiles are opt-in and do not change simulator defaults.

## Reproduce a prediction

From the repository root, with Python 3.11+:

```sh
python -m pip install -e .
python -m mlsys_sim simulate --experiment examples/w7900d-20261128/experiments/tp4-pp2.json --out runs/w7900d-replay
```

All 11 experiment files use paths relative to themselves. CPU replay needs no
GPU, model weights, vLLM installation, or access to the acquisition machine.
Each example selects batch 8, input 128, output 8; the measurement tables cover
batch 1/4/8 and input 32/128/512/1024 with output 8.

## Results and evidence

- [HTML report](report.html): accuracy, communication errors and performance.
- [Accuracy JSON](accuracy.json): per-layout independent validation metrics.
- [Performance CSV](measurements.csv): per-layout, per-shape measured performance.
- `profiles/`: frozen stage profiles; `communication-profile.json`: final
  placement-specific communication profile, using bytes-linear interpolation.
- `reports/`: detailed validation results, including prediction/observation rows.
- `receipts/`: environment, model, protocol, freeze and completion records.
- [Manifest](manifest.json): SHA256 and size for the 81 original delivery files.
  This README is an additional submission guide and is not in that manifest.
- [Raw artifact manifest](receipts/raw-artifacts-manifest.json): paths, sizes and
  SHA256 for raw acquisitions retained in the original experiment workspace.
  Those `/work/...` paths describe the collection container, not public download
  URLs. Full recollection/re-scoring from raw captures requires those artifacts.

All 11 layouts have 100% replay coverage. Stage MAPE is 0.76%-4.65%; TTFT MAPE
is 1.03%-5.83%; throughput MAPE is 1.59%-14.31%. PP4 TPOT MAPE is 15.15%.
Unseen-message-size communication MAPE, equally weighted across groups, is
5.00% P2P, 6.46% AllReduce and 9.24% AllGather; worst-group AllGather is 35.48%.
These are errors, not an accuracy score obtained by subtracting MAPE from 100.

**There is no uncalibrated simulator baseline comparison in this submission.**
`reports/communication-baseline-summary.json` is the initial measured
communication calibration before refinement, not the original analytical
simulator. No relative improvement over that simulator is claimed.

## Validity and limitations

Training and validation use separate processes, with profiles frozen before
validation. Stage validation repeats calibrated shapes; it does not establish
unseen-shape accuracy. The execution domain is eager, synchronous MRv1, without
prefix caching, chunked prefill or custom AllReduce. Native scheduling supports
mixed batches, but submitted batches here have homogeneous shapes.

Whole-stage profiles already include TP collectives; the separate communication
model only adds native PP boundary costs when combined with those profiles.
Analytical mode can instead use measured TP communication. The model does not
simulate link contention or communication/compute overlap. These experiments
do not establish loaded-server SLA or saturated multi-microbatch PP throughput.

Software identities and hardware matches are enforced by profile loading. The
receipt `source-manifest.json` records acquisition-time file hashes; later
documentation or formatting changes do not rewrite those historical receipts.

The collection scripts in `scripts/parallel_calibration/` document the original
`/work` container layout and require HIP PyTorch/RCCL and the pinned model for
recollection. They are not required to run the portable CPU examples above.
