# Communication profiles by physical placement

`calibration.placement_communication_profile_path` selects an opt-in measured
communication model for a single replica. It complements the existing native
PP profile contract; the two communication profile selectors are mutually
exclusive. TP degrees 1, 2, 4 and 8 are accepted, with the existing head,
dimension, KV replication and device-count checks retained.

```json
{
  "calibration": {
    "placement_communication_profile_path": "communication-profile.json"
  }
}
```

Merge this fragment into a complete experiment. The profile must match the
ordered physical device IDs, device names/capacities, activation dtype, driver,
ROCm and RCCL identity. A pair `gpu0 -> gpu4` does not authorize a prediction for
`gpu4 -> gpu0`, and a four-rank group does not supply an eight-rank estimate.
Paths resolve relative to the experiment file, like other profile selectors.

The version-one format uses `kind="placement_communication_profile"` and
`model="piecewise_linear_bytes_no_extrapolation"`. Each ordered group has
operation-specific knots (`message_bytes`, `mean_ms`, `n`), with at least five
retained observations per knot. Exact sizes use the measured mean; other sizes
interpolate linearly in bytes only between adjacent knots no more than four
times apart. Missing placements, missing operations, sparse intervals and
out-of-range bytes fail with `OUT_OF_COMMUNICATION_CALIBRATION_DOMAIN`.
Extrapolation is never silently enabled by a stage-profile option.

Byte conventions are part of the format:

* AllReduce: full input tensor bytes on each participant.
* AllGather: full gathered output bytes, with input bytes divided by group size.
* P2P: one unidirectional message, not round-trip time divided by two.

The optional acquisition tools in `scripts/parallel_calibration` require real
HIP PyTorch/RCCL. One process owns one visible GPU. They preallocate buffers,
perform actual warmups, validate every result and retain every formal sample.
The measured boundary is maximum participant host-visible completion after
device synchronization; CPU control barriers are outside the timed interval.
It is neither isolated GPU kernel time nor proof of vLLM transport accuracy.
Raw per-rank times, loaded RCCL hashes, device UUIDs, visibility and affinity
are retained. Training fits are frozen before independent worker processes
collect validation samples. Fixture profiles require explicit opt-in.

In the analytical backend the profile replaces local TP AllReduce and logits
AllGather estimates for the exact stage device group. In native PP it uses the
existing observed/configured hidden and residual tensor descriptors, charging
each directed P2P and each required receiver AllGather. PP use requires
`pipeline_transport="vllm_native"`. It does not change the zero-cost meaning of
explicitly disabled `pipeline_p2p`.

Whole-stage profiles already contain local TP collectives. Selecting a
placement communication profile alongside them therefore adds only the
separate native PP boundary; it does not charge TP twice. Existing stage
identity, exact-only native PP lookup and independent-repeat validation remain
unchanged.

This model does not simulate shared-fabric contention, communication/compute
overlap, host scheduler jitter, or infer hardware acceptance from successful
collection. End-to-end accuracy must be evaluated separately using the actual
serving layout, software and workload domain. Extending the accepted TP degree
does not establish accuracy for arbitrary eight-card deployments.
