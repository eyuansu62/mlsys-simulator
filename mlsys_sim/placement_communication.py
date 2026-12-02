"""Opt-in measured communication by ordered physical placement and byte count.

Standalone host-completion measurements are not kernel timing or a proof of
vLLM transport accuracy. PP reuses the existing explicit tensor boundary;
whole-stage profiles already include local TP collectives and are not altered.
"""
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from .schema import SimulationError


def _fail(message, code="INVALID_COMMUNICATION_PROFILE"):
    raise SimulationError(code, message)


def _positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


class PlacementCommunicationModel:
    def __init__(self, experiment):
        self.exp = experiment
        path = Path(experiment.calibration.placement_communication_profile_path)
        if path.stat().st_size > 16 * 1024 * 1024:
            _fail("Placement profile exceeds 16 MiB")
        raw = path.read_bytes()
        try:
            profile = json.loads(raw)
        except (ValueError, UnicodeError) as exc:
            raise SimulationError("INVALID_COMMUNICATION_PROFILE", "Invalid communication JSON") from exc
        if not isinstance(profile, dict):
            _fail("Communication profile must be an object")
        if (type(profile.get("schema_version")) is not int or profile["schema_version"] != 1
                or profile.get("kind") != "placement_communication_profile"
                or profile.get("model") != "piecewise_linear_bytes_no_extrapolation"
                or profile.get("timing_boundary") != "maximum_rank_synchronized_host_completion"
                or profile.get("activation_dtype") != experiment.strategy.model.activation_dtype):
            _fail("Communication schema, byte convention or dtype differs")
        if profile.get("source") not in ("measured", "test_fixture"):
            _fail("Communication source must be explicit")
        if profile["source"] == "test_fixture" and not experiment.calibration.allow_test_fixture:
            _fail("Fixture communication requires explicit opt-in", "TEST_FIXTURE_NOT_ALLOWED")
        runtime = profile.get("runtime", {})
        if not isinstance(runtime, dict):
            _fail("Communication runtime must be an object")
        for field in ("driver_version", "rocm_version", "rccl_version"):
            if runtime.get(field) != getattr(experiment.calibration, field):
                _fail("Communication Runtime differs: " + field, "CALIBRATION_MISMATCH")
        devices = profile.get("devices", [])
        if not isinstance(devices, list) or any(not isinstance(d, dict) for d in devices):
            _fail("Communication devices must be objects")
        if any(not isinstance(d.get("id"), str) or not d["id"] for d in devices):
            _fail("Communication devices require nonempty string IDs")
        by_id = {d["id"]: d for d in devices}
        if len(by_id) != len(devices):
            _fail("Duplicate communication device IDs")
        for device in experiment.infra.devices:
            actual = by_id.get(device.id, {})
            if actual.get("name") != device.name or actual.get("memory_bytes") != device.memory_bytes:
                _fail("Communication physical device binding differs", "CALIBRATION_MISMATCH")
        self.groups: dict[tuple[str, ...], dict[str, list[dict[str, Any]]]] = {}
        groups = profile.get("groups", [])
        if not isinstance(groups, list) or any(not isinstance(g, dict) for g in groups):
            _fail("Communication groups must be objects")
        for group in groups:
            ids = group.get("devices", [])
            if (not isinstance(ids, list) or any(not isinstance(i, str) for i in ids)
                    or len(ids) < 2 or len(set(ids)) != len(ids)
                    or any(i not in by_id for i in ids) or tuple(ids) in self.groups):
                _fail("Invalid or duplicate ordered communication placement")
            operations = group.get("operations", {})
            if not isinstance(operations, dict) or not operations or set(operations) - {"p2p", "allreduce", "allgather"}:
                _fail("Unknown or empty communication operations")
            for operation, knots in operations.items():
                if operation == "p2p" and len(ids) != 2:
                    _fail("P2P requires a directed pair")
                if not isinstance(knots, list) or len(knots) < 2:
                    _fail("Each operation requires at least two measured knots")
                previous = 0
                for knot in knots:
                    if not isinstance(knot, dict):
                        _fail("Communication knots must be objects")
                    size = knot.get("message_bytes")
                    if (type(size) is not int or size <= previous or not _positive(knot.get("mean_ms"))
                            or type(knot.get("n")) is not int or knot["n"] < 5):
                        _fail("Knots require increasing bytes, positive service and at least five observations")
                    previous = size
            self.groups[tuple(ids)] = operations
        if not self.groups:
            _fail("No communication placements")
        self.source = "measured_placement_communication" if profile["source"] == "measured" else "test_fixture_placement_communication"
        self.provenance = dict(profile_sha256=hashlib.sha256(raw).hexdigest(),
            source=profile["source"], runtime=deepcopy(runtime), timing_boundary=profile["timing_boundary"],
            model=profile["model"], training=deepcopy(profile.get("training", [])),
            limitation="Standalone synchronized host service; no overlap, contention or vLLM accuracy guarantee")

    def for_devices(self, operation, message_bytes, device_ids):
        if not _positive(message_bytes):
            _fail("Message bytes must be positive")
        operations = self.groups.get(tuple(device_ids), {})
        if operation not in operations:
            _fail("Missing exact ordered placement/operation", "OUT_OF_COMMUNICATION_CALIBRATION_DOMAIN")
        knots = operations[operation]
        for knot in knots:
            if knot["message_bytes"] == message_bytes:
                return dict(duration_ms=knot["mean_ms"], source=self.source, interpolated=False)
        for left, right in zip(knots, knots[1:]):
            if left["message_bytes"] < message_bytes < right["message_bytes"]:
                if right["message_bytes"] / left["message_bytes"] > 4:
                    _fail("Sparse communication knot interval", "OUT_OF_COMMUNICATION_CALIBRATION_DOMAIN")
                fraction = (message_bytes-left["message_bytes"])/(right["message_bytes"]-left["message_bytes"])
                return dict(duration_ms=left["mean_ms"]*(1-fraction)+right["mean_ms"]*fraction,
                            source=self.source, interpolated=True)
        _fail("Communication byte extrapolation is disabled", "OUT_OF_COMMUNICATION_CALIBRATION_DOMAIN")

    def estimate(self, operation, message_bytes, stage_index, *, tp_rank=None):
        tp = self.exp.strategy.tensor_parallel_size
        if not 1 <= stage_index < self.exp.strategy.pipeline_parallel_size:
            _fail("PP receiving stage is outside layout")
        devices = self.exp.infra.devices
        if operation == "p2p":
            if type(tp_rank) is not int or not 0 <= tp_rank < tp:
                _fail("P2P requires a valid TP rank")
            ids = [devices[(stage_index-1)*tp+tp_rank].id, devices[stage_index*tp+tp_rank].id]
        elif operation == "allgather" and tp_rank is None:
            ids = [d.id for d in devices[stage_index*tp:(stage_index+1)*tp]]
        else:
            _fail("Unsupported PP primitive")
        return self.for_devices(operation, message_bytes, ids)
