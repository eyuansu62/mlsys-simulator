"""Versioned, explicit identities for the Agent service's supported domain.

This catalog copies already-shipped course geometry and nominal hardware
declarations, plus the measured Ryzen AI MAX+ 395 edge device added in
catalog v2. It neither discovers physical devices nor invents aliases from a
parameter count. Changing a declaration or support policy requires a new
catalog version.
"""

from dataclasses import asdict

from .qwen3 import model_from_qwen3_config
from .schema import DeviceSpec, ModelSpec, SimulationError


# Published catalog versions in order. v2 is a strict superset of v1: it adds
# the measured ryzen-ai-max-395 edge device and changes nothing about v1
# semantics, so v1 requests (including frozen protocol evidence) keep
# resolving identically. A request's catalog_version selects the device
# domain of that version; it is a lineage declaration, not a negotiation.
_CATALOG_VERSIONS = (
    ("mlsys-agent-catalog-v1", 1),
    ("mlsys-agent-catalog-v2", 2),
)
CATALOG_VERSION = "mlsys-agent-catalog-v2"
MODEL_REVISION = "course-7df2dae493eb-geometry"
MAX_CONTEXT_TOKENS = 40960
MAX_REPLICAS_PER_DEPLOYMENT = 16
_COURSE_COMMIT = "7df2dae493eb30c0f7e845b6d587b905288c0d7a"
_MODEL_SOURCE = ("https://github.com/amdjiahangpan/hello-mlsys/blob/"
                 + _COURSE_COMMIT + "/docs/part0-intro/chapter0/index.md")
_HARDWARE_SOURCE = ("https://github.com/amdjiahangpan/hello-mlsys/blob/"
                    + _COURSE_COMMIT + "/docs/part1-modeling/chapter1/index.md")
_RYZEN395_PHASE0_SOURCE = "docs/ryzen-ai-max-395-20261202/phase0/README.md"
_GEOMETRIES = (
    ("qwen3-0.6b", "Qwen3-0.6B", 28, 1024, 3072, 16, 8),
    ("qwen3-1.7b", "Qwen3-1.7B", 28, 2048, 6144, 16, 8),
    ("qwen3-4b", "Qwen3-4B", 36, 2560, 9728, 32, 8),
)

# (hardware_id, display name, memory_bytes, compute_tflops, memory_bandwidth_gbps,
#  evidence, source, introduced_version). Order is part of the published
# catalog: rx9070xt stays hardware[0] for v1 compatibility, and measured
# devices carry their measurement provenance instead of a nominal
# declaration. The device domain of version N is _HARDWARE[:N].
# The Ryzen AI MAX+ 395 rates are the 2026-12-02 phase-0 microbenchmarks on
# a 20-CU gfx1151 unit: 117.19 GiB iGPU-visible GTT over 128 GiB unified
# LPDDR5X, 210 GB/s device-to-device copy, 24 TFLOPS sustained FP16.
# Explicitly an open-ended homogeneous tuple: a bare literal would let mypy
# infer a fixed 2-tuple, making the _HARDWARE[:n] version-domain slice
# (tuple[T, ...]) an incompatible reassignment in resolve_agent_device.
_HARDWARE: tuple[tuple[str, str, int, float, float, str, dict[str, str], int], ...] = (
    ("rx9070xt", "RX9070XT · course nominal", 16 * 1024**3, 195.0, 640.0,
     "course_nominal",
     {"kind": "course_nominal", "reference": _HARDWARE_SOURCE,
      "capacity_declaration": "Existing single-GPU Web preset: 16 GiB"},
     1),
    ("ryzen-ai-max-395", "Ryzen AI MAX+ 395 (gfx1151, 20 CU, unified LPDDR5X)",
     125829120000, 24.0, 210.0,
     "measured_phase0_20261202",
     {"kind": "phase0_microbenchmark", "reference": _RYZEN395_PHASE0_SOURCE,
      "capacity_declaration": "amdgpu GTT 120000 MiB (117.19 GiB) visible to the iGPU"},
     2),
)


def validate_agent_catalog_version(version: str) -> None:
    """Accept a published catalog version rather than a negotiation label.

    Every published version remains valid: superseded versions keep their
    original device domain instead of silently changing meaning.
    """
    if not isinstance(version, str) or version not in {name for name, _ in _CATALOG_VERSIONS}:
        raise SimulationError("CATALOG_VERSION_MISMATCH",
                              f"catalog_version must be one of {[name for name, _ in _CATALOG_VERSIONS]}")


def _model(model_id: str) -> ModelSpec:
    declaration = next((row for row in _GEOMETRIES if row[0] == model_id), None)
    if not isinstance(model_id, str) or declaration is None:
        raise SimulationError("UNKNOWN_MODEL_ID", "deployments[].model must name a published catalog model")
    _, name, layers, hidden, intermediate, heads, kv_heads = declaration
    config = {
        "architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3",
        "num_hidden_layers": layers, "hidden_size": hidden, "intermediate_size": intermediate,
        "num_attention_heads": heads, "num_key_value_heads": kv_heads, "head_dim": 128,
        "vocab_size": 151936, "tie_word_embeddings": True, "torch_dtype": "bfloat16",
        "hidden_act": "silu", "attention_bias": False, "attention_dropout": 0.0,
        "use_cache": True, "use_sliding_window": False, "sliding_window": None,
        "rms_norm_eps": 1e-6, "rope_theta": 1000000,
        "max_position_embeddings": MAX_CONTEXT_TOKENS, "rope_scaling": None,
    }
    return model_from_qwen3_config(config, name=name, revision=MODEL_REVISION)


def resolve_agent_model(model_id: str, weight_precision: str, kv_precision: str,
                        context_tokens: int) -> ModelSpec:
    """Resolve exact BF16 geometry; unknown precision/context never falls back."""
    model = _model(model_id)
    if weight_precision != "BF16" or kv_precision != "BF16":
        raise SimulationError("UNSUPPORTED_PRECISION",
                              "deployments[] requires weight_precision=BF16 and kv_precision=BF16 "
                              "in this catalog")
    if type(context_tokens) is not int or not 1 <= context_tokens <= MAX_CONTEXT_TOKENS:
        raise SimulationError("UNSUPPORTED_CONTEXT_LENGTH",
                              f"deployments[].context_tokens must be an integer in [1, {MAX_CONTEXT_TOKENS}]")
    return model


def resolve_agent_device(hardware_id: str, device_id: str,
                         catalog_version: str | None = None) -> DeviceSpec:
    """Resolve a declared device without changing its true catalog capacity.

    ``catalog_version`` selects the device domain of that published version;
    a device introduced later than the declared version is unknown to it.
    Without a version, the current catalog applies.
    """
    if catalog_version is None:
        domain = _HARDWARE
    else:
        try:
            version_index = next(index for name, index in _CATALOG_VERSIONS if name == catalog_version)
        except StopIteration:
            raise SimulationError("CATALOG_VERSION_MISMATCH",
                                  f"catalog_version must be one of {[name for name, _ in _CATALOG_VERSIONS]}")
        domain = _HARDWARE[:version_index]
    declaration = next((row for row in domain if row[0] == hardware_id), None)
    if declaration is None:
        raise SimulationError("UNKNOWN_HARDWARE_ID", "infra device hardware must name a published catalog device")
    if (not isinstance(device_id, str) or not device_id.strip() or device_id != device_id.strip()
            or len(device_id) > 256 or any(ord(char) < 32 for char in device_id)):
        raise SimulationError("INVALID_DEVICE_ID", "infra device ID must be bounded nonempty text")
    _, name, memory_bytes, compute_tflops, memory_bandwidth_gbps, *_ = declaration
    return DeviceSpec(id=device_id, name=name, memory_bytes=memory_bytes,
                      compute_tflops=compute_tflops, memory_bandwidth_gbps=memory_bandwidth_gbps)


def get_agent_catalog() -> dict:
    """Return fresh JSON data; nominal declarations are not measured profiles."""
    models = []
    for model_id, name, *_ in _GEOMETRIES:
        model = _model(model_id)
        models.append({
            "id": model_id, "name": name, "revision": MODEL_REVISION,
            "identity_scope": "course-declared geometry, not a downloaded checkpoint revision",
            "geometry": asdict(model), "max_context_tokens": MAX_CONTEXT_TOKENS,
            "supported_weight_precisions": ["BF16"], "supported_kv_precisions": ["BF16"],
            "tp_degrees": [1],
            "source": {"kind": "course_geometry", "reference": _MODEL_SOURCE,
                       "shipped_declaration": "examples/course/chapter1.plan.json"},
        })
    return {
        "schema": "mlsys.agent.catalog.v2", "catalog_version": CATALOG_VERSION,
        "evidence_level": "simulated", "hardware_validated": False,
        "calibration": {"kind": "uncalibrated", "version": "agent-analytical-v1", "in_domain": None,
                        "assumptions": ["Model geometry and device rates are declared inputs, not GPU measurements.",
                                        "No measured Profile or inter-device communication topology is selected."]},
        "models": models,
        "hardware": [{"id": hardware_id, "name": name, "capacity_bytes": memory_bytes,
                      "compute_tflops": compute_tflops, "memory_bandwidth_gbps": bandwidth,
                      "evidence": evidence, "source": source, "catalog_version": f"mlsys-agent-catalog-v{introduced}"}
                     for hardware_id, name, memory_bytes, compute_tflops, bandwidth, evidence, source, introduced
                     in _HARDWARE],
        "communication": None,
        "unsupported_fields": {
            "communication": "No confirmed link topology or communication Profile is supplied; TP degree >1 "
                             "and PP are not exposed by this catalog.",
        },
        "support": {"tp_degrees": [1], "pp_degrees": [1],
                    "max_replicas_per_deployment": MAX_REPLICAS_PER_DEPLOYMENT,
                    "replica_semantics": "Independent single-GPU replicas on explicitly declared devices",
                    "workload_modes": ["open_loop", "sequential", "dag"]},
    }
