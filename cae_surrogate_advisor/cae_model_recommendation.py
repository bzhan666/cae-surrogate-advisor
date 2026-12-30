"""Route D data-shape hints for PhysicsNeMo model selection.

The model zoo belongs to PhysicsNeMo and changes between releases.  This
module does not ship or copy trainers: it turns a detected dataset shape into
a short list of candidate families and official example locations, and marks
the result as a hint.  The live-grounded choice comes from the
``physicsnemo-discover`` skill (fallback ``references/PHYSICSNEMO_EXAMPLES.md``
marked unverified) and is confirmed by the user before a training entrypoint
is adapted and scaffolded.
"""
from __future__ import annotations

from typing import Any

# Candidate families.  ``physicsnemo_examples`` are repository-relative hints;
# the discovery skill verifies the paths against the installed PhysicsNeMo
# version.  Keep this list short: it is a starting menu, not a taxonomy.
_CANDIDATES: dict[str, dict[str, Any]] = {
    "domino": {
        "family": "DoMINO",
        "fit": "geometry-varying surface fields from point clouds",
        "why": (
            "official geometry-varying surface-field pairing; handles a "
            "different mesh per sample without forcing a shared point order"
        ),
        "physicsnemo_examples": [
            "examples/cfd/external_aerodynamics/domino",
            "examples/cfd/external_aerodynamics/domino_nim_finetuning",
        ],
    },
    "transolver": {
        "family": "Transolver",
        "fit": (
            "irregular meshes / point clouds; global attention for long-range "
            "coupling"
        ),
        "why": (
            "attention over mesh points carries integrated loads across the "
            "domain; works on per-sample point clouds without a shared graph"
        ),
        "physicsnemo_examples": [
            "examples/cfd/external_aerodynamics/transformer_models",
            "examples/cfd/darcy_transolver",
        ],
    },
    "figconvnet": {
        "family": "FIGConvNet",
        "fit": "geometry-varying external aero fields (volume + surface)",
        "why": "factorized implicit global convolution for geometry-varying fields",
        "physicsnemo_examples": [
            "examples/cfd/external_aerodynamics/figconvnet",
        ],
    },
    "mgn": {
        "family": "MeshGraphNet (MGN)",
        "fit": "unstructured mesh / k-NN point graph; local message passing",
        "why": (
            "local message passing for near-field stress and wall quantities; "
            "with geometry-varying samples the k-NN graph must be rebuilt per "
            "sample, which is an entrypoint concern"
        ),
        "physicsnemo_examples": [
            "examples/cfd/vortex_shedding_mgn",
            "examples/cfd/external_aerodynamics/aero_graph_net",
            "examples/structural_mechanics/deforming_plate",
        ],
    },
    "bsms_mgn": {
        "family": "BSMS-MGN",
        "fit": "multiscale mesh / point-graph message passing",
        "why": "multiscale U-Net over MGN when local and global features both matter",
        "physicsnemo_examples": [
            "examples/cfd/external_aerodynamics/aero_graph_net",
        ],
    },
    "geotransolver": {
        "family": "GeoTransolver",
        "fit": "rotor / compressor blade fields (geometry-aware attention)",
        "why": (
            "official Rotor37 recipe; experimental upstream API - flag the "
            "training risk"
        ),
        "physicsnemo_examples": [
            "examples/cfd/rotor37_geotransolver",
        ],
    },
    "fno": {
        "family": "Fourier Neural Operator (FNO)",
        "fit": "regular Cartesian grids",
        "why": "spectral operator for structured grids; not for unstructured meshes",
        "physicsnemo_examples": [
            "examples/cfd/darcy_fno",
            "examples/cfd/darcy_nested_fnos",
        ],
    },
}

_ORDER_BY_GEOMETRY = {
    "varying": ("domino", "transolver", "figconvnet", "mgn"),
    "fixed": ("mgn", "bsms_mgn", "transolver", "domino"),
    "unknown": ("mgn", "transolver", "domino", "fno"),
}


def geometry_from_detection(
    dataset_kind: str, evidence: dict[str, Any] | None = None
) -> str:
    """Infer fixed vs varying geometry from the detected dataset kind."""
    evidence = evidence or {}
    kind = str(dataset_kind or "")
    if kind in ("parametric_mesh_series", "mesh_dataset_split_dirs"):
        return "varying"
    if kind in ("mesh_dataset_manifest", "mesh_files_dir"):
        return "fixed"
    if kind == "parametric_vtk_series":
        varying = evidence.get("geometry_varying")
        if varying is True:
            return "varying"
        if varying is False:
            return "fixed"
        return "unknown"
    if kind == "tfrecord_mgn_dataset":
        return "fixed"
    return "unknown"


def recommend_route_d_models(
    dataset_kind: str,
    task_intent: str,
    goal: str,
    n_train: Any,
    n_params: Any,
    evidence: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return static, data-shape-based hints for Route D model selection."""
    geometry = geometry_from_detection(dataset_kind, evidence)
    keys = list(_ORDER_BY_GEOMETRY.get(geometry, _ORDER_BY_GEOMETRY["unknown"]))
    if dataset_kind == "tfrecord_mgn_dataset":
        keys = ["mgn", "bsms_mgn", "transolver"]
    candidates: list[dict[str, Any]] = []
    for key in keys:
        item = _CANDIDATES[key]
        candidates.append({
            "family": item["family"],
            "fit": item["fit"],
            "why": item["why"],
            "physicsnemo_examples": list(item["physicsnemo_examples"]),
            "execution": "custom_entrypoint",
            "builtin": False,
            "verified": False,
        })
    return {
        "source": "data_profile+static_hints",
        "authoritative": False,
        "requires_discovery_skill": True,
        "discovery_skill": "physicsnemo-discover",
        "fallback_reference": "references/PHYSICSNEMO_EXAMPLES.md",
        "next_step": (
            "Run physicsnemo-discover against the installed PhysicsNeMo "
            "version (fallback: references/PHYSICSNEMO_EXAMPLES.md, marked "
            "unverified), present at most four candidates to the user, "
            "confirm one model family, then adapt the official example into "
            "training_entrypoint and call scaffold_training."
        ),
        "data_shape": {
            "dataset_kind": str(dataset_kind or ""),
            "geometry": geometry,
            "samples": n_train,
            "n_inputs": n_params,
            "task_intent": task_intent,
            "goal": goal,
        },
        "candidates": candidates,
        "builtin_templates": [],
        "requires_user_confirmation": True,
        "execution": "custom_entrypoint",
    }
