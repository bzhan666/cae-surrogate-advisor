"""Array-only interchange contract for portable surrogate fit results.

External Route B/C/D/E training programs can write this contract without
importing EZyRB, PyDMD, SMT or PhysicsNeMo.  The portable NPZ is the numeric
source of truth; JSON carries names, schemas and domain metadata.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


class FitResultError(ValueError):
    """Raised when a fit-result contract is incomplete or inconsistent."""


_REQUIRED = {
    "affine_field_basis": ("B", "mu_mean", "mu_std"),
    "polynomial_narx": ("mean", "scale", "coefficients", "intercept"),
    "continuous_lti_state_space": ("A", "B", "C", "D"),
    "causal_lpv_convolution": (
        "time", "schedule_time", "schedule_value", "parameters",
    ),
}


def _validated_array(name: str, value: Any) -> np.ndarray:
    array = np.asarray(value)
    if array.dtype.kind not in "biuf":
        raise FitResultError(f"fit-result array {name!r} must be numeric")
    if array.dtype.kind == "f" and not np.isfinite(array).all():
        raise FitResultError(f"fit-result array {name!r} contains non-finite values")
    return array


def _finite_array(npz: np.lib.npyio.NpzFile, name: str) -> np.ndarray:
    if name not in npz.files:
        raise FitResultError(f"fit-result NPZ is missing array {name!r}")
    return _validated_array(name, npz[name])


def load_fit_result(model_json: str | Path, npz_path: str | Path) -> tuple[dict, np.lib.npyio.NpzFile]:
    """Load and validate the portable selected-model contract."""
    model_path = Path(model_json)
    try:
        model: dict[str, Any] = json.loads(model_path.read_text(encoding="utf-8-sig"))
    except Exception as exc:
        raise FitResultError(f"cannot read model JSON: {model_path}") from exc
    if not isinstance(model, dict):
        raise FitResultError("model JSON root must be an object")
    model_type = str(model.get("model_type", ""))
    required_arrays = _REQUIRED.get(model_type)
    if required_arrays is None:
        raise FitResultError(
            f"unsupported fit-result model_type: {model_type!r}; "
            f"expected {sorted(_REQUIRED)}"
        )
    try:
        npz = np.load(Path(npz_path), allow_pickle=False)
    except Exception as exc:
        raise FitResultError(f"cannot read fit-result NPZ: {npz_path}") from exc
    for name in required_arrays:
        _finite_array(npz, name)
    if model_type == "causal_lpv_convolution" and not model.get("kernel_keys"):
        raise FitResultError("LPV fit results must include reusable kernel_keys")
    return model, npz


def write_fit_result(
    model: dict, arrays: dict[str, np.ndarray], model_json: str | Path,
    npz_path: str | Path,
) -> None:
    """Write a deterministic fit-result pair accepted by all exporters."""
    model_type = str(model.get("model_type", ""))
    if model_type not in _REQUIRED:
        raise FitResultError(f"unsupported model_type: {model_type!r}")
    missing = [name for name in _REQUIRED[model_type] if name not in arrays]
    if missing:
        raise FitResultError(
            f"fit-result arrays missing for {model_type}: {missing}"
        )
    for name in _REQUIRED[model_type]:
        _validated_array(name, arrays[name])
    json_path, array_path = Path(model_json), Path(npz_path)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    array_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(model, indent=2, allow_nan=False), encoding="utf8")
    np.savez_compressed(array_path, **arrays)
