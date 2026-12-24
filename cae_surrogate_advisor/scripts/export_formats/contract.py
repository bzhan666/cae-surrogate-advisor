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

try:
    from ..result_contract import finite_numbers
except ImportError:  # script mode: scripts/ is on sys.path
    from result_contract import finite_numbers  # type: ignore[no-redef]


class FitResultError(ValueError):
    """Raised when a fit-result contract is incomplete or inconsistent."""


_REQUIRED = {
    "affine_field_basis": ("B", "mu_mean", "mu_std"),
    "pod_rbf": (
        "basis", "pod_mean", "centers", "weights", "mu_mean", "mu_std",
    ),
    "polynomial_narx": ("mean", "scale", "coefficients", "intercept"),
    "continuous_lti_state_space": ("A", "B", "C", "D"),
    "causal_lpv_convolution": (
        "time", "schedule_time", "schedule_value", "parameters",
    ),
    "dmd_operator": ("A_tilde", "modes", "eigvals"),
    "scalar_response_surface": (
        "coefficients", "exponents", "mu_mean", "mu_std",
    ),
}

_OPTIONAL = {
    "dmd_operator": ("B",),
    "pod_rbf": ("poly_coefficients",),
}

_SHAPE_RULES = {
    "pod_rbf": {
        "basis": 2, "pod_mean": 1, "centers": 2, "weights": 2,
        "mu_mean": 1, "mu_std": 1, "poly_coefficients": 2,
    },
    "dmd_operator": {
        "A_tilde": 2, "modes": 2, "eigvals": 1, "B": 2,
    },
    "scalar_response_surface": {
        "coefficients": 1, "exponents": 2, "mu_mean": 1, "mu_std": 1,
    },
}


def _validated_array(name: str, value: Any) -> np.ndarray:
    array = np.asarray(value)
    if array.dtype.kind not in "biufc":
        raise FitResultError(f"fit-result array {name!r} must be numeric")
    if array.dtype.kind in "fc" and not (
        np.isfinite(array.real).all() and np.isfinite(array.imag).all()
    ):
        raise FitResultError(f"fit-result array {name!r} contains non-finite values")
    return array


def _validate_shapes(model_type: str, arrays: dict[str, np.ndarray]) -> None:
    rules = _SHAPE_RULES.get(model_type)
    if not rules:
        return
    for name, ndim in rules.items():
        if name not in arrays:
            continue
        if arrays[name].ndim != ndim:
            raise FitResultError(
                f"fit-result array {name!r} must be {ndim}D, "
                f"got shape {arrays[name].shape}"
            )
    if model_type == "pod_rbf":
        basis, centers = arrays["basis"], arrays["centers"]
        if arrays["pod_mean"].shape != (basis.shape[0],):
            raise FitResultError("pod_mean length must match basis rows")
        if arrays["weights"].shape != (centers.shape[0], basis.shape[1]):
            raise FitResultError("weights must have shape [centers, basis_cols]")
        if arrays["mu_mean"].shape != (centers.shape[1],):
            raise FitResultError("mu_mean length must match centers columns")
        if arrays["mu_std"].shape != arrays["mu_mean"].shape:
            raise FitResultError("mu_std must match mu_mean")
        if not np.all(arrays["mu_std"] > 0.0):
            raise FitResultError("mu_std must be strictly positive")
        poly = arrays.get("poly_coefficients")
        if poly is not None:
            if poly.shape[1] != basis.shape[1]:
                raise FitResultError(
                    "poly_coefficients columns must match basis columns"
                )
            if poly.shape[0] not in (1, 1 + centers.shape[1]):
                raise FitResultError(
                    "poly_coefficients rows must be 1 (constant tail) or "
                    "1 + input count (linear tail)"
                )
    elif model_type == "dmd_operator":
        a_tilde, modes, eigvals = (
            arrays["A_tilde"], arrays["modes"], arrays["eigvals"]
        )
        if a_tilde.shape[0] != a_tilde.shape[1]:
            raise FitResultError("A_tilde must be square")
        if modes.shape[1] != a_tilde.shape[0]:
            raise FitResultError("modes columns must match A_tilde order")
        if eigvals.shape != (a_tilde.shape[0],):
            raise FitResultError("eigvals length must match A_tilde order")
        if "B" in arrays and arrays["B"].shape[0] != a_tilde.shape[0]:
            raise FitResultError("B rows must match A_tilde order")
    elif model_type == "scalar_response_surface":
        coefficients, exponents = arrays["coefficients"], arrays["exponents"]
        if coefficients.ndim != 1:
            raise FitResultError("coefficients must be 1D")
        if exponents.shape[0] != coefficients.shape[0]:
            raise FitResultError("exponents rows must match coefficients")
        if arrays["mu_mean"].shape != (exponents.shape[1],):
            raise FitResultError("mu_mean length must match exponents columns")
        if arrays["mu_std"].shape != arrays["mu_mean"].shape:
            raise FitResultError("mu_std must match mu_mean")
        if not np.all(arrays["mu_std"] > 0.0):
            raise FitResultError("mu_std must be strictly positive")
        if not np.all(exponents >= 0.0) or not np.all(
            np.isclose(exponents, np.round(exponents))
        ):
            raise FitResultError("exponents must be non-negative integers")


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
    optional_arrays = {
        name: _validated_array(name, npz[name])
        for name in _OPTIONAL.get(model_type, ()) if name in npz.files
    }
    shape_arrays = {name: np.asarray(npz[name]) for name in required_arrays}
    shape_arrays.update(optional_arrays)
    _validate_shapes(model_type, shape_arrays)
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
    optional = {
        name: arrays[name]
        for name in _OPTIONAL.get(model_type, ()) if name in arrays
    }
    for name, value in optional.items():
        _validated_array(name, value)
    _validate_shapes(model_type, {**arrays, **optional})
    json_path, array_path = Path(model_json), Path(npz_path)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    array_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(finite_numbers(model), indent=2, allow_nan=False), encoding="utf8")
    payload: dict[str, Any] = dict(arrays)
    np.savez_compressed(array_path, **payload)
