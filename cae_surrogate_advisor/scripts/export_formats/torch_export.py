"""Deterministic PyTorch checkpoints for portable NumPy surrogate contracts."""
from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from pathlib import Path
from types import ModuleType

import numpy as np

try:
    import torch
except ImportError as exc:  # pragma: no cover - reported by the exporter
    torch = None  # type: ignore[assignment]
    _TORCH_ERROR = exc

try:
    from ..surrogate_inference import discretize_zoh
    from ..surrogate_inference import predict_unguarded as reference_unguarded
except ImportError:
    from surrogate_inference import discretize_zoh  # type: ignore[no-redef]
    from surrogate_inference import predict_unguarded as reference_unguarded  # type: ignore[no-redef]

try:
    from .common import (
        interpolation_gate,
        metrics,
        output_names,
        probe_requests,
        reference_array,
        sha256,
    )
    from .contract import load_fit_result
except ImportError:
    from common import (  # type: ignore[no-redef]
        interpolation_gate,
        metrics,
        output_names,
        probe_requests,
        reference_array,
        sha256,
    )
    from contract import load_fit_result  # type: ignore[no-redef]


_MODULE_PATH = Path(__file__).with_name("torch_model.py")
_THRESHOLD = 1.0e-8


def _static_arrays(model: dict, npz: np.lib.npyio.NpzFile) -> dict[str, np.ndarray]:
    return {
        "B": np.asarray(npz["B"], dtype=float),
        "mu_mean": np.asarray(npz["mu_mean"], dtype=float).reshape(-1),
        "mu_std": np.asarray(npz["mu_std"], dtype=float).reshape(-1),
    }


def _dynamic_arrays(model: dict, npz: np.lib.npyio.NpzFile) -> dict[str, np.ndarray]:
    coefficients = np.asarray(npz["coefficients"], dtype=float)
    if coefficients.ndim == 1:
        coefficients = coefficients.reshape(1, -1)
    return {
        "mean": np.asarray(npz["mean"], dtype=float).reshape(-1),
        "scale": np.asarray(npz["scale"], dtype=float).reshape(-1),
        "coefficients": coefficients,
        "intercept": np.asarray(npz["intercept"], dtype=float).reshape(-1),
    }


def _lti_arrays(model: dict, npz: np.lib.npyio.NpzFile) -> dict[str, np.ndarray]:
    a = np.asarray(npz["A"], dtype=float)
    b = np.asarray(npz["B"], dtype=float)
    dt = float(model.get("sample_period") or 1.0)
    ad, bd = discretize_zoh(a, b, dt)
    return {
        "A": a, "B": b,
        "C": np.asarray(npz["C"], dtype=float),
        "D": np.asarray(npz["D"], dtype=float),
        "Ad": ad, "Bd": bd,
    }


def _lpv_arrays(model: dict, npz: np.lib.npyio.NpzFile) -> dict[str, np.ndarray]:
    arrays: dict[str, np.ndarray] = {
        "time": np.asarray(npz["time"], dtype=float).reshape(-1),
        "schedule_time": np.asarray(npz["schedule_time"], dtype=float).reshape(-1),
        "schedule_value": np.asarray(npz["schedule_value"], dtype=float).reshape(-1),
        "parameters": np.asarray(npz["parameters"], dtype=float).reshape(-1),
    }
    for key in model["kernel_keys"]:
        arrays[key] = np.asarray(npz[key], dtype=float)
    return arrays


_ARRAYS = {
    "affine_field_basis": _static_arrays,
    "polynomial_narx": _dynamic_arrays,
    "continuous_lti_state_space": _lti_arrays,
    "causal_lpv_convolution": _lpv_arrays,
}


def _load_predict_module(package_dir: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "cae_torch_predict", package_dir / "predict.py"
    )
    if spec is None or spec.loader is None:
        raise ValueError("cannot load the exported torch predictor")
    module = importlib.util.module_from_spec(spec)
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous
    return module


def _validate_torch(package_dir: Path, model: dict, npz: np.lib.npyio.NpzFile) -> dict:
    module = _load_predict_module(package_dir)
    names = output_names(model)
    interpolation = (
        "linear" if model["model_type"] == "causal_lpv_convolution" else "pchip"
    )
    rows = []
    for request in probe_requests(model, npz):
        reference = reference_unguarded(model, npz, request, interpolation)
        expected = reference_array(reference, names)
        candidate = reference_array(module.predict(package_dir, request), names)
        row = {"request_kind": request["request_kind"], **metrics(expected, candidate)}
        if interpolation == "linear":
            pchip = reference_unguarded(model, npz, request, "pchip")
            row["pchip_divergence"] = metrics(reference_array(pchip, names), expected)
        rows.append(row)
    worst_rel = max((item["rel_L2"] for item in rows), default=1.0)
    parameters = (
        np.asarray(npz["parameters"], dtype=float)
        if "parameters" in npz.files else None
    )
    reason, warning = interpolation_gate(parameters, rows)
    return {
        "status": "unverified" if reason else "ok",
        "requests": len(rows),
        "request_kinds": [row["request_kind"] for row in rows],
        "rows": rows,
        "max_rel_L2": worst_rel,
        "threshold": _THRESHOLD,
        "threshold_pass": bool(worst_rel <= _THRESHOLD and not reason),
        "interpolation": interpolation,
        "reference_interpolation": "pchip",
        **({"reason": reason} if reason else {}),
        **({"warning": warning} if warning else {}),
    }


def export(
    model_json: str | Path,
    npz_path: str | Path,
    out_dir: str | Path,
    *,
    validate: bool = True,
) -> dict:
    """Export a portable fit contract as a self-contained torch checkpoint."""
    if torch is None:
        return {
            "status": "skipped",
            "reason": f"torch unavailable: {_TORCH_ERROR}",
            "applicability_guard": "not_embedded",
        }
    model, npz = load_fit_result(model_json, npz_path)
    model_type = model["model_type"]
    builder = _ARRAYS.get(model_type)
    if builder is None:
        return {
            "status": "unsupported",
            "reason": f"torch export does not yet support {model_type}",
            "applicability_guard": "not_embedded",
        }
    arrays = builder(model, npz)
    output_dir = Path(out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "model.pt"
    torch.save(
        {
            name: torch.as_tensor(np.asarray(value), dtype=torch.float64)
            for name, value in arrays.items()
        },
        model_path,
    )
    config = dict(model)
    config["torch_export"] = {
        "dtype": "float64",
        "interpolation": "linear",
        "state": "zero_initial_state",
        "applicability_guard": "not_embedded",
    }
    (output_dir / "config.json").write_text(
        json.dumps(config, indent=2, allow_nan=False), encoding="utf8"
    )
    shutil.copyfile(_MODULE_PATH, output_dir / "predict.py")
    (output_dir / "requirements.txt").write_text(
        "torch>=2.0\nnumpy>=1.24\n", encoding="utf8"
    )
    validation: dict = {"status": "unverified", "reason": "validation was disabled"}
    if validate:
        try:
            validation = _validate_torch(output_dir, model, npz)
        except Exception as exc:
            validation = {"status": "unverified", "reason": f"roundtrip failed: {exc}"}
    shutil.rmtree(output_dir / "__pycache__", ignore_errors=True)
    verified = (
        validation.get("status") == "ok"
        and validation.get("threshold_pass") is True
    )
    return {
        "status": "ok" if verified else "unverified",
        "file": str(model_path),
        "sha256": sha256(model_path),
        "dtype": "float64",
        "batching": "none",
        "validation": validation,
        "applicability_guard": "not_embedded",
        "model_type": model_type,
    }
