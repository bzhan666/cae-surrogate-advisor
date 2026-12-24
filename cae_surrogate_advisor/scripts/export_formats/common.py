"""Shared helpers for derived export formats."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np

INTERPOLATION_THRESHOLD = 1.0e-3


def array_tensor(name: str, value: np.ndarray, dtype: str) -> dict:
    """Return initializer metadata without importing an export backend."""
    return {
        "name": name,
        "value": np.asarray(value, dtype=dtype),
        "dtype": dtype,
    }


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def metrics(reference: np.ndarray, candidate: np.ndarray) -> dict:
    left = np.asarray(reference, dtype=float)
    right = np.asarray(candidate, dtype=float)
    if left.shape != right.shape:
        raise ValueError(f"shape mismatch while validating export: {left.shape} != {right.shape}")
    delta = (left - right).astype(float)
    denominator = float(np.linalg.norm(left.ravel(), ord=2))
    return {
        "max_abs_diff": float(np.max(np.abs(delta))) if delta.size else 0.0,
        "rel_L2": float(np.linalg.norm(delta.ravel(), ord=2) / denominator)
        if denominator else float(np.linalg.norm(delta.ravel(), ord=2)),
    }


def output_names(model: dict) -> list[str]:
    """Match predict.py output naming, including the legacy single-field fallback."""
    return list(
        model.get("output_names")
        or model.get("field_names")
        or [model.get("field_name", "field")]
    )


def graph_output_names(model: dict) -> list[str]:
    """ONNX value names are unique graph-wide.

    TDVF step packages name an output after its input (``IGBT`` feeds
    ``IGBT``), which the checker rejects as an SSA violation.  Only the
    colliding graph outputs get a suffix; ``output_names`` stays the
    contract and the order is preserved.
    """
    used = set(model.get("input_names") or [])
    names: list[str] = []
    for name in output_names(model):
        candidate, index = name, 1
        while candidate in used:
            candidate = f"{name}__out{index}"
            index += 1
        used.add(candidate)
        names.append(candidate)
    return names


def input_ranges(model: dict, names: list[str]) -> dict:
    ranges = model.get("input_ranges") or {}
    return {
        name: [float(x) for x in ranges.get(name, [0.0, 1.0])] for name in names
    }


def probe_requests(model: dict, npz: np.lib.npyio.NpzFile) -> list[dict]:
    """Build in-domain, boundary and out-of-domain requests for export checks."""
    model_type = model["model_type"]
    names = list(model["input_names"])
    ranges = input_ranges(model, names)
    if model_type in ("affine_field_basis", "pod_rbf", "scalar_response_surface"):
        requests = []
        for label, values in (
            ("training_domain", [(low + high) * 0.5 for low, high in ranges.values()]),
            ("boundary", [low for low, _ in ranges.values()]),
            ("outside_domain", [high + max(abs(high), 1.0) * 0.1 for _, high in ranges.values()]),
        ):
            requests.append({"request_kind": label, "inputs": dict(zip(names, [[v] for v in values]))})
        return requests
    n_steps = 5
    schedules = {
        "training_domain": [(low + high) * 0.5 for low, high in ranges.values()],
        "boundary": [low for low, _ in ranges.values()],
        "outside_domain": [
            high + max(abs(high), 1.0) * 0.1 for _, high in ranges.values()
        ],
    }
    requests = []
    for label, values in schedules.items():
        request: dict[str, Any] = {
            "request_kind": label,
            "inputs": {name: [values[index]] * n_steps for index, name in enumerate(names)},
        }
        if model_type == "causal_lpv_convolution":
            package_time = np.asarray(npz["time"], dtype=float)
            dt = float(package_time[1] - package_time[0]) if package_time.size > 1 else 1.0
            parameters = np.asarray(npz["parameters"], dtype=float)
            schedule_value = values[0]
            if label == "training_domain":
                schedule_value = float(parameters.mean()) if parameters.size else 0.0
            elif label == "boundary":
                schedule_value = float(parameters.min()) if parameters.size else 0.0
            elif parameters.size:
                schedule_value = float(parameters.max() + max(abs(parameters.max()), 1.0) * 0.1)
            request["time"] = (np.arange(n_steps) * dt).tolist()
            request["schedule_time"] = request["time"]
            request["schedule_value"] = [schedule_value] * n_steps
        elif model_type == "continuous_lti_state_space":
            dt = float(model.get("sample_period") or 1.0)
            request["time"] = (np.arange(n_steps) * dt).tolist()
        elif model_type == "dmd_operator":
            order = int(np.asarray(npz["A_tilde"]).shape[0])
            request["time"] = list(range(n_steps))
            request["initial_state"] = np.linspace(
                -0.1, 0.1, order
            ).tolist() if order else []
        else:
            request["time"] = list(range(n_steps))
        requests.append(request)
    if model_type == "causal_lpv_convolution":
        sweep = _schedule_sweep_request(model, npz, names, ranges)
        if sweep:
            requests.append(sweep)
    return requests


def _schedule_sweep_request(
    model: dict, npz: np.lib.npyio.NpzFile,
    names: list[str], ranges: dict[str, list[float]],
) -> dict:
    """Sweep the scheduling parameter so interpolation error is observable.

    Constant-schedule probes make linear and PCHIP interpolation identical, so
    they cannot tell whether the exported linear graph is a faithful stand-in
    for the PCHIP reference.  A full sweep over the exported parameter range
    can.
    """
    package_time = np.asarray(npz["time"], dtype=float)
    dt = float(package_time[1] - package_time[0]) if package_time.size > 1 else 1.0
    parameters = np.asarray(npz["parameters"], dtype=float).reshape(-1)
    if parameters.size < 2:
        return {}
    horizon = int((model.get("domain_guard") or {}).get("kernel_steps") or 0)
    if horizon <= 0:
        kernel_keys = list(model.get("kernel_keys") or [])
        if kernel_keys:
            horizon = int(np.asarray(npz[kernel_keys[0]]).shape[0])
    steps = max(2 * int(parameters.size), 9)
    if horizon > 0:
        steps = min(steps, horizon)
    if steps < 2:
        return {}
    schedule = np.linspace(float(parameters.min()), float(parameters.max()), steps)
    time = (np.arange(steps) * dt).tolist()
    mid = [(low + high) * 0.5 for low, high in ranges.values()]
    return {
        "request_kind": "schedule_sweep",
        "inputs": {name: [mid[index]] * steps for index, name in enumerate(names)},
        "time": time,
        "schedule_time": time,
        "schedule_value": schedule.tolist(),
    }


def reference_array(response: dict, names: list[str]) -> np.ndarray:
    """Flatten a predict-style response into the [step, output] comparison grid."""
    outputs = response["outputs"]
    if response["model_type"] in (
        "affine_field_basis", "pod_rbf", "scalar_response_surface"
    ):
        return np.concatenate([
            np.asarray(outputs[name], dtype=float).reshape(1, -1)
            for name in names
        ], axis=1).reshape(-1)
    return np.column_stack([np.asarray(outputs[name], dtype=float) for name in names])


def interpolation_gate(
    parameters: np.ndarray | None, rows: list[dict],
) -> tuple[str | None, str | None]:
    """Decide whether a linear export is a faithful stand-in for PCHIP.

    Returns ``(unverified_reason, warning)``.  A coarse parameter grid cannot
    demonstrate interpolation fidelity at all, so it is reported as a warning
    rather than silently accepted.
    """
    if parameters is None or np.asarray(parameters).size == 0:
        return None, None
    parameters = np.asarray(parameters, dtype=float).reshape(-1)
    divergence = [
        float(row["pchip_divergence"]["rel_L2"])
        for row in rows
        if isinstance(row.get("pchip_divergence"), dict)
    ]
    if parameters.size < 5:
        return None, "parameter_grid_too_coarse_to_validate_interpolation"
    worst = max(divergence, default=0.0)
    if worst > INTERPOLATION_THRESHOLD:
        return (
            "linear interpolation deviates from the pchip reference by rel_L2 "
            f"{worst:.3e} > {INTERPOLATION_THRESHOLD:.0e}; refine the scheduling "
            "grid or serve predictions from inference/predict.py",
            None,
        )
    return None, None
