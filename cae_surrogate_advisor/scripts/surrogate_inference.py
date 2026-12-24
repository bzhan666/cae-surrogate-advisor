"""Run one prediction from a portable surrogate model package."""
from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np


def _load_request(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _named_arrays(request: dict) -> tuple[dict, np.ndarray | None]:
    values = request.get("inputs")
    if not isinstance(values, dict):
        raise ValueError("request must contain inputs:{name:[values]}")
    arrays = {name: np.asarray(item, dtype=float) for name, item in values.items()}
    lengths = {len(item) for item in arrays.values()}
    if len(lengths) != 1:
        raise ValueError("all input arrays must have the same length")
    time_value = request.get("time")
    time = np.asarray(time_value, dtype=float) if time_value is not None else None
    if time is not None and time.size == 0:
        time = None
    return arrays, time


def _predict_static(model: dict, npz: np.lib.npyio.NpzFile, request: dict) -> tuple[np.ndarray, dict]:
    arrays, _ = _named_arrays(request)
    names = model["input_names"]
    missing = [name for name in names if name not in arrays]
    if missing:
        raise ValueError(f"missing inputs: {missing}")
    raw = np.column_stack([np.asarray(arrays[name]).reshape(-1) for name in names])
    if raw.shape[0] != 1:
        raise ValueError("static field inference expects one input point")
    evaluated, applicability = _input_domain_guard(model, names, raw, request)
    active = np.asarray(model["active_inputs"], dtype=bool)
    mean = np.asarray(npz["mu_mean"], dtype=float)
    scale = np.asarray(npz["mu_std"], dtype=float)
    features = (evaluated[0, active] - mean[active]) / scale[active]
    if model.get("affine", True):
        features = np.concatenate([[1.0], features])
    field_flat = features @ np.asarray(npz["B"], dtype=float)
    n_points = max(int(model.get("n_points") or 1), 1)
    sizes = model.get("field_sizes") or [int(field_flat.size // n_points)]
    field = field_flat.reshape(n_points, sum(sizes))
    offsets = np.cumsum([0] + sizes)
    field_names = model.get("field_names") or [model.get("field_name", "field")]
    outputs = {
        name: field[:, offsets[index]:offsets[index + 1]].tolist()
        for index, name in enumerate(field_names)
    }
    return field.reshape(1, -1), {"outputs": outputs, "applicability": applicability}


def _poly_features(raw: np.ndarray, degree: int) -> np.ndarray:
    """Match sklearn PolynomialFeatures(include_bias=False) ordering in NumPy."""
    if degree < 1:
        raise ValueError("polynomial degree must be >= 1")
    matrix = np.asarray(raw, dtype=float)
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    if matrix.ndim != 2:
        raise ValueError("polynomial input must be a 1D or 2D array")
    columns = [matrix]
    for order in range(2, int(degree) + 1):
        for combo in combinations_with_replacement(range(matrix.shape[1]), order):
            columns.append(np.prod(matrix[:, combo], axis=1, keepdims=True))
    if len(columns) == 1 and matrix.shape[1] == 0:
        return np.empty((matrix.shape[0], 0), dtype=float)
    return np.column_stack(columns)


def _uniform_dt(time: np.ndarray, label: str) -> float:
    if time.ndim != 1 or time.size == 0:
        raise ValueError(f"{label} must be a non-empty 1D array")
    if time.size == 1:
        return 1.0
    if not np.isfinite(time).all():
        raise ValueError(f"{label} must contain finite values")
    steps = np.diff(time)
    if np.any(steps <= 0.0):
        raise ValueError(f"{label} must be strictly increasing")
    dt = float(steps[0])
    if not np.allclose(steps, dt, rtol=1e-5, atol=1e-12):
        raise ValueError(f"{label} must have a uniform time step")
    return dt


def _input_domain_guard(
    model: dict, names: list[str], values: np.ndarray, request: dict,
) -> tuple[np.ndarray, dict]:
    ranges = model.get("input_ranges") or {}
    lower = np.asarray([ranges.get(name, [None, None])[0] for name in names], dtype=float)
    upper = np.asarray([ranges.get(name, [None, None])[1] for name in names], dtype=float)
    known = np.isfinite(lower) & np.isfinite(upper)
    if not known.any():
        return values, {
            "status": "unknown",
            "policy": "not_enforced",
            "note": "training input ranges were not exported",
        }
    outside = np.any(
        (values[:, known] < lower[known]) | (values[:, known] > upper[known]),
        axis=1,
    )
    applicability = {
        "status": "in_domain" if not np.any(outside) else "out_of_domain",
        "policy": "clamp_and_flag",
        "input_ranges": {
            name: ranges[name] for index, name in enumerate(names)
            if known[index] and name in ranges
        },
        "outside_steps": int(np.sum(outside)),
        "outside_fraction": float(np.mean(outside)) if len(outside) else 0.0,
    }
    policy = str(request.get("ood_policy", "clamp")).lower()
    if policy not in ("clamp", "error"):
        raise ValueError("ood_policy must be 'clamp' or 'error'")
    if policy == "error" and np.any(outside):
        raise ValueError("out-of-domain input request; use ood_policy='clamp' to clamp and flag")
    evaluated = values.copy()
    if policy == "clamp":
        for index in np.flatnonzero(known):
            evaluated[:, index] = np.clip(values[:, index], lower[index], upper[index])
    return evaluated, applicability


def discretize_zoh(a: np.ndarray, b: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Exact zero-order-hold discretization of dx/dt = A*x + B*u."""
    from scipy.linalg import expm

    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("A must be a square matrix")
    if b.ndim != 2 or b.shape[0] != a.shape[0]:
        raise ValueError("B row count must match A")
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError("time step must be positive")
    n_state = a.shape[0]
    n_input = b.shape[1]
    block = np.zeros((n_state + n_input, n_state + n_input), dtype=float)
    block[:n_state, :n_state] = a * dt
    block[:n_state, n_state:] = b * dt
    transition = expm(block)
    return transition[:n_state, :n_state], transition[:n_state, n_state:]


def _predict_dynamic(model: dict, npz: np.lib.npyio.NpzFile, request: dict) -> tuple[np.ndarray, dict]:
    arrays, time = _named_arrays(request)
    input_names = model["input_names"]
    output_names = model["output_names"]
    missing = [name for name in input_names if name not in arrays]
    if missing:
        raise ValueError(f"missing inputs: {missing}")
    u = np.column_stack([arrays[name].reshape(-1) for name in input_names])
    n_steps = len(u)
    if time is not None and len(time) != n_steps:
        raise ValueError("time and input lengths differ")
    u, applicability = _input_domain_guard(model, input_names, u, request)
    memory = int(model.get("memory", 1))
    y = np.asarray(request.get("initial_outputs", np.zeros((memory, len(output_names)))), dtype=float)
    if y.ndim != 2 or y.shape[1] != len(output_names):
        raise ValueError("initial_outputs must be [memory,output_dim]")
    default_history = np.concatenate(
        [y, u[:min(memory, n_steps)]], axis=1
    )
    raw_history = np.asarray(
        request.get("initial_history", default_history), dtype=float
    )
    mean = np.asarray(model["mean"], dtype=float)
    scale = np.asarray(model["scale"], dtype=float)
    coefficients = np.asarray(model["coefficients"], dtype=float)
    intercept = np.asarray(model["intercept"], dtype=float).reshape(1, -1)
    prediction = []
    history = raw_history.copy()
    for index in range(n_steps):
        raw = history[-memory:].reshape(1, -1)
        feature = _poly_features((raw - mean) / scale, int(model.get("degree", 1)))
        value = (feature @ coefficients.T + intercept).reshape(-1)
        if not np.isfinite(value).all() or np.max(np.abs(value)) > 1e8:
            raise ValueError("non-finite or diverged rollout")
        prediction.append(value)
        history = np.vstack([history, np.concatenate([value, u[index]])])
    result = np.asarray(prediction)
    return result, {
        "output_names": output_names,
        "outputs": {
            name: result[:, i].tolist() for i, name in enumerate(output_names)
        },
        "applicability": applicability,
    }


def _predict_lti(model: dict, npz: np.lib.npyio.NpzFile, request: dict) -> tuple[np.ndarray, dict]:
    arrays, time = _named_arrays(request)
    input_names = model["input_names"]
    missing = [name for name in input_names if name not in arrays]
    if missing:
        raise ValueError(f"missing inputs: {missing}")
    u = np.column_stack([arrays[name].reshape(-1) for name in input_names])
    sample_period = float(model.get("sample_period") or 1.0)
    if not (np.isfinite(sample_period) and sample_period > 0.0):
        sample_period = 1.0
    if time is None:
        time = np.arange(len(u), dtype=float) * sample_period
    if time.ndim != 1 or len(time) != len(u):
        raise ValueError("time and input lengths differ")
    dt_value = _uniform_dt(time, "time") if len(time) > 1 else sample_period
    guard = model.get("domain_guard") or {}
    fitted_time = guard.get("time_range") or []
    if len(fitted_time) == 2:
        low, high = map(float, fitted_time)
        time_outside = (time < low) | (time > high)
    else:
        low = None
        high = None
        time_outside = np.zeros(len(time), dtype=bool)
    applicability = {
        "status": "in_domain" if not np.any(time_outside) else "out_of_domain",
        "policy": "time_domain_flag",
        "source_excitation": guard.get("source_excitation", "unknown"),
        "time_range": fitted_time if len(fitted_time) == 2 else None,
        "request_time_range": [float(time[0]), float(time[-1])] if len(time) else None,
        "outside_steps": int(np.sum(time_outside)),
        "input_ranges_enforced": False,
    }
    ood_policy = str(request.get("ood_policy", "clamp")).lower()
    if ood_policy not in ("clamp", "error"):
        raise ValueError("ood_policy must be 'clamp' or 'error'")
    if ood_policy == "error" and np.any(time_outside):
        raise ValueError("request time leaves the identified unit-step response horizon")
    a = np.asarray(npz["A"], dtype=float)
    b = np.asarray(npz["B"], dtype=float)
    c = np.asarray(npz["C"], dtype=float)
    d = np.asarray(npz["D"], dtype=float)
    if u.shape[1] != b.shape[1] or c.shape[1] != a.shape[0] or d.shape != (c.shape[0], b.shape[1]):
        raise ValueError("requested inputs are incompatible with the exported LTI state-space matrices")
    ad, bd = discretize_zoh(a, b, dt_value)
    state = np.zeros(a.shape[0])
    output = []
    for index, input_value in enumerate(u):
        output.append(c @ state + d @ input_value)
        state = ad @ state + bd @ input_value
    result = np.asarray(output)
    return result, {
        "output_names": model["output_names"],
        "outputs": {
            name: result[:, i].tolist()
            for i, name in enumerate(model["output_names"])
        },
        "applicability": applicability,
    }


def _predict_pod_rbf(
    model: dict, npz: np.lib.npyio.NpzFile, request: dict,
) -> tuple[np.ndarray, dict]:
    arrays, _ = _named_arrays(request)
    names = model["input_names"]
    missing = [name for name in names if name not in arrays]
    if missing:
        raise ValueError(f"missing inputs: {missing}")
    raw = np.column_stack([np.asarray(arrays[name]).reshape(-1) for name in names])
    if raw.shape[0] != 1:
        raise ValueError("POD+RBF inference expects one input point")
    evaluated, applicability = _input_domain_guard(model, names, raw, request)
    mean = np.asarray(npz["mu_mean"], dtype=float)
    scale = np.asarray(npz["mu_std"], dtype=float)
    standardized = (evaluated[0] - mean) / scale
    centers = np.asarray(npz["centers"], dtype=float)
    weights = np.asarray(npz["weights"], dtype=float)
    basis = np.asarray(npz["basis"], dtype=float)
    pod_mean = np.asarray(npz["pod_mean"], dtype=float)
    distances = standardized[None, :] - centers
    squared = np.maximum(np.sum(distances ** 2, axis=1), 0.0)
    # Packages written before the kernel was recorded are Gaussian.
    kernel_name = str(model.get("kernel", "gaussian")).strip().lower()
    if kernel_name == "thin_plate_spline":
        coefficients = squared * np.log(np.sqrt(squared) + 1e-300)
        coefficients = coefficients @ weights
        poly_coefficients = (
            np.asarray(npz["poly_coefficients"], dtype=float)
            if "poly_coefficients" in npz.files else None
        )
        if poly_coefficients is not None:
            design = np.concatenate(([1.0], standardized))
            coefficients = coefficients + design @ poly_coefficients
    elif kernel_name == "gaussian":
        length_scale = float(model.get("length_scale", 1.0))
        if not np.isfinite(length_scale) or length_scale <= 0.0:
            raise ValueError("length_scale must be a positive number")
        coefficients = np.exp(-squared / (2.0 * length_scale ** 2)) @ weights
    else:
        raise ValueError(f"unsupported pod_rbf kernel {kernel_name!r}")
    field = pod_mean + basis @ coefficients
    names_out = list(
        model.get("output_names") or model.get("field_names") or ["field"]
    )
    return field.reshape(1, -1), {
        "output_names": names_out,
        "outputs": {names_out[0]: field.reshape(1, -1).tolist()},
        "applicability": applicability,
    }


def _predict_scalar_response_surface(
    model: dict, npz: np.lib.npyio.NpzFile, request: dict,
) -> tuple[np.ndarray, dict]:
    arrays, _ = _named_arrays(request)
    names = model["input_names"]
    missing = [name for name in names if name not in arrays]
    if missing:
        raise ValueError(f"missing inputs: {missing}")
    raw = np.column_stack([np.asarray(arrays[name]).reshape(-1) for name in names])
    if raw.shape[0] != 1:
        raise ValueError("response-surface inference expects one input point")
    evaluated, applicability = _input_domain_guard(model, names, raw, request)
    mean = np.asarray(npz["mu_mean"], dtype=float)
    scale = np.asarray(npz["mu_std"], dtype=float)
    standardized = (evaluated[0] - mean) / scale
    exponents = np.asarray(npz["exponents"], dtype=float)
    coefficients = np.asarray(npz["coefficients"], dtype=float)
    features = np.prod(standardized[None, :] ** exponents, axis=1)
    value = np.asarray([[float(features @ coefficients)]])
    names_out = list(model.get("output_names") or ["value"])
    return value, {
        "output_names": names_out,
        "outputs": {names_out[0]: [[float(value[0, 0])]]},
        "applicability": applicability,
    }


def _predict_dmd(
    model: dict, npz: np.lib.npyio.NpzFile, request: dict,
) -> tuple[np.ndarray, dict]:
    arrays, time = _named_arrays(request)
    names = model["input_names"]
    missing = [name for name in names if name not in arrays]
    if missing:
        raise ValueError(f"missing inputs: {missing}")
    u = np.column_stack([np.asarray(arrays[name]).reshape(-1) for name in names])
    if time is not None and len(time) != len(u):
        raise ValueError("time and input lengths differ")
    u, applicability = _input_domain_guard(model, names, u, request)
    a_tilde = np.asarray(npz["A_tilde"])
    modes = np.asarray(npz["modes"])
    b = np.asarray(npz["B"]) if "B" in npz.files else None
    if a_tilde.shape[0] != a_tilde.shape[1]:
        raise ValueError("A_tilde must be square")
    if modes.shape[1] != a_tilde.shape[0]:
        raise ValueError("modes columns must match the reduced state")
    if len(model["output_names"]) != modes.shape[0]:
        raise ValueError("output_names must match the number of DMD mode rows")
    if b is not None and b.shape != (a_tilde.shape[0], u.shape[1]):
        raise ValueError("DMDc B must have shape [state, input]")
    order = a_tilde.shape[0]
    initial_state = request.get("initial_state")
    initial_output = request.get("initial_output")
    if initial_state is not None:
        state = np.asarray(initial_state, dtype=a_tilde.dtype).reshape(-1)
        if state.shape != (order,):
            raise ValueError("initial_state must have one value per reduced state")
    elif initial_output is not None:
        y0 = np.asarray(initial_output, dtype=float).reshape(-1)
        if y0.shape != (modes.shape[0],):
            raise ValueError("initial_output must match the full state dimension")
        state = np.linalg.lstsq(modes, y0, rcond=None)[0]
    else:
        state = np.zeros(order, dtype=a_tilde.dtype)
    rows = []
    for step in range(len(u)):
        rows.append(modes @ state)
        state = a_tilde @ state
        if b is not None:
            state = state + b @ u[step]
    result = np.asarray(rows)
    if np.iscomplexobj(result):
        if np.max(np.abs(result.imag)) > 1e-10 * max(
            1.0, float(np.max(np.abs(result.real)))
        ):
            raise ValueError("complex DMD rollout has a non-negligible imaginary part")
        result = result.real
    return result, {
        "output_names": model["output_names"],
        "outputs": {
            name: result[:, index].tolist()
            for index, name in enumerate(model["output_names"])
        },
        "applicability": applicability,
    }


def _ordered_kernel_keys(input_name: str, parameters: np.ndarray, all_keys: list[str]) -> list[str]:
    prefix = f"kernel__{input_name}__"
    candidates = [key for key in all_keys if key.startswith(prefix)]
    if len(candidates) != len(parameters):
        raise ValueError(
            f"expected {len(parameters)} kernels for input {input_name!r}, found {len(candidates)}"
        )
    candidate_set = set(candidates)
    ordered = []
    for parameter in parameters:
        exact = f"{prefix}{float(parameter):.16g}"
        if exact in candidate_set:
            ordered.append(exact)
            continue
        match = None
        for key in candidates:
            try:
                value = float(key[len(prefix):])
            except ValueError:
                continue
            if np.isclose(value, float(parameter), rtol=1e-9, atol=0.0):
                match = key
                break
        if match is None:
            raise ValueError(f"missing kernel for input {input_name!r} at parameter {parameter:g}")
        ordered.append(match)
    if len(set(ordered)) != len(ordered):
        raise ValueError(f"duplicate kernel mapping for input {input_name!r}")
    return ordered


def _pchip_parameter(
    parameters: np.ndarray, matrix: np.ndarray, query: np.ndarray,
    interpolation: str = "pchip",
) -> np.ndarray:
    if parameters.size == 1:
        return np.repeat(matrix[:1, :], len(query), axis=0)
    if interpolation == "linear":
        return np.column_stack([
            np.interp(query, parameters, matrix[:, column])
            for column in range(matrix.shape[1])
        ])
    if interpolation != "pchip":
        raise ValueError("interpolation must be 'pchip' or 'linear'")
    from scipy.interpolate import PchipInterpolator

    return PchipInterpolator(parameters, matrix, axis=0, extrapolate=False)(query)


def _predict_lpv(
    model: dict, npz: np.lib.npyio.NpzFile, request: dict,
    interpolation: str = "pchip",
) -> tuple[np.ndarray, dict]:
    if not model.get("kernel_keys"):
        raise ValueError("this package has rollout evidence only; export again with source data to include kernels")
    input_names = model["input_names"]
    output_names = model["output_names"]
    package_time = np.asarray(npz["time"], dtype=float)
    package_dt = _uniform_dt(package_time, "package time")
    parameters = np.asarray(npz["parameters"], dtype=float).reshape(-1)
    if parameters.size == 0 or not np.isfinite(parameters).all():
        raise ValueError("exported parameter grid is empty or non-finite")
    if parameters.size > 1 and np.any(np.diff(parameters) <= 0.0):
        raise ValueError("exported parameter grid must be strictly increasing")
    schedule_time = np.asarray(request.get("schedule_time", npz["schedule_time"]), dtype=float)
    schedule_value = np.asarray(request.get("schedule_value", npz["schedule_value"]), dtype=float)
    if schedule_time.ndim != 1 or schedule_value.ndim != 1 or len(schedule_time) != len(schedule_value):
        raise ValueError("schedule_time and schedule_value lengths differ")
    if schedule_time.size == 0 or not np.isfinite(schedule_time).all() or not np.isfinite(schedule_value).all():
        raise ValueError("schedule_time and schedule_value must be non-empty and finite")
    if schedule_time.size > 1 and np.any(np.diff(schedule_time) <= 0.0):
        raise ValueError("schedule_time must be strictly increasing")

    raw_inputs = request.get("inputs")
    if raw_inputs is None:
        amplitudes = np.asarray(
            request.get("amplitudes", [1.0] * len(input_names)), dtype=float
        ).reshape(-1)
        if amplitudes.size != len(input_names):
            raise ValueError("amplitudes length must match model input_names")
        time_raw = request.get("time")
        time = package_time.copy() if time_raw is None else np.asarray(time_raw, dtype=float)
        if time.ndim != 1 or time.size == 0:
            raise ValueError("time must be a non-empty 1D array")
        n_steps = time.size
        dt_request = _uniform_dt(time, "time") if n_steps > 1 else package_dt
        u = np.tile(amplitudes, (n_steps, 1))
    else:
        if not isinstance(raw_inputs, dict):
            raise ValueError("inputs must be an object mapping input names to arrays")
        missing = [name for name in input_names if name not in raw_inputs]
        if missing:
            raise ValueError(f"missing inputs: {missing}")
        columns = []
        for name in input_names:
            item = np.asarray(raw_inputs[name], dtype=float)
            if item.ndim != 1:
                raise ValueError(f"input {name!r} must be a 1D array")
            columns.append(item)
        if not columns or len({len(column) for column in columns}) != 1:
            raise ValueError("all input arrays must have the same length")
        n_steps = len(columns[0])
        if n_steps == 0:
            raise ValueError("inputs must not be empty")
        u = np.column_stack(columns)
        time_raw = request.get("time")
        if time_raw is None:
            time = np.arange(n_steps, dtype=float) * package_dt
        else:
            time = np.asarray(time_raw, dtype=float)
            if time.ndim != 1 or time.size != n_steps:
                raise ValueError("time and inputs must have the same length")
        dt_request = _uniform_dt(time, "time") if n_steps > 1 else package_dt

    all_keys = list(model["kernel_keys"])
    stacks: dict[str, np.ndarray] = {}
    n_kernel_rows: int | None = None
    for input_name in input_names:
        keys = _ordered_kernel_keys(input_name, parameters, all_keys)
        stack = np.stack([np.asarray(npz[key], dtype=float) for key in keys], axis=0)
        if stack.ndim != 3 or stack.shape[0] != parameters.size or stack.shape[1] == 0:
            raise ValueError(f"kernel shape mismatch for input {input_name!r}: {stack.shape}")
        if stack.shape[2] < len(output_names):
            raise ValueError(f"kernel output count too small for input {input_name!r}")
        stack = stack[:, :, :len(output_names)]
        if n_kernel_rows is None:
            n_kernel_rows = stack.shape[1]
        elif stack.shape[1] != n_kernel_rows:
            raise ValueError("kernel horizons differ across inputs")
        stacks[input_name] = stack
    if n_kernel_rows is None:
        raise ValueError("exported LPV package has no impulse kernels")
    kernel_horizon = (n_kernel_rows - 1) * package_dt
    request_horizon = (n_steps - 1) * dt_request
    if request_horizon > kernel_horizon + max(1e-9, 1e-9 * kernel_horizon):
        raise ValueError(
            f"request horizon {request_horizon:g}s exceeds exported impulse-kernel horizon {kernel_horizon:g}s"
        )

    same_dt = abs(dt_request - package_dt) <= 1e-9 * max(1.0, package_dt)
    resampled: dict[str, np.ndarray] = {}
    if not same_dt:
        from scipy.interpolate import PchipInterpolator

        kernel_times = np.arange(n_kernel_rows, dtype=float) * package_dt
        lag_times = np.arange(n_steps, dtype=float) * dt_request
        for input_name, stack in stacks.items():
            n_outputs = stack.shape[2]
            flat = np.moveaxis(stack, 1, 0).reshape(n_kernel_rows, -1)
            if n_kernel_rows == 1:
                values = np.repeat(flat, n_steps, axis=0)
            else:
                values = PchipInterpolator(kernel_times, flat, axis=0, extrapolate=False)(lag_times)
            resampled[input_name] = values.reshape(
                n_steps, parameters.size, n_outputs
            ).transpose(1, 0, 2)

    p_at_time = np.interp(time, schedule_time, schedule_value)
    schedule_time_outside = (time < schedule_time[0]) | (time > schedule_time[-1])
    p_low, p_high = float(parameters[0]), float(parameters[-1])
    parameter_outside = (p_at_time < p_low) | (p_at_time > p_high)
    outside_mask = schedule_time_outside | parameter_outside
    clamped_p = np.clip(p_at_time, p_low, p_high)
    applicability = {
        "status": "in_domain" if not np.any(outside_mask) else "out_of_domain",
        "policy": "clamp_and_flag",
        "parameter_range": [p_low, p_high],
        "schedule_time_range": [float(schedule_time[0]), float(schedule_time[-1])],
        "request_time_range": [float(time[0]), float(time[-1])],
        "schedule_time_outside_steps": int(np.sum(schedule_time_outside)),
        "parameter_outside_steps": int(np.sum(parameter_outside)),
        "outside_fraction": float(np.mean(outside_mask)),
        "kernel_dt": package_dt,
        "request_dt": dt_request,
        "kernel_horizon": kernel_horizon,
    }
    ood_policy = str(request.get("ood_policy", "clamp")).lower()
    if ood_policy not in ("clamp", "error"):
        raise ValueError("ood_policy must be 'clamp' or 'error'")
    if ood_policy == "error" and np.any(outside_mask):
        raise ValueError(
            "out-of-domain LPV request: schedule or scheduling parameter falls outside "
            "the exported domain (use ood_policy='clamp' to clamp and flag)"
        )

    prediction = np.zeros((n_steps, len(output_names)), dtype=float)
    for lag in range(n_steps):
        history_count = n_steps - lag
        p_slice = clamped_p[:history_count]
        for input_index, input_name in enumerate(input_names):
            if same_dt:
                matrix = stacks[input_name][:, lag, :]
            else:
                matrix = resampled[input_name][:, lag, :]
            response_at_lag = _pchip_parameter(parameters, matrix, p_slice, interpolation)
            prediction[lag:] += (
                dt_request * u[:history_count, input_index]
            )[:, None] * response_at_lag
    return prediction, {
        "output_names": output_names,
        "outputs": {name: prediction[:, i].tolist() for i, name in enumerate(output_names)},
        "applicability": applicability,
    }


def predict(package_dir: str | Path, request: dict) -> dict:
    root = Path(package_dir)
    model = json.loads((root / "model" / "selected_model.json").read_text(encoding="utf-8-sig"))
    npz = np.load(root / "model" / "selected_model.npz", allow_pickle=False)
    handlers: dict[str, Callable[..., tuple[np.ndarray, dict]]] = {
        "affine_field_basis": _predict_static,
        "pod_rbf": _predict_pod_rbf,
        "polynomial_narx": _predict_dynamic,
        "continuous_lti_state_space": _predict_lti,
        "causal_lpv_convolution": _predict_lpv,
        "dmd_operator": _predict_dmd,
        "scalar_response_surface": _predict_scalar_response_surface,
    }
    handler = handlers.get(str(model.get("model_type")))
    if handler is None:
        raise ValueError(f"unsupported portable model type: {model.get('model_type')}")
    values, structured = handler(model, npz, request)
    return {
        "model_type": model.get("model_type"),
        "shape": list(values.shape),
        "finite": bool(np.isfinite(values).all()),
        **structured,
    }


def predict_unguarded(
    model: dict, npz: np.lib.npyio.NpzFile, request: dict,
    interpolation: str = "pchip",
) -> dict:
    """Evaluate exported model math without applicability clamping.

    Derived-format validation (ONNX, FMU, PyTorch) compares against this path.
    OOD policy stays in ``predict`` and package metadata; it is never part of
    the exported numerical graph.
    """
    handlers: dict[str, Callable[..., tuple[np.ndarray, dict]]] = {
        "affine_field_basis": _predict_static,
        "pod_rbf": _predict_pod_rbf,
        "polynomial_narx": _predict_dynamic,
        "continuous_lti_state_space": _predict_lti,
        "causal_lpv_convolution": _predict_lpv,
        "dmd_operator": _predict_dmd,
        "scalar_response_surface": _predict_scalar_response_surface,
    }
    handler = handlers.get(str(model.get("model_type")))
    if handler is None:
        raise ValueError(f"unsupported portable model type: {model.get('model_type')}")
    unguarded = dict(model)
    unguarded.pop("input_ranges", None)
    if model.get("model_type") == "causal_lpv_convolution":
        values, structured = handler(unguarded, npz, request, interpolation)
    else:
        values, structured = handler(unguarded, npz, request)
    return {
        "model_type": model.get("model_type"),
        "shape": list(values.shape),
        "finite": bool(np.isfinite(values).all()),
        **structured,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", required=True)
    parser.add_argument("--request", required=True)
    parser.add_argument("--out")
    args = parser.parse_args()
    result = predict(args.package, _load_request(args.request))
    text = json.dumps(result, allow_nan=False)
    if args.out:
        Path(args.out).write_text(text, encoding="utf8")
    else:
        print(text)


if __name__ == "__main__":
    main()
