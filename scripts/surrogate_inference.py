"""Run one prediction from a portable surrogate model package."""
from __future__ import annotations

import argparse
import json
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
    return arrays, np.asarray(request.get("time"), dtype=float) if request.get("time") else None


def _predict_static(model: dict, npz: np.lib.npyio.NpzFile, request: dict) -> tuple[np.ndarray, dict]:
    arrays, _ = _named_arrays(request)
    names = model["input_names"]
    missing = [name for name in names if name not in arrays]
    if missing:
        raise ValueError(f"missing inputs: {missing}")
    raw = np.column_stack([np.asarray(arrays[name]).reshape(-1) for name in names])
    if raw.shape[0] != 1:
        raise ValueError("static field inference expects one input point")
    active = np.asarray(model["active_inputs"], dtype=bool)
    mean = np.asarray(npz["mu_mean"], dtype=float)
    scale = np.asarray(npz["mu_std"], dtype=float)
    features = (raw[0, active] - mean[active]) / scale[active]
    if model.get("affine", True):
        features = np.concatenate([[1.0], features])
    field_flat = features @ np.asarray(npz["B"], dtype=float)
    sizes = model.get("field_sizes") or [field.size]
    n_points = int(model.get("n_points") or 1)
    field = field_flat.reshape(n_points, sum(sizes))
    offsets = np.cumsum([0] + sizes)
    outputs = {
        name: field[:, offsets[index]:offsets[index + 1]].tolist()
        for index, name in enumerate(model.get("field_names", ["field"]))
    }
    return field.reshape(1, -1), {"outputs": outputs}


def _poly_features(raw: np.ndarray, degree: int) -> np.ndarray:
    from sklearn.preprocessing import PolynomialFeatures

    transformer = PolynomialFeatures(degree=degree, include_bias=False)
    return transformer.fit_transform(raw)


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
    memory = int(model.get("memory", 1))
    y = np.asarray(request.get("initial_outputs", np.zeros((memory, len(output_names)))), dtype=float)
    if y.ndim != 2 or y.shape[1] != len(output_names):
        raise ValueError("initial_outputs must be [memory,output_dim]")
    raw_history = np.asarray(request.get("initial_history", np.concatenate([y, u[:min(memory, n_steps)]], axis=1)), dtype=float)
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
    return result, {"output_names": output_names, "outputs": {name: result[:, i].tolist() for i, name in enumerate(output_names)}}


def _predict_lti(model: dict, npz: np.lib.npyio.NpzFile, request: dict) -> tuple[np.ndarray, dict]:
    arrays, time = _named_arrays(request)
    input_names = model["input_names"]
    missing = [name for name in input_names if name not in arrays]
    if missing:
        raise ValueError(f"missing inputs: {missing}")
    u = np.column_stack([arrays[name].reshape(-1) for name in input_names])
    if time is None:
        time = np.arange(len(u), dtype=float)
    if len(time) != len(u):
        raise ValueError("time and input lengths differ")
    dt = np.diff(time)
    if len(dt) and not np.allclose(dt, dt[0]):
        raise ValueError("portable LTI predictor expects a uniform time step")
    dt_value = float(dt[0]) if len(dt) else 1.0
    a = np.asarray(npz["A"], dtype=float)
    b = np.asarray(npz["B"], dtype=float)
    c = np.asarray(npz["C"], dtype=float)
    d = np.asarray(npz["D"], dtype=float)
    state = np.zeros(a.shape[0])
    output = []
    for index, input_value in enumerate(u):
        output.append(c @ state + d @ input_value)
        state = state + dt_value * (a @ state + b @ input_value)
    result = np.asarray(output)
    return result, {"output_names": model["output_names"], "outputs": {name: result[:, i].tolist() for i, name in enumerate(model["output_names"])}}


def _pchip(x_values: np.ndarray, y_values: np.ndarray, x_query: np.ndarray) -> np.ndarray:
    from scipy.interpolate import PchipInterpolator

    if x_values.size == 1:
        return np.repeat(y_values, len(x_query), axis=0)
    return PchipInterpolator(x_values, y_values, axis=0, extrapolate=True)(x_query)


def _predict_lpv(model: dict, npz: np.lib.npyio.NpzFile, request: dict) -> tuple[np.ndarray, dict]:
    if not model.get("kernel_keys"):
        raise ValueError("this package has rollout evidence only; export again with source data to include kernels")
    amplitudes = np.asarray(request.get("amplitudes", [1.0] * len(model["input_names"])), dtype=float)
    schedule_time = np.asarray(request.get("schedule_time", npz["schedule_time"]), dtype=float)
    schedule_value = np.asarray(request.get("schedule_value", npz["schedule_value"]), dtype=float)
    if len(schedule_time) != len(schedule_value):
        raise ValueError("schedule_time and schedule_value lengths differ")
    time = np.asarray(npz["time"], dtype=float)
    parameters = np.asarray(npz["parameters"], dtype=float)
    dt = float(np.median(np.diff(time))) if len(time) > 1 else 1.0
    kernels = {}
    for key in model["kernel_keys"]:
        input_name = key.split("__")[1]
        kernels[input_name] = [parameter_key for parameter_key in model["kernel_keys"] if parameter_key.startswith(f"kernel__{input_name}__")]
    prediction = np.zeros((len(time), len(model["output_names"])))
    for lag in range(len(time)):
        history_time = time[np.arange(lag, len(time)) - lag]
        parameter_at_history = np.interp(history_time, schedule_time, schedule_value)
        for index, input_name in enumerate(model["input_names"]):
            keys = kernels[input_name]
            matrix = np.vstack([
                np.asarray(npz[key])[lag, :len(model["output_names"])]
                for key in keys
            ])
            response_at_lag = _pchip(parameters, matrix, parameter_at_history)
            valid = np.arange(lag, len(time))
            prediction[valid] += (dt * amplitudes[index]) * response_at_lag
    return prediction, {"output_names": model["output_names"], "outputs": {name: prediction[:, i].tolist() for i, name in enumerate(model["output_names"])}}


def predict(package_dir: str | Path, request: dict) -> dict:
    root = Path(package_dir)
    model = json.loads((root / "model" / "selected_model.json").read_text(encoding="utf-8-sig"))
    npz = np.load(root / "model" / "selected_model.npz", allow_pickle=False)
    handlers = {
        "affine_field_basis": _predict_static,
        "polynomial_narx": _predict_dynamic,
        "continuous_lti_state_space": _predict_lti,
        "causal_lpv_convolution": _predict_lpv,
    }
    handler = handlers.get(model.get("model_type"))
    if handler is None:
        raise ValueError(f"unsupported portable model type: {model.get('model_type')}")
    values, structured = handler(model, npz, request)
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
