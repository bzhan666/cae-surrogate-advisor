"""Build local state-space and causal open-source LPV ROMs."""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.interpolate import PchipInterpolator

try:
    from ..result_contract import write_result
except ImportError:
    _SCRIPTS = Path(__file__).resolve().parent.parent
    if str(_SCRIPTS) not in sys.path:
        sys.path.insert(0, str(_SCRIPTS))
    from result_contract import write_result  # type: ignore[no-redef]

try:
    from .fit_lti_state_space import fit_channel
except ImportError:
    _ROUTE_FITS = Path(__file__).resolve().parent
    if str(_ROUTE_FITS) not in sys.path:
        sys.path.insert(0, str(_ROUTE_FITS))
    from fit_lti_state_space import fit_channel  # type: ignore[no-redef]


_PARAMETER_PREFIX = re.compile(r"^([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)")


def load_step(root: Path, input_name: str, parameter: float) -> tuple[np.ndarray, np.ndarray]:
    # "<input>_<p:g>*.txt" also accepts 1.5 for p=1 and 2.5 for p=2, and the
    # glob order is filesystem dependent, so parse the parameter from the name.
    prefix = f"{input_name}_"
    matches = []
    for candidate in root.glob(f"{prefix}*.txt"):
        match = _PARAMETER_PREFIX.match(candidate.name[len(prefix):])
        if match and math.isclose(float(match.group(1)), float(parameter),
                                  rel_tol=1e-9, abs_tol=1e-12):
            matches.append(candidate)
    if not matches:
        raise FileNotFoundError(f"step response for {input_name}, p={parameter}")
    if len(matches) > 1:
        raise ValueError(
            f"ambiguous step responses for {input_name}, p={parameter}: "
            + ", ".join(sorted(item.name for item in matches))
        )
    rows = []
    for line in matches[0].read_text(errors="replace").splitlines():
        text = line.strip()
        if text and not text.startswith(("#", "//")):
            try:
                rows.append([float(value) for value in text.split()])
            except ValueError:
                pass
    table = np.asarray(rows, dtype=float)
    return table[:, 1], table[:, 2:]


def read_data_info(root: Path) -> dict:
    result = {}
    for line in (root / "dataInfo.txt").read_text(errors="replace").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            result[key.strip()] = value.strip()
    return result


def impulse_response(time: np.ndarray, response: np.ndarray) -> np.ndarray:
    delta = response - response[0]
    return np.column_stack([np.gradient(delta[:, j], time) for j in range(response.shape[1])])


def causal_lpv(root: Path, schedule: tuple[np.ndarray, np.ndarray],
               amplitudes: list[float], dt: float = 0.05) -> dict:
    info = read_data_info(root)
    inputs = info.get("inputNames", "").split()
    outputs = info.get("outputNames", "").split()
    parameters = np.asarray([float(x) for x in info.get("parameterValues", "").split()])
    schedule_time, schedule_value = schedule
    validation_time = np.arange(schedule_time[0], schedule_time[-1] + dt / 2, dt)
    kernel = {}
    for input_name in inputs:
        for parameter in parameters:
            time, response = load_step(root, input_name, parameter)
            local_time = np.arange(time[0], time[-1] + dt / 2, dt)
            local_response = np.column_stack([
                PchipInterpolator(time, response[:, j], extrapolate=True)(local_time)
                for j in range(len(outputs))
            ])
            kernel[(input_name, parameter)] = impulse_response(local_time, local_response)
    prediction = np.zeros((len(validation_time), len(outputs)))
    input_amplitude = np.tile(np.asarray(amplitudes[:len(inputs)], dtype=float),
                              (len(validation_time), 1))
    for lag in range(len(validation_time)):
        valid = np.arange(lag, len(validation_time))
        history_time = validation_time[valid - lag]
        parameter = np.interp(history_time, schedule_time, schedule_value)
        for input_index, input_name in enumerate(inputs):
            matrix = np.vstack([kernel[(input_name, parameter_value)][lag, :len(outputs)]
                                for parameter_value in parameters])
            response_at_lag = PchipInterpolator(parameters, matrix, axis=0, extrapolate=True)(parameter)
            prediction[valid, :] += (dt * input_amplitude[valid, input_index])[:, None] * response_at_lag
    return {
        "model": "causal LPV convolution; PCHIP interpolation over scheduling parameter",
        "inputs": inputs,
        "outputs": outputs,
        "parameters": parameters.tolist(),
        "validation_time": validation_time.tolist(),
        "prediction": prediction.tolist(),
        "schedule_time": np.asarray(schedule_time).tolist(),
        "schedule_value": np.asarray(schedule_value).tolist(),
    }


def schedule_context(parameters: np.ndarray, schedule_values: np.ndarray) -> dict:
    """Classify scheduling values and quantify distance from the local grid."""
    values = np.asarray(schedule_values, dtype=float)
    low, high = float(np.min(parameters)), float(np.max(parameters))
    span = max(high - low, 1e-300)
    nearest = np.clip(values, low, high)
    outside = (values < low) | (values > high)
    normalized_distance = np.abs(values - nearest) / span
    nearest_fraction = np.abs(values - nearest) / span
    extrapolation_factor = 1.0 + 2.0 * normalized_distance
    return {
        "parameter_min": low,
        "parameter_max": high,
        "inside_fraction": float(np.mean(~outside)),
        "outside_steps": int(np.sum(outside)),
        "outside_fraction": float(np.mean(outside)),
        "max_normalized_distance": float(np.max(normalized_distance)),
        "mean_nearest_fraction": float(np.mean(nearest_fraction)),
        "extrapolation_factor": extrapolation_factor.tolist(),
        "extrapolation": bool(np.any(outside)),
    }


def leave_one_parameter_uncertainty(
    root: Path,
    parameters: np.ndarray,
    inputs: list[str],
    outputs: list[str],
    validation_time: np.ndarray,
    amplitudes: list[float],
) -> dict:
    """Estimate PCHIP interpolation error by holding out each scheduling point.

    The metric is computed on response delta from each local initial value and
    is deliberately independent of the final validation schedule.
    """
    actual_delta = {}
    for input_name in inputs:
        for parameter in parameters:
            time, response = load_step(root, input_name, parameter)
            delta = response - response[0]
            actual_delta[(input_name, float(parameter))] = np.column_stack([
                PchipInterpolator(time, delta[:, j], extrapolate=True)(validation_time)
                for j in range(len(outputs))
            ])

    holdout_errors: dict[str, list[dict[str, float]]] = {
        output: [] for output in outputs
    }
    held_out_points = []
    for held_out in parameters:
        train = [value for value in parameters if value != held_out]
        held_out_points.append(float(held_out))
        predicted_delta = np.zeros((len(validation_time), len(outputs)))
        for input_index, input_name in enumerate(inputs):
            for time_index in range(len(validation_time)):
                matrix = np.vstack([
                    actual_delta[(input_name, float(train_value))][time_index, :]
                    for train_value in train
                ])
                for output_index in range(len(outputs)):
                    predicted_delta[time_index, output_index] += np.interp(
                        held_out, train, matrix[:, output_index]
                    ) * amplitudes[input_index]
        for output_index, output_name in enumerate(outputs):
            truth = actual_delta[(inputs[0], float(held_out))][:, output_index]
            error = predicted_delta[:, output_index] - truth
            holdout_errors[output_name].append({
                "held_out_parameter": float(held_out),
                "rmse": float(np.sqrt(np.mean(error ** 2))),
                "max_abs": float(np.max(np.abs(error))),
                "relL2": float(
                    np.linalg.norm(error)
                    / max(float(np.linalg.norm(truth)), 1e-300)
                ),
            })

    per_output = {}
    for output_name in outputs:
        records = holdout_errors[output_name]
        per_output[output_name] = {
            "holdouts": records,
            "rmse_delta_C": float(np.max([item["rmse"] for item in records])) if records else None,
            "max_abs_delta_C": float(np.max([item["max_abs"] for item in records])) if records else None,
            "max_relL2_delta": float(np.max([item["relL2"] for item in records])) if records else None,
        }
    return {
        "source": "leave-one-scheduling-point-out PCHIP reconstruction",
        "held_out_parameters": held_out_points,
        "per_output": per_output,
    }


def attach_lpv_uncertainty(result: dict, root: Path, amplitudes: list[float]) -> dict:
    """Attach schedule guard and LOSO uncertainty to every LPV implementation."""
    for model in (result.get("state_space_lpv"), result.get("causal_lpv")):
        if not model:
            continue
        parameters = np.asarray(model.get("parameters", []), dtype=float)
        schedule_values = np.asarray(model.get("schedule_p", model.get("schedule_value", [])), dtype=float)
        guard = schedule_context(parameters, schedule_values)
        uncertainty = leave_one_parameter_uncertainty(
            root, parameters, model["inputs"], model["outputs"],
            np.asarray(model["validation_time"], dtype=float), amplitudes,
        )
        model["schedule_guard"] = guard
        model["uncertainty"] = uncertainty
        model["deployable_inside_training_range"] = not guard["extrapolation"]
    return result


def attach_lpv_deployability(result: dict, threshold: float) -> dict:
    """Decide deployability from the schedule guard and the reference run.

    The leave-one-scheduling-point-out score is a smoothness probe of the
    PCHIP kernel, not an error against the vendor truth, so it is reported but
    never gates deployability.
    """
    if not np.isfinite(threshold) or threshold <= 0.0:
        raise ValueError("deployable_rel_l2 must be a finite positive number")
    models = [
        model
        for name in ("state_space_lpv", "causal_lpv")
        if isinstance((model := result.get(name)), dict)
    ]
    inside = bool(models) and all(
        model.get("deployable_inside_training_range") for model in models
    )
    reference = result.get("reference_comparison") or {}
    reference_errors = [
        float(metrics["relL2_absolute"])
        for method in reference.values()
        for metrics in method.values()
        if metrics.get("relL2_absolute") is not None
    ]
    if reference_errors:
        basis = "training_range+reference_comparison"
        deployable = inside and max(reference_errors) <= threshold
    else:
        basis = "training_range_only"
        deployable = inside
    result["selected_deployable"] = bool(deployable)
    result["deployable_threshold"] = float(threshold)
    result["deployable_basis"] = basis
    return result


def fit_local_state_space(root: Path, parameters: np.ndarray,
                          inputs: list[str], outputs: list[str]) -> dict:
    """Identify a diagonal continuous state-space realization at each p."""
    local_models: dict[float, dict[str, Any]] = {}
    baselines: dict[tuple[str, float], list[float]] = {}
    for parameter in parameters:
        states = []
        n_state = 2 * len(inputs) * len(outputs)
        a = np.zeros((n_state, n_state))
        b = np.zeros((n_state, len(inputs)))
        c = np.zeros((len(outputs), n_state))
        d = np.zeros((len(outputs), len(inputs)))
        state_index = 0
        local_fit_rows = []
        for input_index, input_name in enumerate(inputs):
            time, response = load_step(root, input_name, parameter)
            delta = response - response[0]
            for output_index, output_name in enumerate(outputs):
                fit = fit_channel(time, delta[:, output_index])
                for tau_index, tau in enumerate(fit["tau_s"]):
                    a[state_index, state_index] = -1.0 / tau
                    b[state_index, input_index] = 1.0 / tau
                    c[output_index, state_index] = fit["coefficients_delta_K"][tau_index]
                    states.append(f"{input_name}__{output_name}__mode{tau_index}")
                    local_fit_rows.append({
                        "input": input_name,
                        "output": output_name,
                        "tau_s": tau,
                        "gain_delta_K": fit["coefficients_delta_K"][tau_index],
                        "relL2": fit["relL2"],
                    })
                    state_index += 1
            baselines[(input_name, float(parameter))] = response[0, :len(outputs)].tolist()
        local_models[float(parameter)] = {
            "A": a, "B": b, "C": c, "D": d,
            "states": states, "fits": local_fit_rows,
        }
    output_baselines: list[np.ndarray] = []
    for parameter in parameters:
        values = np.mean([
            np.asarray(baselines[(input_name, float(parameter))])
            for input_name in inputs
        ], axis=0)
        output_baselines.append(values)
    interpolator = PchipInterpolator(
        parameters, np.asarray(output_baselines), axis=0, extrapolate=True
    )
    return {
        "local_models": local_models,
        "parameters": parameters,
        "baseline": interpolator,
        "fit_rows": [row for model in local_models.values() for row in model["fits"]],
    }


def state_space_lpv(root: Path, schedule: tuple[np.ndarray, np.ndarray],
                    amplitudes: list[float], dt: float = 0.05) -> dict:
    info = read_data_info(root)
    inputs = info.get("inputNames", "").split()
    outputs = info.get("outputNames", "").split()
    parameters = np.asarray([float(x) for x in info.get("parameterValues", "").split()])
    identified = fit_local_state_space(root, parameters, inputs, outputs)
    schedule_time, schedule_value = schedule
    validation_time = np.arange(schedule_time[0], schedule_time[-1] + dt / 2, dt)
    local_parameters = identified["parameters"]
    local_models = identified["local_models"]
    a_local = np.stack([model["A"] for model in local_models.values()])
    b_local = np.stack([model["B"] for model in local_models.values()])
    c_local = np.stack([model["C"] for model in local_models.values()])
    d_local = np.stack([model["D"] for model in local_models.values()])

    def interpolate(matrix_stack, time_value):
        return PchipInterpolator(local_parameters, matrix_stack, axis=0, extrapolate=True)(
            np.interp(time_value, schedule_time, schedule_value)
        )

    prediction_delta = np.zeros((len(validation_time), len(outputs)))
    prediction_absolute = np.zeros_like(prediction_delta)
    state = np.zeros(a_local.shape[1])
    input_vector = np.asarray(amplitudes[:len(inputs)], dtype=float)
    schedule_p = np.interp(validation_time, schedule_time, schedule_value)
    for index, time_value in enumerate(validation_time):
        a_current = interpolate(a_local, time_value)
        b_current = interpolate(b_local, time_value)
        c_current = interpolate(c_local, time_value)
        d_current = interpolate(d_local, time_value)
        diagonal = np.diag(a_current).copy()
        discrete_a = np.diag(np.exp(diagonal * dt))
        denominator = np.where(np.abs(diagonal) > 1e-12, diagonal, 1.0 / dt)
        discrete_b = np.diag((np.exp(diagonal * dt) - 1.0) / denominator) @ b_current
        delta_output = c_current @ state + d_current @ input_vector
        baseline = identified["baseline"](schedule_p[index])
        prediction_delta[index] = delta_output
        prediction_absolute[index] = baseline + delta_output
        state = discrete_a @ state + discrete_b @ input_vector
    fit_rows = identified["fit_rows"]
    return {
        "model": "local diagonal state-space LPV; PCHIP A/B/C/D interpolation; exact ZOH discretization",
        "inputs": inputs,
        "outputs": outputs,
        "parameters": parameters.tolist(),
        "validation_time": validation_time.tolist(),
        "schedule_time": np.asarray(schedule_time).tolist(),
        "schedule_value": np.asarray(schedule_value).tolist(),
        "prediction": prediction_delta.tolist(),
        "prediction_absolute": prediction_absolute.tolist(),
        "schedule_p": schedule_p.tolist(),
        "state_names": local_models[float(parameters[0])]["states"],
        "fit_metrics": {
            "relL2_max": max(row["relL2"] for row in fit_rows),
            "relL2_mean": float(np.mean([row["relL2"] for row in fit_rows])),
            "n_channels": len(fit_rows),
        },
        "local_model_parameters": {
            str(parameter): {
                "A": model["A"].tolist(),
                "B": model["B"].tolist(),
                "C": model["C"].tolist(),
                "D": model["D"].tolist(),
                "states": model["states"],
            }
            for parameter, model in local_models.items()
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", required=True, type=Path)
    ap.add_argument("--aedt-file", required=True, type=Path)
    ap.add_argument("--schedule-dataset", required=True)
    ap.add_argument("--amplitudes", required=True,
                    help="comma-separated amplitudes in dataInfo input order")
    ap.add_argument("--method", choices=("state_space", "causal", "both"), default="both")
    ap.add_argument("--reference-map",
                    help="comma-separated AEDT dataset:output pairs for comparison")
    ap.add_argument("--deployable-rel-l2", type=float, default=0.05,
                    help="reference relL2_absolute must not exceed this to be deployable")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    try:
        from ..loaders.twin_builder_exports import read_datasets
    except ImportError:
        from loaders.twin_builder_exports import read_datasets  # type: ignore[no-redef]
    datasets = read_datasets(args.aedt_file)
    if args.schedule_dataset not in datasets:
        raise SystemExit(f"dataset {args.schedule_dataset} not found")
    schedule = (datasets[args.schedule_dataset]["time"], datasets[args.schedule_dataset]["value"])
    amplitudes = [float(value) for value in args.amplitudes.split(",")]
    if args.method in ("state_space", "both"):
        state_space_result = state_space_lpv(args.data_root, schedule, amplitudes)
    else:
        state_space_result = None
    if args.method in ("causal", "both"):
        causal_result = causal_lpv(args.data_root, schedule, amplitudes)
    else:
        causal_result = None
    result = {
        "method": args.method,
        "state_space_lpv": state_space_result,
        "causal_lpv": causal_result,
    }
    result = attach_lpv_uncertainty(result, args.data_root, amplitudes)
    if args.reference_map:
        references = {}
        for item in args.reference_map.split(","):
            dataset_name, output_name = item.strip().split(":", 1)
            references[output_name] = datasets[dataset_name]
        comparison = {}
        for method in ("state_space", "causal"):
            model_result = result.get(f"{method}_lpv")
            if not model_result:
                continue
            method_metrics = {}
            prediction_field = (
                "prediction_absolute" if method == "state_space" else "prediction"
            )
            for output_index, (output_name, reference) in enumerate(references.items()):
                reference_time = np.asarray(reference["time"])
                reference_value = np.asarray(reference["value"])
                model_time = np.asarray(model_result["validation_time"])
                prediction = np.asarray(model_result[prediction_field])[:, output_index]
                if method == "causal":
                    prediction = prediction + reference_value[0]
                interpolated = np.interp(reference_time, model_time, prediction)
                error = interpolated - reference_value
                method_metrics[output_name] = {
                    "relL2_absolute": float(np.linalg.norm(error) / np.linalg.norm(reference_value)),
                    "rmse_C": float(np.sqrt(np.mean(error ** 2))),
                    "max_abs_C": float(np.max(np.abs(error))),
                    "bias_C": float(np.mean(error)),
                }
            comparison[method] = method_metrics
        result["reference_comparison"] = comparison
    result = attach_lpv_deployability(result, args.deployable_rel_l2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_result(args.out, result)
    primary = result.get("state_space_lpv") or result.get("causal_lpv") or {}
    compact = {
        "method": args.method,
        "inputs": primary.get("inputs"),
        "outputs": primary.get("outputs"),
        "parameters": primary.get("parameters"),
        "steps": len(primary.get("validation_time", [])),
    }
    if result.get("reference_comparison"):
        compact["reference_comparison"] = result["reference_comparison"]
    compact.update({
        "selected_deployable": result["selected_deployable"],
        "deployable_basis": result["deployable_basis"],
        "deployable_threshold": result["deployable_threshold"],
    })
    loo = [
        item.get("max_relL2_delta")
        for model in (result.get("state_space_lpv"), result.get("causal_lpv"))
        if model
        for item in ((model.get("uncertainty") or {}).get("per_output") or {}).values()
        if item.get("max_relL2_delta") is not None
    ]
    compact["leave_one_out_relL2_max"] = max(loo) if loo else None
    print(json.dumps(compact, allow_nan=False))


if __name__ == "__main__":
    main()
