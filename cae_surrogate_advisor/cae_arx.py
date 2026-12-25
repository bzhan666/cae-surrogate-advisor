"""Route C/ARX: linear ARX fit from a CSV table, re-validated as NARX."""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

from . import cae_runtime
from .cae_fit_common import (
    bool_param,
    export_fit_result,
    exported,
    finite_json,
    float_param,
    int_param,
    read_json_if_exists,
)
from .cae_runtime import combine_output, scripts_dir
from .scripts.export_formats.contract import write_fit_result
from .scripts.route_fits.fit_arx import load as load_arx_table


def column_indices(
    spec: str, header: list[str], label: str, n_columns: int,
) -> list[int]:
    """Resolve comma-separated indices or header names into unique indices."""
    tokens = [item.strip() for item in str(spec).split(",") if item.strip()]
    if not tokens:
        raise ValueError(f"{label} must name at least one column")
    indices: list[int] = []
    for token in tokens:
        try:
            index = int(token)
        except ValueError:
            if token not in header:
                raise ValueError(
                    f"{label} column {token!r} is neither an index nor a header "
                    f"name; header: {header}"
                ) from None
            index = header.index(token)
        if not 0 <= index < n_columns:
            raise ValueError(
                f"{label} column {index} is out of range for {n_columns} columns"
            )
        if index in indices:
            raise ValueError(f"{label} repeats column {index}")
        indices.append(index)
    return indices


def range_bound(ranges: dict, name: str, index: int) -> float:
    bounds = ranges.get(name) or [None, None]
    value = bounds[index] if index < len(bounds) else None
    if value is None:
        return math.nan
    try:
        number = float(value)
    except (TypeError, ValueError):
        return math.nan
    return number if math.isfinite(number) else math.nan


def rollout_arx(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    inputs: np.ndarray,
    last_output: np.ndarray,
    last_input: np.ndarray,
    input_names: list[str],
    input_ranges: dict,
) -> tuple[np.ndarray, dict]:
    """Roll out y(t+1)=a*y(t)+b*u(t)+c, mirroring package inference."""
    values = np.asarray(inputs, dtype=float).copy()
    n_steps = values.shape[0]
    lower = np.array([
        range_bound(input_ranges, name, 0) for name in input_names
    ], dtype=float)
    upper = np.array([
        range_bound(input_ranges, name, 1) for name in input_names
    ], dtype=float)
    known = np.isfinite(lower) & np.isfinite(upper)
    outside = np.zeros(n_steps, dtype=bool)
    if known.any():
        outside = np.any(
            (values[:, known] < lower[known]) | (values[:, known] > upper[known]),
            axis=1,
        )
        for known_index in np.flatnonzero(known):
            values[:, known_index] = np.clip(
                values[:, known_index], lower[known_index], upper[known_index]
            )
    applicability = {
        "status": "in_domain" if not np.any(outside) else "out_of_domain",
        "policy": "clamp_and_flag",
        "input_ranges": {
            name: [lower[position], upper[position]]
            for position, name in enumerate(input_names) if known[position]
        },
        "outside_steps": int(np.sum(outside)),
        "outside_fraction": float(np.mean(outside)) if n_steps else 0.0,
    }
    history_output = np.asarray(last_output, dtype=float).reshape(-1).copy()
    history_input = np.asarray(last_input, dtype=float).reshape(-1).copy()
    prediction = np.zeros((n_steps, history_output.size), dtype=float)
    steps_done = 0
    for index in range(n_steps):
        value = a * history_output + b @ history_input + c
        if not np.isfinite(value).all() or np.max(np.abs(value)) > 1e8:
            break
        prediction[steps_done] = value
        steps_done += 1
        history_output = value
        history_input = values[index]
    return prediction[:steps_done], applicability


def arx_scenario(
    prediction: np.ndarray, truth: np.ndarray, a: np.ndarray, threshold: float,
) -> dict:
    """Score a held-out rollout column by column."""
    prediction = np.asarray(prediction, dtype=float)
    truth = np.asarray(truth, dtype=float)
    n_steps = min(prediction.shape[0], truth.shape[0])
    complete = bool(prediction.shape == truth.shape) and bool(
        np.isfinite(prediction).all()
    )
    per_channel: list[float | None] = []
    max_abs = 0.0
    for index in range(truth.shape[1]):
        column = prediction[:n_steps, index]
        reference = truth[:n_steps, index]
        finite = np.isfinite(column) & np.isfinite(reference)
        if not finite.any():
            per_channel.append(None)
            continue
        error = column[finite] - reference[finite]
        denominator = max(float(np.linalg.norm(reference[finite])), 1e-30)
        per_channel.append(float(np.linalg.norm(error) / denominator))
        if error.size:
            max_abs = max(max_abs, float(np.max(np.abs(error))))
    numeric = [item for item in per_channel if item is not None]
    rel_l2_max = max(numeric) if numeric else None
    rel_l2_mean = float(np.mean(numeric)) if numeric else None
    stable = bool(np.all(np.abs(np.asarray(a, dtype=float)) < 1.0))
    return {
        "max_rel_l2": rel_l2_max,
        "mean_rel_l2": rel_l2_mean,
        "rel_l2_per_channel": per_channel,
        "max_abs": max_abs,
        "complete": complete,
        "stable": stable,
        "deployable": bool(
            stable and complete and rel_l2_max is not None
            and rel_l2_max <= threshold
        ),
    }


def fit_arx(
    source: Path,
    params: dict,
    fit_dir: Path,
    package_dir: Path,
    normalized_formats: str,
    timeout: int | None,
) -> dict:
    """Fit Route C/ARX and re-validate it as a portable NARX package."""
    csv_value = str(params.get("csv", "") or "").strip()
    if csv_value:
        csv_path = Path(csv_value).expanduser()
        if not csv_path.is_absolute():
            csv_path = source / csv_path
    else:
        candidates = sorted(source.glob("*.csv"))
        if len(candidates) != 1:
            raise ValueError(
                "Route C/ARX needs exactly one CSV table; pass csv=<file> "
                f"(found {len(candidates)} in {source})"
            )
        csv_path = candidates[0]
    if not csv_path.is_file():
        raise ValueError(f"ARX csv not found: {csv_path}")
    sep = str(params.get("sep", ",") or ",")
    if len(sep) != 1:
        raise ValueError("sep must be a single character")
    header, data = load_arx_table(csv_path, sep)
    if data.ndim != 2 or data.shape[0] < 4 or data.shape[1] < 2:
        raise ValueError(
            "ARX table needs a header row and at least 4 rows x 2 columns"
        )
    n_columns = data.shape[1]
    time_col = int_param(params, "time_col", 0)
    if not 0 <= time_col < n_columns:
        raise ValueError(f"time_col must be between 0 and {n_columns - 1}")
    if not str(params.get("output_cols", "") or "").strip():
        raise ValueError("output_cols is required for Route C/ARX")
    output_cols = column_indices(
        params["output_cols"], header, "output_cols", n_columns,
    )
    input_spec = str(params.get("input_cols", "") or "").strip()
    if input_spec:
        input_cols = column_indices(input_spec, header, "input_cols", n_columns)
    else:
        input_cols = [
            index for index in range(n_columns)
            if index != time_col and index not in output_cols
        ]
        if not input_cols:
            raise ValueError("no input columns left; pass input_cols=")
    overlap = sorted(set(input_cols) & set(output_cols))
    if overlap:
        raise ValueError(f"input_cols and output_cols overlap: {overlap}")
    if time_col in output_cols or time_col in input_cols:
        raise ValueError("time_col must not be an input or output column")
    train_frac = float_param(params, "train_frac", 0.5)
    if not 0.0 < train_frac < 1.0:
        raise ValueError("train_frac must be strictly between 0 and 1")
    per_channel = bool_param(params, "per_channel", False)
    threshold = float_param(params, "deployable_rel_l2", 0.05)
    if not math.isfinite(threshold) or threshold <= 0:
        raise ValueError("deployable_rel_l2 must be a positive number")

    fit_dir.mkdir(parents=True, exist_ok=True)
    out_path = fit_dir / "arx_result.json"
    args = [
        sys.executable, str(scripts_dir() / "route_fits" / "fit_arx.py"),
        "--csv", str(csv_path),
        "--sep", sep,
        "--time-col", str(time_col),
        "--input-cols", ",".join(str(item) for item in input_cols),
        "--output-cols", ",".join(str(item) for item in output_cols),
        "--train-frac", repr(train_frac),
        "--out", str(out_path),
    ]
    if per_channel:
        args.append("--per-channel")
    returncode, stdout, stderr = cae_runtime.cae_runtime_run(args, timeout=timeout)
    diagnostic = combine_output(stdout, stderr)
    payload = read_json_if_exists(out_path)
    if returncode != 0 or not payload:
        failure: dict[str, Any] = {
            "route": "C",
            "method": "arx",
            "status": "error",
            "returncode": returncode,
            "fit_dir": str(fit_dir),
            "report_tail": diagnostic[-4000:],
        }
        missing = cae_runtime.missing_from_diagnostic(diagnostic)
        if missing:
            failure["error"] = "missing required libraries for this route"
            failure["missing_libraries"] = missing
            failure["install_commands"] = [
                cae_runtime.LIBRARY_SPECS[name]["install"]
                for name in missing if name in cae_runtime.LIBRARY_SPECS
            ]
        return failure

    a = np.asarray(payload.get("a_retention") or [], dtype=float).reshape(-1)
    b = np.asarray(payload.get("b_input_gain") or [], dtype=float)
    c = np.asarray(payload.get("c_offset") or [], dtype=float).reshape(-1)
    input_names = [str(name) for name in payload.get("input_columns") or []]
    output_names = [str(name) for name in payload.get("output_columns") or []]
    split = payload.get("sequential_split") or {}
    n_out, n_in = len(output_names), len(input_names)
    if (
        n_out < 1 or n_in < 1
        or a.size != n_out or c.size != n_out
        or b.shape != (n_out, n_in)
    ):
        raise ValueError("fit_arx returned inconsistent parameter shapes")
    n_train = int(split.get("train", 0))
    n_test = int(split.get("test", 0))
    if n_train < 2 or n_train + n_test > data.shape[0] or n_test < 1:
        raise ValueError("fit_arx returned an inconsistent sequential split")
    time_s = np.asarray(data[:, time_col], dtype=float)
    u = np.asarray(data[:, input_cols], dtype=float)
    y = np.asarray(data[:, output_cols], dtype=float)
    if not np.isfinite(time_s).all() or not np.isfinite(u).all() \
            or not np.isfinite(y).all():
        raise ValueError("ARX table contains non-finite values")
    steps = np.diff(time_s)
    if steps.size == 0 or not np.all(steps > 0):
        raise ValueError("time column must be strictly increasing")
    sample_period = float(np.median(steps))
    valid_u = u[n_train:n_train + n_test]
    valid_y = y[n_train:n_train + n_test]
    train_u, train_y = u[:n_train], y[:n_train]
    input_ranges = {
        name: [float(train_u[:, index].min()), float(train_u[:, index].max())]
        for index, name in enumerate(input_names)
    }
    output_ranges = {
        name: [float(train_y[:, index].min()), float(train_y[:, index].max())]
        for index, name in enumerate(output_names)
    }
    prediction, applicability = rollout_arx(
        a, b, c, valid_u, train_y[-1], train_u[-1], input_names, input_ranges,
    )
    scenario = arx_scenario(prediction, valid_y, a, threshold)
    scenario["applicability"] = applicability
    coefficients = np.zeros((n_out, n_out + n_in), dtype=float)
    coefficients[np.arange(n_out), np.arange(n_out)] = a
    coefficients[:, n_out:] = b
    model = finite_json({
        "model_type": "polynomial_narx",
        "input_names": input_names,
        "output_names": output_names,
        "degree": 1,
        "memory": 1,
        "mean": [0.0] * (n_out + n_in),
        "scale": [1.0] * (n_out + n_in),
        "coefficients": coefficients.tolist(),
        "intercept": c.tolist(),
        "input_ranges": input_ranges,
        "output_ranges": output_ranges,
        "sample_period": sample_period,
        "a_retention": a.tolist(),
        "b_input_gain": b.tolist(),
        "c_offset": c.tolist(),
        "tau_seconds": payload.get("tau_seconds"),
        "dc_gain": payload.get("dc_gain"),
        "sequential_split": split,
        "arx_test_metrics": {
            "relL2_mean": payload.get("test_relL2_mean"),
            "relL2_max": payload.get("test_relL2_max"),
            "per_channel": payload.get("test_relL2_per_channel"),
            "static_baseline_relL2_mean": payload.get("baseline_static_relL2_mean"),
        },
        "usage": (
            "First-order ARX surrogate; feed the last training output and "
            "input as initial history, then roll out with the exported "
            "coefficients (degree=1, memory=1)."
        ),
        "validation_source": "sequential_holdout",
        "n_snapshots": n_train,
        "n_validation": n_test,
        "validation": scenario,
        "selected_model": {
            "selected": "arx_per_channel" if per_channel else "arx_shared",
            "deployable": scenario["deployable"],
            "scenarios": {"held_out": scenario},
        },
        "selected_deployable": scenario["deployable"],
    })
    write_fit_result(
        model,
        {
            "mean": np.asarray(model["mean"], dtype=float),
            "scale": np.asarray(model["scale"], dtype=float),
            "coefficients": coefficients,
            "intercept": c,
        },
        fit_dir / "fit_model.json",
        fit_dir / "fit_model.npz",
    )
    result: dict[str, Any] = {
        "route": "C",
        "method": "arx",
        "status": "ok",
        "model_type": "polynomial_narx",
        "fit_dir": str(fit_dir),
        "package_dir": None,
        "exported": False,
        "deployable": scenario["deployable"],
        "metrics": {
            "validation": scenario,
            "arx_test_relL2_mean": payload.get("test_relL2_mean"),
            "arx_test_relL2_max": payload.get("test_relL2_max"),
            "static_baseline_relL2_mean": payload.get("baseline_static_relL2_mean"),
        },
        "exports": {},
        "returncode": 0,
        "report_tail": diagnostic[-4000:],
    }
    if not scenario["deployable"]:
        result["status"] = "not_deployable"
        result["export_skipped_reason"] = (
            "ARX rollout is unstable, non-finite, or above deployable_rel_l2"
        )
        return result
    export_rc, export_payload, export_tail = export_fit_result(
        fit_dir / "fit_model.json", fit_dir / "fit_model.npz",
        package_dir, normalized_formats, timeout,
    )
    exports = export_payload.get("exports") or {}
    result["exports"] = exports
    result["exported"] = export_rc == 0 and exported(exports)
    if package_dir.is_dir():
        result["package_dir"] = str(package_dir)
    result["report_tail"] = (diagnostic + "\n" + export_tail)[-4000:]
    if export_rc != 0:
        result["status"] = "error"
        result["returncode"] = export_rc
    return result
