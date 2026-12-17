"""Route A/B/C/E fitting entry point for the MCP server.

Every fitter runs as a subprocess so the MCP process never imports EZyRB,
PyDMD, SMT or pyMOR.  A successful fit is packaged immediately with the
portable exporter and the export summary is returned.
"""
from __future__ import annotations

import json
import math
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Literal

import numpy as np

from . import cae_runtime
from .cae_runtime import (
    LIBRARY_SPECS,
    combine_output,
    compact,
    compact_exports,
    scripts_dir,
    validate_export_formats,
)
from .scripts.export_formats.contract import write_fit_result
from .scripts.result_contract import read_result
from .scripts.route_fits._dataset import parse_params
from .scripts.route_fits.fit_arx import load as load_arx_table

_FITTERS: dict[str, tuple[str, str]] = {
    "A": ("route_a_lstsq.py", "affine_field_basis"),
    "B": ("route_b_pod_surrogate.py", "pod_rbf"),
    "E": ("route_e_smt.py", "scalar_response_surface"),
    "dmd": ("route_c_dmd.py", "dmd_operator"),
}

_LEGACY_FLAGS = {
    "train": "--train",
    "validation": "--validation",
    "aedt_file": "--aedt-file",
    "schedule_dataset": "--schedule-dataset",
    "amplitudes": "--amplitudes",
    "degree": "--degree",
    "memory": "--memory",
    "model_selection": "--model-selection",
    "alpha": "--alpha",
    "lpv_method": "--lpv-method",
    "reference_map": "--reference-map",
    "zero_tolerance": "--zero-tolerance",
}

_ALLOWED_PARAMS: dict[str, set[str]] = {
    "A": {"active_tolerance"},
    "B": {"rank", "ridge", "length_scale"},
    "E": {"active_tolerance"},
    "dmd": {"rank", "deployable_rel_l2"},
    "arx": {
        "csv", "sep", "time_col", "input_cols", "output_cols",
        "train_frac", "per_channel", "deployable_rel_l2",
    },
    "auto": set(_LEGACY_FLAGS),
    "dynamic": set(_LEGACY_FLAGS),
    "lti": set(_LEGACY_FLAGS),
    "lpv": set(_LEGACY_FLAGS),
}


def _finite_json(value: Any) -> Any:
    """Replace non-finite floats so MCP/JSON payloads stay serializable."""
    if isinstance(value, dict):
        return {key: _finite_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_finite_json(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _read_json_if_exists(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception:
        return {}
    return value if isinstance(value, dict) else {}


def _read_result_if_exists(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        return read_result(path)
    except Exception:
        return {}


def _int_param(params: dict, key: str, default: int) -> int:
    value = params.get(key, default)
    if isinstance(value, bool):
        raise ValueError(f"{key} must be an integer")
    if isinstance(value, int):
        return value
    try:
        return int(str(value).strip())
    except ValueError as exc:
        raise ValueError(f"{key} must be an integer") from exc


def _float_param(params: dict, key: str, default: float) -> float:
    value = params.get(key, default)
    if isinstance(value, bool):
        raise ValueError(f"{key} must be a number")
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(str(value).strip())
    except ValueError as exc:
        raise ValueError(f"{key} must be a number") from exc


def _bool_param(params: dict, key: str, default: bool) -> bool:
    value = params.get(key, default)
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ("1", "true", "yes", "on"):
        return True
    if text in ("0", "false", "no", "off", ""):
        return False
    raise ValueError(f"{key} must be a boolean")


def _resolve_method(data_dir: Path, params: dict) -> str:
    method = str(params.get("method", "auto")).strip().lower()
    if method not in ("auto", "dmd", "arx", "dynamic", "lti", "lpv"):
        raise ValueError(
            f"invalid Route C method: {method!r}; "
            "must be auto/dmd/arx/dynamic/lti/lpv"
        )
    if method != "auto":
        return method
    if (data_dir / "train").is_dir() or any(
        (data_dir / name).is_file()
        for name in ("inputs.json", "samples.npz", "inputs.csv")
    ):
        return "dmd"
    return "auto"


def _check_params(route: str, method: str, params: dict) -> None:
    key = route if route in ("A", "B", "E") else method
    allowed = set(_ALLOWED_PARAMS[key])
    if route == "C":
        allowed.add("method")
    unknown = sorted(set(params) - allowed)
    if unknown:
        scope = f"Route {route}" + (f"/{method}" if route == "C" and method else "")
        raise ValueError(
            f"unknown parameter(s) for {scope}: {', '.join(unknown)}; "
            f"allowed: {', '.join(sorted(allowed))}"
        )


def _missing_libraries(route: str, method: str) -> list[str]:
    if route == "B":
        required = ["numpy", "EZyRB"]
    elif route == "E":
        required = ["numpy", "SMT"]
    elif method == "dmd":
        required = ["numpy", "PyDMD"]
    elif method == "arx":
        required = ["numpy"]
    elif method == "dynamic":
        required = ["numpy", "pandas", "scikit-learn"]
    elif method in ("lti", "lpv"):
        required = ["numpy", "scipy"]
    else:
        required = ["numpy"]
    return [name for name in required if not cae_runtime.installed(name)]


def _validate_amplitudes(value: str) -> str:
    items = [item.strip() for item in str(value).split(",")]
    if not 1 <= len(items) <= 16:
        raise ValueError("amplitudes must contain 1-16 comma-separated numbers")
    parsed: list[float] = []
    for item in items:
        try:
            number = float(item)
        except ValueError as exc:
            raise ValueError("each amplitude must be a finite number") from exc
        if not math.isfinite(number):
            raise ValueError("each amplitude must be a finite number")
        parsed.append(number)
    return ",".join(format(item, ".17g") for item in parsed)


def _legacy_args(params: dict) -> list[str]:
    args: list[str] = []
    for key, flag in _LEGACY_FLAGS.items():
        if key not in params:
            continue
        if key in ("degree", "memory"):
            number = _int_param(params, key, 0)
            if not 1 <= number <= 8:
                raise ValueError(f"{key} must be between 1 and 8")
            args.extend([flag, str(number)])
        elif key in ("alpha", "zero_tolerance"):
            magnitude = _float_param(params, key, -1.0)
            if not math.isfinite(magnitude) or magnitude < 0:
                raise ValueError(f"{key} must be a finite non-negative number")
            args.extend([flag, repr(magnitude)])
        elif key == "amplitudes":
            args.extend([flag, _validate_amplitudes(str(params[key]))])
        elif key == "model_selection":
            choice = str(params[key]).strip().lower()
            if choice not in ("auto", "fixed"):
                raise ValueError("model_selection must be auto or fixed")
            args.extend([flag, choice])
        elif key == "lpv_method":
            choice = str(params[key]).strip().lower()
            if choice not in ("state_space", "causal", "both"):
                raise ValueError("lpv_method must be state_space/causal/both")
            args.extend([flag, choice])
        else:
            args.extend([flag, str(params[key])])
    return args


def _fitter_params(raw: str, parsed: dict) -> str:
    if "method" not in parsed:
        return raw
    remaining = {key: value for key, value in parsed.items() if key != "method"}
    return json.dumps(remaining, allow_nan=False) if remaining else ""


def _fit_metrics(payload: dict) -> dict:
    metrics: dict[str, Any] = dict(payload.get("validation") or {})
    for key in (
        "spectral_radius", "stable", "library_vs_contract_rel_l2", "train_metrics",
    ):
        if key in payload:
            metrics[key] = payload[key]
    return metrics


def _export_fit_result(
    model_json: Path, npz_path: Path, package_dir: Path,
    normalized_formats: str, timeout: int,
) -> tuple[int, dict, str]:
    with tempfile.TemporaryDirectory(prefix="cae_fit_export_") as temp_dir:
        export_json = Path(temp_dir) / "export.json"
        args = [
            sys.executable, str(scripts_dir() / "export_surrogate_package.py"),
            "--fit-model", str(model_json), "--fit-npz", str(npz_path),
            "--output-dir", str(package_dir),
            "--export-formats", normalized_formats,
            "--json-out", str(export_json),
        ]
        returncode, stdout, stderr = cae_runtime.cae_runtime_run(args, timeout=timeout)
        return returncode, _read_json_if_exists(export_json), combine_output(stdout, stderr)


def _exported(exports: dict) -> bool:
    return any(
        isinstance(item, dict) and item.get("status") == "ok"
        for item in (exports or {}).values()
    )


def _run_fitter(
    route: str,
    method: str,
    script: str,
    source: Path,
    params_text: str,
    fit_dir: Path,
    package_dir: Path,
    normalized_formats: str,
    timeout: int,
) -> dict:
    """Run one route fitter and package its fit result."""
    fit_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cae_fit_run_") as temp_dir:
        fit_json = Path(temp_dir) / "fit.json"
        args = [
            sys.executable, str(scripts_dir() / "route_fits" / script),
            "--data-dir", str(source),
            "--output-dir", str(fit_dir),
            "--params", params_text,
            "--json-out", str(fit_json),
        ]
        returncode, stdout, stderr = cae_runtime.cae_runtime_run(args, timeout=timeout)
        payload = _read_json_if_exists(fit_json)
        diagnostic = combine_output(stdout, stderr)
    if returncode != 0 or payload.get("status") != "ok":
        return {
            "route": route,
            "method": method,
            "status": "error",
            "returncode": returncode,
            "model_type": payload.get("model_type"),
            "fit_dir": str(fit_dir),
            "report_tail": diagnostic[-4000:],
        }
    model_path = Path(str(payload.get("fit_model") or ""))
    npz_path = Path(str(payload.get("fit_npz") or ""))
    if not model_path.is_file() or not npz_path.is_file():
        return {
            "route": route,
            "method": method,
            "status": "error",
            "returncode": returncode,
            "model_type": payload.get("model_type"),
            "fit_dir": str(fit_dir),
            "error": "fitter did not produce the fit-result pair",
            "report_tail": diagnostic[-4000:],
        }
    model_payload = _read_json_if_exists(model_path)
    deployable = model_payload.get("selected_deployable")
    result: dict[str, Any] = {
        "status": "ok",
        "model_type": payload.get("model_type") or model_payload.get("model_type"),
        "fit_dir": str(fit_dir),
        "package_dir": None,
        "exported": False,
        "deployable": deployable,
        "metrics": _fit_metrics(payload),
        "exports": {},
        "returncode": 0,
        "report_tail": diagnostic[-4000:],
    }
    if deployable is False:
        result["export_skipped_reason"] = (
            "selected model is not deployable (unstable rollout or validation "
            "error above the route threshold)"
        )
        return result
    export_rc, export_payload, export_tail = _export_fit_result(
        model_path, npz_path, package_dir, normalized_formats, timeout,
    )
    exports = export_payload.get("exports") or {}
    result["exports"] = exports
    result["exported"] = export_rc == 0 and _exported(exports)
    if package_dir.is_dir():
        result["package_dir"] = str(package_dir)
    result["report_tail"] = (diagnostic + "\n" + export_tail)[-4000:]
    if export_rc != 0:
        result["status"] = "error"
        result["returncode"] = export_rc
    return result


def _run_legacy(
    source: Path,
    method: str,
    params: dict,
    fit_dir: Path,
    package_dir: Path,
    normalized_formats: str,
    timeout: int,
) -> dict:
    """Run the legacy Dynamic/LTI/LPV baseline through run_rom_case.py."""
    out_path = fit_dir / "legacy_result.json"
    args = [
        sys.executable, str(scripts_dir() / "run_rom_case.py"),
        "--root", str(source),
        "--package-type", method,
        "--out", str(out_path),
        "--timeout", str(timeout),
        "--export-dir", str(package_dir),
        "--export-formats", normalized_formats,
        *_legacy_args(params),
    ]
    returncode, stdout, stderr = cae_runtime.cae_runtime_run(
        args, timeout=2 * timeout + 60,
    )
    run_payload = _read_result_if_exists(out_path.with_suffix(".run.json"))
    export_payload = run_payload.get("export") or {}
    manifest_payload = _read_result_if_exists(
        package_dir / "metadata" / "manifest.json"
    )
    exports = manifest_payload.get("exports") or {}
    validation = run_payload.get("validation")
    comparison = run_payload.get("official_comparison") or []
    compared = [row for row in comparison if row.get("status") == "compared"]
    missing = [row for row in comparison if row.get("status") != "compared"]
    metrics_payload = _read_json_if_exists(package_dir / "validation" / "metrics.json")
    detail = manifest_payload.get("model_detail") or {}
    return {
        "route": "C",
        "method": method,
        "status": "ok" if returncode == 0 else "error",
        "model_type": detail.get("model_type") or manifest_payload.get("model_kind"),
        "fit_dir": str(fit_dir),
        "package_dir": str(package_dir) if package_dir.is_dir() else None,
        "exported": export_payload.get("returncode") == 0 and _exported(exports),
        "deployable": metrics_payload.get("selected_deployable"),
        "metrics": {
            "validation": validation,
            "official_comparison_status": (
                "compared" if compared
                else "missing" if validation
                else "no_vendor_baseline"
            ),
            "official_comparison_count": len(compared),
            "official_comparison_missing": len(missing),
        },
        "exports": exports,
        "returncode": returncode,
        "report_tail": combine_output(stdout, stderr)[-4000:],
    }


def fit_surrogate(
    route: Literal["A", "B", "C", "D", "E", "F"],
    data_dir: str,
    params: str = "",
    output: str = "",
    export_formats: str = "onnx",
    response_format: Literal["compact", "report"] = "compact",
    timeout: int = 1800,
) -> dict:
    """Fit an open-source surrogate from finished simulation data.

    Route A/B/C/E run here (fitter subprocess + portable export).  Route D
    returns a deferral pointing at plan_training; Route F needs a solver
    environment.  Without ``output`` the fit is written to a temporary
    directory that is removed when the call fails.
    """
    if route not in ("A", "B", "C", "D", "E", "F"):
        return cae_runtime.cae_runtime_validation_error(
            f"invalid route: {route!r}; must be A/B/C/D/E/F"
        )
    if route == "D":
        return {
            "route": route,
            "status": "unsupported",
            "reason": (
                "Route D neural-operator training is deferred to v0.17; "
                "use plan_training for the PhysicsNeMo recipe"
            ),
            "next": "plan_training",
        }
    if route == "F":
        return {
            "route": route,
            "status": "unsupported",
            "reason": "projection ROM needs a solver environment; use plan_training",
            "next": "plan_training",
        }
    if not str(data_dir).strip():
        return cae_runtime.cae_runtime_validation_error("data_dir must not be empty")
    source = Path(data_dir).expanduser()
    if not source.exists():
        return cae_runtime.cae_runtime_validation_error(
            f"data_dir not found: {source}"
        )
    if timeout < 1:
        return cae_runtime.cae_runtime_validation_error(
            "timeout must be at least 1 second"
        )
    try:
        normalized_formats = validate_export_formats(export_formats)
    except ValueError as exc:
        return cae_runtime.cae_runtime_validation_error(str(exc))
    try:
        parsed = parse_params(params)
        method = _resolve_method(source, parsed) if route == "C" else ""
        _check_params(route, method, parsed)
        if route == "C" and method in ("auto", "dynamic", "lti", "lpv"):
            _legacy_args(parsed)
    except ValueError as exc:
        return cae_runtime.cae_runtime_validation_error(str(exc))
    missing = _missing_libraries(route, method)
    if missing:
        return cae_runtime.cae_runtime_validation_error(
            "missing required libraries for this route",
            missing_libraries=missing,
            install_commands=[LIBRARY_SPECS[name]["install"] for name in missing],
        )

    ephemeral = not str(output).strip()
    if ephemeral:
        out_root = Path(tempfile.mkdtemp(prefix="cae_fit_"))
    else:
        out_root = Path(output).expanduser().resolve()
        out_root.mkdir(parents=True, exist_ok=True)
    label = method if route == "C" and method else route.lower()
    fit_dir = out_root / f"route_{label}"
    package_dir = out_root / f"surrogate_package_{label}"
    try:
        if route == "C" and method == "arx":
            result = _fit_arx(
                source, parsed, fit_dir, package_dir, normalized_formats, timeout,
            )
        elif route == "C" and method in ("auto", "dynamic", "lti", "lpv"):
            result = _run_legacy(
                source, method, parsed, fit_dir, package_dir,
                normalized_formats, timeout,
            )
        else:
            script, _ = _FITTERS[method if route == "C" else route]
            result = _run_fitter(
                route, method, script, source, _fitter_params(params, parsed),
                fit_dir, package_dir, normalized_formats, timeout,
            )
    except (ValueError, OSError) as exc:
        if ephemeral:
            shutil.rmtree(out_root, ignore_errors=True)
        return {
            "route": route,
            "method": method,
            "status": "error",
            "error": str(exc),
            "fit_dir": None if ephemeral else str(fit_dir),
        }
    result["route"] = route
    if route == "C":
        result["method"] = method
    result["data_dir"] = str(source)
    if ephemeral:
        result["ephemeral"] = True
    if result.get("status") == "error" and ephemeral:
        shutil.rmtree(out_root, ignore_errors=True)
        result["fit_dir"] = None
        result["package_dir"] = None
    if result.get("status") != "ok":
        tail = str(result.pop("report_tail", "") or "")
        if tail:
            if response_format == "compact":
                result["error_tail"] = tail
            else:
                result["report_tail"] = tail
    elif response_format == "compact":
        result.pop("report_tail", None)
    if response_format == "compact":
        result["exports"] = compact_exports(result.get("exports") or {})
        return compact(_finite_json(result))
    return _finite_json(result)


def _column_indices(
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


def _range_bound(ranges: dict, name: str, index: int) -> float:
    bounds = ranges.get(name) or [None, None]
    value = bounds[index] if index < len(bounds) else None
    if value is None:
        return math.nan
    try:
        number = float(value)
    except (TypeError, ValueError):
        return math.nan
    return number if math.isfinite(number) else math.nan


def _rollout_arx(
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
        _range_bound(input_ranges, name, 0) for name in input_names
    ], dtype=float)
    upper = np.array([
        _range_bound(input_ranges, name, 1) for name in input_names
    ], dtype=float)
    known = np.isfinite(lower) & np.isfinite(upper)
    outside = np.zeros(n_steps, dtype=bool)
    if known.any():
        outside = np.any(
            (values[:, known] < lower[known]) | (values[:, known] > upper[known]),
            axis=1,
        )
        for index in np.flatnonzero(known):
            values[:, index] = np.clip(values[:, index], lower[index], upper[index])
    applicability = {
        "status": "in_domain" if not np.any(outside) else "out_of_domain",
        "policy": "clamp_and_flag",
        "input_ranges": {
            name: [lower[index], upper[index]]
            for index, name in enumerate(input_names) if known[index]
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


def _arx_scenario(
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
        "relL2_max": rel_l2_max,
        "relL2_mean": rel_l2_mean,
        "relL2_per_channel": per_channel,
        "max_abs": max_abs,
        "complete": complete,
        "stable": stable,
        "deployable": bool(
            stable and complete and rel_l2_max is not None
            and rel_l2_max <= threshold
        ),
    }


def _fit_arx(
    source: Path,
    params: dict,
    fit_dir: Path,
    package_dir: Path,
    normalized_formats: str,
    timeout: int,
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
    time_col = _int_param(params, "time_col", 0)
    if not 0 <= time_col < n_columns:
        raise ValueError(f"time_col must be between 0 and {n_columns - 1}")
    if not str(params.get("output_cols", "") or "").strip():
        raise ValueError("output_cols is required for Route C/ARX")
    output_cols = _column_indices(
        params["output_cols"], header, "output_cols", n_columns,
    )
    input_spec = str(params.get("input_cols", "") or "").strip()
    if input_spec:
        input_cols = _column_indices(input_spec, header, "input_cols", n_columns)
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
    train_frac = _float_param(params, "train_frac", 0.5)
    if not 0.0 < train_frac < 1.0:
        raise ValueError("train_frac must be strictly between 0 and 1")
    per_channel = _bool_param(params, "per_channel", False)
    threshold = _float_param(params, "deployable_rel_l2", 0.05)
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
    payload = _read_json_if_exists(out_path)
    if returncode != 0 or not payload:
        return {
            "route": "C",
            "method": "arx",
            "status": "error",
            "returncode": returncode,
            "fit_dir": str(fit_dir),
            "report_tail": diagnostic[-4000:],
        }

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
    prediction, applicability = _rollout_arx(
        a, b, c, valid_u, train_y[-1], train_u[-1], input_names, input_ranges,
    )
    scenario = _arx_scenario(prediction, valid_y, a, threshold)
    scenario["applicability"] = applicability
    coefficients = np.zeros((n_out, n_out + n_in), dtype=float)
    coefficients[np.arange(n_out), np.arange(n_out)] = a
    coefficients[:, n_out:] = b
    model = _finite_json({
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
        result["export_skipped_reason"] = (
            "ARX rollout is unstable, non-finite, or above deployable_rel_l2"
        )
        return result
    export_rc, export_payload, export_tail = _export_fit_result(
        fit_dir / "fit_model.json", fit_dir / "fit_model.npz",
        package_dir, normalized_formats, timeout,
    )
    exports = export_payload.get("exports") or {}
    result["exports"] = exports
    result["exported"] = export_rc == 0 and _exported(exports)
    if package_dir.is_dir():
        result["package_dir"] = str(package_dir)
    result["report_tail"] = (diagnostic + "\n" + export_tail)[-4000:]
    if export_rc != 0:
        result["status"] = "error"
        result["returncode"] = export_rc
    return result
