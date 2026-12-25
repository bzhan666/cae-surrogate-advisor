"""Shared helpers for the route fitters: parameters, subprocess, export."""
from __future__ import annotations

import json
import math
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

from . import cae_runtime
from .cae_runtime import combine_output, scripts_dir
from .scripts.result_contract import read_result

FITTERS: dict[str, tuple[str, str]] = {
    "A": ("route_a_lstsq.py", "affine_field_basis"),
    "B": ("route_b_pod_surrogate.py", "pod_rbf"),
    "E": ("route_e_smt.py", "scalar_response_surface"),
    "F": ("route_f_projection.py", "continuous_lti_state_space"),
    "dmd": ("route_c_dmd.py", "dmd_operator"),
}

LEGACY_FLAGS = {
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
    "deployable_rel_l2": "--deployable-rel-l2",
}

ALLOWED_PARAMS: dict[str, set[str]] = {
    "A": {"active_tolerance"},
    "B": {"rank", "ridge", "kernel", "rbf_degree", "length_scale"},
    "E": {"active_tolerance", "output_col", "deployable_rel_l2"},
    "F": {
        "method", "orders", "shift", "shifts", "steps", "horizon_factor",
        "horizon", "deployable_rel_l2", "ordering", "irka_tol", "irka_maxit",
        "irka_dense_limit", "irka_stage_factor", "irka_projection",
        "truth_budget_seconds", "truth_substeps",
    },
    "dmd": {"rank", "deployable_rel_l2"},
    "arx": {
        "csv", "sep", "time_col", "input_cols", "output_cols",
        "train_frac", "per_channel", "deployable_rel_l2",
    },
    "auto": set(LEGACY_FLAGS),
    "dynamic": set(LEGACY_FLAGS),
    "lti": set(LEGACY_FLAGS),
    "lpv": set(LEGACY_FLAGS),
}


def finite_json(value: Any) -> Any:
    """Replace non-finite floats so MCP/JSON payloads stay serializable."""
    if isinstance(value, dict):
        return {key: finite_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [finite_json(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def read_json_if_exists(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception:
        return {}
    return value if isinstance(value, dict) else {}


def read_result_if_exists(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        return read_result(path)
    except Exception:
        return {}


def int_param(params: dict, key: str, default: int) -> int:
    value = params.get(key, default)
    if isinstance(value, bool):
        raise ValueError(f"{key} must be an integer")
    if isinstance(value, int):
        return value
    try:
        return int(str(value).strip())
    except ValueError as exc:
        raise ValueError(f"{key} must be an integer") from exc


def float_param(params: dict, key: str, default: float) -> float:
    value = params.get(key, default)
    if isinstance(value, bool):
        raise ValueError(f"{key} must be a number")
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(str(value).strip())
    except ValueError as exc:
        raise ValueError(f"{key} must be a number") from exc


def bool_param(params: dict, key: str, default: bool) -> bool:
    value = params.get(key, default)
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ("1", "true", "yes", "on"):
        return True
    if text in ("0", "false", "no", "off", ""):
        return False
    raise ValueError(f"{key} must be a boolean")


def resolve_method(data_dir: Path, params: dict) -> str:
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


def check_params(route: str, method: str, params: dict) -> None:
    key = route if route in ("A", "B", "E", "F") else method
    allowed = set(ALLOWED_PARAMS[key])
    if route == "C":
        allowed.add("method")
    unknown = sorted(set(params) - allowed)
    if unknown:
        scope = f"Route {route}" + (f"/{method}" if route == "C" and method else "")
        raise ValueError(
            f"unknown parameter(s) for {scope}: {', '.join(unknown)}; "
            f"allowed: {', '.join(sorted(allowed))}"
        )


def missing_libraries(route: str, method: str) -> list[str]:
    if route == "B":
        required = ["numpy", "EZyRB", "torch"]
    elif route == "E":
        required = ["numpy", "SMT"]
    elif route == "F":
        required = ["numpy", "scipy"]
        if method in ("irka", "both"):
            required.append("pyMOR")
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


def fitter_params(
    raw: str, parsed: dict, strip_method: bool = True, extra: dict[str, Any] | None = None,
) -> str:
    """Parameter text for the fitter: the raw text unless it must be rebuilt.

    Rebuilt (as JSON) when ``method`` has to be stripped or ``extra`` keys
    (server-side defaults such as Route F's truth budget) have to be added.
    """
    extra = dict(extra or {})
    if (not strip_method or "method" not in parsed) and not extra:
        return raw
    remaining = {
        key: value for key, value in parsed.items() if not (strip_method and key == "method")
    }
    remaining.update(extra)
    return json.dumps(remaining, allow_nan=False) if remaining else ""


def fit_metrics(payload: dict) -> dict:
    metrics: dict[str, Any] = {}
    validation = payload.get("validation")
    if isinstance(validation, dict):
        # ``per_column`` / ``per_snapshot`` are bounded but still one row per
        # column or validation snapshot; fit_model.json keeps them, the MCP
        # payload only needs the aggregates and the named unresolved pairs.
        metrics["validation"] = {
            key: value for key, value in validation.items()
            if key not in ("per_column", "per_snapshot")
        }
    for key in (
        "spectral_radius", "stable", "library_vs_contract_rel_l2", "train_metrics",
        "projection", "order_scan", "official_comparison", "dead_inputs", "dead_outputs",
        "fom", "deployables", "deployable_vetoes",
    ):
        if key in payload:
            metrics[key] = payload[key]
    return metrics


def copy_deployables(model_dir: Path, package_dir: Path, names: list[str]) -> list[str]:
    """Copy fitter artifacts declared in ``deployables`` into the package."""
    target = package_dir / "model"
    target.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []
    for name in names:
        source = model_dir / name
        if not source.is_file():
            continue
        destination = target / Path(name).name
        shutil.copyfile(source, destination)
        copied.append(destination.name)
    return copied


def export_fit_result(
    model_json: Path, npz_path: Path, package_dir: Path,
    normalized_formats: str, timeout: int | None,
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
        return returncode, read_json_if_exists(export_json), combine_output(stdout, stderr)


def exported(exports: dict) -> bool:
    return any(
        isinstance(item, dict) and item.get("status") == "ok"
        for item in (exports or {}).values()
    )


def run_fitter(
    route: str,
    method: str,
    script: str,
    source: Path,
    params_text: str,
    fit_dir: Path,
    package_dir: Path,
    normalized_formats: str,
    timeout: int | None,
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
        payload = read_json_if_exists(fit_json)
        diagnostic = combine_output(stdout, stderr)
    if returncode != 0 or payload.get("status") != "ok":
        failure: dict[str, Any] = {
            "route": route,
            "method": method,
            "status": "error",
            "returncode": returncode,
            "model_type": payload.get("model_type"),
            "fit_dir": str(fit_dir),
            "report_tail": diagnostic[-4000:],
        }
        if payload.get("error"):
            failure["error"] = str(payload["error"])
        if isinstance(payload.get("details"), dict):
            failure["details"] = payload["details"]
        progress = read_json_if_exists(fit_dir / "progress.json")
        if progress:
            failure["progress"] = progress
            phase = progress.get("phase")
            if not failure.get("error") and returncode == 124 and phase:
                done, total = progress.get("samples_done"), progress.get("samples_total")
                substeps = progress.get("substeps")
                detail = f", {done}/{total} samples" if done is not None and total is not None else ""
                detail += f", {substeps} substeps" if substeps is not None else ""
                failure["error"] = (
                    f"killed in {phase} rollout{detail} after {timeout}s"
                    if timeout is not None
                    else f"killed in {phase} rollout{detail} while running"
                )
        missing = cae_runtime.missing_from_diagnostic(diagnostic)
        if missing:
            failure["error"] = "missing required libraries for this route"
            failure["missing_libraries"] = missing
            failure["install_commands"] = [
                cae_runtime.LIBRARY_SPECS[name]["install"]
                for name in missing if name in cae_runtime.LIBRARY_SPECS
            ]
        return failure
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
    model_payload = read_json_if_exists(model_path)
    deployable = model_payload.get("selected_deployable")
    result: dict[str, Any] = {
        "status": "ok",
        "model_type": payload.get("model_type") or model_payload.get("model_type"),
        "fit_dir": str(fit_dir),
        "package_dir": None,
        "exported": False,
        "deployable": deployable,
        "metrics": fit_metrics(payload),
        "exports": {},
        "returncode": 0,
        "report_tail": diagnostic[-4000:],
    }
    model_warnings = [str(item) for item in (model_payload.get("warnings") or []) if item]
    if model_warnings:
        result["warnings"] = model_warnings
    if model_payload.get("deployable_basis") is not None:
        result["deployable_basis"] = model_payload.get("deployable_basis")
        result["deployable_threshold"] = model_payload.get("deployable_threshold")
    if deployable is False:
        result["status"] = "not_deployable"
        result["export_skipped_reason"] = (
            "selected model is not deployable (unstable rollout, validation "
            "error above deployable_rel_l2, or no validation basis)"
        )
        return result
    export_rc, export_payload, export_tail = export_fit_result(
        model_path, npz_path, package_dir, normalized_formats, timeout,
    )
    exports = export_payload.get("exports") or {}
    result["exports"] = exports
    result["exported"] = export_rc == 0 and exported(exports)
    if result["exported"]:
        deployables = model_payload.get("deployables") or []
        if isinstance(deployables, list) and deployables:
            result["deployables"] = copy_deployables(
                model_path.parent, package_dir,
                [str(name) for name in deployables],
            )
    if package_dir.is_dir():
        result["package_dir"] = str(package_dir)
    result["report_tail"] = (diagnostic + "\n" + export_tail)[-4000:]
    if export_rc != 0:
        result["status"] = "error"
        result["returncode"] = export_rc
    return result
