"""Route C Dynamic/LTI/LPV baseline dispatch through ``run_rom_case.py``.

This is the long-standing Dynamic/LTI/LPV path for Twin Builder packages,
reached only through ``fit_surrogate(route="C")``. It is a regular route
dispatcher, not a compatibility alias.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

from . import cae_runtime
from .cae_fit_common import (
    LEGACY_FLAGS,
    exported,
    float_param,
    int_param,
    read_json_if_exists,
    read_result_if_exists,
)
from .cae_runtime import combine_output, scripts_dir


def validate_amplitudes(value: str) -> str:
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


def route_c_args(params: dict) -> list[str]:
    args: list[str] = []
    for key, flag in LEGACY_FLAGS.items():
        if key not in params:
            continue
        if key in ("degree", "memory"):
            number = int_param(params, key, 0)
            if not 1 <= number <= 8:
                raise ValueError(f"{key} must be between 1 and 8")
            args.extend([flag, str(number)])
        elif key in ("alpha", "zero_tolerance"):
            magnitude = float_param(params, key, -1.0)
            if not math.isfinite(magnitude) or magnitude < 0:
                raise ValueError(f"{key} must be a finite non-negative number")
            args.extend([flag, repr(magnitude)])
        elif key == "deployable_rel_l2":
            threshold = float_param(params, key, -1.0)
            if not math.isfinite(threshold) or threshold <= 0:
                raise ValueError("deployable_rel_l2 must be a finite positive number")
            args.extend([flag, repr(threshold)])
        elif key == "amplitudes":
            args.extend([flag, validate_amplitudes(str(params[key]))])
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


def _lpv_hint(source: Path) -> dict:
    """Best-effort list of project files and schedule datasets for LPV."""
    aedt_files = sorted({
        path.resolve()
        for path in (source, *source.glob("*"), *source.glob("*/*"))
        if path.is_file() and path.suffix.lower() == ".aedt"
        and path.stat().st_size <= 64 * 1024 * 1024
    })
    datasets: dict[str, list[str]] = {}
    for path in aedt_files[:4]:
        try:
            from .scripts.loaders.twin_builder_exports import read_datasets

            datasets[str(path)] = sorted(read_datasets(path))
        except Exception as exc:  # the hint must never mask the real error
            datasets[str(path)] = [f"<unreadable: {exc}>"]
    return {
        "aedt_files": [str(path) for path in aedt_files],
        "schedule_datasets": datasets,
    }


def run_route_c(
    source: Path,
    method: str,
    params: dict,
    fit_dir: Path,
    package_dir: Path,
    normalized_formats: str,
    timeout: int | None,
) -> dict:
    """Run the Dynamic/LTI/LPV baseline through run_rom_case.py."""
    if method == "lpv":
        missing_parameters = [
            key for key in ("aedt_file", "schedule_dataset")
            if not str(params.get(key, "")).strip()
        ]
        if missing_parameters:
            return cae_runtime.cae_runtime_validation_error(
                "Route C/LPV needs "
                + " and ".join(f"{key}=..." for key in missing_parameters)
                + " (params: aedt_file=<project.aedt>;"
                  "schedule_dataset=<ProjectDataset name>;"
                  "amplitudes=<comma list>;lpv_method=state_space|causal|both)",
                missing_parameters=missing_parameters,
                next_step=(
                    "pass the Twin Builder project file and the schedule "
                    "dataset name listed in schedule_datasets"
                ),
                **_lpv_hint(source),
            )
    out_path = fit_dir / "route_c_result.json"
    args = [
        sys.executable, str(scripts_dir() / "run_rom_case.py"),
        "--root", str(source),
        "--package-type", method,
        "--out", str(out_path),
        "--timeout", str(int(timeout or 0)),
        "--export-dir", str(package_dir),
        "--export-formats", normalized_formats,
        *route_c_args(params),
    ]
    returncode, stdout, stderr = cae_runtime.cae_runtime_run(
        args, timeout=None if timeout is None else 2 * timeout + 60,
    )
    run_payload = read_result_if_exists(out_path.with_suffix(".run.json"))
    execution = run_payload.get("execution") or {}
    # run_rom_case.py always exits 0 so that its JSON summary reaches the
    # caller; the fitter's own status lives in the structured result.
    script_returncode = execution.get("returncode")
    export_payload = run_payload.get("export") or {}
    manifest_payload = read_result_if_exists(
        package_dir / "metadata" / "manifest.json"
    )
    exports = manifest_payload.get("exports") or {}
    validation = run_payload.get("validation")
    comparison = run_payload.get("official_comparison") or []
    compared = [row for row in comparison if row.get("status") == "compared"]
    missing = [row for row in comparison if row.get("status") != "compared"]
    metrics_payload = read_json_if_exists(package_dir / "validation" / "metrics.json")
    detail = manifest_payload.get("model_detail") or {}
    failed = returncode != 0 or script_returncode not in (None, 0)
    status = "error" if failed else "ok"
    if not failed and metrics_payload.get("selected_deployable") is False:
        status = "not_deployable"
    diagnostic = combine_output(stdout, stderr)
    official_status = (
        str(run_payload.get("official_comparison_status") or "missing")
        if run_payload.get("package_type") == "lti"
        else (
            "compared" if compared
            else "missing" if validation
            else "no_vendor_baseline"
        )
    )
    result: dict[str, Any] = {
        "route": "C",
        "method": method,
        "status": status,
        "model_type": detail.get("model_type") or manifest_payload.get("model_kind"),
        "fit_dir": str(fit_dir),
        "package_dir": str(package_dir) if package_dir.is_dir() else None,
        "exported": export_payload.get("returncode") == 0 and exported(exports),
        "deployable": metrics_payload.get("selected_deployable"),
        "deployable_basis": metrics_payload.get("deployable_basis"),
        "metrics": {
            "validation": validation,
            "official_comparison_status": official_status,
            "official_comparison_count": len(compared),
            "official_comparison_missing": len(missing),
        },
        "exports": exports,
        "returncode": script_returncode if isinstance(script_returncode, int) else returncode,
        "report_tail": diagnostic[-4000:],
    }
    if metrics_payload.get("deployable_basis") == "training_range_only":
        result["warnings"] = [(
            "no vendor reference was supplied: deployable only certifies that "
            "the schedule stays inside the sampled parameter range; "
            "interpolation accuracy is unverified (pass reference_map)"
        )]
    if status == "error":
        fitter_tail = str(execution.get("report_tail") or "").strip()
        if fitter_tail:
            result["report_tail"] = fitter_tail[-4000:] + "\n" + result["report_tail"]
        missing = cae_runtime.missing_from_diagnostic(result["report_tail"])
        if missing:
            result["error"] = "missing required libraries for this route"
            result["missing_libraries"] = missing
            result["install_commands"] = [
                cae_runtime.LIBRARY_SPECS[name]["install"]
                for name in missing if name in cae_runtime.LIBRARY_SPECS
            ]
        else:
            result["error"] = (
                f"Route C/{method} failed with return code "
                f"{result['returncode']}; see error_tail"
            )
    return result
