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


def run_route_c(
    source: Path,
    method: str,
    params: dict,
    fit_dir: Path,
    package_dir: Path,
    normalized_formats: str,
    timeout: int,
) -> dict:
    """Run the Dynamic/LTI/LPV baseline through run_rom_case.py."""
    out_path = fit_dir / "route_c_result.json"
    args = [
        sys.executable, str(scripts_dir() / "run_rom_case.py"),
        "--root", str(source),
        "--package-type", method,
        "--out", str(out_path),
        "--timeout", str(timeout),
        "--export-dir", str(package_dir),
        "--export-formats", normalized_formats,
        *route_c_args(params),
    ]
    returncode, stdout, stderr = cae_runtime.cae_runtime_run(
        args, timeout=2 * timeout + 60,
    )
    run_payload = read_result_if_exists(out_path.with_suffix(".run.json"))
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
    status = "ok" if returncode == 0 else "error"
    if returncode == 0 and metrics_payload.get("selected_deployable") is False:
        status = "not_deployable"
    diagnostic = combine_output(stdout, stderr)
    result: dict[str, Any] = {
        "route": "C",
        "method": method,
        "status": status,
        "model_type": detail.get("model_type") or manifest_payload.get("model_kind"),
        "fit_dir": str(fit_dir),
        "package_dir": str(package_dir) if package_dir.is_dir() else None,
        "exported": export_payload.get("returncode") == 0 and exported(exports),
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
        "report_tail": diagnostic[-4000:],
    }
    if status == "error":
        missing = cae_runtime.missing_from_diagnostic(diagnostic)
        if missing:
            result["error"] = "missing required libraries for this route"
            result["missing_libraries"] = missing
            result["install_commands"] = [
                cae_runtime.LIBRARY_SPECS[name]["install"]
                for name in missing if name in cae_runtime.LIBRARY_SPECS
            ]
    return result
