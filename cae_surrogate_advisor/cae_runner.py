"""Unified Dynamic/LTI/LPV ROM execution runner for the MCP server."""
from __future__ import annotations

import math
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Literal

from . import cae_runtime
from .cae_runtime import combine_output, compact, scripts_dir
from .scripts.result_contract import read_result


def _validate_amplitudes(value: str) -> str:
    values = [item.strip() for item in value.split(",")]
    if not 1 <= len(values) <= 16:
        raise ValueError("amplitudes must contain 1-16 comma-separated numbers")
    try:
        parsed = [float(item) for item in values]
    except ValueError as exc:
        raise ValueError("each amplitude must be a finite number") from exc
    if not all(item == item and abs(item) != float("inf") for item in parsed):
        raise ValueError("each amplitude must be a finite number")
    return ",".join(format(item, ".17g") for item in parsed)


def _validate_export_formats(value: str) -> str:
    items = [item.strip().lower() for item in value.split(",") if item.strip()]
    if not items:
        raise ValueError("export_formats must name at least one format")
    supported = {"onnx", "torch", "fmu"}
    unknown = sorted(set(items) - supported)
    if unknown:
        raise ValueError(
            f"unsupported export format(s): {', '.join(unknown)}; "
            f"supported: {', '.join(sorted(supported))}"
        )
    return ",".join(dict.fromkeys(items))


def compute_ansys_rom(
    path: str,
    package_type: Literal["auto", "dynamic", "lti", "lpv"] = "auto",
    train: str = "",
    validation: str = "",
    aedt_file: str = "",
    schedule_dataset: str = "",
    amplitudes: str = "1,1,1",
    degree: int = 2,
    memory: int = 1,
    model_selection: Literal["auto", "fixed"] = "auto",
    alpha: float = 1e-6,
    zero_tolerance: float = 0.002,
    lpv_method: Literal["state_space", "causal", "both"] = "both",
    reference_map: str = "",
    export: bool = False,
    export_formats: str = "onnx",
    output: str = "",
    response_format: Literal["compact", "report"] = "compact",
    timeout: int = 1800,
) -> dict:
    """Auto-detect and compute a deterministic Dynamic/LTI/LPV ROM baseline."""
    source_path = Path(path).expanduser()
    if not source_path.exists():
        return cae_runtime.cae_runtime_validation_error(f"path not found: {source_path}")
    if package_type not in ("auto", "dynamic", "lti", "lpv"):
        return cae_runtime.cae_runtime_validation_error(
            f"invalid package_type: {package_type!r}; "
            "must be auto/dynamic/lti/lpv"
        )
    if export and not output:
        return cae_runtime.cae_runtime_validation_error(
            "export=True requires an explicit output path; refusing to write "
            "a deliverable package into the system temp directory"
        )
    if not 1 <= degree <= 8:
        return cae_runtime.cae_runtime_validation_error(
            "degree must be between 1 and 8"
        )
    if not 1 <= memory <= 8:
        return cae_runtime.cae_runtime_validation_error(
            "memory must be between 1 and 8"
        )
    if not math.isfinite(alpha) or alpha < 0:
        return cae_runtime.cae_runtime_validation_error(
            "alpha must be a finite non-negative number"
        )
    if not math.isfinite(zero_tolerance) or zero_tolerance < 0:
        return cae_runtime.cae_runtime_validation_error(
            "zero_tolerance must be a finite non-negative number"
        )
    if timeout < 1:
        return cae_runtime.cae_runtime_validation_error(
            "timeout must be at least 1 second"
        )
    try:
        normalized_amplitudes = _validate_amplitudes(amplitudes)
    except ValueError as exc:
        return cae_runtime.cae_runtime_validation_error(str(exc))
    try:
        normalized_formats = _validate_export_formats(export_formats)
    except ValueError as exc:
        return cae_runtime.cae_runtime_validation_error(str(exc))

    ephemeral_run = not output
    if not output:
        temp_dir = Path(tempfile.mkdtemp(prefix="cae_rom_"))
        output = str(temp_dir / f"{package_type}_result.json")
    output_path = Path(output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    args = [
        "--root", str(source_path),
        "--package-type", package_type,
        "--degree", str(degree),
        "--memory", str(memory),
        "--model-selection", model_selection,
        "--alpha", str(alpha),
        "--zero-tolerance", str(zero_tolerance),
        "--out", str(output_path),
    ]
    if train:
        args.extend(["--train", train])
    if validation:
        args.extend(["--validation", validation])
    if aedt_file:
        args.extend(["--aedt-file", aedt_file])
    if schedule_dataset:
        args.extend(["--schedule-dataset", schedule_dataset])
    if normalized_amplitudes:
        args.extend(["--amplitudes", normalized_amplitudes])
    if lpv_method:
        args.extend(["--lpv-method", lpv_method])
    if reference_map:
        args.extend(["--reference-map", reference_map])
    export_dir = ""
    if export:
        export_dir = str(output_path.parent / f"surrogate_package_{package_type}")
        args.extend(["--export-dir", export_dir])
        args.extend(["--export-formats", normalized_formats])

    runner = scripts_dir() / "run_rom_case.py"
    returncode, stdout, stderr = cae_runtime.cae_runtime_run(
        [sys.executable, str(runner), *args], timeout=timeout
    )
    run_payload_path = output_path.with_suffix(".run.json")
    try:
        run_payload = read_result(run_payload_path)
    except Exception:
        run_payload = {}
    execution = run_payload.get("execution") or {}
    compact_result = execution.get("compact")
    diagnostic = combine_output(stdout, stderr)
    comparison = run_payload.get("official_comparison") or []
    comparison_rows = [
        row for row in comparison if row.get("status") == "compared"
    ]
    comparison_missing = [
        row for row in comparison if row.get("status") != "compared"
    ]
    export_payload = run_payload.get("export") or {}
    export_root = export_payload.get("path") or export_dir or None
    exports_summary: dict = {}
    if export_root:
        manifest_path = Path(export_root) / "metadata" / "manifest.json"
    else:
        manifest_path = None
    if manifest_path is not None and manifest_path.is_file():
        try:
            exports_summary = read_result(manifest_path).get("exports") or {}
        except Exception:
            exports_summary = {}
    portable_candidate = (
        Path(export_root) / "model" / "selected_model.npz" if export_root else None
    )
    result = {
        "package_type": package_type,
        "returncode": returncode,
        "output_path": str(output_path) if output_path.exists() else None,
        "execution_path": str(run_payload_path) if run_payload_path.exists() else None,
        "compact": compact_result,
        "export_dir": export_dir or None,
        "portable_model": (
            str(portable_candidate)
            if portable_candidate is not None and portable_candidate.is_file()
            else None
        ),
        "official_comparison_count": len(comparison_rows),
        "official_comparison_missing": len(comparison_missing),
        "official_comparison_status": (
            "compared"
            if comparison_rows
            else "missing"
            if run_payload.get("validation")
            else "no_vendor_baseline"
        ),
        "exported": bool(export_payload.get("returncode") == 0),
        "exports": exports_summary,
        "report_tail": None if returncode == 0 else diagnostic[-3000:],
    }
    if ephemeral_run and returncode == 0 and run_payload_path.exists():
        shutil.rmtree(run_payload_path.parent, ignore_errors=True)
        result["output_path"] = None
        result["execution_path"] = None
    if response_format == "compact":
        if returncode == 0:
            result.pop("report_tail", None)
        else:
            result["error_tail"] = result.pop("report_tail", "")
        return compact(result)
    return result
