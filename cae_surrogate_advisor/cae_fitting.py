"""Route A/B/C/E/F fitting entry point for the MCP server.

Every fitter runs as a subprocess so the MCP process never imports EZyRB,
PyDMD, SMT or pyMOR.  A successful fit is packaged immediately with the
portable exporter and the export summary is returned; Route F additionally
copies the fitter's Modelica block into the package.
"""
from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Any, Literal

from . import cae_runtime
from .cae_arx import fit_arx
from .cae_fit_common import (
    FITTERS,
    check_params,
    finite_json,
    fitter_params,
    missing_libraries,
    resolve_method,
    run_fitter,
)
from .cae_route_c import route_c_args, run_route_c
from .cae_runtime import (
    LIBRARY_SPECS,
    compact,
    compact_exports,
    validate_export_formats,
)
from .scripts.route_fits._dataset import parse_params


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

    Route A/B/C/E/F run here (fitter subprocess + portable export).  Route D
    returns a deferral pointing at scaffold_training.  Without ``output``
    the fit is written to a temporary directory that is removed when the
    call fails; a successful fit is a deliverable and the caller owns its
    cleanup.  Route F gives the full-order truth rollout half of ``timeout``
    unless ``truth_budget_seconds`` is passed explicitly.

    ``params`` is ``k=v;k=v`` (a JSON object or ``@file`` also works); the
    accepted keys per route:

    - A: ``active_tolerance``
    - B: ``rank, ridge, kernel, rbf_degree, length_scale``
    - E: ``active_tolerance, output_col, deployable_rel_l2``.  A table with several output
      columns requires ``output_col=<name or 0-based index>``: each column
      is one scalar response surface, so call once per column.  Without it
      the call fails with ``details.output_columns`` / ``fits_required``.
      ``deployable_rel_l2`` (default 0.05) gates the held-out validation
      error, or the exact hat-matrix leave-one-out error without a split.
    - F: ``method, orders, shift, shifts, steps, horizon, horizon_factor,
      deployable_rel_l2, ordering, irka_*, truth_budget_seconds,
      truth_substeps``
    - C: ``method=dmd|arx|dynamic|lti|lpv`` plus ``rank, deployable_rel_l2``
      (dmd); ``csv, sep, time_col, input_cols, output_cols, train_frac,
      per_channel`` (arx); or the ROM flags ``train, validation, aedt_file,
      schedule_dataset, amplitudes, degree, memory, model_selection, alpha,
      lpv_method, reference_map, zero_tolerance`` (dynamic/lti/lpv).

    Unknown keys are rejected before any fitter starts.
    """
    if route not in ("A", "B", "C", "D", "E", "F"):
        return cae_runtime.cae_runtime_validation_error(
            f"invalid route: {route!r}; must be A/B/C/D/E/F"
        )
    if route == "D":
        if not str(data_dir).strip():
            return cae_runtime.cae_runtime_validation_error("data_dir must not be empty")
        source = Path(data_dir).expanduser()
        if not source.exists():
            return cae_runtime.cae_runtime_validation_error(
                f"data_dir not found: {source}"
            )
        return {
            "route": route,
            "status": "deferred",
            "reason": (
                "Route D training runs as an asynchronous job; scaffold it "
                "with scaffold_training, then run_training and import_fit_result"
            ),
            "next": "scaffold_training",
            "data_dir": str(source.resolve()),
            "commands": {
                "mcp": {
                    "tool": "scaffold_training",
                    "arguments": {"data_dir": str(source.resolve())},
                }
            },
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
        method = resolve_method(source, parsed) if route == "C" else ""
        if route == "F":
            method = str(parsed.get("method", "krylov")).strip().lower()
            if method not in ("krylov", "irka", "both"):
                raise ValueError(
                    f"invalid Route F method: {method!r}; must be krylov/irka/both"
                )
        check_params(route, method, parsed)
        if route == "C" and method in ("auto", "dynamic", "lti", "lpv"):
            route_c_args(parsed)
    except ValueError as exc:
        return cae_runtime.cae_runtime_validation_error(str(exc))
    missing = missing_libraries(route, method)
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
            result = fit_arx(
                source, parsed, fit_dir, package_dir, normalized_formats, timeout,
            )
        elif route == "C" and method in ("auto", "dynamic", "lti", "lpv"):
            result = run_route_c(
                source, method, parsed, fit_dir, package_dir,
                normalized_formats, timeout,
            )
        else:
            script, _ = FITTERS[method if route == "C" else route]
            extra: dict[str, Any] | None = None
            if route == "F" and parsed.get("truth_budget_seconds") is None:
                # The full-order truth rollout gets half of the call budget;
                # the remainder covers basis construction, IRKA and export.
                extra = {"truth_budget_seconds": 0.5 * timeout}
            result = run_fitter(
                route, method, script, source,
                fitter_params(
                    params, parsed, strip_method=(route == "C"), extra=extra,
                ),
                fit_dir, package_dir, normalized_formats, timeout,
            )
    except (ValueError, OSError) as exc:
        if ephemeral:
            shutil.rmtree(out_root, ignore_errors=True)
        failure: dict[str, Any] = {
            "route": route,
            "method": method,
            "status": "error",
            "error": str(exc),
            "fit_dir": None if ephemeral else str(fit_dir),
        }
        if ephemeral:
            failure["ephemeral"] = True
            failure["cleanup"] = "server"
        return failure
    result["route"] = route
    if route in ("C", "F"):
        result["method"] = method
    result["data_dir"] = str(source)
    if ephemeral:
        result["ephemeral"] = True
        result["cleanup"] = "caller"
    if result.get("status") == "error" and ephemeral:
        shutil.rmtree(out_root, ignore_errors=True)
        result["fit_dir"] = None
        result["package_dir"] = None
        result["cleanup"] = "server"
    status = str(result.get("status"))
    model_warnings = [str(item) for item in result.get("warnings") or []]
    if status == "not_deployable":
        if response_format == "compact":
            result.pop("report_tail", None)
        result["warning"] = result.get("export_skipped_reason") or (
            "fit completed but the selected model is not deployable"
        )
        if model_warnings:
            result["warning"] += "; " + "; ".join(model_warnings)
    elif status != "ok":
        tail = str(result.pop("report_tail", "") or "")
        if tail:
            if response_format == "compact":
                result["error_tail"] = tail
            else:
                result["report_tail"] = tail
    elif model_warnings:
        if response_format == "compact":
            result.pop("report_tail", None)
        result["warning"] = "; ".join(model_warnings)
    elif response_format == "compact":
        result.pop("report_tail", None)
    if response_format == "compact":
        result["exports"] = compact_exports(result.get("exports") or {})
        return compact(finite_json(result))
    return finite_json(result)
