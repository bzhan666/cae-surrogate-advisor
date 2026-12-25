"""Route A/B/C/E/F fitting entry point for the MCP server.

Every fitter runs as a subprocess so the MCP process never imports EZyRB,
PyDMD, SMT or pyMOR.  A successful fit is packaged immediately with the
portable exporter and the export summary is returned; Route F additionally
copies the fitter's Modelica block into the package.

One request contract (``_fit_request``) serves two execution modes:

- synchronous (default): the call blocks for up to ``timeout`` seconds;
- job (``wait=False``): the fit runs as a detached process under an explicit
  ``output`` directory and is read back through ``job_status``.  ``timeout=0``
  lifts the call-time limit, so a long Route F truth rollout is sized by
  ``truth_budget_seconds`` alone instead of by half of a tool-call timeout.
"""
from __future__ import annotations

import math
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

ROUTES = ("A", "B", "C", "D", "E", "F")
# Truth-rollout budget for fit jobs.  Mirrors the fitter's own default
# (route_f_projection._DEFAULT_TRUTH_BUDGET); the MCP process must not import
# that script, so the value is repeated here and a test keeps them equal.
DEFAULT_TRUTH_BUDGET = 900.0


def _truth_budget(timeout: int | None, parsed: dict, wait: bool) -> tuple[float, str]:
    """Resolve the full-order truth budget and the rule that produced it."""
    explicit = parsed.get("truth_budget_seconds")
    if explicit is not None:
        try:
            value = float(explicit)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "truth_budget_seconds must be a finite positive number"
            ) from exc
        if not math.isfinite(value) or value <= 0:
            raise ValueError("truth_budget_seconds must be a finite positive number")
        if timeout is not None and value >= timeout:
            raise ValueError(
                f"truth_budget_seconds={value:g} s leaves no room inside "
                f"timeout={timeout} s; run the fit as a job "
                "(wait=False, timeout=0, output=<job dir>) and size the "
                "rollout with truth_budget_seconds alone"
            )
        return value, "explicit_parameter"
    if wait:
        # The full-order truth rollout gets half of the call budget; the
        # remainder covers basis construction, IRKA and export.
        return 0.5 * float(timeout or 0), "half_of_timeout"
    return DEFAULT_TRUTH_BUDGET, "fixed_default"


def _layout(out_root: Path, route: str, method: str) -> tuple[Path, Path]:
    """Fit-result and package directories under ``out_root``."""
    label = method if route == "C" and method else route.lower()
    return out_root / f"route_{label}", out_root / f"surrogate_package_{label}"


def _fit_request(
    route: str,
    data_dir: str,
    params: str,
    output: str,
    export_formats: str,
    response_format: str,
    timeout: int,
    wait: bool,
) -> dict:
    """Validate a fit call and return its JSON-serializable request.

    Raises ``ValueError`` for every rejected input; the caller maps that to
    the validation-error channel.  No fitter or optional library is touched.
    """
    if not str(data_dir).strip():
        raise ValueError("data_dir must not be empty")
    source = Path(data_dir).expanduser()
    if not source.exists():
        raise ValueError(f"data_dir not found: {source}")
    timeout = int(timeout)
    if timeout < 0:
        raise ValueError("timeout must be 0 (no limit) or a positive number of seconds")
    if wait and timeout < 1:
        raise ValueError(
            "timeout must be at least 1 second for a synchronous fit; use "
            "wait=False with timeout=0 for a job without a call-time limit"
        )
    wait = bool(wait)
    normalized_formats = validate_export_formats(export_formats)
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
    truth_budget, truth_rule = _truth_budget(timeout if timeout else None, parsed, wait)
    ephemeral = not str(output).strip()
    if ephemeral and not wait:
        raise ValueError(
            "wait=False needs an explicit output directory for the job files, "
            "log and package"
        )
    out_root = None if ephemeral else Path(output).expanduser().resolve()
    fit_dir, package_dir = (
        _layout(out_root, route, method) if out_root is not None else (None, None)
    )
    return {
        "route": route,
        "method": method,
        "data_dir": str(source),
        "params": params,
        "parsed": parsed,
        "export_formats": normalized_formats,
        "response_format": response_format,
        "output": str(out_root) if out_root is not None else "",
        "ephemeral": ephemeral,
        "fit_dir": str(fit_dir) if fit_dir is not None else "",
        "package_dir": str(package_dir) if package_dir is not None else "",
        "timeout": timeout,
        "wait": wait,
        "truth_budget_seconds": truth_budget,
        "truth_budget_rule": truth_rule,
    }


def _execute_fit(request: dict) -> dict:
    """Run the fitter and the export for a validated request."""
    route = str(request["route"])
    method = str(request["method"])
    source = Path(request["data_dir"])
    parsed = request["parsed"]
    fit_dir = Path(request["fit_dir"])
    package_dir = Path(request["package_dir"])
    normalized_formats = str(request["export_formats"])
    timeout = int(request["timeout"]) or None
    ephemeral = bool(request["ephemeral"])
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
                # The budget is a request-level setting: half the call
                # timeout synchronously, the fixed default for a job.
                extra = {"truth_budget_seconds": request["truth_budget_seconds"]}
            result = run_fitter(
                route, method, script, source,
                fitter_params(
                    request["params"], parsed, strip_method=(route == "C"),
                    extra=extra,
                ),
                fit_dir, package_dir, normalized_formats, timeout,
            )
    except (ValueError, OSError) as exc:
        if ephemeral:
            shutil.rmtree(request["output"], ignore_errors=True)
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
    if route == "F":
        result["truth_budget_seconds"] = request["truth_budget_seconds"]
        result["truth_budget_rule"] = request["truth_budget_rule"]
    if result.get("status") == "error" and ephemeral:
        shutil.rmtree(request["output"], ignore_errors=True)
        result["fit_dir"] = None
        result["package_dir"] = None
        result["cleanup"] = "server"
    return result


def _present_fit(result: dict, response_format: str) -> dict:
    """Apply the compact/report contract to a finished fit result."""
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


def fit_surrogate(
    route: Literal["A", "B", "C", "D", "E", "F"],
    data_dir: str,
    params: str = "",
    output: str = "",
    export_formats: str = "onnx",
    response_format: Literal["compact", "report"] = "compact",
    timeout: int = 1800,
    wait: bool = True,
) -> dict:
    """Fit an open-source surrogate from finished simulation data.

    Route A/B/C/E/F run here (fitter subprocess + portable export).  Route D
    returns a deferral pointing at scaffold_training.  Without ``output``
    the fit is written to a temporary directory that is removed when the
    call fails; a successful fit is a deliverable and the caller owns its
    cleanup.

    ``wait=False`` runs the fit as a detached job under an explicit
    ``output`` directory (required) and returns immediately; poll it with
    ``job_status`` and stop it with ``cancel_training``.  ``timeout`` bounds
    the fitter subprocess: ``timeout=0`` removes that bound and is meant
    for jobs, where a client disconnect no longer loses the call.  Route F
    gives the full-order truth rollout half of ``timeout`` in a synchronous
    call, a fixed ``truth_budget_seconds`` default of 900 s in a job, or
    the explicit ``truth_budget_seconds`` parameter; the rule applied is
    reported as ``truth_budget_rule``.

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
    if route not in ROUTES:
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
    try:
        request = _fit_request(
            route, data_dir, params, output, export_formats,
            response_format, timeout, wait,
        )
    except ValueError as exc:
        return cae_runtime.cae_runtime_validation_error(str(exc))
    missing = missing_libraries(route, str(request["method"]))
    if missing:
        return cae_runtime.cae_runtime_validation_error(
            "missing required libraries for this route",
            missing_libraries=missing,
            install_commands=[LIBRARY_SPECS[name]["install"] for name in missing],
        )
    if not request["wait"]:
        from . import cae_fit_jobs

        return cae_fit_jobs.start_fit_job(request, str(request["output"]))
    if request["ephemeral"]:
        out_root = Path(tempfile.mkdtemp(prefix="cae_fit_"))
        fit_dir, package_dir = _layout(out_root, route, str(request["method"]))
        request.update({
            "output": str(out_root),
            "fit_dir": str(fit_dir),
            "package_dir": str(package_dir),
        })
    result = _execute_fit(request)
    return _present_fit(result, str(response_format))
