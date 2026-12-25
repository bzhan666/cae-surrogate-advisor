"""Compact MCP execution layer for the CAE Surrogate Advisor."""
from __future__ import annotations

import csv
import functools
import json
import platform
import re
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Literal

from . import __version__ as package_version
from . import cae_docker, cae_runtime
from . import cae_route_d as _route_d
from .cae_detection import TB_PACKAGE_KINDS
from .cae_detection import adapter_format as _adapter_format
from .cae_detection import detect as _detect
from .cae_discovery import check_discover_skill_version as _check_discover_skill_version
from .cae_fitting import fit_surrogate
from .cae_planning import plan_training_impl as _plan_training_impl
from .cae_route_specs import (
    ROUTE_ALTERNATIVE_PACKAGES,
    ROUTE_ARCHITECTURE,
    ROUTE_IMPLEMENTATION_RECIPES,
    ROUTE_LIBRARIES,
    ROUTE_LIBRARIES_DETAIL,
    ROUTE_PRIMARY_PACKAGES,
    ROUTE_REFERENCE_TUTORIALS,
    ROUTE_REQUIREMENTS,
    ROUTE_SPECS,
    RouteSpec,
)
from .cae_runtime import (
    LIBRARY_SPECS,
    route_feasibility,
    scripts_dir,
    validate_export_formats,
)
from .cae_runtime import combine_output as _combine_output
from .cae_runtime import compact as _compact
from .cae_runtime import library_status as _library_status
from .scripts.result_contract import read_result

SCRIPTS = scripts_dir()

__all__ = [
    "ROUTE_ALTERNATIVE_PACKAGES",
    "ROUTE_ARCHITECTURE",
    "ROUTE_IMPLEMENTATION_RECIPES",
    "ROUTE_LIBRARIES",
    "ROUTE_LIBRARIES_DETAIL",
    "ROUTE_PRIMARY_PACKAGES",
    "ROUTE_REFERENCE_TUTORIALS",
    "ROUTE_REQUIREMENTS",
    "ROUTE_SPECS",
    "RouteSpec",
]

__version__ = package_version
try:
    from mcp.server.fastmcp import FastMCP as _ServerClass  # type: ignore[attr-defined]
except ImportError:
    try:
        from mcp.server.mcpserver import MCPServer as _ServerClass
    except ImportError:
        _ServerClass = None

mcp = _ServerClass("cae-surrogate-advisor", version=__version__) if _ServerClass else None


def _route_d_tool(fn):
    """Adapt the job tools' plain dict contract (Route D training, Route F
    fits) to the MCP ToolError channel."""
    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> dict:
        result = fn(*args, **kwargs)
        if isinstance(result, dict) and result.get("error"):
            details = {
                key: value for key, value in result.items() if key != "error"
            }
            return cae_runtime.cae_runtime_validation_error(
                str(result["error"]), **details
            )
        return result
    return wrapper


scaffold_training = _route_d_tool(_route_d.scaffold_training)
run_training = _route_d_tool(_route_d.run_training)
job_status = _route_d_tool(_route_d.job_status)
import_fit_result = _route_d_tool(_route_d.import_fit_result)
cancel_training = _route_d_tool(_route_d.cancel_training)


# --------------------------------------------------------------------------
_GPU_PROBE_CACHE: dict[str, Any] = {}


def _probe_gpu() -> dict[str, Any] | None:
    """Probe torch/CUDA once per process; cached until the server restarts."""
    if "value" in _GPU_PROBE_CACHE:
        return _GPU_PROBE_CACHE["value"]
    probe = (
        "import importlib.util, json\n"
        "spec = importlib.util.find_spec('torch')\n"
        "if spec is None:\n"
        "    print(json.dumps({'status': 'missing'}))\n"
        "else:\n"
        "    import torch\n"
        "    cuda = bool(torch.cuda.is_available())\n"
        "    print(json.dumps({'status': 'ok', 'cuda': cuda, "
        "'device': (torch.cuda.get_device_name(0) if cuda else None), "
        "'vram_gb': (round(torch.cuda.get_device_properties(0).total_memory "
        "/ 1e9, 1) if cuda else None)}))\n"
    )
    returncode, stdout, stderr = cae_runtime.cae_runtime_run(
        [sys.executable, "-c", probe], timeout=120
    )
    parsed: dict[str, Any] = {}
    lines = [line for line in stdout.splitlines() if line.strip()]
    if lines:
        try:
            value = json.loads(lines[-1])
            if isinstance(value, dict):
                parsed = value
        except json.JSONDecodeError:
            parsed = {}
    gpu: dict[str, Any] | None
    if parsed.get("status") == "missing":
        gpu = None
    elif parsed.get("status") == "ok":
        gpu = {key: value for key, value in parsed.items() if key != "status"}
    else:
        # A failed probe is exactly the case worth retrying: timeouts and
        # killed subprocesses must not be cached until the server restarts.
        return {
            "error": cae_runtime.combine_output(stdout, stderr)[-1000:]
            or f"torch probe exited with {returncode}"
        }
    _GPU_PROBE_CACHE["value"] = gpu
    return gpu


def env_probe(
    response_format: Literal["compact", "report"] = "compact",
    check_discover: bool = False,
    refresh_docker: bool = False,
) -> dict:
    """Read-only Python/route/GPU availability probe.

    The GPU probe spawns one torch subprocess and is cached for the
    lifetime of this server process; restart the server after installing
    or removing torch to refresh it.  The Docker probe (CLI, daemon, local
    PhysicsNeMo images) is cached the same way unless it failed; pass
    ``refresh_docker=True`` after starting Docker Desktop or pulling an image.
    """
    result: dict[str, Any]
    libs = _library_status()
    routes = route_feasibility(refresh_docker=refresh_docker)

    gpu = _probe_gpu()

    solvers = {}
    for label, bins in {
        "openfoam": ["simpleFoam", "sonicFoam", "pimpleFoam"],
        "calculix": ["ccx"],
        "simcenter": ["simcenter"],
        "lsdyna": ["ls-dyna"],
    }.items():
        found = [b for b in bins if shutil.which(b)]
        if found:
            solvers[label] = found

    docker = cae_docker.docker_status(refresh=refresh_docker)
    docker_note = _docker_note(routes)

    result = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "libraries": libs,
        "route_feasibility": routes,
        "gpu": gpu,
        "solvers_on_path": solvers,
        "docker": docker,
        "docker_available": docker["status"] != "missing",
        "docker_daemon_reachable": bool(docker.get("daemon_reachable")),
        "docker_note": docker_note,
    }
    # Only check physicsnemo-discover version when explicitly requested (avoids network in default probe).
    if check_discover:
        discover_status = _check_discover_skill_version()
        if discover_status:
            result["physicsnemo_discover_skill"] = discover_status
    if response_format == "compact":
        missing = [name for name, status in result["libraries"].items()
                   if not status.get("installed")]
        gpu_compact = _compact(gpu) if isinstance(gpu, dict) else gpu
        execution_modes = {
            route: status["execution_mode"]
            for route, status in result["route_feasibility"].items()
            if "execution_mode" in status
        }
        compact = {
            "python": result["python"],
            "missing_libraries": missing,
            "install_commands": [
                LIBRARY_SPECS[name]["install"] for name in missing
            ],
            "routes_feasible": [route for route, status in result["route_feasibility"].items()
                                if status.get("feasible")],
            "gpu": gpu_compact,
            "solvers_on_path": result["solvers_on_path"],
            "docker_available": result["docker_available"],
            "docker_daemon_reachable": result["docker_daemon_reachable"],
            "docker": cae_docker.compact_status(docker),
            "execution_modes": execution_modes,
            "docker_note": docker_note,
            "physicsnemo_discover_skill": result.get("physicsnemo_discover_skill"),
        }
        return _compact(compact)
    return result


def _docker_note(routes: dict) -> str:
    """One sentence on what Docker changes for the routes that need it."""
    needing = [route for route, status in routes.items() if "docker" in status]
    if not needing:
        return "optional - G1 scripts run natively with numpy+scipy+pyvista"
    route = needing[0]
    status = routes[route]
    mode = status.get("execution_mode")
    image = status["docker"]["image"]
    if mode == "native":
        return (
            f"optional - route {route} runs natively; Docker image {image} "
            "is an alternative"
        )
    if mode == "docker":
        return (
            f"route {route} runs in Docker image {image}; the native "
            "PhysicsNeMo stack is not installed"
        )
    docker_status = status["docker"].get("status")
    if docker_status == "missing":
        why = "the docker CLI was not found on PATH"
    elif docker_status == "error":
        why = f"the docker daemon is not reachable ({status['docker'].get('error')})"
    elif status.get("feasible_via_docker"):
        missing = ", ".join(status.get("missing_min") or []) or "the native stack"
        return (
            f"route {route} has no ready mode here: {missing} missing and "
            f"Docker image {image} is not pulled - run "
            f"\"{status['docker'].get('pull_command')}\" then call "
            "run_training(runner='auto'), or pass runner='docker' to pull as "
            "part of the job"
        )
    else:
        why = f"docker status is {docker_status}"
    missing = ", ".join(status.get("missing_min") or []) or "the native stack"
    return (
        f"route {route} has no runnable mode here: {missing} missing and "
        f"{why}; install the native stack or Docker before run_training"
    )


# --------------------------------------------------------------------------
# tool 2: G0 audit
# --------------------------------------------------------------------------
def _audit_openfoam(path: Path) -> dict:
    info: dict[str, Any]
    ctl = path / "system" / "controlDict"
    info = {"kind": "openfoam_case", "path": str(path)}
    if ctl.exists():
        txt = ctl.read_text(encoding="utf-8-sig", errors="replace")
        for key in ("application", "endTime", "deltaT", "startTime"):
            m = re.search(rf"^\s*{key}\s+([^;]+);", txt, re.M)
            if m:
                info[key] = m.group(1).strip()
    times = [p for p in path.iterdir() if p.is_dir() and re.match(r"^[0-9.eE+-]+$", p.name)]
    info["stored_time_steps"] = len(times)
    if times:
        last = sorted(times, key=lambda p: float(p.name))[-1]
        info["last_time"] = last.name
        info["fields_last_step"] = sorted(p.name for p in last.iterdir() if p.is_file())
    info["verdict_hint"] = (
        "single transient case -> NO parametric surrogate possible (G1 = N/A). "
        "Route C (single-trajectory POD/DMD) is the only analysis that applies; "
        "for a parametric surrogate compute >= 20-50 cases."
        if len(times) > 1 and not (path.parent / "manifest.json").exists() else
        "see G1 gate"
    )
    return info


def _scalar_qoi_details(path: Path) -> dict:
    """Read design inputs and scalar outputs from per-sample JSON files."""
    param_files = (
        sorted(path.glob("*/params.json"))
        or sorted(path.glob("*/*/params.json"))
    )
    inputs: set[str] = set()
    outputs: set[str] = set()
    identifier_keys = {"id", "sample_id", "case_id", "index", "name"}
    for params_path in param_files[:64]:
        try:
            data = json.loads(params_path.read_text(encoding="utf-8-sig"))
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        if isinstance(data.get("inputs"), dict):
            inputs.update(str(key) for key in data["inputs"])
        if isinstance(data.get("outputs"), dict):
            outputs.update(str(key) for key in data["outputs"])
        for key, value in data.items():
            if key in ("inputs", "outputs") or str(key).lower() in identifier_keys:
                continue
            if isinstance(value, bool):
                continue
            if isinstance(value, (int, float)):
                inputs.add(str(key))
            elif (
                isinstance(value, dict)
                and value
                and all(
                    isinstance(item, (int, float))
                    and not isinstance(item, bool)
                    for item in value.values()
                )
            ):
                outputs.add(str(key))
        for qoi_path in sorted(params_path.parent.glob("*.json")):
            if qoi_path.name == "params.json":
                continue
            try:
                payload = json.loads(qoi_path.read_text(encoding="utf-8-sig"))
            except Exception:
                continue
            if isinstance(payload, dict):
                outputs.update(
                    str(key) for key, value in payload.items()
                    if isinstance(value, (int, float))
                    and not isinstance(value, bool)
                )
    return {
        "inputs": sorted(inputs)[:32],
        "outputs": sorted(outputs)[:32],
        "derived_outputs_required": bool(inputs) and not outputs,
    }


def _audit_state_space(path: Path, evidence: dict) -> dict:
    """Subprocess G0 audit for Route F inputs (keeps numpy out of the server)."""
    with tempfile.TemporaryDirectory(prefix="cae_state_space_") as tmp:
        result_path = Path(tmp) / "result.json"
        returncode, txt, stderr = cae_runtime.cae_runtime_run(
            [
                sys.executable, str(SCRIPTS / "state_space_audit.py"),
                "--source", str(path), "--json-out", str(result_path),
            ],
            timeout=900,
        )
        try:
            structured = read_result(result_path)
        except Exception:
            structured = {}
    out: dict[str, Any] = {"kind": "state_space_lti", "evidence": evidence}
    if returncode != 0 or structured.get("status") != "ok":
        out["returncode"] = returncode
        out["error"] = (
            structured.get("error")
            or _combine_output(txt, stderr)[-2000:]
            or "state-space audit produced no result"
        )
        out["verdict_hint"] = (
            "state-space input recognised but could not be audited; fix the "
            "reported error before Route F"
        )
        out["recommended_route"] = None
        return out
    out.update({
        key: value for key, value in structured.items()
        if key not in {"kind", "status", "schema_version"}
    })
    vendors = structured.get("vendor_roms") or []
    dead = structured.get("dead_inputs") or []
    dead_out = structured.get("dead_outputs") or []
    out["capabilities"] = {
        "state_space_projection": {
            "methods": ["krylov", "irka"],
            "order": structured.get("order"),
            "E_form": structured.get("E_form"),
            "E_invertible": structured.get("E_invertible"),
            "live_inputs": structured.get("live_inputs"),
            "live_outputs": structured.get("live_outputs"),
        },
        "vendor_baseline": {
            "available": bool(vendors),
            "models": [f"{item['name']} ({item['kind']}, {item['order']} states)" for item in vendors],
        },
    }
    out["verdict_hint"] = (
        f"first-order LTI system with {structured.get('order')} states; "
        f"projection ROM (Route F) is the open-source replacement for the "
        f"vendor Krylov/balanced-truncation ROM"
        + (f"; inputs {dead} are dead (zero B columns)" if dead else "")
        + (f"; outputs {dead_out} are dead (zero C and D rows)" if dead_out else "")
        + ("; a vendor ROM is available for comparison" if vendors else "")
    )
    out["recommended_route"] = "F"
    order = structured.get("order")
    orders = _route_f_orders(order if isinstance(order, int) else 0)
    out["recommended_model"] = (
        "pyMOR Krylov (rational interpolation, AKSA-like) or IRKA projection; "
        "accept only after FOM step-response validation"
    )
    out["next_step"] = (
        'fit_surrogate(route="F", data_dir=<this path>, '
        f'params="method=both;orders={orders};steps=600")'
    )
    out["next_step_note"] = (
        "method=both scans Krylov and IRKA and keeps the smallest deployable "
        "ROM; use method=krylov when IRKA runtime matters on very large "
        "systems (IRKA cost grows with the full order); for a large FOM run "
        "the fit as a job (output=<job dir>, wait=False, timeout=0) and poll "
        "job_status - the truth rollout is then sized by truth_budget_seconds "
        "instead of half of a tool-call timeout"
    )
    return out


def _route_f_orders(order: int) -> str:
    """Order ladder for the G0 next step, bounded by the full order."""
    if order <= 0:
        return "24,48,72,96"
    if order > 4096:
        return "24,48,72,96"
    ladder = [value for value in (2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048)
              if value < order]
    return ",".join(str(value) for value in (ladder or [2])[-4:])


def _audit_mesh_dir(path: Path, kind: str) -> dict:
    info: dict[str, Any]
    info = {"kind": kind, "path": str(path)}
    man = path / "manifest.json"
    if man.exists():
        try:
            data = json.loads(man.read_text(encoding="utf-8-sig"))
            rows = data["samples"] if isinstance(data, dict) else data
            splits: dict = {}
            for r in rows:
                splits[r.get("split", "?")] = splits.get(r.get("split", "?"), 0) + 1
            info["splits"] = splits
            info["n_cases"] = len(rows)
        except Exception as exc:
            info["manifest_error"] = str(exc)
    split_files: dict[str, int] = {}
    formats: set[str] = set()
    for split in ("train", "validation", "test"):
        d = path / split
        if d.is_dir():
            files = list(d.glob("*.vt*"))
            split_files[split] = len(files)
            formats.update(item.suffix.lower().lstrip(".") for item in files)
    top_level = list(path.glob("*.vt*"))
    formats.update(item.suffix.lower().lstrip(".") for item in top_level)
    if split_files:
        info["split_files"] = split_files
    param_files = (
        sorted(path.glob("*/params.json"))
        or sorted(path.glob("*/*/params.json"))
    )
    scalar_qoi = {
        "sources": [item.name for item in param_files[:8]],
        "n_cases": len(param_files),
        **_scalar_qoi_details(path),
    }
    info["capabilities"] = {
        "field_surfaces": {
            "formats": sorted(formats),
            "n_cases": (
                info.get("n_cases")
                if info.get("n_cases") is not None
                else (sum(split_files.values()) or len(top_level) or None)
            ),
        },
        "scalar_qoi": scalar_qoi,
    }
    info["next_step"] = ("write a config for linearity_check.py or "
                         "geometry_varying_linearity_check.py and call g1_linearity")
    return info


def _task_intent_hint(capabilities: dict) -> dict:
    field = capabilities.get("field_surfaces", {})
    scalar = capabilities.get("scalar_qoi", {})
    hint: dict[str, Any] = {}
    if (
        field.get("n_cases")
        and scalar.get("n_cases")
        and scalar.get("outputs")
    ):
        hint["task_intent_required"] = True
        hint["task_intent_options"] = ["field", "scalar", "both"]
        hint["task_intent_question"] = (
            "this dataset supports both a field surrogate and a scalar-QOI "
            "surrogate; which deliverable is required?"
        )
    return hint


def _g0_audit_impl(path: str) -> dict:
    """Auto-detect a CAE data package and audit it."""
    p = Path(path).expanduser()
    if not p.exists():
        return {"error": f"path not found: {p}"}
    try:
        kind, ev = _detect(p)
    except PermissionError as exc:
        return {"error": f"permission denied while detecting {p}: {exc}"}

    if kind == "openfoam_case":
        out = _audit_openfoam(p)
        out["evidence"] = ev
        return out
    if kind in ("mesh_dataset_manifest", "mesh_dataset_split_dirs", "mesh_files_dir"):
        out = _audit_mesh_dir(p, kind)
        out["evidence"] = ev
        out.update(_task_intent_hint(out.get("capabilities", {})))
        return out
    if kind in TB_PACKAGE_KINDS:
        rc, txt, stderr = cae_runtime.cae_runtime_run(
            [sys.executable, str(SCRIPTS / "g0_audit.py"),
                                "--dir", str(p)])
        return {
            "kind": kind,
            "evidence": ev,
            "returncode": rc,
            "report": _combine_output(txt, stderr)[-8000:],
        }
    if kind == "tfrecord_mgn_dataset":
        return _audit_tfrecord(p, ev)
    if kind == "state_space_lti":
        return _audit_state_space(p, ev)
    if kind == "format_adapter":
        rc, txt, _stderr = cae_runtime.cae_runtime_run([
            sys.executable,
            str(SCRIPTS / "format_adapters.py"),
            "--file", ev["file"],
            "--format", ev["format"],
        ])
        return {
            "kind": kind,
            "format": ev["format"],
            "evidence": ev,
            "returncode": rc,
            "report": _combine_output(txt, _stderr)[-8000:],
            "next_step": (
                "resolve the format adapter error first"
                if rc != 0
                else "export CGNS to VTU before G1"
                if ev["format"] == "cgns"
                else "use the audited arrays to assemble a model-ready dataset"
            ),
        }
    if kind == "simcenter_scalar_table":
        if p.is_file() and p.suffix.lower() in (".csv", ".tsv"):
            delimiter = "," if p.suffix.lower() == ".csv" else "\t"
            with p.open(encoding="utf-8-sig", newline="") as stream:
                rows = [
                    row for row in csv.reader(stream, delimiter=delimiter)
                    if any(cell.strip() for cell in row)
                ]
            header = rows[0] if rows else []
            return {
                "kind": kind,
                "evidence": ev,
                "tables": [{
                    "file": p.name,
                    "n_rows": max(len(rows) - 1, 0),
                    "n_columns": len(header),
                    "columns": header[:12],
                }],
                "next_step": "use scalar_linearity_check.py for the G1 gate",
            }
        files = [p] if p.is_file() else sorted(p.glob("*.data"))
        rep = []
        for f in files[:4]:
            lines = [
                text_line
                for text_line in f.read_text(
                    encoding="utf8", errors="replace"
                ).splitlines()
                if text_line.strip() and not text_line.strip().startswith("#")
            ]
            rep.append({"file": f.name, "n_rows": len(lines),
                        "first_row_cols": len(lines[0].split()) if lines else 0})
        return {"kind": kind, "evidence": ev, "tables": rep,
                "next_step": "use scalar_linearity_check.py for the G1 gate"}
    if kind == "single_mesh_file":
        try:
            import pyvista as pv
            g = pv.read(str(p))
            return {"kind": kind, "evidence": ev,
                    "n_points": g.n_points, "n_cells": g.n_cells,
                    "point_arrays": {
                        key: list(getattr(g.point_data[key], "shape", ()))
                        for key in g.point_data
                    },
                    "verdict_hint": "single file - no parametric variation"}
        except Exception as exc:
            return {"kind": kind, "evidence": ev, "read_error": str(exc)}
    if kind == "parametric_vtk_series":
        n_files = ev.get("n_files", "?")
        varying = ev.get("geometry_varying")
        counts = ev.get("sample_point_counts", [])
        hint = (
            "geometry-varying mesh; Route D (neural operator / MGN) recommended"
            if varying else
            "fixed mesh VTK series; Route A/B may be viable"
            if varying is False else
            "VTK series detected; mesh variation unknown"
        )
        return {
            "kind": kind,
            "n_files": n_files,
            "geometry_varying": varying,
            "sample_point_counts": counts,
            "capabilities": {
                "field_surfaces": {"formats": ["vtk"], "n_cases": n_files},
                "scalar_qoi": {"sources": [], "n_cases": 0},
            },
            "verdict_hint": hint,
            "recommended_route": "D" if varying else None,
            "recommended_model": "PhysicsNeMo MeshGraphNet (MGN) or BSMS-MGN" if varying else None,
        }
    if kind == "parametric_mesh_series":
        n_cases = ev.get("n_cases", "?")
        capabilities = {
            "field_surfaces": {
                "formats": ev.get("formats", []),
                "n_cases": n_cases,
            },
            "scalar_qoi": {
                "sources": ev.get("json_files", []),
                "n_cases": ev.get("n_json_cases", 0),
                **_scalar_qoi_details(p),
            },
        }
        out = {
            "kind": kind,
            "n_cases": n_cases,
            "sample_dirs": ev.get("sample_dirs", []),
            "formats": ev.get("formats", []),
            "capabilities": capabilities,
            "verdict_hint": (
                f"geometry-varying parametric mesh dataset ({n_cases} cases); "
                "Route D (neural operator) for field delivery, Route E/B for "
                "scalar QOI"
            ),
            "recommended_route": "D",
        }
        out.update(_task_intent_hint(capabilities))
        out["evidence"] = ev
        return out
    if kind == "tfrecord_mgn_dataset":
        return {
            "kind": kind,
            "meta": ev.get("meta"),
            "n_tfrecords": ev.get("n_tfrecords"),
            "verdict_hint": "TFRecord MGN dataset; Route D (neural operator) recommended",
            "recommended_route": "D",
        }
    if kind == "training_package":
        return {
            "kind": kind,
            "verdict_hint": (
                "existing training package; skill does not re-route; run its "
                "own preflight_check.py or train entrypoint"
            ),
            "recommended_route": None,
        }
    return {"kind": kind, "evidence": ev,
            "verdict_hint": "format not recognised - export to VTU/VTP/CSV "
                            "or add an adapter; the advisor stops here (G0)"}


def _audit_tfrecord(path: Path, evidence: dict) -> dict:
    """Record-level G0 audit for a MeshGraphNet-style TFRecord dataset."""
    shard: Path | None = path if path.is_file() else None
    if shard is None:
        for item in sorted(path.iterdir()):
            if item.is_file() and item.suffix.lower() in (".tfrecord", ".tfrec"):
                shard = item
                break
    out: dict[str, Any] = {
        "kind": "tfrecord_mgn_dataset",
        "evidence": evidence,
        "recommended_route": "D",
        "recommended_model": (
            "MeshGraphNet (message passing on the mesh graph); Transolver or "
            "DoMINO when the geometry varies or global attention is needed"
        ),
        "verdict_hint": (
            "transient mesh-graph snapshots; Route D trains a neural "
            "operator on the graph"
        ),
    }
    if shard is None:
        out["returncode"] = None
        out["error"] = "no .tfrecord shard found beside meta.json"
        out["recommended_route"] = None
        out["verdict_hint"] = (
            "TFRecord dataset layout recognised but no shard could be audited"
        )
        return out
    with tempfile.TemporaryDirectory(prefix="cae_tfrecord_") as tmp:
        result_path = Path(tmp) / "result.json"
        returncode, txt, stderr = cae_runtime.cae_runtime_run(
            [
                sys.executable, str(SCRIPTS / "format_adapters.py"),
                "--file", str(shard), "--format", "tfrecord",
                "--max-records", "1", "--json-out", str(result_path),
            ],
            timeout=600,
        )
        try:
            structured = read_result(result_path)
        except Exception:
            structured = {}
    out["shard"] = str(shard)
    out["returncode"] = returncode
    if returncode != 0:
        out["error"] = _combine_output(txt, stderr)[-2000:] or "tfrecord audit failed"
        out["report"] = out["error"]
        out["recommended_route"] = None
        out["verdict_hint"] = (
            "TFRecord dataset recognised but the record audit failed "
            "(tensorflow missing or a malformed shard); fix before Route D"
        )
        return out
    out["records_read"] = structured.get("records_read")
    out["fields"] = structured.get("fields")
    out["next_step"] = (
        'plan_training(<dataset dir>, route="AUTO", task_intent="field")'
    )
    return out


def g0_audit(
    path: str, response_format: Literal["compact", "report"] = "compact"
) -> dict:
    """Compact G0 package audit; report mode adds raw text."""
    result = _g0_audit_impl(path)
    if response_format == "report":
        if result.get("report"):
            result["report_tail"] = result["report"][-4000:]
        return result
    compact = _compact({key: value for key, value in result.items() if key != "report"})
    failed = bool(result.get("error") or result.get("returncode"))
    if failed and result.get("report"):
        compact["report_head"] = result["report"][:1800]
    return compact


# --------------------------------------------------------------------------
# tool 3: G1 linearity gate (runs the gate script as subprocess)
# --------------------------------------------------------------------------
def _has_response_surface_files(cfg: dict, cfg_path: Path) -> bool:
    root = Path(cfg.get("data_root", cfg_path.parent)).expanduser()
    if not root.is_absolute():
        root = (cfg_path.parent / root).resolve()
    inputs_file = root / cfg.get("inputs_file", "inputs.dat")
    outputs_file = root / cfg.get("outputs_file", "outputs.dat")
    return inputs_file.is_file() and outputs_file.is_file()


def g1_linearity(config: str, svd_max: int = 6, timeout: int = 3600,
                 output: str = "",
                 response_format: Literal["compact", "report"] = "compact") -> dict:
    """Run the cheapest linearity gate and return a compact verdict."""
    cfg_path = Path(config).expanduser()
    if not cfg_path.exists():
        return cae_runtime.cae_runtime_validation_error(f"config not found: {cfg_path}")

    # auto-detect script kind
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
    except Exception as exc:
        return cae_runtime.cae_runtime_validation_error(f"config not valid JSON: {exc}")
    pkg = str(cfg.get("package_type", "")).strip().lower()
    if pkg in ("static_rom", "response_surface"):
        if pkg == "response_surface" and not _has_response_surface_files(cfg, cfg_path):
            table_key = next(
                (key for key in ("file", "files") if cfg.get(key)), None
            )
            if table_key:
                return cae_runtime.cae_runtime_validation_error(
                    "config sets package_type='response_surface' but points at "
                    f"a CSV/TSV table via {table_key!r}; omit package_type so "
                    "the scalar G1 branch is selected, or provide "
                    "inputs.dat/outputs.dat for the response-surface branch"
                )
        script, kind = "g1_linearity.py", pkg
    elif "splits" in cfg:
        script, kind = "geometry_varying_linearity_check.py", "geometry_varying"
    elif "cases" in cfg or "manifest" in cfg:
        script, kind = "linearity_check.py", "fixed_mesh"
    elif "files" in cfg or "file" in cfg:
        script, kind = "scalar_linearity_check.py", "scalar"
    else:
        return cae_runtime.cae_runtime_validation_error(
            "config does not match fixed-mesh, geometry-varying, scalar, "
            "static_rom or response_surface G1 schemas"
        )

    script_path = SCRIPTS / script
    if not script_path.exists():
        return cae_runtime.cae_runtime_validation_error(f"script not found: {script_path}")

    if output:
        basis_path = Path(output).expanduser().resolve()
        basis_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        tmp_dir = tempfile.mkdtemp(prefix="cae_g1_")
        basis_path = Path(tmp_dir) / "basis.npz"

    result_temp = tempfile.TemporaryDirectory(prefix="cae_g1_result_")
    returncode = 1
    txt = ""
    g1_stderr = ""
    combined = ""
    structured = {}
    try:
        result_path = Path(result_temp.name) / "result.json"
        args = [
            sys.executable, str(script_path), "--config", str(cfg_path),
            "--out", str(basis_path),
        ]
        if kind not in ("scalar", "response_surface"):
            args += ["--svd-max", str(svd_max)]
        args += ["--json-out", str(result_path)]
        returncode, txt, g1_stderr = cae_runtime.cae_runtime_run(args, timeout=timeout)
        combined = _combine_output(txt, g1_stderr)
        try:
            structured = read_result(result_path)
        except Exception:
            structured = {}
    finally:
        result_temp.cleanup()
    if not output and (returncode != 0 or not structured):
        shutil.rmtree(tmp_dir, ignore_errors=True)

    verdict = structured.get("verdict")
    if returncode != 0:
        verdict = "ERROR"
    elif verdict is None:
        verdict = "ERROR"

    result = {
        "kind": kind,
        "script": script,
        "evaluation": structured.get("evaluation"),
        "returncode": returncode,
        "verdict": verdict,
        "max_test_relL2": structured.get("max_test_relL2"),
        "mean_test_relL2": structured.get("mean_test_relL2"),
        "baseline_mean": structured.get("baseline_mean"),
        "baseline_max": structured.get("baseline_max"),
        "design_rank": structured.get("design_rank"),
        "condition_number": structured.get("condition_number"),
        "basis_path": (
            structured.get("basis_path")
            if structured.get("basis_path") and Path(structured["basis_path"]).exists()
            else str(basis_path) if basis_path.exists() else None
        ),
        "result_schema_version": structured.get("schema_version"),
        "n_train": structured.get("n_train"),
        "n_test": structured.get("n_test"),
        "input_ranges": structured.get("input_ranges"),
        "match_distance_median": structured.get("match_distance_median"),
        "match_distance_max": structured.get("match_distance_max"),
        "match_distance_per_case": (
            structured.get("match_distance_per_case")
            if response_format == "report"
            else [
                row for row in structured.get("match_distance_per_case") or []
                if isinstance(row, dict) and row.get("exceeds_tolerance")
            ]
        ),
        "match_distance_exceeding": structured.get("match_distance_exceeding"),
        "match_distance_case_count": (
            len(structured["match_distance_per_case"])
            if isinstance(structured.get("match_distance_per_case"), list)
            else None
        ),
        "spectrum_rank_limited": structured.get("spectrum_rank_limited"),
        "spectrum_snapshots_used": structured.get("spectrum_snapshots_used"),
        "spectrum_modes_99": structured.get("spectrum_modes_99"),
        "spectrum_modes_999": structured.get("spectrum_modes_999"),
        "contaminated_by_matching_error":
            structured.get("contaminated_by_matching_error"),
        "report_tail": combined[-4000:] if response_format == "report" else None,
    }
    if response_format == "report":
        return result
    result = _compact(result)
    if combined and verdict in ("ERROR", None):
        result["report_head"] = (
            combined[:1800]
        )
    return result


# --------------------------------------------------------------------------
# tool 4: format conversion
# --------------------------------------------------------------------------
def convert_format(
    source: str,
    output: str | None = None,
    target_format: Literal["auto", "cgns", "tfrecord", "d3plot"] = "auto",
    max_records: int = 1,
    response_format: Literal["compact", "report"] = "compact",
) -> dict:
    """Audit or convert CGNS/TFRecord/d3plot."""
    source_path = Path(source).expanduser()
    if not source_path.exists():
        return cae_runtime.cae_runtime_validation_error(f"source not found: {source_path}")
    fa = SCRIPTS / "format_adapters.py"
    if not fa.exists():
        return cae_runtime.cae_runtime_validation_error(
            f"format_adapters.py not found at {fa}"
        )
    supported_formats = {"cgns", "tfrecord", "d3plot"}
    resolved_format = (
        _adapter_format(source_path)
        if target_format == "auto" else target_format.lower()
    )
    if resolved_format not in supported_formats:
        return cae_runtime.cae_runtime_validation_error(
            f"unsupported source format: {resolved_format or 'unknown'}",
            supported_formats=sorted(supported_formats),
        )
    args = [sys.executable, str(fa), "--file", str(source_path),
            "--format", resolved_format,
            "--max-records", str(max_records)]
    if output:
        output_path = Path(output).expanduser()
        suffix = output_path.suffix.lower()
        if suffix == ".vtu":
            if resolved_format != "cgns":
                return cae_runtime.cae_runtime_validation_error(
                    "VTU export is available only for CGNS input",
                    source_format=resolved_format,
                )
            args += ["--to-vtu", str(output_path)]
        elif suffix == ".npz":
            if resolved_format not in ("tfrecord", "d3plot"):
                return cae_runtime.cae_runtime_validation_error(
                    "NPZ export is available only for TFRecord or d3plot input",
                    source_format=resolved_format,
                )
            args += ["--to-npz", str(output_path)]
        else:
            return cae_runtime.cae_runtime_validation_error(
                f"unsupported output extension: {suffix or '<none>'}",
                supported_outputs=[".vtu", ".npz"],
            )
    temp_context: tempfile.TemporaryDirectory | None = None
    temp_context = tempfile.TemporaryDirectory(prefix="cae_format_")
    result_path = Path(temp_context.name) / "result.json"
    args += ["--json-out", str(result_path)]
    try:
        rc, txt, stderr = cae_runtime.cae_runtime_run(args, timeout=600)
        combined = _combine_output(txt, stderr)
        try:
            structured = read_result(result_path)
        except Exception:
            structured = {}
    finally:
        temp_context.cleanup()
    lines = [line for line in combined.splitlines() if line.strip()]
    report_lines = lines[-30:] if response_format == "report" or rc != 0 else lines[:8]
    result = {
        "source": str(source_path),
        "resolved_format": resolved_format,
        "output": str(Path(output).expanduser()) if output else None,
        "returncode": rc,
        "structured": structured,
        "report": "\n".join(report_lines),
    }
    if response_format == "report":
        return result
    if rc == 0:
        result.pop("report", None)
    return _compact(result)


# --------------------------------------------------------------------------
# registration
# --------------------------------------------------------------------------
def plan_training(
    g1_config: str,
    route: Literal["", "A", "B", "C", "D", "E", "F", "AUTO"] = "",
    goal: Literal["stress", "displacement", "both"] = "both",
    gpu: str = "",
    max_epochs: int = 300,
    training_entrypoint: str = "",
    response_format: Literal["compact", "report"] = "compact",
    task_intent: Literal["", "scalar", "field", "both"] = "",
    g1_verdict: Literal["", "EXACT", "NOT_LINEAR"] = "",
    dataset_kind: str = "",
    output_cols: str = "",
) -> dict:
    """Compact open-source route and implementation plan.

    Pass the verdict of g1_linearity as ``g1_verdict``: Route A (affine
    static ROM) is only eligible for EXACT data; without a verdict AUTO
    recommends the next candidate and says so.

    ``dataset_kind`` names a cae_detection layout kind explicitly when the
    heuristic does not recognise the layout (the result records
    ``detection_source: "parameter"``); ``output_cols`` lists the scalar
    output columns, comma separated, for Route E when the table header is
    not readable.
    """
    result = _plan_training_impl(g1_config, route, goal, gpu, max_epochs,
                                 training_entrypoint, task_intent, g1_verdict,
                                 dataset_kind, output_cols)
    if response_format == "report":
        return result
    if result.get("error"):
        return {
            "error": result["error"],
            "task_intent": result.get("task_intent", task_intent or "scalar"),
            "intent_assumed": result.get("intent_assumed", not task_intent),
            "auto_route_info": result.get("auto_route_info"),
        }
    availability = result.get("route_availability", {})
    return _compact({
        "route": result.get("route"),
        "auto_route_info": result.get("auto_route_info"),
        "task_intent": result.get("task_intent"),
        "intent_assumed": result.get("intent_assumed"),
        "intent_routing": result.get("intent_routing"),
        "g1_verdict": result.get("g1_verdict"),
        "goal": result.get("goal"),
        "goal_guidance": result.get("goal_guidance"),
        "architecture": result.get("architecture"),
        "primary_library": result.get("primary_library"),
        "data": result.get("data"),
        "commands": result.get("commands"),
        "executable": result.get("executable"),
        "reference_tutorials": result.get("reference_tutorials"),
        "gaps": result.get("gaps"),
        "missing_dependencies": availability.get("install_commands", []),
        "normalization": result.get("normalization"),
    })


# --------------------------------------------------------------------------
def export_surrogate(
    result: str,
    output: str,
    kind: Literal["auto", "static", "response_surface", "dynamic", "lti", "lpv"] = "auto",
    model_file: str = "",
    package_root: str = "",
    export_formats: str = "onnx",
    response_format: Literal["compact", "report"] = "compact",
    timeout: int = 1800,
) -> dict:
    """Export a finished fit result as a portable package with derived formats."""
    result_path = Path(result).expanduser()
    if not result_path.exists():
        return cae_runtime.cae_runtime_validation_error(f"result not found: {result_path}")
    if not str(output).strip():
        return cae_runtime.cae_runtime_validation_error(
            "output must name an explicit package directory"
        )
    if timeout < 1:
        return cae_runtime.cae_runtime_validation_error(
            "timeout must be at least 1 second"
        )
    try:
        normalized_formats = validate_export_formats(export_formats)
    except ValueError as exc:
        return cae_runtime.cae_runtime_validation_error(str(exc))
    output_path = Path(output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cae_export_") as temp_dir:
        result_json = Path(temp_dir) / "result.json"
        args = [
            sys.executable, str(SCRIPTS / "export_surrogate_package.py"),
            "--result", str(result_path), "--output-dir", str(output_path),
            "--kind", kind, "--export-formats", normalized_formats,
            "--json-out", str(result_json),
        ]
        if model_file:
            args.extend(["--model-file", str(Path(model_file).expanduser())])
        if package_root:
            args.extend(["--package-root", str(Path(package_root).expanduser())])
        returncode, stdout, stderr = cae_runtime.cae_runtime_run(args, timeout=timeout)
        try:
            structured = read_result(result_json)
        except Exception:
            structured = {}
    diagnostic = _combine_output(stdout, stderr)
    payload = {
        "kind": structured.get("kind", kind),
        "returncode": returncode,
        "output_dir": str(output_path),
        "exports": structured.get("exports") or {},
        "formats": structured.get("format"),
        "model_type": structured.get("model_type"),
        "steps": structured.get("steps"),
        "report_tail": diagnostic[-4000:] if response_format == "report" else None,
    }
    if response_format == "report":
        return payload
    payload["exports"] = cae_runtime.compact_exports(payload.get("exports") or {})
    if returncode == 0:
        payload.pop("report_tail", None)
    else:
        payload["error_tail"] = payload.pop("report_tail", "")
    return _compact(payload)


TOOLS = [
    env_probe, g0_audit, g1_linearity, convert_format,
    plan_training, scaffold_training, run_training, job_status,
    import_fit_result, cancel_training, fit_surrogate, export_surrogate,
]

if mcp is not None:
    for fn in TOOLS:
        mcp.tool()(fn)


def main() -> None:
    if mcp is None:
        print("mcp SDK not installed: pip install mcp", file=sys.stderr)
        raise SystemExit(1)
    mcp.run()


if __name__ == "__main__":
    main()
