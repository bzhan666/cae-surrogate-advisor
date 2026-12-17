"""Compact MCP execution layer for the CAE Surrogate Advisor."""
from __future__ import annotations

import csv
import importlib.util
import json
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Literal

HERE = Path(__file__).resolve().parent
script_candidates = [HERE.parent / "scripts", HERE / "scripts"]
SCRIPTS = next((path for path in script_candidates if path.is_dir()), script_candidates[0])
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from cae_detection import KIND_ROUTE_TABLE as _KIND_ROUTE_TABLE  # noqa: E402
from cae_detection import adapter_format as _adapter_format
from cae_detection import config_to_kind as _config_to_kind
from cae_detection import detect as _detect
from cae_route_specs import (  # noqa: E402
    ROUTE_ALTERNATIVE_PACKAGES,
    ROUTE_ARCHITECTURE,
    ROUTE_IMPLEMENTATION_RECIPES,
    ROUTE_LIBRARIES,
    ROUTE_LIBRARIES_DETAIL,
    ROUTE_PRIMARY_PACKAGES,
    ROUTE_REQUIREMENTS,
    ROUTE_SPECS,
    RouteSpec,
)
from result_contract import read_result  # noqa: E402

__all__ = [
    "ROUTE_ALTERNATIVE_PACKAGES",
    "ROUTE_ARCHITECTURE",
    "ROUTE_IMPLEMENTATION_RECIPES",
    "ROUTE_LIBRARIES",
    "ROUTE_LIBRARIES_DETAIL",
    "ROUTE_PRIMARY_PACKAGES",
    "ROUTE_REQUIREMENTS",
    "ROUTE_SPECS",
    "RouteSpec",
]

__version__ = "0.13.2"

try:
    from mcp.server.fastmcp import FastMCP as _ServerClass  # type: ignore[attr-defined]
except ImportError:
    try:
        from mcp.server.mcpserver import MCPServer as _ServerClass
    except ImportError:
        _ServerClass = None

try:
    from mcp.server.fastmcp.exceptions import ToolError
except ImportError:
    try:
        from mcp.server.mcpserver.exceptions import ToolError
    except ImportError:
        ToolError = None

mcp = _ServerClass("cae-surrogate-advisor") if _ServerClass else None


# --------------------------------------------------------------------------
# runtime helpers and library availability
# --------------------------------------------------------------------------
LIBRARY_SPECS = {
    "numpy": {
        "module": "numpy", "install": "pip install numpy",
        "role": "core (always required)",
    },
    "scipy": {
        "module": "scipy", "install": "pip install scipy",
        "role": "core (KDTree for geometry-varying G1)",
    },
    "pyvista": {
        "module": "pyvista", "install": "pip install pyvista",
        "role": "mesh reading for VTU/VTP/CGNS",
    },
    "EZyRB": {
        "module": "ezyrb", "install": "pip install ezyrb",
        "role": "Route B: POD + RBF/Kriging/MLP",
    },
    "pyMOR": {
        "module": "pymor", "install": "pip install pymor",
        "role": "Route F: projection ROM",
    },
    "PyDMD": {
        "module": "pydmd", "install": "pip install pydmd",
        "role": "Route C: DMD / Koopman family",
    },
    "OpenTURNS": {
        "module": "openturns", "install": "pip install openturns",
        "role": "Route B UQ: KL decomposition and PCE",
    },
    "SMT": {
        "module": "smt", "install": "pip install smt",
        "role": "Route E: kriging/RBF/PCE scalar surrogates",
    },
    "modred": {
        "module": "modred", "install": "pip install modred",
        "role": "Route F alternative",
    },
    "torch": {
        "module": "torch", "install": "pip install torch",
        "role": "Route D: neural operator runtime",
    },
    "PhysicsNeMo": {
        "module": "physicsnemo", "install": "pip install nvidia-physicsnemo",
        "role": "Route D: FNO/MGN/BSMS/Transolver neural operators",
    },
    "scikit-learn": {
        "module": "sklearn", "install": "pip install scikit-learn",
        "role": "Route E alternative: GPR and scalar regressors",
    },
    "pandas": {
        "module": "pandas", "install": "pip install pandas",
        "role": "Ansys Dynamic ROM CSV reader",
    },
    "XGBoost": {
        "module": "xgboost", "install": "pip install xgboost",
        "role": "Route E alternative: gradient-boosted scalar surrogate",
    },
    "tensorflow": {
        "module": "tensorflow", "install": "pip install tensorflow",
        "role": "TFRecord adapter",
    },
    "lasso-python": {
        "module": "lasso", "install": "pip install lasso-python",
        "role": "LS-DYNA d3plot adapter",
    },
    "mcp": {
        "module": "mcp", "install": "pip install mcp",
        "role": "this MCP server",
    },
}


def _installed(package: str) -> bool:
    spec = LIBRARY_SPECS[package]
    try:
        return importlib.util.find_spec(spec["module"]) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def _library_status() -> dict:
    out = {}
    for package, spec in LIBRARY_SPECS.items():
        out[package] = {
            "installed": _installed(package),
            "module": spec["module"],
            "install": spec["install"],
            "role": spec["role"],
        }
    return out


def _run(args: list[str], timeout: int = 3600) -> tuple[int, str, str]:
    """Run a local process and return (returncode, stdout, stderr)."""
    try:
        proc = subprocess.run(
            args,
            capture_output=True,
            text=True,
            timeout=timeout,
            encoding="utf-8",
            errors="replace",
        )
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout or ""
        stderr = exc.stderr or ""
        if isinstance(stdout, bytes):
            stdout = stdout.decode("utf-8", errors="replace")
        if isinstance(stderr, bytes):
            stderr = stderr.decode("utf-8", errors="replace")
        return 124, stdout, f"{stderr}\nERROR: command timed out after {timeout}s"
    except OSError as exc:
        return 127, "", f"ERROR: could not start analysis process: {exc}"
    return proc.returncode, proc.stdout, proc.stderr


def _compact(data: dict) -> dict:
    """Remove None values from a dict for compact output."""
    return {k: v for k, v in data.items() if v is not None}


def _combine_output(stdout: str, stderr: str) -> str:
    """Join non-empty stdout and stderr while preserving stream boundaries."""
    parts = [part.rstrip() for part in (stdout, stderr) if part and part.strip()]
    return "\n".join(parts)


def _validation_error(message: str, **details) -> dict:
    """Reject invalid MCP input with the SDK's tool-error channel."""
    payload = {"error": message, **details}
    if ToolError is not None:
        raise ToolError(json.dumps(payload, allow_nan=False))
    return payload


def route_feasibility() -> dict:
    """Which routes are possible given installed libraries."""
    out = {}
    for route, req in ROUTE_REQUIREMENTS.items():
        min_ok = all(_installed(lib) for lib in req["min"])
        opt_ok = all(_installed(lib) for lib in req["optimal"])
        missing = [lib for lib in req["min"] if not _installed(lib)]
        primary_packages = ROUTE_PRIMARY_PACKAGES[route]
        primary_missing = [
            package for package in primary_packages if not _installed(package)
        ]
        out[route] = {
            "feasible": min_ok,
            "optimal": opt_ok,
            "missing_min": missing,
            "install_commands": [
                LIBRARY_SPECS[name]["install"] for name in missing
            ],
            "primary_packages": primary_packages,
            "primary_installed": not primary_missing,
            "primary_missing": primary_missing,
            "primary_install_commands": [
                LIBRARY_SPECS[name]["install"] for name in primary_missing
            ],
            "alternatives": ROUTE_ALTERNATIVE_PACKAGES[route],
        }
    return out



def _auto_route(g1_config):
    feasibility = route_feasibility()
    raw_path = Path(g1_config).expanduser()
    discover_hint = '; consult references/PHYSICSNEMO_EXAMPLES.md or physicsnemo-discover skill for model pairing'

    if raw_path.is_dir() or (raw_path.is_file() and raw_path.suffix.lower() in ('.vtk', '.vtu', '.vtp')):
        kind, _ev = _detect(raw_path)
        entry: dict[str, Any] | None = _KIND_ROUTE_TABLE.get(kind)
        if entry:
            routes_for_kind = list(entry["routes"])
            route_reason = str(entry["reason"])
            if not entry['routes']:
                return {'route': None, 'reason': route_reason}
            for route in routes_for_kind:
                if feasibility[route]['feasible']:
                    reason = route_reason + discover_hint if route == 'D' else route_reason
                    return {'route': route, 'reason': reason}
            return {'route': None, 'reason': f'{kind} detected but no matching route is feasible'}

    cfg_path = _resolve_config(g1_config)
    if not cfg_path.exists():
        return {'route': None, 'reason': f'config not found: {g1_config}'}
    try:
        cfg = json.loads(cfg_path.read_text(encoding='utf8'))
    except Exception as exc:
        return {'route': None, 'reason': f'config not valid JSON: {exc}'}
    kind = _config_to_kind(cfg)
    entry = _KIND_ROUTE_TABLE.get(kind)
    if entry:
        routes_for_kind = list(entry["routes"])
        route_reason = str(entry["reason"])
        if not entry['routes']:
            return {'route': None, 'reason': route_reason}
        for route in routes_for_kind:
            if feasibility[route]['feasible']:
                reason = route_reason + discover_hint if route == 'D' else route_reason
                return {'route': route, 'reason': reason}
        return {'route': None, 'reason': f'{kind} detected but no matching route is feasible'}

    return {
        "route": None,
        "reason": (
            "cannot determine route from data layout; provide an explicit "
            "route or a G1 config for data-driven recommendation"
        ),
    }

# --------------------------------------------------------------------------
def env_probe(
    response_format: Literal["compact", "report"] = "compact",
    check_discover: bool = False,
) -> dict:
    """Read-only Python/route/GPU availability probe."""
    result: dict[str, Any]
    libs = _library_status()
    routes = route_feasibility()

    gpu = None
    spec = importlib.util.find_spec("torch")
    if spec:
        try:
            import torch
            gpu = {
                "cuda": torch.cuda.is_available(),
                "device": (
                    torch.cuda.get_device_name(0)
                    if torch.cuda.is_available() else None
                ),
                "vram_gb": (
                    round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
                    if torch.cuda.is_available() else None
                ),
            }
        except Exception as exc:
            gpu = {"error": str(exc)}

    solvers = {}
    for label, bins in {
        "openfoam": ["simpleFoam", "sonicFoam", "pimpleFoam"],
        "calculix": ["ccx"],
        "ansys": ["ansys", "runwb2"],
        "simcenter": ["simcenter"],
        "lsdyna": ["ls-dyna"],
    }.items():
        found = [b for b in bins if shutil.which(b)]
        if found:
            solvers[label] = found

    docker = bool(shutil.which("docker"))

    result = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "libraries": libs,
        "route_feasibility": routes,
        "gpu": gpu,
        "solvers_on_path": solvers,
        "docker_available": docker,
        "docker_note": "optional - G1 scripts run natively with numpy+scipy+pyvista",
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
            "physicsnemo_discover_skill": result.get("physicsnemo_discover_skill"),
        }
        return _compact(compact)
    return result


def _check_discover_skill_version() -> dict | None:
    """Check if the local physicsnemo-discover SKILL.md matches GitHub main."""
    skill_root = Path(HERE).parent.parent / "physicsnemo-discover"
    local_file = skill_root / "SKILL.md"
    if not local_file.exists():
        return None
    import hashlib as _hl
    local_hash = _hl.sha256(local_file.read_bytes()).hexdigest()
    try:
        import urllib.request
        url = "https://raw.githubusercontent.com/NVIDIA/physicsnemo/main/skills/physicsnemo-discover/SKILL.md"
        with urllib.request.urlopen(url, timeout=10) as resp:
            remote_data = resp.read()
        remote_hash = _hl.sha256(remote_data).hexdigest()
        if local_hash != remote_hash:
            return {
                "local_sha256": local_hash[:12],
                "remote_sha256": remote_hash[:12],
                "sync_needed": True,
                "message": (
                    "physicsnemo-discover SKILL.md differs from GitHub main; "
                    "sync from github.com/NVIDIA/physicsnemo/skills/"
                ),
            }
        return {"local_sha256": local_hash[:12], "sync_needed": False}
    except Exception:
        return {
            "local_sha256": local_hash[:12],
            "sync_needed": None,
            "message": (
                "could not reach GitHub to verify; manual check recommended"
            ),
        }


# --------------------------------------------------------------------------
# tool 2: G0 audit
# --------------------------------------------------------------------------
def _audit_openfoam(path: Path) -> dict:
    info: dict[str, Any]
    ctl = path / "system" / "controlDict"
    info = {"kind": "openfoam_case", "path": str(path)}
    if ctl.exists():
        txt = ctl.read_text(encoding="utf8", errors="replace")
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


def _audit_mesh_dir(path: Path, kind: str) -> dict:
    info: dict[str, Any]
    info = {"kind": kind, "path": str(path)}
    man = path / "manifest.json"
    if man.exists():
        try:
            data = json.loads(man.read_text(encoding="utf8"))
            rows = data["samples"] if isinstance(data, dict) else data
            splits: dict = {}
            for r in rows:
                splits[r.get("split", "?")] = splits.get(r.get("split", "?"), 0) + 1
            info["splits"] = splits
            info["n_cases"] = len(rows)
        except Exception as exc:
            info["manifest_error"] = str(exc)
    for split in ("train", "validation", "test"):
        d = path / split
        if d.is_dir():
            files = list(d.glob("*.vt*"))
            info.setdefault("split_files", {})[split] = len(files)
    info["next_step"] = ("write a config for linearity_check.py or "
                         "geometry_varying_linearity_check.py and call g1_linearity")
    return info


def _g0_audit_impl(path: str) -> dict:
    """Auto-detect a CAE data package and audit it."""
    p = Path(path).expanduser()
    if not p.exists():
        return {"error": f"path not found: {p}"}
    kind, ev = _detect(p)

    if kind == "openfoam_case":
        out = _audit_openfoam(p)
        out["evidence"] = ev
        return out
    if kind in ("mesh_dataset_manifest", "mesh_dataset_split_dirs", "mesh_files_dir"):
        out = _audit_mesh_dir(p, kind)
        out["evidence"] = ev
        return out
    if kind == "ansys_twin_builder":
        rc, txt, stderr = _run([sys.executable, str(SCRIPTS / "ansys_g0_audit.py"),
                                "--dir", str(p)])
        return {
            "kind": kind,
            "evidence": ev,
            "returncode": rc,
            "report": _combine_output(txt, stderr)[-8000:],
        }
    if kind == "format_adapter":
        rc, txt, _stderr = _run([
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
                "export CGNS to VTU before G1"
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
            "verdict_hint": hint,
            "recommended_route": "D" if varying else None,
            "recommended_model": "PhysicsNeMo MeshGraphNet (MGN) or BSMS-MGN" if varying else None,
        }
    if kind == "parametric_mesh_series":
        n_cases = ev.get("n_cases", "?")
        return {
            "kind": kind,
            "n_cases": n_cases,
            "sample_dirs": ev.get("sample_dirs", []),
            "formats": ev.get("formats", []),
            "verdict_hint": (
                f"geometry-varying parametric mesh dataset ({n_cases} cases); "
                "Route D (neural operator) recommended"
            ),
            "recommended_route": "D",
        }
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
def g1_linearity(config: str, svd_max: int = 6, timeout: int = 3600,
                 output: str = "",
                 response_format: Literal["compact", "report"] = "compact") -> dict:
    """Run the cheapest linearity gate and return a compact verdict."""
    cfg_path = Path(config).expanduser()
    if not cfg_path.exists():
        return _validation_error(f"config not found: {cfg_path}")

    # auto-detect script kind
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf8"))
    except Exception as exc:
        return _validation_error(f"config not valid JSON: {exc}")
    pkg = str(cfg.get("package_type", "")).strip().lower()
    if pkg in ("ansys_static_rom", "ansys_response_surface"):
        script, kind = "ansys_g1.py", pkg
    elif "splits" in cfg:
        script, kind = "geometry_varying_linearity_check.py", "geometry_varying"
    elif "cases" in cfg or "manifest" in cfg:
        script, kind = "linearity_check.py", "fixed_mesh"
    elif "files" in cfg or "file" in cfg:
        script, kind = "scalar_linearity_check.py", "scalar"
    else:
        return _validation_error(
            "config does not match fixed-mesh, geometry-varying, scalar, "
            "ansys_static_rom or ansys_response_surface G1 schemas"
        )

    script_path = SCRIPTS / script
    if not script_path.exists():
        return _validation_error(f"script not found: {script_path}")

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
        if kind not in ("scalar", "ansys_response_surface"):
            args += ["--svd-max", str(svd_max)]
        args += ["--json-out", str(result_path)]
        returncode, txt, g1_stderr = _run(args, timeout=timeout)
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
        return _validation_error(f"source not found: {source_path}")
    fa = SCRIPTS / "format_adapters.py"
    if not fa.exists():
        return _validation_error(f"format_adapters.py not found at {fa}")
    supported_formats = {"cgns", "tfrecord", "d3plot"}
    resolved_format = (
        _adapter_format(source_path)
        if target_format == "auto" else target_format.lower()
    )
    if resolved_format not in supported_formats:
        return _validation_error(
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
                return _validation_error(
                    "VTU export is available only for CGNS input",
                    source_format=resolved_format,
                )
            args += ["--to-vtu", str(output_path)]
        elif suffix == ".npz":
            if resolved_format not in ("tfrecord", "d3plot"):
                return _validation_error(
                    "NPZ export is available only for TFRecord or d3plot input",
                    source_format=resolved_format,
                )
            args += ["--to-npz", str(output_path)]
        else:
            return _validation_error(
                f"unsupported output extension: {suffix or '<none>'}",
                supported_outputs=[".vtu", ".npz"],
            )
    temp_context: tempfile.TemporaryDirectory | None = None
    temp_context = tempfile.TemporaryDirectory(prefix="cae_format_")
    result_path = Path(temp_context.name) / "result.json"
    args += ["--json-out", str(result_path)]
    try:
        rc, txt, stderr = _run(args, timeout=600)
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


def _resolve_config(config: str) -> Path:
    cfg_path = Path(config).expanduser()
    if not cfg_path.exists():
        cfg_path = SCRIPTS / "examples" / config
    return cfg_path.resolve()


def _resolve_data_root(cfg_path: Path, cfg: dict) -> Path:
    value = cfg.get("data_root")
    if not value:
        return cfg_path.parent
    root = Path(value).expanduser()
    if not root.is_absolute():
        root = cfg_path.parent / root
    return root.resolve() if root.exists() else cfg_path.parent


def _resolve_path(base: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def _count_numeric_rows(path: Path) -> int | None:
    if not path.exists() or not path.is_file():
        return None
    count = 0
    header_seen = False
    for line in path.read_text(encoding="utf8", errors="replace").splitlines():
        text = line.strip()
        if not text or text.startswith(("#", "//")):
            continue
        tokens = re.split(r"[\s,;]+", text)
        try:
            [float(value) for value in tokens if value]
        except ValueError:
            if not header_seen:
                header_seen = True
                continue
            return None
        header_seen = True
        count += 1
    return count


def _glob_case_files(root: Path, pattern: str) -> list[Path]:
    expanded = pattern.replace("{sid}", "*")
    path = Path(expanded)
    if path.is_absolute():
        search_root, relative = path.parent, path.name
    else:
        search_root, relative = root, expanded
    return [item for item in search_root.glob(relative) if item.is_file()]


def _manifest_rows(cfg_path: Path, cfg: dict) -> tuple[Path, list[dict]] | None:
    value = cfg.get("manifest")
    if not value:
        return None
    root = _resolve_data_root(cfg_path, cfg)
    manifest_path = _resolve_path(root, value)
    if not manifest_path.exists():
        return None
    data = json.loads(manifest_path.read_text(encoding="utf8"))
    rows = data.get("samples", data) if isinstance(data, dict) else data
    if not isinstance(rows, list):
        return None
    return root, [row for row in rows if isinstance(row, dict)]


def _count_training_samples(cfg_path: Path, cfg: dict) -> dict:
    pkg = str(cfg.get("package_type", "")).strip().lower()
    if pkg == "ansys_response_surface":
        root = _resolve_data_root(cfg_path, cfg)
        total = _count_numeric_rows(root / cfg.get("inputs_file", "inputs.dat"))
        tr = cfg.get("train_indices")
        va = cfg.get("validation_indices", cfg.get("test_indices"))
        if tr is not None:
            n_tr = len({int(i) for i in tr})
            n_va = len({int(i) for i in va}) if va is not None else (total - n_tr if total is not None else None)
            return {"n_train": n_tr, "n_test": n_va, "source": "ansys response surface explicit split"}
        return {"n_train": total, "n_test": None, "source": "ansys response surface (LOO over all design points)"}

    if pkg == "ansys_static_rom":
        root = _resolve_data_root(cfg_path, cfg)
        doe = root / "doe.csv"
        if not doe.is_file():
            for sub in sorted(root.glob("2_TwinBuilder_files/*")):
                if (sub / "doe.csv").is_file():
                    root = sub
                    doe = sub / "doe.csv"
                    break
        lines = (
            [line.strip() for line in doe.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
            if doe.is_file() else []
        )
        total = max(len(lines) - 1, 0) if lines else None
        tr = cfg.get("train_indices")
        va = cfg.get("validation_indices", cfg.get("test_indices"))
        if tr is not None:
            n_tr = len({int(i) for i in tr})
            n_va = len({int(i) for i in va}) if va is not None else (total - n_tr if total is not None else None)
            return {"n_train": n_tr, "n_test": n_va, "source": "ansys static rom explicit split"}
        if str(cfg.get("evaluation", "auto")).lower() != "loo":
            for rom_file in sorted(root.glob("roms/*.rom")):
                raw = rom_file.read_bytes()
                if len(raw) >= 12:
                    js = int.from_bytes(raw[4:8], "little")
                    chunk = raw[8:8 + js]
                    end = chunk.rfind(b"}")
                    if end >= 0:
                        try:
                            hdr = json.loads(chunk[:end + 1].decode("utf-8", errors="replace"))
                            learn = hdr.get("svdLearnSnapshots") or hdr.get("buildLearnSnapshots")
                            if isinstance(learn, list) and learn and total is not None:
                                n_tr = len({int(i) for i in learn})
                                return {
                                    "n_train": n_tr,
                                    "n_test": total - n_tr,
                                    "source": f"{rom_file.name} svdLearnSnapshots",
                                }
                        except Exception:
                            pass
        return {"n_train": total, "n_test": None, "source": "ansys static rom (LOO over all snapshots)"}

    if "files" in cfg:
        train_path = _resolve_path(cfg_path.parent, cfg["files"]["train"])
        validation_value = (
            cfg["files"].get("validation") or cfg["files"].get("test")
        )
        validation_path = (
            _resolve_path(cfg_path.parent, validation_value)
            if validation_value else None
        )
        return {
            "n_train": _count_numeric_rows(train_path),
            "n_test": _count_numeric_rows(validation_path) if validation_path else None,
            "source": "scalar table",
        }

    if "file" in cfg:
        table_path = _resolve_path(cfg_path.parent, cfg["file"])
        total = _count_numeric_rows(table_path)
        fraction = float(cfg.get("split", {}).get("train_fraction", 0.7))
        n_train = int(total * fraction) if total is not None else None
        return {
            "n_train": n_train,
            "n_test": total - (n_train or 0) if total is not None else None,
            "source": "single scalar table split",
        }

    manifest = _manifest_rows(cfg_path, cfg)
    if manifest:
        _, rows = manifest
        split_key = cfg.get("split_key", "split")
        counts: dict[str, int] = {}
        for row in rows:
            split = str(row.get(split_key, "unknown"))
            counts[split] = counts.get(split, 0) + 1
        return {
            "n_train": counts.get("train"),
            "n_test": counts.get("test", counts.get("validation")),
            "source": "manifest",
        }

    if "splits" in cfg:
        root = _resolve_data_root(cfg_path, cfg)

        def count_split(name: str) -> int | None:
            split = cfg["splits"].get(name)
            if not split:
                return None
            patterns = split.get("pattern") if isinstance(split, dict) else split
            if isinstance(patterns, str):
                patterns = [patterns]
            files = []
            for pattern in patterns or []:
                files.extend(_glob_case_files(root, pattern))
            return len({item.resolve() for item in files})

        return {
            "n_train": count_split("train"),
            "n_test": count_split("test") or count_split("validation"),
            "source": "split file patterns",
        }

    return {"n_train": None, "n_test": None, "source": "unknown"}


def _first_training_case(cfg_path: Path, cfg: dict) -> Path | None:
    root = _resolve_data_root(cfg_path, cfg)
    manifest = _manifest_rows(cfg_path, cfg)
    if manifest:
        _, rows = manifest
        split_key = cfg.get("split_key", "split")
        train_rows = [row for row in rows if row.get(split_key) == "train"]
        if train_rows:
            sample_id = train_rows[0].get("sample_id") or train_rows[0].get("id")
            pattern = cfg.get("cases", {}).get("pattern")
            if sample_id and pattern:
                return _resolve_path(root, pattern.format(sid=sample_id))

    split = cfg.get("splits", {}).get("train")
    if split:
        pattern = split.get("pattern") if isinstance(split, dict) else split
        if isinstance(pattern, str):
            files = _glob_case_files(root, pattern)
            return files[0] if files else None
    return None


def _count_input_parameters(cfg_path: Path, cfg: dict) -> int | None:
    pkg = str(cfg.get("package_type", "")).strip().lower()
    if pkg == "ansys_response_surface":
        root = _resolve_data_root(cfg_path, cfg)
        fi = root / cfg.get("inputs_file", "inputs.dat")
        if fi.is_file():
            for line in fi.read_text(encoding="utf-8-sig").splitlines():
                s = line.strip()
                if s and not s.startswith(("#", "//")):
                    delim = ";" if ";" in s else ("," if "," in s else None)
                    toks = [t.strip() for t in s.split(delim) if t.strip()] if delim else s.split()
                    return len(toks)
    if pkg == "ansys_static_rom":
        root = _resolve_data_root(cfg_path, cfg)
        doe = root / "doe.csv"
        if not doe.is_file():
            for sub in sorted(root.glob("2_TwinBuilder_files/*")):
                if (sub / "doe.csv").is_file():
                    doe = sub / "doe.csv"
                    break
        if doe.is_file():
            lines = [
                line.strip()
                for line in doe.read_text(encoding="utf-8-sig").splitlines()
                if line.strip()
            ]
            if len(lines) >= 2:
                row = [t.strip() for t in lines[1].split(";") if t.strip()]
                num_cols = 0
                for tok in row:
                    try:
                        float(tok)
                        num_cols += 1
                    except ValueError:
                        pass
                return num_cols or None

    if cfg.get("input_columns"):
        return len(cfg["input_columns"])

    inputs = cfg.get("inputs", {})
    keys = inputs.get("keys")
    if keys:
        return len(keys)

    if inputs.get("type") == "loads_json" and inputs.get("key"):
        case_path = _first_training_case(cfg_path, cfg)
        if case_path and case_path.exists():
            loads_path = case_path.parent / "loads.json"
            if loads_path.exists():
                data = json.loads(loads_path.read_text(encoding="utf8"))
                value = data.get(inputs["key"])
                if value is not None:
                    return len(value) if hasattr(value, "__len__") else 1
    return None


def _loss_design(route: str, goal: str) -> dict:
    if route == "D":
        return {
            "type": "per_case_physical_relative_error",
            "formula": "0.5 * (||dU||²/||U||² + ||dS||²/||S||²)",
            "rationale": "cross-case magnitude variation makes pooled z-score "
                         "MSE unreliable",
        }
    if route == "B":
        return {
            "type": "reduced_coefficient_regression",
            "formula": "normalized coefficient MSE or per-mode relative error",
            "rationale": "the field reconstruction is linear after POD, so "
                         "the regression loss belongs on the coefficients",
        }
    if route == "C":
        return {
            "type": "trajectory_reconstruction_error",
            "formula": "per-scenario relative L2 over the full time history",
            "rationale": "pointwise fit can hide phase drift and unstable rollout",
        }
    if route == "E":
        return {
            "type": "scalar_relative_and_absolute_error",
            "formula": "relative L2 plus absolute error for zero/near-zero outputs",
            "rationale": "relative error is undefined or noisy near zero",
        }
    if route == "F":
        return {
            "type": "projection_and_full_field_error",
            "formula": "projection residual plus held-out full-field relative L2",
            "rationale": "a small projection residual must still be checked "
                         "after reconstruction",
        }
    return {
        "type": "least_squares",
        "formula": "train-only standardized affine least squares",
        "rationale": "Route A ships the fitted basis and does not require training",
    }


def _acceptance_checklist(route: str) -> list[str]:
    common = [
        "held-out producer split only; report per-case results",
        "applicability-domain statement with validated input ranges",
        "OOD and expected-failure statement before deployment",
        "inference latency benchmark with warmup and repeated runs",
    ]
    if route == "E":
        return common + [
            "relative L2 plus absolute error for zero/near-zero outputs",
            "compare against the minimal polynomial baseline",
        ]
    if route in ("C", "F"):
        return common + [
            "held-out scenario or trajectory rollout, including peak drift",
            "reconstruction error reported separately from projection residual",
            "stability check beyond the training time horizon",
        ]
    return common + [
        "per-field relL2 globally and inside the evaluation mask",
        "peak quantity comparison, such as maximum von Mises per case",
        "Dirichlet/BC sanity at fixed nodes",
        "side-by-side visual acceptance for best and worst cases",
        "ONNX roundtrip against source-model outputs",
    ]


def _plan_training_impl(g1_config: str, route: str = "",
                        goal: str = "both", gpu: str = "",
                        max_epochs: int = 300,
                        training_entrypoint: str = "") -> dict:
    """Generate the full open-source implementation plan."""
    route = route.upper()
    auto_route_info = None
    if not route:
        return {
            "error": (
                "specify route after G1 verdict; use route='auto' for "
                "data-driven recommendation or route='A/B/C/D/E/F' for "
                "explicit selection"
            )
        }
    if route == "AUTO":
        auto_route_info = _auto_route(g1_config)
        if not auto_route_info.get("route"):
            return {"error": auto_route_info.get("reason", "cannot auto-route")}
        route = auto_route_info["route"]
    if route not in ROUTE_ARCHITECTURE:
        return {"error": f"unknown route {route!r}; use AUTO/A/B/C/D/E/F"}

    cfg_path = _resolve_config(g1_config)
    if not cfg_path.exists():
        return {"error": f"config not found: {g1_config}"}
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf8"))
    except Exception as exc:
        return {"error": f"config not valid JSON: {exc}"}

    availability = route_feasibility()[route]
    open_source_toolchain = {
        "primary": [
            {
                "package": package,
                "module": LIBRARY_SPECS[package]["module"],
                "installed": _installed(package),
                "install": LIBRARY_SPECS[package]["install"],
                "role": LIBRARY_SPECS[package]["role"],
            }
            for package in ROUTE_PRIMARY_PACKAGES[route]
        ],
        "alternatives": [
            {
                "package": package,
                "module": LIBRARY_SPECS[package]["module"],
                "installed": _installed(package),
                "install": LIBRARY_SPECS[package]["install"],
                "role": LIBRARY_SPECS[package]["role"],
            }
            for package in ROUTE_ALTERNATIVE_PACKAGES[route]
        ],
        "implementation_recipe": ROUTE_IMPLEMENTATION_RECIPES[route],
    }
    sample_counts = _count_training_samples(cfg_path, cfg)
    n_train = sample_counts["n_train"]
    n_params = _count_input_parameters(cfg_path, cfg)
    ratio = (
        round(n_train / n_params, 2)
        if n_train is not None and n_params not in (None, 0)
        else None
    )
    data_sufficient = None if route == "A" or ratio is None else ratio >= 10

    if route == "D":
        goal_guidance = {
            "stress": "MGN local message passing for stress hotspots",
            "displacement": "Transolver/global attention for long-range coupling",
            "both": "dual-head models or multiscale GNN such as BSMS-MGN",
        }.get(goal, "state whether the target is local stress, global "
                    "displacement, or both")
    else:
        goal_guidance = ROUTE_LIBRARIES_DETAIL[route]["primary"]

    entrypoint_path = (
        _resolve_path(cfg_path.parent, training_entrypoint)
        if training_entrypoint else None
    )
    commands = {}
    if entrypoint_path and entrypoint_path.exists():
        case_dir = cfg_path.parent
        docker_image = ROUTE_LIBRARIES_DETAIL[route].get(
            "docker_image",
            "nvcr.io/nvidia/physicsnemo/physicsnemo:26.03",
        )
        commands = {
            "docker_argv": [
                "docker", "run", "--rm", "--gpus", "all", "--ipc=host",
                "-v", f"{case_dir}:/data/case:ro",
                "-v", f"{HERE.parent}:/work:ro", "-w", "/work",
                docker_image, "python", str(entrypoint_path),
                "--config", f"/data/case/{cfg_path.name}",
                "--route", route, "--epochs", str(max_epochs),
            ],
            "native_argv": [
                "python", str(entrypoint_path),
                "--config", str(cfg_path),
                "--route", route, "--epochs", str(max_epochs),
            ],
        }

    gaps = []
    if availability["install_commands"]:
        gaps.append(
            "install route dependencies: "
            + "; ".join(availability["install_commands"])
        )
    if availability["primary_missing"]:
        gaps.append(
            "primary open-source stack missing ("
            + ", ".join(availability["primary_missing"])
            + "); install with "
            + "; ".join(availability["primary_install_commands"])
        )
    if n_train is None:
        gaps.append("training sample count could not be established")
    if n_params is None:
        gaps.append("input-parameter dimension could not be established")
    if route != "A" and not commands:
        gaps.append(
            "training entrypoint was not provided or does not exist; "
            "no executable command was generated"
        )
    return {
        "route": route,
        "auto_route_info": auto_route_info,
        "goal": goal,
        "goal_guidance": goal_guidance,
        "architecture": ROUTE_ARCHITECTURE[route],
        "primary_library": ROUTE_LIBRARIES_DETAIL[route]["primary"],
        "route_availability": availability,
        "open_source_toolchain": open_source_toolchain,
        "data": {
            **sample_counts,
            "n_params": n_params,
            "samples_per_parameter": ratio,
            "data_sufficient_heuristic": data_sufficient,
        },
        "loss_design": _loss_design(route, goal),
        "normalization": (
            "train-only z-score per input and output channel"
            if route != "A"
            else "train-only affine standardization baked into the G1 basis"
        ),
        "bc_enforcement": (
            "apply identical hard Dirichlet constraints in training, "
            "validation and export"
            if route in ("D", "F") else None
        ),
        "training_config": (
            None if route == "A" else {
                "optimizer": "AdamW",
                "lr_schedule": "cosine decay",
                "epochs": max_epochs,
                "batch_size": 1,
                "amp": "bf16" if route == "D" else "not required",
                "device": gpu or "select from availability probe",
            }
        ),
        "commands": commands,
        "docker_needed": bool(
            ROUTE_LIBRARIES_DETAIL[route]["docker_needed"] and not gpu
        ),
        "acceptance_checklist": _acceptance_checklist(route),
        "gaps": gaps,
    }


# --------------------------------------------------------------------------
# registration
# --------------------------------------------------------------------------
def plan_training(
    g1_config: str,
    route: Literal["", "A", "B", "C", "D", "E", "F"] = "",
    goal: Literal["stress", "displacement", "both"] = "both",
    gpu: str = "",
    max_epochs: int = 300,
    training_entrypoint: str = "",
    response_format: Literal["compact", "report"] = "compact",
) -> dict:
    """Compact open-source route and implementation plan."""
    result = _plan_training_impl(g1_config, route, goal, gpu, max_epochs,
                                 training_entrypoint)
    if response_format == "report":
        return result
    if result.get("error"):
        return {"error": result["error"]}
    availability = result.get("route_availability", {})
    return _compact({
        "route": result.get("route"),
        "auto_route_info": result.get("auto_route_info"),
        "goal": result.get("goal"),
        "goal_guidance": result.get("goal_guidance"),
        "architecture": result.get("architecture"),
        "primary_library": result.get("primary_library"),
        "data": result.get("data"),
        "commands": result.get("commands"),
        "gaps": result.get("gaps"),
        "missing_dependencies": availability.get("install_commands", []),
        "normalization": result.get("normalization"),
    })


def compute_ansys_rom(
    path: str,
    package_type: Literal["auto", "dynamic", "lti", "lpv"] = "auto",
                      train: str = "", validation: str = "",
                      aedt_file: str = "", schedule_dataset: str = "",
                      amplitudes: str = "0.6,0.6,0", degree: int = 2,
                      memory: int = 1, model_selection: str = "auto",
                      alpha: float = 1e-6,
                      zero_tolerance: float = 0.002,
    lpv_method: Literal["state_space", "causal", "both"] = "both",
    reference_map: str = "",
    export: bool = False,
    output: str = "",
    response_format: Literal["compact", "report"] = "compact",
    timeout: int = 1800,
) -> dict:
    """Auto-detect and compute a deterministic Dynamic/LTI/LPV ROM baseline."""
    source_path = Path(path).expanduser()
    if not source_path.exists():
        return _validation_error(f"path not found: {source_path}")
    if package_type not in ("auto", "dynamic", "lti", "lpv"):
        return _validation_error(
            f"invalid package_type: {package_type!r}; "
            "must be auto/dynamic/lti/lpv"
        )
    if export and not output:
        return _validation_error(
            "export=True requires an explicit output path; refusing to write "
            "a deliverable package into the system temp directory"
        )
    ephemeral_run = not output
    if not output:
        tmp_dir = Path(tempfile.mkdtemp(prefix="cae_rom_"))
        output = str(tmp_dir / f"{package_type}_result.json")
    output_path = Path(output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    args = ["--root", str(source_path), "--package-type", package_type,
            "--degree", str(degree), "--memory", str(memory),
            "--model-selection", model_selection, "--alpha", str(alpha),
            "--zero-tolerance", str(zero_tolerance), "--out", str(output_path)]
    if train:
        args.extend(["--train", train])
    if validation:
        args.extend(["--validation", validation])
    if aedt_file:
        args.extend(["--aedt-file", aedt_file])
    if schedule_dataset:
        args.extend(["--schedule-dataset", schedule_dataset])
    if amplitudes:
        args.extend(["--amplitudes", amplitudes])
    if lpv_method:
        args.extend(["--lpv-method", lpv_method])
    if reference_map:
        args.extend(["--reference-map", reference_map])
    export_dir = ""
    if export:
        export_dir = str(output_path.parent / f"surrogate_package_{package_type}")
        args.extend(["--export-dir", export_dir])
    returncode, stdout, stderr = _run(
        [sys.executable, str(SCRIPTS / "run_rom_case.py"), *args], timeout=timeout,
    )
    run_payload_path = output_path.with_suffix(".run.json")
    try:
        run_payload = read_result(run_payload_path)
    except Exception:
        run_payload = {}
    execution = run_payload.get("execution") or {}
    compact = execution.get("compact")
    diagnostic = _combine_output(stdout, stderr)
    comparison = run_payload.get("official_comparison") or []
    comparison_rows = [
        row for row in comparison if row.get("status") == "compared"
    ]
    comparison_missing = [
        row for row in comparison if row.get("status") != "compared"
    ]
    export_payload = run_payload.get("export") or {}
    portable_candidate = Path(export_payload.get("path") or export_dir) / "model" / "selected_model.npz"
    result = {
        "package_type": package_type,
        "returncode": returncode,
        "output_path": str(output_path) if output_path.exists() else None,
        "execution_path": str(run_payload_path) if run_payload_path.exists() else None,
        "compact": compact,
        "export_dir": export_dir or None,
        "portable_model": (
            str(portable_candidate) if portable_candidate.is_file() else None
        ),
        "official_comparison_count": len(comparison_rows),
        "official_comparison_missing": len(comparison_missing),
        "official_comparison_status": (
            "compared" if comparison_rows else
            "missing" if run_payload.get("validation") else
            "no_vendor_baseline"
        ),
        "exported": bool(export_payload.get("returncode") == 0),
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
        return _compact(result)
    return result


TOOLS = [
    env_probe, g0_audit, g1_linearity, convert_format,
    plan_training, compute_ansys_rom,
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
