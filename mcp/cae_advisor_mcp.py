"""Compact MCP execution layer for the CAE Surrogate Advisor."""
from __future__ import annotations

import csv
import importlib.util
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent / "scripts"

try:
    from mcp.server.fastmcp import FastMCP as _ServerClass
except ImportError:
    try:
        from mcp.server.mcpserver import MCPServer as _ServerClass
    except ImportError:
        _ServerClass = None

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


def _run(args: list[str], timeout: int = 3600) -> tuple[int, str]:
    """Run a local analysis process and return its combined output."""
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
        return 124, f"{stdout}{stderr}\nERROR: command timed out after {timeout}s"
    except OSError as exc:
        return 127, f"ERROR: could not start analysis process: {exc}"
    return proc.returncode, proc.stdout + proc.stderr


# --------------------------------------------------------------------------
# route feasibility
# --------------------------------------------------------------------------
ROUTE_REQUIREMENTS = {
    "A": {"min": ["numpy"], "optimal": ["numpy"]},
    "B": {"min": ["numpy", "EZyRB"], "optimal": ["numpy", "EZyRB", "OpenTURNS"]},
    "C": {"min": ["numpy", "PyDMD"], "optimal": ["numpy", "PyDMD"]},
    "D": {
        "min": ["numpy", "torch"],
        "optimal": ["numpy", "torch", "PhysicsNeMo", "pyvista"],
    },
    "E": {"min": ["numpy"], "optimal": ["numpy", "SMT"]},
    "F": {"min": ["numpy", "pyMOR"], "optimal": ["numpy", "pyMOR"]},
}

ROUTE_LIBRARIES = {
    "A": {"primary": "numpy lstsq", "alternatives": []},
    "B": {"primary": "EZyRB (POD + RBF/Kriging/MLP)",
          "alternatives": ["OpenTURNS (KL + PCE)", "SMT (PODI)"]},
    "C": {"primary": "PyDMD", "alternatives": ["modred"]},
    "D": {"primary": "PhysicsNeMo (MGN/BSMS/Transolver)",
          "alternatives": ["NeuralOperator", "DeepXDE"]},
    "E": {"primary": "SMT (kriging/RBF/PCE)", "alternatives": ["sklearn", "XGBoost"]},
    "F": {"primary": "pyMOR", "alternatives": ["libROM (MPI-parallel, MFEM)"]},
}

ROUTE_PRIMARY_PACKAGES = {
    "A": [],
    "B": ["EZyRB"],
    "C": ["PyDMD"],
    "D": ["PhysicsNeMo", "torch"],
    "E": ["SMT"],
    "F": ["pyMOR"],
}

ROUTE_ALTERNATIVE_PACKAGES = {
    "A": [],
    "B": ["SMT", "OpenTURNS"],
    "C": ["scipy"],
    "D": [],
    "E": ["scikit-learn", "XGBoost"],
    "F": [],
}

ROUTE_IMPLEMENTATION_RECIPES = {
    "A": [
        "Assemble the train-only design matrix [1, standardized inputs].",
        "Fit fields with numpy.linalg.lstsq and store coefficients plus "
        "standardization metadata.",
        "Validate on the producer test split and ship the basis directly.",
    ],
    "B": [
        "Stack training snapshots into a field matrix and compute POD modes, "
        "choosing rank by held-out reconstruction error.",
        "Project each training field to modal coefficients.",
        "Fit RBF, Kriging or MLP coefficient regressors with EZyRB.",
        "Reconstruct held-out fields and report coefficient, field and peak "
        "errors separately.",
    ],
    "C": [
        "Arrange snapshots as time or frequency x spatial channels and retain "
        "the producer scenario split.",
        "Use PyDMD for DMD, DMDc, PiDMD or ParametricDMD, or use scipy/vector "
        "fitting for FRF and input-output data.",
        "Validate complete held-out trajectories, including phase, amplitude "
        "and long-horizon stability.",
        "Export the modal operator and interpolation metadata with the ROM.",
    ],
    "D": [
        "Convert the CAE package to the graph, point-cloud or structured "
        "tensor schema expected by the selected PhysicsNeMo example.",
        "Start from the official example or validated recipe before changing "
        "architecture.",
        "Use train-only normalization, per-case physical relative loss and "
        "hard boundary-condition enforcement where applicable.",
        "Export a checkpoint and ONNX artifact, then run field, peak, latency "
        "and OOD acceptance checks.",
    ],
    "E": [
        "Fit a term-selected polynomial baseline before a larger learner.",
        "Fit SMT Kriging/RBF/PCE, or compare scikit-learn GPR and XGBoost.",
        "Use cross-validation or the producer split and report absolute error "
        "at zero/near-zero outputs.",
        "Add uncertainty or conformal intervals before deployment decisions.",
    ],
    "F": [
        "Expose the high-fidelity operator or matrices through a pyMOR "
        "discretization/model wrapper.",
        "Build a POD-Galerkin or LSPG reduced model and choose modes with "
        "held-out error.",
        "Add DEIM, GNAT or ECSW hyper-reduction for nonlinear terms.",
        "Check the estimator or projection residual plus the reconstructed "
        "full-field error.",
    ],
}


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



_KIND_ROUTE_TABLE = {
    'tfrecord_mgn_dataset': {'routes': ['D'], 'reason': 'TFRecord MGN dataset; transient dynamics -> Route D'},
    'parametric_vtk_series': {'routes': ['D'], 'reason': 'geometry-varying parametric VTK series -> Route D'},
    'parametric_mesh_series': {'routes': ['D'], 'reason': 'geometry-varying parametric mesh series -> Route D'},
    'training_package': {'routes': [], 'reason': 'existing training package; skill does not re-route; run its own preflight/train entrypoint'},
    'openfoam_case': {'routes': ['C', 'D'], 'reason': 'OpenFOAM case; transient dynamics or parametric CFD'},
    'mesh_dataset_split_dirs': {'routes': ['B', 'D'], 'reason': 'mesh dataset with train/test splits; POD+regression or neural operator'},
    'mesh_files_dir': {'routes': ['A', 'B'], 'reason': 'fixed-mesh field files; affine basis or POD+regression'},
    'simcenter_scalar_table': {'routes': ['E'], 'reason': 'scalar table; response surface'},
    'ansys_twin_builder': {'routes': ['C', 'D'], 'reason': 'Ansys Twin Builder package; dynamic ROM or parametric'},
}

_CONFIG_PKG_ROUTE = {
    'ansys_static_rom': 'ansys_static_rom',
    'ansys_response_surface': 'ansys_response_surface',
}


def _config_to_kind(cfg):
    pkg = str(cfg.get('package_type', '')).strip().lower()
    if pkg in _CONFIG_PKG_ROUTE:
        return pkg
    if 'splits' in cfg:
        return 'mesh_dataset_split_dirs'
    if 'field_names' in cfg and 'trajectory_length' in cfg:
        return 'tfrecord_mgn_dataset'
    if 'cases' in cfg or 'manifest' in cfg:
        return 'mesh_files_dir'
    if 'files' in cfg or 'file' in cfg:
        return 'simcenter_scalar_table'
    return ''


def _auto_route(g1_config):
    feasibility = route_feasibility()
    raw_path = Path(g1_config).expanduser()
    discover_hint = '; consult references/PHYSICSNEMO_EXAMPLES.md or physicsnemo-discover skill for model pairing'

    if raw_path.is_dir() or (raw_path.is_file() and raw_path.suffix.lower() in ('.vtk', '.vtu', '.vtp')):
        kind, _ev = _detect(raw_path)
        entry = _KIND_ROUTE_TABLE.get(kind)
        if entry:
            if not entry['routes']:
                return {'route': None, 'reason': entry['reason']}
            for route in entry['routes']:
                if feasibility[route]['feasible']:
                    reason = entry['reason'] + discover_hint if route == 'D' else entry['reason']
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
        if not entry['routes']:
            return {'route': None, 'reason': entry['reason']}
        for route in entry['routes']:
            if feasibility[route]['feasible']:
                reason = entry['reason'] + discover_hint if route == 'D' else entry['reason']
                return {'route': route, 'reason': reason}
        return {'route': None, 'reason': f'{kind} detected but no matching route is feasible'}

    if feasibility['D']['feasible']:
        return {'route': 'D', 'reason': 'data type not matched; neural operator available'}
    return {'route': None, 'reason': 'no route is feasible; install missing dependencies'}

# --------------------------------------------------------------------------
def env_probe(response_format: str = "compact") -> dict:
    """Read-only Python/route/GPU availability probe."""
    libs = _library_status()
    routes = route_feasibility()

    gpu = None
    spec = importlib.util.find_spec("torch")
    if spec:
        try:
            import torch
            gpu = {"cuda": torch.cuda.is_available(),
                   "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                   "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1) if torch.cuda.is_available() else None}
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
    # Check physicsnemo-discover skill version against GitHub main.
    discover_status = _check_discover_skill_version()
    if discover_status:
        result["physicsnemo_discover_skill"] = discover_status
    if response_format == "compact":
        missing = [name for name, status in result["libraries"].items()
                   if not status.get("installed")]
        return {
            "python": result["python"],
            "missing_libraries": missing,
            "routes_feasible": [route for route, status in result["route_feasibility"].items()
                                if status.get("feasible")],
            "gpu": result["gpu"],
            "solvers_on_path": result["solvers_on_path"],
            "docker_available": result["docker_available"],
        }
        if discover_status:
            result_compact = result.get("physicsnemo_discover_skill")
            return_dict = {
                "python": result["python"],
                "missing_libraries": missing,
                "routes_feasible": [route for route, status in result["route_feasibility"].items()
                                    if status.get("feasible")],
                "gpu": result["gpu"],
                "solvers_on_path": result["solvers_on_path"],
                "docker_available": result["docker_available"],
            }
            if discover_status.get("sync_needed"):
                return_dict["physicsnemo_discover_warning"] = discover_status.get("message")
            return return_dict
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
        req = urllib.request.Request(url, method="HEAD")
        resp = urllib.request.urlopen(req, timeout=5)
        remote_data = urllib.request.urlopen(url, timeout=10).read()
        remote_hash = _hl.sha256(remote_data).hexdigest()
        if local_hash != remote_hash:
            return {
                "local_sha256": local_hash[:12],
                "remote_sha256": remote_hash[:12],
                "sync_needed": True,
                "message": "physicsnemo-discover SKILL.md differs from GitHub main; sync from github.com/NVIDIA/physicsnemo/skills/",
            }
        return {"local_sha256": local_hash[:12], "sync_needed": False}
    except Exception:
        return {"local_sha256": local_hash[:12], "sync_needed": None, "message": "could not reach GitHub to verify; manual check recommended"}


# --------------------------------------------------------------------------
# tool 2: G0 audit
# --------------------------------------------------------------------------
def _adapter_format(path: Path) -> str | None:
    suffix = path.suffix.lower()
    if suffix == ".cgns":
        return "cgns"
    if suffix in (".tfrecord", ".tfrec"):
        return "tfrecord"
    if path.name.lower().startswith("d3plot"):
        return "d3plot"
    return None


def _detect(path: Path) -> tuple[str, dict]:
    if path.is_file():
        if path.suffix.lower() == ".data":
            head = path.read_text(encoding="utf-8-sig", errors="replace")[:400]
            if "Table format" in head or head.lstrip().startswith("#"):
                return "simcenter_scalar_table", {"header": head.splitlines()[:3]}
        if path.suffix.lower() in (".csv", ".tsv"):
            head = path.read_text(encoding="utf-8-sig", errors="replace")[:400]
            return "simcenter_scalar_table", {
                "file": path.name,
                "suffix": path.suffix.lower(),
                "header": head.splitlines()[:3],
            }
        adapter_format = _adapter_format(path)
        if adapter_format:
            return "format_adapter", {
                "file": str(path), "format": adapter_format,
            }
        if path.suffix.lower() in (".vtu", ".vtp", ".vtk"):
            return "single_mesh_file", {"file": path.name}
        if path.suffix.lower() in (".foam", ".openfoam") or path.name.endswith(".OpenFOAM"):
            return "openfoam_case", {"marker": path.name}
        return "unknown_file", {"suffix": path.suffix}

    names = {p.name for p in path.iterdir()}
    dynamic_scenarios = []
    nested_ansys = []
    for child in path.iterdir():
        if not child.is_dir():
            continue
        child_files = {p.name for p in child.iterdir() if p.is_file()}
        if (any(name.endswith("_exc.csv") for name in child_files)
                and any(name.endswith("_out.csv") for name in child_files)):
            dynamic_scenarios.append(child.name)
        if child.name == "2_TwinBuilder_files":
            for sub in child.iterdir():
                if not sub.is_dir():
                    continue
                sub_files = {item.name for item in sub.iterdir() if item.is_file()}
                sub_dirs = {item.name for item in sub.iterdir() if item.is_dir()}
                direct_marker = bool({"Snapshots", "doe.csv", "settings.json", "dataInfo.txt",
                                      "Input_PortNames.txt", "inputs.dat", "outputs.dat"} & sub_files)
                scenario_marker = any(name.endswith("_exc.csv") for name in sub_files) and \
                                  any(name.endswith("_out.csv") for name in sub_files)
                nested_marker = bool({"Snapshots", "doe.csv", "settings.json", "dataInfo.txt",
                                      "Input_PortNames.txt", "inputs.dat", "outputs.dat"} & sub_dirs)
                grandchildren = [item for item in sub.iterdir() if item.is_dir()]
                nested_scenario = any(
                    (grandchild / f"{grandchild.name}_exc.csv").is_file()
                    and (grandchild / f"{grandchild.name}_out.csv").is_file()
                    for grandchild in grandchildren
                )
                if direct_marker or scenario_marker or nested_marker or nested_scenario:
                    nested_ansys.append(f"{child.name}/{sub.name}")
    if "system" in names and ("constant" in names or any(n.endswith(".foam") or n.endswith(".OpenFOAM") for n in names)):
        return "openfoam_case", {"top": sorted(names)[:12]}
    if {"Snapshots", "doe.csv", "settings.json", "dataInfo.txt",
        "Input_PortNames.txt", "inputs.dat", "outputs.dat"} & names or \
            any(n.endswith("_exc.csv") or n.endswith("_out.csv") for n in names) or \
            dynamic_scenarios or nested_ansys:
        evidence = {"top": sorted(names)[:12]}
        if dynamic_scenarios:
            evidence["scenario_dirs"] = sorted(dynamic_scenarios)[:8]
        if nested_ansys:
            evidence["package_dirs"] = sorted(nested_ansys)[:8]
        return "ansys_twin_builder", evidence
    if "manifest.json" in names and "samples" in names:
        return "mesh_dataset_manifest", {"manifest": "manifest.json"}
    if any(n.endswith(".data") for n in names):
        return "simcenter_scalar_table", {"files": [n for n in names if n.endswith(".data")][:4]}
    adapter_files = []
    for name in sorted(names):
        candidate = path / name
        fmt = _adapter_format(candidate) if candidate.is_file() else None
        if fmt:
            adapter_files.append((str(candidate), fmt))
    if adapter_files:
        file_name, fmt = adapter_files[0]
        return "format_adapter", {
            "file": file_name,
            "format": fmt,
            "n_candidate_files": len(adapter_files),
        }
    splits = {d.name for d in path.iterdir() if d.is_dir()}
    # Training package: configs/ + code/ + data/ (user already has a training project).
    dir_names = {n for n in names if (path / n).is_dir()}
    if {"configs", "code", "data"} <= dir_names:
        return "training_package", {"top": sorted(names)[:6]}
    if {"train", "test"} <= splits:
        return "mesh_dataset_split_dirs", {"dirs": sorted(splits)[:8]}
    vtu = list(path.glob("*.vtu")) + list(path.glob("*.vtp"))
    if vtu:
        return "mesh_files_dir", {"n_files": len(vtu)}
    # TFRecord MGN dataset directory.
    for root, dirs, files in os.walk(path):
        if any(f == "meta.json" for f in files) and any(f.endswith(".tfrecord") for f in files):
            tf_count = sum(1 for f in files if f.endswith(".tfrecord"))
            return "tfrecord_mgn_dataset", {
                "meta": os.path.join(root, "meta.json"),
                "n_tfrecords": tf_count,
            }
    # Parametric VTU/VTP series: multiple subdirectories each containing mesh files.
    mesh_subdirs = []
    for child in sorted(path.iterdir()):
        if child.is_dir() and (list(child.glob("*.vtu")) or list(child.glob("*.vtp"))):
            mesh_subdirs.append(child.name)
    if len(mesh_subdirs) >= 2:
        return "parametric_mesh_series", {
            "n_cases": len(mesh_subdirs),
            "sample_dirs": sorted(mesh_subdirs)[:6],
            "formats": ["vtu", "vtp"],
        }
    vtk_files = sorted(path.glob("*.vtk"))
    if len(vtk_files) >= 2:
        point_counts = []
        for vf in vtk_files[:3] + vtk_files[-3:]:
            try:
                with open(vf, "rb") as fh:
                    head = fh.read(300).decode("ascii", errors="replace")
                for line in head.split("\n"):
                    if line.strip().startswith("POINTS"):
                        n = int(line.split()[1])
                        point_counts.append(n)
                        break
            except Exception:
                pass
        geometry_varying = len(set(point_counts)) > 1 if point_counts else None
        return "parametric_vtk_series", {
            "n_files": len(vtk_files),
            "sample_point_counts": point_counts,
            "geometry_varying": geometry_varying,
        }
    return "unknown_dir", {"top": sorted(names)[:12]}


def _audit_openfoam(path: Path) -> dict:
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
        rc, txt = _run([sys.executable, str(SCRIPTS / "ansys_g0_audit.py"),
                        "--dir", str(p)])
        return {"kind": kind, "evidence": ev, "returncode": rc, "report": txt[-8000:]}
    if kind == "format_adapter":
        rc, txt = _run([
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
            "report": txt[-8000:],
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
            lines = [l for l in f.read_text(encoding="utf8", errors="replace").splitlines()
                     if l.strip() and not l.strip().startswith("#")]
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
                    "point_arrays": {k: list(getattr(g[k], "shape", ())) for k in g.point_data},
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
            "verdict_hint": f"geometry-varying parametric mesh dataset ({n_cases} cases); Route D (neural operator) recommended",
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
            "verdict_hint": "existing training package; skill does not re-route; run its own preflight_check.py or train entrypoint",
            "recommended_route": None,
        }
    return {"kind": kind, "evidence": ev,
            "verdict_hint": "format not recognised - export to VTU/VTP/CSV "
                            "or add an adapter; the advisor stops here (G0)"}


def g0_audit(path: str, response_format: str = "compact") -> dict:
    """Compact G0 package audit; report mode adds raw text."""
    result = _g0_audit_impl(path)
    if response_format == "report":
        if result.get("report"):
            result["report_tail"] = result["report"][-4000:]
        return result
    compact = {key: value for key, value in result.items() if key != "report"}
    if result.get("report"):
        compact["report_head"] = result["report"][:1800]
    return compact


# --------------------------------------------------------------------------
# tool 3: G1 linearity gate (runs the gate script as subprocess)
# --------------------------------------------------------------------------
def g1_linearity(config: str, svd_max: int = 6, timeout: int = 3600,
                 output: str = "", response_format: str = "compact") -> dict:
    """Run the cheapest linearity gate and return a compact verdict."""
    cfg_path = Path(config).expanduser()
    if not cfg_path.exists():
        return {"error": f"config not found: {cfg_path}"}

    # auto-detect script kind
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf8"))
    except Exception as exc:
        return {"error": f"config not valid JSON: {exc}"}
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
        return {
            "error": (
                "config does not match fixed-mesh, geometry-varying, scalar, "
                "ansys_static_rom or ansys_response_surface G1 schemas"
            )
        }

    script_path = SCRIPTS / script
    if not script_path.exists():
        return {"error": f"script not found: {script_path}"}

    if output:
        basis_path = Path(output).expanduser().resolve()
        basis_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        with tempfile.NamedTemporaryFile(
            prefix="cae_g1_", suffix=".npz", delete=True
        ) as handle:
            basis_path = Path(handle.name)

    args = [
        sys.executable, str(script_path), "--config", str(cfg_path),
        "--out", str(basis_path),
    ]
    if kind not in ("scalar", "ansys_response_surface"):
        args += ["--svd-max", str(svd_max)]
    returncode, txt = _run(args, timeout=timeout)

    if re.search(r"VERDICT:\s*N/A", txt):
        verdict = "N/A"
    elif re.search(r"VERDICT:[\s\S]{0,400}?EXACT affine/linear map", txt):
        verdict = "EXACT"
    elif re.search(r"VERDICT:[\s\S]{0,600}?NOT linear", txt):
        verdict = "NOT_LINEAR"
    elif returncode != 0:
        verdict = "ERROR"
    else:
        verdict = None

    match_median = _first(
        [r"match distance \(normalized units\): median ([0-9.eE+-]+)"], txt
    )
    match_max = _first(
        [r"match distance \(normalized units\): median [0-9.eE+-]+ max ([0-9.eE+-]+)"],
        txt,
    )
    is_loo = bool(re.search(r"evaluation mode:\s*LOO", txt))
    if is_loo:
        evaluation = "loo"
        n_train = None
        n_test = None
    else:
        evaluation = (
            "rom_split"
            if "svdLearnSnapshots" in txt
            else "split"
        )
        n_train = _first([
            r"train rows (\d+)\s*/\s*validation rows",
            r"design matrix \(train\): (\d+) x",
        ], txt, int)
        n_test = _first([r"validation rows (\d+)"], txt, int)

    result = {
        "kind": kind,
        "script": script,
        "evaluation": evaluation,
        "returncode": returncode,
        "verdict": verdict,
        "max_test_relL2": _first([
            r"VERDICT:\s*max per-(?:field|output) test relL2 = ([0-9.eE+-]+)",
            r"fit\s*:.*?max relL2 ([0-9.eE+-]+)",
        ], txt),
        "mean_test_relL2": _first(
            [r"fit\s*:\s*mean relL2 ([0-9.eE+-]+)"], txt
        ),
        "baseline_mean": _first(
            [r"baseline\s*:.*?mean relL2 ([0-9.eE+-]+)"], txt
        ),
        "baseline_max": _first(
            [r"baseline\s*:.*?max relL2 ([0-9.eE+-]+)"], txt
        ),
        "design_rank": _first([r"numeric rank (\d+)"], txt, int),
        "condition_number": _first([r"cond ([0-9.eE+-]+)"], txt),
        "basis_path": str(basis_path) if basis_path.exists() else None,
        "n_train": n_train,
        "n_test": n_test,
        "match_distance_median": match_median,
        "match_distance_max": match_max,
        "contaminated_by_matching_error":
            "contaminated by matching error" in txt,
        "report_tail": txt[-4000:] if response_format == "report" else None,
    }
    if response_format != "report":
        result["report_head"] = txt[:1800] if verdict in ("ERROR", None) else txt[-600:]
    return result


def _first(patterns, text, cast=float):
    for p in patterns:
        m = re.search(p, text)
        if m:
            try:
                return cast(m.group(1))
            except (TypeError, ValueError):
                return m.group(1)
    return None


# --------------------------------------------------------------------------
# tool 4: format conversion
# --------------------------------------------------------------------------
def convert_format(source: str, output: str = None,
                   target_format: str = "auto", max_records: int = 1,
                   response_format: str = "compact") -> dict:
    """Audit or convert CGNS/TFRecord/d3plot."""
    source_path = Path(source).expanduser()
    if not source_path.exists():
        return {"error": f"source not found: {source_path}"}
    fa = SCRIPTS / "format_adapters.py"
    if not fa.exists():
        return {"error": f"format_adapters.py not found at {fa}"}
    supported_formats = {"cgns", "tfrecord", "d3plot"}
    resolved_format = (
        _adapter_format(source_path)
        if target_format == "auto" else target_format.lower()
    )
    if resolved_format not in supported_formats:
        return {
            "error": f"unsupported source format: {resolved_format or 'unknown'}",
            "supported_formats": sorted(supported_formats),
        }
    args = [sys.executable, str(fa), "--file", str(source_path),
            "--format", resolved_format,
            "--max-records", str(max_records)]
    if output:
        output_path = Path(output).expanduser()
        suffix = output_path.suffix.lower()
        if suffix == ".vtu":
            if resolved_format != "cgns":
                return {
                    "error": "VTU export is available only for CGNS input",
                    "source_format": resolved_format,
                }
            args += ["--to-vtu", str(output_path)]
        elif suffix == ".npz":
            if resolved_format not in ("tfrecord", "d3plot"):
                return {
                    "error": "NPZ export is available only for TFRecord or d3plot input",
                    "source_format": resolved_format,
                }
            args += ["--to-npz", str(output_path)]
        else:
            return {
                "error": f"unsupported output extension: {suffix or '<none>'}",
                "supported_outputs": [".vtu", ".npz"],
            }
    rc, txt = _run(args, timeout=600)
    lines = [l for l in txt.splitlines() if l.strip()]
    result = {
        "source": str(source_path),
        "resolved_format": resolved_format,
        "output": str(Path(output).expanduser()) if output else None,
        "returncode": rc,
        "report": "\n".join(lines[-30:]) if response_format == "report" else
                  "\n".join(lines[:8]),
    }
    return result


# --------------------------------------------------------------------------
# tool 5: training plan (route-aware, library-aware)
# --------------------------------------------------------------------------
ROUTE_ARCHITECTURE = {
    "A": "linear basis (no training needed - ship the G1 basis)",
    "B": "POD + RBF/Kriging/MLP coefficient regression",
    "C": "DMD / Koopman modal decomposition + time continuation",
    "D": "neural operator (MGN / Transolver / BSMS on PhysicsNeMo)",
    "E": "scalar response surface (kriging / XGBoost)",
    "F": "projection ROM (POD-Galerkin + hyper-reduction)",
}

ROUTE_LIBRARIES_DETAIL = {
    "A": {"primary": "numpy lstsq", "install": "pip install numpy",
          "docker_needed": False},
    "B": {"primary": "EZyRB (POD + RBF/Kriging/MLP)",
          "install": "pip install ezyrb",
          "alternatives": "OpenTURNS (KL+PCE), SMT (PODI)",
          "docker_needed": False},
    "C": {"primary": "PyDMD", "install": "pip install pydmd",
          "alternatives": "modred", "docker_needed": False},
    "D": {"primary": "PhysicsNeMo (MGN/BSMS/Transolver)",
          "install": "pip install nvidia-physicsnemo",
          "docker_needed": True,
          "docker_image": "nvcr.io/nvidia/physicsnemo/physicsnemo:26.03",
          "alternatives": "DeepXDE, NeuralOperator"},
    "E": {"primary": "SMT (kriging/RBF/PCE)", "install": "pip install smt",
          "alternatives": "sklearn, XGBoost", "docker_needed": False},
    "F": {"primary": "pyMOR", "install": "pip install pymor",
          "alternatives": "libROM (MPI-parallel, MFEM)", "docker_needed": False},
}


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
        lines = [l.strip() for l in doe.read_text(encoding="utf-8-sig").splitlines() if l.strip()] if doe.is_file() else []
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
                                return {"n_train": n_tr, "n_test": total - n_tr, "source": f"{rom_file.name} svdLearnSnapshots"}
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
            "n_test": total - n_train if total is not None else None,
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
            lines = [l.strip() for l in doe.read_text(encoding="utf-8-sig").splitlines() if l.strip()]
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
        return {"error": "specify route after G1 verdict; use route='auto' for data-driven recommendation or route='A/B/C/D/E/F' for explicit selection"}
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
    n_test = sample_counts["n_test"]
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
            "docker": (
                f'docker run --rm --gpus all --ipc=host '
                f'-v "{case_dir}:/data/case:ro" '
                f'-v "{HERE.parent}:/work:ro" -w /work {docker_image} '
                f'python "{entrypoint_path}" '
                f'--config "/data/case/{cfg_path.name}" '
                f'--route {route} --epochs {max_epochs}'
            ),
            "native": (
                f'python "{entrypoint_path}" --config "{cfg_path}" '
                f'--route {route} --epochs {max_epochs}'
            ),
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
def plan_training(g1_config: str, route: str = "", goal: str = "both",
                  gpu: str = "", max_epochs: int = 300,
                  training_entrypoint: str = "",
                  response_format: str = "compact") -> dict:
    """Compact open-source route and implementation plan."""
    result = _plan_training_impl(g1_config, route, goal, gpu, max_epochs,
                                 training_entrypoint)
    if response_format == "report":
        return result
    if result.get("error"):
        return {"error": result["error"]}
    availability = result.get("route_availability", {})
    return {
        "route": result.get("route"),
        "auto_route_info": result.get("auto_route_info"),
        "architecture": result.get("architecture"),
        "primary_library": result.get("primary_library"),
        "data": result.get("data"),
        "commands": result.get("commands"),
        "gaps": result.get("gaps"),
        "missing_dependencies": availability.get("install_commands", []),
        "normalization": result.get("normalization"),
    }


def compute_ansys_rom(path: str, package_type: str = "auto",
                      train: str = "", validation: str = "",
                      aedt_file: str = "", schedule_dataset: str = "",
                      amplitudes: str = "0.6,0.6,0", degree: int = 2,
                      memory: int = 1, model_selection: str = "auto",
                      alpha: float = 1e-6,
                      zero_tolerance: float = 0.002,
                      lpv_method: str = "both", reference_map: str = "",
                      export: bool = False, output: str = "",
                      timeout: int = 1800) -> dict:
    """Auto-detect and compute a deterministic Dynamic/LTI/LPV ROM baseline."""
    source_path = Path(path).expanduser()
    if not source_path.exists():
        return {"error": f"path not found: {source_path}"}
    package_type = package_type.lower() or "auto"
    if not output:
        output = str(source_path / f"open_source_{package_type}_result.json") \
            if source_path.is_dir() else str(source_path.parent / f"open_source_{package_type}_result.json")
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
    returncode, text = _run(
        [sys.executable, str(SCRIPTS / "run_rom_case.py"), *args], timeout=timeout,
    )
    compact = None
    try:
        compact = json.loads(text)
    except Exception:
        compact = None
    return {
        "package_type": package_type,
        "returncode": returncode,
        "output_path": str(output_path) if output_path.exists() else None,
        "compact": compact,
        "export_dir": export_dir or None,
        "portable_model": (
            str(Path(export_dir) / "model" / "selected_model.npz")
            if export and (Path(export_dir) / "model" / "selected_model.npz").is_file() else None
        ),
        "report_tail": None if returncode == 0 else text[-3000:],
    }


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
