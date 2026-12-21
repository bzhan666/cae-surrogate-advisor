"""Format and package-layout detection for the CAE Surrogate Advisor."""
from __future__ import annotations

import ast
import json
import os
import zipfile
from pathlib import Path

KIND_ROUTE_TABLE = {
    "tfrecord_mgn_dataset": {
        "routes": ["D"],
        "reason": "TFRecord MGN dataset; transient dynamics -> Route D",
    },
    "parametric_vtk_series": {
        "routes": ["D"],
        "reason": "geometry-varying parametric VTK series -> Route D",
    },
    "parametric_mesh_series": {
        "routes": ["D", "B"],
        "scalar_routes": ["E", "B"],
        "reason": (
            "geometry-varying parametric mesh series; field -> Route D "
            "(Route B after resampling), scalar QOI -> Route E/B"
        ),
    },
    "training_package": {
        "routes": [],
        "reason": (
            "existing training package; skill does not re-route; run its own "
            "preflight/train entrypoint"
        ),
    },
    "openfoam_case": {
        "routes": ["C", "D"],
        "reason": "OpenFOAM case; transient dynamics or parametric CFD",
    },
    "mesh_dataset_split_dirs": {
        "routes": ["B", "D"],
        "reason": "mesh dataset with train/test splits; POD+regression or neural operator",
    },
    "mesh_files_dir": {
        "routes": ["A", "B"],
        "reason": "fixed-mesh field files; affine basis or POD+regression",
    },
    "simcenter_scalar_table": {
        "routes": ["E"],
        "reason": "scalar table; response surface",
    },
    "twin_builder_package": {
        "routes": ["C", "D"],
        "reason": "Twin Builder package; dynamic ROM or parametric",
    },
    "state_space_lti": {
        "routes": ["F"],
        "scalar_routes": ["F"],
        "reason": (
            "first-order state-space matrices (A/B/C[/D][/E]); Krylov or IRKA "
            "projection ROM -> Route F"
        ),
    },
}

CONFIG_PKG_ROUTE = {
    "static_rom": "static_rom",
    "response_surface": "response_surface",
}

STATE_SPACE_KEYS = ("A", "B", "C", "D", "E")
RED_PROJECT_TYPE = "STATESPACE"

DETECT_MAX_DEPTH = 6
PRUNED_DIRECTORY_NAMES = {
    ".git", ".hg", ".svn", "__pycache__", ".venv", "node_modules",
    "site-packages",
}


def adapter_format(path: Path) -> str | None:
    suffix = path.suffix.lower()
    if suffix == ".cgns":
        return "cgns"
    if suffix in (".tfrecord", ".tfrec"):
        return "tfrecord"
    if path.name.lower().startswith("d3plot"):
        return "d3plot"
    return None


def matlab_state_space(path: Path) -> dict | None:
    """Describe A/B/C/D/E in a MATLAB file without loading the arrays."""
    try:
        from scipy.io import whosmat
    except ImportError:
        return None
    try:
        variables = {name: list(shape) for name, shape, _dtype in whosmat(path)}
    except Exception:
        return None
    if "A" not in variables or "B" not in variables or "C" not in variables:
        return None
    n = variables["A"][0] if len(variables["A"]) == 2 else None
    if n is None or variables["A"][1] != n or variables["B"][0] != n:
        return None
    return {
        "file": path.name,
        "order": n,
        "inputs": variables["B"][1],
        "outputs": variables["C"][0],
        "variables": {
            key: variables[key] for key in STATE_SPACE_KEYS if key in variables
        },
    }


def twin_builder_red(path: Path) -> dict | None:
    """Read the small manifest of a ROM Builder ``.red`` container."""
    if not zipfile.is_zipfile(path):
        return None
    try:
        with zipfile.ZipFile(path) as archive:
            config = json.loads(archive.read("project_config.json"))
    except (KeyError, ValueError, OSError, zipfile.BadZipFile):
        return None
    if str(config.get("project_type", "")).upper() != RED_PROJECT_TYPE:
        return None
    models: dict = {}
    try:
        with zipfile.ZipFile(path) as archive:
            payload = json.loads(archive.read("project_model.json"))
        items = payload.values() if isinstance(payload, dict) else payload
        for item in items:
            if not isinstance(item, dict):
                continue
            models[str(item.get("m_name", len(models)))] = {
                "type": item.get("m_type"),
                "full_order": item.get("init_order"),
                "order": item.get("m_order"),
            }
    except (KeyError, ValueError, OSError, zipfile.BadZipFile):
        pass
    return {
        "file": path.name,
        "project_type": RED_PROJECT_TYPE,
        "models": models,
    }


def state_space_evidence(path: Path) -> tuple[str, dict] | None:
    """Detect state-space inputs in a file or a shallow directory."""
    if path.is_file():
        suffix = path.suffix.lower()
        if suffix == ".mat":
            evidence = matlab_state_space(path)
            return ("state_space_lti", evidence) if evidence else None
        if suffix == ".npz":
            evidence = npz_state_space(path)
            return ("state_space_lti", evidence) if evidence else None
        if suffix == ".red":
            evidence = twin_builder_red(path)
            return ("state_space_lti", evidence) if evidence else None
        return None
    files = sorted(item for item in path.iterdir() if item.is_file())
    vendors = []
    for item in files:
        if item.suffix.lower() == ".red":
            candidate = twin_builder_red(item)
            if candidate:
                vendors.append(candidate)
    for item in files:
        if item.suffix.lower() == ".mat":
            evidence = matlab_state_space(item)
            if evidence:
                vendor = next(
                    (
                        entry for entry in vendors
                        if any(
                            model.get("full_order") == evidence["order"]
                            for model in entry["models"].values()
                        )
                    ),
                    vendors[0] if vendors else None,
                )
                if vendor:
                    evidence["vendor_rom"] = vendor
                return "state_space_lti", evidence
    for item in files:
        if item.suffix.lower() == ".npz":
            evidence = npz_state_space(item)
            if evidence:
                evidence["vendor_rom"] = vendors[0] if vendors else None
                return "state_space_lti", evidence
    if vendors:
        return "state_space_lti", vendors[0]
    return None


def _npy_header(raw: bytes) -> tuple[tuple | None, str] | None:
    if len(raw) < 10 or raw[:6] != b"\x93NUMPY":
        return None
    major = raw[6]
    if major == 1:
        start, length = 10, int.from_bytes(raw[8:10], "little")
    elif major in (2, 3):
        if len(raw) < 12:
            return None
        start, length = 12, int.from_bytes(raw[8:12], "little")
    else:
        return None
    try:
        header = ast.literal_eval(raw[start:start + length].decode("latin1").strip())
    except (ValueError, SyntaxError):
        return None
    return header.get("shape"), str(header.get("descr", ""))


def npz_state_space(path: Path) -> dict | None:
    """Recognize an NPZ holding A/B/C without importing numpy."""
    if not zipfile.is_zipfile(path):
        return None
    shapes: dict[str, tuple | None] = {}
    structured: set[str] = set()
    try:
        with zipfile.ZipFile(path) as archive:
            members = set(archive.namelist())
            if not {"A.npy", "B.npy", "C.npy"} <= members:
                return None
            for key in STATE_SPACE_KEYS:
                member = f"{key}.npy"
                if member not in members:
                    continue
                with archive.open(member) as stream:
                    parsed = _npy_header(stream.read(4096))
                if parsed is None:
                    continue
                shapes[key] = parsed[0]
                if parsed[1].startswith("["):
                    structured.add(key)
    except (OSError, zipfile.BadZipFile, KeyError):
        return None
    a_shape = shapes.get("A")
    if a_shape is None:
        return None
    b_shape = shapes.get("B")
    c_shape = shapes.get("C")
    square = len(a_shape) == 2 and a_shape[0] == a_shape[1]
    triplet = "A" in structured and len(a_shape) == 1
    if not (square or triplet):
        return None
    return {
        "file": path.name,
        "order": a_shape[0] if square else None,
        "inputs": b_shape[1] if b_shape is not None and len(b_shape) == 2 else None,
        "outputs": c_shape[0] if c_shape is not None and len(c_shape) == 2 else None,
        "structured_coo": triplet,
        "variables": {key: shapes[key] for key in STATE_SPACE_KEYS if key in shapes},
    }


def detect(path: Path) -> tuple[str, dict]:
    if path.is_file():
        state_space = state_space_evidence(path)
        if state_space:
            return state_space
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
        detected_format = adapter_format(path)
        if detected_format:
            return "format_adapter", {
                "file": str(path), "format": detected_format,
            }
        if path.suffix.lower() in (".vtu", ".vtp", ".vtk"):
            return "single_mesh_file", {"file": path.name}
        if path.suffix.lower() in (".foam", ".openfoam") or path.name.endswith(".OpenFOAM"):
            return "openfoam_case", {"marker": path.name}
        return "unknown_file", {"suffix": path.suffix}

    names = {item.name for item in path.iterdir()}
    dynamic_scenarios = []
    nested_packages = []
    for child in path.iterdir():
        if not child.is_dir():
            continue
        child_files = {item.name for item in child.iterdir() if item.is_file()}
        if (any(name.endswith("_exc.csv") for name in child_files)
                and any(name.endswith("_out.csv") for name in child_files)):
            dynamic_scenarios.append(child.name)
        if child.name == "2_TwinBuilder_files":
            for sub in child.iterdir():
                if not sub.is_dir():
                    continue
                sub_files = {item.name for item in sub.iterdir() if item.is_file()}
                sub_dirs = {item.name for item in sub.iterdir() if item.is_dir()}
                direct_marker = bool({
                    "Snapshots", "doe.csv", "settings.json", "dataInfo.txt",
                    "Input_PortNames.txt", "inputs.dat", "outputs.dat",
                } & sub_files)
                scenario_marker = (
                    any(name.endswith("_exc.csv") for name in sub_files)
                    and any(name.endswith("_out.csv") for name in sub_files)
                )
                nested_marker = bool({
                    "Snapshots", "doe.csv", "settings.json", "dataInfo.txt",
                    "Input_PortNames.txt", "inputs.dat", "outputs.dat",
                } & sub_dirs)
                grandchildren = [item for item in sub.iterdir() if item.is_dir()]
                nested_scenario = any(
                    (grandchild / f"{grandchild.name}_exc.csv").is_file()
                    and (grandchild / f"{grandchild.name}_out.csv").is_file()
                    for grandchild in grandchildren
                )
                if direct_marker or scenario_marker or nested_marker or nested_scenario:
                    nested_packages.append(f"{child.name}/{sub.name}")
    if "system" in names and (
        "constant" in names
        or any(name.endswith(".foam") or name.endswith(".OpenFOAM") for name in names)
    ):
        return "openfoam_case", {"top": sorted(names)[:12]}
    if {
        "Snapshots", "doe.csv", "settings.json", "dataInfo.txt",
        "Input_PortNames.txt", "inputs.dat", "outputs.dat",
    } & names or \
            any(name.endswith("_exc.csv") or name.endswith("_out.csv") for name in names) or \
            dynamic_scenarios or nested_packages:
        evidence = {"top": sorted(names)[:12]}
        if dynamic_scenarios:
            evidence["scenario_dirs"] = sorted(dynamic_scenarios)[:8]
        if nested_packages:
            evidence["package_dirs"] = sorted(nested_packages)[:8]
        return "twin_builder_package", evidence
    if "manifest.json" in names and "samples" in names:
        return "mesh_dataset_manifest", {"manifest": "manifest.json"}
    if any(name.endswith(".data") for name in names):
        return "simcenter_scalar_table", {
            "files": [name for name in names if name.endswith(".data")][:4]
        }
    adapter_files = []
    for name in sorted(names):
        candidate = path / name
        detected_format = adapter_format(candidate) if candidate.is_file() else None
        if detected_format:
            adapter_files.append((str(candidate), detected_format))
    if adapter_files:
        file_name, detected_format = adapter_files[0]
        return "format_adapter", {
            "file": file_name,
            "format": detected_format,
            "n_candidate_files": len(adapter_files),
        }
    splits = {item.name for item in path.iterdir() if item.is_dir()}
    dir_names = {name for name in names if (path / name).is_dir()}
    if {"configs", "code", "data"} <= dir_names:
        return "training_package", {"top": sorted(names)[:6]}
    if {"train", "test"} <= splits:
        return "mesh_dataset_split_dirs", {"dirs": sorted(splits)[:8]}
    state_space = state_space_evidence(path)
    if state_space:
        return state_space
    vtu = list(path.glob("*.vtu")) + list(path.glob("*.vtp"))
    if vtu:
        return "mesh_files_dir", {"n_files": len(vtu)}
    base_depth = len(path.parts)
    for current, dirs, files in os.walk(path):
        depth = len(Path(current).parts) - base_depth
        dirs[:] = [name for name in dirs if name not in PRUNED_DIRECTORY_NAMES]
        if depth >= DETECT_MAX_DEPTH:
            dirs[:] = []
        if any(item == "meta.json" for item in files) and any(
            item.endswith(".tfrecord") for item in files
        ):
            tf_count = sum(1 for item in files if item.endswith(".tfrecord"))
            return "tfrecord_mgn_dataset", {
                "meta": os.path.join(current, "meta.json"),
                "n_tfrecords": tf_count,
            }
    mesh_subdirs = []
    mesh_formats: set[str] = set()
    json_files = []
    n_json_cases = 0
    for child in sorted(path.iterdir()):
        if not child.is_dir():
            continue
        meshes = list(child.glob("*.vtu")) + list(child.glob("*.vtp"))
        if meshes:
            mesh_subdirs.append(child.name)
            mesh_formats.update(item.suffix.lower().lstrip(".") for item in meshes)
            sample_json = sorted(item.name for item in child.glob("*.json"))
            if sample_json:
                n_json_cases += 1
                json_files.extend(sample_json)
    if len(mesh_subdirs) >= 2:
        return "parametric_mesh_series", {
            "n_cases": len(mesh_subdirs),
            "sample_dirs": sorted(mesh_subdirs)[:6],
            "formats": sorted(mesh_formats) or ["vtu", "vtp"],
            "json_files": sorted(set(json_files))[:12],
            "n_json_cases": n_json_cases,
        }
    vtk_files = sorted(path.glob("*.vtk"))
    if len(vtk_files) >= 2:
        point_counts = []
        for mesh_file in vtk_files[:3] + vtk_files[-3:]:
            try:
                with open(mesh_file, "rb") as stream:
                    head = stream.read(300).decode("ascii", errors="replace")
                for line in head.split("\n"):
                    if line.strip().startswith("POINTS"):
                        point_counts.append(int(line.split()[1]))
                        break
            except (OSError, ValueError, IndexError):
                continue
        geometry_varying = len(set(point_counts)) > 1 if point_counts else None
        return "parametric_vtk_series", {
            "n_files": len(vtk_files),
            "sample_point_counts": point_counts,
            "geometry_varying": geometry_varying,
        }
    return "unknown_dir", {"top": sorted(names)[:12]}


def config_to_kind(cfg: dict) -> str:
    package = str(cfg.get("package_type", "")).strip().lower()
    if package in CONFIG_PKG_ROUTE:
        return package
    if "splits" in cfg:
        return "mesh_dataset_split_dirs"
    if "field_names" in cfg and "trajectory_length" in cfg:
        return "tfrecord_mgn_dataset"
    if "cases" in cfg or "manifest" in cfg:
        return "mesh_files_dir"
    if "files" in cfg or "file" in cfg:
        return "simcenter_scalar_table"
    return ""
