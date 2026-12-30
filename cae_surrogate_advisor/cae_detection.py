"""Format and package-layout detection for the CAE Surrogate Advisor."""
from __future__ import annotations

import ast
import json
import math
import os
import zipfile
from pathlib import Path
from typing import Any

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
        "reason": (
            "mesh dataset with train/test splits (geometry-varying); Route B "
            "baseline after the G1 verdict, Route D hand-off for "
            "geometry-varying fields"
        ),
    },
    "mesh_dataset_manifest": {
        "routes": ["A", "B", "D"],
        "reason": (
            "fixed-mesh parametric field dataset (manifest + samples); "
            "EXACT -> A, NOT_LINEAR low-rank -> B, high-rank -> D"
        ),
    },
    "mesh_files_dir": {
        "routes": ["A", "B", "D"],
        "reason": (
            "fixed-mesh field files; EXACT -> A, NOT_LINEAR low-rank -> B, "
            "high-rank -> D"
        ),
    },
    "simcenter_scalar_table": {
        "routes": ["E"],
        "reason": "scalar table; response surface",
    },
    "twin_builder_package": {
        "routes": ["C", "D"],
        "reason": (
            "Twin Builder dynamic package (scenario _exc/_out time series, LPV "
            "dataInfo or thermal-id step responses); transient dynamics -> "
            "Route C"
        ),
    },
    "twin_builder_static_package": {
        "routes": ["A", "B"],
        "reason": (
            "Twin Builder Static ROM package (Snapshots + doe.csv); EXACT -> A, "
            "NOT_LINEAR low-rank -> B; a scalar QOI is derived from the "
            "predicted field"
        ),
    },
    "twin_builder_response_surface": {
        "routes": [],
        "scalar_routes": ["E"],
        "reason": (
            "Twin Builder Response Surface package (inputs.dat/outputs.dat); "
            "scalar QOI -> Route E"
        ),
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
    "static_rom": "twin_builder_static_package",
    "response_surface": "twin_builder_response_surface",
}

STATE_SPACE_KEYS = ("A", "B", "C", "D", "E")
RED_PROJECT_TYPE = "STATESPACE"

# Twin Builder exports: a Static ROM package carries field snapshots and a
# DOE; a dynamic package carries scenario time series, LPV training files or
# thermal-id step responses; a Response Surface package is a scalar table.
TB_FIELD_MARKERS = frozenset({"Snapshots", "doe.csv"})
TB_SCALAR_MARKERS = frozenset({"inputs.dat", "outputs.dat"})
TB_DYNAMIC_MARKERS = frozenset({"dataInfo.txt", "Input_PortNames.txt"})
TB_PACKAGE_ROLES = ("dynamic", "static", "response_surface")
TB_ROLE_KIND = {
    "dynamic": "twin_builder_package",
    "static": "twin_builder_static_package",
    "response_surface": "twin_builder_response_surface",
}
TB_PACKAGE_KINDS = tuple(TB_ROLE_KIND.values())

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


def _tfrecord_meta(directory: Path) -> bool:
    """A MeshGraphNet-style dataset directory: ``meta.json`` beside the shards."""
    if not directory.is_dir() or not (directory / "meta.json").is_file():
        return False
    return any(item.is_file() and item.suffix.lower() in (".tfrecord", ".tfrec")
               for item in directory.iterdir())


def _tfrecord_evidence(directory: Path, file: Path | None = None) -> dict:
    shards = [item.name for item in directory.iterdir()
              if item.is_file() and item.suffix.lower() in (".tfrecord", ".tfrec")]
    evidence: dict = {"meta": str(directory / "meta.json"), "n_tfrecords": len(shards)}
    if file is not None:
        evidence["file"] = str(file)
    return evidence


def _has_scenario_files(files: set[str]) -> bool:
    return (any(name.endswith("_exc.csv") for name in files)
            and any(name.endswith("_out.csv") for name in files))


def _scenario_dir(directory: Path) -> bool:
    """A Dynamic ROM scenario directory: ``<name>/<name>_{exc,out}.csv``."""
    return ((directory / f"{directory.name}_exc.csv").is_file()
            and (directory / f"{directory.name}_out.csv").is_file())


def _tb_package_role(directory: Path) -> str | None:
    """Classify one Twin Builder package directory from its own evidence."""
    try:
        entries = list(directory.iterdir())
    except OSError:
        return None
    files = {item.name for item in entries if item.is_file()}
    dirs = {item.name for item in entries if item.is_dir()}
    if _has_scenario_files(files):
        return "dynamic"
    if any(_scenario_dir(directory / name) for name in dirs):
        return "dynamic"
    if TB_FIELD_MARKERS & (files | dirs):
        return "static"
    if TB_SCALAR_MARKERS <= files:
        return "response_surface"
    if TB_DYNAMIC_MARKERS & files:
        return "dynamic"
    return None


def _twin_builder_role(path: Path) -> tuple[str | None, dict]:
    """Classify a Twin Builder export root: itself, direct children, or
    grandchildren (``2_TwinBuilder_files/<pkg>``, ``Input files/<scenario>``,
    ``<LTI variant>/<method>``). Dynamic wins over static on mixed roots."""
    evidence: dict = {"top": sorted(item.name for item in path.iterdir())[:12]}
    roles: list[str] = []
    own = _tb_package_role(path)
    if own:
        roles.append(own)
    children = sorted(child for child in path.iterdir() if child.is_dir())
    for child in children:
        if _scenario_dir(child):
            roles.append("dynamic")
            evidence.setdefault("scenario_dirs", []).append(child.name)
            continue
        role = _tb_package_role(child)
        if role:
            roles.append(role)
            evidence.setdefault("package_dirs", []).append(child.name)
    for child in children:
        for grand in sorted(item for item in child.iterdir() if item.is_dir()):
            if _scenario_dir(grand):
                roles.append("dynamic")
                evidence.setdefault("scenario_dirs", []).append(f"{child.name}/{grand.name}")
                continue
            role = _tb_package_role(grand)
            if role:
                roles.append(role)
                evidence.setdefault("package_dirs", []).append(f"{child.name}/{grand.name}")
    for key in ("scenario_dirs", "package_dirs"):
        if key in evidence:
            evidence[key] = evidence[key][:8]
    for role in TB_PACKAGE_ROLES:
        if role in roles:
            return role, evidence
    return None, evidence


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
        if (path.suffix.lower() in (".tfrecord", ".tfrec")
                and _tfrecord_meta(path.parent)):
            return "tfrecord_mgn_dataset", _tfrecord_evidence(path.parent, path)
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
    if _tfrecord_meta(path):
        return "tfrecord_mgn_dataset", _tfrecord_evidence(path)
    if "system" in names and (
        "constant" in names
        or any(name.endswith(".foam") or name.endswith(".OpenFOAM") for name in names)
    ):
        return "openfoam_case", {"top": sorted(names)[:12]}
    tb_role, tb_evidence = _twin_builder_role(path)
    if tb_role:
        kind = TB_ROLE_KIND[tb_role]
        return kind, {"package_role": tb_role, **tb_evidence}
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
        return CONFIG_PKG_ROUTE[package]
    if "splits" in cfg:
        return "mesh_dataset_split_dirs"
    if "field_names" in cfg and "trajectory_length" in cfg:
        return "tfrecord_mgn_dataset"
    if "cases" in cfg or "manifest" in cfg:
        return "mesh_files_dir"
    if "files" in cfg or "file" in cfg:
        return "simcenter_scalar_table"
    return ""


_IDENTIFIER_KEYS = frozenset({"id", "sample_id", "case_id", "index", "name"})
_PARAM_FILE_NAMES = ("params.json", "parameters.json", "inputs.json")


def _numeric_value(value: Any) -> float | None:
    """Parse numbers stored as numbers or numeric strings (SHIFT-Pump style)."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            number = float(text)
        except ValueError:
            return None
        return number if math.isfinite(number) else None
    return None


def sample_param_summary(root: Path, max_samples: int = 64) -> dict[str, Any]:
    """Summarize per-sample param JSON files.

    Missing a numeric-string design table is the Pump-sample failure: every
    design parameter was stored as a string, so a type check that only
    accepted ``int``/``float`` skipped all of them and kept only the numeric
    physics constants (which were constant across the dataset).  This scanner
    coerces numeric strings, drops columns that do not vary, and reports
    keys that collide case-insensitively.
    """
    param_files: list[Path] = []
    seen: set[Path] = set()
    for name in _PARAM_FILE_NAMES:
        for pattern in (f"*/{name}", f"*/*/{name}"):
            for candidate in sorted(root.glob(pattern)):
                resolved = candidate.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    param_files.append(candidate)
    param_files = param_files[:max_samples]

    values: dict[str, list[float]] = {}
    outputs: set[str] = set()
    duplicate_groups: set[tuple[str, ...]] = set()
    scanned = 0
    for params_path in param_files:
        try:
            data = json.loads(params_path.read_text(encoding="utf-8-sig"))
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        scanned += 1
        by_lower: dict[str, list[str]] = {}
        for key in data:
            by_lower.setdefault(str(key).lower(), []).append(str(key))
        for group in by_lower.values():
            if len(group) > 1:
                duplicate_groups.add(tuple(sorted(group)))
        raw_items: list[tuple[Any, Any]] = []
        if isinstance(data.get("inputs"), dict):
            raw_items.extend(data["inputs"].items())
        if isinstance(data.get("outputs"), dict):
            outputs.update(str(key) for key in data["outputs"])
        for key, value in data.items():
            if key in ("inputs", "outputs") or str(key).lower() in _IDENTIFIER_KEYS:
                continue
            raw_items.append((key, value))
        for key, value in raw_items:
            number = _numeric_value(value)
            if number is not None:
                values.setdefault(str(key), []).append(number)
            elif isinstance(value, list) and value:
                parsed_list: list[float] = []
                for item in value:
                    parsed = _numeric_value(item)
                    if parsed is None:
                        parsed_list = []
                        break
                    parsed_list.append(parsed)
                if parsed_list:
                    for index, item in enumerate(parsed_list):
                        values.setdefault(f"{key}[{index}]", []).append(item)
            elif (
                isinstance(value, dict)
                and value
                and all(_numeric_value(item) is not None for item in value.values())
            ):
                outputs.add(str(key))
        for qoi_path in sorted(params_path.parent.glob("*.json")):
            if qoi_path.name in _PARAM_FILE_NAMES:
                continue
            try:
                payload = json.loads(qoi_path.read_text(encoding="utf-8-sig"))
            except Exception:
                continue
            if isinstance(payload, dict):
                for key, value in payload.items():
                    if _numeric_value(value) is not None:
                        outputs.add(str(key))

    varying: list[str] = []
    constant: list[str] = []
    for key, series in values.items():
        if len(series) < 2:
            varying.append(key)
            continue
        low, high = min(series), max(series)
        tolerance = 1e-12 * max(1.0, abs(low), abs(high))
        if high - low > tolerance:
            varying.append(key)
        else:
            constant.append(key)
    varying.sort()
    constant.sort()
    return {
        "inputs": varying[:32],
        "constant_inputs": constant[:32],
        "n_inputs": len(varying),
        "n_constant_inputs": len(constant),
        "outputs": sorted(outputs)[:32],
        "duplicate_keys_ignoring_case": [
            list(group) for group in sorted(duplicate_groups)
        ],
        "n_param_cases_scanned": scanned,
    }
