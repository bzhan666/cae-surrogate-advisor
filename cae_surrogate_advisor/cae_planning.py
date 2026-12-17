"""G2/G3 route resolution and open-source training planning."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .cae_detection import (
    KIND_ROUTE_TABLE,
    config_to_kind,
    detect,
)
from .cae_route_specs import (
    ROUTE_ALTERNATIVE_PACKAGES,
    ROUTE_ARCHITECTURE,
    ROUTE_IMPLEMENTATION_RECIPES,
    ROUTE_LIBRARIES_DETAIL,
    ROUTE_PRIMARY_PACKAGES,
    ROUTE_REFERENCE_TUTORIALS,
)
from .cae_runtime import LIBRARY_SPECS, installed, route_feasibility, scripts_dir

SCRIPTS = scripts_dir()
PROJECT_ROOT = SCRIPTS.parent


def resolve_config(config: str) -> Path:
    cfg_path = Path(config).expanduser()
    if not cfg_path.exists():
        cfg_path = SCRIPTS / "examples" / config
    return cfg_path.resolve()


def resolve_data_root(cfg_path: Path, cfg: dict) -> Path:
    value = cfg.get("data_root")
    if not value:
        return cfg_path.parent
    root = Path(value).expanduser()
    if not root.is_absolute():
        root = cfg_path.parent / root
    return root.resolve() if root.exists() else cfg_path.parent


def resolve_path(base: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def count_numeric_rows(path: Path) -> int | None:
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


def glob_case_files(root: Path, pattern: str) -> list[Path]:
    expanded = pattern.replace("{sid}", "*")
    path = Path(expanded)
    if path.is_absolute():
        search_root, relative = path.parent, path.name
    else:
        search_root, relative = root, expanded
    return [item for item in search_root.glob(relative) if item.is_file()]


def manifest_rows(cfg_path: Path, cfg: dict) -> tuple[Path, list[dict]] | None:
    value = cfg.get("manifest")
    if not value:
        return None
    root = resolve_data_root(cfg_path, cfg)
    manifest_path = resolve_path(root, value)
    if not manifest_path.exists():
        return None
    data = json.loads(manifest_path.read_text(encoding="utf8"))
    rows = data.get("samples", data) if isinstance(data, dict) else data
    if not isinstance(rows, list):
        return None
    return root, [row for row in rows if isinstance(row, dict)]


def count_training_samples(cfg_path: Path, cfg: dict) -> dict:
    pkg = str(cfg.get("package_type", "")).strip().lower()
    if pkg == "response_surface":
        root = resolve_data_root(cfg_path, cfg)
        total = count_numeric_rows(root / cfg.get("inputs_file", "inputs.dat"))
        tr = cfg.get("train_indices")
        va = cfg.get("validation_indices", cfg.get("test_indices"))
        if tr is not None:
            n_train = len({int(index) for index in tr})
            n_test = (
                len({int(index) for index in va})
                if va is not None
                else (total - n_train if total is not None else None)
            )
            return {
                "n_train": n_train,
                "n_test": n_test,
                "source": "response surface explicit split",
            }
        return {
            "n_train": total,
            "n_test": None,
            "source": "response surface (LOO over all design points)",
        }

    if pkg == "static_rom":
        root = resolve_data_root(cfg_path, cfg)
        doe = root / "doe.csv"
        if not doe.is_file():
            for sub in sorted(root.glob("2_TwinBuilder_files/*")):
                if (sub / "doe.csv").is_file():
                    root = sub
                    doe = sub / "doe.csv"
                    break
        lines = (
            [
                line.strip()
                for line in doe.read_text(encoding="utf-8-sig").splitlines()
                if line.strip()
            ]
            if doe.is_file()
            else []
        )
        total = max(len(lines) - 1, 0) if lines else None
        tr = cfg.get("train_indices")
        va = cfg.get("validation_indices", cfg.get("test_indices"))
        if tr is not None:
            n_train = len({int(index) for index in tr})
            n_test = (
                len({int(index) for index in va})
                if va is not None
                else (total - n_train if total is not None else None)
            )
            return {
                "n_train": n_train,
                "n_test": n_test,
                "source": "static rom explicit split",
            }
        if str(cfg.get("evaluation", "auto")).lower() != "loo":
            for rom_file in sorted(root.glob("roms/*.rom")):
                raw = rom_file.read_bytes()
                if len(raw) >= 12:
                    json_size = int.from_bytes(raw[4:8], "little")
                    chunk = raw[8:8 + json_size]
                    end = chunk.rfind(b"}")
                    if end >= 0:
                        try:
                            header = json.loads(
                                chunk[:end + 1].decode("utf-8", errors="replace")
                            )
                            learned = header.get("svdLearnSnapshots") or header.get(
                                "buildLearnSnapshots"
                            )
                            if (
                                isinstance(learned, list)
                                and learned
                                and total is not None
                            ):
                                n_train = len({int(index) for index in learned})
                                return {
                                    "n_train": n_train,
                                    "n_test": total - n_train,
                                    "source": (
                                        f"{rom_file.name} svdLearnSnapshots"
                                    ),
                                }
                        except Exception:
                            pass
        return {
            "n_train": total,
            "n_test": None,
            "source": "static rom (LOO over all snapshots)",
        }

    if "files" in cfg:
        train_path = resolve_path(cfg_path.parent, cfg["files"]["train"])
        validation_value = cfg["files"].get("validation") or cfg["files"].get("test")
        validation_path = (
            resolve_path(cfg_path.parent, validation_value)
            if validation_value
            else None
        )
        return {
            "n_train": count_numeric_rows(train_path),
            "n_test": count_numeric_rows(validation_path) if validation_path else None,
            "source": "scalar table",
        }

    if "file" in cfg:
        table_path = resolve_path(cfg_path.parent, cfg["file"])
        total = count_numeric_rows(table_path)
        fraction = float(cfg.get("split", {}).get("train_fraction", 0.7))
        split_n_train = int(total * fraction) if total is not None else None
        return {
            "n_train": split_n_train,
            "n_test": (
                total - (split_n_train or 0)
                if total is not None
                else None
            ),
            "source": "single scalar table split",
        }

    manifest = manifest_rows(cfg_path, cfg)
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
        root = resolve_data_root(cfg_path, cfg)

        def count_split(name: str) -> int | None:
            split = cfg["splits"].get(name)
            if not split:
                return None
            patterns = split.get("pattern") if isinstance(split, dict) else split
            if isinstance(patterns, str):
                patterns = [patterns]
            files: list[Path] = []
            for pattern in patterns or []:
                files.extend(glob_case_files(root, pattern))
            return len({item.resolve() for item in files})

        return {
            "n_train": count_split("train"),
            "n_test": count_split("test") or count_split("validation"),
            "source": "split file patterns",
        }

    return {"n_train": None, "n_test": None, "source": "unknown"}


def first_training_case(cfg_path: Path, cfg: dict) -> Path | None:
    root = resolve_data_root(cfg_path, cfg)
    manifest = manifest_rows(cfg_path, cfg)
    if manifest:
        _, rows = manifest
        split_key = cfg.get("split_key", "split")
        train_rows = [row for row in rows if row.get(split_key) == "train"]
        if train_rows:
            sample_id = train_rows[0].get("sample_id") or train_rows[0].get("id")
            pattern = cfg.get("cases", {}).get("pattern")
            if sample_id and pattern:
                return resolve_path(root, pattern.format(sid=sample_id))

    split = cfg.get("splits", {}).get("train")
    if split:
        pattern = split.get("pattern") if isinstance(split, dict) else split
        if isinstance(pattern, str):
            files = glob_case_files(root, pattern)
            return files[0] if files else None
    return None


def count_input_parameters(cfg_path: Path, cfg: dict) -> int | None:
    pkg = str(cfg.get("package_type", "")).strip().lower()
    if pkg == "response_surface":
        root = resolve_data_root(cfg_path, cfg)
        inputs_file = root / cfg.get("inputs_file", "inputs.dat")
        if inputs_file.is_file():
            for line in inputs_file.read_text(encoding="utf-8-sig").splitlines():
                text = line.strip()
                if text and not text.startswith(("#", "//")):
                    delimiter = ";" if ";" in text else ("," if "," in text else None)
                    tokens = (
                        [item.strip() for item in text.split(delimiter) if item.strip()]
                        if delimiter
                        else text.split()
                    )
                    return len(tokens)
    if pkg == "static_rom":
        root = resolve_data_root(cfg_path, cfg)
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
                row = [item.strip() for item in lines[1].split(";") if item.strip()]
                numeric_columns = 0
                for token in row:
                    try:
                        float(token)
                        numeric_columns += 1
                    except ValueError:
                        pass
                return numeric_columns or None

    if cfg.get("input_columns"):
        return len(cfg["input_columns"])

    inputs = cfg.get("inputs", {})
    keys = inputs.get("keys")
    if keys:
        return len(keys)

    if inputs.get("type") == "loads_json" and inputs.get("key"):
        case_path = first_training_case(cfg_path, cfg)
        if case_path and case_path.exists():
            loads_path = case_path.parent / "loads.json"
            if loads_path.exists():
                data = json.loads(loads_path.read_text(encoding="utf8"))
                value = data.get(inputs["key"])
                if value is not None:
                    return len(value) if hasattr(value, "__len__") else 1
    return None


def loss_design(route: str, goal: str) -> dict:
    if route == "D":
        return {
            "type": "per_case_physical_relative_error",
            "formula": "0.5 * (||dU||²/||U||² + ||dS||²/||S||²)",
            "rationale": (
                "cross-case magnitude variation makes pooled z-score MSE "
                "unreliable"
            ),
        }
    if route == "B":
        return {
            "type": "reduced_coefficient_regression",
            "formula": "normalized coefficient MSE or per-mode relative error",
            "rationale": (
                "the field reconstruction is linear after POD, so the "
                "regression loss belongs on the coefficients"
            ),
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
            "rationale": (
                "a small projection residual must still be checked after "
                "reconstruction"
            ),
        }
    return {
        "type": "least_squares",
        "formula": "train-only standardized affine least squares",
        "rationale": "Route A ships the fitted basis and does not require training",
    }


def acceptance_checklist(route: str) -> list[str]:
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


def auto_route(g1_config: str) -> dict:
    feasibility = route_feasibility()
    raw_path = Path(g1_config).expanduser()
    discover_hint = (
        "; consult references/PHYSICSNEMO_EXAMPLES.md or "
        "physicsnemo-discover skill for model pairing"
    )

    def match_entry(kind: str) -> dict | None:
        entry: dict[str, Any] | None = KIND_ROUTE_TABLE.get(kind)
        if not entry:
            return None
        routes_for_kind = list(entry["routes"])
        route_reason = str(entry["reason"])
        if not routes_for_kind:
            return {"route": None, "reason": route_reason}
        for route in routes_for_kind:
            if feasibility[route]["feasible"]:
                reason = (
                    route_reason + discover_hint
                    if route == "D"
                    else route_reason
                )
                return {"route": route, "reason": reason}
        return {
            "route": None,
            "reason": f"{kind} detected but no matching route is feasible",
        }

    if raw_path.is_dir() or (
        raw_path.is_file()
        and raw_path.suffix.lower() in (".vtk", ".vtu", ".vtp")
    ):
        kind, _ = detect(raw_path)
        matched = match_entry(kind)
        if matched:
            return matched

    cfg_path = resolve_config(g1_config)
    if not cfg_path.exists():
        return {"route": None, "reason": f"config not found: {g1_config}"}
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf8"))
    except Exception as exc:
        return {"route": None, "reason": f"config not valid JSON: {exc}"}
    matched = match_entry(config_to_kind(cfg))
    if matched:
        return matched

    return {
        "route": None,
        "reason": (
            "cannot determine route from data layout; provide an explicit "
            "route or a G1 config for data-driven recommendation"
        ),
    }


def plan_training_impl(
    g1_config: str,
    route: str = "",
    goal: str = "both",
    gpu: str = "",
    max_epochs: int = 300,
    training_entrypoint: str = "",
) -> dict:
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
        auto_route_info = auto_route(g1_config)
        if not auto_route_info.get("route"):
            return {"error": auto_route_info.get("reason", "cannot auto-route")}
        route = auto_route_info["route"]
    if route not in ROUTE_ARCHITECTURE:
        return {"error": f"unknown route {route!r}; use AUTO/A/B/C/D/E/F"}

    cfg_path = resolve_config(g1_config)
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
                "installed": installed(package),
                "install": LIBRARY_SPECS[package]["install"],
                "role": LIBRARY_SPECS[package]["role"],
            }
            for package in ROUTE_PRIMARY_PACKAGES[route]
        ],
        "alternatives": [
            {
                "package": package,
                "module": LIBRARY_SPECS[package]["module"],
                "installed": installed(package),
                "install": LIBRARY_SPECS[package]["install"],
                "role": LIBRARY_SPECS[package]["role"],
            }
            for package in ROUTE_ALTERNATIVE_PACKAGES[route]
        ],
        "implementation_recipe": ROUTE_IMPLEMENTATION_RECIPES[route],
    }
    sample_counts = count_training_samples(cfg_path, cfg)
    n_train = sample_counts["n_train"]
    n_params = count_input_parameters(cfg_path, cfg)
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
        }.get(
            goal,
            "state whether the target is local stress, global displacement, "
            "or both",
        )
    else:
        goal_guidance = ROUTE_LIBRARIES_DETAIL[route]["primary"]

    entrypoint_path = (
        resolve_path(cfg_path.parent, training_entrypoint)
        if training_entrypoint
        else None
    )
    commands: dict[str, Any] = {}
    if route in ("A", "B", "C", "E"):
        commands["mcp"] = {
            "tool": "fit_surrogate",
            "arguments": {
                "route": route,
                "data_dir": str(resolve_data_root(cfg_path, cfg)),
                "export_formats": "onnx",
            },
            "note": (
                "dataset layout: train/inputs.csv + outputs.csv (+time.csv) "
                "or samples.npz, optional validation/; "
                "loaders/twin_builder_exports.py converts producer exports"
            ),
        }
    elif route == "D" and entrypoint_path and entrypoint_path.exists():
        case_dir = cfg_path.parent
        docker_image = ROUTE_LIBRARIES_DETAIL[route].get(
            "docker_image",
            "nvcr.io/nvidia/physicsnemo/physicsnemo:26.03",
        )
        commands = {
            "docker_argv": [
                "docker", "run", "--rm", "--gpus", "all", "--ipc=host",
                "-v", f"{case_dir}:/data/case:ro",
                "-v", f"{PROJECT_ROOT}:/work:ro", "-w", "/work",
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

    if route in ("A", "B", "C", "E"):
        executable = True
    elif route == "D":
        executable = bool(commands)
    else:
        executable = False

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
    if route == "D" and not commands:
        gaps.append(
            "training entrypoint was not provided or does not exist; "
            "no executable command was generated"
        )
    if route == "F":
        gaps.append(
            "route F is plan-only: projection ROM needs the pyMOR solver "
            "environment; no MCP fitter is provided"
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
        "loss_design": loss_design(route, goal),
        "normalization": (
            "train-only z-score per input and output channel"
            if route != "A"
            else "train-only affine standardization baked into the G1 basis"
        ),
        "bc_enforcement": (
            "apply identical hard Dirichlet constraints in training, "
            "validation and export"
            if route in ("D", "F")
            else None
        ),
        "training_config": (
            None
            if route == "A"
            else {
                "optimizer": "AdamW",
                "lr_schedule": "cosine decay",
                "epochs": max_epochs,
                "batch_size": 1,
                "amp": "bf16" if route == "D" else "not required",
                "device": gpu or "select from availability probe",
            }
        ),
        "commands": commands,
        "executable": executable,
        "reference_tutorials": ROUTE_REFERENCE_TUTORIALS[route],
        "docker_needed": bool(
            ROUTE_LIBRARIES_DETAIL[route]["docker_needed"] and not gpu
        ),
        "acceptance_checklist": acceptance_checklist(route),
        "gaps": gaps,
    }
