"""G2/G3 route resolution and open-source training planning."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from . import cae_docker
from .cae_detection import (
    KIND_ROUTE_TABLE,
    config_to_kind,
    detect,
    sample_param_summary,
)
from .cae_model_recommendation import recommend_route_d_models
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

TASK_INTENTS = ("scalar", "field", "both")
# A route serves an intent when its output can be that deliverable. The
# per-kind ``scalar_routes`` override handles datasets whose default route
# is field-only but which also carry scalar QOI (CRM-style sample folders).
SCALAR_ROUTES = frozenset({"A", "B", "C", "E", "F"})
FIELD_ROUTES = frozenset({"A", "B", "C", "D", "F"})
INTENT_GATES = {
    "scalar": (
        "scalar G1 (scalar_linearity_check) -> Route E/B; A when the map "
        "is affine"
    ),
    "field": (
        "geometry-varying G1 (VTP resample + affine + POD spectrum) -> "
        "Route B when the spectrum decays fast, else G3 (physicsnemo-discover, "
        "unverified fallback) -> Route D"
    ),
    "both": (
        "run both chains; scalar first (cheap, and its nonlinearity verdict "
        "is a prior for the field chain)"
    ),
}


def routes_for_intent(task_intent: str) -> frozenset[str] | None:
    if task_intent == "scalar":
        return SCALAR_ROUTES
    if task_intent == "field":
        return FIELD_ROUTES
    return None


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


def _load_scalar_table(cfg_path: Path, cfg: dict):
    """Load a named scalar snapshot table with the fitters' own loader.

    Returns ``None`` for anything that is not readable as a snapshot table
    of named scalar outputs (fields, trajectories, broken layouts).
    """
    from .scripts.route_fits._dataset import Dataset

    try:
        dataset = Dataset.load(resolve_data_root(cfg_path, cfg), {})
    except Exception:
        return None
    if dataset.layout != "snapshot" or dataset.n_points != 1:
        return None
    return dataset


def output_column_names(cfg_path: Path, cfg: dict) -> list[str] | None:
    """Named scalar output columns of a table (Route E fits one per call)."""
    table = _load_scalar_table(cfg_path, cfg)
    if table is None:
        return None
    names = [str(name) for name in table.output_names]
    return names or None


def count_numeric_rows(path: Path) -> int | None:
    if not path.exists() or not path.is_file():
        return None
    count = 0
    header_seen = False
    for line in path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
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
            # Tolerate a leading identifier column such as sample_id.
            try:
                [float(value) for value in tokens[1:] if value]
            except ValueError:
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
    data = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    rows = data.get("samples", data) if isinstance(data, dict) else data
    if not isinstance(rows, list):
        return None
    return root, [row for row in rows if isinstance(row, dict)]


def count_training_samples(cfg_path: Path, cfg: dict) -> dict:
    pkg = str(cfg.get("package_type", "")).strip().lower()
    if cfg_path.is_dir():
        kind, ev = detect(cfg_path)
        if kind == "parametric_mesh_series":
            return {
                "n_train": ev.get("n_cases"),
                "n_test": None,
                "source": "parametric sample folders (no producer split)",
            }
        if kind == "parametric_vtk_series":
            return {
                "n_train": ev.get("n_files"),
                "n_test": None,
                "source": "VTK series (no producer split)",
            }
        if kind == "state_space_lti":
            return {
                "n_train": None,
                "n_test": None,
                "source": (
                    "projection ROM from state-space matrices (no sampled "
                    "training set; the full-order model is the reference)"
                ),
                "order": ev.get("order"),
                "inputs": ev.get("inputs"),
                "outputs": ev.get("outputs"),
            }
        if kind == "twin_builder_response_surface":
            table = _load_scalar_table(cfg_path, cfg)
            if table is None:
                return {
                    "n_train": None, "n_test": None,
                    "source": "response surface (table could not be read)",
                }
            total: int | None = int(table.inputs.shape[0]) + (
                int(table.validation_inputs.shape[0])
                if table.validation_inputs is not None else 0
            )
            return {
                "n_train": total,
                "n_test": None,
                "source": "response surface (LOO over all design points)",
            }
        return {"n_train": None, "n_test": None, "source": "unknown directory layout"}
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
    if cfg_path.is_dir():
        kind, evidence = detect(cfg_path)
        if kind == "state_space_lti":
            return evidence.get("inputs")
        if kind == "twin_builder_response_surface":
            table = _load_scalar_table(cfg_path, cfg)
            return int(table.inputs.shape[1]) if table is not None else None
        return _directory_parameter_count(cfg_path)
    if cfg_path.is_file() and cfg_path.suffix.lower() in (".mat", ".red"):
        kind, evidence = detect(cfg_path)
        if kind == "state_space_lti":
            return evidence.get("inputs")
        return None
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
                data = json.loads(loads_path.read_text(encoding="utf-8-sig"))
                value = data.get(inputs["key"])
                if value is not None:
                    return len(value) if hasattr(value, "__len__") else 1
    return None


def _directory_parameter_count(root: Path) -> int | None:
    """Count varying numeric design parameters across per-sample JSON files."""
    summary = sample_param_summary(root)
    count = int(summary.get("n_inputs") or 0)
    return count or None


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
            "type": "step_response_relative_error",
            "formula": (
                "per input/output pair relL2 = ||y_rom - y_fom||_2 / "
                "||y_fom||_2 over the unit-step horizon, plus a stability "
                "check on the reduced spectrum"
            ),
            "rationale": (
                "a projection can interpolate its shifts exactly and still "
                "miss the transient; only the full-order step response closes "
                "the loop"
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
    if route == "F":
        return common + [
            "per input/output pair step-response relL2 against the full-order "
            "model over a horizon of at least 6x the slowest dominant time "
            "constant",
            "reduced spectrum stable (max Re(eig) < 0) at every candidate order",
            "order scan reported; select the smallest order inside the "
            "deployable threshold",
            "compare against the vendor ROM when a .red container is present",
            "export the reduced state space as npz + Modelica and verify the "
            "package-level step response",
        ]
    if route == "C":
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


def _kind_routes(kind: str, task_intent: str, g1_verdict: str = "") -> list[str]:
    """Routes a detected kind may use for the requested deliverable.

    Route A (affine static ROM) is only eligible when the G1 linearity gate
    reports EXACT.  With no verdict or a NOT_LINEAR verdict it is dropped, so
    the next candidate (POD/EZyRB for low-rank data, neural operators
    otherwise) carries the recommendation instead of an unverified affine fit.
    """
    entry = KIND_ROUTE_TABLE.get(kind)
    if not entry:
        return []
    if task_intent == "scalar" and entry.get("scalar_routes"):
        return list(entry["scalar_routes"])
    routes = list(entry["routes"])
    allowed = routes_for_intent(task_intent)
    if allowed is not None:
        routes = [route for route in routes if route in allowed]
    if "A" in routes and g1_verdict != "EXACT":
        routes = [route for route in routes if route != "A"]
    return routes


def _route_a_note(kind: str, task_intent: str, g1_verdict: str) -> str:
    """Why Route A is (or is not) among the candidates for this kind."""
    if "A" not in _kind_routes(kind, task_intent, "EXACT"):
        return ""
    if g1_verdict == "EXACT":
        return ""
    if g1_verdict == "NOT_LINEAR":
        return "Route A (affine static ROM) excluded: G1 reports NOT_LINEAR"
    return (
        "Route A (affine static ROM) is only eligible when G1 reports EXACT "
        "- pass g1_verdict from g1_linearity; without a verdict the next "
        "candidate is recommended"
    )


_LAYOUT_DATA_SUFFIXES = (
    ".vtk", ".vtu", ".vtp", ".mat", ".red", ".tfrecord", ".tfrec",
    ".csv", ".tsv", ".data",
)


def _unknown_dataset_kind_error(dataset_kind: str) -> dict:
    return {
        "error": (
            f"unknown dataset_kind {dataset_kind!r}; expected one of: "
            + ", ".join(sorted(KIND_ROUTE_TABLE))
        ),
    }


def auto_route(
    g1_config: str, task_intent: str = "", g1_verdict: str = "",
    dataset_kind: str = "",
) -> dict:
    """Recommend a route from the data layout, then by what is runnable here.

    Feasible routes win in kind-priority order; a route that is only feasible
    through its Docker image still counts and says so. When nothing is
    runnable on this machine the recommendation still names the data-driven
    route and reports ``feasible: False``: which algorithm fits the data must
    not depend on what happens to be installed.

    ``g1_verdict`` is the normalised G1 linearity verdict (``EXACT`` or
    ``NOT_LINEAR``; empty when G1 has not been run).  It gates Route A only.

    ``dataset_kind`` names a ``cae_detection`` layout kind explicitly when the
    heuristic does not recognise the layout yet.  The explicit kind wins and
    the result records ``detection_source: "parameter"``; when a layout is
    readable it also records whether the heuristic agrees.
    """
    verdict = str(g1_verdict or "").strip().upper()
    if verdict not in ("", "EXACT", "NOT_LINEAR"):
        return {
            "route": None,
            "reason": (
                f"unknown g1_verdict {g1_verdict!r}; use '' (G1 not run), "
                "EXACT or NOT_LINEAR"
            ),
        }
    explicit_kind = str(dataset_kind or "").strip()
    if explicit_kind and explicit_kind not in KIND_ROUTE_TABLE:
        return _unknown_dataset_kind_error(explicit_kind) | {"route": None}
    feasibility = route_feasibility()
    raw_path = Path(g1_config).expanduser()
    discover_hint = (
        "; consult references/PHYSICSNEMO_EXAMPLES.md or "
        "physicsnemo-discover skill for model pairing"
    )
    source = ["parameter"] if explicit_kind else ["config"]

    def finish(result: dict) -> dict:
        result.setdefault("detection_source", source[0])
        result["g1_verdict"] = verdict or None
        return result

    def match_entry(kind: str) -> dict | None:
        entry: dict[str, Any] | None = KIND_ROUTE_TABLE.get(kind)
        if not entry:
            return None
        intent_routes = _kind_routes(kind, task_intent, "EXACT")
        routes_for_kind = _kind_routes(kind, task_intent, verdict)
        route_reason = str(entry["reason"])
        a_note = _route_a_note(kind, task_intent, verdict)
        if a_note:
            route_reason = f"{route_reason}; {a_note}"
        if not routes_for_kind:
            reason = route_reason
            if task_intent and not intent_routes:
                reason = f"{route_reason}; no route serves task_intent={task_intent!r}"
            return finish({
                "route": None, "kind": kind, "reason": reason,
                "intent_candidate_routes": intent_routes,
            })
        missing_installs: list[str] = []
        for route in routes_for_kind:
            availability = feasibility[route]
            if availability["feasible"]:
                reason = (
                    route_reason + discover_hint
                    if route == "D"
                    else route_reason
                )
                if availability.get("execution_mode") == "docker":
                    docker = availability["docker"]
                    reason += (
                        f"; the native stack is not installed - run_training("
                        f"runner='docker') uses image {docker['image']}"
                    )
                elif availability.get("feasible_via_docker"):
                    docker = availability["docker"]
                    reason += (
                        f"; the native stack is not installed and Docker image "
                        f"{docker['image']} is not pulled - run "
                        f"\"{docker['pull_command']}\" then run_training("
                        "runner='auto'), or pass runner='docker' to pull as "
                        "part of the job"
                    )
                matched: dict[str, Any] = {
                    "route": route,
                    "kind": kind,
                    "candidate_routes": routes_for_kind,
                    "intent_candidate_routes": intent_routes,
                    "feasible": True,
                    "reason": reason,
                    "execution_mode": availability.get("execution_mode"),
                }
                first = routes_for_kind[0]
                if route != first:
                    matched["fallback_from"] = first
                    matched["reason"] = (
                        f"{route_reason}; {first} is not runnable here, "
                        f"falling back to {route}"
                        + (discover_hint if route == "D" else "")
                    )
                    if availability.get("execution_mode") == "docker":
                        matched["reason"] += (
                            "; runs in Docker image "
                            f"{availability['docker']['image']}"
                        )
                return finish(matched)
            missing_installs.extend(availability["install_commands"])
        docker_hint = ""
        for route in routes_for_kind:
            availability = feasibility[route]
            if "docker" in availability and availability["docker"]["status"] != "ok":
                docker_hint = (
                    "; or install Docker to run route D inside image "
                    f"{availability['docker']['image']}"
                )
                break
        first = routes_for_kind[0]
        return finish({
            "route": first,
            "kind": kind,
            "candidate_routes": routes_for_kind,
            "intent_candidate_routes": intent_routes,
            "feasible": False,
            "execution_mode": None,
            "reason": (
                f"{route_reason}; {first} is the data-driven route but no "
                f"candidate ({', '.join(routes_for_kind)}) is runnable here "
                "until installed: "
                + "; ".join(dict.fromkeys(missing_installs))
                + docker_hint
            ),
        })

    if explicit_kind:
        matched = match_entry(explicit_kind)
        if matched:
            matched["detection_source"] = "parameter"
            if raw_path.exists() and (
                raw_path.is_dir()
                or raw_path.suffix.lower() in _LAYOUT_DATA_SUFFIXES
            ):
                heuristic_kind, _ = detect(raw_path)
                if heuristic_kind in KIND_ROUTE_TABLE:
                    matched["layout_detected_kind"] = heuristic_kind
                    matched["kind_agrees_with_heuristic"] = (
                        heuristic_kind == explicit_kind
                    )
                    if heuristic_kind != explicit_kind:
                        matched.setdefault("warnings", []).append(
                            f"dataset_kind={explicit_kind!r} was passed "
                            f"explicitly but the layout detects as "
                            f"{heuristic_kind!r}; the explicit kind wins - "
                            "confirm it describes the data"
                        )
            return finish(matched)
        return finish({
            "route": None, "kind": explicit_kind,
            "reason": f"dataset_kind {explicit_kind!r} has no route table entry",
        })

    if raw_path.is_dir() or (
        raw_path.is_file()
        and raw_path.suffix.lower() in _LAYOUT_DATA_SUFFIXES
    ):
        kind, _ = detect(raw_path)
        matched = match_entry(kind)
        if matched:
            matched["detection_source"] = "layout"
            return matched
        layout_kind: str | None = kind
    else:
        layout_kind = None

    cfg_path = resolve_config(g1_config)
    if not cfg_path.exists():
        return finish({"route": None, "reason": f"config not found: {g1_config}"})
    if cfg_path.is_dir():
        # A data directory may carry its own config.json (fixture and
        # exported-package convention); otherwise the layout said all it can.
        inner = cfg_path / "config.json"
        if inner.is_file():
            cfg_path = inner
        else:
            return finish({
                "route": None,
                "reason": (
                    f"cannot determine route from the data layout (detected "
                    f"kind {layout_kind!r}); pass a G1 config JSON for the "
                    "data-driven recommendation, or an explicit route"
                ),
            })
    if cfg_path.suffix.lower() != ".json":
        # A data file (CSV/TDVH/mesh/TFRecord) rather than a config: the
        # layout already carried everything the recommendation needs.
        return finish({
            "route": None,
            "reason": (
                f"cannot determine route from data layout (file kind "
                f"{layout_kind!r}); pass a G1 config JSON for the "
                "data-driven recommendation, or an explicit route"
            ),
        })
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
    except Exception as exc:
        return finish({"route": None, "reason": f"config not valid JSON: {exc}"})
    matched = match_entry(config_to_kind(cfg))
    if matched:
        return matched

    return finish({
        "route": None,
        "reason": (
            "cannot determine route from data layout; provide an explicit "
            "route or a G1 config for data-driven recommendation"
        ),
    })


def plan_training_impl(
    g1_config: str,
    route: str = "",
    goal: str = "both",
    gpu: str = "",
    max_epochs: int = 300,
    training_entrypoint: str = "",
    task_intent: str = "",
    g1_verdict: str = "",
    dataset_kind: str = "",
    output_cols: str = "",
) -> dict:
    """Generate the full open-source implementation plan."""
    route = route.upper()
    task_intent = str(task_intent or "").strip().lower()
    verdict = str(g1_verdict or "").strip().upper()
    explicit_kind = str(dataset_kind or "").strip()
    if explicit_kind and explicit_kind not in KIND_ROUTE_TABLE:
        return _unknown_dataset_kind_error(explicit_kind)
    explicit_outputs = [
        item.strip() for item in str(output_cols or "").split(",") if item.strip()
    ]
    intent_assumed = not task_intent
    if intent_assumed:
        task_intent = "scalar"
    if task_intent not in TASK_INTENTS:
        return {
            "error": (
                f"unknown task_intent {task_intent!r}; "
                "use scalar, field or both"
            )
        }
    if verdict not in ("", "EXACT", "NOT_LINEAR"):
        return {
            "error": (
                f"unknown g1_verdict {g1_verdict!r}; use '' (G1 not run), "
                "EXACT or NOT_LINEAR"
            ),
        }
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
        auto_route_info = auto_route(g1_config, task_intent, verdict, explicit_kind)
        if not auto_route_info.get("route"):
            return {
                "error": auto_route_info.get("reason", "cannot auto-route"),
                "auto_route_info": auto_route_info,
            }
        route = auto_route_info["route"]
    if route not in ROUTE_ARCHITECTURE:
        return {"error": f"unknown route {route!r}; use AUTO/A/B/C/D/E/F"}

    cfg_path = resolve_config(g1_config)
    if not cfg_path.exists():
        return {"error": f"config not found: {g1_config}"}
    suffix = cfg_path.suffix.lower()
    if cfg_path.is_dir():
        cfg = {"data_root": str(cfg_path)}
    elif suffix != ".json":
        cfg = {"data_root": str(cfg_path.parent), "file": cfg_path.name}
    else:
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
        except Exception as exc:
            return {"error": f"config not valid JSON: {exc}"}

    allowed_routes = routes_for_intent(task_intent)
    detected_evidence: dict[str, Any] = {}
    if explicit_kind:
        detected_kind = explicit_kind
    elif cfg_path.is_dir() or suffix != ".json":
        detected_kind, detected_evidence = detect(cfg_path)
    else:
        detected_kind = config_to_kind(cfg)
    if auto_route_info:
        candidate_routes = list(auto_route_info.get("candidate_routes") or [])
        intent_candidates = list(auto_route_info.get("intent_candidate_routes") or [])
    else:
        candidate_routes = _kind_routes(detected_kind, task_intent, verdict)
        intent_candidates = _kind_routes(detected_kind, task_intent, "EXACT")
    serves_intent = (
        route in intent_candidates
        if intent_candidates
        else (allowed_routes is None or route in allowed_routes)
    )
    route_eligible = (
        route in candidate_routes if candidate_routes else serves_intent
    )
    intent_routing = {
        "task_intent": task_intent,
        "intent_assumed": intent_assumed,
        "gate": INTENT_GATES[task_intent],
        "candidate_routes": candidate_routes or (
            sorted(allowed_routes) if allowed_routes else None
        ),
        "route_serves_intent": serves_intent,
        "route_eligible": route_eligible,
        "g1_verdict": verdict or None,
    }
    if intent_candidates and intent_candidates != candidate_routes:
        intent_routing["intent_candidate_routes"] = intent_candidates
    if auto_route_info and auto_route_info.get("fallback_from"):
        intent_routing["fallback_from"] = auto_route_info["fallback_from"]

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
    # Route E fits a quadratic polynomial: 1 + d + d(d+1)/2 SMT QP terms.
    # Two samples per term is the meaningful sufficiency test there; the
    # generic >= 10 samples per parameter heuristic stays for the rest.
    n_terms = 1 + n_params + n_params * (n_params + 1) // 2 if n_params else None
    if route == "E" and n_train is not None and n_terms:
        data_sufficient = n_train >= 2 * n_terms
    else:
        data_sufficient = None if route == "A" or ratio is None else ratio >= 10
    table_outputs = output_column_names(cfg_path, cfg) if route == "E" else None
    output_columns = explicit_outputs or table_outputs
    output_columns_source = (
        "parameter" if explicit_outputs else "table" if table_outputs else None
    )
    unmatched_outputs = (
        [name for name in explicit_outputs if name not in table_outputs]
        if explicit_outputs and table_outputs else []
    )
    fits_required = (
        len(output_columns) if output_columns and len(output_columns) > 1 else None
    )

    model_recommendation: dict[str, Any] | None = None
    if route == "D":
        goal_guidance = {
            "stress": (
                "goal hint: MGN local message passing suits near-field stress "
                "hotspots - confirm against physicsnemo-discover"
            ),
            "displacement": (
                "goal hint: Transolver/global attention suits long-range "
                "coupling - confirm against physicsnemo-discover"
            ),
            "both": (
                "goal hint: dual-head models or multiscale GNN such as "
                "BSMS-MGN - confirm against physicsnemo-discover"
            ),
        }.get(
            goal,
            "state whether the target is local stress, global displacement, "
            "or both",
        )
        model_recommendation = recommend_route_d_models(
            detected_kind, task_intent, goal, n_train, n_params,
            detected_evidence,
        )
    else:
        goal_guidance = ROUTE_LIBRARIES_DETAIL[route]["primary"]

    entrypoint_path = (
        resolve_path(cfg_path.parent, training_entrypoint)
        if training_entrypoint
        else None
    )
    commands: dict[str, Any] = {}
    if route in ("A", "B", "C", "E", "F"):
        commands["mcp"] = {
            "tool": "fit_surrogate",
            "arguments": {
                "route": route,
                "data_dir": str(resolve_data_root(cfg_path, cfg)),
                "export_formats": "onnx",
            },
            "note": (
                "state-space input: .mat (A/B/C[/D][/E]), .npz (dense or CSR "
                "triplets) or a ROM Builder .red container; the fitter builds a "
                "rational Krylov and/or IRKA projection (params method=krylov|"
                "irka|both, orders=...), validates against the full-order step "
                "response, compares any vendor .red ROM and exports npz + "
                "Modelica; for a large FOM add output=<job dir>, wait=False, "
                "timeout=0 and poll job_status - the truth rollout is then "
                "sized by truth_budget_seconds alone"
            ) if route == "F" else (
                "dataset layout: train/inputs.csv + outputs.csv (+time.csv) "
                "or samples.npz, optional validation/; "
                "loaders/twin_builder_exports.py converts producer exports"
            ),
        }
        if route == "E" and output_columns and fits_required:
            commands["mcp"]["arguments"]["params"] = f"output_col={output_columns[0]}"
            commands["mcp"]["note"] = (
                f"the table has {fits_required} output columns "
                f"({', '.join(output_columns)}); Route E fits one scalar "
                "response surface per call - pass params "
                "output_col=<name or 0-based index> and call once per column"
            )
    elif route == "D":
        data_root = str(resolve_data_root(cfg_path, cfg))
        docker_image = ROUTE_LIBRARIES_DETAIL[route].get(
            "docker_image", cae_docker.DEFAULT_IMAGE,
        )
        commands["mcp"] = {
            "tool": "scaffold_training",
            "arguments": {"data_dir": data_root},
            "note": (
                "not callable yet: Route D ships no built-in trainer. Run "
                "physicsnemo-discover (fallback "
                "references/PHYSICSNEMO_EXAMPLES.md, marked unverified), "
                "confirm one model family with the user, adapt the official "
                "example into training_entrypoint, then call "
                "scaffold_training(architecture=<family>, "
                "training_entrypoint=<file>). run_training(runner='docker') "
                "runs the job in the PhysicsNeMo image and import_fit_result "
                "packages the checkpoint."
            ),
        }
        if entrypoint_path and entrypoint_path.exists():
            commands["mcp"]["arguments"]["training_entrypoint"] = str(entrypoint_path)
            commands["mcp"]["note"] = (
                "scaffold writes config.json/train.py/job.json; run_training"
                "(runner='docker') runs the job in the official PhysicsNeMo "
                "image and import_fit_result packages the checkpoint as a "
                "neural_operator package"
            )
        job_dir = "<job_dir>"
        commands["native_argv"] = [
            "python", f"{job_dir}/train.py", "--config", f"{job_dir}/config.json",
            "--job-dir", job_dir,
        ]
        commands["docker_argv"] = cae_docker.run_argv(
            "docker", docker_image,
            [(job_dir, cae_docker.CONTAINER_WORK, "rw"),
             (data_root, cae_docker.CONTAINER_DATA, "ro")],
            cae_docker.CONTAINER_WORK, "<container>", "all", {"PYTHONUNBUFFERED": "1"},
            [
                "python", f"{cae_docker.CONTAINER_WORK}/train.py", "--config",
                f"{cae_docker.CONTAINER_WORK}/config.docker.json",
                "--job-dir", cae_docker.CONTAINER_WORK,
            ],
        )
        commands["note"] = (
            "argument lists, never shell strings; placeholders (<job_dir>, "
            "<container>) are filled by run_training - prefer "
            "run_training(runner='docker') over copying docker_argv; "
            "runner='native' is an explicit development fallback"
        )

    if route == "D":
        executable = bool(entrypoint_path and entrypoint_path.exists())
    elif route in ("A", "B", "C", "E", "F"):
        executable = True
    else:
        executable = False

    gaps = []
    if auto_route_info and auto_route_info.get("fallback_from"):
        gaps.append(
            f"route {route} is a fallback: "
            f"{auto_route_info['fallback_from']} is the first candidate for "
            "this intent but is not runnable here"
        )
    if route == "D":
        docker = availability.get("docker") or {}
        if availability.get("execution_mode") == "docker":
            pass
        elif availability.get("feasible_via_docker"):
            gaps.append(
                f"Docker image {docker.get('image')} is not pulled - run "
                f"\"{docker.get('pull_command')}\" then run_training("
                "runner='auto'), or pass runner='docker' to pull as part of "
                "the job"
            )
        else:
            docker_status = docker.get("status")
            if docker_status == "missing":
                why = "docker CLI was not found on PATH"
            elif docker_status == "error":
                why = f"docker daemon is not reachable ({docker.get('error')})"
            else:
                why = f"docker status is {docker_status}"
            gaps.append(
                "Route D's official execution path is Docker and it is not "
                f"usable here ({why}); install/start Docker, or pass "
                "runner='native' explicitly as a development fallback"
            )
            if not availability.get("feasible") and availability["install_commands"]:
                gaps.append(
                    "native fallback also needs: "
                    + "; ".join(availability["install_commands"])
                )
    elif availability["install_commands"]:
        gaps.append(
            "install route dependencies: "
            + "; ".join(availability["install_commands"])
        )
    if (
        availability["primary_missing"]
        and not availability.get("feasible_via_docker")
    ):
        gaps.append(
            "primary open-source stack missing ("
            + ", ".join(availability["primary_missing"])
            + "); install with "
            + "; ".join(availability["primary_install_commands"])
        )
    if n_train is None and route != "F":
        gaps.append("training sample count could not be established")
    if n_params is None and route != "F":
        gaps.append("input-parameter dimension could not be established")
    if data_sufficient is False:
        if route == "E" and n_terms:
            gaps.append(
                f"thin data: {n_train} samples for a quadratic response "
                f"surface in {n_params} inputs ({n_terms} terms); the "
                "heuristic wants >= 2 samples per term - add design points "
                "or expect overfitting"
            )
        else:
            gaps.append(
                f"thin data: {n_train} samples for {n_params} parameters "
                f"({ratio} per parameter); the heuristic wants >= 10 - reduce "
                "inputs, add cases or expect overfitting"
            )
    if route == "D" and not (entrypoint_path and entrypoint_path.exists()):
        gaps.append(
            "Route D ships no built-in trainer and no training_entrypoint "
            "was provided: run physicsnemo-discover (fallback "
            "references/PHYSICSNEMO_EXAMPLES.md, marked unverified), confirm "
            "one model family with the user, adapt the official example into "
            "training_entrypoint, then call scaffold_training("
            "architecture=<family>, training_entrypoint=<file>)"
        )
    if unmatched_outputs:
        gaps.append(
            "output_cols names not found in the table: "
            + ", ".join(unmatched_outputs)
            + f" (table columns: {', '.join(table_outputs or [])})"
        )
    if intent_assumed:
        gaps.append(
            "task_intent was not provided; assumed 'scalar' - confirm the "
            "deliverable (field/scalar/both) with the user before training"
        )
    if route == "A" and not route_eligible:
        if verdict == "NOT_LINEAR":
            gaps.append(
                "route A contradicts the G1 verdict NOT_LINEAR: an affine "
                "static ROM cannot represent the nonlinearity - use "
                "route='B' (POD + interpolation) or route='auto'"
            )
        else:
            gaps.append(
                "route A (affine static ROM) requires g1_verdict='EXACT' from "
                "g1_linearity; none was passed - run G1 and pass the verdict, "
                "or use route='auto'"
            )
    elif (
        auto_route_info
        and "A" in intent_candidates
        and "A" not in candidate_routes
    ):
        if verdict == "NOT_LINEAR":
            # The exclusion is the intended outcome, not a missing input;
            # say which route carried the recommendation instead.
            gaps.append(
                "Route A (affine static ROM) excluded by the G1 verdict "
                f"NOT_LINEAR; route {route} is the recommended candidate"
            )
        else:
            gaps.append(
                "Route A (affine static ROM) was not considered: no g1_verdict "
                "was passed - run g1_linearity and pass g1_verdict='EXACT' to "
                "make A eligible for affine data"
            )
    if not serves_intent:
        gaps.append(
            f"route {route} does not serve task_intent {task_intent!r}; "
            f"candidate routes: {intent_routing['candidate_routes']}"
        )
    return {
        "route": route,
        "auto_route_info": auto_route_info,
        "task_intent": task_intent,
        "intent_assumed": intent_assumed,
        "intent_routing": intent_routing,
        "g1_verdict": verdict or None,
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
            "dataset_kind": detected_kind,
            **({
                "geometry": (model_recommendation or {}).get(
                    "data_shape", {}
                ).get("geometry"),
            } if route == "D" else {}),
            "detection_source": (
                auto_route_info.get("detection_source") if auto_route_info
                else ("parameter" if explicit_kind else "layout_or_config")
            ),
            **({"output_columns": output_columns} if output_columns else {}),
            **({"fits_required": fits_required} if fits_required else {}),
            **({"output_columns_source": output_columns_source}
               if output_columns_source else {}),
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
        **({"model_recommendation": model_recommendation}
           if model_recommendation is not None else {}),
        "reference_tutorials": ROUTE_REFERENCE_TUTORIALS[route],
        "execution_mode": availability.get("execution_mode"),
        "docker_needed": bool(ROUTE_LIBRARIES_DETAIL[route]["docker_needed"]),
        "acceptance_checklist": acceptance_checklist(route),
        "gaps": gaps,
    }
