"""Export a validated fit as a loadable open-source surrogate model package."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np

try:
    from .result_contract import write_result
except ImportError:
    from result_contract import write_result  # type: ignore[no-redef]

try:
    from .export_formats.contract import FitResultError
except ImportError:
    from export_formats.contract import FitResultError  # type: ignore[no-redef]

try:
    from .export_formats.contract import load_fit_result
except ImportError:
    from export_formats.contract import load_fit_result  # type: ignore[no-redef]

SCHEMA_VERSION = "1.0"

_FIT_KIND = {
    "affine_field_basis": "static",
    "pod_rbf": "static",
    "scalar_response_surface": "static",
    "polynomial_narx": "dynamic",
    "dmd_operator": "dynamic",
    "continuous_lti_state_space": "lti",
    "causal_lpv_convolution": "lpv",
}


def _model_kind(payload: dict, run_payload: dict | None = None) -> str:
    declared = (run_payload or {}).get("package_type")
    if declared in {"static", "response_surface", "dynamic", "lti", "lpv"}:
        return "static" if declared == "response_surface" else declared
    if "channels" in payload:
        return "lti"
    if "selected_model" in payload or "quadratic_narx" in payload:
        return "dynamic"
    if "state_space_lpv" in payload or "causal_lpv" in payload:
        return "lpv"
    if (
        "basis_path" in payload
        or "validation" in payload
        or "validation_max_relative_l2" in payload
    ):
        return "static"
    raise ValueError(
        "cannot infer model kind; expected Static/Response Surface, Dynamic, LTI, or LPV result"
    )


def _load_result(path: Path) -> tuple[dict, dict]:
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    if isinstance(raw, dict) and raw.get("result_path") and raw.get("execution"):
        result_path = Path(raw["result_path"])
        if not result_path.is_absolute():
            result_path = path.parent / result_path
        return json.loads(result_path.read_text(encoding="utf-8-sig")), raw
    return raw, {}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf8")


def _validation_block(payload: dict) -> dict:
    """Canonical validation block; legacy top-level keys are a fallback."""
    block = payload.get("validation")
    if isinstance(block, dict):
        return dict(block)
    max_abs = payload.get("validation_max_absolute_error_mm")
    if max_abs is None:
        max_abs = payload.get("validation_max_absolute_error")
    legacy = {
        "max_rel_l2": payload.get("validation_max_relative_l2"),
        "mean_rel_l2": payload.get("validation_mean_relative_l2"),
        "max_abs": max_abs,
    }
    return {key: value for key, value in legacy.items() if value is not None}


def _validation_rows(payload: dict, kind: str, run_payload: dict) -> list[dict]:
    rows: list[dict] = []
    if kind == "dynamic":
        model = payload.get("selected_model") or payload.get("quadratic_narx") or {}
        for scenario, metric in model.get("scenarios", {}).items():
            rows.append({"scenario": scenario, **metric})
    elif kind == "lti":
        for channel in payload.get("channels", []):
            rows.append({
                "input": channel.get("input"),
                "output": channel.get("output"),
                "selected_order": channel.get("selected_order"),
                "relL2": channel.get("relL2"),
            })
    elif kind == "lpv":
        model = payload.get("causal_lpv") or payload.get("state_space_lpv") or {}
        rows.append({"scenario": "schedule_validation", "steps": len(model.get("validation_time", []))})
    else:
        rows.append({
            "scenario": "producer_or_loo_validation",
            **_validation_block(payload),
        })
    comparison = run_payload.get("official_comparison")
    if comparison:
        rows.append({"official_comparison": comparison})
    return rows


def _io(payload: dict, kind: str, package_dir: Path | None = None) -> tuple[list[str], list[str]]:
    if kind == "dynamic":
        return payload.get("input_names", []), payload.get("output_names", [])
    if kind == "lti":
        return payload.get("inputs", []), payload.get("outputs", [])
    if kind == "lpv":
        model = payload.get("causal_lpv") or payload.get("state_space_lpv") or {}
        return model.get("inputs", []), model.get("outputs", [])
    if kind == "static" and package_dir is not None:
        model_json = package_dir / "model" / "selected_model.json"
        if model_json.exists():
            model = json.loads(model_json.read_text(encoding="utf-8-sig"))
            return model.get("input_names", []), model.get(
                "output_names", model.get("field_names", [])
            )
    return payload.get("input_names", []), payload.get("output_names", [])


def _export_static(payload: dict, model_dir: Path, model_file: Path | None) -> dict:
    basis_path = model_file or Path(payload["basis_path"])
    if not basis_path.exists():
        raise ValueError(f"static model file not found: {basis_path}")
    basis = np.load(basis_path, allow_pickle=False)
    meta = json.loads(str(basis["meta"]))
    active = meta.get("active")
    if active is None:
        active = (np.asarray(basis["mu_std"], dtype=float) > 0.0).tolist()
    field_names = meta.get("names")
    if not field_names:
        field_names = [meta.get("field_name", "field")]
    field_sizes = meta.get("sizes")
    if not field_sizes:
        field_sizes = [int(meta.get("components", 1))]
    np.savez_compressed(
        model_dir / "selected_model.npz",
        **{name: basis[name] for name in basis.files},
    )
    model = {
        "model_type": "affine_field_basis",
        "input_names": payload.get("input_names", []),
        "input_ranges": payload.get("input_ranges"),
        "output_ranges": payload.get("output_ranges"),
        "field_names": field_names,
        "output_names": field_names,
        "field_sizes": field_sizes,
        "n_points": meta.get("n_points"),
        "affine": meta.get("affine", True),
        "active_inputs": active,
        "source_basis_sha256": _sha256(basis_path),
        "usage": "Compute [1,(inputs-active_mean)/active_scale] @ B and reshape by field sizes.",
        "mesh": meta.get("mesh") or {
            "status": "not_available",
            "reason": "the fit result carried no reference mesh (fitted before "
                      "v0.27 or from a table dataset)",
        },
    }
    _json(model_dir / "selected_model.json", model)
    return {"format": ["npz", "json"], "model_type": model["model_type"]}


def _export_dynamic(payload: dict, model_dir: Path) -> dict:
    try:
        from .export_rom_model import export_dynamic
    except ImportError:
        from export_rom_model import export_dynamic  # type: ignore[no-redef]

    detail = export_dynamic(payload, model_dir)
    (model_dir / "narx_model.json").replace(model_dir / "selected_model.json")
    (model_dir / "narx_model.npz").replace(model_dir / "selected_model.npz")
    return detail


def _export_lti(payload: dict, model_dir: Path) -> dict:
    try:
        from .export_rom_model import export_lti
    except ImportError:
        from export_rom_model import export_lti  # type: ignore[no-redef]

    detail = export_lti(payload, model_dir)
    (model_dir / "lti_model.npz").replace(model_dir / "selected_model.npz")
    state_space = np.load(model_dir / "selected_model.npz", allow_pickle=False)
    # The package step is the identification grid: inference, the ONNX and
    # the torch graphs all discretize A, B with it, so it must be recorded
    # instead of silently falling back to 1 s.
    steps = [
        np.diff(np.asarray(row["time"], dtype=float))
        for row in payload.get("channels", [])
        if isinstance(row, dict) and len(row.get("time") or []) > 1
    ]
    sample_period = (
        float(np.median(np.concatenate(steps))) if steps else None
    )
    model = {
        "model_type": "continuous_lti_state_space",
        "input_names": payload.get("inputs", []),
        "output_names": payload.get("outputs", []),
        "state_names": [str(item) for item in state_space["states"].tolist()],
        **({"sample_period": sample_period} if sample_period else {}),
        "deployment_formats": ["npz", "modelica"],
        "discretization": "exact zero-order hold via scipy.linalg.expm",
        "usage": (
            "Integrate dx/dt=A*x+B*u exactly per sample using the exported sample "
            "period (ZOH), and return y=C*x+D*u."
        ),
        "domain_guard": payload.get("domain_guard") or {
            "policy": "time_domain_only",
            "source_excitation": "unit_step",
            "input_ranges": None,
            "note": "No amplitude input ranges were sampled.",
        },
    }
    _json(model_dir / "selected_model.json", model)
    return detail


def _export_lpv(payload: dict, model_dir: Path, package_root: str | None) -> dict:
    model = payload.get("causal_lpv")
    model_type = "causal_lpv_convolution"
    if model is None:
        try:
            from .export_rom_model import export_lpv
        except ImportError:
            from export_rom_model import export_lpv  # type: ignore[no-redef]

        detail = export_lpv(payload, model_dir)
        (model_dir / "lpv_model.npz").replace(model_dir / "selected_model.npz")
        (model_dir / "lpv_model.json").replace(model_dir / "selected_model.json")
        return detail

    time = np.asarray(model["validation_time"], dtype=float)
    parameters = np.asarray(model["parameters"], dtype=float)
    schedule_time = np.asarray(model["schedule_time"], dtype=float)
    schedule_value = np.asarray(model["schedule_value"], dtype=float)
    dt = float(np.median(np.diff(time))) if len(time) > 1 else 1.0
    inputs = model["inputs"]
    outputs = model["outputs"]
    arrays = {
        "time": time,
        "schedule_time": schedule_time,
        "schedule_value": schedule_value,
        "parameters": parameters,
        "inputs": np.asarray(inputs),
        "outputs": np.asarray(outputs),
        "prediction": np.asarray(model["prediction"], dtype=float),
    }
    kernel_keys = []
    kernel_time: np.ndarray | None = None
    source_horizon_max = None
    if package_root:
        try:
            from .route_fits.fit_lpv import impulse_response, load_step
        except ImportError:
            from route_fits.fit_lpv import (  # type: ignore[no-redef]
                impulse_response,
                load_step,
            )

        steps = {}
        for parameter in parameters:
            for input_name in inputs:
                steps[(input_name, float(parameter))] = load_step(
                    Path(package_root), input_name, float(parameter)
                )
        if steps:
            # Twin Builder step files may have different horizons; one shared
            # grid keeps every kernel the same length, which the inference
            # contract (equal kernel horizons) requires.
            t_start = max(float(raw_time[0]) for raw_time, _ in steps.values())
            t_end = min(float(raw_time[-1]) for raw_time, _ in steps.values())
            source_horizon_max = max(
                float(raw_time[-1] - raw_time[0]) for raw_time, _ in steps.values()
            )
            if t_end - t_start < dt:
                raise ValueError(
                    "LPV step files share no common time horizon: "
                    f"latest start {t_start:g}s, earliest end {t_end:g}s"
                )
            kernel_time = np.arange(t_start, t_end + dt / 2.0, dt)
            for input_name in inputs:
                for parameter in parameters:
                    raw_time, response = steps[(input_name, float(parameter))]
                    local_response = np.column_stack([
                        np.interp(kernel_time, raw_time, response[:, column])
                        for column in range(len(outputs))
                    ])
                    key = f"kernel__{input_name}__{parameter:.16g}"
                    arrays[key] = impulse_response(kernel_time, local_response)
                    kernel_keys.append(key)
    np.savez_compressed(model_dir / "selected_model.npz", **arrays)  # type: ignore[arg-type]
    kernel_steps = len(kernel_time) if kernel_time is not None else 0
    kernel_time_range = None
    kernel_truncated = False
    if kernel_time is not None and kernel_steps:
        kernel_time_range = [float(kernel_time[0]), float(kernel_time[-1])]
        kernel_truncated = bool(
            source_horizon_max is not None
            and source_horizon_max > (kernel_time[-1] - kernel_time[0]) + dt / 2.0
        )
    model_json = {
        "model_type": model_type,
        "input_names": inputs,
        "output_names": outputs,
        "parameters": parameters.tolist(),
        "interpolation": "PCHIP over scheduling parameter and local impulse kernels",
        "kernel_keys": kernel_keys,
        "needs_source_data_for_kernels": not kernel_keys,
        "domain_guard": {
            "policy": "clamp_and_flag",
            "parameter_range": (
                [float(np.min(parameters)), float(np.max(parameters))]
                if len(parameters) else None
            ),
            "parameter_grid": parameters.tolist(),
            "schedule_time_range": (
                [float(np.min(schedule_time)), float(np.max(schedule_time))]
                if len(schedule_time) else None
            ),
            "kernel_dt": dt if kernel_keys else None,
            "kernel_steps": kernel_steps if kernel_keys else None,
            "kernel_time_range": kernel_time_range,
            "source_horizon_max_s": source_horizon_max,
            "kernel_truncated_to_common_horizon": kernel_truncated,
            "note": (
                "PCHIP parameter interpolation and schedule lookup are clamped to "
                "the exported domain. Inference reports applicability.status="
                "'out_of_domain' when a request leaves it; pass ood_policy='error' "
                "to reject such requests."
                " Kernels are resampled onto the horizon shared by every step "
                "file; longer step files are truncated to it."
            ),
        },
        "usage": (
            "Interpolate kernels at p(t-lag), integrate u(t-lag)*kernel[lag] over history."
            if kernel_keys else
            "NPZ contains the validation rollout only and is not reusable for a new schedule."
        ),
    }
    if payload.get("reference_comparison"):
        model_json["reference_comparison"] = payload["reference_comparison"]
    _json(model_dir / "selected_model.json", model_json)
    return {"format": ["npz", "json"], "model_type": model_type, "steps": len(time)}


def _write_inference(package_dir: Path) -> None:
    inference = package_dir / "inference"
    inference.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).with_name("surrogate_inference.py")
    (inference / "predict.py").write_bytes(source.read_bytes())
    requirements = "numpy\nscipy\n"
    (inference / "requirements.txt").write_text(requirements, encoding="utf8")


def _manifest_domain_guard(payload: dict, model_dir: Path) -> dict:
    guard = {
        "input_ranges": payload.get("input_ranges"),
        "output_ranges": payload.get("output_ranges"),
    }
    model_json = model_dir / "selected_model.json"
    if model_json.exists():
        model_meta = json.loads(model_json.read_text(encoding="utf-8-sig"))
        model_guard = model_meta.get("domain_guard")
        if isinstance(model_guard, dict) and model_guard:
            guard["model_specific"] = model_guard
        else:
            guard["ood_policy"] = (
                "not enforced by inference; validate inputs against the exported "
                "training ranges before deployment"
            )
    return {key: value for key, value in guard.items() if value}


def _manifest_mesh(model_dir: Path) -> dict:
    """Describe the reference mesh shipped with a field package.

    ``included`` needs both the model metadata claim and the array in
    ``selected_model.npz``; a claim without the array is downgraded so the
    manifest never promises coordinates the package does not carry.
    """
    model_json = model_dir / "selected_model.json"
    model_meta = (
        json.loads(model_json.read_text(encoding="utf-8-sig"))
        if model_json.exists() else {}
    )
    mesh = model_meta.get("mesh")
    if not isinstance(mesh, dict) or not mesh:
        mesh = {
            "status": "not_available",
            "reason": "the fit result carried no reference mesh (fitted before "
                      "v0.27 or from a table dataset)",
        }
    mesh = dict(mesh)
    keys: set[str] = set()
    npz_path = model_dir / "selected_model.npz"
    if npz_path.exists():
        with np.load(npz_path, allow_pickle=False) as data:
            keys = set(data.files)
    if mesh.get("status") != "included":
        return mesh
    if "mesh_points" not in keys:
        return {
            "status": "not_available",
            "reason": "model metadata claimed a mesh but selected_model.npz has "
                      "no mesh_points array",
        }
    mesh["points_file"] = "model/selected_model.npz"
    mesh["points_key"] = "mesh_points"
    if "mesh_points_raw" in keys:
        mesh["raw_points_key"] = "mesh_points_raw"
    else:
        mesh.pop("raw_coordinates", None)
    return mesh


def _write_metadata(
    package_dir: Path, payload: dict, run_payload: dict, kind: str,
    result_path: Path, detail: dict, exports: dict | None = None,
) -> None:
    metadata = package_dir / "metadata"
    metadata.mkdir(parents=True, exist_ok=True)
    inputs, outputs = _io(payload, kind, package_dir)
    mesh = _manifest_mesh(package_dir / "model") if kind == "static" else None
    _json(metadata / "inputs.json", {"names": inputs})
    _json(metadata / "outputs.json", {"names": outputs})
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "package_role": "surrogate_model_package",
        "not_included": [
            "live data ingestion", "state estimation", "online calibration",
            "drift monitoring", "digital twin runtime",
        ],
        "model_kind": kind,
        "model_detail": detail,
        "domain_guard": _manifest_domain_guard(payload, package_dir / "model"),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_result": {
            "path": str(result_path),
            "sha256": _sha256(result_path),
        },
        "inference": {
            "entrypoint": "inference/predict.py",
            "input_format": "JSON: {inputs:{name:[values]}, time:[values]}",
            "output_format": "JSON and NPZ",
        },
        "exports": exports or {},
    }
    if mesh is not None:
        manifest["mesh"] = mesh
    _json(metadata / "manifest.json", manifest)
    training = {
        "package_root": run_payload.get("package_root", payload.get("package_root")),
        "train": run_payload.get("train", payload.get("train")),
        "validation": run_payload.get("validation", payload.get("validation")),
        "result_payload": {
            key: payload[key] for key in (
                "model_selection", "selected_deployable", "retained_channels",
                "retained_relL2_max", "retained_relL2_mean", "deployable_basis",
                "deployable_threshold", "n_snapshots", "input_ranges",
                "output_ranges",
            ) if key in payload
        },
    }
    _json(metadata / "training_config.json", training)
    ports = {
        "inputs": [{"name": name} for name in inputs],
        "outputs": [{"name": name} for name in outputs],
    }
    if payload.get("input_ranges"):
        for port in ports["inputs"]:
            port["range"] = payload["input_ranges"].get(port["name"])
    if payload.get("output_ranges"):
        for port in ports["outputs"]:
            port["range"] = payload["output_ranges"].get(port["name"])
    if kind == "static" and payload.get("unit"):
        for port in ports["outputs"]:
            port["unit"] = payload["unit"]
    _json(metadata / "ports_and_units.json", ports)

    validation_dir = package_dir / "validation"
    validation_dir.mkdir(parents=True, exist_ok=True)
    _json(validation_dir / "scenarios.json", {"rows": _validation_rows(payload, kind, run_payload)})
    metrics: dict[str, Any] = {
        "metric_definitions_are_open_source": ["relL2", "RMSE", "max_abs"],
        "vendor_metrics_are_not_equivalent": ["relErr", "maxAbs"],
    }
    if kind == "dynamic":
        model = payload.get("selected_model") or payload.get("quadratic_narx") or {}
        scenarios = model.get("scenarios") or {}
        values = [
            item.get("max_rel_l2", item.get("relL2_max"))
            for item in scenarios.values()
            if item.get("max_rel_l2", item.get("relL2_max")) is not None
        ]
        metrics["selected_relL2_max"] = max(values) if values else None
        metrics["selected_deployable"] = payload.get("selected_deployable")
    elif kind == "lti":
        metrics.update({
            key: payload.get(key) for key in (
                "retained_channels", "retained_relL2_max", "retained_relL2_mean",
                "selected_deployable", "deployable_basis", "deployable_threshold",
            )
        })
    elif kind == "lpv":
        metrics["reference_comparison"] = payload.get("reference_comparison")
        metrics.update({
            key: payload.get(key) for key in (
                "selected_deployable", "deployable_basis", "deployable_threshold",
            )
        })
        lpv_model = payload.get("causal_lpv") or payload.get("state_space_lpv") or {}
        per_output = (lpv_model.get("uncertainty") or {}).get("per_output") or {}
        loo = [
            item.get("max_relL2_delta")
            for item in per_output.values()
            if item.get("max_relL2_delta") is not None
        ]
        metrics["deployable_inside_training_range"] = lpv_model.get(
            "deployable_inside_training_range"
        )
        metrics["leave_one_out_relL2_max"] = max(loo) if loo else None
        metrics["leave_one_out_relL2_source"] = (
            (lpv_model.get("uncertainty") or {}).get("source") if loo else None
        )
    else:
        metrics.update(_validation_block(payload))
        metrics.update({
            key: payload.get(key) for key in (
                "selected_deployable", "deployable_basis", "deployable_threshold",
            )
        })
        if payload.get("leave_one_out") is not None:
            metrics["leave_one_out"] = payload["leave_one_out"]
        if payload.get("official_comparison") is not None:
            metrics["official_comparison"] = payload["official_comparison"]
    _json(validation_dir / "metrics.json", metrics)

    reports = package_dir / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    selected = payload.get("model_selection", {}).get("selected", detail.get("model_type", kind))
    model_card = [
        "# Model Card", "",
        f"- Model kind: `{kind}`",
        f"- Selected method: `{selected}`",
        f"- Inputs: {', '.join(inputs) or 'not recorded'}",
        f"- Outputs: {', '.join(outputs) or 'not recorded'}",
        "- Intended use: offline surrogate inference from finished simulation data.",
        "- Out of scope: live data, state estimation, online calibration and drift monitoring.",
    ]
    if mesh is not None:
        if mesh.get("status") == "included":
            model_card.append(
                f"- Reference mesh: `{mesh.get('coordinates', 'bbox_normalized')}` "
                f"coordinates for {mesh.get('n_points')} points in "
                "`model/selected_model.npz` (`mesh_points`"
                + (", `mesh_points_raw`" if mesh.get("raw_points_key") else "")
                + "); connectivity is not included."
            )
        else:
            model_card.append(
                f"- Reference mesh: not included - {mesh.get('reason', 'not available')}"
            )
    onnx_entry = (exports or {}).get("onnx") or {}
    onnx_sampling = (onnx_entry.get("validation") or {}).get("sampling") or {}
    onnx_dt = onnx_sampling.get("required_dt")
    if onnx_sampling and onnx_entry.get("status") != "skipped":
        if onnx_dt:
            model_card.append(
                f"- ONNX graph: resample requests to dt={onnx_dt:g} s before calling it; "
                "`inference/predict.py` resamples request time itself, the ONNX graph does not."
            )
        else:
            model_card.append(
                "- ONNX graph: one row per discrete model step; "
                "`inference/predict.py` is the reference for request time handling."
            )
    (reports / "model_card.md").write_text("\n".join(model_card) + "\n", encoding="utf8")
    validation_report = [
        "# Validation Report", "",
        "Errors use open-source `relL2`, `RMSE` and `max_abs`; vendor `relErr`",
        "and `maxAbs` are retained separately and are not treated as equivalent.",
        "",
        "See `validation/metrics.json` and `validation/scenarios.json`.",
    ]
    (reports / "validation_report.md").write_text("\n".join(validation_report) + "\n", encoding="utf8")


def export_package(result: Path, output_dir: Path, kind: str = "auto",
                   model_file: Path | None = None,
                   package_root: str | Path | None = None,
                   export_formats: str = "onnx") -> dict:
    payload, run_payload = _load_result(result)
    resolved_kind = kind if kind != "auto" else _model_kind(payload, run_payload)
    if resolved_kind == "response_surface":
        resolved_kind = "static"
    package_dir = output_dir.resolve()
    model_dir = package_dir / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    if resolved_kind == "static":
        detail = _export_static(payload, model_dir, model_file)
    elif resolved_kind == "dynamic":
        detail = _export_dynamic(payload, model_dir)
    elif resolved_kind == "lti":
        detail = _export_lti(payload, model_dir)
    elif resolved_kind == "lpv":
        lpv_root = package_root or run_payload.get("package_root") or payload.get("package_root")
        detail = _export_lpv(
            payload, model_dir, str(lpv_root) if lpv_root else None
        )
    else:
        raise ValueError(f"unsupported model kind: {resolved_kind}")
    _write_inference(package_dir)
    model_json = package_dir / "model" / "selected_model.json"
    model_npz = package_dir / "model" / "selected_model.npz"
    exports = _run_exporters(package_dir, model_json, model_npz, export_formats)
    _write_metadata(package_dir, payload, run_payload, resolved_kind, result, detail, exports)
    return {
        "kind": resolved_kind,
        "output_dir": str(package_dir),
        "exports": exports,
        **detail,
    }


def _run_exporters(
    package_dir: Path, model_json: Path, model_npz: Path, export_formats: str,
) -> dict[str, dict]:
    exports: dict[str, dict] = {}
    requested = [
        item.strip().lower() for item in export_formats.split(",") if item.strip()
    ]
    exporters = {
        "onnx": ("onnx_export", "export"),
        "torch": ("torch_export", "export"),
    }
    for format_name in requested:
        if format_name not in exporters:
            continue
        module_name, function_name = exporters[format_name]
        try:
            if __package__:
                module = import_module(f".export_formats.{module_name}", __package__)
            else:
                module = import_module(f"export_formats.{module_name}")
            exports[format_name] = getattr(module, function_name)(
                model_json, model_npz, package_dir / "export" / format_name
            )
        except FitResultError as exc:
            exports[format_name] = {
                "status": "unsupported",
                "reason": str(exc),
                "applicability_guard": "not_embedded",
            }
        except Exception as exc:
            exports[format_name] = {
                "status": "unverified",
                "reason": f"{format_name} export failed: {exc}",
                "applicability_guard": "not_embedded",
            }
    unsupported = [item for item in requested if item not in exporters]
    if unsupported:
        exports["pending_formats"] = {
            "status": "unsupported",
            "reason": (
                "this build does not export "
                f"{', '.join(sorted(unsupported))}; use the native package or ONNX"
            ),
        }
    return exports


def export_fit_result(
    model_json: str | Path, npz_path: str | Path, output_dir: str | Path,
    export_formats: str = "onnx",
) -> dict:
    """Package a validated fit-result pair without a producer result JSON."""
    payload, _ = load_fit_result(model_json, npz_path)
    kind = _FIT_KIND.get(str(payload.get("model_type")))
    if kind is None:
        raise ValueError(
            f"unsupported fit-result model_type: {payload.get('model_type')!r}"
        )
    package_dir = Path(output_dir).resolve()
    model_dir = package_dir / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(model_json, model_dir / "selected_model.json")
    shutil.copyfile(npz_path, model_dir / "selected_model.npz")
    _write_inference(package_dir)
    exports = _run_exporters(
        package_dir, model_dir / "selected_model.json",
        model_dir / "selected_model.npz", export_formats,
    )
    detail = {
        "format": ["npz", "json"],
        "model_type": payload["model_type"],
    }
    _write_metadata(package_dir, payload, {}, kind, Path(model_json), detail, exports)
    return {"kind": kind, "output_dir": str(package_dir), "exports": exports, **detail}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--result", type=Path)
    source.add_argument(
        "--fit-model", type=Path,
        help="Fit-result model JSON written by write_fit_result (needs --fit-npz)",
    )
    parser.add_argument("--fit-npz", type=Path, help="Fit-result NPZ path")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--kind",
        choices=("auto", "static", "response_surface", "dynamic", "lti", "lpv"),
        default="auto",
    )
    parser.add_argument("--model-file", type=Path, help="Static basis NPZ when the result JSON has no basis_path")
    parser.add_argument("--package-root", type=Path, help="Source package root; required to embed reusable LPV kernels")
    parser.add_argument(
        "--export-formats", default="onnx",
        help="Comma-separated derived formats: onnx (default) and/or torch",
    )
    parser.add_argument("--json-out", type=Path, help="Structured result file for MCP callers")
    args = parser.parse_args()
    if args.fit_model:
        if not args.fit_npz:
            parser.error("--fit-model requires --fit-npz")
        result = export_fit_result(
            args.fit_model, args.fit_npz, args.output_dir, args.export_formats
        )
    else:
        result = export_package(
            args.result, args.output_dir, args.kind, args.model_file,
            args.package_root, args.export_formats
        )
    if args.json_out:
        write_result(args.json_out, result)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
