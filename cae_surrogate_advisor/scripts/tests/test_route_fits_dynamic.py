"""Dynamic ROM, LTI, LPV and NARX checks."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from smoke_lib import (
    SCRIPTS,
    export_onnx,
    lpv_export_accepted,
    lpv_torch_accepted,
    mcp_mod,
    np,
    onnx_accepted,
    surrogate_inf,
    torch_accepted,
)


def run(ctx):
    work = ctx.work
    fx = ctx.fx
    run = ctx.run
    check = ctx.check
    combine = ctx.combine

    run_rom = str(SCRIPTS / "run_rom_case.py")
    rc, out = run([
        run_rom, "--root", str(fx["dynamic_rom"]), "--package-type", "auto",
        "--train", "scenario1,scenario2", "--validation", "scenario3",
        "--degree", "2", "--memory", "1", "--model-selection", "auto",
        "--alpha", "1e-6",
        "--export-dir", str(work / "export_dynamic"),
        "--out", str(work / "dynamic_run_result.json"),
    ])
    dynamic_run = json.loads((work / "dynamic_run_result.run.json").read_text(encoding="utf-8-sig"))
    dynamic_result = json.loads(Path(dynamic_run["result_path"]).read_text(encoding="utf-8-sig"))
    selected = dynamic_result["selected_model"]
    narx = selected["scenarios"]["scenario3"]
    check("unified dynamic ROM model zoo + portable export",
          rc == 0 and dynamic_run["execution"]["returncode"] == 0
          and narx["stable"] and not narx["diverged"]
          and narx["relL2_max"] < 0.2
          and (work / "export_dynamic/model/selected_model.npz").is_file()
          and (work / "export_dynamic/inference/predict.py").is_file(),
          f"model={dynamic_result['model_selection']['selected']} relL2 {narx['relL2_max']:.4f}")
    check("dynamic deployment gate",
          narx["stable"] is True
          and narx["diverged"] is False
          and dynamic_result.get("selected_deployable") is True)

    from export_surrogate_package import export_package
    reexport = export_package(
        Path(dynamic_run["result_path"]), work / "export_dynamic",
        export_formats="onnx,torch",
    )
    check(
        "portable package re-export overwrites",
        reexport.get("kind") == "dynamic"
        and (work / "export_dynamic/model/selected_model.json").is_file()
        and (work / "export_dynamic/model/selected_model.npz").is_file(),
    )
    dynamic_manifest = json.loads(
        (work / "export_dynamic/metadata/manifest.json").read_text(encoding="utf-8-sig")
    )
    dynamic_onnx = dynamic_manifest.get("exports", {}).get("onnx", {})
    check("dynamic ONNX contract",
          onnx_accepted(dynamic_onnx) and bool(dynamic_onnx.get("sha256")),
          json.dumps(dynamic_onnx.get("validation", dynamic_onnx))[:400])
    dynamic_torch = dynamic_manifest.get("exports", {}).get("torch", {})
    check("dynamic torch contract",
          torch_accepted(dynamic_torch),
          json.dumps(dynamic_torch.get("validation", dynamic_torch))[:400])
    inference_requirements = (
        work / "export_dynamic/inference/requirements.txt"
    ).read_text(encoding="utf-8-sig")
    check(
        "portable inference requirements omit sklearn",
        "numpy" in inference_requirements
        and "scipy" in inference_requirements
        and "scikit-learn" not in inference_requirements,
    )

    portable_dynamic_meta = json.loads(
        (work / "export_dynamic/model/selected_model.json").read_text(encoding="utf-8-sig")
    )
    ood_input_name = portable_dynamic_meta["input_names"][0]
    ood_range = portable_dynamic_meta["input_ranges"][ood_input_name]
    ood_value = float(ood_range[1]) + max(abs(float(ood_range[1])), 1.0)
    ood_request = {
        "inputs": {
            name: (
                [ood_value, ood_value, ood_value]
                if name == ood_input_name else
                [0.0, 0.0, 0.0]
            )
            for name in portable_dynamic_meta["input_names"]
        },
        "time": [0.0, 0.1, 0.2],
        "ood_policy": "error",
    }
    ood_request_path = work / "dynamic_ood_request.json"
    ood_request_path.write_text(json.dumps(ood_request), encoding="utf8")
    ood_rc, ood_out = run([
        str(work / "export_dynamic/inference/predict.py"),
        "--package", str(work / "export_dynamic"),
        "--request", str(ood_request_path),
    ])
    check("portable dynamic OOD guard",
          ood_rc != 0 and "out-of-domain input request" in ood_out
          and portable_dynamic_meta.get("input_ranges"),
          f"rc={ood_rc} out={ood_out[-200:]}")

    from run_rom_case import compare_dynamic as compare_dynamic_rows
    comparison_rows = compare_dynamic_rows({
        "official_roms": [{
            "cases": [{"scenario": "vendor_only", "relErr": 0.1, "maxAbs": 2.0}],
        }],
        "selected_model": {
            "scenarios": {
                "open_only": {
                    "relL2_max": 0.2, "max_abs": 1.0,
                    "stable": True, "diverged": False,
                },
            },
        },
    }, ["vendor_only", "open_only", "missing_both"])
    comparison_status = {
        row["scenario"]: (row.get("status"), row.get("missing"))
        for row in comparison_rows
    }
    check(
        "dynamic comparison reports missing metrics",
        comparison_status == {
            "vendor_only": ("missing_open_source", ["open_source"]),
            "open_only": ("missing_vendor", ["vendor"]),
            "missing_both": (
                "missing_vendor_and_open_source", ["vendor", "open_source"],
            ),
        },
    )

    from run_rom_case import compact_script_result
    empty_dynamic = compact_script_result(
        "route_fits/fit_dynamic_rom.py", {"selected_model": {"scenarios": {}}}
    )
    check("dynamic compact rejects empty metrics as deployable",
          empty_dynamic.get("selected_deployable") is False)

    rc, out = run([
        run_rom, "--root", str(fx["lti_tdvf"]), "--package-type", "auto",
        "--zero-tolerance", "0.002",
        "--export-formats", "onnx,torch",
        "--export-dir", str(work / "export_lti"),
        "--out", str(work / "lti_run_result.json"),
    ])
    lti_run = json.loads((work / "lti_run_result.run.json").read_text(encoding="utf-8-sig"))
    lti_result = json.loads(Path(lti_run["result_path"]).read_text(encoding="utf-8-sig"))
    check("unified LTI/TDVF + portable Modelica export",
          rc == 0
          and lti_run.get("export", {}).get("returncode") == 0
          and lti_result["retained_channels"] == 4
          and lti_result["retained_relL2_max"] < 1e-6
          and (work / "export_lti/model/LTI_ROM.mo").is_file()
          and (work / "export_lti/model/selected_model.npz").is_file()
          and (work / "export_lti/inference/predict.py").is_file(),
          f"max {lti_result['retained_relL2_max']:.3e} export={lti_run.get('export')}")
    lti_manifest = json.loads(
        (work / "export_lti/metadata/manifest.json").read_text(encoding="utf-8-sig")
    )
    lti_onnx = lti_manifest.get("exports", {}).get("onnx", {})
    check("LTI ONNX contract",
          onnx_accepted(lti_onnx) and bool(lti_onnx.get("sha256")),
          json.dumps(lti_onnx.get("validation", lti_onnx))[:400])
    lti_model = json.loads(
        (work / "export_lti/model/selected_model.json").read_text(encoding="utf-8-sig")
    )
    lti_sampling = (lti_onnx.get("validation") or {}).get("sampling") or {}
    check("LTI ONNX declares the sampling its graph assumes",
          isinstance(lti_model.get("sample_period"), float)
          and lti_model["sample_period"] > 0.0
          and lti_sampling.get("required_dt") == lti_model.get("sample_period")
          and lti_sampling.get("time_input") is False
          and lti_sampling.get("resampling") == "none"
          and lti_sampling.get("off_grid_policy") == "resample_to_required_dt"
          and "predict.py" in str(lti_sampling.get("reference", "")),
          json.dumps(lti_sampling)[:300])
    lti_torch = lti_manifest.get("exports", {}).get("torch", {})
    check("LTI torch contract",
          torch_accepted(lti_torch),
          json.dumps(lti_torch.get("validation", lti_torch))[:400])

    rc, out = run([
        run_rom, "--root", str(fx["lpv_thermal"]), "--package-type", "auto",
        "--aedt-file", str(fx["lpv_thermal"] / "validation.aedt"),
        "--schedule-dataset", "$CH33", "--amplitudes", "1.0,1.0",
        "--lpv-method", "both", "--reference-map", "$CH34:out_temp",
        "--export-formats", "onnx,torch",
        "--export-dir", str(work / "export_lpv"),
        "--out", str(work / "lpv_run_result.json"),
    ])
    lpv_run = json.loads((work / "lpv_run_result.run.json").read_text(encoding="utf-8-sig"))
    from loaders.twin_builder_exports import read_datasets as read_aedt
    aedt = read_aedt(fx["lpv_thermal"] / "validation.aedt")
    truth = np.asarray(aedt["$CH34"]["value"])
    lpv_result = json.loads(Path(lpv_run["result_path"]).read_text(encoding="utf-8-sig"))
    state_prediction = np.asarray(lpv_result["state_space_lpv"]["prediction_absolute"])[:, 0]
    causal_prediction = np.asarray(lpv_result["causal_lpv"]["prediction"])[:, 0] + truth[0]
    lpv_guard = lpv_result["state_space_lpv"]["schedule_guard"]
    lpv_uncertainty = lpv_result["state_space_lpv"]["uncertainty"]
    from route_fits.fit_lpv import schedule_context as lpv_schedule_context
    truth_at_prediction = np.interp(np.asarray(lpv_result["state_space_lpv"]["validation_time"]),
                                    np.asarray(aedt["$CH34"]["time"]), truth)
    state_error = state_prediction - truth_at_prediction
    causal_error = causal_prediction - truth_at_prediction
    state_max = float(np.max(np.abs(state_error)))
    causal_max = float(np.max(np.abs(causal_error)))
    state_abs_rel = float(np.linalg.norm(state_error) / np.linalg.norm(truth_at_prediction))
    causal_abs_rel = float(np.linalg.norm(causal_error) / np.linalg.norm(truth_at_prediction))
    check("unified LPV state-space/causal + portable export",
          rc == 0
          and len(state_prediction) > 1
          and state_max < 0.75 and causal_max < 0.3
          and state_abs_rel < 0.002 and causal_abs_rel < 0.002
          and lpv_run.get("export", {}).get("returncode") == 0,
          f"rc={rc} state={state_max:.6f}/{state_abs_rel:.6f} "
          f"causal={causal_max:.6f}/{causal_abs_rel:.6f}")
    lpv_manifest = json.loads(
        (work / "export_lpv/metadata/manifest.json").read_text(encoding="utf-8-sig")
    )
    lpv_onnx = lpv_manifest.get("exports", {}).get("onnx", {})
    lpv_rows = lpv_onnx.get("validation", {}).get("rows", [])
    check("LPV ONNX contract + linear/pchip divergence",
          lpv_export_accepted(lpv_onnx)
          and bool(lpv_onnx.get("sha256"))
          and (not lpv_rows
               or all("pchip_divergence" in row for row in lpv_rows)),
          json.dumps({
              "status": lpv_onnx.get("status"),
              "rows": len(lpv_rows),
              "max_rel_L2": lpv_onnx.get("validation", {}).get("max_rel_L2"),
          }))
    lpv_torch = lpv_manifest.get("exports", {}).get("torch", {})
    lpv_torch_rows = lpv_torch.get("validation", {}).get("rows", [])
    check("LPV torch contract + linear/pchip divergence",
          combine(
              lpv_torch_accepted(lpv_torch),
              not lpv_torch_rows
              or all("pchip_divergence" in row for row in lpv_torch_rows),
          ),
          json.dumps({
              "status": lpv_torch.get("status"),
              "rows": len(lpv_torch_rows),
              "max_rel_L2": lpv_torch.get("validation", {}).get("max_rel_L2"),
          }))
    lpv_kinds = lpv_onnx.get("validation", {}).get("request_kinds", [])
    lpv_torch_kinds = lpv_torch.get("validation", {}).get("request_kinds", [])
    check("LPV ONNX probes include schedule sweep",
          not lpv_rows or "schedule_sweep" in lpv_kinds,
          json.dumps(lpv_kinds))
    check("LPV torch probes include schedule sweep",
          not lpv_torch_rows or "schedule_sweep" in lpv_torch_kinds,
          json.dumps(lpv_torch_kinds))
    check("LPV export tree is clean",
          not list((work / "export_lpv").rglob("__pycache__"))
          and not (work / "export_lpv" / "export_result.json").exists(),
          str(sorted(str(item.relative_to(work / "export_lpv"))
                     for item in (work / "export_lpv").rglob("__pycache__"))))
    lpv_model = json.loads(
        (work / "export_lpv/model/selected_model.json").read_text(encoding="utf-8-sig")
    )
    lpv_sampling = (lpv_onnx.get("validation") or {}).get("sampling") or {}
    check("LPV ONNX declares the sampling its graph assumes",
          lpv_sampling.get("required_dt")
          == (lpv_model.get("domain_guard") or {}).get("kernel_dt")
          and lpv_sampling.get("time_input") is False
          and lpv_sampling.get("off_grid_policy") == "resample_to_required_dt",
          json.dumps(lpv_sampling)[:300])
    model_card = (work / "export_lpv/reports/model_card.md").read_text(encoding="utf8")
    check("model card states the ONNX resampling requirement",
          "ONNX graph: resample requests to dt=" in model_card
          and "predict.py" in model_card
          and "resamples request time itself" in model_card,
          model_card[-400:])
    # Twin Builder step files do not have to share one horizon; the exporter
    # must truncate every kernel to the common one and say so.
    mixed_root = work / "lpv_mixed_horizon"
    shutil.copytree(fx["lpv_thermal"], mixed_root)
    short_step = mixed_root / "heat_b_1LPM.txt"
    kept = []
    for line in short_step.read_text(encoding="utf8").splitlines():
        text = line.strip()
        if text and not text.startswith("//") and float(text.split()[1]) <= 2.0 + 1e-9:
            kept.append(text)
    short_step.write_text("//TimeStep flowtime out_temp\n" + "\n".join(kept) + "\n",
                          encoding="utf8")
    mixed_export = mcp_mod.export_surrogate(
        result=str(lpv_run["result_path"]),
        output=str(work / "export_lpv_mixed"),
        package_root=str(mixed_root),
        export_formats="onnx",
    )
    mixed_dir = work / "export_lpv_mixed"
    mixed_model_path = mixed_dir / "model/selected_model.json"
    mixed_model = (json.loads(mixed_model_path.read_text(encoding="utf-8-sig"))
                   if mixed_model_path.is_file() else {})
    kernel_lengths = {}
    mixed_npz_path = mixed_dir / "model/selected_model.npz"
    if mixed_npz_path.is_file():
        with np.load(mixed_npz_path) as mixed_npz:
            kernel_lengths = {
                key: int(mixed_npz[key].shape[0])
                for key in mixed_npz.files if key.startswith("kernel__")
            }
    mixed_guard = mixed_model.get("domain_guard") or {}
    check("LPV export truncates kernels to the shared step horizon",
          mixed_export.get("returncode") == 0
          and mixed_guard.get("kernel_truncated_to_common_horizon") is True
          and len(set(kernel_lengths.values())) == 1
          and len(kernel_lengths) == 10
          and abs(float(mixed_guard.get("kernel_time_range", [0, 0])[-1]) - 2.0) < 1e-9
          and lpv_export_accepted(mixed_export.get("exports", {}).get("onnx", {})),
          json.dumps({
              "returncode": mixed_export.get("returncode"),
              "guard": mixed_guard,
              "lengths": sorted(set(kernel_lengths.values())),
              "n_kernels": len(kernel_lengths),
          })[:400])
    # "<input>_<p>*.txt" must not let p=1 pick up the p=1.5 step file.
    from route_fits.fit_lpv import load_step
    step_root = work / "lpv_step_lookup"
    step_root.mkdir(parents=True, exist_ok=True)
    (step_root / "h_1LPM.txt").write_text(
        "//TimeStep flowtime out\n0 0 10\n1 1 11\n", encoding="utf8")
    (step_root / "h_1.5LPM.txt").write_text(
        "//TimeStep flowtime out\n0 0 20\n1 1 21\n", encoding="utf8")
    lookup_error = ""
    lookup_values = {}
    try:
        for step_parameter in (1.0, 1.5):
            _, lookup_response = load_step(step_root, "h", step_parameter)
            lookup_values[step_parameter] = float(lookup_response[0, 0])
    except Exception as exc:
        lookup_error = str(exc)
    (step_root / "h_01LPM.txt").write_text(
        "//TimeStep flowtime out\n0 0 30\n1 1 31\n", encoding="utf8")
    try:
        load_step(step_root, "h", 1.0)
        ambiguous_error = ""
    except ValueError as exc:
        ambiguous_error = str(exc)
    check("LPV step lookup matches the parameter exactly",
          lookup_values == {1.0: 10.0, 1.5: 20.0}
          and not lookup_error
          and "ambiguous step responses" in ambiguous_error
          and "h_01LPM.txt" in ambiguous_error,
          json.dumps({"values": lookup_values, "error": lookup_error,
                      "ambiguous": ambiguous_error[:160]}))

    rc, out = run([
        run_rom, "--root", str(fx["lpv_coarse"]), "--package-type", "lpv",
        "--aedt-file", str(fx["lpv_coarse"] / "validation.aedt"),
        "--schedule-dataset", "$CH33", "--amplitudes", "1.0,1.0",
        "--lpv-method", "causal", "--reference-map", "$CH34:out_temp",
        "--export-formats", "onnx,torch",
        "--export-dir", str(work / "export_lpv_coarse"),
        "--out", str(work / "lpv_coarse_run.json"),
    ])
    coarse_manifest_path = work / "export_lpv_coarse/metadata/manifest.json"
    coarse_exports = {}
    if coarse_manifest_path.is_file():
        coarse_manifest = json.loads(coarse_manifest_path.read_text(encoding="utf-8-sig"))
        coarse_exports = coarse_manifest.get("exports", {})
    coarse_direct = []
    coarse_model_json = work / "export_lpv_coarse/model/selected_model.json"
    coarse_model_npz = work / "export_lpv_coarse/model/selected_model.npz"
    if coarse_model_json.is_file():
        for dtype_name in ("float32", "float64"):
            coarse_direct.append(export_onnx(
                coarse_model_json, coarse_model_npz,
                work / f"lpv_coarse_onnx_{dtype_name}",
                onnx_dtype=dtype_name,
            ))
    coarse_entries = [
        coarse_exports.get("onnx", {}), coarse_exports.get("torch", {}),
        *coarse_direct,
    ]

    def coarse_warns(entry):
        if entry.get("status") == "skipped":
            return True
        return (entry.get("validation", {}).get("warning")
                == "parameter_grid_too_coarse_to_validate_interpolation")

    check("coarse LPV grid warns instead of passing silently",
          combine(
              rc == 0,
              bool(coarse_entries) and all(coarse_warns(item) for item in coarse_entries),
          ),
          json.dumps([
              item.get("validation", item) for item in coarse_entries
          ])[:600])

    import export_surrogate_package as export_pkg

    def _write_unknown_model(payload, model_dir, model_file):
        (model_dir / "selected_model.json").write_text(
            json.dumps({"model_type": "mystery_model"}), encoding="utf8")
        np.savez_compressed(model_dir / "selected_model.npz", x=np.zeros(1))
        return {"model_type": "mystery_model", "format": ["json"]}

    from unittest import mock
    with mock.patch.object(export_pkg, "_export_static", _write_unknown_model):
        unknown_export = export_pkg.export_package(
            Path(dynamic_run["result_path"]), work / "export_unknown", kind="static")
    unknown_onnx = unknown_export.get("exports", {}).get("onnx", {})
    check("unknown model_type is unsupported, not unverified",
          unknown_onnx.get("status") == "unsupported"
          and "unsupported" in str(unknown_onnx.get("reason", "")),
          json.dumps(unknown_export.get("exports", {}))[:300])

    schedule_guard = lpv_schedule_context(
        np.asarray([1.0, 2.0]), np.asarray([0.5, 1.5, 2.5]),
    )
    check("LPV schedule guard + LOSO uncertainty",
          schedule_guard["extrapolation"] is True
          and schedule_guard["outside_steps"] == 2
          and lpv_guard["extrapolation"] is False
          and lpv_guard["inside_fraction"] == 1.0
          and lpv_uncertainty["source"].startswith("leave-one-scheduling-point-out")
          and all(item["rmse_delta_C"] is not None
                  for item in lpv_uncertainty["per_output"].values()))

    with np.load(
        work / "export_lpv/model/selected_model.npz", allow_pickle=False,
    ) as lpv_package:
        lpv_time = np.asarray(lpv_package["time"], dtype=float)
        lpv_schedule_time = np.asarray(lpv_package["schedule_time"], dtype=float)
    lpv_request = {
        "inputs": {
            "heat_a": np.ones(len(lpv_time)).tolist(),
            "heat_b": np.full(len(lpv_time), 0.5).tolist(),
        },
        "time": lpv_time.tolist(),
    }
    lpv_prediction = surrogate_inf.predict(work / "export_lpv", lpv_request)
    check(
        "portable LPV generic inputs+time request",
        lpv_prediction.get("finite") is True
        and lpv_prediction.get("shape") == [len(lpv_time), 1]
        and lpv_prediction.get("applicability", {}).get("status") == "in_domain",
    )
    ood_request = {
        **lpv_request,
        "schedule_time": lpv_schedule_time.tolist(),
        "schedule_value": [4.0] * len(lpv_schedule_time),
    }
    ood_prediction = surrogate_inf.predict(work / "export_lpv", ood_request)
    ood_rejected = False
    try:
        surrogate_inf.predict(
            work / "export_lpv", {**ood_request, "ood_policy": "error"},
        )
    except ValueError as exc:
        ood_rejected = "out-of-domain" in str(exc)
    check(
        "portable LPV out-of-domain guard",
        ood_prediction.get("applicability", {}).get("status") == "out_of_domain"
        and ood_prediction.get("applicability", {}).get("parameter_outside_steps")
        == len(lpv_time)
        and ood_rejected,
    )
    ctx.shared['dynamic_run'] = dynamic_run
    ctx.shared['lti_run'] = lti_run
