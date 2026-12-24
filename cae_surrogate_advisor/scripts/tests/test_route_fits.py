"""Static field, ONNX and Route A/B/C/E fit checks."""
from __future__ import annotations

import importlib
import importlib.util
import json
from pathlib import Path

from smoke_lib import (
    cae_runtime,
    mcp_mod,
    surrogate_inf,
)


def run(ctx):
    work = ctx.work
    fx = ctx.fx
    scal = ctx.scal
    arx = ctx.arx
    pred = ctx.pred
    run = ctx.run
    check = ctx.check
    combine = ctx.combine

    import numpy as np
    have_scipy = importlib.util.find_spec("scipy") is not None

    def onnx_accepted(entry):
        if importlib.util.find_spec("onnx") is None:
            return (entry.get("status") == "skipped"
                    and "onnx unavailable" in str(entry.get("reason", "")))
        if importlib.util.find_spec("onnxruntime") is None:
            return entry.get("status") in {"ok", "unverified"}
        return (entry.get("status") == "ok"
                and entry.get("validation", {}).get("threshold_pass") is True)

    def torch_accepted(entry):
        if importlib.util.find_spec("torch") is None:
            return None
        return (entry.get("status") == "ok"
                and bool(entry.get("sha256"))
                and entry.get("validation", {}).get("threshold_pass") is True)

    def lpv_export_accepted(entry):
        """LPV is legitimately unverified when the linear graph drifts from PCHIP."""
        status = entry.get("status")
        if status == "skipped":
            return True
        if status == "unverified":
            reason = str(
                entry.get("reason")
                or entry.get("validation", {}).get("reason", "")
            )
            return ("linear interpolation deviates" in reason
                    or "onnxruntime unavailable" in reason)
        return (status == "ok"
                and entry.get("validation", {}).get("threshold_pass") is True)

    def lpv_torch_accepted(entry):
        if importlib.util.find_spec("torch") is None:
            return None if entry.get("status") == "skipped" else False
        return lpv_export_accepted(entry)

    poly2 = surrogate_inf._poly_features(np.asarray([[2.0, 3.0]]), 2)
    poly3 = surrogate_inf._poly_features(np.asarray([[2.0, 3.0]]), 3)
    check(
        "portable NARX polynomial feature order",
        np.allclose(poly2, [[2.0, 3.0, 4.0, 6.0, 9.0]])
        and np.allclose(poly3, [[2.0, 3.0, 4.0, 6.0, 9.0, 8.0, 12.0, 18.0, 27.0]]),
    )

    static_pkg = work / "static_inference_pkg"
    static_model_dir = static_pkg / "model"
    static_model_dir.mkdir(parents=True, exist_ok=True)
    (static_model_dir / "selected_model.json").write_text(json.dumps({
        "model_type": "affine_field_basis",
        "input_names": ["x1", "x2"],
        "field_name": "legacy_field",
        "n_points": 2,
        "affine": True,
        "active_inputs": [True, True],
    }), encoding="utf8")
    np.savez_compressed(
        static_model_dir / "selected_model.npz",
        mu_mean=np.zeros(2),
        mu_std=np.ones(2),
        B=np.asarray([[1.0, 2.0, 3.0, 4.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]),
    )
    static_prediction = surrogate_inf.predict(
        static_pkg, {"inputs": {"x1": [2.0], "x2": [3.0]}},
    )
    check(
        "portable static inference legacy field fallback",
        static_prediction.get("finite") is True
        and static_prediction.get("shape") == [1, 4]
        and static_prediction.get("outputs", {}).get("legacy_field")
        == [[1.0, 2.0], [3.0, 4.0]],
    )
    from export_formats.onnx_export import export as export_onnx

    static_onnx = {
        dtype_name: export_onnx(
            static_pkg / "model" / "selected_model.json",
            static_pkg / "model" / "selected_model.npz",
            work / f"static_onnx_{dtype_name}",
            onnx_dtype=dtype_name,
        )
        for dtype_name in ("float32", "float64")
    }
    check("static ONNX contract float32/float64",
          all(onnx_accepted(item) for item in static_onnx.values()),
          json.dumps({
              name: item.get("validation", {}).get("max_rel_L2", item.get("status"))
              for name, item in static_onnx.items()
          }))
    from export_formats.torch_export import export as export_torch

    static_torch = export_torch(
        static_pkg / "model" / "selected_model.json",
        static_pkg / "model" / "selected_model.npz",
        work / "static_torch",
    )
    check("static torch contract",
          torch_accepted(static_torch),
          json.dumps(static_torch.get("validation", static_torch))[:400])

    from export_formats.contract import write_fit_result
    from export_surrogate_package import export_fit_result

    fit_rng = np.random.default_rng(0)
    fit_cases = {
        "pod_rbf": {
            "model": {
                "model_type": "pod_rbf",
                "input_names": ["p", "q"],
                "output_names": ["field"],
                "length_scale": 0.8,
                "input_ranges": {"p": [-1.0, 1.0], "q": [-1.0, 1.0]},
            },
            "arrays": {
                "basis": fit_rng.standard_normal((8, 3)),
                "pod_mean": fit_rng.standard_normal(8),
                "centers": fit_rng.standard_normal((4, 2)),
                "weights": fit_rng.standard_normal((4, 3)),
                "mu_mean": np.zeros(2),
                "mu_std": np.ones(2),
            },
            "request": {"inputs": {"p": [0.3], "q": [-0.2]}},
        },
        "pod_rbf_tps": {
            "model": {
                "model_type": "pod_rbf",
                "input_names": ["p", "q"],
                "output_names": ["field"],
                "kernel": "thin_plate_spline",
                "rbf_degree": 1,
                "length_scale": None,
                "input_ranges": {"p": [-1.0, 1.0], "q": [-1.0, 1.0]},
            },
            "arrays": {
                "basis": fit_rng.standard_normal((8, 3)),
                "pod_mean": fit_rng.standard_normal(8),
                "centers": fit_rng.standard_normal((5, 2)),
                "weights": fit_rng.standard_normal((5, 3)),
                "poly_coefficients": fit_rng.standard_normal((3, 3)),
                "mu_mean": np.zeros(2),
                "mu_std": np.ones(2),
            },
            "request": {"inputs": {"p": [0.3], "q": [-0.2]}},
        },
        "dmd_operator": {
            "model": {
                "model_type": "dmd_operator",
                "input_names": ["u"],
                "output_names": ["y0", "y1", "y2", "y3"],
                "input_ranges": {"u": [-1.0, 1.0]},
            },
            "arrays": {
                "A_tilde": np.asarray([[0.9, 0.0], [0.0, 0.5]]),
                "modes": fit_rng.standard_normal((4, 2)),
                "eigvals": np.asarray([0.9, 0.5]),
                "B": np.asarray([[0.1], [0.2]]),
            },
            "request": {"inputs": {"u": [0.0, 1.0, 0.5]}},
        },
        "scalar_response_surface": {
            "model": {
                "model_type": "scalar_response_surface",
                "input_names": ["a", "b"],
                "output_names": ["value"],
                "input_ranges": {"a": [-1.0, 1.0], "b": [-1.0, 1.0]},
            },
            "arrays": {
                "coefficients": np.asarray([1.5, -0.5, 0.25]),
                "exponents": np.asarray([[1.0, 0.0], [0.0, 1.0], [2.0, 1.0]]),
                "mu_mean": np.zeros(2),
                "mu_std": np.ones(2),
            },
            "request": {"inputs": {"a": [0.7], "b": [-0.3]}},
        },
    }
    for fit_name, fit_case in fit_cases.items():
        fit_dir = work / f"fit_{fit_name}"
        write_fit_result(
            fit_case["model"], fit_case["arrays"],
            fit_dir / "fit_model.json", fit_dir / "fit_model.npz",
        )
        fit_export = export_fit_result(
            fit_dir / "fit_model.json", fit_dir / "fit_model.npz",
            fit_dir / "package", export_formats="onnx",
        )
        fit_onnx = fit_export.get("exports", {}).get("onnx", {})
        fit_request = fit_dir / "request.json"
        fit_request.write_text(json.dumps(fit_case["request"]), encoding="utf8")
        fit_rc, fit_out = run([
            str(fit_dir / "package" / "inference" / "predict.py"),
            "--package", str(fit_dir / "package"),
            "--request", str(fit_request),
        ])
        try:
            fit_portable = json.loads(fit_out)
        except Exception:
            fit_portable = {}
        fit_expected = surrogate_inf.predict(
            str(fit_dir / "package"), fit_case["request"],
        ).get("outputs", {})
        fit_portable_outputs = fit_portable.get("outputs", {})
        fit_outputs_match = bool(fit_expected) and all(
            np.allclose(
                np.asarray(fit_expected[key], dtype=float),
                np.asarray(fit_portable_outputs.get(key, []), dtype=float),
                atol=1e-6,
            )
            for key in fit_expected
        )
        check(
            f"fit-result {fit_name} -> ONNX + portable inference",
            combine(
                fit_rc == 0 and fit_portable.get("finite") is True
                and fit_outputs_match,
                onnx_accepted(fit_onnx),
            ),
            json.dumps({
                "onnx": fit_onnx.get("validation", fit_onnx),
                "portable": str(fit_portable)[:120],
            })[:400],
        )

    if have_scipy:
        from scipy.linalg import expm

        zoh_a = np.asarray([[-2.0, 1.0], [0.0, -0.5]])
        zoh_b = np.asarray([[1.0], [2.0]])
        zoh_dt = 0.15
        zoh_ad, zoh_bd = surrogate_inf.discretize_zoh(zoh_a, zoh_b, zoh_dt)
        zoh_block = np.zeros((3, 3))
        zoh_block[:2, :2] = zoh_a * zoh_dt
        zoh_block[:2, 2:] = zoh_b * zoh_dt
        zoh_reference = expm(zoh_block)
        zoh_error = max(
            float(np.max(np.abs(zoh_ad - zoh_reference[:2, :2]))),
            float(np.max(np.abs(zoh_bd - zoh_reference[:2, 2:]))),
        )
        check("portable LTI exact ZOH", zoh_error < 1e-12, f"max {zoh_error:.2e}")
    else:
        print("SKIP  portable LTI exact ZOH (scipy not installed)", flush=True)

    rows = [
        line.split()
        for line in (fx["scalar_linear"] / "scalar_V.data")
        .read_text(encoding="utf-8-sig")
        .splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    mu_s = [float(v) for v in rows[0][:3]]
    y_true = np.asarray([float(v) for v in rows[0][3:]])
    out_npz = fx["scalar_linear"] / "pred_scalar.npz"
    rc, out = run([pred, "--basis", str(fx["scalar_linear"] / "scalar_basis.npz"),
                   "--mu", ",".join(repr(v) for v in mu_s),
                   "--out", str(out_npz)])
    err = float(np.max(np.abs(np.load(out_npz)["fields"].ravel() - y_true))
                / max(np.max(np.abs(y_true)), 1e-30))
    check("scalar predict roundtrip", rc == 0 and err < 1e-6, f"max rel {err:.2e}")

    rc, out = run([scal, "--config", str(fx["scalar_zero"] / "config.json")])
    check("scalar zero-output row", rc == 0
          and "zero-output validation rows: 1" in out
          and "EXACT affine/linear map" in out)

    arx_json = work / "route_c_arx.json"
    rc, out = run([
        arx,
        "--csv", str(fx["route_c_arx"] / "arx.csv"),
        "--time-col", "0",
        "--input-cols", "1,2",
        "--output-cols", "3",
        "--train-frac", "0.7",
        "--out", str(arx_json),
    ])
    arx_result = json.loads(arx_json.read_text(encoding="utf-8-sig")) if arx_json.exists() else {}
    check("route C ARX multi-input",
          rc == 0
          and arx_result.get("test_relL2_mean", 1.0) < 1e-9
          and np.asarray(arx_result.get("b_input_gain", [])).shape == (1, 2),
          f"mean {arx_result.get('test_relL2_mean')}")

    have_ezyrb = importlib.util.find_spec("ezyrb") is not None
    have_pydmd = importlib.util.find_spec("pydmd") is not None
    have_smt = importlib.util.find_spec("smt") is not None

    def fit_onnx_ok(result):
        entry = (result.get("exports") or {}).get("onnx") or {}
        return (entry.get("status") == "ok"
                and entry.get("validation", {}).get("threshold_pass") is True)

    original_installed = cae_runtime.installed

    def fake_installed(package: str) -> bool:
        return False if package == "EZyRB" else original_installed(package)

    try:
        cae_runtime.installed = fake_installed
        try:
            missing_fit = mcp_mod.fit_surrogate(
                route="B", data_dir=str(fx["route_b_lowrank"]),
            )
            # Direct calls return the structured dict; MCP calls raise
            # ToolError whose message is the same JSON payload.
            missing_fit_error = json.dumps(missing_fit)
        except Exception as exc:
            missing_fit_error = str(exc)
    finally:
        cae_runtime.installed = original_installed
    check("fit_surrogate missing EZyRB is structured",
          "missing required libraries" in missing_fit_error
          and "pip install ezyrb" in missing_fit_error
          and "returncode" not in missing_fit_error,
          missing_fit_error[:180])

    # EZyRB's reduction/AE modules import torch at import time, so an
    # EZyRB install without torch must be reported before the subprocess
    # dies with a raw traceback.
    def fake_installed_no_torch(package: str) -> bool:
        return False if package == "torch" else original_installed(package)

    try:
        cae_runtime.installed = fake_installed_no_torch
        try:
            torch_missing = mcp_mod.fit_surrogate(
                route="B", data_dir=str(fx["route_b_lowrank"]),
            )
            torch_missing_error = json.dumps(torch_missing)
        except Exception as exc:
            torch_missing_error = str(exc)
    finally:
        cae_runtime.installed = original_installed
    check("fit_surrogate requires torch for Route B",
          "missing required libraries" in torch_missing_error
          and "torch" in torch_missing_error
          and "pip install torch" in torch_missing_error
          and "returncode" not in torch_missing_error,
          torch_missing_error[:180])

    check("missing_from_diagnostic maps module names to packages",
          cae_runtime.missing_from_diagnostic(
              "ModuleNotFoundError: No module named 'torch'") == ["torch"]
          and cae_runtime.missing_from_diagnostic(
              "No module named 'ezyrb.reduction.ae'") == ["EZyRB"]
          and cae_runtime.missing_from_diagnostic("some other failure") == [],
          json.dumps(cae_runtime.missing_from_diagnostic(
              "No module named 'torch'")))

    from unittest import mock

    from cae_surrogate_advisor import cae_fit_common

    with mock.patch.object(
        cae_runtime, "cae_runtime_run",
        lambda args, timeout=60: (
            1, "", "ModuleNotFoundError: No module named 'torch'"),
    ):
        mapped = cae_fit_common.run_fitter(
            route="B", method="pod_rbf", script="route_b_pod_surrogate.py",
            source=Path(fx["route_b_lowrank"]), params_text="",
            fit_dir=work / "fit_mapped", package_dir=work / "pkg_mapped",
            normalized_formats="onnx", timeout=5,
        )
    check("run_fitter maps a subprocess ModuleNotFoundError",
          mapped.get("error") == "missing required libraries for this route"
          and mapped.get("missing_libraries") == ["torch"]
          and "pip install torch" in (mapped.get("install_commands") or []),
          json.dumps(mapped)[:200])

    fit_a = mcp_mod.fit_surrogate(
        route="A", data_dir=str(fx["route_a_affine"]),
        output=str(work / "fit_a"),
    )
    check("fit_surrogate route A affine + ONNX",
          fit_a.get("status") == "ok"
          and fit_a.get("metrics", {}).get("validation", {}).get("max_rel_l2", 1.0) <= 1e-12
          and fit_onnx_ok(fit_a),
          json.dumps(fit_a.get("exports") or {})[:180])

    fit_a_tb = mcp_mod.fit_surrogate(
        route="A", data_dir=str(fx["static_rom"]),
        output=str(work / "fit_a_tb"),
    )
    a_tb_model: dict = {}
    if fit_a_tb.get("status") == "ok":
        a_tb_model = json.loads(
            (Path(str(fit_a_tb["fit_dir"])) / "fit_model.json").read_text(
                encoding="utf8")
        )
    a_tb_comparison = (
        (fit_a_tb.get("metrics") or {}).get("official_comparison") or {})
    a_tb_snapshots = [
        int(row["snapshot"])
        for row in ((a_tb_model.get("validation") or {}).get("per_snapshot") or [])
    ]
    check("fit_surrogate route A on a Twin Builder static ROM package",
          fit_a_tb.get("status") == "ok"
          and a_tb_model.get("validation_source") == "official_rom_split"
          and a_tb_model.get("n_validation") == 10
          and a_tb_comparison.get("status") == "compared"
          and a_tb_comparison.get("n_validation") == 10
          and len(a_tb_snapshots) == 10
          and all(index % 2 == 1 for index in a_tb_snapshots)
          and fit_a_tb.get("metrics", {}).get("validation", {}).get(
              "max_rel_l2", 1.0) <= 1e-10
          and fit_onnx_ok(fit_a_tb),
          f"src={a_tb_model.get('validation_source')} "
          f"n={a_tb_model.get('n_validation')} "
          f"cmp={a_tb_comparison.get('status')}/"
          f"{a_tb_comparison.get('n_validation')} "
          f"snap={a_tb_snapshots[:3]}")

    if have_ezyrb:
        # Both synthetic fixtures below were generated from a Gaussian kernel,
        # so they pin the explicit gaussian option; the real Twin Builder
        # package below runs on the thin-plate-spline default.
        fit_b = mcp_mod.fit_surrogate(
            route="B", data_dir=str(fx["route_b_lowrank"]),
            params="rank=3;kernel=gaussian", output=str(work / "fit_b"),
        )
        check("fit_surrogate route B low-rank + ONNX",
              fit_b.get("status") == "ok"
              and fit_b.get("metrics", {}).get("validation", {}).get("max_rel_l2", 1.0) <= 1e-3
              and fit_b.get("metrics", {}).get(
                  "library_vs_contract_rel_l2", 1.0) <= 1e-8
              and fit_onnx_ok(fit_b),
              json.dumps(fit_b.get("exports") or {})[:180])
        b_model: dict = {}
        if fit_b.get("status") == "ok":
            b_model = json.loads(
                (Path(str(fit_b["fit_dir"])) / "fit_model.json").read_text(
                    encoding="utf8")
            )
        check("fit_surrogate route B records adaptive ridge",
              b_model.get("ridge_selection") in (
                  "auto", "auto_ill_conditioned", "provided")
              and isinstance(b_model.get("ridge"), (int, float)),
              f"ridge={b_model.get('ridge')} "
              f"selection={b_model.get('ridge_selection')}")
        fit_b_field = mcp_mod.fit_surrogate(
            route="B", data_dir=str(fx["route_b_field"]),
            params="rank=3;kernel=gaussian", output=str(work / "fit_b_field"),
        )
        b_field_validation = (
            (fit_b_field.get("metrics") or {}).get("validation") or {})
        b_field_per_field = b_field_validation.get("per_field") or {}
        check("fit_surrogate route B field layout per_field",
              fit_b_field.get("status") == "ok"
              and set(b_field_per_field)
              == {"Pressure (Pa)", "Wall Shear Stress (N/m2)"}
              and all({"relative_l2", "max_abs", "rmse"} <= set(value)
                      for value in b_field_per_field.values())
              and b_field_validation.get("relative_l2", 1.0) < 1e-2
              and fit_onnx_ok(fit_b_field),
              json.dumps(b_field_per_field)[:220])
        b_field_pkg = Path(str(fit_b_field.get("package_dir") or ""))
        b_field_manifest_path = b_field_pkg / "metadata" / "manifest.json"
        b_field_manifest = (
            json.loads(b_field_manifest_path.read_text(encoding="utf-8-sig"))
            if b_field_manifest_path.is_file() else {})
        b_field_mesh_arrays: dict = {}
        b_field_npz = b_field_pkg / "model" / "selected_model.npz"
        if b_field_npz.is_file():
            with np.load(b_field_npz, allow_pickle=False) as data:
                b_field_mesh_arrays = {
                    key: data[key] for key in data.files
                    if key.startswith("mesh_points")}
        with np.load(
            Path(str(fx["route_b_field"])) / "reference_mesh.npz", allow_pickle=False,
        ) as fixture_mesh:
            fixture_points = np.asarray(fixture_mesh["points"])
            fixture_raw = np.asarray(fixture_mesh["points_raw"])
        b_field_mesh = b_field_manifest.get("mesh") or {}
        b_field_card_path = b_field_pkg / "reports" / "model_card.md"
        b_field_card = (
            b_field_card_path.read_text(encoding="utf8")
            if b_field_card_path.is_file() else "")
        check("route B package ships the reference mesh",
              b_field_mesh.get("status") == "included"
              and b_field_mesh.get("points_file") == "model/selected_model.npz"
              and b_field_mesh.get("points_key") == "mesh_points"
              and b_field_mesh.get("raw_points_key") == "mesh_points_raw"
              and b_field_mesh.get("n_points") == int(fixture_points.shape[0])
              and "mesh_points" in b_field_mesh_arrays
              and "mesh_points_raw" in b_field_mesh_arrays
              and np.array_equal(b_field_mesh_arrays["mesh_points"], fixture_points)
              and np.array_equal(b_field_mesh_arrays["mesh_points_raw"], fixture_raw)
              and "Reference mesh: `bbox_normalized`" in b_field_card,
              json.dumps(b_field_mesh)[:200])
        b_low_manifest_path = (
            Path(str(fit_b.get("package_dir") or "")) / "metadata" / "manifest.json")
        b_low_mesh = (
            json.loads(b_low_manifest_path.read_text(encoding="utf-8-sig")).get("mesh")
            if b_low_manifest_path.is_file() else None)
        check("route B package without a reference mesh says not_available",
              isinstance(b_low_mesh, dict)
              and b_low_mesh.get("status") == "not_available"
              and bool(b_low_mesh.get("reason")),
              json.dumps(b_low_mesh)[:200])
        fit_b_tb = mcp_mod.fit_surrogate(
            route="B", data_dir=str(fx["static_rom"]),
            params="rank=3", output=str(work / "fit_b_tb"),
        )
        b_tb_model: dict = {}
        if fit_b_tb.get("status") == "ok":
            b_tb_model = json.loads(
                (Path(str(fit_b_tb["fit_dir"])) / "fit_model.json").read_text(
                    encoding="utf8")
            )
        b_tb_comparison = (
            (fit_b_tb.get("metrics") or {}).get("official_comparison") or {})
        check("fit_surrogate route B on a Twin Builder static ROM package",
              fit_b_tb.get("status") == "ok"
              and b_tb_model.get("validation_source") == "official_rom_split"
              and b_tb_model.get("n_validation") == 10
              and b_tb_comparison.get("status") == "compared"
              and b_tb_comparison.get("n_validation") == 10
              and fit_b_tb.get("metrics", {}).get("validation", {}).get(
                  "max_rel_l2", 1.0) <= 1e-10
              and fit_onnx_ok(fit_b_tb),
              f"src={b_tb_model.get('validation_source')} "
              f"cmp={b_tb_comparison.get('status')}/"
              f"{b_tb_comparison.get('n_validation')}")
        b_tb_arrays: dict = {}
        if fit_b_tb.get("status") == "ok":
            with np.load(
                Path(str(fit_b_tb["fit_dir"])) / "fit_model.npz", allow_pickle=False
            ) as b_tb_npz:
                b_tb_arrays = {key: b_tb_npz[key] for key in b_tb_npz.files}
        b_tb_library = fit_b_tb.get("metrics", {}).get("library_vs_contract_rel_l2")
        check("fit_surrogate route B default kernel is the EZyRB thin-plate spline",
              b_tb_model.get("kernel") == "thin_plate_spline"
              and b_tb_model.get("rbf_degree") == 1
              and b_tb_model.get("length_scale") is None
              and b_tb_model.get("length_scale_selection") == "not_applicable"
              and b_tb_arrays.get("poly_coefficients") is not None
              and b_tb_arrays["poly_coefficients"].shape
              == (1 + len(b_tb_model.get("input_names", [])), int(b_tb_model.get("rank", -1)))
              and isinstance(b_tb_library, float) and b_tb_library <= 1e-8
              and fit_onnx_ok(fit_b_tb),
              f"kernel={b_tb_model.get('kernel')} degree={b_tb_model.get('rbf_degree')} "
              f"poly={b_tb_arrays.get('poly_coefficients', np.zeros(0)).shape} "
              f"library={b_tb_library}")
        # The gaussian system on this package is ill-conditioned (cond ~1e11):
        # the float32 graph is honest about it instead of claiming a pass.
        fit_b_gaussian = mcp_mod.fit_surrogate(
            route="B", data_dir=str(fx["static_rom"]),
            params="rank=3;kernel=gaussian", output=str(work / "fit_b_gaussian"),
        )
        b_gaussian_model: dict = {}
        if fit_b_gaussian.get("status") == "ok":
            b_gaussian_model = json.loads(
                (Path(str(fit_b_gaussian["fit_dir"])) / "fit_model.json").read_text(
                    encoding="utf8")
            )
        # The compact MCP payload drops per-request rows; the package manifest
        # keeps the full export validation, so read the rows from there.
        b_gaussian_manifest_path = (
            Path(str(fit_b_gaussian.get("package_dir"))) / "metadata" / "manifest.json"
            if fit_b_gaussian.get("package_dir") else None
        )
        b_gaussian_manifest: dict = {}
        if b_gaussian_manifest_path and b_gaussian_manifest_path.is_file():
            b_gaussian_manifest = json.loads(
                b_gaussian_manifest_path.read_text(encoding="utf-8-sig"))
        b_gaussian_onnx = (
            b_gaussian_manifest.get("exports", {}).get("onnx")
            or (fit_b_gaussian.get("exports") or {}).get("onnx") or {}
        )
        b_gaussian_rows = (b_gaussian_onnx.get("validation") or {}).get("rows") or []
        check("fit_surrogate route B gaussian option keeps LOO length scale",
              fit_b_gaussian.get("status") == "ok"
              and b_gaussian_model.get("kernel") == "gaussian"
              and b_gaussian_model.get("rbf_degree") == -1
              and b_gaussian_model.get("length_scale_selection") == "loo"
              and isinstance(b_gaussian_model.get("length_scale"), float)
              and fit_b_gaussian.get("metrics", {}).get(
                  "library_vs_contract_rel_l2", 1.0) <= 1e-8
              and b_gaussian_onnx.get("status") in ("ok", "unverified")
              and len(b_gaussian_rows) == 3
              and all({"rel_L2", "max_abs_diff", "pass"} <= set(row)
                      for row in b_gaussian_rows)
              and (b_gaussian_onnx.get("status") == "ok")
              == (b_gaussian_onnx.get("validation", {}).get("threshold_pass") is True),
              f"kernel={b_gaussian_model.get('kernel')} "
              f"ls={b_gaussian_model.get('length_scale')} "
              f"library={fit_b_gaussian.get('metrics', {}).get('library_vs_contract_rel_l2')} "
              f"onnx={b_gaussian_onnx.get('status')} "
              f"cond={b_gaussian_model.get('kernel_condition_number')}")
        fit_b_bad_kernel = mcp_mod.fit_surrogate(
            route="B", data_dir=str(fx["static_rom"]),
            params="rank=3;kernel=cubic", output=str(work / "fit_b_bad_kernel"),
        )
        check("fit_surrogate route B rejects an unknown kernel",
              fit_b_bad_kernel.get("status") == "error"
              and "kernel must be one of" in " ".join([
                  str(fit_b_bad_kernel.get("error") or ""),
                  str(fit_b_bad_kernel.get("error_tail") or ""),
              ]),
              f"status={fit_b_bad_kernel.get('status')} "
              f"error={str(fit_b_bad_kernel.get('error'))[:80]}")
    else:
        check("fit_surrogate route B low-rank + ONNX", None, "EZyRB not installed")
        check("fit_surrogate route B records adaptive ridge", None, "EZyRB not installed")
        check("fit_surrogate route B field layout per_field", None,
              "EZyRB not installed")
        check("fit_surrogate route B on a Twin Builder static ROM package", None,
              "EZyRB not installed")
        check("fit_surrogate route B default kernel is the EZyRB thin-plate spline",
              None, "EZyRB not installed")
        check("fit_surrogate route B gaussian option keeps LOO length scale",
              None, "EZyRB not installed")
        check("fit_surrogate route B rejects an unknown kernel",
              None, "EZyRB not installed")

    fit_arx = mcp_mod.fit_surrogate(
        route="C", data_dir=str(fx["route_c_arx"]),
        params="method=arx;input_cols=1,2;output_cols=3",
        output=str(work / "fit_arx"),
    )
    check("fit_surrogate route C ARX + ONNX",
          fit_arx.get("status") == "ok"
          and fit_arx.get("method") == "arx"
          and fit_arx.get("deployable") is True
          and fit_arx.get("metrics", {}).get("arx_test_relL2_mean", 1.0) < 1e-9
          and fit_onnx_ok(fit_arx),
          json.dumps(fit_arx.get("exports") or {})[:180])
    fit_arx_nd = mcp_mod.fit_surrogate(
        route="C", data_dir=str(fx["route_c_arx"]),
        params=(
            "method=arx;input_cols=1,2;output_cols=3;"
            "deployable_rel_l2=1e-12"
        ),
        output=str(work / "fit_arx_not_deployable"),
    )
    check("mcp non-deployable fit reports not_deployable",
          fit_arx_nd.get("status") == "not_deployable"
          and fit_arx_nd.get("deployable") is False
          and bool(fit_arx_nd.get("export_skipped_reason"))
          and bool(fit_arx_nd.get("warning"))
          and (Path(str(fit_arx_nd.get("fit_dir"))) / "fit_model.json").is_file())

    if have_pydmd:
        fit_dmd = mcp_mod.fit_surrogate(
            route="C", data_dir=str(fx["route_c_lti"]), params="method=dmd",
            output=str(work / "fit_dmd"),
        )
        eig_model: dict = {}
        if fit_dmd.get("status") == "ok":
            eig_model = json.loads(
                (Path(str(fit_dmd["fit_dir"])) / "fit_model.json").read_text(
                    encoding="utf8")
            )
        truth_eig = np.linalg.eigvals(np.array([[0.8, 0.1], [-0.05, 0.9]]))
        got_eig = np.asarray(
            [complex(row[0], row[1]) for row in eig_model.get("eigenvalues", [])]
        )

        def eig_key(value):
            return (round(value.real, 9), round(value.imag, 9))

        eig_error = (
            float(np.abs(
                np.asarray(sorted(truth_eig, key=eig_key))
                - np.asarray(sorted(got_eig, key=eig_key))
            ).max())
            if got_eig.size == truth_eig.size else 1.0
        )
        check("fit_surrogate route C DMD eigenvalues + ONNX",
              fit_dmd.get("status") == "ok"
              and eig_error <= 1e-8
              and fit_dmd.get("deployable") is True
              and fit_onnx_ok(fit_dmd),
              f"eig_err {eig_error:.2e}")
        fit_dmd_explicit = mcp_mod.fit_surrogate(
            route="C", data_dir=str(fx["route_c_lti"]),
            params="method=dmd;rank=2", output=str(work / "fit_dmd_rank2"),
        )
        explicit_model: dict = {}
        if fit_dmd_explicit.get("status") == "ok":
            explicit_model = json.loads(
                (Path(str(fit_dmd_explicit["fit_dir"])) / "fit_model.json").read_text(
                    encoding="utf8")
            )
        check("fit_surrogate route C DMD rank default is energy, explicit rank honoured",
              eig_model.get("rank_selection") == "energy"
              and isinstance(eig_model.get("rank"), int)
              and eig_model.get("rank") == eig_model.get("order")
              and eig_model.get("energy_threshold") == 0.999
              and explicit_model.get("rank_selection") == "explicit"
              and explicit_model.get("order") == 2
              and explicit_model.get("rank") == 2
              and explicit_model.get("energy_threshold") is None,
              f"default={eig_model.get('rank_selection')} "
              f"explicit={explicit_model.get('rank_selection')}/"
              f"{explicit_model.get('order')}")
    else:
        check("fit_surrogate route C DMD eigenvalues + ONNX", None,
              "PyDMD not installed")
        check("fit_surrogate route C DMD rank default is energy, explicit rank honoured",
              None, "PyDMD not installed")

    if have_smt:
        fit_e = mcp_mod.fit_surrogate(
            route="E", data_dir=str(fx["route_e_quadratic"]),
            output=str(work / "fit_e"),
        )
        check("fit_surrogate route E quadratic + ONNX",
              fit_e.get("status") == "ok"
              and fit_e.get("metrics", {}).get("validation", {}).get("max_rel_l2", 1.0) <= 1e-6
              and fit_onnx_ok(fit_e),
              json.dumps(fit_e.get("exports") or {})[:180])
        check("fit_surrogate route E deployable from held-out validation",
              fit_e.get("deployable") is True
              and fit_e.get("deployable_basis") == "held_out_validation"
              and fit_e.get("deployable_threshold") == 0.05,
              json.dumps({key: fit_e.get(key) for key in (
                  "deployable", "deployable_basis", "deployable_threshold")}))
        e_pkg_manifest_path = (
            Path(str(fit_e.get("package_dir") or "")) / "metadata" / "manifest.json")
        e_mesh = (
            json.loads(e_pkg_manifest_path.read_text(encoding="utf-8-sig")).get("mesh")
            if e_pkg_manifest_path.is_file() else None)
        check("route E scalar package reports no reference mesh",
              isinstance(e_mesh, dict) and e_mesh.get("status") == "not_available",
              json.dumps(e_mesh)[:160])
        # A cubic surface is outside the quadratic model class: a large
        # held-out error must surface as not_deployable, never as "ok".
        cubic = work / "route_e_cubic"
        (cubic / "train").mkdir(parents=True)
        (cubic / "validation").mkdir(parents=True)
        cubic_rng = np.random.default_rng(41)
        x_cubic_train = cubic_rng.uniform(-1.0, 1.0, size=(24, 2))
        x_cubic_valid = cubic_rng.uniform(-1.0, 1.0, size=(8, 2))

        def cubic_surface(x):
            return (x[:, 0] ** 3 + 2.0 * x[:, 1] ** 3)[:, None]

        np.savetxt(cubic / "train" / "inputs.csv", x_cubic_train, delimiter=",")
        np.savetxt(cubic / "train" / "outputs.csv", cubic_surface(x_cubic_train), delimiter=",")
        np.savetxt(cubic / "validation" / "inputs.csv", x_cubic_valid, delimiter=",")
        np.savetxt(cubic / "validation" / "outputs.csv", cubic_surface(x_cubic_valid), delimiter=",")
        (cubic / "inputs.json").write_text(
            json.dumps({"names": ["x1", "x2"]}), encoding="utf8")
        (cubic / "outputs.json").write_text(
            json.dumps({"names": ["y"]}), encoding="utf8")
        fit_e_cubic = mcp_mod.fit_surrogate(
            route="E", data_dir=str(cubic), output=str(work / "fit_e_cubic"),
        )
        cubic_max = ((fit_e_cubic.get("metrics") or {}).get("validation") or {}).get("max_rel_l2")
        check("fit_surrogate route E not_deployable above deployable_rel_l2",
              fit_e_cubic.get("status") == "not_deployable"
              and fit_e_cubic.get("deployable") is False
              and fit_e_cubic.get("deployable_basis") == "held_out_validation"
              and isinstance(cubic_max, float) and cubic_max > 0.05
              and bool(fit_e_cubic.get("export_skipped_reason"))
              and not fit_e_cubic.get("exported"),
              json.dumps({key: fit_e_cubic.get(key) for key in (
                  "status", "deployable", "deployable_basis",
                  "export_skipped_reason")}) + f" max_rel_l2={cubic_max}")
        # Without a validation split the exact hat-matrix LOO gates
        # deployability; a saturated design (n_samples == n_terms) has none.
        from dataclasses import replace as dc_replace

        from route_fits import route_e_smt as route_e_module
        from route_fits._dataset import Dataset as RouteDataset
        quadratic = RouteDataset.load(fx["route_e_quadratic"])
        loo_dataset = dc_replace(
            quadratic, validation_inputs=None, validation_outputs=None,
            validation_time=None, validation_source="none",
            validation_indices=None,
        )
        loo_result = route_e_module.fit(loo_dataset, {})
        loo_max = loo_result["model"]["leave_one_out"]["max_rel_l2"]
        check("route E leave-one-out deployable basis without a validation split",
              loo_result["deployable_basis"] == "leave_one_out"
              and loo_result["selected_deployable"] is True
              and loo_max <= 1e-8,
              f"basis={loo_result['deployable_basis']} loo_max={loo_max}")
        saturated = dc_replace(
            loo_dataset,
            inputs=quadratic.inputs[:6], outputs=quadratic.outputs[:6],
        )
        saturated_result = route_e_module.fit(saturated, {})
        check("route E saturated design is not deployable",
              saturated_result["deployable_basis"] == "none"
              and saturated_result["selected_deployable"] is False
              and "saturated" in " ".join(saturated_result["model"]["warnings"]),
              json.dumps({key: saturated_result.get(key) for key in (
                  "deployable_basis", "selected_deployable")}))
        cubic_dataset = RouteDataset.load(cubic)
        cubic_loo = route_e_module.fit(dc_replace(
            cubic_dataset, validation_inputs=None, validation_outputs=None,
            validation_time=None, validation_source="none",
            validation_indices=None,
        ), {})
        check("route E leave-one-out rejects a cubic surface",
              cubic_loo["deployable_basis"] == "leave_one_out"
              and cubic_loo["selected_deployable"] is False
              and cubic_loo["model"]["leave_one_out"]["max_rel_l2"] > 0.05,
              json.dumps(cubic_loo["model"]["leave_one_out"]))
        fit_e_tb = mcp_mod.fit_surrogate(
            route="E", data_dir=str(fx["response_surface"]),
            params="output_col=mode1", output=str(work / "fit_e_tb"),
        )
        fit_e_tb_ambiguous = mcp_mod.fit_surrogate(
            route="E", data_dir=str(fx["response_surface"]),
            output=str(work / "fit_e_tb_ambiguous"),
        )
        ambiguous_details = fit_e_tb_ambiguous.get("details") or {}
        check("fit_surrogate route E on a Twin Builder response surface",
              fit_e_tb.get("status") == "ok"
              and (fit_e_tb.get("metrics") or {}).get("validation", {}).get(
                  "max_rel_l2", 1.0) <= 1e-8
              and fit_onnx_ok(fit_e_tb)
              and fit_e_tb_ambiguous.get("status") == "error"
              and "output_col" in " ".join([
                  str(fit_e_tb_ambiguous.get("error") or ""),
                  str(fit_e_tb_ambiguous.get("error_tail") or ""),
                  str(fit_e_tb_ambiguous.get("report_tail") or ""),
              ]),
              f"selected={fit_e_tb.get('status')} "
              f"ambiguous={fit_e_tb_ambiguous.get('status')}")
        check("fit_surrogate route E multi-output failure is structured",
              ambiguous_details.get("required_parameter") == "output_col"
              and ambiguous_details.get("output_columns")
              == ["mode1", "mode2", "mode3"]
              and ambiguous_details.get("fits_required") == 3
              and str((ambiguous_details.get("example") or {}).get(
                  "params", "")).startswith("output_col="),
              json.dumps(ambiguous_details)[:200])

        # Generic train/inputs.csv + outputs.csv table: output_col selects
        # by name or 0-based index on both the train and validation split.
        multi = work / "route_e_multi"
        (multi / "train").mkdir(parents=True)
        (multi / "validation").mkdir(parents=True)
        rng = np.random.default_rng(31)
        x_train = rng.uniform(-1.0, 1.0, size=(20, 2))
        x_valid = rng.uniform(-1.0, 1.0, size=(6, 2))

        def surfaces(x):
            return np.column_stack([
                x[:, 0] ** 2 + 0.5, 3.0 * x[:, 1] - 1.0, x[:, 0] * x[:, 1],
            ])

        np.savetxt(multi / "train" / "inputs.csv", x_train, delimiter=",")
        np.savetxt(multi / "train" / "outputs.csv", surfaces(x_train), delimiter=",")
        np.savetxt(multi / "validation" / "inputs.csv", x_valid, delimiter=",")
        np.savetxt(multi / "validation" / "outputs.csv", surfaces(x_valid), delimiter=",")
        (multi / "inputs.json").write_text(
            json.dumps({"names": ["x1", "x2"]}), encoding="utf8")
        (multi / "outputs.json").write_text(
            json.dumps({"names": ["a", "b", "c"]}), encoding="utf8")
        fit_e_multi_name = mcp_mod.fit_surrogate(
            route="E", data_dir=str(multi), params="output_col=c",
            output=str(work / "fit_e_multi_name"),
        )
        fit_e_multi_index = mcp_mod.fit_surrogate(
            route="E", data_dir=str(multi), params="output_col=0",
            output=str(work / "fit_e_multi_index"),
        )
        fit_e_multi_none = mcp_mod.fit_surrogate(
            route="E", data_dir=str(multi), output=str(work / "fit_e_multi_none"),
        )

        def selected_output(result):
            model_path = Path(str(result.get("fit_dir") or "")) / "fit_model.json"
            if result.get("status") != "ok" or not model_path.is_file():
                return None
            return json.loads(model_path.read_text(encoding="utf8")).get(
                "output_names", [None])[0]

        check("fit_surrogate route E output_col selects a column of a generic table",
              fit_e_multi_name.get("status") == "ok"
              and selected_output(fit_e_multi_name) == "c"
              and fit_e_multi_index.get("status") == "ok"
              and selected_output(fit_e_multi_index) == "a"
              and (fit_e_multi_name.get("metrics") or {}).get(
                  "validation", {}).get("max_rel_l2", 1.0) <= 1e-8
              and fit_e_multi_none.get("status") == "error"
              and (fit_e_multi_none.get("details") or {}).get("output_columns")
              == ["a", "b", "c"],
              f"name={fit_e_multi_name.get('status')}/"
              f"{selected_output(fit_e_multi_name)} "
              f"index={fit_e_multi_index.get('status')}/"
              f"{selected_output(fit_e_multi_index)} "
              f"none={fit_e_multi_none.get('status')}")
    else:
        check("fit_surrogate route E quadratic + ONNX", None, "SMT not installed")
        check("fit_surrogate route E on a Twin Builder response surface", None,
              "SMT not installed")
        check("fit_surrogate route E multi-output failure is structured", None,
              "SMT not installed")
        check("fit_surrogate route E output_col selects a column of a generic table",
              None, "SMT not installed")

    canonical_keys = {"max_rel_l2", "mean_rel_l2", "max_abs"}
    canonical_results = {"A": fit_a, "C/arx": fit_arx}
    if have_pydmd:
        canonical_results["C/dmd"] = fit_dmd
    if have_ezyrb:
        canonical_results["B"] = fit_b
    if have_smt:
        canonical_results["E"] = fit_e
    missing_keys = {
        name: sorted(canonical_keys - set(item.get("metrics", {}).get("validation") or {}))
        for name, item in canonical_results.items()
        if item.get("status") == "ok"
    }
    check("route validation blocks share canonical keys",
          bool(missing_keys) and all(not keys for keys in missing_keys.values()),
          json.dumps(missing_keys))
    ctx.shared['have_scipy'] = have_scipy
