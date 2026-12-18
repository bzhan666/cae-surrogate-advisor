"""End-to-end smoke tests for the scripts and MCP companion.

    python cae_surrogate_advisor/scripts/tests/run_smoke_tests.py [--workdir DIR] [--keep]

Builds synthetic datasets with make_fixtures.py, runs the shipped scripts as
subprocesses and checks the current end-to-end contract:

  audit       --audit prints the G0 report and does not fit
  linear      EXACT affine/linear map (max per-field relL2 < 1e-3)
  derived     von Mises reported but excluded from the verdict
  nonlinear   route selection + "not better than the train-mean baseline"
  constant    VERDICT: N/A (no varying input)
  underdet    VERDICT: N/A (n_train <= n_coefficients)
  predict     linear_predict.py roundtrip relL2 < 1e-6, signed inputs
  scalar      scalar_linearity_check.py: EXACT / NOT linear / N/A + predictor
  ARX         route_fits/fit_arx.py: deterministic multi-input sequential simulation
  twin builder g0_audit.py: Static ROM + Dynamic ROM layouts
  adapters    format_adapters.py: TFRecord and MultiBlock leaf export
  packages    Dynamic, LTI, LPV and static portable-model inference
  numerics    NARX feature order, exact LTI ZOH, LPV domain guard
  compare     Dynamic vendor/open-source missing-metric status
  geometry    NOT linear + match-distance gate (SKIPPED without scipy)
  mcp         RouteSpec, diagnostics, compact/export guards, format dispatch,
              planning argv arrays and eleven-tool registration
  route d     scaffold -> async run -> status -> import (torch subprocess)

Exits 0 when every check passes, 1 otherwise. Needs numpy + pyvista; scipy
for the geometry, LTI ZOH and LPV inference cases.
"""
import argparse
import asyncio
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
REPOSITORY_ROOT = SCRIPTS.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(SCRIPTS))
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))
import make_fixtures  # noqa: E402
import surrogate_inference as surrogate_inf  # noqa: E402

import cae_surrogate_advisor.cae_server as mcp_mod  # noqa: E402
from cae_surrogate_advisor import cae_runtime  # noqa: E402

results: list[tuple[str, bool | None, str]] = []


def run(args):
    proc = subprocess.run([sys.executable, *args], capture_output=True, text=True)
    return proc.returncode, proc.stdout + proc.stderr


def check(name, ok, detail=""):
    if ok is None:
        results.append((name, None, detail))
        print(f"SKIP  {name}" + (f"  [{detail}]" if detail else ""), flush=True)
        return
    results.append((name, bool(ok), detail))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""),
          flush=True)


def combine(*values):
    """Combine optional checks: any failure fails, else any skip skips."""
    if any(value is False for value in values):
        return False
    if any(value is None for value in values):
        return None
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workdir", default=None,
                    help="where to build the fixtures (default: temp dir)")
    ap.add_argument("--keep", action="store_true", help="keep the fixtures")
    args = ap.parse_args()

    work = Path(args.workdir) if args.workdir else Path(tempfile.mkdtemp(prefix="cae_g1_smoke_"))
    work.mkdir(parents=True, exist_ok=True)
    print(f"fixtures -> {work}", flush=True)
    fx = make_fixtures.build_all(work)
    lin = str(SCRIPTS / "linearity_check.py")
    geo = str(SCRIPTS / "geometry_varying_linearity_check.py")
    scal = str(SCRIPTS / "scalar_linearity_check.py")
    g0_script = str(SCRIPTS / "g0_audit.py")
    g1_script = str(SCRIPTS / "g1_linearity.py")
    fmt = str(SCRIPTS / "format_adapters.py")
    arx = str(SCRIPTS / "route_fits" / "fit_arx.py")
    pred = str(SCRIPTS / "linear_predict.py")
    cfg = {k: str(v / "config.json") for k, v in fx.items() if v is not None}

    from dataclasses import FrozenInstanceError
    route_views_ok = True
    for route, spec in mcp_mod.ROUTE_SPECS.items():
        detail = {
            "primary": spec.primary,
            "install": spec.install,
            "docker_needed": spec.docker_needed,
        }
        if spec.library_alternatives:
            detail["alternatives"] = ", ".join(spec.library_alternatives)
        if spec.docker_image:
            detail["docker_image"] = spec.docker_image
        route_views_ok = route_views_ok and all((
            mcp_mod.ROUTE_REQUIREMENTS[route] == {
                "min": list(spec.min_packages),
                "optimal": list(spec.optimal_packages),
            },
            mcp_mod.ROUTE_LIBRARIES[route] == {
                "primary": spec.primary,
                "alternatives": list(spec.library_alternatives),
            },
            mcp_mod.ROUTE_PRIMARY_PACKAGES[route] == list(spec.primary_packages),
            mcp_mod.ROUTE_ALTERNATIVE_PACKAGES[route] == list(spec.alternative_packages),
            mcp_mod.ROUTE_IMPLEMENTATION_RECIPES[route] == list(spec.implementation_recipe),
            mcp_mod.ROUTE_ARCHITECTURE[route] == spec.architecture,
            mcp_mod.ROUTE_LIBRARIES_DETAIL[route] == detail,
            mcp_mod.ROUTE_REFERENCE_TUTORIALS[route] == list(spec.reference_tutorials),
        ))
    route_frozen = False
    try:
        setattr(next(iter(mcp_mod.ROUTE_SPECS.values())), "primary", "changed")
    except FrozenInstanceError:
        route_frozen = True
    check("RouteSpec single source + frozen", route_frozen and route_views_ok)

    run_rc, run_stdout, run_stderr = cae_runtime.cae_runtime_run([
        sys.executable, "-c",
        "import sys; print('stdout-line'); print('stderr-line', file=sys.stderr); sys.exit(3)",
    ], timeout=30)
    check(
        "mcp _run triple + stream combine",
        run_rc == 3
        and run_stdout.strip() == "stdout-line"
        and run_stderr.strip() == "stderr-line"
        and mcp_mod._combine_output(run_stdout, run_stderr) == "stdout-line\nstderr-line"
        and mcp_mod._combine_output("", "\n") == "",
    )

    original_run = cae_runtime.cae_runtime_run
    try:
        cae_runtime.cae_runtime_run = lambda *args, **kwargs: (
            1, "", "diagnostic boom"
        )
        failed_g0 = mcp_mod.g0_audit(str(fx["static_rom"]))
        failed_g1 = mcp_mod.g1_linearity(
            cfg["linear"], output=str(work / "failed_g1_basis.npz")
        )
        failed_rom = mcp_mod.fit_surrogate(
            route="C", data_dir=str(fx["dynamic_rom"]),
            params="method=dynamic", output=str(work / "failed_rom"),
        )
    finally:
        cae_runtime.cae_runtime_run = original_run
    check(
        "mcp stderr preserved in g0/g1 diagnostics",
        "diagnostic boom" in failed_g0.get("report_head", "")
        and failed_g1.get("verdict") == "ERROR"
        and "diagnostic boom" in failed_g1.get("report_head", ""),
    )
    check(
        "mcp fit failure compact keeps error_tail",
        failed_rom.get("returncode") == 1
        and "diagnostic boom" in failed_rom.get("error_tail", "")
        and "report_tail" not in failed_rom,
    )

    original_discover_check = mcp_mod._check_discover_skill_version
    try:
        mcp_mod._check_discover_skill_version = lambda: {
            "local_sha256": "abc123", "sync_needed": False,
        }
        discover_probe = mcp_mod.env_probe("compact", check_discover=True)
    finally:
        mcp_mod._check_discover_skill_version = original_discover_check
    plain_probe = mcp_mod.env_probe("compact", check_discover=False)
    check(
        "mcp compact env_probe + discover retention",
        "physicsnemo_discover_skill" not in plain_probe
        and discover_probe.get("physicsnemo_discover_skill") == {
            "local_sha256": "abc123", "sync_needed": False,
        }
        and mcp_mod._compact({"keep": 1, "drop": None}) == {"keep": 1},
    )

    rc, out = run([lin, "--config", cfg["linear"], "--audit"])
    check("audit", rc == 0 and "audit-only mode" in out and "numeric rank" in out)

    rc, out = run([lin, "--config", cfg["linear"], "--svd-max", "6"])
    check("linear", rc == 0 and "EXACT affine/linear map" in out)
    check("derived excluded from verdict",
          "informational - NOT part of the verdict" in out)

    rc, out = run([lin, "--config", cfg["nonlinear"], "--svd-max", "6"])
    check("nonlinear", rc == 0
          and "continue to SVD-decay-based route selection" in out
          and "not better than the train-mean baseline" in out)

    rc, out = run([lin, "--config", cfg["constant"]])
    check("constant -> N/A", rc == 0 and "VERDICT: N/A - no input varies" in out)

    rc, out = run([lin, "--config", cfg["underdet"]])
    check("underdetermined -> N/A", rc == 0 and "VERDICT: N/A" in out)

    case = fx["linear"] / "samples" / "case012"
    mu = json.loads((case / "loads.json").read_text(encoding="utf-8-sig"))["q4_N"]
    rc, out = run([pred, "--basis", str(fx["linear"] / "affine_basis.npz"),
                   "--mu", ",".join(repr(float(v)) for v in mu),
                   "--truth", str(case / "fields.vtu")])
    errs = [float(x) for x in re.findall(r"^\s+(?:U_m|S_Pa): ([0-9.eE+-]+)$", out, re.M)]
    check("predict roundtrip", rc == 0 and errs and max(errs) < 1e-6,
          f"max relL2 {max(errs):.2e}" if errs else "no relL2 parsed")
    check("signed input exercised", any(v < 0 for v in mu))

    s_lin = str(fx["scalar_linear"] / "config.json")
    rc, out = run([scal, "--config", s_lin, "--audit"])
    check("scalar audit", rc == 0 and "audit-only mode" in out
          and "numeric rank" in out)
    rc, out = run([scal, "--config", s_lin])
    check("scalar linear", rc == 0 and "EXACT affine/linear map" in out)
    rc, out = run([scal, "--config", cfg["scalar_csv"]])
    check("scalar relative CSV + BOM", rc == 0
          and "EXACT affine/linear map" in out
          and "train rows 45 / validation rows 15" in out)
    mcp_scalar_csv = mcp_mod.g0_audit(str(fx["scalar_csv"] / "scalar.csv"))
    check("mcp scalar CSV g0",
          mcp_scalar_csv.get("kind") == "simcenter_scalar_table"
          and mcp_scalar_csv.get("tables", [{}])[0].get("n_rows") == 60
          and mcp_scalar_csv.get("tables", [{}])[0].get("n_columns") == 5)
    rc, out = run([scal, "--config", str(fx["scalar_csv_id"] / "config.json")])
    check("scalar CSV drops leading id column",
          rc == 0 and "EXACT affine/linear map" in out
          and "dropped non-numeric leading column" in out)
    mcp_scalar_id = mcp_mod.g1_linearity(
        str(fx["scalar_csv_id"] / "config.json"), timeout=120
    )
    check("mcp scalar gate tolerates leading id column",
          mcp_scalar_id.get("verdict") == "EXACT"
          and mcp_scalar_id.get("max_test_relL2") is not None)
    plan_scalar_id = mcp_mod.plan_training(
        str(fx["scalar_csv_id"] / "config.json"), route="AUTO"
    )
    check("mcp plan counts rows behind a leading id column",
          plan_scalar_id.get("data", {}).get("n_train") == 30)
    rs_csv_cfg = fx["scalar_csv"] / "response_surface_csv.json"
    rs_csv_cfg.write_text(json.dumps({
        "package_type": "response_surface",
        "file": "scalar.csv",
        "input_columns": ["x1", "x2", "x3"],
        "output_columns": ["y1", "y2"],
    }), encoding="utf8")
    try:
        mcp_rs_csv = mcp_mod.g1_linearity(str(rs_csv_cfg), timeout=120)
        rs_csv_error = str(mcp_rs_csv.get("error", ""))
    except Exception as exc:
        rs_csv_error = str(exc)
    check("mcp response_surface + CSV gives actionable error",
          "omit package_type" in rs_csv_error)
    rc, out = run([scal, "--config", str(fx["scalar_nonlinear"] / "config.json")])
    check("scalar nonlinear", rc == 0 and "NOT linear" in out)
    rc, out = run([scal, "--config", str(fx["scalar_constant"] / "config.json")])
    check("scalar constant -> N/A", rc == 0 and "VERDICT: N/A" in out)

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
            missing_fit_error = str(missing_fit.get("error", ""))
        except Exception as exc:
            missing_fit_error = str(exc)
    finally:
        cae_runtime.installed = original_installed
    check("fit_surrogate missing EZyRB is structured",
          "missing required libraries" in missing_fit_error
          and "pip install ezyrb" in missing_fit_error
          and "returncode" not in missing_fit_error,
          missing_fit_error[:180])

    fit_a = mcp_mod.fit_surrogate(
        route="A", data_dir=str(fx["route_a_affine"]),
        output=str(work / "fit_a"),
    )
    check("fit_surrogate route A affine + ONNX",
          fit_a.get("status") == "ok"
          and fit_a.get("metrics", {}).get("validation", {}).get("max_rel_l2", 1.0) <= 1e-12
          and fit_onnx_ok(fit_a),
          json.dumps(fit_a.get("exports") or {})[:180])

    if have_ezyrb:
        fit_b = mcp_mod.fit_surrogate(
            route="B", data_dir=str(fx["route_b_lowrank"]),
            params="rank=3", output=str(work / "fit_b"),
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
            params="rank=3", output=str(work / "fit_b_field"),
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
    else:
        check("fit_surrogate route B low-rank + ONNX", None, "EZyRB not installed")
        check("fit_surrogate route B records adaptive ridge", None, "EZyRB not installed")
        check("fit_surrogate route B field layout per_field", None,
              "EZyRB not installed")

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
    else:
        check("fit_surrogate route E quadratic + ONNX", None, "SMT not installed")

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

    mcp_scalar = mcp_mod.g1_linearity(
        s_lin, timeout=120, output=str(work / "mcp_scalar_basis.npz")
    )
    check("mcp scalar gate parse",
          mcp_scalar["verdict"] == "EXACT"
          and mcp_scalar["max_test_relL2"] is not None
          and mcp_scalar["baseline_mean"] is not None
          and mcp_scalar["baseline_max"] is not None
          and mcp_scalar["basis_path"] is not None,
          f"max {mcp_scalar['max_test_relL2']}")
    mcp_fixed = mcp_mod.g1_linearity(
        cfg["linear"], svd_max=6, timeout=120,
        output=str(work / "mcp_fixed_basis.npz"),
    )
    check("mcp fixed-mesh gate parse",
          mcp_fixed["verdict"] == "EXACT"
          and mcp_fixed["mean_test_relL2"] is not None
          and mcp_fixed["n_train"] == 12)
    mcp_geometry = mcp_mod.g1_linearity(
        cfg["geometry"], svd_max=6, timeout=120,
        output=str(work / "mcp_geometry_basis.npz"),
    )
    check("mcp geometry verdict + match distance",
          mcp_geometry["verdict"] == "NOT_LINEAR"
          and mcp_geometry["match_distance_max"] is not None
          and mcp_geometry["contaminated_by_matching_error"]
          and mcp_geometry.get("spectrum_rank_limited") is True
          and mcp_geometry.get("spectrum_modes_99") is not None
          and mcp_geometry.get("spectrum_modes_999") is not None
          and mcp_geometry.get("match_distance_case_count")
          == mcp_geometry["n_train"] + mcp_geometry["n_test"]
          and len(mcp_geometry.get("match_distance_exceeding") or []) >= 1
          and len(mcp_geometry.get("match_distance_per_case") or [])
          == len(mcp_geometry.get("match_distance_exceeding") or []))
    geo_basis = np.load(work / "mcp_geometry_basis.npz")
    check("geometry basis stores per-case match distance",
          {"match_distance", "match_sids", "match_split"}
          <= set(geo_basis.files)
          and len(geo_basis["match_sids"]) == len(geo_basis["match_distance"])
          and set(geo_basis["match_split"]) <= {"train", "test"})

    geo_keys = mcp_mod.g1_linearity(
        cfg["geometry_keys"], svd_max=6, timeout=120,
    )
    check("geometry loads_json keys list",
          geo_keys.get("verdict") == "NOT_LINEAR"
          and geo_keys.get("n_train") == mcp_geometry.get("n_train"),
          f"n_train {geo_keys.get('n_train')}")

    bom_config = work / "geometry_bom.json"
    bom_config.write_text(
        (fx["geometry"] / "config.json").read_text(encoding="utf-8-sig"),
        encoding="utf-8-sig",
    )
    geo_bom = mcp_mod.g1_linearity(str(bom_config), svd_max=6, timeout=120)
    check("geometry config with UTF-8 BOM",
          geo_bom.get("verdict") == "NOT_LINEAR"
          and geo_bom.get("n_train") == mcp_geometry.get("n_train"))

    bad_cfg_path = work / "geometry_bad_array.json"
    bad_cfg = json.loads(
        (fx["geometry"] / "config.json").read_text(encoding="utf-8-sig"))
    bad_cfg["field_arrays"] = ["U_mag", "p"]
    bad_cfg_path.write_text(json.dumps(bad_cfg), encoding="utf8")
    rc, out = run([geo, "--config", str(bad_cfg_path)])
    check("geometry missing array name suggests closest",
          rc != 0 and "available point arrays" in out
          and "did you mean 'U'" in out)

    mcp_g0_static = mcp_mod.g0_audit(str(fx["static_rom"]))
    check("mcp g0 twin builder subprocess",
          mcp_g0_static.get("returncode") == 0
          and "report_head" not in mcp_g0_static)
    mcp_dynamic = mcp_mod.g0_audit(str(fx["dynamic_rom"]))
    check("mcp g0 twin builder dynamic scenarios",
          mcp_dynamic.get("kind") == "twin_builder_package"
          and mcp_dynamic.get("returncode") == 0
          and "report_head" not in mcp_dynamic)
    series_audit = mcp_mod.g0_audit(str(fx["parametric_series"]))
    series_caps = series_audit.get("capabilities", {})
    check("mcp g0 reports task-intent capabilities",
          series_audit.get("kind") == "parametric_mesh_series"
          and series_caps.get("field_surfaces", {}).get("n_cases") == 3
          and series_caps.get("field_surfaces", {}).get("formats") == ["vtp"]
          and series_caps.get("scalar_qoi", {}).get("n_cases") == 3
          and sorted(series_caps.get("scalar_qoi", {}).get("sources", []))
          == ["forces.json", "params.json"]
          and series_audit.get("task_intent_required") is True
          and series_audit.get("task_intent_options")
          == ["field", "scalar", "both"])

    rc, out = run([g0_script, "--dir", str(fx["static_rom"])])
    m = re.search(r"affine LOO relL2: max ([0-9.eE+-]+)", out)
    check("twin builder static rom", rc == 0 and "Static ROM package" in out
          and "rom header (myROM.rom)" in out
          and m is not None and float(m.group(1)) < 1e-6,
          f"LOO max {m.group(1)}" if m else "no LOO parsed")
    rc, out = run([g0_script, "--dir", str(fx["dynamic_rom"])])
    check("twin builder dynamic rom", rc == 0 and "Dynamic ROM package" in out
          and "input reduction" in out)
    rc, out = run([g0_script, "--dir", str(fx["response_surface"])])
    m_deg1 = re.search(r"degree-1 \(3 terms\) per-output LOO relL2: max ([0-9.eE+-]+)", out)
    m_deg3 = re.search(r"degree-3 \(10 terms\) per-output LOO relL2: max ([0-9.eE+-]+)", out)
    check("twin builder response surface per-output + full cubic",
          rc == 0
          and m_deg1 is not None and float(m_deg1.group(1)) > 0.1
          and m_deg3 is not None and float(m_deg3.group(1)) < 1e-9,
          f"deg1={m_deg1.group(1) if m_deg1 else '?'} deg3={m_deg3.group(1) if m_deg3 else '?'}")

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

    rc, out = run([g1_script, "--config", str(fx["static_rom"] / "config.json")])
    check("g1_linearity static rom (.rom split)",
          rc == 0
          and "from myROM.rom svdLearnSnapshots" in out
          and "EXACT affine/linear map" in out)
    rc, out = run([g1_script, "--config", str(fx["response_surface"] / "config.json")])
    check("g1_linearity response surface (per-output LOO)",
          rc == 0
          and "zero-output validation rows: 1" in out
          and "degree-3 (10 terms)" in out
          and "NOT linear" in out)

    mcp_srom_g1 = mcp_mod.g1_linearity(
        str(fx["static_rom"] / "config.json"),
        timeout=120,
        output=str(work / "mcp_static_rom_basis.npz"),
    )
    check("mcp g1 static_rom (.rom split)",
          mcp_srom_g1.get("kind") == "static_rom"
          and mcp_srom_g1.get("evaluation") == "rom_split"
          and mcp_srom_g1.get("verdict") == "EXACT"
          and mcp_srom_g1.get("n_train") == 10
          and mcp_srom_g1.get("n_test") == 10
          and (mcp_srom_g1.get("max_test_relL2") or 1.0) < 1e-6,
          f"max {mcp_srom_g1.get('max_test_relL2')}")
    mcp_srom_loo = mcp_mod.g1_linearity(
        str(fx["static_rom"] / "config_loo.json"),
        timeout=120,
        output=str(work / "mcp_static_rom_loo_basis.npz"),
    )
    check("mcp g1 static_rom (LOO)",
          mcp_srom_loo.get("kind") == "static_rom"
          and mcp_srom_loo.get("evaluation") == "loo"
          and mcp_srom_loo.get("verdict") == "EXACT"
          and mcp_srom_loo.get("n_train") is None
          and mcp_srom_loo.get("n_test") is None)
    mcp_rs_g1 = mcp_mod.g1_linearity(
        str(fx["response_surface"] / "config.json"),
        timeout=120,
        output=str(work / "mcp_rs_basis.npz"),
    )
    check("mcp g1 response_surface (per-output LOO)",
          mcp_rs_g1.get("kind") == "response_surface"
          and mcp_rs_g1.get("evaluation") == "loo"
          and mcp_rs_g1.get("verdict") == "NOT_LINEAR"
          and mcp_rs_g1.get("n_train") is None
          and (mcp_rs_g1.get("max_test_relL2") or 0.0) > 0.1,
          f"max {mcp_rs_g1.get('max_test_relL2')}")

    mcp_default_g1 = mcp_mod.g1_linearity(cfg["linear"], timeout=120)
    check("mcp g1 default output + structured contract",
          mcp_default_g1.get("verdict") == "EXACT"
          and mcp_default_g1.get("result_schema_version") == "1.0"
          and mcp_default_g1.get("input_ranges")
          and "result_path" not in mcp_default_g1
          and "report_head" not in mcp_default_g1,
          f"schema={mcp_default_g1.get('result_schema_version')}")

    explicit_basis = work / "sidecar_check_basis.npz"
    mcp_explicit_g1 = mcp_mod.g1_linearity(
        cfg["linear"], timeout=120, output=str(explicit_basis)
    )
    check("mcp g1 explicit output has no result sidecar",
          explicit_basis.is_file()
          and mcp_explicit_g1.get("result_schema_version") == "1.0"
          and not explicit_basis.with_suffix(".result.json").exists())

    import pyvista as pv
    fa_path = SCRIPTS / "format_adapters.py"
    fa_spec = importlib.util.spec_from_file_location("format_adapters_smoke", fa_path)
    if fa_spec is None or fa_spec.loader is None:
        raise RuntimeError("could not load format adapters for smoke tests")
    fa_mod: Any = importlib.util.module_from_spec(fa_spec)
    fa_spec.loader.exec_module(fa_mod)
    leaf_a = pv.ImageData(dimensions=(2, 2, 2)).cast_to_unstructured_grid()
    leaf_b = pv.ImageData(dimensions=(3, 2, 2)).cast_to_unstructured_grid()
    nested = pv.MultiBlock([pv.MultiBlock([leaf_a]), leaf_b])
    leaves = fa_mod._collect_leaves(nested)
    check("CGNS MultiBlock flatten", len(leaves) == 2)
    target = work / "multiblock_export.vtu"
    written = fa_mod._save_leaf_export(leaves, target)
    check("CGNS MultiBlock VTU split export",
          len(written) == 2
          and all(Path(item).is_file() for item in written)
          and written[0].name == "leaf_0000.vtu")

    if fx.get("tfrecord") is None:
        print("SKIP  tfrecord adapter (tensorflow not installed)", flush=True)
    else:
        rc, out = run([fmt, "--file", str(fx["tfrecord"] / "train.tfrecord"),
                       "--max-records", "1"])
        check("tfrecord adapter", rc == 0 and "TFRecord:" in out
              and "velocity:" in out and "pressure:" in out)
        kind, evidence = mcp_mod._detect(fx["tfrecord"] / "train.tfrecord")
        check("mcp tfrecord dispatch",
              kind == "format_adapter" and evidence["format"] == "tfrecord")
        mcp_tfrecord = mcp_mod.g0_audit(str(fx["tfrecord"] / "train.tfrecord"))
        check("mcp tfrecord g0 chain",
              mcp_tfrecord["returncode"] == 0
              and "report_head" not in mcp_tfrecord)
        converted = work / "mcp_tfrecord.npz"
        mcp_convert = mcp_mod.convert_format(
            str(fx["tfrecord"] / "train.tfrecord"),
            output=str(converted),
        )
        check("mcp format conversion",
              mcp_convert["returncode"] == 0
              and converted.exists()
              and not converted.with_suffix(".result.json").exists()
              and mcp_convert.get("structured", {}).get("format") == "tfrecord")

    fake_d3plot = work / "d3plot"
    fake_d3plot.write_bytes(b"")
    kind, evidence = mcp_mod._detect(fake_d3plot)
    check("mcp d3plot dispatch",
          kind == "format_adapter" and evidence["format"] == "d3plot")
    mcp_d3plot = mcp_mod.g0_audit(str(fake_d3plot))
    if not cae_runtime.installed("lasso-python"):
        check("mcp d3plot dependency message",
              mcp_d3plot["returncode"] != 0
              and "lasso-python" in mcp_d3plot.get("report_head", ""))
    else:
        check("mcp d3plot structured read failure",
              mcp_d3plot["returncode"] != 0
              and bool(mcp_d3plot.get("report_head", "")))

    script_module_names = sorted(
        ".".join(path.relative_to(SCRIPTS).with_suffix("").parts)
        for path in SCRIPTS.rglob("*.py")
        if path.stem != "__init__"
        and "tests" not in path.parts
        # standalone torch runtime copied into delivered packages
        and "neural_operator_inference" not in path.parts
    )
    script_modules = [
        importlib.import_module(f"cae_surrogate_advisor.scripts.{name}")
        for name in script_module_names
    ]
    check(
        "scripts import as package members",
        len(script_modules) >= 18
        and all(
            (module.__package__ or "").startswith("cae_surrogate_advisor.scripts")
            for module in script_modules
        ),
        f"imported={len(script_modules)}",
    )
    package_exporter = importlib.import_module(
        "cae_surrogate_advisor.scripts.export_surrogate_package"
    )
    package_lti = package_exporter.export_package(
        Path(lti_run["result_path"]), work / "export_lti_package_mode",
        export_formats="onnx",
    )
    package_dynamic = package_exporter.export_package(
        Path(dynamic_run["result_path"]), work / "export_dynamic_package_mode",
        export_formats="onnx",
    )
    check(
        "package-member exporter is callable, not import-only",
        package_lti.get("kind") == "lti"
        and (work / "export_lti_package_mode/model/selected_model.npz").is_file()
        and package_dynamic.get("kind") == "dynamic"
        and (work / "export_dynamic_package_mode/model/selected_model.npz").is_file(),
        json.dumps({
            "lti": package_lti.get("exports", {}).get("onnx", {}).get("status"),
            "dynamic": package_dynamic.get("exports", {}).get("onnx", {}).get("status"),
        }),
    )

    plan = mcp_mod.plan_training(cfg["linear"], route="D")
    check("mcp training plan counts",
          plan["data"]["n_train"] == 12
          and plan["data"]["n_test"] == 5
          and plan["data"]["n_params"] == 3
          and plan["data"]["samples_per_parameter"] == 4.0
          and plan["executable"] is True
          and plan["commands"].get("mcp", {}).get("tool") == "scaffold_training"
          and plan["commands"]["mcp"]["arguments"].get("data_dir")
          and plan["primary_library"]
          and plan["normalization"]
          and plan["gaps"])
    plan_stress = mcp_mod.plan_training(cfg["linear"], route="D", goal="stress")
    check("mcp plan goal schema matches G3 model routing",
          plan_stress.get("goal") == "stress"
          and "MGN local message passing" in plan_stress.get("goal_guidance", ""))
    plan_b = mcp_mod.plan_training(cfg["linear"], route="B")
    check("mcp plan B is executable without entrypoint",
          plan_b.get("executable") is True
          and plan_b["commands"].get("mcp", {}).get("tool") == "fit_surrogate"
          and plan_b["commands"]["mcp"]["arguments"].get("route") == "B"
          and plan_b["commands"]["mcp"]["arguments"].get("data_dir")
          and plan_b.get("reference_tutorials"))
    plan_f = mcp_mod.plan_training(cfg["linear"], route="F")
    check("mcp plan F is plan-only",
          plan_f.get("executable") is False
          and plan_f["commands"] == {}
          and plan_f.get("reference_tutorials")
          and any("plan-only" in gap for gap in plan_f.get("gaps", [])))
    series_dir = str(fx["parametric_series"])
    plan_field = mcp_mod.plan_training(
        series_dir, route="AUTO", task_intent="field"
    )
    check("mcp plan field intent routes parametric series to D",
          plan_field.get("route") == "D"
          and plan_field.get("task_intent") == "field"
          and plan_field.get("intent_assumed") is False
          and plan_field.get("intent_routing", {}).get("route_serves_intent") is True
          and "physicsnemo-discover" in plan_field.get("intent_routing", {}).get("gate", ""))
    plan_scalar = mcp_mod.plan_training(
        series_dir, route="AUTO", task_intent="scalar"
    )
    check("mcp plan scalar intent routes parametric series to E",
          plan_scalar.get("route") == "E"
          and plan_scalar.get("intent_routing", {}).get("candidate_routes")
          == ["E", "B"])
    plan_assumed = mcp_mod.plan_training(series_dir, route="AUTO")
    check("mcp plan default intent is scalar and flagged assumed",
          plan_assumed.get("task_intent") == "scalar"
          and plan_assumed.get("intent_assumed") is True
          and plan_assumed.get("route") == "E")
    plan_bad_intent = mcp_mod.plan_training(
        series_dir, route="AUTO",
        task_intent="tensor",  # type: ignore[arg-type]
    )
    check("mcp plan rejects unknown task intent",
          "unknown task_intent" in str(plan_bad_intent.get("error", "")))
    plan_field_table = mcp_mod.plan_training(
        cfg["scalar_csv"], route="AUTO", task_intent="field"
    )
    check("mcp plan field intent rejects a scalar-only table",
          "no route serves task_intent='field'"
          in str(plan_field_table.get("error", "")))
    plan_mismatch = mcp_mod.plan_training(
        series_dir, route="E", task_intent="field"
    )
    check("mcp plan flags an explicit route that cannot serve the intent",
          plan_mismatch.get("route") == "E"
          and plan_mismatch.get("intent_routing", {}).get("route_serves_intent") is False
          and any("does not serve task_intent" in gap
                  for gap in plan_mismatch.get("gaps", [])))
    entrypoint = work / "train & echo unsafe.py"
    entrypoint.write_text("# test-only training entrypoint\n", encoding="utf8")
    plan_with_entry = mcp_mod.plan_training(
        cfg["linear"], route="D", training_entrypoint=str(entrypoint),
    )
    guarded_commands = plan_with_entry["commands"]
    check("mcp training command guard",
          {"docker_argv", "native_argv", "mcp"} <= set(guarded_commands)
          and guarded_commands["mcp"].get("tool") == "scaffold_training"
          and guarded_commands["mcp"]["arguments"].get("training_entrypoint")
              == str(entrypoint)
          and isinstance(guarded_commands["docker_argv"], list)
          and isinstance(guarded_commands["native_argv"], list)
          and str(entrypoint) in guarded_commands["native_argv"])

    route_d_entry_text = '''import json
from pathlib import Path


def build_model():
    import torch
    return torch.nn.Linear(2, 1)


def run(config):
    import torch
    job = Path(config["job_dir"])
    model = build_model()
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[1.0, -2.0]]))
        model.bias.copy_(torch.tensor([0.5]))
    torch.save(model.state_dict(), job / "checkpoint.pt")
    architecture = {
        "schema_version": "1.0",
        "architecture": "custom",
        "builder": "train_entry:build_model",
        "builder_file": str(Path(__file__).resolve()),
        "input_schema": {"x": {"shape": [1, 2], "dtype": "float32"}},
        "output_schema": {"y": {"shape": [1, 1], "dtype": "float32"}},
        "input_ranges": {"x": [-10.0, 10.0]},
        "example_input": {"x": [[0.0, 0.0]]},
    }
    (job / "architecture.json").write_text(
        json.dumps(architecture), encoding="utf8"
    )
    (job / "metrics.json").write_text(
        json.dumps({"deployable": True, "max_rel_l2": 0.01}), encoding="utf8"
    )
'''
    route_d_placeholder = '''import json
from pathlib import Path


def run(config):
    job = Path(config["job_dir"])
    (job / "checkpoint.pt").write_bytes(b"stub")
    architecture = {
        "schema_version": "1.0",
        "architecture": "custom",
        "builder": "placeholder:build_model",
        "builder_file": str(Path(__file__).resolve()),
        "input_schema": {"x": {"shape": [1, 2], "dtype": "float32"}},
        "output_schema": {"y": {"shape": [1, 1], "dtype": "float32"}},
        "input_ranges": {"x": [-10.0, 10.0]},
        "example_input": {"x": [[0.0, 0.0]]},
    }
    (job / "architecture.json").write_text(
        json.dumps(architecture), encoding="utf8"
    )
    (job / "metrics.json").write_text(
        json.dumps({"deployable": True, "max_rel_l2": 0.01}), encoding="utf8"
    )
'''
    route_d_entry = work / "train_entry.py"
    route_d_entry.write_text(
        route_d_entry_text if cae_runtime.installed("torch")
        else route_d_placeholder,
        encoding="utf8",
    )
    torch_before_route_d = "torch" in sys.modules
    route_d_dir = work / "route_d_job"
    scaffold = mcp_mod.scaffold_training(
        data_dir=str(fx["route_b_lowrank"]), output=str(route_d_dir),
        architecture="custom", training_entrypoint=str(route_d_entry),
    )
    scaffold_job = (
        json.loads((route_d_dir / "job.json").read_text(encoding="utf-8-sig"))
        if (route_d_dir / "job.json").is_file() else {}
    )
    check("route d scaffold writes a runnable job",
          scaffold.get("status") == "scaffolded"
          and scaffold.get("executable") is True
          and scaffold_job.get("status") == "scaffolded"
          and (route_d_dir / "config.json").is_file()
          and (route_d_dir / "train.py").is_file())
    launched = mcp_mod.run_training(str(route_d_dir))
    check("route d run_training starts asynchronously",
          launched.get("status") == "running"
          and isinstance(launched.get("pid"), int)
          and ("torch" in sys.modules) == torch_before_route_d)
    deadline = time.time() + 30
    state = mcp_mod.job_status(str(route_d_dir))
    while state.get("status") == "running" and time.time() < deadline:
        time.sleep(0.2)
        state = mcp_mod.job_status(str(route_d_dir))
    check("route d job completes and reports a result",
          state.get("status") in ("completed", "not_deployable")
          and state.get("returncode") == 0
          and state.get("result", {}).get("deployable") is True,
          json.dumps(state.get("result", {}))[:200])
    route_d_package = work / "surrogate_package_route_d"
    imported = mcp_mod.import_fit_result(
        str(route_d_dir), output=str(route_d_package)
    )
    if cae_runtime.installed("torch"):
        request = work / "route_d_request.json"
        response = work / "route_d_response.json"
        request.write_text(json.dumps({
            "inputs": {"x": [[1.0, 2.0]]}, "ood_policy": "error",
        }), encoding="utf8")
        predict_rc, predict_out = run([
            str(route_d_package / "inference" / "predict.py"),
            "--package", str(route_d_package),
            "--request", str(request),
            "--out", str(response),
        ])
        prediction = (
            json.loads(response.read_text(encoding="utf-8-sig"))
            if response.exists() else {}
        )
        predicted = prediction.get("outputs", {}).get("y", [[0.0]])[0][0]
        check("route d import + torch inference end to end",
              imported.get("status") == "ok"
              and imported.get("model_type") == "neural_operator"
              and imported.get("load_verified") is True
              and imported.get("parameter_count") == 3
              and (route_d_package / "model" / "checkpoint.pt").is_file()
              and (route_d_package / "inference" / "predict.py").is_file()
              and predict_rc == 0
              and abs(predicted + 2.5) < 1e-5
              and prediction.get("applicability", {}).get("status")
                  == "in_domain",
              json.dumps(prediction)[:300])
        route_d_ood_request = work / "route_d_ood.json"
        route_d_ood_request.write_text(json.dumps({
            "inputs": {"x": [[20.0, 0.0]]}, "ood_policy": "error",
        }), encoding="utf8")
        ood_rc, ood_out = run([
            str(route_d_package / "inference" / "predict.py"),
            "--package", str(route_d_package),
            "--request", str(route_d_ood_request),
            "--out", str(work / "route_d_ood_response.json"),
        ])
        check("route d inference rejects out-of-domain inputs",
              ood_rc != 0 and "outside" in ood_out)
    else:
        check("route d import reports the missing torch runtime",
              imported.get("status") == "error"
              and "torch" in imported.get("missing_libraries", []))
    check("route d keeps torch out of the MCP process",
          ("torch" in sys.modules) == torch_before_route_d)
    try:
        mcp_mod.import_fit_result(
            str(work / "not_a_job"), output=str(work / "unused_package")
        )
        import_error = ""
    except Exception as exc:
        import_error = str(exc)
    check("route d import rejects a missing job",
          "job not found" in import_error and "returncode" not in import_error)
    no_entry_job = work / "route_d_no_entry"
    scaffold_none = mcp_mod.scaffold_training(
        data_dir=str(fx["route_b_lowrank"]), output=str(no_entry_job)
    )
    try:
        mcp_mod.run_training(str(no_entry_job))
        run_error = ""
    except Exception as exc:
        run_error = str(exc)
    check("route d run_training refuses a job without entrypoint",
          scaffold_none.get("executable") is False
          and "no training entrypoint" in run_error)
    try:
        mcp_mod.scaffold_training(
            data_dir=str(fx["route_b_lowrank"]),
            output=str(work / "route_d_bad_entry"),
            training_entrypoint=str(work / "missing_entry.py"),
        )
        entry_error = ""
    except Exception as exc:
        entry_error = str(exc)
    check("route d scaffold rejects a missing entrypoint file",
          "entrypoint not found" in entry_error)
    try:
        mcp_mod.job_status(str(work / "not_a_job"))
        status_error = ""
    except Exception as exc:
        status_error = str(exc)
    check("route d job_status rejects a missing job",
          "job not found" in status_error)
    routes = mcp_mod.route_feasibility()
    check("mcp route install guidance",
          all("install_commands" in route for route in routes.values())
          and all("primary_packages" in route for route in routes.values())
          and "PhysicsNeMo" in routes["D"]["primary_packages"])
    try:
        ephemeral_fail = mcp_mod.fit_surrogate(
            route="C", data_dir=str(fx["dynamic_rom"]),
            params="method=dynamic",
        )
        ephemeral_rom = mcp_mod.fit_surrogate(
            route="A", data_dir=str(fx["route_a_affine"]),
        )
    except Exception as exc:
        ephemeral_fail = {"error": str(exc)}
        ephemeral_rom = {"error": str(exc)}
    check("mcp fit_surrogate ephemeral failure is cleaned by the server",
          ephemeral_fail.get("status") == "error"
          and ephemeral_fail.get("ephemeral") is True
          and ephemeral_fail.get("cleanup") == "server"
          and ephemeral_fail.get("fit_dir") is None
          and "cannot infer Dynamic ROM split" in ephemeral_fail.get("error_tail", ""),
          json.dumps(ephemeral_fail)[:300])
    ephemeral_root = Path(str(ephemeral_rom.get("fit_dir") or "")).parent
    check("mcp fit_surrogate ephemeral export is flagged for caller cleanup",
          ephemeral_rom.get("status") == "ok"
          and ephemeral_rom.get("ephemeral") is True
          and ephemeral_rom.get("cleanup") == "caller"
          and ephemeral_root.name.startswith("cae_fit_")
          and ephemeral_root.is_dir()
          and Path(str(ephemeral_rom.get("package_dir"))).is_dir(),
          json.dumps(ephemeral_rom.get("metrics", {}))[:300])
    if ephemeral_root.name.startswith("cae_fit_"):
        shutil.rmtree(ephemeral_root, ignore_errors=True)
        check("mcp ephemeral cleanup contract lets the caller remove the fit",
              not ephemeral_root.exists())

    try:
        missing_g1 = mcp_mod.g1_linearity(str(work / "missing-g1-config.json"))
        missing_g1_error = str(missing_g1.get("error", ""))
    except Exception as exc:
        missing_g1_error = str(exc)
    check("mcp input validation uses tool error",
          "config not found" in missing_g1_error
          and "returncode" not in missing_g1_error)
    try:
        bad_rom = mcp_mod.fit_surrogate(
            route="C", data_dir=str(fx["dynamic_rom"]),
            params="method=dynamic;degree=0", output=str(work / "bad_rom"),
        )
        bad_rom_error = str(bad_rom.get("error", ""))
    except Exception as exc:
        bad_rom_error = str(exc)
    check(
        "mcp fit_surrogate numeric parameter guard",
        "degree must be between 1 and 8" in bad_rom_error
        and "returncode" not in bad_rom_error,
    )
    mcp_rom = mcp_mod.fit_surrogate(
        route="C", data_dir=str(fx["dynamic_rom"]),
        params=(
            "method=auto;train=scenario1,scenario2;validation=scenario3;"
            "degree=2;memory=1;model_selection=auto;alpha=1e-6"
        ),
        output=str(work / "mcp_rom"),
    )
    check("mcp fit_surrogate auto + portable export",
          mcp_rom.get("status") == "ok"
          and mcp_rom.get("deployable") is True
          and mcp_rom.get("exported") is True
          and mcp_rom.get("package_dir")
          and Path(mcp_rom["package_dir"], "metadata", "manifest.json").is_file()
          and Path(mcp_rom["package_dir"], "model", "selected_model.npz").is_file()
          and mcp_rom.get("metrics", {}).get("official_comparison_status") == "missing",
          json.dumps(mcp_rom.get("metrics", {}))[:300])
    export_package_dir = Path(mcp_rom["package_dir"])
    output_root = (work / "mcp_rom").resolve()
    check("mcp fit_surrogate explicit output keeps artefacts under output root",
          "ephemeral" not in mcp_rom
          and Path(mcp_rom["fit_dir"]).resolve().is_relative_to(output_root)
          and export_package_dir.resolve().is_relative_to(output_root)
          and not (work / "mcp_rom.run.json").exists()
          and not (export_package_dir / "export_result.json").exists()
          and (export_package_dir / "metadata" / "manifest.json").is_file(),
          str(sorted(item.name for item in export_package_dir.iterdir())))
    mcp_export = mcp_mod.export_surrogate(
        result=dynamic_run["result_path"],
        output=str(work / "mcp_export_dynamic"),
        kind="dynamic",
        export_formats="onnx",
    )
    mcp_export_onnx = mcp_export.get("exports", {}).get("onnx", {})
    check("mcp export_surrogate standalone tool",
          mcp_export.get("returncode") == 0
          and mcp_export.get("kind") == "dynamic"
          and onnx_accepted(mcp_export_onnx)
          and (Path(mcp_export["output_dir"]) / "inference" / "predict.py").is_file(),
          json.dumps(mcp_export_onnx.get("validation", mcp_export_onnx))[:400])
    mcp_export_both = mcp_mod.export_surrogate(
        result=dynamic_run["result_path"],
        output=str(work / "mcp_export_both"),
        kind="dynamic",
        export_formats="onnx,torch",
    )
    both_exports = mcp_export_both.get("exports", {})
    check("mcp export_surrogate onnx+torch end to end",
          combine(
              mcp_export_both.get("returncode") == 0
              and onnx_accepted(both_exports.get("onnx", {})),
              torch_accepted(both_exports.get("torch", {})),
          ),
          json.dumps(both_exports)[:400])
    try:
        bad_format = mcp_mod.export_surrogate(
            result=dynamic_run["result_path"],
            output=str(work / "mcp_export_bad"),
            export_formats="stl",
        )
        bad_format_error = str(bad_format.get("error", ""))
    except Exception as exc:
        bad_format_error = str(exc)
    check("mcp export_surrogate format guard",
          "unsupported export format" in bad_format_error
          and "returncode" not in bad_format_error)
    import cae_surrogate_advisor.cae_route_c as route_c_module
    check("route C dispatcher module is named cae_route_c",
          route_c_module.__name__.endswith("cae_route_c")
          and not (REPOSITORY_ROOT / "cae_surrogate_advisor"
                   / "cae_legacy.py").exists())
    if mcp_mod.mcp is None:
        print("SKIP  mcp server registration (mcp SDK not installed)", flush=True)
    else:
        registered = [
            tool.name for tool in asyncio.run(mcp_mod.mcp.list_tools())
        ]
        check("mcp server registers eleven tools",
              registered == [
                  "env_probe", "g0_audit", "g1_linearity",
                  "convert_format", "plan_training", "scaffold_training",
                  "run_training", "job_status", "import_fit_result",
                  "fit_surrogate", "export_surrogate",
              ])

    if not have_scipy:
        print("SKIP  geometry (scipy not installed)", flush=True)
    else:
        rc, out = run([geo, "--config", cfg["geometry"], "--svd-max", "6"])
        check("geometry", rc == 0 and "NOT linear" in out
              and "contaminated by matching error" in out)

        import cae_surrogate_advisor.scripts \
            .geometry_varying_linearity_check as geo_mod
        from scipy.spatial import cKDTree

        build_json = work / "field_build.json"
        build_dir = work / "field_dataset"
        rc, out = run([
            str(SCRIPTS / "build_field_dataset.py"),
            "--config", cfg["geometry"],
            "--output-dir", str(build_dir),
            "--json-out", str(build_json),
        ])
        built = (json.loads(build_json.read_text(encoding="utf-8-sig"))
                 if build_json.exists() else {})
        ports_path = build_dir / "ports.json"
        built_ports = (json.loads(ports_path.read_text(encoding="utf-8-sig"))
                       if ports_path.exists() else {})
        gcfg = json.loads(Path(cfg["geometry"]).read_text(encoding="utf-8-sig"))
        groot = Path(gcfg["data_root"])
        stride = int(gcfg["ref_stride"])
        ref_pts, _, _, _, _ = geo_mod.read_case(gcfg, groot, "train", "g000")
        ref_norm = ref_pts[::stride]
        sids = sorted(path.stem for path in (groot / "train").glob("*.vtp"))
        bit_exact = True
        samples_path = build_dir / "train" / "samples.npz"
        if samples_path.exists():
            with np.load(samples_path, allow_pickle=False) as data:
                built_y = np.asarray(data["y"], dtype=float)
            for index, sid in enumerate(sids):
                pts_n, fields, _, _, _ = geo_mod.read_case(
                    gcfg, groot, "train", sid)
                if index == 0:
                    expected = fields[::stride].reshape(-1)
                else:
                    _, nearest = cKDTree(pts_n).query(ref_norm)
                    expected = fields[nearest].reshape(-1)
                bit_exact = bit_exact and np.array_equal(built_y[index], expected)
        else:
            bit_exact = False
        check("build_field_dataset matches G1 resampling bit for bit",
              rc == 0 and bit_exact
              and built_ports.get("fields") == ["U", "p"]
              and built_ports.get("field_sizes") == [3, 1]
              and built_ports.get("layout") == "snapshot"
              and not (build_dir / "outputs.json").exists()
              and built.get("n_points") == ref_norm.shape[0],
              f"n_points {built.get('n_points')}")

    failed = [n for n, ok, _ in results if ok is False]
    skipped = [n for n, ok, _ in results if ok is None]
    passed = [n for n, ok, _ in results if ok is True]
    print(f"\n{len(passed)}/{len(results)} checks passed"
          + (f", {len(skipped)} skipped" if skipped else ""))
    if args.workdir is None and not args.keep:
        shutil.rmtree(work, ignore_errors=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()



