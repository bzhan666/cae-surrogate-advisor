"""End-to-end smoke tests for the G1 scripts and MCP companion (v0.7).

    python scripts/tests/run_smoke_tests.py [--workdir DIR] [--keep]

Builds synthetic datasets with make_fixtures.py, runs the shipped scripts as
subprocesses and checks every verdict branch:

  audit       --audit prints the G0 report and does not fit
  linear      EXACT affine/linear map (max per-field relL2 < 1e-3)
  derived     von Mises reported but excluded from the verdict
  nonlinear   route selection + "not better than the train-mean baseline"
  constant    VERDICT: N/A (no varying input)
  underdet    VERDICT: N/A (n_train <= n_coefficients)
  predict     linear_predict.py roundtrip relL2 < 1e-6, signed inputs
  scalar      scalar_linearity_check.py: EXACT / NOT linear / N/A + predictor
  ARX         route_c_arx.py: deterministic multi-input sequential simulation
  ansys       ansys_g0_audit.py: Static ROM + Dynamic ROM layouts
  adapters    format_adapters.py: TFRecord and MultiBlock leaf export
  geometry    NOT linear + match-distance gate (SKIPPED without scipy)
  mcp         direct tool calls: G0/G1 parsing, format dispatch, planning

Exits 0 when every check passes, 1 otherwise. Needs numpy + pyvista; scipy
only for the geometry case.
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
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(SCRIPTS))
import make_fixtures  # noqa: E402

results = []


def run(args):
    proc = subprocess.run([sys.executable, *args], capture_output=True, text=True)
    return proc.returncode, proc.stdout + proc.stderr


def check(name, ok, detail=""):
    results.append((name, bool(ok), detail))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""),
          flush=True)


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
    ansys = str(SCRIPTS / "ansys_g0_audit.py")
    ansys_g1 = str(SCRIPTS / "ansys_g1.py")
    fmt = str(SCRIPTS / "format_adapters.py")
    arx = str(SCRIPTS / "route_c_arx.py")
    pred = str(SCRIPTS / "linear_predict.py")
    mcp_path = SCRIPTS.parent / "mcp" / "cae_advisor_mcp.py"
    mcp_spec = importlib.util.spec_from_file_location("cae_advisor_mcp", mcp_path)
    mcp_mod = importlib.util.module_from_spec(mcp_spec)
    mcp_spec.loader.exec_module(mcp_mod)
    cfg = {k: str(v / "config.json") for k, v in fx.items() if v is not None}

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
    mu = json.loads((case / "loads.json").read_text(encoding="utf8"))["q4_N"]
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
    rc, out = run([scal, "--config", str(fx["scalar_nonlinear"] / "config.json")])
    check("scalar nonlinear", rc == 0 and "NOT linear" in out)
    rc, out = run([scal, "--config", str(fx["scalar_constant"] / "config.json")])
    check("scalar constant -> N/A", rc == 0 and "VERDICT: N/A" in out)

    import numpy as np
    rows = [l.split() for l in
            (fx["scalar_linear"] / "scalar_V.data").read_text(encoding="utf8").splitlines()
            if l.strip() and not l.strip().startswith("#")]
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
    arx_result = json.loads(arx_json.read_text(encoding="utf8")) if arx_json.exists() else {}
    check("route C ARX multi-input",
          rc == 0
          and arx_result.get("test_relL2_mean", 1.0) < 1e-9
          and np.asarray(arx_result.get("b_input_gain", [])).shape == (1, 2),
          f"mean {arx_result.get('test_relL2_mean')}")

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
          and mcp_geometry["contaminated_by_matching_error"])

    mcp_ansys = mcp_mod.g0_audit(str(fx["static_rom"]))
    check("mcp g0 ansys subprocess",
          mcp_ansys.get("returncode") == 0
          and "Static ROM package" in mcp_ansys.get("report_head", ""))
    mcp_dynamic = mcp_mod.g0_audit(str(fx["dynamic_rom"]))
    check("mcp g0 ansys dynamic scenarios",
          mcp_dynamic.get("kind") == "ansys_twin_builder"
          and mcp_dynamic.get("returncode") == 0
          and "Dynamic ROM package" in mcp_dynamic.get("report_head", ""))

    rc, out = run([ansys, "--dir", str(fx["static_rom"])])
    m = re.search(r"affine LOO relL2: max ([0-9.eE+-]+)", out)
    check("ansys static rom", rc == 0 and "Static ROM package" in out
          and "rom header (myROM.rom)" in out
          and m is not None and float(m.group(1)) < 1e-6,
          f"LOO max {m.group(1)}" if m else "no LOO parsed")
    rc, out = run([ansys, "--dir", str(fx["dynamic_rom"])])
    check("ansys dynamic rom", rc == 0 and "Dynamic ROM package" in out
          and "input reduction" in out)
    rc, out = run([ansys, "--dir", str(fx["response_surface"])])
    m_deg1 = re.search(r"degree-1 \(3 terms\) per-output LOO relL2: max ([0-9.eE+-]+)", out)
    m_deg3 = re.search(r"degree-3 \(10 terms\) per-output LOO relL2: max ([0-9.eE+-]+)", out)
    check("ansys response surface per-output + full cubic",
          rc == 0
          and m_deg1 is not None and float(m_deg1.group(1)) > 0.1
          and m_deg3 is not None and float(m_deg3.group(1)) < 1e-9,
          f"deg1={m_deg1.group(1) if m_deg1 else '?'} deg3={m_deg3.group(1) if m_deg3 else '?'}")

    run_rom = str(SCRIPTS / "run_rom_case.py")
    exporter = str(SCRIPTS / "export_rom_model.py")
    rc, out = run([
        run_rom, "--root", str(fx["dynamic_rom"]), "--package-type", "auto",
        "--train", "scenario1,scenario2", "--validation", "scenario3",
        "--degree", "2", "--memory", "1", "--model-selection", "auto",
        "--alpha", "1e-6",
        "--export-dir", str(work / "export_dynamic"),
        "--out", str(work / "dynamic_run_result.json"),
    ])
    dynamic_run = json.loads((work / "dynamic_run_result.run.json").read_text(encoding="utf8"))
    dynamic_result = json.loads(Path(dynamic_run["result_path"]).read_text(encoding="utf8"))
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

    rc, out = run([
        run_rom, "--root", str(fx["lti_tdvf"]), "--package-type", "auto",
        "--zero-tolerance", "0.002",
        "--export-dir", str(work / "export_lti"),
        "--out", str(work / "lti_run_result.json"),
    ])
    lti_run = json.loads((work / "lti_run_result.run.json").read_text(encoding="utf8"))
    lti_result = json.loads(Path(lti_run["result_path"]).read_text(encoding="utf8"))
    check("unified LTI/TDVF + portable Modelica export",
          rc == 0
          and lti_result["retained_channels"] == 4
          and lti_result["retained_relL2_max"] < 1e-6
          and (work / "export_lti/model/LTI_ROM.mo").is_file()
          and (work / "export_lti/model/selected_model.npz").is_file()
          and (work / "export_lti/inference/predict.py").is_file(),
          f"max {lti_result['retained_relL2_max']:.3e} export={lti_run.get('export')}")

    rc, out = run([
        run_rom, "--root", str(fx["lpv_thermal"]), "--package-type", "auto",
        "--aedt-file", str(fx["lpv_thermal"] / "validation.aedt"),
        "--schedule-dataset", "$CH33", "--amplitudes", "1.0,1.0",
        "--lpv-method", "both", "--reference-map", "$CH34:out_temp",
        "--export-dir", str(work / "export_lpv"),
        "--out", str(work / "lpv_run_result.json"),
    ])
    lpv_run = json.loads((work / "lpv_run_result.run.json").read_text(encoding="utf8"))
    from ansys_aedt_datasets import read_datasets as read_aedt
    aedt = read_aedt(fx["lpv_thermal"] / "validation.aedt")
    truth = np.asarray(aedt["$CH34"]["value"])
    lpv_result = json.loads(Path(lpv_run["result_path"]).read_text(encoding="utf8"))
    state_prediction = np.asarray(lpv_result["state_space_lpv"]["prediction_absolute"])[:, 0]
    causal_prediction = np.asarray(lpv_result["causal_lpv"]["prediction"])[:, 0] + truth[0]
    lpv_guard = lpv_result["state_space_lpv"]["schedule_guard"]
    lpv_uncertainty = lpv_result["state_space_lpv"]["uncertainty"]
    from ansys_lpv_rom import schedule_context as lpv_schedule_context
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
          and state_max < 0.5 and causal_max < 0.3
          and state_abs_rel < 0.002 and causal_abs_rel < 0.002
          and lpv_run.get("export", {}).get("returncode") == 0,
          f"rc={rc} state max/absrel={state_max:.6f}/{state_abs_rel:.6f} causal max/absrel={causal_max:.6f}/{causal_abs_rel:.6f}")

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

    rc, out = run([ansys_g1, "--config", str(fx["static_rom"] / "config.json")])
    check("ansys_g1 static rom (.rom split)",
          rc == 0
          and "from myROM.rom svdLearnSnapshots" in out
          and "EXACT affine/linear map" in out)
    rc, out = run([ansys_g1, "--config", str(fx["response_surface"] / "config.json")])
    check("ansys_g1 response surface (per-output LOO)",
          rc == 0
          and "zero-output validation rows: 1" in out
          and "degree-3 (10 terms)" in out
          and "NOT linear" in out)

    mcp_srom_g1 = mcp_mod.g1_linearity(
        str(fx["static_rom"] / "config.json"),
        timeout=120,
        output=str(work / "mcp_static_rom_basis.npz"),
    )
    check("mcp g1 ansys_static_rom (.rom split)",
          mcp_srom_g1.get("kind") == "ansys_static_rom"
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
    check("mcp g1 ansys_static_rom (LOO)",
          mcp_srom_loo.get("kind") == "ansys_static_rom"
          and mcp_srom_loo.get("evaluation") == "loo"
          and mcp_srom_loo.get("verdict") == "EXACT"
          and mcp_srom_loo.get("n_train") is None
          and mcp_srom_loo.get("n_test") is None)
    mcp_rs_g1 = mcp_mod.g1_linearity(
        str(fx["response_surface"] / "config.json"),
        timeout=120,
        output=str(work / "mcp_rs_basis.npz"),
    )
    check("mcp g1 ansys_response_surface (per-output LOO)",
          mcp_rs_g1.get("kind") == "ansys_response_surface"
          and mcp_rs_g1.get("evaluation") == "loo"
          and mcp_rs_g1.get("verdict") == "NOT_LINEAR"
          and mcp_rs_g1.get("n_train") is None
          and (mcp_rs_g1.get("max_test_relL2") or 0.0) > 0.1,
          f"max {mcp_rs_g1.get('max_test_relL2')}")

    import pyvista as pv
    fa_path = SCRIPTS / "format_adapters.py"
    fa_spec = importlib.util.spec_from_file_location("format_adapters_smoke", fa_path)
    fa_mod = importlib.util.module_from_spec(fa_spec)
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
              and "velocity:" in mcp_tfrecord.get("report_head", ""))
        converted = work / "mcp_tfrecord.npz"
        mcp_convert = mcp_mod.convert_format(
            str(fx["tfrecord"] / "train.tfrecord"),
            output=str(converted),
        )
        check("mcp format conversion",
              mcp_convert["returncode"] == 0 and converted.exists())

    fake_d3plot = work / "d3plot"
    fake_d3plot.write_bytes(b"")
    kind, evidence = mcp_mod._detect(fake_d3plot)
    check("mcp d3plot dispatch",
          kind == "format_adapter" and evidence["format"] == "d3plot")
    mcp_d3plot = mcp_mod.g0_audit(str(fake_d3plot))
    if not mcp_mod._installed("lasso-python"):
        check("mcp d3plot dependency message",
              mcp_d3plot["returncode"] != 0
              and "lasso-python" in mcp_d3plot.get("report_head", ""))
    else:
        check("mcp d3plot structured read failure",
              mcp_d3plot["returncode"] != 0
              and bool(mcp_d3plot.get("report_head", "")))

    plan = mcp_mod.plan_training(cfg["linear"], route="D")
    check("mcp training plan counts",
          plan["data"]["n_train"] == 12
          and plan["data"]["n_test"] == 5
          and plan["data"]["n_params"] == 3
          and plan["data"]["samples_per_parameter"] == 4.0
          and plan["commands"] == {}
          and plan["primary_library"]
          and plan["normalization"]
          and plan["gaps"])
    entrypoint = work / "train.py"
    entrypoint.write_text("# test-only training entrypoint\n", encoding="utf8")
    plan_with_entry = mcp_mod.plan_training(
        cfg["linear"], route="D", training_entrypoint=str(entrypoint),
    )
    check("mcp training command guard",
          {"docker_argv", "native_argv"} <= set(plan_with_entry["commands"]))
    routes = mcp_mod.route_feasibility()
    check("mcp route install guidance",
          all("install_commands" in route for route in routes.values())
          and all("primary_packages" in route for route in routes.values())
          and "PhysicsNeMo" in routes["D"]["primary_packages"])
    mcp_rom = mcp_mod.compute_ansys_rom(
        path=str(fx["dynamic_rom"]), package_type="auto",
        train="scenario1,scenario2", validation="scenario3",
        degree=2, memory=1, model_selection="auto", alpha=1e-6,
        export=True, output=str(work / "mcp_rom_result.json"),
    )
    check("mcp compute_ansys_rom auto + portable export",
          mcp_rom.get("returncode") == 0
          and mcp_rom.get("compact", {}).get("compact", {}).get("selected_deployable") is True
          and mcp_rom.get("portable_model")
          and Path(mcp_rom["portable_model"]).is_file(),
          json.dumps(mcp_rom.get("compact", {})))
    if mcp_mod.mcp is None:
        print("SKIP  mcp server registration (mcp SDK not installed)", flush=True)
    else:
        registered = [
            tool.name for tool in asyncio.run(mcp_mod.mcp.list_tools())
        ]
        check("mcp server registers six tools",
              registered == [
                  "env_probe", "g0_audit", "g1_linearity",
                  "convert_format", "plan_training", "compute_ansys_rom",
              ])

    try:
        import scipy  # noqa: F401
        have_scipy = True
    except ImportError:
        have_scipy = False
    if not have_scipy:
        print("SKIP  geometry (scipy not installed)", flush=True)
    else:
        rc, out = run([geo, "--config", cfg["geometry"], "--svd-max", "6"])
        check("geometry", rc == 0 and "NOT linear" in out
              and "contaminated by matching error" in out)

    failed = [n for n, ok, _ in results if not ok]
    print(f"\n{len(results) - len(failed)}/{len(results)} checks passed")
    if args.workdir is None and not args.keep:
        shutil.rmtree(work, ignore_errors=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()



