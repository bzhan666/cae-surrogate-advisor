"""G0 audit, RouteSpec, runtime and scalar-linearity checks."""
from __future__ import annotations

import json
import re
import shutil
import sys

from smoke_lib import (
    cae_runtime,
    mcp_mod,
)


def run(ctx):
    work = ctx.work
    fx = ctx.fx
    cfg = ctx.cfg
    lin = ctx.lin
    scal = ctx.scal
    pred = ctx.pred
    run = ctx.run
    check = ctx.check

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
    # Every declared package must resolve to a LIBRARY_SPECS entry (otherwise
    # route_feasibility raises KeyError), and Route F must describe what
    # actually runs by default: pure scipy, pyMOR only for IRKA.
    package_names_ok = True
    for spec in mcp_mod.ROUTE_SPECS.values():
        declared = (
            spec.min_packages + spec.optimal_packages + spec.primary_packages
            + spec.alternative_packages
        )
        package_names_ok = package_names_ok and all(
            name in cae_runtime.LIBRARY_SPECS for name in declared)
    f_spec = mcp_mod.ROUTE_SPECS["F"]
    route_f_honest = (
        f_spec.primary.startswith("scipy")
        and f_spec.primary_packages == ("scipy",)
        and "pyMOR" in f_spec.optimal_packages
        and "pymor" in f_spec.install
    )
    check("RouteSpec package names resolve", package_names_ok)
    check("Route F primary = scipy, pyMOR optional", route_f_honest)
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
    probe_code = (
        "import json, sys\n"
        "import cae_surrogate_advisor.cae_server as server\n"
        "result = server.env_probe('compact', check_discover=False)\n"
        "print(json.dumps({'torch_imported': 'torch' in sys.modules,\n"
        "                  'gpu': result.get('gpu')}))\n"
    )
    probe_rc, probe_out = ctx.run(["-c", probe_code])
    try:
        probe_payload = json.loads(probe_out.strip().splitlines()[-1])
    except (ValueError, IndexError):
        probe_payload = {}
    check("env_probe keeps torch out of the MCP process",
          probe_rc == 0 and probe_payload.get("torch_imported") is False,
          json.dumps(probe_payload)[:200])

    from unittest import mock

    mcp_mod._GPU_PROBE_CACHE.clear()
    original_gpu_run = mcp_mod.cae_runtime.cae_runtime_run
    gpu_calls = {"n": 0}

    def counting_run(args, timeout=None):
        gpu_calls["n"] += 1
        return original_gpu_run(args, timeout=timeout)

    try:
        with mock.patch.object(
            mcp_mod.cae_runtime, "cae_runtime_run", counting_run
        ):
            mcp_mod.env_probe("compact")
            mcp_mod.env_probe("compact")
        check("env_probe caches the torch subprocess per process",
              gpu_calls["n"] == 1,
              json.dumps(gpu_calls))
    finally:
        mcp_mod._GPU_PROBE_CACHE.clear()

    error_calls = {"n": 0}

    def failing_run(args, timeout=None):
        error_calls["n"] += 1
        return (1, "", "probe boom")

    try:
        with mock.patch.object(
            mcp_mod.cae_runtime, "cae_runtime_run", failing_run
        ):
            first_failed = mcp_mod.env_probe("compact")
            second_failed = mcp_mod.env_probe("compact")
        check("env_probe does not cache a failed GPU probe",
              "error" in (first_failed.get("gpu") or {})
              and "error" in (second_failed.get("gpu") or {})
              and error_calls["n"] == 2
              and "value" not in mcp_mod._GPU_PROBE_CACHE,
              json.dumps({"calls": error_calls,
                          "cache": mcp_mod._GPU_PROBE_CACHE})[:200])
    finally:
        mcp_mod._GPU_PROBE_CACHE.clear()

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
    # Workshop roots (``Module 12 - Static ROM/WS12.1``) place the package
    # one level below the directory the user passes in.
    ws_root = work / "ws_depth1_root"
    shutil.copytree(fx["static_rom"], ws_root / "WS12.1", dirs_exist_ok=True)
    ws_g0 = mcp_mod.g0_audit(str(ws_root), response_format="report")
    check("mcp g0 audits a workshop root above the package",
          ws_g0.get("kind") == "twin_builder_static_package"
          and ws_g0.get("returncode") == 0
          and "Static ROM package" in str(ws_g0.get("report", "")),
          json.dumps({key: ws_g0.get(key) for key in ("kind", "returncode")})
          + str(ws_g0.get("report", ""))[-300:])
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
    ctx.shared['s_lin'] = s_lin
