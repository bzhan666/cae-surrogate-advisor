"""Twin Builder and geometry G1 checks."""
from __future__ import annotations

import json
import re
import shutil

from smoke_lib import (
    mcp_mod,
    np,
)


def run(ctx):
    work = ctx.work
    fx = ctx.fx
    cfg = ctx.cfg
    geo = ctx.geo
    g0_script = ctx.g0_script
    run = ctx.run
    check = ctx.check
    s_lin = ctx.shared['s_lin']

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
          mcp_g0_static.get("kind") == "twin_builder_static_package"
          and mcp_g0_static.get("returncode") == 0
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
    check("mcp g0 separates scalar inputs from outputs",
          series_caps.get("scalar_qoi", {}).get("inputs") == ["AR", "alpha"]
          and sorted(series_caps.get("scalar_qoi", {}).get("outputs", []))
          == ["Cd", "Cl"]
          and series_caps.get("scalar_qoi", {}).get("derived_outputs_required")
          is False,
          json.dumps(series_caps.get("scalar_qoi"))[:200])
    inputs_only = work / "inputs_only_series"
    # --workdir may be reused across runs; copytree refuses an existing target.
    shutil.rmtree(inputs_only, ignore_errors=True)
    shutil.copytree(fx["parametric_series"], inputs_only)
    for qoi in inputs_only.glob("*/forces.json"):
        qoi.unlink()
    io_audit = mcp_mod.g0_audit(str(inputs_only))
    io_caps = io_audit.get("capabilities", {}).get("scalar_qoi", {})
    check("mcp g0 flags input-only params as derived outputs required",
          io_caps.get("inputs") == ["AR", "alpha"]
          and io_caps.get("outputs") == []
          and io_caps.get("derived_outputs_required") is True
          and "task_intent_required" not in io_audit,
          json.dumps(io_caps)[:200])

    # SHIFT-Pump shape: every design parameter is a string, the numeric
    # physics constants never vary, and two keys differ only by case.
    string_series = work / "string_param_series"
    shutil.rmtree(string_series, ignore_errors=True)
    shutil.copytree(fx["parametric_series"], string_series)
    for index, sample in enumerate(sorted(string_series.iterdir())):
        if not sample.is_dir():
            continue
        params_path = sample / "params.json"
        params = json.loads(params_path.read_text(encoding="utf-8-sig"))
        params.update({
            "alpha": str(params["alpha"]),
            "AR": str(params["AR"]),
            "R": "287.05",
            "gamma": "1.4",
            "leShapeVar": "0",
            "leShapevar": f"{0.1 + 0.2 * index}",
        })
        params_path.write_text(json.dumps(params), encoding="utf8")
    string_audit = mcp_mod.g0_audit(str(string_series))
    string_caps = string_audit.get("capabilities", {}).get("scalar_qoi", {})
    string_plan = mcp_mod.plan_training(str(string_series), route="D")
    check("g0 coerces numeric strings, drops constants and flags case duplicates",
          string_caps.get("inputs") == ["AR", "alpha", "leShapevar"]
          and string_caps.get("constant_inputs")
          == ["R", "gamma", "leShapeVar"]
          and string_caps.get("duplicate_keys_ignoring_case")
          == [["leShapeVar", "leShapevar"]]
          and string_plan.get("data", {}).get("n_params") == 3
          and string_plan.get("data", {}).get("samples_per_parameter") == 1.0,
          json.dumps({
              "caps": string_caps,
              "data": string_plan.get("data"),
          })[:500])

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
    ctx.shared['mcp_scalar'] = mcp_scalar
