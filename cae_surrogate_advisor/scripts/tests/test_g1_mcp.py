"""MCP g1_linearity default and explicit output checks."""
from __future__ import annotations

from smoke_lib import (
    mcp_mod,
)


def run(ctx):
    work = ctx.work
    fx = ctx.fx
    cfg = ctx.cfg
    g1_script = ctx.g1_script
    run = ctx.run
    check = ctx.check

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
