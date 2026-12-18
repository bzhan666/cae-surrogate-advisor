"""MCP registration and tool contract checks."""
from __future__ import annotations

import asyncio
import json
import shutil
from pathlib import Path

from smoke_lib import (
    REPOSITORY_ROOT,
    mcp_mod,
    onnx_accepted,
    torch_accepted,
)


def run(ctx):
    work = ctx.work
    fx = ctx.fx
    check = ctx.check
    combine = ctx.combine
    dynamic_run = ctx.shared['dynamic_run']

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
        check("mcp server registers twelve tools",
              registered == [
                  "env_probe", "g0_audit", "g1_linearity",
                  "convert_format", "plan_training", "scaffold_training",
                  "run_training", "job_status", "import_fit_result",
                  "cancel_training",
                  "fit_surrogate", "export_surrogate",
              ])
