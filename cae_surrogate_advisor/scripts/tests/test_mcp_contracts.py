"""MCP registration and tool contract checks."""
from __future__ import annotations

import asyncio
import json
import shutil
from pathlib import Path

from smoke_lib import (
    REPOSITORY_ROOT,
    cae_runtime,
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
    # LPV needs the Twin Builder project file and the schedule dataset; the
    # rejection lists the candidates found next to the data.
    try:
        lpv_hint = mcp_mod.fit_surrogate(
            route="C", data_dir=str(fx["lpv_thermal"]), params="method=lpv",
            output=str(work / "lpv_without_schedule"),
        )
        lpv_hint_text = json.dumps(lpv_hint)
    except Exception as exc:
        lpv_hint_text = str(exc)
    check("fit_surrogate LPV names the missing inputs and the candidates",
          "aedt_file" in lpv_hint_text
          and "schedule_dataset" in lpv_hint_text
          and "aedt_files" in lpv_hint_text
          and "$CH33" in lpv_hint_text,
          lpv_hint_text[:300])
    try:
        route_c_module.route_c_args({"deployable_rel_l2": 0})
        threshold_error = ""
    except ValueError as exc:
        threshold_error = str(exc)
    check("route C rejects a non-positive deployable threshold",
          "deployable_rel_l2" in threshold_error, threshold_error[:200])
    # run_rom_case.py always exits 0; a fitter traceback must still surface.
    sub_fail_dir = work / "route_c_subprocess_failure"
    sub_fail_dir.mkdir(parents=True, exist_ok=True)
    from result_contract import write_result
    write_result(sub_fail_dir / "route_c_result.run.json", {
        "execution": {
            "returncode": 1,
            "report_tail": "Traceback (most recent call last):\n"
                           "ValueError: fitter exploded in the subprocess",
        },
        "export": {},
    })
    from unittest import mock
    with mock.patch.object(cae_runtime, "cae_runtime_run", return_value=(0, "", "")):
        sub_fail = route_c_module.run_route_c(
            Path(str(fx["lti_tdvf"])), "lti", {}, sub_fail_dir,
            sub_fail_dir / "surrogate_package_lti", "onnx", 60,
        )
    check("route C surfaces the fitter subprocess traceback",
          sub_fail.get("status") == "error"
          and sub_fail.get("returncode") == 1
          and "fitter exploded in the subprocess"
          in str(sub_fail.get("report_tail", "")),
          json.dumps({key: sub_fail.get(key)
                      for key in ("status", "returncode")}))
    lti_fit = mcp_mod.fit_surrogate(
        route="C", data_dir=str(fx["lti_tdvf"]), params="method=lti",
        output=str(work / "lti_fit"),
    )
    check("fit_surrogate LTI is deployable and compared with FitErrorInfo",
          lti_fit.get("status") == "ok"
          and lti_fit.get("deployable") is True
          and lti_fit.get("deployable_basis") == "retained_channel_step_fit"
          and (lti_fit.get("metrics") or {}).get("official_comparison_status")
          == "compared",
          json.dumps({key: lti_fit.get(key) for key in
                      ("status", "deployable", "deployable_basis", "metrics")})[:400])
    lti_tight = mcp_mod.fit_surrogate(
        route="C", data_dir=str(fx["lti_tdvf"]),
        params="method=lti;deployable_rel_l2=1e-12",
        output=str(work / "lti_tight_threshold"),
    )
    check("fit_surrogate LTI reports not_deployable under a tight threshold",
          lti_tight.get("status") == "not_deployable"
          and lti_tight.get("deployable") is False
          and bool(lti_tight.get("warning")),
          json.dumps({key: lti_tight.get(key) for key in
                      ("status", "deployable", "warning")})[:300])
    # Without FitErrorInfo.txt there is no vendor baseline to compare with.
    lti_no_err = work / "lti_without_fit_error_info"
    shutil.copytree(fx["lti_tdvf"], lti_no_err)
    (lti_no_err / "FitErrorInfo.txt").unlink()
    lti_missing = mcp_mod.fit_surrogate(
        route="C", data_dir=str(lti_no_err), params="method=lti",
        output=str(work / "lti_fit_without_error_info"),
    )
    check("fit_surrogate LTI reports a missing vendor baseline",
          lti_missing.get("status") == "ok"
          and (lti_missing.get("metrics") or {}).get("official_comparison_status")
          == "missing",
          json.dumps({key: lti_missing.get(key) for key in
                      ("status", "metrics")})[:300])
    # Two same-depth variants: the one Twin Builder fitted wins.
    variants = work / "lti_variants"
    shutil.copytree(fx["lti_tdvf"], variants / "unfitted")
    shutil.copytree(fx["lti_tdvf"], variants / "fitted")
    (variants / "unfitted" / "FitErrorInfo.txt").unlink()
    from run_rom_case import discover_lti
    check("discover_lti prefers the variant that ships FitErrorInfo.txt",
          Path(discover_lti(variants)).resolve()
          == (variants / "fitted").resolve(),
          str(discover_lti(variants)))
    lpv_root = fx["lpv_thermal"]
    lpv_common = (
        f"method=lpv;aedt_file={lpv_root / 'validation.aedt'};"
        "schedule_dataset=$CH33;amplitudes=1.0,1.0"
    )
    lpv_no_ref = mcp_mod.fit_surrogate(
        route="C", data_dir=str(lpv_root), params=lpv_common,
        output=str(work / "lpv_without_reference"),
    )
    check("fit_surrogate LPV without a vendor reference is range-only",
          lpv_no_ref.get("status") == "ok"
          and lpv_no_ref.get("deployable") is True
          and lpv_no_ref.get("deployable_basis") == "training_range_only"
          and "reference_map" in str(lpv_no_ref.get("warning", "")),
          json.dumps({key: lpv_no_ref.get(key) for key in
                      ("status", "deployable", "deployable_basis",
                       "warning")})[:300])
    lpv_with_ref = mcp_mod.fit_surrogate(
        route="C", data_dir=str(lpv_root),
        params=lpv_common + ";reference_map=$CH34:out_temp",
        output=str(work / "lpv_with_reference"),
    )
    check("fit_surrogate LPV with a vendor reference gates on the comparison",
          lpv_with_ref.get("status") == "ok"
          and lpv_with_ref.get("deployable") is True
          and lpv_with_ref.get("deployable_basis")
          == "training_range+reference_comparison",
          json.dumps({key: lpv_with_ref.get(key) for key in
                      ("status", "deployable", "deployable_basis")})[:300])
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
