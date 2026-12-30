"""Training plan and command guard checks."""
from __future__ import annotations

import json

from smoke_lib import (
    mcp_mod,
)


def run(ctx):
    work = ctx.work
    fx = ctx.fx
    cfg = ctx.cfg
    check = ctx.check

    plan = mcp_mod.plan_training(cfg["linear"], route="D")
    d_recommendation = plan.get("model_recommendation") or {}
    check("mcp training plan counts",
          plan["data"]["n_train"] == 12
          and plan["data"]["n_test"] == 5
          and plan["data"]["n_params"] == 3
          and plan["data"]["samples_per_parameter"] == 4.0
          and plan["executable"] is False
          and plan["commands"].get("mcp", {}).get("tool") == "scaffold_training"
          and plan["commands"]["mcp"]["arguments"].get("data_dir")
          and plan["primary_library"]
          and plan["normalization"]
          and d_recommendation.get("requires_discovery_skill") is True
          and d_recommendation.get("builtin_templates") == []
          and d_recommendation.get("candidates")
          and any("physicsnemo-discover" in gap for gap in plan["gaps"])
          and any("no built-in trainer" in gap for gap in plan["gaps"]))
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
    check("mcp plan F is executable through fit_surrogate",
          plan_f.get("executable") is True
          and plan_f["commands"].get("mcp", {}).get("tool") == "fit_surrogate"
          and plan_f["commands"]["mcp"]["arguments"].get("route") == "F"
          and plan_f["commands"]["mcp"]["arguments"].get("data_dir")
          and plan_f.get("reference_tutorials")
          and not any("plan-only" in gap for gap in plan_f.get("gaps", [])))
    series_dir = str(fx["parametric_series"])
    from unittest import mock

    import cae_surrogate_advisor.cae_planning as planning

    # Pin feasibility so the recommendation checks data routing rather
    # than what happens to be installed on this machine.
    all_feasible = planning.route_feasibility()
    with mock.patch.object(planning, "route_feasibility", lambda: all_feasible):
        plan_field = mcp_mod.plan_training(
            series_dir, route="AUTO", task_intent="field",
            response_format="report",
        )
    check("mcp plan field intent routes parametric series to D",
          plan_field.get("route") == "D"
          and plan_field.get("task_intent") == "field"
          and plan_field.get("intent_assumed") is False
          and plan_field.get("intent_routing", {}).get("route_serves_intent") is True
          and "physicsnemo-discover" in plan_field.get("intent_routing", {}).get("gate", "")
          and (plan_field.get("model_recommendation") or {}).get(
              "data_shape", {}).get("geometry") == "varying"
          and (plan_field.get("model_recommendation") or {}).get("candidates")
          and (plan_field.get("model_recommendation") or {})["candidates"][0].get(
              "family") == "DoMINO"
          and all(
              item.get("execution") == "custom_entrypoint"
              and item.get("builtin") is False
              for item in plan_field["model_recommendation"]["candidates"]
          )
          and plan_field["model_recommendation"].get(
              "requires_user_confirmation") is True
          and plan_field.get("auto_route_info", {}).get("feasible")
          == plan_field.get("route_availability", {}).get("feasible"),
          json.dumps(plan_field.get("auto_route_info", {}))[:200])

    # When the first candidate for the intent is not runnable here, AUTO
    # falls back to the next feasible one and says so instead of silently
    # returning a different route.
    d_infeasible = {
        route: {**info, "feasible": route != "D"}
        for route, info in all_feasible.items()
    }
    with mock.patch.object(planning, "route_feasibility", lambda: d_infeasible):
        plan_fallback = mcp_mod.plan_training(
            series_dir, route="AUTO", task_intent="field",
            response_format="report",
        )
    check("mcp plan flags a feasible fallback from an infeasible first candidate",
          plan_fallback.get("route") == "B"
          and plan_fallback.get("auto_route_info", {}).get("fallback_from") == "D"
          and plan_fallback.get("intent_routing", {}).get("fallback_from") == "D"
          and plan_fallback.get("intent_routing", {}).get("route_serves_intent") is True
          and "falling back to B" in plan_fallback.get("auto_route_info", {}).get(
              "reason", "")
          and any("fallback" in gap for gap in plan_fallback.get("gaps", [])),
          json.dumps(plan_fallback.get("auto_route_info", {}))[:200])

    # The recommendation is a property of the data: with every route reported
    # infeasible, AUTO still names Route D and the plan carries the install
    # commands instead of refusing to recommend anything.
    offline = {
        route: {
            **info,
            "feasible": False,
            "install_commands": [f"pip install stub-{route.lower()}"],
        }
        for route, info in planning.route_feasibility().items()
    }
    with mock.patch.object(planning, "route_feasibility", lambda: offline):
        plan_offline = mcp_mod.plan_training(
            series_dir, route="AUTO", task_intent="field",
            response_format="report",
        )
    check("mcp plan keeps the data-driven route when nothing is installed",
          plan_offline.get("route") == "D"
          and plan_offline.get("auto_route_info", {}).get("feasible") is False
          and plan_offline.get("route_availability", {}).get("feasible") is False
          and any("pip install stub-d" in gap
                  for gap in plan_offline.get("gaps", []))
          and "data-driven" in plan_offline.get("auto_route_info", {}).get(
              "reason", ""),
          json.dumps(plan_offline.get("auto_route_info", {}))[:200])
    plan_scalar = mcp_mod.plan_training(
        series_dir, route="AUTO", task_intent="scalar"
    )
    check("mcp plan scalar intent routes parametric series to E",
          plan_scalar.get("route") == "E"
          and plan_scalar.get("intent_routing", {}).get("candidate_routes")
          == ["E", "B"])
    plan_e_table = mcp_mod.plan_training(fx["response_surface"], route="E")
    e_arguments = plan_e_table.get("commands", {}).get("mcp", {}).get("arguments", {})
    table_rows = len(
        (fx["response_surface"] / "inputs.dat")
        .read_text(encoding="utf8").strip().splitlines()
    ) - 1
    check("mcp plan E on a multi-output table pre-selects output_col",
          plan_e_table.get("route") == "E"
          and e_arguments.get("params") == "output_col=mode1"
          and plan_e_table.get("data", {}).get("output_columns")
          == ["mode1", "mode2", "mode3"]
          and plan_e_table.get("data", {}).get("fits_required") == 3
          and plan_e_table.get("data", {}).get("n_train") == table_rows
          and plan_e_table.get("data", {}).get("n_params") == 2
          and plan_e_table.get("data", {}).get("data_sufficient_heuristic") is True
          and "output_col" in plan_e_table["commands"]["mcp"].get("note", "")
          and not any("thin data" in gap or "could not be established" in gap
                      for gap in plan_e_table.get("gaps", [])),
          json.dumps(plan_e_table.get("data", {}))[:200])
    thin = work / "thin_surface"
    thin.mkdir()
    (thin / "inputs.dat").write_text(
        "par1 ; par2\n"
        + "\n".join(f"{i / 10} ; {((i * 3) % 7) / 10}" for i in range(8)) + "\n",
        encoding="utf8")
    (thin / "outputs.dat").write_text(
        "y1 ; y2\n" + "\n".join(f"{i * i / 100} ; {-i / 10}" for i in range(8)) + "\n",
        encoding="utf8")
    (thin / "config.json").write_text(json.dumps({
        "package_type": "response_surface", "data_root": str(thin),
        "evaluation": "loo",
    }), encoding="utf8")
    plan_e_thin = mcp_mod.plan_training(str(thin), route="E")
    check("mcp plan E thin data counts QP terms instead of parameters",
          plan_e_thin.get("data", {}).get("data_sufficient_heuristic") is False
          and plan_e_thin.get("data", {}).get("fits_required") == 2
          and any("6 terms" in gap for gap in plan_e_thin.get("gaps", []))
          and plan_e_thin.get("commands", {}).get("mcp", {}).get(
              "arguments", {}).get("params") == "output_col=y1",
          json.dumps(plan_e_thin.get("gaps", []))[:200])
    plan_assumed = mcp_mod.plan_training(series_dir, route="AUTO")
    plan_e_cols = mcp_mod.plan_training(
        fx["response_surface"], route="E", output_cols="mode2,mode3",
    )
    check("mcp plan E output_cols overrides the table header",
          plan_e_cols.get("data", {}).get("output_columns") == ["mode2", "mode3"]
          and plan_e_cols.get("data", {}).get("fits_required") == 2
          and plan_e_cols.get("data", {}).get("output_columns_source") == "parameter"
          and plan_e_cols.get("commands", {}).get("mcp", {}).get(
              "arguments", {}).get("params") == "output_col=mode2",
          json.dumps(plan_e_cols.get("data", {}))[:200])
    plan_e_bad_cols = mcp_mod.plan_training(
        fx["response_surface"], route="E", output_cols="mode1,nope",
    )
    check("mcp plan E flags output_cols missing from the table",
          plan_e_bad_cols.get("data", {}).get("output_columns") == ["mode1", "nope"]
          and any("not found in the table" in gap and "nope" in gap
                  for gap in plan_e_bad_cols.get("gaps", [])),
          json.dumps(plan_e_bad_cols.get("gaps", []))[:200])
    plan_auto_kind = mcp_mod.plan_training(
        fx["response_surface"], route="AUTO",
        dataset_kind="twin_builder_response_surface",
    )
    check("mcp plan AUTO with dataset_kind records the parameter source",
          plan_auto_kind.get("route") == "E"
          and (plan_auto_kind.get("auto_route_info") or {}).get(
              "detection_source") == "parameter"
          and (plan_auto_kind.get("auto_route_info") or {}).get(
              "kind_agrees_with_heuristic") is True
          and plan_auto_kind.get("data", {}).get(
              "dataset_kind") == "twin_builder_response_surface",
          json.dumps(plan_auto_kind.get("auto_route_info") or {})[:200])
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
          and plan_with_entry.get("executable") is True
          and isinstance(guarded_commands["docker_argv"], list)
          and isinstance(guarded_commands["native_argv"], list)
          # run_training(runner=...) builds the real command; the plan only
          # shows the shape (job_dir placeholder, container paths).
          and guarded_commands["native_argv"][1] == "<job_dir>/train.py"
          and "--gpus" in guarded_commands["docker_argv"]
          and guarded_commands["docker_argv"][-1] == "/work"
          and guarded_commands["docker_argv"][-2] == "--job-dir")
