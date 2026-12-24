"""Recommendation benchmark: data layout + G1 verdict -> route.

Every row is a decision the advisor is expected to make for a known layout.
The Twin Builder rows mirror the official Ansys workflows this project uses
as reference cases (WS12.x Static ROM / Response Surface, WS13.x Dynamic
ROM, WS11.x linear transient / LPV): the recommendation must land on the
same model family the official workbook builds.  The remaining rows follow
the engineering selection table of the project knowledge map (section 12).
The table itself is references/RECOMMENDATION_BENCHMARK.md.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal
from unittest import mock

from smoke_lib import mcp_mod


def run(ctx):
    check = ctx.check
    fx = ctx.fx
    cfg = ctx.cfg
    work = ctx.work

    import cae_surrogate_advisor.cae_planning as planning
    from cae_surrogate_advisor.cae_detection import detect

    # Pin every route as runnable: these checks are about which model the
    # data calls for, not about what happens to be installed on this machine.
    base = planning.route_feasibility()
    pinned = {route: {**info, "feasible": True} for route, info in base.items()}

    def plan(
        path: Path | str,
        intent: Literal["", "scalar", "field"] = "",
        verdict: Literal["", "EXACT", "NOT_LINEAR"] = "",
        route: str = "AUTO",
    ) -> dict[str, Any]:
        return mcp_mod.plan_training(
            str(path), route=route, task_intent=intent, g1_verdict=verdict,
            response_format="report",
        )

    def row(
        label: str,
        result: dict[str, Any],
        route: str | None,
        kind: str | None = None,
        candidates: list[str] | None = None,
        source: str | None = None,
        eligible: bool | None = None,
        gap_has: tuple[str, ...] = (),
        gap_has_not: tuple[str, ...] = (),
    ) -> dict[str, Any]:
        auto = result.get("auto_route_info") or {}
        routing = result.get("intent_routing") or {}
        gaps = " | ".join(result.get("gaps") or [])
        ok = (
            result.get("route") == route
            and (kind is None or auto.get("kind") == kind)
            and (candidates is None
                 or routing.get("candidate_routes") == candidates)
            and (source is None or auto.get("detection_source") == source)
            and (eligible is None or routing.get("route_eligible") is eligible)
            and all(text in gaps for text in gap_has)
            and not any(text in gaps for text in gap_has_not)
        )
        check(label, ok, (
            f"route={result.get('route')} kind={auto.get('kind')} "
            f"candidates={routing.get('candidate_routes')} "
            f"eligible={routing.get('route_eligible')} "
            f"source={auto.get('detection_source')} "
            f"g1_verdict={result.get('g1_verdict')} "
            f"error={result.get('error')} gaps=[{gaps[:200]}]"
        ))
        return result

    with mock.patch.object(planning, "route_feasibility", lambda: pinned):
        # --- Official Twin Builder workflows (reference cases) -----------
        # WS12.1 linear static FEM: the official Static ROM is an affine
        # field ROM, so Route A is right once G1 reports EXACT.
        exact = row("WS12.1 Static ROM, EXACT -> A",
                    plan(fx["static_rom"], "field", "EXACT"),
                    "A", "twin_builder_static_package", ["A", "B"], "layout",
                    eligible=True, gap_has_not=("Route A", "route A"))
        check("WS12.1 plan carries the G1 verdict",
              exact.get("g1_verdict") == "EXACT"
              and exact["auto_route_info"].get("g1_verdict") == "EXACT")
        # WS12.2 / WS12.3: the affine fit is NOT_LINEAR and the field is
        # low-rank, which is where the official Static ROM stops; Route B.
        row("WS12.2/12.3 Static ROM, NOT_LINEAR -> B",
            plan(fx["static_rom"], "field", "NOT_LINEAR"),
            "B", "twin_builder_static_package", ["B"], "layout",
            eligible=True,
            gap_has=("excluded by the G1 verdict NOT_LINEAR",),
            gap_has_not=("no g1_verdict was passed",))
        row("WS12.x Static ROM, G1 not run -> B and says why A was skipped",
            plan(fx["static_rom"], "field"),
            "B", "twin_builder_static_package", ["B"], "layout",
            eligible=True,
            gap_has=("was not considered: no g1_verdict was passed",))
        row("WS12.x Static ROM, scalar QOI from the field, NOT_LINEAR -> B",
            plan(fx["static_rom"], "scalar", "NOT_LINEAR"),
            "B", "twin_builder_static_package", ["B"], "layout")
        assumed = plan(fx["static_rom"], verdict="EXACT")
        row("WS12.x Static ROM, no intent + EXACT -> A (scalar assumed)",
            assumed, "A", "twin_builder_static_package", ["A", "B"], "layout")
        check("default intent is flagged as assumed",
              assumed.get("task_intent") == "scalar"
              and assumed.get("intent_assumed") is True)

        # WS12.4 Response Surface: a scalar DOE table -> Route E; there is
        # no field to deliver, and the plan must say so instead of guessing.
        row("WS12.4 Response Surface, scalar -> E",
            plan(fx["response_surface"], "scalar"),
            "E", "twin_builder_response_surface", ["E"], "layout")
        rs_field = plan(fx["response_surface"], "field")
        check("WS12.4 Response Surface cannot deliver a field",
              rs_field.get("route") is None
              and "no route serves task_intent='field'"
              in str(rs_field.get("error"))
              and (rs_field.get("auto_route_info") or {})
              .get("intent_candidate_routes") == [],
              str(rs_field.get("error"))[:200])
        row("WS12.4 Response Surface via config.json -> E",
            plan(cfg["response_surface"]),
            "E", "twin_builder_response_surface", ["E"], "config")

        # WS13.1-13.3 Dynamic ROM: scenario _exc/_out time series -> Route C.
        row("WS13.x Dynamic ROM -> C",
            plan(fx["dynamic_rom"]),
            "C", "twin_builder_package", ["C"], "layout")
        row("WS13.x Dynamic ROM, field intent keeps C ahead of D",
            plan(fx["dynamic_rom"], "field"),
            "C", "twin_builder_package", ["C", "D"], "layout")
        # WS11.1 (TDVF / LTI) and WS11.2 (LPV): the official linear
        # transient ROM is an input-output state model -> Route C.
        row("WS11.1 TDVF LTI package -> C",
            plan(fx["lti_tdvf"]),
            "C", "twin_builder_package", ["C"], "layout")
        row("WS11.2 LPV package -> C",
            plan(fx["lpv_thermal"]),
            "C", "twin_builder_package", ["C"], "layout")

        # --- Knowledge-map section 12 rows ---------------------------------
        row("map: operating point -> drag/lift, series scalar -> E",
            plan(fx["parametric_series"], "scalar"),
            "E", "parametric_mesh_series", ["E", "B"], "layout")
        row("map: geometry-varying field, series field -> D",
            plan(fx["parametric_series"], "field"),
            "D", "parametric_mesh_series", ["D", "B"], "layout")
        row("map: fixed-mesh field, EXACT -> A",
            plan(cfg["linear"], "field", "EXACT"),
            "A", "mesh_files_dir", ["A", "B", "D"], "config",
            gap_has_not=("Route A", "route A"))
        row("map: fixed-mesh field, NOT_LINEAR -> B (D stays a candidate)",
            plan(cfg["linear"], "field", "NOT_LINEAR"),
            "B", "mesh_files_dir", ["B", "D"], "config",
            gap_has=("excluded by the G1 verdict NOT_LINEAR",))
        row("map: fixed-mesh field, G1 not run -> B",
            plan(cfg["linear"], "field"),
            "B", "mesh_files_dir", ["B", "D"], "config",
            gap_has=("no g1_verdict was passed",))
        row("map: nonlinear fixed-mesh config -> B",
            plan(cfg["nonlinear"], "field", "NOT_LINEAR"),
            "B", "mesh_files_dir", ["B", "D"], "config")
        row("map: geometry-varying mesh dataset -> B baseline, D hand-off",
            plan(fx["geometry"], "field", "NOT_LINEAR"),
            "B", "mesh_dataset_split_dirs", ["B", "D"], "layout")
        tfrecord = fx.get("tfrecord")
        if tfrecord is None:
            check("map: unstructured transient (tfrecord) -> D",
                  None, "tensorflow not installed")
        else:
            row("map: unstructured transient (MGN tfrecord dir) -> D",
                plan(tfrecord, "field"),
                "D", "tfrecord_mgn_dataset", ["D"], "layout")
            row("map: unstructured transient (single tfrecord shard) -> D",
                plan(tfrecord / "train.tfrecord", "field"),
                "D", "tfrecord_mgn_dataset", ["D"], "layout")
        row("map: equations/matrices available -> F",
            plan(fx["state_space"]),
            "F", "state_space_lti", ["F"], "layout")
        row("map: scalar table file -> E",
            plan(fx["scalar_csv"] / "scalar.csv"),
            "E", "simcenter_scalar_table", ["E"], "layout")
        openfoam = work / "recommend_openfoam"
        (openfoam / "system").mkdir(parents=True, exist_ok=True)
        (openfoam / "constant").mkdir(parents=True, exist_ok=True)
        (openfoam / "empty.foam").write_text("", encoding="utf8")
        row("map: OpenFOAM transient case -> C",
            plan(openfoam, "field"),
            "C", "openfoam_case", ["C", "D"], "layout")

        # --- Explicit route against the verdict ---------------------------
        row("explicit A without a verdict is not eligible",
            plan(fx["static_rom"], "field", route="A"),
            "A", candidates=["B"], eligible=False,
            gap_has=("requires g1_verdict='EXACT'",))
        row("explicit A against NOT_LINEAR is flagged",
            plan(fx["static_rom"], "field", "NOT_LINEAR", route="A"),
            "A", candidates=["B"], eligible=False,
            gap_has=("contradicts the G1 verdict NOT_LINEAR",))
        row("explicit A with EXACT is eligible",
            plan(fx["static_rom"], "field", "EXACT", route="A"),
            "A", candidates=["A", "B"], eligible=True,
            gap_has_not=("Route A", "route A"))
        bad = mcp_mod.plan_training(
            str(fx["static_rom"]), task_intent="field",
            g1_verdict="MAYBE",  # type: ignore[arg-type]
        )
        check("unknown g1_verdict is rejected",
              bad.get("route") is None
              and "unknown g1_verdict" in str(bad.get("error")),
              str(bad.get("error"))[:120])
        compact = mcp_mod.plan_training(
            str(fx["static_rom"]), route="AUTO", task_intent="field",
            g1_verdict="EXACT",
        )
        check("compact plan carries g1_verdict",
              compact.get("route") == "A"
              and compact.get("g1_verdict") == "EXACT",
              json.dumps({key: compact.get(key)
                          for key in ("route", "g1_verdict", "error")}))

    # --- Layout detection behind the recommendation -----------------------
    def role(path: Path) -> tuple[str, Any]:
        kind, evidence = detect(path)
        return kind, evidence.get("package_role")

    check("Static ROM package -> twin_builder_static_package",
          role(fx["static_rom"])
          == ("twin_builder_static_package", "static"))
    check("Response Surface package -> twin_builder_response_surface",
          role(fx["response_surface"])
          == ("twin_builder_response_surface", "response_surface"))
    check("Dynamic ROM package -> twin_builder_package",
          role(fx["dynamic_rom"]) == ("twin_builder_package", "dynamic"))

    def build_ws12(root: Path) -> None:
        pkg = root / "2_TwinBuilder_files" / "WS12_field"
        pkg.mkdir(parents=True)
        (pkg / "Snapshots").mkdir()
        (pkg / "doe.csv").write_text("x1,x2\n0,0\n", encoding="utf8")

    def build_ws13(root: Path) -> None:
        scenario = root / "Input files" / "scenario_1"
        scenario.mkdir(parents=True)
        (scenario / "scenario_1_exc.csv").write_text("t,u\n0,0\n", encoding="utf8")
        (scenario / "scenario_1_out.csv").write_text("t,y\n0,0\n", encoding="utf8")

    def build_ws11(root: Path) -> None:
        method = root / "LTI_variant" / "TDVF"
        method.mkdir(parents=True)
        (method / "Input_PortNames.txt").write_text("in_1\n", encoding="utf8")

    for name, build, expected in (
        ("ws12", build_ws12, ("twin_builder_static_package", "static")),
        ("ws13", build_ws13, ("twin_builder_package", "dynamic")),
        ("ws11", build_ws11, ("twin_builder_package", "dynamic")),
    ):
        root = work / f"recommend_{name}"
        build(root)
        check(f"WS root layout {name} -> {expected[0]}",
              role(root) == expected)

    # --- Explicit dataset description (a layout the heuristic may not know) --
    bare = work / "bare_kind_dir"
    bare.mkdir()
    with mock.patch.object(planning, "route_feasibility", lambda: pinned):
        explicit = mcp_mod.plan_training(
            str(bare), route="AUTO", task_intent="field", g1_verdict="EXACT",
            dataset_kind="twin_builder_static_package", response_format="report",
        )
        auto = explicit.get("auto_route_info") or {}
        check("explicit dataset_kind routes an unrecognised layout",
              explicit.get("route") == "A"
              and auto.get("kind") == "twin_builder_static_package"
              and auto.get("detection_source") == "parameter"
              and explicit.get("data", {}).get("dataset_kind")
              == "twin_builder_static_package"
              and explicit.get("data", {}).get("detection_source") == "parameter",
              json.dumps({key: explicit.get(key) for key in ("route", "error")})
              + " " + json.dumps(auto)[:200])
        disagree = mcp_mod.plan_training(
            str(fx["response_surface"]), route="AUTO", task_intent="field",
            dataset_kind="twin_builder_static_package", response_format="report",
        )
        auto_disagree = disagree.get("auto_route_info") or {}
        check("explicit dataset_kind flags a disagreeing layout",
              auto_disagree.get("detection_source") == "parameter"
              and auto_disagree.get("layout_detected_kind")
              == "twin_builder_response_surface"
              and auto_disagree.get("kind_agrees_with_heuristic") is False
              and any("detects as" in str(item)
                      for item in auto_disagree.get("warnings") or []),
              json.dumps(auto_disagree)[:200])
    bad_kind = mcp_mod.plan_training(str(bare), route="AUTO", dataset_kind="not_a_kind")
    check("plan_training rejects an unknown dataset_kind",
          "unknown dataset_kind" in str(bad_kind.get("error", ""))
          and "twin_builder_static_package" in str(bad_kind.get("error", "")),
          str(bad_kind.get("error"))[:200])

    # --- G0 hands the same kind and route to the plan ---------------------
    g0_static = mcp_mod.g0_audit(str(fx["static_rom"]))
    check("g0 audits the Static ROM package under its own kind",
          g0_static.get("kind") == "twin_builder_static_package"
          and g0_static.get("returncode") == 0
          and "report_head" not in g0_static)
    g0_rs = mcp_mod.g0_audit(str(fx["response_surface"]))
    check("g0 audits the Response Surface package under its own kind",
          g0_rs.get("kind") == "twin_builder_response_surface"
          and g0_rs.get("returncode") == 0
          and "report_head" not in g0_rs)
    if tfrecord is not None:
        g0_tf = mcp_mod.g0_audit(str(tfrecord))
        check("g0 recommends D for an MGN tfrecord dataset",
              g0_tf.get("kind") == "tfrecord_mgn_dataset"
              and g0_tf.get("recommended_route") == "D"
              and g0_tf.get("returncode") == 0
              and bool(g0_tf.get("fields"))
              and "report_head" not in g0_tf,
              json.dumps({key: g0_tf.get(key) for key in (
                  "kind", "returncode", "error", "fields")})[:200])
