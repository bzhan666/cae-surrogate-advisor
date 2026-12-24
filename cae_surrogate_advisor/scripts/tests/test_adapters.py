"""Format adapter and package-member export checks."""
from __future__ import annotations

import importlib
import importlib.util
import json
import shutil
from pathlib import Path
from typing import Any

from smoke_lib import (
    SCRIPTS,
    cae_runtime,
    mcp_mod,
)


def run(ctx):
    work = ctx.work
    fx = ctx.fx
    fmt = ctx.fmt
    run = ctx.run
    check = ctx.check
    dynamic_run = ctx.shared['dynamic_run']
    lti_run = ctx.shared['lti_run']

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
        tfrecord = fx["tfrecord"]
        rc, out = run([fmt, "--file", str(fx["tfrecord"] / "train.tfrecord"),
                       "--max-records", "1"])
        check("tfrecord adapter", rc == 0 and "TFRecord:" in out
              and "velocity:" in out and "pressure:" in out)
        # meta.json beside the shards marks a MeshGraphNet dataset (Route D).
        kind, evidence = mcp_mod._detect(tfrecord / "train.tfrecord")
        kind_dir, _ = mcp_mod._detect(tfrecord)
        check("mcp tfrecord dataset dispatch (shard + directory)",
              kind == "tfrecord_mgn_dataset"
              and kind_dir == "tfrecord_mgn_dataset"
              and evidence["n_tfrecords"] >= 1
              and evidence["file"].endswith("train.tfrecord"))
        mcp_tfrecord = mcp_mod.g0_audit(str(tfrecord / "train.tfrecord"))
        check("mcp tfrecord g0 chain",
              mcp_tfrecord.get("kind") == "tfrecord_mgn_dataset"
              and mcp_tfrecord.get("recommended_route") == "D"
              and mcp_tfrecord["returncode"] == 0
              and bool(mcp_tfrecord.get("fields"))
              and "report_head" not in mcp_tfrecord)
        # Without meta.json the shard is only a format conversion.
        bare = work / "bare_tfrecord"
        bare.mkdir()
        shutil.copyfile(tfrecord / "train.tfrecord", bare / "train.tfrecord")
        kind_bare, ev_bare = mcp_mod._detect(bare / "train.tfrecord")
        mcp_bare = mcp_mod.g0_audit(str(bare / "train.tfrecord"))
        # The record decoder needs meta.json (mesh size, field names), so the
        # audit must say so instead of pretending the shard is model-ready.
        check("mcp tfrecord without meta.json stays a format adapter",
              kind_bare == "format_adapter" and ev_bare["format"] == "tfrecord"
              and mcp_bare.get("kind") == "format_adapter"
              and mcp_bare["returncode"] != 0
              and "meta.json" in mcp_bare.get("report_head", "")
              and mcp_bare.get("next_step") == "resolve the format adapter error first")
        converted = work / "mcp_tfrecord.npz"
        mcp_convert = mcp_mod.convert_format(
            str(tfrecord / "train.tfrecord"),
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

    # A script may fail to import only because a registered third-party
    # library is absent (Route D templates import torch, Route F IRKA imports
    # pyMOR, ...).  A bare import of a sibling module is not in this set and
    # still fails the check as the package-member regression it is.
    optional_modules = {
        str(spec["module"]).split(".")[0] for spec in cae_runtime.LIBRARY_SPECS.values()
    }
    script_module_names = sorted(
        ".".join(path.relative_to(SCRIPTS).with_suffix("").parts)
        for path in SCRIPTS.rglob("*.py")
        if path.stem != "__init__"
        and "tests" not in path.parts
        # standalone torch runtime copied into delivered packages
        and "neural_operator_inference" not in path.parts
        # same role: predict.py requires torch by design and exits at import
        and (
            path.name != "torch_model.py"
            or importlib.util.find_spec("torch") is not None
        )
    )
    script_modules = []
    missing_optional: dict[str, str] = {}
    for name in script_module_names:
        try:
            script_modules.append(
                importlib.import_module(f"cae_surrogate_advisor.scripts.{name}"))
        except ModuleNotFoundError as exc:
            missing = (exc.name or "").split(".")[0]
            if missing not in optional_modules:
                raise
            missing_optional[name] = missing
    check(
        "scripts import as package members",
        len(script_modules) >= 18
        and all(
            (module.__package__ or "").startswith("cae_surrogate_advisor.scripts")
            for module in script_modules
        ),
        f"imported={len(script_modules)} skipped_missing_library={missing_optional}",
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
