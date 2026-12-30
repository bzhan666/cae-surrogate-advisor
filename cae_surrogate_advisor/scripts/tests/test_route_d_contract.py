"""Route D contract checks (no built-in trainer; the entrypoint owns the model)."""
from __future__ import annotations

import importlib.metadata as metadata_mod
import json
import sys
import types
from unittest import mock

from linearity_common import baseline_warning
from smoke_lib import cae_runtime, np

from cae_surrogate_advisor import cae_route_d as route_d


def run(ctx):
    work = ctx.work
    check = ctx.check

    # 2.2: a fit that fails only on the worst output is a coverage gap, not
    # "explains nothing"; both criteria must fail for the strong warning.
    strong = baseline_warning(0.95, 0.93, 1.0, 1.0)
    note = baseline_warning(0.95, 0.60, 1.0, 1.0)
    check("g1 baseline warning needs mean and max",
          strong is not None and strong[0] == "WARNING"
          and note is not None and note[0] == "NOTE"
          and "coverage" in note[1]
          and baseline_warning(0.5, 0.5, 1.0, 1.0) is None,
          json.dumps({"strong": strong, "note": note}))

    # Route D ships no built-in trainer: architecture is a confirmed model
    # family label and the entrypoint is mandatory.
    entry = work / "contract_entry.py"
    entry.write_text("def run(config):\n    pass\n", encoding="utf8")
    job_dir = work / "route_d_contract_job"
    scaffold = route_d.scaffold_training(
        data_dir=str(ctx.fx["route_b_lowrank"]), output=str(job_dir),
        architecture="domino", training_entrypoint=str(entry),
    )
    config = (
        json.loads((job_dir / "config.json").read_text(encoding="utf-8-sig"))
        if (job_dir / "config.json").is_file() else {}
    )
    check("route d scaffold records a model label without copying a template",
          scaffold.get("status") == "scaffolded"
          and scaffold.get("architecture") == "domino"
          and config.get("architecture") == "domino"
          and scaffold.get("executable") is True
          and "adapt" in str(scaffold.get("architecture_guidance", "")).lower()
          and not (job_dir / "entry_domino.py").exists()
          and str(scaffold.get("training_entrypoint", "")).endswith(
              "contract_entry.py"),
          json.dumps(scaffold)[:400])

    # Future PhysicsNeMo families are accepted as labels; guidance stays generic.
    novel_dir = work / "route_d_novel_family"
    novel = route_d.scaffold_training(
        data_dir=str(ctx.fx["route_b_lowrank"]), output=str(novel_dir),
        architecture="physicsnemo_future_family",
        training_entrypoint=str(entry),
    )
    check("route d scaffold accepts a discovery-confirmed family label",
          novel.get("status") == "scaffolded"
          and novel.get("architecture") == "physicsnemo_future_family"
          and "physicsnemo-discover" in str(
              novel.get("architecture_guidance", "")),
          json.dumps(novel)[:300])

    # 1.4: progress.json is surfaced with an extrapolated total.
    (job_dir / "progress.json").write_text(json.dumps({
        "epoch": 2, "epochs": 5, "epoch_time_s": 12.5,
        "elapsed_s": 27.0, "loss": 0.4, "val_loss": 0.5,
    }), encoding="utf8")
    progress = route_d.job_status(str(job_dir)).get("progress") or {}
    check("route d job_status reports epoch time and projected total",
          progress.get("epoch") == 2
          and progress.get("epochs") == 5
          and progress.get("epoch_time_s") == 12.5
          and progress.get("projected_total_s") == 62.5,
          json.dumps(progress))
    (job_dir / "progress.json").unlink()

    # Libraries imported inside PhysicsNeMo (torch_scatter) never show up in
    # an import scan of the entrypoint; the entrypoint declares them through
    # extra_runtime_requirements and the importer merges the declaration.
    from cae_surrogate_advisor.scripts import (  # noqa: PLC0415
        import_neural_operator as importer,
    )

    builder = work / "contract_builder.py"
    builder.write_text(
        "extra_runtime_requirements = [\n"
        "    'nvidia-physicsnemo', 'warp-lang<1.13',\n"
        "    'torch-geometric', 'torch-scatter',\n"
        "]\n"
        "import physicsnemo\n"
        "import torch\n"
        "import numpy\n\n"
        "def build_model():\n"
        "    import torch.nn as nn\n"
        "    return nn.Linear(2, 1)\n",
        encoding="utf8",
    )
    declared = importer._template_declared_requirements(builder)
    merged = importer._runtime_requirements(
        set(sys.modules),
        declared=(
            "torch-scatter", "cae-uninstalled-pkg-xyz", "torch", "numpy",
            # A bound declared for a distribution the scan also sees must
            # survive both the merge and dependency pruning.
            "nvidia-physicsnemo", "warp-lang<1.13",
        ),
    )
    merged_by_name = {
        str(item.get("distribution")): item for item in merged.get("packages") or []
    }
    check("route d entrypoint declares extra runtime requirements and the importer merges them",
          declared == [
              "nvidia-physicsnemo", "warp-lang<1.13",
              "torch-geometric", "torch-scatter",
          ]
          and importer._template_declared_requirements(work / "missing.py") == []
          and str(merged.get("source", "")).endswith("+template_declared")
          and merged_by_name.get("torch-scatter", {}).get("declared") is True
          and merged_by_name.get("warp-lang<1.13", {}).get("declared") is True
          and "warp-lang<1.13" in importer._requirement_specs(merged["packages"])
          and merged_by_name.get("cae-uninstalled-pkg-xyz", {}).get(
              "version_tested") is None
          and "torch" not in merged_by_name and "numpy" not in merged_by_name,
          json.dumps({"declared": declared, "merged": merged})[:400])

    # v0.25.3 P3-B: ``physicsnemo`` is shipped by both nvidia-physicsnemo
    # and its add-on nvidia-physicsnemo.sym, which requires the base package.
    # Registering both let the root pruning drop the base package and leave
    # only the add-on in requirements.txt.  A fake metadata mapping resolves
    # the ambiguity to the base package and records it.
    fake_requires = {
        "nvidia-physicsnemo.sym": ["nvidia-physicsnemo>=2.0", "torch"],
        "nvidia-physicsnemo": [],
        "torch": [],
    }
    sys.modules["physicsnemo"] = types.ModuleType("physicsnemo")
    try:
        before = set(sys.modules) - {"physicsnemo"}
        with mock.patch.object(
            metadata_mod, "packages_distributions",
            return_value={"physicsnemo": ["nvidia-physicsnemo.sym", "nvidia-physicsnemo"]},
        ), mock.patch.object(
            metadata_mod, "requires",
            side_effect=lambda name: fake_requires.get(name, []),
        ), mock.patch.object(metadata_mod, "version", return_value="2.0.0"):
            ambiguous = importer._runtime_requirements(
                before, static_files=(builder,))
    finally:
        del sys.modules["physicsnemo"]
    ambiguous_records = ambiguous.get("ambiguous_distributions") or [{}]
    check("route d resolves an import name shipped by several distributions to the base package",
          [item.get("distribution") for item in ambiguous.get("packages") or []]
          == ["nvidia-physicsnemo"]
          and str(ambiguous.get("source")) == "static_imports"
          and ambiguous_records[0].get("module") == "physicsnemo"
          and ambiguous_records[0].get("chosen") == ["nvidia-physicsnemo"]
          and ambiguous_records[0].get("dropped") == ["nvidia-physicsnemo.sym"]
          and ambiguous_records[0].get("candidates")
          == ["nvidia-physicsnemo", "nvidia-physicsnemo.sym"],
          json.dumps(ambiguous)[:400])

    # 2.3: the -1 dimension is resolved by reshape in both tensor helpers.
    if cae_runtime.installed("torch"):
        import torch  # noqa: PLC0415

        from cae_surrogate_advisor.scripts.neural_operator_inference import (  # noqa: PLC0415
            predict,
        )

        spec = {"shape": [-1, 3], "dtype": "float32"}
        flat = torch.arange(18, dtype=torch.float32)
        importer_tensor = importer._tensor(torch, "coords", spec, flat)
        predict_tensor = predict._tensor("coords", spec, flat)
        check("route d tensor helper reshapes the -1 dimension",
              tuple(importer_tensor.shape) == (6, 3)
              and tuple(predict_tensor.shape) == (6, 3)
              and bool(torch.equal(importer_tensor, predict_tensor)),
              f"{tuple(importer_tensor.shape)} / {tuple(predict_tensor.shape)}")
        clamped, outside = predict._check_domain(
            {"coords": torch.tensor([[0.5, 0.5, 0.5], [5.0, -5.0, 0.5]])},
            {"coords": [[-1.0, 1.0], [-1.0, 1.0], [-1.0, 1.0]]},
            "clamp",
        )
        check("route d domain guard clamps per coordinate axis",
              outside == 2
              and clamped["coords"][1].tolist() == [1.0, -1.0, 0.5],
              f"outside {outside}, {clamped['coords'][1].tolist()}")
        edge = float(np.float32(0.30000000000000004))
        _, edge_outside = predict._check_domain(
            {"x": torch.tensor([edge], dtype=torch.float32)},
            {"x": [0.0, 0.30000000000000004]}, "error",
        )
        check("route d domain guard rounds bounds into the tensor dtype",
              edge > 0.30000000000000004 and edge_outside == 0,
              f"edge {edge!r}, outside {edge_outside}")
    else:
        check("route d tensor helper reshapes the -1 dimension",
              None, "torch not installed")
        check("route d domain guard clamps per coordinate axis",
              None, "torch not installed")
        check("route d domain guard rounds bounds into the tensor dtype",
              None, "torch not installed")
