"""Built-in Route D template and the v0.22 Route D/reporting regressions."""
from __future__ import annotations

import importlib
import importlib.util
import json
import re
import shutil
import sys
import time
import types
from unittest import mock

from linearity_common import baseline_warning
from smoke_lib import cae_runtime, np

from cae_surrogate_advisor import cae_route_d as route_d

HAVE_TORCH = cae_runtime.installed("torch")
HAVE_PHYSICSNEMO = importlib.util.find_spec("physicsnemo") is not None


def _wait_until(predicate, timeout=90.0, interval=0.5):
    deadline = time.time() + timeout
    value = predicate()
    while not value and time.time() < deadline:
        time.sleep(interval)
        value = predicate()
    return value


def _write_crash_npz(path, n_samples=10, n_points=40, n_params=3, n_channels=2):
    """Near-affine field: y = a(p) + b(p) * g(coords), one time step."""
    rng = np.random.default_rng(7)
    coords = rng.normal(size=(n_points, 3))
    mu = rng.uniform(-1.0, 1.0, size=(n_samples, n_params))
    targets = np.zeros((n_samples, n_points, 1, n_channels))
    for index in range(n_samples):
        targets[index, :, 0, 0] = (
            2.0 + 0.5 * mu[index, 0] - 0.3 * coords[:, 1]
        )
        targets[index, :, 0, 1] = -1.0 + 0.8 * mu[index, 1] * np.tanh(coords[:, 0])
    np.savez(
        path, coords=coords, mu=mu, y=targets,
        field_names=np.array(["disp_x", "stress_vm"]),
        input_names=np.array(["thickness", "angle", "force"]),
    )
    return path


def _tiny_params(**overrides):
    params = {
        "epochs": 1, "n_layers": 1, "n_hidden": 32, "n_head": 4,
        "lr": 1e-3, "device": "cpu", "deployable_rel_rmse": 0.05,
        "val_fraction": 0.2,
    }
    params.update(overrides)
    return ";".join(f"{key}={value}" for key, value in params.items())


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

    # 1.5: the built-in template is scaffolded without an entrypoint.
    data_npz = _write_crash_npz(work / "crash_template_data.npz")
    builtin_dir = work / "route_d_geotransolver"
    builtin = route_d.scaffold_training(
        data_dir=str(data_npz), output=str(builtin_dir),
        architecture="geotransolver_crash", params=_tiny_params(),
    )
    requirements = (
        (builtin_dir / "requirements.txt").read_text(encoding="utf8")
        if (builtin_dir / "requirements.txt").is_file() else ""
    )
    config = (
        json.loads((builtin_dir / "config.json").read_text(encoding="utf-8-sig"))
        if (builtin_dir / "config.json").is_file() else {}
    )
    check("route d built-in geotransolver scaffold",
          builtin.get("status") == "scaffolded"
          and builtin.get("executable") is True
          and (builtin_dir / "entry_geotransolver_crash.py").is_file()
          and (builtin_dir / "train.py").is_file()
          and "nvidia-physicsnemo" in requirements
          and "warp-lang<1.13" in requirements
          and re.search(r"(?<![-\w])physicsnemo>=", requirements) is None
          and config.get("architecture") == "geotransolver_crash"
          and config.get("params", {}).get("epochs") == 1
          and isinstance(config.get("params", {}).get("n_hidden"), int),
          json.dumps({key: builtin.get(key) for key in
                      ("status", "executable", "training_entrypoint")}))

    custom_entry = work / "custom_crash_entry.py"
    custom_entry.write_text(
        "def run(config):\n    raise SystemExit('custom entry')\n",
        encoding="utf8",
    )
    custom_dir = work / "route_d_geotransolver_custom"
    custom = route_d.scaffold_training(
        data_dir=str(data_npz), output=str(custom_dir),
        architecture="geotransolver_crash",
        training_entrypoint=str(custom_entry),
    )
    check("route d explicit entrypoint overrides the built-in template",
          custom.get("executable") is True
          and not (custom_dir / "entry_geotransolver_crash.py").exists()
          and str(custom.get("training_entrypoint", "")).endswith(
              "custom_crash_entry.py"),
          str(custom.get("training_entrypoint")))

    # 1.6: libraries the operator imports internally (torch_scatter inside
    # MeshGraphNet) never show up in an import scan of the builder, so the
    # template declares them and the importer merges the declaration into the
    # package requirements.  No torch needed for this part.
    from cae_surrogate_advisor.scripts import (  # noqa: PLC0415
        import_neural_operator as importer,
    )

    declared_geo = importer._template_declared_requirements(
        builtin_dir / "entry_geotransolver_crash.py")
    declared_mgn = importer._template_declared_requirements(
        cae_runtime.scripts_dir() / "route_d_templates" / "mgn.py")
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
    check("route d template declares extra runtime requirements and the importer merges them",
          declared_geo == ["nvidia-physicsnemo", "warp-lang<1.13"]
          and declared_mgn == ["nvidia-physicsnemo", "warp-lang<1.13", "torch-geometric", "torch-scatter"]
          and importer._template_declared_requirements(work / "missing.py") == []
          and str(merged.get("source", "")).endswith("+template_declared")
          and merged_by_name.get("torch-scatter", {}).get("declared") is True
          and merged_by_name.get("warp-lang<1.13", {}).get("declared") is True
          and "warp-lang<1.13" in importer._requirement_specs(merged["packages"])
          and merged_by_name.get("cae-uninstalled-pkg-xyz", {}).get("version_tested") is None
          and "torch" not in merged_by_name and "numpy" not in merged_by_name,
          json.dumps({"geo": declared_geo, "mgn": declared_mgn,
                      "merged": merged})[:400])

    # v0.25.3 P3-B: ``physicsnemo`` is shipped by both nvidia-physicsnemo
    # and its add-on nvidia-physicsnemo.sym, which requires the base package.
    # Registering both let the root pruning drop the base package and leave
    # only the add-on in requirements.txt (the container's 53/54).  A fake
    # metadata mapping resolves the ambiguity to the base package and
    # records it; no physicsnemo install is needed for this part.
    import importlib.metadata as metadata_mod  # noqa: PLC0415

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
            metadata_mod, "requires", side_effect=lambda name: fake_requires.get(name, []),
        ), mock.patch.object(metadata_mod, "version", return_value="2.0.0"):
            ambiguous = importer._runtime_requirements(
                before, static_files=(builtin_dir / "entry_geotransolver_crash.py",))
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

    # 1.5 (real layout): SHIFT-Crash arrays are stamped t0.120, not t12, and
    # time_index="all" must keep [N, T, C] ordered per step, not per field.
    if HAVE_TORCH and importlib.util.find_spec("pyvista") is not None:
        import pyvista as pv  # noqa: PLC0415

        template_spec = importlib.util.spec_from_file_location(
            "route_d_geotransolver_crash",
            cae_runtime.scripts_dir() / "route_d_templates"
            / "geotransolver_crash.py",
        )
        assert template_spec is not None and template_spec.loader is not None
        template = importlib.util.module_from_spec(template_spec)
        template_spec.loader.exec_module(template)
        vtp_root = work / "crash_vtp_samples"
        stamp_values = {("disp", "0.010"): 1.0, ("disp", "0.120"): 2.0,
                        ("stress_vm", "0.010"): 10.0, ("stress_vm", "0.120"): 20.0}
        for index in range(2):
            sample_dir = vtp_root / f"case_{index}"
            sample_dir.mkdir(parents=True)
            mesh = pv.PolyData(
                np.random.default_rng(index).normal(size=(12, 3)).astype(np.float32)
            )
            for (field, stamp), value in stamp_values.items():
                mesh.point_data[f"{field}_t{stamp}"] = np.full(
                    12, value + index, dtype=np.float32
                )
            mesh.point_data["node_id"] = np.arange(12, dtype=np.float32)
            mesh.save(str(sample_dir / "case.vtp"))
            (sample_dir / "params.json").write_text(
                json.dumps({"thickness": 1.0 + index, "angle": 10.0 * index}),
                encoding="utf8",
            )
        last = template._load_vtp_dataset(
            vtp_root, {"params": {"time_index": -1}}
        )
        every = template._load_vtp_dataset(
            vtp_root, {"params": {"time_index": "all"}}
        )
        targets = every["targets"]
        check("route d template reads float time stamps from vtp",
              last["channels"] == ["disp_0", "stress_vm_0"]
              and last["time_values"] == [0.12]
              and last["targets"].shape == (2, 12, 1, 2)
              and last["params_names"] == ["thickness", "angle"]
              and last["targets"][0, 0, 0].tolist() == [2.0, 20.0]
              and every["time_values"] == [0.01, 0.12]
              and targets.shape == (2, 12, 2, 2)
              and targets[0, 0, 0].tolist() == [1.0, 10.0]
              and targets[0, 0, 1].tolist() == [2.0, 20.0]
              and targets[1, 0, 0].tolist() == [2.0, 11.0]
              and template._parse_stamp("7") == 7.0
              and template._parse_stamp("abc") is None,
              json.dumps({"channels": every["channels"],
                          "time_values": every["time_values"],
                          "shape": list(targets.shape),
                          "t0": targets[0, 0, 0].tolist(),
                          "t1": targets[0, 0, 1].tolist()}))

        # v0.23 P1: non-numeric params (material names, notes) are skipped
        # and reported instead of failing the float() conversion.
        text_root = work / "crash_vtp_text_params"
        for index in range(2):
            sample_dir = text_root / f"case_{index}"
            sample_dir.mkdir(parents=True)
            mesh = pv.PolyData(
                np.random.default_rng(index).normal(size=(12, 3)).astype(np.float32)
            )
            for (field, stamp), value in stamp_values.items():
                mesh.point_data[f"{field}_t{stamp}"] = np.full(
                    12, value + index, dtype=np.float32
                )
            mesh.save(str(sample_dir / "case.vtp"))
            (sample_dir / "params.json").write_text(
                json.dumps({
                    "material": "steel" if index == 0 else "aluminium",
                    "thickness": 1.0 + index, "angle": 10.0 * index,
                    "note": f"run {index}",
                }),
                encoding="utf8",
            )
        text_ds = template._load_vtp_dataset(
            text_root, {"params": {"time_index": -1}}
        )
        check("route d template skips non-numeric params and reports them",
              text_ds["params_names"] == ["thickness", "angle"]
              and text_ds["ignored_param_keys"] == ["material", "note"]
              and text_ds["params"].shape == (2, 2)
              and text_ds["params"][:, 0].tolist() == [1.0, 2.0]
              and text_ds["targets"].shape == (2, 12, 1, 2),
              json.dumps({"names": text_ds["params_names"],
                          "ignored": text_ds["ignored_param_keys"],
                          "shape": list(text_ds["params"].shape)}))

        # v0.25 item 4/5: a field exported at fewer steps than the others is
        # invisible to a union-of-stamps check (every sample lists t0.010 and
        # t0.120) but fails in _load_vtp_sample.  Precheck, template and
        # scaffold must agree on the sample and the field.
        from cae_surrogate_advisor.scripts import route_d_precheck

        ragged_root = work / "crash_vtp_ragged"
        for index in range(2):
            sample_dir = ragged_root / f"case_{index}"
            sample_dir.mkdir(parents=True)
            mesh = pv.PolyData(
                np.random.default_rng(index).normal(size=(12, 3)).astype(np.float32)
            )
            for (field, stamp), value in stamp_values.items():
                if index == 1 and (field, stamp) == ("stress_vm", "0.010"):
                    continue
                mesh.point_data[f"{field}_t{stamp}"] = np.full(
                    12, value + index, dtype=np.float32
                )
            mesh.save(str(sample_dir / "case.vtp"))
            (sample_dir / "params.json").write_text(
                json.dumps({"thickness": 1.0 + index}), encoding="utf8"
            )
        ragged_precheck = route_d_precheck.check(ragged_root)
        ragged_error = ""
        try:
            template._load_vtp_dataset(
                ragged_root, {"params": {"time_index": "all"}}
            )
        except ValueError as exc:
            ragged_error = str(exc)
        ragged_scaffold = route_d.scaffold_training(
            data_dir=str(ragged_root), output=str(work / "ragged_job"),
            architecture="geotransolver_crash", params="time_index=all",
        )
        remedy = template._load_vtp_dataset(
            ragged_root, {"params": {"time_index": "all", "fields": "disp"}}
        )
        check("a field with fewer steps is refused by precheck, template and scaffold alike",
              ragged_precheck.get("status") == "inconsistent"
              and ragged_precheck.get("scan", {}).get("method") == "xml_tags"
              and ragged_precheck.get("fields") == ["disp", "stress_vm"]
              and [(row["sample"], row["field"], row["kind"], row["missing"])
                   for row in ragged_precheck.get("field_inconsistent") or []]
                  == [("case_1", "stress_vm", "missing_step", [0.01])]
              and "case_1" in ragged_error
              and "field 'stress_vm' has no step t0.01" in ragged_error
              and "stress_vm=[0.12]" in ragged_error
              and ragged_scaffold.get("status") != "scaffolded"
              and ragged_scaffold.get("precheck", {}).get("status") == "inconsistent"
              and "field 'stress_vm' missing t=0.01" in str(ragged_scaffold.get("error"))
              and "case_1" in str(ragged_scaffold.get("error"))
              and not (work / "ragged_job" / "job.json").exists()
              and remedy["channels"] == ["disp_0"]
              and remedy["targets"].shape == (2, 12, 2, 1),
              json.dumps({"precheck": ragged_precheck, "error": ragged_error,
                          "scaffold": ragged_scaffold})[:600])
    else:
        check("route d template reads float time stamps from vtp", None,
              "torch + pyvista required")
        check("a field with fewer steps is refused by precheck, template and scaffold alike",
              None, "torch + pyvista required")

    # 1.4: progress.json is surfaced with an extrapolated total.
    (builtin_dir / "progress.json").write_text(json.dumps({
        "epoch": 2, "epochs": 5, "epoch_time_s": 12.5,
        "elapsed_s": 27.0, "loss": 0.4, "val_loss": 0.5,
    }), encoding="utf8")
    progress = route_d.job_status(str(builtin_dir)).get("progress") or {}
    check("route d job_status reports epoch time and projected total",
          progress.get("epoch") == 2
          and progress.get("epochs") == 5
          and progress.get("epoch_time_s") == 12.5
          and progress.get("projected_total_s") == 62.5,
          json.dumps(progress))
    (builtin_dir / "progress.json").unlink()

    # 2.3: the -1 dimension is resolved by reshape in both tensor helpers.
    if HAVE_TORCH:
        import torch  # noqa: PLC0415

        from cae_surrogate_advisor.scripts import import_neural_operator as importer
        from cae_surrogate_advisor.scripts.neural_operator_inference import predict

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
        # The float64 extreme itself must stay in domain once cast to float32.
        edge = float(np.float32(0.30000000000000004))
        _, edge_outside = predict._check_domain(
            {"x": torch.tensor([edge], dtype=torch.float32)},
            {"x": [0.0, 0.30000000000000004]}, "error",
        )
        check("route d domain guard rounds bounds into the tensor dtype",
              edge > 0.30000000000000004 and edge_outside == 0,
              f"edge {edge!r}, outside {edge_outside}")

        # v0.25.2: physicsnemo's get_layer_norm_class() picks Transformer
        # Engine whenever CUDA is *visible*, so a CPU model built inside a
        # ``--gpus all`` container crashes in TE's fuser.  The templates set
        # PHYSICSNEMO_FORCE_TE=0 only while the operator is constructed and
        # restore the previous value afterwards.
        import os  # noqa: PLC0415

        env_name = "PHYSICSNEMO_FORCE_TE"
        saved_env = os.environ.get(env_name)
        real_cuda = torch.cuda.is_available
        torch.cuda.is_available = lambda: True
        try:
            for template_name in ("mgn", "geotransolver_crash"):
                template_spec = importlib.util.spec_from_file_location(
                    f"route_d_layernorm_{template_name}",
                    cae_runtime.scripts_dir() / "route_d_templates"
                    / f"{template_name}.py",
                )
                assert template_spec is not None and template_spec.loader is not None
                template = importlib.util.module_from_spec(template_spec)
                template_spec.loader.exec_module(template)
                real_build = template._build_inner
                observed = {}

                def fake_build(kwargs, params_dim, n_time, n_channels, _t=template):
                    observed["env"] = os.environ.get(env_name)
                    observed["use_te"] = kwargs.get("use_te")
                    inner = torch.nn.Identity()
                    if _t.__name__.endswith("geotransolver_crash"):
                        return inner, False, "geotransolver"
                    return inner

                setattr(template, "_build_inner", fake_build)
                try:
                    os.environ.pop(env_name, None)
                    for device, bypass in (
                        ("cpu", True), ("cuda", False), ("auto", False),
                    ):
                        observed.clear()
                        build_kwargs = {"use_te": True} if (
                            template_name == "geotransolver_crash"
                        ) else {}
                        operator = template.build_model(
                            _params_dim=2, _n_time=1, _n_channels=1,
                            device=device, **build_kwargs,
                        )
                        expected_env = "0" if bypass else None
                        expected_use_te = (
                            False if (bypass and build_kwargs)
                            else (True if build_kwargs else None)
                        )
                        check(
                            f"route d {template_name} layernorm bypass device={device}",
                            observed.get("env") == expected_env
                            and os.environ.get(env_name) is None
                            and operator.layer_norm_backend.get("layer_norm_backend")
                            == ("torch" if bypass else "te")
                            and operator.layer_norm_backend.get(
                                "cpu_te_layernorm_bypassed", False) is bypass
                            and observed.get("use_te") == expected_use_te,
                            json.dumps({"observed": observed,
                                        "info": operator.layer_norm_backend}),
                        )
                    # A caller that already forced TE keeps that setting.
                    os.environ[env_name] = "1"
                    operator = template.build_model(
                        _params_dim=2, _n_time=1, _n_channels=1, device="cpu",
                    )
                    check(f"route d {template_name} layernorm bypass restores env",
                          os.environ.get(env_name) == "1"
                          and observed.get("env") == "0"
                          and operator.layer_norm_backend.get(
                              "cpu_te_layernorm_bypassed") is True,
                          json.dumps({"env": os.environ.get(env_name),
                                      "observed": observed}))
                    os.environ.pop(env_name, None)
                finally:
                    setattr(template, "_build_inner", real_build)
        finally:
            torch.cuda.is_available = real_cuda
            if saved_env is None:
                os.environ.pop(env_name, None)
            else:
                os.environ[env_name] = saved_env
    else:
        check("route d tensor helper reshapes the -1 dimension",
              None, "torch not installed")
        check("route d domain guard clamps per coordinate axis",
              None, "torch not installed")
        check("route d domain guard rounds bounds into the tensor dtype",
              None, "torch not installed")

    _run_template_end_to_end(ctx, builtin_dir, data_npz)


def _run_template_end_to_end(ctx, job_dir, data_npz):
    """scaffold -> run -> status -> import -> predict on synthetic data."""
    work = ctx.work
    check = ctx.check
    names = (
        "route d template trains and imports",
        "route d template package declares its runtime requirements",
        "route d template package predicts in domain",
        "route d template package rejects out-of-domain inputs",
        "route d import keeps not_deployable when the builder fails",
    )
    if not (HAVE_TORCH and HAVE_PHYSICSNEMO):
        for name in names:
            check(name, None, "torch + physicsnemo required")
        return

    launched = route_d.run_training(str(job_dir), wait=True, timeout=300)
    state = launched.get("status") == "running" and _wait_until(
        lambda: (lambda s: s if s.get("status") != "running" else None)(
            route_d.job_status(str(job_dir))
        )
    ) or route_d.job_status(str(job_dir))
    metrics = {}
    try:
        metrics = json.loads(
            (job_dir / "metrics.json").read_text(encoding="utf-8-sig")
        )
    except (OSError, ValueError):
        pass
    training = (metrics.get("training") or {}) if isinstance(metrics, dict) else {}
    runtime = (metrics.get("runtime") or {}) if isinstance(metrics, dict) else {}
    check(names[0],
          state.get("status") in ("completed", "not_deployable")
          and isinstance(state.get("progress", {}).get("epoch_time_s"), (int, float))
          and isinstance(
              state.get("progress", {}).get("projected_total_s"), (int, float))
          and training.get("operator")
          and training.get("parameter_count", 0) > 0
          and training.get("validation_samples", 0) >= 1
          # The smoke job pins device=cpu, so TE must be bypassed even when
          # the container exposes CUDA; the launcher merges this into
          # result.json["runtime"] for the docker smoke to read.
          and runtime.get("device") == "cpu"
          and runtime.get("layer_norm_backend") == "torch",
          json.dumps({"status": state.get("status"),
                      "progress": state.get("progress"),
                      "training": training, "runtime": runtime})[:400])

    package = work / "surrogate_package_geotransolver"
    imported = route_d.import_fit_result(str(job_dir), output=str(package))
    forward = imported.get("forward_smoke") or {}
    try:
        packaged_arch = json.loads(
            (package / "model" / "architecture.json").read_text(encoding="utf-8-sig")
        )
    except (OSError, ValueError):
        packaged_arch = {}
    check("route d template import verifies load and forward",
          imported.get("status") in ("ok", "not_deployable")
          and imported.get("model_type") == "neural_operator"
          and imported.get("load_verified") is True
          and forward.get("status") == "ok"
          and isinstance(imported.get("parameter_count"), int)
          and imported.get("parameter_count", 0) > 0
          and (package / "inference" / "predict.py").is_file()
          and (package / "model" / "builder.py").is_file()
          # The training device travels with the package so a CPU rebuild
          # knows to bypass TE on a CUDA inference machine.
          and (packaged_arch.get("builder_kwargs") or {}).get("device") == "cpu",
          json.dumps({"imported": imported,
                      "builder_kwargs": packaged_arch.get("builder_kwargs")})[:400])

    # v0.23.3: the portable package must declare what the builder imports
    # (physicsnemo for this template), not just torch and numpy.
    # v0.23.4: the list comes from a static scan of the shipped runtime
    # files, so extras-only torch dependencies must not leak in, and the
    # dev-machine version is recorded as version_tested, not a floor.
    # v0.25.0: the template's ``warp-lang<1.13`` bound (PhysicsNeMo 2.0 reads
    # ``warp.context`` at import, removed in Warp 1.13) is carried verbatim
    # even though warp is already a nvidia-physicsnemo dependency.
    manifest = json.loads(
        (package / "metadata" / "manifest.json").read_text(encoding="utf-8-sig")
    )
    declared = (
        manifest.get("inference", {}).get("runtime_requirements", {}).get("packages")
        or []
    )
    nemo = [item for item in declared if item.get("module") == "physicsnemo"]
    warp = [
        item for item in declared
        if str(item.get("distribution", "")).startswith("warp-lang")
    ]
    requirements_text = (package / "inference" / "requirements.txt").read_text(
        encoding="utf8"
    )
    requirements_lines = requirements_text.splitlines()
    model_card = (package / "reports" / "model_card.md").read_text(encoding="utf8")
    nemo_spec = str(nemo[0]["distribution"]) if nemo else ""
    warp_spec = str(warp[0]["distribution"]) if warp else ""
    expected_requirements = {"torch>=2.0", "numpy>=1.24"} | {
        str(item["distribution"]) for item in declared
    }
    check(names[1],
          bool(nemo_spec)
          and nemo_spec in requirements_lines
          and nemo_spec in (imported.get("runtime_requirements") or [])
          and "version_tested" in nemo[0]
          and ">=" not in nemo_spec
          and warp_spec == "warp-lang<1.13"
          and warp[0].get("declared") is True
          and warp_spec in requirements_lines
          and warp_spec in (imported.get("runtime_requirements") or [])
          and "torch>=2.0" in requirements_lines
          and "numpy>=1.24" in requirements_lines
          and set(requirements_lines) == expected_requirements
          and requirements_lines.count("torch>=2.0") == 1
          and all(item.get("module") not in ("torch", "numpy") for item in declared)
          and not any(str(item.get("distribution", "")).endswith(".sym") for item in declared)
          and (
              manifest["inference"]["runtime_requirements"].get("source")
              == "static_imports+template_declared"
          )
          and not (manifest["inference"]["runtime_requirements"].get("unresolved_modules") or [])
          and str(nemo[0]["distribution"]) in model_card,
          json.dumps({"nemo": nemo, "requirements": requirements_text,
                      "runtime_requirements": imported.get("runtime_requirements")}))

    with np.load(data_npz, allow_pickle=False) as data:
        coords = data["coords"][:32].tolist()
        params = data["mu"].mean(axis=0).tolist()
        wide = (data["mu"].max(axis=0) + 10.0).tolist()
    request = work / "geotransolver_request.json"
    request.write_text(json.dumps({
        "inputs": {"coords": coords, "params": params}, "ood_policy": "error",
    }), encoding="utf8")
    response = work / "geotransolver_response.json"
    rc, out = ctx.run([
        str(package / "inference" / "predict.py"),
        "--package", str(package),
        "--request", str(request),
        "--out", str(response),
    ])
    prediction = (
        json.loads(response.read_text(encoding="utf-8-sig"))
        if response.is_file() else {}
    )
    outputs = prediction.get("outputs", {}).get("fields")
    check(names[2],
          rc == 0
          and prediction.get("applicability", {}).get("status") == "in_domain"
          and isinstance(outputs, list)
          and len(outputs) == 32
          and len(outputs[0]) == 2
          and np.all(np.isfinite(np.asarray(outputs, dtype=float))),
          (out[-300:] if rc else json.dumps(prediction)[:200]))

    ood_request = work / "geotransolver_ood.json"
    ood_request.write_text(json.dumps({
        "inputs": {"coords": coords, "params": wide}, "ood_policy": "error",
    }), encoding="utf8")
    ood_rc, ood_out = ctx.run([
        str(package / "inference" / "predict.py"),
        "--package", str(package),
        "--request", str(ood_request),
        "--out", str(work / "geotransolver_ood_response.json"),
    ])
    check(names[3],
          ood_rc != 0 and "outside" in ood_out,
          ood_out[-200:])

    # 1.3: a broken builder must not hide the training verdict.
    if state.get("status") == "not_deployable":
        broken = work / "route_d_geotransolver_broken_builder"
        shutil.copytree(job_dir, broken)
        arch_path = broken / "architecture.json"
        arch = json.loads(arch_path.read_text(encoding="utf-8-sig"))
        arch["builder_file"] = "missing_builder.py"
        arch_path.write_text(json.dumps(arch), encoding="utf8")
        broken_import = route_d.import_fit_result(
            str(broken), output=str(work / "surrogate_package_broken_builder")
        )
        check(names[4],
              broken_import.get("status") == "not_deployable"
              and broken_import.get("deployable") is False
              and isinstance(broken_import.get("builder_error"), dict)
              and "builder_file not found" in str(
                  broken_import["builder_error"].get("error", ""))
              and broken_import.get("load_verified") is False,
              json.dumps(broken_import)[:300])
    else:
        check(names[4], None, "job was deployable; no not_deployable verdict")
