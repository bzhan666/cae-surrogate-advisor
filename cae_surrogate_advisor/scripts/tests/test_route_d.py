"""Route D job lifecycle checks.

The module-level contract is a plain dict (``{"error": ...}`` on failure);
the MCP wrapper turns that into ``ToolError``.  Both paths are exercised.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import time

from smoke_lib import cae_runtime, mcp_mod

from cae_surrogate_advisor import cae_jobs
from cae_surrogate_advisor import cae_route_d as route_d

ROUTE_D_ENTRY = '''import json
from pathlib import Path


def build_model():
    import torch
    return torch.nn.Linear(2, 1)


def run(config):
    import torch
    job = Path(config["job_dir"])
    model = build_model()
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[1.0, -2.0]]))
        model.bias.copy_(torch.tensor([0.5]))
    torch.save(model.state_dict(), job / "checkpoint.pt")
    architecture = {
        "schema_version": "1.0",
        "architecture": "custom",
        "builder": "train_entry:build_model",
        "builder_file": str(Path(__file__).resolve()),
        "input_schema": {"x": {"shape": [1, 2], "dtype": "float32"}},
        "output_schema": {"y": {"shape": [1, 1], "dtype": "float32"}},
        "input_ranges": {"x": [-10.0, 10.0]},
        "example_input": {"x": [[0.0, 0.0]]},
    }
    (job / "architecture.json").write_text(
        json.dumps(architecture), encoding="utf8"
    )
    (job / "metrics.json").write_text(
        json.dumps({"deployable": True, "max_rel_l2": 0.01}), encoding="utf8"
    )
'''

SLOW_ENTRY = '''import time
from pathlib import Path


def run(config):
    Path(config["job_dir"], "started.txt").write_text("started", encoding="utf8")
    time.sleep(60)
'''

# Without torch the job still has to finish: import_fit_result refuses a job
# whose status is still "running" before it can report the missing runtime.
# The placeholder checkpoint is never loaded because the importer raises
# MissingTorchError before touching it.
NO_TORCH_ENTRY = '''import json
from pathlib import Path


def run(config):
    job = Path(config["job_dir"])
    (job / "checkpoint.pt").write_bytes(b"placeholder: torch unavailable")
    architecture = {
        "schema_version": "1.0",
        "architecture": "custom",
        "builder": "train_entry:build_model",
        "builder_file": str(Path(__file__).resolve()),
        "input_schema": {"x": {"shape": [1, 2], "dtype": "float32"}},
        "output_schema": {"y": {"shape": [1, 1], "dtype": "float32"}},
        "input_ranges": {"x": [-10.0, 10.0]},
        "example_input": {"x": [[0.0, 0.0]]},
    }
    (job / "architecture.json").write_text(
        json.dumps(architecture), encoding="utf8"
    )
    (job / "metrics.json").write_text(
        json.dumps({"deployable": True, "max_rel_l2": 0.01}), encoding="utf8"
    )
'''


def _wait_until(predicate, timeout=30.0, interval=0.2):
    deadline = time.time() + timeout
    value = predicate()
    while not value and time.time() < deadline:
        time.sleep(interval)
        value = predicate()
    return value


def run(ctx):
    work = ctx.work
    fx = ctx.fx
    check = ctx.check

    have_torch = cae_runtime.installed("torch")
    entry_text = ROUTE_D_ENTRY if have_torch else NO_TORCH_ENTRY
    route_d_entry = work / "train_entry.py"
    route_d_entry.write_text(entry_text, encoding="utf8")

    torch_before_route_d = "torch" in sys.modules
    route_d_dir = work / "route_d_job"
    scaffold = route_d.scaffold_training(
        data_dir=str(fx["route_b_lowrank"]), output=str(route_d_dir),
        architecture="custom", training_entrypoint=str(route_d_entry),
    )
    scaffold_job = (
        json.loads((route_d_dir / "job.json").read_text(encoding="utf-8-sig"))
        if (route_d_dir / "job.json").is_file() else {}
    )
    check("route d scaffold writes a runnable job",
          scaffold.get("status") == "scaffolded"
          and scaffold.get("executable") is True
          and scaffold_job.get("status") == "scaffolded"
          and (route_d_dir / "config.json").is_file()
          and (route_d_dir / "train.py").is_file())

    stale_result = route_d_dir / "result.json"
    stale_result.write_text(json.dumps({"status": "stale"}), encoding="utf8")
    launched = route_d.run_training(str(route_d_dir), runner="native")
    launched_job = json.loads(
        (route_d_dir / "job.json").read_text(encoding="utf-8-sig")
    )
    check("route d run_training starts asynchronously",
          launched.get("status") == "running"
          and isinstance(launched.get("pid"), int)
          and launched.get("pid_create_time")
          and ("torch" in sys.modules) == torch_before_route_d
          and not stale_result.exists()
          and launched_job.get("detach", {}).get("mode"))
    state = _wait_until(
        lambda: (lambda s: s if s.get("status") != "running" else None)(
            route_d.job_status(str(route_d_dir))
        )
    ) or route_d.job_status(str(route_d_dir))
    check("route d job completes and reports a result",
          state.get("status") in ("completed", "not_deployable")
          # An async job's exit code is not observed by this process.
          and state.get("returncode") is None
          and state.get("result", {}).get("deployable") is True,
          json.dumps(state.get("result", {}))[:200])
    # Everything below copies this job or reads its result.json.  A failed
    # first run must show train.log and stop this module, not crash the
    # whole suite on a missing file.
    if state.get("status") not in ("completed", "not_deployable") \
            or not (route_d_dir / "result.json").is_file():
        log_path = route_d_dir / "train.log"
        log_tail = (
            log_path.read_text(errors="replace")[-1500:]
            if log_path.is_file() else "<no train.log>"
        )
        check("route d first job writes result.json (later checks need it)",
              False, json.dumps(state)[:600] + " | " + log_tail)
        return
    rerun = route_d.run_training(str(route_d_dir), runner="native")
    check("route d run_training explains how to rerun a finished job",
          rerun.get("status") in ("completed", "not_deployable")
          and "copy the job directory" in str(rerun.get("note"))
          and "result.json" in str(rerun.get("note")),
          json.dumps(rerun)[:300])

    route_d_package = work / "surrogate_package_route_d"
    imported = route_d.import_fit_result(
        str(route_d_dir), output=str(route_d_package)
    )
    manifest = json.loads(
        (route_d_package / "metadata" / "manifest.json").read_text(
            encoding="utf-8-sig"
        )
    ) if (route_d_package / "metadata" / "manifest.json").is_file() else {}
    checkpoint = route_d_package / "model" / "checkpoint.pt"
    checkpoint_sha = (
        hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        if checkpoint.is_file() else ""
    )
    pt_export = manifest.get("exports", {}).get("pt", {})
    manifest_ok = (
        pt_export.get("status") == "source"
        and pt_export.get("path") == "model/checkpoint.pt"
        and bool(pt_export.get("sha256"))
        and pt_export.get("sha256") == checkpoint_sha
        and bool(pt_export.get("dtype"))
        and pt_export.get("runtime") == "torch"
        and pt_export.get("validation", {}).get("status") == "reported"
        and pt_export.get("validation", {}).get("max_rel_l2") == 0.01
    ) if have_torch else None
    check("route d manifest exports.pt carries provenance",
          manifest_ok,
          json.dumps(pt_export)[:300] if have_torch else "torch not installed")

    if have_torch:
        request = work / "route_d_request.json"
        response = work / "route_d_response.json"
        request.write_text(json.dumps({
            "inputs": {"x": [[1.0, 2.0]]}, "ood_policy": "error",
        }), encoding="utf8")
        predict_rc, predict_out = ctx.run([
            str(route_d_package / "inference" / "predict.py"),
            "--package", str(route_d_package),
            "--request", str(request),
            "--out", str(response),
        ])
        prediction = (
            json.loads(response.read_text(encoding="utf-8-sig"))
            if response.exists() else {}
        )
        predicted = prediction.get("outputs", {}).get("y", [[0.0]])[0][0]
        check("route d import + torch inference end to end",
              imported.get("status") == "ok"
              and imported.get("model_type") == "neural_operator"
              and imported.get("load_verified") is True
              and imported.get("parameter_count") == 3
              and checkpoint.is_file()
              and (route_d_package / "inference" / "predict.py").is_file()
              and predict_rc == 0
              and abs(predicted + 2.5) < 1e-5
              and prediction.get("applicability", {}).get("status")
                  == "in_domain",
              json.dumps(prediction)[:300])
        route_d_ood_request = work / "route_d_ood.json"
        route_d_ood_request.write_text(json.dumps({
            "inputs": {"x": [[20.0, 0.0]]}, "ood_policy": "error",
        }), encoding="utf8")
        ood_rc, ood_out = ctx.run([
            str(route_d_package / "inference" / "predict.py"),
            "--package", str(route_d_package),
            "--request", str(route_d_ood_request),
            "--out", str(work / "route_d_ood_response.json"),
        ])
        check("route d inference rejects out-of-domain inputs",
              ood_rc != 0 and "outside" in ood_out)
    else:
        check("route d import reports the missing torch runtime",
              imported.get("status") == "error"
              and "torch" in imported.get("missing_libraries", []))
    check("route d keeps torch out of the MCP process",
          ("torch" in sys.modules) == torch_before_route_d)

    missing_job = route_d.import_fit_result(
        str(work / "not_a_job"), output=str(work / "unused_package")
    )
    check("route d import rejects a missing job",
          "job not found" in str(missing_job.get("error", ""))
          and "returncode" not in missing_job)

    no_entry_job = work / "route_d_no_entry"
    scaffold_none = route_d.scaffold_training(
        data_dir=str(fx["route_b_lowrank"]), output=str(no_entry_job)
    )
    check("route d scaffold requires training_entrypoint (no built-in trainer)",
          "training_entrypoint is required" in str(scaffold_none.get("error", ""))
          and "no built-in trainer" in str(scaffold_none.get("error", ""))
          and not no_entry_job.exists())
    auto_arch = route_d.scaffold_training(
        data_dir=str(fx["route_b_lowrank"]),
        output=str(work / "route_d_auto_arch"),
        architecture="auto", training_entrypoint=str(route_d_entry),
    )
    check("route d scaffold rejects architecture='auto'",
          "auto" in str(auto_arch.get("error", ""))
          and "model family" in str(auto_arch.get("error", "")))
    entry_error = route_d.scaffold_training(
        data_dir=str(fx["route_b_lowrank"]),
        output=str(work / "route_d_bad_entry"),
        training_entrypoint=str(work / "missing_entry.py"),
    )
    check("route d scaffold rejects a missing entrypoint file",
          "entrypoint not found" in str(entry_error.get("error", "")))
    status_error = route_d.job_status(str(work / "not_a_job"))
    check("route d job_status rejects a missing job",
          "job not found" in str(status_error.get("error", "")))

    if mcp_mod.mcp is not None:
        tool_error = ""
        try:
            mcp_mod.scaffold_training(
                data_dir=str(fx["route_b_lowrank"]),
                output=str(work / "route_d_tool_error"),
                training_entrypoint=str(work / "missing_entry.py"),
            )
        except Exception as exc:
            tool_error = str(exc)
        check("route d MCP wrapper turns contract errors into ToolError",
              "entrypoint not found" in tool_error)

    reused = work / "route_d_pid_reuse"
    shutil.copytree(route_d_dir, reused)
    (reused / "result.json").unlink(missing_ok=True)
    job_path = reused / "job.json"
    job = json.loads(job_path.read_text(encoding="utf-8-sig"))
    job.update({
        "status": "running",
        "pid": os.getpid(),
        "pid_create_time": 12345,
        "returncode": 0,
        "finished_at": None,
    })
    job_path.write_text(json.dumps(job), encoding="utf8")
    reused_state = route_d.job_status(str(reused))
    check("route d job_status rejects a reused pid",
          reused_state.get("status") == "failed"
          and reused_state.get("alive") is False
          and reused_state.get("returncode") is None
          and (reused_state.get("result") or {}).get("error")
          == "training process is gone without writing result.json",
          json.dumps(reused_state)[:200])

    # A stale running job is finalized and restarted in one call, so the
    # caller does not have to invoke run_training twice.
    stale_dir = work / "route_d_stale_restart"
    shutil.copytree(route_d_dir, stale_dir)
    stale_job_path = stale_dir / "job.json"
    stale_job = json.loads(stale_job_path.read_text(encoding="utf-8-sig"))
    stale_job.update({
        "status": "running",
        "pid": os.getpid(),
        "pid_create_time": 12345,
        "returncode": 0,
        "finished_at": None,
    })
    stale_job_path.write_text(json.dumps(stale_job), encoding="utf8")
    restarted = route_d.run_training(str(stale_dir), runner="native")
    check("route d run_training restarts a stale running job",
          restarted.get("status") == "running"
          and restarted.get("pid") not in (None, 0, os.getpid())
          and "restarted" in restarted.get("note", ""),
          json.dumps(restarted)[:200])
    _wait_until(
        lambda: route_d.job_status(str(stale_dir)).get("status") != "running"
    )

    # A copied job keeps its own identity: config.json still names the
    # original directory, but the run must write into the copy, say so, and
    # bring an outdated runner along instead of silently updating the source
    # job and reporting the copy as failed without a reason.
    copied = work / "route_d_copied_job"
    shutil.copytree(route_d_dir, copied)
    (copied / "result.json").unlink(missing_ok=True)
    (copied / "train.py").write_text("# old runner\n", encoding="utf8")
    copied_job_path = copied / "job.json"
    copied_job = json.loads(copied_job_path.read_text(encoding="utf-8-sig"))
    copied_job.update({
        "status": "running",
        "pid": os.getpid(),
        "pid_create_time": 12345,
        "returncode": 0,
        "finished_at": None,
    })
    copied_job_path.write_text(json.dumps(copied_job), encoding="utf8")
    original_result = route_d_dir / "result.json"
    original_mtime = original_result.stat().st_mtime_ns
    copied_run = route_d.run_training(
        str(copied), wait=True, timeout=120, runner="native")
    try:
        copied_result = json.loads((copied / "result.json").read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        copied_result = {}
    check("route d run_training keeps a copied job in its own directory",
          copied_run.get("status") == "completed"
          and "pointed at" in copied_run.get("note", "")
          and "regenerated" in copied_run.get("note", "")
          and copied_result.get("job_dir") == str(copied.resolve())
          and original_result.stat().st_mtime_ns == original_mtime
          and (copied / "train.py").read_text(encoding="utf-8-sig") == route_d.TRAIN_RUNNER,
          json.dumps({"status": copied_run.get("status"),
                      "note": copied_run.get("note"),
                      "job_dir": copied_result.get("job_dir")})[:300])

    # The POSIX probe only runs in Linux training containers, so drive it
    # directly: an exited direct child is a zombie until reaped and must not
    # count as alive, or job_status would poll "running" forever.
    from unittest import mock

    def posix_probe(waitpid):
        def kill_ok(pid, sig):
            return None

        with (
            mock.patch.object(cae_jobs.os, "kill", kill_ok),
            mock.patch.object(cae_jobs.os, "waitpid", waitpid),
        ):
            return cae_jobs._posix_pid_exists(4242)

    def not_a_child(pid, flags):
        raise ChildProcessError

    zombie = posix_probe(lambda pid, flags: (pid, 0))
    running = posix_probe(lambda pid, flags: (0, 0))
    foreign = posix_probe(not_a_child)
    check("route d posix liveness reaps an exited child",
          zombie is False and running is True and foreign is True,
          json.dumps({"zombie": zombie, "running": running,
                      "foreign": foreign}))

    # POSIX terminate must fall back from killpg to kill; on Windows the
    # POSIX branch is unreachable and SIGKILL does not exist.
    if sys.platform != "win32":
        kill_calls: list = []

        def killpg_esrch(pid, sig):
            raise OSError("ESRCH")

        def kill_ok(pid, sig):
            kill_calls.append((pid, sig))

        with (
            mock.patch.object(cae_jobs.os, "killpg", killpg_esrch),
            mock.patch.object(cae_jobs.os, "kill", kill_ok),
            mock.patch.object(cae_jobs, "_pid_exists", return_value=False),
        ):
            cae_jobs._terminate_process(4242, 1)
        check("route d posix terminate falls back to os.kill",
              kill_calls and kill_calls[0][0] == 4242,
              json.dumps(kill_calls)[:200])
    else:
        check("route d posix terminate falls back to os.kill",
              None, "posix only")

    slow_entry = work / "train_entry_slow.py"
    slow_entry.write_text(SLOW_ENTRY, encoding="utf8")
    cancel_dir = work / "route_d_cancel"
    route_d.scaffold_training(
        data_dir=str(fx["route_b_lowrank"]), output=str(cancel_dir),
        architecture="custom", training_entrypoint=str(slow_entry),
    )
    (cancel_dir / "result.json").write_text(
        json.dumps({"status": "stale"}), encoding="utf8"
    )
    route_d.run_training(str(cancel_dir), runner="native")
    started = _wait_until(
        lambda: (cancel_dir / "started.txt").is_file()
        and route_d.job_status(str(cancel_dir)).get("alive") is True
    )
    cancelled = route_d.cancel_training(str(cancel_dir), timeout=15)
    check("route d cancel_training stops a running job",
          bool(started)
          and cancelled.get("status") == "cancelled"
          and cancelled.get("alive") is False,
          json.dumps(cancelled)[:200])

    # Without a process-creation stamp a recycled pid cannot be told apart
    # from the job, so cancel refuses unless the caller accepts the risk.
    force_dir = work / "route_d_cancel_force"
    route_d.scaffold_training(
        data_dir=str(fx["route_b_lowrank"]), output=str(force_dir),
        architecture="custom", training_entrypoint=str(slow_entry),
    )
    route_d.run_training(str(force_dir), runner="native")
    force_started = _wait_until(
        lambda: (force_dir / "started.txt").is_file()
        and route_d.job_status(str(force_dir)).get("alive") is True
    )
    force_job_path = force_dir / "job.json"
    force_job = json.loads(force_job_path.read_text(encoding="utf-8-sig"))
    force_pid = int(force_job.get("pid") or 0)
    force_job["pid_create_time"] = None
    force_job_path.write_text(json.dumps(force_job), encoding="utf8")
    refused = route_d.cancel_training(str(force_dir), timeout=2)
    still_alive = route_d.job_status(str(force_dir)).get("alive")
    forced = route_d.cancel_training(str(force_dir), timeout=15, force=True)
    check("route d cancel refuses an unknown identity unless forced",
          bool(force_started)
          and bool(refused.get("error"))
          and "force=True" in refused.get("error", "")
          and still_alive is True
          and forced.get("status") == "cancelled"
          and forced.get("alive") is False,
          json.dumps({"refused": refused, "forced": forced})[:240])
    if route_d.job_status(str(force_dir)).get("alive") is True:
        cae_jobs._terminate_process(force_pid, 5)

    # Windows: skip the wait on a nonzero rc, then force.  Each taskkill
    # gets its own budget, so a console process (graceful rc=255 after
    # ~2 s) still reaches the forced kill.  The old 2 x timeout behaviour
    # took 7 s for timeout=3 and never forced anything for timeout=2.
    if sys.platform == "win32":
        import subprocess

        victim = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(60)"]
        )
        try:
            started_at = time.time()
            cae_jobs._terminate_process(victim.pid, 2)
            elapsed = time.time() - started_at
            alive = cae_jobs._pid_exists(victim.pid)
        finally:
            if victim.poll() is None:
                victim.kill()
            victim.wait(timeout=10)
        check("route d windows terminate is bounded",
              elapsed < 8.0 and alive is False,
              f"elapsed {elapsed:.1f}s, alive {alive}")
    else:
        check("route d windows terminate is bounded", None, "windows only")

    if have_torch:
        not_deployable = work / "route_d_not_deployable"
        shutil.copytree(route_d_dir, not_deployable)
        nd_metrics = json.loads(
            (not_deployable / "metrics.json").read_text(encoding="utf-8-sig")
        )
        nd_metrics["deployable"] = False
        (not_deployable / "metrics.json").write_text(
            json.dumps(nd_metrics), encoding="utf8"
        )
        nd_result = json.loads(
            (not_deployable / "result.json").read_text(encoding="utf-8-sig")
        )
        nd_result.setdefault("metrics", {})["deployable"] = False
        (not_deployable / "result.json").write_text(
            json.dumps(nd_result), encoding="utf8"
        )
        nd_job_path = not_deployable / "job.json"
        nd_job = json.loads(nd_job_path.read_text(encoding="utf-8-sig"))
        nd_job.setdefault("result", {})["deployable"] = False
        nd_job_path.write_text(json.dumps(nd_job), encoding="utf8")
        nd_imported = route_d.import_fit_result(
            str(not_deployable), output=str(work / "surrogate_package_nd")
        )
        check("route d import preserves not_deployable",
              nd_imported.get("status") == "not_deployable"
              and nd_imported.get("deployable") is False,
              json.dumps({
                  "status": nd_imported.get("status"),
                  "deployable": nd_imported.get("deployable"),
              }))
    else:
        check("route d import preserves not_deployable",
              None, "torch not installed")

    routes = mcp_mod.route_feasibility()
    check("mcp route install guidance",
          all("install_commands" in route for route in routes.values())
          and all("primary_packages" in route for route in routes.values())
          and "PhysicsNeMo" in routes["D"]["primary_packages"])
    ctx.shared["routes"] = routes
