"""Route F (and A) fit jobs: wait=False start, job_status, cancel, restart.

``fit_surrogate(wait=False)`` records the validated request in job.json and
runs it as a detached process; the process layer is shared with Route D
(``cae_jobs``) and these checks drive it through the public tools.  A
ToolError from the MCP wrapper and a plain ``{"error": ...}`` dict are both
turned into a dict by ``call`` so the assertions do not depend on the SDK.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

from smoke_lib import mcp_mod

import cae_surrogate_advisor.scripts.route_fits.route_f_projection as projection  # noqa: PLC0415
from cae_surrogate_advisor import cae_fit_jobs, cae_fitting, cae_jobs

F_PARAMS = "method=krylov;orders=2,4,8,16"


def call(fn, *args, **kwargs):
    """Call a tool; ToolError (SDK present) and dict errors both become dicts."""
    try:
        return fn(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001
        return {"error": str(exc)}


def wait_until(predicate, timeout=120.0, interval=0.25):
    deadline = time.time() + timeout
    value = predicate()
    while not value and time.time() < deadline:
        time.sleep(interval)
        value = predicate()
    return value


def read_job(job_dir: Path) -> dict:
    return json.loads((job_dir / "job.json").read_text(encoding="utf-8-sig"))


def finished(job_dir: Path):
    return (job_dir / "job.json").is_file() and call(
        mcp_mod.job_status, str(job_dir)
    ).get("status") == "completed"


def run(ctx):
    work: Path = ctx.work
    fx = ctx.fx
    check = ctx.check
    data_dir = fx["state_space"]

    # ---- Contract guards, before any process starts.
    refused = call(mcp_mod.fit_surrogate, route="F", data_dir=str(data_dir),
                   params=F_PARAMS, wait=False)
    check("fit job without output is refused",
          "explicit output directory" in str(refused.get("error")),
          str(refused)[:200])
    refused = call(mcp_mod.fit_surrogate, route="F", data_dir=str(data_dir),
                   params=F_PARAMS, timeout=0)
    check("synchronous fit with timeout=0 is refused",
          "at least 1 second" in str(refused.get("error"))
          and "wait=False" in str(refused.get("error")),
          str(refused)[:200])
    refused = call(mcp_mod.fit_surrogate, route="F", data_dir=str(data_dir),
                   params=F_PARAMS + ";truth_budget_seconds=1800", timeout=1800)
    check("truth budget that leaves no room inside timeout is refused",
          "leaves no room" in str(refused.get("error"))
          and "wait=False" in str(refused.get("error")),
          str(refused)[:200])
    check("truth budget defaults mirror the fitter and job kinds default to D",
          cae_fitting.DEFAULT_TRUTH_BUDGET == projection._DEFAULT_TRUTH_BUDGET
          and cae_jobs.job_kind({}) == "route_d_training"
          and cae_jobs.job_kind({"kind": "mystery"}) == "route_d_training"
          and cae_jobs.job_kind({"kind": cae_jobs.FIT_KIND}) == "route_f_fit"
          and cae_fitting._truth_budget(None, {}, False) == (900.0, "fixed_default")
          and cae_fitting._truth_budget(1200, {}, True) == (600.0, "half_of_timeout")
          and cae_fitting._truth_budget(
              None, {"truth_budget_seconds": 2500}, False,
          ) == (2500.0, "explicit_parameter"),
          "")

    # ---- _finalize maps the fit result's "ok" onto the job vocabulary.
    norm_dir = work / "finalize_norm"
    norm_dir.mkdir(parents=True, exist_ok=True)
    norm_job = {"kind": cae_jobs.FIT_KIND, "status": "running", "attempt": 1}
    result_file = norm_dir / cae_jobs.RESULT_FILE
    result_file.write_text(
        json.dumps({"status": "ok", "package_dir": "pkg"}), encoding="utf8")
    _, norm_done = cae_jobs._finalize(norm_dir, dict(norm_job), 0)
    result_file.write_text(
        json.dumps({"status": "not_deployable"}), encoding="utf8")
    _, norm_nd = cae_jobs._finalize(norm_dir, dict(norm_job), 0)
    result_file.write_text(
        json.dumps({"status": "error", "error": "boom"}), encoding="utf8")
    _, norm_fail = cae_jobs._finalize(norm_dir, dict(norm_job), 1)
    check("_finalize normalizes fit statuses onto the job vocabulary",
          norm_done.get("status") == "completed"
          and norm_done.get("result", {}).get("status") == "ok"
          and norm_nd.get("status") == "not_deployable"
          and norm_fail.get("status") == "failed"
          and norm_fail.get("result", {}).get("error") == "boom",
          json.dumps({
              "ok": norm_done.get("status"),
              "not_deployable": norm_nd.get("status"),
              "error": norm_fail.get("status"),
          })[:200])

    # ---- Real Route F job on the n=40 state-space fixture.
    job_dir = work / "fit_job_f"
    started = call(mcp_mod.fit_surrogate, route="F", data_dir=str(data_dir),
                   params=F_PARAMS, output=str(job_dir), timeout=0, wait=False)
    job = read_job(job_dir) if (job_dir / "job.json").is_file() else {}
    request = job.get("request") or {}
    check("fit_surrogate wait=False starts a route_f_fit job",
          started.get("status") == "running"
          and started.get("kind") == "route_f_fit"
          and isinstance(started.get("pid"), int)
          and started.get("attempt") == 1
          and started.get("returncode") is None
          and isinstance(started.get("detach"), dict)
          and started.get("next") == "job_status"
          and (job_dir / cae_fit_jobs.LAUNCHER_FILE).is_file()
          and job.get("kind") == "route_f_fit"
          and request.get("timeout") == 0
          and request.get("wait") is False
          and request.get("truth_budget_rule") == "fixed_default"
          and request.get("truth_budget_seconds") == 900.0,
          json.dumps({
              "started": {k: started.get(k) for k in (
                  "status", "kind", "pid", "attempt", "returncode", "next",
                  "error")},
              "request": {k: request.get(k) for k in (
                  "timeout", "wait", "truth_budget_seconds",
                  "truth_budget_rule")},
          })[:400])
    running = call(mcp_mod.job_status, str(job_dir))
    check("job_status reports a fit job with its kind, fit summary and log",
          running.get("kind") == "route_f_fit"
          and running.get("status") in ("running", "completed")
          and isinstance(running.get("fit"), dict)
          and running["fit"].get("status") in ("running", "ok")
          and isinstance(running.get("log_tail"), str),
          json.dumps({k: running.get(k) for k in ("status", "kind", "fit")})[:300])
    done_ok = wait_until(lambda: finished(job_dir))
    done = call(mcp_mod.job_status, str(job_dir))
    fit = done.get("fit") or {}
    package_dir = Path(str(fit.get("package_dir") or ""))
    check("fit job completes with an exported package and no import step",
          bool(done_ok)
          and done.get("status") == "completed"
          and done.get("returncode") is None
          and done.get("alive") is False
          and "next" not in done
          and fit.get("status") == "ok"
          and fit.get("truth_budget_rule") == "fixed_default"
          and fit.get("truth_budget_seconds") == 900.0
          and done.get("package_dir") == fit.get("package_dir")
          and (package_dir / "metadata" / "manifest.json").is_file(),
          json.dumps({k: done.get(k) for k in (
              "status", "returncode", "next", "package_dir", "error")})[:300]
          + " fit=" + json.dumps({k: fit.get(k) for k in (
              "status", "truth_budget_rule", "package_dir", "error")})[:300])
    refused = call(mcp_mod.import_fit_result, str(job_dir), str(work / "nope"))
    check("import_fit_result refuses a fit job",
          "Route F" in str(refused.get("error")), str(refused)[:200])
    refused = call(mcp_mod.run_training, str(job_dir))
    check("run_training refuses a fit job",
          "Route F" in str(refused.get("error")), str(refused)[:200])
    refused = call(mcp_mod.fit_surrogate, route="F", data_dir=str(data_dir),
                   params=F_PARAMS, output=str(job_dir), timeout=0, wait=False)
    check("a finished fit directory is not restarted silently",
          "finished fit" in str(refused.get("error")), str(refused)[:200])
    report = call(mcp_mod.job_status, str(job_dir), response_format="report")
    check("job_status report carries the job file and result summary",
          isinstance(report.get("job"), dict)
          and (report.get("result") or {}).get("status") == "ok"
          and isinstance(report.get("fit"), dict),
          json.dumps({k: report.get(k) for k in ("status", "result")})[:200])

    # ---- A stale running job (pid now belonging to something else) is
    # closed and restarted on the next start instead of being polled forever.
    stale = read_job(job_dir)
    stale.update({"status": "running", "pid": os.getpid(), "pid_create_time": 12345})
    (job_dir / "job.json").write_text(json.dumps(stale), encoding="utf8")
    restarted = call(mcp_mod.fit_surrogate, route="F", data_dir=str(data_dir),
                     params=F_PARAMS, output=str(job_dir), timeout=0, wait=False)
    check("a stale running fit is finalized and restarted",
          restarted.get("status") == "running"
          and restarted.get("attempt") == 2
          and "restarted" in str(restarted.get("note")),
          json.dumps({k: restarted.get(k) for k in (
              "status", "attempt", "note", "error")})[:300])
    done_ok = wait_until(lambda: finished(job_dir))
    check("restarted fit completes as attempt 2",
          bool(done_ok)
          and read_job(job_dir).get("attempt") == 2
          and (read_job(job_dir).get("result") or {}).get("status") == "ok",
          json.dumps(read_job(job_dir).get("result"))[:200])

    # ---- cancel_training on a fit job: a sleeper stands in for the fitter
    # so the check does not depend on how long a real fit takes.
    cancel_dir = work / "fit_job_cancel"
    cancel_dir.mkdir(parents=True, exist_ok=True)
    request = cae_fitting._fit_request(
        "F", str(data_dir), F_PARAMS, str(cancel_dir), "onnx", "compact", 0, False,
    )
    proc, detach, detach_error = cae_jobs._spawn_detached(
        cancel_dir, [sys.executable, "-c", "import time; time.sleep(120)"],
        cancel_dir / cae_fit_jobs.LOG_FILE,
    )
    if proc is None:
        check("cancel_training stops a running fit job", None,
              f"could not spawn sleeper: {detach_error}")
        return
    create_time = cae_jobs._process_create_time(proc.pid)
    cae_jobs._write_job(cancel_dir / cae_jobs.JOB_FILE, {
        "schema_version": cae_jobs.SCHEMA_VERSION,
        "kind": cae_jobs.FIT_KIND,
        "status": "running",
        "job_dir": str(cancel_dir),
        "request": request,
        "pid": proc.pid,
        "pid_create_time": create_time,
        "attempt": 1,
        "started_at": cae_jobs._now(),
        "returncode": None,
        "log": cae_fit_jobs.LOG_FILE,
        "runner": {"mode": "native"},
        "detach": detach,
    })
    alive = cae_jobs._pid_alive(proc.pid, create_time)
    cancelled = call(mcp_mod.cancel_training, str(cancel_dir), timeout=15)
    cancelled_result = read_job(cancel_dir).get("result") or {}
    check("cancel_training stops a running fit job",
          alive
          and cancelled.get("status") == "cancelled"
          and cancelled.get("alive") is False
          and cancelled_result.get("package_dir") is None
          and "architecture" not in cancelled_result
          and cae_jobs._pid_exists(proc.pid) is False,
          json.dumps({
              "alive_before": alive,
              "payload": {k: cancelled.get(k) for k in (
                  "status", "alive", "note", "error")},
              "result": cancelled_result,
          })[:300])
    restarted = call(mcp_mod.fit_surrogate, route="F", data_dir=str(data_dir),
                     params=F_PARAMS, output=str(cancel_dir), timeout=0, wait=False)
    done_ok = wait_until(lambda: finished(cancel_dir))
    check("a cancelled fit directory restarts on request",
          restarted.get("status") == "running"
          and restarted.get("attempt") == 2
          and "cancelled" in str(restarted.get("note"))
          and bool(done_ok)
          and (read_job(cancel_dir).get("result") or {}).get("status") == "ok",
          json.dumps({k: restarted.get(k) for k in (
              "status", "attempt", "note", "error")})[:300])

    # ---- Route A through the same job path, also without a call-time limit.
    a_dir = work / "fit_job_a"
    a_started = call(mcp_mod.fit_surrogate, route="A",
                     data_dir=str(fx["route_a_affine"]), output=str(a_dir),
                     timeout=0, wait=False)
    a_done_ok = wait_until(lambda: finished(a_dir))
    a_done = call(mcp_mod.job_status, str(a_dir)) if a_dir.exists() else {}
    a_fit = a_done.get("fit") or {}
    check("route A runs as a job with timeout=0",
          a_started.get("status") == "running"
          and bool(a_done_ok)
          and a_done.get("status") == "completed"
          and a_fit.get("status") == "ok"
          and a_fit.get("route") == "A",
          json.dumps({k: a_done.get(k) for k in ("status", "error")})[:200]
          + " fit=" + json.dumps({k: a_fit.get(k) for k in (
              "status", "route", "error")})[:200])
