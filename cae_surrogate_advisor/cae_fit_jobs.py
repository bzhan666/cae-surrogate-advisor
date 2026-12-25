"""Route F fit jobs: start, run and read back a detached fit.

``fit_surrogate(route="F", wait=False, output=<dir>)`` records the validated
request in ``<dir>/job.json`` and starts ``fit_job.py`` next to it.  The job
process runs ``cae_fitting._execute_fit`` with the server interpreter, writes
the presented result to ``result.json`` and exits; ``job_status`` reads it
back through ``fit_summary`` and ``cancel_training`` stops it.  Process
mechanics are shared with Route D through ``cae_jobs``.

Directory layout (``output`` is the job directory):

- job.json: kind, request, pid, attempt, status, result summary
- fit_job.py: generated launcher
- fit.log: stdout + stderr of the fit process
- route_<label>/progress.json: fitter progress while running
- result.json: presented fit result once the attempt finished
- surrogate_package_<label>/: the portable package
"""
from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path
from typing import Any

from .cae_fit_common import finite_json
from .cae_fitting import _execute_fit, _present_fit
from .cae_jobs import (
    FIT_KIND,
    JOB_FILE,
    RESULT_FILE,
    SCHEMA_VERSION,
    _error,
    _finalize,
    _now,
    _pid_alive,
    _process_create_time,
    _read_job,
    _read_json,
    _spawn_detached,
    _status_payload,
    _write_job,
    job_kind,
)
from .cae_runtime import compact, compact_exports

LOG_FILE = "fit.log"
LAUNCHER_FILE = "fit_job.py"
PROGRESS_FILE = "progress.json"

_LAUNCHER_TEMPLATE = '''"""Generated Route F fit job launcher (do not edit).

Runs the request recorded in the neighbouring job.json and writes
result.json next to it.
"""
import sys
from pathlib import Path

PACKAGE_ROOT = Path(@@PACKAGE_ROOT@@)


def main() -> int:
    try:
        from cae_surrogate_advisor import cae_fit_jobs
    except ImportError:
        sys.path.insert(0, str(PACKAGE_ROOT))
        from cae_surrogate_advisor import cae_fit_jobs
    return cae_fit_jobs.run_job(Path(__file__).resolve().parent)


if __name__ == "__main__":
    raise SystemExit(main())
'''

# Top-level keys of a fit result that survive the compact summary.
_SUMMARY_KEYS = (
    "route", "method", "status", "deployable", "model_type", "package_dir",
    "fit_dir", "exported", "metrics", "exports", "warnings", "warning",
    "error", "error_tail", "export_skipped_reason", "truth_budget_seconds",
    "truth_budget_rule", "returncode", "missing_libraries", "install_commands",
    "details", "progress", "finished_at", "attempt",
)


def _launcher_text() -> str:
    """Launcher source with this package's parent baked in as a fallback.

    The job runs with the job directory as cwd, so in repository mode
    ``cae_surrogate_advisor`` is not importable without the path hint; in
    installed mode the import succeeds and the hint is never used.
    """
    root = Path(__file__).resolve().parent.parent
    return _LAUNCHER_TEMPLATE.replace("@@PACKAGE_ROOT@@", repr(str(root)))


def _write_result(path: Path, payload: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, allow_nan=False, default=str),
        encoding="utf8",
    )
    temporary.replace(path)


def _progress(path: Path, job: dict) -> dict:
    request = job.get("request") or {}
    candidates: list[Path] = []
    fit_dir = request.get("fit_dir")
    if fit_dir:
        candidates.append(Path(str(fit_dir)) / PROGRESS_FILE)
    candidates.append(path / PROGRESS_FILE)
    for candidate in candidates:
        if not candidate.is_file():
            continue
        try:
            return _read_json(candidate, "progress.json")
        except ValueError:
            continue
    return {}


def run_job(job_dir: Path) -> int:
    """Child-process side: run the recorded request, write result.json."""
    _, job = _read_job(job_dir)
    request = dict(job.get("request") or {})
    if not request:
        payload: dict[str, Any] = {
            "status": "error",
            "error": "job.json carries no fit request",
        }
    else:
        try:
            payload = _present_fit(_execute_fit(request), "report")
        except Exception:  # noqa: BLE001 - the job must leave a result behind
            payload = {
                "route": request.get("route"),
                "method": request.get("method"),
                "status": "error",
                "error": "fit job crashed before producing a result",
                "error_tail": traceback.format_exc()[-4000:],
                "fit_dir": request.get("fit_dir"),
                "package_dir": None,
            }
    payload["finished_at"] = _now()
    payload["attempt"] = job.get("attempt")
    _write_result(job_dir / RESULT_FILE, payload)
    status = str(payload.get("status"))
    print(
        f"fit {status}: "
        + str(payload.get("model_type") or payload.get("error") or ""),
        flush=True,
    )
    return 0 if status in ("ok", "not_deployable") else 1


def start_fit_job(request: dict, job_dir: str | Path) -> dict:
    """Start (or restart) a fit job for a validated request; never waits."""
    path = Path(job_dir).expanduser().resolve()
    notes: list[str] = []
    job: dict[str, Any] = {}
    job_path = path / JOB_FILE
    if job_path.is_file():
        try:
            _, job = _read_job(path)
        except ValueError as exc:
            return _error(str(exc))
        if job_kind(job) != FIT_KIND:
            return _error(
                f"{job_path} belongs to a {job_kind(job)} job; Route F fits "
                "need their own output directory"
            )
        status = str(job.get("status"))
        if status in ("running", "starting"):
            pid = int(job.get("pid") or 0)
            if status == "running" and pid and _pid_alive(
                pid, job.get("pid_create_time")
            ):
                return _error(
                    f"fit is already running (pid {pid}); read it with job_status"
                )
            # The old process is gone: close that attempt and start a new one
            # instead of making the caller start the job a second time.
            _, job = _finalize(path, job, None)
            notes.append("previous fit process was gone; restarted")
        elif status in ("completed", "not_deployable"):
            return _error(
                "this directory already holds a finished fit (package_dir "
                f"{(job.get('result') or {}).get('package_dir')}); use a new "
                "output directory to refit"
            )
        elif status == "cancelled":
            notes.append("previous attempt was cancelled; restarted")
    path.mkdir(parents=True, exist_ok=True)
    # A stale result must never make a failed retry look completed.
    (path / RESULT_FILE).unlink(missing_ok=True)
    (path / PROGRESS_FILE).unlink(missing_ok=True)
    launcher_path = path / LAUNCHER_FILE
    launcher_path.write_text(_launcher_text(), encoding="utf8")
    command = [sys.executable, str(launcher_path)]
    job.update({
        "schema_version": SCHEMA_VERSION,
        "kind": FIT_KIND,
        "status": "starting",
        "job_dir": str(path),
        "request": request,
        "pid": None,
        "pid_create_time": None,
        "attempt": int(job.get("attempt") or 0) + 1,
        "created_at": job.get("created_at") or _now(),
        "started_at": _now(),
        "finished_at": None,
        "returncode": None,
        "log": LOG_FILE,
        "fit_command": command,
        "runner": {"mode": "native"},
        "detach": None,
    })
    for stale in ("result", "cancelled_at", "imported_to", "imported_at"):
        job.pop(stale, None)
    # The child reads the request from job.json before it does anything, so
    # the file must be complete before the process exists.
    _write_job(job_path, job)
    proc, detach, detach_error = _spawn_detached(path, command, path / LOG_FILE)
    if proc is None:
        _, job = _finalize(path, job, None)
        return _error(
            f"could not start fit process: {detach_error}",
            job_dir=str(path),
        )
    job.update({
        "status": "running",
        "pid": proc.pid,
        "pid_create_time": _process_create_time(proc.pid),
        "detach": detach,
    })
    _write_job(job_path, job)
    payload = _status_payload(
        path, job, note="; ".join(notes) if notes else ""
    )
    payload["next"] = "job_status"
    return payload


def fit_summary(job_dir: str | Path, response_format: str = "compact") -> dict:
    """Read a fit job's result: the full record or a compact summary.

    While the job runs the summary carries the job status and the fitter's
    ``progress.json``; a job stuck in ``starting`` never got its pid written,
    so it is closed as failed instead of polling forever.
    """
    path = Path(job_dir).expanduser().resolve()
    result_path = path / RESULT_FILE
    try:
        _, job = _read_job(path)
    except ValueError as exc:
        return {"status": "unknown", "error": str(exc)}
    if str(job.get("status")) == "starting":
        _, job = _finalize(path, job, None)
    if not result_path.is_file():
        summary: dict[str, Any] = {"status": str(job.get("status"))}
        progress = _progress(path, job)
        if progress:
            summary["progress"] = progress
        error = (job.get("result") or {}).get("error")
        if error:
            summary["error"] = error
        return summary
    try:
        result = _read_json(result_path, "result.json")
    except ValueError as exc:
        return {"status": "error", "error": str(exc)}
    if response_format == "report":
        return result
    compacted = {
        key: result.get(key)
        for key in _SUMMARY_KEYS
        if result.get(key) is not None
    }
    compacted["exports"] = compact_exports(compacted.get("exports") or {})
    return compact(finite_json(compacted))


__all__ = [
    "FIT_KIND",
    "LAUNCHER_FILE",
    "LOG_FILE",
    "PROGRESS_FILE",
    "fit_summary",
    "run_job",
    "start_fit_job",
]
