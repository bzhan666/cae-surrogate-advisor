"""Detached-job process layer shared by Route D training and Route F fits.

Both long-running routes run as a detached subprocess that writes
``result.json`` into its job directory; this module owns everything that
touches processes and job files, so the two route modules only describe how
to start and interpret their job.  Nothing here imports a training library.

Job kinds
---------
``job.json`` carries ``kind``: ``route_d_training`` (scaffold/run/import) or
``route_f_fit`` (fit job).  Jobs written before the key existed are Route D
jobs, which is what ``job_kind`` returns for a missing value.

Platform process model
----------------------
POSIX jobs start with ``start_new_session=True`` and survive agent exit.
Windows jobs try ``DETACHED_PROCESS | CREATE_BREAKAWAY_FROM_JOB`` first and
fall back to ``CREATE_NEW_PROCESS_GROUP``; ``job.json`` records the mode
that was actually used and whether the child survives agent exit.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "1.0"
JOB_FILE = "job.json"
RESULT_FILE = "result.json"
ROUTE_D_KIND = "route_d_training"
FIT_KIND = "route_f_fit"
TASKKILL_TIMEOUT = 5.0
FORCED_WAIT = 2.0

# Result statuses that count as a finished, successful attempt per kind.
_SUCCESS_STATUSES: dict[str, tuple[str, ...]] = {
    ROUTE_D_KIND: ("completed", "not_deployable"),
    FIT_KIND: ("ok", "not_deployable"),
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _error(message: str, **details: Any) -> dict:
    """Return a plain error dict; the MCP layer adapts it to ToolError."""
    return {"error": message, **details}


def job_kind(job: dict) -> str:
    """Kind of a job file; jobs without the key predate it and are Route D."""
    kind = str(job.get("kind") or ROUTE_D_KIND)
    return kind if kind in _SUCCESS_STATUSES else ROUTE_D_KIND


def _read_json(path: Path, label: str) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception as exc:
        raise ValueError(f"cannot read {label}: {path}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{label} root must be an object: {path}")
    return value


def _write_job(path: Path, job: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(job, indent=2, allow_nan=False), encoding="utf8"
    )
    temporary.replace(path)


def _read_job(job_dir: str | Path) -> tuple[Path, dict]:
    path = Path(job_dir).expanduser().resolve()
    job_path = path / JOB_FILE
    if not job_path.is_file():
        raise ValueError(f"job not found: {job_path}")
    try:
        job = _read_json(job_path, "job.json")
    except ValueError as exc:
        raise ValueError(str(exc)) from exc
    return path, job


def _pid_exists(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform == "win32":
        import ctypes

        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(0x1000, False, pid)
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return False
            return code.value == 259
        finally:
            kernel32.CloseHandle(handle)
    return _posix_pid_exists(pid)


def _posix_pid_exists(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    # A direct child that exited without a wait() is a zombie: kill(pid, 0)
    # still succeeds, so reap it here and report it as gone. A pid that is
    # not our child (the server restarted) raises ChildProcessError and keeps
    # the kill() verdict.
    try:
        # typeshed omits WNOHANG on Windows, where this branch never runs.
        waited, _ = os.waitpid(pid, getattr(os, "WNOHANG", 1))
    except ChildProcessError:
        waited = 0
    return waited != pid


def _process_create_time(pid: int) -> int | None:
    """Return a platform-specific process creation stamp, or None."""
    if pid <= 0:
        return None
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.windll.kernel32
        kernel32.OpenProcess.argtypes = (
            wintypes.DWORD, wintypes.BOOL, wintypes.DWORD
        )
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.GetProcessTimes.argtypes = (
            wintypes.HANDLE,
            ctypes.POINTER(wintypes.FILETIME),
            ctypes.POINTER(wintypes.FILETIME),
            ctypes.POINTER(wintypes.FILETIME),
            ctypes.POINTER(wintypes.FILETIME),
        )
        kernel32.GetProcessTimes.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
        kernel32.CloseHandle.restype = wintypes.BOOL
        handle = kernel32.OpenProcess(0x1000, False, pid)
        if not handle:
            return None
        try:
            creation = wintypes.FILETIME()
            exit_time = wintypes.FILETIME()
            kernel_time = wintypes.FILETIME()
            user_time = wintypes.FILETIME()
            if not kernel32.GetProcessTimes(
                handle,
                ctypes.byref(creation),
                ctypes.byref(exit_time),
                ctypes.byref(kernel_time),
                ctypes.byref(user_time),
            ):
                return None
            return (int(creation.dwHighDateTime) << 32) | int(
                creation.dwLowDateTime
            )
        finally:
            kernel32.CloseHandle(handle)
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(
            encoding="utf-8", errors="replace"
        )
    except OSError:
        return None
    # comm may contain spaces or parentheses; starttime is field 22.
    tail = stat.rpartition(")")[2].split()
    return int(tail[19]) if len(tail) > 19 else None


def _pid_alive(pid: int, create_time: int | None = None) -> bool:
    """Check liveness and, when known, the process creation time."""
    if not _pid_exists(pid):
        return False
    if create_time is None or int(create_time) <= 0:
        return True
    return _process_create_time(pid) == int(create_time)


def _identity_known(create_time: Any) -> bool:
    """Whether a job carries a usable process-creation stamp."""
    try:
        return create_time is not None and int(create_time) > 0
    except (TypeError, ValueError):
        return False


def _terminate_process(pid: int, timeout: int) -> None:
    """Terminate a job process, escalating from graceful to forced.

    On Windows the whole call is bounded by ``timeout`` seconds plus at most
    two short ``taskkill`` invocations and a two-second forced wait.  A
    nonzero ``taskkill`` return code means the process cannot be closed
    gracefully (console processes answer 128 or 255), so the wait is
    skipped and the forced attempt runs immediately.  Each ``taskkill``
    gets its own budget: clamping it to the graceful-wait deadline let a
    slow console process starve the forced kill entirely.
    """
    if sys.platform == "win32":
        deadline = time.time() + max(1, int(timeout))

        def taskkill(args: list[str]) -> bool:
            try:
                proc = subprocess.run(
                    args, capture_output=True, timeout=TASKKILL_TIMEOUT
                )
            except (OSError, subprocess.TimeoutExpired):
                return False
            return proc.returncode == 0

        if taskkill(["taskkill", "/PID", str(pid), "/T"]):
            while time.time() < deadline and _pid_exists(pid):
                time.sleep(0.1)
            if not _pid_exists(pid):
                return
        if taskkill(["taskkill", "/PID", str(pid), "/T", "/F"]):
            forced_deadline = time.time() + FORCED_WAIT
            while time.time() < forced_deadline and _pid_exists(pid):
                time.sleep(0.1)
        return
    for sig in (signal.SIGTERM, signal.SIGKILL):
        # Jobs run in their own session, so the process group is the normal
        # target; a pid that is not a group leader (or whose group is gone)
        # still deserves a direct signal before the caller is told the job
        # "did not stop".
        delivered = False
        for send in (os.killpg, os.kill):
            try:
                send(pid, sig)
                delivered = True
                break
            except OSError:
                continue
        if not delivered:
            return
        deadline = time.time() + timeout
        while time.time() < deadline and _pid_exists(pid):
            time.sleep(0.1)
        if not _pid_exists(pid):
            return


def _detach_modes() -> list[tuple[str, int]]:
    """Creation-flag candidates, most detached first."""
    if sys.platform == "win32":
        group = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        detached = getattr(subprocess, "DETACHED_PROCESS", 0)
        breakaway = getattr(subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0)
        return [
            ("detached_breakaway", group | detached | breakaway),
            ("detached", group | detached),
            ("process_group", group),
        ]
    return [("new_session", 0)]


def _detach_info(mode: str) -> dict:
    return {
        "mode": mode,
        "survives_agent_exit": (
            mode != "process_group" if sys.platform == "win32" else True
        ),
    }


def _spawn_detached(
    cwd: Path, command: list[str], log_path: Path,
) -> tuple[subprocess.Popen[bytes] | None, dict, str]:
    """Start ``command`` detached from the agent, logging to ``log_path``.

    Returns ``(process, detach_info, error)``; ``process`` is None when every
    creation mode failed and ``error`` says why.
    """
    proc = None
    detach_mode = ""
    detach_error = ""
    popen_kwargs: dict[str, Any] = {}
    for detach_mode, flags in _detach_modes():
        popen_kwargs = {
            "cwd": str(cwd),
            "stdout": log_path.open("ab"),
            "stderr": subprocess.STDOUT,
        }
        if sys.platform == "win32":
            popen_kwargs["creationflags"] = flags
        else:
            popen_kwargs["start_new_session"] = True
        try:
            proc = subprocess.Popen(command, **popen_kwargs)
            break
        except OSError as exc:
            popen_kwargs["stdout"].close()
            detach_error = str(exc)
    if proc is None:
        return None, {}, detach_error
    popen_kwargs["stdout"].close()
    return proc, _detach_info(detach_mode), ""


def _tail(path: Path, lines: int) -> str:
    if not path.is_file():
        return ""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return "\n".join(text.splitlines()[-max(1, int(lines)):])


def _failure_reason(
    result_path: Path, result_status: Any, returncode: int | None, kind: str,
) -> str:
    """Why a finished attempt counts as failed when result.json has no error."""
    noun = "fit process" if kind == FIT_KIND else "training process"
    if not result_path.is_file():
        if returncode is None:
            return f"{noun} is gone without writing result.json"
        return f"{noun} exited with code {returncode} without writing result.json"
    if result_status is None:
        return "result.json is unreadable or has no status"
    return (
        f"{noun} exited with code {returncode} "
        f"but result.json says {result_status!r}"
    )


def _finalize(path: Path, job: dict, returncode: int | None) -> tuple[Path, dict]:
    """Close the current attempt from ``result.json`` and the exit code.

    ``returncode=None`` means the exit code was not observed (the process
    was already gone); the job keeps that instead of inventing a value.
    """
    kind = job_kind(job)
    result: dict = {}
    result_path = path / RESULT_FILE
    if result_path.is_file():
        try:
            result = _read_json(result_path, "result.json")
        except ValueError:
            result = {}
    result_status = result.get("status")
    if result_status in _SUCCESS_STATUSES[kind] and returncode in (None, 0):
        # Fit results say "ok"; the shared job vocabulary (status payload,
        # restart guards, callers polling for completion) says "completed".
        # job.result.status keeps the raw value result.json actually has.
        status = "completed" if result_status == "ok" else str(result_status)
    else:
        status = "failed"
    job["status"] = status
    job["finished_at"] = _now()
    # None means "not observed"; it must also clear a stale value left by a
    # damaged job file rather than let it masquerade as the real exit code.
    job["returncode"] = returncode
    error = result.get("error")
    if status == "failed" and not error:
        error = _failure_reason(result_path, result_status, returncode, kind)
    if kind == FIT_KIND:
        job["result"] = {
            "status": result_status,
            "deployable": result.get("deployable"),
            "package_dir": result.get("package_dir"),
            "fit_dir": result.get("fit_dir"),
            "error": error,
        }
    else:
        metrics_value = result.get("metrics")
        metrics = metrics_value if isinstance(metrics_value, dict) else {}
        architecture = None
        arch_path = path / "architecture.json"
        if arch_path.is_file():
            try:
                architecture = _read_json(arch_path, "architecture.json").get(
                    "architecture"
                )
            except ValueError:
                architecture = None
        job["result"] = {
            "status": result_status,
            "deployable": metrics.get("deployable"),
            "architecture": architecture,
            "error": error,
        }
    _write_job(path / JOB_FILE, job)
    return path, job


def _status_payload(path: Path, job: dict, note: str = "") -> dict:
    status = str(job.get("status"))
    kind = job_kind(job)
    payload: dict[str, Any] = {
        "kind": kind,
        "status": status,
        "job_dir": str(path),
        "pid": job.get("pid"),
        "pid_create_time": job.get("pid_create_time"),
        "alive": status == "running" and _pid_alive(
            int(job.get("pid") or 0), job.get("pid_create_time")
        ),
        "attempt": job.get("attempt"),
        "started_at": job.get("started_at"),
        "finished_at": job.get("finished_at"),
        "returncode": job.get("returncode"),
        "imported_to": job.get("imported_to"),
        "detach": job.get("detach"),
    }
    if job.get("runner"):
        payload["runner"] = job.get("runner")
    if job.get("log"):
        payload["log"] = job.get("log")
    if note:
        payload["note"] = note
    progress_path = path / "progress.json"
    if progress_path.is_file():
        try:
            progress = _read_json(progress_path, "progress.json")
        except ValueError:
            progress = {}
        if progress:
            epoch_time = progress.get("epoch_time_s")
            epochs = progress.get("epochs")
            projected = None
            if (
                isinstance(epoch_time, (int, float))
                and isinstance(epochs, (int, float))
                and epoch_time > 0
                and epochs > 0
            ):
                projected = round(float(epoch_time) * float(epochs), 1)
            payload["progress"] = {
                **progress, "projected_total_s": projected,
            }
    if status in ("completed", "not_deployable"):
        if kind == ROUTE_D_KIND:
            payload["next"] = "import_fit_result"
        else:
            package_dir = (job.get("result") or {}).get("package_dir")
            if package_dir:
                payload["package_dir"] = package_dir
    return payload


__all__ = [
    "FIT_KIND",
    "FORCED_WAIT",
    "JOB_FILE",
    "RESULT_FILE",
    "ROUTE_D_KIND",
    "SCHEMA_VERSION",
    "TASKKILL_TIMEOUT",
    "_detach_info",
    "_detach_modes",
    "_error",
    "_finalize",
    "_identity_known",
    "_now",
    "_pid_alive",
    "_pid_exists",
    "_posix_pid_exists",
    "_process_create_time",
    "_read_job",
    "_read_json",
    "_spawn_detached",
    "_status_payload",
    "_tail",
    "_terminate_process",
    "_write_job",
    "job_kind",
]
