"""Route D training-job lifecycle: scaffold, run, status, cancel, import.

The MCP process stays free of torch: this module only writes job files and
starts ``train.py`` / ``import_neural_operator.py`` as subprocesses.
Training never starts implicitly; ``run_training`` is the only entry point.

Calling contracts
-----------------
Direct module call (Linux training containers, tests, scripts): every
public function returns a dict; failures are ``{"error": ...}`` values.
MCP tool call (``cae_server``): the same dict contract is adapted to the
SDK's ``ToolError`` channel, so agents see errors as tool errors.

Platform process model
----------------------
POSIX jobs start with ``start_new_session=True`` and survive agent exit.
Windows jobs try ``DETACHED_PROCESS | CREATE_BREAKAWAY_FROM_JOB`` first and
fall back to ``CREATE_NEW_PROCESS_GROUP``; ``job.json`` records the mode
that was actually used and whether the child survives agent exit.

Execution mode
--------------
``run_training(runner=...)`` picks where ``train.py`` runs: natively with the
server interpreter, or inside the PhysicsNeMo container image through the
local Docker daemon.  ``auto`` prefers the native stack and falls back to
Docker when it is incomplete *and the image is already present locally*;
``auto`` never pulls a multi-GB image behind the caller's back (pass
``runner="docker"`` for that).  Docker jobs mount the job directory at
``/work`` and the data directory read-only at ``/data``; the pid in job.json
is the Docker CLI, and ``cancel_training`` stops the container by name first.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from . import cae_docker, cae_runtime
from .cae_runtime import scripts_dir
from .scripts.result_contract import read_result
from .scripts.route_fits._dataset import parse_params

SCHEMA_VERSION = "1.0"
JOB_FILE = "job.json"
RESULT_FILE = "result.json"
LOG_FILE = "train.log"
_TASKKILL_TIMEOUT = 5.0
_FORCED_WAIT = 2.0

Architecture = Literal[
    "auto", "mgn", "transolver", "bsms_mgn", "fno", "domino",
    "geotransolver_crash", "custom",
]
Runner = Literal["auto", "native", "docker"]

# pip distribution names.  PhysicsNeMo ships as ``nvidia-physicsnemo`` (the
# import name stays ``physicsnemo``); ``pip install physicsnemo`` is not the
# 2.x package.  torch-scatter has no PyPI wheels for current torch builds:
# it must come from the PyG index matching the installed torch, see
# PYG_WHEEL_INDEX_NOTE.
NEMO_REQUIREMENT = "nvidia-physicsnemo>=2.0"
# PhysicsNeMo 2.0's radius search reads ``warp.context`` at import time and
# Warp 1.13 removed it, while nvidia-physicsnemo only declares
# ``warp-lang>=1.5.0``.  Without this bound a pip-only training environment
# fails on import (the mgn-cpu CI job did).  Same bound as the templates'
# ``extra_runtime_requirements`` for the exported package.
WARP_REQUIREMENT = "warp-lang<1.13"
PYG_WHEEL_INDEX_NOTE = (
    "# torch-scatter / torch-sparse wheels are built per torch version; pip "
    "only builds them from source without this index:\n"
    "#   pip install torch-scatter -f "
    "https://data.pyg.org/whl/torch-<torch-version>+<cpu|cu124>.html\n"
)

# Architectures with a self-contained template; scaffolded as entry_<name>.py.
BUILTIN_TEMPLATES = {
    "geotransolver_crash": "geotransolver_crash.py",
    "mgn": "mgn.py",
}
BUILTIN_REQUIREMENTS = {
    "geotransolver_crash": (
        f"torch>=2.0\nnumpy>=1.24\n{NEMO_REQUIREMENT}\n{WARP_REQUIREMENT}\n"
        "pyvista>=0.43\n"
    ),
    "mgn": (
        f"torch>=2.0\nnumpy>=1.24\n{NEMO_REQUIREMENT}\n{WARP_REQUIREMENT}\n"
        "pyvista>=0.43\n"
        f"torch-geometric>=2.4\n{PYG_WHEEL_INDEX_NOTE}torch-scatter>=2.1\n"
    ),
}

ARCHITECTURE_GUIDANCE: dict[str, str] = {
    "auto": (
        "Select from the data and target: MGN for local near-field/stress "
        "hotspots, Transolver for global long-range coupling, BSMS-MGN for "
        "multiscale, FNO on regular grids, DoMINO for geometry-varying surface "
        "fields. Delegate concrete PhysicsNeMo model discovery to the "
        "physicsnemo-discover skill."
    ),
    "mgn": (
        "Built-in executable template: MeshGraphNets-style local message "
        "passing over a k-NN graph of the sample points; for unstructured "
        "near-field stress and wall quantities. Needs torch_geometric + "
        "torch_scatter (present in the PhysicsNeMo container image); on a "
        "native stack install nvidia-physicsnemo, torch-geometric and "
        "torch-scatter from the PyG wheel index for the running torch."
    ),
    "transolver": "Global attention for long-range coupling and integrated loads.",
    "bsms_mgn": "Multiscale message passing when local and global features both matter.",
    "fno": "Fourier neural operator for data on regular grids.",
    "domino": "Decomposition-based geometry-varying surface fields (CRM/DoMINO style).",
    "geotransolver_crash": (
        "Built-in executable template for crash-style VTP sample folders "
        "(params.json + <field>_t<time> point arrays); runs GeoTransolver "
        "and exports a loadable operator. Use it when the data already "
        "matches that layout."
    ),
    "custom": (
        "Provide a training entrypoint; the advisor orchestrates the job and "
        "verifies the delivery contract only."
    ),
}

TRAIN_RUNNER = '''"""Generated Route D training runner (do not edit).

Loads the training entrypoint declared in config.json, calls it with the
config object and writes result.json. The entrypoint must write
checkpoint.pt, architecture.json and metrics.json into the job directory.
"""
from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import math
import os
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

EXPECTED = ("checkpoint.pt", "architecture.json", "metrics.json")


def _cgroup_cpu_limit():
    """CPUs allowed by the cgroup (v2 then v1), or None when unlimited."""
    root = Path(os.environ.get("CAE_CGROUP_ROOT", "/sys/fs/cgroup"))
    try:
        parts = (root / "cpu.max").read_text().split()
        if len(parts) == 2 and parts[0] != "max":
            return int(parts[0]) // int(parts[1])
    except (OSError, ValueError, ZeroDivisionError):
        pass
    try:
        quota = int((root / "cpu" / "cpu.cfs_quota_us").read_text().strip())
        period = int((root / "cpu" / "cpu.cfs_period_us").read_text().strip())
        if quota > 0 and period > 0:
            return quota // period
    except (OSError, ValueError):
        pass
    return None


def _limit_threads():
    """Cap BLAS/OpenMP pools at the CPU allowance of the container.

    A container limited to two CPUs that sees a 64-core host otherwise
    starts 64 OpenMP threads per operator and thrashes.  Variables that are
    already set are left alone; torch is imported later by the entrypoint.
    When no allowance is visible (a bare Windows host, an unlimited
    container) nothing is set and the libraries keep their own defaults.
    """
    affinity = None
    try:
        affinity = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        affinity = None
    quota = _cgroup_cpu_limit()
    candidates = [value for value in (affinity, quota) if value and value > 0]
    threads = min(candidates) if candidates else None
    if threads:
        for name in (
            "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
        ):
            os.environ.setdefault(name, str(threads))
    return {
        "affinity_cpus": affinity,
        "cgroup_cpu_quota": quota,
        "thread_pools": threads,
    }


def _now():
    return datetime.now(timezone.utc).isoformat()


def _finite(value):
    if isinstance(value, dict):
        return {str(key): _finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _load_callable(config):
    entry = str(config.get("training_entrypoint") or "").strip()
    if not entry:
        raise ValueError("config.json has no training_entrypoint")
    path = Path(entry).expanduser()
    if path.is_file():
        spec = importlib.util.spec_from_file_location("route_d_entrypoint", path)
        if spec is None or spec.loader is None:
            raise ValueError(f"cannot load training entrypoint: {path}")
        module = importlib.util.module_from_spec(spec)
        if str(path.parent) not in sys.path:
            sys.path.insert(0, str(path.parent))
        spec.loader.exec_module(module)
        for name in ("run", "main"):
            callable_ = getattr(module, name, None)
            if callable(callable_):
                return callable_
        raise ValueError(
            f"training entrypoint {path} must define run(config) or main(config)"
        )
    if ":" in entry:
        module_name, attribute = entry.split(":", 1)
        module = importlib.import_module(module_name)
        callable_ = getattr(module, attribute, None)
        if callable(callable_):
            return callable_
        raise ValueError(f"training entrypoint {entry!r} is not callable")
    raise ValueError(f"training entrypoint not found and not module:func: {entry}")


def _validate(job_dir):
    missing = [name for name in EXPECTED if not (job_dir / name).is_file()]
    if missing:
        raise ValueError(
            "training entrypoint did not write: " + ", ".join(missing)
        )
    arch = json.loads(
        (job_dir / "architecture.json").read_text(encoding="utf-8-sig")
    )
    if not isinstance(arch, dict) or not str(arch.get("builder", "")).strip():
        raise ValueError(
            "architecture.json must be an object with builder='module:factory'"
        )
    metrics = json.loads(
        (job_dir / "metrics.json").read_text(encoding="utf-8-sig")
    )
    if not isinstance(metrics, dict):
        raise ValueError("metrics.json root must be an object")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--job-dir", default=None,
                        help="directory the entrypoint writes into (default: config.json job_dir)")
    args = parser.parse_args()
    config_path = Path(args.config).expanduser().resolve()
    config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    configured_dir = str(config.get("job_dir") or "").strip()
    job_dir = (
        Path(args.job_dir).expanduser() if args.job_dir
        else Path(configured_dir) if configured_dir else config_path.parent
    )
    if not job_dir.is_absolute():
        job_dir = config_path.parent / job_dir
    job_dir = job_dir.resolve()
    # The launched directory wins: a copied job must write into itself, and
    # the entrypoint sees that decision through config["job_dir"].
    override = None
    if configured_dir:
        configured_path = Path(configured_dir).expanduser()
        if not configured_path.is_absolute():
            configured_path = config_path.parent / configured_path
        if configured_path.resolve() != job_dir:
            override = {"config": configured_dir, "used": str(job_dir)}
    config["job_dir"] = str(job_dir)
    result = {
        "schema_version": "1.0",
        "status": "error",
        "job_dir": str(job_dir),
        "job_dir_override": override,
        "started_at": _now(),
        "finished_at": None,
        "error": None,
        "metrics": None,
        "runtime": _limit_threads(),
    }
    try:
        entry = _load_callable(config)
        entry(config)
        metrics = _validate(job_dir)
        result["metrics"] = metrics
        entry_runtime = metrics.get("runtime")
        if isinstance(entry_runtime, dict):
            # Entrypoint-reported facts (device, LayerNorm provider) sit next
            # to the launcher's own thread/affinity limits.
            result["runtime"].update(entry_runtime)
        result["status"] = (
            "not_deployable" if metrics.get("deployable") is False else "completed"
        )
    except Exception:
        result["error"] = traceback.format_exc()
    finally:
        result["finished_at"] = _now()
        (job_dir / "result.json").write_text(
            json.dumps(_finite(result), indent=2, allow_nan=False),
            encoding="utf8",
        )
    if result["status"] == "error":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
'''

JOB_README = """# Route D training job

Scaffolded by cae-surrogate-advisor. Regenerate with scaffold_training
instead of editing config.json or train.py.

## Start

    python train.py --config config.json --job-dir .

or through MCP: run_training -> job_status -> import_fit_result
(runner="native" | "docker" | "auto"; auto picks Docker when the native
PhysicsNeMo stack is missing, a Docker daemon is reachable and the image is
already pulled; it never pulls the image itself - runner="docker" does).
Use cancel_training to stop a running job.

In Docker the job directory is mounted at /work and the data directory
read-only at /data; run_training writes config.docker.json with those
paths, starts the container with the Docker CLI and records the container
name in job.json.  import_fit_result then runs the importer inside the same
image.  On Linux the files a container writes are owned by root.

## config.json

    {
      "schema_version": "1.0",
      "route": "D",
      "job_dir": "<this directory>",
      "data_dir": "<sample folder>",
      "architecture": "geotransolver_crash",
      "training_entrypoint": "entry_geotransolver_crash.py",
      "params": {"epochs": 1, "lr": 1e-4, "time_index": -1},
      "created_at": "..."
    }

The entrypoint receives this whole object; every hyper-parameter lives in
config["params"] (not at the top level).  A minimal custom entrypoint:

    import json
    from pathlib import Path

    def run(config):
        job = Path(config["job_dir"])
        # train here, then write the three contract files
        (job / "metrics.json").write_text(
            json.dumps({"deployable": True, "max_rel_l2": 0.01}),
            encoding="utf8",
        )

architecture.json must also name a builder (``module:factory``) and, when the
builder lives in the job directory, ``builder_file``.

## Process model

POSIX starts the job in a new session, so it survives the agent process.
Windows tries DETACHED_PROCESS | CREATE_BREAKAWAY_FROM_JOB and falls back to
CREATE_NEW_PROCESS_GROUP; job.json records the mode that was used. A
process_group child is terminated when the agent console closes.

job.json records the process id and its creation time. job_status treats a
running job whose process is gone (or whose pid was reused) as finished.
For a Docker job that pid is the Docker CLI, and job.json also records
runner = {mode: "docker", image, container, gpus}.

## Delivery contract

The training entrypoint receives the config object and writes into this
directory:

- checkpoint.pt: torch state_dict
- architecture.json: {architecture, builder: "module:factory",
  input_schema, output_schema, input_ranges?, example_input?, builder_kwargs?}
- metrics.json: object; set "deployable": false to mark the model not
  deployable

train.py writes result.json (completed / not_deployable / error).
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _error(message: str, **details: Any) -> dict:
    """Return a plain error dict; the MCP layer adapts it to ToolError."""
    return {"error": message, **details}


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
                    args, capture_output=True, timeout=_TASKKILL_TIMEOUT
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
            forced_deadline = time.time() + _FORCED_WAIT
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


def _tail(path: Path, lines: int) -> str:
    if not path.is_file():
        return ""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return "\n".join(text.splitlines()[-max(1, int(lines)):])


def _resolve_entrypoint(data_root: Path, value: str) -> tuple[str, bool]:
    raw = str(value or "").strip()
    if not raw:
        return "", False
    candidate = Path(raw).expanduser()
    if not candidate.is_absolute():
        candidate = (data_root / candidate).resolve()
    if candidate.is_file():
        return str(candidate), True
    if re.fullmatch(r"[A-Za-z_][\w.]*:[A-Za-z_]\w*", raw):
        return raw, False
    raise ValueError(
        f"training entrypoint not found: {raw}; use a Python file or module:func"
    )


def _precheck_timestamps(data_root: Path, parsed: dict, timeout: int) -> dict | None:
    """When ``time_index="all"``, verify every sample has the same steps.

    Runs ``route_d_precheck.py`` in a subprocess (pyvista only, no torch).
    Returns None when the check does not apply, otherwise the precheck
    contract: ``status`` is ``ok``, ``inconsistent``, ``unavailable`` or
    ``unsupported``.  ``timeout`` bounds the scan; crash-sized sample sets
    are read from the XML tags (~1 GB/s), so it only matters on slow disks.
    """
    if str(parsed.get("time_index", "")).strip().lower() != "all":
        return None
    script = scripts_dir() / "route_d_precheck.py"
    with tempfile.TemporaryDirectory(prefix="cae_precheck_") as temp_dir:
        result_json = Path(temp_dir) / "result.json"
        returncode, stdout, stderr = cae_runtime.cae_runtime_run(
            [
                sys.executable, str(script),
                "--data-dir", str(data_root), "--json-out", str(result_json),
            ],
            timeout=timeout,
        )
        try:
            structured = read_result(result_json)
        except Exception:
            structured = {}
    if structured:
        return structured
    return {
        "status": "unavailable",
        "error": (
            cae_runtime.combine_output(stdout, stderr)[-600:]
            or f"precheck exited with code {returncode}"
        ),
    }


def _describe_time_mismatch(precheck: dict) -> str:
    rows = precheck.get("inconsistent") or []
    parts: list[str] = []
    for row in rows[:4]:
        missing = ", ".join(f"{float(v):g}" for v in row.get("missing") or [])
        extra = ", ".join(f"{float(v):g}" for v in row.get("extra") or [])
        detail = []
        if missing:
            detail.append(f"missing t={missing}")
        if extra:
            detail.append(f"unexpected t={extra}")
        parts.append(
            f"{row.get('sample')}: " + ("; ".join(detail) or "different steps")
        )
    if len(rows) > 4:
        parts.append(f"(+{len(rows) - 4} more samples)")
    fields = precheck.get("field_inconsistent") or []
    for row in fields[:6]:
        missing = ", ".join(f"{float(v):g}" for v in row.get("missing") or [])
        extra = ", ".join(f"{float(v):g}" for v in row.get("extra") or [])
        kind = str(row.get("kind") or "")
        if kind == "field_absent":
            field_detail = "field absent (missing the whole field)"
        elif kind == "extra_field":
            field_detail = "field not in the reference sample"
        elif kind == "extra_step":
            field_detail = f"unexpected t={extra}"
        else:
            field_detail = f"missing t={missing}" + (f", unexpected t={extra}" if extra else "")
        parts.append(f"{row.get('sample')}: field {row.get('field')!r} {field_detail}")
    if len(fields) > 6:
        parts.append(f"(+{len(fields) - 6} more field differences)")
    points = precheck.get("point_count_mismatch") or []
    for row in points[:4]:
        parts.append(
            f"{row.get('sample')}: {row.get('points')} points, expected "
            f"{row.get('reference_points')}"
        )
    if len(points) > 4:
        parts.append(f"(+{len(points) - 4} more samples with other point counts)")
    reference = [float(v) for v in precheck.get("reference_times") or []]
    return (
        f"reference steps {reference} from {precheck.get('reference_sample')}; "
        + "; ".join(parts)
    )


def scaffold_training(
    data_dir: str,
    output: str,
    architecture: Architecture = "auto",
    training_entrypoint: str = "",
    params: str = "",
    response_format: Literal["compact", "report"] = "compact",
    precheck_timeout: int = 900,
) -> dict:
    """Write a self-contained Route D job directory; never starts training.

    ``precheck_timeout`` bounds the ``time_index="all"`` sample scan (seconds).
    """
    if precheck_timeout < 1:
        return _error("precheck_timeout must be at least 1 second")
    if architecture not in ARCHITECTURE_GUIDANCE:
        return _error(
            f"unknown architecture {architecture!r}; "
            f"use {', '.join(ARCHITECTURE_GUIDANCE)}"
        )
    if not str(data_dir).strip():
        return _error("data_dir must not be empty")
    data_root = Path(data_dir).expanduser()
    if not data_root.exists():
        return _error(f"data_dir not found: {data_root}")
    data_root = data_root.resolve()
    if not str(output).strip():
        return _error("output must name an explicit job directory")
    if architecture == "custom" and not str(training_entrypoint).strip():
        return _error("architecture='custom' requires training_entrypoint")
    builtin = (
        architecture in BUILTIN_TEMPLATES
        and not str(training_entrypoint).strip()
    )
    template: Path | None = None
    if builtin:
        template = (
            scripts_dir() / "route_d_templates" / BUILTIN_TEMPLATES[architecture]
        )
        if not template.is_file():
            return _error(f"built-in template not found: {template}")
        entrypoint, entrypoint_is_file = str(template), True
    else:
        try:
            entrypoint, entrypoint_is_file = _resolve_entrypoint(
                data_root, training_entrypoint
            )
        except ValueError as exc:
            return _error(str(exc))
    try:
        parsed = parse_params(params)
    except ValueError as exc:
        return _error(str(exc))
    precheck = _precheck_timestamps(data_root, parsed, precheck_timeout)
    if precheck and precheck.get("status") == "inconsistent":
        return _error(
            "time_index='all' needs every field at the same time steps and "
            "one point count in every sample; " + _describe_time_mismatch(precheck),
            precheck=precheck,
        )

    job_dir = Path(output).expanduser().resolve()
    if (job_dir / JOB_FILE).exists():
        return _error(f"job already exists: {job_dir / JOB_FILE}")
    job_dir.mkdir(parents=True, exist_ok=True)
    if template is not None:
        copied = job_dir / f"entry_{architecture}.py"
        shutil.copyfile(template, copied)
        entrypoint = str(copied)
    created = _now()
    config = {
        "schema_version": SCHEMA_VERSION,
        "route": "D",
        "job_dir": str(job_dir),
        "data_dir": str(data_root),
        "architecture": architecture,
        "training_entrypoint": entrypoint,
        "params": parsed,
        "created_at": created,
    }
    config_path = job_dir / "config.json"
    config_path.write_text(
        json.dumps(config, indent=2, allow_nan=False), encoding="utf8"
    )
    (job_dir / "train.py").write_text(TRAIN_RUNNER, encoding="utf8")
    (job_dir / "requirements.txt").write_text(
        BUILTIN_REQUIREMENTS[architecture] if builtin else "torch>=2.0\nnumpy>=1.24\n",
        encoding="utf8",
    )
    (job_dir / "README.md").write_text(JOB_README, encoding="utf8")
    train_command = [
        sys.executable, str(job_dir / "train.py"),
        "--config", str(config_path), "--job-dir", str(job_dir),
    ]
    job = {
        "schema_version": SCHEMA_VERSION,
        "status": "scaffolded",
        "job_dir": str(job_dir),
        "data_dir": str(data_root),
        "architecture": architecture,
        "training_entrypoint": entrypoint,
        "entrypoint_is_file": entrypoint_is_file,
        "executable": bool(entrypoint),
        "pid": None,
        "attempt": 0,
        "created_at": created,
        "train_command": train_command,
        "contract": {
            "entrypoint": "run(config) or main(config)",
            "outputs": ["checkpoint.pt", "architecture.json", "metrics.json"],
            "result": RESULT_FILE,
        },
        "runner": None,
    }
    _write_job(job_dir / JOB_FILE, job)
    payload: dict[str, Any] = {
        "status": "scaffolded",
        "job_dir": str(job_dir),
        "next": "run_training",
        "architecture": architecture,
        "architecture_guidance": ARCHITECTURE_GUIDANCE[architecture],
        "training_entrypoint": entrypoint,
        "params": parsed,
        "train_command": train_command,
        "executable": bool(entrypoint),
    }
    if precheck:
        payload["precheck"] = precheck
        if precheck.get("status") == "unavailable":
            payload["warning"] = (
                "time_index='all' precheck unavailable ("
                + str(precheck.get("error") or precheck.get("reason"))
                + "); training fails at data loading if the samples do not "
                "share the same time steps"
            )
        elif (
            precheck.get("status") == "unsupported"
            and precheck.get("layout") != "npz"
        ):
            payload["warning"] = (
                "time_index='all' precheck did not apply ("
                + str(precheck.get("reason")) + ")"
            )
    if not entrypoint:
        payload["warning"] = (
            "no training entrypoint; run_training will refuse this job until "
            "scaffold_training is called again with training_entrypoint, or "
            "with architecture='geotransolver_crash' / 'mgn' for a VTP "
            "sample folder"
        )
    if response_format == "report":
        payload["config"] = config
    return payload


def _failure_reason(result_path: Path, result_status: Any, returncode: int | None) -> str:
    """Why a finished attempt counts as failed when result.json has no error."""
    if not result_path.is_file():
        if returncode is None:
            return "training process is gone without writing result.json"
        return f"training process exited with code {returncode} without writing result.json"
    if result_status is None:
        return "result.json is unreadable or has no status"
    return (
        f"training process exited with code {returncode} "
        f"but result.json says {result_status!r}"
    )


def _finalize(path: Path, job: dict, returncode: int | None) -> tuple[Path, dict]:
    result: dict = {}
    result_path = path / RESULT_FILE
    if result_path.is_file():
        try:
            result = _read_json(result_path, "result.json")
        except ValueError:
            result = {}
    result_status = result.get("status")
    if result_status in ("completed", "not_deployable") and returncode in (None, 0):
        status = str(result_status)
    else:
        status = "failed"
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
    job["status"] = status
    job["finished_at"] = _now()
    # None means "not observed"; it must also clear a stale value left by a
    # damaged job file rather than let it masquerade as the real exit code.
    job["returncode"] = returncode
    error = result.get("error")
    if status == "failed" and not error:
        error = _failure_reason(result_path, result_status, returncode)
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
    payload: dict[str, Any] = {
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
        payload["next"] = "import_fit_result"
    return payload


def _docker_runner_error(status: dict) -> dict:
    detail = status.get("error") or "docker CLI not found on PATH"
    details = {
        key: status[key]
        for key in ("status", "executable", "install_hint")
        if status.get(key) is not None
    }
    if status.get("error"):
        details["error"] = status["error"]
    return _error(
        f"runner='docker' requested but Docker is not usable: {detail}",
        docker=details,
    )


def _select_runner(
    runner: str, image: str | None = None
) -> tuple[str, dict | None, str]:
    """Resolve ``runner`` against the native stack and Docker.

    Returns ``(mode, docker_status_or_None, note)``.  ``auto`` never refuses
    to start and never pulls an image: Docker is used only when the image is
    already local.  A reachable daemon without the image keeps the native
    path (train.log then carries the real import error) and the note names
    the pull command, so the user decides about the download.  ``docker`` is
    the explicit request and may pull.  ``image`` is the already resolved
    image name (argument > ``CAE_DOCKER_IMAGE`` > default); ``auto`` only
    picks Docker when *that* image is present locally.
    """
    if runner == "native":
        return "native", None, ""
    docker = cae_docker.docker_status()
    if runner == "docker":
        return ("docker", docker, "") if docker["status"] == "ok" else ("", docker, "")
    feasibility = cae_runtime.route_feasibility().get("D", {})
    missing = ", ".join(feasibility.get("missing_min") or []) or "unknown packages"
    if feasibility.get("feasible_native"):
        return "native", None, ""
    image = str(image or docker.get("recommended_image") or cae_docker.DEFAULT_IMAGE)
    present = image in (docker.get("physicsnemo_images") or [])
    if docker["status"] == "ok" and present:
        return (
            "docker", docker,
            f"native Route D stack is incomplete ({missing}); running inside "
            f"Docker image {image}",
        )
    if docker["status"] == "ok":
        return (
            "native", None,
            f"native Route D stack is incomplete ({missing}); Docker is "
            f"reachable but image {image} is not pulled, so runner='auto' "
            "stays native instead of downloading it - run "
            f"\"{cae_docker.image_pull_command(image)}\" and retry, or pass "
            "runner='docker' to pull as part of the job",
        )
    return (
        "native", None,
        f"native Route D stack is incomplete ({missing}) and Docker is not "
        "usable; training will probably fail in train.log - install the "
        "stack, or Docker, and call run_training again",
    )


def _docker_command(
    path: Path, config: dict, job: dict, docker: dict, gpus: str,
    image: str | None = None,
) -> tuple[list[str], dict[str, Any]]:
    """Write config.docker.json and build the ``docker run`` argument list."""
    data_dir = Path(str(config.get("data_dir") or "")).expanduser()
    if not data_dir.is_dir():
        raise ValueError(f"data_dir not found: {data_dir}")
    entry = str(config.get("training_entrypoint") or "")
    mounts: list[tuple[str, str, str]] = [
        (str(path), cae_docker.CONTAINER_WORK, "rw"),
        (str(data_dir), cae_docker.CONTAINER_DATA, "ro"),
    ]
    if job.get("entrypoint_is_file"):
        host = Path(entry).expanduser().resolve()
        try:
            relative = host.relative_to(path)
        except ValueError:
            # A custom entrypoint outside the job directory: mount its folder
            # read-only so sibling imports inside it keep working.
            mounts.append((str(host.parent), cae_docker.CONTAINER_ENTRY, "ro"))
            entry = f"{cae_docker.CONTAINER_ENTRY}/{host.name}"
        else:
            entry = f"{cae_docker.CONTAINER_WORK}/{relative.as_posix()}"
    container_config = dict(config)
    container_config.update({
        "job_dir": cae_docker.CONTAINER_WORK,
        "data_dir": cae_docker.CONTAINER_DATA,
        "training_entrypoint": entry,
        "host_job_dir": str(path),
    })
    config_path = path / "config.docker.json"
    config_path.write_text(
        json.dumps(container_config, indent=2, allow_nan=False), encoding="utf8"
    )
    image = str(image or docker.get("recommended_image") or cae_docker.DEFAULT_IMAGE)
    attempt = int(job.get("attempt") or 0) + 1
    name = cae_docker.container_name(path, attempt)
    command = cae_docker.run_argv(
        str(docker["executable"]), image, mounts, cae_docker.CONTAINER_WORK,
        name, gpus, {"PYTHONUNBUFFERED": "1"},
        [
            "python", f"{cae_docker.CONTAINER_WORK}/train.py", "--config",
            f"{cae_docker.CONTAINER_WORK}/config.docker.json",
            "--job-dir", cae_docker.CONTAINER_WORK,
        ],
    )
    return command, {
        "mode": "docker",
        "image": image,
        "gpus": None if gpus.lower() == "none" else gpus,
        "container": name,
        "executable": docker["executable"],
        "config": config_path.name,
    }


def run_training(
    job_dir: str,
    wait: bool = False,
    timeout: int = 1800,
    runner: Runner = "auto",
    docker_gpus: str = "all",
    image: str | None = None,
) -> dict:
    """Start a scaffolded Route D job. Never called implicitly by the advisor.

    ``runner``: ``native`` runs train.py with this interpreter, ``docker``
    runs it inside the PhysicsNeMo image, ``auto`` prefers the native stack
    and falls back to Docker when that stack is incomplete and the image is
    already present locally; ``auto`` never pulls the image, ``docker`` may.
    ``docker_gpus`` is passed to ``docker run --gpus`` verbatim (``all``,
    ``0``, ``device=0,1``) or ``none`` for CPU-only.
    ``image`` overrides the PhysicsNeMo container image; ``CAE_DOCKER_IMAGE``
    is the environment equivalent, and both fall back to the default image.
    """
    if timeout < 1:
        return _error("timeout must be at least 1 second")
    if runner not in ("auto", "native", "docker"):
        return _error(f"unknown runner {runner!r}; use auto, native or docker")
    gpus = str(docker_gpus or "").strip()
    if not gpus:
        return _error("docker_gpus must not be empty; use 'none' for CPU only")
    requested_image, image_source = cae_docker.resolve_image(image)
    try:
        path, job = _read_job(job_dir)
    except ValueError as exc:
        return _error(str(exc))
    status = str(job.get("status"))
    restarted_stale = False
    if status == "running":
        pid = int(job.get("pid") or 0)
        if pid and _pid_alive(pid, job.get("pid_create_time")):
            return _error(f"training is already running (pid {pid})")
        # The old process is gone: close that attempt and start a new one
        # instead of making the caller invoke run_training a second time.
        path, job = _finalize(path, job, None)
        restarted_stale = True
    elif status in ("completed", "not_deployable"):
        return _status_payload(
            path,
            job,
            note=(
                "training already finished; to rerun, copy the job directory, "
                "or set status to \"failed\" in job.json and delete result.json, "
                "then call run_training again"
            ),
        )
    if not job.get("executable"):
        return _error(
            "job has no training entrypoint; call scaffold_training again "
            "with training_entrypoint"
        )
    config_path = path / "config.json"
    if not config_path.is_file():
        return _error(f"config.json not found: {config_path}")
    notes: list[str] = []
    try:
        config = _read_json(config_path, "config.json")
    except ValueError as exc:
        return _error(str(exc))
    configured_dir = str(config.get("job_dir") or "").strip()
    if configured_dir:
        configured_path = Path(configured_dir).expanduser()
        if not configured_path.is_absolute():
            configured_path = path / configured_path
        if configured_path.resolve() != path:
            notes.append(
                f"config.json job_dir pointed at {configured_path.resolve()}; "
                "the launched directory was used"
            )
    # Runners written by earlier versions do not accept --job-dir.  train.py
    # is the generated launcher (custom logic belongs in the entrypoint), so a
    # copied or upgraded job is brought onto the current runner.
    runner_path = path / "train.py"
    try:
        runner_text = (
            runner_path.read_text(encoding="utf-8-sig") if runner_path.is_file() else ""
        )
    except OSError as exc:
        return _error(f"cannot read train.py: {exc}")
    if runner_text.strip() != TRAIN_RUNNER.strip():
        runner_path.write_text(TRAIN_RUNNER, encoding="utf8")
        notes.append("train.py was regenerated from the current runner")
    # A stale result must never make a failed retry look completed.
    (path / RESULT_FILE).unlink(missing_ok=True)

    mode, docker, runner_note = _select_runner(runner, requested_image)
    if runner == "docker" and mode != "docker":
        return _docker_runner_error(docker or {})
    if runner_note:
        notes.append(runner_note)
    runner_info: dict[str, Any] = {"mode": mode}
    if mode == "docker":
        if docker is None or docker.get("status") != "ok":
            return _docker_runner_error(docker or {})
        try:
            command, runner_info = _docker_command(
                path, config, job, docker, gpus, requested_image
            )
        except ValueError as exc:
            return _error(str(exc))
        runner_info["image_source"] = image_source
    else:
        command = [
            sys.executable, str(runner_path), "--config", str(config_path),
            "--job-dir", str(path),
        ]
    log_path = path / LOG_FILE
    if sys.platform == "win32":
        group = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        detached = getattr(subprocess, "DETACHED_PROCESS", 0)
        breakaway = getattr(subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0)
        attempts = [
            ("detached_breakaway", group | detached | breakaway),
            ("detached", group | detached),
            ("process_group", group),
        ]
    else:
        attempts = [("new_session", 0)]
    proc = None
    popen_kwargs: dict[str, Any] = {}
    detach_mode = ""
    detach_error = ""
    for detach_mode, flags in attempts:
        popen_kwargs = {
            "cwd": str(path),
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
        return _error(f"could not start training process: {detach_error}")
    popen_kwargs["stdout"].close()
    job.update({
        "status": "running",
        "pid": proc.pid,
        "pid_create_time": _process_create_time(proc.pid),
        "attempt": int(job.get("attempt") or 0) + 1,
        "started_at": _now(),
        "finished_at": None,
        "returncode": None,
        "log": LOG_FILE,
        "train_command": command,
        "runner": runner_info,
        "detach": {
            "mode": detach_mode,
            "survives_agent_exit": (
                detach_mode != "process_group"
                if sys.platform == "win32" else True
            ),
        },
    })
    _write_job(path / JOB_FILE, job)
    if restarted_stale:
        notes.append("previous process was gone; restarted")
    restart_note = "; ".join(notes)
    if not wait:
        return _status_payload(path, job, note=restart_note)
    try:
        returncode = proc.wait(timeout=int(timeout))
    except subprocess.TimeoutExpired:
        return _status_payload(
            path, job,
            note=f"still running after {timeout}s" + (
                f"; {restart_note}" if restart_note else ""
            ),
        )
    path, job = _finalize(path, job, returncode)
    return _status_payload(path, job, note=restart_note)


def job_status(
    job_dir: str,
    tail_lines: int = 40,
    response_format: Literal["compact", "report"] = "compact",
) -> dict:
    """Report job state, process liveness, log tail and result summary."""
    try:
        path, job = _read_job(job_dir)
    except ValueError as exc:
        return _error(str(exc))
    if str(job.get("status")) == "running":
        pid = int(job.get("pid") or 0)
        if not pid or not _pid_alive(pid, job.get("pid_create_time")):
            path, job = _finalize(path, job, None)
    payload = _status_payload(path, job)
    payload["log_tail"] = _tail(
        path / str(job.get("log") or LOG_FILE), tail_lines
    )
    result = dict(job.get("result") or {})
    if response_format == "report":
        payload["job"] = job
        payload["result"] = result
    else:
        payload["result"] = {
            key: result.get(key)
            for key in ("status", "deployable", "architecture", "error")
            if result.get(key) is not None
        }
    return payload


def _import_native(
    path: Path, output_path: Path, timeout: int
) -> tuple[int, dict, str]:
    """Run the importer with the server interpreter."""
    script = scripts_dir() / "import_neural_operator.py"
    with tempfile.TemporaryDirectory(prefix="cae_import_") as temp_dir:
        result_json = Path(temp_dir) / "result.json"
        returncode, stdout, stderr = cae_runtime.cae_runtime_run(
            [
                sys.executable, str(script),
                "--job-dir", str(path),
                "--output-dir", str(output_path),
                "--json-out", str(result_json),
            ],
            timeout=timeout,
        )
        try:
            structured = read_result(result_json)
        except Exception:
            structured = {}
    return returncode, structured, cae_runtime.combine_output(stdout, stderr)


def _import_container(
    path: Path, job: dict, output_path: Path, docker: dict, timeout: int
) -> tuple[int, dict, str]:
    """Run the importer inside the PhysicsNeMo image that trained the job."""
    output_path.mkdir(parents=True, exist_ok=True)
    marker = output_path / ".import.result.json"
    marker.unlink(missing_ok=True)
    runner = dict(job.get("runner") or {})
    image = str(
        runner.get("image") or docker.get("recommended_image")
        or cae_docker.DEFAULT_IMAGE
    )
    argv = cae_docker.run_argv(
        str(docker["executable"]), image,
        [
            (str(path), cae_docker.CONTAINER_WORK, "rw"),
            (str(scripts_dir()), cae_docker.CONTAINER_SCRIPTS, "ro"),
            (str(output_path), cae_docker.CONTAINER_OUTPUT, "rw"),
        ],
        cae_docker.CONTAINER_WORK,
        cae_docker.container_name(path, int(job.get("attempt") or 0)),
        "none",
        {"PYTHONUNBUFFERED": "1"},
        [
            "python", f"{cae_docker.CONTAINER_SCRIPTS}/import_neural_operator.py",
            "--job-dir", cae_docker.CONTAINER_WORK,
            "--output-dir", cae_docker.CONTAINER_OUTPUT,
            "--json-out", f"{cae_docker.CONTAINER_OUTPUT}/.import.result.json",
        ],
    )
    returncode, stdout, stderr = cae_runtime.cae_runtime_run(argv, timeout=timeout)
    try:
        structured = read_result(marker)
    except Exception:
        structured = {}
    marker.unlink(missing_ok=True)
    return returncode, structured, cae_runtime.combine_output(stdout, stderr)


def import_fit_result(
    job_dir: str,
    output: str,
    timeout: int = 600,
    response_format: Literal["compact", "report"] = "compact",
) -> dict:
    """Import a finished job into a portable neural_operator package.

    A job that trained inside Docker imports inside the same image (the
    checkpoint needs that torch/PhysicsNeMo build); a native job imports
    with the server interpreter.
    """
    try:
        path, job = _read_job(job_dir)
    except ValueError as exc:
        return _error(str(exc))
    status = str(job.get("status"))
    if status not in ("completed", "not_deployable"):
        return _error(
            f"cannot import a job with status {status!r}; run training first"
        )
    if not str(output).strip():
        return _error("output must name an explicit package directory")
    if timeout < 1:
        return _error("timeout must be at least 1 second")
    output_path = Path(output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    docker = (
        cae_docker.docker_status()
        if (job.get("runner") or {}).get("mode") == "docker" else None
    )
    if (
        docker is not None and docker["status"] != "ok"
        and not cae_runtime.route_feasibility().get("D", {}).get("feasible_native")
    ):
        return _error(
            "this job trained in Docker, so importing needs the PhysicsNeMo "
            "image; Docker is not usable here ("
            + (docker.get("error") or "docker CLI not found on PATH")
            + ") and the native PhysicsNeMo stack is missing",
            docker={
                "status": docker["status"],
                "install_hint": docker.get("install_hint"),
            },
        )
    if docker is not None and docker["status"] == "ok":
        in_container = True
        returncode, structured, diagnostic = _import_container(
            path, job, output_path, docker, timeout
        )
    else:
        in_container = False
        returncode, structured, diagnostic = _import_native(
            path, output_path, timeout
        )
    payload: dict[str, Any] = dict(structured)
    payload.update({
        "returncode": returncode,
        "job_dir": str(path),
        "output_dir": str(output_path),
    })
    job_result = dict(job.get("result") or {})
    if job_result.get("deployable") is not None:
        payload["deployable"] = job_result.get("deployable")
    if returncode != 0 or not structured:
        payload["status"] = "error"
        payload["error_tail"] = diagnostic[-4000:]
    if response_format == "report":
        payload["report_tail"] = diagnostic[-4000:]
    else:
        payload.pop("validation", None)
    if payload.get("status") in ("ok", "not_deployable"):
        job["imported_to"] = str(output_path)
        job["imported_at"] = _now()
        _write_job(path / JOB_FILE, job)
        payload["imported_to"] = str(output_path)
        if in_container:
            payload["note"] = (
                "imported inside image "
                + str((job.get("runner") or {}).get("image"))
                + "; on Linux the package files are owned by root unless the "
                "image runs as your uid"
            )
    return payload


def _kill_container(runner: dict) -> str:
    """``docker kill`` the job container; returns a note for the caller."""
    exe = runner.get("executable") or cae_docker.docker_executable()
    name = str(runner.get("container") or "")
    if not exe or not name:
        return "container name unknown; only the docker CLI process was signalled"
    try:
        proc = subprocess.run(
            cae_docker.kill_argv(str(exe), name),
            capture_output=True, timeout=_TASKKILL_TIMEOUT,
            text=True, encoding="utf-8", errors="replace",
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"docker kill {name} failed: {exc}"
    if proc.returncode == 0:
        return f"container {name} killed"
    detail = (proc.stderr or proc.stdout).strip()[-200:]
    return f"docker kill {name} returned {proc.returncode}: {detail or 'no output'}"


def cancel_training(
    job_dir: str, timeout: int = 10, force: bool = False,
) -> dict:
    """Stop a running job; exited jobs are finalized instead.

    ``force=True`` is required when ``pid_create_time`` is unknown, because
    without it a recycled pid cannot be distinguished from the job process.
    A Docker job is stopped by container name first; the CLI pid is only
    signalled when its identity is known (or ``force=True``).
    """
    if timeout < 1:
        return _error("timeout must be at least 1 second")
    try:
        path, job = _read_job(job_dir)
    except ValueError as exc:
        return _error(str(exc))
    if str(job.get("status")) != "running":
        return _status_payload(path, job, note="job is not running")
    pid = int(job.get("pid") or 0)
    create_time = job.get("pid_create_time")
    if pid and _pid_alive(pid, create_time):
        runner = dict(job.get("runner") or {})
        container_job = runner.get("mode") == "docker"
        if not _identity_known(create_time) and not force and not container_job:
            return _error(
                "refusing to cancel: pid_create_time is unknown for this "
                "job, so the pid cannot be verified; retry with force=True "
                "if you accept the risk of killing a recycled pid"
            )
        notes: list[str] = []
        if container_job:
            notes.append(_kill_container(runner))
        if _identity_known(create_time) or force:
            _terminate_process(pid, int(timeout))
        else:
            notes.append(
                "docker CLI pid not signalled (pid_create_time unknown); "
                "retry with force=True if it lingers"
            )
        if _pid_alive(pid, create_time):
            notes.append("process did not stop within the timeout")
            return _status_payload(
                path, job, note="; ".join(notes)
            )
        job["status"] = "cancelled"
        job["finished_at"] = _now()
        job["cancelled_at"] = job["finished_at"]
        job["result"] = {
            "status": "cancelled",
            "deployable": None,
            "architecture": None,
            "error": None,
        }
        _write_job(path / JOB_FILE, job)
        return _status_payload(
            path, job, note="; ".join(notes) if notes else ""
        )
    path, job = _finalize(path, job, None)
    return _status_payload(path, job, note="process already exited")


__all__ = [
    "ARCHITECTURE_GUIDANCE",
    "Architecture",
    "Runner",
    "SCHEMA_VERSION",
    "cancel_training",
    "import_fit_result",
    "job_status",
    "run_training",
    "scaffold_training",
]
