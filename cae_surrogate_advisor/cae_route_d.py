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
The detached-process mechanics live in ``cae_jobs`` and are shared with the
Route F fit jobs; ``job.json`` records the ``kind`` (``route_d_training``
here), the creation mode that was actually used and whether the child
survives agent exit.

Execution mode
--------------
``run_training(runner=...)`` picks where ``train.py`` runs: natively with the
server interpreter, or inside the PhysicsNeMo container image through the
local Docker daemon.  NVIDIA distributes PhysicsNeMo as a container image,
so Docker is the official Route D path: ``auto`` runs in the PhysicsNeMo
image and never pulls one behind the caller's back (a missing image or
daemon is an error naming the pull command, not a silent native fallback).
``runner="docker"`` is the explicit pull path; ``runner="native"`` is an
explicit development escape hatch.  Docker jobs mount the job directory at
``/work`` and the data directory read-only at ``/data``; the pid in job.json
is the Docker CLI, and ``cancel_training`` stops the container by name first.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Literal

from . import cae_docker, cae_runtime
from .cae_jobs import (
    JOB_FILE,
    RESULT_FILE,
    ROUTE_D_KIND,
    SCHEMA_VERSION,
    TASKKILL_TIMEOUT,
    _error,
    _finalize,
    _identity_known,
    _now,
    _pid_alive,
    _process_create_time,
    _read_job,
    _read_json,
    _spawn_detached,
    _status_payload,
    _tail,
    _terminate_process,
    _write_job,
    job_kind,
)
from .cae_runtime import scripts_dir
from .scripts.result_contract import read_result
from .scripts.route_fits._dataset import parse_params

LOG_FILE = "train.log"

Runner = Literal["auto", "native", "docker"]

ARCHITECTURE_GUIDANCE: dict[str, str] = {
    "mgn": (
        "MeshGraphNets-style local message passing over a mesh or k-NN point "
        "graph; for unstructured near-field stress and wall quantities. No "
        "built-in trainer: adapt the official PhysicsNeMo example (for "
        "geometry-varying samples rebuild the graph per sample) into "
        "training_entrypoint."
    ),
    "transolver": (
        "Global attention for long-range coupling and integrated loads. No "
        "built-in trainer: adapt the official example into training_entrypoint."
    ),
    "bsms_mgn": (
        "Multiscale message passing when local and global features both matter. "
        "No built-in trainer: adapt the official example into training_entrypoint."
    ),
    "fno": (
        "Fourier neural operator for data on regular grids. No built-in "
        "trainer: adapt the official example into training_entrypoint."
    ),
    "domino": (
        "Decomposition-based geometry-varying surface fields (CRM/DoMINO "
        "style). No built-in trainer: adapt the official example into "
        "training_entrypoint."
    ),
    "geotransolver": (
        "GeoTransolver for rotor / compressor blade fields; experimental "
        "upstream API - flag the training risk before adapting the example."
    ),
    "custom": (
        "A project-specific PhysicsNeMo model; provide the training entrypoint "
        "and let the advisor orchestrate the job and verify the delivery "
        "contract."
    ),
}


def architecture_guidance(name: str) -> str:
    """Guidance for a confirmed model family; unknown labels stay generic."""
    key = str(name or "").strip().lower()
    return ARCHITECTURE_GUIDANCE.get(
        key,
        "PhysicsNeMo model family selected through physicsnemo-discover and "
        "confirmed by the user; adapt the official example into "
        "training_entrypoint. The advisor owns the job and delivery contract "
        "only.",
    )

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
(runner="auto" | "docker" | "native").  Docker is the official PhysicsNeMo
path: auto runs in the PhysicsNeMo image and never pulls; runner="docker"
may pull; runner="native" is an explicit development fallback.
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
      "architecture": "mgn",
      "training_entrypoint": "my_entry.py",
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
    architecture: str = "custom",
    training_entrypoint: str = "",
    params: str = "",
    response_format: Literal["compact", "report"] = "compact",
    precheck_timeout: int = 900,
) -> dict:
    """Write a self-contained Route D job directory; never starts training.

    Route D ships no built-in trainer: ``architecture`` records the model
    family the user confirmed (from ``physicsnemo-discover`` candidates) and
    ``training_entrypoint`` is the adapted PhysicsNeMo example (a Python file
    or ``module:func``) that trains and writes the delivery contract.
    ``precheck_timeout`` bounds the ``time_index="all"`` sample scan (seconds).
    """
    if precheck_timeout < 1:
        return _error("precheck_timeout must be at least 1 second")
    architecture = str(architecture or "").strip() or "custom"
    if architecture.lower() == "auto":
        return _error(
            "architecture='auto' is not a model choice; run plan_training "
            "and physicsnemo-discover, confirm a model family with the user, "
            "then pass architecture=<family> (or 'custom') with "
            "training_entrypoint"
        )
    if len(architecture) > 80 or any(ord(ch) < 32 for ch in architecture):
        return _error("architecture must be a short printable model-family label")
    if not str(data_dir).strip():
        return _error("data_dir must not be empty")
    data_root = Path(data_dir).expanduser()
    if not data_root.exists():
        return _error(f"data_dir not found: {data_root}")
    data_root = data_root.resolve()
    if not str(output).strip():
        return _error("output must name an explicit job directory")
    if not str(training_entrypoint).strip():
        return _error(
            "training_entrypoint is required: Route D ships no built-in "
            "trainer; adapt the confirmed PhysicsNeMo example into a Python "
            "file or module:func and pass it here"
        )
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
        "torch>=2.0\nnumpy>=1.24\n"
        "# The official PhysicsNeMo Docker image provides physicsnemo, torch\n"
        "# and the GNN extras. For the explicit native fallback add\n"
        "# nvidia-physicsnemo>=2.0, warp-lang<1.13, torch-geometric and\n"
        "# torch-scatter (PyG wheel index matching the installed torch).\n",
        encoding="utf8",
    )
    (job_dir / "README.md").write_text(JOB_README, encoding="utf8")
    train_command = [
        sys.executable, str(job_dir / "train.py"),
        "--config", str(config_path), "--job-dir", str(job_dir),
    ]
    job = {
        "schema_version": SCHEMA_VERSION,
        "kind": ROUTE_D_KIND,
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
        "architecture_guidance": architecture_guidance(architecture),
        "training_entrypoint": entrypoint,
        "params": parsed,
        "train_command": train_command,
        "executable": True,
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
    if response_format == "report":
        payload["config"] = config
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


def _docker_required_error(status: dict, note: str) -> dict:
    details = {
        key: status[key]
        for key in ("status", "executable", "install_hint")
        if status.get(key) is not None
    }
    if status.get("error"):
        details["error"] = status["error"]
    return _error(
        note or "Route D runs in the PhysicsNeMo Docker image; Docker is not ready",
        docker=details,
    )


def _select_runner(
    runner: str, image: str | None = None
) -> tuple[str, dict | None, str]:
    """Resolve ``runner``; Docker is the official Route D execution path.

    Returns ``(mode, docker_status_or_None, note)``.  ``auto`` runs in the
    PhysicsNeMo image when the daemon answers and the image is already
    local; it never pulls and never falls back to native silently.  A
    reachable daemon without the image, or an unusable daemon, returns an
    empty mode with a note naming the pull command / install hint.
    ``runner="docker"`` is the explicit pull-and-run path; ``runner="native"``
    is an explicit development fallback.
    """
    if runner == "native":
        return "native", None, (
            "native execution is an explicit development fallback; NVIDIA "
            "distributes PhysicsNeMo as the Docker image "
            f"{cae_docker.DEFAULT_IMAGE}"
        )
    docker = cae_docker.docker_status()
    if runner == "docker":
        return ("docker", docker, "") if docker["status"] == "ok" else ("", docker, "")
    image = str(image or docker.get("recommended_image") or cae_docker.DEFAULT_IMAGE)
    if docker["status"] != "ok":
        detail = docker.get("error") or "docker CLI not found on PATH"
        return "", docker, (
            f"Route D runs in the PhysicsNeMo Docker image {image} (official "
            f"path), but Docker is not usable ({detail}); install/start "
            "Docker, or pass runner='native' explicitly as a development "
            "fallback"
        )
    present = image in (docker.get("physicsnemo_images") or [])
    if present:
        return "docker", docker, f"running inside Docker image {image}"
    return (
        "", docker,
        f"Docker is reachable but image {image} is not pulled; runner='auto' "
        "never pulls a multi-GB image - run "
        f"\"{cae_docker.image_pull_command(image)}\" and retry, or pass "
        "runner='docker' to pull as part of the job",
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

    ``runner``: ``auto`` runs inside the official PhysicsNeMo Docker image
    and never pulls; ``docker`` runs inside that image and may pull;
    ``native`` is an explicit development fallback using this interpreter.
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
    if job_kind(job) != ROUTE_D_KIND:
        return _error(
            "this is not a Route D training job; Route F fit jobs are "
            "started with fit_surrogate(route=\"F\", wait=False, output=<dir>) "
            "and read back with job_status"
        )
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
    if runner == "auto" and mode != "docker":
        return _docker_required_error(docker or {}, runner_note)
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
    proc, detach, detach_error = _spawn_detached(path, command, log_path)
    if proc is None:
        return _error(f"could not start training process: {detach_error}")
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
        "detach": detach,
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
    kind = job_kind(job)
    payload = _status_payload(path, job)
    payload["log_tail"] = _tail(
        path / str(job.get("log") or LOG_FILE), tail_lines
    )
    result = dict(job.get("result") or {})
    if kind != ROUTE_D_KIND:
        from . import cae_fit_jobs

        payload["fit"] = cae_fit_jobs.fit_summary(path, response_format)
        fit_progress = (payload["fit"] or {}).get("progress")
        if fit_progress and "progress" not in payload:
            payload["progress"] = fit_progress
    if response_format == "report":
        payload["job"] = job
        payload["result"] = result
    else:
        keys = (
            ("status", "deployable", "architecture", "error")
            if kind == ROUTE_D_KIND
            else ("status", "deployable", "package_dir", "fit_dir", "error")
        )
        payload["result"] = {
            key: result.get(key)
            for key in keys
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
    if job_kind(job) != ROUTE_D_KIND:
        return _error(
            "import_fit_result exports Route D checkpoints; this is a Route F "
            "fit job whose package was written by the fit itself - read "
            "job_status(...).fit.package_dir instead"
        )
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
            capture_output=True, timeout=TASKKILL_TIMEOUT,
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
        result: dict[str, Any] = {
            "status": "cancelled",
            "deployable": None,
            "error": None,
        }
        if job_kind(job) == ROUTE_D_KIND:
            result["architecture"] = None
        else:
            result["package_dir"] = None
            result["fit_dir"] = None
        job["result"] = result
        _write_job(path / JOB_FILE, job)
        return _status_payload(
            path, job, note="; ".join(notes) if notes else ""
        )
    path, job = _finalize(path, job, None)
    return _status_payload(path, job, note="process already exited")


__all__ = [
    "ARCHITECTURE_GUIDANCE",
    "Runner",
    "SCHEMA_VERSION",
    "architecture_guidance",
    "cancel_training",
    "import_fit_result",
    "job_status",
    "run_training",
    "scaffold_training",
]
