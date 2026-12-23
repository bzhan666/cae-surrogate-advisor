"""Docker availability for Route D and the container command builders.

Route D is the only route that ships a container image.  This module answers
three questions without importing torch:

- is the ``docker`` CLI on PATH and is the daemon reachable?
- which PhysicsNeMo images are present locally?
- what does the ``docker run`` / ``docker kill`` command for a job look like?

The probe is cached for the lifetime of the process unless it failed: a
timeout or a daemon that was down is exactly the state worth re-probing.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Sequence

DEFAULT_IMAGE = "nvcr.io/nvidia/physicsnemo/physicsnemo:26.03"
CONTAINER_WORK = "/work"
CONTAINER_DATA = "/data"
CONTAINER_ENTRY = "/entry"
CONTAINER_SCRIPTS = "/advisor"
CONTAINER_OUTPUT = "/out"
PROBE_TIMEOUT = 20

_CACHE: dict[str, Any] = {}
_NAME_FORBIDDEN = re.compile(r"[^A-Za-z0-9_.-]")


def reset_cache() -> None:
    """Forget the probe result (tests, or after installing Docker)."""
    _CACHE.clear()


def docker_executable() -> str | None:
    """Full path of the docker CLI, or None.

    The resolved path is used as ``argv[0]`` so the job does not depend on
    how ``Popen`` searches PATH (Windows only resolves ``.exe`` there, which
    skips ``docker.cmd`` shims).
    """
    return shutil.which("docker")


def parse_images_output(text: str) -> list[str]:
    """Parse ``docker images --format {{.Repository}}:{{.Tag}}`` output."""
    names: list[str] = []
    for line in (text or "").splitlines():
        name = line.strip()
        if name and "<none>" not in name and name not in names:
            names.append(name)
    return names


def _run(args: list[str], timeout: int = PROBE_TIMEOUT) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(
            args, capture_output=True, text=True, timeout=timeout,
            encoding="utf-8", errors="replace",
        )
    except subprocess.TimeoutExpired:
        return 124, "", f"ERROR: docker command timed out after {timeout}s"
    except OSError as exc:
        return 127, "", f"ERROR: could not start docker: {exc}"
    return proc.returncode, proc.stdout, proc.stderr


def _base(exe: str | None) -> dict[str, Any]:
    image, _source = resolve_image()
    return {
        "status": "missing",
        "executable": exe,
        "daemon_reachable": False,
        "version": None,
        "physicsnemo_images": [],
        "image_count": 0,
        "recommended_image": image,
        "image_present": False,
        "pull_command": image_pull_command(image),
    }


def resolve_image(requested: str | None = None) -> tuple[str, str]:
    """Resolve which PhysicsNeMo image a job should run in.

    Precedence: the explicit ``image`` argument, then the
    ``CAE_DOCKER_IMAGE`` environment variable, then :data:`DEFAULT_IMAGE`.
    Returns ``(image, source)`` with ``source`` in ``parameter`` / ``env`` /
    ``default`` so the job record can say where the choice came from.
    """
    candidates = (
        (requested, "parameter"),
        (os.environ.get("CAE_DOCKER_IMAGE"), "env"),
    )
    for value, source in candidates:
        name = str(value or "").strip()
        if name:
            return name, source
    return DEFAULT_IMAGE, "default"


def image_pull_command(image: str) -> str:
    return f"docker pull {image}"


def docker_status(refresh: bool = False) -> dict[str, Any]:
    """Probe the docker CLI, daemon and local PhysicsNeMo images.

    ``status`` is ``ok`` (daemon answers), ``missing`` (no CLI on PATH) or
    ``error`` (CLI present but the daemon is down or the probe timed out).
    Only ``ok`` and ``missing`` are cached.
    """
    cached = _CACHE.get("value")
    if not refresh and isinstance(cached, dict):
        return cached
    exe = docker_executable()
    if not exe:
        status = _base(None)
        status["install_hint"] = (
            "install Docker Desktop / Docker Engine with the NVIDIA Container "
            "Toolkit to run Route D inside the PhysicsNeMo image"
        )
        _CACHE["value"] = status
        return status
    returncode, stdout, stderr = _run(
        [exe, "version", "--format", "{{.Server.Version}}"]
    )
    if returncode != 0 or not stdout.strip():
        status = _base(exe)
        status["status"] = "error"
        status["error"] = (
            (stderr or stdout).strip()[-600:]
            or f"docker version exited with {returncode}"
        )
        return status
    lines = [line.strip() for line in stdout.splitlines() if line.strip()]
    status = _base(exe)
    status["status"] = "ok"
    status["daemon_reachable"] = True
    status["version"] = lines[-1]
    image_rc, image_out, image_err = _run(
        [exe, "images", "--format", "{{.Repository}}:{{.Tag}}"]
    )
    if image_rc == 0:
        images = parse_images_output(image_out)
        status["image_count"] = len(images)
        status["physicsnemo_images"] = [
            name for name in images if "physicsnemo" in name.lower()
        ]
        status["image_present"] = status["recommended_image"] in images
    else:
        status["image_warning"] = (
            (image_err or image_out).strip()[-300:]
            or f"docker images exited with {image_rc}"
        )
    _CACHE["value"] = status
    return status


def compact_status(status: dict[str, Any]) -> dict[str, Any]:
    """The probe fields worth returning on every env_probe call."""
    keys = (
        "status", "version", "physicsnemo_images", "image_count",
        "recommended_image", "image_present", "pull_command", "error",
        "image_warning", "install_hint",
    )
    return {key: status[key] for key in keys if status.get(key) is not None}


def container_name(job_dir: Path, attempt: int) -> str:
    """A unique, DNS-safe container name derived from the job directory."""
    stem = _NAME_FORBIDDEN.sub("-", Path(job_dir).name).strip("-.") or "job"
    return f"cae-route-d-{stem[:40]}-{int(attempt)}-{int(time.time())}"


def run_argv(
    executable: str,
    image: str,
    mounts: Sequence[tuple[str | Path, str, str]],
    workdir: str,
    name: str,
    gpus: str,
    env: dict[str, str] | None,
    command: list[str],
) -> list[str]:
    """Build a ``docker run`` argument list (never a shell string).

    ``mounts`` are ``(host, container, mode)`` triples; ``gpus`` is passed to
    ``--gpus`` verbatim unless it is empty or ``none``.
    """
    argv = [executable, "run", "--rm", "--name", name]
    if gpus and gpus.strip().lower() != "none":
        argv += ["--gpus", gpus.strip()]
    argv.append("--ipc=host")
    for host, container, mode in mounts:
        argv += ["-v", f"{os.path.abspath(host)}:{container}:{mode}"]
    for key, value in sorted((env or {}).items()):
        argv += ["-e", f"{key}={value}"]
    argv += ["-w", workdir, image, *command]
    return argv


def kill_argv(executable: str, name: str) -> list[str]:
    return [executable, "kill", name]


__all__ = [
    "CONTAINER_DATA",
    "CONTAINER_ENTRY",
    "CONTAINER_OUTPUT",
    "CONTAINER_SCRIPTS",
    "CONTAINER_WORK",
    "DEFAULT_IMAGE",
    "compact_status",
    "container_name",
    "image_pull_command",
    "resolve_image",
    "docker_executable",
    "docker_status",
    "kill_argv",
    "parse_images_output",
    "reset_cache",
    "run_argv",
]
