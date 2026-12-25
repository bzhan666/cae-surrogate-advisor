"""Runtime dependencies, library availability and subprocess helpers."""
from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
from pathlib import Path

from . import cae_docker
from .cae_route_specs import (
    ROUTE_ALTERNATIVE_PACKAGES,
    ROUTE_PRIMARY_PACKAGES,
    ROUTE_REQUIREMENTS,
    ROUTE_SPECS,
)

try:
    from mcp.server.fastmcp.exceptions import ToolError
except ImportError:
    try:
        from mcp.server.mcpserver.exceptions import ToolError
    except ImportError:
        ToolError = None


LIBRARY_SPECS = {
    "numpy": {
        "module": "numpy", "install": "pip install numpy",
        "role": "core (always required)",
    },
    "scipy": {
        "module": "scipy", "install": "pip install scipy",
        "role": "core (KDTree for geometry-varying G1)",
    },
    "pyvista": {
        "module": "pyvista", "install": "pip install pyvista",
        "role": "mesh reading for VTU/VTP/CGNS",
    },
    "EZyRB": {
        "module": "ezyrb", "install": "pip install ezyrb",
        "role": "Route B: POD + RBF/Kriging/MLP",
    },
    "pyMOR": {
        "module": "pymor", "install": "pip install pymor",
        "role": "Route F: projection ROM",
    },
    "PyDMD": {
        "module": "pydmd", "install": "pip install pydmd",
        "role": "Route C: DMD / Koopman family",
    },
    "OpenTURNS": {
        "module": "openturns", "install": "pip install openturns",
        "role": "Route B UQ: KL decomposition and PCE",
    },
    "SMT": {
        "module": "smt", "install": "pip install smt",
        "role": "Route E: kriging/RBF/PCE scalar surrogates",
    },
    "modred": {
        "module": "modred", "install": "pip install modred",
        "role": "Route F alternative",
    },
    "torch": {
        "module": "torch", "install": "pip install torch",
        "role": "Route D: neural operator runtime",
    },
    "PhysicsNeMo": {
        "module": "physicsnemo", "install": "pip install nvidia-physicsnemo",
        "role": "Route D: FNO/MGN/BSMS/Transolver neural operators",
    },
    "scikit-learn": {
        "module": "sklearn", "install": "pip install scikit-learn",
        "role": "Route E alternative: GPR and scalar regressors",
    },
    "pandas": {
        "module": "pandas", "install": "pip install pandas",
        "role": "Dynamic ROM CSV reader",
    },
    "XGBoost": {
        "module": "xgboost", "install": "pip install xgboost",
        "role": "Route E alternative: gradient-boosted scalar surrogate",
    },
    "tensorflow": {
        "module": "tensorflow", "install": "pip install tensorflow",
        "role": "TFRecord adapter",
    },
    "lasso-python": {
        "module": "lasso", "install": "pip install lasso-python",
        "role": "LS-DYNA d3plot adapter",
    },
    "mcp": {
        "module": "mcp", "install": "pip install mcp",
        "role": "this MCP server",
    },
}


def installed(package: str) -> bool:
    spec = LIBRARY_SPECS[package]
    try:
        return importlib.util.find_spec(spec["module"]) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def library_status() -> dict:
    out = {}
    for package, spec in LIBRARY_SPECS.items():
        out[package] = {
            "installed": installed(package),
            "module": spec["module"],
            "install": spec["install"],
            "role": spec["role"],
        }
    return out


def scripts_dir() -> Path:
    """Locate the bundled executable-script package."""
    return Path(__file__).resolve().parent / "scripts"


def cae_runtime_run(
    args: list[str], timeout: int | None = 3600,
) -> tuple[int, str, str]:
    """Run a local process and return (returncode, stdout, stderr).

    ``timeout=None`` waits without a limit (detached fit jobs).
    """
    try:
        proc = subprocess.run(
            args,
            capture_output=True,
            text=True,
            timeout=timeout,
            encoding="utf-8",
            errors="replace",
        )
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout or ""
        stderr = exc.stderr or ""
        if isinstance(stdout, bytes):
            stdout = stdout.decode("utf-8", errors="replace")
        if isinstance(stderr, bytes):
            stderr = stderr.decode("utf-8", errors="replace")
        return 124, stdout, f"{stderr}\nERROR: command timed out after {timeout}s"
    except OSError as exc:
        return 127, "", f"ERROR: could not start analysis process: {exc}"
    return proc.returncode, proc.stdout, proc.stderr


def compact(data: dict) -> dict:
    """Remove None values from a dict for compact output."""
    return {key: value for key, value in data.items() if value is not None}


def validate_export_formats(value: str) -> str:
    """Normalize a comma-separated export-format list."""
    items = [item.strip().lower() for item in value.split(",") if item.strip()]
    if not items:
        raise ValueError("export_formats must name at least one format")
    supported = {"onnx", "torch", "fmu"}
    unknown = sorted(set(items) - supported)
    if unknown:
        raise ValueError(
            f"unsupported export format(s): {', '.join(unknown)}; "
            f"supported: {', '.join(sorted(supported))}"
        )
    return ",".join(dict.fromkeys(items))


def compact_exports(exports: dict) -> dict:
    """Drop per-request validation rows from export summaries."""
    summary: dict = {}
    for name, entry in (exports or {}).items():
        if not isinstance(entry, dict):
            summary[name] = entry
            continue
        item = {key: value for key, value in entry.items() if key != "validation"}
        validation = entry.get("validation")
        if isinstance(validation, dict):
            item["validation"] = {
                key: value for key, value in validation.items() if key != "rows"
            }
        summary[name] = item
    return summary


def combine_output(stdout: str, stderr: str) -> str:
    """Join non-empty stdout and stderr while preserving stream boundaries."""
    parts = [part.rstrip() for part in (stdout, stderr) if part and part.strip()]
    return "\n".join(parts)


_MISSING_MODULE_RE = re.compile(r"No module named '([^']+)'")
_MODULE_TO_PACKAGE = {
    "torch": "torch",
    "ezyrb": "EZyRB",
    "pydmd": "PyDMD",
    "smt": "SMT",
    "pymor": "pyMOR",
    "sklearn": "scikit-learn",
    "pandas": "pandas",
    "scipy": "scipy",
    "numpy": "numpy",
    "onnx": "onnx",
    "onnxruntime": "onnxruntime",
    "physicsnemo": "PhysicsNeMo",
}


def missing_from_diagnostic(text: str) -> list[str]:
    """Map ``ModuleNotFoundError`` output to package names.

    ``find_spec`` only proves that a top-level module exists; a package such
    as EZyRB can still fail at import time because one of its own hard
    dependencies is missing.  This turns the resulting traceback into the
    same structured ``missing_libraries`` answer the pre-flight check gives.
    """
    names: list[str] = []
    for module in _MISSING_MODULE_RE.findall(text or ""):
        package = _MODULE_TO_PACKAGE.get(module.split(".", 1)[0])
        if package and package not in names:
            names.append(package)
    return names


def cae_runtime_validation_error(message: str, **details) -> dict:
    """Reject invalid MCP input with the SDK's tool-error channel."""
    payload = {"error": message, **details}
    if ToolError is not None:
        raise ToolError(json.dumps(payload, allow_nan=False))
    return payload


def route_feasibility(refresh_docker: bool = False) -> dict:
    """Which routes are possible given installed libraries (and Docker).

    A route with a container image is ``feasible`` when its native stack is
    installed *or* the docker daemon is reachable.  ``feasible_native`` and
    ``feasible_via_docker`` split that answer.  ``execution_mode`` names the
    mode ``run_training(runner="auto")`` would run successfully: ``native``
    when the stack is complete, ``docker`` when the daemon answers and the
    image is already local, otherwise ``None`` (``auto`` then starts natively
    without pulling; ``runner="docker"`` is the explicit pull-and-run path).
    """
    docker = cae_docker.docker_status(refresh=refresh_docker)
    out = {}
    for route, req in ROUTE_REQUIREMENTS.items():
        spec = ROUTE_SPECS[route]
        min_ok = all(installed(lib) for lib in req["min"])
        opt_ok = all(installed(lib) for lib in req["optimal"])
        missing = [lib for lib in req["min"] if not installed(lib)]
        primary_packages = ROUTE_PRIMARY_PACKAGES[route]
        primary_missing = [
            package for package in primary_packages if not installed(package)
        ]
        entry: dict = {
            "feasible": min_ok,
            "optimal": opt_ok,
            "missing_min": missing,
            "install_commands": [
                LIBRARY_SPECS[name]["install"] for name in missing
            ],
            "primary_packages": primary_packages,
            "primary_installed": not primary_missing,
            "primary_missing": primary_missing,
            "primary_install_commands": [
                LIBRARY_SPECS[name]["install"] for name in primary_missing
            ],
            "alternatives": ROUTE_ALTERNATIVE_PACKAGES[route],
        }
        if spec.docker_needed:
            # CAE_DOCKER_IMAGE overrides the route's default (N5): a machine
            # with a second PhysicsNeMo image, e.g. the norne build, can
            # point every Route D docker decision at it without code changes.
            image = (
                os.environ.get("CAE_DOCKER_IMAGE") or spec.docker_image
                or cae_docker.DEFAULT_IMAGE
            )
            via_docker = docker["status"] == "ok"
            image_present = image in docker.get("physicsnemo_images", [])
            entry.update({
                "feasible_native": min_ok,
                "feasible_via_docker": via_docker,
                "feasible": min_ok or via_docker,
                "execution_mode": (
                    "native" if min_ok
                    else "docker" if via_docker and image_present
                    else None
                ),
                "docker": {
                    "status": docker["status"],
                    "image": image,
                    "image_present": image_present,
                    "pull_command": cae_docker.image_pull_command(image),
                    "error": docker.get("error"),
                    "install_hint": docker.get("install_hint"),
                },
            })
        out[route] = entry
    return out
