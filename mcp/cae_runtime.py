"""Runtime dependencies, library availability and subprocess helpers."""
from __future__ import annotations

import importlib.util
import json
import subprocess
from pathlib import Path
from typing import Any

from .cae_route_specs import (
    ROUTE_ALTERNATIVE_PACKAGES,
    ROUTE_PRIMARY_PACKAGES,
    ROUTE_REQUIREMENTS,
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
        "role": "Ansys Dynamic ROM CSV reader",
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
    """Locate bundled script resources in repository and installed layouts."""
    package_dir = Path(__file__).resolve().parent
    candidates = [package_dir.parent / "scripts", package_dir / "scripts"]
    return next((path for path in candidates if path.is_dir()), candidates[0])


def cae_runtime_run(args: list[str], timeout: int = 3600) -> tuple[int, str, str]:
    """Run a local process and return (returncode, stdout, stderr)."""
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


def combine_output(stdout: str, stderr: str) -> str:
    """Join non-empty stdout and stderr while preserving stream boundaries."""
    parts = [part.rstrip() for part in (stdout, stderr) if part and part.strip()]
    return "\n".join(parts)


def read_result(path: str | Path) -> dict[str, Any]:
    """Read and minimally validate one shared JSON result file."""
    result_path = Path(path).expanduser().resolve()
    value = json.loads(result_path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict) or "schema_version" not in value:
        raise ValueError(f"invalid result contract file: {result_path}")
    return value


def cae_runtime_validation_error(message: str, **details) -> dict:
    """Reject invalid MCP input with the SDK's tool-error channel."""
    payload = {"error": message, **details}
    if ToolError is not None:
        raise ToolError(json.dumps(payload, allow_nan=False))
    return payload


def route_feasibility() -> dict:
    """Which routes are possible given installed libraries."""
    out = {}
    for route, req in ROUTE_REQUIREMENTS.items():
        min_ok = all(installed(lib) for lib in req["min"])
        opt_ok = all(installed(lib) for lib in req["optimal"])
        missing = [lib for lib in req["min"] if not installed(lib)]
        primary_packages = ROUTE_PRIMARY_PACKAGES[route]
        primary_missing = [
            package for package in primary_packages if not installed(package)
        ]
        out[route] = {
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
    return out
