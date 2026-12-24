"""Shared harness for the smoke-test suite.

The suite is split into per-area modules that each expose ``run(ctx)``.  This
module owns the process-wide setup that used to live in ``run_smoke_tests.py``:
repository paths, fixture construction, the check ledger and the optional
export acceptance helpers.
"""
from __future__ import annotations

import importlib
import importlib.util
import os
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if os.environ.get("CAE_SMOKE_TEST_INSTALLED") == "1":
    # Exercise the installed package: the checkout must stay off sys.path so
    # ``import cae_surrogate_advisor`` resolves to site-packages, and every
    # script path points at the installed copy.
    import cae_surrogate_advisor as _package  # noqa: E402

    SCRIPTS = Path(_package.__file__).resolve().parent / "scripts"
    if SCRIPTS == HERE.parent:
        raise RuntimeError(
            "CAE_SMOKE_TEST_INSTALLED=1 but cae_surrogate_advisor resolved to the "
            "repository checkout; the installed package is not under test"
        )
    SEARCH_PATHS: tuple[str, ...] = (str(HERE), str(SCRIPTS))
else:
    SCRIPTS = HERE.parent
    SEARCH_PATHS = (str(HERE), str(SCRIPTS), str(SCRIPTS.parent.parent))
REPOSITORY_ROOT = SCRIPTS.parent.parent
for path in SEARCH_PATHS:
    if path not in sys.path:
        sys.path.insert(0, path)

import make_fixtures  # noqa: E402
import numpy as np  # noqa: E402
import surrogate_inference as surrogate_inf  # noqa: E402
from export_formats.onnx_export import export as export_onnx  # noqa: E402

import cae_surrogate_advisor.cae_server as mcp_mod  # noqa: E402
from cae_surrogate_advisor import cae_runtime  # noqa: E402


def combine(*values):
    """Combine optional checks: any failure fails, else any skip skips."""
    if any(value is False for value in values):
        return False
    if any(value is None for value in values):
        return None
    return True


def onnx_accepted(entry):
    if importlib.util.find_spec("onnx") is None:
        return (entry.get("status") == "skipped"
                and "onnx unavailable" in str(entry.get("reason", "")))
    if importlib.util.find_spec("onnxruntime") is None:
        return entry.get("status") in {"ok", "unverified"}
    return (entry.get("status") == "ok"
            and entry.get("validation", {}).get("threshold_pass") is True)


def torch_accepted(entry):
    if importlib.util.find_spec("torch") is None:
        return None
    return (entry.get("status") == "ok"
            and bool(entry.get("sha256"))
            and entry.get("validation", {}).get("threshold_pass") is True)


def lpv_export_accepted(entry):
    """LPV is legitimately unverified when the linear graph drifts from PCHIP."""
    status = entry.get("status")
    if status == "skipped":
        return True
    if status == "unverified":
        reason = str(
            entry.get("reason")
            or entry.get("validation", {}).get("reason", "")
        )
        return ("linear interpolation deviates" in reason
                or "onnxruntime unavailable" in reason)
    return (status == "ok"
            and entry.get("validation", {}).get("threshold_pass") is True)


def lpv_torch_accepted(entry):
    if importlib.util.find_spec("torch") is None:
        return None if entry.get("status") == "skipped" else False
    return lpv_export_accepted(entry)


class SmokeContext:
    """Carries the fixture workspace and the pass/fail ledger."""

    combine = staticmethod(combine)

    def __init__(self, work: Path):
        self.work = work
        self.shared: dict[str, Any] = {}
        self.results: list[tuple[str, bool | None, str]] = []
        self.fx = make_fixtures.build_all(work)
        self.lin = str(SCRIPTS / "linearity_check.py")
        self.geo = str(SCRIPTS / "geometry_varying_linearity_check.py")
        self.scal = str(SCRIPTS / "scalar_linearity_check.py")
        self.g0_script = str(SCRIPTS / "g0_audit.py")
        self.g1_script = str(SCRIPTS / "g1_linearity.py")
        self.fmt = str(SCRIPTS / "format_adapters.py")
        self.arx = str(SCRIPTS / "route_fits" / "fit_arx.py")
        self.pred = str(SCRIPTS / "linear_predict.py")
        self.cfg = {
            key: str(value / "config.json")
            for key, value in self.fx.items()
            if value is not None
        }

    def run(self, args):
        import subprocess

        # A ``python -c`` child has no script directory of its own, so
        # whether ``cae_surrogate_advisor`` imports used to depend on the
        # caller's cwd: the suite passed from the repository root and failed
        # from one level up.  Put the tree under test first on PYTHONPATH
        # (the checkout in repository mode; site-packages already holds the
        # installed package in installed mode, where REPOSITORY_ROOT is
        # site-packages itself, never the checkout).
        env = dict(os.environ)
        existing = env.get("PYTHONPATH")
        env["PYTHONPATH"] = str(REPOSITORY_ROOT) + (os.pathsep + existing if existing else "")
        proc = subprocess.run(
            [sys.executable, *args], capture_output=True, text=True, env=env,
        )
        return proc.returncode, proc.stdout + proc.stderr

    def check(self, name, ok, detail=""):
        if ok is None:
            self.results.append((name, None, detail))
            print(f"SKIP  {name}" + (f"  [{detail}]" if detail else ""), flush=True)
            return
        self.results.append((name, bool(ok), detail))
        print(f"{'PASS' if ok else 'FAIL'}  {name}"
              + (f"  [{detail}]" if detail else ""), flush=True)


__all__ = [
    "HERE",
    "SCRIPTS",
    "REPOSITORY_ROOT",
    "make_fixtures",
    "np",
    "surrogate_inf",
    "export_onnx",
    "mcp_mod",
    "cae_runtime",
    "combine",
    "onnx_accepted",
    "torch_accepted",
    "lpv_export_accepted",
    "lpv_torch_accepted",
    "SmokeContext",
]
