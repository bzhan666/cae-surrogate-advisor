"""Backward-compatible launcher for repository-style direct execution.

The importable server is :mod:`cae_surrogate_advisor.cae_server`.  This file
keeps ``python mcp/cae_advisor_mcp.py`` working without adding the package's
implementation directories to the host interpreter's module search path.
"""
from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


if __package__:
    from .cae_server import main
else:
    spec = importlib.util.spec_from_file_location(
        "cae_surrogate_advisor",
        HERE / "__init__.py",
        submodule_search_locations=[str(HERE)],
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("could not load cae_surrogate_advisor package")
    package = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = package
    spec.loader.exec_module(package)
    main = importlib.import_module(".cae_server", "cae_surrogate_advisor").main


if __name__ == "__main__":
    main()
