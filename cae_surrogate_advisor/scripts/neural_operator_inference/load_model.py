"""Load a packaged neural-operator checkpoint (torch runtime).

This file is copied into ``surrogate_package_neural_operator/inference/``.
It is a standalone script, not part of the MCP process.
"""
from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import torch


def load_model(package_dir: str | Path):
    """Return ``(model, architecture)`` with the checkpoint loaded on CPU."""
    package = Path(package_dir).expanduser().resolve()
    model_dir = package / "model"
    arch_path = model_dir / "architecture.json"
    checkpoint_path = model_dir / "checkpoint.pt"
    if not arch_path.is_file():
        raise FileNotFoundError(f"architecture.json not found: {arch_path}")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"checkpoint.pt not found: {checkpoint_path}")
    arch = json.loads(arch_path.read_text(encoding="utf-8-sig"))
    builder_file = arch.get("builder_file")
    if builder_file:
        builder_path = model_dir / Path(str(builder_file)).name
        if not builder_path.is_file():
            raise FileNotFoundError(f"builder_file not found: {builder_path}")
        if str(model_dir) not in sys.path:
            sys.path.insert(0, str(model_dir))
    builder = str(arch.get("builder", ""))
    if ":" not in builder:
        raise ValueError("architecture.json builder must be 'module:factory'")
    module_name, factory_name = builder.split(":", 1)
    module = importlib.import_module(module_name)
    factory = getattr(module, factory_name, None)
    if factory is None:
        raise ValueError(f"builder factory not found: {builder}")
    kwargs = dict(arch.get("builder_kwargs") or {})
    if "device" in kwargs:
        # Package inference is CPU-only (predict.py has no device switch), so
        # a package trained on CUDA rebuilds its operator on CPU as well.
        kwargs["device"] = "cpu"
    model = factory(**kwargs)
    try:
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except TypeError:  # torch < 1.13 has no weights_only argument
        state = torch.load(checkpoint_path, map_location="cpu")
    if not isinstance(state, dict) or not state:
        raise ValueError("checkpoint.pt must contain a non-empty state_dict")
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, arch
