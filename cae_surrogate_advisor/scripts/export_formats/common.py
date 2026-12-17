"""Shared helpers for derived export formats."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np


def array_tensor(name: str, value: np.ndarray, dtype: str) -> dict:
    """Return initializer metadata without importing an export backend."""
    return {
        "name": name,
        "value": np.asarray(value, dtype=dtype),
        "dtype": dtype,
    }


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def metrics(reference: np.ndarray, candidate: np.ndarray) -> dict:
    left = np.asarray(reference, dtype=float)
    right = np.asarray(candidate, dtype=float)
    if left.shape != right.shape:
        raise ValueError(f"shape mismatch while validating export: {left.shape} != {right.shape}")
    delta = (left - right).astype(float)
    denominator = float(np.linalg.norm(left.ravel(), ord=2))
    return {
        "max_abs_diff": float(np.max(np.abs(delta))) if delta.size else 0.0,
        "rel_L2": float(np.linalg.norm(delta.ravel(), ord=2) / denominator)
        if denominator else float(np.linalg.norm(delta.ravel(), ord=2)),
    }
