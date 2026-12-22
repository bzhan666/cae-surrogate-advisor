"""Shared JSON result-file contract for subprocess-backed tools."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

RESULT_SCHEMA_VERSION = "1.0"


def finite_numbers(value: Any) -> Any:
    """Replace non-finite floats with None so JSON payloads stay serializable.

    Membership (``value not in (value, inf, -inf)``) never matched anything
    because the first tuple entry is the value itself, so NaN used to reach
    ``json.dumps(allow_nan=False)`` on the no-stable-candidate path.
    """
    if isinstance(value, dict):
        return {key: finite_numbers(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_numbers(item) for item in value]
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    return value


def write_result(path: str | Path | None, value: dict[str, Any]) -> Path | None:
    """Write a finite JSON result atomically enough for local subprocess use."""
    if path is None:
        return None
    result_path = Path(path).expanduser().resolve()
    result_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"schema_version": RESULT_SCHEMA_VERSION, **value}
    text = json.dumps(finite_numbers(payload), indent=2, allow_nan=False)
    temporary = result_path.with_name(result_path.name + ".tmp")
    temporary.write_text(text, encoding="utf8")
    temporary.replace(result_path)
    return result_path


def read_result(path: str | Path) -> dict[str, Any]:
    """Read and minimally validate one shared JSON result file."""
    result_path = Path(path).expanduser().resolve()
    value = json.loads(result_path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict) or "schema_version" not in value:
        raise ValueError(f"invalid result contract file: {result_path}")
    return value


def numeric_ranges(matrix) -> dict[str, list[float]]:
    """Return train-only min/max ranges for a named or anonymous matrix."""
    values = np.asarray(matrix, dtype=float)
    if values.ndim != 2 or values.shape[0] == 0:
        return {}
    minimum = np.min(values, axis=0)
    maximum = np.max(values, axis=0)
    return {
        f"input_{index}": [float(low), float(high)]
        for index, (low, high) in enumerate(zip(minimum, maximum))
    }


def named_ranges(names: list[str], matrix) -> dict[str, list[float]]:
    """Return train-only min/max ranges keyed by field or channel name."""
    values = np.asarray(matrix, dtype=float)
    if values.ndim != 2 or len(names) > values.shape[1]:
        raise ValueError("range names do not match matrix columns")
    if len(names) == 1:
        return {names[0]: [float(values.min()), float(values.max())]}
    if values.shape[1] != len(names):
        raise ValueError("multi-field ranges require explicit contiguous groups")
    return {
        name: [float(values[:, index].min()), float(values[:, index].max())]
        for index, name in enumerate(names)
    }
