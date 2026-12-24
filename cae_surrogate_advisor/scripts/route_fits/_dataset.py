"""Shared dataset convention for route fitters.

A dataset directory is either:
  snapshot   inputs.csv [n,d] + outputs.csv [n,p] (+ optional samples.npz)
  trajectory time.csv [T] + inputs.csv [T,d] + outputs.csv [T,p]

Training data lives in <root>/train when that directory exists; validation
data lives in <root>/validation when provided.  Without a validation split a
sequential holdout is carved from the training tail.

Field (snapshot) layout:
  train/samples.npz          mu [n, d] parameters, y [n, P] resampled fields
  validation/samples.npz     same arrays for the held-out split
  ports.json (root or train/)  {"fields": [...], "field_sizes": [...],
                                "n_points": N, "layout": "snapshot"}
  P == n_points * sum(field_sizes); each row is point-major
  [p0/f0c0, ..., p0/fLast, p1/f0c0, ...] - the order produced by stacking
  the point arrays of one mesh side by side.  Do not write outputs.json for
  field data: per-column names cannot describe P columns.  When a
  outputs.json is present and its name count disagrees with P while
  ports.json declares fields, the field declaration wins.
"""
from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

try:
    from ..result_contract import named_ranges, write_result
except ImportError:
    _SCRIPTS = Path(__file__).resolve().parent.parent
    if str(_SCRIPTS) not in sys.path:
        sys.path.insert(0, str(_SCRIPTS))
    from result_contract import named_ranges, write_result  # type: ignore[no-redef]

__all__ = [
    "Dataset",
    "DatasetError",
    "column_metrics",
    "field_columns",
    "grouped_ranges",
    "named_ranges",
    "per_field_metrics",
    "parse_params",
    "relative_l2",
    "write_result",
]


class DatasetError(ValueError):
    """Raised when a dataset directory does not satisfy the convention."""


def _scaled_norm(values: np.ndarray, axis: int | None = None):
    """L2 norm along ``axis`` that does not overflow on huge finite entries."""
    magnitude = np.max(np.abs(values), axis=axis, keepdims=True)
    safe = np.where(magnitude > 0, magnitude, 1.0)
    return np.squeeze(np.linalg.norm(values / safe, axis=axis, keepdims=True) * safe, axis=axis)


def relative_l2(pred, truth) -> float:
    """Relative L2 error over all entries, with a safe zero denominator."""
    pred_array = np.asarray(pred, dtype=float).reshape(-1)
    truth_array = np.asarray(truth, dtype=float).reshape(-1)
    denominator = max(float(_scaled_norm(truth_array)), 1e-30)
    return float(_scaled_norm(pred_array - truth_array)) / denominator


_UNRESOLVED_COLUMN_RATIO = 1e-6
# ``per_column`` lists every unresolved column plus the worst resolved ones
# up to this many, so a 10,000-column field stays diagnosable without a
# 10,000-row validation block.
_PER_COLUMN_WORST = 8
_PER_COLUMN_UNRESOLVED_LIMIT = 64


def column_metrics(
    prediction, truth, unresolved_ratio: float = _UNRESOLVED_COLUMN_RATIO,
) -> dict[str, Any]:
    """Canonical validation block shared by every route fitter.

    ``max_rel_l2`` / ``mean_rel_l2`` are per output column; ``relative_l2``
    is the overall error.  Every route writes this block under
    ``model["validation"]`` so exporters need no route-specific keys.

    A column whose truth norm is at or below ``unresolved_ratio`` (default
    ``1e-6``) of the largest column norm falls under the relevance gate: its
    relative error is well defined unless the channel is exactly zero, but a
    zero-output channel used to report ``|pred| / 1e-30`` (1e23) and lock
    ``max_rel_l2`` there, silently.  Such columns are listed in
    ``unresolved_columns`` and left out of ``max_rel_l2`` / ``mean_rel_l2``;
    ``per_column`` carries their norms and numeric ``relL2`` plus the worst
    resolved columns, ``unresolved_rel_l2_max`` is the largest numeric
    ``relL2`` among them, and ``max_truth_norm`` / ``unresolved_ratio`` are
    reported so the gate can be audited (absolute check: ``error_norm`` of
    an excluded column against ``max_truth_norm``).  ``max_rel_l2`` is
    always a finite float: when nothing is resolvable it falls back to the
    1e-30 denominator (still huge, still not deployable) and ``warnings``
    says so.
    """
    pred = np.asarray(prediction, dtype=float)
    ref = np.asarray(truth, dtype=float)
    if pred.ndim == 1:
        pred = pred.reshape(-1, 1)
        ref = ref.reshape(-1, 1)
    ratio = float(unresolved_ratio)
    if not np.isfinite(ratio) or ratio < 0.0:
        raise ValueError(
            f"unresolved_ratio must be a finite non-negative number, got {unresolved_ratio!r}"
        )
    delta = pred - ref
    truth_norms = np.atleast_1d(np.asarray(_scaled_norm(ref, axis=0), dtype=float))
    error_norms = np.atleast_1d(np.asarray(_scaled_norm(delta, axis=0), dtype=float))
    rel = error_norms / np.maximum(truth_norms, 1e-30)
    max_truth_norm = float(np.max(truth_norms)) if truth_norms.size else 0.0
    floor = ratio * max_truth_norm
    resolved = truth_norms > max(floor, 1e-30)
    warnings: list[str] = []
    if resolved.any():
        max_rel_l2 = float(rel[resolved].max())
        mean_rel_l2 = float(rel[resolved].mean())
    else:
        max_rel_l2 = float(rel.max()) if rel.size else 0.0
        mean_rel_l2 = float(rel.mean()) if rel.size else 0.0
        warnings.append(
            "no resolvable output column: every truth norm is at or below "
            f"{floor:.3g}, so max_rel_l2 is measured against the 1e-30 floor "
            "and is not a relative error"
        )
    unresolved = [int(index) for index in range(truth_norms.size) if not resolved[index]]
    worst = sorted(
        (int(index) for index in range(truth_norms.size) if resolved[index]),
        key=lambda index: (-rel[index], index),
    )[:_PER_COLUMN_WORST]
    listed = unresolved[:_PER_COLUMN_UNRESOLVED_LIMIT]
    per_column = [
        {
            "column": index, "truth_norm": float(truth_norms[index]),
            "error_norm": float(error_norms[index]),
            "relL2": float(rel[index]),
            "unresolved": not bool(resolved[index]),
        }
        for index in sorted(set(listed) | set(worst))
    ]
    omitted = len(unresolved) - len(listed)
    return {
        "max_rel_l2": max_rel_l2,
        "mean_rel_l2": mean_rel_l2,
        "max_abs": float(np.abs(delta).max()),
        "relative_l2": relative_l2(pred, ref),
        "unresolved_columns": unresolved,
        "max_truth_norm": max_truth_norm,
        "unresolved_ratio": ratio,
        **({
            "unresolved_rel_l2_max": float(max(rel[index] for index in unresolved)),
        } if unresolved else {}),
        **({"per_column": per_column} if per_column else {}),
        **({"per_column_omitted": omitted} if omitted else {}),
        "warnings": warnings,
    }


def field_columns(field_sizes, n_points: int) -> list[np.ndarray]:
    """Column indices of every field inside a point-major snapshot row."""
    sizes = [int(size) for size in field_sizes]
    width = sum(sizes)
    if width <= 0:
        raise ValueError("field_sizes must sum to a positive width")
    if int(n_points) < 1:
        raise ValueError("n_points must be at least 1")
    columns: list[np.ndarray] = []
    offset = 0
    for size in sizes:
        block = np.arange(size) + offset
        if int(n_points) > 1:
            block = (
                block[None, :] + np.arange(int(n_points))[:, None] * width
            ).reshape(-1)
        columns.append(block)
        offset += size
    return columns


def grouped_ranges(names, sizes, matrix, n_points: int = 1) -> dict[str, list[float]]:
    """Train-only min/max ranges per field block of a snapshot matrix."""
    values = np.asarray(matrix, dtype=float)
    if values.ndim != 2:
        raise ValueError("grouped_ranges expects a 2D matrix")
    names = [str(name) for name in names]
    sizes = [int(size) for size in sizes]
    if len(names) != len(sizes):
        raise ValueError("field names/sizes do not match matrix columns")
    columns = field_columns(sizes, n_points)
    if sum(len(block) for block in columns) != values.shape[1]:
        raise ValueError("field layout does not match matrix columns")
    ranges: dict[str, list[float]] = {}
    for name, block in zip(names, columns):
        field = values[:, block]
        ranges[name] = [float(field.min()), float(field.max())]
    return ranges


def per_field_metrics(
    prediction, truth, field_names, field_sizes, n_points: int,
) -> dict[str, dict[str, float]]:
    """Per-field relL2 / max_abs / RMSE for a snapshot prediction.

    Per-column metrics blow up on near-zero field values (stagnation or
    separation points); this block is the report-grade number for field data.
    """
    pred = np.asarray(prediction, dtype=float)
    ref = np.asarray(truth, dtype=float)
    if pred.ndim != 2 or pred.shape != ref.shape:
        raise ValueError("per_field_metrics expects two equal 2D matrices")
    columns = field_columns(field_sizes, n_points)
    if sum(len(block) for block in columns) != pred.shape[1]:
        raise ValueError("field layout does not match matrix columns")
    metrics: dict[str, dict[str, float]] = {}
    for name, block in zip(field_names, columns):
        delta = pred[:, block] - ref[:, block]
        denominator = max(float(np.linalg.norm(ref[:, block])), 1e-30)
        metrics[str(name)] = {
            "relative_l2": float(np.linalg.norm(delta) / denominator),
            "max_abs": float(np.abs(delta).max()) if delta.size else 0.0,
            "rmse": float(np.sqrt(np.mean(delta ** 2))) if delta.size else 0.0,
        }
    return metrics


def parse_params(text: str | None) -> dict[str, Any]:
    """Parse k=v;k=v, JSON object or @file parameter payloads."""
    if text is None or not str(text).strip():
        return {}
    raw = str(text).strip()
    if raw.startswith("@"):
        try:
            payload = json.loads(
                Path(raw[1:]).expanduser().read_text(encoding="utf-8-sig")
            )
        except Exception as exc:
            raise ValueError(f"cannot read parameter file {raw[1:]!r}") from exc
    elif raw.startswith("{"):
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON parameters: {exc}") from exc
    else:
        payload = {}
        for item in raw.split(";"):
            item = item.strip()
            if not item:
                continue
            if "=" not in item:
                raise ValueError(f"parameter {item!r} must be key=value")
            key, value = item.split("=", 1)
            try:
                parsed: Any = json.loads(value)
            except json.JSONDecodeError:
                parsed = value.strip()
            payload[key.strip()] = parsed
    if not isinstance(payload, dict):
        raise ValueError("parameters must decode to an object")
    return payload


def _read_json(path: Path | None) -> dict:
    if path is None or not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception as exc:
        raise DatasetError(f"cannot read {path.name}: {exc}") from exc
    if not isinstance(payload, dict):
        raise DatasetError(f"{path.name} must contain a JSON object")
    return payload


def _as_name_list(value) -> tuple[list[str], list[str]]:
    names: list[str] = []
    units: list[str] = []
    for item in value:
        if isinstance(item, dict):
            names.append(str(item.get("name", item.get("label", f"x{len(names)}"))))
            units.append(str(item.get("unit", "")))
        else:
            names.append(str(item))
            units.append("")
    return names, units


def _read_names(path: Path | None, key: str) -> tuple[list[str], list[str]] | None:
    if path is None or not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception as exc:
        raise DatasetError(f"cannot read {path.name}: {exc}") from exc
    if isinstance(payload, list):
        return _as_name_list(payload)
    if not isinstance(payload, dict):
        raise DatasetError(f"{path.name} must be a list or object")
    if isinstance(payload.get("names"), list):
        names, units = _as_name_list(payload["names"])
        unit_map = payload.get("units")
        if isinstance(unit_map, dict):
            units = [str(unit_map.get(name, units[index]))
                     for index, name in enumerate(names)]
        elif isinstance(unit_map, list):
            units = [str(unit_map[index]) if index < len(unit_map) else ""
                     for index in range(len(names))]
        return names, units
    if isinstance(payload.get(key), list):
        return _as_name_list(payload[key])
    alternate = "input_names" if key == "inputs" else "output_names"
    if isinstance(payload.get(alternate), list):
        return _as_name_list(payload[alternate])
    return None


def _names_from(candidates: list[Path | None], key: str):
    for candidate in candidates:
        resolved = _read_names(candidate, key)
        if resolved is not None:
            return resolved
    return None


def _read_numeric_csv(path: Path) -> np.ndarray:
    rows: list[list[float]] = []
    header_skipped = False
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = [part for part in re.split(r"[,;\t ]+", line) if part]
        try:
            rows.append([float(part) for part in parts])
        except ValueError as exc:
            if not rows and not header_skipped:
                header_skipped = True
                continue
            raise DatasetError(f"{path.name}: non-numeric row {line!r}") from exc
    if not rows:
        raise DatasetError(f"{path.name}: no numeric rows")
    width = len(rows[0])
    if any(len(row) != width for row in rows):
        raise DatasetError(f"{path.name}: inconsistent column count")
    return np.asarray(rows, dtype=float)


def _infer_layout(train_dir: Path, ports: dict) -> str:
    npz_path = train_dir / "samples.npz"
    if npz_path.is_file():
        try:
            with np.load(npz_path, allow_pickle=False) as data:
                keys = set(data.files)
        except Exception as exc:
            raise DatasetError(f"cannot read samples.npz: {exc}") from exc
        if "time" in keys:
            return "trajectory"
        return "snapshot"
    if (train_dir / "time.csv").is_file():
        return "trajectory"
    declared = str(ports.get("layout", "")).lower()
    if declared in ("snapshot", "trajectory"):
        return declared
    return "snapshot"


def _pick(npz, *names: str) -> np.ndarray:
    for name in names:
        if name in npz.files:
            return np.asarray(npz[name], dtype=float)
    raise DatasetError(f"samples.npz is missing one of {names}")


def _load_samples(
    directory: Path, layout: str, n_input: int | None, n_output: int | None,
) -> dict[str, np.ndarray | None]:
    npz_path = directory / "samples.npz"
    time: np.ndarray | None = None
    if npz_path.is_file():
        try:
            with np.load(npz_path, allow_pickle=False) as data:
                if layout == "snapshot":
                    inputs = _pick(data, "mu", "inputs", "x")
                    outputs = _pick(data, "y", "outputs")
                else:
                    time = _pick(data, "time")
                    inputs = _pick(data, "u", "inputs")
                    outputs = _pick(data, "y", "outputs")
        except DatasetError:
            raise
        except Exception as exc:
            raise DatasetError(f"cannot read samples.npz: {exc}") from exc
    else:
        outputs = _read_numeric_csv(directory / "outputs.csv")
        inputs_path = directory / "inputs.csv"
        if inputs_path.is_file():
            inputs = _read_numeric_csv(inputs_path)
        elif layout == "trajectory":
            inputs = np.zeros((outputs.shape[0], 1), dtype=float)
        else:
            raise DatasetError(f"{directory.name}: inputs.csv not found")
        time_path = directory / "time.csv"
        if time_path.is_file():
            time = _read_numeric_csv(time_path).reshape(-1)
    if inputs.ndim != 2:
        raise DatasetError("inputs must be a 2D [samples, inputs] matrix")
    if outputs.ndim != 2:
        raise DatasetError("outputs must be a 2D [samples, outputs] matrix")
    if inputs.shape[0] != outputs.shape[0]:
        raise DatasetError(
            f"inputs and outputs row counts differ: {inputs.shape[0]} != {outputs.shape[0]}"
        )
    if n_input is not None and inputs.shape[1] != n_input:
        raise DatasetError(
            f"inputs have {inputs.shape[1]} columns, expected {n_input}"
        )
    if n_output is not None and outputs.shape[1] != n_output:
        raise DatasetError(
            f"outputs have {outputs.shape[1]} columns, expected {n_output}"
        )
    if layout == "trajectory":
        if time is None:
            time = np.arange(inputs.shape[0], dtype=float)
        time = np.asarray(time, dtype=float).reshape(-1)
        if time.shape[0] != inputs.shape[0]:
            raise DatasetError("time length must match the sample count")
        if time.size > 1:
            steps = np.diff(time)
            if np.any(steps <= 0.0) or not np.allclose(
                steps, steps[0], rtol=1e-5, atol=1e-12
            ):
                raise DatasetError(
                    "time must be strictly increasing with a uniform step"
                )
    return {"time": time, "inputs": inputs, "outputs": outputs}


@dataclass
class Dataset:
    root: Path
    layout: str
    input_names: list[str]
    output_names: list[str]
    input_units: list[str]
    output_units: list[str]
    inputs: np.ndarray
    outputs: np.ndarray
    time: np.ndarray | None
    validation_inputs: np.ndarray | None
    validation_outputs: np.ndarray | None
    validation_time: np.ndarray | None
    validation_source: str
    ports: dict
    field_names: list[str]
    field_sizes: list[int]
    n_points: int

    @property
    def n_train(self) -> int:
        return int(self.inputs.shape[0])

    @property
    def n_validation(self) -> int:
        if self.validation_outputs is None:
            return 0
        return int(self.validation_outputs.shape[0])

    @property
    def sample_period(self) -> float | None:
        if self.time is None or self.time.size < 2:
            return None
        return float(np.median(np.diff(self.time)))

    def input_ranges(self) -> dict[str, list[float]]:
        return named_ranges(self.input_names, self.inputs)

    def output_ranges(self) -> dict[str, list[float]]:
        if self.output_names and len(self.output_names) == self.outputs.shape[1]:
            return named_ranges(self.output_names, self.outputs)
        if not self.field_names:
            return {}
        return grouped_ranges(
            self.field_names, self.field_sizes, self.outputs, self.n_points
        )

    def validate_shapes(self) -> None:
        if self.n_points * sum(self.field_sizes) != self.outputs.shape[1]:
            raise DatasetError(
                "field layout does not match output columns: "
                f"n_points={self.n_points}, sizes={self.field_sizes}, "
                f"columns={self.outputs.shape[1]}"
            )

    @classmethod
    def load(cls, root: str | Path) -> "Dataset":
        root_path = Path(root).expanduser().resolve()
        if not root_path.is_dir():
            raise DatasetError(f"dataset directory not found: {root_path}")
        train_dir = root_path / "train" if (root_path / "train").is_dir() else root_path
        ports_path = next(
            (path for path in (root_path / "ports.json", train_dir / "ports.json")
             if path.is_file()),
            None,
        )
        ports = _read_json(ports_path)
        layout = _infer_layout(train_dir, ports)
        samples = _load_samples(train_dir, layout, None, None)
        inputs = np.asarray(samples["inputs"], dtype=float)
        outputs = np.asarray(samples["outputs"], dtype=float)
        fields = ports.get("fields")
        field_list = fields if isinstance(fields, list) and fields else []
        declared_fields = bool(field_list)

        names = _names_from(
            [root_path / "inputs.json", train_dir / "inputs.json", ports_path],
            "inputs",
        )
        if names is None:
            input_names = [f"x{index}" for index in range(inputs.shape[1])]
            input_units = [""] * inputs.shape[1]
        else:
            input_names, input_units = names
        names = _names_from(
            [root_path / "outputs.json", train_dir / "outputs.json", ports_path],
            "outputs",
        )
        if names is None:
            output_names = [f"y{index}" for index in range(outputs.shape[1])]
            output_units = [""] * outputs.shape[1]
        else:
            output_names, output_units = names
        if len(input_names) != inputs.shape[1]:
            raise DatasetError(
                f"input names ({len(input_names)}) do not match "
                f"input columns ({inputs.shape[1]})"
            )
        if output_names and len(output_names) != outputs.shape[1]:
            if declared_fields:
                print(
                    f"note: output names ({len(output_names)}) do not match the "
                    f"{outputs.shape[1]} output columns; using the ports.json "
                    f"field declaration ({len(field_list)} field(s)) instead",
                    flush=True,
                )
                output_names, output_units = [], []
            else:
                raise DatasetError(
                    f"output names ({len(output_names)}) do not match "
                    f"output columns ({outputs.shape[1]})"
                )

        if declared_fields:
            field_names = [
                str(item.get("name") if isinstance(item, dict) else item)
                for item in field_list
            ]
            field_sizes = [int(value) for value in ports.get(
                "field_sizes", [1] * len(field_names)
            )]
        else:
            field_names = list(output_names)
            field_sizes = [1] * len(field_names)
        n_points = int(ports.get("n_points", 1) or 1)
        if len(field_sizes) != len(field_names):
            raise DatasetError("field_sizes must have one entry per field name")

        time = samples["time"]
        validation_inputs: np.ndarray | None = None
        validation_outputs: np.ndarray | None = None
        validation_time: np.ndarray | None = None
        validation_source = "none"
        validation_dir = root_path / "validation"
        if validation_dir.is_dir():
            validation = _load_samples(
                validation_dir, layout, inputs.shape[1], outputs.shape[1]
            )
            validation_inputs = np.asarray(validation["inputs"], dtype=float)
            validation_outputs = np.asarray(validation["outputs"], dtype=float)
            validation_time = validation["time"]
            validation_source = "provided"
        elif layout == "snapshot" and inputs.shape[0] >= 2:
            n_validation = max(1, inputs.shape[0] // 5)
            n_train = inputs.shape[0] - n_validation
            validation_inputs = inputs[n_train:].copy()
            validation_outputs = outputs[n_train:].copy()
            inputs = inputs[:n_train].copy()
            outputs = outputs[:n_train].copy()
            validation_source = "holdout"
        elif layout == "trajectory" and inputs.shape[0] >= 5:
            n_validation = max(1, int(inputs.shape[0] * 0.3))
            n_train = inputs.shape[0] - n_validation
            if n_train < 2:
                n_train = inputs.shape[0] - 2
                n_validation = 2
            validation_inputs = inputs[n_train:].copy()
            validation_outputs = outputs[n_train:].copy()
            validation_time = time[n_train:].copy() if time is not None else None
            inputs = inputs[:n_train].copy()
            outputs = outputs[:n_train].copy()
            time = time[:n_train].copy() if time is not None else None
            validation_source = "holdout"

        dataset = cls(
            root=root_path,
            layout=layout,
            input_names=[str(name) for name in input_names],
            output_names=[str(name) for name in output_names],
            input_units=[str(unit) for unit in input_units],
            output_units=[str(unit) for unit in output_units],
            inputs=inputs,
            outputs=outputs,
            time=time,
            validation_inputs=validation_inputs,
            validation_outputs=validation_outputs,
            validation_time=validation_time,
            validation_source=validation_source,
            ports=ports,
            field_names=[str(name) for name in field_names],
            field_sizes=field_sizes,
            n_points=n_points,
        )
        dataset.validate_shapes()
        return dataset
