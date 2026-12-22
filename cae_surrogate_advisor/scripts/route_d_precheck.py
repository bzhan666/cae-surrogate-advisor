"""Route D precheck: do all VTP samples carry the same steps per field?

``scaffold_training`` runs this when ``time_index="all"``.  The training
templates index time steps by position (sample 1 step k is paired with
sample 2 step k) and stack every field at every selected step, so a sample
with a missing or extra step would silently misalign the targets, and a
field that lacks one step in one sample fails deep inside data loading.
Both are cheap to detect before a GPU job starts.

The contract is per field, mirroring the sample layout of
route_d_templates/geotransolver_crash.py and mgn.py (change them together):
``reference_field_times`` lists the ``_t`` stamps of every field in the
reference sample, and ``field_inconsistent`` names each sample whose field
set or per-field stamps differ from it.  ``inconsistent`` keeps the
coarser union-of-stamps view for callers written against v0.24.

VTP files are read from their XML tags alone (``<Piece NumberOfPoints>`` and
the ``Name`` of every ``<DataArray>`` inside ``<PointData>``); the inline
base64 payloads are skipped without decoding, which is roughly an order of
magnitude faster than ``pv.read`` on crash-sized samples.  A file the
scanner does not recognise (multi-piece, unquoted attributes) falls back to
pyvista.  Stdlib + optional pyvista only (no torch), so it runs before the
PhysicsNeMo stack exists.

    python route_d_precheck.py --data-dir <folder> --json-out result.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import re
import time
from pathlib import Path
from typing import Any

try:
    from .result_contract import write_result
except ImportError:  # direct script execution (sys.path[0] is this folder)
    from result_contract import write_result  # type: ignore[no-redef]

STATUS_OK = "ok"
STATUS_INCONSISTENT = "inconsistent"
STATUS_UNAVAILABLE = "unavailable"
STATUS_UNSUPPORTED = "unsupported"
_TOLERANCE = 1e-9
_SCAN_CHUNK = 1 << 20
_TAG_RE = re.compile(rb"<(/?)(PointData|CellData|Piece|DataArray)\b([^<>]*>)")
_NAME_RE = re.compile(rb"\bName\s*=\s*(?:\"([^\"]*)\"|'([^']*)')")
_POINTS_RE = re.compile(rb"\bNumberOfPoints\s*=\s*(?:\"(\d+)\"|'(\d+)')")


def _list_vtp_samples(data_dir: Path) -> list[tuple[Path, Path]]:
    files: list[Path] = []
    for pattern in ("*.vtp", "*/*.vtp", "*/*/*.vtp"):
        files.extend(data_dir.glob(pattern))
    by_dir: dict[Path, list[Path]] = {}
    for item in files:
        by_dir.setdefault(item.parent, []).append(item)
    samples: list[tuple[Path, Path]] = []
    for parent, items in sorted(by_dir.items(), key=lambda pair: str(pair[0])):
        params_path = parent / "params.json"
        if params_path.is_file():
            samples.append((sorted(items)[0], params_path))
    return samples


def _parse_stamp(text: str) -> float | None:
    try:
        value = float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def _close(left: float, right: float) -> bool:
    return abs(left - right) <= _TOLERANCE * max(1.0, abs(left), abs(right))


def _same_times(left: list[float], right: list[float]) -> bool:
    return len(left) == len(right) and all(
        _close(a, b) for a, b in zip(left, right)
    )


def _not_in(value: float, values: list[float]) -> bool:
    return not any(_close(value, other) for other in values)


def _union(fields: dict[str, list[float]]) -> list[float]:
    stamps: set[float] = set()
    for steps in fields.values():
        stamps.update(steps)
    return sorted(stamps)


def _tag_scan(mesh_path: Path) -> tuple[dict[str, set[float]], int] | None:
    """Per-field ``_t`` stamps and point count from the XML tags alone.

    VTK's inline-binary writer puts every ``Name`` on the ``<DataArray>``
    tag; the base64 payload that follows cannot contain ``<``, so tags are
    found with a plain scan and nothing is decoded.  Returns ``None`` when
    the file is not the single-piece inline form, so the caller falls back
    to pyvista (which also decides what "the mesh" is for multi-piece files).
    """
    field_times: dict[str, set[float]] = {}
    points: int | None = None
    pieces = 0
    in_point_data = False
    point_data_closed = False
    leftover = b""
    try:
        with mesh_path.open("rb") as handle:
            while True:
                chunk = handle.read(_SCAN_CHUNK)
                if not chunk:
                    break
                data = leftover + chunk
                last_end = 0
                for match in _TAG_RE.finditer(data):
                    last_end = match.end()
                    closing, tag, attrs = match.groups()
                    if tag == b"Piece":
                        if closing:
                            continue
                        pieces += 1
                        found = _POINTS_RE.search(attrs)
                        if pieces > 1 or not found:
                            return None
                        points = int(found.group(1) or found.group(2))
                    elif tag == b"PointData":
                        if closing:
                            in_point_data = False
                            point_data_closed = True
                        else:
                            in_point_data = True
                    elif tag == b"CellData" and not closing:
                        in_point_data = False
                    elif tag == b"DataArray" and not closing and in_point_data:
                        found = _NAME_RE.search(attrs)
                        if not found:
                            return None
                        raw_name = found.group(1)
                        if raw_name is None:
                            raw_name = found.group(2)
                        field, separator, stamp = raw_name.decode(
                            "utf-8", errors="replace"
                        ).rpartition("_t")
                        if not separator:
                            continue
                        step = _parse_stamp(stamp)
                        if step is not None:
                            field_times.setdefault(field, set()).add(step)
                # Carry only an unterminated tag across chunks; base64 and
                # whitespace after the last complete tag are dropped here.
                cut = data.rfind(b"<", last_end)
                leftover = data[cut:] if cut >= 0 else b""
                if point_data_closed:
                    break
    except OSError:
        return None
    if points is None:
        return None
    return field_times, points


def _pyvista_sample(mesh_path: Path) -> tuple[dict[str, set[float]], int]:
    import pyvista as pv  # noqa: PLC0415

    mesh = pv.read(str(mesh_path))
    grouped: dict[str, set[float]] = {}
    for key in mesh.point_data.keys():
        field, separator, stamp = key.rpartition("_t")
        if not separator:
            continue
        step = _parse_stamp(stamp)
        if step is not None:
            grouped.setdefault(field, set()).add(step)
    return grouped, int(mesh.n_points)


def _sample(
    mesh_path: Path,
) -> tuple[dict[str, list[float]], int, str] | None:
    """(per-field sorted stamps, n_points, method) or None to fall back."""
    scanned = _tag_scan(mesh_path)
    if scanned is None:
        return None
    field_times, n_points = scanned
    return {field: sorted(steps) for field, steps in field_times.items()}, n_points, "xml_tags"


def _field_differences(
    sample: str,
    fields: dict[str, list[float]],
    reference_fields: dict[str, list[float]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for field in sorted(set(reference_fields) | set(fields)):
        if field not in fields:
            rows.append({
                "sample": sample, "field": field, "kind": "field_absent",
                "missing": list(reference_fields[field]), "extra": [],
            })
            continue
        if field not in reference_fields:
            rows.append({
                "sample": sample, "field": field, "kind": "extra_field",
                "missing": [], "extra": list(fields[field]),
            })
            continue
        missing = [
            step for step in reference_fields[field] if _not_in(step, fields[field])
        ]
        extra = [
            step for step in fields[field] if _not_in(step, reference_fields[field])
        ]
        if missing or extra:
            rows.append({
                "sample": sample, "field": field,
                "kind": "missing_step" if missing else "extra_step",
                "missing": missing, "extra": extra,
            })
    return rows


def check(data_dir: Path) -> dict[str, Any]:
    """Return the precheck contract for one data directory."""
    vtp_samples = _list_vtp_samples(data_dir)
    if (
        (data_dir.is_file() and data_dir.suffix.lower() == ".npz")
        or (list(data_dir.glob("*.npz")) and not vtp_samples)
    ):
        return {
            "status": STATUS_UNSUPPORTED,
            "layout": "npz",
            "data_dir": str(data_dir),
            "reason": (
                "npz datasets carry one shared time axis in y [n,N,T,C]; "
                "there are no per-sample steps to compare"
            ),
        }
    if not vtp_samples:
        return {
            "status": STATUS_UNSUPPORTED,
            "layout": "none",
            "data_dir": str(data_dir),
            "reason": (
                "no sample directories with a .vtp file and params.json under "
                f"{data_dir}"
            ),
        }
    started = time.perf_counter()
    rows: list[tuple[str, dict[str, list[float]], int]] = []
    fallback_samples: list[str] = []
    for mesh_path, _params_path in vtp_samples:
        name = mesh_path.parent.name or mesh_path.stem
        scanned = _sample(mesh_path)
        if scanned is None:
            fallback_samples.append(name)
            if importlib.util.find_spec("pyvista") is None:
                return {
                    "status": STATUS_UNAVAILABLE,
                    "layout": "vtp",
                    "data_dir": str(data_dir),
                    "reason": (
                        f"cannot read {mesh_path} from its XML tags (multi-piece "
                        "or non-inline layout) and pyvista is not installed: "
                        "pip install pyvista"
                    ),
                }
            try:
                field_times, n_points = _pyvista_sample(mesh_path)
            except Exception as exc:  # noqa: BLE001 - report and stop
                return {
                    "status": STATUS_UNAVAILABLE,
                    "layout": "vtp",
                    "data_dir": str(data_dir),
                    "reason": f"cannot read {mesh_path}: {exc}",
                }
            fields = {field: sorted(steps) for field, steps in field_times.items()}
        else:
            fields, n_points, _method = scanned
        rows.append((name, fields, n_points))
    scan = {
        "method": (
            "xml_tags" if not fallback_samples
            else "pyvista" if len(fallback_samples) == len(rows)
            else "xml_tags+pyvista"
        ),
        "seconds": round(time.perf_counter() - started, 3),
        "fallback_samples": fallback_samples,
    }
    reference_name, reference_fields, reference_points = rows[0]
    reference_times = _union(reference_fields)
    inconsistent: list[dict[str, Any]] = []
    field_inconsistent: list[dict[str, Any]] = []
    point_mismatch: list[dict[str, Any]] = []
    # The reference itself must be rectangular: every field at every step
    # that any of its fields carries, otherwise the templates fail on it
    # before any cross-sample comparison happens.
    for field in sorted(reference_fields):
        missing = [
            step for step in reference_times if _not_in(step, reference_fields[field])
        ]
        if missing:
            field_inconsistent.append({
                "sample": reference_name, "field": field, "kind": "missing_step",
                "missing": missing, "extra": [],
            })
    for name, fields, n_points in rows[1:]:
        if not _same_times(reference_times, _union(fields)):
            times = _union(fields)
            inconsistent.append({
                "sample": name,
                "missing": [step for step in reference_times if _not_in(step, times)],
                "extra": [step for step in times if _not_in(step, reference_times)],
            })
        field_inconsistent.extend(_field_differences(name, fields, reference_fields))
        if n_points != reference_points:
            point_mismatch.append({
                "sample": name,
                "points": n_points,
                "reference_points": reference_points,
            })
    return {
        "status": (
            STATUS_INCONSISTENT
            if inconsistent or field_inconsistent or point_mismatch
            else STATUS_OK
        ),
        "layout": "vtp",
        "data_dir": str(data_dir),
        "sample_count": len(rows),
        "time_count": len(reference_times),
        "reference_sample": reference_name,
        "reference_times": reference_times,
        "fields": sorted(reference_fields),
        "reference_field_times": {
            field: list(reference_fields[field]) for field in sorted(reference_fields)
        },
        "reference_points": reference_points,
        "inconsistent": inconsistent,
        "field_inconsistent": field_inconsistent,
        "point_count_mismatch": point_mismatch,
        "scan": scan,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()
    result = check(Path(args.data_dir).expanduser().resolve())
    write_result(args.json_out, result)
    print(json.dumps(result, indent=2, allow_nan=False))
    if result["status"] == STATUS_INCONSISTENT:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
