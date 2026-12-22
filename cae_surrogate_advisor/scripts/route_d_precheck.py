"""Route D precheck: do all VTP samples share one time axis and point count?

``scaffold_training`` runs this when ``time_index="all"``.  The training
templates index time steps by position (sample 1 step k is paired with
sample 2 step k), so a sample with a missing or extra step would silently
misalign the targets; different point counts cannot train at all.  Both are
cheap to detect before a GPU job starts.

This mirrors the sample layout of route_d_templates/geotransolver_crash.py
and mgn.py; change them together.  Stdlib + pyvista only (no torch), so it
runs before the PhysicsNeMo stack exists.

    python route_d_precheck.py --data-dir <folder> --json-out result.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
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


def _sample_times(mesh_path: Path) -> tuple[list[float], int]:
    import pyvista as pv  # noqa: PLC0415

    mesh = pv.read(str(mesh_path))
    stamps: set[float] = set()
    for key in mesh.point_data.keys():
        _, separator, stamp = key.rpartition("_t")
        if not separator:
            continue
        step = _parse_stamp(stamp)
        if step is not None:
            stamps.add(step)
    return sorted(stamps), int(mesh.n_points)


def _not_in(value: float, values: list[float]) -> bool:
    return not any(_close(value, other) for other in values)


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
    if importlib.util.find_spec("pyvista") is None:
        return {
            "status": STATUS_UNAVAILABLE,
            "layout": "vtp",
            "data_dir": str(data_dir),
            "reason": (
                "pyvista is required to read VTP samples: pip install pyvista"
            ),
        }
    rows: list[tuple[str, list[float], int]] = []
    for mesh_path, _params_path in vtp_samples:
        try:
            times, n_points = _sample_times(mesh_path)
        except Exception as exc:  # noqa: BLE001 - report and keep scanning
            return {
                "status": STATUS_UNAVAILABLE,
                "layout": "vtp",
                "data_dir": str(data_dir),
                "reason": f"cannot read {mesh_path}: {exc}",
            }
        name = mesh_path.parent.name or mesh_path.stem
        rows.append((name, times, n_points))
    reference_name, reference_times, reference_points = rows[0]
    inconsistent: list[dict[str, Any]] = []
    point_mismatch: list[dict[str, Any]] = []
    for name, times, n_points in rows[1:]:
        if not _same_times(reference_times, times):
            inconsistent.append({
                "sample": name,
                "missing": [
                    step for step in reference_times if _not_in(step, times)
                ],
                "extra": [
                    step for step in times if _not_in(step, reference_times)
                ],
            })
        if n_points != reference_points:
            point_mismatch.append({
                "sample": name,
                "points": n_points,
                "reference_points": reference_points,
            })
    return {
        "status": (
            STATUS_INCONSISTENT if inconsistent or point_mismatch else STATUS_OK
        ),
        "layout": "vtp",
        "data_dir": str(data_dir),
        "sample_count": len(rows),
        "time_count": len(reference_times),
        "reference_sample": reference_name,
        "reference_times": reference_times,
        "reference_points": reference_points,
        "inconsistent": inconsistent,
        "point_count_mismatch": point_mismatch,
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
