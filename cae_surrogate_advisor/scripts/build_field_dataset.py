"""Build a Route B field dataset from a geometry-varying mesh series.

Reads the SAME config as geometry_varying_linearity_check.py (data_root,
splits, inputs, field_arrays, ref_stride) and reuses its ``read_case`` /
``read_inputs`` so the resampling is bit-identical to the G1 gate: the first
training case sampled every ``ref_stride`` points is the reference set, every
case is normalized by its own bounding box and matched with a KDTree nearest
neighbour query.  A G1 verdict therefore transfers to the fit.

Output (consumed by route_fits/route_b_pod_surrogate.py):

    <out>/train/samples.npz        mu [n, d], y [n, P]   P = n_points * sum(sizes)
    <out>/validation/samples.npz   when the config has a validation split
    <out>/test/samples.npz         when the config has a test split (evidence only)
    <out>/ports.json               fields, field_sizes, n_points, layout,
                                  input names/units, resampling record,
                                  reference_mesh (file, n_points, coordinate frame)
    <out>/reference_mesh.npz       points [P,3] bbox-normalized (the resampling
                                  target), points_raw [P,3] physical coordinates
    <out>/inputs.json              names/units (same as ports.json "inputs")

No outputs.json is written on purpose: field names cannot name P columns.

Usage:
  python build_field_dataset.py --config g1_config.json --output-dir dataset/
      [--ref-stride N] [--match-tol 0.05] [--json-out build.json]
"""
from __future__ import annotations

import argparse
import glob
import json
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

try:
    from .geometry_varying_linearity_check import read_case, read_inputs
    from .result_contract import write_result
except ImportError:  # executed as a file: scripts/ is sys.path[0]
    from geometry_varying_linearity_check import read_case, read_inputs  # type: ignore[no-redef]
    from result_contract import write_result  # type: ignore[no-redef]


def _split_ids(root: Path, pattern: str) -> list[str]:
    full = str(root / pattern)
    if "{sid}" not in pattern:
        return sorted(Path(p).stem for p in glob.glob(full))
    pre, suf = full.split("{sid}", 1)
    ids = []
    for path in sorted(glob.glob(pre + "*" + suf)):
        if not path.startswith(pre) or (suf and not path.endswith(suf)):
            continue
        ids.append(path[len(pre):len(path) - len(suf)] if suf else path[len(pre):])
    return ids


def build(config_path: Path, output_dir: Path, ref_stride: int | None,
          match_tol: float) -> dict:
    cfg = json.loads(config_path.read_text(encoding="utf-8-sig"))
    root = Path(cfg["data_root"])
    config_stride = int(cfg.get("ref_stride", 5))
    stride = ref_stride if ref_stride is not None else config_stride
    if stride != config_stride:
        print(f"WARNING: building with ref_stride {stride} while the config "
              f"(and therefore the G1 verdict) used {config_stride}; rerun G1 "
              f"with --ref-stride-matched config before comparing numbers.",
              flush=True)
    splits = cfg["splits"]
    if "train" not in splits:
        raise SystemExit("config needs a train split")
    if "validation" not in splits:
        print("note: no validation split in the config; route_fits will carve "
              "a sequential tail holdout (never a random re-split).", flush=True)
    t0 = time.time()
    ids = {name: _split_ids(root, spec["pattern"]) for name, spec in splits.items()}
    if not ids["train"]:
        raise SystemExit("empty train split - check the 'pattern' entries")

    pts_n0, fields0, sizes0, _, _, pts_raw0 = read_case(
        cfg, root, "train", ids["train"][0])
    ref_norm = pts_n0[::stride].copy()
    ref_raw = pts_raw0[::stride].copy()
    n_points = int(ref_norm.shape[0])
    width = int(sum(sizes0))
    print(f"reference: train/{ids['train'][0]} stride {stride} -> {n_points} points, "
          f"{width} components per point, {n_points * width:,} columns/case",
          flush=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    stats: dict[str, dict] = {}
    samples: dict[str, list[str]] = {}
    for split, sids in ids.items():
        if not sids:
            continue
        mus, ys, medians, maxima = [], [], [], []
        for sid in sids:
            try:
                mu = read_inputs(cfg, root, split, sid)
                pts_n, fields, sizes, _, _, _ = read_case(cfg, root, split, sid)
            except (OSError, KeyError, StopIteration, ValueError) as exc:
                raise SystemExit(f"{split}/{sid}: {exc}") from exc
            if sizes != sizes0:
                raise SystemExit(f"{split}/{sid}: channel layout {sizes} differs "
                                 f"from the reference case {sizes0}")
            if split == "train" and sid == ids["train"][0]:
                y = fields[::stride].reshape(-1)
                median = maximum = 0.0
            else:
                dist, idx = cKDTree(pts_n).query(ref_norm)
                y = fields[idx].reshape(-1)
                median, maximum = float(np.median(dist)), float(dist.max())
            mus.append(mu)
            ys.append(y)
            medians.append(median)
            maxima.append(maximum)
        mu_array = np.asarray(mus, dtype=np.float64)
        if mu_array.ndim != 2:
            raise SystemExit(f"{split}: input vectors must share one length")
        target = output_dir / split
        target.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            target / "samples.npz",
            mu=mu_array,
            y=np.asarray(ys, dtype=np.float64),
        )
        exceeding = [sid for sid, value in zip(sids, maxima) if value > match_tol]
        stats[split] = {
            "n": len(sids),
            "match_distance_median": float(np.median(medians)),
            "match_distance_max": float(max(maxima)),
            "cases_exceeding_tolerance": exceeding,
        }
        samples[split] = list(sids)
        print(f"{split}: {len(sids)} samples -> {target / 'samples.npz'} "
              f"(match distance median {stats[split]['match_distance_median']:.4f}, "
              f"max {stats[split]['match_distance_max']:.4f})", flush=True)

    mesh_file = output_dir / "reference_mesh.npz"
    np.savez_compressed(mesh_file, points=ref_norm, points_raw=ref_raw)

    input_names = [str(name) for name in cfg.get(
        "input_names", [f"x{i}" for i in range(mu_array.shape[1])])]
    input_units = [str(unit) for unit in cfg.get("input_units", [""] * len(input_names))]
    inputs = [
        {"name": name, "unit": unit}
        for name, unit in zip(input_names, input_units)
    ]
    ports = {
        "fields": list(cfg["field_arrays"]),
        "field_sizes": [int(size) for size in sizes0],
        "n_points": n_points,
        "layout": "snapshot",
        "inputs": inputs,
        "samples": samples,
        "resampling": {
            "method": "bbox_normalize + KDTree nearest (geometry_varying G1)",
            "reference_case": f"train/{ids['train'][0]}",
            "ref_stride": stride,
            "match_tol": match_tol,
            "match_distance": stats,
        },
        "reference_mesh": {
            "file": mesh_file.name,
            "n_points": n_points,
            "coordinates": "bbox_normalized",
            "raw_coordinates": "points_raw (physical, same row order)",
            "source_case": f"train/{ids['train'][0]}",
            "ref_stride": stride,
            "connectivity": "not_available",
        },
        "source_config": str(config_path.resolve()),
    }
    (output_dir / "ports.json").write_text(
        json.dumps(ports, indent=2, ensure_ascii=False), encoding="utf8")
    (output_dir / "inputs.json").write_text(
        json.dumps({"names": input_names, "units": input_units}, indent=2),
        encoding="utf8",
    )
    result = {
        "status": "ok",
        "output_dir": str(output_dir.resolve()),
        "fields": ports["fields"],
        "field_sizes": ports["field_sizes"],
        "n_points": n_points,
        "n_columns": n_points * width,
        "ref_stride": stride,
        "reference_mesh": str(mesh_file.resolve()),
        "splits": stats,
        "ports": str((output_dir / "ports.json").resolve()),
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(f"dataset -> {output_dir} ({result['elapsed_s']}s)", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--ref-stride", type=int, default=None,
                        help="override the config ref_stride (default: config)")
    parser.add_argument("--match-tol", type=float, default=0.05,
                        help="normalized match distance flagging resampling error")
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    if args.ref_stride is not None and args.ref_stride < 1:
        parser.error("--ref-stride must be at least 1")
    result = build(args.config, args.output_dir, args.ref_stride, args.match_tol)
    if args.json_out:
        write_result(args.json_out, result)


if __name__ == "__main__":
    main()
