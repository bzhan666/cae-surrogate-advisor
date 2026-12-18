"""Adapters for common CAE formats that `linearity_check.py` cannot read directly.

Supported:
  cgns      CFD mesh/fields via pyvista (VTK CGNS reader); can export VTU
  tfrecord  DeepMind MeshGraphNet-style TFRecords (meta.json + raw-byte fields)
  d3plot    LS-DYNA binary via the optional `lasso-python` package

Usage:
  python format_adapters.py --file case.cgns
  python format_adapters.py --file case.cgns --to-vtu case.vtu
    (multi-leaf CGNS writes case_leaves/leaf_XXXX.vtu)
  python format_adapters.py --file train.tfrecord --max-records 2 --to-npz out.npz
  python format_adapters.py --file d3plot

This is an adapter/audit helper: it reports arrays, shapes and ranges, and can
convert to VTU/NPZ. It does not fit a surrogate.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pyvista as pv

try:
    from .result_contract import write_result
except ImportError:
    from result_contract import write_result  # type: ignore[no-redef]


def _range(a):
    a = np.asarray(a)
    if a.size == 0:
        return "empty"
    return f"{float(np.nanmin(a)):.6g}..{float(np.nanmax(a)):.6g}"


def _collect_leaves(obj):
    """Recursively collect UnstructuredGrid/PolyData leaf blocks from a
    MultiBlock tree (CGNS files naturally nest zones/blocks)."""
    leaves = []
    if isinstance(obj, pv.MultiBlock):
        for i in range(obj.n_blocks):
            blk = obj[i]
            if blk is None:
                continue
            if isinstance(blk, pv.MultiBlock):
                leaves.extend(_collect_leaves(blk))
            else:
                leaves.append(blk)
    else:
        leaves.append(obj)
    return leaves


def _save_leaf_export(leaves, target):
    """Save a mesh tree without asking MultiBlock to write a single VTU."""
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    suffix = target.suffix.lower()

    if suffix in (".vtm", ".vtmb", ".vtkhdf"):
        pv.MultiBlock(leaves).save(target)
        print(f"  written MultiBlock -> {target}")
        return [target]

    if len(leaves) == 1:
        leaves[0].save(target)
        print(f"  written -> {target}")
        return [target]

    if suffix not in (".vtu", ".vtp", ".vtk"):
        raise SystemExit(
            "multi-leaf export requires .vtm/.vtmb/.vtkhdf or a VTU stem"
        )

    out_dir = target.parent / f"{target.stem}_leaves"
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for i, leaf in enumerate(leaves):
        if isinstance(leaf, pv.UnstructuredGrid):
            suffix = ".vtu"
        elif isinstance(leaf, pv.PolyData):
            suffix = ".vtp"
        elif isinstance(leaf, pv.ImageData):
            suffix = ".vti"
        elif isinstance(leaf, pv.StructuredGrid):
            suffix = ".vts"
        elif isinstance(leaf, pv.RectilinearGrid):
            suffix = ".vtr"
        else:
            suffix = ".vtk"
        leaf_path = out_dir / f"leaf_{i:04d}{suffix}"
        leaf.save(leaf_path)
        written.append(leaf_path)
    print(f"  written {len(written)} leaves -> {out_dir}")
    return written


def audit_cgns(path, to_vtu=None):
    obj = pv.read(path)
    print(f"CGNS: {path}")

    leaves = _collect_leaves(obj)
    total_pts = sum(g.n_points for g in leaves)
    total_cells = sum(g.n_cells for g in leaves)
    print(f"  MultiBlock tree -> {len(leaves)} leaf grid(s), "
          f"total points {total_pts:,}, total cells {total_cells:,}")

    for n, g in enumerate(leaves):
        print(f"  leaf {n}: {g.n_points} pts, {g.n_cells} cells, "
              f"type {type(g).__name__}")
        for name in g.point_data:
            a = np.asarray(g.point_data[name])
            print(f"    point_data[{name}] shape {a.shape} range {_range(a)}")
        for name in g.cell_data:
            a = np.asarray(g.cell_data[name])
            print(f"    cell_data[{name}] shape {a.shape} range {_range(a)}")

    if to_vtu:
        _save_leaf_export(leaves, to_vtu)
    return {
        "format": "cgns",
        "leaf_count": len(leaves),
        "total_points": int(total_pts),
        "total_cells": int(total_cells),
        "leaves": [
            {
                "n_points": int(g.n_points),
                "n_cells": int(g.n_cells),
                "point_arrays": sorted(g.point_data.keys()),
                "cell_arrays": sorted(g.cell_data.keys()),
            }
            for g in leaves
        ],
        "exports": [str(to_vtu)] if to_vtu else [],
    }


def audit_tfrecord(path, max_records=1, to_npz=None):
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    import tensorflow as tf

    meta_path = Path(path).with_name("meta.json")
    if not meta_path.exists():
        meta_path = Path(path).parent / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8-sig")) if meta_path.exists() else None
    print(f"TFRecord: {path}")
    if meta is None:
        raise SystemExit(f"{path}: meta.json not found next to the tfrecord")
    fields = meta.get("field_names") or list(meta.get("features", {}))
    spec = {k: tf.io.FixedLenFeature([], tf.string) for k in fields}
    ds = tf.data.TFRecordDataset(str(path))
    first = {}
    records_read = 0
    for i, rec in enumerate(ds.take(max_records)):
        ex = tf.io.parse_single_example(rec, spec)
        print(f"  record {i + 1}")
        records_read += 1
        for k in fields:
            raw = ex[k].numpy()
            if k not in meta.get("features", {}):
                print(f"    {k}: {len(raw)} bytes (no feature spec)")
                continue
            spec_k = meta["features"][k]
            dtype = np.dtype(spec_k.get("dtype", "float32"))
            arr = np.frombuffer(raw, dtype=dtype).reshape(spec_k["shape"])
            print(f"    {k}: shape {arr.shape} {arr.dtype} "
                  f"type {spec_k.get('type')} range {_range(arr)}")
            first[k] = arr
    if to_npz:
        np.savez_compressed(to_npz, **first)  # type: ignore[arg-type]
        print(f"  written -> {to_npz} ({len(first)} arrays)")
    return {
        "format": "tfrecord",
        "records_read": records_read,
        "fields": {
            name: {"shape": list(arr.shape), "dtype": str(arr.dtype)}
            for name, arr in first.items()
        },
        "exports": [str(to_npz)] if to_npz else [],
    }


def audit_d3plot(path, to_npz=None):
    try:
        from lasso.dyna import D3plot
    except ImportError as exc:
        raise SystemExit(
            "d3plot requires the optional lasso-python package:\n"
            "  python -m pip install lasso-python"
        ) from exc
    d3 = D3plot(str(path))
    print(f"D3plot: {path}")
    names = getattr(d3, "array_names", None)
    if names is None:
        names = list(getattr(d3, "arrays", {}).keys())
    print(f"  arrays: {len(names)}")
    out = {}
    for name in names:
        try:
            a = np.asarray(d3.arrays[name])
        except Exception:
            continue
        print(f"  {name}: shape {a.shape} range {_range(a)}")
        out[name] = a
    if to_npz:
        np.savez_compressed(to_npz, **out)  # type: ignore[arg-type]
        print(f"  written -> {to_npz} ({len(out)} arrays)")
    return {
        "format": "d3plot",
        "array_count": len(out),
        "arrays": {
            name: {"shape": list(value.shape), "dtype": str(value.dtype)}
            for name, value in out.items()
        },
        "exports": [str(to_npz)] if to_npz else [],
    }


def detect(path):
    low = str(path).lower()
    if low.endswith(".cgns"):
        return "cgns"
    if low.endswith((".tfrecord", ".tfrec")):
        return "tfrecord"
    if "d3plot" in low:
        return "d3plot"
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--file", required=True)
    ap.add_argument("--format", default="auto",
                    choices=["auto", "cgns", "tfrecord", "d3plot"])
    ap.add_argument("--max-records", type=int, default=1)
    ap.add_argument(
        "--to-vtu",
        default=None,
        help="VTU target; multi-leaf meshes write a sibling <stem>_leaves directory",
    )
    ap.add_argument("--to-npz", default=None)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()
    fmt = args.format if args.format != "auto" else detect(args.file)
    if fmt is None:
        raise SystemExit(f"cannot detect format for {args.file}; use --format")
    if fmt == "cgns":
        result = audit_cgns(args.file, args.to_vtu)
    elif fmt == "tfrecord":
        result = audit_tfrecord(args.file, args.max_records, args.to_npz)
    else:
        result = audit_d3plot(args.file, args.to_npz)
    if args.json_out:
        write_result(args.json_out, result)


if __name__ == "__main__":
    main()
