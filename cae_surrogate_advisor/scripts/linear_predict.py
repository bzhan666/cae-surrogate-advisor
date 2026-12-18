"""Predict fields from an affine basis written by linearity_check.py (v0.2).

The basis file is self-describing: it carries B, the TRAIN input statistics
and the field layout, so the model is exactly

    field_hat = [1, (mu[active] - mu_mean) / mu_std] @ B

(the intercept is dropped when the fit was run with "affine": false).

Usage:
  python linear_predict.py --basis affine_basis.npz --mu 1.0,2.0,3.0,4.0
  python linear_predict.py --basis affine_basis.npz --mu-file mu.json \
      --template case.vtu --out pred.vtu [--truth truth.vtu]

  --mu         comma-separated input values, in the ORIGINAL input order
               (negative values are fine)
  --mu-file    JSON list, or object with a "values" list
  --template   mesh to copy; predicted arrays are written as point_data
  --out        .vtu (needs --template) or .npz (raw prediction)
  --truth      reference VTU; prints per-field relative L2 (roundtrip check)

Constants that were dropped during the fit (columns with zero variance) are
ignored here as well; the intercept already absorbs them.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np


def rel_l2(pred, gt):
    denominator = max(float(np.linalg.norm(gt)), 1e-30)
    return float(np.linalg.norm(pred - gt) / denominator)


def fix_negative_values(argv):
    """argparse reads '--mu -1,2,3' as an option; rewrite it to '--mu=-1,2,3'.

    Signed loads are the norm in CAE data, so this must not depend on the
    user remembering the '=' form.
    """
    out, i = [], 0
    while i < len(argv):
        a = argv[i]
        if a in ("--mu", "--mu-file") and i + 1 < len(argv):
            out.append(f"{a}={argv[i + 1]}")
            i += 2
            continue
        out.append(a)
        i += 1
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--basis", required=True)
    ap.add_argument("--mu", default=None)
    ap.add_argument("--mu-file", default=None)
    ap.add_argument("--template", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--truth", default=None)
    args = ap.parse_args(fix_negative_values(sys.argv[1:]))

    z = np.load(args.basis, allow_pickle=False)
    B = z["B"].astype(np.float64)
    mu_mean, mu_std = z["mu_mean"], z["mu_std"]
    meta = json.loads(str(z["meta"]))
    active = np.asarray(meta["active"], dtype=bool)
    names, sizes = meta["names"], meta["sizes"]
    n_points = int(meta["n_points"])

    if args.mu:
        mu = np.asarray([float(x) for x in args.mu.split(",")], dtype=np.float64)
    elif args.mu_file:
        raw = json.loads(Path(args.mu_file).read_text(encoding="utf-8-sig"))
        mu = np.asarray(raw["values"] if isinstance(raw, dict) else raw,
                        dtype=np.float64).reshape(-1)
    else:
        raise SystemExit("give --mu or --mu-file")
    if mu.size != active.size:
        raise SystemExit(f"expected {active.size} inputs, got {mu.size}")

    a = (mu[active] - mu_mean[active]) / mu_std[active]
    if meta.get("affine", True):
        a = np.concatenate([[1.0], a])
    fields = (a @ B).reshape(n_points, sum(sizes))

    offsets = np.cumsum([0] + sizes)
    print(f"predicted {n_points} nodes x {len(names)} fields from {args.basis}")
    for j, name in enumerate(names):
        col = fields[:, offsets[j]:offsets[j + 1]]
        print(f"  {name}: min {col.min():.6g}  max {col.max():.6g}")

    if args.truth:
        import pyvista as pv
        grid = pv.read(args.truth)
        mask = None
        mname = meta.get("mask_array")
        if mname and mname in grid.point_data:
            mask = np.asarray(grid.point_data[mname]).astype(bool)
        print("relative L2 vs truth:")
        for j, name in enumerate(names):
            if name not in grid.point_data:
                print(f"  {name}: not present in {args.truth} - skipped")
                continue
            gt = np.asarray(grid.point_data[name], dtype=np.float64)
            if gt.ndim == 1:
                gt = gt.reshape(-1, 1)
            p = fields[:, offsets[j]:offsets[j + 1]]
            if mask is not None:
                p, gt = p[mask], gt[mask]
            print(f"  {name}: {rel_l2(p, gt):.3e}")

    if args.out:
        out = Path(args.out)
        if out.suffix.lower() == ".npz":
            np.savez_compressed(out, fields=fields.astype(np.float32),
                                names=np.array(names), sizes=np.array(sizes))
        else:
            if not args.template:
                raise SystemExit("--out .vtu needs --template (a mesh to copy)")
            import pyvista as pv
            grid = pv.read(args.template)
            if grid.n_points != n_points:
                raise SystemExit(f"template has {grid.n_points} points, "
                                 f"basis expects {n_points}")
            for j, name in enumerate(names):
                col = fields[:, offsets[j]:offsets[j + 1]]
                grid.point_data[name + "_pred"] = (
                    col[:, 0] if col.shape[1] == 1 else col).astype(np.float32)
            grid.save(str(out))
        print(f"written -> {out}")


if __name__ == "__main__":
    main()
