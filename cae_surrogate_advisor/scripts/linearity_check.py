"""G1 gate tool - affine/linear superposition check for CAE surrogate datasets.

Fits  field_hat = [1, (mu - mu_mean) / mu_std] @ B  by least squares on the
TRAIN split (streaming normal equations), evaluates on TEST, and prints the
SVD spectrum of the centered train snapshot matrix. Config-driven; reader =
pyvista (VTU/VTP).

Config format (JSON):
{
  "data_root": "/data/my_case",
  "manifest":  "manifest.json",                  // optional; defines splits
  "split_key": "split",                          // key holding train/val/test
  "cases":     {"pattern": "samples/{sid}/fields.vtu"},
  "inputs":    {"type": "loads_json", "key": "q4_N"},
  "field_arrays": ["U_m", "S_Pa"],               // concatenated in this order
  "mask_array": "far_field_mask",                // optional
  "affine": true,                                // intercept (gravity/constant)
  "derived": [                                   // optional (v0.2)
    {"name": "von_mises", "type": "von_mises", "from": "S_Pa",
     "order": ["xx", "yy", "zz", "xy", "yz", "xz"]}
  ]
}

Usage:
  python linearity_check.py --config config.json [--audit]
                            [--svd-max 200] [--thresh 1e-3] [--out basis.npz]

  --audit    G0-only inventory report (mesh, fields, splits, input extremes,
             numeric rank); no fit is performed.
  --svd-max  max train snapshots cached for the spectrum (default 200;
             memory ~ svd_max * outputs/case * 4 bytes).
  --thresh   max per-field test relL2 (over field_arrays) below which the map
             counts as exact. Derived quantities are reported but excluded from
             the verdict - they are nonlinear functionals of the fields.

Verdict thresholds: see references/G1_LINEARITY_ROM.md.

v0.2 (see CHANGELOG.md): standardized inputs + numeric-rank report, verdict on
the MAX per-field test relL2 against a train-mean baseline, N/A verdict when
the inputs carry no variation or the fit is underdetermined, a single read
pass with a float32 spectrum cache, optional derived quantities (von Mises),
and a self-describing basis file for scripts/linear_predict.py.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pyvista as pv

try:
    from .result_contract import numeric_ranges, write_result
except ImportError:
    from result_contract import numeric_ranges, write_result  # type: ignore[no-redef]
try:
    from .linearity_common import baseline_warning
except ImportError:
    from linearity_common import baseline_warning  # type: ignore[no-redef]

DEFAULT_VOIGT = ["xx", "yy", "zz", "xy", "yz", "xz"]


def get_nested(d, dotted):
    cur = d
    for k in dotted.split("."):
        cur = cur[k]
    return cur


def von_mises(t):
    """von Mises equivalent stress from an [N, 6] symmetric tensor.

    Shear entries must be tensor components (sigma_xy), not engineering
    shear strains; column order is given by DEFAULT_VOIGT.
    """
    i = {k: n for n, k in enumerate(DEFAULT_VOIGT)}
    xx, yy, zz = t[:, i["xx"]], t[:, i["yy"]], t[:, i["zz"]]
    xy, yz, xz = t[:, i["xy"]], t[:, i["yz"]], t[:, i["xz"]]
    return np.sqrt(0.5 * ((xx - yy) ** 2 + (yy - zz) ** 2 + (zz - xx) ** 2)
                   + 3.0 * (xy ** 2 + yz ** 2 + xz ** 2))


def load_manifest(root, cfg):
    """Return list of rows with sample_id/split, or None if no manifest."""
    if "manifest" not in cfg:
        return None
    man = json.loads((root / cfg["manifest"]).read_text(encoding="utf-8-sig"))
    return man["samples"] if isinstance(man, dict) else man


def rel_l2(pred, gt, lo, hi, mask=None):
    """Relative L2 error of pred[:, lo:hi] against gt[:, lo:hi]."""
    p, g = pred[:, lo:hi], gt[:, lo:hi]
    if mask is not None:
        p, g = p[mask], g[mask]
    denominator = max(float(np.linalg.norm(g)), 1e-30)
    return float(np.linalg.norm(p - g) / denominator)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--audit", action="store_true",
                    help="G0-only inventory report; no fit")
    ap.add_argument("--svd-max", type=int, default=200,
                    help="max train snapshots cached for the SVD spectrum")
    ap.add_argument("--thresh", type=float, default=1e-3,
                    help="max per-field test relL2 below which the map is 'exact'")
    ap.add_argument("--out", default=None,
                    help="basis file (default: <config dir>/affine_basis.npz)")
    ap.add_argument("--json-out", default=None,
                    help="structured result file for MCP callers")
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8-sig"))
    root = Path(cfg["data_root"])
    split_key = cfg.get("split_key", "split")
    manifest_rows = load_manifest(root, cfg)
    t0 = time.time()

    # ---- discover cases + splits ----
    cases = {}
    if manifest_rows is not None:
        for r in manifest_rows:
            cases[r["sample_id"]] = r.get(split_key, "train")
    else:
        for f in sorted(root.glob("samples/*/loads.json")):
            loads = json.loads(f.read_text(encoding="utf-8-sig"))
            sid = loads.get("sample_id", f.parent.name)
            cases[sid] = loads.get(split_key, "train")
    splits: dict[str, list[str]] = {}
    for sid, sp in cases.items():
        splits.setdefault(sp, []).append(sid)
    print("splits:", {k: len(v) for k, v in splits.items()}, flush=True)
    if "train" not in splits or "test" not in splits:
        raise SystemExit("need both a 'train' and a 'test' split (producer manifest)")

    itype = cfg["inputs"]["type"]
    ikey = cfg["inputs"].get("key", "q4_N")
    field_arrays = cfg["field_arrays"]
    mask_name = cfg.get("mask_array")
    affine = bool(cfg.get("affine", True))
    derived = cfg.get("derived", [])
    train_sids, test_sids = splits["train"], splits["test"]

    # ---- inputs first (cheap): extremes, rank, N/A checks ----
    def read_mu(sid):
        if itype == "loads_json":
            loads = json.loads((root / f"samples/{sid}/loads.json").read_text(encoding="utf-8-sig"))
            return np.asarray(get_nested(loads, ikey), dtype=np.float64).reshape(-1)
        if itype == "manifest_key":
            row = next(r for r in manifest_rows if r["sample_id"] == sid)
            return np.asarray(get_nested(row, ikey), dtype=np.float64).reshape(-1)
        raise ValueError(f"unsupported inputs.type {itype}")

    def read_all_mu(split_name, sids):
        mus = [read_mu(s) for s in sids]
        lengths = sorted({m.size for m in mus})
        if len(lengths) > 1:
            raise SystemExit(f"{split_name}: input vectors have inconsistent "
                             f"lengths {lengths}")
        return np.stack(mus) if mus else np.zeros((0, 0))

    mu_train = read_all_mu("train", train_sids)
    mu_test = read_all_mu("test", test_sids)
    d = mu_train.shape[1]
    if d == 0:
        print("\nVERDICT: N/A - the input vector is empty; a parametric "
              "surrogate is undefined for this dataset.")
        write_result(args.json_out, {
            "kind": "fixed_mesh", "verdict": "N/A",
            "evaluation": "split", "input_ranges": {},
            "basis_path": None,
        })
        return
    mu_mean = mu_train.mean(axis=0)
    mu_std = mu_train.std(axis=0)
    active = mu_std > 0
    print(f"\nG0 inputs: dim {d}, train {len(train_sids)} / test {len(test_sids)}")
    for j in range(d):
        note = "  CONSTANT - absorbed by the intercept" if not active[j] else ""
        print(f"  input[{j}] train [{mu_train[:, j].min():.6g}, {mu_train[:, j].max():.6g}]"
              f"  test [{mu_test[:, j].min():.6g}, {mu_test[:, j].max():.6g}]{note}")
    if not active.any():
        print("\nVERDICT: N/A - no input varies across the train split; "
              "superposition cannot be tested. Collect >= 2 distinct "
              "conditions first (see CASE_STUDIES_EXTENDED S7).")
        write_result(args.json_out, {
            "kind": "fixed_mesh", "verdict": "N/A",
            "evaluation": "split", "n_train": len(train_sids),
            "n_test": len(test_sids), "input_ranges": numeric_ranges(mu_train),
            "basis_path": None,
        })
        return

    # ---- design matrix on TRAIN only (standardized inputs) ----
    Z = (mu_train[:, active] - mu_mean[active]) / mu_std[active]
    A = np.column_stack([np.ones(len(train_sids)), Z]) if affine else Z
    n_col = A.shape[1]
    rank = int(np.linalg.matrix_rank(A))
    cond = float(np.linalg.cond(A)) if rank == n_col else float("inf")
    print(f"design matrix (train): {A.shape[0]} x {n_col}, numeric rank {rank}, "
          f"cond {cond:.3e}", flush=True)
    if rank < n_col:
        print("  WARNING: inputs are collinear - some directions are not "
              "identifiable; the fit is minimum-norm and cannot be trusted "
              "along those directions.")
    if args.audit:
        write_result(args.json_out, {
            "kind": "fixed_mesh", "verdict": "AUDIT_ONLY",
            "evaluation": "split", "n_train": len(train_sids),
            "n_test": len(test_sids), "design_rank": rank,
            "condition_number": cond,
            "input_ranges": numeric_ranges(mu_train),
            "basis_path": None,
        })

    # ---- mesh / field layout (first train case fixes the reference) ----
    def read_case(sid, ref=None):
        """Return (Y [N, cols] float64, mask, names, sizes, n_points)."""
        grid = pv.read(root / cfg["cases"]["pattern"].format(sid=sid))
        n_pts = grid.n_points
        arrays, names, sizes = [], [], []
        for name in field_arrays:
            arr = np.asarray(grid.point_data[name], dtype=np.float64)
            if arr.ndim == 1:
                arr = arr.reshape(-1, 1)
            if arr.shape[0] != n_pts:
                raise ValueError(f"{sid}: array '{name}' has {arr.shape[0]} rows "
                                 f"but the mesh has {n_pts} points "
                                 f"(cell_data or ragged arrays?)")
            arrays.append(arr)
            names.append(name)
            sizes.append(arr.shape[1])
        Y = np.concatenate(arrays, axis=1)
        for spec in derived:
            if spec.get("type", "von_mises") != "von_mises":
                raise ValueError(f"unsupported derived type {spec.get('type')}")
            src = spec["from"]
            if src not in field_arrays:
                raise ValueError(f"derived '{spec['name']}': source '{src}' is "
                                 f"not in field_arrays")
            k = field_arrays.index(src)
            lo = sum(sizes[:k])
            hi = lo + sizes[k]
            if hi - lo != 6:
                raise ValueError(f"derived '{spec['name']}': source '{src}' has "
                                 f"{hi - lo} components, need 6")
            order = spec.get("order", DEFAULT_VOIGT)
            t = Y[:, lo:hi][:, [DEFAULT_VOIGT.index(o) for o in order]]
            Y = np.concatenate([Y, von_mises(t).reshape(-1, 1)], axis=1)
            names.append(spec["name"])
            sizes.append(1)
        mask = None
        if mask_name:
            if mask_name not in grid.point_data:
                raise ValueError(f"{sid}: mask_array '{mask_name}' not found in point_data")
            mask = np.asarray(grid.point_data[mask_name]).astype(bool)
        if ref is not None and (names != ref[0] or sizes != ref[1] or n_pts != ref[2]):
            raise ValueError(f"{sid}: layout differs from the first train case "
                             f"(names/sizes/n_points) - this script needs ONE "
                             f"fixed mesh; use geometry_varying_linearity_check.py")
        return Y, mask, names, sizes, n_pts

    Y0, mask0, names0, sizes0, n_pts0 = read_case(train_sids[0])
    ref = (names0, sizes0, n_pts0)
    n_cols = sum(sizes0)
    n_out = n_pts0 * n_cols
    print(f"G0 mesh: {n_pts0} nodes, {n_cols} columns/case "
          f"({', '.join(f'{n}:{s}' for n, s in zip(names0, sizes0))}), "
          f"outputs/case {n_out:,}")
    print("G0 mask: " + (f"{mask_name} ({int(mask0.sum())}/{n_pts0} points)"
                         if mask0 is not None else "none"))
    if args.audit:
        print("audit-only mode: G0 report above; no fit performed.")
        return

    n_train = len(train_sids)
    if n_train <= n_col:
        print(f"\nVERDICT: N/A - {n_train} train cases cannot identify {n_col} "
              f"coefficients (need > {n_col}). Add cases before trusting any "
              f"verdict; the fit would only interpolate the training set.")
        return

    # ---- streaming normal equations on TRAIN (single read pass) ----
    k_cache = max(1, min(args.svd_max, n_train))
    Ycache = np.empty((k_cache, n_out), dtype=np.float32)
    mean_y = np.zeros(n_out, dtype=np.float64)
    C = np.zeros((n_col, n_out), dtype=np.float64)
    for i, sid in enumerate(train_sids):
        Y, _, _, _, _ = read_case(sid, ref)
        y = Y.reshape(-1)
        C += np.outer(A[i], y)
        mean_y += y / n_train
        if i < k_cache:
            Ycache[i] = y
        if (i + 1) % 20 == 0:
            print(f"  train {i+1}/{n_train} ({time.time()-t0:.0f}s)", flush=True)
    G = A.T @ A
    B, *_ = np.linalg.lstsq(G, C, rcond=None)
    print(f"fit done ({time.time()-t0:.0f}s)", flush=True)

    # ---- SVD spectrum of centered train snapshots (economy: Y Y^T eig) ----
    Ycache -= mean_y.astype(np.float32)
    gram = (Ycache @ Ycache.T).astype(np.float64)
    evals = np.clip(np.linalg.eigvalsh(gram)[::-1], 0, None)
    total = evals.sum() or 1.0
    cum = np.cumsum(evals) / total
    print(f"\nSVD spectrum (centered snapshot energy, {k_cache} of {n_train} "
          f"snapshots):", flush=True)
    for k in range(min(12, len(evals))):
        print(f"  mode {k+1}: {evals[k]:.3e}  cumulative {cum[k] * 100:.4f}%",
              flush=True)

    def modes_for(frac):
        return int(min(len(evals), np.searchsorted(cum, frac) + 1))

    print(f"  modes for 99% / 99.9% energy: {modes_for(0.99)} / {modes_for(0.999)}")

    # ---- evaluate on TEST (node-major [N, cols]; slice per field array) ----
    offsets = np.cumsum([0] + sizes0)

    def per_field(pred, gt, mask):
        return [rel_l2(pred, gt, offsets[j], offsets[j + 1], mask)
                for j in range(len(names0))]

    base = mean_y.reshape(n_pts0, n_cols)
    print("\nTEST evaluation (affine least-squares basis | train-mean baseline):",
          flush=True)
    fit_all: list[list[float]] = []
    base_all: list[list[float]] = []
    for sid, mu in zip(test_sids, mu_test):
        Y, mask, _, _, _ = read_case(sid, ref)
        z = (mu[active] - mu_mean[active]) / mu_std[active]
        a = np.concatenate([[1.0], z]) if affine else z
        pred = (a @ B).reshape(n_pts0, n_cols)
        r_fit = per_field(pred, Y, mask)
        r_base = per_field(base, Y, mask)
        fit_all.append(r_fit)
        base_all.append(r_base)
        print(f"  {sid}: " + " | ".join(
            f"{n} {f:.3e} (base {b:.3e})" for n, f, b in zip(names0, r_fit, r_base)),
            flush=True)

    fit_array = np.asarray(fit_all, dtype=float)
    base_array = np.asarray(base_all, dtype=float)
    n_base = len(field_arrays)
    fit_mean, fit_max = float(fit_array[:, :n_base].mean()), float(fit_array[:, :n_base].max())
    base_mean, base_max = float(base_array[:, :n_base].mean()), float(base_array[:, :n_base].max())
    print(f"\nfit      : mean relL2 {fit_mean:.3e} | max relL2 {fit_max:.3e} "
          f"(over field_arrays)")
    print(f"baseline : mean relL2 {base_mean:.3e} | max relL2 {base_max:.3e} "
          f"(predict the train mean)")
    if derived:
        d_fit = float(fit_array[:, n_base:].max())
        print(f"derived  : max relL2 {d_fit:.3e} (informational - NOT part of the verdict)")
        if d_fit >= args.thresh:
            print("  note: a nonlinear functional such as von Mises is not affine in "
                  "the inputs in general (it is a norm of the tensor). Predict the "
                  "tensor and recompute it downstream, or keep it as a surrogate "
                  "target only if this number is small.")

    print(f"\nVERDICT: max per-field test relL2 = {fit_max:.3e}", flush=True)
    if fit_max < args.thresh:
        print(f"  < {args.thresh:g} -> EXACT affine/linear map: ship the linear "
              f"basis surrogate, STOP")
    else:
        warning = baseline_warning(fit_max, fit_mean, base_max, base_mean)
        if warning:
            print(f"  {warning[0]}: {warning[1]}.")
        print(f"  >= {args.thresh:g} -> continue to SVD-decay-based route "
              f"selection (see G1/G2)")

    out = Path(args.out) if args.out else Path(args.config).resolve().parent / "affine_basis.npz"
    meta = {"names": names0, "sizes": sizes0, "n_points": n_pts0,
            "affine": affine, "active": active.tolist(), "n_inputs": int(d),
            "derived": derived, "mask_array": mask_name, "thresh": args.thresh}
    np.savez_compressed(out, B=B.astype(np.float32), mu_mean=mu_mean,
                        mu_std=mu_std, meta=np.array(json.dumps(meta)))
    write_result(args.json_out, {
        "kind": "fixed_mesh",
        "evaluation": "split",
        "verdict": "EXACT" if fit_max < args.thresh else "NOT_LINEAR",
        "max_test_relL2": fit_max,
        "mean_test_relL2": fit_mean,
        "baseline_mean": base_mean,
        "baseline_max": base_max,
        "design_rank": rank,
        "condition_number": cond,
        "n_train": len(train_sids),
        "n_test": len(test_sids),
        "input_ranges": numeric_ranges(mu_train),
        "basis_path": str(out.resolve()),
    })
    print(f"basis -> {out}", flush=True)
    print(f"total {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
