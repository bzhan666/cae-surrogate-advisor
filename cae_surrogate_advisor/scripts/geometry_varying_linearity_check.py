"""G1 gate for GEOMETRY-VARYING datasets (per-case meshes differ).

Companion to `linearity_check.py` (which assumes ONE fixed mesh for all
cases). Use THIS script when node counts differ per case (geometry or
mesh-density variants): raw fields cannot be stacked; every case is matched
onto a fixed reference point set via per-case bbox normalization + KDTree
nearest-neighbor (pattern validated on the NVIDIA Ahmed-body dataset).

Config format (JSON):
{
  "data_root": "/data/ahmed",
  "splits": {
    "train":      {"pattern": "train/{sid}.vtp"},
    "validation": {"pattern": "validation/{sid}.vtp"},
    "test":       {"pattern": "test/{sid}.vtp"}
  },
  "inputs": {
    "type": "info_txt_kv",                  // info_txt_kv | loads_json | manifest_key
    "keys": ["Length", "Width", "Height",
             "GroundClearance", "SlantAngle",
             "FilletRadius", "Velocity", "Re"]
  },
  "field_arrays": ["U", "p", "wallShearStress", "nut", "k", "omega", "yPlus"],
  "affine": true,                            // intercept (gravity/constant)
  "ref_stride": 5
}

inputs.type options:
  info_txt_kv  - <split>_info/<sid>_info.txt with "Key : value" lines
  loads_json   - samples/<sid>/loads.json; either "key": one dotted path
                 that resolves to a scalar or a list (e.g. "q4_N"), or
                 "keys": a list of dotted paths concatenated into one row
                 vector (e.g. ["mach", "alpha_deg", "q4_N"])
  manifest_key - manifest.json rows; same key/keys semantics

Every case must resolve to the same vector length.  A wrong dotted path is
reported with the first offending case instead of silently dropping cases.

Spectrum caveat: the snapshot spectrum is computed from at most --svd-max
snapshots.  With fewer than 30 training snapshots it is rank-limited and
systematically under-reports the number of modes; the verdict carries
"spectrum_rank_limited": true in that case.

Usage:
  python geometry_varying_linearity_check.py --config config.json [--audit]
      [--svd-max 200] [--thresh 1e-3] [--match-tol 0.05] [--out basis.npz]

  --audit      G0-only: reads EVERY case and reports node-count /
               array-length consistency, input extremes and numeric rank.
  --match-tol  normalized match distance above which the verdict is flagged
               as contaminated by nearest-neighbor resampling error.

Verdict thresholds and procedure: references/G1_LINEARITY_ROM.md.

v0.2 (see CHANGELOG.md): fixed the input-dimension bug for loads_json /
manifest_key, standardized inputs + numeric-rank report, verdict on the MAX
per-field test relL2 against a train-mean baseline, match-distance gate, N/A
verdict, robust split discovery, single read pass, full --audit.
"""
import argparse
import difflib
import glob
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

SPECTRUM_RANK_LIMIT = 30

try:
    from .result_contract import numeric_ranges, write_result
except ImportError:
    from result_contract import numeric_ranges, write_result  # type: ignore[no-redef]
try:
    from .linearity_common import baseline_warning
except ImportError:
    from linearity_common import baseline_warning  # type: ignore[no-redef]

pv: Any

try:
    import pyvista as _pv
except ImportError:
    pv = None
else:
    pv = _pv


def get_nested(d, dotted):
    cur = d
    for k in dotted.split("."):
        cur = cur[k]
    return cur


def _record_vector(record, spec) -> np.ndarray:
    """Resolve "key" (one dotted path) or "keys" (concatenated dotted paths)."""
    keys = spec.get("keys")
    if isinstance(keys, list) and keys:
        parts = [np.asarray(get_nested(record, key), dtype=np.float64).reshape(-1)
                 for key in keys]
        return np.concatenate(parts)
    if "key" not in spec:
        raise ValueError('inputs need either "key" or "keys"')
    return np.asarray(get_nested(record, spec["key"]), dtype=np.float64).reshape(-1)


def rel_l2(pred, gt, lo, hi):
    """Relative L2 error of pred[:, lo:hi] against gt[:, lo:hi]."""
    p, g = pred[:, lo:hi], gt[:, lo:hi]
    denominator = max(float(np.linalg.norm(g)), 1e-30)
    return float(np.linalg.norm(p - g) / denominator)


def read_inputs(cfg, root, split, sid):
    it = cfg["inputs"]["type"]
    if it == "info_txt_kv":
        txt = (root / f"{split}_info" / f"{sid}_info.txt").read_text(encoding="utf-8-sig")
        kv = {}
        for line in txt.splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                kv[k.strip()] = float(v.strip())
        return np.array([kv[k] for k in cfg["inputs"]["keys"]], dtype=np.float64)
    if it == "loads_json":
        loads = json.loads((root / "samples" / f"{sid}" / "loads.json")
                           .read_text(encoding="utf-8-sig"))
        return _record_vector(loads, cfg["inputs"])
    if it == "manifest_key":
        rows = json.loads((root / cfg["manifest"]).read_text(encoding="utf-8-sig"))
        rows = rows["samples"] if isinstance(rows, dict) else rows
        row = next(r for r in rows if r["sample_id"] == sid)
        return _record_vector(row, cfg["inputs"])
    raise ValueError(f"unsupported inputs.type {it}")


def read_case(cfg, root, split, sid):
    """Return (pts_norm [N,3], fields [N,C] float64, sizes, L, declared, pts_raw [N,3]).

    ``pts_raw`` keeps the physical coordinates of the same rows so a field
    dataset can ship a reference mesh next to the resampled snapshots.
    """
    f = root / cfg["splits"][split]["pattern"].format(sid=sid)
    if pv is None:
        raise ImportError("pyvista required to read mesh files")
    grid = pv.read(str(f))
    arrays, sizes = [], []
    for name in cfg["field_arrays"]:
        try:
            arr = np.asarray(grid.point_data[name], dtype=np.float64)
        except KeyError as exc:
            available = list(grid.point_data.keys())
            close = difflib.get_close_matches(name, available, n=1, cutoff=0.3)
            hint = f"; did you mean {close[0]!r}?" if close else ""
            raise KeyError(
                f"{f.name}: point array {name!r} not found; available point "
                f"arrays: {available}{hint}"
            ) from exc
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        arrays.append(arr)
        sizes.append(arr.shape[1])
    L = min(a.shape[0] for a in arrays)   # G0 trap: arrays may be shorter
    pts = np.asarray(grid.points, dtype=np.float64)[:L]  # than n_points
    span = np.clip(pts.max(axis=0) - pts.min(axis=0), 1e-12, None)
    pts_norm = (pts - pts.min(axis=0)) / span
    fields = np.concatenate([a[:L] for a in arrays], axis=1)
    return pts_norm, fields, sizes, L, grid.n_points, pts


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--audit", action="store_true",
                    help="G0-only: node-count / array-length consistency report")
    ap.add_argument("--max-train", type=int, default=None)
    ap.add_argument("--max-test", type=int, default=None)
    ap.add_argument("--svd-max", type=int, default=200,
                    help="max train snapshots cached for the SVD spectrum")
    ap.add_argument("--thresh", type=float, default=1e-3,
                    help="max per-field test relL2 below which the map is 'exact'")
    ap.add_argument("--match-tol", type=float, default=0.05,
                    help="normalized match distance above which the verdict is "
                         "flagged as contaminated by resampling error")
    ap.add_argument("--out", default=None,
                    help="basis file (default: <config dir>/affine_basis.npz)")
    ap.add_argument("--json-out", default=None,
                    help="structured result file for MCP callers")
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8-sig"))
    root = Path(cfg["data_root"])
    ref_stride = int(cfg.get("ref_stride", 5))
    affine = bool(cfg.get("affine", True))
    t0 = time.time()

    def split_cases(split):
        """Sample ids of one split; '{sid}' may sit anywhere in the pattern."""
        pattern = cfg["splits"][split]["pattern"]
        full = str(root / pattern)
        if "{sid}" not in pattern:
            return sorted(Path(p).stem for p in glob.glob(full))
        pre, suf = full.split("{sid}", 1)
        sids = []
        for p in sorted(glob.glob(pre + "*" + suf)):
            if not p.startswith(pre) or (suf and not p.endswith(suf)):
                continue
            sids.append(p[len(pre):len(p) - len(suf)] if suf else p[len(pre):])
        return sids

    train_sids = split_cases("train")
    test_sids = split_cases("test")
    if args.max_train:
        train_sids = train_sids[:args.max_train]
    if args.max_test:
        test_sids = test_sids[:args.max_test]
    if not train_sids or not test_sids:
        raise SystemExit(f"empty split: train {len(train_sids)} / test "
                         f"{len(test_sids)} - check the 'pattern' entries")

    # G0 guard: drop cases whose input records are missing (e.g. the Ahmed
    # dataset's case10 has no info file).  The first failure is reported so a
    # wrong key path is visible; a file that exists for no case is an error,
    # not "every case skipped".
    def has_input(split, sid):
        try:
            read_inputs(cfg, root, split, sid)
            return None
        except (OSError, KeyError, StopIteration, ValueError, TypeError) as exc:
            return exc

    def filter_missing(split, sids):
        errors = {s: has_input(split, s) for s in sids}
        missing = [s for s in sids if errors[s] is not None]
        if missing:
            print(f"G0: {len(missing)} {split} case(s) without input records, "
                  f"skipped: {missing[:5]}{'...' if len(missing) > 5 else ''}",
                  flush=True)
            first = errors[missing[0]]
            print(f"   first failure ({missing[0]}): {first}", flush=True)
            if len(missing) == len(sids):
                raise SystemExit(
                    f"every {split} case failed to resolve inputs "
                    f"({type(first).__name__}: {first}); fix inputs.key/keys "
                    f"or the input record layout"
                )
        drop = set(missing)
        return [s for s in sids if s not in drop]

    train_sids = filter_missing("train", train_sids)
    test_sids = filter_missing("test", test_sids)
    if not train_sids or not test_sids:
        raise SystemExit("no cases left after dropping those without inputs")

    # ---- inputs first (cheap): extremes, rank, N/A checks ----
    def read_all_mu(split, sids):
        mus = [read_inputs(cfg, root, split, s) for s in sids]
        lengths = sorted({m.size for m in mus})
        if len(lengths) > 1:
            raise SystemExit(f"{split}: input vectors have inconsistent lengths {lengths}")
        return np.stack(mus) if mus else np.zeros((0, 0))

    mu_train = read_all_mu("train", train_sids)
    mu_test = read_all_mu("test", test_sids)
    d = mu_train.shape[1]
    if d == 0:
        print("\nVERDICT: N/A - the input vector is empty; a parametric "
              "surrogate is undefined for this dataset.")
        write_result(args.json_out, {
            "kind": "geometry_varying", "verdict": "N/A",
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
            "kind": "geometry_varying", "verdict": "N/A",
            "evaluation": "split", "n_train": len(train_sids),
            "n_test": len(test_sids), "input_ranges": numeric_ranges(mu_train),
            "basis_path": None,
        })
        return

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
            "kind": "geometry_varying", "verdict": "AUDIT_ONLY",
            "evaluation": "split", "n_train": len(train_sids),
            "n_test": len(test_sids), "design_rank": rank,
            "condition_number": cond,
            "input_ranges": numeric_ranges(mu_train),
            "basis_path": None,
        })

    # ---- G0 audit over ALL cases ----
    if args.audit:
        for split, sids in (("train", train_sids), ("test", test_sids)):
            declared, arr_len, layouts = [], [], set()
            for sid in sids:
                _, _, sizes, L, decl, _ = read_case(cfg, root, split, sid)
                declared.append(decl)
                arr_len.append(L)
                layouts.add(tuple(sizes))
            mism = sum(1 for a, b in zip(declared, arr_len) if a != b)
            print(f"G0 {split}: {len(sids)} cases | n_points {min(declared)}-"
                  f"{max(declared)} | array rows {min(arr_len)}-{max(arr_len)} | "
                  f"n_points != array rows in {mism} case(s) | channel layouts "
                  f"{len(layouts)}", flush=True)
        print("audit-only mode: G0 report above; done.", flush=True)
        return

    n_train = len(train_sids)
    if n_train <= n_col:
        print(f"\nVERDICT: N/A - {n_train} train cases cannot identify {n_col} "
              f"coefficients (need > {n_col}). Add cases before trusting any "
              f"verdict; the fit would only interpolate the training set.")
        write_result(args.json_out, {
            "kind": "geometry_varying", "verdict": "N/A",
            "evaluation": "split", "n_train": n_train,
            "n_test": len(test_sids), "design_rank": rank,
            "condition_number": cond,
            "input_ranges": numeric_ranges(mu_train),
            "basis_path": None,
        })
        return

    # ---- first case: reference set + dimensions + audit facts ----
    pts_n0, f0, sizes0, L0, declared0, _ = read_case(cfg, root, "train", train_sids[0])
    ref_norm = pts_n0[::ref_stride].copy()
    n_pts, n_cols = ref_norm.shape[0], f0.shape[1]
    n_out = n_pts * n_cols
    print(f"G0: nodes(declared) {declared0} vs arrays {L0} -> "
          f"{'MISMATCH (align to array length)' if declared0 != L0 else 'consistent'}; "
          f"reference points {n_pts}; channels {n_cols}; "
          f"outputs/case {n_out:,}", flush=True)

    # ---- streaming affine fit on TRAIN (single read pass) ----
    k_cache = max(1, min(args.svd_max, n_train))
    Ycache = np.empty((k_cache, n_out), dtype=np.float32)
    mean_y = np.zeros(n_out, dtype=np.float64)
    C = np.zeros((n_col, n_out), dtype=np.float64)
    dist_stats = []
    t1 = time.time()
    for i, sid in enumerate(train_sids):
        if i == 0:
            y = f0[::ref_stride].reshape(-1)
            dist_stats.append((0.0, 0.0))
        else:
            pts_n, fields, sizes, _, _, _ = read_case(cfg, root, "train", sid)
            if sizes != sizes0:
                raise SystemExit(f"{sid}: channel layout {sizes} differs from the "
                                 f"first train case {sizes0}")
            dist, idx = cKDTree(pts_n).query(ref_norm)
            y = fields[idx].reshape(-1)
            dist_stats.append((float(np.median(dist)), float(dist.max())))
        C += np.outer(A[i], y)
        mean_y += y / n_train
        if i < k_cache:
            Ycache[i] = y
        if (i + 1) % 40 == 0:
            med = np.median([x[0] for x in dist_stats])
            print(f"  train {i+1}/{n_train} ({time.time()-t1:.0f}s) "
                  f"match-dist median {med:.4f}", flush=True)
    G = A.T @ A
    B, *_ = np.linalg.lstsq(G, C, rcond=None)
    print(f"affine fit done ({time.time()-t1:.0f}s)", flush=True)

    # ---- SVD spectrum on train (economy: Y Y^T eig) ----
    Ycache -= mean_y.astype(np.float32)
    gram = (Ycache @ Ycache.T).astype(np.float64)
    evals = np.clip(np.linalg.eigvalsh(gram)[::-1], 0, None)
    total = evals.sum() or 1.0
    cum = np.cumsum(evals) / total
    print(f"\nSVD spectrum (centered snapshot energy, {k_cache} of {n_train} "
          f"snapshots):", flush=True)
    for k in range(min(10, len(evals))):
        print(f"  mode {k+1}: {evals[k]:.3e}  cumulative {cum[k]*100:.4f}%",
              flush=True)

    def modes_for(frac):
        return int(min(len(evals), np.searchsorted(cum, frac) + 1))

    modes_99, modes_999 = modes_for(0.99), modes_for(0.999)
    print(f"  modes for 99% / 99.9% energy: {modes_99} / {modes_999}")
    rank_limited = n_train < SPECTRUM_RANK_LIMIT or k_cache < n_train
    if n_train < SPECTRUM_RANK_LIMIT:
        print(f"  NOTE: only {n_train} training snapshots - the spectrum is "
              f"rank-limited; expect more modes with more data. Do not read "
              f"fast decay as evidence that a low-order route suffices.")
    elif rank_limited:
        print(f"  NOTE: spectrum uses {k_cache} of {n_train} snapshots "
              f"(--svd-max); raise it for the final report.")

    # ---- evaluate on TEST ----
    bounds = np.cumsum([0] + sizes0)
    base = mean_y.reshape(n_pts, n_cols)
    names = cfg["field_arrays"]
    print("\nTEST evaluation (affine least-squares basis | train-mean baseline):",
          flush=True)
    fit_all: list[list[float]] = []
    base_all: list[list[float]] = []
    test_dist: list[tuple[float, float]] = []
    for sid, mu in zip(test_sids, mu_test):
        pts_n, fields, sizes, _, _, _ = read_case(cfg, root, "test", sid)
        if sizes != sizes0:
            raise SystemExit(f"{sid}: channel layout {sizes} differs from the "
                             f"first train case {sizes0}")
        dist, idx = cKDTree(pts_n).query(ref_norm)
        test_dist.append((float(np.median(dist)), float(dist.max())))
        gt = fields[idx]
        z = (mu[active] - mu_mean[active]) / mu_std[active]
        a = np.concatenate([[1.0], z]) if affine else z
        pred = (a @ B).reshape(n_pts, n_cols)
        r_fit = [rel_l2(pred, gt, bounds[j], bounds[j + 1]) for j in range(len(names))]
        r_base = [rel_l2(base, gt, bounds[j], bounds[j + 1]) for j in range(len(names))]
        fit_all.append(r_fit)
        base_all.append(r_base)
        print(f"  {sid}: " + " | ".join(
            f"{n} {f:.3e} (base {b:.3e})" for n, f, b in zip(names, r_fit, r_base)),
            flush=True)

    fit_array = np.asarray(fit_all, dtype=float)
    base_array = np.asarray(base_all, dtype=float)
    fit_mean, fit_max = float(fit_array.mean()), float(fit_array.max())
    base_mean, base_max = float(base_array.mean()), float(base_array.max())
    print(f"\nfit      : mean relL2 {fit_mean:.3e} | max relL2 {fit_max:.3e}")
    print(f"baseline : mean relL2 {base_mean:.3e} | max relL2 {base_max:.3e} "
          f"(predict the train mean)")

    all_dist = dist_stats + test_dist
    med_d = float(np.median([x[0] for x in all_dist]))
    max_d = float(np.max([x[1] for x in all_dist]))
    contaminated = max_d > args.match_tol
    print(f"match distance (normalized units): median {med_d:.4f} max {max_d:.4f}")
    match_per_case = [
        {"sid": sid, "split": split, "median": med, "max": mx,
         "exceeds_tolerance": bool(mx > args.match_tol)}
        for split, sids, stats in (
            ("train", train_sids, dist_stats), ("test", test_sids, test_dist),
        )
        for sid, (med, mx) in zip(sids, stats)
    ]
    exceeding = [row["sid"] for row in match_per_case if row["exceeds_tolerance"]]
    if exceeding:
        print(f"  cases above --match-tol {args.match_tol:g}: "
              f"{', '.join(exceeding[:10])}{'...' if len(exceeding) > 10 else ''}")
    if contaminated:
        print(f"  WARNING: max match distance {max_d:.4f} > --match-tol "
              f"{args.match_tol:g}: the nearest-neighbor resampling itself is "
              f"inaccurate for some geometries, so the relL2 above is an UPPER "
              f"BOUND on the nonlinearity, not a clean measurement.")

    print(f"\nVERDICT: max per-field test relL2 = {fit_max:.3e}"
          + (" (contaminated by matching error)" if contaminated else ""), flush=True)
    if fit_max < args.thresh:
        print(f"  < {args.thresh:g} -> EXACT affine/linear map: ship the linear "
              f"basis surrogate, STOP")
    else:
        warning = baseline_warning(fit_max, fit_mean, base_max, base_mean)
        if warning:
            print(f"  {warning[0]}: {warning[1]}.")
        print(f"  >= {args.thresh:g} -> NOT linear: continue to route selection "
              f"(G2); geometry varies per case -> geometry-aware route likely")

    out = Path(args.out) if args.out else Path(args.config).resolve().parent / "affine_basis.npz"
    meta = {"names": names, "sizes": sizes0, "n_points": n_pts, "affine": affine,
            "active": active.tolist(), "n_inputs": int(d), "ref_stride": ref_stride,
            "match_tol": args.match_tol, "thresh": args.thresh}
    np.savez_compressed(out, B=B.astype(np.float32), mu_mean=mu_mean,
                        mu_std=mu_std, ref_norm=ref_norm.astype(np.float32),
                        meta=np.array(json.dumps(meta)),
                        match_distance=np.asarray(all_dist, dtype=np.float64),
                        match_sids=np.asarray(
                            [row["sid"] for row in match_per_case]),
                        match_split=np.asarray(
                            [row["split"] for row in match_per_case]))
    write_result(args.json_out, {
        "kind": "geometry_varying",
        "evaluation": "split",
        "verdict": "EXACT" if fit_max < args.thresh else "NOT_LINEAR",
        "max_test_relL2": fit_max,
        "mean_test_relL2": fit_mean,
        "baseline_mean": base_mean,
        "baseline_max": base_max,
        "design_rank": rank,
        "condition_number": cond,
        "n_train": n_train,
        "n_test": len(test_sids),
        "spectrum_rank_limited": bool(rank_limited),
        "spectrum_snapshots_used": int(min(k_cache, n_train)),
        "spectrum_modes_99": modes_99,
        "spectrum_modes_999": modes_999,
        "input_ranges": numeric_ranges(mu_train),
        "match_distance_median": med_d,
        "match_distance_max": max_d,
        "match_distance_per_case": match_per_case,
        "match_distance_exceeding": exceeding,
        "contaminated_by_matching_error": bool(contaminated),
        "basis_path": str(out.resolve()),
    })
    print(f"basis -> {out}", flush=True)
    print(f"total {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
