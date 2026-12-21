"""G1 gate for SCALAR response tables (.data / CSV / TSV), no mesh required.

Companion to `linearity_check.py` (fixed mesh) and
`geometry_varying_linearity_check.py` (per-case meshes). Use this when the
dataset is a table of QOIs - engine maps, efficiency curves, drag/lift
tables - instead of a field on a mesh.

Supported inputs:
  - Simcenter ROM Builder `.data` tables (`# Table format: XY` + one
    comment line per column + whitespace-separated numbers)
  - CSV / TSV with a header row
  - any whitespace-separated numeric text without a header (columns are
    then named col0..colN)

Config format (JSON):
{
  "files": {
    "train":      "engine_mapping_T.data",
    "validation": "engine_mapping_V.data"
  },
  "input_columns":  ["engine speed [rpm]", "engine load", "spark advance", "AFR"],
  "output_columns": ["eff. Vol", "eff. Ind", "eff. Exh"],
  "affine": true,
  "time_column": null
}

Column selectors may be names (stripped) or zero-based indices. Instead of a
validation file, a single file can be split:
  {"file": "data.csv", "split": {"method": "fraction", "train_fraction": 0.7}}

Usage:
  python scalar_linearity_check.py --config config.json [--audit]
                                   [--thresh 1e-3] [--out basis.npz]

The basis file is compatible with scripts/linear_predict.py (n_points = 1,
one "field" per output), so `linear_predict.py --basis ... --mu ...` predicts
new scalar responses.

verdicts (see references/G1_LINEARITY_ROM.md): max per-output relL2 against
the train-mean baseline; N/A when no input varies or n_train <= n_coef.
"""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np

try:
    from .result_contract import named_ranges, numeric_ranges, write_result
except ImportError:
    from result_contract import (  # type: ignore[no-redef]
        named_ranges,
        numeric_ranges,
        write_result,
    )
try:
    from .linearity_common import baseline_warning
except ImportError:
    from linearity_common import baseline_warning  # type: ignore[no-redef]


def _split_row(line, delim=","):
    if ";" in line:
        return [v.strip() for v in line.split(";") if v.strip() != ""]
    if delim in line:
        return [v.strip() for v in line.split(delim) if v.strip() != ""]
    return line.split()


def _is_number(value):
    try:
        float(value)
    except (TypeError, ValueError):
        return False
    return True


def load_table(path):
    """Return (names, data[n, cols], source note).

    A leading identifier column (for example ``sample_id``) is dropped
    automatically; any other non-numeric column is a hard error naming it.
    """
    text = Path(path).read_text(encoding="utf-8-sig")
    comments, token_rows, header = [], [], None
    delim = ","
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith(("#", "//")):
            comments.append(s.lstrip("#/").strip())
            continue
        if header is None:
            toks = _split_row(s, "\t" if ("\t" in s and "," not in s) else ",")
            try:
                [float(v) for v in toks]
                is_numeric = True
            except ValueError:
                is_numeric = False
            if not is_numeric:
                if "\t" in s and "," not in s:
                    delim = "\t"
                header = toks
                continue
        if "," in s:
            delim = ","
        elif "\t" in s and delim != ",":
            delim = "\t"
        token_rows.append(_split_row(s, delim))
    if not token_rows:
        raise SystemExit(f"{path}: no numeric rows found")
    ncols = {len(r) for r in token_rows}
    if len(ncols) != 1:
        raise SystemExit(f"{path}: ragged rows {sorted(ncols)}")
    n = ncols.pop()
    if header is not None and len(header) != n:
        raise SystemExit(f"{path}: header has {len(header)} names, rows have {n}")
    bad_cols = [
        col for col in range(n)
        if not all(_is_number(row[col]) for row in token_rows)
    ]
    if bad_cols:
        labels = header if header is not None else [f"col{i}" for i in range(n)]
        if bad_cols == [0]:
            print(f"{path}: dropped non-numeric leading column {labels[0]!r}")
            token_rows = [row[1:] for row in token_rows]
            if header is not None:
                header = header[1:]
            n -= 1
        else:
            bad_names = ", ".join(repr(labels[col]) for col in bad_cols)
            raise SystemExit(
                f"{path}: non-numeric column(s) {bad_names}; drop them or "
                "provide numeric data"
            )
    rows = [[float(v) for v in row] for row in token_rows]
    names = header
    if names is None:
        named = [c for c in comments
                 if not re.match(r"table\s+format", c, re.I) and c]
        if len(named) == n:
            names = named
        else:
            names = [f"col{i}" for i in range(n)]
    return names, np.asarray(rows, dtype=np.float64), str(path)


def resolve(names, selector):
    out = []
    for s in selector:
        if isinstance(s, int):
            out.append(s)
            continue
        key = str(s).strip()
        if key in names:
            out.append(names.index(key))
            continue
        match = [i for i, n in enumerate(names) if n.strip() == key]
        if len(match) != 1:
            raise SystemExit(f"column {s!r} not found; available: {names}")
        out.append(match[0])
    return out


def rel_l2(pred, gt):
    denominator = max(float(np.linalg.norm(gt)), 1e-30)
    return float(np.linalg.norm(pred - gt) / denominator)


def load_config(path):
    cfg_path = Path(path).resolve()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
    base = cfg_path.parent

    def resolve_file(value):
        item = Path(value).expanduser()
        return item if item.is_absolute() else (base / item).resolve()

    if "files" in cfg:
        tr = load_table(resolve_file(cfg["files"]["train"]))
        va = load_table(resolve_file(cfg["files"]["validation"]))
    elif "file" in cfg:
        tr = va = load_table(resolve_file(cfg["file"]))
    else:
        raise SystemExit("config needs 'files' or 'file'")
    names = tr[0]
    if names != va[0]:
        raise SystemExit("train and validation columns differ")
    ii = resolve(names, cfg["input_columns"])
    oo = resolve(names, cfg["output_columns"])
    if set(ii) & set(oo):
        raise SystemExit("a column cannot be both input and output")
    return cfg, names, tr[1], va[1], ii, oo


def split_single(cfg, data):
    split = cfg.get("split", {"method": "fraction", "train_fraction": 0.7})
    if split.get("method") == "column":
        return None
    k = int(len(data) * float(split.get("train_fraction", 0.7)))
    return data[:k], data[k:]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--audit", action="store_true",
                    help="G0 report only; no fit")
    ap.add_argument("--thresh", type=float, default=1e-3)
    ap.add_argument("--out", default=None)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()
    t0 = time.time()
    cfg, names, tr, va, ii, oo = load_config(args.config)
    if cfg.get("files") is None:
        parts = split_single(cfg, tr)
        if parts is not None:
            tr, va = parts
    affine = bool(cfg.get("affine", True))
    tcol = cfg.get("time_column")

    xt, yt = tr[:, ii], tr[:, oo]
    xv, yv = va[:, ii], va[:, oo]
    in_names = [names[i] for i in ii]
    out_names = [names[i] for i in oo]
    print(f"train rows {len(xt)} / validation rows {len(xv)}  "
          f"inputs {len(ii)}  outputs {len(oo)}")
    if tcol is not None:
        ti = resolve(names, [tcol])[0]
        dts = np.diff(tr[:, ti])
        print(f"time column '{names[ti]}': {tr[0,ti]:.6g}..{tr[-1,ti]:.6g}, "
              f"dt min/max {dts.min():.6g}/{dts.max():.6g}")

    print("\nG0 per-column range (train | validation):")
    for k, nm in enumerate(in_names + out_names):
        a = (xt if k < len(ii) else yt)[:, k if k < len(ii) else k - len(ii)]
        b = (xv if k < len(ii) else yv)[:, k if k < len(ii) else k - len(ii)]
        print(f"  {nm:28s} T [{a.min():.6g}, {a.max():.6g}]  "
              f"V [{b.min():.6g}, {b.max():.6g}]")

    mu = xt.mean(axis=0)
    sd = xt.std(axis=0)
    active = sd > 0
    if not active.any():
        print("\nVERDICT: N/A - no input varies across the train table; "
              "a parametric response surface is undefined.")
        write_result(args.json_out, {
            "kind": "scalar", "verdict": "N/A", "evaluation": "split",
            "n_train": len(xt), "n_test": len(xv),
            "input_ranges": named_ranges(in_names, xt), "basis_path": None,
        })
        return
    Z = (xt[:, active] - mu[active]) / sd[active]
    A = np.column_stack([np.ones(len(xt)), Z]) if affine else Z
    rank = int(np.linalg.matrix_rank(A))
    print(f"\ndesign matrix (train): {A.shape[0]} x {A.shape[1]}, "
          f"numeric rank {rank}, cond {np.linalg.cond(A):.3e}")
    if rank < A.shape[1]:
        print("  WARNING: inputs are collinear - some directions are not identifiable")
    if args.audit:
        write_result(args.json_out, {
            "kind": "scalar", "verdict": "AUDIT_ONLY",
            "evaluation": "split", "n_train": len(xt), "n_test": len(xv),
            "design_rank": rank, "condition_number": float(np.linalg.cond(A)),
            "input_ranges": named_ranges(in_names, xt), "basis_path": None,
        })
    if args.audit:
        lo, hi = xt.min(axis=0), xt.max(axis=0)
        inside = np.all((xv >= lo - 1e-12) & (xv <= hi + 1e-12), axis=1)
        print(f"validation rows inside train input box: {inside.sum()}/{len(xv)}")
        print("audit-only mode: G0 report above; no fit performed.")
        return
    if len(xt) <= A.shape[1]:
        print(f"\nVERDICT: N/A - {len(xt)} train rows cannot identify "
              f"{A.shape[1]} coefficients (need > {A.shape[1]}).")
        write_result(args.json_out, {
            "kind": "scalar", "verdict": "N/A", "evaluation": "split",
            "n_train": len(xt), "n_test": len(xv), "design_rank": rank,
            "condition_number": float(np.linalg.cond(A)),
            "input_ranges": named_ranges(in_names, xt), "basis_path": None,
        })
        return

    B, *_ = np.linalg.lstsq(A, yt, rcond=None)
    Zv = (xv[:, active] - mu[active]) / sd[active]
    Av = np.column_stack([np.ones(len(xv)), Zv]) if affine else Zv
    pred = Av @ B
    base = np.tile(yt.mean(axis=0), (len(xv), 1))
    nz = np.linalg.norm(yv, axis=1) > 1e-12
    if (~nz).any():
        print(f"\nzero-output validation rows: {int((~nz).sum())} "
              f"(excluded from relative error; absolute errors are reported)")
    if not nz.any():
        print("\nVERDICT: N/A - all validation outputs are zero; "
              "relative error is undefined.")
        write_result(args.json_out, {
            "kind": "scalar", "verdict": "N/A", "evaluation": "split",
            "n_train": len(xt), "n_test": len(xv), "design_rank": rank,
            "condition_number": float(np.linalg.cond(A)),
            "input_ranges": numeric_ranges(xt), "basis_path": None,
        })
        return
    print("\nTEST evaluation (affine fit | train-mean baseline):")
    fit, bl = [], []
    for j, nm in enumerate(out_names):
        rf = rel_l2(pred[nz, j], yv[nz, j])
        rb = rel_l2(base[nz, j], yv[nz, j])
        amax = float(np.max(np.abs(pred[:, j] - yv[:, j])))
        fit.append(rf)
        bl.append(rb)
        print(f"  {nm:28s} fit {rf:.3e}   baseline {rb:.3e}   "
              f"max|err| {amax:.3e}")
    fmean = float(np.mean(fit))
    fmax = float(max(fit))
    bmean = float(np.mean(bl))
    bmax = float(max(bl))
    print(f"\nfit      : mean relL2 {fmean:.3e} | max relL2 {fmax:.3e}")
    print(f"baseline : mean relL2 {bmean:.3e} | max relL2 {bmax:.3e}")
    print(f"\nVERDICT: max per-output test relL2 = {fmax:.3e}")
    if fmax < args.thresh:
        print(f"  < {args.thresh:g} -> EXACT affine/linear map: ship the "
              f"affine basis, STOP")
    else:
        warning = baseline_warning(fmax, fmean, bmax, bmean)
        if warning:
            print(f"  {warning[0]}: {warning[1]}.")
        print(f"  >= {args.thresh:g} -> NOT linear: Route E (response surface) "
              f"or Route B, see G2_ROUTE_SELECTION.md")

    out = (Path(args.out) if args.out
           else Path(args.config).resolve().parent / "scalar_basis.npz")
    meta = {"names": out_names, "sizes": [1] * len(oo), "n_points": 1,
            "affine": affine, "active": active.tolist(), "n_inputs": len(ii)}
    np.savez_compressed(out, B=B.astype(np.float32), mu_mean=mu,
                        mu_std=sd, meta=np.array(json.dumps(meta)))
    write_result(args.json_out, {
        "kind": "scalar",
        "evaluation": "split",
        "verdict": "EXACT" if fmax < args.thresh else "NOT_LINEAR",
        "max_test_relL2": fmax,
        "mean_test_relL2": fmean,
        "baseline_mean": bmean,
        "baseline_max": bmax,
        "design_rank": rank,
        "condition_number": float(np.linalg.cond(A)),
        "n_train": len(xt),
        "n_test": len(xv),
        "input_ranges": named_ranges(in_names, xt),
        "output_ranges": named_ranges(out_names, yt),
        "basis_path": str(out.resolve()),
    })
    print(f"basis -> {out}")
    print(f"total {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
