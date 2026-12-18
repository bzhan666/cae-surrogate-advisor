"""G1 gate for Twin Builder Static ROM and Response Surface packages.

Supports two package types without requiring a VTU/VTP mesh export:

1. "response_surface":
   Reads inputs.dat + outputs.dat (semicolon-separated tables).
   Evaluates train-only standardized affine fit (and optional degree 1..3
   complete polynomial diagnostics with combinations_with_replacement)
   using either leave-one-out ("evaluation": "loo") or explicit zero-based
   "train_indices" / "validation_indices".
   Per-output pooled relative L2 is computed across non-zero target rows;
   zero-output points are excluded from relative error and reported with
   absolute error.

2. "static_rom":
   Reads Snapshots/*.bin (8-byte <u8 count header + float64 payload),
   doe.csv and settings.json.
   Split resolution order:
   - explicit "train_indices" / "validation_indices" when provided;
   - "evaluation": "loo" when explicitly requested;
   - roms/*.rom header "svdLearnSnapshots" (or "buildLearnSnapshots") when a
     .rom file is present;
   - fallback to deterministic leave-one-out ("loo").

Writes a basis .npz compatible with scripts/linear_predict.py.
"""
from __future__ import annotations

import argparse
import glob
import itertools
import json
import os
import re
import struct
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


def natural_key(path: str):
    return [
        int(t) if t.isdigit() else t.lower()
        for t in re.split(r"(\d+)", os.path.basename(path))
    ]


def _is_float(text: str) -> bool:
    try:
        float(text)
        return True
    except ValueError:
        return False


def read_table(path: str | Path) -> tuple[list[str], np.ndarray]:
    """Generic numeric table: ';' / ',' / whitespace, skips '//' and '#'."""
    rows, header = [], None
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        s = line.strip()
        if not s or s.startswith(("#", "//")):
            if s.startswith("//") and header is None:
                toks = [t.strip() for t in s[2:].split(";") if t.strip()]
                if toks and not _is_float(toks[0]):
                    header = toks
            continue
        delim = ";" if ";" in s else ("," if "," in s else None)
        toks = (
            [t.strip() for t in s.split(delim) if t.strip() != ""]
            if delim
            else s.split()
        )
        try:
            rows.append([float(t) for t in toks])
        except ValueError:
            if header is None:
                header = toks
    if not rows:
        raise SystemExit(f"{path}: no numeric rows")
    ncols = {len(r) for r in rows}
    if len(ncols) != 1:
        raise SystemExit(f"{path}: ragged rows {sorted(ncols)}")
    n = ncols.pop()
    if header is None or len(header) != n:
        header = [f"col{i}" for i in range(n)]
    return header, np.asarray(rows, dtype=np.float64)


def read_doe(path: str | Path) -> tuple[list[str], list[str], np.ndarray]:
    """Read Static ROM doe.csv -> (snapshot_files, input_names, X)."""
    lines = [
        line.strip()
        for line in Path(path).read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    if len(lines) < 2:
        raise SystemExit(f"{path}: empty DOE table")
    header = [t.strip() for t in lines[0].split(";")]
    raw = [[t.strip() for t in line.split(";")] for line in lines[1:]]
    keep = [
        i
        for i in range(len(header))
        if all(_is_float(r[i]) for r in raw if i < len(r))
    ]
    snap_col = 0 if 0 not in keep else None
    snap_names = [
        r[snap_col] if snap_col is not None and len(r) > snap_col else f"snapshot_{idx + 1}.bin"
        for idx, r in enumerate(raw)
    ]
    names = [header[i] for i in keep] or [f"in{j}" for j in range(len(keep))]
    rows = np.asarray([[float(r[i]) for i in keep] for r in raw], dtype=np.float64)
    return snap_names, names, rows


def read_snapshot_bin(path: str | Path) -> np.ndarray:
    raw = Path(path).read_bytes()
    if len(raw) < 8:
        raise SystemExit(f"{path}: truncated snapshot (< 8 bytes)")
    count = int(np.frombuffer(raw[:8], dtype="<u8")[0])
    arr = np.frombuffer(raw, dtype="<f8", count=count, offset=8)
    if arr.size != count:
        raise SystemExit(f"{path}: expected {count} float64 values, got {arr.size}")
    return arr.astype(np.float64, copy=True)


def load_static_rom_package(root: str | Path) -> dict:
    root_path = Path(root)
    doe_path = root_path / "doe.csv"
    snap_dir = root_path / "Snapshots"
    if not doe_path.is_file() or not snap_dir.is_dir():
        for sub in sorted(root_path.glob("2_TwinBuilder_files/*")):
            if (sub / "doe.csv").is_file() and (sub / "Snapshots").is_dir():
                root_path = sub
                doe_path = sub / "doe.csv"
                snap_dir = sub / "Snapshots"
                break
    if not doe_path.is_file() or not snap_dir.is_dir():
        raise SystemExit(f"Static ROM layout not found under {root}")

    snap_names, in_names, X = read_doe(doe_path)
    snap_paths = []
    for sname in snap_names:
        candidate = snap_dir / sname
        if candidate.is_file():
            snap_paths.append(candidate)
    if len(snap_paths) != len(snap_names):
        snap_paths = [
            Path(p)
            for p in sorted(glob.glob(str(snap_dir / "*.bin")), key=natural_key)
        ]
    if len(snap_paths) != len(X):
        raise SystemExit(
            f"{root_path}: snapshot count {len(snap_paths)} != DOE rows {len(X)}"
        )
    Y = np.stack([read_snapshot_bin(p) for p in snap_paths], axis=0)

    settings = {}
    settings_path = root_path / "settings.json"
    if settings_path.is_file():
        settings = json.loads(settings_path.read_text(encoding="utf-8-sig"))
    field_name = str(settings.get("name") or root_path.name or "field")
    dim_list = settings.get("dimensionality") or [1]
    n_comp = int(dim_list[0]) if isinstance(dim_list, list) and dim_list else 1
    payload_size = int(Y.shape[1])
    if n_comp > 0 and payload_size % n_comp == 0:
        n_points = payload_size // n_comp
    else:
        n_comp = 1
        n_points = payload_size

    rom_headers = []
    for rom_file in sorted(root_path.glob("roms/*.rom")):
        hdr = parse_rom_header(rom_file)
        if hdr is not None:
            rom_headers.append((rom_file, hdr))

    return {
        "root": root_path,
        "snap_paths": snap_paths,
        "input_names": in_names,
        "X": X,
        "Y": Y,
        "settings": settings,
        "field_name": field_name,
        "n_points": n_points,
        "n_comp": n_comp,
        "rom_headers": rom_headers,
    }


def parse_rom_header(path: str | Path) -> dict | None:
    """Parse the embedded JSON header at the start of a Static ROM .rom binary."""
    raw = Path(path).read_bytes()
    if len(raw) < 12:
        return None
    try:
        version, json_size = struct.unpack("<II", raw[:8])
    except struct.error:
        return None
    if json_size <= 0 or 8 + json_size > len(raw):
        return None
    chunk = raw[8 : 8 + json_size]
    end = chunk.rfind(b"}")
    if end < 0:
        return None
    try:
        meta = json.loads(chunk[: end + 1].decode("utf-8", errors="replace"))
    except Exception:
        return None
    if not isinstance(meta, dict):
        return None
    meta["_header_version"] = int(version)
    meta["_rom_file"] = str(path)
    return meta


def poly_design_matrix(
    x: np.ndarray,
    mu: np.ndarray,
    sd: np.ndarray,
    active: np.ndarray,
    degree: int = 1,
    affine: bool = True,
) -> tuple[np.ndarray, list[tuple[int, ...]]]:
    """Build complete polynomial design matrix up to `degree` on active inputs."""
    z = (x[:, active] - mu[active]) / sd[active]
    n_rows, n_act = z.shape
    cols = []
    terms: list[tuple[int, ...]] = []
    if affine:
        cols.append(np.ones(n_rows, dtype=np.float64))
        terms.append(())
    for deg in range(1, degree + 1):
        for comb in itertools.combinations_with_replacement(range(n_act), deg):
            col = np.ones(n_rows, dtype=np.float64)
            for idx in comb:
                col = col * z[:, idx]
            cols.append(col)
            terms.append(comb)
    if not cols:
        return np.zeros((n_rows, 0), dtype=np.float64), terms
    return np.column_stack(cols), terms


def evaluate_response_surface_degree(
    X: np.ndarray,
    Y: np.ndarray,
    out_names: list[str],
    degree: int = 1,
    affine: bool = True,
    train_idx: np.ndarray | None = None,
    val_idx: np.ndarray | None = None,
    zero_tol: float = 1e-12,
) -> dict:
    """Evaluate polynomial response surface with per-fold standardization & per-output relL2."""
    n_samples, n_outputs = Y.shape
    is_loo = train_idx is None or val_idx is None
    eval_indices: np.ndarray

    if is_loo:
        preds = np.zeros_like(Y, dtype=np.float64)
        bases = np.zeros_like(Y, dtype=np.float64)
        eval_indices = np.arange(n_samples, dtype=int)
        for i in range(n_samples):
            tr_mask = np.arange(n_samples) != i
            xt, yt = X[tr_mask], Y[tr_mask]
            xv = X[i : i + 1]
            mu = xt.mean(axis=0)
            sd = xt.std(axis=0)
            active = sd > 0
            if not active.any():
                raise ValueError("no input varies in LOO training fold")
            A_tr, _ = poly_design_matrix(xt, mu, sd, active, degree=degree, affine=affine)
            if len(xt) <= A_tr.shape[1]:
                raise ValueError(
                    f"underdetermined degree-{degree} LOO fold: "
                    f"{len(xt)} rows for {A_tr.shape[1]} terms"
                )
            B_fold, *_ = np.linalg.lstsq(A_tr, yt, rcond=None)
            A_va, _ = poly_design_matrix(xv, mu, sd, active, degree=degree, affine=affine)
            preds[i] = (A_va @ B_fold).reshape(-1)
            bases[i] = yt.mean(axis=0)
        mu_full = X.mean(axis=0)
        sd_full = X.std(axis=0)
        active_full = sd_full > 0
        A_design, terms = poly_design_matrix(
            X, mu_full, sd_full, active_full, degree=degree, affine=affine
        )
        B_export, *_ = np.linalg.lstsq(A_design, Y, rcond=None)
        y_eval = Y
    else:
        tr = np.asarray(train_idx, dtype=int)
        va = np.asarray(val_idx, dtype=int)
        xt, yt = X[tr], Y[tr]
        xv, y_eval = X[va], Y[va]
        mu_full = xt.mean(axis=0)
        sd_full = xt.std(axis=0)
        active_full = sd_full > 0
        if not active_full.any():
            raise ValueError("no input varies across train_indices")
        A_design, terms = poly_design_matrix(
            xt, mu_full, sd_full, active_full, degree=degree, affine=affine
        )
        if len(xt) <= A_design.shape[1]:
            raise ValueError(
                f"underdetermined degree-{degree} fit: "
                f"{len(xt)} train rows for {A_design.shape[1]} terms"
            )
        B_export, *_ = np.linalg.lstsq(A_design, yt, rcond=None)
        A_va, _ = poly_design_matrix(
            xv, mu_full, sd_full, active_full, degree=degree, affine=affine
        )
        preds = A_va @ B_export
        bases = np.tile(yt.mean(axis=0), (len(va), 1))
        eval_indices = va

    rank = int(np.linalg.matrix_rank(A_design))
    cond = float(np.linalg.cond(A_design)) if rank == A_design.shape[1] else float("inf")

    per_output = []
    fit_rels = []
    base_rels = []
    max_abs_all = 0.0
    zero_row_mask = np.linalg.norm(y_eval, axis=1) <= zero_tol

    for j, name in enumerate(out_names):
        yj = y_eval[:, j]
        pj = preds[:, j]
        bj = bases[:, j]
        nz = np.abs(yj) > zero_tol
        n_zero = int((~nz).sum())
        abs_err = np.abs(pj - yj)
        max_abs = float(np.max(abs_err)) if len(abs_err) else 0.0
        zero_abs = float(np.max(abs_err[~nz])) if (~nz).any() else 0.0
        max_abs_all = max(max_abs_all, max_abs)
        if nz.any():
            denom = max(float(np.linalg.norm(yj[nz])), 1e-30)
            rf = float(np.linalg.norm(pj[nz] - yj[nz]) / denom)
            rb = float(np.linalg.norm(bj[nz] - yj[nz]) / denom)
            pt_rel = np.abs(pj[nz] - yj[nz]) / np.abs(yj[nz])
            max_pt_rel = float(np.max(pt_rel))
        else:
            rf = float("nan")
            rb = float("nan")
            max_pt_rel = float("nan")
        fit_rels.append(rf)
        base_rels.append(rb)
        per_output.append(
            {
                "name": name,
                "fit_relL2": rf,
                "baseline_relL2": rb,
                "max_point_rel": max_pt_rel,
                "max_abs_err": max_abs,
                "zero_count": n_zero,
                "zero_max_abs_err": zero_abs,
            }
        )

    valid_fit = [r for r in fit_rels if not np.isnan(r)]
    valid_base = [r for r in base_rels if not np.isnan(r)]
    return {
        "degree": degree,
        "evaluation": "loo" if is_loo else "split",
        "n_terms": int(A_design.shape[1]),
        "terms": terms,
        "design_shape": A_design.shape,
        "design_rank": rank,
        "condition_number": cond,
        "per_output": per_output,
        "fit_mean_relL2": float(np.mean(valid_fit)) if valid_fit else float("nan"),
        "fit_max_relL2": float(np.max(valid_fit)) if valid_fit else float("nan"),
        "baseline_mean_relL2": float(np.mean(valid_base)) if valid_base else float("nan"),
        "baseline_max_relL2": float(np.max(valid_base)) if valid_base else float("nan"),
        "max_abs_err": max_abs_all,
        "n_zero_rows": int(zero_row_mask.sum()),
        "eval_indices": eval_indices.tolist(),
        "B": B_export,
        "mu_mean": mu_full,
        "mu_std": sd_full,
        "active": active_full,
    }


def _resolve_split_indices(
    n_total: int,
    cfg: dict,
    rom_headers: list[tuple[Path, dict]] | None = None,
) -> tuple[str, np.ndarray | None, np.ndarray | None, dict | None]:
    """Determine evaluation mode: ('loo'|'split'|'rom_split', train_idx, val_idx, rom_meta)."""
    eval_mode = str(cfg.get("evaluation", "auto")).lower()
    tr_raw = cfg.get("train_indices")
    va_raw = cfg.get("validation_indices", cfg.get("test_indices"))

    if tr_raw is not None:
        tr = np.asarray(sorted({int(i) for i in tr_raw}), dtype=int)
        if (tr < 0).any() or (tr >= n_total).any():
            raise SystemExit(f"train_indices out of range 0..{n_total - 1}")
        if va_raw is not None:
            va = np.asarray(sorted({int(i) for i in va_raw}), dtype=int)
        else:
            tr_set = set(tr.tolist())
            va = np.asarray([i for i in range(n_total) if i not in tr_set], dtype=int)
        if len(va) == 0:
            raise SystemExit("validation_indices is empty")
        return "split", tr, va, None

    if eval_mode == "loo":
        return "loo", None, None, None

    if rom_headers:
        rom_file, hdr = rom_headers[0]
        learn = hdr.get("svdLearnSnapshots") or hdr.get("buildLearnSnapshots")
        if isinstance(learn, list) and learn:
            tr = np.asarray(sorted({int(i) for i in learn}), dtype=int)
            if (tr >= 0).all() and (tr < n_total).all() and len(tr) < n_total:
                tr_set = set(tr.tolist())
                va = np.asarray(
                    [i for i in range(n_total) if i not in tr_set], dtype=int
                )
                return "rom_split", tr, va, {"file": str(rom_file), **hdr}

    return "loo", None, None, (
        {"file": str(rom_headers[0][0]), **rom_headers[0][1]} if rom_headers else None
    )


def run_response_surface_g1(cfg: dict, cfg_path: Path, args) -> None:
    t0 = time.time()
    root = Path(cfg.get("data_root", cfg_path.parent)).expanduser()
    if not root.is_absolute():
        root = (cfg_path.parent / root).resolve()
    fi = root / cfg.get("inputs_file", "inputs.dat")
    fo = root / cfg.get("outputs_file", "outputs.dat")
    if not (fi.is_file() and fo.is_file()):
        raise SystemExit(
            f"Response Surface files not found under {root} "
            f"(expected {fi.name} and {fo.name}); for CSV/TSV scalar tables "
            "omit package_type so the scalar G1 branch is used"
        )

    in_names, X = read_table(fi)
    out_names, Y = read_table(fo)
    if len(X) != len(Y):
        raise SystemExit(f"input rows {len(X)} != output rows {len(Y)}")
    affine = bool(cfg.get("affine", True))
    eval_mode, tr_idx, va_idx, _ = _resolve_split_indices(len(X), cfg)

    if eval_mode == "loo":
        print(
            f"evaluation mode: LOO ({len(X)} design points, "
            f"each fold {len(X) - 1} train / 1 validation)  "
            f"inputs {len(in_names)}  outputs {len(out_names)}"
        )
    else:
        if tr_idx is None or va_idx is None:
            raise ValueError("split evaluation requires train and validation indices")
        print(
            f"train rows {len(tr_idx)} / validation rows {len(va_idx)}  "
            f"inputs {len(in_names)}  outputs {len(out_names)}"
        )

    print("\nG0 per-column range:")
    for j, nm in enumerate(in_names):
        print(f"  input  {nm:24s} [{X[:, j].min():.6g}, {X[:, j].max():.6g}]")
    for j, nm in enumerate(out_names):
        print(f"  output {nm:24s} [{Y[:, j].min():.6g}, {Y[:, j].max():.6g}]")

    ref_x = X if tr_idx is None else X[tr_idx]
    mu0 = ref_x.mean(axis=0)
    sd0 = ref_x.std(axis=0)
    active0 = sd0 > 0
    if not active0.any():
        print(
            "\nVERDICT: N/A - no input varies across the training set; "
            "a parametric response surface is undefined."
        )
        write_result(args.json_out, {
            "kind": "response_surface",
            "evaluation": eval_mode,
            "verdict": "N/A",
            "input_ranges": named_ranges(in_names, ref_x),
            "basis_path": None,
        })
        return

    A0, _ = poly_design_matrix(ref_x, mu0, sd0, active0, degree=1, affine=affine)
    rank0 = int(np.linalg.matrix_rank(A0))
    cond0 = float(np.linalg.cond(A0)) if rank0 == A0.shape[1] else float("inf")
    label = "design matrix (all)" if tr_idx is None else "design matrix (train)"
    print(
        f"\n{label}: {A0.shape[0]} x {A0.shape[1]}, "
        f"numeric rank {rank0}, cond {cond0:.3e}"
    )
    if rank0 < A0.shape[1]:
        print("  WARNING: inputs are collinear - some directions are not identifiable")
    if args.audit:
        print("audit-only mode: G0 report above; no fit performed.")
        write_result(args.json_out, {
            "kind": "response_surface",
            "evaluation": eval_mode,
            "verdict": "AUDIT_ONLY",
            "input_ranges": named_ranges(in_names, ref_x),
            "basis_path": None,
        })
        return

    min_train_len = len(X) - 1 if tr_idx is None else len(tr_idx)
    if min_train_len <= A0.shape[1]:
        print(
            f"\nVERDICT: N/A - {min_train_len} train rows cannot identify "
            f"{A0.shape[1]} coefficients (need > {A0.shape[1]})."
        )
        write_result(args.json_out, {
            "kind": "response_surface",
            "evaluation": eval_mode,
            "verdict": "N/A",
            "n_train": min_train_len,
            "n_test": (
                len(X) - 1
                if tr_idx is None or va_idx is None
                else len(va_idx)
            ),
            "design_rank": rank0,
            "condition_number": cond0,
            "input_ranges": named_ranges(in_names, ref_x),
            "basis_path": None,
        })
        return

    deg1 = evaluate_response_surface_degree(
        X, Y, out_names, degree=1, affine=affine, train_idx=tr_idx, val_idx=va_idx
    )
    if deg1["n_zero_rows"] > 0:
        print(
            f"\nzero-output validation rows: {deg1['n_zero_rows']} "
            f"(excluded from relative error; absolute errors are reported)"
        )
    if np.isnan(deg1["fit_max_relL2"]):
        print(
            "\nVERDICT: N/A - all validation outputs are zero; "
            "relative error is undefined."
        )
        write_result(args.json_out, {
            "kind": "response_surface",
            "evaluation": eval_mode,
            "verdict": "N/A",
            "input_ranges": named_ranges(in_names, ref_x),
            "basis_path": None,
        })
        return

    print(
        f"\nTEST evaluation ({eval_mode.upper()} affine fit | train-mean baseline, per-output):"
    )
    for item in deg1["per_output"]:
        zero_note = (
            f"  (zero pts: {item['zero_count']}, zero|err| {item['zero_max_abs_err']:.3e})"
            if item["zero_count"]
            else ""
        )
        print(
            f"  {item['name']:24s} fit {item['fit_relL2']:.3e}   "
            f"baseline {item['baseline_relL2']:.3e}   "
            f"max|err| {item['max_abs_err']:.3e}{zero_note}"
        )

    fmean = deg1["fit_mean_relL2"]
    fmax = deg1["fit_max_relL2"]
    bmean = deg1["baseline_mean_relL2"]
    bmax = deg1["baseline_max_relL2"]
    print(f"\nfit      : mean relL2 {fmean:.3e} | max relL2 {fmax:.3e}")
    print(f"baseline : mean relL2 {bmean:.3e} | max relL2 {bmax:.3e}")

    # Complete polynomial degree 1..3 diagnostics (Route E preview)
    print("\nPolynomial degree sweep (complete basis with cross terms, per-output relL2):")
    best_deg = (1, fmax)
    for deg in (1, 2, 3):
        try:
            res = (
                deg1
                if deg == 1
                else evaluate_response_surface_degree(
                    X,
                    Y,
                    out_names,
                    degree=deg,
                    affine=affine,
                    train_idx=tr_idx,
                    val_idx=va_idx,
                )
            )
        except ValueError as exc:
            print(f"  degree-{deg}: skipped ({exc})")
            continue
        per_str = ", ".join(
            f"{it['name']}={it['fit_relL2']:.3e}" for it in res["per_output"]
        )
        print(
            f"  degree-{deg} ({res['n_terms']:2d} terms): "
            f"max relL2 {res['fit_max_relL2']:.3e} | "
            f"mean relL2 {res['fit_mean_relL2']:.3e} | "
            f"max|err| {res['max_abs_err']:.3e}  [{per_str}]"
        )
        if res["fit_max_relL2"] < best_deg[1]:
            best_deg = (deg, res["fit_max_relL2"])
    print(
        f"  best polynomial degree by {eval_mode.upper()} max per-output relL2: "
        f"degree {best_deg[0]} ({best_deg[1]:.3e})"
    )

    print(f"\nVERDICT: max per-output test relL2 = {fmax:.3e}")
    if fmax < args.thresh:
        print(
            f"  < {args.thresh:g} -> EXACT affine/linear map: ship the "
            f"affine basis, STOP"
        )
    else:
        if fmax >= 0.9 * bmax:
            print(
                "  WARNING: not better than the train-mean baseline - "
                "check rank/coverage before blaming nonlinearity."
            )
        print(
            f"  >= {args.thresh:g} -> NOT linear: Route E (response surface: "
            f"term-selected polynomial / Kriging / SMT), see G2_ROUTE_SELECTION.md"
        )

    out = (
        Path(args.out)
        if args.out
        else cfg_path.parent / "response_surface_basis.npz"
    )
    meta = {
        "names": out_names,
        "sizes": [1] * len(out_names),
        "n_points": 1,
        "affine": affine,
        "active": deg1["active"].tolist(),
        "n_inputs": len(in_names),
        "package_type": "response_surface",
        "evaluation": eval_mode,
    }
    np.savez_compressed(
        out,
        B=deg1["B"].astype(np.float32),
        mu_mean=deg1["mu_mean"],
        mu_std=deg1["mu_std"],
        meta=np.array(json.dumps(meta)),
    )
    write_result(args.json_out, {
        "kind": "response_surface",
        "input_names": in_names,
        "output_names": out_names,
        "evaluation": eval_mode,
        "verdict": "EXACT" if fmax < args.thresh else "NOT_LINEAR",
        "max_test_relL2": float(fmax),
        "mean_test_relL2": float(fmean),
        "baseline_mean": float(bmean),
        "baseline_max": float(bmax),
        "design_rank": int(rank0),
        "condition_number": float(cond0),
        "n_train": None if tr_idx is None else len(tr_idx),
        "n_test": (
            None if tr_idx is None or va_idx is None else len(va_idx)
        ),
        "input_ranges": named_ranges(in_names, ref_x),
        "output_ranges": named_ranges(out_names, Y),
        "basis_path": str(out.resolve()),
        "selected_degree": int(best_deg[0]),
        "selected_max_relL2": float(best_deg[1]),
    })
    print(f"basis -> {out}")
    print(f"total {time.time() - t0:.1f}s")


def run_static_rom_g1(cfg: dict, cfg_path: Path, args) -> None:
    t0 = time.time()
    root = Path(cfg.get("data_root", cfg_path.parent)).expanduser()
    if not root.is_absolute():
        root = (cfg_path.parent / root).resolve()
    pkg = load_static_rom_package(root)
    X = pkg["X"]
    Y = pkg["Y"]
    in_names = pkg["input_names"]
    field_name = pkg["field_name"]
    n_points = pkg["n_points"]
    n_comp = pkg["n_comp"]
    snap_paths = pkg["snap_paths"]
    affine = bool(cfg.get("affine", True))

    eval_mode, tr_idx, va_idx, rom_meta = _resolve_split_indices(
        len(X), cfg, pkg["rom_headers"]
    )
    if eval_mode == "loo":
        print(
            f"evaluation mode: LOO ({len(X)} snapshots, "
            f"each fold {len(X) - 1} train / 1 validation)  "
            f"inputs {len(in_names)}  payload {Y.shape[1]} "
            f"({n_points} pts x {n_comp} comp)"
        )
    else:
        src_note = (
            f"from {Path(rom_meta['file']).name} svdLearnSnapshots"
            if eval_mode == "rom_split" and rom_meta
            else "explicit split"
        )
        if tr_idx is None or va_idx is None:
            raise ValueError("split evaluation requires train and validation indices")
        print(
            f"train rows {len(tr_idx)} / validation rows {len(va_idx)} ({src_note})  "
            f"inputs {len(in_names)}  payload {Y.shape[1]} "
            f"({n_points} pts x {n_comp} comp)"
        )
    if rom_meta:
        print(
            f"reference .rom: modes={rom_meta.get('nbSvdModes')} "
            f"sbrelErr={rom_meta.get('sbrelErr')} "
            f"sbMaxAbsErr={rom_meta.get('sbMaxAbsErr')}"
        )

    print("\nG0 inputs & snapshot norms:")
    for j, nm in enumerate(in_names):
        if tr_idx is not None and va_idx is not None:
            print(
                f"  {nm:24s} T [{X[tr_idx, j].min():.6g}, {X[tr_idx, j].max():.6g}]  "
                f"V [{X[va_idx, j].min():.6g}, {X[va_idx, j].max():.6g}]"
            )
        else:
            print(f"  {nm:24s} [{X[:, j].min():.6g}, {X[:, j].max():.6g}]")
    norms = np.linalg.norm(Y, axis=1)
    i_min = int(np.argmin(norms))
    print(
        f"  field L2 norm: {norms.min():.3e}..{norms.max():.3e} "
        f"(smallest: {snap_paths[i_min].name})"
    )

    ref_x = X if tr_idx is None else X[tr_idx]
    mu0 = ref_x.mean(axis=0)
    sd0 = ref_x.std(axis=0)
    active0 = sd0 > 0
    if not active0.any():
        print(
            "\nVERDICT: N/A - no input varies across the train snapshots; "
            "superposition cannot be tested."
        )
        write_result(args.json_out, {
            "kind": "static_rom",
            "evaluation": eval_mode,
            "verdict": "N/A",
            "input_ranges": named_ranges(in_names, ref_x),
            "basis_path": None,
        })
        return

    A0, _ = poly_design_matrix(ref_x, mu0, sd0, active0, degree=1, affine=affine)
    rank0 = int(np.linalg.matrix_rank(A0))
    cond0 = float(np.linalg.cond(A0)) if rank0 == A0.shape[1] else float("inf")
    label = "design matrix (all)" if tr_idx is None else "design matrix (train)"
    print(
        f"\n{label}: {A0.shape[0]} x {A0.shape[1]}, "
        f"numeric rank {rank0}, cond {cond0:.3e}"
    )
    if rank0 < A0.shape[1]:
        print("  WARNING: inputs are collinear - some directions are not identifiable")
    if args.audit:
        print("audit-only mode: G0 report above; no fit performed.")
        write_result(args.json_out, {
            "kind": "static_rom",
            "evaluation": eval_mode,
            "verdict": "AUDIT_ONLY",
            "input_ranges": named_ranges(in_names, ref_x),
            "basis_path": None,
        })
        return

    min_train_len = len(X) - 1 if tr_idx is None else len(tr_idx)
    if min_train_len <= A0.shape[1]:
        print(
            f"\nVERDICT: N/A - {min_train_len} train snapshots cannot identify "
            f"{A0.shape[1]} coefficients (need > {A0.shape[1]})."
        )
        write_result(args.json_out, {
            "kind": "static_rom",
            "evaluation": eval_mode,
            "verdict": "N/A",
            "n_train": min_train_len,
            "n_test": (
                len(X) - 1
                if tr_idx is None or va_idx is None
                else len(va_idx)
            ),
            "design_rank": rank0,
            "condition_number": cond0,
            "input_ranges": named_ranges(in_names, ref_x),
            "basis_path": None,
        })
        return

    # SVD spectrum on centered train snapshots
    Y_svd = Y if tr_idx is None else Y[tr_idx]
    k_cache = max(1, min(int(args.svd_max), len(Y_svd)))
    Yc = Y_svd[:k_cache] - Y_svd[:k_cache].mean(axis=0)
    _, S, _ = np.linalg.svd(Yc, full_matrices=False)
    ev = (S ** 2) / max(float((S ** 2).sum()), 1e-300)
    cum = np.cumsum(ev)
    print(
        f"\nSVD spectrum (centered train snapshot energy, {k_cache} of {len(Y_svd)} snapshots):"
    )
    for k in range(min(8, len(ev))):
        print(f"  mode {k + 1}: {ev[k]:.6f}  cumulative {cum[k] * 100:.4f}%")
    m99 = int(min(len(ev), int(np.searchsorted(cum, 0.99)) + 1))
    m999 = int(min(len(ev), int(np.searchsorted(cum, 0.999)) + 1))
    print(f"  modes for 99% / 99.9% energy: {m99} / {m999}")

    # Evaluate affine fit vs train-mean baseline
    zero_tol = 1e-12
    fit_rels, base_rels, abs_errs = [], [], []
    n_zero = 0

    if eval_mode == "loo":
        print("\nTEST evaluation (LOO affine least-squares | train-mean baseline):")
        for i in range(len(X)):
            m = np.arange(len(X)) != i
            xt, yt = X[m], Y[m]
            xv, yv = X[i : i + 1], Y[i]
            mu = xt.mean(axis=0)
            sd = xt.std(axis=0)
            act = sd > 0
            At, _ = poly_design_matrix(xt, mu, sd, act, degree=1, affine=affine)
            B_fold, *_ = np.linalg.lstsq(At, yt, rcond=None)
            Av, _ = poly_design_matrix(xv, mu, sd, act, degree=1, affine=affine)
            pred = (Av @ B_fold).reshape(-1)
            base = yt.mean(axis=0)
            aerr = float(np.linalg.norm(pred - yv))
            abs_errs.append(aerr)
            ynorm = float(np.linalg.norm(yv))
            if ynorm <= zero_tol:
                n_zero += 1
                print(f"  {snap_paths[i].name:18s}: zero-norm snapshot |err| {aerr:.3e}")
            else:
                rf = aerr / ynorm
                rb = float(np.linalg.norm(base - yv) / ynorm)
                fit_rels.append(rf)
                base_rels.append(rb)
        B_export, *_ = np.linalg.lstsq(A0, Y, rcond=None)
    else:
        if tr_idx is None or va_idx is None:
            raise ValueError("split evaluation requires train and validation indices")
        print("\nTEST evaluation (affine least-squares basis | train-mean baseline):")
        xt, yt = X[tr_idx], Y[tr_idx]
        B_export, *_ = np.linalg.lstsq(A0, yt, rcond=None)
        base = yt.mean(axis=0)
        Av, _ = poly_design_matrix(X[va_idx], mu0, sd0, active0, degree=1, affine=affine)
        preds = Av @ B_export
        for k, idx in enumerate(va_idx):
            yv = Y[idx]
            pred = preds[k]
            aerr = float(np.linalg.norm(pred - yv))
            abs_errs.append(aerr)
            ynorm = float(np.linalg.norm(yv))
            if ynorm <= zero_tol:
                n_zero += 1
                print(f"  {snap_paths[idx].name:18s}: zero-norm snapshot |err| {aerr:.3e}")
            else:
                rf = aerr / ynorm
                rb = float(np.linalg.norm(base - yv) / ynorm)
                fit_rels.append(rf)
                base_rels.append(rb)
                print(
                    f"  {snap_paths[idx].name:18s}: {field_name} {rf:.3e} "
                    f"(base {rb:.3e})  |err|_2 {aerr:.3e}"
                )

    if n_zero:
        print(
            f"\nzero-output validation rows: {n_zero} "
            f"(excluded from relative error; absolute errors are reported)"
        )
    if not fit_rels:
        print("\nVERDICT: N/A - all validation snapshots have zero norm.")
        write_result(args.json_out, {
            "kind": "static_rom",
            "evaluation": eval_mode,
            "verdict": "N/A",
            "input_ranges": numeric_ranges(ref_x),
            "basis_path": None,
        })
        return

    fmean = float(np.mean(fit_rels))
    fmax = float(np.max(fit_rels))
    bmean = float(np.mean(base_rels))
    bmax = float(np.max(base_rels))
    print(f"\nfit      : mean relL2 {fmean:.3e} | max relL2 {fmax:.3e} (over {len(fit_rels)} cases)")
    print(f"baseline : mean relL2 {bmean:.3e} | max relL2 {bmax:.3e} (predict the train mean)")

    print(f"\nVERDICT: max per-field test relL2 = {fmax:.3e}")
    if fmax < args.thresh:
        print(
            f"  < {args.thresh:g} -> EXACT affine/linear map: ship the linear "
            f"basis surrogate, STOP"
        )
    else:
        if fmax >= 0.9 * bmax:
            print(
                "  WARNING: not better than the train-mean baseline - the fit "
                "explains nothing; check input rank/coverage before blaming "
                "nonlinearity."
            )
        print(
            f"  >= {args.thresh:g} -> NOT linear: continue to SVD-decay-based route "
            f"selection (Route B POD + EZyRB / SMT when 99.9% modes={m999} << N)"
        )

    out = (
        Path(args.out)
        if args.out
        else cfg_path.parent / "static_rom_affine_basis.npz"
    )
    meta = {
        "names": [field_name],
        "sizes": [n_comp],
        "n_points": n_points,
        "affine": affine,
        "active": active0.tolist(),
        "n_inputs": len(in_names),
        "package_type": "static_rom",
        "evaluation": eval_mode,
    }
    np.savez_compressed(
        out,
        B=B_export.astype(np.float32),
        mu_mean=mu0,
        mu_std=sd0,
        meta=np.array(json.dumps(meta)),
    )
    write_result(args.json_out, {
        "kind": "static_rom",
        "input_names": in_names,
        "output_names": [field_name],
        "evaluation": eval_mode,
        "verdict": "EXACT" if fmax < args.thresh else "NOT_LINEAR",
        "max_test_relL2": float(fmax),
        "mean_test_relL2": float(fmean),
        "baseline_mean": float(bmean),
        "baseline_max": float(bmax),
        "design_rank": int(rank0),
        "condition_number": float(cond0),
        "n_train": None if tr_idx is None else len(tr_idx),
        "n_test": (
            None if tr_idx is None or va_idx is None else len(va_idx)
        ),
        "input_ranges": named_ranges(in_names, ref_x),
        "output_ranges": named_ranges([field_name], Y),
        "basis_path": str(out.resolve()),
    })
    print(f"basis -> {out}")
    print(f"total {time.time() - t0:.1f}s")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--config", required=True, help="JSON config path")
    ap.add_argument("--audit", action="store_true", help="G0 report only; no fit")
    ap.add_argument("--svd-max", type=int, default=200)
    ap.add_argument("--thresh", type=float, default=1e-3)
    ap.add_argument("--out", default=None)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    cfg_path = Path(args.config).expanduser().resolve()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
    pkg = str(cfg.get("package_type", "")).strip().lower()
    if pkg == "response_surface":
        run_response_surface_g1(cfg, cfg_path, args)
    elif pkg == "static_rom":
        run_static_rom_g1(cfg, cfg_path, args)
    else:
        raise SystemExit(
            f"unsupported package_type {pkg!r}; expected "
            f"'response_surface' or 'static_rom'"
        )


if __name__ == "__main__":
    main()
