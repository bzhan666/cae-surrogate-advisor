"""G0 audit for Twin Builder data packages (advisor-side, no fitting).

Auto-detects the package type and prints the audit tables the skill needs:

  static-rom     Snapshots/*.bin + doe.csv + settings.json
                 (Static ROM Builder: 8-byte count header + float64)
  dynamic-rom    <scenario>/<scenario>_exc.csv + _out.csv
                 (';' separated time series from Dynamic ROM Builder)
  lpv            dataInfo.txt + *.txt training files
                 ('//' header + '#' names, TimeStep/flowtime + outputs)
  thermal-id     Input_PortNames.txt + *.out step responses + FitErrorInfo.txt
                 (Thermal Model Identification / TDVF)

Usage:
  python g0_audit.py --dir <package folder>

This is a G0/G1 *diagnostic* tool: it reports ranks, POD spectra and LOO
numbers. It never builds or trains a ROM.
"""
import argparse
import glob
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

try:
    from .g1_linearity import (
        evaluate_response_surface_degree,
        parse_rom_header,
        poly_design_matrix,
    )
except ImportError:
    HERE = Path(__file__).resolve().parent
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    from g1_linearity import (  # type: ignore[no-redef]
        evaluate_response_surface_degree,
        parse_rom_header,
        poly_design_matrix,
    )


def natural_key(path):
    return [int(t) if t.isdigit() else t.lower()
            for t in re.split(r"(\d+)", os.path.basename(path))]


def read_table(path):
    """Generic numeric table: ';' / ',' / whitespace, skips '//' and '#'."""
    rows, header = [], None
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        s = line.strip()
        if not s or s.startswith(("#", "//")):
            if s.startswith("//") and header is None:
                toks = [t.strip() for t in s[2:].split(";") if t.strip()]
                if toks and not toks[0].replace(".", "").isdigit():
                    header = toks
            continue
        delim = ";" if ";" in s else ("," if "," in s else None)
        toks = [t.strip() for t in s.split(delim)] if delim else s.split()
        try:
            rows.append([float(t) for t in toks])
        except ValueError:
            if header is None:
                header = toks
    if not rows:
        raise SystemExit(f"{path}: no numeric rows")
    n = {len(r) for r in rows}
    if len(n) != 1:
        raise SystemExit(f"{path}: ragged rows {sorted(n)}")
    return header, np.asarray(rows)


def pod_report(X, prefix="  "):
    mu = X.mean(axis=0)
    _, S, _ = np.linalg.svd(X - mu, full_matrices=False)
    ev = S ** 2 / max((S ** 2).sum(), 1e-300)
    cum = np.cumsum(ev)
    print(f"{prefix}POD energy first 5: {np.round(ev[:5], 6)}")
    print(f"{prefix}modes for 99%/99.9%: "
          f"{int(np.searchsorted(cum, 0.99) + 1)} / "
          f"{int(np.searchsorted(cum, 0.999) + 1)}")
    return mu, S, ev


def loo_affine(U, Y):
    if U.ndim == 1:
        U = U[:, None]
    errs, absd = [], []
    for i in range(len(Y)):
        m = np.arange(len(Y)) != i
        xt = U[m]
        mu = xt.mean(axis=0)
        sd = xt.std(axis=0)
        act = sd > 0
        A, _ = poly_design_matrix(xt, mu, sd, act, degree=1, affine=True)
        b, *_ = np.linalg.lstsq(A, Y[m], rcond=None)
        Av, _ = poly_design_matrix(U[i:i + 1], mu, sd, act, degree=1, affine=True)
        pred = Av @ b
        absd.append(float(np.linalg.norm(pred - Y[i])))
        if np.linalg.norm(Y[i]) > 1e-12:
            errs.append(float(np.linalg.norm(pred - Y[i]) / np.linalg.norm(Y[i])))
    return (max(errs) if errs else float("nan"),
            float(np.mean(errs)) if errs else float("nan"),
            max(absd), len(Y) - len(errs))


def read_doe(path):
    """DOE table whose first column may be a snapshot filename."""
    lines = [
        line.strip()
        for line in Path(path).read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    header = [t.strip() for t in lines[0].split(";")]
    raw = [[t.strip() for t in line.split(";")] for line in lines[1:]]
    keep = [i for i in range(len(header))
            if all(_is_float(r[i]) for r in raw if i < len(r))]
    names = [header[i] for i in keep] or [f"in{j}" for j in range(len(keep))]
    rows = np.asarray([[float(r[i]) for i in keep] for r in raw])
    return names, rows


def _is_float(s):
    try:
        float(s)
        return True
    except ValueError:
        return False


def audit_static_rom(d):
    snaps = sorted(glob.glob(os.path.join(d, "Snapshots", "*.bin")), key=natural_key)
    if not snaps:
        return False
    doe_path = os.path.join(d, "doe.csv")
    if not os.path.exists(doe_path):
        return False
    print(f"\n== Static ROM package: {d} ==")
    names, rows = read_doe(doe_path)
    mats = []
    for f in snaps:
        raw = Path(f).read_bytes()
        count = int(np.frombuffer(raw[:8], dtype="<u8")[0])
        mats.append(np.frombuffer(raw, dtype="<f8", count=count, offset=8))
    X = np.stack(mats)
    print(f"  snapshots {len(snaps)}, payload {X.shape[1]}, "
          f"design points {len(rows)}")
    print(f"  inputs: {names}")
    for j, n in enumerate(names):
        print(f"    {n}: {rows[:, j].min():.6g}..{rows[:, j].max():.6g}")
    pod_report(X)
    rmax, rmean, amax, nzero = loo_affine(rows, X)
    print(f"  affine LOO relL2: max {rmax:.3e} mean {rmean:.3e} "
          f"max|err| {amax:.3e} (zero-output rows {nzero})")
    mag = np.linalg.norm(X, axis=1)
    print(f"  field norm: {mag.min():.3e}..{mag.max():.3e}; "
          f"smallest {os.path.basename(snaps[int(np.argmin(mag))])}")
    settings = os.path.join(d, "settings.json")
    if os.path.exists(settings):
        meta = json.loads(Path(settings).read_text(encoding="utf-8-sig"))
        print(f"  settings: name={meta.get('name')} location={meta.get('location')} "
              f"unit={meta.get('unit')} dim={meta.get('dimensionality')}")
    for rom_path in sorted(glob.glob(os.path.join(d, "roms", "*.rom"))):
        hdr = parse_rom_header(rom_path)
        if hdr is not None:
            learn = hdr.get("svdLearnSnapshots") or hdr.get("buildLearnSnapshots") or []
            print(f"  rom header ({os.path.basename(rom_path)}): "
                  f"modes={hdr.get('nbSvdModes')} sbrelErr={hdr.get('sbrelErr')} "
                  f"sbMaxAbsErr={hdr.get('sbMaxAbsErr')} "
                  f"learn_snapshots={len(learn)}/{len(snaps)}")
    return True


def audit_dynamic_rom(d):
    scenarios = [s for s in sorted(os.listdir(d), key=natural_key)
                 if os.path.isdir(os.path.join(d, s))
                 and os.path.exists(os.path.join(d, s, f"{s}_exc.csv"))]
    if not scenarios:
        return False
    print(f"\n== Dynamic ROM package: {d} ==")
    exc, out = {}, {}
    for s in scenarios:
        _, e = read_table(os.path.join(d, s, f"{s}_exc.csv"))
        _, o = read_table(os.path.join(d, s, f"{s}_out.csv"))
        exc[s], out[s] = e, o
        t = e[:, 0]
        print(f"  {s}: rows {len(t)} t {t[0]:.4g}..{t[-1]:.4g} "
              f"dt {np.diff(t).min():.3g}/{np.diff(t).max():.3g} "
              f"inputs {e.shape[1]-1} outputs {o.shape[1]-1}")
        print("    in range " + " | ".join(
            f"{e[:, j+1].min():.4g}..{e[:, j+1].max():.4g}"
            for j in range(e.shape[1] - 1)))
    sel = scenarios[:min(3, len(scenarios))]
    for name, data in (("input", exc), ("output", out)):
        M = np.concatenate([data[s][:, 1:] for s in sel], axis=0)
        print(f"  {name} reduction (scenarios {sel}):")
        pod_report(M, prefix="    ")
    return True


def audit_lpv(d):
    info = os.path.join(d, "dataInfo.txt")
    if not os.path.exists(info):
        return False
    print(f"\n== LPV package: {d} ==")
    kv = {}
    for line in Path(info).read_text(encoding="utf-8-sig").splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            kv[k.strip()] = v.strip()
    print(f"  inputs: {kv.get('inputNames')}")
    print(f"  parameter: {kv.get('parameterNames')} "
          f"values {kv.get('parameterValues')}")
    print(f"  outputs: {kv.get('outputNames')}")
    files = [f for f in sorted(glob.glob(os.path.join(d, "*.txt")), key=natural_key)
             if not f.endswith("dataInfo.txt")]
    for f in files:
        _, a = read_table(f)
        t = a[:, 1]
        y = a[:, 2]
        target = y[0] + 0.632 * (y[-1] - y[0])
        i63 = int(np.argmax(y >= target)) if y[-1] != y[0] else 0
        print(f"  {os.path.basename(f):30s} n={len(t):5d} "
              f"t {t[0]:.4g}..{t[-1]:.4g} y {y[0]:.4g}->{y[-1]:.4g} "
              f"tau63 {t[i63]:.4g} s")
    return True


def audit_thermal_id(d):
    ports = os.path.join(d, "Input_PortNames.txt")
    outs = glob.glob(os.path.join(d, "*.out"))
    if not os.path.exists(ports) or not outs:
        return False
    print(f"\n== Thermal Model Identification package: {d} ==")
    lines = [
        line.strip()
        for line in Path(ports).read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    print(f"  inputs: {lines[0] if lines else '?'}")
    print(f"  outputs: {lines[1] if len(lines) > 1 else '?'}")
    for f in sorted(outs, key=natural_key):
        rows = []
        for line in Path(f).read_text(encoding="utf-8-sig").splitlines():
            s = line.strip()
            if not s:
                continue
            toks = s.replace("\t", " ").split()
            try:
                rows.append((float(toks[0]), float(toks[1])))
            except (ValueError, IndexError):
                continue
        a = np.asarray(rows)
        print(f"  {os.path.basename(f):22s} n={len(a):4d} "
              f"t {a[0,0]:.4g}..{a[-1,0]:.4g} "
              f"y {a[0,1]:.4g}->{a[-1,1]:.4g}")
    err = os.path.join(d, "FitErrorInfo.txt")
    if os.path.exists(err):
        print("  FitErrorInfo:")
        for line in Path(err).read_text(encoding="utf-8-sig").splitlines():
            if line.strip():
                print("    " + line.strip())
    return True


def audit_response_surface(d):
    fi = os.path.join(d, "inputs.dat")
    fo = os.path.join(d, "outputs.dat")
    if not (os.path.exists(fi) and os.path.exists(fo)):
        return False
    print(f"\n== Response Surface package: {d} ==")
    hi, X = read_table(fi)
    ho, Y = read_table(fo)
    if len(X) != len(Y):
        raise SystemExit(f"input rows {len(X)} != output rows {len(Y)}")
    print(f"  design points {len(X)}  inputs {hi}  outputs {ho}")
    for j, n in enumerate(hi):
        print(f"    {n}: {X[:, j].min():.6g}..{X[:, j].max():.6g}")
    for j, n in enumerate(ho):
        print(f"    {n}: {Y[:, j].min():.6g}..{Y[:, j].max():.6g}")
    nz = np.linalg.norm(Y, axis=1) > 1e-12
    if (~nz).any():
        print(f"  zero-output points: {int((~nz).sum())} "
              f"(relative error undefined; absolute error shown)")

    best: tuple[int | None, float] = (None, float("inf"))
    for deg in (1, 2, 3):
        try:
            res = evaluate_response_surface_degree(X, Y, ho, degree=deg, affine=True)
        except ValueError as exc:
            print(f"  degree-{deg} LOO skipped ({exc})")
            continue
        rmax = res["fit_max_relL2"]
        rmean = res["fit_mean_relL2"]
        per_out = ", ".join(
            f"{it['name']}={it['fit_relL2']:.3e}" for it in res["per_output"]
        )
        print(f"  degree-{deg} ({res['n_terms']} terms) per-output LOO relL2: "
              f"max {rmax:.3e} mean {rmean:.3e} max|err| {res['max_abs_err']:.3e} "
              f"[{per_out}]")
        if rmax < best[1]:
            best = (deg, rmax)
    print(f"  best polynomial degree by per-output LOO: {best[0]} (max {best[1]:.3e})")
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True, help="package folder to audit")
    args = ap.parse_args()
    d = Path(args.dir)
    if not d.is_dir():
        raise SystemExit(f"not a directory: {d}")
    found = False
    candidates = [d]
    for sub in sorted(d.glob("2_TwinBuilder_files/*")):
        if sub.is_dir():
            candidates.append(sub)
    # Workshop roots place the package at depth 1 (`WS13.2/Input files`,
    # `WS13.3/2_TwinBuilder_files/<case>`, `WS11.2/data`) as often as at
    # depth 2 under 2_TwinBuilder_files.
    for pattern in ("*", "*/*", "*/*/*"):
        for sub in sorted(d.glob(pattern)):
            if sub.is_dir() and sub not in candidates:
                candidates.append(sub)
    for cand in candidates:
        for audit in (audit_static_rom, audit_dynamic_rom, audit_lpv,
                      audit_thermal_id, audit_response_surface):
            found = audit(str(cand)) or found
    if not found:
        raise SystemExit(f"no known package layout detected under {d}")


if __name__ == "__main__":
    main()
