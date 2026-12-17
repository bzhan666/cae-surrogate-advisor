"""Route C reference implementation: first-order ARX dynamics per channel.

Use AFTER the G1 gate returns NOT_LINEAR on transient scalar data
(engine maps, battery thermal, any table where the output depends on the
INPUT HISTORY rather than the instantaneous input).

Physics: many thermal/fluid systems behave like distributed RC networks.
The output responds to input through storage (capacitance) and transport
(resistance), producing a first-order lag per measurement channel:

    y_ch(t+1) = a_ch * y_ch(t) + b_ch * u(t) + c_ch

Three parameters per channel capture:
  a_ch: retention (how much stays in the local storage); a->1 = slow system
  b_ch: input coupling gain
  c_ch: ambient/offset contribution

Derived quantities (interpretable, report them):
  tau_ch   = -dt / ln(a_ch)          time constant (seconds)
  K_ch     = b_ch / (1 - a_ch)       DC gain (steady-state output per unit input)

Protocol (matches case study S8, battery thermal):
  - split time series SEQUENTIALLY (never randomly - this is dynamics)
  - fit on the training segment only
  - evaluate by SEQUENTIAL SIMULATION on the held-out segment
    (feeding predicted, not true, outputs back in)
  - compare against the static affine baseline fitted with the same
    protocol (this reproduces the G1 gate numbers exactly)

Two fit modes:
  shared (default): one [a, b, c] pooled across all channels - 3 total
    parameters. Parsimonious; on S8 it generalizes better under the
    OOD test segment (input coupling is at noise level, so extra
    per-channel freedom mostly fits noise). Reproduces the S8 numbers.
  --per-channel: independent [a, b, c] per channel. Standard ARX form;
    use when channels clearly have distinct time constants and the
    input coupling is well above noise.

Usage:
  python route_fits/fit_arx.py --csv data.csv --time-col 0 --input-cols 5 \
      --output-cols 1,2,3,4 --train-frac 0.5 --out arx_results.json

Exit code 0. Advisor-only: fits a small linear model, never launches
training jobs.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def rel_l2(pred, gt):
    denominator = max(float(np.linalg.norm(gt)), 1e-30)
    return float(np.linalg.norm(pred - gt) / denominator)


def load(path, sep=","):
    lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    header = [c.strip() for c in lines[0].split(sep)]
    data = np.array([[float(v) for v in line.split(sep)] for line in lines[1:]])
    return header, data


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True, help="CSV/TSV table with header row")
    ap.add_argument("--sep", default=",")
    ap.add_argument("--time-col", type=int, default=0)
    ap.add_argument("--input-cols", default="1", help="comma-separated column indices")
    ap.add_argument("--output-cols", default="2,3,4,5",
                    help="comma-separated column indices")
    ap.add_argument("--train-frac", type=float, default=0.5)
    ap.add_argument("--per-channel", action="store_true",
                    help="fit independent [a,b,c] per channel instead of "
                         "one pooled parameter set shared across channels")
    ap.add_argument("--out", default="arx_results.json")
    args = ap.parse_args()

    header, data = load(args.csv, args.sep)
    input_idx = [int(c) for c in args.input_cols.split(",")]
    output_idx = [int(c) for c in args.output_cols.split(",")]
    time_s = data[:, args.time_col]
    U = data[:, input_idx]  # [N, n_in]
    Y = data[:, output_idx]  # [N, n_out]
    n_in = U.shape[1]
    n_ch = Y.shape[1]
    dt = float(np.median(np.diff(time_s)))
    N = data.shape[0]
    if not 0 < args.train_frac < 1:
        raise SystemExit("--train-frac must be strictly between 0 and 1")
    n_train = int(N * args.train_frac)
    if n_train < 2:
        raise SystemExit("training segment needs at least two time steps")
    print(f"loaded {N} steps, dt={dt:.4f}s, "
          f"inputs {n_in} {input_idx}, outputs {n_ch} {output_idx}")
    print(f"sequential split: train {n_train} / test {N - n_train}")

    # ---- fit ARX on train: y(t+1) = a*y(t) + b*u(t) + c ----
    # shared mode: ONE parameter set pooled across channels (S8 default,
    # reproduces the case-study numbers); per-channel mode: independent
    # parameters per channel via row-blocked lstsq.
    n_fit = n_train - 1
    if args.per_channel:
        rows = []
        for ch in range(n_ch):
            A = np.column_stack([Y[:n_fit, ch], U[:n_fit],
                                 np.ones(n_fit)])
            b = Y[1:n_train, ch]
            theta, _, rank, _ = np.linalg.lstsq(A, b, rcond=None)
            rows.append(theta)
            print(f"  ch {ch} ({header[output_idx[ch]] if output_idx[ch] < len(header) else ch}): "
                  f"rank {rank}/{A.shape[1]}  a={theta[0]:.6f}  "
                  f"b={np.array2string(theta[1:1 + n_in], precision=3)}  "
                  f"c={theta[-1]:.4f}")
        a_ret = np.array([r[0] for r in rows])
        b_input = np.vstack([r[1:1 + n_in] for r in rows])
        c_off = np.array([r[-1] for r in rows])
    else:
        A = np.zeros((n_fit * n_ch, 1 + n_in + 1))
        b = np.zeros(n_fit * n_ch)
        for ch in range(n_ch):
            sl = slice(ch * n_fit, (ch + 1) * n_fit)
            A[sl, 0] = Y[:n_fit, ch]      # y(t)
            A[sl, 1:1 + n_in] = U[:n_fit]  # u(t)
            A[sl, -1] = 1.0
            b[sl] = Y[1:n_train, ch]      # y(t+1)
        theta, _, rank, _ = np.linalg.lstsq(A, b, rcond=None)
        a_ret = np.full(n_ch, theta[0])
        b_input = np.tile(theta[1:1 + n_in], (n_ch, 1))
        c_off = np.full(n_ch, theta[-1])
        print(f"  shared fit: rank {rank}/{A.shape[1]}  a={theta[0]:.6f}  "
              f"b={np.array2string(theta[1:1 + n_in], precision=3)}  "
              f"c={theta[-1]:.4f}")

    with np.errstate(divide="ignore", invalid="ignore"):
        tau_s = np.where((a_ret > 0) & (a_ret < 1),
                         -dt / np.log(np.clip(a_ret, 1e-12, 1 - 1e-12)),
                         np.inf)
        dc_gain = np.where(
            np.abs(1 - a_ret[:, None]) > 1e-10,
            b_input / (1 - a_ret[:, None]),
            0.0,
        )
    print(f"  tau (s): {np.round(tau_s, 1).tolist()}")
    print(f"  DC gain by channel/input: {np.round(dc_gain, 6).tolist()}")

    # ---- sequential simulation on test ----
    n_test = N - n_train
    Y_sim = np.zeros((n_test, n_ch))
    Y_sim[0] = Y[n_train]
    for t in range(1, n_test):
        Y_sim[t] = (
            a_ret * Y_sim[t - 1]
            + b_input @ U[n_train + t - 1]
            + c_off
        )

    Y_true = Y[n_train:]
    print(f"\n=== sequential ARX simulation, {n_test} test steps ===")
    rels = []
    for ch in range(n_ch):
        name = header[output_idx[ch]] if output_idx[ch] < len(header) else f"ch{ch}"
        r = rel_l2(Y_sim[:, ch], Y_true[:, ch])
        rmse = float(np.sqrt(np.mean((Y_sim[:, ch] - Y_true[:, ch]) ** 2)))
        rels.append(r)
        print(f"  {name}: relL2 {r:.4f}  rmse {rmse:.4f}")
    mean_rel = float(np.mean(rels))
    max_rel = float(np.max(rels))
    print(f"  mean relL2: {mean_rel:.4f}  max: {max_rel:.4f}")

    # ---- static affine baseline (same protocol: fit on train, test on test)
    # this reproduces the G1 gate numbers and makes the comparison fair ----
    U_tr, Y_tr = U[:n_train], Y[:n_train]
    T_base = np.zeros_like(Y_true)
    base_rels = []
    for ch in range(n_ch):
        th = np.linalg.lstsq(
            np.column_stack([U_tr, np.ones(n_train)]), Y_tr[:, ch],
            rcond=None)[0]
        Y_base = th[:-1] @ U[n_train:].T + th[-1]
        T_base[:, ch] = Y_base
        base_rels.append(rel_l2(Y_base, Y_true[:, ch]))
    print(f"\n  static affine baseline relL2 (G1 protocol): "
          f"{[f'{r:.4f}' for r in base_rels]} (mean {np.mean(base_rels):.4f})")

    result = {
        "model": ("ARX shared (pooled) per-channel application (Route C reference)"
                  if not args.per_channel else
                  "ARX per-channel (Route C reference)"),
        "a_retention": a_ret.tolist(),
        "input_columns": [
            header[i] if i < len(header) else f"col{i}" for i in input_idx
        ],
        "output_columns": [
            header[i] if i < len(header) else f"col{i}" for i in output_idx
        ],
        "b_input_gain": b_input.tolist(),
        "c_offset": c_off.tolist(),
        "tau_seconds": tau_s.tolist(),
        "dc_gain": dc_gain.tolist(),
        "sequential_split": {"train": n_train, "test": n_test},
        "test_relL2_per_channel": rels,
        "test_relL2_mean": mean_rel,
        "test_relL2_max": max_rel,
        "baseline_static_relL2_per_channel": base_rels,
        "baseline_static_relL2_mean": float(np.mean(base_rels)),
        "improvement_vs_static": {
            (header[output_idx[ch]] if output_idx[ch] < len(header) else f"ch{ch}"):
            f"{base_rels[ch] / max(rels[ch], 1e-10):.2f}x"
            for ch in range(n_ch)
        },
    }
    Path(args.out).write_text(json.dumps(result, indent=1), encoding="utf8")
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
