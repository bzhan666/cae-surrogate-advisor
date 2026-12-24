"""Fit compact two-exponential LTI ROMs from TDVF step responses."""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import least_squares

try:
    from ..result_contract import write_result
except ImportError:
    _SCRIPTS = Path(__file__).resolve().parent.parent
    if str(_SCRIPTS) not in sys.path:
        sys.path.insert(0, str(_SCRIPTS))
    from result_contract import write_result  # type: ignore[no-redef]


def numeric_table(path: Path) -> np.ndarray:
    rows = []
    for line in path.read_text(errors="replace").splitlines():
        text = line.strip().replace("\t", " ")
        if not text:
            continue
        try:
            rows.append([float(value) for value in text.split()])
        except ValueError:
            pass
    if not rows:
        raise ValueError(f"no numeric rows in {path}")
    return np.asarray(rows, dtype=float)


def read_ports(package: Path) -> tuple[list[str], list[str]]:
    lines = [line.strip() for line in
             (package / "Input_PortNames.txt").read_text(errors="replace").splitlines()
             if line.strip()]
    return lines[0].split(), lines[1].split()


def parse_fit_errors(
    package: Path,
) -> tuple[list[list[int]], list[list[float]]] | None:
    """Vendor order / time-domain error matrices; ``None`` when not shipped.

    Variants fitted with another method keep their error matrix under
    ``Results/FitErrorInfo.txt`` in the frequency domain, which is not the
    time-domain baseline this comparison needs.
    """
    path = package / "FitErrorInfo.txt"
    if not path.is_file():
        return None
    text = path.read_text(errors="replace")
    order_match = re.search(r"(?:Final Order Matrix|Order matrix)\s*:\s*(.*)", text, re.S)
    error_match = re.search(r"Fitting error matrix in time domain\s*:\s*(.*)", text, re.S)

    def numbers(block: str, skip_dimension: bool = False) -> list[list[float]]:
        rows: list[list[float]] = []
        for line in block.splitlines():
            if not line.strip():
                if rows:
                    break
                continue
            try:
                rows.append([float(value) for value in line.split()])
            except ValueError:
                if rows:
                    break
        if skip_dimension and rows:
            rows = rows[1:]
        return rows

    if order_match is None or error_match is None:
        raise ValueError("FitErrorInfo.txt is missing an expected matrix")
    order_rows = [
        [int(value) for value in row]
        for row in numbers(order_match.group(1))
    ]
    return order_rows, numbers(error_match.group(1), True)


def _fit_exponential(t: np.ndarray, delta: np.ndarray, modes: int) -> dict:
    def basis(times: np.ndarray, logs: np.ndarray) -> np.ndarray:
        tau = np.exp(logs)
        return np.column_stack([
            1.0 - np.exp(-times / tau[index])
            for index in range(modes)
        ])

    def residual(logs: np.ndarray) -> np.ndarray:
        basis_values = basis(t, logs)
        gain = np.linalg.lstsq(basis_values, delta, rcond=None)[0]
        return basis_values @ gain - delta

    horizon = max(float(np.max(t)), 1.0)
    starts = [np.linspace(np.log(horizon / 100), np.log(horizon), modes)]
    if modes == 2:
        starts.extend([
            np.log([horizon / 10, horizon]),
            np.log([horizon / 100, horizon / 5]),
        ])
    best: Any = None
    for start in starts:
        result = least_squares(residual, start, max_nfev=2500,
                               xtol=1e-13, ftol=1e-13, gtol=1e-13)
        if best is None or result.cost < best.cost:
            best = result
    if best is None:
        raise RuntimeError("exponential fit did not evaluate any start")
    basis_values = basis(t, best.x)
    gain = np.linalg.lstsq(basis_values, delta, rcond=None)[0]
    prediction = basis_values @ gain
    error = prediction - delta
    return {
        "tau_s": np.exp(best.x).tolist(),
        "coefficients_delta_K": gain.tolist(),
        "dc_gain_delta_K": float(gain.sum()),
        "relL2": float(
            np.linalg.norm(error) / max(float(np.linalg.norm(delta)), 1e-300)
        ),
        "rmse": float(np.sqrt(np.mean(error ** 2))),
        "max_abs": float(np.max(np.abs(error))),
        "prediction": prediction,
    }


def fit_channel(t: np.ndarray, delta: np.ndarray) -> dict:
    """Parsimonious stable exponential fit; reject cancellation-prone two modes."""
    one = _fit_exponential(t, delta, 1)
    two = _fit_exponential(t, delta, 2)
    one_rel = float(one["relL2"])
    two_rel = float(two["relL2"])
    improvement = (one_rel - two_rel) / max(one_rel, 1e-300)
    gain_scale = max(abs(float(one["dc_gain_delta_K"])), 1e-12)
    cancellation = max(
        abs(float(value)) for value in two["coefficients_delta_K"]
    ) > 20.0 * gain_scale
    if improvement >= 0.10 and not cancellation:
        return two
    return one


def fit_package(
    package: Path, zero_tolerance: float, deployable_rel_l2: float = 0.05,
) -> dict:
    if not np.isfinite(deployable_rel_l2) or deployable_rel_l2 <= 0.0:
        raise ValueError("deployable_rel_l2 must be a finite positive number")
    inputs, outputs = read_ports(package)
    official = parse_fit_errors(package)
    official_orders = official[0] if official else []
    official_errors = official[1] if official else []
    rows = []
    for input_index, input_name in enumerate(inputs):
        gains = []
        raw_fits = {}
        for output_index, output_name in enumerate(outputs):
            table = numeric_table(package / f"{input_name}.{output_name}.out")
            time = table[:, 0]
            delta = table[:, 1] - table[0, 1]
            raw_fits[output_name] = (time, delta, fit_channel(time, delta))
            gains.append(raw_fits[output_name][2]["dc_gain_delta_K"])
        reference_gain = max(float(value) for value in gains)
        for output_name in outputs:
            time, delta, fit = raw_fits[output_name]
            gain_ratio = float(fit["dc_gain_delta_K"]) / max(reference_gain, 1e-300)
            selected_order = len(raw_fits[output_name][2]["tau_s"]) if abs(gain_ratio) >= zero_tolerance else 0
            official_order = None
            official_error = None
            if (
                official_orders
                and output_index < len(official_orders)
                and input_index < len(official_orders[output_index])
            ):
                official_order = int(official_orders[output_index][input_index])
            if (
                official_errors
                and output_index < len(official_errors)
                and input_index < len(official_errors[output_index])
            ):
                official_error = float(official_errors[output_index][input_index])
            rows.append({
                "input": input_name,
                "output": output_name,
                "selected_order": selected_order,
                "official_order": official_order,
                "dc_gain_delta_K": fit["dc_gain_delta_K"],
                "gain_ratio": gain_ratio,
                "tau_s": fit["tau_s"],
                "coefficients_delta_K": fit["coefficients_delta_K"],
                "relL2": fit["relL2"] if selected_order else None,
                "rmse": fit["rmse"],
                "max_abs": fit["max_abs"],
                "official_time_fit_error": official_error,
                "open_over_official_error_ratio": (
                    fit["relL2"] / official_error
                    if selected_order and official_error not in (None, 0.0) else None
                ),
                "prediction": fit["prediction"].tolist(),
                "time": time.tolist(),
            })
    retained = [row for row in rows if row["selected_order"]]
    retained_max = max((row["relL2"] for row in retained), default=None)
    return {
        "package": str(package),
        "inputs": inputs,
        "outputs": outputs,
        "channels": rows,
        "retained_channels": len(retained),
        "retained_relL2_max": retained_max,
        "retained_relL2_mean": float(np.mean([row["relL2"] for row in retained])) if retained else None,
        "selected_deployable": bool(
            retained and retained_max is not None and retained_max <= deployable_rel_l2
        ),
        "deployable_threshold": deployable_rel_l2,
        "deployable_basis": "retained_channel_step_fit",
        "official_comparison_status": "compared" if official else "missing",
        "domain_guard": {
            "policy": "time_domain_only",
            "source_excitation": "unit_step",
            "time_range": [
                min(row["time"][0] for row in rows),
                max(row["time"][-1] for row in rows),
            ],
            "input_ranges": None,
            "note": (
                "The fit is identified from unit-step responses; no amplitude "
                "input ranges were sampled. Validate amplitude separately and "
                "treat the reported time range as the fitted horizon."
            ),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--package", required=True, type=Path)
    ap.add_argument("--zero-tolerance", type=float, default=0.002)
    ap.add_argument("--deployable-rel-l2", type=float, default=0.05,
                    help="retained_relL2_max must not exceed this to be deployable")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    result = fit_package(args.package, args.zero_tolerance, args.deployable_rel_l2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_result(args.out, result)
    print(json.dumps({key: result[key] for key in
                      ("retained_channels", "retained_relL2_max", "retained_relL2_mean",
                       "selected_deployable", "deployable_basis", "deployable_threshold")}))


if __name__ == "__main__":
    main()
