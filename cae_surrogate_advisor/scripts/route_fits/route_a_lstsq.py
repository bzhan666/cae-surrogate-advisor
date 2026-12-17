"""Route A fitter: least-squares affine field basis (numpy only).

Fit ``field = B @ [1, standardized active inputs]`` on snapshot data and
validate on the provided or held-out parameter points.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

try:
    from ..export_formats.contract import write_fit_result
    from ._dataset import (
        Dataset,
        DatasetError,
        parse_params,
        relative_l2,
        write_result,
    )
except ImportError:
    _SCRIPTS = Path(__file__).resolve().parent.parent
    if str(_SCRIPTS) not in sys.path:
        sys.path.insert(0, str(_SCRIPTS))
    from export_formats.contract import write_fit_result  # type: ignore[no-redef]
    from route_fits._dataset import (  # type: ignore[no-redef]
        Dataset,
        DatasetError,
        parse_params,
        relative_l2,
        write_result,
    )


def _metrics(prediction: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    delta = prediction - truth
    denominator = np.maximum(np.linalg.norm(truth, axis=0), 1e-30)
    per_column = np.linalg.norm(delta, axis=0) / denominator
    return {
        "max": float(per_column.max()),
        "mean": float(per_column.mean()),
        "max_abs": float(np.abs(delta).max()),
        "relative_l2": relative_l2(prediction, truth),
    }


def fit(dataset: Dataset, params: dict) -> dict:
    if dataset.layout != "snapshot":
        raise DatasetError("Route A expects snapshot data (parameters -> fields)")
    mu = np.asarray(dataset.inputs, dtype=float)
    y = np.asarray(dataset.outputs, dtype=float)
    n_samples, n_inputs = mu.shape
    if n_samples < 2:
        raise DatasetError("Route A needs at least two snapshots")
    tolerance = float(params.get("active_tolerance", 1e-12))
    if not np.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("active_tolerance must be a finite non-negative number")
    std = mu.std(axis=0)
    active = std > tolerance
    if not np.any(active):
        raise DatasetError("all inputs are constant; Route A needs one active input")
    mean = mu.mean(axis=0)
    scale = np.where(std > tolerance, std, 1.0)
    standardized = (mu - mean) / scale
    design = np.column_stack([np.ones(n_samples), standardized[:, active]])
    coefficients, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
    if rank < design.shape[1]:
        raise DatasetError(
            "rank-deficient affine design; remove collinear inputs"
        )
    prediction = design @ coefficients
    train_metrics = _metrics(prediction, y)

    validation = None
    if dataset.validation_inputs is not None:
        validation_inputs = np.asarray(dataset.validation_inputs, dtype=float)
        validation_outputs = np.asarray(dataset.validation_outputs, dtype=float)
        z = (validation_inputs - mean) / scale
        validation_design = np.column_stack(
            [np.ones(validation_inputs.shape[0]), z[:, active]]
        )
        validation = _metrics(validation_design @ coefficients, validation_outputs)

    unit = next((value for value in dataset.output_units if value), "")
    model = {
        "model_type": "affine_field_basis",
        "input_names": dataset.input_names,
        "output_names": dataset.output_names,
        "active_inputs": active.tolist(),
        "affine": True,
        "n_points": dataset.n_points,
        "field_sizes": dataset.field_sizes,
        "field_names": dataset.field_names,
        "input_ranges": dataset.input_ranges(),
        "output_ranges": dataset.output_ranges(),
        "unit": unit,
        "validation_source": dataset.validation_source,
        "n_snapshots": n_samples,
        "n_validation": dataset.n_validation,
        "library": "numpy",
        "method": "lstsq",
        "train_metrics": train_metrics,
    }
    if validation is not None:
        model.update({
            "validation_max_relative_l2": validation["max"],
            "validation_mean_relative_l2": validation["mean"],
            "validation_max_absolute_error": validation["max_abs"],
            "validation_metrics": validation,
        })
    arrays = {
        "B": np.asarray(coefficients, dtype=float),
        "mu_mean": np.asarray(mean, dtype=float),
        "mu_std": np.asarray(scale, dtype=float),
    }
    return {"model": model, "arrays": arrays, "validation": validation}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--params", default="")
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    params = parse_params(args.params)
    dataset = Dataset.load(args.data_dir)
    result = fit(dataset, params)
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    fit_json = output_dir / "fit_model.json"
    fit_npz = output_dir / "fit_model.npz"
    write_fit_result(result["model"], result["arrays"], fit_json, fit_npz)
    if args.json_out:
        write_result(args.json_out, {
            "status": "ok",
            "route": "A",
            "model_type": "affine_field_basis",
            "fit_model": str(fit_json),
            "fit_npz": str(fit_npz),
            "validation": result["validation"],
            "train_metrics": result["model"]["train_metrics"],
        })
    print(f"Route A fit written to {fit_json}")


if __name__ == "__main__":
    main()
