"""Route B fitter: POD basis + Gaussian RBF coefficient regression.

POD comes from EZyRB; the RBF solve is explicit so the exported contract and
the reference library can be compared numerically.  Like EZyRB, the POD is
computed on the raw snapshots without mean removal, so constant offsets live
in the basis instead of being lost by a constant-free RBF kernel.  EZyRB is
imported inside ``fit`` so the MCP process never loads it.

Field dataset layout (geometry-varying CFD/FEA surfaces resampled to one
reference point set):

    <root>/train/samples.npz        mu [n, d] parameters, y [n, P] fields
    <root>/validation/samples.npz   same arrays, held-out samples
    <root>/ports.json (or train/ports.json)
        {"fields": ["Pressure (Pa)", "Wall Shear Stress (N/m2)"],
         "field_sizes": [1, 3], "n_points": 99914, "layout": "snapshot"}

P = n_points * sum(field_sizes) and each row is point-major
([p0/pressure, p0/wss_xyz, p1/pressure, ...]), i.e. the concatenation of the
mesh point arrays.  Do NOT write outputs.json for field data: a few field
names cannot name P columns.  If one is present and disagrees with P while
ports.json declares fields, the field declaration wins (a note is printed).
``build_field_dataset.py`` produces this layout with exactly the
resampling used by ``geometry_varying_linearity_check.py``.

Validation carries both the per-column block (``max_rel_l2`` etc., which is
sensitive to near-zero field values) and ``per_field`` relL2 / max_abs / RMSE
per declared field - report the per-field numbers for field data.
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
        column_metrics,
        parse_params,
        per_field_metrics,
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
        column_metrics,
        parse_params,
        per_field_metrics,
        relative_l2,
        write_result,
    )


def _attach_per_field(block: dict, prediction, truth, dataset: Dataset) -> None:
    try:
        block["per_field"] = per_field_metrics(
            prediction, truth, dataset.field_names, dataset.field_sizes,
            dataset.n_points,
        )
    except ValueError:
        return
    block["note"] = (
        "max_rel_l2/mean_rel_l2 are per output column and sensitive to "
        "near-zero field values; use per_field for field datasets"
    )


def _kernel(left: np.ndarray, right: np.ndarray, length_scale: float) -> np.ndarray:
    left_sq = np.sum(left ** 2, axis=1)
    right_sq = np.sum(right ** 2, axis=1)
    distances = left_sq[:, None] + right_sq[None, :] - 2.0 * left @ right.T
    np.maximum(distances, 0.0, out=distances)
    return np.exp(-distances / (2.0 * length_scale ** 2))


def _select_length_scale(
    centers: np.ndarray, target: np.ndarray, requested,
) -> tuple[float, str, float]:
    if requested is not None and str(requested).lower() not in ("loo", "auto"):
        length_scale = float(requested)
        if not np.isfinite(length_scale) or length_scale <= 0.0:
            raise ValueError("length_scale must be a positive number or 'loo'")
        condition = float(np.linalg.cond(_kernel(centers, centers, length_scale)))
        return length_scale, "provided", condition
    distances = centers[:, None, :] - centers[None, :, :]
    norms = np.linalg.norm(distances, axis=2)
    positive = norms[norms > 0.0]
    if not positive.size:
        raise DatasetError("all parameter points are identical; cannot fit an RBF")
    median = float(np.median(positive))
    best: tuple[float, float, float] | None = None
    identity = np.eye(centers.shape[0])
    for length_scale in np.geomspace(median / 10.0, median * 10.0, 17):
        kernel = _kernel(centers, centers, float(length_scale))
        condition = float(np.linalg.cond(kernel))
        if not np.isfinite(condition) or condition > 1e12:
            continue
        inverse = np.linalg.inv(kernel + 1e-12 * identity)
        alpha = inverse @ target
        loo_residual = alpha / np.maximum(np.diag(inverse)[:, None], 1e-30)
        score = float(
            np.linalg.norm(loo_residual) / max(float(np.linalg.norm(target)), 1e-30)
        )
        if best is None or score < best[0]:
            best = (score, float(length_scale), condition)
    if best is None:
        raise DatasetError("no usable RBF length scale; parameter points are too close")
    return best[1], "loo", best[2]


def _pod_basis(snapshots: np.ndarray, rank) -> tuple[np.ndarray, str]:
    import ezyrb  # Route B only; the MCP process never imports it

    pod = ezyrb.POD(rank=rank)
    try:
        pod.fit(snapshots.T)
    except Exception as exc:
        raise DatasetError(f"EZyRB POD failed: {exc}") from exc
    basis = np.asarray(getattr(pod, "modes"), dtype=float)
    if basis.ndim != 2 or basis.shape[0] != snapshots.shape[1]:
        raise DatasetError("EZyRB POD returned an unexpected basis shape")
    selection = "explicit" if isinstance(rank, (int, np.integer)) else "energy"
    return basis, selection


def fit(dataset: Dataset, params: dict) -> dict:
    if dataset.layout != "snapshot":
        raise DatasetError("Route B expects snapshot data (parameters -> fields)")
    mu = np.asarray(dataset.inputs, dtype=float)
    y = np.asarray(dataset.outputs, dtype=float)
    if mu.shape[0] < 3:
        raise DatasetError("Route B needs at least three snapshots")
    rank = params.get("rank", 0.999)
    if isinstance(rank, bool) or not isinstance(rank, (int, float)):
        raise ValueError("rank must be an integer mode count or an energy fraction")
    if isinstance(rank, float) and not 0.0 < rank <= 1.0:
        raise ValueError("energy rank must be in (0, 1]")
    if isinstance(rank, int) and rank < 1:
        raise ValueError("explicit rank must be at least 1")
    ridge_request = params.get("ridge", "auto")
    ridge_selection = "provided"
    if isinstance(ridge_request, str) and ridge_request.strip().lower() == "auto":
        ridge = 0.0  # resolved once the kernel condition is known
        ridge_selection = "auto"
    else:
        ridge = float(ridge_request)
        if not np.isfinite(ridge) or ridge < 0.0:
            raise ValueError("ridge must be 'auto' or a finite non-negative number")

    std = mu.std(axis=0)
    scale = np.where(std > 1e-12, std, 1.0)
    mean = mu.mean(axis=0)
    centers = (mu - mean) / scale
    pod_mean = np.zeros(y.shape[1])
    basis, rank_selection = _pod_basis(y, rank)
    reduced = basis.T @ y.T  # [r, n]
    target = reduced.T  # [n, r]

    length_scale, scale_selection, condition = _select_length_scale(
        centers, target, params.get("length_scale", "loo")
    )
    kernel = _kernel(centers, centers, length_scale)
    if ridge_selection == "auto":
        ill_conditioned = condition > 1e10
        ridge = 1e-10 if ill_conditioned else 1e-12
        ridge_selection = "auto_ill_conditioned" if ill_conditioned else "auto"
    weights = np.linalg.solve(kernel + ridge * np.eye(centers.shape[0]), target)
    train_reconstruction = pod_mean[:, None] + basis @ (kernel @ weights).T
    train_metrics = column_metrics(train_reconstruction.T, y)
    _attach_per_field(train_metrics, train_reconstruction.T, y, dataset)

    validation = None
    library_vs_contract = None
    if dataset.validation_inputs is not None:
        validation_centers = (
            np.asarray(dataset.validation_inputs, dtype=float) - mean
        ) / scale
        validation_kernel = _kernel(validation_centers, centers, length_scale)
        validation_reconstruction = (
            pod_mean[:, None] + basis @ (validation_kernel @ weights).T
        )
        validation_truth = np.asarray(dataset.validation_outputs, dtype=float)
        validation = column_metrics(validation_reconstruction.T, validation_truth)
        _attach_per_field(
            validation, validation_reconstruction.T, validation_truth, dataset
        )
        try:
            import ezyrb

            reference = ezyrb.RBF(
                "gaussian", smooth=ridge, degree=-1,
                epsilon=1.0 / (length_scale * np.sqrt(2.0)),
            )
            reference.fit(centers, target)
            library_reconstruction = (
                pod_mean[:, None]
                + basis @ np.asarray(reference.predict(validation_centers)).T
            )
            library_vs_contract = relative_l2(
                library_reconstruction.T, validation_reconstruction.T
            )
        except Exception as exc:  # library check is diagnostic, not a gate
            library_vs_contract = None
            print(f"warning: EZyRB RBF cross-check unavailable: {exc}")

    warning = None
    if condition > 1e10:
        warning = (
            "RBF kernel is ill-conditioned; predictions may be sensitive to "
            "parameter scaling"
        ) + (
            f" (auto ridge raised to {ridge:.1e})"
            if ridge_selection == "auto_ill_conditioned" else ""
        )
    model = {
        "model_type": "pod_rbf",
        "input_names": dataset.input_names,
        "output_names": ["field"],
        "field_names": dataset.field_names,
        "field_sizes": dataset.field_sizes,
        "n_points": dataset.n_points,
        "length_scale": length_scale,
        "length_scale_selection": scale_selection,
        "kernel": "gaussian",
        "kernel_condition_number": condition,
        "ridge": ridge,
        "ridge_selection": ridge_selection,
        "rank": int(basis.shape[1]),
        "rank_selection": rank_selection,
        "library": "ezyrb",
        "input_ranges": dataset.input_ranges(),
        "output_ranges": {
            "field": [float(y.min()), float(y.max())],
        },
        "validation_source": dataset.validation_source,
        "n_snapshots": int(mu.shape[0]),
        "n_validation": dataset.n_validation,
        "train_metrics": train_metrics,
    }
    if library_vs_contract is not None:
        model["library_vs_contract_rel_l2"] = library_vs_contract
    if validation is not None:
        model["validation"] = validation
    if warning:
        model["warning"] = warning
    arrays = {
        "basis": np.asarray(basis, dtype=float),
        "pod_mean": np.asarray(pod_mean, dtype=float),
        "centers": np.asarray(centers, dtype=float),
        "weights": np.asarray(weights, dtype=float),
        "mu_mean": np.asarray(mean, dtype=float),
        "mu_std": np.asarray(scale, dtype=float),
    }
    return {
        "model": model,
        "arrays": arrays,
        "validation": validation,
        "library_vs_contract_rel_l2": library_vs_contract,
    }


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
            "route": "B",
            "model_type": "pod_rbf",
            "fit_model": str(fit_json),
            "fit_npz": str(fit_npz),
            "validation": result["validation"],
            "library_vs_contract_rel_l2": result["library_vs_contract_rel_l2"],
            "train_metrics": result["model"]["train_metrics"],
        })
    print(f"Route B fit written to {fit_json}")


if __name__ == "__main__":
    main()
