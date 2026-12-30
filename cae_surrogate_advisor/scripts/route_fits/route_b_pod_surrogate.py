"""Route B fitter: POD basis + RBF coefficient regression.

POD comes from EZyRB; the RBF solve is explicit so the exported contract and
the reference library can be compared numerically.  The default kernel is the
thin-plate spline with a linear polynomial tail (``rbf_degree=1``), which is
also the EZyRB / SciPy ``RBFInterpolator`` default; the Gaussian kernel with
leave-one-out length-scale selection stays available through
``kernel=gaussian``.  Like EZyRB, the POD is computed on the raw snapshots
without mean removal, so constant offsets live in the basis.  EZyRB is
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
        mesh_block,
        official_comparison,
        parse_params,
        per_field_metrics,
        relative_l2,
        snapshot_metrics,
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
        mesh_block,
        official_comparison,
        parse_params,
        per_field_metrics,
        relative_l2,
        snapshot_metrics,
        write_result,
    )


RBF_KERNELS = {
    "thin_plate_spline": {"default_degree": 1, "uses_length_scale": False},
    "gaussian": {"default_degree": -1, "uses_length_scale": True},
}
_TINY = 1e-300  # log(r + _TINY) is 0 at r = 0 for the thin-plate spline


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


def _squared_distances(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    left_sq = np.sum(left ** 2, axis=1)
    right_sq = np.sum(right ** 2, axis=1)
    distances = left_sq[:, None] + right_sq[None, :] - 2.0 * left @ right.T
    np.maximum(distances, 0.0, out=distances)
    return distances


def _kernel(left: np.ndarray, right: np.ndarray, length_scale: float) -> np.ndarray:
    """Gaussian kernel exp(-|x-c|^2 / (2 length_scale^2))."""
    return np.exp(-_squared_distances(left, right) / (2.0 * length_scale ** 2))


def _thin_plate_spline(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Thin-plate spline kernel |x-c|^2 log|x-c| (0 on the diagonal)."""
    squared = _squared_distances(left, right)
    return squared * np.log(np.sqrt(squared) + _TINY)


def _rbf_kernel(
    left: np.ndarray, right: np.ndarray, kernel: str, length_scale: float | None,
) -> np.ndarray:
    if kernel == "thin_plate_spline":
        return _thin_plate_spline(left, right)
    if kernel == "gaussian":
        if length_scale is None:
            raise ValueError("gaussian kernel requires a length scale")
        return _kernel(left, right, length_scale)
    raise ValueError(f"unsupported pod_rbf kernel {kernel!r}")


def _resolve_kernel(params: dict) -> tuple[str, int]:
    kernel = str(params.get("kernel", "thin_plate_spline")).strip().lower()
    if kernel not in RBF_KERNELS:
        raise ValueError(
            "kernel must be one of " + ", ".join(sorted(RBF_KERNELS))
        )
    degree_request = params.get("rbf_degree")
    if degree_request is None:
        return kernel, int(RBF_KERNELS[kernel]["default_degree"])
    if isinstance(degree_request, bool) or not isinstance(degree_request, (int, float)):
        raise ValueError("rbf_degree must be -1, 0 or 1")
    degree = int(degree_request)
    if degree != float(degree_request) or degree not in (-1, 0, 1):
        raise ValueError("rbf_degree must be -1, 0 or 1")
    return kernel, degree


def _polynomial(centers: np.ndarray, degree: int) -> np.ndarray | None:
    """[1, z_0, .., z_{d-1}] design for the polynomial tail (None when off)."""
    if degree < 0:
        return None
    columns = [np.ones((centers.shape[0], 1))]
    if degree >= 1:
        columns.append(centers)
    return np.hstack(columns)


def _solve_rbf(
    kernel: np.ndarray, poly: np.ndarray | None, target: np.ndarray, ridge: float,
) -> tuple[np.ndarray, np.ndarray | None, float]:
    """Solve (K + ridge I) w = y, or the saddle-point system with a tail."""
    n = kernel.shape[0]
    if poly is None:
        system = kernel + ridge * np.eye(n)
        try:
            return np.linalg.solve(system, target), None, float(np.linalg.cond(system))
        except np.linalg.LinAlgError as exc:
            raise DatasetError(f"RBF system is singular: {exc}") from exc
    m = poly.shape[1]
    system = np.zeros((n + m, n + m))
    system[:n, :n] = kernel + ridge * np.eye(n)
    system[:n, n:] = poly
    system[n:, :n] = poly.T
    rhs = np.zeros((n + m, target.shape[1]))
    rhs[:n] = target
    try:
        solution = np.linalg.solve(system, rhs)
    except np.linalg.LinAlgError as exc:
        raise DatasetError(f"RBF saddle-point system is singular: {exc}") from exc
    return solution[:n], solution[n:], float(np.linalg.cond(system))


def _evaluate_rbf(
    query: np.ndarray, centers: np.ndarray, weights: np.ndarray,
    poly_coefficients: np.ndarray | None, kernel: str, length_scale: float | None,
    basis: np.ndarray, pod_mean: np.ndarray,
) -> np.ndarray:
    """Reconstruct [P, n_query] fields for standardized query points."""
    coefficients = _rbf_kernel(query, centers, kernel, length_scale) @ weights
    if poly_coefficients is not None:
        design = _polynomial(query, poly_coefficients.shape[0] - 1)
        coefficients = coefficients + np.asarray(design) @ poly_coefficients
    return pod_mean[:, None] + basis @ coefficients.T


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

    kernel_name, degree = _resolve_kernel(params)
    length_scale: float | None = None
    scale_selection = "not_applicable"
    if RBF_KERNELS[kernel_name]["uses_length_scale"]:
        length_scale, scale_selection, condition = _select_length_scale(
            centers, target, params.get("length_scale", "loo")
        )
    else:
        condition = float(np.linalg.cond(_rbf_kernel(
            centers, centers, kernel_name, None
        )))
    poly = _polynomial(centers, degree)
    if ridge_selection == "auto":
        ill_conditioned = condition > 1e10
        ridge = 1e-10 if ill_conditioned else 1e-12
        ridge_selection = "auto_ill_conditioned" if ill_conditioned else "auto"
    kernel_matrix = _rbf_kernel(centers, centers, kernel_name, length_scale)
    weights, poly_coefficients, system_condition = _solve_rbf(
        kernel_matrix, poly, target, ridge
    )
    train_reconstruction = _evaluate_rbf(
        centers, centers, weights, poly_coefficients, kernel_name, length_scale,
        basis, pod_mean,
    )
    train_metrics = column_metrics(train_reconstruction.T, y)
    _attach_per_field(train_metrics, train_reconstruction.T, y, dataset)
    system_condition = max(condition, system_condition)

    validation = None
    library_vs_contract = None
    if dataset.validation_inputs is not None:
        validation_centers = (
            np.asarray(dataset.validation_inputs, dtype=float) - mean
        ) / scale
        validation_reconstruction = _evaluate_rbf(
            validation_centers, centers, weights, poly_coefficients,
            kernel_name, length_scale, basis, pod_mean,
        )
        validation_truth = np.asarray(dataset.validation_outputs, dtype=float)
        validation = column_metrics(validation_reconstruction.T, validation_truth)
        validation["per_snapshot"] = snapshot_metrics(
            validation_reconstruction.T, validation_truth, dataset.validation_indices
        )
        _attach_per_field(
            validation, validation_reconstruction.T, validation_truth, dataset
        )
        try:
            import ezyrb

            reference = ezyrb.RBF(
                kernel_name, smooth=ridge, degree=degree,
                epsilon=(
                    1.0 / (length_scale * np.sqrt(2.0))
                    if kernel_name == "gaussian" and length_scale is not None
                    else 1.0
                ),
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
    if system_condition > 1e10:
        warning = (
            "RBF kernel is ill-conditioned; predictions may be sensitive to "
            "parameter scaling"
        ) + (
            f" (auto ridge raised to {ridge:.1e})"
            if ridge_selection == "auto_ill_conditioned" else ""
        )
    mesh, mesh_arrays = mesh_block(dataset)
    model = {
        "model_type": "pod_rbf",
        "input_names": dataset.input_names,
        "output_names": ["field"],
        "field_names": dataset.field_names,
        "field_sizes": dataset.field_sizes,
        "n_points": dataset.n_points,
        "kernel": kernel_name,
        "rbf_degree": degree,
        "length_scale": length_scale,
        "length_scale_selection": scale_selection,
        "kernel_condition_number": system_condition,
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
        "mesh": mesh,
    }
    if library_vs_contract is not None:
        model["library_vs_contract_rel_l2"] = library_vs_contract
    if validation is not None:
        model["validation"] = validation
        model["official_comparison"] = official_comparison(
            dataset.ports.get("official_rom"), validation
        )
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
    if poly_coefficients is not None:
        arrays["poly_coefficients"] = np.asarray(poly_coefficients, dtype=float)
    arrays.update(mesh_arrays)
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
            "official_comparison": result["model"].get("official_comparison"),
            "library_vs_contract_rel_l2": result["library_vs_contract_rel_l2"],
            "train_metrics": result["model"]["train_metrics"],
        })
    print(f"Route B fit written to {fit_json}")


if __name__ == "__main__":
    main()
