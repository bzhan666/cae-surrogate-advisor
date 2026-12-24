"""Route E fitter: quadratic polynomial response surface via SMT.

SMT's QP is fitted on the active inputs; the exported contract expands the
term set to all inputs (inactive columns get exponent 0 and scale 1) so a
plain NumPy polynomial can reproduce the prediction.  SMT is imported inside
``fit`` so the MCP process never loads it.
"""
from __future__ import annotations

import argparse
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

_DEPLOYABLE_REL_L2 = 0.05

try:
    from ..export_formats.contract import write_fit_result
    from ._dataset import (
        Dataset,
        DatasetError,
        column_metrics,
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
        column_metrics,
        parse_params,
        relative_l2,
        write_result,
    )


def _term_index(active_count: int) -> list[tuple[int, ...]]:
    """Constant, linear, squares, then cross terms in SMT's QP order.

    SMT's ``QP._response_surface`` emits every square before any cross term,
    which differs from the sklearn order (square and cross interleaved).
    """
    terms: list[tuple[int, ...]] = [()]
    terms.extend((index,) for index in range(active_count))
    terms.extend((index, index) for index in range(active_count))
    terms.extend(combinations(range(active_count), 2))
    return terms


def fit(dataset: Dataset, params: dict) -> dict:
    if dataset.layout != "snapshot":
        raise DatasetError("Route E expects snapshot data (parameters -> scalar)")
    x = np.asarray(dataset.inputs, dtype=float)
    y = np.asarray(dataset.outputs, dtype=float)
    if y.shape[1] != 1:
        names = [str(name) for name in dataset.output_names]
        raise DatasetError(
            f"Route E exports one scalar output per sample; this table has "
            f"{y.shape[1]} ({', '.join(names)}); pass "
            "output_col=<name or 0-based index>",
            details={
                "required_parameter": "output_col",
                "reason": "multi_output_table",
                "output_columns": names,
                "fits_required": len(names),
                "example": {"params": f"output_col={names[0] if names else 0}"},
            },
        )
    n_samples, n_inputs = x.shape
    std = x.std(axis=0)
    tolerance = float(params.get("active_tolerance", 1e-12))
    if not np.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("active_tolerance must be a finite non-negative number")
    threshold = float(params.get("deployable_rel_l2", _DEPLOYABLE_REL_L2))
    if not np.isfinite(threshold) or threshold <= 0.0:
        raise ValueError("deployable_rel_l2 must be a finite positive number")
    active = np.flatnonzero(std > tolerance)
    if not len(active):
        raise DatasetError("all inputs are constant; Route E needs one active input")
    terms = _term_index(len(active))
    if n_samples < len(terms):
        raise DatasetError(
            f"Route E needs at least {len(terms)} samples for "
            f"{len(active)} active inputs; got {n_samples}"
        )

    from smt.surrogate_models import QP  # Route E only; the MCP process never imports it

    qp = QP(print_global=False)
    qp.set_training_values(x[:, active], y[:, 0][:, None])
    try:
        qp.train()
    except Exception as exc:
        raise DatasetError(f"SMT QP failed: {exc}") from exc
    coef = np.asarray(qp.coef, dtype=float).reshape(-1)
    if coef.shape[0] != len(terms):
        raise DatasetError(
            f"SMT QP returned {coef.shape[0]} terms, expected {len(terms)}"
        )
    y_mean = float(np.asarray(qp.y_mean, dtype=float).reshape(-1)[0])
    y_std = float(np.asarray(qp.y_std, dtype=float).reshape(-1)[0])
    coefficients = np.empty(len(terms), dtype=float)
    coefficients[0] = y_mean + y_std * coef[0]
    coefficients[1:] = y_std * coef[1:]

    exponents = np.zeros((len(terms), n_inputs), dtype=float)
    for row, term in enumerate(terms):
        for index in term:
            exponents[row, active[index]] += 1.0
    mu_mean = np.zeros(n_inputs, dtype=float)
    mu_std = np.ones(n_inputs, dtype=float)
    mu_mean[active] = np.asarray(qp.X_offset, dtype=float).reshape(-1)
    mu_std[active] = np.asarray(qp.X_scale, dtype=float).reshape(-1)
    if not np.all(mu_std > 0.0):
        raise DatasetError("SMT returned a non-positive input scale")

    def features(points: np.ndarray) -> np.ndarray:
        standardized = (np.asarray(points, dtype=float) - mu_mean) / mu_std
        return np.prod(standardized[:, None, :] ** exponents[None, :, :], axis=2)

    def predict(points: np.ndarray) -> np.ndarray:
        return features(points) @ coefficients

    train_prediction = predict(x)
    train_metrics = column_metrics(train_prediction, y[:, 0])
    validation = None
    library_vs_contract = None
    if dataset.validation_inputs is not None:
        validation_x = np.asarray(dataset.validation_inputs, dtype=float)
        validation_y = np.asarray(dataset.validation_outputs, dtype=float)[:, 0]
        prediction = predict(validation_x)
        validation = column_metrics(prediction, validation_y)
        try:
            library_prediction = np.asarray(
                qp.predict_values(validation_x[:, active]), dtype=float
            ).reshape(-1)
            library_vs_contract = relative_l2(library_prediction, prediction)
        except Exception as exc:  # library check is diagnostic, not a gate
            library_vs_contract = None
            print(f"warning: SMT cross-check unavailable: {exc}")

    # Same contract as Route C: deployable is judged against one error
    # number and the basis is named, so "ok" never hides a bad surface.
    leave_one_out = None
    loo_warning = None
    if validation is not None:
        deployable_basis = "held_out_validation"
        deployable_error = float(validation["max_rel_l2"])
    else:
        # SMT's QP is an ordinary least-squares fit on the standardized
        # feature matrix, so the hat-matrix LOO prediction is exact for the
        # exported polynomial. A saturated design (n_samples <= n_terms or
        # rank deficient) has h_ii == 1 and no LOO residual at all.
        phi = features(x)
        u, s, _ = np.linalg.svd(phi, full_matrices=False)
        rank = int(np.sum(s > np.finfo(float).eps * max(phi.shape) * s[0]))
        leverage = np.sum(u[:, :rank] ** 2, axis=1)
        if np.any(leverage >= 1.0 - 1e-12):
            deployable_basis = "none"
            loo_warning = (
                f"no validation split and the design is saturated "
                f"(n_samples={n_samples}, n_terms={len(terms)}, rank={rank}): "
                "leave-one-out residuals are undefined, so deployability "
                "cannot be certified; supply a validation split or more samples"
            )
        else:
            residual = y[:, 0] - train_prediction
            loo_prediction = y[:, 0] - residual / (1.0 - leverage)
            leave_one_out = column_metrics(loo_prediction, y[:, 0])
            deployable_basis = "leave_one_out"
            deployable_error = float(leave_one_out["max_rel_l2"])
    if deployable_basis == "none":
        deployable = False
    else:
        deployable = bool(deployable_error <= threshold)

    model = {
        "model_type": "scalar_response_surface",
        "input_names": dataset.input_names,
        "output_names": [dataset.output_names[0]],
        "degree": 2,
        "active_inputs": active.tolist(),
        "n_terms": len(terms),
        "library": "smt",
        "input_ranges": dataset.input_ranges(),
        "output_ranges": dataset.output_ranges(),
        "validation_source": dataset.validation_source,
        "n_snapshots": int(n_samples),
        "n_validation": dataset.n_validation,
        "train_metrics": train_metrics,
        "selected_deployable": bool(deployable),
        "deployable_basis": deployable_basis,
        "deployable_threshold": threshold,
    }
    if leave_one_out is not None:
        model["leave_one_out"] = leave_one_out
    if loo_warning:
        model["warnings"] = [loo_warning]
    if library_vs_contract is not None:
        model["library_vs_contract_rel_l2"] = library_vs_contract
    if validation is not None:
        model["validation"] = validation
    arrays = {
        "coefficients": coefficients,
        "exponents": exponents,
        "mu_mean": mu_mean,
        "mu_std": mu_std,
    }
    return {
        "model": model,
        "arrays": arrays,
        "validation": validation,
        "selected_deployable": bool(deployable),
        "deployable_basis": deployable_basis,
        "deployable_threshold": threshold,
        "library_vs_contract_rel_l2": library_vs_contract,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--params", default="")
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    try:
        params = parse_params(args.params)
        dataset = Dataset.load(args.data_dir, params)
        result = fit(dataset, params)
    except ValueError as exc:
        if args.json_out:
            # Structured failure for the MCP layer; the traceback still
            # reaches stderr and the exit code stays non-zero.
            failure: dict = {"status": "error", "route": "E", "error": str(exc)}
            if isinstance(exc, DatasetError) and exc.details:
                failure["details"] = exc.details
            write_result(args.json_out, failure)
        raise
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    fit_json = output_dir / "fit_model.json"
    fit_npz = output_dir / "fit_model.npz"
    write_fit_result(result["model"], result["arrays"], fit_json, fit_npz)
    if args.json_out:
        write_result(args.json_out, {
            "status": "ok",
            "route": "E",
            "model_type": "scalar_response_surface",
            "fit_model": str(fit_json),
            "fit_npz": str(fit_npz),
            "validation": result["validation"],
            "selected_deployable": result["selected_deployable"],
            "deployable_basis": result["deployable_basis"],
            "deployable_threshold": result["deployable_threshold"],
            "library_vs_contract_rel_l2": result["library_vs_contract_rel_l2"],
            "train_metrics": result["model"]["train_metrics"],
        })
    print(f"Route E fit written to {fit_json}")


if __name__ == "__main__":
    main()
