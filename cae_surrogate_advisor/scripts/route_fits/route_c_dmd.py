"""Route C fitter: DMDc modal operator with held-out trajectory validation.

The exported contract stores the POD basis as real modes and the reduced
operator ``A_tilde`` so ``predict.py`` can roll out ``y_t = modes @ state_t``.
PyDMD is imported inside ``fit`` so the MCP process never loads it.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np

try:
    from ..export_formats.contract import write_fit_result
    from ._dataset import (
        Dataset,
        DatasetError,
        column_metrics,
        parse_params,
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
        write_result,
    )


def _real_view(values: np.ndarray, label: str) -> np.ndarray:
    array = np.asarray(values)
    if not np.iscomplexobj(array):
        return array.astype(float)
    imaginary = float(np.abs(array.imag).max())
    if imaginary > 1e-10 * max(1.0, float(np.abs(array.real).max())):
        raise DatasetError(f"{label} has a non-negligible imaginary part")
    return array.real.astype(float)


def fit(dataset: Dataset, params: dict) -> dict:
    if dataset.layout != "trajectory":
        raise DatasetError("Route C DMD expects trajectory data (time -> fields)")
    y = np.asarray(dataset.outputs, dtype=float)
    u = np.asarray(dataset.inputs, dtype=float)
    if y.shape[0] < 4:
        raise DatasetError("Route C DMD needs at least four time steps")
    rank = params.get("rank", 0.999)
    rank_selection = ""
    if isinstance(rank, bool):
        raise ValueError(
            "rank must be -1 (all modes), a positive integer, or an energy "
            "fraction in (0, 1]"
        )
    if isinstance(rank, int):
        if rank == -1:
            rank_selection = "all_modes"
        elif rank >= 1:
            rank_selection = "explicit"
        else:
            raise ValueError("explicit rank must be -1 (all modes) or at least 1")
    elif isinstance(rank, float) and 0.0 < rank <= 1.0:
        rank_selection = "energy"
    else:
        raise ValueError(
            "rank must be -1 (all modes), a positive integer, or an energy "
            "fraction in (0, 1]"
        )

    import pydmd  # Route C only; the MCP process never imports it

    try:
        dmd = pydmd.DMDc(svd_rank=rank, tlsq_rank=0, opt=False)
        dmd.fit(y.T, u[:-1].T)
    except Exception as exc:
        raise DatasetError(f"PyDMD DMDc failed: {exc}") from exc

    basis = _real_view(np.asarray(dmd.basis), "DMD basis")
    operator = getattr(dmd, "operator", None)
    reduced = getattr(operator, "as_numpy_array", None)
    if callable(reduced):
        reduced = reduced()
    if reduced is None:
        raise DatasetError("PyDMD did not expose a reduced operator")
    a_tilde = _real_view(np.asarray(reduced), "DMD reduced operator")
    if a_tilde.ndim != 2 or a_tilde.shape[0] != a_tilde.shape[1]:
        raise DatasetError("DMD reduced operator must be square")
    if basis.shape[1] != a_tilde.shape[0]:
        raise DatasetError("DMD basis columns must match the reduced operator")
    b_full = np.asarray(dmd.B, dtype=float)
    if b_full.ndim != 2 or b_full.shape[0] != basis.shape[0]:
        raise DatasetError("DMDc control matrix has an unexpected shape")
    b_reduced = basis.T @ b_full
    eigvals = np.asarray(dmd.eigs).reshape(-1)
    if eigvals.shape[0] != a_tilde.shape[0]:
        raise DatasetError("DMD eigenvalue count must match the reduced operator")
    spectral_radius = float(np.max(np.abs(eigvals))) if eigvals.size else 0.0
    stable = bool(spectral_radius <= 1.0 + 1e-6)

    def rollout(inputs: np.ndarray, initial: np.ndarray) -> np.ndarray:
        state = np.linalg.lstsq(basis, initial, rcond=None)[0]
        rows = []
        for step in range(inputs.shape[0]):
            rows.append(basis @ state)
            state = a_tilde @ state + b_reduced @ inputs[step]
        result = np.asarray(rows)
        if np.iscomplexobj(result):
            result = _real_view(result, "DMD rollout")
        return result

    train_prediction = rollout(u, y[0])
    train_metrics = column_metrics(train_prediction, y)
    validation = None
    if dataset.validation_outputs is not None:
        validation_inputs = np.asarray(dataset.validation_inputs, dtype=float)
        validation_outputs = np.asarray(dataset.validation_outputs, dtype=float)
        validation = column_metrics(
            rollout(validation_inputs, validation_outputs[0]), validation_outputs
        )
    threshold = float(params.get("deployable_rel_l2", 0.05))
    if not np.isfinite(threshold) or threshold <= 0.0:
        raise ValueError("deployable_rel_l2 must be a positive number")
    deployable = bool(
        stable
        and validation is not None
        and np.isfinite(validation["relative_l2"])
        and validation["max_rel_l2"] <= threshold
    )

    model: dict[str, Any] = {
        "model_type": "dmd_operator",
        "input_names": dataset.input_names,
        "output_names": dataset.output_names,
        "sample_period": dataset.sample_period,
        "order": int(a_tilde.shape[0]),
        # ``rank`` is the integer number of retained modes so downstream
        # consumers can safely do ``int(model["rank"])``. The energy
        # threshold that produced it lives in its own key.
        "rank": int(a_tilde.shape[0]),
        "rank_selection": rank_selection,
        "energy_threshold": (
            float(rank) if rank_selection == "energy" else None
        ),
        "spectral_radius": spectral_radius,
        "stable": stable,
        "eigenvalues": [
            [float(value.real), float(value.imag)] for value in eigvals
        ],
        "input_ranges": dataset.input_ranges(),
        "output_ranges": dataset.output_ranges(),
        "validation_source": dataset.validation_source,
        "n_snapshots": int(y.shape[0]),
        "n_validation": dataset.n_validation,
        "library": "pydmd",
        "train_metrics": train_metrics,
        "validation": validation,
        "selected_model": {
            "selected": "dmdc",
            "scenarios": {},
        },
        "selected_deployable": deployable,
    }
    if validation is not None:
        model["selected_model"]["scenarios"]["held_out"] = {
            "max_rel_l2": validation["max_rel_l2"],
            "mean_rel_l2": validation["mean_rel_l2"],
            "max_abs": validation["max_abs"],
            "stable": stable,
            "deployable": deployable,
        }
    arrays = {
        "A_tilde": a_tilde,
        "modes": basis,
        "eigvals": eigvals,
        "B": b_reduced,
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
            "route": "C",
            "model_type": "dmd_operator",
            "fit_model": str(fit_json),
            "fit_npz": str(fit_npz),
            "validation": result["validation"],
            "spectral_radius": result["model"]["spectral_radius"],
            "stable": result["model"]["stable"],
            "train_metrics": result["model"]["train_metrics"],
        })
    print(f"Route C DMD fit written to {fit_json}")


if __name__ == "__main__":
    main()
