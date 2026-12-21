"""Route F fitter: projection-based LTI ROM from full-order state-space operators.

The input is a first-order system ``E dx/dt = A x + B u``, ``y = C x + D u``
read from a ``.mat`` / ``.npz`` file or a Twin Builder ROM Builder ``.red``
container.  Krylov (shift-and-invert Arnoldi) and IRKA (pyMOR) bases are
projected onto the full-order model, every candidate is compared with the
FOM's implicit-Euler unit-step response on a horizon set by the slowest pole,
and the smallest stable candidate under the deployability threshold wins.
pyMOR is imported only inside the IRKA branch, so the Krylov path and the
MCP process never load it.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy.linalg
import scipy.sparse as sp
import scipy.sparse.linalg as spla

try:
    from ..export_formats.contract import write_fit_result
    from ..export_rom_model import modelica_lti_source
    from ..result_contract import write_result
    from ..surrogate_inference import discretize_zoh
    from ._dataset import column_metrics, parse_params, relative_l2
    from ._state_space import (
        StateSpace,
        StateSpaceError,
        dead_inputs,
        describe,
        load_state_space,
        standardize,
    )
except ImportError:
    _SCRIPTS = Path(__file__).resolve().parent.parent
    if str(_SCRIPTS) not in sys.path:
        sys.path.insert(0, str(_SCRIPTS))
    from export_formats.contract import write_fit_result  # type: ignore[no-redef]
    from export_rom_model import modelica_lti_source  # type: ignore[no-redef]
    from result_contract import write_result  # type: ignore[no-redef]
    from route_fits._dataset import (  # type: ignore[no-redef]
        column_metrics,
        parse_params,
        relative_l2,
    )
    from route_fits._state_space import (  # type: ignore[no-redef]
        StateSpace,
        StateSpaceError,
        dead_inputs,
        describe,
        load_state_space,
        standardize,
    )
    from surrogate_inference import discretize_zoh  # type: ignore[no-redef]

METHODS = ("krylov", "irka", "both")
ORDERINGS = ("NATURAL", "COLAMD", "MMD_ATA", "MMD_AT_PLUS_A")
_DENSE_LIMIT = 3000
_DROP_RATIO = 1e-10
# A SuperLU factorization whose smallest |diag(U)| / max |diag(U)| falls below
# this ratio was formed at (or within rounding of) a full-order pole: splu
# accepts it, but the solves return noise and the basis collapses.
_SINGULAR_PIVOT_RATIO = 1e-12
# |Re p| <= _UNDAMPED_RATIO * |p| marks an undamped oscillation whose decay
# time is meaningless but whose period still bounds the validation horizon.
_UNDAMPED_RATIO = 1e-12


def _int(params: dict, key: str, default: int, minimum: int | None = None) -> int:
    value = params.get(key, default)
    if isinstance(value, bool):
        raise ValueError(f"{key} must be an integer")
    try:
        number = int(str(value).strip())
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{key} must be an integer") from exc
    if minimum is not None and number < minimum:
        raise ValueError(f"{key} must be >= {minimum}; got {number}")
    return number


def _float(
    params: dict, key: str, default: float, minimum: float = 0.0, exclusive: bool = False,
) -> float:
    value = params.get(key, default)
    if isinstance(value, bool):
        raise ValueError(f"{key} must be a number")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{key} must be a number") from exc
    if not np.isfinite(number):
        raise ValueError(f"{key} must be finite")
    if number < minimum or (exclusive and number == minimum):
        relation = ">" if exclusive else ">="
        raise ValueError(f"{key} must be {relation} {minimum}; got {number}")
    return number


def _list_text(value: Any, key: str) -> list[str]:
    if isinstance(value, (list, tuple)):
        items: list[Any] = list(value)
    else:
        text = str(value).strip()
        items = json.loads(text) if text.startswith("[") else text.split(",")
    if not items:
        raise ValueError(f"{key} must not be empty")
    return [str(item).strip() for item in items]


def _orders(value: Any) -> list[int]:
    orders: list[int] = []
    for token in _list_text(value, "orders"):
        try:
            order = int(token)
        except ValueError as exc:
            raise ValueError(f"orders entry {token!r} must be an integer") from exc
        if order < 1:
            raise ValueError("orders entries must be positive integers")
        orders.append(order)
    return sorted(set(orders))


def _shifts(value: Any) -> list[complex]:
    shifts: list[complex] = []
    for token in _list_text(value, "shifts"):
        text = token.replace("i", "j").replace("I", "j") or "0"
        try:
            shift = complex(text)
        except ValueError as exc:
            raise ValueError(f"invalid shift {token!r}") from exc
        if not (np.isfinite(shift.real) and np.isfinite(shift.imag)):
            raise ValueError(f"shift {token!r} must be finite")
        shifts.append(shift)
    return shifts


def settings(params: dict) -> dict[str, Any]:
    method = str(params.get("method", "krylov")).strip().lower()
    if method not in METHODS:
        raise ValueError(f"method must be one of {', '.join(METHODS)}; got {method!r}")
    ordering = str(params.get("ordering", "COLAMD")).strip().upper()
    if ordering not in ORDERINGS:
        raise ValueError(f"ordering must be one of {', '.join(ORDERINGS)}; got {ordering!r}")
    irka_projection = str(params.get("irka_projection", "orth")).strip().lower()
    if irka_projection not in ("orth", "biorth"):
        raise ValueError(f"irka_projection must be orth or biorth; got {irka_projection!r}")
    horizon_value = params.get("horizon")
    horizon = None
    if horizon_value is not None and str(horizon_value).strip():
        horizon = _float(params, "horizon", 0.0, minimum=0.0, exclusive=True)
    return {
        "method": method,
        "ordering": ordering,
        "irka_projection": irka_projection,
        "orders": _orders(params.get("orders", "24,48,72")),
        "shifts": _shifts(params.get("shifts", params.get("shift", 0))),
        "steps": _int(params, "steps", 600, minimum=1),
        "horizon_factor": _float(params, "horizon_factor", 6.0, minimum=0.0, exclusive=True),
        "horizon": horizon,
        "deployable_rel_l2": _float(params, "deployable_rel_l2", 1e-4, minimum=0.0),
        "irka_tol": _float(params, "irka_tol", 1e-4, minimum=0.0, exclusive=True),
        "irka_maxit": _int(params, "irka_maxit", 100, minimum=1),
        "irka_dense_limit": _int(params, "irka_dense_limit", _DENSE_LIMIT, minimum=1),
        "irka_stage_factor": _float(params, "irka_stage_factor", 2.0, minimum=1.0),
    }


def _dense(matrix: Any) -> np.ndarray:
    return matrix.toarray() if sp.issparse(matrix) else np.asarray(matrix, dtype=float)


def _lu_pivot_ratio(factor: Any) -> float:
    """``min |diag(U)| / max |diag(U)|`` of a SuperLU factor; 0 without a diagonal."""
    upper = factor.U
    diagonal = (
        np.abs(upper.diagonal()) if sp.issparse(upper)
        else np.abs(np.diag(np.asarray(upper)))
    )
    if diagonal.size == 0:
        return 0.0
    largest = float(np.max(diagonal))
    return float(np.min(diagonal) / largest) if largest > 0.0 else 0.0


def _normalized(vector: np.ndarray, basis: np.ndarray, count: int) -> np.ndarray | None:
    """Scale, orthogonalize twice against ``basis[:, :count]``, and normalize."""
    scale = float(np.max(np.abs(vector))) if vector.size else 0.0
    if not np.isfinite(scale) or scale < 1e-300:
        return None
    unit = vector / scale
    for _ in range(2):
        if count:
            unit = unit - basis[:, :count] @ (basis[:, :count].conj().T @ unit)
    norm = float(np.linalg.norm(unit))
    if not np.isfinite(norm) or norm <= _DROP_RATIO:
        return None
    return unit / norm


def _realify(basis: np.ndarray) -> np.ndarray:
    """Turn a complex orthonormal basis into a real one, keeping column order."""
    if not np.iscomplexobj(basis) or basis.shape[1] == 0:
        return np.ascontiguousarray(basis, dtype=float)
    columns: list[np.ndarray] = []
    for index in range(basis.shape[1]):
        column = basis[:, index]
        real_norm = float(np.max(np.abs(column.real)))
        imag_norm = float(np.max(np.abs(column.imag)))
        if real_norm > 0.0 or imag_norm == 0.0:
            columns.append(column.real)
        if imag_norm > _DROP_RATIO * max(real_norm, 1e-300):
            columns.append(column.imag)
    if not columns:
        return np.zeros((basis.shape[0], 0))
    out = np.zeros((basis.shape[0], len(columns)))
    count = 0
    for vector in columns:
        unit = _normalized(vector, out, count)
        if unit is None:
            continue
        out[:, count] = unit
        count += 1
    return out[:, :count].copy()


def krylov_basis(
    a_std: Any, b_live: np.ndarray, shifts: list[complex], max_cols: int, ordering: str,
) -> np.ndarray:
    """Shift-and-invert block Arnoldi basis; column order is level -> shift -> input."""
    n = a_std.shape[0]
    a_csc = a_std.tocsc() if sp.issparse(a_std) else sp.csc_matrix(np.asarray(a_std, dtype=float))
    # ``0j`` parsed from the CLI is a Python complex; multiplying it into the
    # identity would force complex LU factorizations for a purely real problem.
    shifts = [shift.real if shift.imag == 0.0 else shift for shift in shifts]
    complex_shifts = any(isinstance(shift, complex) for shift in shifts)
    dtype = complex if complex_shifts else float
    factors = []
    for shift in shifts:
        shift_matrix = sp.identity(n, format="csc", dtype=dtype) * shift
        try:
            factor = spla.splu(
                (shift_matrix - a_csc.astype(dtype)).tocsc(), permc_spec=ordering
            )
        except RuntimeError as error:
            raise StateSpaceError(
                f"shift {shift:g} makes the full-order operator singular; choose another shift"
            ) from error
        ratio = _lu_pivot_ratio(factor)
        if ratio < _SINGULAR_PIVOT_RATIO:
            raise StateSpaceError(
                f"shift {shift:g} makes the full-order operator numerically singular "
                f"(LU pivot ratio {ratio:.3g} < {_SINGULAR_PIVOT_RATIO:g}); "
                "choose another shift"
            )
        factors.append(factor)
    basis = np.zeros((n, max_cols), dtype=dtype)
    count = 0
    currents = [np.asarray(factor.solve(b_live.astype(dtype)), dtype=dtype) for factor in factors]
    levels = 0
    while count < max_cols and levels < max_cols:
        progressed = False
        for shift_index, factor in enumerate(factors):
            if count >= max_cols:
                break
            block = currents[shift_index]
            for column in range(block.shape[1]):
                if count >= max_cols:
                    break
                unit = _normalized(np.array(block[:, column], dtype=dtype), basis, count)
                if unit is None:
                    block[:, column] = 0.0
                    continue
                basis[:, count] = unit
                count += 1
                block[:, column] = unit
                progressed = True
            currents[shift_index] = np.asarray(factor.solve(block), dtype=dtype)
        levels += 1
        if not progressed:
            break
    return _realify(basis[:, :count])


def fom_poles(a_std: Any, dense_limit: int) -> tuple[np.ndarray, str]:
    """Poles closest to the imaginary axis, or all poles for small dense FOMs."""
    n = a_std.shape[0]
    if n <= dense_limit:
        return np.linalg.eigvals(_dense(a_std)), "dense_eigvals"
    try:
        values = spla.eigs(a_std, k=min(8, n - 2), which="LR", return_eigenvectors=False)
    except (spla.ArpackNoConvergence, spla.ArpackError, TypeError, ValueError):
        return np.zeros(0, dtype=complex), "unavailable"
    return np.asarray(values, dtype=complex), "arpack_largest_real"


def horizon_from_poles(poles: np.ndarray, factor: float) -> tuple[float, str]:
    real = np.real(poles)
    magnitude = np.abs(poles)
    undamped = magnitude[np.abs(real) <= _UNDAMPED_RATIO * np.maximum(magnitude, 1e-300)]
    horizon = 0.0
    rule = ""
    stable = real[real < 0.0]
    if stable.size:
        slowest = float(np.min(np.abs(stable)))
        if slowest > 1e-300:
            horizon, rule = factor / slowest, "horizon_factor_over_slowest_stable_pole"
    if undamped.size:
        slowest_oscillation = float(np.min(undamped))
        if slowest_oscillation > 1e-300:
            oscillation = factor / slowest_oscillation
            if oscillation > horizon:
                horizon = oscillation
                rule = (
                    "horizon_factor_over_slowest_stable_pole_and_undamped_oscillation"
                    if rule else "horizon_factor_over_slowest_undamped_oscillation"
                )
    if rule:
        return horizon, rule
    if real.size:
        fastest = float(np.max(np.abs(real)))
        if fastest > 1e-300:
            return factor / fastest, "horizon_factor_over_largest_abs_real_part_no_stable_pole"
    return 1.0, "default_horizon_no_poles"


def _fallback_shift_candidates(a_std: Any, dense_limit: int) -> list[tuple[complex, str]]:
    """Shifts left of the stable pole closest to the imaginary axis.

    The dominant stable pole itself is a forbidden target: ``sI - A`` is
    exactly singular there, and a shift that merely rounds onto it yields an
    LU factorization with a near-zero pivot that ``splu`` accepts silently.
    """
    poles, source = fom_poles(a_std, dense_limit)
    if source == "unavailable" or not poles.size:
        return []
    stable = np.real(poles)[np.real(poles) < 0.0]
    if not stable.size:
        return []
    sigma = float(np.max(stable))
    return [
        (complex(sigma - max(1e-3 * abs(sigma), 1e-6)), "dominant_stable_pole_offset_left"),
        (complex(sigma - max(1e-2 * abs(sigma), 1e-5)), "dominant_stable_pole_offset_left_1pct"),
        (complex(sigma / 2.0), "dominant_stable_pole_halved"),
    ]


def _shift_attempt(shifts: list[complex], rule: str, **extra: Any) -> dict[str, Any]:
    return {
        "shifts": [{"real": float(shift.real), "imag": float(shift.imag)} for shift in shifts],
        "rule": rule,
        **extra,
    }


def step_response(
    a: Any, b: np.ndarray, c: np.ndarray, d: np.ndarray, dt: float, steps: int, dense_limit: int,
) -> np.ndarray:
    """Backward-Euler unit-step response with shape (steps+1, n_inputs, n_outputs)."""
    n = a.shape[0]
    m = b.shape[1]
    state = np.zeros((n, m))
    out = np.empty((steps + 1, m, c.shape[0]))
    out[0] = (c @ state).T + d.T
    if steps <= 0:
        return out
    if sp.issparse(a):
        operator = (sp.identity(n, format="csc") - dt * a).tocsc()
    else:
        operator = np.eye(n) - dt * np.asarray(a, dtype=float)
    if n <= dense_limit:
        lu_piv = scipy.linalg.lu_factor(_dense(operator))

        def solve(rhs: np.ndarray) -> np.ndarray:
            return scipy.linalg.lu_solve(lu_piv, rhs)
    else:
        factor = spla.splu(operator.tocsc())

        def solve(rhs: np.ndarray) -> np.ndarray:
            return np.asarray(factor.solve(rhs))

    constant = dt * b
    for index in range(1, steps + 1):
        state = solve(state + constant)
        out[index] = (c @ state).T + d.T
    return out


def _operator_matrix(operator: Any, shape: tuple[int, int]) -> np.ndarray:
    """Dense matrix behind a pyMOR operator (``.matrix`` or ``.to_numpy()``)."""
    matrix = getattr(operator, "matrix", None)
    if matrix is None:
        to_numpy = getattr(operator, "to_numpy", None)
        matrix = to_numpy() if callable(to_numpy) else None
    if matrix is None:
        raise StateSpaceError(
            f"cannot read a dense matrix from pyMOR operator {type(operator).__name__} (expected {shape})"
        )
    return np.asarray(matrix, dtype=float)


_E_COND_LIMIT = 1e12


def _standard_form(
    a_r: np.ndarray, b_r: np.ndarray, e_r: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, float | None]:
    """Turn ``E_r dx/dt = A_r x + B_r u`` into ``dx/dt = A x + B u``.

    pyMOR's ``'orth'`` projection leaves a non-identity ``E_r = W^T E V``;
    ``np.linalg.eigvals(rom.A)`` is then *not* the pole set, which is what
    made stable IRKA models look unstable.  ``'biorth'`` gives ``E_r = I``.
    """
    if e_r is None:
        return a_r, b_r, None
    if not (np.isfinite(e_r).all() and np.isfinite(a_r).all() and np.isfinite(b_r).all()):
        raise StateSpaceError("IRKA returned non-finite reduced matrices")
    condition = float(np.linalg.cond(e_r))
    if not np.isfinite(condition) or condition > _E_COND_LIMIT:
        raise StateSpaceError(
            f"IRKA reduced E has condition number {condition:.3g} > {_E_COND_LIMIT:.0g}; "
            "the standard-form conversion would be unreliable (try irka_projection=biorth)"
        )
    try:
        a_std = scipy.linalg.solve(e_r, a_r)
        b_std = scipy.linalg.solve(e_r, b_r)
    except (np.linalg.LinAlgError, ValueError) as error:
        raise StateSpaceError(f"IRKA reduced E cannot be inverted: {error}") from error
    try:
        generalized = scipy.linalg.eigvals(a_r, e_r)
    except (np.linalg.LinAlgError, ValueError):
        generalized = np.zeros(0, dtype=complex)
    explicit = np.linalg.eigvals(a_std)
    # Pair poles by nearest neighbour: sorting conjugate pairs by real part
    # first is unstable and would flag a +j/-j swap as a huge mismatch.
    if generalized.size == explicit.size and generalized.size:
        mismatch = max(float(np.min(np.abs(explicit - pole))) for pole in generalized)
        if not np.isfinite(mismatch) or mismatch > 1e-6 * max(1.0, float(np.max(np.abs(explicit)))):
            raise StateSpaceError(
                f"IRKA standard-form conversion is inconsistent (pole mismatch {mismatch:.3g})"
            )
    return a_std, b_std, condition


def irka_rom(
    a_std: Any, b_live: np.ndarray, c_dense: np.ndarray, stage_v: np.ndarray | None,
    d_live: np.ndarray, order: int, tol: float, maxit: int, projection: str = "orth",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """IRKA (H2-optimal) ROM via pyMOR; pyMOR is imported only here.

    The returned matrices are pyMOR's own ROM (``W^T A V``), converted to
    standard form.  Re-projecting its right basis alone would be a Galerkin
    ROM, which is not what IRKA converged on.
    """
    from pymor.core.logger import set_log_levels
    from pymor.models.iosys import LTIModel
    from pymor.operators.constructions import IdentityOperator
    from pymor.reductors.h2 import IRKAReductor

    set_log_levels({"pymor": "ERROR"})
    if projection not in ("orth", "biorth"):
        raise StateSpaceError(f"irka_projection must be orth or biorth; got {projection!r}")
    if stage_v is None:
        fom = LTIModel.from_matrices(_dense(a_std), b_live, c_dense, d_live)
    else:
        fom = LTIModel.from_matrices(
            np.asarray(stage_v.T @ (a_std @ stage_v)),
            np.asarray(stage_v.T @ b_live),
            np.asarray(c_dense @ stage_v),
            d_live,
        )
    reductor = IRKAReductor(fom, mu=None)
    rom = reductor.reduce(
        order, tol=tol, maxit=maxit, num_prev=1, force_sigma_in_rhp=False,
        projection=projection, conv_crit="sigma", compute_errors=False,
    )
    expected = (order, order), (order, b_live.shape[1]), (c_dense.shape[0], order)
    a_r = _operator_matrix(rom.A, expected[0])
    b_r = _operator_matrix(rom.B, expected[1])
    c_r = _operator_matrix(rom.C, expected[2])
    d_r = _operator_matrix(rom.D, (c_dense.shape[0], b_live.shape[1]))
    if (a_r.shape, b_r.shape, c_r.shape) != expected:
        raise StateSpaceError(
            f"IRKA returned shapes {(a_r.shape, b_r.shape, c_r.shape)} "
            f"instead of {expected} for order {order}"
        )
    e_op = rom.E
    e_r = None if e_op is None or isinstance(e_op, IdentityOperator) else _operator_matrix(e_op, expected[0])
    a_r, b_r, e_condition = _standard_form(a_r, b_r, e_r)
    history = getattr(reductor, "conv_crit", None)
    criteria = [float(item) for item in (history or [])]
    return a_r, b_r, c_r, d_r, {
        "iterations": len(criteria),
        "converged": bool(criteria) and criteria[-1] < tol,
        "conv_crit_last": criteria[-1] if criteria else None,
        "projection": f"pyMOR '{projection}' (Petrov-Galerkin W^T A V)",
        "reduced_e_condition_number": e_condition,
    }


def project(
    a_std: Any, b_live: np.ndarray, c_dense: np.ndarray, d_live: np.ndarray, v: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Galerkin projection with W = V (orthonormal basis)."""
    return (
        np.asarray(v.T @ (a_std @ v)),
        np.asarray(v.T @ b_live),
        np.asarray(c_dense @ v),
        d_live.copy(),
    )


def spectral_abscissa(a_r: np.ndarray) -> float | None:
    try:
        values = np.linalg.eigvals(a_r)
    except np.linalg.LinAlgError:
        return None
    if not values.size:
        return None
    value = float(np.max(np.real(values)))
    return value if np.isfinite(value) else None


def evaluate(
    a_r: np.ndarray, b_r: np.ndarray, c_r: np.ndarray, d_r: np.ndarray,
    truth_live: np.ndarray, dt: float, steps: int, dense_limit: int,
) -> tuple[np.ndarray, dict[str, Any], float | None]:
    if not all(np.isfinite(matrix).all() for matrix in (a_r, b_r, c_r, d_r)):
        pred = np.full((steps + 1, b_r.shape[1], c_r.shape[0]), np.nan)
        return pred, {"max_rel_l2": None, "mean_rel_l2": None, "max_abs": None, "relative_l2": None}, None
    pred = step_response(a_r, b_r, c_r, d_r, dt, steps, dense_limit)
    flat_pred = pred.reshape(pred.shape[0], -1)
    flat_truth = truth_live.reshape(truth_live.shape[0], -1)
    if np.isfinite(flat_pred).all():
        metrics: dict[str, Any] = column_metrics(flat_pred, flat_truth)
    else:
        metrics = {"max_rel_l2": None, "mean_rel_l2": None, "max_abs": None, "relative_l2": None}
    return pred, metrics, spectral_abscissa(a_r)


def _max_fidelity(fidelity: dict[str, dict[str, float]]) -> float | None:
    values = [float(value) for row in fidelity.values() for value in row.values()]
    return max(values) if values else None


def vendor_comparison(
    system: StateSpace, truth_live: np.ndarray, live: list[int],
    dt: float, steps: int, dense_limit: int,
) -> dict[str, Any]:
    """Simulate every vendor ROM shipped with the input against the same truth."""
    rows: list[dict[str, Any]] = []
    flat_truth = truth_live.reshape(truth_live.shape[0], -1)
    for vendor in system.vendors:
        row: dict[str, Any] = {
            "name": vendor.name,
            "kind": vendor.kind,
            "order": vendor.order,
            "vendor_fidelity_pct": _max_fidelity(vendor.fidelity),
            "time_fidelity_pct": vendor.time_fidelity,
            "simulated": False,
        }
        matrices = vendor.matrices or {}
        if {"A", "B", "C"} <= set(matrices):
            try:
                b_v = np.asarray(matrices["B"])
                c_v = np.asarray(matrices["C"])
                d_v = np.asarray(
                    matrices.get("D", np.zeros((c_v.shape[0], b_v.shape[1]))), dtype=float,
                )
                reduced = standardize(StateSpace(
                    A=np.asarray(matrices["A"]), B=b_v, C=c_v, D=d_v,
                    E=matrices.get("E"), input_names=system.input_names,
                    output_names=system.output_names, source=system.source,
                    source_kind="red",
                ))
                abscissa = spectral_abscissa(_dense(reduced.A))
                row["stable"] = abscissa is not None and abscissa < 0.0
                pred = step_response(
                    reduced.A, _dense(reduced.B)[:, live], _dense(reduced.C),
                    np.asarray(reduced.D, dtype=float)[:, live], dt, steps, dense_limit,
                )
                flat = pred.reshape(pred.shape[0], -1)
                if np.isfinite(flat).all():
                    metrics = column_metrics(flat, flat_truth)
                    row["max_rel_l2"] = metrics["max_rel_l2"]
                    row["mean_rel_l2"] = metrics["mean_rel_l2"]
                row["simulated"] = True
            except Exception as error:  # vendor ROMs are advisory baselines only
                row["error"] = str(error)
        rows.append(row)
    if not rows:
        status = "no_vendor_baseline"
    elif any(row["simulated"] for row in rows):
        status = "compared"
    else:
        status = "missing"
    errors = [row["max_rel_l2"] for row in rows if row.get("max_rel_l2") is not None]
    return {
        "status": status,
        "vendors": rows,
        "best_max_rel_l2": min(errors) if errors else None,
    }


def _zoh_check(
    a_r: np.ndarray, b_r: np.ndarray, c_r: np.ndarray, d_r: np.ndarray,
    prediction: np.ndarray, dt: float,
) -> float | None:
    """Confirm the packaged ZOH discretization reproduces the fitter's response."""
    steps, m = prediction.shape[0], prediction.shape[1]
    ad, bd = discretize_zoh(a_r, b_r, dt)
    state = np.zeros((a_r.shape[0], m))
    zoh = np.empty_like(prediction)
    for index in range(steps):
        zoh[index] = (c_r @ state).T + d_r.T
        state = ad @ state + bd
    if not (np.isfinite(zoh).all() and np.isfinite(prediction).all()):
        return None
    return relative_l2(zoh.reshape(steps, -1), prediction.reshape(steps, -1))


def _select(candidates: list[dict[str, Any]], threshold: float) -> tuple[dict[str, Any], bool, str]:
    def error(item: dict[str, Any]) -> float:
        value = item["metrics"]["max_rel_l2"]
        return float(value) if value is not None else float("inf")

    deployable = [item for item in candidates if item["stable"] and error(item) <= threshold]
    if deployable:
        chosen = min(deployable, key=lambda item: (item["order"], error(item)))
        return chosen, True, "smallest stable order under deployable_rel_l2"
    stable = [item for item in candidates if item["stable"]]
    if stable:
        chosen = min(stable, key=lambda item: (error(item), item["order"]))
        return chosen, False, "no candidate under deployable_rel_l2; best stable candidate selected"
    chosen = min(
        candidates,
        key=lambda item: (
            item["spectral_abscissa"] if item["spectral_abscissa"] is not None else float("inf"),
            item["order"],
        ),
    )
    return chosen, False, "no stable candidate; closest to stable selected, do not deploy"


def fit(source: Path, params: dict) -> dict[str, Any]:
    config = settings(params)
    total_started = time.perf_counter()
    system = load_state_space(source)
    fom_report = describe(system)
    fom = standardize(system)
    n = fom.order
    requested_orders = config["orders"]
    orders = [order for order in requested_orders if order < n]
    orders_rule = "explicit_parameter"
    if not orders and "orders" not in params and n >= 2:
        # The default ladder targets large FOMs; a small model still gets a
        # ROM at the largest order below the full order.
        orders = [n - 1]
        orders_rule = "auto_full_order_minus_one"
    if not orders:
        raise StateSpaceError(
            f"every requested order {requested_orders} is >= the full order {n}; lower orders"
        )
    max_order = max(orders)
    dead = dead_inputs(fom)
    live = [index for index in range(fom.n_inputs) if index not in dead]
    if not live:
        raise StateSpaceError("every input column of B is zero; nothing to reduce")
    a_std = fom.A
    b_dense = _dense(fom.B)
    c_dense = _dense(fom.C)
    d_dense = np.asarray(fom.D, dtype=float)
    b_live = b_dense[:, live]
    d_live = d_dense[:, live]
    shifts = config["shifts"]
    explicit_shifts = "shifts" in params or "shift" in params
    shift_rule = "explicit_parameter" if explicit_shifts else "default_zero"
    method = config["method"]
    dense_limit = config["irka_dense_limit"]
    stage_order = min(n - 1, max(max_order, int(round(config["irka_stage_factor"] * max_order))))
    needs_krylov = method in ("krylov", "both")
    needs_stage = method in ("irka", "both") and n > dense_limit

    poles: np.ndarray | None = None
    poles_source = ""
    if n <= dense_limit:
        poles, poles_source = fom_poles(a_std, dense_limit)
    v_big = np.zeros((n, 0))
    basis_columns = 0
    shift_attempts: list[dict[str, Any]] = []
    if needs_krylov or needs_stage:
        max_cols = max(max_order, stage_order) if needs_stage else max_order
        shift_candidates: list[tuple[list[complex], str]] = [(shifts, shift_rule)]
        if not explicit_shifts:
            shift_candidates.extend(
                ([shift], rule)
                for shift, rule in _fallback_shift_candidates(a_std, dense_limit)
            )
        for candidate_shifts, candidate_rule in shift_candidates:
            trial_columns = 0
            failure = ""
            try:
                trial = krylov_basis(
                    a_std, b_live, candidate_shifts, max_cols, config["ordering"]
                )
                trial_columns = int(trial.shape[1])
                if needs_stage and trial_columns <= max_order:
                    failure = (
                        f"Krylov stage basis has only {trial_columns} columns, which "
                        f"cannot host IRKA for order {max_order}"
                    )
                elif needs_krylov and trial_columns < min(orders):
                    failure = (
                        f"Krylov basis has only {trial_columns} columns, below the "
                        f"smallest order {min(orders)}"
                    )
            except StateSpaceError as error:
                failure = str(error)
            if failure:
                shift_attempts.append(_shift_attempt(
                    candidate_shifts, candidate_rule, columns=trial_columns, error=failure,
                ))
                continue
            v_big = trial
            shifts = candidate_shifts
            shift_rule = candidate_rule
            basis_columns = trial_columns
            break
        if not basis_columns:
            attempts = "; ".join(
                f"{item['rule']} {[entry['real'] for entry in item['shifts']]}: {item['error']}"
                for item in shift_attempts
            )
            raise StateSpaceError(
                "no shift produced a Krylov basis large enough for the requested orders "
                f"({attempts}); pass shifts=<value> away from the full-order poles, or lower orders"
            )

    if poles is None:
        v_max = v_big[:, :max_order]
        poles = np.linalg.eigvals(np.asarray(v_max.T @ (a_std @ v_max)))
        poles_source = "largest_krylov_candidate"
    horizon = config["horizon"]
    if horizon is None:
        horizon, horizon_rule = horizon_from_poles(poles, config["horizon_factor"])
    else:
        horizon_rule = "explicit_horizon_parameter"
    steps = config["steps"]
    dt = horizon / steps

    truth_started = time.perf_counter()
    truth = step_response(a_std, b_dense, c_dense, d_dense, dt, steps, dense_limit)
    truth_seconds = time.perf_counter() - truth_started
    truth_live = truth[:, live, :]
    if not np.isfinite(truth).all():
        raise StateSpaceError("the full-order step response is not finite; check A and E")

    candidates: list[dict[str, Any]] = []
    krylov_orders = [order for order in orders if order <= basis_columns] if needs_krylov else []
    for order in krylov_orders:
        started = time.perf_counter()
        v = v_big[:, :order]
        a_r, b_r, c_r, d_r = project(a_std, b_live, c_dense, d_live, v)
        pred, metrics, abscissa = evaluate(a_r, b_r, c_r, d_r, truth_live, dt, steps, dense_limit)
        candidates.append({
            "order": order, "method": "krylov", "a": a_r, "b": b_r, "c": c_r, "d": d_r,
            "prediction": pred, "metrics": metrics, "spectral_abscissa": abscissa,
            "stable": abscissa is not None and abscissa < 0.0,
            "seconds": time.perf_counter() - started, "irka": None,
        })
    if method in ("irka", "both"):
        stage_v = v_big[:, :stage_order] if needs_stage else None
        for order in orders:
            started = time.perf_counter()
            try:
                a_r, b_r, c_r, d_r, irka_info = irka_rom(
                    a_std, b_live, c_dense, stage_v, d_live, order,
                    config["irka_tol"], config["irka_maxit"], config["irka_projection"],
                )
                pred, metrics, abscissa = evaluate(
                    a_r, b_r, c_r, d_r, truth_live, dt, steps, dense_limit,
                )
            except Exception as error:  # noqa: BLE001 - pyMOR raises bare ValueError/LinAlgError
                # One ill-conditioned or degenerate order must not sink the whole scan.
                candidates.append({
                    "order": order, "method": "irka", "a": None, "b": None, "c": None, "d": None,
                    "prediction": None, "irka": None, "spectral_abscissa": None,
                    "stable": False, "error": f"{type(error).__name__}: {error}",
                    "metrics": {"max_rel_l2": None, "mean_rel_l2": None, "max_abs": None, "relative_l2": None},
                    "seconds": time.perf_counter() - started,
                })
                continue
            candidates.append({
                "order": order, "method": "irka", "a": a_r, "b": b_r, "c": c_r, "d": d_r,
                "prediction": pred, "metrics": metrics, "spectral_abscissa": abscissa,
                "stable": abscissa is not None and abscissa < 0.0,
                "seconds": time.perf_counter() - started, "irka": irka_info,
            })
    built = [item for item in candidates if "error" not in item]
    if not built:
        reasons = "; ".join(f"order {item['order']}: {item['error']}" for item in candidates) or "no orders requested"
        raise StateSpaceError(f"no candidate could be built ({reasons})")

    chosen, selected_deployable, selection_reason = _select(built, config["deployable_rel_l2"])
    r = chosen["order"]
    a_r, b_r, c_r, d_r = chosen["a"], chosen["b"], chosen["c"], chosen["d"]
    b_full = np.zeros((r, fom.n_inputs))
    b_full[:, live] = b_r
    d_full = d_dense.copy()
    zoh_check = _zoh_check(a_r, b_r, c_r, d_r, chosen["prediction"], dt)
    poles_sel = np.linalg.eigvals(a_r)
    channels: list[dict[str, Any]] = []
    for input_index, input_name in enumerate(fom.input_names):
        for output_index, output_name in enumerate(fom.output_names):
            is_dead = input_index in dead
            rel = None
            if not is_dead:
                column = live.index(input_index)
                rel = relative_l2(
                    chosen["prediction"][:, column, output_index],
                    truth_live[:, column, output_index],
                )
            channels.append({
                "input": input_name, "output": output_name,
                "selected_order": 0 if is_dead else r, "relL2": rel, "dead_input": is_dead,
            })
    order_scan = [
        {
            "order": item["order"], "method": item["method"], "stable": item["stable"],
            "max_rel_l2": item["metrics"]["max_rel_l2"],
            "mean_rel_l2": item["metrics"]["mean_rel_l2"],
            "seconds": round(float(item["seconds"]), 3),
            "spectral_abscissa": item["spectral_abscissa"],
            **({"error": item["error"]} if item.get("error") else {}),
            **({"irka": item["irka"]} if item["irka"] else {}),
        }
        for item in candidates
    ]
    projection = {
        "method": chosen["method"],
        "shifts": [{"real": float(shift.real), "imag": float(shift.imag)} for shift in shifts],
        "shift_rule": shift_rule,
        **({"shift_attempts": shift_attempts} if shift_attempts else {}),
        "orders_rule": orders_rule,
        "ordering": config["ordering"],
        "stage_order": stage_order if chosen["method"] == "irka" and needs_stage else None,
        "irka": chosen["irka"],
        "horizon": horizon, "steps": steps, "dt": dt,
        "horizon_rule": horizon_rule, "poles_source": poles_source,
        "truth": "implicit_euler_unit_step_on_full_order_model",
        "truth_seconds": round(float(truth_seconds), 3),
        "krylov_basis_columns": basis_columns,
    }
    model: dict[str, Any] = {
        "model_type": "continuous_lti_state_space",
        "inputs": fom.input_names,
        "outputs": fom.output_names,
        "input_names": fom.input_names,
        "output_names": fom.output_names,
        "state_names": [f"mode_{index}" for index in range(r)],
        "sample_period": dt,
        "domain_guard": {
            "policy": "time_domain_only",
            "source_excitation": "unit_step",
            "time_range": [0.0, horizon],
            "input_ranges": None,
            "note": (
                "The ROM reproduces the FOM unit-step response on the exported time range "
                "only; no amplitude range was sampled. Validate amplitude linearity "
                "separately before deployment."
            ),
        },
        "deployment_formats": ["npz", "onnx", "torch", "modelica"],
        "discretization": "exact zero-order hold via scipy.linalg.expm",
        "usage": (
            "Integrate dx/dt=A*x+B*u exactly per sample (ZOH) with the exported sample "
            "period; y=C*x+D*u."
        ),
        "method": chosen["method"],
        "projection": projection,
        "selected_order": r,
        "selected_deployable": selected_deployable,
        "selection_reason": selection_reason,
        "live_inputs": live,
        "dead_inputs": dead,
        "channels": channels,
        "validation": chosen["metrics"],
        "order_scan": order_scan,
        "official_comparison": vendor_comparison(
            system, truth_live, live, dt, steps, dense_limit,
        ),
        "fom": {
            "order": n, "n_inputs": fom.n_inputs, "n_outputs": fom.n_outputs,
            "sparse": bool(sp.issparse(a_std)), "a_nnz": fom_report["a_nnz"],
            "E_form": fom_report["E_form"],
            "standardization": fom.meta.get("standardization"),
            "dead_inputs": dead, "source_kind": system.source_kind,
        },
        "train_metrics": {
            "package_step_check_zoh_vs_implicit_euler": zoh_check,
            "dt_times_max_abs_pole": (
                float(dt * np.max(np.abs(poles_sel))) if poles_sel.size and np.isfinite(poles_sel).all() else None
            ),
            "validation_scheme": "implicit_euler_on_fom_and_candidates; package uses exact ZOH",
            "validation_rel_l2": chosen["metrics"]["relative_l2"],
            "deployable_threshold": config["deployable_rel_l2"],
            "candidates": len(built),
            "failed_candidates": len(candidates) - len(built),
            "total_seconds": round(float(time.perf_counter() - total_started), 3),
        },
        "deployables": ["LTI_ROM.mo"],
    }
    arrays = {
        "A": a_r, "B": b_full, "C": c_r, "D": d_full,
        "times": np.arange(steps + 1) * dt,
        "step_response": chosen["prediction"],
        "fom_step_response": truth,
        "poles_real": np.real(poles_sel), "poles_imag": np.imag(poles_sel),
        "live_inputs": np.asarray(live, dtype=np.int64),
    }
    return {
        "model": model,
        "arrays": arrays,
        "modelica": modelica_lti_source(a_r, b_full, c_r, d_full),
        "validation": chosen["metrics"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--params", default="")
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    result = fit(args.data_dir, parse_params(args.params))
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    fit_json = output_dir / "fit_model.json"
    fit_npz = output_dir / "fit_model.npz"
    write_fit_result(result["model"], result["arrays"], fit_json, fit_npz)
    (output_dir / "LTI_ROM.mo").write_text(result["modelica"], encoding="utf8")
    if args.json_out:
        write_result(args.json_out, {
            "status": "ok",
            "route": "F",
            "model_type": "continuous_lti_state_space",
            "fit_model": str(fit_json),
            "fit_npz": str(fit_npz),
            "validation": result["validation"],
            "projection": result["model"]["projection"],
            "order_scan": result["model"]["order_scan"],
            "official_comparison": result["model"]["official_comparison"],
            "dead_inputs": result["model"]["dead_inputs"],
            "fom": result["model"]["fom"],
            "deployables": result["model"]["deployables"],
            "selected_order": result["model"]["selected_order"],
            "selected_deployable": result["model"]["selected_deployable"],
            "train_metrics": result["model"]["train_metrics"],
        })
    print(f"Route F {result['model']['method']} ROM (order {result['model']['selected_order']}) "
          f"written to {fit_json}")


if __name__ == "__main__":
    main()
