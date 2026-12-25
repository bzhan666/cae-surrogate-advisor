"""Route F fitter: projection-based LTI ROM from full-order state-space operators.

The input is a first-order system ``E dx/dt = A x + B u``, ``y = C x + D u``
read from a ``.mat`` / ``.npz`` file or a Twin Builder ROM Builder ``.red``
container.  Krylov (shift-and-invert Arnoldi) and IRKA (pyMOR) bases are
projected onto the full-order model, every candidate is integrated with the
same exact zero-order hold the deployed package uses and compared with the
FOM's unit-step response (exact ZOH for small FOMs, second-order BDF2
substeps sized by a wall-clock budget for large ones) on a grid that resolves
the fastest oscillation; the smallest stable candidate whose measured error
plus the reference's own discretization error stays under the deployability
threshold wins.
pyMOR is imported only inside the IRKA branch, so the Krylov path and the
MCP process never load it.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable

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
        dead_outputs,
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
        dead_outputs,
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
# The deployed package integrates with exact ZOH at ``sample_period``, so the
# validation grid must resolve the fastest oscillation instead of being sized
# by the slowest pole alone (that grid aliased the fast modes and let a 5 %
# ROM pass as 1e-4).  Fewer samples per period than the minimum veto
# ``deployable`` whatever the measured error is.
_SAMPLES_PER_PERIOD = 20
_MIN_SAMPLES_PER_PERIOD = 10
_MAX_STEPS = 50_000
# FOMs up to this order get an exact exponential reference; larger ones use
# BDF2 substeps whose count is sized by a wall-clock budget so a 186k-state
# model neither runs for hours nor gets killed by the fitter timeout.
_EXACT_REFERENCE_ORDER = 1000
_MAX_SUBSTEPS = 64
# Default wall-clock budget for the full-order reference when fit() is called
# directly or as a detached job; a synchronous fit_surrogate call passes half
# of its own timeout instead.  Mirrored by cae_fitting.DEFAULT_TRUTH_BUDGET.
_DEFAULT_TRUTH_BUDGET = 900.0
_PROGRESS_EVERY = 10
# Substep count the budget hints are phrased for: the smallest count whose
# BDF2 reference error was measured low enough to resolve a 1e-4 threshold
# on the MotorShaft FOM.
_TRUTH_TARGET_SUBSTEPS = 4
# The reference error estimate is a BDF2 rollout of the selected ROM, so it
# only sees the modes the ROM carries.  When the ROM's fastest pole is this
# far below the FOM's Gershgorin bound, the FOM has fast modes the estimate
# cannot represent; it then bounds the slow-mode error alone and says so.
_SPECTRAL_REACH_SLOW = 1e-4
# Once the ROMs have converged, every candidate measures the reference's own
# error and "estimate > measured" is decided by 1e-3 noise.  A candidate spread
# no wider than the estimate, with the estimate at least this share of the
# measured error, is the same fact read off the scan instead of off one row.
_REFERENCE_SHARE_MIN = 0.5
# Dominant-pole search on a large sparse FOM.  The first shift-invert point
# sits this far left of the origin (relative to the Gershgorin bound); every
# round that lands among fast poles moves the shift to -min|p| / shrink, at
# most ``_POLE_SEARCH_ROUNDS`` times, until the found poles are more than
# ``_POLE_BRACKET_RATIO`` x farther from the origin than the shift (the shift
# sits inside the slow end) or stop shrinking (the slow cluster is bracketed).
# ARPACK gets ``_ARPACK_MAXITER`` restarts instead of scipy's default ``10 n``.
_DOMINANT_POLE_SHIFT_RATIO = 1e-9
_POLE_SHIFT_SHRINK = 100.0
_POLE_SEARCH_ROUNDS = 6
_POLE_BRACKET_RATIO = 10.0
_ARPACK_MAXITER = 1000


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
        "truth_budget_seconds": _float(
            params, "truth_budget_seconds", _DEFAULT_TRUTH_BUDGET, minimum=0.0, exclusive=True,
        ),
        "truth_substeps": (
            None if params.get("truth_substeps") is None or not str(params.get("truth_substeps")).strip()
            else _int(params, "truth_substeps", 1, minimum=1)
        ),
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


def fom_poles(a_std: Any, dense_limit: int) -> tuple[np.ndarray, str, list[dict[str, float]]]:
    """Poles closest to the imaginary axis, or all poles for small dense FOMs.

    ARPACK in regular mode cannot resolve a clustered end of the spectrum: a
    10,000-state heat-conduction model keeps its dominant poles within 1e-5
    of each other and of the origin, Lanczos never converges and burns its
    default ``maxiter = 10 n`` restarts (a quarter of an hour) before giving
    up.  Shift-invert around a point just left of the origin converges in a
    few solves; a pole at the origin (integrator) only makes the pivot small,
    never exactly singular.

    Shift-invert returns the poles *nearest the shift*, so one fixed shift is
    a guess about the spectral width: ``-1e-9 x Gershgorin`` lands in the slow
    region of a narrow FEM spectrum (heat model, G / lambda_dom ~ 4e3) but
    among the fast poles of a wide one (MotorShaft, G / lambda_dom ~ 6e12,
    which made the validation horizon 5700x too short without any signal).
    The search therefore brackets the slowest pole: each round moves the
    shift to ``-min|p| / _POLE_SHIFT_SHRINK`` and stops once the found poles
    are more than ``_POLE_BRACKET_RATIO`` x farther out than the shift (the
    shift is inside the slow end) or no slower pole appears (the slow cluster
    is bracketed).  Returns ``(poles, source, search_log)``; the log holds
    ``{"sigma", "min_abs_pole"}`` per round so the result can be audited.
    """
    n = a_std.shape[0]
    if n <= dense_limit:
        return np.linalg.eigvals(_dense(a_std)), "dense_eigvals", []
    sigma = -_DOMINANT_POLE_SHIFT_RATIO * max(1.0, gershgorin_magnitude(a_std))
    log: list[dict[str, float]] = []
    previous: float | None = None
    best_values: np.ndarray = np.zeros(0, dtype=complex)
    best_magnitude = float("inf")
    for _ in range(_POLE_SEARCH_ROUNDS):
        try:
            values = np.asarray(spla.eigs(
                a_std, k=min(8, n - 2), sigma=sigma, which="LM",
                return_eigenvectors=False, maxiter=_ARPACK_MAXITER,
            ), dtype=complex)
        except (RuntimeError, spla.ArpackNoConvergence, spla.ArpackError, TypeError, ValueError):
            return np.zeros(0, dtype=complex), "unavailable", log
        if not values.size:
            return np.zeros(0, dtype=complex), "unavailable", log
        magnitude = float(np.min(np.abs(values)))
        log.append({"sigma": float(sigma), "min_abs_pole": magnitude})
        if magnitude < best_magnitude:
            best_values, best_magnitude = values, magnitude
        if magnitude > _POLE_BRACKET_RATIO * abs(sigma) or (
            previous is not None and magnitude > 0.95 * previous
        ):
            return best_values, "arpack_shift_invert_bracketed", log
        previous, sigma = magnitude, -magnitude / _POLE_SHIFT_SHRINK
    return best_values, "arpack_shift_invert_bracket_max_iter", log


def dominant_pole_report(poles: np.ndarray | None) -> tuple[list[list[float]], float | None]:
    """``[[re, im], ...]`` of the slowest known FOM poles and their time constant.

    ``slowest_time_constant`` is ``1 / min |Re p|`` over the stable poles and
    ``None`` when no stable pole is known; the list keeps at most 8 poles,
    slowest first, so a result that disagrees with the physics can be audited
    without re-running the eigensolver.
    """
    if poles is None or not poles.size or not np.isfinite(poles).all():
        return [], None
    ordered = sorted((complex(value) for value in poles), key=lambda value: (abs(value), -value.real))
    stable = np.real(poles)[np.real(poles) < 0.0]
    slowest = float(1.0 / np.min(np.abs(stable))) if stable.size else None
    return [[float(value.real), float(value.imag)] for value in ordered[:8]], slowest


def gershgorin_magnitude(a_std: Any) -> float:
    """``max_i |a_ii| + sum_{j != i} |a_ij|``: an upper bound on every ``|p|``.

    Exact for a Toeplitz Laplacian and free of eigensolves; conservative
    (harmlessly large) for FEM matrices with a wide stiffness spread.
    """
    if sp.issparse(a_std):
        matrix = a_std.tocsr()
    else:
        matrix = sp.csr_matrix(np.asarray(a_std, dtype=float))
    diagonal = np.abs(matrix.diagonal())
    if not diagonal.size:
        return 0.0
    radius = np.asarray(abs(matrix).sum(axis=1)).ravel() - diagonal
    return float(np.max(diagonal + radius))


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


def fastest_pole_magnitude(
    a_std: Any, known_poles: np.ndarray, dense_limit: int,
) -> tuple[float, float, str]:
    """Largest |p| and largest |Im p| of the FOM.

    Dense FOMs use the full spectrum.  A large sparse FOM only has the
    dominant poles from the shift-invert search in hand, so ``|p|`` is
    bounded by the Gershgorin discs (ARPACK in regular mode cannot find the
    fastest pole of a clustered spectrum either).  The oscillation frequency
    comes from the dominant poles: a disc bound on ``|Im p|`` is the full disc
    radius, which would veto every real-symmetric FOM.  Returns
    ``(pole_magnitude, omega_max, source)``: the frequency sizes the
    validation grid, the magnitude is only reported as ``truth_pole_step``.
    """
    n = a_std.shape[0]
    known = np.asarray(known_poles, dtype=complex)
    if n <= dense_limit:
        poles = known if known.size == n else np.linalg.eigvals(_dense(a_std))
        magnitude = float(np.max(np.abs(poles))) if poles.size else 0.0
        omega = float(np.max(np.abs(np.imag(poles)))) if poles.size else 0.0
        return magnitude, omega, "dense_eigvals"
    magnitude = float(np.max(np.abs(known))) if known.size else 0.0
    omega = float(np.max(np.abs(np.imag(known)))) if known.size else 0.0
    return max(magnitude, gershgorin_magnitude(a_std)), omega, "gershgorin_bound_plus_dominant_poles"


def sampling_plan(
    horizon: float, steps_requested: int, omega_max: float,
) -> tuple[int, float, dict[str, Any]]:
    """Sample grid for the validation: ``horizon / steps`` with a cap on ``dt``.

    ``dt`` may not exceed ``2 pi / (_SAMPLES_PER_PERIOD * omega_max)``, so the
    fastest oscillation of the FOM is resolved on the grid the package will
    be deployed with.  The step count is raised to meet the cap and bounded
    by ``_MAX_STEPS``; ``samples_per_fastest_period`` is reported either way
    because the deployability veto reads it.
    """
    dt_cap = 2.0 * np.pi / (_SAMPLES_PER_PERIOD * omega_max) if omega_max > 0.0 else float("inf")
    steps = int(steps_requested)
    capped = False
    if horizon / steps > dt_cap:
        steps = int(np.ceil(horizon / dt_cap))
        if steps > _MAX_STEPS:
            steps = _MAX_STEPS
            capped = True
    dt = horizon / steps
    samples_per_period = (
        float(2.0 * np.pi / (omega_max * dt)) if omega_max > 0.0 and dt > 0.0 else None
    )
    return steps, dt, {
        "steps_requested": int(steps_requested),
        "dt_rule": (
            "horizon_over_requested_steps" if steps == int(steps_requested)
            else "resolved_fastest_oscillation"
        ),
        "samples_per_fastest_period": samples_per_period,
        "steps_capped": capped,
    }


def _fallback_shift_candidates(
    a_std: Any, dense_limit: int, poles: np.ndarray | None = None, source: str = "",
) -> list[tuple[complex, str]]:
    """Shifts left of the stable pole closest to the imaginary axis.

    The dominant stable pole itself is a forbidden target: ``sI - A`` is
    exactly singular there, and a shift that merely rounds onto it yields an
    LU factorization with a near-zero pivot that ``splu`` accepts silently.
    Halving comes first: a shift 0.1 % or 1 % left of the dominant pole
    gives a shift-invert gain of 1e3..1e4 on that pole against ~1 on the
    next one, which collapses the basis onto a single mode (order-6 relL2
    0.92 against 0.18 for the halved shift on the integrator fixture).

    ``poles`` / ``source`` reuse the dominant poles ``fit`` already searched
    for; a second ``fom_poles`` call would repeat every LU factorization.
    """
    if poles is None:
        poles, source, _search = fom_poles(a_std, dense_limit)
    if source == "unavailable" or not poles.size:
        return []
    stable = np.real(poles)[np.real(poles) < 0.0]
    if not stable.size:
        return []
    sigma = float(np.max(stable))
    return [
        (complex(sigma / 2.0), "dominant_stable_pole_halved"),
        (complex(sigma - max(1e-2 * abs(sigma), 1e-5)), "dominant_stable_pole_offset_left_1pct"),
        (complex(sigma - max(1e-3 * abs(sigma), 1e-6)), "dominant_stable_pole_offset_left"),
    ]


def _shift_attempt(shifts: list[complex], rule: str, **extra: Any) -> dict[str, Any]:
    return {
        "shifts": [{"real": float(shift.real), "imag": float(shift.imag)} for shift in shifts],
        "rule": rule,
        **extra,
    }


_SCHEMES = ("bdf2", "backward_euler")
_Solver = Callable[[np.ndarray], np.ndarray]


class _Progress:
    """Best-effort ``progress.json`` beside the fit result; never raises.

    ``started_unix`` is written once and reused by later instances (the CLI
    creates a second one for the export phase), so ``elapsed_s`` is wall time
    since the fit started rather than since the newest instance.  The file is
    replaced atomically; a reader never sees a half-written JSON and a failed
    write leaves the previous content in place.  ``fresh=True`` (the fit
    entry) ignores a file left by an earlier run in the same output
    directory; the later instances of the same run read the new start.
    """

    def __init__(self, path: Path | None, fresh: bool = False) -> None:
        self._path = path
        self._started_unix: float | None = None
        if path is None or fresh:
            return
        try:
            previous = json.loads(path.read_text(encoding="utf8"))
        except (OSError, ValueError):
            return
        started = previous.get("started_unix") if isinstance(previous, dict) else None
        if isinstance(started, (int, float)) and not isinstance(started, bool):
            self._started_unix = float(started)

    def write(self, phase: str, **fields: Any) -> None:
        if self._path is None:
            return
        started_unix = self._started_unix if self._started_unix is not None else time.time()
        self._started_unix = started_unix
        payload = {
            "phase": phase,
            "started_unix": started_unix,
            "elapsed_s": round(time.time() - started_unix, 3),
            **fields,
        }
        tmp = self._path.with_name(self._path.name + ".tmp")
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(json.dumps(payload, indent=2), encoding="utf8")
            os.replace(tmp, self._path)
        except OSError:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass


def _factorize(operator: Any, n: int, dense_limit: int) -> _Solver:
    """One LU factorization reused by every step of a rollout."""
    if n <= dense_limit:
        lu_piv = scipy.linalg.lu_factor(_dense(operator))

        def solve_dense(rhs: np.ndarray) -> np.ndarray:
            return scipy.linalg.lu_solve(lu_piv, rhs)

        return solve_dense
    factor = spla.splu(sp.csc_matrix(operator))

    def solve_sparse(rhs: np.ndarray) -> np.ndarray:
        return np.asarray(factor.solve(rhs))

    return solve_sparse


def _scheme_solvers(a: Any, n: int, h: float, scheme: str, dense_limit: int) -> dict[str, _Solver]:
    """Factor the operator(s) of ``scheme`` for step size ``h``."""
    identity = sp.identity(n, format="csc") if sp.issparse(a) else np.eye(n)
    if scheme == "backward_euler":
        return {"step": _factorize(identity - h * a, n, dense_limit)}
    # BDF2 needs two operators: the half-step start (I - h/2 A) and the
    # two-step matrix (3I - 2hA).
    return {
        "start": _factorize(identity - 0.5 * h * a, n, dense_limit),
        "step": _factorize(3.0 * identity - 2.0 * h * a, n, dense_limit),
    }


def _finite(state: np.ndarray, scheme: str) -> None:
    if not np.isfinite(state).all():
        raise StateSpaceError(
            f"{scheme} rollout produced a non-finite state; the operator is "
            "singular or the response diverges on this grid"
        )


def _rollout(
    a: Any, b: np.ndarray, c: np.ndarray, d: np.ndarray, dt: float, steps: int,
    substeps: int, scheme: str, solvers: dict[str, _Solver],
    on_sample: Callable[[int], None] | None = None,
) -> np.ndarray:
    n = a.shape[0]
    m = b.shape[1]
    h = dt / substeps
    state = np.zeros((n, m))
    out = np.empty((steps + 1, m, c.shape[0]))
    out[0] = d.T
    if steps <= 0:
        return out

    def record(index: int, value: np.ndarray) -> None:
        out[index] = (c @ value).T + d.T
        if on_sample is not None and index % _PROGRESS_EVERY == 0:
            on_sample(index)

    if scheme == "backward_euler":
        solve = solvers["step"]
        constant = h * b
        for index in range(1, steps + 1):
            for _ in range(substeps):
                state = solve(state + constant)
                _finite(state, scheme)
            record(index, state)
        return out

    # Second-order BDF2 started by two backward-Euler half steps.  The unit
    # step has one breakpoint (t = 0) and it lies inside the start, so the
    # two-step recursion keeps global second order on the rest of the grid:
    #   (3I - 2hA) x_{k+1} = 4 x_k - x_{k-1} + 2h b.
    solve_start = solvers["start"]
    solve_step = solvers["step"]
    half = 0.5 * h * b
    previous = state
    state = solve_start(solve_start(half) + half)
    _finite(state, scheme)
    if substeps == 1:
        record(1, state)
    constant = 2.0 * h * b
    for k in range(1, steps * substeps):
        following = solve_step(4.0 * state - previous + constant)
        _finite(following, scheme)
        previous, state = state, following
        if (k + 1) % substeps == 0:
            record((k + 1) // substeps, state)
    return out


def step_response(
    a: Any, b: np.ndarray, c: np.ndarray, d: np.ndarray, dt: float, steps: int, dense_limit: int,
    substeps: int = 1, scheme: str = "bdf2", solvers: dict[str, _Solver] | None = None,
    on_sample: Callable[[int], None] | None = None,
) -> np.ndarray:
    """Unit-step response with shape (steps+1, n_inputs, n_outputs).

    ``substeps`` internal steps of ``dt / substeps`` are taken between
    consecutive samples.  ``scheme="bdf2"`` (default) is the second-order
    reference; ``scheme="backward_euler"`` is the first-order rollout kept for
    the Modelica integrator diagnostic.  ``solvers`` may carry the
    factorizations :func:`reference_response` already built so the probe and
    the rollout share them.  A state that stops being finite raises
    ``StateSpaceError`` instead of reaching ``lu_solve`` (which rejects
    non-finite input with a bare ``ValueError``) or silently poisoning a
    sparse solve.
    """
    if scheme not in _SCHEMES:
        raise ValueError(f"scheme must be one of {', '.join(_SCHEMES)}; got {scheme!r}")
    substeps = max(int(substeps), 1)
    if solvers is None:
        solvers = _scheme_solvers(a, a.shape[0], dt / substeps, scheme, dense_limit)
    return _rollout(a, b, c, d, dt, steps, substeps, scheme, solvers, on_sample)


def zoh_step_response(
    a: Any, b: np.ndarray, c: np.ndarray, d: np.ndarray, dt: float, steps: int,
) -> np.ndarray:
    """Exact zero-order-hold unit-step response, shape (steps+1, n_inputs, n_outputs).

    This is the integrator the deployed package uses, so the candidate that
    is validated here is the candidate that ships.
    """
    a_dense = _dense(a)
    ad, bd = discretize_zoh(a_dense, np.asarray(b, dtype=float), dt)
    m = b.shape[1]
    state = np.zeros((a_dense.shape[0], m))
    out = np.empty((steps + 1, m, c.shape[0]))
    out[0] = (c @ state).T + d.T
    for index in range(steps):
        state = ad @ state + bd
        out[index + 1] = (c @ state).T + d.T
    return out


def _truth_budget_hint(
    steps: int, t_solve: float, t_factor: float, substeps: int = _TRUTH_TARGET_SUBSTEPS,
) -> str:
    """Cost of a ``substeps``-per-sample reference in budget and timeout terms."""
    target = steps * int(substeps) * t_solve + 2.0 * t_factor
    return (
        f"S={int(substeps)} needs about {target:.3g} s of truth budget "
        f"(truth_budget_seconds >= {target:.3g} s; a synchronous fit_surrogate "
        f"call needs timeout >= {2.0 * target:.3g} s)"
    )


def reference_response(
    a_std: Any, b: np.ndarray, c: np.ndarray, d: np.ndarray, dt: float, steps: int,
    dense_limit: int, pole_magnitude: float, budget_seconds: float = _DEFAULT_TRUTH_BUDGET,
    substeps_override: int | None = None, progress: _Progress | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Full-order unit-step response the candidates are measured against.

    Small FOMs get the exact ZOH response (the same discretization as the
    package).  Large FOMs cannot afford the exponential, so the truth is
    second-order BDF2 on ``dt / substeps``.  The two BDF2 operators are
    factorized once and timed, one solve is timed, and ``substeps`` is the
    largest count whose ``steps x substeps`` solves fit in
    ``budget_seconds`` (capped at ``_MAX_SUBSTEPS``); ``substeps_override``
    pins the count instead.  A budget that cannot afford one substep raises
    before the rollout starts instead of being killed by the fitter timeout
    later.  ``pole_magnitude`` is only reported as ``truth_pole_step``.
    """
    n = a_std.shape[0]
    if n <= min(_EXACT_REFERENCE_ORDER, dense_limit):
        return zoh_step_response(a_std, b, c, d, dt, steps), {
            "reference_discretization": "exact_zoh_expm",
            "truth_substeps_per_sample": None,
            "truth_substeps_rule": "exact_reference",
            "truth_substeps_capped": False,
            "truth_budget_exceeded": False,
            "truth_pole_step": None,
            "truth_budget_seconds": None,
            "truth_t_solve": None,
            "truth_t_factor": None,
        }
    budget = float(budget_seconds)
    identity = sp.identity(n, format="csc") if sp.issparse(a_std) else np.eye(n)
    factor_started = time.perf_counter()
    probe_solvers = {
        "start": _factorize(identity - 0.5 * dt * a_std, n, dense_limit),
        "step": _factorize(3.0 * identity - 2.0 * dt * a_std, n, dense_limit),
    }
    t_factor = max(time.perf_counter() - factor_started, 1e-9)
    t_solve = float("inf")
    for _ in range(2):
        solve_started = time.perf_counter()
        probe = probe_solvers["step"](np.asarray(b, dtype=float))
        t_solve = min(t_solve, max(time.perf_counter() - solve_started, 1e-12))
    _finite(probe, "bdf2")
    needed = steps * t_solve + 2.0 * t_factor
    if needed > budget:
        raise StateSpaceError(
            f"the full-order reference needs about {needed:.3g} s at 1 BDF2 substep "
            f"({steps} steps x {t_solve:.3g} s per solve + 2 factorizations x "
            f"{t_factor:.3g} s) but the truth budget is {budget:.3g} s; raise "
            "truth_budget_seconds (a synchronous call: its timeout), lower steps, or "
            f"shorten the horizon; {_truth_budget_hint(steps, t_solve, t_factor)}"
        )
    affordable = int(max(budget - 2.0 * t_factor, 0.0) // max(steps * t_solve, 1e-12))
    if substeps_override is not None:
        substeps = int(np.clip(int(substeps_override), 1, _MAX_SUBSTEPS))
        rule = "explicit_parameter"
        capped = int(substeps_override) > _MAX_SUBSTEPS
    else:
        substeps = int(min(affordable, _MAX_SUBSTEPS))
        rule = "wall_clock_budget"
        capped = affordable > _MAX_SUBSTEPS
    solvers = probe_solvers
    factor_sets = 1
    if substeps > 1:
        solvers = _scheme_solvers(a_std, n, dt / substeps, "bdf2", dense_limit)
        factor_sets = 2
    t_solve = float(t_solve)
    t_factor = float(t_factor)
    exceeded = steps * substeps * t_solve + factor_sets * t_factor > budget

    def on_sample(index: int) -> None:
        if progress is not None:
            progress.write(
                "truth", samples_done=index, samples_total=steps, substeps=substeps,
                t_solve=t_solve, t_factor=t_factor,
            )

    if progress is not None:
        progress.write(
            "truth", samples_done=0, samples_total=steps, substeps=substeps,
            t_solve=t_solve, t_factor=t_factor, budget_seconds=budget,
        )
    truth = step_response(
        a_std, b, c, d, dt, steps, dense_limit, substeps=substeps, scheme="bdf2",
        solvers=solvers, on_sample=on_sample,
    )
    return truth, {
        "reference_discretization": "bdf2_substeps",
        "truth_substeps_per_sample": substeps,
        "truth_substeps_rule": rule,
        "truth_pole_step": float(dt * pole_magnitude / substeps) if pole_magnitude > 0.0 else None,
        "truth_substeps_capped": capped,
        "truth_budget_seconds": budget,
        "truth_t_solve": t_solve,
        "truth_t_factor": t_factor,
        "truth_budget_exceeded": bool(exceeded),
    }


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


_NONE_METRICS: dict[str, Any] = {
    "max_rel_l2": None, "mean_rel_l2": None, "max_abs": None, "relative_l2": None,
}


def evaluate(
    a_r: np.ndarray, b_r: np.ndarray, c_r: np.ndarray, d_r: np.ndarray,
    truth_live: np.ndarray, dt: float, steps: int,
    output_columns: list[int] | None = None,
) -> tuple[np.ndarray, dict[str, Any], float | None]:
    """Exact-ZOH rollout of one candidate against the full-order truth.

    Stability is decided from the spectrum *before* the rollout: an unstable
    or non-finite candidate never reaches the exponential, so a diverging
    order cannot raise out of the scan (dense ``lu_solve`` rejects non-finite
    input with a bare ``ValueError``; the sparse path used to return NaN).
    ``output_columns`` selects the live outputs; structurally dead ones are
    left out of the metrics but kept in the returned prediction.
    """
    abscissa = spectral_abscissa(a_r)
    pred = np.full((steps + 1, b_r.shape[1], c_r.shape[0]), np.nan)
    finite = all(np.isfinite(matrix).all() for matrix in (a_r, b_r, c_r, d_r))
    if not finite or abscissa is None or abscissa >= 0.0:
        return pred, dict(_NONE_METRICS), abscissa
    try:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            pred = zoh_step_response(a_r, b_r, c_r, d_r, dt, steps)
    except (ValueError, FloatingPointError, np.linalg.LinAlgError):
        pred = np.full((steps + 1, b_r.shape[1], c_r.shape[0]), np.nan)
    keep = list(output_columns) if output_columns is not None else list(range(c_r.shape[0]))
    flat_pred = pred[:, :, keep].reshape(pred.shape[0], -1)
    flat_truth = truth_live[:, :, keep].reshape(truth_live.shape[0], -1)
    if np.isfinite(flat_pred).all():
        metrics: dict[str, Any] = column_metrics(flat_pred, flat_truth)
    else:
        metrics = dict(_NONE_METRICS)
    return pred, metrics, abscissa


def _max_fidelity(fidelity: dict[str, dict[str, float]]) -> float | None:
    values = [float(value) for row in fidelity.values() for value in row.values()]
    return max(values) if values else None


def vendor_comparison(
    system: StateSpace, truth_live: np.ndarray, live: list[int],
    dt: float, steps: int, dense_limit: int,
    output_columns: list[int] | None = None,
) -> dict[str, Any]:
    """Simulate every vendor ROM shipped with the input against the same truth."""
    rows: list[dict[str, Any]] = []
    keep = list(output_columns) if output_columns is not None else list(range(truth_live.shape[2]))
    flat_truth = truth_live[:, :, keep].reshape(truth_live.shape[0], -1)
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
                b_v = _dense(matrices["B"])
                c_v = _dense(matrices["C"])
                d_v = _dense(
                    matrices.get("D", np.zeros((c_v.shape[0], b_v.shape[1])))
                ).astype(float)
                reduced = standardize(StateSpace(
                    A=np.asarray(matrices["A"]), B=b_v, C=c_v, D=d_v,
                    E=matrices.get("E"), input_names=system.input_names,
                    output_names=system.output_names, source=system.source,
                    source_kind="red",
                ))
                abscissa = spectral_abscissa(_dense(reduced.A))
                row["stable"] = abscissa is not None and abscissa < 0.0
                if row["stable"]:
                    pred = zoh_step_response(
                        _dense(reduced.A), _dense(reduced.B)[:, live], _dense(reduced.C),
                        np.asarray(reduced.D, dtype=float)[:, live], dt, steps,
                    )
                    flat = pred[:, :, keep].reshape(pred.shape[0], -1)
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


def _scheme_deviation(
    a_r: np.ndarray, b_r: np.ndarray, c_r: np.ndarray, d_r: np.ndarray,
    prediction: np.ndarray, dt: float, dense_limit: int, substeps: int = 1,
    scheme: str = "bdf2",
) -> float | None:
    """How far a ``scheme`` rollout strays from the packaged ZOH response.

    ``substeps`` is passed through to :func:`step_response`.  ``None`` when the
    rollout diverges.
    """
    samples = int(prediction.shape[0])
    try:
        rollout = step_response(
            a_r, b_r, c_r, d_r, dt, samples - 1, dense_limit,
            substeps=substeps, scheme=scheme,
        )
    except StateSpaceError:
        return None
    if not (np.isfinite(rollout).all() and np.isfinite(prediction).all()):
        return None
    return relative_l2(rollout.reshape(samples, -1), prediction.reshape(samples, -1))


def _implicit_euler_deviation(
    a_r: np.ndarray, b_r: np.ndarray, c_r: np.ndarray, d_r: np.ndarray,
    prediction: np.ndarray, dt: float, dense_limit: int,
) -> float | None:
    """One-step implicit Euler against the package; informational for Modelica.

    Modelica integrators that default to implicit Euler see this offset; it is
    no longer the validation number, which now compares the package's own
    discretization with the FOM.
    """
    return _scheme_deviation(
        a_r, b_r, c_r, d_r, prediction, dt, dense_limit, substeps=1, scheme="backward_euler",
    )


def _reference_error_estimate(
    a_r: np.ndarray, b_r: np.ndarray, c_r: np.ndarray, d_r: np.ndarray,
    prediction: np.ndarray, dt: float, dense_limit: int, substeps: int | None,
) -> float | None:
    """Proxy for the reference's own discretization error.

    When the truth is BDF2 on ``substeps`` per sample, the same rollout is
    repeated on the candidate ROM and compared with its exact ZOH response.
    The ROM tracks the FOM closely, so the BDF2-vs-ZOH gap on the ROM is a
    stand-in for the gap on the FOM.  ``None`` when the truth is exact
    (nothing to estimate) or the rollout diverges; the caller must then treat
    the estimate as unknown, not as zero.
    """
    if not substeps or substeps < 1:
        return None
    return _scheme_deviation(
        a_r, b_r, c_r, d_r, prediction, dt, dense_limit, substeps=int(substeps),
        scheme="bdf2",
    )


def estimate_pole_shares(
    a_r: np.ndarray, b_r: np.ndarray, c_r: np.ndarray, dt: float, steps: int,
    substeps: int, top: int = 3,
) -> dict[str, Any] | None:
    """Per-pole share of the reference error estimate (diagnostic only).

    Diagonalizes the selected ROM and repeats the reference's BDF2 rollout
    (two backward-Euler half steps to start, exactly as :func:`_rollout`) on
    every scalar mode ``x' = lam x + 1``, comparing it with the exact unit
    step ``(exp(lam t) - 1) / lam`` on the sample grid.  A mode's share is
    its input/output gain ``|V^-1 B_j|^2 |C v_j|^2`` times the squared rollout
    error, divided by the gain-weighted exact response.  It answers *which*
    poles make the estimate fall slowly with ``substeps``: a pole with
    ``h |lam|`` of order one is outside BDF2's asymptotic range, so its error
    drops by much less than 4x per substep doubling.  ``None`` when the ROM
    cannot be diagonalized, a rollout diverges, or nothing is excited; the
    caller reports the estimate without this breakdown then.
    """
    try:
        values, vectors = np.linalg.eig(np.asarray(a_r, dtype=complex))
        inverse = np.linalg.inv(vectors)
    except np.linalg.LinAlgError:
        return None
    gains_in = inverse @ np.asarray(b_r, dtype=complex)
    gains_out = np.asarray(c_r, dtype=complex) @ vectors
    weights = (
        np.sum(np.abs(gains_in) ** 2, axis=1) * np.sum(np.abs(gains_out) ** 2, axis=0)
    )
    count = values.size
    if not count or not (np.isfinite(values).all() and np.isfinite(weights).all()):
        return None
    substeps = max(int(substeps), 1)
    h = float(dt) / substeps
    den_start = 1.0 - 0.5 * h * values
    den_step = 3.0 - 2.0 * h * values
    if np.any(np.abs(den_start) < 1e-300) or np.any(np.abs(den_step) < 1e-300):
        return None
    times = np.arange(int(steps) + 1) * float(dt)
    slow = np.abs(values) < 1e-300
    safe = np.where(slow, 1.0, values)
    exact = np.where(
        slow[None, :], times[:, None], np.expm1(times[:, None] * safe[None, :]) / safe[None, :],
    )
    rollout = np.zeros((int(steps) + 1, count), dtype=complex)
    state: np.ndarray = ((0.5 * h) / den_start + 0.5 * h) / den_start
    previous: np.ndarray = np.zeros(count, dtype=complex)
    if substeps == 1:
        rollout[1] = state
    for k in range(1, int(steps) * substeps):
        following = (4.0 * state - previous + 2.0 * h) / den_step
        previous, state = state, following
        if (k + 1) % substeps == 0:
            rollout[(k + 1) // substeps] = state
    if not (np.isfinite(rollout).all() and np.isfinite(exact).all()):
        return None
    error_energy = np.sum(np.abs(rollout - exact) ** 2, axis=0) * weights
    response_energy = np.sum(np.abs(exact) ** 2, axis=0) * weights
    total_error = float(error_energy.sum())
    total_response = float(response_energy.sum())
    if not (total_error > 0.0 and total_response > 0.0):
        return None
    ranked = np.argsort(-error_energy)
    return {
        "substeps": substeps,
        "relative_l2_modal": float(np.sqrt(total_error / total_response)),
        "top_poles": [
            {
                "real": float(values[j].real),
                "imag": float(values[j].imag),
                "share": float(error_energy[j] / total_error),
                "h_abs_lambda": float(h * abs(values[j])),
            }
            for j in ranked[: max(int(top), 1)]
        ],
    }


def _reference_limited(item: dict[str, Any]) -> bool:
    """True when the reference's own error estimate exceeds the measured error."""
    estimate = item.get("reference_error_estimate")
    measured = (item.get("metrics") or {}).get("relative_l2")
    return bool(
        estimate is not None
        and measured is not None
        and float(measured) > 0.0
        and float(estimate) > float(measured)
    )


def _plateau_limited(
    items: list[dict[str, Any]], estimate: float | None, measured_max: float | None,
) -> bool:
    """True when the stable candidates all sit on a value the estimate explains.

    Converged ROMs differ by far less than the reference's own error, so
    the measured error is the reference's, not the ROM's; this is the
    reference-limited fact seen across the scan rather than in one row.
    """
    if estimate is None or measured_max is None or len(items) < 2:
        return False
    maxima = [float(item["metrics"]["max_rel_l2"]) for item in items]
    return bool(
        max(maxima) - min(maxima) <= float(estimate)
        and float(estimate) >= _REFERENCE_SHARE_MIN * float(measured_max)
    )


def _unresolved_veto(
    unresolved_pairs: list[dict[str, Any]], max_truth_norm: float, threshold: float,
) -> str | None:
    """Absolute backstop for columns the relevance gate excluded.

    Exclusion is a relative-error rule (truth norm below the gate).  An
    excluded column whose absolute error is large against the largest
    column is a real defect (a near-zero output predicted with a large
    signal), not a denominator artifact, so it must still veto.
    """
    if not unresolved_pairs or max_truth_norm <= 0.0:
        return None
    worst = max(float(entry.get("error_norm") or 0.0) for entry in unresolved_pairs)
    if worst <= threshold * max_truth_norm:
        return None
    return (
        f"an unresolved output column has absolute error {worst:.3g}, above "
        f"deployable_rel_l2 x max_truth_norm ({threshold:.3g} x {max_truth_norm:.3g}); "
        "a near-zero output is predicted with a large signal"
    )


def effective_relative_l2(item: dict[str, Any]) -> float | None:
    """Measured ``max_rel_l2`` plus the reference's own discretization estimate.

    ``None`` when the measured error is missing or the estimate could not be
    computed (``reference_error_unresolved``), so nobody mistakes an unknown
    for zero.
    """
    measured = (item.get("metrics") or {}).get("max_rel_l2")
    if measured is None or item.get("reference_error_unresolved"):
        return None
    estimate = item.get("reference_error_estimate")
    return float(measured) + (float(estimate) if estimate is not None else 0.0)


def _effective_error(item: dict[str, Any]) -> float:
    value = effective_relative_l2(item)
    return float(value) if value is not None else float("inf")


def _select(candidates: list[dict[str, Any]], threshold: float) -> tuple[dict[str, Any], bool, str]:
    deployable = [
        item for item in candidates if item["stable"] and _effective_error(item) <= threshold
    ]
    if deployable:
        chosen = min(deployable, key=lambda item: (item["order"], _effective_error(item)))
        return chosen, True, (
            "smallest stable order under deployable_rel_l2 including the "
            "reference discretization estimate"
        )
    stable = [item for item in candidates if item["stable"]]
    if stable:
        chosen = min(stable, key=lambda item: (_effective_error(item), item["order"]))
        return chosen, False, (
            "no candidate under deployable_rel_l2 including the reference "
            "discretization estimate; best stable candidate selected"
        )
    chosen = min(
        candidates,
        key=lambda item: (
            item["spectral_abscissa"] if item["spectral_abscissa"] is not None else float("inf"),
            item["order"],
        ),
    )
    return chosen, False, "no stable candidate; closest to stable selected, do not deploy"


def fit(source: Path, params: dict, progress_path: Path | None = None) -> dict[str, Any]:
    config = settings(params)
    total_started = time.perf_counter()
    progress = _Progress(progress_path, fresh=True)
    progress.write("load", source=str(source))
    system = load_state_space(source)
    fom_report = describe(system)
    fom = standardize(system)
    n = fom.order
    requested_orders = config["orders"]
    orders_dropped: dict[str, str] = {
        str(order): f"order >= full order {n}" for order in requested_orders if order >= n
    }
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
    dead_out = dead_outputs(fom)
    keep_out = [index for index in range(fom.n_outputs) if index not in dead_out]
    if not keep_out:
        raise StateSpaceError("every output row of C and D is zero; nothing to validate")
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
    # The horizon is sized by the FOM's own dominant poles, not by the Ritz
    # values of a candidate that may turn out unstable.
    poles, poles_source, pole_search = fom_poles(a_std, dense_limit)
    if poles_source == "unavailable":
        poles = None
    dominant_poles, slowest_time_constant = dominant_pole_report(poles)
    dominant_pole_source = poles_source
    progress.write("basis", order=n, method=method, orders=orders)
    v_big = np.zeros((n, 0))
    basis_columns = 0
    shift_attempts: list[dict[str, Any]] = []
    if needs_krylov or needs_stage:
        # Every accepted shift is recorded, and the one yielding the widest
        # basis wins when none reaches the wanted width: a shift that merely
        # clears ``min(orders)`` can still be collapsed onto one mode.
        min_columns = max(min(orders), max_order + 1 if needs_stage else 1)
        wanted = max(min_columns, stage_order if needs_stage else max_order)
        shift_candidates: list[tuple[list[complex], str]] = [(shifts, shift_rule)]
        if not explicit_shifts:
            shift_candidates.extend(
                ([shift], rule)
                for shift, rule in _fallback_shift_candidates(
                    a_std, dense_limit, poles, poles_source,
                )
            )
        best: tuple[int, np.ndarray, list[complex], str] | None = None
        for candidate_shifts, candidate_rule in shift_candidates:
            trial_columns = 0
            failure = ""
            try:
                trial = krylov_basis(
                    a_std, b_live, candidate_shifts, wanted, config["ordering"]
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
            shift_attempts.append(_shift_attempt(
                candidate_shifts, candidate_rule, columns=trial_columns,
            ))
            if best is None or trial_columns > best[0]:
                best = (trial_columns, trial, candidate_shifts, candidate_rule)
            if trial_columns >= wanted:
                break
        if best is None:
            attempts = "; ".join(
                f"{item['rule']} {[entry['real'] for entry in item['shifts']]}: {item.get('error', '')}"
                for item in shift_attempts
            )
            raise StateSpaceError(
                "no shift produced a Krylov basis large enough for the requested orders "
                f"({attempts}); pass shifts=<value> away from the full-order poles, or lower orders"
            )
        basis_columns, v_big, shifts, shift_rule = best

    if poles is None:
        v_max = v_big[:, :max_order]
        poles = np.linalg.eigvals(np.asarray(v_max.T @ (a_std @ v_max)))
        poles_source = "largest_krylov_candidate"
    horizon = config["horizon"]
    if horizon is None:
        horizon, horizon_rule = horizon_from_poles(poles, config["horizon_factor"])
    else:
        horizon_rule = "explicit_horizon_parameter"
    pole_magnitude, omega_max, fastest_source = fastest_pole_magnitude(a_std, poles, dense_limit)
    steps, dt, sampling = sampling_plan(horizon, config["steps"], omega_max)

    progress.write("truth", samples_done=0, samples_total=steps, substeps=None)
    truth_started = time.perf_counter()
    truth, truth_meta = reference_response(
        a_std, b_dense, c_dense, d_dense, dt, steps, dense_limit, pole_magnitude,
        config["truth_budget_seconds"], config["truth_substeps"], progress,
    )
    truth_seconds = time.perf_counter() - truth_started
    truth_live = truth[:, live, :]
    if not np.isfinite(truth).all():
        raise StateSpaceError("the full-order step response is not finite; check A and E")

    candidates: list[dict[str, Any]] = []
    krylov_orders: list[int] = []
    if needs_krylov:
        for order in orders:
            if order <= basis_columns:
                krylov_orders.append(order)
            else:
                orders_dropped[str(order)] = f"krylov: basis has {basis_columns} columns"
    candidates_total = len(krylov_orders) + (len(orders) if method in ("irka", "both") else 0)

    def note_candidate() -> None:
        progress.write(
            "rollout", candidates_done=len(candidates), candidates_total=candidates_total,
        )

    note_candidate()
    for order in krylov_orders:
        started = time.perf_counter()
        try:
            v = v_big[:, :order]
            a_r, b_r, c_r, d_r = project(a_std, b_live, c_dense, d_live, v)
            pred, metrics, abscissa = evaluate(
                a_r, b_r, c_r, d_r, truth_live, dt, steps, output_columns=keep_out,
            )
        except Exception as error:  # noqa: BLE001 - one order must not sink the scan
            candidates.append({
                "order": order, "method": "krylov", "a": None, "b": None, "c": None, "d": None,
                "prediction": None, "irka": None, "spectral_abscissa": None,
                "stable": False, "error": f"{type(error).__name__}: {error}",
                "metrics": dict(_NONE_METRICS), "seconds": time.perf_counter() - started,
            })
            note_candidate()
            continue
        candidates.append({
            "order": order, "method": "krylov", "a": a_r, "b": b_r, "c": c_r, "d": d_r,
            "prediction": pred, "metrics": metrics, "spectral_abscissa": abscissa,
            "stable": abscissa is not None and abscissa < 0.0,
            "seconds": time.perf_counter() - started, "irka": None,
        })
        note_candidate()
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
                    a_r, b_r, c_r, d_r, truth_live, dt, steps, output_columns=keep_out,
                )
            except Exception as error:  # noqa: BLE001 - pyMOR raises bare ValueError/LinAlgError
                # One ill-conditioned or degenerate order must not sink the whole scan.
                candidates.append({
                    "order": order, "method": "irka", "a": None, "b": None, "c": None, "d": None,
                    "prediction": None, "irka": None, "spectral_abscissa": None,
                    "stable": False, "error": f"{type(error).__name__}: {error}",
                    "metrics": dict(_NONE_METRICS),
                    "seconds": time.perf_counter() - started,
                })
                note_candidate()
                continue
            candidates.append({
                "order": order, "method": "irka", "a": a_r, "b": b_r, "c": c_r, "d": d_r,
                "prediction": pred, "metrics": metrics, "spectral_abscissa": abscissa,
                "stable": abscissa is not None and abscissa < 0.0,
                "seconds": time.perf_counter() - started, "irka": irka_info,
            })
            note_candidate()
    built = [item for item in candidates if "error" not in item]
    if not built:
        reasons = "; ".join(f"order {item['order']}: {item['error']}" for item in candidates) or "no orders requested"
        if orders_dropped:
            reasons += "; dropped: " + "; ".join(f"order {k}: {v}" for k, v in orders_dropped.items())
        raise StateSpaceError(f"no candidate could be built ({reasons})")

    # The reference's own BDF2 error is estimated per candidate on the ROM
    # (same scheme, same substeps); an exact reference has nothing to estimate.
    truth_substeps = truth_meta["truth_substeps_per_sample"]
    for item in built:
        item["reference_error_estimate"] = _reference_error_estimate(
            item["a"], item["b"], item["c"], item["d"], item["prediction"], dt, dense_limit,
            truth_substeps,
        )
        item["reference_error_unresolved"] = (
            truth_substeps is not None and item["reference_error_estimate"] is None
        )
    chosen, selected_deployable, selection_reason = _select(built, config["deployable_rel_l2"])
    r = chosen["order"]
    a_r, b_r, c_r, d_r = chosen["a"], chosen["b"], chosen["c"], chosen["d"]
    b_full = np.zeros((r, fom.n_inputs))
    b_full[:, live] = b_r
    d_full = d_dense.copy()
    zoh_check = _implicit_euler_deviation(a_r, b_r, c_r, d_r, chosen["prediction"], dt, dense_limit)
    reference_error_estimate = chosen["reference_error_estimate"]
    stable_built = [item for item in built if item["stable"]]
    plateau_limited = _plateau_limited(
        stable_built, reference_error_estimate, chosen["metrics"].get("max_rel_l2"),
    )
    poles_sel = np.linalg.eigvals(a_r)
    # Informational: how much of the FOM's spectral range the ROM carries.
    # A small value means the estimate below is a slow-mode proxy only.
    fom_spectral_bound = gershgorin_magnitude(a_std)
    spectral_reach = (
        float(np.max(np.abs(poles_sel)) / fom_spectral_bound)
        if poles_sel.size and np.isfinite(poles_sel).all() and fom_spectral_bound > 0.0
        else None
    )
    truth_substeps = truth_meta["truth_substeps_per_sample"]
    pole_shares = (
        estimate_pole_shares(a_r, b_r, c_r, dt, steps, int(truth_substeps))
        if reference_error_estimate is not None and truth_substeps else None
    )
    channels: list[dict[str, Any]] = []
    for input_index, input_name in enumerate(fom.input_names):
        for output_index, output_name in enumerate(fom.output_names):
            is_dead = input_index in dead
            is_dead_output = output_index in dead_out
            rel = None
            if not is_dead and not is_dead_output:
                column = live.index(input_index)
                rel = relative_l2(
                    chosen["prediction"][:, column, output_index],
                    truth_live[:, column, output_index],
                )
            channels.append({
                "input": input_name, "output": output_name,
                "selected_order": 0 if is_dead or is_dead_output else r, "relL2": rel,
                "dead_input": is_dead, "dead_output": is_dead_output,
            })
    order_scan = [
        {
            "order": item["order"], "method": item["method"], "stable": item["stable"],
            "max_rel_l2": item["metrics"]["max_rel_l2"],
            "mean_rel_l2": item["metrics"]["mean_rel_l2"],
            "reference_error_estimate": item.get("reference_error_estimate"),
            "effective_relative_l2": effective_relative_l2(item),
            "reference_limited": _reference_limited(item) or plateau_limited,
            "seconds": round(float(item["seconds"]), 3),
            "spectral_abscissa": item["spectral_abscissa"],
            **({"error": item["error"]} if item.get("error") else {}),
            **({"irka": item["irka"]} if item["irka"] else {}),
        }
        for item in candidates
    ]
    reference_discretization = str(truth_meta["reference_discretization"])
    samples_per_period = sampling["samples_per_fastest_period"]
    deployable_vetoes: list[str] = []
    if samples_per_period is not None and samples_per_period < _MIN_SAMPLES_PER_PERIOD:
        deployable_vetoes.append(
            f"validation grid resolves the fastest oscillation with only "
            f"{samples_per_period:.1f} samples per period (minimum {_MIN_SAMPLES_PER_PERIOD}); "
            "the measured error is under-resolved"
        )
    if reference_error_estimate is not None and reference_error_estimate > 0.5 * config["deployable_rel_l2"]:
        t_solve_meta = truth_meta["truth_t_solve"]
        t_factor_meta = truth_meta["truth_t_factor"]
        hint = (
            "; " + _truth_budget_hint(steps, float(t_solve_meta), float(t_factor_meta))
            if t_solve_meta is not None and t_factor_meta is not None else ""
        )
        deployable_vetoes.append(
            f"reference discretization error estimate {reference_error_estimate:.3g} cannot "
            f"resolve deployable_rel_l2 {config['deployable_rel_l2']:.3g}; raise "
            "truth_budget_seconds (a synchronous call: its timeout) for more BDF2 substeps"
            + hint
        )
    if chosen.get("reference_error_unresolved"):
        deployable_vetoes.append(
            "the BDF2 reference rollout on the selected ROM diverged, so the "
            "reference's discretization error could not be estimated"
        )
    warnings: list[str] = []
    if truth_meta["truth_substeps_capped"]:
        warnings.append(
            f"validation reference capped at {truth_substeps} BDF2 substeps per sample "
            f"(wall-clock budget {float(truth_meta['truth_budget_seconds']):g} s, {steps} steps x "
            f"{float(truth_meta['truth_t_solve']):.3g} s per solve); check "
            "reference_error_estimate before trusting a small relative_l2"
        )
    if truth_meta["truth_budget_exceeded"]:
        warnings.append(
            f"explicit truth_substeps={truth_substeps} exceeds the truth budget "
            f"({float(truth_meta['truth_budget_seconds']):g} s); a synchronous "
            "call's timeout may kill the rollout"
        )
    validation_rel_l2 = chosen["metrics"]["relative_l2"]
    reference_limited_by = (
        "estimate_exceeds_measured" if _reference_limited(chosen)
        else "candidates_share_the_reference_error" if plateau_limited
        else "none"
    )
    reference_limited = reference_limited_by != "none"
    if reference_limited:
        warnings.append(
            f"validation relative_l2 {float(validation_rel_l2):.3g} is below the reference "
            f"discretization error estimate {reference_error_estimate:.3g}; the measured "
            "error is not resolved by the reference"
        )
    validation = dict(chosen["metrics"])
    # column_metrics reports flat (live input x live output) columns; name
    # the unresolved ones so a zero output can be told apart from a window
    # that is too short to excite it.
    column_warnings = [str(item) for item in validation.pop("warnings", None) or []]
    by_column = {int(entry["column"]): entry for entry in validation.get("per_column") or []}
    unresolved_pairs: list[dict[str, Any]] = []
    for flat_column in validation.get("unresolved_columns") or []:
        flat_column = int(flat_column)
        input_index = live[flat_column // len(keep_out)]
        output_index = keep_out[flat_column % len(keep_out)]
        entry = by_column.get(flat_column, {})
        unresolved_pairs.append({
            "input": fom.input_names[input_index], "input_index": input_index,
            "output": fom.output_names[output_index], "output_index": output_index,
            "truth_norm": entry.get("truth_norm"), "error_norm": entry.get("error_norm"),
            "relL2": entry.get("relL2"),
        })
    validation["unresolved_pairs"] = unresolved_pairs
    max_truth_norm = float(validation.get("max_truth_norm") or 0.0)
    if unresolved_pairs:
        column_warnings.append(
            f"{len(unresolved_pairs)} (input, output) pairs have no resolvable output within "
            f"the horizon ({horizon:.3g} s); excluded from max_rel_l2 (abs error reported in "
            "validation.unresolved_pairs). If unexpected, check for zero output rows or raise "
            "horizon_factor"
        )
        unresolved_veto = _unresolved_veto(
            unresolved_pairs, max_truth_norm, float(config["deployable_rel_l2"]),
        )
        if unresolved_veto:
            deployable_vetoes.append(unresolved_veto)
    warnings.extend(column_warnings)
    if reference_limited:
        measured_max = float(validation["max_rel_l2"])
        bound = measured_max + float(reference_error_estimate)
        t_solve_meta = truth_meta["truth_t_solve"]
        t_factor_meta = truth_meta["truth_t_factor"]
        budget_note = (
            "; " + _truth_budget_hint(
                steps, float(t_solve_meta), float(t_factor_meta), 2 * int(truth_substeps),
            )
            if t_solve_meta is not None and t_factor_meta is not None and truth_substeps
            else ""
        )
        warnings.append(
            f"measured max_rel_l2 {measured_max:.3g} is dominated by the reference's own "
            f"discretization error (estimate {reference_error_estimate:.3g}); the ROM error is "
            f"bounded by {bound:.3g}{budget_note}"
        )
    validation["reference_limited"] = reference_limited
    validation["reference_limited_by"] = reference_limited_by
    validation["effective_relative_l2"] = effective_relative_l2(chosen)
    if (
        reference_error_estimate is not None
        and spectral_reach is not None
        and spectral_reach < _SPECTRAL_REACH_SLOW
    ):
        warnings.append(
            f"spectral_reach {spectral_reach:.3g}: the ROM carries none of the FOM's fast "
            "modes (max |ROM pole| / Gershgorin bound); fast modes are outside the reference "
            "proxy, so reference_error_estimate bounds the slow-mode error only"
        )
    if deployable_vetoes:
        selected_deployable = False
        selection_reason = f"{selection_reason}; vetoed: {'; '.join(deployable_vetoes)}"
    elif reference_limited:
        stable_items = stable_built
        if stable_items:
            stable_orders = sorted(int(item["order"]) for item in stable_items)
            stable_maxima = [float(item["metrics"]["max_rel_l2"]) for item in stable_items]
            spans = (
                f"candidate max_rel_l2 spans {min(stable_maxima):.3g}-{max(stable_maxima):.3g} "
                f"against a reference estimate {reference_error_estimate:.3g}"
            )
            if plateau_limited:
                selection_reason += (
                    f"; orders {'/'.join(str(order) for order in stable_orders)} indistinguishable "
                    f"at S={truth_substeps} (reference-limited): {spans}; the order choice is not "
                    "resolved by this reference; smallest deployable order selected"
                )
            else:
                selection_reason += (
                    f"; reference-limited at S={truth_substeps}: {spans}, so differences below "
                    "the estimate are not resolved; smallest deployable order selected"
                )
    projection = {
        "method": chosen["method"],
        "shifts": [{"real": float(shift.real), "imag": float(shift.imag)} for shift in shifts],
        "shift_rule": shift_rule,
        **({"shift_attempts": shift_attempts} if shift_attempts else {}),
        "orders_rule": orders_rule,
        **({"orders_dropped": orders_dropped} if orders_dropped else {}),
        "ordering": config["ordering"],
        "stage_order": stage_order if chosen["method"] == "irka" and needs_stage else None,
        "irka": chosen["irka"],
        "horizon": horizon, "steps": steps, "dt": dt,
        "steps_requested": int(sampling["steps_requested"]),
        "dt_rule": sampling["dt_rule"],
        "samples_per_fastest_period": samples_per_period,
        "steps_capped": bool(sampling["steps_capped"]),
        "fastest_pole_source": fastest_source,
        "horizon_rule": horizon_rule, "poles_source": poles_source,
        "reference_discretization": reference_discretization,
        "truth_substeps_per_sample": truth_meta["truth_substeps_per_sample"],
        "truth_substeps_rule": truth_meta["truth_substeps_rule"],
        "truth_pole_step": truth_meta["truth_pole_step"],
        "truth_substeps_capped": bool(truth_meta["truth_substeps_capped"]),
        "truth_budget_seconds": truth_meta["truth_budget_seconds"],
        "truth_t_solve": truth_meta["truth_t_solve"],
        "truth_t_factor": truth_meta["truth_t_factor"],
        "truth_budget_exceeded": bool(truth_meta["truth_budget_exceeded"]),
        "truth": f"{reference_discretization}_unit_step_on_full_order_model",
        "truth_seconds": round(float(truth_seconds), 3),
        "krylov_basis_columns": basis_columns,
        "reference_error_estimate": reference_error_estimate,
        "spectral_reach": spectral_reach,
        "spectral_reach_note": (
            "max |ROM pole| / Gershgorin bound of the FOM; far below 1 means the "
            "reference_error_estimate is a slow-mode proxy that bounds the slow-mode "
            "discretization error only (informational, not a veto)"
        ),
        **({"estimate_pole_shares": pole_shares} if pole_shares else {}),
        **({
            "reference_error_note": (
                "BDF2 rollout of the selected ROM with the reference's own substeps, "
                "compared against its exact ZOH response; a proxy for the reference's "
                "discretization error, not for the ROM error; added to max_rel_l2 by "
                "validation.effective_relative_l2 and the deployability decision; "
                "validation.reference_limited is true when the estimate exceeds the "
                "measured relative_l2, or when every stable candidate sits on one value "
                "the estimate explains (validation.reference_limited_by names which); "
                "the measured error is then the reference's own, not the ROM's"
            ),
        } if reference_error_estimate is not None else {}),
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
        "deployable_vetoes": deployable_vetoes,
        "warnings": warnings,
        "live_inputs": live,
        "dead_inputs": dead,
        "live_outputs": keep_out,
        "dead_outputs": dead_out,
        "channels": channels,
        "validation": validation,
        "order_scan": order_scan,
        "official_comparison": vendor_comparison(
            system, truth_live, live, dt, steps, dense_limit, output_columns=keep_out,
        ),
        "fom": {
            "order": n, "n_inputs": fom.n_inputs, "n_outputs": fom.n_outputs,
            "sparse": bool(sp.issparse(a_std)), "a_nnz": fom_report["a_nnz"],
            "E_form": fom_report["E_form"],
            "standardization": fom.meta.get("standardization"),
            "dead_inputs": dead, "source_kind": system.source_kind,
            "dead_outputs": dead_out,
            "dominant_poles": dominant_poles,
            "dominant_pole_source": dominant_pole_source,
            "slowest_time_constant": slowest_time_constant,
            "pole_search": pole_search,
        },
        "train_metrics": {
            "implicit_euler_deviates_from_package_by": zoh_check,
            "dt_times_max_abs_pole": (
                float(dt * np.max(np.abs(poles_sel))) if poles_sel.size and np.isfinite(poles_sel).all() else None
            ),
            "validation_scheme": f"{reference_discretization}_on_fom; exact_zoh_on_candidates",
            "validation_rel_l2": chosen["metrics"]["relative_l2"],
            "validation_effective_relative_l2": validation["effective_relative_l2"],
            "reference_error_estimate": reference_error_estimate,
            "reference_limited": reference_limited,
            "reference_limited_by": reference_limited_by,
            "spectral_reach": spectral_reach,
            "truth_substeps_per_sample": truth_meta["truth_substeps_per_sample"],
            "truth_substeps_rule": truth_meta["truth_substeps_rule"],
            "truth_budget_seconds": truth_meta["truth_budget_seconds"],
            "truth_seconds": round(float(truth_seconds), 3),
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
    progress.write(
        "fit_complete", selected_order=r, selected_deployable=selected_deployable,
        relative_l2=validation.get("relative_l2"),
        effective_relative_l2=validation.get("effective_relative_l2"),
    )
    return {
        "model": model,
        "arrays": arrays,
        "modelica": modelica_lti_source(a_r, b_full, c_r, d_full),
        "validation": validation,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--params", default="")
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    progress_path = output_dir / "progress.json"
    try:
        result = fit(args.data_dir, parse_params(args.params), progress_path)
    except (StateSpaceError, ValueError) as exc:
        _Progress(progress_path).write("failed", error=str(exc))
        if args.json_out:
            write_result(args.json_out, {"status": "error", "route": "F", "error": str(exc)})
        raise
    output_dir.mkdir(parents=True, exist_ok=True)
    fit_json = output_dir / "fit_model.json"
    fit_npz = output_dir / "fit_model.npz"
    progress = _Progress(progress_path)
    progress.write(
        "export", selected_order=result["model"]["selected_order"],
        selected_deployable=result["model"]["selected_deployable"],
    )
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
            "dead_outputs": result["model"]["dead_outputs"],
            "fom": result["model"]["fom"],
            "deployables": result["model"]["deployables"],
            "selected_order": result["model"]["selected_order"],
            "selected_deployable": result["model"]["selected_deployable"],
            "deployable_vetoes": result["model"]["deployable_vetoes"],
            "train_metrics": result["model"]["train_metrics"],
        })
    progress.write(
        "done", selected_order=result["model"]["selected_order"],
        selected_deployable=result["model"]["selected_deployable"],
        relative_l2=result["validation"].get("relative_l2"),
        effective_relative_l2=result["validation"].get("effective_relative_l2"),
    )
    print(f"Route F {result['model']['method']} ROM (order {result['model']['selected_order']}) "
          f"written to {fit_json}")


if __name__ == "__main__":
    main()
