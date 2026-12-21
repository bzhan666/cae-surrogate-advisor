"""Shared verdict helpers for the G1 linearity scripts."""
from __future__ import annotations


def baseline_warning(
    fmax: float, fmean: float, bmax: float, bmean: float
) -> tuple[str, str] | None:
    """Classify an affine fit that barely beats the train-mean baseline.

    One bad held-out output (``fmax`` close to ``bmax``) is usually a
    coverage or interpolation gap, not evidence that the linear model
    explains nothing.  Only a fit that fails on both the worst and the
    average output gets the strong warning.
    """
    if fmax >= 0.9 * bmax and fmean >= 0.9 * bmean:
        return (
            "WARNING",
            "not better than the train-mean baseline - check rank/coverage "
            "before blaming nonlinearity",
        )
    if fmax >= 0.9 * bmax:
        return (
            "NOTE",
            "the worst held-out output barely improves on the train-mean "
            "baseline; this looks like a coverage/interpolation gap, not "
            "pure nonlinearity",
        )
    return None
