"""Svensson four-factor curve as a registry residual fitter.

Adds a second curvature term to Nelson-Siegel (Svensson 1994)::

    y(tau) = b0 + b1 * f1(tau; l1) + b2 * f2(tau; l1) + b3 * f2(tau; l2)

Not arbitrage-free: the yield adjustment is zero, as for plain NS. The fit is
a per-date grid over the two decays ``(l1, l2)`` with ``l1 < l2``, then OLS.
Svensson's second decay is a free parameter only when the grid is searched, so
``ModelSpec.decay`` is ignored here.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .af_models import ModelSpec, PanelFit, ResidualModel
from .yield_curve_factors import ns_basis

# Decay grid in the repo's scale convention (loadings use exp(-tau / decay)).
DECAY_GRID = np.linspace(0.05, 2.0, 20)


def svensson_basis(maturities: np.ndarray, decay1: float, decay2: float) -> np.ndarray:
    """Build the Svensson loadings.

    Args:
        maturities: Time to maturity in years, shape ``(n_mat,)``.
        decay1: First decay (scale convention).
        decay2: Second decay (scale convention).

    Returns:
        Loadings of shape ``(n_mat, 4)`` for level, slope, curvature 1 and 2.
    """
    m = np.asarray(maturities, dtype=float)
    f0, f1, f2 = ns_basis(m, decay1)
    m_safe = np.where(m < 1e-6, 1e-6, m)
    e = np.exp(-m_safe / decay2)
    f3 = (1.0 - e) / (m_safe / decay2) - e
    return np.column_stack([f0, f1, f2, f3])


def _fit_date(
    maturities: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, float, float, np.ndarray]:
    """Grid-search the decays for one curve and return the best OLS fit.

    Returns:
        ``(beta, decay1, decay2, residuals)``, with ``beta`` of length 4.
    """
    best: tuple[float, np.ndarray, float, float, np.ndarray] | None = None
    for d1 in DECAY_GRID:
        for d2 in DECAY_GRID[DECAY_GRID > d1]:
            x = svensson_basis(maturities, d1, d2)
            beta = np.linalg.lstsq(x, y, rcond=None)[0]
            resid = y - x @ beta
            sse = float(resid @ resid)
            if best is None or sse < best[0]:
                best = (sse, beta, float(d1), float(d2), resid)
    assert best is not None  # DECAY_GRID has at least two points
    _, beta, d1, d2, resid = best
    return beta, d1, d2, resid


def fit_svensson_panel(
    maturities: np.ndarray,
    yields: np.ndarray,
    spec: ModelSpec,
    *,
    on_chunk: Callable[[], None] | None = None,
    **kwargs: object,
) -> PanelFit:
    """Fit the Svensson curve independently per date.

    Args:
        maturities: Maturities in years, shape ``(n_terms,)``.
        yields: Yields, shape ``(n_dates, n_terms)``, in the caller's units.
        spec: Model spec. Unused; decays are always searched.
        on_chunk: Called every 200 dates.
        **kwargs: Ignored; accepted for the :class:`PanelFitter` protocol.

    Returns:
        A :class:`PanelFit`. ``factors`` holds level, slope and curvature 1.
        ``diagnostics["curvature2"]`` and ``["decay2"]`` hold the second
        curvature and its decay per date.
    """
    del spec, kwargs  # no estimator options; decays are always searched
    maturities = np.asarray(maturities, dtype=float)
    yields = np.asarray(yields, dtype=float)
    n_dates, n_terms = yields.shape

    residuals = np.empty((n_dates, n_terms), dtype=float)
    factors = np.empty((n_dates, 3), dtype=float)
    curvature2 = np.empty(n_dates, dtype=float)
    decay1 = np.empty(n_dates, dtype=float)
    decay2 = np.empty(n_dates, dtype=float)
    rmses = np.empty(n_dates, dtype=float)

    for t in range(n_dates):
        beta, d1, d2, resid = _fit_date(maturities, yields[t])
        residuals[t] = resid
        factors[t] = beta[:3]
        curvature2[t] = beta[3]
        decay1[t], decay2[t] = d1, d2
        rmses[t] = np.sqrt(np.mean(resid**2))
        if on_chunk is not None and (t + 1) % 200 == 0:
            on_chunk()

    return PanelFit(
        residuals=residuals,
        factors=factors,
        decay=decay1,
        rmse=rmses,
        adjustment=np.zeros(n_terms, dtype=float),
        sigma=np.zeros((3, 3), dtype=float),
        diagnostics={
            "model": ResidualModel.SVENSSON.value,
            "n_dates": n_dates,
            "curvature2": curvature2,
            "decay2": decay2,
        },
    )
