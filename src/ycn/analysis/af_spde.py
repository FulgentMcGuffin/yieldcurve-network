"""Dynamic Nelson-Siegel with a Gaussian random field on the residuals.

Model: yield = DNS fit + field + noise, where the DNS residuals ``R`` (dates x
maturities) are modelled as a zero-mean Gaussian field with separable
exponential covariance ``a^2 * K_t (x) K_m``. Time is in trading-day steps and
maturity in years. The reported residual is ``R - E[field | R]``.

Simplifications, relative to the SPDE/INLA construction in arXiv:2512.23910:

* Dense exponential kernels (Matern nu = 1/2, the 1-D SPDE solution with
  alpha = 1), not sparse SPDE precision matrices. Exact, O(T^3 + M^3).
* Hyperparameters ``(time length, maturity length, noise ratio)`` are chosen by
  grid search on the closed-form marginal likelihood, not by MCMC.

**Two-sided smoother.** The posterior mean uses dates after ``t`` as well as
before it, so the residuals are look-ahead. ``diagnostics["two_sided_smoother"]``
is ``True`` for that reason. Do not compare them with out-of-sample residuals
from a one-sided model.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import numpy as np

from .af_models import ModelSpec, PanelFit, ResidualModel, fit_ns_panel

TIME_LENGTHS = (5.0, 20.0, 60.0)  # dates
MATURITY_LENGTHS = (0.5, 2.0, 5.0)  # years
NOISE_RATIOS = (0.1, 0.3, 1.0)  # noise sd as a fraction of residual sd


def _exp_kernel(x: np.ndarray, length: float) -> np.ndarray:
    """Exponential (Matern 1/2) covariance over a 1-D grid."""
    return np.exp(-np.abs(x[:, None] - x[None, :]) / length)


def smooth_field(
    resid: np.ndarray, maturities: np.ndarray
) -> tuple[np.ndarray, dict[str, float]]:
    """Posterior mean of a separable Gaussian field observed on a full grid.

    Diagonalising both kernels turns the Kronecker-structured solve into an
    elementwise shrinkage of the rotated residuals, so the hyperparameter grid
    costs one eigendecomposition per length scale.

    Args:
        resid: DNS residuals, shape ``(n_dates, n_terms)``, complete grid.
        maturities: Maturities in years, shape ``(n_terms,)``.

    Returns:
        ``(field, hyper)``: the posterior-mean field with the residual's shape,
        and the selected ``time_length``, ``maturity_length``, ``noise_ratio``
        and ``log_marginal_likelihood``. Zeros and empty ``hyper`` when the
        residuals are degenerate.
    """
    n_dates = resid.shape[0]
    amp = float(np.std(resid))
    if n_dates < 2 or amp == 0.0 or not np.isfinite(amp):
        return np.zeros_like(resid), {}

    t_idx = np.arange(n_dates, dtype=float)
    m = np.asarray(maturities, dtype=float)
    best: tuple[float, ...] | None = None

    for lt in TIME_LENGTHS:
        lam_t, q_t = np.linalg.eigh(_exp_kernel(t_idx, lt))
        g_t = q_t.T @ resid
        for lm in MATURITY_LENGTHS:
            lam_m, q_m = np.linalg.eigh(_exp_kernel(m, lm))
            g = g_t @ q_m
            lam = amp**2 * np.outer(
                np.clip(lam_t, 0.0, None), np.clip(lam_m, 0.0, None)
            )
            for c in NOISE_RATIOS:
                s2 = (c * amp) ** 2
                d = lam + s2
                loglik = -0.5 * float(np.sum(g**2 / d + np.log(d)))
                if best is None or loglik > best[0]:
                    best = (loglik, lt, lm, c, q_t, q_m, g, lam, s2)

    assert best is not None  # the grids are non-empty
    loglik, lt, lm, c, q_t, q_m, g, lam, s2 = best
    field = q_t @ ((lam / (lam + s2)) * g) @ q_m.T
    hyper = {
        "time_length": lt,
        "maturity_length": lm,
        "noise_ratio": c,
        "log_marginal_likelihood": loglik,
    }
    return field, hyper


def fit_spde_panel(
    maturities: np.ndarray,
    yields: np.ndarray,
    spec: ModelSpec,
    *,
    on_chunk: Callable[[], None] | None = None,
    **kwargs: object,
) -> PanelFit:
    """DNS per date, then remove the smoothed residual field.

    Args:
        maturities: Maturities in years, shape ``(n_terms,)``.
        yields: Yields, shape ``(n_dates, n_terms)``, in the caller's units.
        spec: Passed to :func:`fit_ns_panel`; ``spec.decay`` sets the DNS decay.
        on_chunk: Progress hook for the per-date DNS pass.
        **kwargs: Ignored; accepted for the :class:`PanelFitter` protocol.

    Returns:
        A :class:`PanelFit` with the DNS factors and ``residuals`` after the
        field. ``diagnostics`` holds the field hyperparameters and
        ``two_sided_smoother=True``.
    """
    del kwargs
    base = fit_ns_panel(maturities, yields, spec, on_chunk=on_chunk)
    field, hyper = smooth_field(base.residuals, np.asarray(maturities, dtype=float))
    diagnostics = {
        **base.diagnostics,
        "model": ResidualModel.SPDE.value,
        "two_sided_smoother": True,
        "field_hyper": hyper,
    }
    return replace(base, residuals=base.residuals - field, diagnostics=diagnostics)
