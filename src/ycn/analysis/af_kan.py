"""KAN curve model: learned univariate spline loadings over maturity.

Each loading is a Kolmogorov-Arnold edge over maturity::

    phi_k(m) = w_k * silu(m) + sum_j c[k, j] * B_j(m)

with cubic B-splines ``B_j`` on a fixed knot grid and a SiLU base term, as in
Liu et al. (2024, arXiv:2404.19756). Loadings are ``X(m) = [1, phi_1(m), phi_2(m)]``
with the level fixed at 1. Factors ``beta_t`` are OLS on ``X`` for every date at
once, and ``(w, c)`` are trained by Adam on the panel reconstruction error
with a second-difference smoothness penalty on ``c``.

The loadings are time-invariant, so the model is a **panel** fit: residuals use
all dates, the same look-ahead caveat as the neural HJM model. ``diagnostics``
sets ``two_sided_smoother=True`` and ``in_sample=True``.

Requires the ``neural`` extra (torch). The KAN edge is written here rather than
taken from ``pykan``, which would be a new dependency.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import BSpline

from .af_models import ModelSpec, PanelFit, ResidualModel


@dataclass(frozen=True)
class KANSpec:
    """Hyperparameters for the KAN loading model.

    Args:
        n_knots: Interior knot intervals for the cubic B-spline grid.
        epochs: Adam steps.
        learning_rate: Adam step size.
        smooth_weight: Weight on the second-difference penalty on spline coefficients.
    """

    n_knots: int = 4
    epochs: int = 500
    learning_rate: float = 1e-2
    smooth_weight: float = 1e-4


def _basis(m_norm: np.ndarray, n_knots: int, degree: int = 3) -> np.ndarray:
    """Clamped B-spline design matrix on ``[0, 1]``, shape ``(n_terms, n_basis)``."""
    interior = np.linspace(0.0, 1.0, n_knots + 1)
    knots = np.concatenate([[0.0] * degree, interior, [1.0] * degree])
    return BSpline.design_matrix(np.clip(m_norm, 0.0, 1.0), knots, degree).toarray()


def fit_kan_panel(
    maturities: np.ndarray,
    yields: np.ndarray,
    spec: ModelSpec,
    *,
    on_chunk: Callable[[], None] | None = None,
    **kwargs: object,
) -> PanelFit:
    """Fit the KAN loadings to the whole panel.

    Args:
        maturities: Maturities in years, shape ``(n_terms,)``.
        yields: Yields, shape ``(n_dates, n_terms)``, in the caller's units.
        spec: Uses ``spec.seed``.
        on_chunk: Called once per 100 epochs.
        **kwargs: ``kan`` may carry a :class:`KANSpec`.

    Returns:
        A :class:`PanelFit`. ``diagnostics["loading_fit"]`` holds the trained
        ``(w, c)`` as lists, and ``diagnostics["loading_curve"]`` the loadings
        evaluated on ``maturities``.
    """
    import torch

    kan_spec = kwargs.get("kan", KANSpec())
    assert isinstance(kan_spec, KANSpec)
    torch.manual_seed(spec.seed)

    m = np.asarray(maturities, dtype=float)
    y_np = np.asarray(yields, dtype=float)
    n_dates, n_terms = y_np.shape
    m_lo, m_hi = float(m.min()), float(m.max())
    m_norm = (m - m_lo) / max(m_hi - m_lo, 1e-12)
    basis = torch.as_tensor(_basis(m_norm, kan_spec.n_knots), dtype=torch.float64)
    m_t = torch.as_tensor(m_norm, dtype=torch.float64)
    y = torch.as_tensor(y_np, dtype=torch.float64).T  # (n_terms, n_dates)

    n_basis = basis.shape[1]
    w = torch.zeros(2, dtype=torch.float64, requires_grad=True)
    c = torch.zeros(2, n_basis, dtype=torch.float64, requires_grad=True)
    with torch.no_grad():
        w.normal_(0.0, 0.1, generator=torch.Generator().manual_seed(spec.seed))
    opt = torch.optim.Adam([w, c], lr=kan_spec.learning_rate)

    def loadings() -> torch.Tensor:
        phi = w * torch.nn.functional.silu(m_t)[:, None] + basis @ c.T  # (n, 2)
        ones = torch.ones(n_terms, 1, dtype=torch.float64)
        return torch.cat([ones, phi], dim=1)

    def solve(x: torch.Tensor) -> torch.Tensor:
        return torch.linalg.lstsq(x, y).solution  # (3, n_dates)

    for epoch in range(kan_spec.epochs):
        opt.zero_grad()
        x = loadings()
        beta = solve(x)
        recon = torch.mean((y - x @ beta) ** 2)
        smooth = torch.sum(torch.diff(c, n=2, dim=1) ** 2)
        loss = recon + kan_spec.smooth_weight * smooth
        loss.backward()
        opt.step()
        if on_chunk is not None and (epoch + 1) % 100 == 0:
            on_chunk()

    with torch.no_grad():
        x = loadings()
        beta = solve(x)
        resid = (y - x @ beta).T.numpy()  # (n_dates, n_terms)

    return PanelFit(
        residuals=resid,
        factors=beta.T.numpy(),
        decay=np.full(n_dates, np.nan, dtype=float),
        rmse=np.sqrt(np.mean(resid**2, axis=1)),
        adjustment=np.zeros(n_terms, dtype=float),
        sigma=np.zeros((3, 3), dtype=float),
        diagnostics={
            "model": ResidualModel.KAN.value,
            "n_dates": n_dates,
            "two_sided_smoother": True,
            "in_sample": True,
            "loading_fit": {"w": w.detach().tolist(), "c": c.detach().tolist()},
            "loading_curve": x.numpy().tolist(),
        },
    )
