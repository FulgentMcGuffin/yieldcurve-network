"""Joint multi-curve deep model: one loading network shared across curves.

Simplified from Multiple Yield Curve Modeling and Forecasting using Deep Learning
(arXiv:2401.16985). Each curve ``c`` gets a learned embedding ``e_c``. A shared
tanh network maps ``(maturity, e_c)`` to two loadings, so curves with similar
embeddings share a loading surface. The level loading is fixed at 1. Factors
``beta_{c,t}`` are OLS on each curve's loadings, and the network and embeddings
are trained jointly by Adam on the panel reconstruction error.

Not in the :data:`ycn.analysis.af_models.FITTERS` registry. The registry
contract is one issuer per call, and this model needs every curve at once.
In-sample and two-sided, like :mod:`ycn.analysis.af_kan`.

Requires the ``neural`` extra (torch).
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np


class MultiCurveFit(NamedTuple):
    """Joint fit across curves.

    Attributes:
        residuals: ``(n_curves, n_dates, n_terms)``, in the input's units.
        factors: ``(n_curves, n_dates, 3)`` level, slope, curvature.
        embeddings: ``(n_curves, embed_dim)`` learned curve embeddings.
        loss: Final reconstruction MSE.
    """

    residuals: np.ndarray
    factors: np.ndarray
    embeddings: np.ndarray
    loss: float


def fit_multicurve_panel(
    maturities: np.ndarray,
    yields: np.ndarray,
    *,
    seed: int = 0,
    hidden: int = 16,
    embed_dim: int = 2,
    epochs: int = 400,
    learning_rate: float = 1e-2,
) -> MultiCurveFit:
    """Fit all curves jointly with a shared loading network.

    Args:
        maturities: Maturities in years, shape ``(n_terms,)``.
        yields: Yields, shape ``(n_curves, n_dates, n_terms)``, complete grid.
        seed: RNG seed for weights and embeddings.
        hidden: Units in the shared loading network.
        embed_dim: Curve embedding dimension.
        epochs: Adam steps.
        learning_rate: Adam step size.

    Returns:
        A :class:`MultiCurveFit`.

    Raises:
        ValueError: If ``yields`` is not three-dimensional.
    """
    import torch

    y_np = np.asarray(yields, dtype=float)
    if y_np.ndim != 3:
        raise ValueError(
            f"yields must be (n_curves, n_dates, n_terms), got {y_np.shape}"
        )
    n_curves, n_dates, n_terms = y_np.shape

    torch.manual_seed(seed)
    m = np.asarray(maturities, dtype=float)
    m_t = torch.as_tensor((m - m.min()) / max(np.ptp(m), 1e-12), dtype=torch.float64)
    # One row per (curve, maturity): the network input is [m, e_c].
    embed = torch.nn.Parameter(
        0.1 * torch.randn(n_curves, embed_dim, dtype=torch.float64)
    )
    net = torch.nn.Sequential(
        torch.nn.Linear(1 + embed_dim, hidden),
        torch.nn.Tanh(),
        torch.nn.Linear(hidden, 2),
    ).double()
    params = [embed, *net.parameters()]
    opt = torch.optim.Adam(params, lr=learning_rate)
    y = torch.as_tensor(y_np, dtype=torch.float64)  # (C, T, M)

    def design() -> torch.Tensor:
        """Loadings per curve, shape ``(C, M, 3)``."""
        inp = torch.cat(
            [
                m_t[None, :, None].expand(n_curves, n_terms, 1),
                embed[:, None, :].expand(n_curves, n_terms, embed_dim),
            ],
            dim=2,
        )
        phi = net(inp)  # (C, M, 2)
        ones = torch.ones(n_curves, n_terms, 1, dtype=torch.float64)
        return torch.cat([ones, phi], dim=2)

    def solve(x: torch.Tensor) -> torch.Tensor:
        """Per-curve OLS factors, shape ``(C, 3, T)``."""
        return torch.linalg.lstsq(x, y.transpose(1, 2)).solution

    for _ in range(epochs):
        opt.zero_grad()
        x = design()
        beta = solve(x)
        recon = torch.mean((y.transpose(1, 2) - x @ beta) ** 2)
        recon.backward()
        opt.step()

    with torch.no_grad():
        x = design()
        beta = solve(x)
        resid = (y.transpose(1, 2) - x @ beta).transpose(1, 2).numpy()
        loss = float(torch.mean((y.transpose(1, 2) - x @ beta) ** 2))
    return MultiCurveFit(
        residuals=resid,
        factors=beta.transpose(1, 2).numpy(),
        embeddings=embed.detach().numpy(),
        loss=loss,
    )
