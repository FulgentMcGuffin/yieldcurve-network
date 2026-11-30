"""Self-driving neural loadings: time-varying NN loadings on a DNS base.

The loadings are the dynamic Nelson-Siegel basis plus a small network correction::

    X_t(m) = [1, f1(m) + g1(m; theta_t), f2(m) + g2(m; theta_t)]

``g`` is a one-hidden-layer tanh network with a zero-initialised output layer,
so ``theta_0`` reproduces plain DNS. Each date the factors ``beta_t`` are OLS on
``X_t``, and ``theta`` moves one step along the scaled gradient of that date's
fit error, with ``beta_t`` held fixed. Only past data drives ``theta`` before
each date, so the residuals are one-sided and do not look ahead.

Simplified from Kooiker, van Brummelen, Schaumburg & Zamojski (2026, Tinbergen
DP 26-007). The paper's identification restrictions and its full score-filter
derivation are not reproduced: the level loading is fixed at 1 and the
correction is an additive, zero-initialised term. Hyperparameters are set for
stability, not fidelity to the paper.

Requires the ``neural`` extra (torch).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .af_models import ModelSpec, PanelFit, ResidualModel
from .yield_curve_factors import ns_basis


@dataclass(frozen=True)
class SelfDrivingSpec:
    """Hyperparameters for the self-driving loadings filter.

    Args:
        hidden_size: Units in the loading correction network.
        step: Score step size, applied to the RMS-normalised gradient.
        rho: Decay of the squared-gradient average used for scaling.
    """

    hidden_size: int = 8
    step: float = 1e-2
    rho: float = 0.95


def _require_torch():
    """Import torch lazily, with the install hint from :mod:`af_neural`."""
    from .af_neural import _require_torch as require

    return require()


def fit_selfdriving_panel(
    maturities: np.ndarray,
    yields: np.ndarray,
    spec: ModelSpec,
    *,
    on_chunk: Callable[[], None] | None = None,
    **kwargs: object,
) -> PanelFit:
    """Run the self-driving loadings filter over the panel, one pass in time.

    Args:
        maturities: Maturities in years, shape ``(n_terms,)``.
        yields: Yields, shape ``(n_dates, n_terms)``, in the caller's units.
        spec: Uses ``spec.decay`` for the base DNS basis and ``spec.seed``.
        on_chunk: Progress hook, called every 200 dates.
        **kwargs: ``selfdriving`` may carry a :class:`SelfDrivingSpec`.

    Returns:
        A :class:`PanelFit` whose ``diagnostics`` set ``one_sided=True``.
    """
    torch = _require_torch()
    sd_spec = kwargs.get("selfdriving", SelfDrivingSpec())
    assert isinstance(sd_spec, SelfDrivingSpec)

    m = np.asarray(maturities, dtype=float)
    y_np = np.asarray(yields, dtype=float)
    n_dates, n_terms = y_np.shape
    decay = spec.decay if spec.decay is not None else 1.0
    base = np.column_stack(ns_basis(m, decay))  # (n_terms, 3)
    base_t = torch.as_tensor(base, dtype=torch.float64)
    m_t = torch.as_tensor(m[:, None] / 10.0, dtype=torch.float64)

    torch.manual_seed(spec.seed)
    net = torch.nn.Sequential(
        torch.nn.Linear(1, sd_spec.hidden_size),
        torch.nn.Tanh(),
        torch.nn.Linear(sd_spec.hidden_size, 2),
    ).double()
    torch.nn.init.zeros_(net[2].weight)
    torch.nn.init.zeros_(net[2].bias)
    params = list(net.parameters())
    sq_avg = [torch.zeros_like(p) for p in params]

    def loadings() -> torch.Tensor:
        corr = net(m_t)  # (n_terms, 2), zero at theta_0
        zero = torch.zeros(n_terms, 1, dtype=torch.float64)
        return base_t + torch.cat([zero, corr], dim=1)

    residuals = np.empty((n_dates, n_terms), dtype=float)
    factors = np.empty((n_dates, 3), dtype=float)
    rmses = np.empty(n_dates, dtype=float)

    for t in range(n_dates):
        y = torch.as_tensor(y_np[t], dtype=torch.float64)
        x = loadings()
        beta = torch.linalg.lstsq(x.detach(), y[:, None]).solution[:, 0]
        fit_err = y - x @ beta.detach()
        loss = torch.mean(fit_err**2)
        grads = torch.autograd.grad(loss, params)
        with torch.no_grad():
            for p, g, v in zip(params, grads, sq_avg):
                v.mul_(sd_spec.rho).addcmul_(g, g, value=1 - sd_spec.rho)
                p.sub_(sd_spec.step * g / (v.sqrt() + 1e-8))
        resid = fit_err.detach().numpy()
        residuals[t] = resid
        factors[t] = beta.detach().numpy()
        rmses[t] = np.sqrt(np.mean(resid**2))
        if on_chunk is not None and (t + 1) % 200 == 0:
            on_chunk()

    return PanelFit(
        residuals=residuals,
        factors=factors,
        decay=np.full(n_dates, decay, dtype=float),
        rmse=rmses,
        adjustment=np.zeros(n_terms, dtype=float),
        sigma=np.zeros((3, 3), dtype=float),
        diagnostics={
            "model": ResidualModel.SELF_DRIVING.value,
            "n_dates": n_dates,
            "one_sided": True,
            "step": sd_spec.step,
        },
    )
