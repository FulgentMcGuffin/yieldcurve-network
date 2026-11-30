"""Checks for the Svensson and DNS + SPDE residual models."""

from __future__ import annotations

import numpy as np
import pytest

from ycn.analysis.af_models import ModelSpec, ResidualModel, fit_panel
from ycn.analysis.af_spde import smooth_field
from ycn.analysis.af_svensson import DECAY_GRID, svensson_basis

MATS = np.array([0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0])


def _svensson_curve(beta: np.ndarray, d1: float, d2: float) -> np.ndarray:
    return svensson_basis(MATS, d1, d2) @ beta


def test_svensson_recovers_curve_on_grid():
    """A Svensson curve with decays on the grid is fitted almost exactly."""
    d1, d2 = DECAY_GRID[4], DECAY_GRID[12]
    y = _svensson_curve(np.array([4.0, -1.0, 0.5, -0.3]), d1, d2)
    spec = ModelSpec(ResidualModel.SVENSSON)
    fit = fit_panel(MATS, y[None, :], spec)
    assert np.max(np.abs(fit.residuals)) < 1e-8
    assert fit.diagnostics["decay2"][0] == pytest.approx(d2)
    assert fit.adjustment.tolist() == [0.0] * len(MATS)


def test_svensson_is_not_arbitrage_free():
    """Svensson carries no no-arbitrage adjustment, so it is not in the AF set."""
    assert not ResidualModel.SVENSSON.is_arbitrage_free


def test_smooth_field_recovers_smooth_separable_field():
    """A noiseless smooth field is returned almost unchanged."""
    t = np.arange(120, dtype=float)
    field = np.sin(t / 20.0)[:, None] * np.cos(MATS)[None, :]
    field *= 0.01
    smooth, hyper = smooth_field(field, MATS)
    assert hyper["time_length"] in (5.0, 20.0, 60.0)
    assert np.corrcoef(smooth.ravel(), field.ravel())[0, 1] > 0.95


def test_smooth_field_shrinks_white_noise():
    """Unstructured residuals are mostly treated as noise, so the field is small."""
    rng = np.random.default_rng(0)
    resid = 0.01 * rng.standard_normal((200, MATS.size))
    field, _ = smooth_field(resid, MATS)
    assert np.var(field) < 0.5 * np.var(resid)


def test_spde_model_runs_through_registry():
    """The SPDE model returns a shaped panel fit and flags the two-sided smoother."""
    rng = np.random.default_rng(1)
    y = 0.03 + 0.001 * rng.standard_normal((80, MATS.size))
    y += np.linspace(0, 0.01, MATS.size)[None, :]
    fit = fit_panel(MATS, y, ModelSpec(ResidualModel.SPDE))
    assert fit.residuals.shape == y.shape
    assert fit.diagnostics["two_sided_smoother"] is True


torch = pytest.importorskip("torch", reason="needs `uv sync --extra neural`")


def test_selfdriving_is_one_sided_and_starts_at_dns():
    """Residuals before t are unchanged when future yields change (no look-ahead)."""
    from ycn.analysis.af_selfdriving import SelfDrivingSpec

    rng = np.random.default_rng(2)
    y = 0.03 + 0.002 * rng.standard_normal((60, MATS.size))
    spec = ModelSpec(ResidualModel.SELF_DRIVING)
    sd = SelfDrivingSpec(step=0.05)
    base = fit_panel(MATS, y, spec, selfdriving=sd)
    shifted = y.copy()
    shifted[40:] += 0.01
    alt = fit_panel(MATS, shifted, spec, selfdriving=sd)
    assert np.allclose(base.residuals[:40], alt.residuals[:40])
    assert base.diagnostics["one_sided"] is True
    frozen = fit_panel(MATS, y, spec, selfdriving=SelfDrivingSpec(step=0.0))
    dns = fit_panel(MATS, y, ModelSpec(ResidualModel.NS))
    assert np.allclose(frozen.residuals, dns.residuals)


def test_kan_loadings_fit_and_flag_in_sample():
    """KAN fit reduces residuals vs flat level-only and is flagged in-sample."""
    from ycn.analysis.af_kan import KANSpec

    t = np.arange(150, dtype=float)
    level = 0.03 + 0.005 * np.sin(t / 30.0)
    curve = np.exp(-MATS / 4.0)[None, :]
    y = level[:, None] + 0.01 * curve + 0.0005 * np.cos(t / 9.0)[:, None] * MATS
    fit = fit_panel(MATS, y, ModelSpec(ResidualModel.KAN), kan=KANSpec(epochs=300))
    assert fit.residuals.shape == y.shape
    assert fit.diagnostics["in_sample"] is True
    assert np.sqrt(np.mean(fit.residuals**2)) < np.std(y)


def test_multicurve_shares_loadings_and_fits_each_curve():
    """Joint fit returns per-curve residuals of the input shape and lowers error."""
    from ycn.analysis.af_multicurve import fit_multicurve_panel

    t = np.arange(60, dtype=float)
    base = 0.03 + 0.004 * np.sin(t / 15.0)[:, None] + 0.01 * np.exp(-MATS / 3.0)
    y = np.stack([base, base + 0.002, base * 1.1])
    out = fit_multicurve_panel(MATS, y, epochs=300)
    assert out.residuals.shape == y.shape
    assert out.factors.shape == (3, 60, 3)
    assert np.sqrt(np.mean(out.residuals**2)) < 0.5 * np.std(y)
