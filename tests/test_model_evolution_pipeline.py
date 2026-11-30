"""End-to-end checks for the extra curve-model evolution passes.

Runs :class:`ModelEvolutionWorker` on the shared synthetic panel, bypassing the
Qt thread (``_run_model`` is the per-model body), and round-trips the results
through the session archive helpers. Torch-based models are skipped when the
``neural`` extra is missing.
"""

from __future__ import annotations

import pytest

pytest.importorskip("PySide6", reason="GUI workers need PySide6")

from ycn.analysis.af_models import (  # noqa: E402
    EVOLUTION_MODELS,
    TORCH_MODELS,
    ResidualModel,
)
from ycn.analysis.evolution import EvolutionConfig  # noqa: E402
from ycn.analysis.session import Session  # noqa: E402
from ycn.gui.session_io import (  # noqa: E402
    capture_model_evolution,
    restore_model_evolutions,
)
from ycn.gui.workers import ModelEvolutionWorker  # noqa: E402


class _Cfg:
    """Minimal stand-in for PipelineConfig: only ``date_column`` is read here."""

    date_column = "date"


def _worker(models: list[ResidualModel]) -> ModelEvolutionWorker:
    cfg = EvolutionConfig(window_size=30, step=10)
    return ModelEvolutionWorker(_Cfg(), None, cfg, models, seed=0)


def _model_params():
    for model in EVOLUTION_MODELS:
        marks = (
            [pytest.mark.neural] if model in TORCH_MODELS else []
        )
        yield pytest.param(model, id=model.value, marks=marks)


@pytest.mark.parametrize("model", list(_model_params()))
def test_each_model_pass_produces_factors_and_stress(model, ns_panel_long, curve_panel):
    """Each registered extra model yields factor and stress frames."""
    if model in TORCH_MODELS:
        pytest.importorskip("torch", reason="needs `uv sync --extra neural`")
    worker = _worker([model])
    result = worker._run_model(_Cfg(), curve_panel, ns_panel_long, model)
    assert result.factors.height > 0
    assert result.stress.height > 0
    assert result.factor_fig is not None


def test_session_round_trip_keeps_each_model(ns_panel_long, curve_panel):
    """Capture then restore keeps every model's frames under its own key."""
    worker = _worker([ResidualModel.SVENSSON])
    result = worker._run_model(
        _Cfg(), curve_panel, ns_panel_long, ResidualModel.SVENSSON
    )
    session = Session()
    capture_model_evolution(session, ResidualModel.SVENSSON.value, result)
    restored = restore_model_evolutions(session)
    assert set(restored) == {ResidualModel.SVENSSON.value}
    assert restored["svensson"].factors.height == result.factors.height
    assert restored["svensson"].stress.height == result.stress.height
