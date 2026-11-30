"""Compute halves of the GUI stages, picklable for :mod:`.process_runner`.

Qt- and figure-free: each returns plain frames and graphs.
"""

from __future__ import annotations

from collections.abc import Callable

import networkx as nx
import polars as pl

from .af_models import ModelSpec, ResidualModel
from .cancellation import ComputationCancelled
from .config import PipelineConfig
from .evolution import EvolutionConfig
from .mln import MLNConfig, build_layer_graphs
from .mln_evolution import (
    compute_curve_factors,
    compute_curve_factors_by_issuer,
    compute_multiplex_evolution,
    compute_stress_metrics,
    compute_stress_metrics_by_issuer,
)
from .residual_networks import residual_cube
from .yield_curve import CurvePanel

ProgressCallback = Callable[[int, int, str], None]
StatusCallback = Callable[[str], None]


def layer_graphs_job(
    df: pl.DataFrame,
    config: PipelineConfig,
    layer_column: str,
    values: list[str],
    edge_settings: dict,
    *,
    progress: ProgressCallback,
    status: StatusCallback,
) -> tuple[dict[str, nx.Graph], dict[str, pl.DataFrame]]:
    """Build the per-layer graphs and their un-thresholded measures."""
    measures: dict[str, pl.DataFrame] = {}
    graphs = build_layer_graphs(
        df,
        config,
        layer_column,
        layer_values=values,
        progress=progress,
        status=status,
        edge_settings=edge_settings,
        measures_out=measures,
    )
    return graphs, measures


def curve_data(
    long: pl.DataFrame,
    config: PipelineConfig,
    panel: CurvePanel,
    evolution: EvolutionConfig,
    *,
    model: ModelSpec | None,
    tag: str,
    progress: ProgressCallback,
    status: StatusCallback,
) -> dict:
    """Factor and stress frames, market-wide and per issuer, for one curve model.

    Each of the four passes may fail without discarding the others.

    Args:
        model: ``None`` fits plain Nelson-Siegel.
        tag: Status-line prefix.

    Returns:
        The frame fields shared by the GUI's evolution result dataclasses.
    """
    window, step = evolution.window_size, evolution.step
    common = {"model": model, "status": status, "log_prefix": tag}
    data: dict = {
        "factors": pl.DataFrame(),
        "regimes": pl.DataFrame(),
        "stress": pl.DataFrame(),
        "issuer_factors": {},
        "issuer_regimes": {},
        "issuer_stress": {},
        "skipped_issuers": [],
    }
    try:
        data["factors"], data["regimes"] = compute_curve_factors(
            long,
            panel,
            config.date_column,
            window_size=window,
            step_size=step,
            **common,
        )
    except ComputationCancelled:
        raise
    except Exception as exc:  # noqa: BLE001
        status(f"{tag}: factor evolution skipped ({exc})")

    try:
        status(f"{tag}: computing per-issuer factor evolution...")
        factors, regimes, skipped = compute_curve_factors_by_issuer(
            long,
            panel,
            config.date_column,
            window_size=window,
            step_size=step,
            progress=progress,
            **common,
        )
        data.update(
            issuer_factors=factors, issuer_regimes=regimes, skipped_issuers=skipped
        )
        if skipped:
            status(
                f"{tag}: {len(skipped)} issuer(s) skipped for per-issuer factors "
                f"({', '.join(skipped[:6])})"
            )
    except ComputationCancelled:
        raise
    except Exception as exc:  # noqa: BLE001
        status(f"{tag}: per-issuer factor evolution skipped ({exc})")

    try:
        status(f"{tag}: computing correlation stress...")
        issuers, dates, cube, _terms, _skipped = residual_cube(
            long, panel, config.date_column, progress=progress, **common
        )
        data["stress"] = compute_stress_metrics(
            cube, dates, window_size=window, step_size=step
        )
        status(f"{tag}: computing per-issuer correlation stress...")
        data["issuer_stress"] = compute_stress_metrics_by_issuer(
            issuers,
            dates,
            cube,
            window_size=window,
            step_size=step,
            progress=progress,
            status=status,
            log_prefix=tag,
        )
    except ComputationCancelled:
        raise
    except Exception as exc:  # noqa: BLE001
        status(f"{tag}: stress analysis skipped ({exc})")
    return data


def ns_evolution_job(
    long: pl.DataFrame,
    config: PipelineConfig,
    panel: CurvePanel,
    mln_config: MLNConfig,
    evolution: EvolutionConfig,
    edge_settings: dict,
    *,
    progress: ProgressCallback,
    status: StatusCallback,
) -> dict:
    """Multiplex evolution plus the Nelson-Siegel curve data."""
    edge_types, community_k, communities, layer_metrics, _windows = (
        compute_multiplex_evolution(
            long,
            config,
            mln_config,
            evolution,
            edge_settings=edge_settings,
            progress=progress,
            status=status,
        )
    )
    return {
        "edge_types": edge_types,
        "community_k": community_k,
        "communities": communities,
        "layer_metrics": layer_metrics,
        **curve_data(
            long,
            config,
            panel,
            evolution,
            model=None,
            tag="Evolution",
            progress=progress,
            status=status,
        ),
    }


def model_data(
    long: pl.DataFrame,
    config: PipelineConfig,
    panel: CurvePanel,
    evolution: EvolutionConfig,
    model: ResidualModel,
    seed: int,
    *,
    progress: ProgressCallback,
    status: StatusCallback,
) -> dict:
    """Curve data for one extra model."""
    return curve_data(
        long,
        config,
        panel,
        evolution,
        model=ModelSpec(model, seed=seed),
        tag=model.label,
        progress=progress,
        status=status,
    )


def model_evolution_job(
    long: pl.DataFrame,
    config: PipelineConfig,
    panel: CurvePanel,
    evolution: EvolutionConfig,
    models: list[ResidualModel],
    seed: int,
    *,
    progress: ProgressCallback,
    status: StatusCallback,
    emit: Callable[[str, dict], None],
) -> None:
    """Run each model in turn, emitting ``(model.value, data)`` as it finishes."""
    for model in models:
        try:
            data = model_data(
                long,
                config,
                panel,
                evolution,
                model,
                seed,
                progress=progress,
                status=status,
            )
        except Exception as exc:  # noqa: BLE001 -- one model must not sink the rest
            status(f"{model.label}: pass failed ({exc})")
            continue
        emit(model.value, data)
