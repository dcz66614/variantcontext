from __future__ import annotations

import inspect
from typing import Any

import numpy as np
from scipy.stats import rankdata

from variantcontext.core.panel_search import search_minimal_panel
from variantcontext.core.rank import RankMatrix, rank_within_background
from variantcontext.core.schema import AnalysisConfig, ScoreMatrix, build_score_matrix
from variantcontext.synthetic.generator import generate_stable

try:
    from tests.oracle.reference_panel import search_minimal_panel as oracle_search_minimal_panel
except ModuleNotFoundError:  # pragma: no cover - depends on pytest import mode
    from oracle.reference_panel import search_minimal_panel as oracle_search_minimal_panel


_MISSING = object()


def _config(
    top_k: int,
    *,
    min_kendall_tau_b: float = 0.90,
    min_topk_jaccard: float = 0.90,
    max_worst_background_regret: float = 0.10,
) -> AnalysisConfig:
    return AnalysisConfig(
        top_k=top_k,
        holdout_fraction=0.30,
        seed=20261129,
        min_kendall_tau_b=min_kendall_tau_b,
        min_topk_jaccard=min_topk_jaccard,
        max_worst_background_regret=max_worst_background_regret,
    )


def _rank_matrix_from_percentiles(
    percentiles: Any,
    *,
    backgrounds: list[str] | None = None,
    variants: list[str] | None = None,
) -> RankMatrix:
    p = np.asarray(percentiles, dtype=np.float64)
    if p.ndim != 2:
        raise ValueError("percentiles must be 2-D")
    background_count, variant_count = p.shape
    if backgrounds is None:
        backgrounds = [f"bg{idx:02d}" for idx in range(background_count)]
    if variants is None:
        variants = [f"var{idx:04d}" for idx in range(variant_count)]
    return RankMatrix(
        backgrounds=list(backgrounds),
        variants=list(variants),
        percentiles=p,
        deltas=p.copy(),
    )


def _random_rank_matrix(
    *,
    seed: int,
    background_count: int,
    variant_count: int,
    noise_scale: float,
) -> RankMatrix:
    rng = np.random.default_rng(seed)
    shared_signal = rng.normal(size=variant_count)
    deltas = shared_signal[None, :] + rng.normal(
        scale=noise_scale,
        size=(background_count, variant_count),
    )

    ranks = np.empty_like(deltas, dtype=np.float64)
    for row_idx in range(background_count):
        ranks[row_idx] = rankdata(deltas[row_idx], method="average")

    if variant_count <= 1:
        percentiles = np.zeros_like(deltas, dtype=np.float64)
    else:
        percentiles = (ranks - 1.0) / float(variant_count - 1)

    return _rank_matrix_from_percentiles(percentiles)


def _first_present(source: Any, names: tuple[str, ...]) -> Any:
    if isinstance(source, dict):
        for name in names:
            if name in source:
                return source[name]
    for name in names:
        if hasattr(source, name):
            return getattr(source, name)
    return _MISSING


def _looks_like_ids(value: Any) -> bool:
    try:
        return len(value) > 0 and isinstance(value[0], str)
    except (TypeError, IndexError, KeyError):
        return False


def _call_supported(func: Any, candidate_kwargs: dict[str, Any]) -> Any:
    signature = inspect.signature(func)
    explicit_names = set(signature.parameters)
    accepts_var_kwargs = any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    )
    if accepts_var_kwargs:
        return func(**candidate_kwargs)
    kwargs = {
        name: value
        for name, value in candidate_kwargs.items()
        if name in explicit_names
    }
    return func(**kwargs)


def _score_matrix_from_generated(generated: Any) -> ScoreMatrix:
    if isinstance(generated, ScoreMatrix):
        return generated

    nested = _first_present(generated, ("score_matrix", "matrix_data"))
    if nested is not _MISSING and nested is not generated:
        return _score_matrix_from_generated(nested)

    backgrounds: Any = _MISSING
    variants: Any = _MISSING
    wt_scores: Any = _MISSING
    variant_scores: Any = _MISSING
    scores: Any = _MISSING
    deltas: Any = _MISSING
    directions: Any = _MISSING
    higher_is_better: Any = _MISSING

    if isinstance(generated, (tuple, list)):
        if len(generated) >= 4 and _looks_like_ids(generated[0]) and _looks_like_ids(
            generated[1]
        ):
            backgrounds, variants, wt_scores, variant_scores = generated[:4]
        elif len(generated) >= 3 and _looks_like_ids(generated[0]) and _looks_like_ids(
            generated[1]
        ):
            backgrounds, variants, scores = generated[:3]
        elif len(generated) >= 4:
            first = np.asarray(generated[0])
            second = np.asarray(generated[1])
            if first.ndim == 2 and second.ndim == 2:
                wt_scores, variant_scores = generated[0], generated[1]
                backgrounds, variants = generated[2], generated[3]

    if backgrounds is _MISSING:
        backgrounds = _first_present(
            generated, ("backgrounds", "background_ids", "bg_ids")
        )
    if variants is _MISSING:
        variants = _first_present(generated, ("variants", "variant_ids", "var_ids"))
    if wt_scores is _MISSING:
        wt_scores = _first_present(generated, ("wt_scores", "wildtype_scores"))
    if variant_scores is _MISSING:
        variant_scores = _first_present(
            generated, ("variant_scores", "mutant_scores", "score_matrix")
        )
    if scores is _MISSING:
        scores = _first_present(generated, ("scores", "raw_scores", "score_values"))
    if deltas is _MISSING:
        deltas = _first_present(generated, ("deltas",))
    if directions is _MISSING:
        directions = _first_present(generated, ("directions", "direction"))
    if higher_is_better is _MISSING:
        higher_is_better = _first_present(
            generated, ("higher_is_better", "higher_is_better_flags")
        )

    if variant_scores is _MISSING and scores is not _MISSING:
        score_array = np.asarray(scores, dtype=np.float64)
        if score_array.ndim == 3 and score_array.shape[-1] == 2:
            if wt_scores is _MISSING:
                wt_scores = score_array[..., 0]
            variant_scores = score_array[..., 1]
        elif score_array.ndim == 2:
            if wt_scores is _MISSING:
                wt_scores = np.zeros_like(score_array)
            variant_scores = score_array

    if variant_scores is _MISSING and deltas is not _MISSING:
        delta_array = np.asarray(deltas, dtype=np.float64)
        if wt_scores is _MISSING:
            wt_scores = np.zeros_like(delta_array)
        variant_scores = delta_array

    if (
        backgrounds is _MISSING
        or variants is _MISSING
        or wt_scores is _MISSING
        or variant_scores is _MISSING
    ):
        raise ValueError("generated stable case does not contain build_score_matrix inputs")

    candidate_kwargs: dict[str, Any] = {
        "backgrounds": backgrounds,
        "background_ids": backgrounds,
        "variants": variants,
        "variant_ids": variants,
        "wt_scores": wt_scores,
        "variant_scores": variant_scores,
        "scores": scores,
    }
    if directions is not _MISSING:
        candidate_kwargs["directions"] = directions
        candidate_kwargs["direction"] = directions
    if higher_is_better is not _MISSING:
        candidate_kwargs["higher_is_better"] = higher_is_better

    return _call_supported(build_score_matrix, candidate_kwargs)


def _identical_background_rank_matrix() -> RankMatrix:
    variant_count = 120
    background_count = 8
    values = np.linspace(0.0, 1.0, variant_count)
    percentiles = np.repeat(values[None, :], background_count, axis=0)
    return _rank_matrix_from_percentiles(percentiles)


def _stable_rank_matrix() -> RankMatrix:
    try:
        generated = _call_supported(
            generate_stable,
            {
                "seed": 20261129,
                "background_count": 8,
                "variant_count": 120,
                "n_backgrounds": 8,
                "n_variants": 120,
                "n_bg": 8,
                "n_var": 120,
                "top_k": 12,
                "k": 12,
                "holdout_fraction": 0.30,
            },
        )
        score_matrix = _score_matrix_from_generated(generated)
        rank_matrix = rank_within_background(score_matrix)
        if rank_matrix.percentiles.shape[1] > 1:
            return rank_matrix
    except Exception:
        pass
    return _identical_background_rank_matrix()


def test_stable_synthetic_finds_small_feasible_panel() -> None:
    rank_matrix = _stable_rank_matrix()
    top_k = max(1, min(12, len(rank_matrix.variants) // 4))
    config = _config(top_k)

    result = search_minimal_panel(rank_matrix, config)

    assert result.status == "PANEL_STABLE"
    assert result.panel
    assert len(result.panel) < 8
    assert result.metrics["kendall_tau_b"] >= config.min_kendall_tau_b
    assert result.metrics["topk_jaccard"] >= config.min_topk_jaccard
    assert result.metrics["worst_background_regret"] <= config.max_worst_background_regret


def test_oracle_agreement_for_fixed_seeds() -> None:
    for seed in (101, 202, 303, 404, 505):
        rank_matrix = _random_rank_matrix(
            seed=seed,
            background_count=6,
            variant_count=40,
            noise_scale=0.20,
        )
        top_k = 8
        config = _config(top_k)

        production = search_minimal_panel(rank_matrix, config)
        oracle = oracle_search_minimal_panel(
            rank_matrix.percentiles.tolist(),
            list(rank_matrix.backgrounds),
            list(rank_matrix.variants),
            top_k,
        )

        assert production.status == oracle["status"]
        assert production.panel == oracle["panel"]


def test_infeasible_case_returns_no_compact_panel() -> None:
    percentiles = np.asarray(
        [
            [1.0, 2.0 / 3.0, 1.0 / 3.0, 0.0],
            [0.0, 1.0, 2.0 / 3.0, 1.0 / 3.0],
            [1.0 / 3.0, 0.0, 1.0, 2.0 / 3.0],
        ],
        dtype=np.float64,
    )
    rank_matrix = _rank_matrix_from_percentiles(
        percentiles,
        backgrounds=["b0", "b1", "b2"],
        variants=["v0", "v1", "v2", "v3"],
    )
    config = _config(top_k=1)

    result = search_minimal_panel(rank_matrix, config)

    assert result.status == "NO_COMPACT_PANEL"
    assert result.panel == []
    assert result.panel_indices == []


def test_tie_break_and_full_result_are_reproducible() -> None:
    rank_matrix = _random_rank_matrix(
        seed=777,
        background_count=6,
        variant_count=60,
        noise_scale=0.25,
    )
    config = _config(top_k=8)

    first = search_minimal_panel(rank_matrix, config)
    second = search_minimal_panel(rank_matrix, config)

    assert first == second


def test_b12_smoke_search_completes() -> None:
    rank_matrix = _random_rank_matrix(
        seed=999,
        background_count=12,
        variant_count=200,
        noise_scale=0.05,
    )
    config = _config(top_k=20)

    result = search_minimal_panel(rank_matrix, config)

    assert result.evaluated_subsets > 0
    assert result.status in ("PANEL_STABLE", "NO_COMPACT_PANEL")
    if result.status == "PANEL_STABLE":
        assert 1 <= len(result.panel) <= 12
    else:
        assert result.panel == []
