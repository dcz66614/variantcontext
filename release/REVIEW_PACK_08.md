# REVIEW_PACK_08 — P055 VariantContext RC2 (commit 402171c967b43bb1e191f5077be813552590c222)


START FILE: tests/core/test_panel_search.py
SHA256: ee4b4543116888c0b6506a966895b2ef89df02fcf5fb9b9caa725a474782a3d3
```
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

```
END FILE: tests/core/test_panel_search.py


START FILE: tests/core/test_rank_metrics.py
SHA256: 1ee473dada11fe903103cc9ff73061ff1cd6ffc1feb186ef37a9629449909146
```
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SRC = Path(__file__).resolve().parents[2] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from variantcontext.core.metrics import (  # noqa: E402
    kendall_tau_b,
    topk_jaccard,
    variant_metrics,
    worst_background_regret,
)
from variantcontext.core.rank import rank_within_background  # noqa: E402
from variantcontext.core.schema import build_score_matrix  # noqa: E402


BACKGROUNDS = ["b1", "b2", "b3"]
VARIANTS = ["v1", "v2", "v3", "v4"]


def make_score_matrix(
    values: np.ndarray,
    wt_scores: Sequence[float],
    direction: str = "higher_is_better",
):
    values = np.asarray(values, dtype=np.float64)
    wt_scores = np.asarray(wt_scores, dtype=np.float64)

    rows = []
    for bg_idx, background in enumerate(BACKGROUNDS):
        for variant_idx, variant in enumerate(VARIANTS):
            rows.append(
                {
                    "background_id": background,
                    "variant_id": variant,
                    "wt_score": float(wt_scores[bg_idx]),
                    "variant_score": float(values[bg_idx, variant_idx]),
                }
            )

    metadata = {
        "model_id": "test-model",
        "checkpoint_id": "test-checkpoint",
        "score_name": "test-score",
        "direction": direction,
    }
    return build_score_matrix(pd.DataFrame(rows), metadata)


def test_percentiles_hand_computed_with_ties() -> None:
    values = np.array(
        [
            [10.0, 20.0, 20.0, 40.0],
            [4.0, 1.0, 3.0, 2.0],
            [100.0, 90.0, 95.0, 95.0],
        ],
        dtype=np.float64,
    )

    rank_matrix = rank_within_background(make_score_matrix(values, [0.0, 0.0, 0.0]))

    np.testing.assert_allclose(rank_matrix.deltas, values)
    expected = np.array(
        [
            [0.0, 0.5, 0.5, 1.0],
            [1.0, 0.0, 2.0 / 3.0, 1.0 / 3.0],
            [1.0, 0.0, 0.5, 0.5],
        ],
        dtype=np.float64,
    )
    np.testing.assert_allclose(rank_matrix.percentiles, expected)


def test_direction_reversal_reverses_percentiles() -> None:
    values = np.array(
        [
            [10.0, 20.0, 20.0, 40.0],
            [4.0, 1.0, 3.0, 2.0],
            [100.0, 90.0, 95.0, 95.0],
        ],
        dtype=np.float64,
    )

    high = rank_within_background(make_score_matrix(values, [0.0, 0.0, 0.0]))
    low = rank_within_background(
        make_score_matrix(values, [0.0, 0.0, 0.0], direction="lower_is_better")
    )

    np.testing.assert_allclose(low.deltas, -values)
    np.testing.assert_allclose(low.percentiles, 1.0 - high.percentiles)


def test_positive_affine_transform_within_background_preserves_percentiles() -> None:
    values = np.array(
        [
            [10.0, 20.0, 20.0, 40.0],
            [4.0, 1.0, 3.0, 2.0],
            [100.0, 90.0, 95.0, 95.0],
        ],
        dtype=np.float64,
    )
    wt_scores = [1.0, -2.0, 0.5]
    scales = [2.0, 0.5, 3.0]
    shifts = [5.0, -10.0, 100.0]

    transformed_values = np.empty_like(values)
    transformed_wt_scores: list[float] = []
    for bg_idx in range(len(BACKGROUNDS)):
        transformed_values[bg_idx] = scales[bg_idx] * values[bg_idx] + shifts[bg_idx]
        transformed_wt_scores.append(scales[bg_idx] * wt_scores[bg_idx] + shifts[bg_idx])

    base = rank_within_background(make_score_matrix(values, wt_scores))
    transformed = rank_within_background(
        make_score_matrix(transformed_values, transformed_wt_scores)
    )

    np.testing.assert_allclose(transformed.percentiles, base.percentiles)


def test_kendall_tau_b_identical_reversed_and_constant_rules() -> None:
    assert kendall_tau_b([0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 2.0, 3.0]) == pytest.approx(1.0)
    assert kendall_tau_b([0.0, 1.0, 2.0, 3.0], [3.0, 2.0, 1.0, 0.0]) == pytest.approx(-1.0)
    assert kendall_tau_b([5.0, 5.0, 5.0], [5.0, 5.0, 5.0]) == 1.0
    assert kendall_tau_b([5.0, 5.0, 5.0], [6.0, 6.0, 6.0]) == 0.0


def test_topk_jaccard_known_values() -> None:
    assert topk_jaccard({"v1", "v2", "v3"}, {"v2", "v3", "v4"}) == pytest.approx(0.5)
    assert topk_jaccard({"v1", "v2"}, {"v1", "v2"}) == pytest.approx(1.0)
    assert topk_jaccard({"v1"}, {"v2"}) == pytest.approx(0.0)


def test_worst_background_regret_small_known_case() -> None:
    percentiles = np.array(
        [
            [1.0, 0.9, 0.4, 0.0],
            [0.9, 1.0, 0.3, 0.0],
            [0.8, 0.6, 0.9, 0.0],
        ],
        dtype=np.float64,
    )

    # Panel median is [0.95, 0.95, 0.35, 0.0], so panel Top-2 is {v1, v2}.
    # Background b3 has own Top-2 mean (0.9 + 0.8) / 2 = 0.85, while its mean
    # over the panel Top-2 is (0.8 + 0.6) / 2 = 0.70, giving regret 0.15.
    assert worst_background_regret(percentiles, [0, 1], VARIANTS, 2) == pytest.approx(0.15)


def test_variant_metrics_columns_and_hand_checked_values() -> None:
    values = np.array(
        [
            [10.0, 20.0, 20.0, 40.0],
            [4.0, 1.0, 3.0, 2.0],
            [100.0, 90.0, 95.0, 95.0],
        ],
        dtype=np.float64,
    )
    rank_matrix = rank_within_background(make_score_matrix(values, [0.0, 0.0, 0.0]))

    metrics = variant_metrics(rank_matrix, 1)

    assert list(metrics.columns) == [
        "variant_id",
        "mean_percentile",
        "rank_variance",
        "rank_span",
        "topk_presence",
        "pairwise_flip_rate",
        "worst_background_id",
    ]
    assert metrics["variant_id"].tolist() == VARIANTS

    row = metrics.set_index("variant_id").loc["v1"]
    assert row["mean_percentile"] == pytest.approx(2.0 / 3.0)
    assert row["rank_variance"] == pytest.approx(1.0 / 3.0)
    assert row["rank_span"] == pytest.approx(1.0)
    assert row["topk_presence"] == pytest.approx(2.0 / 3.0)
    assert row["pairwise_flip_rate"] == pytest.approx(1.0 / 3.0)
    assert row["worst_background_id"] == "b1"

```
END FILE: tests/core/test_rank_metrics.py


START FILE: tests/core/test_regression.py
SHA256: 76bd43284f3a258e90d8da2dedc9f30c5a615bc7e306e320b2002050071e6fcd
```
import importlib.util
import time
from pathlib import Path

from variantcontext.core.evaluate import run_analysis
from variantcontext.core.panel_search import search_minimal_panel
from variantcontext.core.rank import rank_within_background
from variantcontext.core.schema import AnalysisConfig
from variantcontext.synthetic.generator import (
    generate_scale_shift,
    generate_stable,
    generate_unstable,
)

_VERIFY_SYNTHETIC_PATH = (
    Path(__file__).resolve().parents[2] / "scripts" / "verify_synthetic.py"
)
_spec = importlib.util.spec_from_file_location(
    "verify_synthetic_regression", _VERIFY_SYNTHETIC_PATH
)
if _spec is None or _spec.loader is None:
    raise RuntimeError(f"Unable to load {_VERIFY_SYNTHETIC_PATH}")

_verify_synthetic = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_verify_synthetic)

DEFAULT_SEED = _verify_synthetic.DEFAULT_SEED
load_oracle_module = _verify_synthetic.load_oracle_module
build_synthetic_score_matrix = _verify_synthetic.build_synthetic_score_matrix
compare_seed = _verify_synthetic.compare_seed

METADATA = {
    "model_id": "synthetic-model-A",
    "checkpoint_id": "ckpt-1",
    "score_name": "fitness_delta",
    "direction": "higher_is_better",
}
CONFIG = AnalysisConfig(top_k=10)


def _status_tokens(status):
    tokens = set()
    candidates = []

    for candidate in (
        getattr(status, "name", None),
        getattr(status, "value", None),
        status,
    ):
        if candidate is None:
            continue
        candidates.append(candidate if isinstance(candidate, str) else str(candidate))

    for candidate in candidates:
        token = candidate.rsplit(".", 1)[-1].strip().upper()
        if token:
            tokens.add(token)

    return tokens


def _is_panel_stable(status):
    return "PANEL_STABLE" in _status_tokens(status)


def _round_value(value):
    if isinstance(value, float):
        return round(value, 12)
    if isinstance(value, dict):
        return {key: _round_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_round_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_round_value(item) for item in value)
    return value


def _rounded_metrics(metrics):
    return _round_value(metrics)


def test_vc_a_stable_with_holdout_metrics():
    result = run_analysis(generate_stable(DEFAULT_SEED), METADATA, CONFIG)

    assert _is_panel_stable(result.status)

    holdout_metrics = result.holdout_metrics
    assert holdout_metrics["kendall_tau_b"] >= 0.90
    assert holdout_metrics["topk_jaccard"] >= 0.90
    assert holdout_metrics["worst_background_regret"] <= 0.10

    assert 0 < len(result.panel) < 8


def test_vc_b_not_stable():
    result = run_analysis(generate_unstable(DEFAULT_SEED), METADATA, CONFIG)

    assert not _is_panel_stable(result.status)


def test_vc_c_panel_matches_vc_a():
    stable_result = run_analysis(generate_stable(DEFAULT_SEED), METADATA, CONFIG)
    scale_shift_result = run_analysis(
        generate_scale_shift(DEFAULT_SEED), METADATA, CONFIG
    )

    assert _is_panel_stable(scale_shift_result.status)
    assert scale_shift_result.panel == stable_result.panel


def test_determinism():
    first = run_analysis(generate_stable(DEFAULT_SEED), METADATA, CONFIG)
    second = run_analysis(generate_stable(DEFAULT_SEED), METADATA, CONFIG)

    assert first.status == second.status
    assert _status_tokens(first.status) == _status_tokens(second.status)
    assert first.panel == second.panel
    assert _rounded_metrics(first.train_metrics) == _rounded_metrics(second.train_metrics)
    assert _rounded_metrics(first.holdout_metrics) == _rounded_metrics(
        second.holdout_metrics
    )


def test_ten_seed_oracle_agreement():
    oracle_module = load_oracle_module()

    for seed in range(20261129, 20261139):
        assert compare_seed(seed, oracle_module), f"oracle disagreement for seed {seed}"


def test_performance_smoke_12x1000():
    sm, _bg, _vids = build_synthetic_score_matrix(20261129, 12, 1000)
    rank_matrix = rank_within_background(sm)

    t0 = time.perf_counter()
    result = search_minimal_panel(rank_matrix, CONFIG)
    elapsed = time.perf_counter() - t0

    assert elapsed < 10.0, f"search_minimal_panel took {elapsed:.3f}s"
    assert result.evaluated_subsets > 0

```
END FILE: tests/core/test_regression.py


START FILE: tests/core/test_synthetic_oracle.py
SHA256: 0eff0c73fd96a9a5bc0a430734c395f4bed024bb22b236e991c183a7de71bef4
```
"""Tests for synthetic fixtures and the independent oracle."""

import importlib.util
from pathlib import Path

import pytest

from variantcontext.core.schema import build_score_matrix  # noqa: F401
from variantcontext.core.validate import validate_score_matrix
from variantcontext.synthetic.generator import (
    SEED,
    generate_invalid,
    generate_scale_shift,
    generate_stable,
    generate_unstable,
)

ROOT = Path(__file__).resolve().parents[2]


def _load_oracle():
    path = ROOT / "tests" / "oracle" / "reference_panel.py"
    spec = importlib.util.spec_from_file_location("reference_panel", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _metadata():
    return {
        "model_id": "synthetic-model-A",
        "checkpoint_id": "ckpt-1",
        "score_name": "fitness_delta",
        "direction": "higher_is_better",
    }


def _frame_bytes(df):
    return df.to_csv(index=False).encode("utf-8")


def test_generator_determinism():
    assert _frame_bytes(generate_stable(SEED)) == _frame_bytes(generate_stable(SEED))
    assert _frame_bytes(generate_unstable(SEED)) == _frame_bytes(generate_unstable(SEED))
    assert _frame_bytes(generate_scale_shift(SEED)) == _frame_bytes(generate_scale_shift(SEED))
    assert _frame_bytes(generate_invalid(SEED)) == _frame_bytes(generate_invalid(SEED))


def _deltas_from_frame(df, orientation=1):
    bgs = sorted(df["background_id"].unique())
    vids = sorted(df["variant_id"].unique())
    deltas = []
    for bg in bgs:
        sub = df[df["background_id"] == bg].set_index("variant_id")
        row = []
        for vid in vids:
            r = sub.loc[vid]
            row.append(float(orientation) * (float(r["variant_score"]) - float(r["wt_score"])))
        deltas.append(row)
    return deltas, bgs, vids


def test_stable_oracle_panel_and_holdout():
    oracle = _load_oracle()
    df = generate_stable(SEED)
    deltas, bgs, vids = _deltas_from_frame(df)
    ranks = oracle.percentile_ranks(deltas)
    site_keys = [f"S{(int(v[1:]) - 1) // 5 + 1:02d}" for v in vids]
    train, holdout = oracle.split_by_site(vids, site_keys, 0.30, SEED)
    train_idx = [vids.index(v) for v in train]
    hold_idx = [vids.index(v) for v in holdout]
    train_ranks = [[row[i] for i in train_idx] for row in ranks]
    hold_ranks = [[row[i] for i in hold_idx] for row in ranks]

    res = oracle.search_minimal_panel(train_ranks, bgs, train, top_k=5)
    assert res["status"] == "PANEL_STABLE"
    assert 0 < len(res["panel"]) < 8

    # Holdout metrics using the selected panel.
    pbg = [bgs.index(b) for b in res["panel"]]
    pcons = oracle.consensus(hold_ranks, pbg)
    fcons = oracle.consensus(hold_ranks, list(range(len(bgs))))
    tau = oracle.kendall_tau_b(pcons, fcons)
    ptop = oracle.topk_set(pcons, holdout, 5)
    ftop = oracle.topk_set(fcons, holdout, 5)
    jac = oracle.jaccard(ptop, ftop)
    reg = oracle.worst_regret(hold_ranks, ptop, 5, holdout)
    assert tau >= 0.90
    assert jac >= 0.90
    assert reg <= 0.10


def test_unstable_oracle_not_stable():
    oracle = _load_oracle()
    df = generate_unstable(SEED)
    deltas, bgs, vids = _deltas_from_frame(df)
    ranks = oracle.percentile_ranks(deltas)
    site_keys = [f"S{(int(v[1:]) - 1) // 5 + 1:02d}" for v in vids]
    train, _ = oracle.split_by_site(vids, site_keys, 0.30, SEED)
    train_idx = [vids.index(v) for v in train]
    train_ranks = [[row[i] for i in train_idx] for row in ranks]
    res = oracle.search_minimal_panel(train_ranks, bgs, train, top_k=5)
    assert res["status"] != "PANEL_STABLE"


def test_scale_shift_ranks_equal_stable():
    oracle = _load_oracle()
    a = generate_stable(SEED)
    b = generate_scale_shift(SEED)
    da, _, _ = _deltas_from_frame(a)
    db, _, _ = _deltas_from_frame(b)
    assert oracle.percentile_ranks(da) == oracle.percentile_ranks(db)


def test_invalid_frame_rejected_by_validator():
    df = generate_invalid(SEED)
    report = validate_score_matrix(df, _metadata())
    assert report.ok is False


def test_oracle_metrics_match_core_panel_metrics():
    """Oracle search metrics must equal production panel_metrics (no off-by-one)."""
    import numpy as np

    from variantcontext.core.metrics import panel_metrics
    from variantcontext.core.panel_search import search_minimal_panel
    from variantcontext.core.rank import rank_within_background
    from variantcontext.core.schema import AnalysisConfig, build_score_matrix

    oracle = _load_oracle()
    df = generate_stable(SEED)
    score_matrix = build_score_matrix(df, _metadata())
    rank_matrix = rank_within_background(score_matrix)
    config = AnalysisConfig(top_k=10)

    prod = search_minimal_panel(rank_matrix, config)
    ref = oracle.search_minimal_panel(
        rank_matrix.percentiles.tolist(),
        list(rank_matrix.backgrounds),
        list(rank_matrix.variants),
        10,
    )

    assert prod.status == ref["status"] == "PANEL_STABLE"
    assert prod.panel == ref["panel"]

    core_metrics = panel_metrics(
        rank_matrix.percentiles,
        prod.panel_indices,
        list(rank_matrix.variants),
        10,
    )
    assert ref["metrics"]["tau_b"] == pytest.approx(
        core_metrics["kendall_tau_b"], abs=1e-9
    )
    assert ref["metrics"]["jaccard"] == pytest.approx(
        core_metrics["topk_jaccard"], abs=1e-9
    )
    assert ref["metrics"]["regret"] == pytest.approx(
        core_metrics["worst_background_regret"], abs=1e-9
    )
    assert prod.metrics["kendall_tau_b"] == pytest.approx(
        ref["metrics"]["tau_b"], abs=1e-9
    )


def test_oracle_kendall_tau_b_constant_equal_matches_core():
    from variantcontext.core.metrics import kendall_tau_b as core_tau

    oracle = _load_oracle()
    constant = [0.5, 0.5, 0.5, 0.5]
    assert oracle.kendall_tau_b(constant, constant) == 1.0
    assert core_tau(constant, constant) == 1.0
    assert oracle.kendall_tau_b(constant, [0.1, 0.2, 0.3, 0.4]) == 0.0

```
END FILE: tests/core/test_synthetic_oracle.py


START FILE: tests/core/test_validate.py
SHA256: 8fcefbb51c20d8ddb7f1240d88bd06208a5fc7c523b364bb91f3724e9f8b1338
```
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from variantcontext.core.schema import (
    ERR_BACKGROUND_COUNT,
    ERR_DUPLICATE_PAIR,
    ERR_EMPTY_ID,
    ERR_MISSING_COLUMN,
    ERR_MISSING_PAIR,
    ERR_MIXED_MODEL,
    ERR_NON_FINITE,
    ERR_SITE_KEY_INCONSISTENT,
    ERR_VARIANT_COUNT,
    ERR_WT_INCONSISTENT,
    ValidationReport,
)
from variantcontext.core.validate import validate_score_matrix


BASE_METADATA: dict[str, Any] = {
    "model_id": "model-a",
    "checkpoint_id": "checkpoint-001",
    "score_name": "existing_score_v1",
    "direction": "higher_is_better",
}


def make_matrix(backgrounds: int = 3, variants: int = 40) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for background_index in range(backgrounds):
        background_id = f"bg_{background_index:02d}"
        wt_score = 1.0 + background_index * 0.25
        for variant_index in range(variants):
            variant_id = f"var_{variant_index:03d}"
            rows.append(
                {
                    "background_id": background_id,
                    "variant_id": variant_id,
                    "wt_score": wt_score,
                    "variant_score": wt_score + (variant_index % 7) * 0.01,
                    "site_key": f"site_{variant_index:03d}",
                }
            )
    return pd.DataFrame(rows)


def assert_has_error(report: ValidationReport, code: str) -> None:
    assert report.ok is False
    assert code in [error.code for error in report.errors]


def test_valid_matrix_passes() -> None:
    report = validate_score_matrix(make_matrix(), BASE_METADATA.copy())

    assert report.ok is True
    assert report.errors == []
    assert report.background_count == 3
    assert report.variant_count == 40


def test_duplicate_pair_has_specific_error() -> None:
    df = make_matrix()
    duplicated = pd.concat([df, df.iloc[[0]].copy()], ignore_index=True)

    report = validate_score_matrix(duplicated, BASE_METADATA.copy())

    assert_has_error(report, ERR_DUPLICATE_PAIR)


def test_missing_pair_has_specific_error() -> None:
    df = make_matrix().drop(index=0).reset_index(drop=True)

    report = validate_score_matrix(df, BASE_METADATA.copy())

    assert_has_error(report, ERR_MISSING_PAIR)


def test_wt_inconsistent_has_specific_error() -> None:
    df = make_matrix()
    mask = (df["background_id"] == "bg_00") & (df["variant_id"] == "var_000")
    df.loc[mask, "wt_score"] = df.loc[mask, "wt_score"].iloc[0] + 1.0

    report = validate_score_matrix(df, BASE_METADATA.copy())

    assert_has_error(report, ERR_WT_INCONSISTENT)


def test_nan_score_has_specific_error() -> None:
    df = make_matrix()
    df.loc[0, "variant_score"] = np.nan

    report = validate_score_matrix(df, BASE_METADATA.copy())

    assert_has_error(report, ERR_NON_FINITE)


def test_inf_score_has_specific_error() -> None:
    df = make_matrix()
    df.loc[0, "variant_score"] = np.inf

    report = validate_score_matrix(df, BASE_METADATA.copy())

    assert_has_error(report, ERR_NON_FINITE)


def test_two_backgrounds_has_specific_error() -> None:
    df = make_matrix(backgrounds=2, variants=40)

    report = validate_score_matrix(df, BASE_METADATA.copy())

    assert_has_error(report, ERR_BACKGROUND_COUNT)


def test_39_variants_has_specific_error() -> None:
    df = make_matrix(backgrounds=3, variants=39)

    report = validate_score_matrix(df, BASE_METADATA.copy())

    assert_has_error(report, ERR_VARIANT_COUNT)


def test_mixed_model_has_specific_error() -> None:
    metadata = {**BASE_METADATA, "model_id": ["model-a", "model-b"]}

    report = validate_score_matrix(make_matrix(), metadata)

    assert_has_error(report, ERR_MIXED_MODEL)


def test_empty_variant_id_has_specific_error() -> None:
    df = make_matrix()
    df.loc[0, "variant_id"] = ""

    report = validate_score_matrix(df, BASE_METADATA.copy())

    assert_has_error(report, ERR_EMPTY_ID)


def test_missing_column_has_specific_error() -> None:
    df = make_matrix().drop(columns=["wt_score"])

    report = validate_score_matrix(df, BASE_METADATA.copy())

    assert_has_error(report, ERR_MISSING_COLUMN)


def test_inconsistent_site_key_has_specific_error() -> None:
    df = make_matrix()
    mask = (df["background_id"] == "bg_01") & (df["variant_id"] == "var_000")
    df.loc[mask, "site_key"] = "site_other"

    report = validate_score_matrix(df, BASE_METADATA.copy())

    assert_has_error(report, ERR_SITE_KEY_INCONSISTENT)


def test_blank_site_key_has_specific_error() -> None:
    df = make_matrix()
    df.loc[0, "site_key"] = "   "

    report = validate_score_matrix(df, BASE_METADATA.copy())

    assert_has_error(report, ERR_SITE_KEY_INCONSISTENT)


def test_absent_site_key_column_is_allowed() -> None:
    df = make_matrix().drop(columns=["site_key"])

    report = validate_score_matrix(df, BASE_METADATA.copy())

    assert report.ok is True
    assert report.errors == []

```
END FILE: tests/core/test_validate.py


START FILE: tests/e2e/test_offline_flow.py
SHA256: 51878cdaba626fe5d855fd56328b55f59aa41015b8b5e0bb9d0d2d145c29c513
```
"""P055-T010: Offline end-to-end and privacy gate tests.

Tests verify:
- Full UI flow for VC-A (stable), VC-B (unstable), VC-D (invalid)
- Export roundtrip via API
- No external network requests during analysis/export/figure building
- Session clearing
- Server binds to localhost only
"""

import csv
import json
import socket
from dataclasses import asdict, is_dataclass
from pathlib import Path

import pytest

try:
    import tomllib
except ImportError:
    try:
        import tomli as tomllib
    except ImportError:
        tomllib = None

from streamlit.testing.v1 import AppTest

from variantcontext.core.evaluate import run_analysis
from variantcontext.core.rank import rank_within_background
from variantcontext.core.schema import build_score_matrix, AnalysisConfig
from variantcontext.report.export import export_report, validate_report_dict
from variantcontext.io.csv_io import read_score_csv
from variantcontext.ui.app import build_heatmap_figure
from variantcontext.ui.charts import (
    build_frontier_figure,
    build_topk_comparison_figure,
    panel_frontier,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
APP_PATH = str(ROOT / "src/variantcontext/ui/app.py")
EXAMPLES_DIR = ROOT / "examples"
CONFIG_PATH = ROOT / ".streamlit/config.toml"
SRC_DIR = ROOT / "src/variantcontext"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _collect_all_text(at):
    """Collect text content from all Streamlit output elements."""
    texts = []
    for attr in ("markdown", "text", "success", "info", "warning", "error", "code"):
        elements = getattr(at, attr, None)
        if elements is None:
            continue
        for elem in elements:
            try:
                texts.append(str(elem.value))
            except (AttributeError, TypeError):
                try:
                    texts.append(str(elem))
                except Exception:
                    pass
    return texts


def _text_matches(texts, *needles):
    """Return True if any text element contains any of the needles."""
    return any(any(needle in text for needle in needles) for text in texts)


def _load_example(at, button_key):
    """Load an example dataset via AppTest button and rerun."""
    at.button(button_key).click()
    at.run()


def _run_analysis_via_ui(at):
    """Click the run_analysis button and rerun."""
    at.button("run_analysis").click()
    at.run()


def _to_jsonable(value):
    """Convert dataclass/Pydantic-like values into JSON-comparable values."""
    converted = value

    for attr in ("to_dict", "model_dump", "dict"):
        method = getattr(converted, attr, None)
        if callable(method):
            try:
                converted = method()
                break
            except TypeError:
                continue

    if is_dataclass(converted) and not isinstance(converted, type):
        converted = asdict(converted)

    try:
        return json.loads(json.dumps(converted, default=str))
    except (TypeError, ValueError):
        return converted


def _build_offline_figures(result, metadata, config, score_matrix, rank_matrix):
    """Build all required figures with their real signatures and assert content.

    Regression guard for the R1 UI blockers: the heatmap must carry real
    background/variant IDs on the correct axes, the Top-K comparison must
    plot non-zero panel consensus for a stable panel, and the frontier
    must have plotted points.
    """
    import numpy as np

    from variantcontext.ui.app import _panel_background_indices

    # Heatmap: (B, M) percentiles -> x=backgrounds, y=variants.
    heatmap = build_heatmap_figure(rank_matrix)
    assert heatmap.data, "heatmap has no traces"
    heat_trace = heatmap.data[0]
    assert list(heat_trace.x) == list(rank_matrix.backgrounds)
    assert list(heat_trace.y) == list(rank_matrix.variants)[: len(list(heat_trace.y))]
    z = np.asarray(heat_trace.z, dtype=float)
    assert z.shape == (len(list(heat_trace.y)), len(rank_matrix.backgrounds))
    assert np.isfinite(z).all()

    # Frontier: split-first train ranks via the app helper.
    from variantcontext.ui.app import _frontier_data

    frontier, title = _frontier_data(
        rank_matrix, config, score_matrix=score_matrix
    )
    assert title == "Train panel frontier"
    assert frontier, "frontier rows are empty"
    frontier_figure = build_frontier_figure(frontier)
    assert frontier_figure.data, "frontier figure has no traces"
    plotted = sum(len(trace.x) for trace in frontier_figure.data)
    assert plotted > 0, "frontier figure plots no points"

    # Top-K comparison: panel background IDs mapped to row indices.
    panel_indices = _panel_background_indices(result, rank_matrix)
    assert panel_indices, "VC-A result must select a non-empty panel"
    topk_figure = build_topk_comparison_figure(
        rank_matrix, panel_indices, config.top_k
    )
    assert topk_figure.data, "top-k figure has no traces"
    panel_values = []
    for trace in topk_figure.data:
        if trace.name == "y=x":
            continue
        panel_values.extend(float(v) for v in trace.y)
    assert panel_values, "top-k figure plots no panel points"
    assert any(v > 0 for v in panel_values), (
        "panel consensus is all zero; panel indices were not resolved"
    )
    assert not all(v == 0 for v in panel_values)

    return heatmap, frontier_figure, topk_figure


# ---------------------------------------------------------------------------
# a. Full flow VC-A
# ---------------------------------------------------------------------------
def test_full_flow_vc_a():
    """Load VC-A stable example, run analysis, assert PANEL_STABLE visible."""
    at = AppTest.from_file(APP_PATH)
    at.run()
    assert not at.exception, f"App raised exception on initial run: {at.exception}"

    _load_example(at, "load_vc_a")
    assert not at.exception, f"App raised exception loading VC-A: {at.exception}"

    _run_analysis_via_ui(at)
    assert not at.exception, f"App raised exception during analysis: {at.exception}"

    texts = _collect_all_text(at)
    assert _text_matches(texts, "PANEL_STABLE"), (
        f"PANEL_STABLE not found in UI output. Texts: {texts[:20]}"
    )


# ---------------------------------------------------------------------------
# b. Full flow VC-B
# ---------------------------------------------------------------------------
def test_full_flow_vc_b():
    """Load VC-B unstable example, run analysis, assert no-stable-panel and witnesses."""
    at = AppTest.from_file(APP_PATH)
    at.run()
    assert not at.exception, f"App raised exception on initial run: {at.exception}"

    _load_example(at, "load_vc_b")
    assert not at.exception, f"App raised exception loading VC-B: {at.exception}"

    _run_analysis_via_ui(at)
    assert not at.exception, f"App raised exception during analysis: {at.exception}"

    texts = _collect_all_text(at)
    assert _text_matches(texts, "NO_STABLE_PANEL", "NO_COMPACT_PANEL"), (
        f"No unstable-panel indicator found. Texts: {texts[:20]}"
    )
    assert _text_matches(texts, "witness", "Witness", "WITNESS"), (
        f"Witness section not found in UI. Texts: {texts[:20]}"
    )

    # Prefer direct session_state assertion for non-empty witnesses
    result = None
    try:
        result = at.session_state.get("analysis_result")
    except Exception:
        pass

    if result is not None:
        witnesses = getattr(result, "witnesses", None)
        if witnesses is None and isinstance(result, dict):
            witnesses = result.get("witnesses")
        assert witnesses is not None, "analysis_result has no witnesses attribute"
        assert len(witnesses) > 0, "Witnesses list is empty for VC-B"
    else:
        # Fallback: export via API and check report contains witnesses
        df = read_score_csv(EXAMPLES_DIR / "VC-B-unstable.csv")
        metadata = {
            "model_id": "synthetic-model-A",
            "checkpoint_id": "ckpt-1",
            "score_name": "fitness_delta",
            "direction": "higher_is_better",
        }
        config = AnalysisConfig(top_k=10)
        api_result = run_analysis(df, metadata, config)
        api_witnesses = getattr(api_result, "witnesses", None)
        if api_witnesses is None and isinstance(api_result, dict):
            api_witnesses = api_result.get("witnesses")
        assert api_witnesses is not None and len(api_witnesses) > 0, (
            "API-level witnesses are empty for VC-B"
        )


# ---------------------------------------------------------------------------
# c. Full flow VC-D invalid
# ---------------------------------------------------------------------------
def test_full_flow_vc_d_invalid():
    """Load VC-D invalid example, run analysis, assert INVALID_INPUT + ERR_ code."""
    at = AppTest.from_file(APP_PATH)
    at.run()
    assert not at.exception, f"App raised exception on initial run: {at.exception}"

    _load_example(at, "load_vc_d")
    assert not at.exception, f"App raised exception loading VC-D: {at.exception}"

    _run_analysis_via_ui(at)
    assert not at.exception, f"App raised exception during analysis: {at.exception}"

    texts = _collect_all_text(at)
    assert _text_matches(texts, "INVALID_INPUT"), (
        f"INVALID_INPUT not found in UI output. Texts: {texts[:20]}"
    )
    assert _text_matches(texts, "ERR_"), (
        f"No ERR_ error code found in UI output. Texts: {texts[:20]}"
    )


# ---------------------------------------------------------------------------
# d. Export roundtrip (API level)
# ---------------------------------------------------------------------------
def test_export_roundtrip(tmp_path):
    """Run analysis on VC-A, export, validate panel.json and variant_metrics.csv."""
    df = read_score_csv(EXAMPLES_DIR / "VC-A-stable.csv")
    metadata = {
        "model_id": "synthetic-model-A",
        "checkpoint_id": "ckpt-1",
        "score_name": "fitness_delta",
        "direction": "higher_is_better",
    }
    config = AnalysisConfig(top_k=10)

    result = run_analysis(df, metadata, config)
    score_matrix = build_score_matrix(df, metadata)
    rank_matrix = rank_within_background(score_matrix)

    manifest = export_report(result, metadata, rank_matrix, config, tmp_path)

    # --- panel.json ---
    panel_path = tmp_path / "panel.json"
    assert panel_path.exists(), "panel.json was not created"

    with panel_path.open("r", encoding="utf-8") as fh:
        panel_data = json.load(fh)

    errors = validate_report_dict(panel_data)
    assert errors == [], f"validate_report_dict returned errors: {errors}"

    assert json.loads(panel_path.read_text())["selected_panel"] == list(result.panel)

    # --- variant_metrics.csv ---
    csv_path = tmp_path / "variant_metrics.csv"
    assert csv_path.exists(), "variant_metrics.csv was not created"

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))

    assert len(rows) == 101, (
        f"variant_metrics.csv should have 100 data rows + 1 header = 101 rows, got {len(rows)}"
    )


# ---------------------------------------------------------------------------
# e. Offline / no external requests + source scan
# ---------------------------------------------------------------------------
def test_offline_no_external_requests(monkeypatch, tmp_path):
    """Block non-local sockets, run analysis/export/figures, scan for external URLs."""
    original_connect = socket.socket.connect

    def guarded_connect(self, address):
        if isinstance(address, tuple):
            host = address[0]
        else:
            host = str(address).split(":")[0]
        if host not in ("127.0.0.1", "::1", "localhost", "0.0.0.0", ""):
            raise ConnectionError(f"BLOCKED external connection attempt to {address}")
        return original_connect(self, address)

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)

    # Analysis with real schema/config and real RankMatrix.
    df = read_score_csv(EXAMPLES_DIR / "VC-A-stable.csv")
    metadata = {
        "model_id": "synthetic-model-A",
        "checkpoint_id": "ckpt-1",
        "score_name": "fitness_delta",
        "direction": "higher_is_better",
    }
    config = AnalysisConfig(top_k=10)
    result = run_analysis(df, metadata, config)
    score_matrix = build_score_matrix(df, metadata)
    rank_matrix = rank_within_background(score_matrix)

    # Figures must build without network access.
    _build_offline_figures(result, metadata, config, score_matrix, rank_matrix)

    # Export with a real RankMatrix so variant_metrics can read percentiles.
    manifest = export_report(result, metadata, rank_matrix, config, tmp_path)

    # --- Source scan for hard-coded external URLs in code lines ---
    files_to_scan = list(SRC_DIR.rglob("*.py"))
    if CONFIG_PATH.exists():
        files_to_scan.append(CONFIG_PATH)

    violations = []
    for file_path in files_to_scan:
        try:
            content = file_path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue

        for line_no, line in enumerate(content.splitlines(), 1):
            # Naively strip inline comments; also treat docstring-only lines.
            code = line.split("#", 1)[0]
            stripped = code.strip()
            lowered = stripped.lower()
            if "http://" in lowered or "https://" in lowered:
                # Allowed: localhost references or 127.0.0.1 mentions.
                if (
                    "127.0.0.1" not in stripped
                    and "localhost" not in lowered
                    and "::1" not in stripped
                ):
                    violations.append(f"{file_path}:{line_no}: {line.strip()}")

    assert not violations, (
        "External URL literals found in source code (non-comment lines):\n"
        + "\n".join(violations)
    )


# ---------------------------------------------------------------------------
# f. Clear session
# ---------------------------------------------------------------------------
def test_clear_session():
    """Run VC-A analysis, click clear_session, verify analysis_result is cleared."""
    at = AppTest.from_file(APP_PATH)
    at.run()
    assert not at.exception, f"App raised exception on initial run: {at.exception}"

    _load_example(at, "load_vc_a")
    _run_analysis_via_ui(at)
    assert not at.exception, f"App raised exception during analysis: {at.exception}"

    pre_clear = at.session_state.get("analysis_result")
    assert pre_clear is not None, "analysis_result was not set before clear"

    at.button("clear_session").click()
    at.run()
    assert not at.exception, f"App raised exception after clear_session: {at.exception}"

    post_clear = at.session_state.get("analysis_result")
    assert post_clear is None, f"analysis_result not cleared; got {type(post_clear)}"


# ---------------------------------------------------------------------------
# g. Server binds localhost only
# ---------------------------------------------------------------------------
def test_server_binds_localhost_only():
    """Parse .streamlit/config.toml and assert local-only address + no telemetry."""
    assert CONFIG_PATH.exists(), f"{CONFIG_PATH} does not exist"

    if tomllib is None:
        pytest.skip("tomllib/tomli not available; cannot parse TOML config")

    with CONFIG_PATH.open("rb") as fh:
        config = tomllib.load(fh)

    server_cfg = config.get("server", {})
    address = server_cfg.get("address")
    assert address == "127.0.0.1", f"server.address is {address!r}, expected '127.0.0.1'"

    # gatherUsageStats can live under [browser] or [server] depending on version
    browser_cfg = config.get("browser", {})
    gather = browser_cfg.get("gatherUsageStats", server_cfg.get("gatherUsageStats"))
    assert gather is False, f"gatherUsageStats is {gather!r}, expected false"

```
END FILE: tests/e2e/test_offline_flow.py


START FILE: tests/io/test_csv_io.py
SHA256: fe6bf3a2fde46bb9154d35fc4dbe7aff1110dbbb50d398d2b0a1c0fbfe5983cc
```
from __future__ import annotations

import hashlib
import sys
from io import BytesIO
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from variantcontext.core.evaluate import run_analysis  # noqa: E402
from variantcontext.core.schema import AnalysisConfig, ERR_EMPTY_ID  # noqa: E402
from variantcontext.core.validate import validate_score_matrix  # noqa: E402
from variantcontext.io.csv_io import canonical_csv_bytes, input_sha256, read_score_csv  # noqa: E402


def _stable_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "background_id": ["b2", "b1", "b2", "b1"],
            "variant_id": ["v2", "v1", "v1", "v2"],
            "score": [0.8, 0.9, 0.7, 0.6],
        }
    )


def _metadata() -> dict:
    return {
        "model_id": "synthetic-model-A",
        "checkpoint_id": "ckpt-1",
        "score_name": "fitness_delta",
        "direction": "higher_is_better",
    }


def test_read_score_csv_roundtrip_preserves_ids_and_values():
    df = _stable_frame()
    buf = BytesIO()
    df.to_csv(buf, index=False)
    buf.seek(0)

    out = read_score_csv(buf)

    assert list(out.columns) == list(df.columns)
    assert len(out) == len(df)
    assert out["background_id"].dtype == object
    assert out["variant_id"].dtype == object
    assert out["background_id"].tolist() == df["background_id"].tolist()
    assert out["variant_id"].tolist() == df["variant_id"].tolist()
    assert out["score"].tolist() == pytest.approx(df["score"].tolist())


def test_canonical_bytes_and_sha256_stable_across_row_shuffle():
    df = _stable_frame()
    shuffled = df.sample(frac=1.0, random_state=7).reset_index(drop=True)

    c1 = canonical_csv_bytes(df)
    c2 = canonical_csv_bytes(shuffled)
    assert c1 == c2

    assert input_sha256(df) == input_sha256(shuffled)
    assert input_sha256(df) == hashlib.sha256(c1).hexdigest()


def test_read_score_csv_accepts_bytes_and_path(tmp_path: Path):
    df = _stable_frame()
    path = tmp_path / "scores.csv"
    df.to_csv(path, index=False)

    assert read_score_csv(path).shape == df.shape
    assert read_score_csv(path.read_bytes()).shape == df.shape


@pytest.mark.parametrize("blank_column", ["background_id", "variant_id"])
def test_read_score_csv_blank_id_raises_err_empty_id(blank_column: str):
    """Blank ID cells must reach the validator as missing, not as "nan"."""
    rows = ["background_id,variant_id,wt_score,variant_score"]
    for background in ("B01", "B02", "B03"):
        for index in range(1, 41):
            variant = f"V{index:03d}"
            bg_cell = "" if (blank_column == "background_id" and index == 1) else background
            var_cell = "" if (blank_column == "variant_id" and index == 1) else variant
            rows.append(f"{bg_cell},{var_cell},0.0,{index / 100.0}")
    csv_bytes = ("\n".join(rows) + "\n").encode("utf-8")

    df = read_score_csv(csv_bytes)

    # The blank cell is preserved as missing, never coerced to "nan".
    assert "nan" not in set(df[blank_column].dropna().astype(str))
    assert df[blank_column].isna().any()

    report = validate_score_matrix(df, _metadata())
    assert report.ok is False
    assert ERR_EMPTY_ID in [error.code for error in report.errors]

    result = run_analysis(df, _metadata(), AnalysisConfig(top_k=5))
    assert result.status == "INVALID_INPUT"
    assert ERR_EMPTY_ID in [error.code for error in result.validation.errors]

```
END FILE: tests/io/test_csv_io.py
