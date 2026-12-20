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
