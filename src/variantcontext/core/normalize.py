from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from .schema import ScoreMatrix, build_score_matrix


def _direction_multiplier(score_matrix: ScoreMatrix) -> float:
    if score_matrix.direction == "higher_is_better":
        return 1.0
    return -1.0


def wt_deltas(score_matrix: ScoreMatrix) -> NDArray[np.float64]:
    """Compute WT-normalized deltas with shape (B, M).

    Delta = d * (variant_score - wt_score), where d is +1 for
    higher_is_better and -1 for lower_is_better. Larger delta is better.
    """
    variant_scores = np.asarray(score_matrix.variant_scores, dtype=np.float64)
    deltas = np.array(variant_scores, dtype=np.float64, copy=True)
    wt_scores = np.asarray(
        [score_matrix.wt_scores[background] for background in score_matrix.backgrounds],
        dtype=np.float64,
    )
    if wt_scores.shape[0] != deltas.shape[0]:
        raise ValueError("wt_scores length must match number of backgrounds")

    deltas -= wt_scores[:, None]
    deltas *= _direction_multiplier(score_matrix)
    return deltas


def normalize_to_wt_delta(
    df: pd.DataFrame,
    metadata: Mapping[str, Any],
) -> tuple[ScoreMatrix, NDArray[np.float64]]:
    """Build the ScoreMatrix and return it together with WT deltas."""
    score_matrix = build_score_matrix(df, metadata)
    return score_matrix, wt_deltas(score_matrix)
