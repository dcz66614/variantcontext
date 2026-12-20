from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.stats import rankdata

from .normalize import wt_deltas
from .schema import ScoreMatrix


@dataclass
class RankMatrix:
    backgrounds: list[str]
    variants: list[str]
    percentiles: NDArray[np.float64]
    deltas: NDArray[np.float64]


def rank_within_background(score_matrix: ScoreMatrix) -> RankMatrix:
    """Rank WT-normalized deltas within each background.

    Uses average ranks so ties receive the same percentile. With M variants,
    percentile = (average_rank - 1) / (M - 1), giving smallest delta rank 1
    and largest delta rank M.
    """
    deltas = wt_deltas(score_matrix)
    background_count, variant_count = deltas.shape

    if variant_count <= 1:
        percentiles = np.zeros_like(deltas, dtype=np.float64)
    else:
        ranks = np.empty_like(deltas, dtype=np.float64)
        for row_idx in range(background_count):
            ranks[row_idx] = rankdata(deltas[row_idx], method="average")
        percentiles = (ranks - 1.0) / float(variant_count - 1)
        percentiles = np.asarray(percentiles, dtype=np.float64)

    return RankMatrix(
        backgrounds=list(score_matrix.backgrounds),
        variants=list(score_matrix.variants),
        percentiles=percentiles,
        deltas=deltas,
    )


def consensus(
    percentiles: NDArray[np.float64],
    bg_indices: Sequence[int] | NDArray[np.int_],
) -> NDArray[np.float64]:
    """Return the per-variant median percentile across selected backgrounds."""
    p = np.asarray(percentiles, dtype=np.float64)
    if p.ndim != 2:
        raise ValueError("percentiles must be a 2-D array")

    idx = [int(i) for i in bg_indices]
    if not idx:
        return np.full(p.shape[1], np.nan, dtype=np.float64)

    return np.asarray(np.median(p[idx, :], axis=0), dtype=np.float64)


def topk_indices(
    values: Sequence[float] | NDArray[np.float64],
    variants: Sequence[str],
    k: int,
) -> list[int]:
    """Return indices of the K largest values, ties broken by variant_id ascending."""
    vals = np.asarray(values, dtype=np.float64).reshape(-1)
    variant_count = len(variants)

    if vals.size != variant_count:
        raise ValueError("values length must match variants length")
    if k < 0 or k > variant_count:
        raise ValueError("k must satisfy 0 <= k <= number of variants")
    if k == 0:
        return []

    order = sorted(range(variant_count), key=lambda i: (-float(vals[i]), variants[i]))
    return order[:k]


def topk_set(
    values: Sequence[float] | NDArray[np.float64],
    variants: Sequence[str],
    k: int,
) -> set[str]:
    """Return the Top-K variant IDs."""
    variants_list = list(variants)
    return {variants_list[i] for i in topk_indices(values, variants_list, k)}
