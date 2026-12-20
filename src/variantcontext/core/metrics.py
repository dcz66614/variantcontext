from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.stats import kendalltau as scipy_kendalltau

from .rank import RankMatrix, consensus, topk_indices, topk_set


def kendall_tau_b(
    x: Sequence[float] | NDArray[np.float64],
    y: Sequence[float] | NDArray[np.float64],
) -> float:
    """Compute Kendall tau-b.

    Uses scipy.stats.kendalltau(x, y, variant='b'). SciPy returns NaN for
    constant input. Following the frozen project rule, NaN is replaced by 1.0
    only when both sides are constant and equal elementwise; otherwise it is
    replaced by 0.0.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if x_arr.shape != y_arr.shape:
        raise ValueError("x and y must have the same shape")

    x_flat = x_arr.ravel()
    y_flat = y_arr.ravel()
    tau = float(scipy_kendalltau(x_flat, y_flat, variant="b").statistic)

    if np.isnan(tau):
        x_constant = x_flat.size > 0 and np.all(x_flat == x_flat[0])
        y_constant = y_flat.size > 0 and np.all(y_flat == y_flat[0])
        both_constant_and_equal = (
            x_constant
            and y_constant
            and x_flat.shape == y_flat.shape
            and np.array_equal(x_flat, y_flat)
        )
        return 1.0 if both_constant_and_equal else 0.0

    return tau


def topk_jaccard(a: Iterable[str], b: Iterable[str]) -> float:
    """Return |intersection| / |union| for two Top-K sets."""
    a_set = set(a)
    b_set = set(b)
    union = a_set | b_set
    if not union:
        return 1.0
    return float(len(a_set & b_set)) / float(len(union))


def worst_background_regret(
    percentiles: NDArray[np.float64],
    panel_indices: Sequence[int] | NDArray[np.int_],
    variants: Sequence[str],
    k: int,
) -> float:
    """Return the worst loss from using panel Top-K instead of each background's own Top-K."""
    p = np.asarray(percentiles, dtype=np.float64)
    if p.ndim != 2:
        raise ValueError("percentiles must be a 2-D array")

    background_count, variant_count = p.shape
    variants_list = list(variants)
    if len(variants_list) != variant_count:
        raise ValueError("variants length must match number of columns in percentiles")
    if k < 0 or k > variant_count:
        raise ValueError("k must satisfy 0 <= k <= number of variants")
    if k == 0:
        return 0.0

    panel_consensus_values = consensus(p, panel_indices)
    panel_top = topk_indices(panel_consensus_values, variants_list, k)
    panel_means = p[:, panel_top].mean(axis=1)

    worst = 0.0
    for row_idx in range(background_count):
        own_top = topk_indices(p[row_idx], variants_list, k)
        own_mean = float(p[row_idx, own_top].mean())
        regret = own_mean - float(panel_means[row_idx])
        if regret > worst:
            worst = regret

    return float(worst)


def panel_metrics(
    percentiles: NDArray[np.float64],
    panel_indices: Sequence[int] | NDArray[np.int_],
    variants: Sequence[str],
    k: int,
) -> dict[str, float]:
    """Compare a candidate panel to the full-background consensus."""
    p = np.asarray(percentiles, dtype=np.float64)
    if p.ndim != 2:
        raise ValueError("percentiles must be a 2-D array")

    variants_list = list(variants)
    if len(variants_list) != p.shape[1]:
        raise ValueError("variants length must match number of columns in percentiles")

    full_indices = list(range(p.shape[0]))
    panel_consensus_values = consensus(p, panel_indices)
    full_consensus_values = consensus(p, full_indices)

    return {
        "kendall_tau_b": kendall_tau_b(panel_consensus_values, full_consensus_values),
        "topk_jaccard": topk_jaccard(
            topk_set(panel_consensus_values, variants_list, k),
            topk_set(full_consensus_values, variants_list, k),
        ),
        "worst_background_regret": worst_background_regret(
            p, panel_indices, variants_list, k
        ),
    }


def variant_metrics(rank_matrix: RankMatrix, k: int) -> pd.DataFrame:
    """Compute auxiliary per-variant ranking-stability metrics."""
    p = np.asarray(rank_matrix.percentiles, dtype=np.float64)
    if p.ndim != 2:
        raise ValueError("rank_matrix.percentiles must be a 2-D array")

    backgrounds = list(rank_matrix.backgrounds)
    variants = list(rank_matrix.variants)
    background_count, variant_count = p.shape

    if len(backgrounds) != background_count:
        raise ValueError("backgrounds length must match number of rows in percentiles")
    if len(variants) != variant_count:
        raise ValueError("variants length must match number of columns in percentiles")
    if k < 0 or k > variant_count:
        raise ValueError("k must satisfy 0 <= k <= number of variants")

    if background_count == 0:
        mean_percentile = np.full(variant_count, np.nan, dtype=np.float64)
        rank_variance = np.zeros(variant_count, dtype=np.float64)
        rank_span = np.zeros(variant_count, dtype=np.float64)
        q = np.full(variant_count, np.nan, dtype=np.float64)
    else:
        mean_percentile = np.asarray(p.mean(axis=0), dtype=np.float64)
        if background_count > 1:
            rank_variance = np.asarray(p.var(axis=0, ddof=1), dtype=np.float64)
        else:
            rank_variance = np.zeros(variant_count, dtype=np.float64)
        rank_span = np.asarray(p.max(axis=0) - p.min(axis=0), dtype=np.float64)
        q = consensus(p, list(range(background_count)))

    presence_counts = np.zeros(variant_count, dtype=np.int64)
    if background_count > 0 and k > 0:
        for row in p:
            for idx in topk_indices(row, variants, k):
                presence_counts[idx] += 1
        topk_presence = presence_counts.astype(np.float64) / float(background_count)
    else:
        topk_presence = np.zeros(variant_count, dtype=np.float64)

    pairwise_flip_rate = np.zeros(variant_count, dtype=np.float64)
    if background_count > 0 and variant_count > 1:
        denominator = background_count * (variant_count - 1)
        chunk_size = 512
        flip_counts = np.zeros(variant_count, dtype=np.int64)

        for start in range(0, variant_count, chunk_size):
            stop = min(start + chunk_size, variant_count)
            chunk_counts = np.zeros(stop - start, dtype=np.int64)

            for row in p:
                left_r = row[start:stop][:, None]
                right_r = row[None, :]
                left_q = q[start:stop][:, None]
                right_q = q[None, :]

                flips = ((left_r > right_r) & (left_q < right_q)) | (
                    (left_r < right_r) & (left_q > right_q)
                )
                chunk_counts += flips.sum(axis=1).astype(np.int64)

            flip_counts[start:stop] = chunk_counts
        pairwise_flip_rate = flip_counts.astype(np.float64) / float(denominator)

    worst_background_ids: list[str] = []
    for variant_idx in range(variant_count):
        if background_count == 0:
            worst_background_ids.append("")
            continue

        deviation = np.abs(p[:, variant_idx] - q[variant_idx])
        max_deviation = float(np.max(deviation))
        candidates = np.flatnonzero(deviation == max_deviation)
        chosen_idx = min((int(i) for i in candidates), key=lambda i: backgrounds[i])
        worst_background_ids.append(backgrounds[chosen_idx])

    return pd.DataFrame(
        {
            "variant_id": variants,
            "mean_percentile": mean_percentile,
            "rank_variance": rank_variance,
            "rank_span": rank_span,
            "topk_presence": topk_presence,
            "pairwise_flip_rate": pairwise_flip_rate,
            "worst_background_id": worst_background_ids,
        }
    )
