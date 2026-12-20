from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Any, Sequence

import numpy as np

from .metrics import kendall_tau_b
from .rank import RankMatrix, topk_indices
from .schema import AnalysisConfig

MAX_BACKGROUNDS = 12
STATUS_PANEL_STABLE = "PANEL_STABLE"
STATUS_NO_COMPACT_PANEL = "NO_COMPACT_PANEL"

_LONG_METRIC_KEYS = (
    "kendall_tau_b",
    "topk_jaccard",
    "worst_background_regret",
)
_ALIASED_METRIC_KEYS = _LONG_METRIC_KEYS + ("tau_b", "jaccard", "regret")


@dataclass
class PanelSearchResult:
    status: str
    panel: list[str]
    panel_indices: list[int]
    metrics: dict[str, float | None]
    evaluated_subsets: int
    feasible_count: int


def _empty_metrics() -> dict[str, float | None]:
    return {key: None for key in _ALIASED_METRIC_KEYS}


def _result_metrics(metrics: dict[str, float]) -> dict[str, float | None]:
    tau = float(metrics["kendall_tau_b"])
    jaccard = float(metrics["topk_jaccard"])
    regret = float(metrics["worst_background_regret"])
    return {
        "kendall_tau_b": tau,
        "topk_jaccard": jaccard,
        "worst_background_regret": regret,
        "tau_b": tau,
        "jaccard": jaccard,
        "regret": regret,
    }


def _stable_topk_indices(values: np.ndarray, variants: Sequence[Any], k: int) -> np.ndarray:
    """Return Top-K indices ordered by descending value, then ascending variant_id.

    The secondary key mirrors ``rank.topk_indices``: variant IDs are ranked in
    sorted order, so ties are resolved by variant_id rather than array index.
    For already-sorted variants this reduces to the previous stable argsort
    behavior.
    """
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    variants_list = list(variants)
    if values.size != len(variants_list):
        raise ValueError("values and variants must have the same length")

    k_int = int(k)
    if k_int <= 0:
        return np.empty(0, dtype=np.intp)
    if k_int > values.size:
        k_int = values.size

    variant_order = sorted(
        range(len(variants_list)),
        key=lambda index: variants_list[index],
    )
    variant_rank = np.empty(len(variants_list), dtype=np.int64)
    for rank, index in enumerate(variant_order):
        variant_rank[index] = rank

    order = np.lexsort((variant_rank, -values))
    return order[:k_int].astype(np.intp, copy=False)


def _worst_regret(
    percentiles: np.ndarray,
    panel_top: np.ndarray,
    own_topk_mean: np.ndarray,
) -> float:
    """Return worst regret using precomputed per-background own Top-K means."""
    panel_means = percentiles[:, panel_top].mean(axis=1)

    worst = 0.0
    for candidate in own_topk_mean - panel_means:
        candidate = float(candidate)
        if candidate > worst:
            worst = candidate
    return worst


def search_minimal_panel(
    rank_matrix: RankMatrix,
    config: AnalysisConfig,
) -> PanelSearchResult:
    """Exhaustively search all non-empty background subsets for a minimal panel.

    The input ``RankMatrix`` is treated as an already-restricted training matrix;
    full consensus and all metrics are computed on exactly those variants.

    Note: BOOK 6.5 orders by higher tau, higher jaccard, lower regret, then lexicographic IDs "when still equal" (仍相同). Metrics are rounded to 1e-12 for ordering so that mathematically equal values differing only by float summation noise (observed 2e-16, seed 64) tie-break lexicographically and match the independent oracle (A04). Feasibility thresholds use raw values.
    """
    percentiles = np.asarray(rank_matrix.percentiles, dtype=np.float64)
    if percentiles.ndim != 2:
        raise ValueError("rank_matrix.percentiles must be a 2-D array")

    background_count, variant_count = percentiles.shape
    if len(rank_matrix.backgrounds) != background_count:
        raise ValueError("backgrounds length must match number of rows in percentiles")
    if len(rank_matrix.variants) != variant_count:
        raise ValueError("variants length must match number of columns in percentiles")

    top_k = int(config.top_k)
    if top_k < 1 or top_k > variant_count:
        raise ValueError("top_k must satisfy 1 <= top_k <= number of variants")

    if background_count > MAX_BACKGROUNDS:
        raise ValueError(
            f"background count {background_count} exceeds exact-search limit "
            f"of {MAX_BACKGROUNDS}"
        )

    min_tau = float(config.min_kendall_tau_b)
    min_jaccard = float(config.min_topk_jaccard)
    max_regret = float(config.max_worst_background_regret)

    evaluated_subsets = 0
    feasible_count = 0

    if background_count == 0:
        return PanelSearchResult(
            status=STATUS_NO_COMPACT_PANEL,
            panel=[],
            panel_indices=[],
            metrics=_empty_metrics(),
            evaluated_subsets=evaluated_subsets,
            feasible_count=feasible_count,
        )

    variants_list = list(rank_matrix.variants)

    full_consensus = np.asarray(np.median(percentiles, axis=0), dtype=np.float64)
    full_top = _stable_topk_indices(full_consensus, variants_list, top_k)
    full_top_set = set(full_top.tolist())

    own_topk_mean = np.empty(background_count, dtype=np.float64)
    for row_idx in range(background_count):
        own_top = topk_indices(percentiles[row_idx], variants_list, top_k)
        own_topk_mean[row_idx] = percentiles[row_idx, own_top].mean()

    for size in range(1, background_count + 1):
        best_key: tuple[int, float, float, float, list[str], tuple[int, ...]] | None = None
        best_panel: list[str] | None = None
        best_indices: list[int] | None = None
        best_metrics: dict[str, float] | None = None

        for subset in combinations(range(background_count), size):
            evaluated_subsets += 1
            subset_indices = list(subset)

            panel_consensus = np.asarray(
                np.median(percentiles[subset_indices], axis=0),
                dtype=np.float64,
            )
            panel_top = _stable_topk_indices(panel_consensus, variants_list, top_k)

            panel_top_set = set(panel_top.tolist())
            intersection = len(panel_top_set & full_top_set)
            jaccard = float(intersection) / float(2 * top_k - intersection)

            regret = _worst_regret(percentiles, panel_top, own_topk_mean)

            if not (jaccard >= min_jaccard and regret <= max_regret):
                continue

            tau = float(kendall_tau_b(panel_consensus, full_consensus))
            if not (tau >= min_tau):
                continue

            feasible_count += 1
            panel = sorted(rank_matrix.backgrounds[idx] for idx in subset)

            # BOOK 6.5 orders by higher tau, higher jaccard, lower regret, then
            # lexicographic IDs "when still equal" (仍相同). Metrics are rounded
            # to 1e-12 for ordering so that mathematically equal values differing
            # only by float summation noise (observed 2e-16, seed 64) tie-break
            # lexicographically and match the independent oracle (A04).
            # Feasibility thresholds use raw values.
            key = (
                size,
                -round(tau, 12),
                -round(jaccard, 12),
                round(regret, 12),
                panel,
                tuple(subset_indices),
            )

            if best_key is None or key < best_key:
                best_key = key
                best_panel = panel
                best_indices = subset_indices.copy()
                best_metrics = {
                    "kendall_tau_b": tau,
                    "topk_jaccard": jaccard,
                    "worst_background_regret": regret,
                }

        if best_metrics is not None:
            assert best_panel is not None
            assert best_indices is not None
            return PanelSearchResult(
                status=STATUS_PANEL_STABLE,
                panel=best_panel,
                panel_indices=best_indices,
                metrics=_result_metrics(best_metrics),
                evaluated_subsets=evaluated_subsets,
                feasible_count=feasible_count,
            )

    return PanelSearchResult(
        status=STATUS_NO_COMPACT_PANEL,
        panel=[],
        panel_indices=[],
        metrics=_empty_metrics(),
        evaluated_subsets=evaluated_subsets,
        feasible_count=feasible_count,
    )
