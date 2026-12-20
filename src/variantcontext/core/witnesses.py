"""Witness generation for unstable panels and holdout failures."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Set

import numpy as np

from .rank import RankMatrix, consensus, topk_set
from .schema import AnalysisConfig


RANK_SHIFT_THRESHOLD = 0.25
_ALLOWED_KINDS = {"TOPK_DROP", "TOPK_GAIN", "RANK_SHIFT"}


@dataclass
class Witness:
    """One evidence record describing a rank or Top-K discrepancy."""

    variant_id: Any
    background_id: Any
    kind: str
    full_percentile: float
    panel_percentile: float
    delta: float
    in_full_topk: bool
    in_panel_topk: bool


def _background_indices(rank_matrix: RankMatrix) -> List[int]:
    return list(range(len(list(rank_matrix.backgrounds))))


def _validate_panel_indices(
    panel_indices: Sequence[Any],
    n_backgrounds: int,
) -> List[int]:
    """Validate panel indices strictly and return them as plain integers."""
    if panel_indices is None:
        raise ValueError("panel_indices must be a non-empty sequence of background indices")

    try:
        raw_indices = list(panel_indices)
    except TypeError as exc:
        raise ValueError("panel_indices must be a non-empty sequence of background indices") from exc

    if not raw_indices:
        raise ValueError("panel_indices must be non-empty")

    indices: List[int] = []
    for value in raw_indices:
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ValueError("panel_indices must contain integer background indices")
        index = int(value)
        if index < 0 or index >= n_backgrounds:
            raise ValueError(
                f"panel index {index} is out of range for {n_backgrounds} backgrounds"
            )
        indices.append(index)
    return indices


def _validate_percentiles_shape(
    percentiles: np.ndarray,
    backgrounds: Sequence[Any],
    variants: Sequence[Any],
) -> None:
    """Validate the percentile matrix shape against rank-matrix metadata."""
    if percentiles.ndim != 2:
        raise ValueError("percentiles must be a 2-D array")

    expected_shape = (len(backgrounds), len(variants))
    if percentiles.shape != expected_shape:
        raise ValueError(
            f"percentiles shape {percentiles.shape} must match "
            f"(len(backgrounds), len(variants)) = {expected_shape}"
        )


def _consensus_values(percentiles: np.ndarray, indices: Sequence[int]) -> np.ndarray:
    if percentiles.ndim != 2 or not indices:
        return np.zeros(percentiles.shape[-1] if percentiles.ndim >= 2 else 0, dtype=float)
    values = consensus(percentiles, list(indices))
    return np.asarray(values, dtype=float).reshape(-1)


def _topk_member_set(values: Any, variants: Sequence[Any], k: Any) -> Set[Any]:
    """Normalize the committed ``rank.topk_set`` output into a set of variant IDs."""
    k_int = max(0, min(int(k), len(variants)))
    if k_int == 0:
        return set()
    return set(topk_set(values, variants, k_int))


def _percentile_at(percentiles: np.ndarray, background_index: int, variant_index: int) -> float:
    if percentiles.ndim == 2:
        return float(percentiles[background_index, variant_index])
    if percentiles.ndim == 1:
        return float(percentiles[variant_index])
    raise ValueError("percentiles must be one- or two-dimensional")


def _worst_background_index(
    percentiles: np.ndarray,
    variant_index: int,
    full_percentile: float,
    candidates: Sequence[int],
) -> int:
    """Choose the background whose single percentile is farthest from consensus."""
    if not candidates:
        return 0
    deltas = [
        abs(_percentile_at(percentiles, int(background_index), variant_index) - full_percentile)
        for background_index in candidates
    ]
    return int(candidates[int(np.argmax(deltas))])


def _worst_background_index_lexicographic(
    percentiles: np.ndarray,
    variant_index: int,
    full_percentile: float,
    candidates: Sequence[int],
    backgrounds: Sequence[Any],
) -> int:
    """Choose the farthest background, breaking ties by background ID."""
    valid_candidates: List[int] = []
    for value in candidates:
        try:
            index = int(value)
        except (TypeError, ValueError):
            continue
        if 0 <= index < percentiles.shape[0] and 0 <= index < len(backgrounds):
            valid_candidates.append(index)

    if not valid_candidates:
        return 0

    def key(background_index: int) -> tuple:
        score = abs(
            _percentile_at(percentiles, background_index, variant_index) - full_percentile
        )
        return (-score, str(backgrounds[background_index]), background_index)

    return min(valid_candidates, key=key)


def _sort_witnesses(witnesses: List[Witness]) -> List[Witness]:
    return sorted(witnesses, key=lambda witness: (-abs(witness.delta), str(witness.variant_id)))


def _fallback_witnesses(
    percentiles: np.ndarray,
    variants: Sequence[Any],
    backgrounds: Sequence[Any],
    full_consensus: np.ndarray,
    panel_consensus: np.ndarray,
    full_topk: Set[Any],
    panel_topk: Set[Any],
    candidates: Sequence[int],
    limit: Optional[int],
) -> List[Witness]:
    """Build best-effort witnesses when ordinary evidence produces none."""
    candidate_order = sorted(
        range(len(variants)),
        key=lambda index: (
            -abs(float(panel_consensus[index]) - float(full_consensus[index])),
            str(variants[index]),
        ),
    )
    if limit is not None:
        candidate_order = candidate_order[: max(0, int(limit))]

    witnesses: List[Witness] = []
    for variant_index in candidate_order:
        variant_id = variants[variant_index]
        full_value = float(full_consensus[variant_index])
        panel_value = float(panel_consensus[variant_index])
        delta = panel_value - full_value

        background_index = _worst_background_index_lexicographic(
            percentiles,
            variant_index,
            full_value,
            candidates,
            backgrounds,
        )
        in_full = variant_id in full_topk
        in_panel = variant_id in panel_topk

        witnesses.append(
            Witness(
                variant_id=variant_id,
                background_id=backgrounds[background_index],
                kind="RANK_SHIFT",
                full_percentile=full_value,
                panel_percentile=panel_value,
                delta=delta,
                in_full_topk=bool(in_full),
                in_panel_topk=bool(in_panel),
            )
        )

    return witnesses


def build_witnesses(
    rank_matrix: RankMatrix,
    panel_indices: Sequence[int],
    config: AnalysisConfig,
    limit: int = 20,
) -> List[Witness]:
    """Build witnesses comparing a fixed panel against the full background set.

    Top-K drops and gains take precedence over generic rank shifts.  A generic
    rank shift is emitted when ``abs(panel - full) >= 0.25``.  If those checks
    produce no witnesses, the largest remaining consensus shifts are emitted as
    fallback RANK_SHIFT witnesses (top ``|delta|``).  That fallback is
    intentional evidence generation; it does not substitute invalid panel
    indices.  Invalid panel indices or percentile shapes raise ``ValueError``.
    """
    percentiles = np.asarray(rank_matrix.percentiles, dtype=float)
    variants = list(rank_matrix.variants)
    backgrounds = list(rank_matrix.backgrounds)

    _validate_percentiles_shape(percentiles, backgrounds, variants)

    n_backgrounds = len(backgrounds)
    n_variants = len(variants)
    panel = _validate_panel_indices(panel_indices, n_backgrounds)

    if n_variants == 0:
        return []

    all_indices = list(range(n_backgrounds))

    full_consensus = _consensus_values(percentiles, all_indices)
    panel_consensus = _consensus_values(percentiles, panel)
    full_topk = _topk_member_set(full_consensus, variants, config.top_k)
    panel_topk = _topk_member_set(panel_consensus, variants, config.top_k)

    witnesses: List[Witness] = []
    for variant_index in range(n_variants):
        variant_id = variants[variant_index]
        full_value = float(full_consensus[variant_index])
        panel_value = float(panel_consensus[variant_index])
        delta = panel_value - full_value
        in_full = variant_id in full_topk
        in_panel = variant_id in panel_topk

        if in_full and not in_panel:
            kind = "TOPK_DROP"
        elif in_panel and not in_full:
            kind = "TOPK_GAIN"
        elif abs(delta) >= RANK_SHIFT_THRESHOLD:
            kind = "RANK_SHIFT"
        else:
            continue

        background_index = _worst_background_index(
            percentiles, variant_index, full_value, panel
        )
        witnesses.append(
            Witness(
                variant_id=variant_id,
                background_id=backgrounds[background_index],
                kind=kind,
                full_percentile=full_value,
                panel_percentile=panel_value,
                delta=delta,
                in_full_topk=bool(in_full),
                in_panel_topk=bool(in_panel),
            )
        )

    witnesses = _sort_witnesses(witnesses)
    if not witnesses:
        witnesses = _fallback_witnesses(
            percentiles=percentiles,
            variants=variants,
            backgrounds=backgrounds,
            full_consensus=full_consensus,
            panel_consensus=panel_consensus,
            full_topk=full_topk,
            panel_topk=panel_topk,
            candidates=all_indices,
            limit=limit,
        )

    return witnesses[: max(0, int(limit))] if limit is not None else witnesses


def build_no_compact_witnesses(
    rank_matrix: RankMatrix, config: AnalysisConfig, limit: int = 20
) -> List[Witness]:
    """Best-effort witnesses when no compact panel was found.

    This provides the NO_STABLE_PANEL explanation: there is no selected panel to
    compare in this case.  We therefore report the variants with the largest
    rank span, using the single worst background as the pseudo-panel so that
    ``delta == panel_percentile - full_percentile`` remains meaningful.
    """
    percentiles = np.asarray(rank_matrix.percentiles, dtype=float)
    if percentiles.ndim != 2:
        return []

    variants = list(rank_matrix.variants)
    backgrounds = list(rank_matrix.backgrounds)
    n_backgrounds = min(percentiles.shape[0], len(backgrounds))
    n_variants = min(percentiles.shape[1], len(variants))
    if n_variants == 0 or n_backgrounds == 0:
        return []

    percentiles = percentiles[:n_backgrounds, :n_variants]
    all_indices = list(range(n_backgrounds))
    full_consensus = _consensus_values(percentiles, all_indices)
    full_topk = _topk_member_set(full_consensus, variants[:n_variants], config.top_k)

    rank_spans = np.ptp(percentiles, axis=0)
    candidate_order = sorted(
        range(n_variants),
        key=lambda index: (-float(rank_spans[index]), str(variants[index])),
    )
    if limit is not None:
        candidate_order = candidate_order[: max(0, int(limit))]

    witnesses: List[Witness] = []
    for variant_index in candidate_order:
        variant_id = variants[variant_index]
        full_value = float(full_consensus[variant_index])
        background_index = _worst_background_index(
            percentiles, variant_index, full_value, all_indices
        )
        single_value = _percentile_at(percentiles, background_index, variant_index)
        single_row_topk = _topk_member_set(
            percentiles[background_index, :], variants[:n_variants], config.top_k
        )
        in_full = variant_id in full_topk
        in_panel = variant_id in single_row_topk

        witnesses.append(
            Witness(
                variant_id=variant_id,
                background_id=backgrounds[background_index],
                kind="RANK_SHIFT",
                full_percentile=full_value,
                panel_percentile=single_value,
                delta=single_value - full_value,
                in_full_topk=bool(in_full),
                in_panel_topk=bool(in_panel),
            )
        )

    return _sort_witnesses(witnesses)


__all__ = ["Witness", "build_no_compact_witnesses", "build_witnesses"]
