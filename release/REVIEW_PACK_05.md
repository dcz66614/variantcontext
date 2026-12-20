# REVIEW_PACK_05 — P055 VariantContext RC2 (commit 402171c967b43bb1e191f5077be813552590c222)


START FILE: src/variantcontext/core/evaluate.py
SHA256: 227163ddd790dcf0157c1f1c64e929d76c104f551c462655f5e77261df27cf9a
```
"""Holdout validation and final decision for VariantContext.

The split is performed on the ScoreMatrix before any ranks are computed.
Panel search uses ranks computed only from the training columns and holdout
verification uses ranks computed independently from the holdout columns.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np

from .metrics import panel_metrics
from .panel_search import search_minimal_panel
from .rank import RankMatrix, rank_within_background
from .schema import (
    AnalysisConfig,
    ERR_SPLIT_IMPOSSIBLE,
    ERR_TOPK_RANGE,
    ScoreMatrix,
    ValidationError,
    ValidationReport,
    build_score_matrix,
)
from .validate import validate_score_matrix
from .witnesses import Witness, build_no_compact_witnesses, build_witnesses


@dataclass
class SplitResult:
    """Deterministic, site-grouped split of variant columns."""

    train_indices: List[int]
    holdout_indices: List[int]
    train_variant_ids: List[Any]
    holdout_variant_ids: List[Any]


@dataclass
class AnalysisResult:
    """Final result returned by :func:`run_analysis`."""

    status: str
    panel: List[Any]
    train_metrics: Dict[str, Any]
    holdout_metrics: Dict[str, Any]
    witnesses: List[Witness]
    validation: ValidationReport
    input_sha256: str
    config_snapshot: Dict[str, Any]
    background_count: int
    variant_count: int
    train_variant_ids: List[Any]
    holdout_variant_ids: List[Any]

    @property
    def config(self) -> Dict[str, Any]:
        """Alias for the immutable config snapshot."""
        return self.config_snapshot


def _group_key(variant: Any, site_keys: Optional[Mapping[Any, Any]]) -> Any:
    """Return the site group key for a variant, falling back to the variant."""
    if not site_keys or not hasattr(site_keys, "get"):
        return variant
    key = site_keys.get(variant, variant)
    if key is None:
        return variant
    return key


def _keys_equal(left: Any, right: Any) -> bool:
    try:
        result = left == right
    except Exception:
        return repr(left) == repr(right)
    if isinstance(result, (bool, np.bool_)):
        return bool(result)
    return bool(np.all(result))


def _sort_keys(keys: Sequence[Any]) -> List[Any]:
    try:
        return sorted(keys)
    except TypeError:
        return sorted(keys, key=lambda value: (type(value).__name__, str(value)))


def split_variants(score_matrix: ScoreMatrix, config: AnalysisConfig) -> SplitResult:
    """Split variants by site group without allowing a site in both sets.

    Raises:
        ValueError: if there are fewer than two groups, if the configured
            fraction cannot produce one holdout and one train group, or if the
            matrix has no variants.
    """
    variants = list(score_matrix.variants)
    if not variants:
        raise ValueError("cannot split: score matrix has no variants")

    site_keys = getattr(score_matrix, "site_keys", None)
    groups = [_group_key(variant, site_keys) for variant in variants]

    unique_groups: List[Any] = []
    for key in groups:
        if not any(_keys_equal(key, existing) for existing in unique_groups):
            unique_groups.append(key)

    n_groups = len(unique_groups)
    if n_groups < 2:
        raise ValueError(
            "cannot split: need at least two site/variant groups; "
            f"found {n_groups}"
        )

    try:
        holdout_fraction = float(config.holdout_fraction)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"cannot split: invalid holdout_fraction: {exc}") from exc

    if not np.isfinite(holdout_fraction) or not 0.0 < holdout_fraction < 1.0:
        raise ValueError(
            "cannot split: holdout_fraction must be strictly between 0 and 1; "
            f"got {config.holdout_fraction!r}"
        )

    n_holdout_groups = round(n_groups * holdout_fraction)
    if n_holdout_groups < 1 or n_holdout_groups >= n_groups:
        raise ValueError(
            "cannot split: holdout_fraction leaves no room for both holdout "
            f"and train groups (groups={n_groups}, holdout={n_holdout_groups})"
        )

    ordered_groups = _sort_keys(unique_groups)
    rng = random.Random(config.seed)
    shuffled = list(ordered_groups)
    rng.shuffle(shuffled)
    holdout_groups = shuffled[:n_holdout_groups]

    train_indices: List[int] = []
    holdout_indices: List[int] = []
    for index, key in enumerate(groups):
        if any(_keys_equal(key, holdout) for holdout in holdout_groups):
            holdout_indices.append(index)
        else:
            train_indices.append(index)

    if not train_indices or not holdout_indices:
        raise ValueError("cannot split: one of the train/holdout sets is empty")

    return SplitResult(
        train_indices=train_indices,
        holdout_indices=holdout_indices,
        train_variant_ids=[variants[index] for index in train_indices],
        holdout_variant_ids=[variants[index] for index in holdout_indices],
    )


def _subset_score_values(values: Any, indices: Sequence[int], n_variants: int) -> Any:
    """Subset a score array on its variant axis."""
    array = np.asarray(values)
    if array.ndim == 0:
        return array.copy()
    if array.ndim == 1 and array.shape[0] == n_variants:
        return array[indices].copy()
    if array.ndim >= 2 and array.shape[-1] == n_variants:
        return np.take(array, indices, axis=-1).copy()
    return array.copy()


def _subset_score_matrix(
    score_matrix: ScoreMatrix, variant_indices: Sequence[int]
) -> ScoreMatrix:
    """Create a ScoreMatrix containing only the requested variant columns."""
    indices = [int(index) for index in variant_indices]
    variants = list(score_matrix.variants)
    n_variants = len(variants)
    subset_variants = [variants[index] for index in indices]

    return ScoreMatrix(
        backgrounds=list(score_matrix.backgrounds),
        variants=subset_variants,
        wt_scores=dict(score_matrix.wt_scores),
        variant_scores=_subset_score_values(
            score_matrix.variant_scores, indices, n_variants
        ),
        site_keys={
            variant: score_matrix.site_keys.get(variant, variant)
            for variant in subset_variants
        },
        model_id=score_matrix.model_id,
        checkpoint_id=score_matrix.checkpoint_id,
        score_name=score_matrix.score_name,
        direction=score_matrix.direction,
    )


def _subset_array(values: Any, indices: Sequence[int], n_variants: int) -> Any:
    """Subset a rank array on its variant axis while preserving its shape."""
    array = np.asarray(values)
    if array.ndim == 0:
        return array.copy()
    if array.ndim == 1 and array.shape[0] == n_variants:
        return array[indices].copy()
    if array.ndim >= 2 and array.shape[-1] == n_variants:
        return np.take(array, indices, axis=-1).copy()
    return array.copy()


def subset_rank_matrix(
    rank_matrix: RankMatrix, variant_indices: Sequence[int]
) -> RankMatrix:
    """Create a column subset of an already-ranked matrix.

    Retained for compatibility only. ``run_analysis`` ranks train and holdout
    ScoreMatrix subsets independently instead of subsetting full ranks.
    """
    indices = [int(index) for index in variant_indices]
    variants = list(rank_matrix.variants)
    n_variants = len(variants)
    subset_variants = [variants[index] for index in indices]

    return RankMatrix(
        backgrounds=list(rank_matrix.backgrounds),
        variants=subset_variants,
        percentiles=_subset_array(rank_matrix.percentiles, indices, n_variants),
        deltas=_subset_array(rank_matrix.deltas, indices, n_variants),
    )


def evaluate_panel(
    panel_indices: Sequence[int], holdout_rank_matrix: RankMatrix, config: AnalysisConfig
) -> Dict[str, Any]:
    """Evaluate a fixed panel on holdout ranks; never searches for a new panel."""
    raw_metrics = panel_metrics(
        holdout_rank_matrix.percentiles,
        list(panel_indices),
        holdout_rank_matrix.variants,
        config.top_k,
    )
    metrics = dict(raw_metrics or {})

    tau = float(metrics.get("kendall_tau_b", -np.inf))
    jaccard = float(metrics.get("topk_jaccard", -np.inf))
    regret = float(metrics.get("worst_background_regret", np.inf))
    passed = bool(
        tau >= float(config.min_kendall_tau_b)
        and jaccard >= float(config.min_topk_jaccard)
        and regret <= float(config.max_worst_background_regret)
    )
    metrics["passed"] = passed
    return metrics


def _safe_count(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _raw_error_list(raw_errors: Any) -> List[Any]:
    if raw_errors is None:
        return []
    if isinstance(raw_errors, (str, bytes)):
        return [raw_errors]
    try:
        return list(raw_errors)
    except TypeError:
        return [raw_errors]


def _error_message(error: Any) -> Any:
    return getattr(error, "message", error)


def _validate_input(
    df: Any, metadata: Any, config: Optional[AnalysisConfig] = None
) -> ValidationReport:
    """Validate with the authoritative validator, including config constraints."""
    report = validate_score_matrix(df, metadata)

    if not bool(getattr(report, "ok", False)) or config is None:
        return report

    try:
        top_k_valid = 1 <= config.top_k <= report.variant_count
    except (TypeError, ValueError):
        top_k_valid = False

    if not top_k_valid:
        return ValidationReport(
            False,
            [
                ValidationError(
                    ERR_TOPK_RANGE,
                    f"top_k must satisfy 1 <= top_k <= {report.variant_count}",
                )
            ],
            report.background_count,
            report.variant_count,
        )

    return report


def _with_error(
    validation: ValidationReport,
    message: str,
    background_count: int,
    variant_count: int,
    code: Optional[str] = None,
) -> ValidationReport:
    errors = _raw_error_list(getattr(validation, "errors", []) or [])
    if code is None:
        code = ERR_TOPK_RANGE if "top_k" in message.lower() else ERR_SPLIT_IMPOSSIBLE
    if not any(_error_message(error) == message for error in errors):
        errors.append(ValidationError(code, message))
    return ValidationReport(False, errors, int(background_count), int(variant_count))


def _input_sha256(df: Any) -> str:
    """SHA-256 of canonical CSV bytes sorted by background_id and variant_id."""
    if df is None:
        return hashlib.sha256(b"").hexdigest()

    try:
        columns = set(df.columns)
        if {"background_id", "variant_id"}.issubset(columns):
            canonical = df.sort_values(["background_id", "variant_id"], kind="mergesort")
        else:
            canonical = df
        payload = canonical.to_csv(index=False).encode("utf-8")
    except Exception:
        try:
            payload = df.to_csv(index=False).encode("utf-8")
        except Exception:
            payload = b""
    return hashlib.sha256(payload).hexdigest()


def _config_snapshot(config: Any) -> Dict[str, Any]:
    if config is None:
        return {}
    try:
        snapshot = dict(asdict(config))
    except Exception:
        snapshot = dict(getattr(config, "__dict__", {}) or {})

    for key in (
        "top_k",
        "holdout_fraction",
        "seed",
        "min_kendall_tau_b",
        "min_topk_jaccard",
        "max_worst_background_regret",
    ):
        if hasattr(config, key):
            snapshot[key] = getattr(config, key)
    return snapshot


def _panel_indices(panel_indices: Any) -> List[int]:
    if panel_indices is None:
        return []
    return [int(index) for index in panel_indices]


def _metrics_copy(metrics: Any, passed: Optional[bool] = None) -> Dict[str, Any]:
    result = dict(metrics or {})
    if passed is not None:
        result["passed"] = bool(passed)
    return result


def run_analysis(df: Any, metadata: Any, config: AnalysisConfig) -> AnalysisResult:
    """Run validation, train-only panel search, and holdout-only verification."""
    sha256 = _input_sha256(df)
    config_snapshot = _config_snapshot(config)
    validation = _validate_input(df, metadata, config)

    background_count = _safe_count(getattr(validation, "background_count", 0))
    variant_count = _safe_count(getattr(validation, "variant_count", 0))

    def invalid(report: ValidationReport) -> AnalysisResult:
        return AnalysisResult(
            status="INVALID_INPUT",
            panel=[],
            train_metrics={},
            holdout_metrics={},
            witnesses=[],
            validation=report,
            input_sha256=sha256,
            config_snapshot=config_snapshot,
            background_count=_safe_count(getattr(report, "background_count", 0)),
            variant_count=_safe_count(getattr(report, "variant_count", 0)),
            train_variant_ids=[],
            holdout_variant_ids=[],
        )

    if not bool(getattr(validation, "ok", False)):
        return invalid(validation)

    try:
        score_matrix = build_score_matrix(df, metadata)
        background_count = len(list(score_matrix.backgrounds))
        variant_count = len(list(score_matrix.variants))
    except (ValueError, KeyError, TypeError) as exc:
        report = _with_error(
            validation,
            f"invalid input: {exc}",
            background_count,
            variant_count,
            code=ERR_SPLIT_IMPOSSIBLE,
        )
        return invalid(report)

    try:
        split = split_variants(score_matrix, config)
    except (ValueError, KeyError, TypeError) as exc:
        report = _with_error(
            validation,
            f"cannot split: {exc}",
            background_count,
            variant_count,
            code=ERR_SPLIT_IMPOSSIBLE,
        )
        return invalid(report)

    try:
        top_k = int(config.top_k)
    except (TypeError, ValueError):
        top_k = 0

    max_topk = min(len(split.train_indices), len(split.holdout_indices))
    if top_k < 1 or top_k > max_topk:
        report = _with_error(
            validation,
            f"top_k must satisfy 1 <= top_k <= {max_topk}",
            background_count,
            variant_count,
            code=ERR_TOPK_RANGE,
        )
        return invalid(report)

    try:
        train_score_matrix = _subset_score_matrix(score_matrix, split.train_indices)
        train_rank_matrix = rank_within_background(train_score_matrix)

        search_result = search_minimal_panel(train_rank_matrix, config)
        search_status = str(getattr(search_result, "status", "")).upper()
        train_passed = "PANEL_STABLE" in search_status
        train_metrics = _metrics_copy(
            getattr(search_result, "metrics", {}), train_passed
        )

        if not train_passed:
            witnesses = build_no_compact_witnesses(train_rank_matrix, config)
            return AnalysisResult(
                status="NO_COMPACT_PANEL",
                panel=list(getattr(search_result, "panel", []) or []),
                train_metrics=train_metrics,
                holdout_metrics={},
                witnesses=witnesses,
                validation=validation,
                input_sha256=sha256,
                config_snapshot=config_snapshot,
                background_count=background_count,
                variant_count=variant_count,
                train_variant_ids=split.train_variant_ids,
                holdout_variant_ids=split.holdout_variant_ids,
            )

        holdout_score_matrix = _subset_score_matrix(
            score_matrix, split.holdout_indices
        )
        holdout_rank_matrix = rank_within_background(holdout_score_matrix)

        selected_indices = _panel_indices(
            getattr(search_result, "panel_indices", []) or []
        )
        holdout_metrics = evaluate_panel(
            selected_indices, holdout_rank_matrix, config
        )
        status = "PANEL_STABLE" if holdout_metrics["passed"] else "NO_STABLE_PANEL"
        witnesses = build_witnesses(holdout_rank_matrix, selected_indices, config)

        return AnalysisResult(
            status=status,
            panel=list(getattr(search_result, "panel", []) or []),
            train_metrics=train_metrics,
            holdout_metrics=holdout_metrics,
            witnesses=witnesses,
            validation=validation,
            input_sha256=sha256,
            config_snapshot=config_snapshot,
            background_count=background_count,
            variant_count=variant_count,
            train_variant_ids=split.train_variant_ids,
            holdout_variant_ids=split.holdout_variant_ids,
        )
    except (ValueError, KeyError, TypeError) as exc:
        report = _with_error(
            validation,
            f"invalid input: {exc}",
            background_count,
            variant_count,
        )
        return invalid(report)


__all__ = [
    "AnalysisResult",
    "SplitResult",
    "evaluate_panel",
    "run_analysis",
    "split_variants",
    "subset_rank_matrix",
]

```
END FILE: src/variantcontext/core/evaluate.py


START FILE: src/variantcontext/core/metrics.py
SHA256: d41e8f6e1b21780ec8e08ab6b3964f541d74e9d638c199ad2f5489c9a2c07b06
```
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

```
END FILE: src/variantcontext/core/metrics.py


START FILE: src/variantcontext/core/normalize.py
SHA256: 4bbb656c0813259b7cd25ad632f9e18d674068ae0161bf5cac82b52d2cfa1b6a
```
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

```
END FILE: src/variantcontext/core/normalize.py


START FILE: src/variantcontext/core/panel_search.py
SHA256: 1df1b3bc913e0ddb33510858ebb3bbc0c1a3406ec0c096d248578bc20a9a408b
```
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

```
END FILE: src/variantcontext/core/panel_search.py


START FILE: src/variantcontext/core/rank.py
SHA256: 52be9626c0d89556df3137f31622ea6c49384f828b7137b27e14b544a0b0fe15
```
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

```
END FILE: src/variantcontext/core/rank.py


START FILE: src/variantcontext/core/schema.py
SHA256: 541b82d4207d451fee67082179b0c5fca16ca0b058ea41ef7df0415ca4457dab
```
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray


Direction = Literal["higher_is_better", "lower_is_better"]

VALID_DIRECTIONS: frozenset[str] = frozenset(
    {"higher_is_better", "lower_is_better"}
)

MIN_BACKGROUNDS = 3
MAX_BACKGROUNDS = 12
MIN_VARIANTS = 40
MAX_VARIANTS = 5000
WT_SCORE_TOL = 1e-10

REQUIRED_COLUMNS: tuple[str, ...] = (
    "background_id",
    "variant_id",
    "wt_score",
    "variant_score",
)
OPTIONAL_COLUMNS: tuple[str, ...] = (
    "site_key",
    "background_label",
    "sequence_sha256",
)
REQUIRED_METADATA_KEYS: tuple[str, ...] = (
    "model_id",
    "checkpoint_id",
    "score_name",
    "direction",
)

ERR_DUPLICATE_PAIR = "ERR_DUPLICATE_PAIR"
ERR_MISSING_PAIR = "ERR_MISSING_PAIR"
ERR_WT_INCONSISTENT = "ERR_WT_INCONSISTENT"
ERR_NON_FINITE = "ERR_NON_FINITE"
ERR_MIXED_MODEL = "ERR_MIXED_MODEL"
ERR_BACKGROUND_COUNT = "ERR_BACKGROUND_COUNT"
ERR_VARIANT_COUNT = "ERR_VARIANT_COUNT"
ERR_EMPTY_ID = "ERR_EMPTY_ID"
ERR_MISSING_COLUMN = "ERR_MISSING_COLUMN"
ERR_NON_NUMERIC = "ERR_NON_NUMERIC"
ERR_INVALID_DIRECTION = "ERR_INVALID_DIRECTION"
ERR_MISSING_METADATA = "ERR_MISSING_METADATA"
ERR_INVALID_METADATA = "ERR_INVALID_METADATA"
ERR_TOPK_RANGE = "ERR_TOPK_RANGE"
ERR_SPLIT_IMPOSSIBLE = "ERR_SPLIT_IMPOSSIBLE"
ERR_SITE_KEY_INCONSISTENT = "ERR_SITE_KEY_INCONSISTENT"

ERROR_CODES: tuple[str, ...] = (
    ERR_DUPLICATE_PAIR,
    ERR_MISSING_PAIR,
    ERR_WT_INCONSISTENT,
    ERR_NON_FINITE,
    ERR_MIXED_MODEL,
    ERR_BACKGROUND_COUNT,
    ERR_VARIANT_COUNT,
    ERR_EMPTY_ID,
    ERR_MISSING_COLUMN,
    ERR_NON_NUMERIC,
    ERR_INVALID_DIRECTION,
    ERR_MISSING_METADATA,
    ERR_INVALID_METADATA,
    ERR_TOPK_RANGE,
    ERR_SPLIT_IMPOSSIBLE,
    ERR_SITE_KEY_INCONSISTENT,
)


@dataclass(frozen=True)
class ValidationError:
    code: str
    message: str


@dataclass(frozen=True)
class ValidationReport:
    ok: bool
    errors: list[ValidationError]
    background_count: int
    variant_count: int


@dataclass(frozen=True)
class AnalysisConfig:
    top_k: int
    holdout_fraction: float = 0.30
    seed: int = 20261129
    min_kendall_tau_b: float = 0.90
    min_topk_jaccard: float = 0.90
    max_worst_background_regret: float = 0.10


@dataclass
class ScoreMatrix:
    backgrounds: list[str]
    variants: list[str]
    wt_scores: dict[str, float]
    variant_scores: NDArray[np.float64]
    site_keys: dict[str, str]
    model_id: str
    checkpoint_id: str
    score_name: str
    direction: Direction


def _values_equal(left: Any, right: Any) -> bool:
    try:
        equal = left == right
    except Exception:
        return False
    if isinstance(equal, (bool, np.bool_)):
        return bool(equal)
    return False


def _single_metadata_value(metadata: Mapping[str, Any], key: str) -> Any:
    if key not in metadata:
        raise KeyError(key)

    value = metadata[key]
    if isinstance(value, (list, tuple, set, frozenset)):
        distinct: list[Any] = []
        for item in value:
            if not any(_values_equal(item, seen) for seen in distinct):
                distinct.append(item)
        if len(distinct) != 1:
            raise ValueError(f"metadata.{key} contains multiple distinct values")
        value = distinct[0]
    return value


def build_score_matrix(df: pd.DataFrame, metadata: Mapping[str, Any]) -> ScoreMatrix:
    """Build a deterministic ScoreMatrix. Call only after validation passes."""
    model_id = cast(str, _single_metadata_value(metadata, "model_id"))
    checkpoint_id = cast(str, _single_metadata_value(metadata, "checkpoint_id"))
    score_name = cast(str, _single_metadata_value(metadata, "score_name"))
    direction = cast(Direction, _single_metadata_value(metadata, "direction"))

    ordered = df.sort_values(["background_id", "variant_id"], kind="mergesort")
    backgrounds = sorted(ordered["background_id"].unique().tolist())
    variants = sorted(ordered["variant_id"].unique().tolist())

    background_index = {background: i for i, background in enumerate(backgrounds)}
    variant_index = {variant: i for i, variant in enumerate(variants)}

    variant_scores = np.empty((len(backgrounds), len(variants)), dtype=np.float64)
    wt_scores: dict[str, float] = {}
    site_keys: dict[str, str] = {}
    has_site_key = "site_key" in ordered.columns

    for row in ordered.itertuples(index=False):
        background = row.background_id
        variant = row.variant_id

        if background not in wt_scores:
            wt_scores[background] = float(row.wt_score)

        variant_scores[
            background_index[background],
            variant_index[variant],
        ] = float(row.variant_score)

        if has_site_key:
            site_key = row.site_key
            if isinstance(site_key, str) and site_key.strip() and variant not in site_keys:
                site_keys[variant] = site_key

    return ScoreMatrix(
        backgrounds=backgrounds,
        variants=variants,
        wt_scores=wt_scores,
        variant_scores=variant_scores,
        site_keys=site_keys,
        model_id=model_id,
        checkpoint_id=checkpoint_id,
        score_name=score_name,
        direction=direction,
    )

```
END FILE: src/variantcontext/core/schema.py


START FILE: src/variantcontext/core/validate.py
SHA256: e5c38a00c90cf695c0e5be66b34829850593481a1e90c6d8a43889b53ade69b8
```
from __future__ import annotations

import math
import numbers
from collections import defaultdict
from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np
import pandas as pd

from .schema import (
    ERR_BACKGROUND_COUNT,
    ERR_DUPLICATE_PAIR,
    ERR_EMPTY_ID,
    ERR_INVALID_DIRECTION,
    ERR_INVALID_METADATA,
    ERR_MISSING_COLUMN,
    ERR_MISSING_METADATA,
    ERR_MISSING_PAIR,
    ERR_MIXED_MODEL,
    ERR_NON_FINITE,
    ERR_NON_NUMERIC,
    ERR_SITE_KEY_INCONSISTENT,
    ERR_TOPK_RANGE,
    ERR_VARIANT_COUNT,
    ERR_WT_INCONSISTENT,
    MAX_BACKGROUNDS,
    MAX_VARIANTS,
    MIN_BACKGROUNDS,
    MIN_VARIANTS,
    REQUIRED_COLUMNS,
    REQUIRED_METADATA_KEYS,
    VALID_DIRECTIONS,
    WT_SCORE_TOL,
    ValidationError,
    ValidationReport,
)


def _is_valid_id(value: Any) -> bool:
    return isinstance(value, str) and value.strip() != ""


def _is_valid_site_key(value: Any) -> bool:
    return isinstance(value, str) and value.strip() != ""


def _values_equal(left: Any, right: Any) -> bool:
    try:
        equal = left == right
    except Exception:
        return False
    if isinstance(equal, (bool, np.bool_)):
        return bool(equal)
    return False


def _distinct(values: Iterable[Any]) -> list[Any]:
    result: list[Any] = []
    for value in values:
        if not any(_values_equal(value, seen) for seen in result):
            result.append(value)
    return result


def _as_float_if_numeric(value: Any) -> tuple[bool, float]:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        return False, 0.0
    try:
        return True, float(value)
    except OverflowError:
        return True, math.inf
    except (TypeError, ValueError):
        return False, 0.0


def _sample(items: list[str], limit: int = 10) -> str:
    shown = ", ".join(items[:limit])
    if len(items) > limit:
        shown += ", ..."
    return shown


def _resolve_metadata_value(
    metadata: Mapping[str, Any],
    key: str,
    errors: list[ValidationError],
) -> Any:
    if key not in metadata:
        errors.append(
            ValidationError(
                ERR_MISSING_METADATA,
                f"metadata.{key} is required",
            )
        )
        return None

    value = metadata[key]
    if isinstance(value, (list, tuple, set, frozenset)):
        distinct = _distinct(list(value))
        if len(distinct) != 1:
            errors.append(
                ValidationError(
                    ERR_MIXED_MODEL,
                    f"metadata.{key} contains {len(distinct)} distinct values; exactly one is required",
                )
            )
            return None
        value = distinct[0]
    return value


def _validate_metadata(metadata: Any, errors: list[ValidationError]) -> None:
    if not isinstance(metadata, Mapping):
        errors.append(
            ValidationError(ERR_INVALID_METADATA, "metadata must be a mapping")
        )
        return

    for key in REQUIRED_METADATA_KEYS:
        value = _resolve_metadata_value(metadata, key, errors)
        if value is None:
            continue

        if key == "direction":
            if not isinstance(value, str) or value not in VALID_DIRECTIONS:
                errors.append(
                    ValidationError(
                        ERR_INVALID_DIRECTION,
                        "metadata.direction must be one of: "
                        "higher_is_better, lower_is_better",
                    )
                )
        elif not isinstance(value, str) or value.strip() == "":
            errors.append(
                ValidationError(
                    ERR_INVALID_METADATA,
                    f"metadata.{key} must be a non-empty string",
                )
            )


def _validate_top_k(
    metadata: Any,
    variant_count: int,
    errors: list[ValidationError],
) -> None:
    if not isinstance(metadata, Mapping) or "top_k" not in metadata:
        return

    value = metadata["top_k"]
    if isinstance(value, (list, tuple, set, frozenset)):
        distinct = _distinct(list(value))
        if len(distinct) != 1:
            errors.append(
                ValidationError(
                    ERR_TOPK_RANGE,
                    "metadata.top_k must be a single integer in [1, variant_count]",
                )
            )
            return
        value = distinct[0]

    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, numbers.Integral)
        or int(value) < 1
        or int(value) > variant_count
    ):
        errors.append(
            ValidationError(
                ERR_TOPK_RANGE,
                f"metadata.top_k must be an integer in [1, {variant_count}]",
            )
        )


def _check_numeric_column(
    values: Iterable[Any],
    column: str,
    errors: list[ValidationError],
) -> None:
    non_numeric_rows: list[str] = []
    non_finite_rows: list[str] = []

    for position, value in enumerate(values):
        is_numeric, numeric_value = _as_float_if_numeric(value)
        if not is_numeric:
            non_numeric_rows.append(str(position))
        elif not math.isfinite(numeric_value):
            non_finite_rows.append(str(position))

    if non_numeric_rows:
        errors.append(
            ValidationError(
                ERR_NON_NUMERIC,
                f"{column} has non-numeric value(s) at row position(s): "
                f"{_sample(non_numeric_rows)}",
            )
        )
    if non_finite_rows:
        errors.append(
            ValidationError(
                ERR_NON_FINITE,
                f"{column} has NaN or infinite value(s) at row position(s): "
                f"{_sample(non_finite_rows)}",
            )
        )


def validate_score_matrix(
    df: pd.DataFrame,
    metadata: Mapping[str, Any],
) -> ValidationReport:
    """Validate a long-format score matrix and collect all errors."""
    errors: list[ValidationError] = []

    if not isinstance(df, pd.DataFrame):
        errors.append(
            ValidationError(ERR_MISSING_COLUMN, "input must be a pandas DataFrame")
        )
        _validate_metadata(metadata, errors)
        _validate_top_k(metadata, 0, errors)
        return ValidationReport(
            ok=False,
            errors=errors,
            background_count=0,
            variant_count=0,
        )

    missing_columns = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    for column in missing_columns:
        errors.append(
            ValidationError(
                ERR_MISSING_COLUMN,
                f"required column is missing: {column}",
            )
        )

    _validate_metadata(metadata, errors)

    has_background = "background_id" in df.columns
    has_variant = "variant_id" in df.columns
    has_wt_score = "wt_score" in df.columns
    has_variant_score = "variant_score" in df.columns

    background_values: list[Any] = (
        df["background_id"].tolist() if has_background else []
    )
    variant_values: list[Any] = df["variant_id"].tolist() if has_variant else []
    wt_values: list[Any] = df["wt_score"].tolist() if has_wt_score else []
    variant_score_values: list[Any] = (
        df["variant_score"].tolist() if has_variant_score else []
    )

    if has_background:
        invalid_background_rows = [
            str(position)
            for position, value in enumerate(background_values)
            if not _is_valid_id(value)
        ]
        if invalid_background_rows:
            errors.append(
                ValidationError(
                    ERR_EMPTY_ID,
                    "background_id has empty or non-string value(s) at row position(s): "
                    f"{_sample(invalid_background_rows)}",
                )
            )

    if has_variant:
        invalid_variant_rows = [
            str(position)
            for position, value in enumerate(variant_values)
            if not _is_valid_id(value)
        ]
        if invalid_variant_rows:
            errors.append(
                ValidationError(
                    ERR_EMPTY_ID,
                    "variant_id has empty or non-string value(s) at row position(s): "
                    f"{_sample(invalid_variant_rows)}",
                )
            )

    backgrounds: list[str] = []
    variants: list[str] = []
    background_count = 0
    variant_count = 0

    if has_background and has_variant:
        valid_rows = [
            (position, background, variant)
            for position, (background, variant) in enumerate(
                zip(background_values, variant_values)
            )
            if _is_valid_id(background) and _is_valid_id(variant)
        ]
        backgrounds = sorted({background for _, background, _ in valid_rows})
        variants = sorted({variant for _, _, variant in valid_rows})
        background_count = len(backgrounds)
        variant_count = len(variants)

        if background_count < MIN_BACKGROUNDS or background_count > MAX_BACKGROUNDS:
            errors.append(
                ValidationError(
                    ERR_BACKGROUND_COUNT,
                    f"background count must be between {MIN_BACKGROUNDS} and "
                    f"{MAX_BACKGROUNDS}; found {background_count}",
                )
            )
        if variant_count < MIN_VARIANTS or variant_count > MAX_VARIANTS:
            errors.append(
                ValidationError(
                    ERR_VARIANT_COUNT,
                    f"variant count must be between {MIN_VARIANTS} and "
                    f"{MAX_VARIANTS}; found {variant_count}",
                )
            )

    if has_wt_score:
        _check_numeric_column(wt_values, "wt_score", errors)
    if has_variant_score:
        _check_numeric_column(variant_score_values, "variant_score", errors)

    if has_background and has_variant:
        pair_rows: dict[tuple[str, str], list[int]] = defaultdict(list)
        for position, background, variant in valid_rows:
            pair_rows[(background, variant)].append(position)

        duplicate_pairs = sorted(
            (
                f"{background} x {variant}"
                for (background, variant), rows in pair_rows.items()
                if len(rows) > 1
            )
        )
        if duplicate_pairs:
            errors.append(
                ValidationError(
                    ERR_DUPLICATE_PAIR,
                    "duplicate background x variant pair(s): "
                    f"{_sample(duplicate_pairs)}",
                )
            )

        observed_pairs = set(pair_rows)
        missing_count = 0
        missing_examples: list[str] = []
        for background in backgrounds:
            for variant in variants:
                if (background, variant) not in observed_pairs:
                    missing_count += 1
                    if len(missing_examples) < 10:
                        missing_examples.append(f"{background} x {variant}")

        if missing_count:
            expected_count = background_count * variant_count
            errors.append(
                ValidationError(
                    ERR_MISSING_PAIR,
                    f"matrix is incomplete: {missing_count} of {expected_count} "
                    "background x variant pair(s) are missing; "
                    f"examples: {_sample(missing_examples)}",
                )
            )

    if has_background and has_wt_score:
        wt_by_background: dict[str, list[float]] = defaultdict(list)
        for position, background in enumerate(background_values):
            if not _is_valid_id(background):
                continue
            is_numeric, numeric_value = _as_float_if_numeric(wt_values[position])
            if is_numeric and math.isfinite(numeric_value):
                wt_by_background[background].append(numeric_value)

        inconsistent: list[str] = []
        for background in sorted(wt_by_background):
            values = wt_by_background[background]
            if len(values) < 2:
                continue
            spread = max(values) - min(values)
            if spread > WT_SCORE_TOL:
                inconsistent.append(f"{background} (spread={spread:.3e})")

        if inconsistent:
            errors.append(
                ValidationError(
                    ERR_WT_INCONSISTENT,
                    "wt_score is not identical within background(s) within "
                    f"abs tolerance {WT_SCORE_TOL}: {_sample(inconsistent)}",
                )
            )

    if "site_key" in df.columns:
        site_values = df["site_key"].tolist()
        invalid_site_rows = [
            str(position)
            for position, value in enumerate(site_values)
            if not _is_valid_site_key(value)
        ]
        if invalid_site_rows:
            errors.append(
                ValidationError(
                    ERR_SITE_KEY_INCONSISTENT,
                    "site_key has blank, NaN, or non-string value(s) at row position(s): "
                    f"{_sample(invalid_site_rows)}",
                )
            )

        if has_background and has_variant:
            site_by_variant: dict[str, list[str]] = defaultdict(list)
            for position, _background, variant in valid_rows:
                if position >= len(site_values):
                    continue
                value = site_values[position]
                if not _is_valid_site_key(value):
                    continue
                site_by_variant[variant].append(value)

            inconsistent_site_variants = sorted(
                variant
                for variant, values in site_by_variant.items()
                if len(_distinct(values)) > 1
            )
            if inconsistent_site_variants:
                errors.append(
                    ValidationError(
                        ERR_SITE_KEY_INCONSISTENT,
                        "site_key is inconsistent across backgrounds for "
                        f"variant_id(s): {_sample(inconsistent_site_variants)}",
                    )
                )

    _validate_top_k(metadata, variant_count, errors)

    return ValidationReport(
        ok=not errors,
        errors=errors,
        background_count=background_count,
        variant_count=variant_count,
    )

```
END FILE: src/variantcontext/core/validate.py
