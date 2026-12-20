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
