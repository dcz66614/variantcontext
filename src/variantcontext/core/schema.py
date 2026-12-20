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
