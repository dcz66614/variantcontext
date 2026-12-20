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
