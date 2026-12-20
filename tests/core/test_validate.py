from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from variantcontext.core.schema import (
    ERR_BACKGROUND_COUNT,
    ERR_DUPLICATE_PAIR,
    ERR_EMPTY_ID,
    ERR_MISSING_COLUMN,
    ERR_MISSING_PAIR,
    ERR_MIXED_MODEL,
    ERR_NON_FINITE,
    ERR_SITE_KEY_INCONSISTENT,
    ERR_VARIANT_COUNT,
    ERR_WT_INCONSISTENT,
    ValidationReport,
)
from variantcontext.core.validate import validate_score_matrix


BASE_METADATA: dict[str, Any] = {
    "model_id": "model-a",
    "checkpoint_id": "checkpoint-001",
    "score_name": "existing_score_v1",
    "direction": "higher_is_better",
}


def make_matrix(backgrounds: int = 3, variants: int = 40) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for background_index in range(backgrounds):
        background_id = f"bg_{background_index:02d}"
        wt_score = 1.0 + background_index * 0.25
        for variant_index in range(variants):
            variant_id = f"var_{variant_index:03d}"
            rows.append(
                {
                    "background_id": background_id,
                    "variant_id": variant_id,
                    "wt_score": wt_score,
                    "variant_score": wt_score + (variant_index % 7) * 0.01,
                    "site_key": f"site_{variant_index:03d}",
                }
            )
    return pd.DataFrame(rows)


def assert_has_error(report: ValidationReport, code: str) -> None:
    assert report.ok is False
    assert code in [error.code for error in report.errors]


def test_valid_matrix_passes() -> None:
    report = validate_score_matrix(make_matrix(), BASE_METADATA.copy())

    assert report.ok is True
    assert report.errors == []
    assert report.background_count == 3
    assert report.variant_count == 40


def test_duplicate_pair_has_specific_error() -> None:
    df = make_matrix()
    duplicated = pd.concat([df, df.iloc[[0]].copy()], ignore_index=True)

    report = validate_score_matrix(duplicated, BASE_METADATA.copy())

    assert_has_error(report, ERR_DUPLICATE_PAIR)


def test_missing_pair_has_specific_error() -> None:
    df = make_matrix().drop(index=0).reset_index(drop=True)

    report = validate_score_matrix(df, BASE_METADATA.copy())

    assert_has_error(report, ERR_MISSING_PAIR)


def test_wt_inconsistent_has_specific_error() -> None:
    df = make_matrix()
    mask = (df["background_id"] == "bg_00") & (df["variant_id"] == "var_000")
    df.loc[mask, "wt_score"] = df.loc[mask, "wt_score"].iloc[0] + 1.0

    report = validate_score_matrix(df, BASE_METADATA.copy())

    assert_has_error(report, ERR_WT_INCONSISTENT)


def test_nan_score_has_specific_error() -> None:
    df = make_matrix()
    df.loc[0, "variant_score"] = np.nan

    report = validate_score_matrix(df, BASE_METADATA.copy())

    assert_has_error(report, ERR_NON_FINITE)


def test_inf_score_has_specific_error() -> None:
    df = make_matrix()
    df.loc[0, "variant_score"] = np.inf

    report = validate_score_matrix(df, BASE_METADATA.copy())

    assert_has_error(report, ERR_NON_FINITE)


def test_two_backgrounds_has_specific_error() -> None:
    df = make_matrix(backgrounds=2, variants=40)

    report = validate_score_matrix(df, BASE_METADATA.copy())

    assert_has_error(report, ERR_BACKGROUND_COUNT)


def test_39_variants_has_specific_error() -> None:
    df = make_matrix(backgrounds=3, variants=39)

    report = validate_score_matrix(df, BASE_METADATA.copy())

    assert_has_error(report, ERR_VARIANT_COUNT)


def test_mixed_model_has_specific_error() -> None:
    metadata = {**BASE_METADATA, "model_id": ["model-a", "model-b"]}

    report = validate_score_matrix(make_matrix(), metadata)

    assert_has_error(report, ERR_MIXED_MODEL)


def test_empty_variant_id_has_specific_error() -> None:
    df = make_matrix()
    df.loc[0, "variant_id"] = ""

    report = validate_score_matrix(df, BASE_METADATA.copy())

    assert_has_error(report, ERR_EMPTY_ID)


def test_missing_column_has_specific_error() -> None:
    df = make_matrix().drop(columns=["wt_score"])

    report = validate_score_matrix(df, BASE_METADATA.copy())

    assert_has_error(report, ERR_MISSING_COLUMN)


def test_inconsistent_site_key_has_specific_error() -> None:
    df = make_matrix()
    mask = (df["background_id"] == "bg_01") & (df["variant_id"] == "var_000")
    df.loc[mask, "site_key"] = "site_other"

    report = validate_score_matrix(df, BASE_METADATA.copy())

    assert_has_error(report, ERR_SITE_KEY_INCONSISTENT)


def test_blank_site_key_has_specific_error() -> None:
    df = make_matrix()
    df.loc[0, "site_key"] = "   "

    report = validate_score_matrix(df, BASE_METADATA.copy())

    assert_has_error(report, ERR_SITE_KEY_INCONSISTENT)


def test_absent_site_key_column_is_allowed() -> None:
    df = make_matrix().drop(columns=["site_key"])

    report = validate_score_matrix(df, BASE_METADATA.copy())

    assert report.ok is True
    assert report.errors == []
