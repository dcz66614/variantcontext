from __future__ import annotations

import hashlib
import sys
from io import BytesIO
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from variantcontext.core.evaluate import run_analysis  # noqa: E402
from variantcontext.core.schema import AnalysisConfig, ERR_EMPTY_ID  # noqa: E402
from variantcontext.core.validate import validate_score_matrix  # noqa: E402
from variantcontext.io.csv_io import canonical_csv_bytes, input_sha256, read_score_csv  # noqa: E402


def _stable_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "background_id": ["b2", "b1", "b2", "b1"],
            "variant_id": ["v2", "v1", "v1", "v2"],
            "score": [0.8, 0.9, 0.7, 0.6],
        }
    )


def _metadata() -> dict:
    return {
        "model_id": "synthetic-model-A",
        "checkpoint_id": "ckpt-1",
        "score_name": "fitness_delta",
        "direction": "higher_is_better",
    }


def test_read_score_csv_roundtrip_preserves_ids_and_values():
    df = _stable_frame()
    buf = BytesIO()
    df.to_csv(buf, index=False)
    buf.seek(0)

    out = read_score_csv(buf)

    assert list(out.columns) == list(df.columns)
    assert len(out) == len(df)
    assert out["background_id"].dtype == object
    assert out["variant_id"].dtype == object
    assert out["background_id"].tolist() == df["background_id"].tolist()
    assert out["variant_id"].tolist() == df["variant_id"].tolist()
    assert out["score"].tolist() == pytest.approx(df["score"].tolist())


def test_canonical_bytes_and_sha256_stable_across_row_shuffle():
    df = _stable_frame()
    shuffled = df.sample(frac=1.0, random_state=7).reset_index(drop=True)

    c1 = canonical_csv_bytes(df)
    c2 = canonical_csv_bytes(shuffled)
    assert c1 == c2

    assert input_sha256(df) == input_sha256(shuffled)
    assert input_sha256(df) == hashlib.sha256(c1).hexdigest()


def test_read_score_csv_accepts_bytes_and_path(tmp_path: Path):
    df = _stable_frame()
    path = tmp_path / "scores.csv"
    df.to_csv(path, index=False)

    assert read_score_csv(path).shape == df.shape
    assert read_score_csv(path.read_bytes()).shape == df.shape


@pytest.mark.parametrize("blank_column", ["background_id", "variant_id"])
def test_read_score_csv_blank_id_raises_err_empty_id(blank_column: str):
    """Blank ID cells must reach the validator as missing, not as "nan"."""
    rows = ["background_id,variant_id,wt_score,variant_score"]
    for background in ("B01", "B02", "B03"):
        for index in range(1, 41):
            variant = f"V{index:03d}"
            bg_cell = "" if (blank_column == "background_id" and index == 1) else background
            var_cell = "" if (blank_column == "variant_id" and index == 1) else variant
            rows.append(f"{bg_cell},{var_cell},0.0,{index / 100.0}")
    csv_bytes = ("\n".join(rows) + "\n").encode("utf-8")

    df = read_score_csv(csv_bytes)

    # The blank cell is preserved as missing, never coerced to "nan".
    assert "nan" not in set(df[blank_column].dropna().astype(str))
    assert df[blank_column].isna().any()

    report = validate_score_matrix(df, _metadata())
    assert report.ok is False
    assert ERR_EMPTY_ID in [error.code for error in report.errors]

    result = run_analysis(df, _metadata(), AnalysisConfig(top_k=5))
    assert result.status == "INVALID_INPUT"
    assert ERR_EMPTY_ID in [error.code for error in result.validation.errors]
