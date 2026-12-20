from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import Any

import pandas as pd


ID_COLUMNS = ("background_id", "variant_id")


def _as_dataframe(source: Any) -> pd.DataFrame:
    """Read a CSV from a path, bytes, or a file-like object into a DataFrame."""
    if isinstance(source, (str, Path)):
        return pd.read_csv(source)

    if isinstance(source, (bytes, bytearray, memoryview)):
        return pd.read_csv(io.BytesIO(bytes(source)))

    if hasattr(source, "getvalue"):
        try:
            raw = source.getvalue()
        except Exception:
            raw = None
        if isinstance(raw, (bytes, bytearray, memoryview)):
            return pd.read_csv(io.BytesIO(bytes(raw)))
        if isinstance(raw, str):
            return pd.read_csv(io.StringIO(raw))

    if hasattr(source, "read"):
        try:
            return pd.read_csv(source)
        except Exception:
            try:
                raw = source.read()
            except Exception as exc:
                raise ValueError("Cannot read file-like CSV source") from exc
            if isinstance(raw, (bytes, bytearray, memoryview)):
                return pd.read_csv(io.BytesIO(bytes(raw)))
            if isinstance(raw, str):
                return pd.read_csv(io.StringIO(raw))
            raise ValueError("file-like .read() did not return bytes or str")

    raise ValueError("read_score_csv expects a path, bytes, or file-like CSV source")


def _id_cell(value: Any) -> Any:
    """ID cell as str, preserving blanks/missing as None for the validator."""
    try:
        missing = bool(pd.isna(value))
    except (TypeError, ValueError):
        missing = False
    if missing:
        return None
    return str(value)


def read_score_csv(source: Any) -> pd.DataFrame:
    """Read variant-score CSV while preserving ID columns as strings.

    Scores are intentionally left to pandas inference; the validator owns numeric
    and schema checks. Blank or missing ID cells stay missing (None) so the
    validator can reject them with ERR_EMPTY_ID instead of seeing the literal
    string "nan".
    """
    df = _as_dataframe(source)

    for col in ID_COLUMNS:
        if col in df.columns:
            df[col] = df[col].apply(_id_cell)

    return df


def infer_score_column(df: pd.DataFrame, metadata: dict | None = None) -> str | None:
    """Best-effort score column inference for UI convenience only."""
    if metadata and isinstance(metadata, dict):
        name = metadata.get("score_name")
        if isinstance(name, str) and name in df.columns:
            return name

    for candidate in ("score", "value", "score_value", "percentile"):
        if candidate in df.columns:
            return candidate

    for col in df.columns:
        if col in ID_COLUMNS:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            return col

    return None


def _preferred_columns(df: pd.DataFrame, metadata: dict | None = None) -> list[str]:
    preferred: list[str] = []
    for col in ID_COLUMNS:
        if col in df.columns:
            preferred.append(col)

    score_col = infer_score_column(df, metadata)
    if score_col and score_col in df.columns and score_col not in preferred:
        preferred.append(score_col)

    for col in df.columns:
        if col not in preferred:
            preferred.append(col)

    return preferred


def _canonicalize(df: pd.DataFrame, metadata: dict | None = None) -> pd.DataFrame:
    columns = [col for col in _preferred_columns(df, metadata) if col in df.columns]
    out = df.reindex(columns=columns).copy()

    sort_cols = [col for col in ID_COLUMNS if col in out.columns]
    if sort_cols:
        out = out.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)
    else:
        out = out.reset_index(drop=True)

    return out


def canonical_csv_bytes(df: pd.DataFrame, metadata: dict | None = None) -> bytes:
    """Return deterministic CSV bytes sorted by background_id then variant_id."""
    out = _canonicalize(df, metadata)
    return out.to_csv(index=False).encode("utf-8")


def input_sha256(df: pd.DataFrame, metadata: dict | None = None) -> str:
    """Stable content hash over the canonical CSV representation."""
    return hashlib.sha256(canonical_csv_bytes(df, metadata)).hexdigest()
