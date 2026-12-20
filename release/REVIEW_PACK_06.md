# REVIEW_PACK_06 — P055 VariantContext RC2 (commit 402171c967b43bb1e191f5077be813552590c222)


START FILE: src/variantcontext/core/witnesses.py
SHA256: f1f8ffd9e5fb74de722ea5a82756a47fd97bb84b3deb78263b4963f868bf350d
```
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

```
END FILE: src/variantcontext/core/witnesses.py


START FILE: src/variantcontext/io/__init__.py
SHA256: 22f0a4e88b9d8f507d381d3299d8b97b3523d3253f37202bc9e1e9126671c7be
```
"""I/O package skeleton for VariantContext."""

```
END FILE: src/variantcontext/io/__init__.py


START FILE: src/variantcontext/io/csv_io.py
SHA256: 8131f219721eaedbf7df2c5de57889d4f08c9a4de774f58ef994564d8b04cd9d
```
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

```
END FILE: src/variantcontext/io/csv_io.py


START FILE: src/variantcontext/report/__init__.py
SHA256: f15d3189de7470f877825741ea27bfa866028fe80e149482d0e929564a06e0be
```
"""Report package skeleton for VariantContext."""

```
END FILE: src/variantcontext/report/__init__.py


START FILE: src/variantcontext/report/export.py
SHA256: e65609fac046b11ddfee70455bdba4e8537d31b80a24ee10a265db5eccabd1b9
```
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import numbers
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from variantcontext.core.metrics import variant_metrics

if TYPE_CHECKING:  # pragma: no cover - typing only
    from variantcontext.core.evaluate import AnalysisResult
    from variantcontext.core.rank import RankMatrix


SCHEMA_ID = "variantcontext.report/v1"

DISCLAIMER = (
    "This report analyzes existing variant scores only. It does not predict variant "
    "effects, train or apply pVEP-style maps, or model epistasis. All exports are "
    "recomputable from the exported data and configuration."
)

METRIC_KEYS = ("kendall_tau_b", "topk_jaccard", "worst_background_regret")
THRESHOLD_KEYS = (
    "min_kendall_tau_b",
    "min_topk_jaccard",
    "max_worst_background_regret",
)
WITNESS_KEYS = (
    "variant_id",
    "background_id",
    "kind",
    "full_percentile",
    "panel_percentile",
    "delta",
    "in_full_topk",
    "in_panel_topk",
)
REQUIRED_REPORT_KEYS = (
    "schema",
    "status",
    "input_sha256",
    "model_id",
    "score_name",
    "background_count",
    "variant_count",
    "selected_panel",
    "panel_size",
    "train",
    "holdout",
    "thresholds",
    "checkpoint_id",
    "direction",
    "top_k",
    "seed",
    "holdout_fraction",
    "witnesses",
    "validation_errors",
    "generated_from",
    "disclaimer",
)

_METRIC_ALIASES = {
    "kendall_tau_b": ("kendall_tau_b", "tau_b", "tau"),
    "topk_jaccard": ("topk_jaccard", "jaccard"),
    "worst_background_regret": ("worst_background_regret", "regret"),
}


@dataclass
class ExportManifest:
    files: Dict[str, str]
    output_dir: str


def _get(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _is_missing_scalar(value: Any) -> bool:
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def round10(value: Any) -> float:
    """Round scalar numeric values to the canonical 10-decimal representation."""
    if value is None or _is_missing_scalar(value):
        return 0.0
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(number):
        return 0.0
    rounded = round(number, 10)
    return 0.0 if rounded == 0 else rounded


def canonicalize(value: Any) -> Any:
    """Convert numpy/pandas values into stable JSON-serializable values."""
    if value is None:
        return None
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, (str, bool, np.bool_)):
        return value
    if isinstance(value, np.ndarray):
        return [canonicalize(item) for item in value.tolist()]
    if _is_missing_scalar(value):
        return None
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        number = float(value)
        if not math.isfinite(number):
            return None
        rounded = round(number, 10)
        return 0.0 if rounded == 0 else rounded
    if isinstance(value, Mapping):
        return {str(key): canonicalize(item) for key, item in value.items()}
    if isinstance(value, (set, frozenset)):
        return [
            canonicalize(item)
            for item in sorted(value, key=lambda candidate: str(candidate))
        ]
    if isinstance(value, (list, tuple)):
        return [canonicalize(item) for item in value]
    return str(value)


def _status_string(status: Any) -> str:
    raw = getattr(status, "value", status)
    text = str(raw)
    if text.startswith("Status."):
        text = text.split(".", 1)[1]
    return text


def _as_sequence(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, (str, bytes)):
        return [value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Mapping):
        return [value]
    try:
        return list(value)
    except TypeError:
        return [value]


def _metric_or_none(value: Any) -> Optional[float]:
    """Canonical metric value, or None when the metric was not evaluated."""
    if value is None or _is_missing_scalar(value):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    rounded = round(number, 10)
    return 0.0 if rounded == 0 else rounded


def _metrics_dict(value: Any) -> Dict[str, Optional[float]]:
    result: Dict[str, Optional[float]] = {}
    for canonical_key, aliases in _METRIC_ALIASES.items():
        raw: Any = None
        for alias in aliases:
            candidate = _get(value, alias, None)
            if candidate is not None:
                raw = candidate
                break
        result[canonical_key] = _metric_or_none(raw)
    return result


def _thresholds_dict(result: Any) -> Dict[str, float]:
    config_snapshot = _get(result, "config_snapshot", {}) or {}
    defaults = {
        "min_kendall_tau_b": 0.0,
        "min_topk_jaccard": 0.0,
        "max_worst_background_regret": 1.0,
    }
    return {
        key: round10(_get(config_snapshot, key, defaults[key]))
        for key in THRESHOLD_KEYS
    }


def _validation_errors(validation: Any) -> List[Dict[str, str]]:
    if validation is None:
        return []
    # ValidationReport dataclass (and duck-typed equivalents) carries the
    # structured errors on .errors; unwrap it before serializing.
    if hasattr(validation, "errors"):
        validation = getattr(validation, "errors") or []
    elif isinstance(validation, Mapping) and "errors" in validation:
        validation = validation.get("errors") or []
    errors: List[Dict[str, str]] = []
    for item in _as_sequence(validation):
        if isinstance(item, Mapping):
            code = item.get("code", "VALIDATION_ERROR")
            message = item.get("message", str(item))
        else:
            code = getattr(item, "code", "VALIDATION_ERROR")
            message = getattr(item, "message", str(item))
        errors.append({"code": str(code), "message": str(message)})
    return errors


def _witnesses(witnesses: Any) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for witness in _as_sequence(witnesses):
        row: Dict[str, Any] = {}
        for key in WITNESS_KEYS:
            row[key] = canonicalize(_get(witness, key, None))
        rows.append(row)
    return rows


def build_report_dict(result: "AnalysisResult", metadata: dict) -> dict:
    """Build the canonical report dictionary for schema variantcontext.report/v1."""
    metadata = metadata or {}
    config_snapshot = _get(result, "config_snapshot", {}) or {}

    model_id = _get(metadata, "model_id", _get(config_snapshot, "model_id", "unknown"))
    score_name = _get(
        metadata, "score_name", _get(config_snapshot, "score_name", "unknown")
    )
    checkpoint_id = _get(
        metadata, "checkpoint_id", _get(config_snapshot, "checkpoint_id", "")
    )
    direction = _get(metadata, "direction", _get(config_snapshot, "direction", "higher"))

    selected_panel = canonicalize(_as_sequence(_get(result, "panel", [])))
    if not isinstance(selected_panel, list):
        selected_panel = [selected_panel]

    report = {
        "schema": SCHEMA_ID,
        "status": _status_string(_get(result, "status", "UNKNOWN")),
        "input_sha256": str(_get(result, "input_sha256", "") or ""),
        "model_id": str(model_id),
        "score_name": str(score_name),
        "background_count": int(_get(result, "background_count", 0) or 0),
        "variant_count": int(_get(result, "variant_count", 0) or 0),
        "selected_panel": selected_panel,
        "panel_size": len(selected_panel),
        "train": _metrics_dict(_get(result, "train_metrics", {})),
        "holdout": _metrics_dict(_get(result, "holdout_metrics", {})),
        "thresholds": _thresholds_dict(result),
        "checkpoint_id": str(checkpoint_id or ""),
        "direction": str(direction),
        "top_k": int(
            _get(config_snapshot, "top_k", _get(metadata, "top_k", 10)) or 10
        ),
        "seed": int(_get(config_snapshot, "seed", _get(metadata, "seed", 0)) or 0),
        "holdout_fraction": round10(
            _get(
                config_snapshot,
                "holdout_fraction",
                _get(metadata, "holdout_fraction", 0.2),
            )
        ),
        "witnesses": _witnesses(_get(result, "witnesses", [])),
        "validation_errors": _validation_errors(_get(result, "validation", [])),
        "generated_from": (
            "synthetic"
            if str(model_id).lower().startswith("synthetic")
            else "user_input"
        ),
        "disclaimer": DISCLAIMER,
    }
    return canonicalize(report)


def report_json_bytes(result: "AnalysisResult", metadata: dict) -> bytes:
    """Canonical JSON bytes: sorted keys, fixed indentation, no timestamps."""
    payload = build_report_dict(result, metadata)
    text = json.dumps(
        payload,
        sort_keys=True,
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
    )
    return text.encode("utf-8")


def _canonical_csv_cell(value: Any) -> Any:
    if _is_missing_scalar(value):
        return ""
    canonical = canonicalize(value)
    if isinstance(canonical, float) and canonical.is_integer():
        return int(canonical)
    return canonical


def variant_metrics_csv_bytes(
    rank_matrix: "RankMatrix", config: Any
) -> bytes:
    """Export per-variant metrics as deterministic CSV bytes."""
    if rank_matrix is None:
        return b""

    top_k = int(_get(config, "top_k", 10) or 10)
    metrics = variant_metrics(rank_matrix, top_k)
    if not isinstance(metrics, pd.DataFrame):
        metrics = pd.DataFrame(metrics)

    metrics = metrics.copy()
    if "variant_id" not in metrics.columns:
        variants = _as_sequence(_get(rank_matrix, "variants", []))
        if len(variants) == len(metrics):
            metrics.insert(0, "variant_id", list(variants))

    canonical_rows = {
        column: [_canonical_csv_cell(value) for value in metrics[column].tolist()]
        for column in metrics.columns
    }
    frame = pd.DataFrame(canonical_rows, columns=list(metrics.columns))
    buffer = io.StringIO(newline="")
    frame.to_csv(buffer, index=False, lineterminator="\n")
    return buffer.getvalue().encode("utf-8")


def _id_key(value: Any) -> Any:
    canonical = canonicalize(value)
    try:
        hash(canonical)
    except TypeError:
        return json.dumps(canonical, sort_keys=True, ensure_ascii=False)
    return canonical


def panel_csv_bytes(
    result: "AnalysisResult", backgrounds: Optional[Sequence[Any]] = None
) -> bytes:
    """Export one row per background with an in_panel flag."""
    if backgrounds is not None:
        background_ids = _as_sequence(backgrounds)
    else:
        background_ids = _get(result, "background_ids", None)
        if background_ids is None:
            background_count = int(_get(result, "background_count", 0) or 0)
            background_ids = list(range(background_count))
        else:
            background_ids = _as_sequence(background_ids)

    panel = _as_sequence(_get(result, "panel", []))
    panel_keys = {_id_key(item) for item in panel}

    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["background_id", "in_panel"])
    for background_id in background_ids:
        writer.writerow(
            [
                canonicalize(background_id),
                "true" if _id_key(background_id) in panel_keys else "false",
            ]
        )
    return buffer.getvalue().encode("utf-8")


def report_markdown(result: "AnalysisResult", metadata: dict) -> str:
    """Human-readable report with metrics, witnesses, methods note, disclaimer."""
    report = build_report_dict(result, metadata)

    def fmt(value: Any) -> str:
        if value is None:
            return "n/a"
        if isinstance(value, bool):
            return "true" if value else "false"
        return str(value)

    lines: List[str] = [
        "# VariantContext report",
        "",
        f"- Schema: `{report['schema']}`",
        f"- Status: **{report['status']}**",
        f"- Input SHA-256: `{report['input_sha256']}`",
        f"- Model: `{report['model_id']}`",
        f"- Score: `{report['score_name']}`",
        f"- Checkpoint: `{report['checkpoint_id']}`",
        f"- Direction: `{report['direction']}`",
        f"- Selected panel: `{fmt(report['selected_panel'])}`",
        f"- Panel size: {report['panel_size']}",
        f"- Backgrounds: {report['background_count']}",
        f"- Variants: {report['variant_count']}",
        f"- Top-K: {report['top_k']}",
        f"- Seed: {report['seed']}",
        f"- Holdout fraction: {report['holdout_fraction']}",
        f"- Generated from: `{report['generated_from']}`",
        f"- Synthetic data label: **{'yes' if report['generated_from'] == 'synthetic' else 'no'}**",
        "",
        "## Metrics versus thresholds",
        "",
        "| split | kendall_tau_b | topk_jaccard | worst_background_regret |",
        "| --- | ---: | ---: | ---: |",
        (
            "| train "
            f"| {fmt(report['train']['kendall_tau_b'])} "
            f"| {fmt(report['train']['topk_jaccard'])} "
            f"| {fmt(report['train']['worst_background_regret'])} |"
        ),
        (
            "| holdout "
            f"| {fmt(report['holdout']['kendall_tau_b'])} "
            f"| {fmt(report['holdout']['topk_jaccard'])} "
            f"| {fmt(report['holdout']['worst_background_regret'])} |"
        ),
        (
            "| threshold "
            f"| >= {fmt(report['thresholds']['min_kendall_tau_b'])} "
            f"| >= {fmt(report['thresholds']['min_topk_jaccard'])} "
            f"| <= {fmt(report['thresholds']['max_worst_background_regret'])} |"
        ),
        "",
        "## Witness summary",
        "",
        f"- Witness count: {len(report['witnesses'])}",
    ]

    kind_counts: Dict[str, int] = {}
    for witness in report["witnesses"]:
        kind = fmt(witness.get("kind"))
        kind_counts[kind] = kind_counts.get(kind, 0) + 1
    if kind_counts:
        lines.append(
            "- Witness kinds: "
            + ", ".join(f"{kind}={count}" for kind, count in sorted(kind_counts.items()))
        )
        for index, witness in enumerate(report["witnesses"][:20], start=1):
            lines.append(
                f"  - {index}. {fmt(witness.get('kind'))}: "
                f"{fmt(witness.get('variant_id'))} on "
                f"{fmt(witness.get('background_id'))}, "
                f"delta={fmt(witness.get('delta'))}"
            )
        if len(report["witnesses"]) > 20:
            lines.append(f"  - ... {len(report['witnesses']) - 20} more witness(es)")
    else:
        lines.append("- No witness records were produced.")

    if report["validation_errors"]:
        lines.extend(["", "## Validation errors", ""])
        for error in report["validation_errors"]:
            lines.append(f"- `{error['code']}`: {error['message']}")

    lines.extend(
        [
            "",
            "## Methods note",
            "",
            "This report ranks only pre-existing variant scores across backgrounds. "
            "The panel frontier is computed by enumerating background subsets and "
            "reusing panel metrics on train ranks. No prediction, pVEP-style map, "
            "or epistasis model is involved.",
            "",
            "## Disclaimer",
            "",
            report["disclaimer"],
            "",
        ]
    )
    if report["generated_from"] == "synthetic":
        lines.extend(
            [
                "Data provenance: synthetic. Example results are synthetic data and "
                "must not be interpreted as biological or clinical evidence.",
                "",
            ]
        )
    return "\n".join(lines)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def export_report(
    result: "AnalysisResult",
    metadata: dict,
    rank_matrix: "RankMatrix",
    config: Any,
    output_dir: Any,
) -> ExportManifest:
    """Write all report artifacts and return their SHA-256 manifest."""
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)

    exported_backgrounds = list(_as_sequence(_get(rank_matrix, "backgrounds", [])))
    artifacts = {
        "panel.json": report_json_bytes(result, metadata),
        "variant_metrics.csv": variant_metrics_csv_bytes(rank_matrix, config),
        "panel.csv": panel_csv_bytes(result, backgrounds=exported_backgrounds),
        "report.md": report_markdown(result, metadata).encode("utf-8"),
    }

    files: Dict[str, str] = {}
    for name, data in artifacts.items():
        (target / name).write_bytes(data)
        files[name] = _sha256(data)

    return ExportManifest(files=files, output_dir=str(target))


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float, np.integer, np.floating))
        and not isinstance(value, (bool, np.bool_))
        and math.isfinite(float(value))
    )


def validate_report_dict(d: Any) -> List[str]:
    """Validate report structure and PANEL_STABLE threshold consistency."""
    errors: List[str] = []
    if not isinstance(d, Mapping):
        return ["report must be a mapping"]

    for key in REQUIRED_REPORT_KEYS:
        if key not in d:
            errors.append(f"missing required key: {key}")

    for key in d:
        if "timestamp" in str(key).lower():
            errors.append(f"timestamp fields are forbidden: {key}")

    if d.get("schema") != SCHEMA_ID:
        errors.append(f"schema must be {SCHEMA_ID}")

    for key in (
        "status",
        "input_sha256",
        "model_id",
        "score_name",
        "checkpoint_id",
        "direction",
        "generated_from",
        "disclaimer",
    ):
        if key in d and not isinstance(d.get(key), str):
            errors.append(f"{key} must be a string")

    for key in ("background_count", "variant_count", "panel_size", "top_k", "seed"):
        if key in d and not isinstance(d.get(key), (int, np.integer)):
            errors.append(f"{key} must be an integer")

    if "holdout_fraction" in d and not _is_number(d.get("holdout_fraction")):
        errors.append("holdout_fraction must be a number")

    selected_panel = d.get("selected_panel")
    if "selected_panel" in d and not isinstance(selected_panel, list):
        errors.append("selected_panel must be a list")
    if isinstance(selected_panel, list) and d.get("panel_size") != len(selected_panel):
        errors.append("panel_size must equal len(selected_panel)")

    for section in ("train", "holdout", "thresholds"):
        value = d.get(section)
        if section in d and not isinstance(value, Mapping):
            errors.append(f"{section} must be a mapping")
            continue
        keys = METRIC_KEYS if section != "thresholds" else THRESHOLD_KEYS
        for key in keys:
            if key not in value:
                errors.append(f"{section}.{key} is required")
            elif section == "thresholds":
                if not _is_number(value[key]):
                    errors.append(f"{section}.{key} must be a number")
            elif value[key] is not None and not _is_number(value[key]):
                # Unevaluated train/holdout metrics serialize as null.
                errors.append(f"{section}.{key} must be a number or null")

    witnesses = d.get("witnesses")
    if "witnesses" in d and not isinstance(witnesses, list):
        errors.append("witnesses must be a list")
    if isinstance(witnesses, list):
        for index, witness in enumerate(witnesses):
            if not isinstance(witness, Mapping):
                errors.append(f"witnesses[{index}] must be a mapping")
                continue
            for key in WITNESS_KEYS:
                if key not in witness:
                    errors.append(f"witnesses[{index}].{key} is required")

    validation_errors = d.get("validation_errors")
    if "validation_errors" in d and not isinstance(validation_errors, list):
        errors.append("validation_errors must be a list")
    if isinstance(validation_errors, list):
        for index, item in enumerate(validation_errors):
            if not isinstance(item, Mapping):
                errors.append(f"validation_errors[{index}] must be a mapping")
                continue
            for key in ("code", "message"):
                if key not in item or not isinstance(item[key], str):
                    errors.append(f"validation_errors[{index}].{key} must be a string")

    if "generated_from" in d and d.get("generated_from") not in {
        "synthetic",
        "user_input",
    }:
        errors.append("generated_from must be synthetic or user_input")

    if _status_string(d.get("status")) == "PANEL_STABLE":
        holdout = d.get("holdout")
        thresholds = d.get("thresholds")
        if isinstance(holdout, Mapping) and isinstance(thresholds, Mapping):
            checks = (
                ("kendall_tau_b", "min_kendall_tau_b", "gte"),
                ("topk_jaccard", "min_topk_jaccard", "gte"),
                ("worst_background_regret", "max_worst_background_regret", "lte"),
            )
            for metric_key, threshold_key, direction in checks:
                metric = holdout.get(metric_key)
                threshold = thresholds.get(threshold_key)
                if not _is_number(metric) or not _is_number(threshold):
                    continue
                metric_value = round10(metric)
                threshold_value = round10(threshold)
                if direction == "gte" and metric_value < threshold_value:
                    errors.append(
                        f"PANEL_STABLE requires holdout.{metric_key} "
                        f">= {threshold_value}"
                    )
                if direction == "lte" and metric_value > threshold_value:
                    errors.append(
                        f"PANEL_STABLE requires holdout.{metric_key} "
                        f"<= {threshold_value}"
                    )

    return errors

```
END FILE: src/variantcontext/report/export.py


START FILE: src/variantcontext/synthetic/__init__.py
SHA256: 9d8779b4bdf0cd5b9c1a8dff2e0a1d4b4e4397500db9e14f56b77a7002092673
```
"""Synthetic package skeleton for VariantContext."""

```
END FILE: src/variantcontext/synthetic/__init__.py


START FILE: src/variantcontext/synthetic/generator.py
SHA256: f1e408dd1e3821025d7902119bac7df6ba27ab65655c8e47c4a4e9918df3268a
```
import math
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 20261129
BACKGROUND_IDS = [f"B{i:02d}" for i in range(1, 9)]
VARIANT_IDS = [f"V{i:03d}" for i in range(1, 101)]
SITE_KEYS = [f"S{i:02d}" for i in range(1, 21)]  # 5 variants per site


def _site_map():
    # site_key S01..S20, 5 variants per site (V001..V005 -> S01, etc.)
    return {vid: SITE_KEYS[i // 5] for i, vid in enumerate(VARIANT_IDS)}


def _base_quality(seed):
    rng = np.random.default_rng(seed)
    # Evenly spread base qualities over [-5, 5], then shuffle so the assignment
    # to V001..V100 is reproducible but not monotonic.
    q = np.linspace(-5.0, 5.0, len(VARIANT_IDS))
    rng.shuffle(q)
    return q


def generate_stable(seed=SEED):
    """VC-A-stable: 8 backgrounds, 100 variants, consistent rank orderings."""
    rng = np.random.default_rng(seed)
    q = _base_quality(seed)
    smap = _site_map()
    spacing = 10.0 / len(VARIANT_IDS)  # 0.1 between adjacent base qualities
    sigma = 0.05 * spacing  # 0.005; small enough that rankings mostly agree

    rows = []
    for bg_idx, bg in enumerate(BACKGROUND_IDS):
        # B01 and B02 are near-duplicates of the consensus (tiny noise).
        noise_scale = sigma * 0.1 if bg_idx < 2 else sigma
        noise = rng.normal(0.0, noise_scale, size=len(VARIANT_IDS))
        bg_offset = rng.normal(0.0, sigma * 0.5)
        for i, vid in enumerate(VARIANT_IDS):
            rows.append(
                {
                    "background_id": bg,
                    "variant_id": vid,
                    "site_key": smap[vid],
                    "wt_score": 0.0,
                    "variant_score": float(q[i] + noise[i] + bg_offset),
                }
            )
    return pd.DataFrame(rows, columns=["background_id", "variant_id", "site_key", "wt_score", "variant_score"])


def generate_unstable(seed=SEED):
    """VC-B-unstable: B05-B08 reverse the top-30 base-quality variants."""
    rng = np.random.default_rng(seed)
    q = _base_quality(seed)
    smap = _site_map()
    spacing = 10.0 / len(VARIANT_IDS)
    sigma = 0.05 * spacing

    # Top 30 variants by base quality.
    top30 = set(
        int(i)
        for i in np.argsort(q)[::-1][:30]
    )

    rows = []
    for bg_idx, bg in enumerate(BACKGROUND_IDS):
        noise = rng.normal(0.0, sigma, size=len(VARIANT_IDS))
        bg_offset = rng.normal(0.0, sigma * 0.5)
        for i, vid in enumerate(VARIANT_IDS):
            score = q[i] + noise[i] + bg_offset
            if bg_idx >= 4 and i in top30:
                score = -q[i] + noise[i] + bg_offset
            rows.append(
                {
                    "background_id": bg,
                    "variant_id": vid,
                    "site_key": smap[vid],
                    "wt_score": 0.0,
                    "variant_score": float(score),
                }
            )
    return pd.DataFrame(rows, columns=["background_id", "variant_id", "site_key", "wt_score", "variant_score"])


def generate_scale_shift(seed=SEED):
    """VC-C-scale-shift: positive affine transform per background of VC-A."""
    stable = generate_stable(seed)
    rng = np.random.default_rng(seed + 1)
    a = rng.uniform(0.5, 3.0, size=len(BACKGROUND_IDS))  # a_b > 0
    c = rng.uniform(-2.0, 2.0, size=len(BACKGROUND_IDS))
    amap = {bg: float(a[i]) for i, bg in enumerate(BACKGROUND_IDS)}
    cmap = {bg: float(c[i]) for i, bg in enumerate(BACKGROUND_IDS)}

    out = stable.copy()
    out["variant_score"] = [
        amap[bg] * float(vs) + cmap[bg]
        for bg, vs in zip(out["background_id"], out["variant_score"])
    ]
    out["wt_score"] = [
        amap[bg] * float(ws) + cmap[bg]
        for bg, ws in zip(out["background_id"], out["wt_score"])
    ]
    return out


def generate_invalid(seed=SEED):
    """VC-D-invalid: duplicate pair + NaN so a validator rejects it."""
    # Start from the stable fixture, then inject a duplicate (background_id, variant_id)
    # and a NaN variant_score.
    df = generate_stable(seed)
    dup = df.iloc[[0]].copy()
    df = pd.concat([df, dup], ignore_index=True)
    idx = df.index[len(df) - 1]
    df.loc[idx, "variant_score"] = float("nan")
    return df


def _write_csv(df, path):
    # Deterministic byte-stable output: fixed column order, no index, fixed NaN text.
    df.to_csv(path, index=False, columns=["background_id", "variant_id", "site_key", "wt_score", "variant_score"], na_rep="NaN")


def write_examples(dir):
    """Write VC-A-stable.csv, VC-B-unstable.csv, VC-C-scale-shift.csv, VC-D-invalid.csv."""
    out = Path(dir)
    out.mkdir(parents=True, exist_ok=True)
    _write_csv(generate_stable(SEED), out / "VC-A-stable.csv")
    _write_csv(generate_unstable(SEED), out / "VC-B-unstable.csv")
    _write_csv(generate_scale_shift(SEED), out / "VC-C-scale-shift.csv")
    _write_csv(generate_invalid(SEED), out / "VC-D-invalid.csv")

```
END FILE: src/variantcontext/synthetic/generator.py


START FILE: src/variantcontext/ui/__init__.py
SHA256: d3afbbdeb2f3bb3e2dba9dfc67542521d6d876b9ff32ac1dc38eb3759e0a4f12
```
"""UI package skeleton for VariantContext."""

```
END FILE: src/variantcontext/ui/__init__.py
