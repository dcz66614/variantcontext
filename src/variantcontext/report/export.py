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
