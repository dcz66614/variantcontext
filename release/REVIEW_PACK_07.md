# REVIEW_PACK_07 — P055 VariantContext RC2 (commit 402171c967b43bb1e191f5077be813552590c222)


START FILE: src/variantcontext/ui/app.py
SHA256: 7b0ea8816acec479b4fa91d375aa527a08c8636d4c7114c505a08ac06aa8fb5d
```
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from variantcontext.core.evaluate import (
    build_score_matrix,
    rank_within_background,
    run_analysis,
    split_variants,
)
from variantcontext.core.metrics import variant_metrics
from variantcontext.core.schema import AnalysisConfig, ScoreMatrix
from variantcontext.io.csv_io import read_score_csv
from variantcontext.report.export import (
    panel_csv_bytes,
    report_json_bytes,
    report_markdown,
    validate_report_dict,
    variant_metrics_csv_bytes,
)
from variantcontext.synthetic.generator import (
    generate_invalid,
    generate_scale_shift,
    generate_stable,
    generate_unstable,
)
from variantcontext.ui.charts import (
    build_frontier_figure,
    build_topk_comparison_figure,
    panel_frontier,
)


_PANEL_STABLE_DISCLAIMER = (
    "Ranking preservation on the supplied backgrounds and variants only; "
    "not experimental validation."
)

_REQUIRED_INPUT_COLUMNS = (
    "background_id",
    "variant_id",
    "wt_score",
    "variant_score",
)

EXAMPLE_FILES: Dict[str, str] = {
    "load_vc_a": "VC-A-stable.csv",
    "load_vc_b": "VC-B-unstable.csv",
    "load_vc_c": "VC-C-scale-shift.csv",
    "load_vc_d": "VC-D-invalid.csv",
}

EXAMPLE_GENERATORS: Dict[str, Callable[[int], pd.DataFrame]] = {
    "load_vc_a": generate_stable,
    "load_vc_b": generate_unstable,
    "load_vc_c": generate_scale_shift,
    "load_vc_d": generate_invalid,
}


def _read(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _upload_signature(uploaded: Any) -> str:
    parts = [str(getattr(uploaded, attr, "")) for attr in ("file_id", "name", "size", "type")]
    if not any(parts):
        parts.append(str(id(uploaded)))
    return "|".join(parts)


def _status_string(status: Any) -> str:
    raw = getattr(status, "value", status)
    text = str(raw)
    if text.startswith("Status."):
        text = text.split(".", 1)[1]
    return text


def _validation_items(validation: Any) -> list:
    if validation is None:
        return []
    if hasattr(validation, "errors"):
        errors = getattr(validation, "errors")
        if errors is None:
            return []
        try:
            return list(errors)
        except TypeError:
            return [errors]
    if isinstance(validation, Mapping) and "errors" in validation:
        errors = validation.get("errors")
        if errors is None:
            return []
        try:
            return list(errors)
        except TypeError:
            return [errors]
    if isinstance(validation, (list, tuple)):
        return list(validation)
    return [validation]


def _format_validation_messages(validation: Any) -> list:
    lines = []
    for item in _validation_items(validation):
        if isinstance(item, Mapping):
            code = item.get("code", "VALIDATION_ERROR")
            message = item.get("message", item.get("detail", str(item)))
        else:
            code = _read(item, "code", "VALIDATION_ERROR")
            message = _read(item, "message", str(item))
        lines.append(f"- `{code}`: {message}")
    return lines


def _status_explanation(status: Any) -> str:
    key = _status_string(status).upper().replace("-", "_").replace(" ", "_")
    if "INVALID" in key:
        return (
            "The supplied table does not satisfy the frozen long-table input contract. "
            "This is not experimental validation."
        )
    if "PANEL_STABLE" in key and "UNSTABLE" not in key and "NOT" not in key:
        return _PANEL_STABLE_DISCLAIMER
    if "FAIL" in key or "ERROR" in key:
        return (
            "The supplied data did not satisfy the configured thresholds; check the "
            "validation messages and measured values below. This is not experimental validation."
        )
    if "UNSTABLE" in key or "NOT_STABLE" in key:
        return (
            "The panel did not preserve ranking under the configured thresholds; review "
            "the measured values below. This is not experimental validation."
        )
    if "WARN" in key or "INCONCLUSIVE" in key:
        return (
            "One or more checks were inconclusive or near the configured thresholds; review "
            "the measured values below. This is not experimental validation."
        )
    if key in {"UNKNOWN", "NONE", "NO_RESULT", ""} or "NO_RESULT" in key:
        return (
            "No interpretable result was produced; check the input data and diagnostics. "
            "This is not experimental validation."
        )
    return (
        "Review the validation messages and measured values below. "
        "This is not experimental validation."
    )


def format_status(result: Any) -> str:
    """Format analysis status and validation messages for display."""
    if result is None:
        return (
            "**Status:** no result\n\n"
            "No analysis result is available. This is not experimental validation."
        )

    status = _status_string(_read(result, "status", "UNKNOWN"))
    lines = [f"**Status:** {status}", "", _status_explanation(status)]

    validation_errors = _validation_items(_read(result, "validation", []))
    if validation_errors:
        lines.append("")
        lines.append("**Validation messages:**")
        lines.extend(_format_validation_messages(validation_errors))
    return "\n".join(lines)


def _clear_result_state() -> None:
    for key in ("analysis_result", "rank_matrix", "config", "frontier_cache"):
        if key in st.session_state:
            del st.session_state[key]


def _clear_session_state() -> None:
    _clear_result_state()
    for key in ("input_df", "input_metadata", "upload_signature"):
        if key in st.session_state:
            del st.session_state[key]

    for key in ("loaded_df", "loaded_example", "result", "metadata"):
        if key in st.session_state:
            del st.session_state[key]

    # Rotate the file_uploader widget key so a file still attached to the
    # previous widget instance cannot be re-ingested after clearing.
    st.session_state["upload_counter"] = (
        int(st.session_state.get("upload_counter", 0)) + 1
    )


def _analysis_config_from_widgets(
    top_k: Any,
    holdout_fraction: Any,
    seed: Any,
    min_kendall_tau_b: Any,
    min_topk_jaccard: Any,
    max_worst_background_regret: Any,
) -> AnalysisConfig:
    """Build an AnalysisConfig from the current sidebar widget values."""
    return AnalysisConfig(
        top_k=int(top_k),
        holdout_fraction=float(holdout_fraction),
        seed=int(seed),
        min_kendall_tau_b=float(min_kendall_tau_b),
        min_topk_jaccard=float(min_topk_jaccard),
        max_worst_background_regret=float(max_worst_background_regret),
    )


def _metadata_from_widgets(
    model_id: Any,
    checkpoint_id: Any,
    score_name: Any,
    direction: Any,
    source: Any = None,
) -> Dict[str, Any]:
    metadata: Dict[str, Any] = {
        "model_id": model_id,
        "checkpoint_id": checkpoint_id,
        "score_name": score_name,
        "direction": direction,
    }
    if source is not None:
        metadata["source"] = source
    return metadata


def build_heatmap_figure(rank_matrix: Any, max_variants: int = 60) -> go.Figure:
    """Build the rank-percentile heatmap for the UI.

    RankMatrix.percentiles has shape (B, M): rows are backgrounds, columns
    are variants. The heatmap plots backgrounds on the x-axis and variants
    on the y-axis, slicing variants along axis 1 to ``max_variants``.
    """
    percentiles = np.asarray(getattr(rank_matrix, "percentiles", []), dtype=float)
    if percentiles.ndim != 2:
        return go.Figure(data=[go.Heatmap(z=[[0]])])

    background_count, variant_count = percentiles.shape
    backgrounds = list(getattr(rank_matrix, "backgrounds", []))
    variants = list(getattr(rank_matrix, "variants", []))

    if len(backgrounds) != background_count:
        backgrounds = list(range(background_count))
    if len(variants) != variant_count:
        variants = list(range(variant_count))

    shown = max(0, min(int(max_variants), variant_count))
    # Transpose to (variants, backgrounds) for x=background, y=variant.
    matrix = percentiles[:, :shown].T
    shown_variants = variants[:shown]

    figure = go.Figure(
        data=[
            go.Heatmap(
                z=matrix,
                x=backgrounds,
                y=shown_variants,
                colorscale="Viridis",
                colorbar=dict(title="percentile"),
                hovertemplate=(
                    "variant=%{y}<br>background=%{x}<br>percentile=%{z:.10f}"
                    "<extra></extra>"
                ),
            )
        ]
    )
    figure.update_layout(
        title="Variant score percentile heatmap",
        xaxis_title="background",
        yaxis_title="variant",
        template="plotly_white",
        height=max(360, min(900, 24 * matrix.shape[0] + 120)),
    )
    return figure


def _download_report_buttons(
    result: Any, metadata: Dict[str, Any], rank_matrix: Any, config: Any
) -> None:
    try:
        report_bytes = report_json_bytes(result, metadata)
        if isinstance(report_bytes, str):
            report_text = report_bytes
            report_bytes = report_text.encode("utf-8")
        else:
            report_text = report_bytes.decode("utf-8")

        markdown_text = report_markdown(result, metadata)
        if markdown_text is None:
            markdown_text = ""
        if isinstance(markdown_text, bytes):
            markdown_bytes = markdown_text
        else:
            markdown_bytes = str(markdown_text).encode("utf-8")

        try:
            errors = validate_report_dict(json.loads(report_text))
        except Exception:  # pragma: no cover - defensive UI-only guard
            errors = ["report JSON could not be parsed for validation"]
    except Exception as exc:  # pragma: no cover - defensive UI-only guard
        st.error(f"Could not prepare exports: {exc}")
        return

    if errors:
        if isinstance(errors, str):
            warning = errors
        else:
            warning = "; ".join(str(error) for error in errors)
        st.warning("Report validation issues: " + warning)

    st.download_button(
        "Download panel.json",
        data=report_bytes,
        file_name="panel.json",
        mime="application/json",
        use_container_width=True,
    )
    if rank_matrix is not None:
        try:
            csv_bytes = variant_metrics_csv_bytes(rank_matrix, config)
            st.download_button(
                "Download variant_metrics.csv",
                data=csv_bytes,
                file_name="variant_metrics.csv",
                mime="text/csv",
                use_container_width=True,
            )
        except Exception as exc:  # pragma: no cover - defensive UI-only guard
            st.warning(f"variant_metrics.csv unavailable: {exc}")
        try:
            panel_bytes = panel_csv_bytes(
                result,
                backgrounds=list(getattr(rank_matrix, "backgrounds", []) or []),
            )
            st.download_button(
                "Download panel.csv",
                data=panel_bytes,
                file_name="panel.csv",
                mime="text/csv",
                use_container_width=True,
            )
        except Exception as exc:  # pragma: no cover - defensive UI-only guard
            st.warning(f"panel.csv unavailable: {exc}")
    st.download_button(
        "Download report.md",
        data=markdown_bytes,
        file_name="report.md",
        mime="text/markdown",
        use_container_width=True,
    )


def _has_input_contract_columns(frame: Any) -> bool:
    return (
        isinstance(frame, pd.DataFrame)
        and not frame.empty
        and all(column in frame.columns for column in _REQUIRED_INPUT_COLUMNS)
    )


def _load_example_df(key: str) -> pd.DataFrame:
    path = Path(__file__).resolve().parents[3] / "examples" / EXAMPLE_FILES[key]
    if path.exists():
        return read_score_csv(path)
    return EXAMPLE_GENERATORS[key](20261129)


def _status_is_invalid(result: Any) -> bool:
    key = _status_string(_read(result, "status", "")).upper().replace("-", "_").replace(" ", "_")
    return "INVALID" in key


def _config_value(config: Any, key: str, default: Any = "—") -> Any:
    if isinstance(config, Mapping):
        return config.get(key, default)
    return getattr(config, key, default)


def _show_validation_errors(result: Any) -> None:
    errors = _validation_items(_read(result, "validation", []))
    if not errors:
        return
    lines = _format_validation_messages(errors)
    st.error("Validation messages:\n\n" + "\n".join(lines))


def _show_thresholds_and_measurements(result: Any, config: Any) -> None:
    metric_keys = {
        "min_kendall_tau_b": "kendall_tau_b",
        "min_topk_jaccard": "topk_jaccard",
        "max_worst_background_regret": "worst_background_regret",
    }

    def _format_value(value: Any) -> Any:
        if value is None:
            return "—"
        if isinstance(value, (float, np.floating)):
            if not np.isfinite(float(value)):
                return "—"
            return f"{float(value):.4f}"
        return value

    train_metrics = _read(result, "train_metrics", None) or {}
    holdout_metrics = _read(result, "holdout_metrics", None) or {}

    rows = []
    for criterion, metric_key in metric_keys.items():
        rows.append(
            {
                "criterion": criterion,
                "threshold": _format_value(_config_value(config, criterion)),
                "train_measured": _format_value(
                    train_metrics.get(metric_key)
                    if isinstance(train_metrics, Mapping)
                    else _read(train_metrics, metric_key, None)
                ),
                "holdout_measured": _format_value(
                    holdout_metrics.get(metric_key)
                    if isinstance(holdout_metrics, Mapping)
                    else _read(holdout_metrics, metric_key, None)
                ),
            }
        )

    st.subheader("Thresholds and measured values")
    st.dataframe(pd.DataFrame(rows), use_container_width=True)


def _to_records(value: Any) -> list:
    if value is None:
        return []
    if isinstance(value, pd.DataFrame):
        return value.to_dict("records")
    if isinstance(value, Mapping):
        for key in ("records", "items", "witnesses", "witness_records"):
            nested = value.get(key)
            if nested is not None and nested is not value:
                records = _to_records(nested)
                if records:
                    return records
        if all(isinstance(item, Mapping) for item in value.values()):
            return [dict(item) for item in value.values()]
        return [dict(value)]

    try:
        items = list(value)
    except TypeError:
        items = [value]

    records = []
    for item in items:
        if isinstance(item, Mapping):
            records.append(dict(item))
            continue
        payload = getattr(item, "__dict__", None)
        if isinstance(payload, Mapping):
            records.append(dict(payload))
        else:
            records.append({"value": item})
    return records


def _panel_list(result: Any) -> list:
    panel = _read(result, "panel", []) or []
    if isinstance(panel, Mapping):
        for key in ("panel", "variants", "selected", "items"):
            if key in panel:
                panel = panel[key]
                break
    if isinstance(panel, (str, bytes)):
        return [panel]
    try:
        return list(panel)
    except TypeError:
        return [panel]


def _show_witnesses(result: Any) -> None:
    raw = None
    for attribute in ("witnesses", "witness_records", "witness"):
        raw = _read(result, attribute, None)
        if raw:
            break

    if raw is None:
        validation = _read(result, "validation", None)
        if isinstance(validation, Mapping):
            raw = validation.get("witnesses") or validation.get("witness_records")

    records = _to_records(raw)
    st.markdown("### Failure witnesses")
    if records:
        def _float_value(value: Any) -> float:
            try:
                return float(value)
            except (TypeError, ValueError):
                return float("nan")

        lines = []
        for record in records[:10]:
            variant_id = _read(record, "variant_id", "—")
            background_id = _read(record, "background_id", "—")
            kind = _read(record, "kind", "—")
            delta = _float_value(_read(record, "delta", float("nan")))
            full_percentile = _float_value(
                _read(record, "full_percentile", float("nan"))
            )
            panel_percentile = _float_value(
                _read(record, "panel_percentile", float("nan"))
            )
            lines.append(
                f"- `{variant_id}` in background `{background_id}`: {kind}, "
                f"delta {delta:+.3f} (full {full_percentile:.3f} -> "
                f"panel {panel_percentile:.3f})"
            )
        st.markdown("\n".join(lines))
        st.dataframe(pd.DataFrame(records), use_container_width=True)
    else:
        st.markdown("No failure witnesses for this result.")


def _effective_top_k(config: Any, variant_count: int) -> int:
    try:
        top_k = int(_config_value(config, "top_k", 10))
    except (TypeError, ValueError):
        top_k = 10
    if variant_count <= 0:
        return 0
    return max(0, min(top_k, variant_count))


def _variant_metrics_frame(
    rank_matrix: Any, result: Any = None, config: Any = None
) -> pd.DataFrame:
    """Per-variant stability metrics for all M variants (BOOK §6.7).

    Delegates to core.metrics.variant_metrics on the (B, M) percentile
    matrix so every variant column is represented exactly once.
    """
    percentiles = np.asarray(getattr(rank_matrix, "percentiles", []), dtype=float)
    if percentiles.ndim != 2:
        return pd.DataFrame(columns=["variant_id"])

    variant_count = percentiles.shape[1]
    top_k = _effective_top_k(config, variant_count)
    try:
        frame = variant_metrics(rank_matrix, top_k)
    except Exception:
        frame = None
    if isinstance(frame, pd.DataFrame) and len(frame) == variant_count:
        return frame

    # Fallback for duck-typed matrices the core helper rejects: compute the
    # same per-variant column statistics directly.
    variants = list(getattr(rank_matrix, "variants", []))
    backgrounds = list(getattr(rank_matrix, "backgrounds", []))
    if len(variants) != variant_count:
        variants = list(range(variant_count))
    rows = []
    for column, variant in enumerate(variants):
        values = percentiles[:, column]
        finite_values = values[np.isfinite(values)]
        row: Dict[str, Any] = {"variant_id": variant}
        if finite_values.size:
            row["mean_percentile"] = float(np.mean(finite_values))
            row["rank_variance"] = (
                float(np.var(finite_values, ddof=1)) if finite_values.size > 1 else 0.0
            )
            row["rank_span"] = float(np.max(finite_values) - np.min(finite_values))
            worst_index = int(np.nanargmin(values))
            if worst_index < len(backgrounds):
                row["worst_background_id"] = backgrounds[worst_index]
        rows.append(row)
    return pd.DataFrame(rows)


def _show_variant_metrics(rank_matrix: Any, result: Any, config: Any = None) -> None:
    st.subheader("Variant metrics")
    st.dataframe(
        _variant_metrics_frame(rank_matrix, result, config), use_container_width=True
    )


def _panel_background_indices(result: Any, rank_matrix: Any) -> list:
    """Map selected panel background IDs to row indices in the rank matrix."""
    backgrounds = list(getattr(rank_matrix, "backgrounds", []) or [])
    index_by_id = {str(background): i for i, background in enumerate(backgrounds)}
    indices: list = []
    for item in _panel_list(result):
        if isinstance(item, (int, np.integer)) and not isinstance(item, bool):
            index = int(item)
            if 0 <= index < len(backgrounds) and index not in indices:
                indices.append(index)
            continue
        index = index_by_id.get(str(item))
        if index is not None and index not in indices:
            indices.append(index)
    return indices


def _show_selected_panel(result: Any, rank_matrix: Any = None) -> None:
    panel = _panel_list(result)
    background_count = _read(result, "background_count", None)
    if not background_count and rank_matrix is not None:
        background_count = len(list(getattr(rank_matrix, "backgrounds", []) or []))
    try:
        background_count = int(background_count or 0)
    except (TypeError, ValueError):
        background_count = 0

    st.subheader("Selected panel")
    if panel:
        panel_text = ", ".join(str(item) for item in panel)
        st.markdown(f"**Selected panel:** {panel_text}")
        if background_count > 0:
            reduction = 1.0 - len(panel) / background_count
            st.markdown(
                f"Panel size: {len(panel)} of {background_count} backgrounds "
                f"(panel reduction rate: {reduction:.1%})"
            )
        else:
            st.markdown(f"Panel size: {len(panel)}")
    else:
        st.markdown("**Selected panel:** none")
        if background_count > 0:
            st.markdown(
                f"Panel size: 0 of {background_count} backgrounds "
                f"(panel reduction rate: 0.0%)"
            )


def _train_rank_matrix(score_matrix: Any, config: Any) -> Any:
    """Split-first training ranks: split the ScoreMatrix, then rank train only."""
    split = split_variants(score_matrix, config)
    train_indices = [int(index) for index in split.train_indices]
    variants = list(score_matrix.variants)
    train_variants = [variants[index] for index in train_indices]
    train_score_matrix = ScoreMatrix(
        backgrounds=list(score_matrix.backgrounds),
        variants=train_variants,
        wt_scores=dict(score_matrix.wt_scores),
        variant_scores=np.asarray(score_matrix.variant_scores)[:, train_indices],
        site_keys={
            variant: score_matrix.site_keys.get(variant, variant)
            for variant in train_variants
        },
        model_id=score_matrix.model_id,
        checkpoint_id=score_matrix.checkpoint_id,
        score_name=score_matrix.score_name,
        direction=score_matrix.direction,
    )
    return rank_within_background(train_score_matrix)


def _frontier_data(
    rank_matrix: Any,
    config: Any,
    df: Any = None,
    metadata: Any = None,
    score_matrix: Any = None,
) -> Tuple[Any, str]:
    """Panel frontier on split-first training ranks (BOOK §6.4, A08).

    The frontier must never be computed on the full train+holdout matrix:
    holdout scores would influence the displayed panel search. Raises if
    the training ranks cannot be built from the supplied input.
    """
    if score_matrix is None:
        if df is None:
            raise ValueError(
                "train frontier requires the input table for split-first ranking"
            )
        score_matrix = build_score_matrix(df, metadata or {})
    train_rank_matrix = _train_rank_matrix(score_matrix, config)
    return panel_frontier(train_rank_matrix, config), "Train panel frontier"


def _render_result(
    result: Any,
    metadata: Any,
    config: Any,
    rank_matrix: Any,
    top_k: Any = 10,
    holdout_fraction: Any = 0.2,
    seed: Any = 0,
    min_kendall_tau_b: Any = 0.0,
    min_topk_jaccard: Any = 0.0,
    max_worst_background_regret: Any = 1.0,
    df: Any = None,
) -> None:
    if metadata is None:
        metadata = {}
    if config is None:
        config = _analysis_config_from_widgets(
            top_k,
            holdout_fraction,
            seed,
            min_kendall_tau_b,
            min_topk_jaccard,
            max_worst_background_regret,
        )

    st.markdown(format_status(result))
    _show_validation_errors(result)
    _show_selected_panel(result, rank_matrix)
    _show_thresholds_and_measurements(result, config)
    _show_witnesses(result)

    if _status_is_invalid(result):
        st.info("Charts and variant metrics are unavailable for invalid input.")
        _download_report_buttons(result, metadata, None, config)
        return

    if rank_matrix is None and df is not None:
        try:
            score_matrix = build_score_matrix(df, metadata)
            rank_matrix = rank_within_background(score_matrix)
        except Exception as exc:  # pragma: no cover - surfaced in UI
            st.warning(f"Matrices could not be built: {exc}")

    if rank_matrix is not None:
        st.subheader("Rank heatmap")
        st.plotly_chart(
            build_heatmap_figure(rank_matrix, max_variants=60),
            use_container_width=True,
        )

        _show_variant_metrics(rank_matrix, result, config)

        try:
            frontier, frontier_title = _frontier_data(
                rank_matrix, config, df=df, metadata=metadata
            )
            st.subheader(frontier_title)
            st.plotly_chart(build_frontier_figure(frontier), use_container_width=True)
        except Exception as exc:  # pragma: no cover - surfaced in UI
            st.error(f"Frontier could not be rendered: {exc}")

        st.subheader("Top-K comparison")
        try:
            effective_top_k = int(_config_value(config, "top_k", 10))
        except (TypeError, ValueError):
            effective_top_k = 10
        try:
            st.plotly_chart(
                build_topk_comparison_figure(
                    rank_matrix,
                    _panel_background_indices(result, rank_matrix),
                    effective_top_k,
                ),
                use_container_width=True,
            )
        except Exception as exc:  # pragma: no cover - surfaced in UI
            st.error(f"Top-K comparison could not be rendered: {exc}")
    else:
        st.info("No rank matrix was returned; charts are unavailable.")

    st.subheader("Exports")
    _download_report_buttons(result, metadata, rank_matrix, config)


def main() -> None:
    st.set_page_config(page_title="VariantContext", layout="wide")
    st.title("VariantContext")

    clear_clicked = st.button("Clear session", key="clear_session")
    if clear_clicked:
        _clear_session_state()
        st.info("Session cleared.")

    with st.sidebar:
        st.header("Metadata")
        model_id = st.text_input("model_id", value="synthetic-model-A")
        checkpoint_id = st.text_input("checkpoint_id", value="ckpt-1")
        score_name = st.text_input("score_name", value="fitness_delta")
        direction = st.selectbox(
            "direction",
            options=["higher_is_better", "lower_is_better"],
            index=0,
        )

        st.header("Analysis config")
        top_k = int(st.number_input("top_k", min_value=1, value=10, step=1))
        holdout_fraction = float(
            st.number_input(
                "holdout_fraction",
                min_value=0.0,
                max_value=0.9,
                value=0.30,
                step=0.05,
            )
        )
        seed = int(st.number_input("seed", min_value=0, value=20261129, step=1))
        min_kendall_tau_b = float(
            st.number_input(
                "min_kendall_tau_b",
                min_value=-1.0,
                max_value=1.0,
                value=0.90,
                step=0.05,
            )
        )
        min_topk_jaccard = float(
            st.number_input(
                "min_topk_jaccard",
                min_value=0.0,
                max_value=1.0,
                value=0.90,
                step=0.05,
            )
        )
        max_worst_background_regret = float(
            st.number_input(
                "max_worst_background_regret",
                min_value=0.0,
                max_value=1.0,
                value=0.10,
                step=0.05,
            )
        )

    st.subheader("Example data")
    example_buttons = (
        ("load_vc_a", "Example A"),
        ("load_vc_b", "Example B"),
        ("load_vc_c", "Example C"),
        ("load_vc_d", "Example D"),
    )
    example_columns = st.columns(4)
    for column, (key, label) in zip(example_columns, example_buttons):
        with column:
            if st.button(label, key=key):
                st.session_state["input_df"] = _load_example_df(key)
                st.session_state["input_metadata"] = {"source": key}
                _clear_result_state()
                if "upload_signature" in st.session_state:
                    del st.session_state["upload_signature"]

    uploaded = st.file_uploader(
        "Load variant score CSV",
        type=["csv"],
        key=f"csv_upload_{int(st.session_state.get('upload_counter', 0))}",
    )
    if uploaded is not None and not clear_clicked:
        signature = _upload_signature(uploaded)
        try:
            uploaded_df = read_score_csv(uploaded)
            if not isinstance(uploaded_df, pd.DataFrame):
                raise TypeError("read_score_csv did not return a DataFrame")

            st.session_state["input_df"] = uploaded_df
            st.session_state["input_metadata"] = _metadata_from_widgets(
                model_id,
                checkpoint_id,
                score_name,
                direction,
                source="uploaded",
            )
            if st.session_state.get("upload_signature") != signature:
                _clear_result_state()
            st.session_state["upload_signature"] = signature
        except Exception as exc:  # pragma: no cover - surfaced in UI
            st.error(f"Could not read uploaded CSV: {exc}")

    df = st.session_state.get("input_df")
    if df is not None:
        if isinstance(df, pd.DataFrame) and not df.empty:
            st.subheader("Input preview")
            caption = f"{df.shape[0]} rows x {df.shape[1]} columns"
            loaded_example = _read(
                st.session_state.get("input_metadata"), "source", None
            )
            if loaded_example:
                caption += f" | source: {loaded_example}"
            st.caption(caption)
            st.dataframe(df.head(), use_container_width=True)
        else:
            st.warning("Loaded data is empty.")

    run_clicked = st.button("Run analysis", key="run_analysis")

    result = st.session_state.get("analysis_result")
    metadata = st.session_state.get("input_metadata")
    config = st.session_state.get("config")
    if config is None:
        config = _analysis_config_from_widgets(
            top_k,
            holdout_fraction,
            seed,
            min_kendall_tau_b,
            min_topk_jaccard,
            max_worst_background_regret,
        )

    if run_clicked:
        if df is None or (isinstance(df, pd.DataFrame) and df.empty):
            st.error("Load a CSV or choose an example first.")
            return

        source = _read(st.session_state.get("input_metadata"), "source", None)
        metadata = _metadata_from_widgets(
            model_id,
            checkpoint_id,
            score_name,
            direction,
            source=source,
        )
        config = _analysis_config_from_widgets(
            top_k,
            holdout_fraction,
            seed,
            min_kendall_tau_b,
            min_topk_jaccard,
            max_worst_background_regret,
        )

        try:
            result = run_analysis(st.session_state["input_df"], metadata, config)
        except Exception as exc:  # pragma: no cover - surfaced in UI
            st.error(f"Analysis failed: {exc}")
            return

        if result is None:
            st.error("Analysis returned no result.")
            return

        st.session_state["analysis_result"] = result
        st.session_state["input_metadata"] = metadata
        st.session_state["config"] = config

        rank_matrix = None
        if not _status_is_invalid(result):
            try:
                score_matrix = build_score_matrix(df, metadata)
                rank_matrix = rank_within_background(score_matrix)
                st.session_state["rank_matrix"] = rank_matrix
            except Exception as exc:  # pragma: no cover - surfaced in UI
                st.warning(f"Matrices could not be built: {exc}")
                rank_matrix = None
        elif "rank_matrix" in st.session_state:
            del st.session_state["rank_matrix"]

        _render_result(
            result,
            metadata,
            config,
            rank_matrix,
            top_k=top_k,
            holdout_fraction=holdout_fraction,
            seed=seed,
            min_kendall_tau_b=min_kendall_tau_b,
            min_topk_jaccard=min_topk_jaccard,
            max_worst_background_regret=max_worst_background_regret,
            df=df,
        )
        return

    if result is not None:
        rank_matrix = st.session_state.get("rank_matrix")
        metadata = st.session_state.get("input_metadata") or _metadata_from_widgets(
            model_id,
            checkpoint_id,
            score_name,
            direction,
            source=_read(st.session_state.get("input_metadata"), "source", None),
        )
        config = st.session_state.get("config")
        if config is None:
            config = _analysis_config_from_widgets(
                top_k,
                holdout_fraction,
                seed,
                min_kendall_tau_b,
                min_topk_jaccard,
                max_worst_background_regret,
            )
        if rank_matrix is None and df is not None and not _status_is_invalid(result):
            try:
                score_matrix = build_score_matrix(df, metadata)
                rank_matrix = rank_within_background(score_matrix)
            except Exception as exc:  # pragma: no cover - surfaced in UI
                st.warning(f"Matrices could not be built: {exc}")
        st.caption("Showing the last analysis result. Click Run analysis to recompute.")
        _render_result(
            result,
            metadata,
            config,
            rank_matrix,
            top_k=top_k,
            holdout_fraction=holdout_fraction,
            seed=seed,
            min_kendall_tau_b=min_kendall_tau_b,
            min_topk_jaccard=min_topk_jaccard,
            max_worst_background_regret=max_worst_background_regret,
            df=df,
        )
        return

    st.info("Load a CSV or choose an example, then click Run analysis.")


if __name__ == "__main__":
    main()

```
END FILE: src/variantcontext/ui/app.py


START FILE: src/variantcontext/ui/charts.py
SHA256: b92316fd4bf77eaa08dc2ca546101552b4fc299a1c1c4bb298e377eab0dc1574
```
from __future__ import annotations

from itertools import combinations
from typing import Any, Dict, List, Mapping, Sequence

import numpy as np
import plotly.graph_objects as go

from variantcontext.core.metrics import panel_metrics
from variantcontext.core.rank import consensus, topk_indices


_METRIC_ALIASES = {
    "kendall_tau_b": ("kendall_tau_b", "tau_b", "tau"),
    "topk_jaccard": ("topk_jaccard", "jaccard"),
    "worst_background_regret": ("worst_background_regret", "regret"),
}


def _get(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _config_value(config: Any, name: str, default: Any) -> Any:
    value = _get(config, name, None)
    return default if value is None else value


def _finite_float(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    if not np.isfinite(number):
        return default
    return number


def _round12(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    if np.isnan(number):
        return default
    if np.isposinf(number):
        return float("inf")
    if np.isneginf(number):
        return -float("inf")
    rounded = round(number, 12)
    return 0.0 if rounded == 0 else rounded


def _source_views(obj: Any):
    yield obj
    if hasattr(obj, "to_dict") and not isinstance(obj, (str, bytes)):
        try:
            converted = obj.to_dict()
        except Exception:
            return
        if isinstance(converted, Mapping) and converted is not obj:
            yield converted


def _metric_value(metrics: Any, canonical_key: str) -> float:
    candidates: List[Any] = [metrics]
    if isinstance(metrics, (tuple, list)) and metrics:
        candidates.extend(list(metrics))

    for candidate in candidates:
        for source in _source_views(candidate):
            for alias in _METRIC_ALIASES[canonical_key]:
                value = _get(source, alias, None)
                if value is None:
                    continue
                if not isinstance(value, (str, bytes)):
                    try:
                        if len(value) == 1:
                            value = value[0]
                    except (TypeError, KeyError, IndexError, ValueError):
                        pass
                return _round12(value)
    return 0.0


def _as_list(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, (str, bytes)):
        return [value]
    if isinstance(value, np.ndarray):
        converted = value.tolist()
        return converted if isinstance(converted, list) else [converted]
    if isinstance(value, Mapping):
        return [value]
    try:
        return list(value)
    except TypeError:
        return [value]


def _indices(panel_indices: Sequence[Any]) -> List[int]:
    if panel_indices is None:
        return []
    try:
        items = list(panel_indices)
    except TypeError:
        items = [panel_indices]

    rows: List[int] = []
    for item in items:
        try:
            rows.append(int(item))
        except (TypeError, ValueError, OverflowError):
            continue
    return rows


def _resolve_panel_indices(
    panel: Sequence[Any], backgrounds: Sequence[Any], background_count: int
) -> List[int]:
    """Resolve panel entries (row indices or background IDs) to row indices."""
    index_by_id = {str(background): i for i, background in enumerate(backgrounds)}
    if panel is None:
        return []
    try:
        items = list(panel)
    except TypeError:
        items = [panel]

    rows: List[int] = []
    for item in items:
        index: int | None = None
        if isinstance(item, bool):
            continue
        if isinstance(item, (int, np.integer)):
            index = int(item)
        elif str(item) in index_by_id:
            index = index_by_id[str(item)]
        else:
            try:
                index = int(item)
            except (TypeError, ValueError, OverflowError):
                index = None
        if index is not None and 0 <= index < background_count and index not in rows:
            rows.append(index)
    return rows


def _topk_set(values: Any, variants: Sequence[Any], k: int) -> set:
    raw = topk_indices(values, _as_list(variants), int(k))
    if isinstance(raw, Mapping):
        raw = raw.get("indices", [])
    if raw is None:
        return set()
    try:
        items = list(raw)
    except TypeError:
        items = [raw]

    rows: set = set()
    for item in items:
        try:
            rows.add(int(item))
        except (TypeError, ValueError, OverflowError):
            continue
    return rows


def panel_frontier(rank_matrix: Any, config: Any) -> List[Dict[str, Any]]:
    """Enumerate all background subsets and return best metrics per panel size."""
    percentiles = _get(rank_matrix, "percentiles", None)
    if percentiles is None:
        return []

    # Committed convention: rows are backgrounds, columns are variants.
    array = np.asarray(percentiles, dtype=float)
    if array.ndim != 2:
        return []

    background_count = array.shape[0]
    variant_count = array.shape[1]
    if background_count == 0 or variant_count == 0:
        return []

    backgrounds = _as_list(_get(rank_matrix, "backgrounds", []))
    panel_ids: List[Any] = (
        list(backgrounds)
        if len(backgrounds) == background_count
        else list(range(background_count))
    )

    variants = _as_list(_get(rank_matrix, "variants", []))
    if len(variants) != variant_count:
        variants = [f"V{i}" for i in range(variant_count)]

    try:
        top_k = int(_config_value(config, "top_k", 10))
    except (TypeError, ValueError, OverflowError):
        top_k = 10
    if top_k <= 0:
        top_k = 10

    min_tau = _round12(_config_value(config, "min_kendall_tau_b", 0.0), 0.0)
    min_jaccard = _round12(_config_value(config, "min_topk_jaccard", 0.0), 0.0)
    max_regret = _round12(
        _config_value(config, "max_worst_background_regret", float("inf")),
        float("inf"),
    )

    rows: List[Dict[str, Any]] = []
    for size in range(1, background_count + 1):
        best_key = None
        best: Dict[str, Any] | None = None

        # Row indices are background indices; keep strict-greater replacement so
        # tied keys retain the first/lexicographic panel in iteration order.
        for subset in combinations(range(background_count), size):
            row_panel = list(subset)
            metrics = panel_metrics(array, row_panel, variants, top_k)

            tau = _metric_value(metrics, "kendall_tau_b")
            jaccard = _metric_value(metrics, "topk_jaccard")
            regret = _metric_value(metrics, "worst_background_regret")
            key = (tau, jaccard, -regret)

            if best_key is None or key > best_key:
                best_key = key
                best = {
                    "size": size,
                    "panel": [panel_ids[index] for index in row_panel],
                    "kendall_tau_b": tau,
                    "topk_jaccard": jaccard,
                    "worst_background_regret": regret,
                    "tau": tau,
                    "jaccard": jaccard,
                    "regret": regret,
                    "feasible": (
                        tau >= min_tau
                        and jaccard >= min_jaccard
                        and regret <= max_regret
                    ),
                }

        if best is not None:
            rows.append(best)
    return rows


def _row_true(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y"}
    return bool(value)


def _row_value(row: Any, names: Sequence[str]) -> float:
    for name in names:
        value = _get(row, name, None)
        if value is not None:
            return _finite_float(value)
    return 0.0


def build_frontier_figure(rows: Sequence[Mapping[str, Any]]) -> go.Figure:
    """Plot best achievable tau_b by panel size, split by feasibility."""
    rows = [] if rows is None else list(rows)

    sizes: List[int] = []
    feasible_x: List[int] = []
    feasible_y: List[float] = []
    infeasible_x: List[int] = []
    infeasible_y: List[float] = []
    hover_x: List[int] = []
    hover_y: List[float] = []
    hover: List[str] = []

    for row in rows:
        size = int(_finite_float(_get(row, "size", 0)))
        tau = _row_value(row, ("kendall_tau_b", "tau_b", "tau"))
        jaccard = _row_value(row, ("topk_jaccard", "jaccard"))
        regret = _row_value(row, ("worst_background_regret", "regret"))

        sizes.append(size)
        hover_x.append(size)
        hover_y.append(tau)
        hover.append(
            f"panel_size={size}<br>tau_b={tau:.10f}<br>"
            f"jaccard={jaccard:.10f}<br>regret={regret:.10f}"
        )

        if _row_true(_get(row, "feasible", False)):
            feasible_x.append(size)
            feasible_y.append(tau)
        else:
            infeasible_x.append(size)
            infeasible_y.append(tau)

    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=feasible_x,
            y=feasible_y,
            mode="markers+lines",
            name="feasible",
            marker=dict(size=10, color="#2ca02c", symbol="circle"),
            line=dict(color="#2ca02c", width=2),
        )
    )
    figure.add_trace(
        go.Scatter(
            x=infeasible_x,
            y=infeasible_y,
            mode="markers",
            name="infeasible",
            marker=dict(size=10, color="#d62728", symbol="x"),
        )
    )
    figure.add_trace(
        go.Scatter(
            x=hover_x,
            y=hover_y,
            mode="markers",
            name="hover details",
            hovertext=hover,
            hoverinfo="text",
            marker=dict(size=28, color="rgba(0,0,0,0)", symbol="circle"),
            showlegend=False,
        )
    )
    figure.update_layout(
        title="Panel frontier",
        xaxis_title="panel size",
        yaxis_title="tau_b",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        template="plotly_white",
    )
    return figure


def build_topk_comparison_figure(
    rank_matrix: Any, panel_indices: Sequence[Any], k: int
) -> go.Figure:
    """Scatter full-score consensus versus panel-score consensus for Top-K union."""
    percentiles = np.asarray(_get(rank_matrix, "percentiles", []), dtype=float)
    empty = go.Figure(data=[go.Scatter(x=[], y=[], mode="markers")])

    if percentiles.ndim != 2:
        return empty

    # Committed convention: rows/indices are backgrounds, columns are variants.
    background_count = percentiles.shape[0]
    variant_count = percentiles.shape[1]
    if background_count == 0 or variant_count == 0:
        return empty

    variants = _as_list(_get(rank_matrix, "variants", []))
    if len(variants) != variant_count:
        variants = [f"V{i}" for i in range(variant_count)]

    backgrounds = _as_list(_get(rank_matrix, "backgrounds", []))
    if len(backgrounds) != background_count:
        backgrounds = list(range(background_count))

    full_indices = list(range(background_count))
    selected = _resolve_panel_indices(panel_indices, backgrounds, background_count)

    if not selected:
        figure = go.Figure(data=[go.Scatter(x=[], y=[], mode="markers")])
        figure.add_annotation(
            text="No panel selected — panel consensus unavailable",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
        )
        figure.update_layout(
            title="Top-K consensus comparison: no panel selected",
            xaxis_title="full consensus percentile",
            yaxis_title="panel consensus percentile",
            template="plotly_white",
        )
        return figure

    full_values = np.asarray(consensus(percentiles, full_indices), dtype=float).reshape(-1)
    panel_values = np.asarray(consensus(percentiles, selected), dtype=float).reshape(-1)

    try:
        k_value = int(k)
    except (TypeError, ValueError, OverflowError):
        k_value = 10

    full_topk = _topk_set(full_values, variants, k_value)
    panel_topk = _topk_set(panel_values, variants, k_value)
    union = sorted(index for index in (full_topk | panel_topk) if index >= 0)

    categories: Dict[str, List[int]] = {
        "both": [],
        "full only": [],
        "panel only": [],
    }
    for index in union:
        in_full = index in full_topk
        in_panel = index in panel_topk
        if in_full and in_panel:
            categories["both"].append(index)
        elif in_full:
            categories["full only"].append(index)
        else:
            categories["panel only"].append(index)

    figure = go.Figure()
    colors = {"both": "#2ca02c", "full only": "#1f77b4", "panel only": "#d62728"}
    symbols = {"both": "circle", "full only": "diamond", "panel only": "square"}
    all_points: List[float] = []

    for category, indices in categories.items():
        xs: List[float] = []
        ys: List[float] = []
        labels: List[str] = []
        for index in indices:
            if index >= len(full_values) or index >= len(panel_values):
                continue
            full_value = _finite_float(full_values[index])
            panel_value = _finite_float(panel_values[index])
            xs.append(full_value)
            ys.append(panel_value)
            all_points.extend((full_value, panel_value))
            labels.append(str(variants[index]) if index < len(variants) else str(index))

        figure.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="markers",
                name=category,
                text=labels,
                hovertemplate=(
                    "%{text}<br>full=%{x:.10f}<br>panel=%{y:.10f}<extra></extra>"
                ),
                marker=dict(
                    size=11,
                    color=colors[category],
                    symbol=symbols[category],
                    line=dict(width=1, color="#333333"),
                ),
            )
        )

    low = min(all_points) if all_points else 0.0
    high = max(all_points) if all_points else 1.0
    figure.add_trace(
        go.Scatter(
            x=[low, high],
            y=[low, high],
            mode="lines",
            name="y=x",
            line=dict(color="#888888", dash="dash", width=1),
            hoverinfo="skip",
        )
    )
    figure.update_layout(
        title=f"Top-{int(k_value)} consensus comparison: full versus panel",
        xaxis_title="full consensus percentile",
        yaxis_title="panel consensus percentile",
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    return figure

```
END FILE: src/variantcontext/ui/charts.py


START FILE: tests/core/test_holdout.py
SHA256: 4ce0467b0d66eeda44dd99ebefb5e95c836d304d80ba92a37797a6e60820392c
```
from variantcontext.core.evaluate import run_analysis
from variantcontext.core.schema import AnalysisConfig
from variantcontext.synthetic.generator import generate_stable, generate_unstable


METADATA = {
    "model_id": "test-model",
    "checkpoint_id": "test-checkpoint",
    "score_name": "variant_score",
    "direction": "higher_is_better",
}


def make_config(**overrides):
    values = {
        "top_k": 10,
        "holdout_fraction": 0.30,
        "seed": 20261129,
        "min_kendall_tau_b": 0.90,
        "min_topk_jaccard": 0.90,
        "max_worst_background_regret": 0.10,
    }
    values.update(overrides)
    return AnalysisConfig(**values)


def test_vc_a_stable_returns_panel_stable():
    result = run_analysis(generate_stable(20261129), METADATA, make_config())
    assert result.status == "PANEL_STABLE", result.validation.errors
    assert result.panel


def test_vc_b_unstable_is_not_panel_stable():
    result = run_analysis(generate_unstable(20261129), METADATA, make_config())
    assert result.status != "PANEL_STABLE"


def test_holdout_isolation_a08_selected_panel_unchanged():
    df = generate_stable(20261129)
    first = run_analysis(df, METADATA, make_config())
    assert first.status == "PANEL_STABLE", first.validation.errors

    holdout_ids = set(first.holdout_variant_ids)
    modified = df.copy()
    mask = modified["variant_id"].isin(holdout_ids)
    assert bool(mask.any())
    modified.loc[mask, "variant_score"] = -modified.loc[mask, "variant_score"]

    second = run_analysis(modified, METADATA, make_config())
    assert first.panel == second.panel


def test_split_respects_site_groups():
    df = generate_stable(20261129)
    result = run_analysis(df, METADATA, make_config())
    assert result.train_variant_ids
    assert result.holdout_variant_ids

    site_by_variant = (
        df.drop_duplicates("variant_id").set_index("variant_id")["site_key"].to_dict()
    )
    train_sites = {site_by_variant[variant] for variant in result.train_variant_ids}
    holdout_sites = {site_by_variant[variant] for variant in result.holdout_variant_ids}
    assert not (train_sites & holdout_sites)


def test_invalid_input_returns_invalid_input():
    df = generate_stable(20261129).iloc[:0]
    result = run_analysis(df, METADATA, make_config())
    assert result.status == "INVALID_INPUT"
    assert result.validation.ok is False
    assert result.validation.errors


def test_unstable_witnesses_are_non_empty_and_sane():
    result = run_analysis(generate_unstable(20261129), METADATA, make_config())
    assert result.witnesses

    allowed_kinds = {"TOPK_DROP", "TOPK_GAIN", "RANK_SHIFT"}
    for witness in result.witnesses:
        assert witness.kind in allowed_kinds
        assert witness.background_id is not None
        assert abs(witness.delta - (witness.panel_percentile - witness.full_percentile)) < 1e-9
        assert isinstance(witness.in_full_topk, bool)
        assert isinstance(witness.in_panel_topk, bool)

```
END FILE: tests/core/test_holdout.py
