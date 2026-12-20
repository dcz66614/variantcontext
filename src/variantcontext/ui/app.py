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
