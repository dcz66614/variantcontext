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
