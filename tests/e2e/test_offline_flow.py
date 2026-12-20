"""P055-T010: Offline end-to-end and privacy gate tests.

Tests verify:
- Full UI flow for VC-A (stable), VC-B (unstable), VC-D (invalid)
- Export roundtrip via API
- No external network requests during analysis/export/figure building
- Session clearing
- Server binds to localhost only
"""

import csv
import json
import socket
from dataclasses import asdict, is_dataclass
from pathlib import Path

import pytest

try:
    import tomllib
except ImportError:
    try:
        import tomli as tomllib
    except ImportError:
        tomllib = None

from streamlit.testing.v1 import AppTest

from variantcontext.core.evaluate import run_analysis
from variantcontext.core.rank import rank_within_background
from variantcontext.core.schema import build_score_matrix, AnalysisConfig
from variantcontext.report.export import export_report, validate_report_dict
from variantcontext.io.csv_io import read_score_csv
from variantcontext.ui.app import build_heatmap_figure
from variantcontext.ui.charts import (
    build_frontier_figure,
    build_topk_comparison_figure,
    panel_frontier,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
APP_PATH = str(ROOT / "src/variantcontext/ui/app.py")
EXAMPLES_DIR = ROOT / "examples"
CONFIG_PATH = ROOT / ".streamlit/config.toml"
SRC_DIR = ROOT / "src/variantcontext"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _collect_all_text(at):
    """Collect text content from all Streamlit output elements."""
    texts = []
    for attr in ("markdown", "text", "success", "info", "warning", "error", "code"):
        elements = getattr(at, attr, None)
        if elements is None:
            continue
        for elem in elements:
            try:
                texts.append(str(elem.value))
            except (AttributeError, TypeError):
                try:
                    texts.append(str(elem))
                except Exception:
                    pass
    return texts


def _text_matches(texts, *needles):
    """Return True if any text element contains any of the needles."""
    return any(any(needle in text for needle in needles) for text in texts)


def _load_example(at, button_key):
    """Load an example dataset via AppTest button and rerun."""
    at.button(button_key).click()
    at.run()


def _run_analysis_via_ui(at):
    """Click the run_analysis button and rerun."""
    at.button("run_analysis").click()
    at.run()


def _to_jsonable(value):
    """Convert dataclass/Pydantic-like values into JSON-comparable values."""
    converted = value

    for attr in ("to_dict", "model_dump", "dict"):
        method = getattr(converted, attr, None)
        if callable(method):
            try:
                converted = method()
                break
            except TypeError:
                continue

    if is_dataclass(converted) and not isinstance(converted, type):
        converted = asdict(converted)

    try:
        return json.loads(json.dumps(converted, default=str))
    except (TypeError, ValueError):
        return converted


def _build_offline_figures(result, metadata, config, score_matrix, rank_matrix):
    """Build all required figures with their real signatures and assert content.

    Regression guard for the R1 UI blockers: the heatmap must carry real
    background/variant IDs on the correct axes, the Top-K comparison must
    plot non-zero panel consensus for a stable panel, and the frontier
    must have plotted points.
    """
    import numpy as np

    from variantcontext.ui.app import _panel_background_indices

    # Heatmap: (B, M) percentiles -> x=backgrounds, y=variants.
    heatmap = build_heatmap_figure(rank_matrix)
    assert heatmap.data, "heatmap has no traces"
    heat_trace = heatmap.data[0]
    assert list(heat_trace.x) == list(rank_matrix.backgrounds)
    assert list(heat_trace.y) == list(rank_matrix.variants)[: len(list(heat_trace.y))]
    z = np.asarray(heat_trace.z, dtype=float)
    assert z.shape == (len(list(heat_trace.y)), len(rank_matrix.backgrounds))
    assert np.isfinite(z).all()

    # Frontier: split-first train ranks via the app helper.
    from variantcontext.ui.app import _frontier_data

    frontier, title = _frontier_data(
        rank_matrix, config, score_matrix=score_matrix
    )
    assert title == "Train panel frontier"
    assert frontier, "frontier rows are empty"
    frontier_figure = build_frontier_figure(frontier)
    assert frontier_figure.data, "frontier figure has no traces"
    plotted = sum(len(trace.x) for trace in frontier_figure.data)
    assert plotted > 0, "frontier figure plots no points"

    # Top-K comparison: panel background IDs mapped to row indices.
    panel_indices = _panel_background_indices(result, rank_matrix)
    assert panel_indices, "VC-A result must select a non-empty panel"
    topk_figure = build_topk_comparison_figure(
        rank_matrix, panel_indices, config.top_k
    )
    assert topk_figure.data, "top-k figure has no traces"
    panel_values = []
    for trace in topk_figure.data:
        if trace.name == "y=x":
            continue
        panel_values.extend(float(v) for v in trace.y)
    assert panel_values, "top-k figure plots no panel points"
    assert any(v > 0 for v in panel_values), (
        "panel consensus is all zero; panel indices were not resolved"
    )
    assert not all(v == 0 for v in panel_values)

    return heatmap, frontier_figure, topk_figure


# ---------------------------------------------------------------------------
# a. Full flow VC-A
# ---------------------------------------------------------------------------
def test_full_flow_vc_a():
    """Load VC-A stable example, run analysis, assert PANEL_STABLE visible."""
    at = AppTest.from_file(APP_PATH)
    at.run()
    assert not at.exception, f"App raised exception on initial run: {at.exception}"

    _load_example(at, "load_vc_a")
    assert not at.exception, f"App raised exception loading VC-A: {at.exception}"

    _run_analysis_via_ui(at)
    assert not at.exception, f"App raised exception during analysis: {at.exception}"

    texts = _collect_all_text(at)
    assert _text_matches(texts, "PANEL_STABLE"), (
        f"PANEL_STABLE not found in UI output. Texts: {texts[:20]}"
    )


# ---------------------------------------------------------------------------
# b. Full flow VC-B
# ---------------------------------------------------------------------------
def test_full_flow_vc_b():
    """Load VC-B unstable example, run analysis, assert no-stable-panel and witnesses."""
    at = AppTest.from_file(APP_PATH)
    at.run()
    assert not at.exception, f"App raised exception on initial run: {at.exception}"

    _load_example(at, "load_vc_b")
    assert not at.exception, f"App raised exception loading VC-B: {at.exception}"

    _run_analysis_via_ui(at)
    assert not at.exception, f"App raised exception during analysis: {at.exception}"

    texts = _collect_all_text(at)
    assert _text_matches(texts, "NO_STABLE_PANEL", "NO_COMPACT_PANEL"), (
        f"No unstable-panel indicator found. Texts: {texts[:20]}"
    )
    assert _text_matches(texts, "witness", "Witness", "WITNESS"), (
        f"Witness section not found in UI. Texts: {texts[:20]}"
    )

    # Prefer direct session_state assertion for non-empty witnesses
    result = None
    try:
        result = at.session_state.get("analysis_result")
    except Exception:
        pass

    if result is not None:
        witnesses = getattr(result, "witnesses", None)
        if witnesses is None and isinstance(result, dict):
            witnesses = result.get("witnesses")
        assert witnesses is not None, "analysis_result has no witnesses attribute"
        assert len(witnesses) > 0, "Witnesses list is empty for VC-B"
    else:
        # Fallback: export via API and check report contains witnesses
        df = read_score_csv(EXAMPLES_DIR / "VC-B-unstable.csv")
        metadata = {
            "model_id": "synthetic-model-A",
            "checkpoint_id": "ckpt-1",
            "score_name": "fitness_delta",
            "direction": "higher_is_better",
        }
        config = AnalysisConfig(top_k=10)
        api_result = run_analysis(df, metadata, config)
        api_witnesses = getattr(api_result, "witnesses", None)
        if api_witnesses is None and isinstance(api_result, dict):
            api_witnesses = api_result.get("witnesses")
        assert api_witnesses is not None and len(api_witnesses) > 0, (
            "API-level witnesses are empty for VC-B"
        )


# ---------------------------------------------------------------------------
# c. Full flow VC-D invalid
# ---------------------------------------------------------------------------
def test_full_flow_vc_d_invalid():
    """Load VC-D invalid example, run analysis, assert INVALID_INPUT + ERR_ code."""
    at = AppTest.from_file(APP_PATH)
    at.run()
    assert not at.exception, f"App raised exception on initial run: {at.exception}"

    _load_example(at, "load_vc_d")
    assert not at.exception, f"App raised exception loading VC-D: {at.exception}"

    _run_analysis_via_ui(at)
    assert not at.exception, f"App raised exception during analysis: {at.exception}"

    texts = _collect_all_text(at)
    assert _text_matches(texts, "INVALID_INPUT"), (
        f"INVALID_INPUT not found in UI output. Texts: {texts[:20]}"
    )
    assert _text_matches(texts, "ERR_"), (
        f"No ERR_ error code found in UI output. Texts: {texts[:20]}"
    )


# ---------------------------------------------------------------------------
# d. Export roundtrip (API level)
# ---------------------------------------------------------------------------
def test_export_roundtrip(tmp_path):
    """Run analysis on VC-A, export, validate panel.json and variant_metrics.csv."""
    df = read_score_csv(EXAMPLES_DIR / "VC-A-stable.csv")
    metadata = {
        "model_id": "synthetic-model-A",
        "checkpoint_id": "ckpt-1",
        "score_name": "fitness_delta",
        "direction": "higher_is_better",
    }
    config = AnalysisConfig(top_k=10)

    result = run_analysis(df, metadata, config)
    score_matrix = build_score_matrix(df, metadata)
    rank_matrix = rank_within_background(score_matrix)

    manifest = export_report(result, metadata, rank_matrix, config, tmp_path)

    # --- panel.json ---
    panel_path = tmp_path / "panel.json"
    assert panel_path.exists(), "panel.json was not created"

    with panel_path.open("r", encoding="utf-8") as fh:
        panel_data = json.load(fh)

    errors = validate_report_dict(panel_data)
    assert errors == [], f"validate_report_dict returned errors: {errors}"

    assert json.loads(panel_path.read_text())["selected_panel"] == list(result.panel)

    # --- variant_metrics.csv ---
    csv_path = tmp_path / "variant_metrics.csv"
    assert csv_path.exists(), "variant_metrics.csv was not created"

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))

    assert len(rows) == 101, (
        f"variant_metrics.csv should have 100 data rows + 1 header = 101 rows, got {len(rows)}"
    )


# ---------------------------------------------------------------------------
# e. Offline / no external requests + source scan
# ---------------------------------------------------------------------------
def test_offline_no_external_requests(monkeypatch, tmp_path):
    """Block non-local sockets, run analysis/export/figures, scan for external URLs."""
    original_connect = socket.socket.connect

    def guarded_connect(self, address):
        if isinstance(address, tuple):
            host = address[0]
        else:
            host = str(address).split(":")[0]
        if host not in ("127.0.0.1", "::1", "localhost", "0.0.0.0", ""):
            raise ConnectionError(f"BLOCKED external connection attempt to {address}")
        return original_connect(self, address)

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)

    # Analysis with real schema/config and real RankMatrix.
    df = read_score_csv(EXAMPLES_DIR / "VC-A-stable.csv")
    metadata = {
        "model_id": "synthetic-model-A",
        "checkpoint_id": "ckpt-1",
        "score_name": "fitness_delta",
        "direction": "higher_is_better",
    }
    config = AnalysisConfig(top_k=10)
    result = run_analysis(df, metadata, config)
    score_matrix = build_score_matrix(df, metadata)
    rank_matrix = rank_within_background(score_matrix)

    # Figures must build without network access.
    _build_offline_figures(result, metadata, config, score_matrix, rank_matrix)

    # Export with a real RankMatrix so variant_metrics can read percentiles.
    manifest = export_report(result, metadata, rank_matrix, config, tmp_path)

    # --- Source scan for hard-coded external URLs in code lines ---
    files_to_scan = list(SRC_DIR.rglob("*.py"))
    if CONFIG_PATH.exists():
        files_to_scan.append(CONFIG_PATH)

    violations = []
    for file_path in files_to_scan:
        try:
            content = file_path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue

        for line_no, line in enumerate(content.splitlines(), 1):
            # Naively strip inline comments; also treat docstring-only lines.
            code = line.split("#", 1)[0]
            stripped = code.strip()
            lowered = stripped.lower()
            if "http://" in lowered or "https://" in lowered:
                # Allowed: localhost references or 127.0.0.1 mentions.
                if (
                    "127.0.0.1" not in stripped
                    and "localhost" not in lowered
                    and "::1" not in stripped
                ):
                    violations.append(f"{file_path}:{line_no}: {line.strip()}")

    assert not violations, (
        "External URL literals found in source code (non-comment lines):\n"
        + "\n".join(violations)
    )


# ---------------------------------------------------------------------------
# f. Clear session
# ---------------------------------------------------------------------------
def test_clear_session():
    """Run VC-A analysis, click clear_session, verify analysis_result is cleared."""
    at = AppTest.from_file(APP_PATH)
    at.run()
    assert not at.exception, f"App raised exception on initial run: {at.exception}"

    _load_example(at, "load_vc_a")
    _run_analysis_via_ui(at)
    assert not at.exception, f"App raised exception during analysis: {at.exception}"

    pre_clear = at.session_state.get("analysis_result")
    assert pre_clear is not None, "analysis_result was not set before clear"

    at.button("clear_session").click()
    at.run()
    assert not at.exception, f"App raised exception after clear_session: {at.exception}"

    post_clear = at.session_state.get("analysis_result")
    assert post_clear is None, f"analysis_result not cleared; got {type(post_clear)}"


# ---------------------------------------------------------------------------
# g. Server binds localhost only
# ---------------------------------------------------------------------------
def test_server_binds_localhost_only():
    """Parse .streamlit/config.toml and assert local-only address + no telemetry."""
    assert CONFIG_PATH.exists(), f"{CONFIG_PATH} does not exist"

    if tomllib is None:
        pytest.skip("tomllib/tomli not available; cannot parse TOML config")

    with CONFIG_PATH.open("rb") as fh:
        config = tomllib.load(fh)

    server_cfg = config.get("server", {})
    address = server_cfg.get("address")
    assert address == "127.0.0.1", f"server.address is {address!r}, expected '127.0.0.1'"

    # gatherUsageStats can live under [browser] or [server] depending on version
    browser_cfg = config.get("browser", {})
    gather = browser_cfg.get("gatherUsageStats", server_cfg.get("gatherUsageStats"))
    assert gather is False, f"gatherUsageStats is {gather!r}, expected false"
