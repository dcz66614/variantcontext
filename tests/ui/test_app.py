from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

try:
    from streamlit.testing.v1 import AppTest
except Exception:  # pragma: no cover
    AppTest = None

ROOT = Path(__file__).resolve().parents[2]
APP_PATH = ROOT / "src" / "variantcontext" / "ui" / "app.py"
EXAMPLES_DIR = ROOT / "examples"


def _load_app_module():
    sys.path.insert(0, str(ROOT / "src"))
    spec = importlib.util.spec_from_file_location("variantcontext_ui_app_for_tests", APP_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _real_rank_matrix():
    """Real-shape RankMatrix: percentiles (B, M) = (3 backgrounds, 4 variants)."""
    from variantcontext.core.rank import RankMatrix

    percentiles = np.array(
        [
            [0.95, 0.82, 0.74, 0.13],
            [0.70, 0.61, 0.93, 0.08],
            [0.42, 0.35, 0.48, 0.21],
        ],
        dtype=float,
    )
    return RankMatrix(
        backgrounds=["bg0", "bg1", "bg2"],
        variants=["v0", "v1", "v2", "v3"],
        percentiles=percentiles,
        deltas=np.zeros_like(percentiles),
    )


def test_helpers_return_expected_types():
    app = _load_app_module()

    fig = app.build_heatmap_figure(_real_rank_matrix(), max_variants=2)
    assert hasattr(fig, "data")
    assert len(fig.data) == 1

    status = app.format_status(
        type("FakeResult", (), {"status": "PANEL_STABLE"})()
    )
    assert "PANEL_STABLE" in status
    assert "not experimental validation" in status


def test_heatmap_uses_background_rows_and_variant_columns():
    """(B, M) percentiles: x=background IDs, y=variant IDs, z transposed."""
    app = _load_app_module()
    rank_matrix = _real_rank_matrix()

    fig = app.build_heatmap_figure(rank_matrix, max_variants=60)
    trace = fig.data[0]
    assert list(trace.x) == ["bg0", "bg1", "bg2"]
    assert list(trace.y) == ["v0", "v1", "v2", "v3"]
    z = np.asarray(trace.z, dtype=float)
    assert z.shape == (4, 3)
    # z[variant, background] must equal percentiles[background, variant].
    assert z[0, 1] == pytest.approx(rank_matrix.percentiles[1, 0])
    assert z[2, 2] == pytest.approx(rank_matrix.percentiles[2, 2])

    sliced = app.build_heatmap_figure(rank_matrix, max_variants=2)
    assert list(sliced.data[0].y) == ["v0", "v1"]
    assert np.asarray(sliced.data[0].z, dtype=float).shape == (2, 3)


def test_variant_metrics_frame_covers_all_variants_with_core_metrics():
    app = _load_app_module()
    from variantcontext.core.schema import AnalysisConfig

    rank_matrix = _real_rank_matrix()
    frame = app._variant_metrics_frame(
        rank_matrix, result=None, config=AnalysisConfig(top_k=2)
    )

    assert len(frame) == 4  # one row per variant (M), not per background (B)
    assert frame["variant_id"].tolist() == ["v0", "v1", "v2", "v3"]
    for column in (
        "mean_percentile",
        "rank_variance",
        "rank_span",
        "topk_presence",
        "pairwise_flip_rate",
        "worst_background_id",
    ):
        assert column in frame.columns
    assert set(frame["worst_background_id"]) <= {"bg0", "bg1", "bg2"}


def test_panel_background_indices_maps_ids_to_rows():
    app = _load_app_module()
    rank_matrix = _real_rank_matrix()
    result = type("FakeResult", (), {"panel": ["bg2", "bg0"]})()

    assert app._panel_background_indices(result, rank_matrix) == [2, 0]

    empty = type("FakeResult", (), {"panel": []})()
    assert app._panel_background_indices(empty, rank_matrix) == []


def test_frontier_data_uses_split_first_train_ranks():
    """Frontier must equal panel_frontier on independently ranked train subset."""
    app = _load_app_module()
    from variantcontext.core.evaluate import split_variants
    from variantcontext.core.rank import rank_within_background
    from variantcontext.core.schema import AnalysisConfig, build_score_matrix
    from variantcontext.io.csv_io import read_score_csv
    from variantcontext.ui.charts import panel_frontier

    metadata = {
        "model_id": "synthetic-model-A",
        "checkpoint_id": "ckpt-1",
        "score_name": "fitness_delta",
        "direction": "higher_is_better",
    }
    config = AnalysisConfig(top_k=10)
    df = read_score_csv(EXAMPLES_DIR / "VC-A-stable.csv")
    score_matrix = build_score_matrix(df, metadata)
    rank_matrix = rank_within_background(score_matrix)

    frontier, title = app._frontier_data(
        rank_matrix, config, df=df, metadata=metadata
    )
    assert title == "Train panel frontier"

    # Independent split-first recomputation.
    split = split_variants(score_matrix, config)
    train_variants = [score_matrix.variants[i] for i in split.train_indices]
    from variantcontext.core.schema import ScoreMatrix

    train_sm = ScoreMatrix(
        backgrounds=list(score_matrix.backgrounds),
        variants=train_variants,
        wt_scores=dict(score_matrix.wt_scores),
        variant_scores=np.asarray(score_matrix.variant_scores)[:, split.train_indices],
        site_keys={v: score_matrix.site_keys.get(v, v) for v in train_variants},
        model_id=score_matrix.model_id,
        checkpoint_id=score_matrix.checkpoint_id,
        score_name=score_matrix.score_name,
        direction=score_matrix.direction,
    )
    expected = panel_frontier(rank_within_background(train_sm), config)
    assert frontier == expected
    # The train subset really is a strict subset of the full variant set.
    assert len(train_variants) < len(score_matrix.variants)

    # On the unstable fixture the split-first frontier must differ from the
    # (forbidden) full-matrix frontier, proving holdout ranks are excluded.
    df_b = read_score_csv(EXAMPLES_DIR / "VC-B-unstable.csv")
    sm_b = build_score_matrix(df_b, metadata)
    rm_b = rank_within_background(sm_b)
    frontier_b, _ = app._frontier_data(rm_b, config, df=df_b, metadata=metadata)
    assert frontier_b != panel_frontier(rm_b, config)


def test_frontier_data_without_input_raises_instead_of_full_fallback():
    app = _load_app_module()
    from variantcontext.core.schema import AnalysisConfig

    with pytest.raises(ValueError):
        app._frontier_data(_real_rank_matrix(), AnalysisConfig(top_k=2))


@pytest.mark.skipif(AppTest is None, reason="streamlit testing API unavailable")
def test_apptest_no_exception_and_example_flow():
    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()
    assert not at.exception

    at.button("load_vc_a").click()
    at.run()
    assert not at.exception

    if "run_analysis" in [b.key for b in at.button]:
        at.button("run_analysis").click()
        at.run()
        assert not at.exception

        texts = []
        for element in list(at.markdown) + list(at.text) + list(at.success) + list(at.warning) + list(at.error) + list(at.info):
            texts.append(str(getattr(element, "value", "")))
        joined = "\n".join(texts)
        assert "PANEL_STABLE" in joined or "NO_STABLE_PANEL" in joined or "INVALID_INPUT" in joined


@pytest.mark.skipif(AppTest is None, reason="streamlit testing API unavailable")
def test_apptest_vc_a_shows_selected_panel_and_reduction_rate():
    at = AppTest.from_file(str(APP_PATH), default_timeout=60)
    at.run()
    at.button("load_vc_a").click()
    at.run()
    at.button("run_analysis").click()
    at.run()
    assert not at.exception

    result = at.session_state.get("analysis_result")
    assert result is not None
    assert result.status == "PANEL_STABLE"
    assert result.panel

    texts = []
    for element in list(at.markdown) + list(at.text) + list(at.success) + list(at.info):
        texts.append(str(getattr(element, "value", "")))
    joined = "\n".join(texts)
    assert "Selected panel" in joined
    for background_id in result.panel:
        assert str(background_id) in joined
    assert "panel reduction rate" in joined


@pytest.mark.skipif(AppTest is None, reason="streamlit testing API unavailable")
def test_apptest_clear_session_rotates_upload_widget_key():
    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()
    assert not at.exception
    before = int(at.session_state.get("upload_counter", 0))

    at.button("clear_session").click()
    at.run()
    assert not at.exception

    after = int(at.session_state.get("upload_counter", 0))
    assert after == before + 1
    assert at.session_state.get("input_df") is None
