from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from variantcontext.core.evaluate import AnalysisResult
from variantcontext.core.rank import RankMatrix
from variantcontext.core.schema import (
    ERR_EMPTY_ID,
    AnalysisConfig,
    ValidationError,
    ValidationReport,
)
from variantcontext.report.export import (
    DISCLAIMER,
    SCHEMA_ID,
    build_report_dict,
    export_report,
    panel_csv_bytes,
    report_json_bytes,
    report_markdown,
    validate_report_dict,
    variant_metrics_csv_bytes,
)
from variantcontext.ui.charts import (
    build_frontier_figure,
    build_topk_comparison_figure,
    panel_frontier,
)


def _config() -> AnalysisConfig:
    return AnalysisConfig(
        top_k=2,
        holdout_fraction=0.25,
        seed=7,
        min_kendall_tau_b=0.5,
        min_topk_jaccard=0.5,
        max_worst_background_regret=0.2,
    )


def _rank_matrix() -> RankMatrix:
    percentiles = np.array(
        [
            [0.95, 0.82, 0.74],
            [0.70, 0.61, 0.93],
            [0.42, 0.35, 0.48],
            [0.13, 0.08, 0.21],
        ],
        dtype=float,
    ).T
    return RankMatrix(
        backgrounds=["bg0", "bg1", "bg2"],
        variants=["v0", "v1", "v2", "v3"],
        percentiles=percentiles,
        deltas=np.zeros_like(percentiles),
    )


def _result(config: AnalysisConfig, **overrides) -> AnalysisResult:
    fields = dict(
        status="PANEL_STABLE",
        panel=["bg0", "bg2"],
        train_metrics={
            "kendall_tau_b": 0.9,
            "topk_jaccard": 0.8,
            "worst_background_regret": 0.05,
        },
        holdout_metrics={
            "kendall_tau_b": 0.8,
            "topk_jaccard": 0.7,
            "worst_background_regret": 0.05,
        },
        witnesses=[],
        validation=ValidationReport(
            ok=True, errors=[], background_count=3, variant_count=4
        ),
        input_sha256="a" * 64,
        config_snapshot={
            "top_k": config.top_k,
            "holdout_fraction": config.holdout_fraction,
            "seed": config.seed,
            "min_kendall_tau_b": config.min_kendall_tau_b,
            "min_topk_jaccard": config.min_topk_jaccard,
            "max_worst_background_regret": config.max_worst_background_regret,
        },
        background_count=3,
        variant_count=4,
        train_variant_ids=["v0", "v1", "v2"],
        holdout_variant_ids=["v3"],
    )
    fields.update(overrides)
    return AnalysisResult(**fields)


def _metadata() -> dict:
    return {
        "model_id": "synthetic-demo-v1",
        "score_name": "demo_score",
        "checkpoint_id": "checkpoint-0",
        "direction": "higher_is_better",
    }


def test_report_dict_validates() -> None:
    config = _config()
    report = build_report_dict(_result(config), _metadata())

    assert report["schema"] == SCHEMA_ID
    assert report["generated_from"] == "synthetic"
    assert report["panel_size"] == 2
    assert report["selected_panel"] == ["bg0", "bg2"]
    assert validate_report_dict(report) == []


def test_json_determinism() -> None:
    config = _config()
    result = _result(config)
    metadata = _metadata()

    first = report_json_bytes(result, metadata)
    second = report_json_bytes(result, metadata)

    assert first == second
    assert json.loads(first.decode("utf-8"))["schema"] == SCHEMA_ID
    assert b"timestamp" not in first.lower()


def test_panel_stable_consistency_check_catches_tampered_holdout_metric() -> None:
    config = _config()
    report = build_report_dict(_result(config), _metadata())

    assert validate_report_dict(report) == []

    report["holdout"]["kendall_tau_b"] = 0.1
    errors = validate_report_dict(report)

    assert errors
    assert any("PANEL_STABLE" in error and "kendall_tau_b" in error for error in errors)


def test_export_report_writes_four_files_with_matching_sha256(tmp_path: Path) -> None:
    config = _config()
    result = _result(config)
    rank_matrix = _rank_matrix()

    manifest = export_report(result, _metadata(), rank_matrix, config, tmp_path)
    expected_names = {
        "panel.json",
        "variant_metrics.csv",
        "panel.csv",
        "report.md",
    }

    assert set(manifest.files) == expected_names
    assert Path(manifest.output_dir) == tmp_path

    for name in expected_names:
        path = tmp_path / name
        assert path.exists()
        assert manifest.files[name] == hashlib.sha256(path.read_bytes()).hexdigest()

    csv_text = (tmp_path / "panel.csv").read_text(encoding="utf-8")
    assert csv_text.splitlines()[0] == "background_id,in_panel"
    assert "bg2,true" in csv_text
    assert "bg1,false" in csv_text

    metrics_text = (tmp_path / "variant_metrics.csv").read_text(encoding="utf-8")
    assert "variant_id" in metrics_text


def test_markdown_contains_status_disclaimer_and_synthetic_label() -> None:
    config = _config()
    markdown = report_markdown(_result(config), _metadata())

    assert "PANEL_STABLE" in markdown
    assert DISCLAIMER in markdown
    assert "synthetic" in markdown.lower()
    assert "Synthetic data label" in markdown


def test_frontier_rows_cover_sizes_and_feasible_matches_thresholds() -> None:
    config = _config()
    frontier = panel_frontier(_rank_matrix(), config)

    assert [row["size"] for row in frontier] == [1, 2, 3]
    for row in frontier:
        assert set(row) >= {"size", "panel", "tau", "jaccard", "regret", "feasible"}
        assert len(row["panel"]) == row["size"]
        expected = (
            row["tau"] >= config.min_kendall_tau_b
            and row["jaccard"] >= config.min_topk_jaccard
            and row["regret"] <= config.max_worst_background_regret
        )
        assert row["feasible"] is expected


def test_charts_return_plotly_figures_with_data() -> None:
    config = _config()
    rank_matrix = _rank_matrix()
    frontier = panel_frontier(rank_matrix, config)

    frontier_figure = build_frontier_figure(frontier)
    topk_figure = build_topk_comparison_figure(rank_matrix, [0, 2], config.top_k)

    assert isinstance(frontier_figure, go.Figure)
    assert frontier_figure.data
    assert isinstance(topk_figure, go.Figure)
    assert topk_figure.data


def test_valid_validation_report_exports_no_bogus_validation_error() -> None:
    """A real ValidationReport(ok=True) must not emit VALIDATION_ERROR."""
    config = _config()
    result = _result(config)

    report = build_report_dict(result, _metadata())
    assert report["validation_errors"] == []
    assert validate_report_dict(report) == []

    payload = report_json_bytes(result, _metadata()).decode("utf-8")
    assert "VALIDATION_ERROR" not in payload
    assert "ValidationReport" not in payload

    markdown = report_markdown(result, _metadata())
    assert "VALIDATION_ERROR" not in markdown


def test_invalid_validation_report_exports_structured_error_codes() -> None:
    """ERR_* codes from a real ValidationReport survive export verbatim."""
    config = _config()
    result = _result(
        config,
        status="INVALID_INPUT",
        panel=[],
        train_metrics={},
        holdout_metrics={},
        validation=ValidationReport(
            ok=False,
            errors=[
                ValidationError(ERR_EMPTY_ID, "variant_id has empty value(s)"),
                ValidationError("ERR_MISSING_PAIR", "matrix is incomplete"),
            ],
            background_count=3,
            variant_count=4,
        ),
    )

    report = build_report_dict(result, _metadata())
    codes = [error["code"] for error in report["validation_errors"]]
    assert codes == [ERR_EMPTY_ID, "ERR_MISSING_PAIR"]
    assert validate_report_dict(report) == []

    markdown = report_markdown(result, _metadata())
    assert ERR_EMPTY_ID in markdown
    assert "ERR_MISSING_PAIR" in markdown


def test_unevaluated_metrics_export_as_null_and_na() -> None:
    """Missing holdout metrics are null in JSON and n/a in Markdown, not 0.0."""
    config = _config()
    result = _result(
        config,
        status="NO_COMPACT_PANEL",
        panel=[],
        holdout_metrics={},
    )

    report = build_report_dict(result, _metadata())
    assert report["holdout"] == {
        "kendall_tau_b": None,
        "topk_jaccard": None,
        "worst_background_regret": None,
    }
    assert report["train"]["kendall_tau_b"] == 0.9
    assert validate_report_dict(report) == []

    payload = json.loads(report_json_bytes(result, _metadata()).decode("utf-8"))
    assert payload["holdout"]["worst_background_regret"] is None

    markdown = report_markdown(result, _metadata())
    holdout_row = next(
        line for line in markdown.splitlines() if line.startswith("| holdout")
    )
    assert holdout_row.count("n/a") == 3


def test_export_report_with_real_validation_report_roundtrip(tmp_path: Path) -> None:
    """export_report on a real ValidationReport writes clean panel.json."""
    config = _config()
    result = _result(config)

    export_report(result, _metadata(), _rank_matrix(), config, tmp_path)

    panel_data = json.loads((tmp_path / "panel.json").read_text(encoding="utf-8"))
    assert panel_data["validation_errors"] == []
    assert validate_report_dict(panel_data) == []
