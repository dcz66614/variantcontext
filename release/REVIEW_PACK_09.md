# REVIEW_PACK_09 — P055 VariantContext RC2 (commit 402171c967b43bb1e191f5077be813552590c222)


START FILE: tests/io/test_export.py
SHA256: 5f1e0973a85674e83e77dc31a0d4a07f099e5039d15cc7f7ca878c854690a2f5
```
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

```
END FILE: tests/io/test_export.py


START FILE: tests/oracle/reference_panel.py
SHA256: 8a8632da75fefcee90c6353f8c17cf6c718002c2e154d4582dde5de498bc1aa7
```
"""
Independent reference oracle for VariantContext.

Standard library only. No numpy/pandas/scipy, no imports from variantcontext.
All computations operate on pure Python lists/floats.

Conventions (from BOOK 6):
- Delta: d * (variant_score - wt_score), d=+1 higher_is_better, -1 lower_is_better.
- Percentile rank per background: average rank for ties; r=(rank-1)/(M-1),
  rank ascending so largest delta gets rank M, r in [0,1], larger = better.
- Consensus: median of r across backgrounds in a set.
- Top-K set: K variants with largest consensus; ties broken by variant_id ascending
  (documented here for determinism).
- Kendall tau-b between panel consensus and full consensus over the variant set.
- Top-K Jaccard: |intersection|/|union| of panel Top-K vs full Top-K.
- Worst-background regret: max over backgrounds b of
  max(0, mean r_b over b's own Top-K minus mean r_b over panel Top-K).
- Panel search: enumerate all non-empty subsets; feasible if tau_b>=0.90 and
  jaccard>=0.90 and regret<=0.10; choose smallest size, then higher tau_b,
  then higher jaccard, then lower regret, then lexicographic sorted background IDs.
- Split: by site_key groups with seed 20261129, 30% holdout (deterministic
  shuffle of sorted unique site keys with random.Random(seed)).
"""

from itertools import combinations
import math
import random
import statistics
from typing import Dict, List, Sequence, Set, Tuple


def percentile_ranks(deltas: List[List[float]]) -> List[List[float]]:
    """Average-rank percentile ranks per background.

    Parameters
    ----------
    deltas : list[list[float]]
        deltas[b][m] is the delta for background b, variant m.

    Returns
    -------
    list[list[float]]
        ranks[b][m] in [0,1]; larger = better.
    """
    result = []
    for row in deltas:
        M = len(row)
        if M == 0:
            result.append([])
            continue
        if M == 1:
            result.append([0.5])
            continue
        # Sort values with their original indices.
        indexed = sorted((float(v), i) for i, v in enumerate(row))
        ranks = [0.0] * M
        i = 0
        while i < M:
            j = i
            while j < M and indexed[j][0] == indexed[i][0]:
                j += 1
            # Tied values occupy ranks i+1..j (1-based); average them.
            avg_rank = (i + 1 + j) / 2.0
            for k in range(i, j):
                ranks[indexed[k][1]] = (avg_rank - 1.0) / (M - 1)
            i = j
        result.append(ranks)
    return result


def consensus(ranks: List[List[float]], bg_indices: Sequence[int]) -> List[float]:
    """Median consensus across the selected backgrounds."""
    if not bg_indices:
        return []
    M = len(ranks[0])
    out = []
    for m in range(M):
        vals = [ranks[b][m] for b in bg_indices]
        out.append(float(statistics.median(vals)))
    return out


def kendall_tau_b(x: Sequence[float], y: Sequence[float]) -> float:
    """Kendall tau-b with tie handling, implemented from scratch."""
    n = len(x)
    if n != len(y) or n < 2:
        return 0.0
    concordant = 0
    discordant = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = x[i] - x[j]
            dy = y[i] - y[j]
            sx = (dx > 0) - (dx < 0)
            sy = (dy > 0) - (dy < 0)
            if sx * sy > 0:
                concordant += 1
            elif sx * sy < 0:
                discordant += 1
    # Tie corrections
    tx = 0
    for v in set(x):
        c = sum(1 for val in x if val == v)
        tx += c * (c - 1) // 2
    ty = 0
    for v in set(y):
        c = sum(1 for val in y if val == v)
        ty += c * (c - 1) // 2
    n0 = n * (n - 1) // 2
    denom = math.sqrt((n0 - tx) * (n0 - ty))
    if denom == 0:
        # Match the core rule: tau-b is 1.0 only when both sides are
        # constant and equal elementwise; otherwise 0.0.
        both_constant_and_equal = (
            len(set(x)) == 1 and len(set(y)) == 1 and list(x) == list(y)
        )
        return 1.0 if both_constant_and_equal else 0.0
    return (concordant - discordant) / denom


def topk_set(consensus_vals: Sequence[float], variant_ids: Sequence[str], k: int) -> Set[str]:
    """Top-K variants by (consensus desc, variant_id asc)."""
    if k <= 0:
        return set()
    pairs = list(zip(consensus_vals, variant_ids))
    pairs.sort(key=lambda p: (-p[0], p[1]))
    return {vid for _, vid in pairs[:k]}


def jaccard(a: Set[str], b: Set[str]) -> float:
    """Jaccard similarity of two sets."""
    union = a | b
    if not union:
        return 0.0
    return len(a & b) / len(union)


def worst_regret(ranks: List[List[float]], panel_topk: Set[str], k: int,
                 variant_ids: Sequence[str]) -> float:
    """Worst-background regret.

    For each background b: max(0, mean r_b over b's own Top-K
    minus mean r_b over panel Top-K).
    """
    if not ranks or not variant_ids:
        return 0.0
    M = len(variant_ids)
    id_to_idx = {vid: i for i, vid in enumerate(variant_ids)}
    worst = 0.0
    for b in range(len(ranks)):
        # Sort variants by descending rank, tie-break by variant_id ascending.
        order = sorted(range(M), key=lambda i: (-ranks[b][i], variant_ids[i]))
        own_topk = set(variant_ids[i] for i in order[:k])
        own_mean = sum(ranks[b][id_to_idx[v]] for v in own_topk) / k
        panel_mean = sum(ranks[b][id_to_idx[v]] for v in panel_topk) / k
        worst = max(worst, max(0.0, own_mean - panel_mean))
    return worst


def search_minimal_panel(ranks: List[List[float]], bg_ids: Sequence[str],
                         variant_ids: Sequence[str], top_k: int,
                         tau_min: float = 0.90, jaccard_min: float = 0.90,
                         regret_max: float = 0.10) -> Dict:
    """Enumerate all non-empty subsets and return the best feasible panel.

    Returns a dict with at least: status ('PANEL_STABLE' or 'NO_COMPACT_PANEL'),
    panel (list of bg_ids), metrics (dict with tau_b, jaccard, regret).
    """
    B = len(bg_ids)
    M = len(variant_ids)
    full_cons = consensus(ranks, list(range(B)))
    full_topk = topk_set(full_cons, variant_ids, top_k)

    candidates = []
    for size in range(1, B + 1):
        for subset in combinations(range(B), size):
            pcons = consensus(ranks, subset)
            tau = kendall_tau_b(pcons, full_cons)
            ptop = topk_set(pcons, variant_ids, top_k)
            jac = jaccard(ptop, full_topk)
            reg = worst_regret(ranks, ptop, top_k, variant_ids)
            if tau >= tau_min and jac >= jaccard_min and reg <= regret_max:
                panel_ids = sorted(bg_ids[i] for i in subset)
                candidates.append((size, -tau, -jac, reg, panel_ids, subset, tau, jac, reg))

    if not candidates:
        return {"status": "NO_COMPACT_PANEL", "panel": [],
                "metrics": {"tau_b": None, "jaccard": None, "regret": None}}

    candidates.sort(key=lambda c: (c[0], c[1], c[2], c[3], c[4]))
    best = candidates[0]
    # Candidate tuple: (size, -tau, -jac, reg, panel_ids, subset, tau, jac, reg)
    return {"status": "PANEL_STABLE", "panel": best[4],
            "metrics": {"tau_b": best[6], "jaccard": best[7], "regret": best[8]}}


def split_by_site(variant_ids: Sequence[str], site_keys: Sequence[str],
                  holdout_fraction: float, seed: int) -> Tuple[List[str], List[str]]:
    """Split variants by site_key groups with deterministic shuffle.

    Returns (train_variant_ids, holdout_variant_ids).
    """
    if len(variant_ids) != len(site_keys):
        raise ValueError("variant_ids and site_keys must have the same length")
    sites = sorted(set(site_keys))
    n_holdout = int(round(len(sites) * holdout_fraction))
    r = random.Random(seed)
    r.shuffle(sites)
    holdout_sites = set(sites[:n_holdout])
    train_sites = set(sites[n_holdout:])
    train = [vid for vid, sk in zip(variant_ids, site_keys) if sk in train_sites]
    holdout = [vid for vid, sk in zip(variant_ids, site_keys) if sk in holdout_sites]
    return train, holdout

```
END FILE: tests/oracle/reference_panel.py


START FILE: tests/test_smoke.py
SHA256: 4f95b3e7f8e2208691d244e41617860760e92c39a4a478b6776d35d30dcefa41
```
import variantcontext


def test_package_imports_and_version_exists():
    assert hasattr(variantcontext, "__version__")

```
END FILE: tests/test_smoke.py


START FILE: tests/ui/test_app.py
SHA256: 8b6e9e7ea7bcaa23b7d304078fbc2cfb0b164ea609c1c2cbb454c84175165162
```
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

```
END FILE: tests/ui/test_app.py
