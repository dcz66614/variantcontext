"""Tests for synthetic fixtures and the independent oracle."""

import importlib.util
from pathlib import Path

import pytest

from variantcontext.core.schema import build_score_matrix  # noqa: F401
from variantcontext.core.validate import validate_score_matrix
from variantcontext.synthetic.generator import (
    SEED,
    generate_invalid,
    generate_scale_shift,
    generate_stable,
    generate_unstable,
)

ROOT = Path(__file__).resolve().parents[2]


def _load_oracle():
    path = ROOT / "tests" / "oracle" / "reference_panel.py"
    spec = importlib.util.spec_from_file_location("reference_panel", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _metadata():
    return {
        "model_id": "synthetic-model-A",
        "checkpoint_id": "ckpt-1",
        "score_name": "fitness_delta",
        "direction": "higher_is_better",
    }


def _frame_bytes(df):
    return df.to_csv(index=False).encode("utf-8")


def test_generator_determinism():
    assert _frame_bytes(generate_stable(SEED)) == _frame_bytes(generate_stable(SEED))
    assert _frame_bytes(generate_unstable(SEED)) == _frame_bytes(generate_unstable(SEED))
    assert _frame_bytes(generate_scale_shift(SEED)) == _frame_bytes(generate_scale_shift(SEED))
    assert _frame_bytes(generate_invalid(SEED)) == _frame_bytes(generate_invalid(SEED))


def _deltas_from_frame(df, orientation=1):
    bgs = sorted(df["background_id"].unique())
    vids = sorted(df["variant_id"].unique())
    deltas = []
    for bg in bgs:
        sub = df[df["background_id"] == bg].set_index("variant_id")
        row = []
        for vid in vids:
            r = sub.loc[vid]
            row.append(float(orientation) * (float(r["variant_score"]) - float(r["wt_score"])))
        deltas.append(row)
    return deltas, bgs, vids


def test_stable_oracle_panel_and_holdout():
    oracle = _load_oracle()
    df = generate_stable(SEED)
    deltas, bgs, vids = _deltas_from_frame(df)
    ranks = oracle.percentile_ranks(deltas)
    site_keys = [f"S{(int(v[1:]) - 1) // 5 + 1:02d}" for v in vids]
    train, holdout = oracle.split_by_site(vids, site_keys, 0.30, SEED)
    train_idx = [vids.index(v) for v in train]
    hold_idx = [vids.index(v) for v in holdout]
    train_ranks = [[row[i] for i in train_idx] for row in ranks]
    hold_ranks = [[row[i] for i in hold_idx] for row in ranks]

    res = oracle.search_minimal_panel(train_ranks, bgs, train, top_k=5)
    assert res["status"] == "PANEL_STABLE"
    assert 0 < len(res["panel"]) < 8

    # Holdout metrics using the selected panel.
    pbg = [bgs.index(b) for b in res["panel"]]
    pcons = oracle.consensus(hold_ranks, pbg)
    fcons = oracle.consensus(hold_ranks, list(range(len(bgs))))
    tau = oracle.kendall_tau_b(pcons, fcons)
    ptop = oracle.topk_set(pcons, holdout, 5)
    ftop = oracle.topk_set(fcons, holdout, 5)
    jac = oracle.jaccard(ptop, ftop)
    reg = oracle.worst_regret(hold_ranks, ptop, 5, holdout)
    assert tau >= 0.90
    assert jac >= 0.90
    assert reg <= 0.10


def test_unstable_oracle_not_stable():
    oracle = _load_oracle()
    df = generate_unstable(SEED)
    deltas, bgs, vids = _deltas_from_frame(df)
    ranks = oracle.percentile_ranks(deltas)
    site_keys = [f"S{(int(v[1:]) - 1) // 5 + 1:02d}" for v in vids]
    train, _ = oracle.split_by_site(vids, site_keys, 0.30, SEED)
    train_idx = [vids.index(v) for v in train]
    train_ranks = [[row[i] for i in train_idx] for row in ranks]
    res = oracle.search_minimal_panel(train_ranks, bgs, train, top_k=5)
    assert res["status"] != "PANEL_STABLE"


def test_scale_shift_ranks_equal_stable():
    oracle = _load_oracle()
    a = generate_stable(SEED)
    b = generate_scale_shift(SEED)
    da, _, _ = _deltas_from_frame(a)
    db, _, _ = _deltas_from_frame(b)
    assert oracle.percentile_ranks(da) == oracle.percentile_ranks(db)


def test_invalid_frame_rejected_by_validator():
    df = generate_invalid(SEED)
    report = validate_score_matrix(df, _metadata())
    assert report.ok is False


def test_oracle_metrics_match_core_panel_metrics():
    """Oracle search metrics must equal production panel_metrics (no off-by-one)."""
    import numpy as np

    from variantcontext.core.metrics import panel_metrics
    from variantcontext.core.panel_search import search_minimal_panel
    from variantcontext.core.rank import rank_within_background
    from variantcontext.core.schema import AnalysisConfig, build_score_matrix

    oracle = _load_oracle()
    df = generate_stable(SEED)
    score_matrix = build_score_matrix(df, _metadata())
    rank_matrix = rank_within_background(score_matrix)
    config = AnalysisConfig(top_k=10)

    prod = search_minimal_panel(rank_matrix, config)
    ref = oracle.search_minimal_panel(
        rank_matrix.percentiles.tolist(),
        list(rank_matrix.backgrounds),
        list(rank_matrix.variants),
        10,
    )

    assert prod.status == ref["status"] == "PANEL_STABLE"
    assert prod.panel == ref["panel"]

    core_metrics = panel_metrics(
        rank_matrix.percentiles,
        prod.panel_indices,
        list(rank_matrix.variants),
        10,
    )
    assert ref["metrics"]["tau_b"] == pytest.approx(
        core_metrics["kendall_tau_b"], abs=1e-9
    )
    assert ref["metrics"]["jaccard"] == pytest.approx(
        core_metrics["topk_jaccard"], abs=1e-9
    )
    assert ref["metrics"]["regret"] == pytest.approx(
        core_metrics["worst_background_regret"], abs=1e-9
    )
    assert prod.metrics["kendall_tau_b"] == pytest.approx(
        ref["metrics"]["tau_b"], abs=1e-9
    )


def test_oracle_kendall_tau_b_constant_equal_matches_core():
    from variantcontext.core.metrics import kendall_tau_b as core_tau

    oracle = _load_oracle()
    constant = [0.5, 0.5, 0.5, 0.5]
    assert oracle.kendall_tau_b(constant, constant) == 1.0
    assert core_tau(constant, constant) == 1.0
    assert oracle.kendall_tau_b(constant, [0.1, 0.2, 0.3, 0.4]) == 0.0
