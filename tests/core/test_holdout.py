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
