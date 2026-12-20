import importlib.util
import time
from pathlib import Path

from variantcontext.core.evaluate import run_analysis
from variantcontext.core.panel_search import search_minimal_panel
from variantcontext.core.rank import rank_within_background
from variantcontext.core.schema import AnalysisConfig
from variantcontext.synthetic.generator import (
    generate_scale_shift,
    generate_stable,
    generate_unstable,
)

_VERIFY_SYNTHETIC_PATH = (
    Path(__file__).resolve().parents[2] / "scripts" / "verify_synthetic.py"
)
_spec = importlib.util.spec_from_file_location(
    "verify_synthetic_regression", _VERIFY_SYNTHETIC_PATH
)
if _spec is None or _spec.loader is None:
    raise RuntimeError(f"Unable to load {_VERIFY_SYNTHETIC_PATH}")

_verify_synthetic = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_verify_synthetic)

DEFAULT_SEED = _verify_synthetic.DEFAULT_SEED
load_oracle_module = _verify_synthetic.load_oracle_module
build_synthetic_score_matrix = _verify_synthetic.build_synthetic_score_matrix
compare_seed = _verify_synthetic.compare_seed

METADATA = {
    "model_id": "synthetic-model-A",
    "checkpoint_id": "ckpt-1",
    "score_name": "fitness_delta",
    "direction": "higher_is_better",
}
CONFIG = AnalysisConfig(top_k=10)


def _status_tokens(status):
    tokens = set()
    candidates = []

    for candidate in (
        getattr(status, "name", None),
        getattr(status, "value", None),
        status,
    ):
        if candidate is None:
            continue
        candidates.append(candidate if isinstance(candidate, str) else str(candidate))

    for candidate in candidates:
        token = candidate.rsplit(".", 1)[-1].strip().upper()
        if token:
            tokens.add(token)

    return tokens


def _is_panel_stable(status):
    return "PANEL_STABLE" in _status_tokens(status)


def _round_value(value):
    if isinstance(value, float):
        return round(value, 12)
    if isinstance(value, dict):
        return {key: _round_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_round_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_round_value(item) for item in value)
    return value


def _rounded_metrics(metrics):
    return _round_value(metrics)


def test_vc_a_stable_with_holdout_metrics():
    result = run_analysis(generate_stable(DEFAULT_SEED), METADATA, CONFIG)

    assert _is_panel_stable(result.status)

    holdout_metrics = result.holdout_metrics
    assert holdout_metrics["kendall_tau_b"] >= 0.90
    assert holdout_metrics["topk_jaccard"] >= 0.90
    assert holdout_metrics["worst_background_regret"] <= 0.10

    assert 0 < len(result.panel) < 8


def test_vc_b_not_stable():
    result = run_analysis(generate_unstable(DEFAULT_SEED), METADATA, CONFIG)

    assert not _is_panel_stable(result.status)


def test_vc_c_panel_matches_vc_a():
    stable_result = run_analysis(generate_stable(DEFAULT_SEED), METADATA, CONFIG)
    scale_shift_result = run_analysis(
        generate_scale_shift(DEFAULT_SEED), METADATA, CONFIG
    )

    assert _is_panel_stable(scale_shift_result.status)
    assert scale_shift_result.panel == stable_result.panel


def test_determinism():
    first = run_analysis(generate_stable(DEFAULT_SEED), METADATA, CONFIG)
    second = run_analysis(generate_stable(DEFAULT_SEED), METADATA, CONFIG)

    assert first.status == second.status
    assert _status_tokens(first.status) == _status_tokens(second.status)
    assert first.panel == second.panel
    assert _rounded_metrics(first.train_metrics) == _rounded_metrics(second.train_metrics)
    assert _rounded_metrics(first.holdout_metrics) == _rounded_metrics(
        second.holdout_metrics
    )


def test_ten_seed_oracle_agreement():
    oracle_module = load_oracle_module()

    for seed in range(20261129, 20261139):
        assert compare_seed(seed, oracle_module), f"oracle disagreement for seed {seed}"


def test_performance_smoke_12x1000():
    sm, _bg, _vids = build_synthetic_score_matrix(20261129, 12, 1000)
    rank_matrix = rank_within_background(sm)

    t0 = time.perf_counter()
    result = search_minimal_panel(rank_matrix, CONFIG)
    elapsed = time.perf_counter() - t0

    assert elapsed < 10.0, f"search_minimal_panel took {elapsed:.3f}s"
    assert result.evaluated_subsets > 0
