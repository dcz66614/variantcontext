#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from variantcontext.core.evaluate import run_analysis, split_variants
from variantcontext.core.panel_search import search_minimal_panel
from variantcontext.core.rank import rank_within_background
from variantcontext.core.schema import AnalysisConfig, ScoreMatrix
from variantcontext.synthetic.generator import (
    generate_scale_shift,
    generate_stable,
    generate_unstable,
)

DEFAULT_SEED = 20261129
DEFAULT_TOP_K = 10
PERF_ITERATIONS = 5
PERF_BACKGROUNDS = 12
PERF_VARIANTS = 1000

METADATA = {
    "model_id": "synthetic-model-A",
    "checkpoint_id": "ckpt-1",
    "score_name": "fitness_delta",
    "direction": "higher_is_better",
}

_ORACLE_MODULE: Optional[Any] = None


def load_oracle_module() -> Any:
    global _ORACLE_MODULE
    if _ORACLE_MODULE is not None:
        return _ORACLE_MODULE

    path = ROOT / "tests" / "oracle" / "reference_panel.py"
    spec = importlib.util.spec_from_file_location("vc_reference_panel_t007", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load oracle module: {path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    _ORACLE_MODULE = module
    return module


def build_score_matrix_from_deltas(
    backgrounds: Sequence[Any],
    variants: Sequence[Any],
    deltas: np.ndarray,
    wt: float = 0.0,
) -> ScoreMatrix:
    bg_ids = [str(background) for background in backgrounds]
    variant_ids = [str(variant) for variant in variants]
    arr = np.asarray(deltas, dtype=np.float64)

    if arr.ndim != 2 or arr.shape != (len(bg_ids), len(variant_ids)):
        raise ValueError(
            f"deltas must have shape {(len(bg_ids), len(variant_ids))}, got {arr.shape}"
        )

    wt_score = float(wt)
    return ScoreMatrix(
        backgrounds=bg_ids,
        variants=variant_ids,
        wt_scores={bg: wt_score for bg in bg_ids},
        variant_scores=arr + wt_score,
        site_keys={variant: f"S{i // 5:02d}" for i, variant in enumerate(variant_ids)},
        model_id="synthetic",
        checkpoint_id="synthetic",
        score_name="delta",
        direction="higher_is_better",
    )


def build_synthetic_score_matrix(
    seed: int,
    background_count: int,
    variant_count: int,
) -> Tuple[ScoreMatrix, List[str], List[str]]:
    rng = np.random.default_rng(seed)
    base = np.linspace(-5, 5, variant_count)
    rng.shuffle(base)
    deltas = base[None, :] + rng.normal(0, 0.35, size=(background_count, variant_count))

    bg_ids = [f"B{i + 1:02d}" for i in range(background_count)]
    variant_ids = [f"V{i + 1:03d}" for i in range(variant_count)]
    score_matrix = build_score_matrix_from_deltas(bg_ids, variant_ids, deltas, wt=0.0)
    return score_matrix, bg_ids, variant_ids


def make_analysis_config() -> AnalysisConfig:
    return AnalysisConfig(top_k=DEFAULT_TOP_K)


def compare_seed(seed: int, oracle_module: Any) -> bool:
    B = 6 + (seed % 3)
    M = 60

    sm, bg_ids, _ = build_synthetic_score_matrix(seed, B, M)
    config = AnalysisConfig(top_k=10, seed=seed)

    split = split_variants(sm, config)
    train_variants = [sm.variants[i] for i in split.train_indices]
    train_sm = ScoreMatrix(
        backgrounds=sm.backgrounds,
        variants=train_variants,
        wt_scores=dict(sm.wt_scores),
        variant_scores=sm.variant_scores[:, split.train_indices],
        site_keys={variant: sm.site_keys[variant] for variant in train_variants},
        model_id=sm.model_id,
        checkpoint_id=sm.checkpoint_id,
        score_name=sm.score_name,
        direction=sm.direction,
    )
    train_rm = rank_within_background(train_sm)

    prod = search_minimal_panel(train_rm, config)
    oracle = oracle_module.search_minimal_panel(
        train_rm.percentiles.tolist(),
        bg_ids,
        list(train_rm.variants),
        10,
    )

    matched = (prod.panel == oracle["panel"]) and (prod.status == oracle["status"])

    # Metric parity: production metrics must equal the oracle's metrics for
    # the selected panel (PLAN §6.1), not just status and panel identity.
    prod_metrics = dict(getattr(prod, "metrics", {}) or {})
    oracle_metrics = dict(oracle.get("metrics", {}) or {})
    metric_pairs = (
        ("kendall_tau_b", "tau_b"),
        ("topk_jaccard", "jaccard"),
        ("worst_background_regret", "regret"),
    )
    for prod_key, oracle_key in metric_pairs:
        prod_value = prod_metrics.get(prod_key)
        oracle_value = oracle_metrics.get(oracle_key)
        if prod_value is None and oracle_value is None:
            continue
        if prod_value is None or oracle_value is None:
            matched = False
            break
        if abs(float(prod_value) - float(oracle_value)) > 1e-9:
            matched = False
            break

    if not matched:
        print(
            "ORACLE_MISMATCH "
            f"seed={seed} "
            f"status={prod.status!r}/{oracle['status']!r} "
            f"panel={prod.panel!r}/{oracle['panel']!r} "
            f"metrics={prod_metrics!r}/{oracle_metrics!r}"
        )
    return matched


def run_oracle_matches(seeds: Sequence[int]) -> bool:
    if len(seeds) == 0:
        print("ORACLE_MATCH 0/0")
        return True

    oracle_module = load_oracle_module()
    matches = 0
    for seed in seeds:
        if compare_seed(seed, oracle_module):
            matches += 1

    print(f"ORACLE_MATCH {matches}/{len(seeds)}")
    return matches == len(seeds)


def run_vc_checks() -> bool:
    stable = run_analysis(generate_stable(DEFAULT_SEED), METADATA, make_analysis_config())
    unstable = run_analysis(generate_unstable(DEFAULT_SEED), METADATA, make_analysis_config())
    scale_shift = run_analysis(
        generate_scale_shift(DEFAULT_SEED), METADATA, make_analysis_config()
    )

    stable_ok = stable.status == "PANEL_STABLE"
    unstable_ok = unstable.status != "PANEL_STABLE"
    scale_shift_ok = scale_shift.panel == stable.panel

    print(f"VC_STABLE_STATUS {stable.status}")
    print(f"VC_UNSTABLE_STATUS {unstable.status}")
    print(f"VC_SCALE_SHIFT_PANEL_MATCH {scale_shift_ok}")
    print("VC_PASS" if stable_ok and unstable_ok and scale_shift_ok else "VC_FAIL")
    return stable_ok and unstable_ok and scale_shift_ok


def run_generate_only() -> bool:
    datasets = (
        ("stable", generate_stable),
        ("unstable", generate_unstable),
        ("scale_shift", generate_scale_shift),
    )
    for name, generator in datasets:
        df = generator(DEFAULT_SEED)
        print(f"GENERATED {name} rows={len(df)}")
    return True


def run_perf() -> bool:
    config = make_analysis_config()
    times: List[float] = []

    for _ in range(PERF_ITERATIONS):
        start = time.perf_counter()
        score_matrix, _, _ = build_synthetic_score_matrix(
            DEFAULT_SEED,
            PERF_BACKGROUNDS,
            PERF_VARIANTS,
        )
        rm = rank_within_background(score_matrix)
        search_minimal_panel(rm, config)
        times.append(time.perf_counter() - start)

    p95 = float(np.percentile(times, 95))
    print("PERF_TIMES " + " ".join(f"{value:.6f}s" for value in times))
    print(f"PERF_P95 {p95:.6f}s")

    passed = p95 <= 10.0
    print("PERF_PASS" if passed else "PERF_FAIL")
    return passed


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify synthetic variant-context datasets.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--generate-only", action="store_true")
    mode.add_argument("--seeds", type=int, metavar="N")
    mode.add_argument("--perf", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    if args.generate_only:
        return 0 if run_generate_only() else 1

    if args.seeds is not None:
        if args.seeds < 0:
            print("--seeds must be >= 0")
            return 2
        return 0 if run_oracle_matches(list(range(args.seeds))) else 1

    if args.perf:
        return 0 if run_perf() else 1

    vc_ok = run_vc_checks()
    oracle_ok = run_oracle_matches([DEFAULT_SEED])
    ok = vc_ok and oracle_ok
    print("SUMMARY_PASS" if ok else "SUMMARY_FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
