import math
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 20261129
BACKGROUND_IDS = [f"B{i:02d}" for i in range(1, 9)]
VARIANT_IDS = [f"V{i:03d}" for i in range(1, 101)]
SITE_KEYS = [f"S{i:02d}" for i in range(1, 21)]  # 5 variants per site


def _site_map():
    # site_key S01..S20, 5 variants per site (V001..V005 -> S01, etc.)
    return {vid: SITE_KEYS[i // 5] for i, vid in enumerate(VARIANT_IDS)}


def _base_quality(seed):
    rng = np.random.default_rng(seed)
    # Evenly spread base qualities over [-5, 5], then shuffle so the assignment
    # to V001..V100 is reproducible but not monotonic.
    q = np.linspace(-5.0, 5.0, len(VARIANT_IDS))
    rng.shuffle(q)
    return q


def generate_stable(seed=SEED):
    """VC-A-stable: 8 backgrounds, 100 variants, consistent rank orderings."""
    rng = np.random.default_rng(seed)
    q = _base_quality(seed)
    smap = _site_map()
    spacing = 10.0 / len(VARIANT_IDS)  # 0.1 between adjacent base qualities
    sigma = 0.05 * spacing  # 0.005; small enough that rankings mostly agree

    rows = []
    for bg_idx, bg in enumerate(BACKGROUND_IDS):
        # B01 and B02 are near-duplicates of the consensus (tiny noise).
        noise_scale = sigma * 0.1 if bg_idx < 2 else sigma
        noise = rng.normal(0.0, noise_scale, size=len(VARIANT_IDS))
        bg_offset = rng.normal(0.0, sigma * 0.5)
        for i, vid in enumerate(VARIANT_IDS):
            rows.append(
                {
                    "background_id": bg,
                    "variant_id": vid,
                    "site_key": smap[vid],
                    "wt_score": 0.0,
                    "variant_score": float(q[i] + noise[i] + bg_offset),
                }
            )
    return pd.DataFrame(rows, columns=["background_id", "variant_id", "site_key", "wt_score", "variant_score"])


def generate_unstable(seed=SEED):
    """VC-B-unstable: B05-B08 reverse the top-30 base-quality variants."""
    rng = np.random.default_rng(seed)
    q = _base_quality(seed)
    smap = _site_map()
    spacing = 10.0 / len(VARIANT_IDS)
    sigma = 0.05 * spacing

    # Top 30 variants by base quality.
    top30 = set(
        int(i)
        for i in np.argsort(q)[::-1][:30]
    )

    rows = []
    for bg_idx, bg in enumerate(BACKGROUND_IDS):
        noise = rng.normal(0.0, sigma, size=len(VARIANT_IDS))
        bg_offset = rng.normal(0.0, sigma * 0.5)
        for i, vid in enumerate(VARIANT_IDS):
            score = q[i] + noise[i] + bg_offset
            if bg_idx >= 4 and i in top30:
                score = -q[i] + noise[i] + bg_offset
            rows.append(
                {
                    "background_id": bg,
                    "variant_id": vid,
                    "site_key": smap[vid],
                    "wt_score": 0.0,
                    "variant_score": float(score),
                }
            )
    return pd.DataFrame(rows, columns=["background_id", "variant_id", "site_key", "wt_score", "variant_score"])


def generate_scale_shift(seed=SEED):
    """VC-C-scale-shift: positive affine transform per background of VC-A."""
    stable = generate_stable(seed)
    rng = np.random.default_rng(seed + 1)
    a = rng.uniform(0.5, 3.0, size=len(BACKGROUND_IDS))  # a_b > 0
    c = rng.uniform(-2.0, 2.0, size=len(BACKGROUND_IDS))
    amap = {bg: float(a[i]) for i, bg in enumerate(BACKGROUND_IDS)}
    cmap = {bg: float(c[i]) for i, bg in enumerate(BACKGROUND_IDS)}

    out = stable.copy()
    out["variant_score"] = [
        amap[bg] * float(vs) + cmap[bg]
        for bg, vs in zip(out["background_id"], out["variant_score"])
    ]
    out["wt_score"] = [
        amap[bg] * float(ws) + cmap[bg]
        for bg, ws in zip(out["background_id"], out["wt_score"])
    ]
    return out


def generate_invalid(seed=SEED):
    """VC-D-invalid: duplicate pair + NaN so a validator rejects it."""
    # Start from the stable fixture, then inject a duplicate (background_id, variant_id)
    # and a NaN variant_score.
    df = generate_stable(seed)
    dup = df.iloc[[0]].copy()
    df = pd.concat([df, dup], ignore_index=True)
    idx = df.index[len(df) - 1]
    df.loc[idx, "variant_score"] = float("nan")
    return df


def _write_csv(df, path):
    # Deterministic byte-stable output: fixed column order, no index, fixed NaN text.
    df.to_csv(path, index=False, columns=["background_id", "variant_id", "site_key", "wt_score", "variant_score"], na_rep="NaN")


def write_examples(dir):
    """Write VC-A-stable.csv, VC-B-unstable.csv, VC-C-scale-shift.csv, VC-D-invalid.csv."""
    out = Path(dir)
    out.mkdir(parents=True, exist_ok=True)
    _write_csv(generate_stable(SEED), out / "VC-A-stable.csv")
    _write_csv(generate_unstable(SEED), out / "VC-B-unstable.csv")
    _write_csv(generate_scale_shift(SEED), out / "VC-C-scale-shift.csv")
    _write_csv(generate_invalid(SEED), out / "VC-D-invalid.csv")
