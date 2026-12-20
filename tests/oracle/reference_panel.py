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
