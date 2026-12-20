# Performance Evidence

Scope: acceptance gate A09 for variantcontext core panel search only. No prediction maps, pVEP maps, or epistasis logic are included.

## Method

The performance probe builds a synthetic stable-like score matrix with 12 backgrounds and 1000 variants using `numpy.random.default_rng(20261129)`. The matrix is converted through the production `ScoreMatrix` / `rank_within_background` path and then `search_minimal_panel` is run five times. P95 is computed from the five elapsed times with `numpy.percentile(..., 95)`. The gate passes when P95 is less than or equal to 10 seconds.

Commands:

```bash
python scripts/verify_synthetic.py --perf
python scripts/verify_synthetic.py --seeds 100
python -m pytest -q
```

## Environment (RC2 measured run)

| Field | Value |
|---|---|
| Date | 2026-12-20 |
| Host / CPU | Linux x86_64 VM, 4 CPUs |
| OS | Linux-7.0.0-58-generic-x86_64-with-glibc2.39 |
| Python | 3.12.3 |
| NumPy | 2.5.5 |
| pandas | 2.3.3 |
| SciPy | 1.18.1 |
| Commit | RC2 (see REVIEW_INDEX.md for the frozen commit) |

## Results (RC2 measured run, 2026-12-20)

Complete stdout of `python scripts/verify_synthetic.py --perf` (also in `release/evidence/perf.log`):

```
PERF_TIMES 2.402236s 2.013011s 1.936041s 1.722980s 2.596806s
PERF_P95 2.557892s
PERF_PASS
```

| Run | Elapsed |
|---|---:|
| 1 | 2.402236s |
| 2 | 2.013011s |
| 3 | 1.936041s |
| 4 | 1.722980s |
| 5 | 2.596806s |

| Metric | Value | Gate |
|---|---:|---|
| P95 | 2.557892s | <= 10 seconds |
| Result | PASS | PASS / FAIL |

This P95 (2.557892s) is the single RC2 figure used in README.md, this file, and RC2_VERIFICATION.md. Earlier RC1-era figures (0.873s, 1.724112s, 1.93s from separate runs under different VM load) are superseded by this measured run.

## Supporting results (RC2)

- Oracle agreement: `python scripts/verify_synthetic.py --seeds 100` -> `ORACLE_MATCH 100/100` (status, panel, and metric parity vs the independent oracle; see `release/evidence/oracle_100.log`).
- Full test suite: `python -m pytest -q` -> 78 passed (see `release/evidence/pytest_full.log`).
- Panel found on the perf matrix: size 7; subsets evaluated 3301 of 4095 (size-ascending exact search stops after first feasible size).
- Optimization note: precomputed full consensus/Top-K/per-background Top-K means; jaccard+regret filter before Kendall tau-b; tie-break ordering rounds metrics to 1e-12 (seed-64 float-noise tie).
