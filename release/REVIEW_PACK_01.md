# REVIEW_PACK_01 — P055 VariantContext RC2 (commit 402171c967b43bb1e191f5077be813552590c222)


START FILE: .gitignore
SHA256: b118bf50de49f1db872e36b2d35d4972e8dc1f3ab6985ab63e570727fc2d6298
```
.venv/
__pycache__/
*.egg-info/
dist/
build/

```
END FILE: .gitignore


START FILE: .streamlit/config.toml
SHA256: 65f92ee0c8f0d64ade552dc031b2d5f3569c4a372fe7852b92ddfc3588694f62
```
[server]
address="127.0.0.1"
port=8501
headless=true

[browser]
gatherUsageStats=false

[client]
showErrorDetails=true

```
END FILE: .streamlit/config.toml


START FILE: LICENSE
SHA256: e68a17a3d34f1bd6dec759678fa4649f9f1e4fc2c91ea1030976d8c37e242382
```
MIT License

Copyright (c) 2026 P055 VariantContext contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

```
END FILE: LICENSE


START FILE: README.md
SHA256: 524351f0091bd596e72525c3042247396e4a6c4211ba62bd561a752a7dc90dd3
```
# VariantContext （变异背景镜）

VariantContext is a local analysis tool for asking whether a compact subset of supplied backgrounds preserves the ranking of existing variant scores. It transforms each variant/background score pair into a WT delta and per-background rank percentile, aggregates by median consensus, and uses split-first checks to report whether a panel is stable on the supplied data; it is not a variant-effect predictor and does not provide biological or clinical validation.

## Project facts

- Version: 0.1.0
- License: MIT
- Python: >=3.12
- Exact dependency freeze: `requirements.lock`
- Runtime dependencies: numpy 2.5.5 (BSD-3-Clause), pandas 2.3.3 (BSD-3-Clause), scipy 1.18.1 (BSD-3-Clause), streamlit 1.68.0 (Apache-2.0), plotly 6.9.0 (MIT)
- Development dependency: pytest 9.2.0 (MIT, dev only)
- Statuses: `PANEL_STABLE` / `NO_COMPACT_PANEL` / `NO_STABLE_PANEL` / `INVALID_INPUT`

## Quickstart

From the repository root:

### Install

```bash
python -m pip install -e ".[dev]"
```

### Run the UI

```bash
python -m streamlit run src/variantcontext/ui/app.py --server.address 127.0.0.1 --server.port 8501
```

### Test and verify

```bash
python -m pytest -q
python scripts/verify_synthetic.py --seeds 100
python scripts/verify_synthetic.py --perf
```

## Synthetic example walkthrough

The four example CSV files are synthetic and use seed 20261129. Load one file at a time in the UI, keeping one model/checkpoint/score/direction per run.

| Example | Demonstrates | Expected status/outcome |
|---|---|---|
| `examples/VC-A-stable.csv` | Stable compact panel | `PANEL_STABLE` |
| `examples/VC-B-unstable.csv` | Unstable compact panel search | `NO_COMPACT_PANEL` |
| `examples/VC-C-scale-shift.csv` | Scale-shift case | Same panel as `VC-A-stable.csv` |
| `examples/VC-D-invalid.csv` | Invalid input | `INVALID_INPUT` |

## Synthetic-data verification results

The following results were verified on synthetic data only; they are not claims of biological validity.

| Check | Verified result |
|---|---|
| Test suite | 78 passed |
| Oracle agreement | 100/100 seeds (status, panel, and metric parity) |
| Performance | 12x1000 P95 2.557892s (gate 10s; RC2 measured run, see evidence/PERFORMANCE.md) |

## Input format

Input is a long CSV with required columns `background_id`, `variant_id`, `wt_score`, and `variant_score`. Optional columns are `site_key`, `background_label`, and `sequence_sha256`.

```csv
background_id,variant_id,wt_score,variant_score
```

Constraints summarized here:

- 3-12 backgrounds
- 40-5000 variants
- One model/checkpoint/score/direction per run

Full contract: [docs/INPUT_SCHEMA.md](docs/INPUT_SCHEMA.md).

## Method summary

- WT delta: for each background and variant, subtract the WT score from the variant score to obtain `d*`.
- Per-background normalization: convert `d*` values within each background to per-background average-rank percentiles.
- Consensus: aggregate normalized ranks across backgrounds using the median consensus.
- Split-first ranking: use a site-grouped 70/30 split (seed 20261129); the holdout cannot influence panel selection or ranking.
- Panel search: perform exhaustive subset search (B<=12) and certify only when `tau_b>=0.90`, Top-K Jaccard>=0.90, and worst-background regret<=0.10.
- Failure reporting: return witnesses on failure so the reason for `NO_COMPACT_PANEL`, `NO_STABLE_PANEL`, or `INVALID_INPUT` can be inspected.

## Outputs and exports

Exports are deterministic and contain no timestamps:

- `variantcontext.report/v1` JSON (`panel.json`)
- `variant_metrics.csv`
- `panel.csv`
- `report.md`

## Limitations and scope boundary

- VariantContext analyzes existing prediction scores only.
- It does not perform variant-effect prediction.
- It does not generate pVEP sensitization maps and does not model epistasis.
- It is not clinical and must not be used as clinical evidence.
- `PANEL_STABLE` means ranking preservation on supplied data only; it is not experimental validation and is not a claim of biological validity.

## Privacy

The UI is local only, binds to `127.0.0.1`, has usage stats off, and makes no network calls at runtime. Input is held in session memory, and files are written only on explicit export/download.

## Project layout

```text
.
├── README.md
├── LICENSE
├── THIRD_PARTY_NOTICES.md
├── requirements.lock
├── docs/
│   └── INPUT_SCHEMA.md
├── examples/
│   ├── VC-A-stable.csv
│   ├── VC-B-unstable.csv
│   ├── VC-C-scale-shift.csv
│   └── VC-D-invalid.csv
├── scripts/
│   └── verify_synthetic.py
├── src/
│   └── variantcontext/
│       └── ui/
│           └── app.py
└── tests/
```

## License

VariantContext 0.1.0 is licensed under the MIT License. See `LICENSE`. Third-party dependency notices are summarized in `THIRD_PARTY_NOTICES.md`.

```
END FILE: README.md


START FILE: THIRD_PARTY_NOTICES.md
SHA256: 11e6a2b17495cc834f6316464a8366377935283ee3a09048011fbfffb0e33cdc
```
# Third-party notices

## Dependency notices

| Package | Version | License | Copyright holder line |
|---|---:|---|---|
| numpy | 2.5.5 | BSD-3-Clause | Copyright (c) 2005-2025 NumPy Developers |
| pandas | 2.3.3 | BSD-3-Clause | Copyright (c) 2008-2011 AQR Capital Management, LLC, Lambda Foundry, Inc. and PyData Development Team |
| scipy | 1.18.1 | BSD-3-Clause | Copyright (c) 2001-2002 Enthought, Inc., 2003-2025 SciPy Developers |
| streamlit | 1.68.0 | Apache-2.0 | Copyright (c) Streamlit Inc. |
| plotly | 6.9.0 | MIT | Copyright (c) Plotly, Inc. |
| pytest (dev only) | 9.2.0 | MIT | Copyright (c) 2004-2025 Holger Krekel and pytest-dev team |

No third-party code or model weights are vendored; dependencies are installed from PyPI.

Full license texts are in each package's distribution; this file is a notice summary.

```
END FILE: THIRD_PARTY_NOTICES.md


START FILE: docs/INPUT_SCHEMA.md
SHA256: 03deb64c253896ed77438b77b34132fd8f24741f7192c2d527b87ad50ef3623c
```
# VariantContext Input Schema

VariantContext consumes **existing** variant prediction scores only. This schema describes validated long-format score matrices for WT normalization, percentile ranks, minimal background-panel search, and holdout validation. It does not describe variant-effect prediction or model inference inputs.

## Input contract

The accepted input is a long-format pandas DataFrame equivalent to a CSV with exactly one row per `background_id` × `variant_id` pair.

Required columns:

| Column | Type | Requirement |
|---|---|---|
| `background_id` | str | Required; 3–12 distinct non-empty values |
| `variant_id` | str | Required; 40–5000 distinct non-empty values |
| `wt_score` | float | Required; numeric, finite, identical within each background within `1e-10` |
| `variant_score` | float | Required; numeric and finite |

Optional columns:

| Column | Type | Notes |
|---|---|---|
| `site_key` | str | Optional; mapped by `variant_id` into `ScoreMatrix.site_keys` |
| `background_label` | str | Accepted but not used by T002 validation |
| `sequence_sha256` | str | Accepted but not used by T002 validation |

Matrix rules:

- The matrix must be complete: every observed background has exactly the same variant set.
- Duplicate background × variant pairs are rejected.
- Missing pairs are rejected; no rows are inferred, imputed, or dropped.
- `NaN` and `Inf` are rejected in score columns.
- Scores must be numeric values; numeric-looking strings are not silently coerced.
- `wt_score` must be constant within each background using absolute tolerance `1e-10`.
- If `site_key` is present, each value must be a non-empty string, and each `variant_id` must have a single consistent `site_key` across backgrounds. If `site_key` is absent, grouping falls back to `variant_id`.

## Analysis metadata

One analysis run describes exactly one model, checkpoint, score, and direction. These values are passed as a metadata mapping to validation, not as CSV columns.

Required metadata keys:

| Key | Accepted value |
|---|---|
| `model_id` | one non-empty string |
| `checkpoint_id` | one non-empty string |
| `score_name` | one non-empty string |
| `direction` | `higher_is_better` or `lower_is_better` |

A metadata key containing multiple distinct values is rejected as a mixed model. A single-element list or set is accepted by unwrapping to its only distinct value.

Optional metadata key:

| Key | Rule |
|---|---|
| `top_k` | If present, must be an integer with `1 <= top_k <= variant_count` |

`top_k` range checking is part of input validation here; broader `AnalysisConfig` validation is performed elsewhere.

## Split-first ranking

- Train/holdout grouping is determined before percentile ranks are computed.
- Percentile ranks used for panel search are computed within the train set.
- Percentile ranks used for evaluation are computed within the holdout set.
- Holdout scores cannot influence the selected panel.

## Validation report

`validate_score_matrix(df, metadata)` returns a `ValidationReport`:

- `ok`: true only if validation found no errors.
- `errors`: list of structured `ValidationError(code, message)` objects.
- `background_count`: number of distinct valid background IDs.
- `variant_count`: number of distinct valid variant IDs.

Validation collects all detectable errors rather than stopping at the first one.

## Error codes

| Code | Trigger |
|---|---|
| `ERR_MISSING_COLUMN` | A required CSV/DataFrame column is absent |
| `ERR_EMPTY_ID` | `background_id` or `variant_id` is empty, whitespace-only, or non-string |
| `ERR_BACKGROUND_COUNT` | Distinct background count is outside 3–12 |
| `ERR_VARIANT_COUNT` | Distinct variant count is outside 40–5000 |
| `ERR_DUPLICATE_PAIR` | The same `background_id` × `variant_id` pair occurs more than once |
| `ERR_MISSING_PAIR` | At least one expected background × variant pair is absent |
| `ERR_WT_INCONSISTENT` | `wt_score` differs by more than `1e-10` within a background |
| `ERR_NON_NUMERIC` | A score value is not numeric |
| `ERR_NON_FINITE` | A score value is `NaN`, `Inf`, or `-Inf` |
| `ERR_MIXED_MODEL` | A metadata identity key contains multiple distinct values |
| `ERR_MISSING_METADATA` | A required metadata key is absent |
| `ERR_INVALID_METADATA` | Metadata is not a mapping or an identity value is not a non-empty string |
| `ERR_INVALID_DIRECTION` | `direction` is not one of the two allowed literals |
| `ERR_TOPK_RANGE` | Optional `top_k` is not an integer in `[1, variant_count]` |
| `ERR_SITE_KEY_INCONSISTENT` | `site_key` column is present and contains a blank/non-string value, or the same `variant_id` carries different `site_key` values across backgrounds |
| `ERR_SPLIT_IMPOSSIBLE` | Train/holdout split cannot be formed, e.g. there is only one site group or `holdout_fraction` yields no holdout or no train group |

No validation path fills missing scores, removes rows, merges models, or relaxes matrix completeness.

```
END FILE: docs/INPUT_SCHEMA.md


START FILE: environment.md
SHA256: 25d2224e722b3ac89cc24a083e4882d7016bcfe37d06807826f5901ef107e290
```
# Environment

## Measured VM Facts

- Python: 3.12.3
- pip: 24.0
- git: 2.43.0
- Platform: Linux x86_64
- CPUs: 4

## Dependency Versions

see requirements.lock

## Constraints

- Local-only Python tool.
- No paid dependencies.
- No GPU required.

## Measured dependency versions (coordinator-verified 2026-12-20)
- numpy 2.5.5, pandas 2.3.3, scipy 1.18.1, streamlit 1.68.0, plotly 6.9.0, pytest 9.2.0
- Full freeze: requirements.lock. Install: `pip install -e ".[dev]"` exit 0; pytest 1 passed.

```
END FILE: environment.md


START FILE: evidence/E2E_LOG.md
SHA256: 96dd89829d7a9b1aae358379622706b24e5d94bcc41f12973e63f2b6c14ffd33
```
# P055-T010 — Offline End-to-End & Privacy Gate — Evidence Log

## Method

This task validates the complete user flow (import → analysis → witness/result → export),
confirms zero external network dependency, verifies session clearing, and checks that
the Streamlit server binds to localhost only with telemetry disabled.

Validation is performed at two levels:

1. **Automated pytest suite** (`tests/e2e/test_offline_flow.py`) using Streamlit's
   `AppTest` harness for UI-level assertions and direct API calls for export/offline
   checks. Figure builders are called with their real signatures and asserted on
   content (heatmap axes carry real background/variant IDs, Top-K panel consensus
   is non-zero on VC-A, frontier plots points).
2. **Browser-level screenshot capture** (`scripts/capture_screenshots.py`) using
   Playwright Chromium against a headless Streamlit server on `127.0.0.1:8598`.
   Capture waits until all required result content is rendered (status, selected
   panel, thresholds, charts, witnesses, exports), grows the viewport to
   1600x7000 and expands Streamlit's inner scroll container so screenshots are
   not clipped, and validates PNG height > 2000px.

No external network requests are issued at runtime. Socket-level blocking in tests
proves that analysis, figure construction, and export succeed without outbound
connectivity. Source-code scanning ensures no hard-coded external URLs exist in
application code.

## Commands

```bash
# Full test suite (includes e2e tests)
python -m pytest -q

# Browser screenshot capture (requires playwright + chromium installed)
python scripts/capture_screenshots.py
```

## Results (RC2 measured run, 2026-12-20)

### pytest suite

```
78 passed in 18.97s
```

Full output: `release/evidence/pytest_full.log`. The e2e subset
(`tests/e2e/test_offline_flow.py`, 7 tests) covers: VC-A PANEL_STABLE flow with
selected panel visible, VC-B NO_COMPACT_PANEL + witnesses, VC-D INVALID_INPUT
with ERR_ codes, export roundtrip, offline socket-blocked run with real
figure-content assertions, clear session (including upload widget key
rotation), localhost bind config.

### Screenshot capture

```
[INFO] Capturing VC-A stable: clicking 'Example A' ...
[INFO] VC-A stable: status text 'PANEL_STABLE' detected
[INFO] VC-A stable: all required content rendered
[OK] VC-A stable: evidence/screenshots/vc_a_stable.png (349622 bytes)
[INFO] Capturing VC-B unstable: clicking 'Example B' ...
[INFO] VC-B unstable: status text 'NO_COMPACT_PANEL' detected
[INFO] VC-B unstable: all required content rendered
[OK] VC-B unstable: evidence/screenshots/vc_b_unstable.png (358406 bytes)
[INFO] Capturing VC-D invalid: clicking 'Example D' ...
[INFO] VC-D invalid: status text 'INVALID_INPUT' detected
[INFO] VC-D invalid: all required content rendered
[OK] VC-D invalid: evidence/screenshots/vc_d_invalid.png (195705 bytes)
[INFO] Screenshot capture complete; validating evidence.
[INFO] Evidence files:
  evidence/screenshots/vc_a_stable.png (349622 bytes, 1600x7000)
  evidence/screenshots/vc_b_unstable.png (358406 bytes, 1600x7000)
  evidence/screenshots/vc_d_invalid.png (195705 bytes, 1600x7000)
[INFO] All screenshots captured successfully.
```

Screenshot content verified visually by the coordinator: vc_a_stable.png shows
PANEL_STABLE, Selected panel B01 with panel reduction rate 87.5%, thresholds
table with measured values, rank heatmap (backgrounds B01–B08 on x, variants
on y), variant metrics, Train panel frontier, Top-K comparison with panel
consensus on the y=x line, and Exports including panel.csv. vc_b_unstable.png
shows NO_COMPACT_PANEL, failure witnesses (RANK_SHIFT entries with deltas),
thresholds with — for unevaluated metrics, infeasible frontier points, the
"no panel selected" Top-K annotation, and Exports.

### Evidence artifacts

| Artifact | Path | Bytes | Status |
|----------|------|------:|--------|
| VC-A stable screenshot | `evidence/screenshots/vc_a_stable.png` | 349622 | Captured (1600x7000) |
| VC-B unstable screenshot | `evidence/screenshots/vc_b_unstable.png` | 358406 | Captured (1600x7000) |
| VC-D invalid screenshot | `evidence/screenshots/vc_d_invalid.png` | 195705 | Captured (1600x7000) |
| Offline run log | `release/evidence/pytest_full.log` | — | 78 passed |

### Network & privacy checks

- External socket connections: **blocked and verified** (test `test_offline_no_external_requests`).
- Source URL scan: **no external URLs in code lines** (test `test_offline_no_external_requests`).
- Server bind address: `127.0.0.1` (test `test_server_binds_localhost_only`).
- Telemetry (`gatherUsageStats`): `false` (test `test_server_binds_localhost_only`).
- Local CSV data: never leaves the host (no upload/remote-write code paths exercised).

## Issue history

- T010 known display issue (thresholds "measured" column dash) was confirmed as
  T011 finding F-08 and **fixed** in the T011 fix round (thresholds table reads
  train/holdout metrics directly). RC2 additionally renders — per-cell for
  unevaluated (None) metrics. F-08 is resolved; no open display issues remain.
- RC1 final review (R1) found the RC1 screenshots clipped by Streamlit's inner
  scroll container and this log stale. RC2 capture grows the viewport, expands
  the scroll container, asserts required content before capture, and this log
  records the RC2 measured run above.

```
END FILE: evidence/E2E_LOG.md


START FILE: evidence/PERFORMANCE.md
SHA256: d834736305b9a365d188237552de77bc5bd4da9ebad41c41b0302804822579ae
```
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

```
END FILE: evidence/PERFORMANCE.md


START FILE: evidence/T011_REVIEW.md
SHA256: fe011984d0537f176d38c44ca16c719baeb92575a8fe2d0486921c4408caf9ac
```
# T011 Independent Review
Commit reviewed: 83e54bb
Reviewer model: Tencent Hunyuan Hy
## Findings
### F-01 [P0] Holdout variants influence train panel search through full-matrix ranking
- Location: `src/variantcontext/core/evaluate.py::run_analysis`; `src/variantcontext/core/rank.py::rank_within_background`
- Spec anchor: BOOK 6.4, BOOK 6.6, BOOK 9 A08
- Evidence: `run_analysis` computes `full_rank_matrix = rank_within_background(score_matrix)` before splitting, then creates `train_rank_matrix = subset_rank_matrix(full_rank_matrix, split.train_indices)`. `rank_within_background` computes percentile ranks over all variant columns using `rankdata(deltas[row_idx], method="average")` and `(ranks - 1.0) / (variant_count - 1)`. Therefore a train variant’s percentile changes depending on holdout variant scores even though holdout columns are later removed. `search_minimal_panel(train_rank_matrix, config)` then selects the panel using those holdout-influenced percentiles.
- Impact: Holdout data affects panel selection and metric values, violating holdout isolation and A08. This can produce optimistic or incorrect stable-panel decisions.
- Required fix: Split variants by `site_key` first, then compute ranks independently on the training columns for panel search and on the holdout columns for fixed-panel re-evaluation. No combined train+holdout rank matrix may be used for panel search, thresholds, or tie-breaks.

### F-02 [P1] NO_COMPACT_PANEL witnesses are generated from holdout-contaminated full matrix
- Location: `src/variantcontext/core/evaluate.py::run_analysis`, no-compact-panel branch
- Spec anchor: BOOK 6.4, BOOK 6.6, BOOK 9 A08
- Evidence: When training search fails, the code calls `build_no_compact_witnesses(full_rank_matrix, config)`. That matrix includes holdout variant columns because it was computed before splitting. The witness list can therefore include holdout variant IDs and holdout-derived percentile values.
- Impact: Holdout data is exposed in result evidence even when no holdout re-evaluation is supposed to occur. This violates isolation expectations and can make A08 fail independently of panel selection.
- Required fix: Generate no-compact-panel witnesses from the training-rank matrix only, or explicitly define a separate witness policy that does not include holdout variants.

### F-03 [P1] Candidate ordering rounds metrics before lexicographic tie-break
- Location: `src/variantcontext/core/panel_search.py::search_minimal_panel`
- Spec anchor: BOOK 6.5, BOOK 9 A04/A11
- Evidence: Feasibility checks use raw values, but candidate ordering uses `key = (size, -round(tau, 12), -round(jaccard, 12), round(regret, 12), panel, tuple(subset_indices))`. The frozen anchor specifies ordering by smallest size, then higher tau, higher jaccard, lower regret, then lexicographic IDs. The supplied anchor does not include the cited 1e-12 ordering tolerance.
- Impact: Two panels with genuinely different tau/jaccard/regret values can be treated as tied and resolved by lexicographic IDs, selecting a panel that is not the spec-defined minimum/optimal panel. This can cause oracle disagreement.
- Required fix: Compare raw metric values in the specified order. If a tolerance is intended, add it to the frozen spec and define a deterministic tolerance-based comparison rather than fixed-decimal rounding.

### F-04 [P1] `site_key` is used for splitting but not validated for presence or consistency
- Location: `src/variantcontext/core/validate.py::validate_score_matrix`; `src/variantcontext/core/schema.py::build_score_matrix`; `src/variantcontext/core/evaluate.py::_group_key`
- Spec anchor: BOOK 6.4, BOOK 5.3, BOOK 9 A08
- Evidence: Validation never inspects the optional `site_key` column. `build_score_matrix` silently accepts only values satisfying `isinstance(site_key, str) and site_key.strip()`, and keeps only the first non-empty key per variant: `and variant not in site_keys`. `_group_key` then falls back to the variant ID when no usable key exists.
- Impact: If `site_key` is present but blank, non-string, or inconsistent across backgrounds for the same variant, validation passes and grouping is silently wrong. Variants from the same site can be split across train and holdout, causing site-level leakage.
- Required fix: When `site_key` is present, validate that every variant has a non-empty string site key and that the key is consistent across all backgrounds. Only allow variant-ID fallback when the column is absent and the spec explicitly permits it.

### F-05 [P1] Split/config failures emit undeclared `ERR_INVALID_INPUT` code
- Location: `src/variantcontext/core/evaluate.py::_with_error`, `src/variantcontext/core/evaluate.py::run_analysis`
- Spec anchor: BOOK 5.3, `schema.ERROR_CODES`, BOOK 9 A01
- Evidence: `split_variants` raises `ValueError` for single-site-group inputs and invalid `holdout_fraction` extremes. `run_analysis` catches these and `_with_error` assigns `code = ERR_INVALID_INPUT` unless the message contains `"top_k"`. `ERR_INVALID_INPUT` is not defined in `schema.py` and is not present in `ERROR_CODES`.
- Impact: Consumers validating against the declared error-code contract receive an unknown code for valid failure paths such as single-site groups and holdout-fraction extremes.
- Required fix: Use a declared error code for split/config failures, or add and document a new code in `ERROR_CODES` plus the input contract.

### F-06 [P2] Internal Top-K tie-break uses index order instead of variant ID
- Location: `src/variantcontext/core/panel_search.py::_stable_topk_indices`
- Spec anchor: BOOK 6.5, BOOK 9 A03/A04
- Evidence: `_stable_topk_indices` uses `np.argsort(-values, kind="stable")[:k]`, which breaks equal-value ties by array index. `rank.topk_indices` specifies and implements ties by `variant_id` ascending. In the current `run_analysis` path variants are sorted lexicographically by `build_score_matrix`, so this is usually equivalent, but the helper itself does not enforce or use that contract.
- Impact: Latent incorrect Top-K, Jaccard, and regret behavior for tied scores if `search_minimal_panel` is called with an unsorted `RankMatrix` or if variant ordering changes.
- Required fix: Make all Top-K tie-breaking use variant IDs consistently, or explicitly enforce and validate sorted variant IDs at the start of panel search.

### F-07 [P2] Silent fallbacks can mask invalid witness or subset inputs
- Location: `src/variantcontext/core/witnesses.py::_topk_member_set`, `src/variantcontext/core/witnesses.py::build_witnesses`; `src/variantcontext/core/evaluate.py::_subset_array`
- Spec anchor: PLAN P055-T011 review scope, BOOK 9 A11
- Evidence: `_topk_member_set` swallows helper exceptions and falls back to `np.argsort(array)[::-1][:k_int]`, which does not follow the variant-ID tie rule. `build_witnesses` silently replaces an invalid/empty panel with all backgrounds via `_safe_indices(...) or all_indices`. `_subset_array` returns the original array unchanged when shape checks fail.
- Impact: Invalid indices or helper failures can produce plausible but incorrect witnesses or subsets instead of a clear error. Core path impact is limited because valid matrices are normally supplied.
- Required fix: Validate shapes and panel indices explicitly and fail loudly; remove non-spec fallback tie-breaking from witness generation.

### F-08 [P2] UI thresholds table measured column may show dash (unverified, plausible)
- Location: `app.py::_show_thresholds_and_measurements` metric-container lookup; file not included in reviewed source
- Spec anchor: BOOK 9 A12, BOOK 9 A05
- Evidence: This is the coordinator-noted candidate issue and cannot be directly confirmed from the supplied source. It is plausible because the core result metrics are exposed under long keys (`kendall_tau_b`, `topk_jaccard`, `worst_background_regret`) and aliases (`tau_b`, `jaccard`, `regret`) inside `train_metrics`/`holdout_metrics`; a UI lookup tied to a different metric-container structure can miss them and render a dash.
- Impact: Measured threshold values may be hidden from users, reducing UI evidence quality while leaving the computation correct.
- Required fix / confirmation evidence: Confirm by running the app with a known `AnalysisResult` containing non-null measured metrics and inspecting whether the thresholds table’s measured column shows numeric values or a dash; a UI unit test with fixed metrics such as tau/jaccard/regret values would also confirm it. Fix the lookup to use the actual result metric keys and nesting.

### F-09 [P3] Dead validation fallback/coercion helpers remain
- Location: `src/variantcontext/core/evaluate.py::_coerce_validation_report`, `src/variantcontext/core/evaluate.py::_fallback_validation`
- Spec anchor: PLAN P055-T011 review scope, BOOK 9 A11
- Evidence: `run_analysis` calls `_validate_input`, which directly calls `validate_score_matrix`. `_coerce_validation_report` and `_fallback_validation` are not used in the reviewed execution path.
- Impact: No current runtime effect, but dead fallback validators can drift from the authoritative validator and confuse future maintenance.
- Required fix: Remove them or mark them clearly as test-only utilities with no production path.
## Gate assessment
A01: FAIL — Core required checks exist, but `site_key` grouping is not validated and split/config failures use an undeclared error code.
A02: PASS — `wt_deltas` implements `d * (variant_score - wt_score)` with the direction multiplier correctly.
A03: PASS — Average ranks, median consensus, and all-tied constant tau handling are implemented; tie helper mismatch is latent P2 only.
A04: NOT VERIFIED — No oracle/test log was supplied; rounded metric ordering in F-03 could cause disagreement.
A05: NOT VERIFIED — Threshold comparisons are coded, but VC-A fixture/test log was not supplied and F-01 undermines isolation.
A06: NOT VERIFIED — No VC-B fixture/test log was supplied.
A07: NOT VERIFIED — Rank-based implementation is affine-invariant by inspection, but VC-C test evidence was not supplied.
A08: FAIL — Full-matrix ranking before split and no-compact witnesses from the full matrix violate holdout isolation.
A09: NOT VERIFIED — No performance benchmark/P95 log was supplied; B<=12 exhaustive search is bounded but unmeasured.
A10: PASS — Reviewed core modules show no network calls, external APIs, model inference, or out-of-scope algorithms.
A11: PASS — Sorting, seeded group shuffle, average ranks, and deterministic median logic are present; F-03 is deterministic but spec-wrong.
A12: NOT VERIFIED — `app.py` was not supplied; the thresholds-table dash issue remains plausible but unconfirmed.
## Verdict
FIXES_REQUIRED — P0=1, P1=4, P2=3, P3=1.

## Coordinator adjudication (2026-12-20)
- Reviewer independence note: alternative proxy models returned HTTP 429 and the Codex route was unavailable at review time; review ran in a fresh stateless session that never saw builder prompts. Findings below were each reproduced/adjudicated by the coordinator before fixing.
- F-01 ACCEPTED (P0): full-matrix ranking before split violates A08 strictly (holdout scores shift train percentiles). Fix: split first; rank train columns for search, holdout columns for evaluation.
- F-02 ACCEPTED (P1): no-compact witnesses must come from train matrix.
- F-03 PARTIALLY ACCEPTED (downgraded P2, documented): 1e-12 ordering tolerance implements BOOK 6.5 "仍相同" under float arithmetic; raw ordering broke A04 oracle agreement on seed 64 via 2e-16 summation noise. Keep tolerance, document anchor in code.
- F-04 ACCEPTED (P1): validate site_key presence/consistency when column present; new declared code ERR_SITE_KEY_INCONSISTENT.
- F-05 ACCEPTED (P1): declare split-failure code in schema ERROR_CODES (ERR_SPLIT_IMPOSSIBLE) and use it.
- F-06 ACCEPTED (P2): variant-ID tie-break in panel_search Top-K helper.
- F-07 ACCEPTED (P2): remove silent fallbacks; fail loudly.
- F-08 CONFIRMED (P2): screenshot evidence shows measured dash; fix thresholds table to read train/holdout metrics directly.
- F-09 ACCEPTED (P3): remove dead fallback/coercion helpers.

## Fix closure (coordinator-verified 2026-12-20)
- F-01 FIXED: split-first ranking (train ranks for search, holdout ranks for evaluation). A08 now holds by construction.
- F-02 FIXED: no-compact witnesses from train matrix.
- F-03 DOCUMENTED: 1e-12 ordering tolerance anchored to BOOK 6.5 "仍相同" in panel_search docstring; oracle agreement 100/100 preserved.
- F-04 FIXED: site_key validation with ERR_SITE_KEY_INCONSISTENT (+tests, 14 validator tests pass).
- F-05 FIXED: ERR_SPLIT_IMPOSSIBLE declared in schema ERROR_CODES and used; no ERR_INVALID_INPUT remains (grep-verified at closure).
- F-06 FIXED: variant-ID Top-K tie-break in panel_search.
- F-07 FIXED: witnesses fail loudly on invalid panel/shape; no argsort fallback.
- F-08 FIXED: thresholds table reads train/holdout metrics directly (train_measured/holdout_measured columns).
- F-09 FIXED: dead fallback/coercion helpers removed from evaluate.py.
- Retest: full suite 63 passed; ORACLE_MATCH 100/100 (split-first convention); PERF P95 1.93s PASS; E2E 7 passed; screenshots recaptured.
- Remaining P0/P1: none. Verdict: READY_FOR_T012.

## RC2 addendum (2026-12-20, after final review R1)

The figures above are the T011-era record. RC2 supersedes them: full suite
78 passed; ORACLE_MATCH 100/100 with metric parity; PERF P95 2.557892s PASS
(single RC2 measured run — see evidence/PERFORMANCE.md; the 1.93s figure
above was an earlier run under different VM load); screenshots recaptured
full-height (1600x7000) with required-content assertions. R1 blockers
(UI matrix orientation, selected-panel display, export ValidationReport
serialization, frontier split-first, CSV blank-ID handling, evidence
integrity) are addressed in RC2; see handoff/FINAL_REVIEW_R2_PACKAGE.md.

```
END FILE: evidence/T011_REVIEW.md
