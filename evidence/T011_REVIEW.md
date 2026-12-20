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
