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
