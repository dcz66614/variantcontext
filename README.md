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
