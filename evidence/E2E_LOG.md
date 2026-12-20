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
