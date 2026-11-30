# Final Day-Ahead Residential PV Forecasting Release QA Report

**Project**: Adaptive Solar Performance & Loss Intelligence  
**Git Branch**: `showcase-v2` (uncommitted; `main` untouched)  
**Audit Scope**: Calendar-day boundary exactness (`00:00–24:00 IST` vs `(H-1:30, H:30]` IST), `D-1 06:00 UTC` issue-cutoff assumption, `D-1 00:00 UTC` vs `06:00 UTC` diagnostic cycle comparison, strict zero-leakage verification, identical-interval ERA5 vs ECMWF IFS parity, empirical prediction interval hygiene, live dashboard ground-truth verification, and full test/privacy confirmation.

---

## 1. Local Calendar-Day Boundary Audit (`00:00–24:00 IST` vs. `00:30–23:30 IST` ECMWF Buckets)

### Empirical Inspection
Because `Asia/Kolkata` is `UTC+05:30` and ECMWF IFS single runs step on exact UTC whole hours, each local target date `D` contains 24 forecast valid times from **`D 00:30 IST`** (`19:00 UTC D-1`, covering `23:30 D-1 → 00:30 D`) through **`D 23:30 IST`** (`18:00 UTC D`, covering `22:30 D → 23:30 D`).

We audited every single one of the **533 observed plant-days** across all three Lucknow installations:

| Plant ID | Observed Operating Span (IST) | Records in `23:30–24:00 IST` | Records in `00:00–00:30 IST` | Days Checked | Max Abs Diff: Sum(24 `(H-1:30, H:30]` Buckets) vs. Calendar `00:00–24:00 IST` Daily Total | Days with Diff > `1e-4 kWh` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `HOME_001` | `05:00 – 19:35` | 0 | 0 | 182 | `0.000033 kWh` | **0** |
| `HOME_002` | `05:05 – 19:35` | 0 | 0 | 184 | `0.000050 kWh` | **0** |
| `HOME_003` | `05:05 – 19:30` | 0 | 0 | 167 | `0.000050 kWh` | **0** |

### Verdict
- **No boundary correction required**: In Lucknow (`26.9° N`), 100% of solar generation occurs strictly between `05:00` and `19:35 IST`. Zero records and `0.000 kWh` ever occur between `23:30–24:00 IST` or `00:00–00:30 IST`.
- Therefore, summing the 24 hourly `(H-1:30, H:30]` IST targets matches the exact `00:00–24:00 IST` calendar-day generation total to rounding precision (`<= 0.00005 kWh`) across all 533 plant-days while eliminating the 30-minute phase error that naive `:00` bucketing would introduce against UTC-aligned ECMWF IFS radiation. *(Boundary clock-window note: bucket `00:30 IST` spans `23:30 D-1 → 00:30 D` in clock time, with `0.000 kWh` physical solar output year-round.)*

---

## 2. `D-1 06:00 UTC` Run Availability & `18:00 IST` Issue-Cutoff Assumption

- **Timing Arithmetic**: `D-1 06:00 UTC` equals `D-1 11:30 IST`, leaving **`6.5 hours`** between model initialization and the fixed `18:00 IST` (`12:30 UTC`) operational forecast issue cutoff.
- **Dissemination Delay Assumption**: ECMWF HRES global runs are typically disseminated **4–6 hours** after initialization (`10:00–12:00 UTC` = `15:30–17:30 IST`), leaving a **0.5–2.5 hour operational margin** before `18:00 IST`.
- **Explicit Limitation**: Open-Meteo's Single Runs API archives the model initialization timestamp (`run`), **not** the exact historical UTC timestamp when each archived file became publicly downloadable. Thus `D-1 06:00 UTC` availability before `18:00 IST` is explicitly documented as a reasonable operational **assumption**, not an audited historical delivery-time proof.

---

## 3. Diagnostic Cycle Comparison: `D-1 00:00 UTC` vs. `D-1 06:00 UTC` (Production Config Unchanged)

To evaluate the operational safety margin vs. forecast skill trade-off without changing our selected `06:00 UTC` configuration, we independently fetched and cached all **184 archived `D-1 00:00 UTC` runs** (`May 1 – Oct 31, 2026`, isolated in `data/residential_portfolio/processed/ecmwf_ifs_runs_00utc/`) and ran the identical May–Aug train / Sept val / Oct test pipeline:

- **Run Availability**:
  - `D-1 06:00 UTC` (`13.0–36.0 h` lead): **`184 / 184` (`100.0%`, `0` missing)**
  - `D-1 00:00 UTC` (`19.0–42.0 h` lead): **`184 / 184` (`100.0%`, `0` missing)**

| Plant ID | Cycle | Selected on Sept Val | Oct Hourly MAE | Oct Hourly $R^2$ | Oct Hourly WAPE | Oct Daily MAE | Oct Daily WAPE | Dissemination Margin Before `18:00 IST` |
| :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| `HOME_001` | `06:00 UTC` *(Prod)* | Ridge | 0.3853 kWh | **0.8048** | 23.4% | 3.39 kWh | 17.3% | ~0.5–2.5 h (tight) |
| `HOME_001` | `00:00 UTC` *(Diag)* | Random Forest | 0.3660 kWh | 0.7841 | 22.3% | 3.25 kWh | 16.6% | ~6.5–8.5 h (high) |
| `HOME_002` | `06:00 UTC` *(Prod)* | Ridge | **0.2156 kWh** | **0.8222** | **22.7%** | **1.57 kWh** | **14.1%** | ~0.5–2.5 h (tight) |
| `HOME_002` | `00:00 UTC` *(Diag)* | Ridge | 0.2231 kWh | 0.8003 | 23.6% | 1.78 kWh | 16.0% | ~6.5–8.5 h (high) |
| `HOME_003` | `06:00 UTC` *(Prod)* | Random Forest | **0.2813 kWh** | **0.7593** | **25.6%** | 3.41 kWh | 24.4% | ~0.5–2.5 h (tight) |
| `HOME_003` | `00:00 UTC` *(Diag)* | Random Forest | 0.2920 kWh | 0.7369 | 26.7% | 3.30 kWh | 23.6% | ~6.5–8.5 h (high) |

- **Finding**: `D-1 06:00 UTC` achieves **`+0.021` to `+0.022` higher hourly $R^2$** on every installation due to the 6-hour shorter lead time, while `D-1 00:00 UTC` remains a validated zero-missing-run fallback if an operational deployment requires a wider publication safety buffer before `18:00 IST`. Production configuration remains unchanged at `D-1 06:00 UTC`.

---

## 4. Zero-Leakage Predictor & Cutoff Audit

- **Feature Schema Inspection**: Confirmed zero target-day actuals, zero ERA5 columns, zero Global Tilted Irradiance (`GTI`), and zero `plant_id` in `DAY_AHEAD_FEATURES_WITH_LAGS` and `DAY_AHEAD_FEATURES_CROSS_SITE` (`prohibited_tokens = []`).
- **Counterfactual Cutoff Proof (Real `HOME_001` Data)**: Multiplying ALL actual energy records strictly after `2026-10-14 18:00:00 IST` (including late `D-1` evening and all of target day `2026-10-15`) by `500×` produced **`0.00e+00`** change in `lag1d_kwh_per_kwp`, `lag3d_mean_kwh_per_kwp`, and `lag7d_mean_kwh_per_kwp`.
- **Cross-Site LOPO & Interval Isolation**: Verified by `test_temporal_backtest_interval_test_isolation_and_lopo_zero_leakage` that October test targets never enter model fitting, model selection, or September quantile calibration.

---

## 5. Identical-Interval ERA5 vs. ECMWF IFS Parity Fix (Discrepancy Caught & Corrected)

### Discrepancy Found During Audit
In the initial `reports/day_ahead_forecast_benchmark.md` Section 3 comparison, the ERA5 diagnostic numbers came from the separate `:00`-aligned Phase III model (`333 / 357 / 290` Oct hours), whereas ECMWF IFS used `:30`-aligned buckets (`339 / 360 / 285` Oct hours). Comparing un-matched bucket boundaries confounded half-hour alignment differences with true NWP skill.

### Correction Applied
Added `_compute_matched_era5_reference()` inside `scripts/run_day_ahead_backtest.py` (keeping `src/residential_ml.py` untouched) to align ERA5 onto the **exact same `(H-1:30, H:30]` IST intervals, identical October test hours (`339 / 360 / 285`), and identical clean days (`27 / 29 / 5`)** as ECMWF IFS 06Z:

| Plant ID | Identical Test Obs | Matched ERA5 Ref Oct hMAE / $R^2$ / dMAE | ECMWF IFS 06Z Oct hMAE / $R^2$ / dMAE | True Matched Forecast Skill Gap (hMAE) |
| :--- | :---: | :---: | :---: | :---: |
| `HOME_001` | `339 h / 27 d` | `0.3653 kWh` / `0.8257` / `3.39 kWh` | `0.3853 kWh` / `0.8048` / `3.39 kWh` | **`+5.5%`** |
| `HOME_002` | `360 h / 29 d` | `0.1727 kWh` / `0.8759` / `1.18 kWh` | `0.2156 kWh` / `0.8222` / `1.57 kWh` | **`+24.8%`** |
| `HOME_003` | `285 h / 5 d` | `0.2140 kWh` / `0.8561` / `1.46 kWh` | `0.2813 kWh` / `0.7593` / `3.41 kWh` | **`+31.4%`** |

Updated `reports/day_ahead_forecast_benchmark.md`, `reports/day_ahead_forecast_summary.json`, `reports/figures/day_ahead_forecast_benchmark.png`, `README.md`, `presentation/day_ahead_forecasting_methodology.md`, and Slide 13 speaker notes with these exact matched figures.

---

## 6. Empirical Prediction Interval Audit & Terminology Hygiene

- **Calibration Isolation**: Quantiles computed strictly from September 2026 validation absolute residuals (`N = 27 / 26 / 30` daily samples; `379 / 371 / 282` daylight hourly samples); all lower bounds clipped at `0.0 kWh`.
- **October Held-Out Verification**:
  - `HOME_001`: 80% cov **`92.6%`** (width `13.64 kWh`), 90% cov **`100.0%`** (width `22.12 kWh`).
  - `HOME_002`: 80% cov **`96.6%`** (width `8.60 kWh`), 90% cov **`100.0%`** (width `15.28 kWh`).
  - `HOME_003`: 80% cov **`100.0%`** (`96.8%` all Oct days, width `12.83 kWh`), 90% cov **`100.0%`** (width `22.29 kWh`).
  - Pooled clean days: **80% → `95.1%`** (`11.18 kWh`), **90% → `100.0%`** (`18.89 kWh`); 11 kWp portfolio total: **`96.6%` / `96.6%`** (`27.99` / `30.19 kWh`).
- **Terminology Scan**: Automated regex scan across `reports/*.md`, `presentation/*.md`, `src/*.py`, and `README.md` confirmed **`0` improper claims** of `"guaranteed coverage"` or `"calibrated confidence interval"`. All outputs strictly use **"Empirical prediction interval"**.

---

## 7. Live Dashboard Ground-Truth Verification (Zero Placeholders)

- Static source scan of `src/residential_dashboard.py` confirmed zero hardcoded/placeholder forecast values.
- Live headless Chrome CDP DOM verification against `http://localhost:8501` confirmed **bit-for-bit exact matches** against `day_ahead_daily_test_intervals.parquet` for `2026-10-15`:
  - Portfolio Forecast: **`38.1 kWh`** · Portfolio Actual: **`40.5 kWh`**
  - `HOME_001` Forecast: **`16.33 kWh`** · `HOME_001` Actual: **`17.82 kWh`** · 80% Empirical Band: **`9.50–23.15 kWh`**
  - Provenance: **`2026-10-14 18:00 IST`** · Run **`2026-10-14T06:00:00Z`** · `ecmwf_ifs`.

---

## 8. Final Verification Suite Results

| Check | Result |
| :--- | :--- |
| **Day-Ahead Backtest Reproduction** (`scripts/run_day_ahead_backtest.py`) | Clean exit `0`; updated matched ERA5 parity figures & JSON |
| **14-Slide Presentation** (`scripts/generate_presentation.py`) | Regenerated cleanly (`14 slides`) |
| **Full Automated Test Suite** (`pytest -v`) | **`87 passed, 0 failed, 0 warnings`** |
| **Phase I Utility Integrity** (`scripts/verify_model_and_metrics.py`) | **EXACT MATCH**: `MAE = 0.0704 kW`, `RMSE = 0.1704 kW`, `R² = 0.7337`, `WAPE = 16.46%` |
| **Privacy & Serial Scan** | **`PII_LEAKS: []`** (zero personal names, addresses, credentials, or serials) |
| **Git Branch & Ignore Hygiene** | Branch `showcase-v2` (uncommitted; `main` untouched); raw exports, `plants.json`, `ecmwf_ifs_runs*`, and `.env` confirmed strictly gitignored |
