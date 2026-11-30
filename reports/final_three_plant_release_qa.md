# Final Three-Plant Residential Solar ML Release QA Report

**Project**: Adaptive Solar Performance & Loss Intelligence  
**Git Branch**: `showcase-v2` (uncommitted; `main` untouched)  
**QA Scope**: Scientific accounting consistency, cross-plant LOPO zero-leakage audit, `HOME_003` data-quality sensitivity analysis, live browser visual & functional inspection across all 3 homes × 6 tabs, full test suite, Phase I utility integrity, and privacy/git hygiene.

---

## 1. Event Classification Accounting Fix (Exact 533 Plant-Day Reconciliation)

### Root Cause Identified
In the initial `investigate_portfolio_events()` implementation (`src/residential_ml.py`), unflagged normal operating days (`483` plant-days) were skipped via `continue` before building `category_counts`, which only tallied the **`50` flagged unusual plant-days** (`5 + 34 + 0 + 11 = 50`). Prose summaries then stated that "533 plant-days were classified into four categories," creating an accounting mismatch (`50 ≠ 533`).

### Correction Made
- Added a **mutually exclusive 5-category partition** (`ALL_PLANT_DAY_CATEGORIES`) across **all `533` observed plant-days** (`HOME_001: 182` + `HOME_002: 184` + `HOME_003: 167` = `533`), backed by runtime `assert` invariants (`sum(all_plant_days_classification_counts.values()) == total_plant_days_audited` and `normal + flagged == total`) and a dedicated automated regression test (`test_real_summary_event_partition_sums_exactly_if_present`).
- Updated `src/residential_ml.py`, `scripts/run_residential_pipeline.py`, `reports/residential_event_investigation.md`, `reports/residential_intelligence_summary.json`, `src/residential_dashboard.py` (Tab 4), `README.md`, and Slide 12 speaker notes.

### Verified Mutually Exclusive Partition (All 533 Audited Plant-Days)

| Mutually Exclusive Plant-Day Category | HOME_001 (182 d) | HOME_002 (184 d) | HOME_003 (167 d) | Portfolio Total | Share of 533 | Flagged Subset? |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| **Normal / within expected operating range** | 176 | 174 | 133 | **483** | 90.62% | No (Normal) |
| **Data-quality or communication issue** | 2 | 2 | 30 | **34** | 6.38% | Yes (Flagged) |
| **Insufficient evidence** | 2 | 5 | 4 | **11** | 2.06% | Yes (Flagged) |
| **Weather-consistent low generation** | 2 | 3 | 0 | **5** | 0.94% | Yes (Flagged) |
| **Unexplained candidate underperformance** | 0 | 0 | 0 | **0** | 0.00% | Yes (Flagged) |
| **TOTAL AUDITED PLANT-DAYS** | **182** | **184** | **167** | **533** | **100.00%** | **50 flagged / 483 normal** |

- **Exact Sum Verification**: `483 + 34 + 11 + 5 + 0 = 533` (`100.00%`). Flagged subset: `34 + 11 + 5 + 0 = 50` (`9.38%`).
- **Diagnostic Nuance (`HOME_002` on `2026-09-26`)**: On Sept 26 (`0.48 kWh`, `41.1 mm` storm), `HOME_002`'s first reading occurred at `10:25 AM` (`7.42` trusted daylight hours, 0 gaps thereafter). Our conservative `<8.0 h` partial-day rule classified it as `Data-quality or communication issue` rather than guessing whether `06:00–10:25` was late dark-sky inverter startup or a logger outage.
- **Sub-Daily Streaks (Reported Separately, Never Double-Counted in Day Totals)**: `55` midday zero-output streaks (`≥30 min` between `09:00–15:55`), separating monsoon storm days from clear-sky candidate residential grid outages / anti-islanding shutdowns (e.g., `HOME_001` on `2026-05-17 12:05–13:00`).

---

## 2. Cross-Plant Leave-One-Plant-Out (LOPO) Methodology & Zero-Leakage Audit

Every requirement in Experiment B (`src/residential_ml.py::evaluate_cross_plant_generalization`) was audited both by code inspection and by a **counterfactual adversarial perturbation proof** on the real 3-plant dataset (`6,518` clean daylight hours):

| Leakage / Methodology Check | Verification Result | Evidence |
| :--- | :---: | :--- |
| Zero held-out plant records in training | **PASS** | `tr_df = model_df[model_df["plant_id"] != held_out_plant]` with explicit `assert held_out_plant not in set(train_plants)` and disjoint index assertion. |
| Zero held-out plant influence on preprocessing/scaling | **PASS** | `StandardScaler` inside `Ridge Regression` Pipeline and all tree estimators are instantiated fresh per fold and fitted exclusively on `tr_df`. |
| Zero held-out plant influence on model selection | **PASS** | `_select_model_on_training_plants_only()` creates an internal 80/20 chronological split strictly inside the 2 training plants to pick `internal_val_selected_model`. |
| `plant_id` excluded from predictors | **PASS** | Explicit `assert "plant_id" not in RESIDENTIAL_FEATURES` and `plant_id` absent from `SCALE_INVARIANT_FEATURES`. |
| Valid use of `installed_dc_kwp` across 3 kWp ↔ 5 kWp | **PASS** | `CapacityScaledRegressor` fits inner models on specific yield (`y / installed_dc_kwp`) using only scale-invariant weather/geometry/time features, then multiplies by `installed_dc_kwp` at inference (preventing zero-variance extrapolation in Exp 3 when both training plants are 3 kWp). |
| **Counterfactual Adversarial Perturbation Proof** | **PASS** | Perturbing the held-out plant's target `y` by **`999× + 500`** changed held-out predictions by **`0.00e+00`** (`HOME_001`), **`1.11e-15`** (`HOME_002`), and **`8.88e-16`** (`HOME_003`) (1 float64 ULP from multithreaded RF tree summation) and preserved identical `internal_val_selected_model` on all 3 folds (`test_lopo_counterfactual_zero_held_out_leakage`). |
| Scope & Forecasting Honesty | **CONFIRMED** | Experiment B measures **transfer to an unseen residential installation under historical Open-Meteo ERA5 reanalysis**, **NOT** future day-ahead NWP forecasting. All 3 installations are in Lucknow (`N = 3`), so `is_statistically_limited = True` is enforced across JSON, reports, slides, and dashboard. |

### Verified LOPO Results (Unchanged — Zero Defects Found in Modeling Core)

| Experiment | Train Plants | Held-Out Unseen Plant | Train-Only Selected Model | Unseen MAE (kWh) | NMAE (% DC) | RMSE (kWh) | Unseen $R^2$ | WAPE (%) | Daily MAE (kWh) | Mean Bias (kWh) |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Exp 1 | `HOME_001 + HOME_002` | `HOME_003` (3 kWp) | Random Forest | 0.1789 | 5.96% | 0.2564 | **0.8821** | 17.8% | 1.32 | -0.1064 |
| Exp 2 | `HOME_001 + HOME_003` | `HOME_002` (3 kWp) | Random Forest | 0.1571 | 5.24% | 0.2409 | **0.8838** | 16.7% | 1.04 | +0.0195 |
| Exp 3 | `HOME_002 + HOME_003` | `HOME_001` (5 kWp) | HistGradientBoosting | 0.2567 | 5.13% | 0.3825 | **0.8917** | 17.2% | 1.94 | +0.1389 |

---

## 3. Data-Quality Limitations Investigation (`HOME_003` Gaps, Partial Days & Quantisation)

### A. Hourly ML Exclusion Audit (`prepare_residential_modeling_frame`)
To prevent gaps and partial hours from corrupting model training or evaluation metrics, every hourly bucket with `<50%` trusted duration OR any daytime gap (`>10 min`) is strictly excluded:

| Plant ID | Total Hourly Buckets | Daylight Hours | Excluded (`<50%` Coverage) | Excluded (Daytime Gap Hour) | Clean Modeled Hours | % of Daylight Retained |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| `HOME_001` | 2,610 | 2,449 | 110 | 14 | **2,325** | 94.9% |
| `HOME_002` | 2,637 | 2,483 | 102 | 7 | **2,374** | 95.6% |
| `HOME_003` | 2,272 | 2,150 | 145 | **186** | **1,819** | **84.6%** |

- **Why ML Metrics Are Not Misled**: Excluding `331` compromised daylight hours on `HOME_003` guarantees that `HOME_003`'s `1,819` modeled hours reflect genuine, complete hourly energy integration. However, the reduced May–Aug training volume (`1,263 h` vs `1,637–1,669 h` on peers) makes tree models slightly more sensitive to October seasonal shift (`HOME_003` Oct Test: HistGBR `R² = 0.7493` vs Ridge `R² = 0.8461`).

### B. Impact of `HOME_003`'s 254 Gaps (`92.04 kWh` Excluded UB) & Partial Days on Cross-Plant Comparisons
- **Partial Days (`<8.0` trusted daylight hours)**: `HOME_001 = 0`, `HOME_002 = 1` (`2026-09-26`), `HOME_003 = 8` (`2026-05-18`, `06-19`, `09-02`, `09-08`, `09-09`, `09-29`, `10-10`, `10-11`).
- **Sensitivity Comparison (All 165 Common Days vs. 43 Strictly Gap-Free Complete Common Days)**:

| Comparison Basis | Common Days | HOME_001 Mean (kWh/kWp) | HOME_002 Mean (kWh/kWp) | HOME_003 Mean (kWh/kWp) | Corr `H1↔H2` | Corr `H1↔H3` | Corr `H2↔H3` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| All overlapping calendar days | 165 | 3.740 | 4.000 | 4.005 | 0.9624 | 0.7684 | 0.7476 |
| **Strictly gap-free complete days** (`≥8 h`, `0` gaps all 3) | **43** | **3.953** | **4.192** | **4.631** | **0.9684** | **0.9808** | **0.9632** |

- **Scientific Conclusion**: Unadjusted daily energy totals on `HOME_003` (`4.005 kWh/kWp`) **understate** its true gap-free productivity (`4.631 kWh/kWp`, `+15.6%`) and artificially depress its daily correlation with peers from **`0.963–0.981`** down to `0.748–0.768`. Reporting both raw trusted totals and gap-free sensitivity side by side prevents misinterpreting `HOME_003`'s telemetry losses as inverter underperformance.

### C. Source Quantisation Impact (`100 W` on `HOME_001` vs. `10 W` on `HOME_002`/`HOME_003`)
- On `HOME_001`'s 100 W step size, uniform rounding std is `28.9 W` per 5-minute reading, averaging over 12 samples/hour to `8.33 W` (`0.0083 kWh/h`) uncorrelated noise, with worst-case systematic floor bias `≤ 0.05 kWh/h` (matching the empirical `-2.40%` 7-day counter difference). Compared to `HOME_001`'s October Test MAE (`0.3175 kWh/h`), 100 W quantisation is a minor secondary factor compared to ~11 km ERA5 cloud-cover uncertainty.

---

## 4. Live Browser Visual & Functional Dashboard Inspection

Inspected the live Streamlit application at `http://localhost:8501` via headless Chrome DevTools Protocol (`scripts/qa_residential_browser.py`) across **all 3 installations × all 6 tabs (18 live browser states)** and visually reviewed all 6 captured PNG screenshots:

### Issues Caught & Fixed During Live QA
1. **Stale Sidebar & Overview Copy (`app.py`)**: The sidebar Residential summary box still displayed pre-upgrade single-home metrics (`8,524 Rows (59 Days)`, `Sep 1 – Oct 29, 2026`, `Test R² 0.868`) and the Overview Phase III card still read `"Phase III: Live Edge Forecasting — Planned Roadmap"`. Updated both to reflect the exact three-plant May–Oct 2026 metrics (`79,788 Rows`, `533 Plant-Days`, `Unseen LOPO R²: 0.882 – 0.892 (N=3)`).
2. **Plotly Legend / Title Overlap (`src/residential_dashboard.py`)**: Live screenshots of Tab 2 (`HOME_002`) and Tab 4 (`Sept 25–26`) revealed horizontal Plotly legends overlapping subplot titles, plus a duplicated `"Classification: Weather-consistent low generation"` prefix. Adjusted chart margins, moved legends cleanly above/outside titles, and deduplicated the banner text.

### Verified Live Browser Checklist (18 / 18 States Passed, Zero Tracebacks)
- **Provenance Badges**: Confirmed all 4 honest pills visible (`HISTORICAL PORTAL EXPORT (NOT LIVE API)`, `OPEN-METEO ERA5 REANALYSIS`, `EXPECTED GENERATION (NOT FORECAST)`, `SOLARMAN API · OPTIONAL / OFFLINE`). Zero misleading live-data indicators.
- **`HOME_001` (5 kWp)**: Verified `5.0 kWp`, `5.0 kW AC`, `182 Days`, `3,495 kWh`, `3.70 kW`, `0.318 kWh/h` (`R² 0.852`), LOPO `R² 0.892`, `23 Gaps >10m`, and 7-day electrical CSV tab.
- **`HOME_002` (3 kWp)**: Verified `3.0 kWp`, `Inverter AC: Unknown`, `184 Days`, `2,245 kWh`, `3.12 kW`, Ridge `0.197 kWh/h` (`R² 0.844`), LOPO `R² 0.884`, `16 Gaps >10m`.
- **`HOME_003` (3 kWp)**: Verified `3.0 kWp`, `Inverter AC: Unknown`, explicit `⚠️ Representative Shared Grid Point` notice, `167 Days`, `1,988 kWh`, `2.74 kW`, HistGBR `0.279 kWh/h` (`R² 0.749`), LOPO `R² 0.882`, `254 Gaps >10m`.
- **Tab 4 Event Accounting**: Confirmed all 5 mutually exclusive categories render cleanly summing to **`533 / 533`** (`483` normal + `50` flagged).
- **Screenshots Captured**: `reports/figures/residential_qa_1_portfolio_home1.png` through `residential_qa_6_electrical_csv.png`.

---

## 5. Final Verification Suite Results

| Check | Command | Verified Result |
| :--- | :--- | :--- |
| **Full Automated Test Suite** | `pytest -v` | **82 passed, 0 failed, 0 warnings** (includes Phase I, Phase II, showcase-v2, SOLARMAN client, and Phase III + new QA counterfactual leakage & 533-day partition tests) |
| **Phase I Utility Integrity** | `python scripts/verify_model_and_metrics.py` | **EXACT MATCH**: Test MAE = `0.0704 kW`, RMSE = `0.1704 kW`, R² = `0.7337`, WAPE = `16.46%` (10-feature Random Forest completely untouched) |
| **Residential Pipeline Reproduction** | `python scripts/run_residential_pipeline.py` | Clean exit `0`; deterministic reproduction of all Parquets, JSON, 5 figures, and 6 Markdown reports |
| **13-Slide Presentation** | `python scripts/generate_presentation.py` | Regenerated `presentation/Adaptive_Solar_Performance_Loss_Intelligence_Evaluation.pptx` (13 slides) |
| **Privacy & Serial Scan** | Automated scan across `README.md`, `plants.template.json`, `reports/`, `presentation/`, `src/`, `scripts/` | **`PII_LEAKS: []`** (zero personal names, zero exact addresses, zero serial numbers) |
| **Git Status & Hygiene** | `git branch`, `git status -uall --short data/`, `git check-ignore -v` | Branch **`showcase-v2`** (uncommitted; `main` untouched); `data/home_havells/raw/home_1..3`, `data/residential_portfolio/metadata/plants.json`, and `.env` confirmed strictly gitignored |

---

## 6. Remaining Limitations (Honestly Documented for Viva)
1. **Single-City, Small Plant Sample (`N = 3`)**: Three Lucknow rooftops over 6 warm/monsoon months (May–October 2026) do not prove nationwide or winter generalization.
2. **Historical Reanalysis ≠ Day-Ahead Forecast**: Open-Meteo ERA5 (~11 km grid) cannot resolve sub-grid cumulus clouds or substitute for archived NWP forecast runs.
3. **Unknown Physical Metadata & Representative Weather Grid**: Inverter AC ratings for `HOME_002`/`HOME_003`, panel tilt/azimuth/shading for all 3 rooftops, and exact rooftop coordinates for `HOME_003` (using `HOME_002`'s representative grid cell) are unrecorded.
4. **No Ground-Truth Maintenance / Inverter Fault Logs**: Plant-level Excel exports lack `Inverter status` and grid voltage channels; anomalies remain **candidate** underperformance events, never confirmed hardware faults.
5. **Unequal Telemetry Completeness**: `HOME_003` starts May 18 (167 days) and experiences 254 daytime communication gaps (`92.04 kWh` excluded UB), requiring explicit gap-free filtering for fair hourly modeling and cross-plant comparisons.

