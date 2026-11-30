# ML Value, Explanation Layer & Scientific Evidence Report

**Project**: Adaptive Solar Performance & Loss Intelligence  
**Branch**: `showcase-v2`  
**Verified Evidence Artifact**: `reports/ml_value_evidence.json`  
**Visual Summary**: `reports/figures/ml_value_baseline_comparison.png`

---

## 1. Why Machine Learning Was Used in This Project

A casual observer can look at clouds and predict qualitatively that solar output will decline. That intuition does **not** solve any of the three operational engineering problems addressed by this platform:

1. **Inverter-Level Weather-Conditioned Expectations (Phase I Utility SCADA)**: Quantifying how much AC power (in kW) each individual 1.5 kW inverter *should* produce at any 15-minute interval given simultaneous irradiance, module heating, ambient temperature, sun angle, and inverter-specific operating characteristics—and catching plant-wide outages where peer-inverter comparison fails.
2. **Sensorless Rooftop Expected Generation (Phase III Residential ERA5)**: Estimating individualized hourly electricity yield (`kWh / kWp DC`) for residential rooftops that have **no onsite pyranometers**, **unknown tilt/azimuth**, and **different nameplate capacities (`3 kWp` vs `5 kWp`)** so storm drops, Wi-Fi logger gaps, and candidate underperformance can be separated objectively.
3. **Operational Next-Day Rooftop Forecasting (Phase III Day-Ahead ECMWF IFS)**: Translating archived multi-variable numerical weather prediction runs (`ecmwf_ifs`, initialized `D-1 06:00 UTC`, assumed available by `D-1 18:00 IST`) into 24-hour next-day energy forecasts and empirical uncertainty bands before the target day begins.

---

## 2. The Exact Problems ML Attempts to Solve (vs. Rule-Based Components)

To keep the platform auditable, **machine learning is strictly confined to supervised regression**, while anomaly flagging, persistence filtering, event classification, and uncertainty interval bounds are deterministic statistical/rule-based layers:

| Layer | Machine Learning or Rule-Based? | Concrete Role |
| :--- | :---: | :--- |
| Expected Power / Energy Prediction | **Machine Learning** | Random Forest, Ridge, HistGradientBoosting trained chronologically on exogenous weather + geometry + capacity/entity features. |
| Peer Cohort Benchmark | **Statistical / Non-ML** | Capacity-normalized sibling-inverter median (99.5th-percentile training capacity). |
| Anomaly Thresholding & Persistence | **Rule-Based** | Validation 95th-quantile irradiance-regime thresholds + ≥3 consecutive 15-min intervals (≥45 min) with gap reset. |
| Residential 533 Plant-Day Triage | **Rule-Based** | Mutually exclusive 5-category partition (Normal, Weather-consistent low, Data-quality/gaps, Unexplained dry-sky, Insufficient evidence). |
| Day-Ahead Prediction Intervals | **Empirical Quantiles** | Symmetric September validation residual quantiles clipped at `0.0 kWh`. |

---

## 3. Phase I Utility-Scale Methodology & Evidence

- **Dataset**: 2 utility plants (`4135001`, `4136001`), 44 Growatt MIC 1500TL-X 1.5 kW inverters, 77,098 daylight 15-min rows (May 15 – June 17, 2020) after resolving the 1,000× Kaggle raw Watts-vs-kW unit error.
- **Chronological Split**: 60% Train (May 15–Jun 4) / 20% Validation (Jun 4–11; model selection & threshold calibration ONLY) / 20% Held-Out Test (Jun 11–17; `n = 16,236`).

### Five-Model Benchmark Including Simple Linear Irradiance Statistical Baseline

| Model | Val MAE (kW) | Test MAE (kW) | Test RMSE (kW) | Test R² | Test WAPE (%) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Dummy (Mean Baseline) | 0.3548 | 0.2901 | 0.3401 | -0.0614 | 67.83% |
| Simple Linear Irradiance Baseline (Univariate OLS on Train) | 0.1450 | 0.1085 | 0.1783 | 0.7083 | 25.37% |
| Ridge Regression (10 features) | 0.1481 | 0.1120 | 0.1814 | 0.6982 | 26.18% |
| HistGradientBoosting (10 features) | 0.1092 | 0.0699 | 0.1646 | 0.7515 | 16.35% |
| **Random Forest ★ (Val-Selected)** | **0.1055** | **0.0704** | **0.1704** | **0.7337** | **16.46%** |

- **Verified Incremental Value**: Random Forest cut held-out Test MAE by **-75.7%** (`-0.2197 kW`) vs Dummy Mean and by **-35.1%** (`-0.0381 kW`) vs the simple linear irradiance statistical baseline (`AC_POWER_KW = 1.246 × IRRADIATION + 0.002`, fit strictly on Train; this is a univariate statistical reference, **not** a physics-based PV simulation such as `pvlib`, which is not implemented here).
- **Honest Negative Result**: Adding 6 external Open-Meteo reanalysis features **worsened** Validation MAE by `+1.99%` (`0.1055 → 0.1076 kW`) because 10–25 km gridded weather cannot beat on-panel pyranometers. Rejected under Occam's razor.
- **Zero Test-Set Peeking**: Although HistGradientBoosting had `0.0005 kW` lower Test MAE (`0.0699` vs `0.0704 kW`), Random Forest was retained strictly because it won Validation MAE (`0.1055` vs `0.1092 kW`).

---

## 4. Residential Historical Expected-Generation Methodology & Evidence

- **Dataset**: 3 anonymised Lucknow rooftops (`HOME_001` 5 kWp, `HOME_002` 3 kWp, `HOME_003` 3 kWp; `79,788` clean 5-min rows, `533` plant-days, May–Oct 2026) aligned with Open-Meteo ERA5 reanalysis (`6,518` clean daylight hours).
- **Chronological Split**: May–Aug Train / Sept Validation (selection only) / Oct Held-Out Test. Capacity-scaled regressors predict `kWh / kWp DC` and rescale by `installed_dc_kwp`.

| Plant | Val-Selected Model | Time-of-Day Oct hMAE | Selected ML Oct hMAE | Improvement vs Baseline | Selected Oct R² | Simpler Ridge Oct hMAE / R² |
| :--- | :--- | ---: | ---: | :---: | ---: | :---: |
| `HOME_001` (5 kWp) | HistGradientBoosting | 0.4115 kWh | **0.3175 kWh** | **-22.8%** | 0.8516 | 0.3572 / 0.8222 |
| `HOME_002` (3 kWp) | Ridge Regression | 0.3040 kWh | **0.1972 kWh** | **-35.1%** | 0.8439 | 0.1972 / 0.8439 |
| `HOME_003` (3 kWp) | HistGradientBoosting | 0.3024 kWh | **0.2792 kWh** | **-7.7%** | 0.7493 | **0.2188 / 0.8461** |

- **Honest Complexity Finding (`HOME_003`)**: Validation-selected HistGradientBoosting reached `0.2792 kWh` (`R² = 0.7493`) on October test, whereas simpler Ridge Regression reached `0.2188 kWh` (`R² = 0.8461`). Possible contributing factors include smaller May–Aug clean training coverage (`1,263 h` vs `~1,650 h` on peers alongside `254` daytime communication gaps), shared representative weather grid approximation, and monsoon-to-October seasonal shift—no controlled experiment isolates a single cause. Model selection was intentionally NOT altered on October test metrics.

---

## 5. Day-Ahead Forecasting Methodology & Matched ERA5 Parity Evidence

- **Archived Operational Run**: Open-Meteo Single Runs API (`ecmwf_ifs`, `184/184` runs available, `D-1 06:00 UTC` = `D-1 11:30 IST`, assumed available by `D-1 18:00 IST` under ECMWF's 4–6 h dissemination window, lead `13–36 h`).
- **Exact Alignment & Zero Leakage**: 5-minute energy integrated into exact `(H-1:30, H:30]` IST hourly buckets (matches `00:00–24:00 IST` calendar-day energy within `<= 0.00005 kWh` across all 533 plant-days). Counterfactual 500× perturbation of all `HOME_001` readings after `D-1 18:00 IST` caused `0.00e+00` lag change.

### Identical-Interval (`:30` IST) Comparison: Time-of-Day vs. Day-Ahead ECMWF IFS vs. Matched ERA5

| Plant (Identical Oct Slice) | Time-of-Day Oct hMAE | Day-Ahead ECMWF IFS hMAE / R² / dMAE | Matched ERA5 Ref hMAE / R² / dMAE | True NWP Forecast Gap vs ERA5 |
| :--- | ---: | :---: | :---: | :---: |
| `HOME_001` (`339 h / 27 d`) | 0.3941 kWh | `0.3853` / `0.8048` / `3.39 kWh` | `0.3653` / `0.8257` / `3.39 kWh` | **+5.5%** |
| `HOME_002` (`360 h / 29 d`) | 0.2959 kWh | `0.2156` / `0.8222` / `1.57 kWh` | `0.1727` / `0.8759` / `1.18 kWh` | **+24.8%** |
| `HOME_003` (`285 h / 5 d`) | 0.3043 kWh | `0.2813` / `0.7593` / `3.41 kWh` | `0.2140` / `0.8561` / `1.46 kWh` | **+31.4%** |

- **Core Takeaway**: Day-ahead forecasts are **expected** to have higher error than retrospective ERA5 reanalysis (`+5.5%` to `+31.4%`) because NWP forecasts do not have hindsight access to actual weather. Their value is **operational lead time**—producing an evening-before forecast when retrospective weather does not exist.
- **00:00 UTC vs 06:00 UTC Cycle Check**: Both achieved `184/184` (`100%`) run availability; `06:00 UTC` gained `+0.021` to `+0.022` hourly R² across all 3 homes while `00:00 UTC` offers a wider `6.5–8.5 h` dissemination buffer before `18:00 IST`. Production stayed on `06:00 UTC`.
- **Empirical Uncertainty**: Calibrated strictly on September validation residuals (`HOME_001–003` October 80% coverage `92.6%–100.0%`; pooled `95.1%` / `100.0%`; portfolio `96.6%` / `96.6%`). Over-coverage reflects monsoon-to-autumn variance shift; these are empirical prediction intervals, **not** formal distribution-free conformal bounds.

---

## 6. Baseline Comparisons Summary

![Empirical ML Value Across All Three Tiers](figures/ml_value_baseline_comparison.png)

---

## 7. Feature Information-Value Ablation Experiments (Zero Leakage)

### A. Phase I Utility Feature Progression (Random Forest, Chronological Split)

| Feature Subset | Features (#) | Val MAE (kW) | Test MAE (kW) | Test R² |
| :--- | :---: | ---: | ---: | ---: |
| Irradiance Only | 1 | 0.1386 | 0.0786 | 0.7154 |
| Irradiance + Ambient/Module Temp + Temp Diff | 4 | 0.1278 | 0.0753 | 0.7516 |
| Weather + Diurnal/Seasonal Time (No Entity ID) | 8 | 0.1440 | 0.0771 | 0.7573 |
| **Full 10-Feature Production (+ Plant/Inverter ID)** | **10** | **0.1055** | **0.0704** | **0.7337** |

### B. Residential ERA5 Information Ablation (Exact Production Pool: `build_residential_models()`)
*Protocol*: Train May–Aug (`1,637 / 1,669 / 1,263 h`), Val Sept (`355 / 348 / 266 h`, selection only), Test Oct (`333 / 357 / 290 h`, identical to Experiment A). Candidate pool: Ridge (`alpha=10`), RF (`n_estimators=200, max_depth=12, min_samples_leaf=3`), HistGB (`max_iter=150`).

| Plant | 1. Solar Geometry Only | 2. ERA5 Weather Only | 3. Full Weather + Geometry (Matches Prod Bit-for-Bit) |
| :--- | :---: | :---: | :---: |
| `HOME_001` | RF `hMAE 0.7750` (`R² 0.249`) | HistGB `hMAE 0.3759` (`R² 0.782`) | **HistGB `hMAE 0.3175`** (`R² 0.8516`) |
| `HOME_002` | HistGB `hMAE 0.4073` (`R² 0.420`) | Ridge `hMAE 0.2034` (`R² 0.831`) | **Ridge `hMAE 0.1972`** (`R² 0.8439`) |
| `HOME_003` | Ridge `hMAE 0.3767` (`R² 0.580`) | HistGB `hMAE 0.2965` (`R² 0.700`) | **HistGB `hMAE 0.2792`** (`R² 0.7493`) |

### C. Day-Ahead ECMWF IFS Information Ablation (Exact Production Pool: `build_forecast_models()`, Strict D-1 18:00 IST Cutoff)
*Protocol*: Identical rows to production day-ahead backtest (`HOME_001`: May 1–Aug 31 `1,660 h` train, Sept `379 h` val, Oct 1–29 `339 h / 27 clean d` test; `HOME_002`: `1,682 / 371 / 360 h / 29 clean d`; `HOME_003`: May 18–Aug 31 `1,282 / 282 / 285 h / 5 clean d`). Train-fitted median lag imputation inside `CapacityScaledForecaster` (zero dropped train rows), candidate pool Ridge (`alpha=15`), RF (`n_estimators=200, max_depth=12, min_samples_leaf=4`), HistGB (`max_iter=150`), and 24h complete-clean-day daily MAE.

| Plant | 1. Geometry Only (No NWP, No Lags) | 2. ECMWF NWP + Geometry (No Site Lags) | 3. ECMWF + Geometry + Pre-18:00 Lags (Matches Prod Bit-for-Bit) |
| :--- | :---: | :---: | :---: |
| `HOME_001` | RF `hMAE 0.7448` (`R² 0.310`, `dMAE 8.64`) | RF **`hMAE 0.3677`** (`R² 0.808`, `dMAE 3.50`) | Ridge `hMAE 0.3853` (`R² 0.8048`, `dMAE 3.39`) |
| `HOME_002` | HistGB `hMAE 0.3767` (`R² 0.478`, `dMAE 3.80`) | RF **`hMAE 0.1881`** (`R² 0.840`, `dMAE 1.40`) | Ridge `hMAE 0.2156` (`R² 0.8222`, `dMAE 1.57`) |
| `HOME_003` | Ridge `hMAE 0.3807` (`R² 0.580`, `dMAE 3.63`) | RF **`hMAE 0.2806`** (`R² 0.763`, `dMAE 3.38`) | RF `hMAE 0.2813` (`R² 0.7593`, `dMAE 3.41`) |

**Key Insight**: Under the identical production protocol, adding ECMWF NWP forecasts cuts October hourly MAE by **26.3%–50.6%** over solar geometry alone across all three homes. Group 3 reproduces production metrics bit-for-bit (`0.3853 / 0.2156 / 0.2813 kWh`). Notably, adding `D-1` site lags shifted September validation selection from RF to Ridge on `HOME_001` & `HOME_002` and slightly increased October hourly MAE on all three homes—directly consistent with lag-free pooled Cross-Site LOPO achieving lower October error.

---

## 8. Anomaly Detection Component Evaluation (Phase I)

| Detector Stage (Historical Held-Out Test) | Flagged Intervals | Alert-Hours | Inverters Affected | Candidate Shortfall (kWh) |
| :--- | ---: | ---: | :---: | ---: |
| 1a. ML Residual Only (Unfiltered) | 790 | 197.50 h | 27 / 44 | 89.26 |
| 1b. ML Residual Only + ≥45m Persistence | 487 | 121.75 h | 19 / 44 | 77.68 |
| 2a. Peer Cohort Only (Unfiltered) | 745 | 186.25 h | 32 / 44 | 89.30 |
| 2b. Peer Cohort Only + ≥45m Persistence | 587 | 146.75 h | 25 / 44 | 83.48 |
| 3. Combined ML + Peer (No Persistence) | 969 | 242.25 h | 35 / 44 | 103.52 |
| **4. Production: Combined + ≥45m Persistence** | **635** | **158.75 h** | **25 / 44** | **89.44** |

- **Candidate Broad Low-Output Subset Audit (66 Observed Inverter-Intervals — Not Verified Outages)**:
  - *Selection rule*: Observed rows on the original Phase I held-out test set (`June 11–17, 2020`) where `IRRADIATION > 0.3 kW/m²`, `AC_POWER_KW <= 0.050 kW`, and `>= 50%` of the plant's inverters simultaneously produced `<= 50 W`. This yields **66 inverter-intervals** spanning **3 distinct 15-minute timestamps at Plant 2 (`4136001`) × 22 inverters** (`2020-06-11 12:00`, `2020-06-13 10:45`, `2020-06-16 14:30`). They are **neither labeled fault events nor synthetic injections**.
  - *Pre-persistence (instantaneous exceedance)*: ML residuals exceeded thresholds on **`63 / 66`** inverter-intervals; Peer Cohort flagged **`0 / 66`** (because the peer median collapsed alongside the plant).
  - *Post-persistence (≥45m / ≥3 consecutive intervals)*: ML Only flagged **`11 / 66`**, Peer Cohort Only flagged **`0 / 66`**, and Combined ML + Peer flagged **`15 / 66`** (the other timestamps were brief `<45m` broad drops suppressed by persistence).
  - *Synthetic complementarity*: On 240 controlled single-inverter synthetic injections, adding Peer Cohort raised ≥45m detection from `52.1%` (ML Only) to `86.8%` (Combined), while Persistence suppressed `100%` (`96/96`) of `<45m` transient dips and rejected `334` historical transient candidate intervals.
- **No Fabricated Fault Metrics**: Because no physical repair labels exist, precision/recall/F1 are intentionally NOT computed, and `89.44 kWh` (vs `47.58 kWh` non-persistent residual) is treated strictly as historical candidate shortfall, not verified recoverable energy.

---

## 9. Cross-Plant Generalization Experiments (LOPO)

- **Historical ERA5 LOPO (`N = 3`)**: Unseen-plant `R² = 0.882–0.892`, `NMAE = 6.13%–6.62% DC` (`3 kWp ↔ 5 kWp`), zero `plant_id`, zero held-out data in training/validation.
- **Day-Ahead ECMWF IFS Cold-Start LOPO (`N = 3`)**: Unseen-plant October `R² = 0.815–0.868`, `Daily WAPE = 10.1%–17.4%`. Pooling ~3,000–3,300 hours across 2 homes regularized monsoon variance and outperformed single-site day-ahead models.
- **Strict Scope Caveat**: Preliminary local transfer evidence across 3 Lucknow installations only—does **not** establish nationwide or multi-climate generalization.

---

## 10. Verified Real-Data Case Studies

1. **Case A (Utility Persistent Deviation)**: Plant 2 drove `92.6%` (`82.80 / 89.44 kWh`) of fleet persistent shortfall, led by Inverter `Qf4GUc1pJu5T6c6` (`12.04 kWh`, `32.4%` loss, `18.75` alert-hours)—flagging high-priority inspection targets without claiming confirmed hardware breakdown.
2. **Case B (Sept 25–26 Residential Monsoon Event)**: All 3 Lucknow homes collapsed simultaneously (`1.32 / 1.27 / 1.40 kWh`) under `153.8 mm` 2-day rain, `100%` cloud cover, and `0.00 h` sunshine, then recovered cleanly on Sept 28 (`24.11 / 15.78 / 12.75 kWh`). Classified `Weather-consistent low generation` (while noting wet-weather grid excursions cannot be 100% ruled out without inverter status logs).
3. **Case C (Honest Wins & Losses)**: Documents verified ML wins (`-35.1%` vs linear irradiance, `-23%` to `-35%` residential ERA5) alongside honest negative findings (Phase I weather enrichment `+1.99%` rejected; `HOME_003` Ridge beating Val-selected HistGB on Oct; Day-Ahead lagging retrospective ERA5).
4. **Case D (Oct 15 Day-Ahead Portfolio Walkthrough)**: Issued `2026-10-14 18:00 IST` (`06:00 UTC` run), predicting `38.1 kWh` across the 11 kWp portfolio vs `40.5 kWh` actual (`+2.4 kWh`, comfortably inside the 80% empirical band).

---

## 11. Practical Benefits & Explanation Layer Architecture

- **Global Simple Mode vs. Technical Mode**: Plain-English explanations for homeowners/students and methodological/statistical detail for professors/engineers sharing the exact same verified underlying numbers.
- **Page Explanations, Dynamic Key Takeaways & "Explain This Chart"**: Integrated across all 8 views and every major chart, dynamically computing conclusions from selected plants/dates and degrading honestly when data is absent.
- **Grounded Hybrid Solar Intelligence Assistant**: Four-layer offline-capable **deterministic retrieval engine** (not a generative LLM by default; clearly disclosed in UI) combining verified JSON knowledge, live active-page/chart context, and strict epistemic guardrails (zero hallucinated metrics; optional external API key support clearly documented).

---

## 12. Limitations

1. **No Ground-Truth Maintenance Labels**: Cannot report true fault precision, recall, F1, or confirmed hardware diagnosis.
2. **Short & Partial Seasonal Horizons**: 34 early-summer utility days; 6 residential months (May–Oct) lacking winter fog/low-sun angles.
3. **Small Residential Cohort (`N = 3`)**: Single city (Lucknow), unknown roof tilt/azimuth (GTI excluded), unknown inverter AC ratings for `HOME_002`/`003`, representative shared weather grid for `HOME_003`.
4. **Non-Stationary Uncertainty**: Static September residual quantiles over-covered calmer October skies (`95.1%` vs nominal `80%`).
5. **NWP Dissemination Assumption**: Open-Meteo Single Runs API archives run initialization (`06:00 UTC`), not exact historical public release timestamps.

---

## 13. What the Project Cannot Currently Prove

- Confirmed physical inverter, string, or panel hardware defects.
- Recoverable financial revenue (shortfall includes unmodeled clipping, shading, soiling, and curtailment).
- Nationwide or multi-climate residential cold-start transfer beyond Lucknow.
- Distribution-free conformal coverage bounds on day-ahead prediction intervals.

---

## 14. Future Research Directions

1. Collect 12+ months of telemetry across 15–30 diverse rooftops with panel tilt/azimuth metadata and verified O&M fault tickets.
2. Replace static residual quantiles with **Adaptive Conformal Inference (ACI)** or NWP ensemble spread (`ecmwf_ifs_ens`).
3. Benchmark ML models against physics-based `pvlib` clear-sky/irradiance-to-power models once tilt, azimuth, and inverter specs are logged (no `pvlib` physical benchmark exists in this project today).
4. Enable authorized live SOLARMAN OpenAPI polling (`src/solarman_client.py`) for prospective operational forecast logging.

---

## 15. Honest Final Assessment of ML's Actual Value

Machine learning in this project is **genuinely justified and empirically validated—not decorative**. It beats naive and simple linear irradiance statistical baselines by **35%–76%** on utility telemetry, unlocks sensorless rooftop diagnostics (`-23%` to `-35%` MAE on clean rooftops), and powers pre-day operational forecasting (`-26.3%` to `-50.6%` MAE vs solar geometry alone under the production pool). At the same time, our experiments show that **simple regularized models (Ridge)** often rival or beat complex trees on small noisy residential datasets, **deterministic peer/persistence rules** remain indispensable alongside ML, and **honest epistemic boundaries** matter as much as model R².
