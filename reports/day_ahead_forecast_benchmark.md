# Day-Ahead Residential PV Forecasting Benchmark Report (ECMWF IFS HRES)

**Forecast Mode**: Fixed-Cycle Operational Day-Ahead Backtest (`ecmwf_ifs`, run `D-1 06:00 UTC` / assumed issue `D-1 18:00 IST`, lead `13–36 h`).  
**Principal Verification Target**: Actual measured 5-minute inverter generation integrated into exact `(H-1:30, H:30]` IST hourly kWh buckets and 24-hour summed daily kWh totals.  
**Chronological Partition**: Train **May–Aug 2026** · Validation & Uncertainty Calibration **September 2026** · Held-Out Test **October 2026**.  
**Strict Information Cutoff**: Zero target-day actuals, zero target-day ERA5 reanalysis variables, zero post-18:00 IST D-1 lags. Separate from both Phase I utility Random Forest and Phase III ERA5 expected-generation models.

---

## 1. Per-Plant Target Coverage & Exclusions Before Modeling

| Plant ID | Observed Days | Daylight Hours | Clean Modeled Daylight Hours | Excluded Daylight Hours (Gap / <50% Cov) | % Daylight Clean | Complete Clean Days (0 Gaps, ≥8h) |
| :--- | :---: | ---: | ---: | ---: | :---: | :---: |
| `HOME_001` | 182 | 2,502 | **2,378** | 124 | 95.04% | 163 |
| `HOME_002` | 184 | 2,523 | **2,413** | 110 | 95.64% | 172 |
| `HOME_003` | 167 | 2,289 | **1,849** | 440 | 80.78% | 49 |

---

## 2. Independent Per-Plant Day-Ahead Benchmark (Held-Out October 2026 Test)

Each installation's model was selected **strictly by lowest September 2026 Validation Hourly MAE** (never October test):

| Plant ID | Installed DC | Selected Model (Sept Val MAE) | Oct Hourly MAE (kWh) | Oct NMAE (% DC) | Oct RMSE (kWh) | Oct Hourly R² | Oct Hourly WAPE | Oct Daily MAE (kWh) | Oct Daily WAPE |
| :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `HOME_001` | 5 kWp | **Ridge Regression (ECMWF IFS)** | 0.3853 | 7.71% | 0.5014 | **0.8048** | 23.4% | **3.39** | **17.3%** |
| `HOME_002` | 3 kWp | **Ridge Regression (ECMWF IFS)** | 0.2156 | 7.19% | 0.2802 | **0.8222** | 22.7% | **1.57** | **14.1%** |
| `HOME_003` | 3 kWp | **Random Forest (ECMWF IFS)** | 0.2813 | 9.38% | 0.3624 | **0.7593** | 25.6% | **3.41** | **24.4%** |

### Full Four-Model Breakdown Per Installation (Validation vs. Held-Out October Test)

#### HOME_001 (5 kWp) — Selected on Sept Validation: **Ridge Regression (ECMWF IFS)**

| Model | Sept Val hMAE | Sept Val R² | Sept Val Daily MAE | Oct Test hMAE | Oct NMAE (% DC) | Oct Test RMSE | Oct Test R² | Oct Test hWAPE | Oct Daily MAE | Oct Daily WAPE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Time-of-Day Historical Baseline | 0.5674 | 0.4726 | 5.98 | 0.3941 | 7.88% | 0.4961 | 0.8090 | 24.0% | 2.40 | 12.2% |
| Ridge Regression (ECMWF IFS) ★ | 0.4501 | 0.6874 | 4.04 | 0.3853 | 7.71% | 0.5014 | 0.8048 | 23.4% | 3.39 | 17.3% |
| Random Forest (ECMWF IFS) | 0.4558 | 0.6666 | 4.29 | 0.3673 | 7.35% | 0.4956 | 0.8093 | 22.4% | 3.47 | 17.7% |
| HistGradientBoosting (ECMWF IFS) | 0.5412 | 0.5447 | 5.60 | 0.5582 | 11.16% | 0.6881 | 0.6324 | 34.0% | 6.15 | 31.4% |

#### HOME_002 (3 kWp) — Selected on Sept Validation: **Ridge Regression (ECMWF IFS)**

| Model | Sept Val hMAE | Sept Val R² | Sept Val Daily MAE | Oct Test hMAE | Oct NMAE (% DC) | Oct Test RMSE | Oct Test R² | Oct Test hWAPE | Oct Daily MAE | Oct Daily WAPE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Time-of-Day Historical Baseline | 0.3722 | 0.4745 | 3.18 | 0.2959 | 9.86% | 0.3962 | 0.6446 | 31.1% | 2.46 | 22.2% |
| Ridge Regression (ECMWF IFS) ★ | 0.3034 | 0.6712 | 2.55 | 0.2156 | 7.19% | 0.2802 | 0.8222 | 22.7% | 1.57 | 14.1% |
| Random Forest (ECMWF IFS) | 0.3034 | 0.6426 | 2.68 | 0.1876 | 6.25% | 0.2680 | 0.8374 | 19.7% | 1.40 | 12.6% |
| HistGradientBoosting (ECMWF IFS) | 0.3131 | 0.6182 | 2.84 | 0.2096 | 6.99% | 0.2848 | 0.8163 | 22.0% | 1.69 | 15.2% |

#### HOME_003 (3 kWp) — Selected on Sept Validation: **Random Forest (ECMWF IFS)**

| Model | Sept Val hMAE | Sept Val R² | Sept Val Daily MAE | Oct Test hMAE | Oct NMAE (% DC) | Oct Test RMSE | Oct Test R² | Oct Test hWAPE | Oct Daily MAE | Oct Daily WAPE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Time-of-Day Historical Baseline | 0.3741 | 0.4628 | 3.16 | 0.3043 | 10.14% | 0.4022 | 0.7036 | 27.7% | 1.12 | 8.0% |
| Ridge Regression (ECMWF IFS) | 0.3219 | 0.6394 | 2.59 | 0.2269 | 7.56% | 0.2949 | 0.8407 | 20.7% | 0.76 | 5.4% |
| Random Forest (ECMWF IFS) ★ | 0.3077 | 0.6401 | 2.56 | 0.2813 | 9.38% | 0.3624 | 0.7593 | 25.6% | 3.41 | 24.4% |
| HistGradientBoosting (ECMWF IFS) | 0.3474 | 0.5492 | 2.36 | 0.3930 | 13.10% | 0.4979 | 0.5456 | 35.8% | 5.07 | 36.3% |

---

## 3. Operational Day-Ahead Forecast (ECMWF IFS) vs. Identical-Target ERA5 Reanalysis Reference

To eliminate bucket-offset confounding (`:00` vs `:30` IST), the table below aligns Open-Meteo ERA5 reanalysis onto the **exact same `(H-1:30, H:30]` IST target intervals, identical October test rows (`n = 339 / 360 / 285` hours; `27 / 29 / 5` clean days), and identical evaluation definitions** as the ECMWF IFS day-ahead backtest (ERA5 is strictly a historical reanalysis diagnostic — **NOT** a day-ahead forecast and **NOT** observed rooftop weather):

| Plant ID | Matched Test Obs (h / clean d) | Day-Ahead ECMWF IFS Oct hMAE | Day-Ahead Oct R² | Day-Ahead Daily MAE | Matched ERA5 Ref Oct hMAE | Matched ERA5 Ref Oct R² | Matched ERA5 Daily MAE | True Forecast Skill Gap (hMAE) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `HOME_001` | `339 h / 27 d` | 0.3853 kWh | 0.8048 | 3.39 kWh | 0.3653 kWh | 0.8257 | 3.39 kWh | **+5.5%** |
| `HOME_002` | `360 h / 29 d` | 0.2156 kWh | 0.8222 | 1.57 kWh | 0.1727 kWh | 0.8759 | 1.18 kWh | **+24.8%** |
| `HOME_003` | `285 h / 5 d` | 0.2813 kWh | 0.7593 | 3.41 kWh | 0.2140 kWh | 0.8561 | 1.46 kWh | **+31.4%** |

- **Scientific Validation**: On identical test intervals across all three homes, true day-ahead ECMWF IFS forecasts exhibit a consistent **+5.5% to +31.4% higher hourly MAE** (`HOME_001`: `+5.5%`, `HOME_002`: `+24.8%`, `HOME_003`: `+31.4%`) than retrospective ERA5 reanalysis, cleanly isolating genuine 13–36 h NWP forecast uncertainty.

---

## 4. Clear-Sky vs. Cloudy-Sky Performance (Pooled October Held-Out Test)

| Forecast Sky Regime | Daylight Hours | Hourly MAE (kWh) | NMAE (% DC) | Hourly RMSE (kWh) | Hourly R² | Hourly WAPE (%) | Mean Bias (kWh) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Clear Sky (<25% Forecast Cloud, Dry) | 704 | 0.2718 | 7.36% | 0.3570 | 0.8551 | 21.1% | -0.1762 |
| Partly Cloudy (25-75% Forecast Cloud, Dry) | 128 | 0.3742 | 10.17% | 0.4986 | 0.6721 | 28.2% | -0.2225 |
| Cloudy / Wet (>75% Cloud or >0.1 mm/h Precip) | 152 | 0.3235 | 9.11% | 0.4397 | 0.7205 | 36.2% | -0.0739 |

---

## 5. Three-Plant Cross-Site Day-Ahead Generalization (Leave-One-Plant-Out, Zero Plant ID, Zero Site Lags)

> **Limited-Sample Caveat**: Evaluated across 3 Lucknow rooftop installations only. Provides credible local evidence of cold-start capacity-normalised day-ahead transfer (3 kWp <-> 5 kWp), NOT proven nationwide or multi-climate generalisation.

| Experiment | Train Plants | Held-Out Unseen Plant | Train-Only Selected Model | Unseen Oct hMAE (kWh) | Unseen Oct NMAE (% DC) | Unseen Oct R² | Unseen Oct Daily MAE | Unseen Oct Daily WAPE | Full May–Oct LOPO R² |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Exp 1 | `HOME_001 + HOME_002` | `HOME_003` (3 kWp) | **Ridge Regression (ECMWF IFS)** | 0.2416 | 8.05% | **0.8151** | 2.42 kWh | **17.4%** | 0.7489 |
| Exp 2 | `HOME_001 + HOME_003` | `HOME_002` (3 kWp) | **Random Forest (ECMWF IFS)** | 0.1678 | 5.59% | **0.8678** | 1.13 kWh | **10.1%** | 0.8753 |
| Exp 3 | `HOME_002 + HOME_003` | `HOME_001` (5 kWp) | **HistGradientBoosting (ECMWF IFS)** | 0.2932 | 5.86% | **0.8679** | 2.23 kWh | **11.3%** | 0.8756 |

- **Key Cold-Start Insight**: Pooling two homes' May–Sept daylight hours (~3,000–3,300 hours) without noisy single-site `D-1` lag features actually **improved** held-out October day-ahead accuracy across all three homes (`R² = 0.815–0.868`, `Daily WAPE = 10.1%–17.4%`), demonstrating that multi-home capacity-normalised pooling regularizes single-home monsoon noise and generalizes cleanly across `3 kWp ↔ 5 kWp`.

![Day-Ahead Benchmark](figures/day_ahead_forecast_benchmark.png)

![Cross-Site Day-Ahead LOPO](figures/day_ahead_cross_site_lopo.png)

---

## 6. External Dataset & Methodology References (Priority 7)

- **UPB-NLP PV-Generation-Dataset** ([github.com/upb-nlp/PV-Generation-Dataset](https://github.com/upb-nlp/PV-Generation-Dataset), CC BY 4.0): Two 50 kWp Romanian PV systems with 5-minute/hourly generation, archived weather forecasts, solar position features, and a multi-model forecasting toolkit. Referenced for archived-forecast feature design, strict chronology, and cross-site evaluation structure; intentionally **not** merged with Lucknow 3–5 kWp residential training corpora.
- **Ausgrid Solar Home Electricity Dataset (2010–2013)**: Retained strictly as a future multi-home residential generation-generalization reference; we explicitly do **not** claim its 2010–2013 records have matching archived ECMWF IFS single-run forecasts (which begin March 2024).

