# Model Diagnostics & Four-Model Chronological Benchmark

**Project**: Adaptive Solar Performance & Loss Intelligence  
**Selected Model**: `Random Forest` (10-feature baseline pipeline; `models/best_solar_model.joblib`)  
**Selection Rule**: Lowest Validation MAE on the chronological 60/20/20 timestamp split  
**Target**: `AC_POWER_KW` (canonical kilowatts, `AC_POWER / 1000.0`)

---

## 1. Chronological Split & Zero-Leakage Verification

Splitting was performed strictly on **sorted unique timestamps** (`1,871` daylight timestamps across `77,098` rows), keeping all concurrent inverter readings at timestamp $t$ inside the same partition:

| Partition | Ratio | Unique Timestamps | Daylight Rows | Start Timestamp | End Timestamp |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **Train** | 60% | 1,122 | 44,966 | `2020-05-15T05:45:00.000000` | `2020-06-04T11:15:00.000000` |
| **Validation** | 20% | 374 | 15,896 | `2020-06-04T11:30:00.000000` | `2020-06-11T07:00:00.000000` |
| **Held-Out Test** | 20% | 375 | 16,236 | `2020-06-11T07:15:00.000000` | `2020-06-17T18:45:00.000000` |

**Programmatic Split Integrity Audit (`verify_timestamp_split_integrity`)**:
- Train/Val timestamp overlap: `0`
- Val/Test timestamp overlap: `0`
- Train/Test timestamp overlap: `0`
- Strict temporal ordering (`max(Train) < min(Val)` and `max(Val) < min(Test)`): `True`
- Timestamp group cohesion violations: `0`
- Row count conservation: `True`

---

## 2. Four-Model Benchmark: Validation vs. Held-Out Test

All four models were fitted exclusively on the Training partition using identical 10-feature inputs (`IRRADIATION`, `AMBIENT_TEMPERATURE`, `MODULE_TEMPERATURE`, `TEMP_DIFF`, `sin/cos_time_of_day`, `sin/cos_day_of_year`, `PLANT_ID`, `SOURCE_KEY`).

### 2.1 Validation Split Performance (Model Selection Partition: Jun 4 – Jun 11, 2020; n = 15,896)

| Model | Val MAE (kW) | Val RMSE (kW) | Val $R^2$ | Val WAPE (%) | Mean Bias (kW) | Selection Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Dummy (Mean Baseline) | 0.3548 | 0.4038 | -0.0051 | 73.79% | +0.0287 | Evaluated |
| Ridge Regression | 0.1481 | 0.2541 | 0.6021 | 30.80% | +0.0431 | Evaluated |
| HistGradientBoosting | 0.1092 | 0.2139 | 0.7181 | 22.70% | -0.0008 | Evaluated |
| Random Forest | 0.1055 | 0.2127 | 0.7210 | 21.95% | +0.0040 | **Selected (Lowest Val MAE)** |

### 2.2 Held-Out Test Split Performance (Unseen Future Week: Jun 11 – Jun 17, 2020; n = 16,236)

| Model | Test MAE (kW) | Test RMSE (kW) | Test $R^2$ | Test WAPE (%) | Mean Bias (kW) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Dummy (Mean Baseline) | 0.2901 | 0.3401 | -0.0614 | 67.83% | +0.0818 |
| Ridge Regression | 0.1120 | 0.1814 | 0.6982 | 26.18% | +0.0266 |
| HistGradientBoosting | 0.0699 | 0.1646 | 0.7515 | 16.35% | -0.0064 |
| **Random Forest** | **0.0704** | **0.1704** | **0.7337** | **16.46%** | **-0.0029** |

![Four-Model Chronological Comparison](figures/diagnostics_model_comparison.png)

### 2.3 Honest Selection Defense (Why Random Forest Was Retained Over HistGradientBoosting)
- On the **Validation partition**, Random Forest achieved the lowest MAE (`0.1055 kW`), lowest RMSE (`0.2127 kW`), highest $R^2$ (`0.7210`), and lowest WAPE (`21.95%`), outperforming HistGradientBoosting (`Val MAE = 0.1092 kW`), Ridge (`0.1481 kW`), and Dummy (`0.3548 kW`).
- On the **Held-Out Test partition**, HistGradientBoosting achieved slightly better aggregate metrics (`Test MAE = 0.0699 kW`, `R² = 0.7515`) than Random Forest (`Test MAE = 0.0704 kW`, `R² = 0.7337`, a `0.5 W` MAE difference).
- **Methodological Integrity**: Random Forest is **intentionally retained** without switching or retuning against the test set. Changing model choice after inspecting held-out test metrics constitutes test-set leakage and invalidates out-of-time evaluation.
- Notice also that Validation MAE (`0.1055 kW`) is higher than Test MAE (`0.0704 kW`) across all three learned models because Plant 2 experienced even heavier midday zero-power outages during the Validation week (`32.3%` high-sun near-zero rows in Val vs `27.9%` in Test).

---

## 3. Actual vs. Predicted Power & Residual Bias Diagnostics

Residual convention: $\text{Residual} = \hat{P}_{\text{expected}} - P_{\text{actual}}$. Positive residuals indicate the model predicted more power than observed (candidate underperformance); negative residuals indicate actual generation exceeded prediction.

| Slice | n | Mean Bias (kW) | Median Res (kW) | Std (kW) | IQR (kW) | Skewness | P05 (kW) | P95 (kW) | P99 (kW) | Within ±50 W | Within ±100 W |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Validation Overall | 15,896 | +0.0040 | -0.0005 | 0.2127 | 0.0533 | +0.60 | -0.3136 | +0.4052 | +0.8020 | 62.7% | 75.0% |
| Test Overall | 16,236 | -0.0029 | -0.0037 | 0.1704 | 0.0348 | +1.23 | -0.1629 | +0.1630 | +0.7419 | 75.6% | 86.3% |
| Test — Plant 1 (4135001) | 7,986 | -0.0053 | -0.0012 | 0.0671 | 0.0297 | +7.42 | -0.0834 | +0.0533 | +0.1454 | 82.3% | 94.9% |
| Test — Plant 2 (4136001) | 8,250 | -0.0006 | -0.0069 | 0.2297 | 0.0384 | +0.78 | -0.3345 | +0.5501 | +0.7951 | 69.1% | 77.9% |

![Actual vs Predicted Power](figures/diagnostics_actual_vs_predicted.png)

![Residual Distribution and Irradiance Breakdown](figures/diagnostics_residuals_and_bias.png)

**Key Residual Findings**:
- **Near-Zero Overall Bias**: Overall test mean residual is `-0.0029 kW` (`-2.9 W`), with `75.6%` of all 16,236 test observations predicted within ±50 W (`±3.3%` of 1.5 kW nameplate) and `86.3%` within ±100 W.
- **Strong Positive Tail Skewness (`+1.23`)**: While median error is tiny (`-0.0037 kW`), the 99th percentile residual reaches `+0.7419 kW` (Plant 2 P99 = `+0.7951 kW`), directly corresponding to inverters dropping to near-zero AC power during strong sunlight.

---

## 4. Performance by Plant (Explaining the Plant 1 vs. Plant 2 Gap)

| Plant ID | Test Rows | MAE (kW) | RMSE (kW) | Test $R^2$ | WAPE (%) | Mean Bias (kW) | High-Sun Near-Zero Power (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Plant 4135001 | 7,986 | 0.0299 | 0.0673 | 0.9630 | 5.94% | -0.0053 | 0.65% |
| Plant 4136001 | 8,250 | 0.1096 | 0.2297 | 0.3812 | 30.94% | -0.0006 | 27.87% |

**Why Is Plant 2 Test $R^2$ Only `0.3812` While Plant 1 Is `0.9630`?**
- **Not a failure of solar physics modeling, but unmodeled operational outages**: During the held-out test week, `27.87%` of Plant 2 high-irradiance (`>0.5 kW/m²`) records produced `≤ 50 W` (vs `0.65%` in Plant 1). During the validation week, Plant 2 high-sun near-zero dropouts were even higher (`32.30%`), and during training `21.18%`.
- Because no exogenous weather predictor can anticipate sudden inverter trips or grid disconnects, the weather-conditioned model rightly predicts healthy expected power (`0.5–1.3 kW`) when actual output collapses to `0 kW`, creating massive squared errors that pull Plant 2's overall $R^2$ down to `0.3812`.
- **Diagnostic Decomposition (Transparent Check)**: Excluding `512` active-sunlight dropout intervals (`IRRADIATION > 0.2` and `AC_POWER_KW ≤ 0.05 kW`) in Plant 2 moves Plant 2's metrics from `MAE = 0.1096 kW, R² = 0.3812` to `MAE = 0.0757 kW, R² = 0.6522` (`WAPE = 20.05%`). Even on operating-only rows, Plant 2 remains noisier than Plant 1 (`MAE = 0.0299 kW, R² = 0.9630`), because Plant 2's training set itself contained historical outages that partially damped its learned expectations.

---

## 5. Performance Across Irradiance Ranges (and Plant × Irradiance Interaction)

### 5.1 Fleet-Wide Irradiance Regimes (Held-Out Test)

| Irradiance Regime | Test Rows | MAE (kW) | RMSE (kW) | Test $R^2$ | WAPE (%) | Mean Bias (kW) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Low (0-0.2 kW/m²) | 6,050 | 0.0073 | 0.0141 | 0.9770 | 6.37% | -0.0033 |
| Medium (0.2-0.6 kW/m²) | 7,788 | 0.0686 | 0.1441 | 0.3800 | 12.66% | -0.0019 |
| High (>0.6 kW/m²) | 2,398 | 0.2353 | 0.3586 | 0.1114 | 27.86% | -0.0052 |

### 5.2 Plant × Irradiance Interaction Breakdown (Why Fleet High-Sun $R^2 = 0.1114$)

| Plant | Irradiance Regime | Rows | MAE (kW) | RMSE (kW) | $R^2$ | WAPE (%) | Near-Zero Power (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Plant 4135001 | Low (0-0.2 kW/m²) | 2,684 | 0.0057 | 0.0106 | 0.9861 | 5.17% | 33.68% |
| Plant 4135001 | Medium (0.2-0.6 kW/m²) | 3,806 | 0.0301 | 0.0549 | 0.8850 | 5.14% | 0.37% |
| Plant 4135001 | High (>0.6 kW/m²) | 1,496 | 0.0729 | 0.1276 | 0.4507 | 7.29% | 0.80% |
| Plant 4136001 | Low (0-0.2 kW/m²) | 3,366 | 0.0086 | 0.0163 | 0.9705 | 7.26% | 31.28% |
| Plant 4136001 | Medium (0.2-0.6 kW/m²) | 3,982 | 0.1054 | 0.1942 | -0.0230 | 21.06% | 5.45% |
| Plant 4136001 | High (>0.6 kW/m²) | 902 | 0.5046 | 0.5611 | -0.3785 | 86.12% | 32.71% |

**Explanation of Poor High-Irradiance $R^2$ (`0.1114` Fleet-Wide)**:
1. **Restricted-Range Effect**: Conditioning on a narrow high-irradiance band (`>0.6 kW/m²`) shrinks total power variance (`SS_tot`), making $R^2$ structurally much harder to keep high than across the full `0–1.4 kW` diurnal range.
2. **Plant 2 Midday Outages**: In Plant 2 under high irradiance, `32.71%` of intervals sit at near-zero power (`MAE = 0.5046 kW`, `R² = -0.3785`), whereas in Plant 1 under high irradiance `MAE = 0.0729 kW`, `WAPE = 7.29%`, `R² = 0.4507` (with `0.80%` near-zero rows).

---

## 6. Inverter-Level Diagnostics (All 44 Inverters; n = 363–375 per Inverter)

Every monitored inverter exceeds the sample-size threshold (`n >= 100`): Plant 1 inverters have `363` test intervals each and Plant 2 inverters have `375` test intervals each.

![Inverter-Level Diagnostic Profile](figures/diagnostics_inverter_performance.png)

### 6.1 Top 8 Highest-Error Inverters (Held-Out Test)

| Plant | Inverter (`SOURCE_KEY`) | n | MAE (kW) | RMSE (kW) | Test $R^2$ | WAPE (%) | Mean Residual (kW) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 4136001 | `Qf4GUc1pJu5T6c6` | 375 | 0.1606 | 0.3175 | -0.5660 | 58.34% | +0.1212 |
| 4136001 | `Mx2yZCDsyf6DPfv` | 375 | 0.1410 | 0.2826 | -0.1701 | 47.84% | +0.0869 |
| 4136001 | `4UPUqMRk7TRMgml` | 375 | 0.1403 | 0.2896 | -0.1032 | 45.14% | +0.0904 |
| 4136001 | `oZ35aAeoifZaQzV` | 375 | 0.1394 | 0.2852 | -0.1580 | 46.34% | +0.0880 |
| 4136001 | `LYwnQax7tkwH5Cb` | 375 | 0.1235 | 0.2673 | 0.1641 | 31.81% | -0.0962 |
| 4136001 | `V94E5Ben1TlhnDV` | 375 | 0.1234 | 0.2482 | 0.0848 | 41.86% | +0.0690 |
| 4136001 | `xoJJ8DcxJEcupym` | 375 | 0.1160 | 0.2355 | 0.4374 | 27.87% | -0.0975 |
| 4136001 | `Et9kgGMDl729KT4` | 375 | 0.1134 | 0.2200 | 0.2102 | 41.10% | +0.0177 |

### 6.2 Top 5 Best-Tracking Inverters (Lowest Test MAE)

| Plant | Inverter (`SOURCE_KEY`) | n | MAE (kW) | RMSE (kW) | Test $R^2$ | WAPE (%) | Mean Residual (kW) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 4135001 | `ih0vzX44oOqAx2f` | 363 | 0.0233 | 0.0402 | 0.9862 | 4.69% | -0.0007 |
| 4135001 | `YxYtjZvoooNbGkE` | 363 | 0.0234 | 0.0412 | 0.9858 | 4.65% | -0.0035 |
| 4135001 | `sjndEbLyjtCKgGv` | 363 | 0.0237 | 0.0374 | 0.9885 | 4.65% | -0.0099 |
| 4135001 | `ZoEaEvLYb1n2sOq` | 363 | 0.0242 | 0.0395 | 0.9868 | 4.81% | -0.0046 |
| 4135001 | `7JYdWkrLSPkdwr4` | 363 | 0.0245 | 0.0400 | 0.9869 | 4.85% | -0.0074 |

**Explaining Negative Inverter $R^2$ Values**:
- Exactly **4 inverters** (all in Plant 2: `Qf4GUc1pJu5T6c6`, `Mx2yZCDsyf6DPfv`, `oZ35aAeoifZaQzV`, `4UPUqMRk7TRMgml`) exhibit negative test $R^2$ (`-0.5660` to `-0.1032`) alongside strongly positive mean residuals (`+0.0869` to `+0.1212 kW`).
- These exact four inverters are **Ranks #1–#4 in our anomaly urgency ranking**! A negative regression $R^2$ on a chronically failing inverter is expected and informative: the weather baseline predicts what the inverter *should* produce, so prolonged outages yield worse-than-mean squared prediction error relative to actual collapsed output.
- Conversely, two Plant 1 inverters (`1BY6WEcLGh8j5v7` and `bvBOhCH3iADSZry`) stand out within Plant 1 with `R² ≈ 0.73` and `MAE ≈ 0.058–0.060 kW` vs `R² > 0.97` and `MAE ≈ 0.023–0.034 kW` for the other 20 Plant 1 inverters, signaling intermittent Plant 1 underperformance episodes.
- Note also several Plant 2 inverters (`xoJJ8DcxJEcupym`, `LYwnQax7tkwH5Cb`, `81aHJ1q11NBPMrL`, `q49J1IKaHRwDQnt`) have **negative** mean residuals (`-0.082` to `-0.098 kW`), meaning actual generation exceeded the model's expectation. This reflects a real limitation: because Plant 2 experienced frequent outages during the training period, the inverter-conditioned Random Forest partially underestimated healthy Plant 2 output—reinforcing the value of pairing the ML baseline with the concurrent peer-cohort benchmark.
