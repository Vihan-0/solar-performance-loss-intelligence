# Three-Plant Cross-Plant Generalization & Lucknow Weather Comparison Report

**Experiments Covered**:
- **Experiment B (Leave-One-Plant-Out)**: Train on two residential installations, predict the completely unseen third installation with zero held-out leakage.
- **Cross-Plant Weather Comparison**: Compare all three Lucknow rooftops across 165 common calendar days (`2026-05-18` → `2026-10-29`) under shared regional weather.

> **Statistical Sample-Size Caveat**: LIMITED SAMPLE SIZE (N=3 residential installations in a single city, Lucknow): Three-plant Leave-One-Plant-Out provides credible local evidence of capacity-normalised transferability across 3 kWp and 5 kWp rooftops, but does NOT prove market-wide generalization across different climates, tilt/azimuth distributions, shading geometries, or inverter hardware.

---

## 1. Zero-Leakage Protocol (Experiment B)

- Zero held-out plant observations, labels, fitted scalers, or tuning decisions enter training.
- plant_id is strictly excluded from model predictors.
- Model selection within each fold uses an internal chronological validation split strictly inside the training plants.
- Capacity scaling predicts specific generation (kWh/kWp DC) using scale-invariant weather/geometry features and rescales by installed_dc_kwp.

## 2. Three Leave-One-Plant-Out Experiments — Summary (Validation-Selected Model per Fold)

| Experiment | Train Plants | Held-Out Unseen Plant | Train-Only Selected Model | Specific Yield Gap (Test vs Train) | Unseen MAE (kWh) | Unseen MAE (kWh/kWp) | NMAE (% DC) | RMSE (kWh) | R² | WAPE (%) | Daily MAE (kWh) | Mean Bias (kWh) |
| :--- | :--- | :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Exp 1 | `HOME_001 + HOME_002` | `HOME_003` (3 kWp) | **Random Forest** | +8.98% | 0.1789 | 0.0596 | 5.96% | 0.2564 | **0.8821** | 17.8% | 1.32 | -0.1064 |
| Exp 2 | `HOME_001 + HOME_003` | `HOME_002` (3 kWp) | **Random Forest** | +0.08% | 0.1571 | 0.0524 | 5.24% | 0.2409 | **0.8838** | 16.7% | 1.04 | +0.0195 |
| Exp 3 | `HOME_002 + HOME_003` | `HOME_001` (5 kWp) | **HistGradientBoosting** | -7.55% | 0.2567 | 0.0513 | 5.13% | 0.3825 | **0.8917** | 17.2% | 1.94 | +0.1389 |

## 3. All Four Candidate Models Across Each Leave-One-Plant-Out Fold

### Experiment 1: Train HOME_001 + HOME_002 -> Test HOME_003 (Train Hours: 4,699 | Unseen Test Hours: 1,819)

| Model | Unseen MAE (kWh) | MAE (kWh/kWp) | NMAE (% DC) | RMSE (kWh) | R² | WAPE (%) | Daily MAE (kWh) | Mean Bias (kWh) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Time-of-Day Baseline | 0.3745 | 0.1248 | 12.48% | 0.4801 | 0.5865 | 37.4% | 3.12 | -0.0806 |
| Ridge Regression | 0.2657 | 0.0886 | 8.86% | 0.3618 | 0.7652 | 26.5% | 1.74 | -0.0998 |
| Random Forest ★ | 0.1789 | 0.0596 | 5.96% | 0.2564 | 0.8821 | 17.8% | 1.32 | -0.1064 |
| HistGradientBoosting | 0.1829 | 0.0610 | 6.10% | 0.2583 | 0.8803 | 18.2% | 1.31 | -0.1092 |

### Experiment 2: Train HOME_001 + HOME_003 -> Test HOME_002 (Train Hours: 4,144 | Unseen Test Hours: 2,374)

| Model | Unseen MAE (kWh) | MAE (kWh/kWp) | NMAE (% DC) | RMSE (kWh) | R² | WAPE (%) | Daily MAE (kWh) | Mean Bias (kWh) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Time-of-Day Baseline | 0.3466 | 0.1155 | 11.55% | 0.4564 | 0.5827 | 36.7% | 3.26 | -0.0003 |
| Ridge Regression | 0.2349 | 0.0783 | 7.83% | 0.3321 | 0.7790 | 24.9% | 1.68 | +0.0161 |
| Random Forest ★ | 0.1571 | 0.0524 | 5.24% | 0.2409 | 0.8838 | 16.7% | 1.04 | +0.0195 |
| HistGradientBoosting | 0.1608 | 0.0536 | 5.36% | 0.2404 | 0.8843 | 17.0% | 0.97 | +0.0169 |

### Experiment 3: Train HOME_002 + HOME_003 -> Test HOME_001 (Train Hours: 4,193 | Unseen Test Hours: 2,325)

| Model | Unseen MAE (kWh) | MAE (kWh/kWp) | NMAE (% DC) | RMSE (kWh) | R² | WAPE (%) | Daily MAE (kWh) | Mean Bias (kWh) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Time-of-Day Baseline | 0.5294 | 0.1059 | 10.59% | 0.7067 | 0.6301 | 35.5% | 4.91 | +0.1189 |
| Ridge Regression | 0.3622 | 0.0724 | 7.24% | 0.5191 | 0.8005 | 24.3% | 2.69 | +0.1412 |
| Random Forest | 0.2493 | 0.0499 | 4.99% | 0.3798 | 0.8932 | 16.7% | 1.99 | +0.1393 |
| HistGradientBoosting ★ | 0.2567 | 0.0513 | 5.13% | 0.3825 | 0.8917 | 17.2% | 1.94 | +0.1389 |

### Interpreting Cross-Plant Performance Gaps & Bias Direction

- **Cross-capacity transfer works cleanly (`3 kWp → 5 kWp` in Experiment 3)**: Training solely on the two 3 kWp rooftops (`HOME_002 + HOME_003`) and predicting unseen 5 kWp `HOME_001` achieved **`R² = 0.8917`**, **`NMAE = 5.13% of DC`**, and **`WAPE = 17.2%`** — proving that scale-invariant specific-yield modeling transfers accurately across system ratings.
- **Physical explanation of systematic bias across folds**:
  - **Exp 1 (Test `HOME_003`)**: Negative bias (`-0.106 kWh`) because `HOME_003`'s gap-free daylight hours average **`+8.98%` higher specific yield** than `HOME_001 + HOME_002`.
  - **Exp 2 (Test `HOME_002`)**: Near-zero bias (`+0.020 kWh`, `Daily MAE = 1.04 kWh`, `WAPE = 16.7%`) because `HOME_002` sits almost exactly at the mean specific yield of `HOME_001` and `HOME_003` (`+0.08%` gap).
  - **Exp 3 (Test `HOME_001`)**: Positive bias (`+0.139 kWh`) because `HOME_001` averages **`-7.55%` lower specific yield** than the two 3 kWp rooftops (consistent with `HOME_001`'s peak AC power capping at `74.0%` of 5 kWp DC vs `104.0%` on `HOME_002` and `91.3%` on `HOME_003` — likely reflecting roof orientation/tilt, string losses, shading, or soiling differences).
- **Why LOPO R² (`0.88–0.89`) exceeds Experiment A October R² (`0.75–0.85`)**: In LOPO, the two training rooftops span the full May–October seasonal cycle under shared Lucknow weather, whereas Experiment A forces pure temporal extrapolation from summer/monsoon (May–Aug) into unseen autumn solar angles (October).

![Experiment B Three-Plant LOPO](figures/residential_cross_plant_lopo.png)

---

## 4. Cross-Plant Lucknow Weather Comparison (2026-05-18 → 2026-10-29, 165 Common Days)

| Plant ID | Installed DC | Common Days | Total Trusted Energy (kWh) | Total Specific Yield (kWh/kWp) | Mean Daily (kWh) | Mean Daily (kWh/kWp) | Median Daily (kWh/kWp) | Weather-Norm Perf Ratio | Daytime Gaps (>10m) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `HOME_001` | 5 kWp | 165 | 3,085.35 | 617.07 | 18.70 | 3.740 | 3.850 | 1.019 | 21 |
| `HOME_002` | 3 kWp | 165 | 1,979.89 | 659.96 | 12.00 | 4.000 | 4.138 | 1.024 | 15 |
| `HOME_003` | 3 kWp | 165 | 1,982.32 | 660.77 | 12.01 | 4.005 | 4.188 | 1.049 | 250 |

### Daily Specific-Yield Correlation Matrix (Common 165 Days)

| Plant | HOME_001 | HOME_002 | HOME_003 |
| :--- | :---: | :---: | :---: |
| `HOME_001` | 1.0000 | 0.9624 | 0.7684 |
| `HOME_002` | 0.9624 | 1.0000 | 0.7476 |
| `HOME_003` | 0.7684 | 0.7476 | 1.0000 |

- **High Regional Synchrony (`HOME_001 ↔ HOME_002`: `r = 0.9624`)**: Across ~9.5 km between Jankipuram and Aliganj, daily per-kWp generation moves almost in lockstep under Lucknow's regional weather.
- **Data-Quality Sensitivity Proof (`HOME_003`)**: Across all 165 common days, `HOME_003` correlates at `r = 0.75–0.77` strictly due to its 250 daytime communication gaps and partial days. When restricted to the **`43` strictly gap-free complete common days** (`trusted_hours >= 8.0` and `daytime_gaps == 0` on all three homes), daily correlations jump to **`HOME_001 ↔ HOME_003: r = 0.9808`** and **`HOME_002 ↔ HOME_003: r = 0.9632`** (with gap-free mean specific yields `HOME_001 = 3.953`, `HOME_002 = 4.192`, `HOME_003 = 4.631 kWh/kWp/day`).
- **Honest Interpretation Caveat**: Lower absolute or per-kWp generation on one rooftop does NOT prove a hardware fault. Unknown differences in panel tilt, roof azimuth, local shading, inverter AC/DC clipping ratio, soiling/cleaning frequency, and telemetry completeness (especially daytime communication gaps) materially affect daily yield.

