# Why Machine Learning in This Project? (3–5 Minute Professor Briefing)

**Project**: Adaptive Solar Performance & Loss Intelligence  
**Goal**: Concisely answer *"Why did you use ML here, what measurable benefit did it add, where did it fall short, and what can you honestly claim?"*

---

## 1. The Core Problem (30 sec)
Anyone can look at clouds and say *"solar power will drop."* That does **not** answer three quantitative engineering questions:
1. **Utility Scale (44 inverters):** How many kW should *this specific inverter* generate right now given irradiance, panel heating, and sun angle—and is a drop a passing cloud or a sustained outage?
2. **Residential Rooftops (3 Lucknow homes, no roof sunlight sensors):** Was last month's low day caused by a monsoon storm, a Wi-Fi logger gap, or unexplained underperformance?
3. **Day-Ahead Operations:** At 6:00 PM tonight, how many kWh should an installer's 11 kWp rooftop portfolio produce *tomorrow*, and how wide is the weather uncertainty?

---

## 2. Where ML Empirically Beat Simpler Baselines (90 sec)
Every model was evaluated strictly chronologically (**zero future leakage**, **zero test-set model selection**):

- **Phase I Utility SCADA (44 Growatt 1.5 kW inverters, Held-Out Test `n = 16,236`):**
  - Dummy Mean Baseline: `Test MAE = 0.2901 kW` (`R² = -0.061`)
  - **Simple Linear Irradiance Statistical Baseline** (`AC_POWER_KW ~ IRRADIATION`, univariate OLS on Train — *not* a physics-based PV simulator like `pvlib`): `Test MAE = 0.1085 kW` (`R² = 0.708`)
  - **Random Forest (Val-selected, 10 features):** **`Test MAE = 0.0704 kW`** (`R² = 0.734`; Plant 1 `R² = 0.963`)
  - **Incremental Gain:** **-75.7%** vs Dummy and **-35.1%** vs the simple linear irradiance statistical baseline—because ML learns nonlinear panel thermal derating, diurnal geometry, and per-inverter behavior.
  - **Detector Complementarity (66 Heuristic Broad Low-Output Inverter-Intervals):** On an observed subset of `66` Plant 2 inverter-intervals (`3` distinct timestamps × `22` inverters simultaneously ≤50 W under irradiance >0.3 kW/m²; NOT labeled faults), Peer Cohort Only flagged **`0 / 66`** (peer median fell with the plant), whereas ML residuals exceeded thresholds on **`63 / 66`** pre-persistence and flagged **`11 / 66`** (ML Only) / **`15 / 66`** (Combined) after ≥45m persistence. Conversely, Peer Cohort raised isolated single-inverter synthetic ≥45m detection from `52.1%` to `86.8%`, and ≥45m persistence suppressed `100%` (`96/96`) of `<45m` transient dips.
- **Phase III Residential Historical ERA5 (3 Lucknow homes, May–Aug train / Sept val / Oct test):**
  - Cut October hourly MAE by **-22.8%** (`HOME_001`) and **-35.1%** (`HOME_002`) vs a Time-of-Day baseline.
  - **Feature Ablation Proof (Exact Production Pool):** Removing weather more than doubled error (`HOME_001: 0.3175 → 0.7750 kWh`; `HOME_002: 0.1972 → 0.4073 kWh`).
  - **Cold-Start LOPO (`N = 3`, zero `plant_id`):** Transferred across `3 kWp ↔ 5 kWp` with unseen `R² = 0.882–0.892`.
- **Day-Ahead Forecasting (Archived ECMWF IFS `D-1 06:00 UTC`, exact `:30` IST buckets, strict `18:00 IST` lag cutoff):**
  - Under the exact production pool, adding ECMWF NWP forecasts cut October hourly MAE by **-26.3% to -50.6%** over solar geometry alone across all 3 homes (`0.7448 → 0.3677`, `0.3767 → 0.1881`, `0.3807 → 0.2806`).
  - Pooled cold-start LOPO achieved unseen October `R² = 0.815–0.868` and `Daily WAPE = 10.1%–17.4%`.

---

## 3. Where ML Did NOT Win — Honest Negative Results (60 sec)
A credible ML defense highlights negative evidence just as clearly as wins:
1. **Phase I External Weather Enrichment Rejected:** Adding 6 Open-Meteo reanalysis variables *worsened* Validation MAE by `+1.99%` (`0.1055 → 0.1076 kW`) because ~11 km gridded weather cannot beat on-panel pyranometers.
2. **Simpler Linear Ridge Beat Val-Selected HistGradientBoosting on `HOME_003` October Test:** Validation-selected HistGradientBoosting reached `0.2792 kWh` on October (`R² 0.749`) while simpler Ridge reached `0.2188 kWh` (`R² 0.846`). Possible contributing factors include smaller clean training coverage (`1,263 h` alongside `254` daytime gaps), shared grid approximation, and seasonal shift—without proving a single isolated cause. We refused to retrofit selection on test data.
3. **Day-Ahead Forecasts Trail Matched Retrospective ERA5 (`+5.5%` to `+31.4%` hMAE):** On identical October `:30` IST intervals, ECMWF IFS trails retrospective ERA5 (`HOME_001 +5.5%`, `HOME_002 +24.8%`, `HOME_003 +31.4%`) because 13–36 h forecasts contain real cloud-timing error. **Its value is lead time—enabling 6 PM evening-before planning that retrospective ERA5 can never provide.**
4. **Day-Ahead Site Lags vs Lag-Free Models:** Under the exact production pool, adding `D-1` site lags shifted September selection on `HOME_001`/`HOME_002` from RF to Ridge and slightly increased October hourly MAE on all three homes (`0.3677 → 0.3853`, `0.1881 → 0.2156`, `0.2806 → 0.2813`)—consistent with lag-free pooled LOPO performing better on October.

---

## 4. Strict Scientific Boundaries (30 sec)
- **ML vs Rules:** ML predicts continuous expected generation; deterministic thresholds, persistence, and 533 plant-day classification rules handle alerting.
- **No Confirmed Fault Claims:** Zero maintenance fault logs exist → all flags are **candidate underperformance**; `89.44 kWh` is historical candidate shortfall, **not** recoverable revenue.
- **No Formal Conformal Bounds:** September-calibrated empirical prediction intervals over-covered calmer October (`95.1%` vs `80%` nominal) due to monsoon-to-autumn shift.
- **Sample Scope:** Utility covers 34 summer days; residential covers 3 Lucknow rooftops over 6 months (preliminary local transfer, not nationwide proof).
