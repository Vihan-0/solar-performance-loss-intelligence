# Final Residential Solar ML Methodology & Viva Preparation Guide

**Project**: Adaptive Solar Performance & Loss Intelligence (Phase I Utility-Scale + Phase III Three-Plant Residential Track)  
**Branch**: `showcase-v2`

---

## 1. Direct Answers to the Five Project Success Criteria

### Q1. How much power should a residential rooftop system generate under specific weather conditions?
- Using Open-Meteo ERA5 hourly historical reanalysis (shortwave/direct/diffuse radiation, cloud cover, temperature, humidity, precipitation, sunshine duration) plus astronomical solar geometry and installed DC capacity (`kWp`), our independent per-plant temporal models predict October held-out hourly generation with:
  - **`HOME_001` (5 kWp)**: Selected `HistGradientBoosting` → Test MAE = **`0.3175 kWh`** (`6.35%` of DC), R² = **`0.8516`**, WAPE = **`18.9%`**, Daily MAE = **`2.14 kWh`**.
  - **`HOME_002` (3 kWp)**: Selected `Ridge Regression` → Test MAE = **`0.1972 kWh`** (`6.57%` of DC), R² = **`0.8439`**, WAPE = **`20.5%`**, Daily MAE = **`1.53 kWh`**.
  - **`HOME_003` (3 kWp)**: Selected `HistGradientBoosting` → Test MAE = **`0.2792 kWh`** (`9.31%` of DC), R² = **`0.7493`**, WAPE = **`25.9%`**, Daily MAE = **`1.82 kWh`**.
- Across all three homes, weather-conditioned models beat the Time-of-Day baseline by **23%–35% lower MAE**.

### Q2. Can a model trained using two plants predict a third, previously unseen installation?
- **Yes — within Lucknow with capacity normalization, while honestly acknowledging N=3 limits**:
  - **Exp 1 (Train `HOME_001 + HOME_002` → Test unseen `HOME_003`, 3 kWp)**: Selected `Random Forest` → MAE = **`0.1789 kWh`** (`5.96%` of DC), R² = **`0.8821`**, WAPE = **`17.8%`**.
  - **Exp 2 (Train `HOME_001 + HOME_003` → Test unseen `HOME_002`, 3 kWp)**: Selected `Random Forest` → MAE = **`0.1571 kWh`** (`5.24%` of DC), R² = **`0.8838`**, WAPE = **`16.7%`**.
  - **Exp 3 (Train `HOME_002 + HOME_003` [both 3 kWp] → Test unseen `HOME_001` [5 kWp])**: Selected `HistGradientBoosting` → MAE = **`0.2567 kWh`** (`5.13%` of DC), R² = **`0.8917`**, WAPE = **`17.2%`**.
- Residual bias across folds directly reflects physical yield differences (`HOME_001` averages `-7.55%` lower kWh/kWp than the two 3 kWp systems). Three homes in one city do **not** prove market-wide generalization.

### Q3. How do we distinguish weather-driven reduction from unexplained potential underperformance?
- By combining three independent signals: **(1) Weather-conditioned expected generation**, **(2) Telemetry completeness / gap flags (>10 min & partial days)**, and **(3) Same-city peer specific yield (`kWh/kWp`)**.
- On **Sept 25–26, 2026**, ALL THREE Lucknow rooftops collapsed simultaneously (`0.16–0.49 kWh/kWp`) during `135–154 mm` of ERA5 rainfall and ~100% cloud cover, then rebounded on Sept 28 (`4.25–5.26 kWh/kWp`) → **Weather-consistent low generation**.
- By contrast, `HOME_003`'s apparent low output on Sept 9 (`0.03 kWh`), Sept 29 (`0.01 kWh`), and Oct 10 (`3.23 kWh`) had only `0.58–4.08` trusted daylight hours → **Data-quality or communication issue**, not an inverter failure.
- Clear-sky midday 0 W streaks (e.g., `HOME_001` on May 17, 12:05–13:00 during 6.82 kWh/m² dry sky) are flagged honestly as **Unexplained candidate underperformance** (likely residential grid outage / anti-islanding shutdown, pending grid-voltage logs).

### Q4. How much potential energy shortfall is observed?
- Over the October held-out test month (gap-free daylight hours): `HOME_001` positive hourly shortfall sum = `44.6 kWh` (net deviation `-16.5 kWh` on `558.4 kWh` actual), `HOME_002` = `30.1 kWh` (net `-10.1 kWh` on `343.1 kWh`), `HOME_003` = `15.7 kWh` (net `-49.6 kWh` on `312.6 kWh`).
- Additionally, excluded daytime communication gaps (>10 min across May–Oct) account for unmeasured upper-bound energy of `42.99 kWh` (`HOME_001`), `7.69 kWh` (`HOME_002`), and `92.04 kWh` (`HOME_003`) — transparently reported separately rather than fabricated.

### Q5. How reliable is the model on different installations?
- On clean-telemetry homes (`HOME_001`, `HOME_002`), October held-out R² reaches **`0.84–0.85`** (`NMAE 6.3–6.6%` of DC kWp) and unseen-plant LOPO R² reaches **`0.88–0.89`** (`NMAE 5.1–6.0%` of DC kWp).
- Reliability degrades predictably under two real-world conditions: **(a) Monsoon convective clouds** (~11 km ERA5 grid misses localized storms → September Val NMAE `9.0–10.8%` vs October `6.3–9.3%`), and **(b) Fragmented telemetry** (`HOME_003`'s 254 gaps reduce clean training hours and make tree models more sensitive to seasonal shift than Ridge Regression).

---

## 2. Anticipated Tough Viva Questions & Crisp Defensible Answers

1. **Why not reuse the Phase I utility Random Forest (`Test MAE = 0.0704 kW`) on residential homes?**  
   Utility-scale inverters have onsite pyranometers, module temperature sensors, and 15-minute utility-scale AC scaling; residential rooftops only have 5-minute AC power exports and hourly ~11 km gridded reanalysis. Reusing utility weights would be physically invalid.
2. **Why did Ridge Regression beat Random Forest & HistGBR on `HOME_002` Validation?**  
   Hourly solar output is nearly linear in shortwave/direct radiation once solar geometry is included; under noisy monsoon reanalysis (September), strong L2 regularization avoids overfitting cloud artifacts. We respected strict validation-only model selection and kept Ridge for `HOME_002`.
3. **How did you prevent leakage in Leave-One-Plant-Out Experiment B?**  
   `plant_id` is excluded from features; scalers and models fit exclusively on the 2 training plants; model selection inside each fold uses an internal chronological holdout strictly within the 2 training plants; and `CapacityScaledRegressor` predicts specific yield (`kWh/kWp`) from scale-invariant features before scaling by `installed_dc_kwp`.
4. **Why is `HOME_003` using `HOME_002`'s weather coordinates?**  
   Exact rooftop coordinates for `HOME_003` were not supplied; rather than inventing fake coordinates, we explicitly used `HOME_002`'s Aliganj location as a shared representative Lucknow ERA5 grid cell (~11 km resolution) and labeled it transparently across metadata, reports, and UI.
5. **Why didn't you merge `HOME_001`'s 63-channel CSV directly into the 6-month Excel time series?**  
   Empirical overlap audit showed CSV timestamps carry raw device seconds (`:02/:07/:12`) while Excel uses portal-snapped 5-minute boundaries (`:00/:05/:10`) — naive concatenation would double-count Oct 20–26. Keeping Excel as the uniform 6-month canonical stream (reconciled within `-2.40%` of the CSV's hardware daily counter) and CSV as an independent electrical/counter reference avoids splicing discontinuities.
6. **Is this a day-ahead forecasting system?**  
   No. It is a **Historical Reanalysis-Based Expected-Generation Model** for performance loss intelligence and anomaly attribution. True day-ahead forecasting would require archived NWP forecast runs.

