# Final Showcase Defense Script & Speaker Notes

**Project**: Adaptive Solar Performance & Loss Intelligence  
**Format**: 12 Slides · 16:9 Widescreen (`presentation/Adaptive_Solar_Performance_Loss_Intelligence_Evaluation.pptx`)  
**Target Duration**: ~9–11 Minutes (~50 seconds per slide) + 4-Minute Live Demo  
**Verification Basis**: Every number below is reproduced directly from executed code, saved JSON/CSV reports, and 55 passing automated `pytest` tests on branch `showcase-v2`.

---

## Slide 1 — Title, Vision & Scope Boundaries (0:00 – 0:45)
> "Good morning, respected evaluators. Today I am presenting **Adaptive Solar Performance & Loss Intelligence** — an end-to-end machine learning and operational loss-accounting prototype for photovoltaic systems.
>
> Our core engineering question is straightforward: *Given current weather and physical system identity, how much active power should an inverter generate, how do we separate sustained equipment underperformance from passing clouds, and how much energy in kilowatt-hours is potentially lost?*
>
> Up front, I want to be completely explicit about scope:
> - **Phase I (Implemented & Evaluated)**: Commercial fleet intelligence across 2 solar plants and 44 inverters (`77,098` daylight records), featuring a 10-feature Random Forest baseline, permutation explainability, deep model diagnostics, dual-baseline anomaly detection, a 240-event synthetic sensitivity benchmark, and a 3-way detector ablation study.
> - **Phase II (Implemented & Validated)**: Residential rooftop validation on a real Havells 5.0 kW single-phase inverter export (`997` readings, 7 days) with dynamic PII stripping and 3-way energy reconciliation.
> - **Phase III (Planned Roadmap)**: Day-ahead NWP solar forecasting and authorized live inverter feeds — explicitly documented as future work rather than fabricated claims.
>
> Everything demonstrated today is local, reproducible, and backed by **55 passing automated tests**."

---

## Slide 2 — Problem & Motivation (0:45 – 1:35)
> "In solar telemetry, falling active power does not imply a fault. Power fluctuates continuously with sun elevation and cloud shadows. Traditional SCADA systems rely on static lower thresholds — such as alerting when power drops below `0.2 kW` — which fail in two opposite ways:
>
> 1. **The False-Alarm Trap**: Passing clouds cause 5-to-15 minute dips that trigger floods of nuisance alarms. In our held-out test week alone, **47.58 kWh** of instantaneous positive residuals came from short `<45 min` transient fluctuations.
> 2. **The Invisible Degrade**: A 30% string disconnect or heavy soiling on a sunny afternoon may still generate `1.0 kW`, clearing any static cutoff while quietly bleeding energy for weeks.
>
> Our platform decouples **Stage 1 (Weather-Conditioned Expected Power Modeling)** from **Stage 2 (Dual-Baseline Residual Detection + 45-Minute Persistence Filtering)** and converts sustained deficits directly into kilowatt-hours to rank inverters for physical inspection."

---

## Slide 3 — System Architecture (1:35 – 2:25)
> "Our architecture follows six modular stages in `src/`:
> 1. **Ingestion & Unit Resolution (`src/data.py`)**: Standardizes mixed day-first and ISO timestamps, left-joins weather on `(TIMESTAMP, PLANT_ID)` with strict `many_to_one` and post-join row-count assertions (`len(merged) == len(gen)`), and converts raw Watts to canonical kilowatts (`AC_POWER_KW`).
> 2. **Leakage-Free Features (`src/features.py`)**: Derives `TEMP_DIFF` and cyclical `sin/cos` time encodings while programmatically forbidding `DC_POWER`, `DAILY_YIELD`, and `TOTAL_YIELD`.
> 3. **Chronological Timestamp Splitting (`src/train.py`)**: Splits strictly on sorted unique timestamps (60% Train / 20% Val / 20% Test) with programmatic zero-overlap and group-cohesion verification.
> 4. **Expected Power Modeling (`src/train.py`, `src/explainability.py`, `src/diagnostics.py`)**: Benchmarks 4 models, selects strictly on validation MAE, and runs permutation importance and sliced diagnostics.
> 5. **Dual-Baseline Detection & Persistence (`src/detect.py`)**: Combines ML residuals with capacity-normalized peer-cohort residuals using validation-calibrated regime thresholds and a strict `>= 45 min` (3-interval) persistence filter with gap reset.
> 6. **Energy Shortfall & Dashboard (`src/loss.py`, `app.py`)**: Integrates `max(0, expected - actual) × 0.25 h` in kWh and ranks all 44 inverters in our 6-view Streamlit application."

---

## Slide 4 — Dataset, 1,000× Unit Audit & Leakage Prevention (2:25 – 3:15)
> "Before training any model, we audited the raw Kaggle CSVs empirically. The Kaggle metadata labeled `AC_POWER` as kW, yet single-inverter readings peaked at `1,410.95` in Plant 1 and `1,385.42` in Plant 2. Cross-referencing peer-reviewed literature studying these identical Karnataka plants (*Clean Energy*, Oxford Academic, 2026) verified they use **22 Growatt MIC 1500TL-X inverters rated at 1.5 kW AC each** (`33 kW` plant AC total, empirical peak sum `29.15 kW`). The raw column was recorded in **Watts**, not kilowatts. Establishing `AC_POWER_KW = AC_POWER / 1000.0` prevented a 1,000× distortion in all energy loss figures.
>
> Equally critical is **target leakage prevention**: contemporaneous `DC_POWER` correlates at `r > 0.999` with `AC_POWER`. If included as a feature, the model merely learns inverter conversion efficiency (~97%). When an inverter trips or derates, DC and AC drop together, collapsing the residual to zero and blinding the detector. We strictly restrict predictors to 10 exogenous weather, thermal, cyclical-time, and entity features."

---

## Slide 5 — Four-Model Chronological Benchmark & Model Selection (3:15 – 4:10)
> "We frame baseline modeling as continuous regression because degradation is continuous and ground-truth binary fault labels do not exist. We benchmarked four models on identical timestamp-grouped chronological splits (`44,966` Train / `15,896` Validation / `16,236` Held-Out Test):
> - **Dummy (Mean Baseline)**: Val MAE `0.3548 kW` (`R² = -0.0051`) | Test MAE `0.2901 kW` (`R² = -0.0614`). Negative $R^2$ reflects inter-week irradiance shift.
> - **Ridge Regression**: Val MAE `0.1481 kW` (`R² = 0.6021`) | Test MAE `0.1120 kW` (`R² = 0.6982`, WAPE `26.18%`). Linear models miss nonlinear irradiance–temperature curvature.
> - **HistGradientBoosting**: Val MAE `0.1092 kW` (`R² = 0.7181`) | Test MAE `0.0699 kW` (`R² = 0.7515`, WAPE `16.35%`).
> - **Random Forest (Selected)**: **Val MAE `0.1055 kW` (`R² = 0.7210`, WAPE `21.95%`)** | Test MAE `0.0704 kW` (`70.4 W`), RMSE `0.1704 kW`, `R² = 0.7337`, WAPE `16.46%`.
>
> Notice a crucial point of scientific integrity: on the held-out test week, HistGradientBoosting edged Random Forest by `0.5 Watts` (`0.0699` vs `0.0704 kW`). We **intentionally retained Random Forest** without switching or retuning on test results, because changing model selection after viewing the test set introduces selection bias."

---

## Slide 6 — External Weather Enrichment Ablation (4:10 – 4:50)
> "We tested whether adding 6 regional ERA5 reanalysis variables from Open-Meteo (temperature, humidity, precipitation, cloud cover, wind speed, radiation) improves predictions. Validation MAE actually **worsened by +1.99%** (`0.1055 → 0.1076 kW`). The physical reason is spatial resolution: ERA5 averages over an ~11 km grid, whereas onsite pyranometers and back-of-module thermocouples measure local solar physics directly on the array. Following Occam's razor, we retained the simpler 10-feature baseline with zero runtime API dependencies."

---

## Slide 7 — Explainability & Deep Model Diagnostics (4:50 – 5:55)
> "To audit *what* the selected Random Forest depends on, we computed MAE-based **permutation feature importance strictly on the validation set** (`15,896` rows, 10 repeats, seed `42`):
> 1. **`IRRADIATION`** (`+0.3079 kW`, `+291.8%` MAE) overwhelmingly dominates, confirming physical grounding.
> 2. **`PLANT_ID`** (`+0.0297 kW`) and **`SOURCE_KEY`** (`+0.0194 kW`) rank #2 and #3, capturing facility-level outage prevalence and inverter capacity variation (`1.01–1.34 kW`).
> 3. **`AMBIENT_TEMPERATURE`** (`+0.0039 kW`) and **`TEMP_DIFF`** (`+0.0031 kW`) rank #4 and #5, sharing correlated thermal signal with `MODULE_TEMPERATURE` (`#6`, `+0.0027 kW`).
> 4. Notice two important methodological points: permutation importance measures **predictive dependence, not physical causation**; and `sin/cos_day_of_year` scored `0.0000 kW` because all validation dates (Jun 4–11) sit strictly past the training cutoff (Jun 4), so permuting them never crosses a learned tree split.
>
> On the right, we refuse to hide weak diagnostic slices:
> - **Plant 1** tracks tightly: Test MAE `0.0299 kW`, `R² = 0.9630`, WAPE `5.94%`.
> - **Plant 2** drops to Test MAE `0.1096 kW`, `R² = 0.3812`, WAPE `30.94%`, and fleet high-irradiance `R²` is only `0.1114`.
> - Look at the vertical rose column at `x ≈ 0 kW` in the Actual-vs-Predicted scatter: **`27.9%` of Plant 2 high-sun test records produced `≤ 50 W`** while the weather model rightly expected `0.5–1.3 kW`. Four Plant 2 inverters (`Qf4GUc1pJu5T6c6`, `Mx2yZCDsyf6DPfv`, `oZ35aAeoifZaQzV`, `4UPUqMRk7TRMgml`) have **negative test $R^2$ (`-0.566` to `-0.103`)** — and those exact four inverters rank **#1–#4 in operational shortfall urgency**."

---

## Slide 8 — Dual-Baseline Detection, Persistence & Loss Accounting (5:55 – 6:50)
> "Stage 2 flags candidate underperformance when either the ML residual (`expected_model - actual`) OR the capacity-normalized peer cohort residual (`expected_cohort - actual`) exceeds validation-calibrated 95th-quantile regime thresholds for at least **3 consecutive 15-minute intervals (`≥ 45 minutes`)**, with immediate reset on any timestamp gap.
>
> Earlier we caught a major calibration pitfall in Plant 2: because 35.9% of high-sun validation records were zero-power outages, naive 95th-quantile calibration inflated the Plant 2 high-sun cohort threshold to `1.119 kW`. Filtering severe zero-power dropouts (`P ≤ 50 W` at `IRRADIATION > 0.5`) during calibration restored it to `0.0846 kW`.
>
> Across the held-out test week:
> - Measured generation: **`1,736.26 kWh`** vs. Expected: **`1,724.51 kWh`**.
> - Raw positive residual shortfall: **`137.02 kWh`**.
> - Transient `<45m` fluctuations suppressed: **`47.58 kWh` (34.7%)**.
> - Actionable persistent shortfall (`≥45m`): **`89.44 kWh` (`5.19%` of expected)** across **`158.75` inverter alert-hours**, with Plant 2 driving **92.6% (`82.80 kWh`)**."

---

## Slide 9 — 240-Event Synthetic Benchmark & Detector Ablation (6:50 – 7:55)
> "To evaluate detector sensitivity systematically without fabricating real-world ground truth, we ran a repeatable **240-event synthetic benchmark** (`-20%, -40%, -60%, -80%` reductions × `15, 30, 45, 60, 90 min` durations, `seed = 42`, 4 representative inverters across both plants, injected strictly into canonical `AC_POWER_KW` on isolated in-memory copies):
> - **Transient `<45m` suppression**: **`96 / 96` (`100.0%`)** suppressed across all severities.
> - **Persistent `≥45m` synthetic detection**: **`125 / 144` (`86.8%`)** detected with **`45.6 min`** mean detection delay (`30.6 min` timestamp lag; right near the 45-min filter floor).
> - Crucially, we label these **synthetic benchmark results**, NOT real-world fault-detection accuracy, and report unmodified historical alert frequency (`635 / 16,236 = 3.91%` of daylight) as candidate alert volume — NOT a false-positive rate. Why weren't all `60–90m` drops `100%`? On June 15 around 12:00 in Plant 2, a real concurrent multi-inverter dropout briefly collapsed the peer median for one interval, breaking a 3-interval streak — an authentic real-data interaction.
>
> On the right, our **3-way detector ablation** shows why both baselines are structurally complementary (using an observed heuristic subset of `66` broad low-output inverter-intervals = `3` Plant 2 timestamps × `22` inverters `≤50 W` under irradiance `>0.3 kW/m²`, NOT labeled faults):
> - **Config A (ML Only)**: `77.68 kWh` historical candidate shortfall, **`52.1%` (`75/144`)** synthetic `≥45m` detection on single-inverter derates, and **`11 / 66`** persistent (`63 / 66` pre-persistence) on the broad low-output subset.
> - **Config B (Peer Cohort Only)**: `83.48 kWh` candidate shortfall and **`86.8%`** synthetic single-inverter detection, but flags **`0 / 66`** on the broad low-output subset because the peer median collapses with the plant.
> - **Config C (Combined)**: `89.44 kWh` (`158.75` alert-hours), **`86.8%`** synthetic detection, **`15 / 66`** persistent on the broad low-output subset, plus **`121`** peer-exclusive localized derate intervals and **`21`** ML-exclusive intervals."

---

## Slide 10 — Interactive Dashboard Walkthrough (7:55 – 8:35)
> "All of these artifacts are integrated live in our 6-view Streamlit application — preserving clear badges distinguishing **Historical Observations**, **Model Predictions**, and **Synthetic Experiments**. Right after the slides, I will demonstrate the Overview, Inverter Explorer, Prioritization CSV export, Interactive Synthetic Sandbox with the Sensitivity Heatmap, and the Model & Methodology explainability and diagnostics panels."

---

## Slide 11 — Phase II Residential Validation (8:35 – 9:20)
> "Phase II validates our engineering framework on a private **Havells 5.0 kW single-phase residential rooftop inverter** (`997` synchronous 5-minute records across 7 days, zero nulls, zero duplicates). Serial numbers and account IDs are dynamically scrubbed on load and raw files stay gitignored.
>
> We validated three independent energy measures over the same 7 days: cumulative odometer delta (`134.90 kWh`), sum of daily reset counters (`134.94 kWh`), and discrete trapezoidal integration (`135.90 kWh`, `+0.7%` discretization delta). Exactly 6 overnight standby gaps occurred with zero daytime communication dropouts. Because 7 days cannot train a seasonal day-ahead model without severe overfitting, we present an honest **Forecast Readiness Scorecard** rather than a fake forecast."

---

## Slide 12 — Conclusions, Limitations & Future Work (9:20 – 10:15)
> "To conclude, we delivered a technically defensible, fully reproducible ML prototype:
> - Resolved a 1,000× physical unit error against academic literature.
> - Enforced leak-free chronological modeling with honest validation-based selection, validation permutation importance, and transparent plant/inverter diagnostics.
> - Quantified detector sensitivity via a 240-event synthetic benchmark and proved dual-baseline complementarity through a 3-way ablation study.
> - Verified end-to-end integrity with **55 passing automated `pytest` tests**.
>
> We stand transparently by our **limitations**: a 34-day early-summer utility horizon (cannot be annualized), absence of physical maintenance tickets (all alerts are *candidate underperformance*, not confirmed hardware failures), Plant 2 training-set outage contamination partially damping ML expectations, and Phase III forecasting/live telemetry remaining future work.
>
> Thank you — I am ready for your viva questions and live demonstration."
