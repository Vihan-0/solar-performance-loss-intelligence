# Final Viva Preparation & ML Reviewer Question Bank

**Project**: Adaptive Solar Performance & Loss Intelligence  
**Scope**: Critical ML Engineering, Experimental Rigor, Explainability, Diagnostics, Synthetic Benchmarking, Ablation & Domain Boundaries  
**Rule**: Every figure cited is directly verified from executed code and `reports/` JSON/Markdown outputs on branch `showcase-v2`.

---

## Part 1: Model Selection, Leakage & Chronological Validation

### Q1. HistGradientBoosting achieved lower Test MAE (0.0699 kW) and higher Test R² (0.7515) than Random Forest (0.0704 kW, 0.7337). Why didn't you switch to HistGradientBoosting?
- **Direct Answer**: Switching models after seeing held-out test metrics is **test-set selection leakage**. Model selection was governed strictly by the chronological Validation partition (Jun 4–11), where Random Forest outperformed HistGradientBoosting across every metric (`Val MAE 0.1055 vs 0.1092 kW`, `Val RMSE 0.2127 vs 0.2139 kW`, `Val R² 0.7210 vs 0.7181`, `Val WAPE 21.95% vs 22.70%`). Retaining Random Forest preserves honest out-of-time evaluation.
- **Follow-up Depth**: Furthermore, the `0.5 W` difference on Test MAE (`0.0699` vs `0.0704 kW`) is 0.03% of a 1.5 kW inverter's capacity — operationally negligible.

### Q2. Why is Validation MAE (0.1055 kW) noticeably worse than Held-Out Test MAE (0.0704 kW)? Does that indicate leakage?
- **Direct Answer**: No — we programmatically audited zero timestamp overlap (`0` shared timestamps, `max(Train) < min(Val) < min(Test)`, `0` group-cohesion violations). Validation error is higher because **Plant 2 experienced heavier midday zero-power outages during the Validation week** (`32.30%` of Plant 2 high-sun rows ≤ 50 W in Validation vs. `27.87%` in Test). Since outages are unobservable from weather features, more outages in Validation directly increase Validation MAE across all three learned models.

### Q3. Why does the Dummy (Mean Baseline) have negative R² (-0.0051 Val, -0.0614 Test)?
- **Direct Answer**: `DummyRegressor(strategy="mean")` predicts the constant **training-set mean power**. Because average irradiance and Plant 2 availability shift between the training weeks (May 15–Jun 4) and the test week (Jun 11–17), predicting the training mean incurs higher squared error than predicting the test set's own mean, yielding $R^2 < 0$. This confirms real non-stationarity across weeks.

### Q4. Why did you exclude `DC_POWER`, `DAILY_YIELD`, and `TOTAL_YIELD`?
- **Direct Answer**: All three cause severe **target leakage**. `DC_POWER` is the immediate electrical upstream signal (`r > 0.999` with `AC_POWER`). If an inverter trips or a string disconnects, DC and AC power drop together — a model using `DC_POWER` predicts low AC power as "normal", yielding near-zero residuals and completely failing to detect the underperformance. `DAILY_YIELD` is a same-day cumulative energy integral; `TOTAL_YIELD` is a monotonic lifetime counter.

### Q5. How do you guarantee no observations from the same timestamp leak across Train, Validation, and Test?
- **Direct Answer**: `create_chronological_splits` extracts `np.sort(df["TIMESTAMP"].unique())` (`1,871` unique daylight timestamps) and slices the unique timestamp array 60/20/20 before filtering rows via `.isin(...)`. Our audit function `verify_timestamp_split_integrity` explicitly verifies zero timestamp intersection, strict ordering, row conservation, and zero timestamp-group cohesion violations, enforced by automated tests in `tests/test_showcase_upgrades.py`.

---

## Part 2: Model Explainability (Permutation Importance)

### Q6. How did you compute feature importance, and why did you use permutation importance on the validation set instead of built-in Gini/MDI importance?
- **Direct Answer**: Built-in tree impurity (MDI) importance is computed on the **training set**, is biased toward high-cardinality or split-heavy features, and splits categorical one-hot columns (`PLANT_ID`, `SOURCE_KEY`) across 46 dummy indicators. **Permutation importance on the validation set** (`n = 15,896`, 10 repeats, `random_state = 42`, MAE scoring) evaluates the entire fitted `Pipeline` directly on the original 10 raw columns using out-of-sample generalization error (`MAE increase in kW`), without touching the held-out test set.

### Q7. What are the top five most influential features, and does permutation importance prove physical causation?
- **Direct Answer**:
  1. `IRRADIATION` (`+0.3079 ± 0.0019 kW`, `+291.8%` MAE)
  2. `PLANT_ID` (`+0.0297 ± 0.0011 kW`, `+28.1%` MAE)
  3. `SOURCE_KEY` (`+0.0194 ± 0.0004 kW`, `+18.4%` MAE)
  4. `AMBIENT_TEMPERATURE` (`+0.0039 ± 0.0003 kW`, `+3.7%` MAE)
  5. `TEMP_DIFF` (`+0.0031 ± 0.0001 kW`, `+2.9%` MAE)
- **Critical Caveat**: Permutation importance measures **predictive dependence of the fitted model**, NOT physical causation. Because `IRRADIATION`, `MODULE_TEMPERATURE`, `AMBIENT_TEMPERATURE`, and `TEMP_DIFF = MODULE_TEMP - AMBIENT_TEMP` are physically correlated, permuting one thermal feature while keeping the others intact allows trees to partially compensate, splitting importance across correlated predictors.

### Q8. Why did `sin_day_of_year` and `cos_day_of_year` have exactly 0.0000 kW permutation importance on the validation set?
- **Direct Answer**: Because our chronological training split ends on **June 4 (day 156)** and the validation split runs **June 4–11 (days 156–163)**. Every decision-tree split learned on `day_of_year` lies $\le$ June 4. Consequently, all validation timestamps fall on the exact same side of every learned `day_of_year` threshold; permuting them within June 4–11 never changes a single tree routing decision! This is an expected and honest consequence of tree models evaluated strictly out-of-time on a 34-day dataset.

---

## Part 3: Model Diagnostics & Poor-Slice Honesty

### Q9. Your Plant 2 Test R² is only 0.3812 and High-Irradiance R² is only 0.1114. Isn't your model broken?
- **Direct Answer**: No — the diagnostic breakdown proves why this happens and why it is actually expected in residual-based anomaly detection:
  - In **Plant 1**, the exact same model achieves **`R² = 0.9630`**, **`MAE = 0.0299 kW`**, **`WAPE = 5.94%`** (and High-Sun `MAE = 0.0729 kW`, `WAPE = 7.29%`).
  - In **Plant 2**, **`27.87%` of high-sun test records (`32.71%` at `IRRADIATION > 0.6`) sit at `≤ 50 W`** due to severe daytime inverter dropouts. Because weather features cannot predict sudden hardware/grid dropouts, the model rightly predicts `0.5–1.3 kW`, creating huge squared residuals that crush raw $R^2$.
  - When we decompose Plant 2 by excluding those `512` active-sunlight near-zero dropouts, Plant 2 $R^2$ jumps from `0.3812` to `0.6522` (`MAE` drops from `0.1096` to `0.0757 kW`).
  - **Honest Remaining Weakness**: Even on operating-only rows, Plant 2 is noisier than Plant 1 (`R² = 0.6522` vs `0.9630`) because Plant 2's training data also contained `21.18%` high-sun near-zero dropouts, which partially damped the Random Forest's expected power on several Plant 2 inverters (seen in negative mean residuals of `-0.08` to `-0.10 kW`). That is precisely why we pair the ML baseline with the concurrent peer-cohort benchmark.

### Q10. Why do four Plant 2 inverters have NEGATIVE Test R² (`-0.5660` to `-0.1032`)?
- **Direct Answer**: Those four inverters (`Qf4GUc1pJu5T6c6`, `Mx2yZCDsyf6DPfv`, `oZ35aAeoifZaQzV`, `4UPUqMRk7TRMgml`) are **Ranks #1–#4 in our anomaly urgency table**! During the test week they suffered prolonged midday outages (`14.0–18.75` alert-hours each) with mean positive residuals of `+0.087` to `+0.121 kW`. Predicting healthy weather-driven output during sustained zero-power collapses produces larger squared errors than predicting the collapsed inverter's mean — hence $R^2 < 0$ is a direct symptom of severe operational underperformance.

---

## Part 4: Synthetic Anomaly Benchmark & Detector Ablation

### Q11. Does your 86.8% persistent synthetic detection rate mean your system has 86.8% real-world fault-detection accuracy?
- **Direct Answer**: **Absolutely not.** Those are **synthetic benchmark results** measuring algorithmic sensitivity and persistence compliance on controlled multiplicative step reductions (`-20%` to `-80%`) injected into isolated in-memory copies of active daytime data. Real-world faults include progressive soiling ramps, partial shading geometries, inverter clipping, and intermittent arcs, and the SCADA dataset contains **no ground-truth maintenance logs**. Therefore, real-world precision/recall cannot be claimed.

### Q12. Is your 3.91% unmodified historical alert frequency (635 / 16,236 intervals) your false-positive rate?
- **Direct Answer**: **No.** Calling unmodified historical alerts "false positives" would assume the historical plants had zero real faults — which is clearly false given Plant 2's massive midday zero-power collapses (`27.9%` of high-sun intervals!). Without physical repair work orders, `3.91%` (`158.75` alert-hours) is strictly reported as **unmodified historical candidate alert frequency**.

### Q13. Why weren't 100% of your 60-minute and 90-minute synthetic drops at -60% and -80% detected?
- **Direct Answer**: We audited every single missed synthetic event in `reports/synthetic_benchmark/event_results.csv` rather than cherry-picking windows. Every missed `-60%` and `-80%` event occurred on **Plant 2 around `2020-06-15 11:00–12:45`**, where 3–4 of the intervals DID exceed threshold, but a **real concurrent midday Plant 2 peer-cohort outage** briefly depressed the peer median for one middle interval while Plant 2's training-damped ML expectation sat just below threshold — breaking the 3-consecutive-interval streak into 2+1 or 2+2! This honestly exposes a real-world edge case of strict consecutive persistence under noisy training baselines.

### Q14. What did your 3-way Detector Ablation Study prove about ML-only vs. Peer-only vs. Combined?
- **Direct Answer**: Both baselines have complementary blind spots that we quantified empirically:
  - **Config A (ML Residual Only + Persistence)**: Captures `11 / 66` widespread simultaneous plant outages (`≥50%` of plant inverters down at once), but detects only **`52.1%` (`75/144`)** of synthetic `≥45m` single-inverter drops (and only `25.0%` at `-20%`) because ML thresholds must tolerate weather noise (`0.334 kW` in Plant 2 Medium sun).
  - **Config B (Peer Cohort Only + Persistence)**: Tighter peer thresholds (`0.061–0.121 kW`) boost single-inverter synthetic detection to **`86.8%` (`125/144`)** and surface `121` localized historical intervals missed by ML, **but it flags `0 / 66` widespread simultaneous plant outages** because the peer median collapses to zero along with the plant!
  - **Config C (Combined ML OR Peer + Persistence)**: Retains **`86.8%`** synthetic single-inverter detection (`45.6m` mean delay), **`100%`** transient `<45m` suppression, flags **`15 / 66`** widespread plant outages, and captures **`89.44 kWh`** (`158.75` alert-hours) across both acute simultaneous trips and localized partial derates.
  - **Trade-Off**: Logical `OR` increases historical alert volume (`158.75h` vs `121.75h` ML-only / `146.75h` Peer-only); field verification logs would be needed in deployment to tune precision/recall.

---

## Part 5: Units, Weather, Residential Phase II & Engineering Hygiene

### Q15. Summarize the 1,000× Kaggle unit resolution and the Havells 3-way energy reconciliation.
- **Direct Answer**:
  - **Utility (Kaggle)**: Raw `AC_POWER` peaked at `1,410.95` on inverters confirmed by Oxford *Clean Energy* (2026) to be 1.5 kW Growatt MIC 1500TL-X units → raw values are **Watts**, so `AC_POWER_KW = AC_POWER / 1000.0` and `ΔE = P_kW × 0.25 h`.
  - **Residential (Havells 5.0 kW, 7 days, 997 readings)**: Odometer delta (`134.90 kWh`), sum of daily reset counters (`134.94 kWh`), and trapezoidal power integral (`135.90 kWh`, `+0.7%` 5-min discretization delta) reconcile closely; PII (serial numbers, device IDs) is scrubbed dynamically and raw files stay gitignored.

### Q16. What are the honest limitations and next steps?
- **Direct Answer**:
  1. **34-day early-summer utility horizon / 7-day residential horizon**: Cannot annualize losses or claim monsoon/winter generalization.
  2. **No ground-truth maintenance logs**: All alerts are *candidate underperformance*, not confirmed hardware failures.
  3. **Training-data outage contamination in Plant 2**: Future work should filter clear training outages (`P ≤ 50 W` under high irradiance) before fitting the baseline regressor to prevent damped expectations.
  4. **Phase III Roadmap**: Multi-season telemetry, localized NWP solar irradiance forecasts for day-ahead prediction, and authorized Modbus TCP / cloud webhook streaming.
