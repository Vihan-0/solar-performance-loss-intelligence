# Showcase Upgrade Audit — Phase 0 Pre-Edit Inspection

**Project**: Adaptive Solar Performance & Loss Intelligence  
**Audit Date**: 2026-11-29  
**Git Branch**: `showcase-v2` (branched cleanly from `main` at `68760c8`)  
**Baseline Test Health**: `46 passed, 0 failed` (`pytest -v`, 6.10s)  
**Model Artifact Verified**: `models/best_solar_model.joblib` matches `reports/metrics_milestone_5_comparison.json` (`Test MAE = 0.0704 kW`, `RMSE = 0.1704 kW`, `R² = 0.7337`, `WAPE = 16.46%`)

---

## 1. What Currently Works

1. **Leak-Free Data Pipeline (`src/data.py`, `src/features.py`, `scripts/build_dataset.py`)**:
   - Explicitly handles day-first (`%d-%m-%Y %H:%M`) vs ISO (`%Y-%m-%d %H:%M:%S`) timestamp formats across Plant 1 and Plant 2.
   - Left-joins generation and weather strictly on `(TIMESTAMP, PLANT_ID)` with `validate="many_to_one"` and post-join row count assertion (`len(merged_df) == len(gen_df)`).
   - Resolves the 1,000× unit discrepancy via canonical `AC_POWER_KW = AC_POWER / 1000.0`, preserving raw `AC_POWER` in Watts.
   - Enforces `FORBIDDEN_LEAKAGE_COLUMNS` (`AC_POWER`, `AC_POWER_KW`, `DC_POWER`, `DAILY_YIELD`, `TOTAL_YIELD`) so zero contemporaneous electrical outputs enter the 10-feature predictor set.
2. **Chronological Validation & Pipeline Isolation (`src/train.py`)**:
   - `create_chronological_splits` partitions strictly on sorted unique timestamps (1,871 unique daylight timestamps: 60% Train = 1,122 ts / 44,966 rows; 20% Val = 374 ts / 15,896 rows; 20% Test = 375 ts / 16,236 rows).
   - Multi-inverter observations at identical timestamps stay together in the same split.
   - Preprocessing (`ColumnTransformer` + `OneHotEncoder(handle_unknown="ignore")`) is encapsulated inside `sklearn.pipeline.Pipeline` and fitted strictly on training slices.
3. **Dual-Baseline Detection, Outage-Filtered Thresholds & Persistence (`src/detect.py`, `src/loss.py`)**:
   - Combines an inverter-level ML baseline (`expected_model`) with a capacity-normalized peer-cohort median (`expected_cohort`, capacities estimated at the 99.5th quantile of training data).
   - Calibrates regime-specific thresholds (`Low`, `Medium`, `High` irradiance) strictly on the validation set while excluding severe midday zero-power dropouts (`IRRADIATION > 0.5` and `AC_POWER_KW <= 0.050`), restoring Plant 2 high-irradiance cohort threshold from 1.119 kW to 0.0846 kW.
   - Enforces `apply_persistence_filter(..., min_consecutive=3, max_interval_minutes=15.0)` per `(PLANT_ID, SOURCE_KEY)` with strict gap reset (no bridging across missing timestamps).
   - Computes non-negative interval shortfall in kWh (`max(0, expected - actual) * 0.25`) with nighttime zeroing.
4. **Working 6-View Streamlit Dashboard & Phase II Residential Track (`app.py`, `src/dashboard_data.py`, `src/residential.py`)**:
   - Runs cleanly offline on `http://localhost:8501` using local Parquet and joblib artifacts.
   - Preserves PII sanitization, dynamic file discovery, 3-way energy reconciliation, and honest Phase III non-claims for the Havells 5.0 kW residential export.
5. **Automated Test Suite (`tests/`)**:
   - 46 unit and integration tests pass with zero warnings across raw data invariants, unit conversions, weather enrichment, chronological splitting, anomaly persistence, dashboard loaders, and residential math.

---

## 2. What Is Technically Weak

1. **Zero Model Explainability**:
   - No permutation feature importance exists for the selected Random Forest pipeline. Evaluators cannot see which predictors drive predictions or verify physical plausibility (e.g., `IRRADIATION` dominance, thermal effects, entity effects).
2. **Incomplete & Partially Unexplained Model Diagnostics**:
   - `reports/metrics_milestone_5_comparison.json` omits the **Dummy/Mean baseline** in the canonical kW benchmark (it only existed in the archived pre-unit-audit Milestone 3 run).
   - The Model & Methodology dashboard tab shows only held-out test metrics, omitting side-by-side validation metrics needed to prove that Random Forest was selected strictly on validation MAE (`0.1055 kW`) rather than test MAE (where HistGBR is slightly lower at `0.0699 kW` vs `0.0704 kW`).
   - There are no saved diagnostic plots (actual vs. predicted, residual distribution/bias, plant-level disparity, irradiance-regime breakdown, inverter-level error profile).
   - Severe diagnostic findings in the JSON report are not surfaced or explained transparently: Plant 2 test $R^2$ is only `0.3812` (vs Plant 1 `0.9630`), High-irradiance $R^2$ is `0.1114`, and four Plant 2 inverters have **negative test $R^2$** (`Qf4GUc1pJu5T6c6` at `-0.5660`, `Mx2yZCDsyf6DPfv` at `-0.1701`, `oZ35aAeoifZaQzV` at `-0.1580`, `4UPUqMRk7TRMgml` at `-0.1032`) due to prolonged daytime zero-power dropouts where the weather baseline rightly predicts normal generation.
3. **Minimal, Non-Systematic Synthetic Anomaly Testing**:
   - `scripts/detect_anomalies.py` tests only 4 hand-picked events on Plant 1 (`100%` trip for 60m, `50%` derate for 90m, two `80%` transient dips for 15m/30m).
   - No systematic severity (`20%, 40%, 60%, 80%`) × duration (`15, 30, 45, 60, 90 min`) benchmark exists across multiple representative inverters from both plants.
   - No measurement of **detection delay**, **suppression rate**, or **unmodified historical alert frequency** exists.
4. **No Detector Ablation Evidence**:
   - The dual-baseline architecture claims ML + Peer Cohort outperforms either alone, yet no quantitative ablation study compares:
     - (A) ML residual alone + persistence
     - (B) Capacity-normalized peer cohort alone + persistence
     - (C) Combined ML + peer + persistence
     on identical historical and synthetic scenarios.

---

## 3. Existing Bugs and Inconsistencies Found During Audit

| # | Location | Bug / Inconsistency | Severity |
| :-: | :--- | :--- | :---: |
| 1 | `README.md` (L208–211), `presentation/project_source_of_truth.md` (L152–155), `scripts/generate_presentation.py` (L624–627) | **Stale validation metrics** reported for `Baseline (HistGBR)` (`0.1073` vs actual `0.1092`), `Enriched (HistGBR)` (`0.1105` vs actual `0.1087`), `Baseline (Ridge)` (`0.1257` vs actual `0.1481`), and `Enriched (Ridge)` (`0.1287` vs actual `0.1498`) disagree with `reports/metrics_milestone_5_comparison.json`. | High |
| 2 | `reports/final_pre_evaluation_qa.md` (L62), `presentation/viva_preparation.md` (L48) | **Misstated Random Forest pipeline config**: claims `StandardScaler` + `max_depth=12, min_samples_leaf=5`, whereas the actual serialized `models/best_solar_model.joblib` uses `num='passthrough'` + `RandomForestRegressor(n_estimators=100, max_depth=16, min_samples_leaf=1, random_state=42)`. | High |
| 3 | `app.py` (L1262–1282) | **Interactive Synthetic Demo banner logic bug**: explanation banner branches on `if sim_duration_intervals < 3:` instead of `if not sim_result["event_detected"]:`. A subtle drop (e.g., 15% for 4 intervals) displays "SUPPRESSED" in the pill yet "Persistent Event Confirmed" in the card below! | High |
| 4 | `scripts/detect_anomalies.py` (L171 vs L182–197) | **Synthetic benchmark cohort order**: computes `expected_cohort` *before* injecting reductions into `AC_POWER_KW`, rather than recomputing after injection like the live pipeline (`src/dashboard_data.py`). | Medium |
| 5 | `app.py` (L599) | **Plotly hovertemplate bug**: Fleet chart marker hover prints `%{marker.size}` (constant `7`) instead of actual `persistent_count` (`customdata`). | Medium |
| 6 | `app.py` (L688) | **Hardcoded capacity mismatch**: Top inverter `Qf4GUc1pJu5T6c6` card hardcodes `Capacity: 1.22 kW`, whereas `capacities[(4136001, 'Qf4GUc1pJu5T6c6')]` is `1.2935 kW` (`1.29 kW`). | Low |
| 7 | `app.py` (L880) | **Imprecise detection banner wording**: States inverter fell below "both the Machine Learning Baseline and the Peer Cohort Benchmark", even though combined triggering is logical `OR` (`cand_model | cand_cohort`). | Low |
| 8 | `presentation/project_source_of_truth.md` (L187) & `src/detect.py` (L26) | Doc mixes Plant 2 High-Sun cohort threshold (`0.0846 kW`) into the ML threshold list (actual Plant 2 High-Sun ML threshold is `0.1992 kW`), and refers to 99th percentile capacity when code uses `quantile=0.995` (99.5th percentile). | Low |
| 9 | `src/dashboard_data.py` (L204) | `expected_to_trigger = duration_intervals >= 3 and reduction_pct >= 30.0` uses an arbitrary hardcoded `30%` heuristic instead of reflecting actual detection behavior and reporting detection delay / shortfall. | Low |

---

## 4. What Should Be Improved & 48-Hour Feasibility Plan

All seven upgrade priorities are cleanly feasible within the 48-hour sprint without rewriting the core architecture or adding external dependencies:

| Priority | Deliverable | Feasibility | Notes |
| :--- | :--- | :---: | :--- |
| **1. Model Explainability** | `src/explainability.py`, `scripts/run_explainability.py`, `reports/feature_importance.json`, `reports/figures/feature_importance.png` | High | Validation-set MAE permutation importance on existing saved RF pipeline (`models/best_solar_model.joblib`), deterministic seed, original 10 features. |
| **2. Model Diagnostics** | `src/diagnostics.py`, `scripts/run_diagnostics.py`, `reports/model_diagnostics.md`, `reports/model_diagnostics.json`, 4 diagnostic charts in `reports/figures/` | High | Full 4-model comparison (`Dummy`, `Ridge`, `HistGBR`, `RandomForest`) on identical chronological 60/20/20 split (Val + Test separately), actual-vs-predicted, residual distribution/bias, plant/irradiance/inverter slices. Preserves RF selection strictly via Val MAE. |
| **3. Synthetic Anomaly Benchmark** | `src/synthetic_benchmark.py`, `scripts/run_synthetic_benchmark.py`, `reports/synthetic_benchmark/{heatmap.png, events.csv, summary.json}` | High | Repeatable `4 severities (20/40/60/80%) × 5 durations (15/30/45/60/90m)` sweep across representative Plant 1 & Plant 2 inverters, daytime windows, isolated copies, canonical `AC_POWER_KW`, detection delay, suppression rate, and unmodified alert frequency. |
| **4. Detector Ablation Study** | `src/ablation.py`, `scripts/run_ablation.py`, `reports/detector_ablation.md`, `reports/detector_ablation.json` | High | Cleanly separable! Evaluates Config A (ML residual + persistence), Config B (Peer cohort + persistence), Config C (Combined ML OR Peer + persistence) on identical historical test data and identical injected scenarios. |
| **5. Dashboard Integration** | Targeted upgrades to `app.py` & `src/dashboard_data.py` | High | Fix UI bugs (#3, #5, #6, #7), integrate feature importance chart, validation vs. test diagnostics, synthetic sensitivity heatmap, ablation comparison, and explicit historical/prediction/synthetic badges while keeping the Apple-inspired dark glass theme. |
| **6. Technical Quality Control** | Expanded `pytest` suite (`tests/test_showcase_upgrades.py`) | High | Add deterministic tests for permutation importance, diagnostics metrics, synthetic injection & immutability, persistence/gap-reset, zero-power/nighttime edge cases, and detection delay. |
| **7. Final Showcase Package** | Updated `README.md`, regenerated presentation deck (`scripts/generate_presentation.py`), `presentation/final_showcase_script.md`, `presentation/final_viva_questions.md`, `presentation/final_demo_runbook.md` | High | Sync all metrics across every document to exact executed code outputs. |

**Explicit Non-Goals (Out of Scope per Strict Deadline Rules)**:
- No neural networks / LSTMs.
- No live API streaming or Modbus hardware integration.
- No fabricated day-ahead forecasting claims.
- No modification of raw datasets or publication of private residential telemetry.
