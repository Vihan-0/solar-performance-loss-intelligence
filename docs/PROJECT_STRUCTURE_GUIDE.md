# Project Structure & File Explanation Guide

**Project:** Adaptive Solar Performance & Loss Intelligence  
**Branch:** `showcase-v2`  
**Audience:** Student presenter / evaluator preparing for viva, code walkthrough, and reproducibility review.

This guide maps the **exact real repository tree** as verified in the codebase, explains why every folder and first-party Python file exists, and gives one-sentence viva explanations you can say directly to a professor.

---

## 1. Repository Structure Tree

```text
solar-performance-loss-intelligence/
├── app.py                              # Main Streamlit application entry point (5 primary views + 3 Advanced Tools)
├── AGENTS.md                           # Engineering rules (zero leakage, join integrity, honest metrics, privacy)
├── README.md                           # Project overview, benchmark results, documentation index & local setup
├── requirements.txt                    # Python package dependencies
├── conftest.py                         # Root pytest path configuration
├── .gitignore                          # Protects raw data, secrets, caches, private metadata & binary models
├── .env.example                        # Safe placeholder template for optional SOLARMAN API credentials
├── LICENSE                             # Repository license
│
├── src/                                # 26 modular Python libraries (core ML, weather, forecasting, UI)
├── scripts/                            # 24 executable CLI pipelines (audit, train, backtest, verify, report/PPT)
├── tests/                              # 14 pytest modules (106 passing unit, leakage, regression & UI tests)
├── docs/                               # Student codebase guides (this file + 1-page quick reference)
├── presentation/                       # Evaluation decks (technical + easy-explain), speaker notes & cheat sheets
├── reports/                            # Audited JSON/Markdown summaries, formal Word/PDF report & PNG figures
│
├── data/                               # [GITIGNORED EXCEPT plants.template.json] Raw datasets, Parquet & caches
└── models/                             # [GITIGNORED] Serialized .joblib models & no-lag manifest
```

---

## 2. Architecture & Data-Flow Diagrams

### 2.1 Application Execution Flow (`app.py`)
```text
streamlit run app.py
  ├── Loads cached Phase I bundle via src/dashboard_data.py
  ├── Renders Sidebar Navigation (5 Primary Pages + View Mode + Collapsed Advanced Tools)
  │     ├── 1. Overview                      --> app.py (unified 3-card summary + snapshot chart)
  │     ├── 2. Generation Forecast           --> src/forecast_page.py
  │     │       ├── Next-Day Forecast (Live) --> src/live_forecasting.py -> models/live_nolag/*.joblib
  │     │       └── Historical Backtest      --> src/residential_dashboard.py -> day_ahead_*.parquet
  │     ├── 3. Performance & Diagnostics     --> Residential (src/residential_dashboard.py) | Utility (app.py)
  │     ├── 4. Why ML? Evidence              --> src/ml_value_page.py -> reports/ml_value_evidence.json
  │     ├── 5. Solar Intelligence Assistant  --> src/solar_assistant.py (deterministic grounded Q&A)
  │     └── Advanced / Technical Tools       --> Plant Explorer | Synthetic Demo | Model & Methodology (app.py)
  └── Shared UI & Context Layer              --> src/explanation_engine.py + src/explanation_ui.py
```

### 2.2 Data Pipeline Flow
```text
[Utility SCADA CSVs]     -> src/data.py -> src/features.py -> data/processed/combined_model_ready.parquet
[3 Lucknow Rooftops]     -> src/residential_portfolio.py   -> data/residential_portfolio/processed/interval_*.parquet
[Open-Meteo ERA5 API]    -> src/residential_weather.py     -> portfolio_aligned_hourly.parquet
[Open-Meteo Single Runs] -> src/residential_forecasting.py -> day_ahead_dataset.parquet (archived 06Z runs)
[Live Single Runs API]   -> src/live_forecasting.py        -> live_ecmwf_cache/ -> 24h Live Prediction
```

### 2.3 Training vs. Operational Inference Flow
```text
OFFLINE TRAINING (Chronological Train -> Val Selection -> Locked Test):
  - scripts/train_models.py            --> models/best_solar_model.joblib (Phase I Utility RF)
  - scripts/run_residential_pipeline.py --> models/residential_best_model.joblib (ERA5 Diagnostic)
  - scripts/run_day_ahead_backtest.py  --> models/residential_day_ahead_model.joblib (Backtest with lags)
  - scripts/train_live_nolag_models.py --> models/live_nolag/HOME_00{1,2,3}_nolag_ecmwf_ifs.joblib

LIVE INFERENCE (No retraining at runtime):
  User selects Installation + Today/Tomorrow -> src/live_forecasting.py
  -> Fetches/caches D-1 06:00 UTC ECMWF IFS HRES -> Validates 24h (00:30-23:30 IST)
  -> Builds 22 no-lag features -> Loads models/live_nolag/*.joblib -> Sums 24h -> Daily & Cohort kWh
```

---

## 3. Major Folders Explained

| Folder | Contents & Role | Key Consumers | Artifact Type | Committed to GitHub? |
| :--- | :--- | :--- | :--- | :--- |
| **`src/`** | 26 reusable Python modules implementing data ingestion, ML, anomaly detection, live forecasting, explanation engine, and UI renderers. | `app.py`, `scripts/`, `tests/` | Source code | **Yes** |
| **`scripts/`** | 24 standalone CLI scripts to audit raw data, train models, run ablations/backtests, verify metrics, and generate PPT/Word reports. | Developer / CI / viva verification | Source code | **Yes** |
| **`tests/`** | 14 `pytest` test modules verifying data joins, unit conversions, leakage guards, anomaly logic, live forecasting, and Streamlit `AppTest` UI. | `pytest` | Automated tests | **Yes** |
| **`docs/`** | Student-friendly codebase structure guide and 1-page folder quick reference. | Presenter / evaluator | Documentation | **Yes** |
| **`presentation/`** | Both evaluation decks (15-slide technical + 14-slide easy-explain), speaker notes, demo runbooks, and viva cheat sheets. | Presenter / faculty | Presentation & notes | **Yes** |
| **`reports/`** | Audited JSON/Markdown reports, formal university Word & PDF report, and verified Matplotlib/QA figures (`reports/figures/`). | Dashboard (`app.py`, `src/`), evaluator | Verified outputs & docs | **Yes** |
| **`data/`** | Raw SCADA CSVs (`data/raw/`), private 3-home Excel/CSV exports (`data/home_havells/`), Parquet intermediates, weather caches, and private `plants.json`. | `scripts/`, `src/live_forecasting.py` | Raw/processed data & caches | **No (Gitignored)** — *only sanitized `plants.template.json` is tracked* |
| **`models/`** | Serialized `.joblib` trained models (`best_solar_model.joblib`, `residential_*.joblib`, `live_nolag/*.joblib`) and `manifest.json`. | `app.py`, `src/live_forecasting.py` | Binary trained artifacts | **No (Gitignored)** — regenerated locally via scripts |

---

## 4. Entry Point (`app.py`)
- **Purpose:** Launches the interactive Streamlit web application, applies custom dark responsive CSS, caches Phase I datasets, manages 5-page primary navigation + the collapsed `Advanced / Technical Tools` drawer + global `Simple / Technical` view mode, and routes to modular page renderers.
- **Inputs:** Cached artifacts from `src/dashboard_data.py`, `reports/`, `models/`, and `data/processed/`.
- **Outputs:** Live browser UI (`http://localhost:8501`).
- **Viva Sentence:** *"This is the main Streamlit entry point that routes users cleanly across our five primary views and collapsed technical tools without mixing heavy ML logic into the UI."*

---

## 5. Complete `src/` Module Reference (All 25 First-Party Modules)

### 5.1 Phase I Utility-Scale Data, ML & Anomaly Detection
1. **`src/data.py`** *(Data Processing)*
   - **Purpose:** Loads Plant 1 & Plant 2 raw CSVs, normalizes mismatched date formats, converts raw `AC_POWER` from Watts to kW, and merges generation with weather strictly on `(DATE_TIME, PLANT_ID)`.
   - **Main Functions:** `load_raw_generation_data`, `load_raw_weather_data`, `merge_plant_data`, `load_and_merge_datasets`.
   - **Used By:** `scripts/build_dataset.py`, `tests/test_data_pipeline.py`.
   - **Viva Sentence:** *"Handles raw SCADA parsing, fixes the Watts-to-kW unit discrepancy, and enforces row-preserving joins so 22 inverters never multiply against weather rows."*

2. **`src/features.py`** *(Feature Engineering)*
   - **Purpose:** Builds the 10 leakage-free Phase I predictors (`IRRADIATION`, temperatures, `TEMP_DIFF`, cyclical time-of-day & day-of-year, IDs) while filtering nighttime rows and excluding cumulative yield targets.
   - **Main Functions:** `engineer_features`, `prepare_model_ready_dataset`.
   - **Used By:** `scripts/build_dataset.py`, `tests/test_data_pipeline.py`.
   - **Viva Sentence:** *"Engineers cyclical solar-time and temperature-difference features while strictly blocking cumulative yield columns that would cause target leakage."*

3. **`src/weather.py`** *(Weather Acquisition)*
   - **Purpose:** Fetches and caches historical Open-Meteo ERA5 weather for Phase I plants to empirically test whether external gridded weather improves onsite pyranometer models (negative finding: onsite sensors won).
   - **Main Functions:** `fetch_open_meteo_weather`, `align_external_weather`.
   - **Used By:** `scripts/fetch_historical_weather.py`, `scripts/build_dataset.py`, `tests/test_weather_enrichment.py`.
   - **Viva Sentence:** *"Aligns external ERA5 weather to Phase I plants so we could empirically test—and honestly reject—external enrichment when onsite sensors proved better."*

4. **`src/train.py`** *(ML Training & Evaluation)*
   - **Purpose:** Implements timestamp-grouped chronological Train/Val/Test splitting, scikit-learn preprocessing pipelines, model training, evaluation metrics (`MAE`, `RMSE`, `R²`, `WAPE`), and `.joblib` persistence.
   - **Main Functions:** `create_chronological_splits`, `build_model_pipeline`, `evaluate_predictions`, `save_model_artifact`, `load_model_artifact`.
   - **Used By:** `scripts/train_models.py`, `src/diagnostics.py`, `tests/test_model_training.py`.
   - **Viva Sentence:** *"Enforces leak-free chronological splitting and builds the scikit-learn pipelines that trained and saved our Phase I Random Forest model."*

5. **`src/detect.py`** *(Rule-Based Candidate Anomaly Detection)*
   - **Purpose:** Computes inverter capacities, model residuals, capacity-normalized peer cohort baselines, calibrated high/low irradiance thresholds, and the 45-minute (`>=3` consecutive interval) persistence filter without bridging time gaps.
   - **Main Functions:** `estimate_inverter_capacities`, `compute_cohort_expected_power`, `calculate_residuals`, `calibrate_thresholds`, `apply_persistence_filter`.
   - **Used By:** `scripts/detect_anomalies.py`, `src/dashboard_data.py`, `src/ablation.py`, `tests/test_anomaly_detection.py`.
   - **Viva Sentence:** *"Combines ML residuals with healthy peer-inverter comparison and a 45-minute persistence filter to separate sustained drops from brief passing clouds."*

6. **`src/loss.py`** *(Energy Shortfall Accounting)*
   - **Purpose:** Integrates 15-minute power deficits (`kW × 0.25 h`) into kWh shortfall and ranks all 44 inverters and both plants by operational investigation priority.
   - **Main Functions:** `compute_interval_shortfall`, `aggregate_inverter_loss_summary`, `aggregate_plant_loss_summary`.
   - **Used By:** `scripts/detect_anomalies.py`, `src/dashboard_data.py`.
   - **Viva Sentence:** *"Converts flagged power shortfalls into kWh energy loss and ranks inverters so maintenance teams know where to inspect first."*

7. **`src/diagnostics.py`**, **`src/explainability.py`**, **`src/synthetic_benchmark.py`**, **`src/ablation.py`** *(Validation & Scientific Audit)*
   - **Purpose:** Run the 4-model benchmark + split integrity check (`diagnostics.py`), validation permutation feature importance (`explainability.py`), 240-event controlled synthetic power-drop sweep (`synthetic_benchmark.py`), and ML-only vs Peer-only vs Combined detector ablation (`ablation.py`).
   - **Used By:** `scripts/run_diagnostics.py`, `scripts/run_explainability.py`, `scripts/run_synthetic_benchmark.py`, `scripts/run_ablation.py`, `tests/test_showcase_upgrades.py`.
   - **Viva Sentence:** *"These four audit modules prove why Random Forest and our combined detector were chosen—via diagnostics, feature importance, synthetic sensitivity sweeps, and component ablations."*

8. **`src/dashboard_data.py`** *(Dashboard Data Loader)*
   - **Purpose:** Loads Phase I models, processed Parquet tables, showcase JSON artifacts, and runs live in-memory synthetic fault simulations for the Interactive Synthetic Demo.
   - **Main Functions:** `load_showcase_artifacts`, `load_reports`, `prepare_evaluation_datasets`, `simulate_synthetic_event`.
   - **Used By:** `app.py`, `tests/test_dashboard.py`.
   - **Viva Sentence:** *"Serves as the clean caching bridge between Phase I artifacts on disk and the interactive Streamlit dashboard."*

### 5.2 Phase II & III Residential Ingestion, Weather, ML & Day-Ahead Forecasting
9. **`src/residential.py`** *(Phase II Havells 7-Day Electrical Telemetry & Wrapper)*
   - **Purpose:** Sanitizes PII/serials from the 7-day 63-channel Havells inverter CSV export, converts Watts to kW, and dispatches the residential dashboard view.
   - **Main Functions:** `find_havells_export`, `sanitize_dataframe`, `load_and_preprocess_havells`, `render_residential_page`.
   - **Used By:** `app.py`, `tests/test_residential.py`.
   - **Viva Sentence:** *"Safely strips hardware serial numbers from the 7-day Havells electrical export and connects the residential dashboard module."*

10. **`src/residential_portfolio.py`** *(Three-Plant Data Ingestion & Validation)*
    - **Purpose:** Loads the private runtime plant registry (`PlantMetadata`), discovers raw Excel/CSV exports for `HOME_001/002/003`, deduplicates timestamps, classifies daytime communication gaps, and integrates 5-minute trapezoidal energy into hourly kWh.
    - **Main Classes/Functions:** `PlantMetadata`, `load_plant_registry`, `read_residential_export_file`, `compute_trapezoidal_energy_segments`, `aggregate_to_hourly_energy`.
    - **Used By:** `scripts/run_residential_pipeline.py`, `scripts/run_day_ahead_backtest.py`, `src/live_forecasting.py`, `tests/test_residential_ml.py`.
    - **Viva Sentence:** *"Ingests all three Lucknow residential datasets cleanly, scrubs private names, separates communication gaps from night sleep, and integrates 5-minute power into hourly kWh."*

11. **`src/residential_weather.py`** *(Residential Historical ERA5 & Solar Geometry)*
    - **Purpose:** Fetches/caches Open-Meteo ERA5 hourly weather for the three residential sites and computes midpoint solar elevation and azimuth angles (`compute_solar_position`).
    - **Main Functions:** `fetch_residential_weather`, `compute_solar_position`, `align_hourly_weather_to_generation`.
    - **Used By:** `scripts/run_residential_pipeline.py`, `src/residential_forecasting.py`.
    - **Viva Sentence:** *"Aligns public ERA5 historical weather to our sensor-less residential homes and computes solar elevation and azimuth geometry."*

12. **`src/residential_ml.py`** *(Residential ERA5 ML, LOPO & 533-Day Forensic Audit)*
    - **Purpose:** Implements capacity-normalised residential models (`CapacityScaledRegressor`), May–Aug / Sept / Oct chronological benchmarks, 3-plant Leave-One-Plant-Out (LOPO) transfer, and the 533 plant-day event classification audit.
    - **Main Classes/Functions:** `TimeOfDayCapacityBaseline`, `CapacityScaledRegressor`, `build_residential_models`, `evaluate_temporal_generalization`.
    - **Used By:** `scripts/run_residential_pipeline.py`, `src/ml_value_analysis.py`, `tests/test_residential_ml.py`.
    - **Viva Sentence:** *"Trains our residential ERA5 models, runs Leave-One-Plant-Out transfer tests, and audits all 533 plant-days into normal, storm, and communication-gap categories."*

13. **`src/residential_forecasting.py`** *(Archived Day-Ahead ECMWF IFS Engine & Uncertainty)*
    - **Purpose:** Fetches archived `D-1 06:00 UTC` ECMWF IFS HRES single runs, aligns `00:30–23:30 IST` buckets to exact `(H-1:30, H:30]` energy windows, computes strict pre-18:00 IST lag features, trains the 4 candidate models (`CapacityScaledForecaster`), calibrates September-only empirical intervals, and runs cross-site day-ahead LOPO.
    - **Main Classes/Functions:** `CapacityScaledForecaster`, `compute_fixed_run_schedule`, `parse_single_run_location_payload`, `build_day_ahead_dataset`, `build_forecast_models`, `calibrate_and_evaluate_empirical_intervals`.
    - **Used By:** `scripts/run_day_ahead_backtest.py`, `scripts/train_live_nolag_models.py`, `src/live_forecasting.py`, `tests/test_day_ahead_forecasting.py`.
    - **Viva Sentence:** *"Implements our leak-free archived ECMWF day-ahead forecasting pipeline with exact half-hour IST bucket alignment and September-calibrated empirical intervals."*

14. **`src/live_forecasting.py`** *(Operational Live Next-Day & Today Forecasting Service)*
    - **Purpose:** Runs real operational forecasts for Today (issued previous day) or Tomorrow (default) by fetching `D-1 06:00 UTC` ECMWF IFS HRES from Open-Meteo Single Runs API, validating all 24 hourly timestamps and 10 variables, building the 22 no-lag features, loading `models/live_nolag/*.joblib`, caching bounded runs, and returning explicit `ForecastStatus` states without silent model substitution.
    - **Main Classes/Functions:** `ForecastStatus`, `get_available_operational_dates_ist`, `select_live_forecast_run`, `fetch_live_ecmwf_weather_payload`, `validate_live_weather_frame`, `build_live_feature_frame`, `load_nolag_model_artifact`, `generate_live_next_day_forecast`.
    - **Used By:** `src/forecast_page.py`, `scripts/generate_easy_presentation.py`, `tests/test_live_forecasting.py`.
    - **Viva Sentence:** *"Powers our live operational forecasting by pulling the exact D-1 06 UTC ECMWF run, validating every hour, running our no-lag Random Forest models, and failing safely if a run isn't published yet."*

15. **`src/solarman_client.py`** *(Optional Read-Only Inverter Cloud Client)*
    - **Purpose:** Optional read-only SOLARMAN OpenAPI v1.0 authentication and station-list client with strict secret redaction (not required for offline operation).
    - **Used By:** `scripts/test_solarman_connection.py`, `tests/test_solarman_client.py`.
    - **Viva Sentence:** *"Provides a secure, read-only cloud connector blueprint for future live inverter telemetry without storing any credentials in code."*

### 5.3 Explanation Layer, ML Value Evidence, Dashboard Pages & Assistant
16. **`src/ml_value_analysis.py`** *(Scientific Evidence & Ablation Engine)*
    - **Purpose:** Aggregates verified ML-vs-baseline comparisons across all three project tiers, runs production-parity feature information ablations, audits the 66 broad low-output inverter-intervals, and builds real-data case studies A–D into `reports/ml_value_evidence.json`.
    - **Used By:** `scripts/run_ml_value_analysis.py`, `src/ml_value_page.py`, `src/solar_assistant.py`, `tests/test_explanation_and_ml_value.py`.
    - **Viva Sentence:** *"Computes all empirical 'Why ML?' comparisons and feature ablations from real artifacts, including where simpler models or retrospective references win."*

17. **`src/explanation_engine.py`** & **`src/explanation_ui.py`** *(Explanation Layer)*
    - **Purpose:** Generates dynamic Simple Mode (plain-English) and Technical Mode (professor-level) page takeaways, chart explainers, and glossary definitions, plus shared Streamlit UI widgets and live assistant context tracking.
    - **Used By:** `app.py`, `src/forecast_page.py`, `src/residential_dashboard.py`, `src/ml_value_page.py`, `src/solar_assistant.py`.
    - **Viva Sentence:** *"Translates every metric and chart dynamically between Simple Mode for homeowners and Technical Mode for faculty review."*

18. **`src/forecast_page.py`** *(UI — Page 2: Generation Forecast)*
    - **Purpose:** Renders the dedicated Generation Forecast page with primary **Next-Day Forecast** (Today / Tomorrow selector, live ECMWF output, 24h bar+line chart, weather context, cohort breakdown, provenance drawer) and preserved **Historical Backtest** mode.
    - **Used By:** `app.py`, `tests/test_live_forecasting.py`.
    - **Viva Sentence:** *"Renders our flagship Generation Forecast page, clearly separating live operational estimates from the archived October backtest."*

19. **`src/residential_dashboard.py`** *(UI — Page 3 Residential Diagnostics)*
    - **Purpose:** Renders the 6-tab residential diagnostic hub inside Performance & Diagnostics (Portfolio & Per-kWp, Expected vs Actual, 533-Day Event Audit, Data Quality, Model Benchmarks & LOPO, 7-Day Electrical Telemetry).
    - **Used By:** `src/residential.py`, `app.py`, `src/forecast_page.py`.
    - **Viva Sentence:** *"Displays all residential historical diagnostics, storm investigations, and data-quality gap audits cleanly inside Performance & Diagnostics."*

20. **`src/ml_value_page.py`** *(UI — Page 4: Why ML? Evidence)*
    - **Purpose:** Renders the 6-tab scientific evidence page presenting Phase I ablations, residential ML benchmarks, day-ahead vs matched ERA5 parity, feature ablations, real-data case studies, and honest limitations.
    - **Used By:** `app.py`.
    - **Viva Sentence:** *"Presents the empirical proof of where machine learning outperforms simple rules and where retrospective or simpler methods remain stronger."*

21. **`src/solar_assistant.py`** *(UI — Page 5: Solar Intelligence Assistant)*
    - **Purpose:** Offline deterministic grounded retrieval assistant (`SolarIntelligenceAssistant`) answering viva, metric, live-context, and limitation questions strictly from verified JSON/Markdown reports (explicitly NOT a generative LLM; zero hallucination).
    - **Used By:** `app.py`, `tests/test_explanation_and_ml_value.py`.
    - **Viva Sentence:** *"A deterministic, offline Q&A assistant grounded directly in our verified JSON reports so it explains live charts and viva questions without hallucinating."*

---

## 6. Executable Scripts (`scripts/`) Grouped by Role
- **Data Audits & Dataset Building:** `audit_raw_data.py`, `audit_units_and_physics.py`, `inspect_havells.py`, `fetch_historical_weather.py`, `build_dataset.py`.
- **Model Training & Backtesting:**
  - `train_models.py` — Trains & saves Phase I utility Random Forest (`models/best_solar_model.joblib`).
  - `compare_weather_models.py` — Compares Phase I onsite vs external ERA5 enrichment.
  - `detect_anomalies.py` — Runs Phase I dual-baseline anomaly detection & energy shortfall report.
  - `run_residential_pipeline.py` — Runs full 3-plant residential ERA5 ingestion, audit, temporal & LOPO ML (`models/residential_best_model.joblib`).
  - `run_day_ahead_backtest.py` — Runs archived May–Oct `ecmwf_ifs` backtest, matched ERA5 parity & uncertainty calibration (`models/residential_day_ahead_model.joblib`).
  - `train_live_nolag_models.py` — Trains, parity-verifies, and persists separate live no-lag operational models (`models/live_nolag/`).
- **Scientific Audits & Reports:** `run_diagnostics.py`, `run_explainability.py`, `run_synthetic_benchmark.py`, `run_ablation.py`, `run_ml_value_analysis.py`.
- **Verification & QA:** `verify_model_and_metrics.py`, `verify_energy_arithmetic.py`, `test_solarman_connection.py`, `qa_dashboard_inspection.py`, `qa_residential_browser.py`.
- **Presentations & Formal Report:** `generate_presentation.py` (15-slide technical deck), `generate_easy_presentation.py` (14-slide easy-explain deck + diagrams), `generate_project_report.py` (formal university Word report).

---

## 7. Data, Models, Reports & Tests Explained
- **`data/` (Gitignored except `plants.template.json`)**: Keeps raw utility CSVs (`data/raw/`), private 3-home Excel/CSV exports (`data/home_havells/raw/home_{1,2,3}/`), private coordinates (`plants.json`), processed Parquet tables, and bounded live API caches (`live_ecmwf_cache/`) strictly out of GitHub for privacy and repository hygiene.
- **`models/` (Gitignored)**: Holds four separate serialized model tracks (`best_solar_model.joblib`, `residential_best_model.joblib`, `residential_day_ahead_model.joblib`, and `live_nolag/HOME_00{1,2,3}_nolag_ecmwf_ifs.joblib` + `manifest.json`). Each `.joblib` stores the trained scikit-learn pipeline/estimator alongside feature metadata so inference stays decoupled from training code.
- **`reports/` (Tracked)**: Contains every verified JSON benchmark, Markdown audit report, formal Word/PDF university report, and PNG chart figure used in presentations and the dashboard.
- **`tests/` (14 files, 106 passing pytest tests)**: Verifies raw data row/cardinality integrity, Watts-to-kW unit conversions, join row preservation, zero target/future leakage, persistence filter boundaries, residential ERA5 & LOPO isolation, day-ahead half-hour bucket exactness, offline mocked live ECMWF forecasting & Today/Tomorrow rollover, regression locks on all production metrics, and Streamlit `AppTest` rendering across all views.

---

## 8. Cheat Sheet: 10 Project Files I Must Know for My Viva

1. **`app.py`** — Launches the 5-page Streamlit dashboard, manages Simple/Technical mode, and routes to every feature cleanly.
2. **`src/data.py`** — Cleans Phase I SCADA data, fixes the Watts-to-kW unit bug, and enforces leak-free, zero-duplication merges.
3. **`src/train.py`** — Runs chronological Train/Val/Test splits and trains our Phase I Random Forest baseline (`MAE = 0.0704 kW`).
4. **`src/detect.py`** — Implements our combined ML-residual + peer-cohort + 45-minute persistence candidate anomaly detector.
5. **`src/residential_portfolio.py`** — Ingests the 3 real Lucknow home datasets, scrubs PII, detects daytime communication gaps, and integrates hourly kWh.
6. **`src/residential_forecasting.py`** — Runs the archived ECMWF IFS HRES day-ahead backtest with exact `00:30–23:30 IST` alignment and September empirical intervals.
7. **`src/live_forecasting.py`** — Powers live Today/Tomorrow operational forecasting using `D-1 06:00 UTC` ECMWF single runs and our 22-feature no-lag models.
8. **`scripts/train_live_nolag_models.py`** — Trains, parity-verifies, and persists the separate per-home no-lag Random Forest artifacts under `models/live_nolag/`.
9. **`src/forecast_page.py`** — Renders the Generation Forecast UI separating live operational estimates (Today/Tomorrow) from the archived October backtest.
10. **`tests/test_live_forecasting.py`** — Proves offline unit, timestamp alignment, zero-leakage, regression-lock, and UI correctness for live forecasting as part of our 106 passing tests.
