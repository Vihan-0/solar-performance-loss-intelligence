# Adaptive Solar Performance & Loss Intelligence

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Streamlit App](https://img.shields.io/badge/Streamlit-App-FF4B4B.svg)](https://streamlit.io/)
[![Code Style: Black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![Tests: 106 Passing](https://img.shields.io/badge/tests-106%20passing-brightgreen.svg)](tests/)

An end-to-end solar intelligence platform designed to:
1. **Predict Expected AC Power**: Model baseline inverter-level AC generation given weather (irradiance, ambient/module temperature) and system characteristics.
2. **Detect Persistent Candidate Underperformance**: Flag multi-interval anomalous generation deviations using a dual baseline (Inverter ML Model + Capacity-Normalized Peer Cohort Benchmark) with temporal persistence filtering ($\ge 45$ min).
3. **Quantify Potential Energy Shortfall**: Estimate accumulated energy losses (kWh) attributable to underperformance over operational windows.
4. **Prioritize Systems for Investigation**: Rank inverters across facilities by urgency, recurring underperformance patterns, and operational shortfall.

---

## Existing Approaches vs. Our Engineering Contributions

| Dimension | Standard Industry / Naive Baseline | Adaptive Solar Intelligence Platform (This Work) | Engineering & Scientific Rationale |
| :--- | :--- | :--- | :--- |
| **Detection Paradigm** | Static thresholding (e.g. $P < 0.2\text{ kW}$) or basic statistical z-scores. | **Dual-Baseline Architecture**: Inverter ML Model (weather-driven) + Capacity-Normalized Peer Cohort. | Pure inverter models normalize chronic degradation; pure peer cohorts fail during plant-wide cloud cover. Dual baselines detect both acute trips and chronic derates. |
| **Transient Weather Handling** | Instantaneous single-interval alerts, triggering flood of nuisance alarms on passing clouds. | **Temporal Persistence Filter**: Requires $\ge 3$ consecutive 15-minute intervals ($\ge 45\text{ min}$) with gap reset. | Suppressed 47.58 kWh of transient passing cloud fluctuations in test data, ensuring operations dispatch is targeted to actionable anomalies. |
| **Out-of-Time Validation** | Random `train_test_split` or k-fold CV across shuffled rows (severe future-data leakage). | **Strict Chronological Splitting**: Train (60%), Validation (20%), Out-of-Time Test (20%) on sorted timestamp groups. | Preserves true operational causality and temporal group cohesion; preprocessors fit exclusively on training slices. |
| **Feature Rigor** | Models often leak contemporaneous `DC_POWER` or cumulative `DAILY_YIELD`. | **Strict Target-Leakage Elimination**: Zero electrical outputs or cumulative counters in predictors. | Models use strictly exogenous pyranometer irradiance, module/ambient temperatures, cyclical time encodings, and entity embeddings. |
| **Physical Accounting & Units** | Blind reliance on raw metadata (e.g. 1,000× Kaggle unit mislabeling of Watts as kW). | **Rigorous Empirical Verification**: Canonical kW conversion, literature ground truth alignment, and 3-way energy reconciliation. | Prevented 1,000× distortion in fleet loss metrics; verified against peer-reviewed physical plant literature (*Clean Energy*, Oxford Academic). |
| **Residential Extensibility** | Monolithic utility-scale pipelines incapable of ingesting single-inverter residential rooftop exports. | **Phase II Residential Track**: Dynamic discovery, PII stripping (SN/account IDs), standby gap separation, and 3-way accounting. | Expands framework to residential rooftop domain while maintaining complete separation from commercial training corpora. |

---

## Architecture Diagram

The end-to-end platform integrates raw invariant validation, leakage-safe feature engineering, out-of-time chronological modeling, dual-baseline detection, persistence filtering, and an Apple-inspired Streamlit dashboard:

```mermaid
flowchart TD
    subgraph DataIngestion ["1. Data Ingestion & Physical Reconciliation"]
        A["Kaggle Raw Datasets<br/>4 CSV Files (Plants 1 & 2)"] --> B["Data Validation & Invariant Checking<br/>(src/data.py)"]
        B --> C["Canonical Unit Scaling<br/>AC_POWER_KW = AC_POWER / 1000<br/>(Watts to kW)"]
        D["Open-Meteo Historical Weather API<br/>(14.35° N, 77.49° E)"] --> E["Temporal Alignment (15m)<br/>(src/weather.py)"]
        C --> F["Merged & Verified Dataset<br/>(77,098 Daylight Rows)"]
        E --> F
    end

    subgraph FeatureEngineering ["2. Leakage-Free Feature Engineering"]
        F --> G["Diurnal & Seasonal Cyclical Encodings<br/>(sin/cos time & day of year)"]
        F --> H["Meteorological Predictors<br/>(Irradiance, Ambient/Module Temp)"]
        F --> I["Entity Identifiers<br/>(PLANT_ID, SOURCE_KEY)"]
        G & H & I --> J["Target-Leakage Elimination<br/>(Exclude DC_POWER, DAILY_YIELD, TOTAL_YIELD)"]
    end

    subgraph ChronologicalSplitting ["3. Chronological Validation"]
        J --> K["Sorted Timestamp Splitting<br/>(Timestamp Group Cohesion)"]
        K --> L["Train (60%): May 15 – Jun 4"]
        K --> M["Validation (20%): Jun 4 – Jun 11"]
        K --> N["Held-Out Test (20%): Jun 11 – Jun 17"]
    end

    subgraph ModelTraining ["4. Expected Power Modeling"]
        L --> O["Baseline Models<br/>(RandomForest, HistGBR, Ridge)"]
        L --> P["Weather-Enriched Models<br/>(+ Open-Meteo Reanalysis)"]
        M --> Q{"Fair Validation<br/>Comparison"}
        O & P --> Q
        Q -->|"Simpler & Lower Val Error<br/>(0.1055 vs 0.1076 kW)"| R["Selected Baseline RandomForest<br/>(models/best_solar_model.joblib)"]
    end

    subgraph AnomalyDetection ["5. Dual-Baseline Detection & Loss Intelligence"]
        N --> S["Inverter ML Baseline<br/>P_expected(Weather, Inverter)"]
        N --> T["Capacity-Normalized Peer Cohort<br/>P_cohort(Plant, Timestamp)"]
        R --> S
        S & T --> U["Residual Underperformance<br/>Residual = Expected - Actual"]
        M --> V["Recalibrated Thresholds<br/>(Outage-Filtered 95th Quantile)"]
        V --> W{"Dual Threshold Flagging<br/>(Model OR Cohort)"}
        U --> W
        W --> X["Temporal Persistence Filter<br/>(≥ 3 Consecutive Intervals / ≥ 45m)"]
        X --> Y["Persistent Candidate Underperformance"]
        X -->|"Transient Cloud Shadows (< 45m)"| Z["Suppressed (No Alarm)"]
        Y --> AA["Operational Loss Accounting<br/>ΔE = P_loss × 0.25 h (kWh)"]
        AA --> AB["Inverter Urgency Prioritization<br/>(Ranked Maintenance Targets)"]
    end

    subgraph PresentationLayer ["6. Visual Analytics & Decision Support"]
        AA & AB --> AC["Interactive Streamlit Application<br/>(app.py - 5 Apple-Inspired Views)"]
    end
```

---

## Technology Stack

This platform runs end-to-end in **Python** on standard **CPU-only** hardware (no GPU, no separate React frontend, and no dedicated FastAPI backend). For a complete file-by-file module mapping, see [docs/PROJECT_STRUCTURE_GUIDE.md](docs/PROJECT_STRUCTURE_GUIDE.md).

| Layer | Technology | Type | Verified Role in This Project |
| :--- | :--- | :--- | :--- |
| **Core Application** | **Python 3.10+** (verified on `3.13.3`) | Programming Language | Core runtime for data ingestion, feature engineering, ML training, live forecasting, and tests (`src/`, `scripts/`, `app.py`). |
| **Core Application** | **Streamlit** | Web Dashboard Framework | Renders the 5-page interactive web app (`app.py`, `src/forecast_page.py`, `src/residential_dashboard.py`, `src/ml_value_page.py`) plus headless UI `AppTest`. |
| **Data & Numerics** | **Pandas** (+ `openpyxl`) | Python Libraries | Loads CSV, Excel (`.xlsx`), and Parquet tables; normalizes dates; validates `(DATE_TIME, PLANT_ID)` joins; builds hourly kWh buckets & gap audits. |
| **Data & Numerics** | **NumPy** | Python Library | Vectorized arrays, cyclical time encodings, solar elevation/azimuth geometry (`src/solar_geometry.py`), trapezoidal energy integration & metrics. |
| **Visualization** | **Plotly** & **Matplotlib** | Python Libraries | Interactive zoom/hover dashboard charts (`plotly`) and publication-resolution report/presentation figures & flowcharts (`matplotlib`). |
| **Machine Learning** | **Scikit-learn** | Python ML Library | Leak-free `Pipeline`/`ColumnTransformer` training & evaluation of `Ridge`, `RandomForestRegressor`, `HistGradientBoostingRegressor`, and `DummyRegressor`. |
| **Weather & Forecasting** | **Open-Meteo** (+ `requests`) | External Weather REST API | Public HTTP API queried via `requests` for historical archive weather and live/archived single-run forecast JSON (`src/weather.py`, `src/live_forecasting.py`). |
| **Weather & Forecasting** | **ECMWF IFS HRES** (~9 km) | Global NWP Weather Model | Operational day-ahead weather forecast model (`D-1 06:00 UTC` runs) driving historical backtests and live next-day solar forecasts. |
| **Weather & Forecasting** | **ERA5** (~11 km) | Historical Reanalysis Dataset | Retrospective past weather reconstruction used strictly for historical residential diagnostics (never for future forecasting). |
| **Storage & Serialization** | **Parquet** (`pyarrow`), **Joblib**, **JSON** | Formats & Library | Compact typed Parquet time-series tables, serialized `.joblib` ML pipelines for fast inference, and JSON manifests/audit summaries. |
| **Testing & Version Control** | **Pytest**, **Git** & **GitHub** | Testing, VCS & Remote Host | 106 offline automated unit/leakage/UI tests (`tests/`); local Git branch history (`showcase-v2`) & `.gitignore` privacy controls; GitHub remote repository host (not the app runtime server). |

> **Architecture Distinctions:** Python is the programming language; Streamlit is the web dashboard framework; Pandas, NumPy, Plotly, Matplotlib, Scikit-learn, Joblib, PyArrow, Requests, and Pytest are Python libraries; Open-Meteo is an external REST API; ECMWF IFS HRES is a global NWP forecast model; ERA5 is a historical reanalysis dataset; Git is local version control; and GitHub is the remote code host.

---

## Physical Specifications & Unit Discrepancy Resolution

### 1. Literature Ground Truth
A peer-reviewed study describing the identical two plants in this dataset (*Clean Energy*, Oxford Academic, 2026, [DOI: 10.1093/ce/zkae050](https://academic.oup.com/ce/article/10/3/143/8698220)) establishes:
- **Facility IDs**: Plant `4135001` and Plant `4136001`.
- **Site Location**: ~14.35° N, 77.49° E (Kottapalle, Karnataka, India).
- **Array Capacity**: 176 Trina Solar 320W modules = **56.32 kWp DC capacity** per plant.
- **Inverters**: **22 Growatt MIC 1500TL-X inverters** with rated maximum AC capacity of **1.5 kW** each.
- **Plant Peak AC Generation**: Approximately **29.15 kW**, precisely matching the empirical concurrent raw sum ($29,150.2 \text{ W}$).

### 2. Verified Unit Decisions
- **1,000x Kaggle Discrepancy**: The raw Kaggle metadata labeled `AC_POWER` as kW, but empirical readings maxed out at 1,410.95 (Plant 1) and 1,385.42 (Plant 2). These represent **Watts (W)**, not kW.
- **Canonical Target**: Established `AC_POWER_KW = AC_POWER / 1000.0`.
- **Energy Accounting**: Calculated energy strictly via:
  $$\Delta E (\text{kWh}) = P (\text{kW}) \times \Delta t (\text{hours}) = P (\text{kW}) \times 0.25\text{ h}$$
- **Daily Yield**: Verified that raw `DAILY_YIELD` is recorded in **Watt-hours (Wh)** (peaking at ~9,873 Wh/day = ~9.87 kWh/day). It is strictly excluded from model predictors.

---

## Scientific & Data Citations

1. **Raw Telemetry Dataset**:
   - Rahman, A. (2020). *Solar Power Generation Data*. Kaggle. [https://www.kaggle.com/datasets/anikannal/solar-power-generation-data](https://www.kaggle.com/datasets/anikannal/solar-power-generation-data).
2. **Plant Physical Architecture & Benchmark Study**:
   - Oxford University Press, *Clean Energy*, 2026. *"Physics-guided explainable machine learning framework for residual-based performance deviation detection and probabilistic severity assessment in photovoltaic systems"*, Volume 10, Issue 3, Pages 143–158. [https://academic.oup.com/ce/article/10/3/143/8698220](https://academic.oup.com/ce/article/10/3/143/8698220).
3. **External Historical Weather Archive**:
   - Open-Meteo Historical Weather API. Zippenfenig, P. (2023). European Centre for Medium-Range Weather Forecasts (ECMWF) ERA5 reanalysis data. [https://open-meteo.com/en/docs/historical-weather-api](https://open-meteo.com/en/docs/historical-weather-api).

---

## Dashboard & Visual Analytics

The interactive Streamlit analytics platform integrates the validated machine learning baselines, persistence filters, and operational loss tables across six dedicated views:

| View | Description | Verified Audit Screenshot |
| :--- | :--- | :--- |
| **1. Overview & Loss Summary** | High-level operational accounting separating measured generation (1,736.3 kWh), model-predicted generation (1,724.5 kWh), total positive residual shortfall (137.0 kWh), persistent actionable shortfall (89.4 kWh), and accumulated inverter alert-hours (158.8 hrs). | ![Overview](reports/figures/audit_view_1_overview.png) |
| **2. Phase II | Residential Solar Intelligence** | Dedicated residential validation track ingesting Havells 5.0 kW telemetry (997 intervals, 7 days, 134.94 kWh total, 3.58 kW peak) with 3-way energy reconciliation, PII stripping, standby gap analysis, and honest forecast readiness. | ![Residential Intelligence](reports/figures/audit_view_2_phase_ii.png) |
| **3. Plant & Inverter Explorer** | High-resolution 15-minute telemetry time-series comparing measured active power (kW) against the ML baseline and capacity-normalized peer cohort benchmark, with detection evidence banners and anomaly event markers. | ![Telemetry Explorer](reports/figures/audit_view_3_explorer.png) |
| **4. Inverter Loss Prioritization** | Facility-filtered urgency ranking table with CSV export, ordering inverters by persistent shortfall (kWh), loss percentage, and individual alert-hours. | ![Prioritization](reports/figures/audit_view_4_prioritization.png) |
| **5. Interactive Synthetic Sandbox** | Interactive testbench allowing operators to inject controlled power drops and durations, demonstrating how the persistence filter suppresses transient cloud shadows (<45m) while capturing persistent failures (≥45m). | ![Synthetic Testbench](reports/figures/audit_view_5_synthetic.png) |
| **6. Model Architecture & Methodology** | Complete methodological documentation detailing physical scale resolutions, literature citations, leakage prevention rules, out-of-time benchmarks, weather enrichment experiments, and domain limitations. | ![Methodology](reports/figures/audit_view_6_methodology.png) |

---

## Quickstart & Fresh Installation Guide

Follow these steps to reproduce the entire project from scratch on any standard machine.

### 1. Clone & Set Up Environment
```bash
git clone <repo-url>
cd solar-performance-loss-intelligence

# Create and activate virtual environment (Python 3.10+)
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Download Original Raw Datasets
Due to version control and licensing best practices, raw datasets are not stored in Git.
1. Download the dataset from Kaggle: [Solar Power Generation Data](https://www.kaggle.com/datasets/anikannal/solar-power-generation-data).
2. Place the four CSV files into `data/raw/`:
   ```
   data/raw/
   ├── Plant_1_Generation_Data.csv
   ├── Plant_1_Weather_Sensor_Data.csv
   ├── Plant_2_Generation_Data.csv
   └── Plant_2_Weather_Sensor_Data.csv
   ```

### 3. Run Deterministic Pipeline (End-to-End)
Execute each pipeline stage sequentially:
```bash
# Step 1: Audit raw datasets and physical units
python scripts/audit_raw_data.py
python scripts/audit_units_and_physics.py

# Step 2: Retrieve external historical weather & build model-ready Parquet datasets
python scripts/fetch_historical_weather.py
python scripts/build_dataset.py

# Step 3: Train & compare baseline vs weather-enriched regression models
python scripts/compare_weather_models.py

# Step 4: Calibrate thresholds, run anomaly detection & quantify operational shortfall
python scripts/detect_anomalies.py

# Step 5 (Optional): Inspect real residential Havells telemetry & verify energy arithmetic
python scripts/inspect_havells.py
python scripts/verify_energy_arithmetic.py
```

### 4. Run Automated Test Suite
Run all **106** unit and integration tests across utility data integrity, model diagnostics, explainability, synthetic injection, persistence, dashboard (`AppTest`), Phase II residential telemetry, Phase III multi-plant residential ML, day-ahead/live ECMWF forecasting, ML value & assistant grounding, and SOLARMAN OpenAPI client:
```bash
pytest -v
```

### 4b. Reproduce Final Showcase & Phase III Residential ML Experiments
```bash
# Priority 1: Validation-set MAE permutation feature importance
python scripts/run_explainability.py

# Priority 2: Four-model chronological benchmark & deep diagnostics
python scripts/run_diagnostics.py

# Priority 3: Systematic Severity x Duration synthetic anomaly benchmark (240 events)
python scripts/run_synthetic_benchmark.py

# Priority 4: Three-way detector ablation study (ML Only vs Peer Only vs Combined)
python scripts/run_ablation.py

# Phase III: Multi-plant residential portfolio ingestion, ERA5 weather alignment,
#            4-model hourly benchmark, Sept 25-26 storm forensics & 5 reports
python scripts/run_residential_pipeline.py
```

### 5. Launch the Dashboard
Start the local Streamlit application:
```bash
streamlit run app.py
```
Open your browser to `http://localhost:8501`.

---

## Empirical Modeling, Diagnostics, Explainability & Detection Results

### 1. Four-Model Chronological Benchmark (10-Feature Baseline)
Evaluated strictly on identical timestamp-grouped chronological partitions — **Validation (Jun 4–11, 2020; n = 15,896)** for model selection and **Held-Out Test (Jun 11–17, 2020; n = 16,236)** for out-of-time evaluation:

| Model | Val MAE (kW) | Val RMSE (kW) | Val $R^2$ | Val WAPE (%) | Test MAE (kW) | Test RMSE (kW) | Test $R^2$ | Test WAPE (%) | Selected? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | **0.1055** | **0.2127** | **0.7210** | **21.95%** | **0.0704** | **0.1704** | **0.7337** | **16.46%** | **Yes (Lowest Val MAE)** |
| HistGradientBoosting | 0.1092 | 0.2139 | 0.7181 | 22.70% | 0.0699 | 0.1646 | 0.7515 | 16.35% | No |
| Ridge Regression | 0.1481 | 0.2541 | 0.6021 | 30.80% | 0.1120 | 0.1814 | 0.6982 | 26.18% | Reference |
| Dummy (Mean Baseline) | 0.3548 | 0.4038 | -0.0051 | 73.79% | 0.2901 | 0.3401 | -0.0614 | 67.83% | Baseline |

- **Selection Integrity**: Random Forest was selected strictly on Validation MAE (`0.1055 kW`). Although HistGradientBoosting achieved a `0.5 W` lower Held-Out Test MAE (`0.0699` vs `0.0704 kW`), selection was intentionally **not** changed on test results to prevent test-set leakage.
- **External Weather Enrichment Finding**: Adding regional hourly ERA5 reanalysis weather (`Open-Meteo`, 16 features) increased Random Forest validation MAE by `+1.99%` (`0.1055 → 0.1076 kW`, Val WAPE `21.95% → 22.37%`; Enriched HistGBR Val MAE `0.1087 kW`, Enriched Ridge Val MAE `0.1498 kW`). Onsite pyranometers and module thermocouples capture local array physics directly without 11 km spatial smoothing; per Occam's razor, the simpler 10-feature baseline was retained.
- **Honest Plant & Inverter Diagnostics** ([reports/model_diagnostics.md](reports/model_diagnostics.md)):
  - **Plant 1 (`4135001`)**: Test `MAE = 0.0299 kW`, `RMSE = 0.0673 kW`, `R² = 0.9630`, `WAPE = 5.94%` (`0.65%` high-sun near-zero intervals).
  - **Plant 2 (`4136001`)**: Test `MAE = 0.1096 kW`, `RMSE = 0.2297 kW`, `R² = 0.3812`, `WAPE = 30.94%` — driven by `27.87%` high-irradiance near-zero inverter dropouts where the weather baseline rightly expects `0.5–1.3 kW`. Four Plant 2 inverters (`Qf4GUc1pJu5T6c6`, `Mx2yZCDsyf6DPfv`, `oZ35aAeoifZaQzV`, `4UPUqMRk7TRMgml`) exhibit negative test $R^2$ (`-0.5660` to `-0.1032`) and rank #1–#4 in operational urgency.

### 2. Model Explainability: Permutation Feature Importance (Validation Split, MAE Scoring)
Computed on all `15,896` validation observations (`10` repeats, `random_state=42`, baseline Val MAE = `0.1055 kW`; [reports/feature_importance.json](reports/feature_importance.json)):
1. **`IRRADIATION`** (`+0.3079 ± 0.0019 kW`, `+291.8%` MAE) — Dominant physical energy input.
2. **`PLANT_ID`** (`+0.0297 ± 0.0011 kW`, `+28.1%` MAE) — Systemic Plant 1 vs. Plant 2 operational disparity.
3. **`SOURCE_KEY`** (`+0.0194 ± 0.0004 kW`, `+18.4%` MAE) — Inverter-level peak capacity and baseline variation.
4. **`AMBIENT_TEMPERATURE`** (`+0.0039 ± 0.0003 kW`, `+3.7%` MAE) — Thermal context alongside cell heating.
5. **`TEMP_DIFF`** (`+0.0031 ± 0.0001 kW`, `+2.9%` MAE) — Panel heating above ambient air (shares correlated signal with `MODULE_TEMPERATURE` at `#6`, `+0.0027 kW`).
- *Note*: Permutation importance measures **predictive dependence**, not physical causation. `sin_day_of_year` and `cos_day_of_year` register `0.0000 kW` because all validation timestamps (Jun 4–11) fall strictly after the training cutoff (Jun 4) in learned tree splits.

![Permutation Feature Importance](reports/figures/feature_importance.png)

### 3. Operational Energy Accounting (Held-Out Test Partition)
- **Measured Fleet Generation**: 1,736.26 kWh
- **Model-Predicted Expected Generation**: 1,724.51 kWh
- **Total Positive Residual Shortfall**: 137.02 kWh (7.95% of expected)
- **Persistent Actionable Shortfall ($\ge 45$m)**: **89.44 kWh (5.19% loss)**
- **Transient Noise Filtered**: 47.58 kWh suppressed (nuisance cloud fluctuations)
- **Accumulated Inverter Alert-Hours**: 158.75 alert-hours (Plant 1: 11.5 h; Plant 2: 147.25 h; 3.91% of daylight intervals)
- **Facility Disparity**: Plant 2 accounts for **92.6% of all fleet persistent shortfall** (82.80 kWh), driven by chronic daytime inverter dropouts.

### 4. Synthetic Anomaly Benchmark & Detector Ablation Study
- **Synthetic Sensitivity Sweep** ([reports/synthetic_benchmark/summary.json](reports/synthetic_benchmark/summary.json)): `240` controlled daytime power reductions (`-20%, -40%, -60%, -80%` × `15, 30, 45, 60, 90 min`, `seed = 42`) across 4 representative inverters (2 Plant 1, 2 Plant 2) on isolated in-memory copies:
  - **Transient (`<45m`) Suppression**: **96 / 96 (100.0%)** suppressed across all severities.
  - **Persistent (`≥45m`) Synthetic Detection**: **125 / 144 (86.8%)** detected; mean detection delay **45.6 min** (30.6 min timestamp lag; floor 45.0 min for a 3-interval filter).
  - *Safeguard*: These are **synthetic benchmark results**, not real-world fault-detection accuracy; unmodified historical alert frequency (`3.91%`) is not automatically a false-positive rate because ground-truth fault labels are unavailable.
- **Detector Ablation Study** ([reports/detector_ablation.md](reports/detector_ablation.md)):

| Configuration | Historical Alert-Hours | Historical Shortfall (kWh) | Broad Low-Output Inv-Ints Flagged (of 66) | Synthetic ≥45m Detection | Synthetic Mean Delay |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Config A: ML Residual Only (+ Persistence)** | 121.75 h | 77.68 | 11 / 66 | 52.1% (75/144) | 47.4 min |
| **Config B: Peer Cohort Only (+ Persistence)** | 146.75 h | 83.48 | **0 / 66** | 86.8% (125/144) | 45.6 min |
| **Config C: Combined ML + Peer (+ Persistence)** | **158.75 h** | **89.44** | **15 / 66** | **86.8% (125/144)** | **45.6 min** |

![Synthetic Sensitivity Heatmap](reports/figures/synthetic_sensitivity_heatmap.png)

### 5. Plant 2 High-Irradiance Threshold Recalibration
- In Milestone 4, the Plant 2 high-irradiance cohort threshold calibrated to **1.119 kW** because 35.9% of validation records were simultaneous zero-power outages.
- In Milestone 5, calibrating cohort thresholds exclusively on operating inverters ($P > 0.05$ kW under high sun) reduced the cohort threshold to **0.0846 kW (84.6 W)**, restoring full sensitivity to partial string derates while catastrophic dropouts are directly flagged by the inverter ML baseline.

---

## Phase II | Residential Solar Intelligence

### 1. Architectural Scope & Privacy Governance
Phase II expands the platform from public multi-inverter commercial solar fleets to **residential single-phase rooftop systems**, ingesting telemetry from a real **Havells 5.0 kW single-phase string inverter**:
- **Strict Privacy Guarantees**: Hardware serial numbers (`SN`, `Device SN`), internal device names, account credentials, and inverter PCU IDs are scrubbed dynamically during ingestion. Raw residential data is strictly gitignored in `data/home_havells/` and kept out of version control.
- **Dynamic Ingestion**: Ingests files via dynamic globbing (`data/home_havells/raw/*.csv`) without hardcoded machine paths or filenames.
- **Graceful Unloaded State**: If local exports are absent, the dashboard renders an informative onboarding state with step-by-step instructions rather than inventing phantom telemetry.

### 2. Empirical Exploratory Data Analysis (EDA)
Re-derived directly from the 7-day Havells export (October 20–26, 2026):
- **Telemetry Volume**: **997 synchronous readings**, 63 telemetry channels, **0 missing values**, **0 duplicate timestamps**.
- **Sampling Cadence**: Nominal **5.0-minute daytime sampling** with standard clock jitter ($\pm 4$s).
- **Nocturnal Sleep Cycles**: Exactly **6 overnight gaps** ($\sim 12$ hours each), corresponding strictly to natural sunset inverter shutdown ($\sim 17:55$) and sunrise wake-up ($\sim 06:01$). **Zero unexpected daytime communication dropouts occurred**.
- **Peak AC Power**: **3.58 kW** ($3,580.0\text{ W}$) observed at midday on Oct 20, operating at **71.6% of rated 5.0 kW nameplate capacity** without clipping.
- **Daily Energy Accounting**:
  - Oct 20 (Tue): **22.79 kWh** (Peak: 3.58 kW)
  - Oct 21 (Wed): **20.83 kWh** (Peak: 3.39 kW)
  - Oct 22 (Thu): **20.49 kWh** (Peak: 3.33 kW)
  - Oct 23 (Fri): **19.70 kWh** (Peak: 3.33 kW)
  - Oct 24 (Sat): **18.20 kWh** (Peak: 3.07 kW)
  - Oct 25 (Sun): **16.78 kWh** (Peak: 2.80 kW)
  - Oct 26 (Mon): **16.15 kWh** (Peak: 2.63 kW)
  - **7-Day Cumulative Production**: **134.94 kWh** (Daily Mean: **19.28 kWh/day**).
- **Three-Way Accounting Reconciliation**:
  - Cumulative Odometer Delta: $7,992.0 - 7,857.1 = \mathbf{134.90\text{ kWh}}$
  - Daily Reset Counter Sum: $\sum \Delta E_{\text{daily}} = \mathbf{134.94\text{ kWh}}$
  - Discrete Trapezoidal Integral: $\sum P(t)\Delta t = \mathbf{135.90\text{ kWh}}$ ($+0.7\%$ due to 5-min discretization).
- **Operating States**: Grid connected (965 intervals, 96.8%), Waiting (23 intervals, 2.3% at sunrise), Recoverable Fault (7 intervals, 0.7% transient grid excursions), Checking (2 intervals, 0.2%).
- **Thermocouple Semantics**: Distinguished internal chassis motherboard temperature (0–61°C) and heatsink radiator temperature (0–62°C) from external weather station ambient observations.

### 3. Forecasting Pipeline Architecture & Honest Readiness
- **Proposed Architecture**:
  $$\text{Historical Telemetry} + \text{Historical Weather/GHI} + \text{NWP Forecasts} \to \text{Features} \to \text{Regression Baseline} \to \text{Day-Ahead Forecast}$$
- **Readiness Scorecard**:
  - Inverter Telemetry: **Available** (997 intervals, 7 days verified).
  - External Weather: **Pending Alignment** (requires verified rooftop GPS coordinates for NSRDB / Open-Meteo).
  - Live Inverter API: **Pending Authorization** (OAuth cloud webhook / Modbus TCP gateway).
  - Validated Day-Ahead Model: **Phase III Roadmap**.
- **Critical Limitation Notice**: In compliance with `AGENTS.md`, no fabricated day-ahead prediction is presented for tomorrow. A 7-day export is valuable for diurnal profiling and baseline establishment, but is insufficient for multi-season day-ahead forecasting without overfitting.

---

## Phase III | Multi-Plant Residential Solar Intelligence (Separate ML Track)

Phase III introduces an independently trained and evaluated **three-plant residential rooftop ML engine** across Lucknow, India (May–October 2026) alongside the preserved Phase I utility-scale platform (Phase I metrics are completely untouched: Test MAE `0.0704 kW`, $R^2 = 0.7337$).

### 1. Three-Plant Portfolio Audit & Source Reconciliation (`HOME_001`, `HOME_002`, `HOME_003`)
- **Portfolio Registry**: Anonymised installations managed in local gitignored `data/residential_portfolio/metadata/plants.json` (template tracked at [plants.template.json](data/residential_portfolio/metadata/plants.template.json)), pointing directly to `data/home_havells/raw/home_1/`, `home_2/`, and `home_3/`. Unknown inverter AC ratings, tilt, and azimuth are kept explicitly `Unknown` (never assumed equal to DC capacity).
- **Verified Three-Plant Coverage** ([reports/residential_three_plant_audit.md](reports/residential_three_plant_audit.md)):

| Plant ID | Installed DC | Inverter AC | Coverage (IST) | Clean 5-min Rows | Peak AC Power (% DC) | Quantisation | Trusted Energy (kWh) | Mean Daily (kWh/kWp) | Daytime Gaps (>10m) |
| :--- | :---: | :---: | :--- | ---: | ---: | :---: | ---: | ---: | ---: |
| `HOME_001` | 5.0 kWp | 5.0 kW | May 1 – Oct 29, 2026 (182 d) | 28,402 *(4,459 dups removed)* | 3,700 W (74.0%) | 100 W (XLSX) / 10 W (CSV) | 3,494.82 | 3.84 | 23 |
| `HOME_002` | 3.0 kWp | Unknown | May 1 – Oct 31, 2026 (184 d) | 28,316 *(0 dups)* | 3,120 W (104.0%) | 10 W | 2,245.32 | 4.07 | 16 |
| `HOME_003` | 3.0 kWp | Unknown | May 18 – Oct 31, 2026 (167 d) | 23,070 *(0 dups)* | 2,740 W (91.3%) | 10 W | 1,987.80 | 3.97 | 254 |

- **HOME_001 Source Reconciliation (Oct 20–26)**: The overlapping 7-day 63-channel inverter CSV (`10 W` resolution, device clock `:02/:07/:12`) is kept strictly as an independent reconciliation and electrical diagnostics reference so it never double-counts against the uniform 6-month portal XLSX stream (`100 W` resolution, `:00/:05/:10`). Canonical 7-day XLSX integral (`131.71 kWh`) reconciles within **`-2.40%`** of the inverter hardware daily counter (`134.94 kWh`).

### 2. Lucknow ERA5 Weather Alignment & Real Event Investigation
- **Weather Enrichment** ([reports/residential_weather_analysis.md](reports/residential_weather_analysis.md)): `4,416` hourly Open-Meteo ERA5 reanalysis records per plant (`2026-05-01` → `2026-10-31`, `Asia/Kolkata`, locally cached as Parquet). Each installation maps to its private neighborhood-level Lucknow ERA5 cell (`HOME_003` is explicitly tagged as a **shared representative local weather-grid point**, NOT exact rooftop coordinates).
- **Sept 25–26, 2026 Three-Home Simultaneous Proof** ([reports/residential_event_investigation.md](reports/residential_event_investigation.md)): All three Lucknow homes collapsed simultaneously during `135–154 mm` of 2-day monsoon rainfall and ~100% cloud cover (`HOME_001`: `0.27` & `0.31`, `HOME_002`: `0.42` & `0.16`, `HOME_003`: `0.47` & `0.49 kWh/kWp`) and recovered cleanly on Sept 28 (`4.25–5.26 kWh/kWp`) → classified **`Weather-consistent low generation`**.
- **Portfolio-Wide Plant-Day Partition (All 533 Observed Plant-Days, Mutually Exclusive)**: `483` (`90.6%`) **`Normal / within expected operating range`** + **`50` (`9.4%`) flagged unusual plant-days** (`34` `Data-quality or communication issue`, `11` `Insufficient evidence`, `5` `Weather-consistent low generation`, `0` `Unexplained candidate underperformance` dry-sky full days; `483 + 34 + 11 + 5 + 0 = 533`), plus `55` midday zero-output streaks (`>= 30 min`, flagging dry-sky candidate grid outages / anti-islanding trips).

![Daily Specific Yield vs Lucknow Weather](reports/figures/residential_daily_generation_vs_weather.png)

### 3. Residential ML Benchmarks — Experiment A (Temporal) & Experiment B (Leave-One-Plant-Out)
Explicitly labeled **Historical Reanalysis-Based Expected-Generation Modeling (NOT Day-Ahead Forecasting)** across `6,518` clean daylight hours ([reports/residential_model_benchmark.md](reports/residential_model_benchmark.md), [reports/residential_cross_plant_evaluation.md](reports/residential_cross_plant_evaluation.md)):

- **Experiment A — Independent Per-Plant Temporal Split** (Train May–Aug / Val Sept [Selection ONLY] / Held-Out Test Oct):

| Plant ID | Selected on Val MAE | Test MAE (kWh) | Test NMAE (% DC) | Test RMSE (kWh) | Test $R^2$ | Test WAPE (%) | Test Daily MAE (kWh) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `HOME_001` (5 kWp) | **HistGradientBoosting** | 0.3175 | 6.35% | 0.4296 | 0.8516 | 18.9% | 2.14 |
| `HOME_002` (3 kWp) | **Ridge Regression** | 0.1972 | 6.57% | 0.2603 | 0.8439 | 20.5% | 1.53 |
| `HOME_003` (3 kWp) | **HistGradientBoosting** | 0.2792 | 9.31% | 0.3695 | 0.7493 | 25.9% | 1.82 |

- **Experiment B — Strict Three-Plant Leave-One-Plant-Out** (Zero held-out plant leakage; `plant_id` excluded; train-only internal validation selection; explicit N=3 limited-sample caveat):

| Experiment | Train Plants | Unseen Test Plant | Train-Only Selected Model | Unseen MAE (kWh) | NMAE (% DC) | Unseen $R^2$ | WAPE (%) | Daily MAE (kWh) | Mean Bias (kWh) |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Exp 1** | `HOME_001 + HOME_002` | `HOME_003` (3 kWp) | Random Forest | 0.1789 | 5.96% | **0.8821** | 17.8% | 1.32 | -0.1064 |
| **Exp 2** | `HOME_001 + HOME_003` | `HOME_002` (3 kWp) | Random Forest | 0.1571 | 5.24% | **0.8838** | 16.7% | 1.04 | +0.0195 |
| **Exp 3** | `HOME_002 + HOME_003` | `HOME_001` (5 kWp) | HistGradientBoosting | 0.2567 | 5.13% | **0.8917** | 17.2% | 1.94 | +0.1389 |

- **Cross-Plant Weather Synchrony (165 Common Days)**: Daily specific yield correlation between `HOME_001` and `HOME_002` reaches **`r = 0.9624`**, while `HOME_003` correlates at `r = 0.75–0.77` due to frequent daytime telemetry gaps — jumping to **`r = 0.963–0.981`** across all three homes on the `43` strictly gap-free complete common days!
- **Optional SOLARMAN OpenAPI Client**: Preserved cleanly in [src/solarman_client.py](src/solarman_client.py), [.env.example](.env.example), and [scripts/test_solarman_connection.py](scripts/test_solarman_connection.py). The dashboard operates 100% offline without requiring API credentials.

![Three-Plant Leave-One-Plant-Out](reports/figures/residential_cross_plant_lopo.png)

### 4. Operational Day-Ahead Residential PV Forecasting (`ecmwf_ifs`), Uncertainty & Installer Portfolio
Separate from both the Phase I utility model and the ERA5 historical reanalysis reference above, [src/residential_forecasting.py](src/residential_forecasting.py) and [scripts/run_day_ahead_backtest.py](scripts/run_day_ahead_backtest.py) implement a true **fixed-cycle day-ahead forecasting backtest** using **Open-Meteo Single Runs API (`ecmwf_ifs`, ECMWF IFS HRES 9 km)**:
- **Archived Single-Run Backtracing** ([reports/day_ahead_weather_availability.md](reports/day_ahead_weather_availability.md)): `184 / 184` daily runs retrieved and cached locally (`May 1 – Oct 31, 2026`, `13,248` hourly rows, `0` missing runs, `100%` completeness across all 10 forecast variables). For every target local date `D`, uses strictly `run = D-1 06:00 UTC` (`11:30 IST`), assumed operationally issued at `D-1 18:00 IST` (lead times `13.0–36.0 h`, aligned to exact `(H-1:30, H:30]` IST inverter buckets with zero phase error and zero post-18:00 IST lag leakage).
- **Held-Out October 2026 Day-Ahead Benchmark** ([reports/day_ahead_forecast_benchmark.md](reports/day_ahead_forecast_benchmark.md)):

| Plant ID | Selected Model (Sept Val MAE) | Oct Hourly MAE (kWh) | Oct NMAE (% DC) | Oct Hourly $R^2$ | Oct Daily MAE (kWh) | Oct Daily WAPE | Matched ERA5 Oct $R^2$ *(Identical Intervals, Not Forecast)* |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `HOME_001` (5 kWp) | **Ridge Regression (ECMWF IFS)** | 0.3853 | 7.71% | 0.8048 | 3.39 | 17.3% | 0.8257 (+5.5% hMAE gap) |
| `HOME_002` (3 kWp) | **Ridge Regression (ECMWF IFS)** | 0.2156 | 7.19% | 0.8222 | 1.57 | 14.1% | 0.8759 (+24.8% hMAE gap) |
| `HOME_003` (3 kWp) | **Random Forest (ECMWF IFS)** | 0.2813 | 9.38% | 0.7593 | 3.41 | 24.4% | 0.8561 (+31.4% hMAE gap) |

- **Cold-Start Cross-Site Day-Ahead LOPO** (zero `plant_id`, zero site lags, unseen home + unseen October): `HOME_003` $R^2 = 0.815$ (`17.4%` daily WAPE), `HOME_002` $R^2 = 0.868$ (`10.1%`), `HOME_001` (`3 → 5 kWp` transfer) $R^2 = 0.868$ (`11.3%`) — with explicit `N = 3` limited-sample honesty.
- **Empirical Prediction Intervals** ([reports/day_ahead_uncertainty.md](reports/day_ahead_uncertainty.md)): Calibrated strictly on **September 2026 validation residuals** (never October test), clipped at `0.0 kWh`. On October clean test days, nominal 80% / 90% daily intervals achieved **`95.1%` / `100.0%`** pooled coverage (mean width `11.18` / `18.89 kWh`; 3-home 11 kWp portfolio total `96.6%` / `96.6%`), transparently demonstrating conservative over-coverage under monsoon-to-autumn seasonal shift.
- **Installer Portfolio Intelligence**: Dedicated **Day-Ahead Forecast & Installer Portfolio** dashboard view (`11 kWp` total across 3 sites) with 24-hour shaded uncertainty curves, capacity-normalised `kWh/kWp` yield comparisons, and telemetry-gap flags separate from hardware faults.
- **External Benchmark References**: Referenced [upb-nlp/PV-Generation-Dataset](https://github.com/upb-nlp/PV-Generation-Dataset) (CC BY 4.0, two 50 kW Romanian PV systems with archived forecasts) for archived-forecast backtesting structure without merging Romanian data into Lucknow training; retained Ausgrid (2010–2013) for future generation-only scaling (explicitly noting no matching archived IFS forecasts exist for 2010–2013).

![Day-Ahead Uncertainty Fan](reports/figures/day_ahead_uncertainty_fan.png)

### 5. Live Operational Next-Day Forecasting (No-Lag ECMWF IFS HRES Track)
To support genuine next-day generation estimates without requiring live inverter telemetry polling, [src/live_forecasting.py](src/live_forecasting.py) and [scripts/train_live_nolag_models.py](scripts/train_live_nolag_models.py) operationalize the separately audited **ECMWF Forecast Weather + Solar Geometry (No Site Lags)** model configuration (`DAY_AHEAD_FEATURES_CROSS_SITE`, 22 features, zero generation lags; full technical report in [reports/live_next_day_forecasting.md](reports/live_next_day_forecasting.md)):

- **Separate No-Lag Model Artifacts (`models/live_nolag/`)**: Trained strictly on May–Aug 2026 and selected strictly on September 2026 validation hourly MAE (`Random Forest (ECMWF IFS)` for all three homes), reproducing audited October held-out test metrics bit-for-bit (`HOME_001`: `0.3677 kWh` hMAE / `3.50 kWh` dMAE / `R² = 0.8080`; `HOME_002`: `0.1881 kWh` / `1.40 kWh` / `R² = 0.8400`; `HOME_003`: `0.2806 kWh` / `3.38 kWh` / `R² = 0.7628`) while leaving lag-based backtest models untouched.
- **Strict Weather Contract & Non-Substitution**: Queries Open-Meteo Single Runs API (`https://single-runs-api.open-meteo.com/v1/forecast`, `models=ecmwf_ifs`, fixed `D-1 06:00 UTC` run, exact `00:30–23:30 IST` buckets, leads `13.0–36.0 h`). If the required `06:00 UTC` run is not yet published, reports explicit `RUN_NOT_YET_AVAILABLE` rather than substituting another model, cycle, or archived October data.
- **Experimental Seasonal & Uncertainty Discipline**: Live forecasts beyond October 2026 are explicitly labeled *"Experimental operational forecast — seasonal generalization beyond the evaluated May–October period has not yet been validated"* and display point estimates + historical October reference error rather than unvalidated live-season uncertainty bands.
- **Dashboard Experience**: The dedicated **Generation Forecast** page provides **Next-Day Forecast** (primary live mode) alongside the preserved **Historical Backtest** mode.

---

## Repository Structure

```
├── AGENTS.md                          # Repository rules & architecture guidelines
├── conftest.py                        # Root pytest configuration
├── requirements.txt                   # Production & development dependencies
├── app.py                             # Interactive Streamlit dashboard (6 Apple-inspired views)
├── src/
│   ├── __init__.py
│   ├── data.py                        # Raw data loading, parsing, join validation & canonical AC_POWER_KW
│   ├── features.py                    # Leakage-safe features, cyclical encodings & weather candidates
│   ├── weather.py                     # Open-Meteo historical weather client & interval-safe alignment
│   ├── train.py                       # Chronological splitting, pipeline training & evaluation
│   ├── detect.py                      # Dual-baseline anomaly detection, kW thresholds & persistence
│   ├── loss.py                        # Energy shortfall quantification & inverter ranking in kWh
│   ├── dashboard_data.py              # Cached dashboard data loaders & synthetic simulation engine
│   ├── residential.py                 # Phase II: Dynamic discovery, PII stripping & 7-day telemetry analytics
│   ├── residential_portfolio.py       # Phase III: Multi-plant XLSX/CSV importer, gap audit & trapezoidal energy
│   ├── residential_weather.py         # Phase III: Open-Meteo Geocoding audit, ERA5 archive cache & alignment
│   ├── residential_ml.py              # Phase III: Independent residential ML pipeline (Exp A temporal & Exp B LOPO)
│   ├── residential_dashboard.py       # Phase III: Multi-plant residential portfolio dashboard renderer
│   └── solarman_client.py             # Phase III (Optional): Authenticated SOLARMAN OpenAPI read-only client
├── scripts/
│   ├── audit_raw_data.py              # Milestone 1: Raw data inspection & schema verification
│   ├── audit_units_and_physics.py     # Milestone 5: Physical unit & empirical power audit
│   ├── build_dataset.py               # Milestone 2: Cleaning, merging & feature generation
│   ├── fetch_historical_weather.py    # Milestone 5: Open-Meteo archive retrieval & caching
│   ├── train_models.py                # Milestone 3: Model training & validation selection
│   ├── compare_weather_models.py      # Milestone 5: Fair baseline vs weather-enriched comparison
│   ├── detect_anomalies.py            # Milestone 4/5: Anomaly detection & loss intelligence
│   ├── inspect_havells.py             # Phase II: Real Havells CSV inspection & data quality audit
│   ├── verify_energy_arithmetic.py    # Phase II: Trapezoidal vs counter energy verification
│   ├── run_residential_pipeline.py    # Phase III: End-to-end residential portfolio ingestion, ERA5 & ML pipeline
│   ├── test_solarman_connection.py    # Phase III (Optional): Sanitized SOLARMAN OpenAPI connectivity verifier
│   └── qa_dashboard_inspection.py     # Milestone 6: Automated browser QA inspection via CDP
├── tests/
│   ├── test_raw_data_audit.py         # Tests for raw schema invariants & join cardinalities
│   ├── test_data_pipeline.py          # Tests for merge preservation & leakage prevention
│   ├── test_unit_conversions.py       # Tests for canonical kW conversion & physical bounds
│   ├── test_weather_enrichment.py     # Tests for external weather cache, schema & alignment
│   ├── test_model_training.py         # Tests for chronological splits & unseen categories
│   ├── test_anomaly_detection.py      # Tests for persistence, gaps & shortfall math
│   ├── test_dashboard.py              # Tests for dashboard data pipelines & simulation
│   ├── test_residential.py            # Tests for Phase II residential data, PII stripping, units & daily math
│   ├── test_residential_ml.py         # Tests for Phase III multi-plant importer, ERA5 alignment, Exp A & Exp B
│   ├── test_showcase_upgrades.py      # Tests for explainability, diagnostics, synthetic sweep & ablation
│   └── test_solarman_client.py        # Mocked unit tests for SOLARMAN OpenAPI client & secret redaction
├── reports/
│   ├── milestone_1_data_audit.md          # Raw schema invariants & data quality audit
│   ├── milestone_2_data_pipeline.md       # Cleaning, feature engineering & merge verification
│   ├── milestone_5_unit_audit.md          # Physical unit & empirical power audit (canonical kW/kWh)
│   ├── milestone_5_weather_enrichment.md  # Onsite vs Open-Meteo external weather comparison
│   ├── metrics_milestone_5_comparison.json# Current machine-readable model benchmark metrics
│   ├── anomaly_report_milestone_5.json    # Current machine-readable anomaly & loss report
│   ├── figures/                           # Dashboard screenshots & evaluation figures
│   │   ├── milestone_5_dashboard_overview.png
│   │   ├── milestone_5_dashboard_explorer.png
│   │   ├── milestone_5_dashboard_prioritization.png
│   │   ├── milestone_5_dashboard_synthetic.png
│   │   ├── milestone_5_dashboard_methodology.png
│   │   ├── phase_ii_residential_intelligence.png
│   │   ├── phase_ii_residential_charts_and_pipeline.png
│   │   └── phase_ii_roadmap.png
```

---

## Core Operational Rules & Honest Methodology

1. **Strict Chronological Splitting**:
   - Splitting is performed exclusively on sorted unique timestamps (60% Train, 20% Validation, 20% Out-of-Time Test). Observations from the same timestamp are strictly kept together to eliminate temporal leakage.
2. **Zero Target Leakage**:
   - Contemporaneous `DC_POWER`, `DAILY_YIELD`, and `TOTAL_YIELD` are strictly excluded from predictors. Models rely purely on meteorological conditions (`IRRADIATION`, `TEMPERATURES`), cyclical time, and inverter identity.
3. **Dual Detection Baselines**:
   - **Inverter-Specific Baseline**: Catches sudden acute dropouts relative to an inverter's weather expectations.
   - **Capacity-Normalized Peer Cohort Baseline**: Compares an inverter against its plant peers, preventing chronic underperformance from being normalized as baseline behavior.
4. **Strict Persistence Filtering**:
   - Requires $\ge 3$ consecutive 15-minute observations ($\ge 45$ minutes) to filter out transient cloud shadows. Missing intervals are never bridged or counted as zero power.
5. **Honest Terminology & Non-Claims**:
   - Detections identify **candidate underperformance events**, not verified hardware failures.
   - Shortfall calculations reflect **potential unperformed energy**, not guaranteed recoverable financial revenue.
   - Flagged hours represent **accumulated inverter alert-hours**, not plant downtime.
   - The platform evaluates **historical held-out test intervals**, not real-time feeds.
   - Synthetic events are executed in an **isolated in-memory sandbox**, keeping historical records completely unaltered.

---

## Project-Wide Explanation Layer, ML Value Evidence & Solar Intelligence Assistant

To ensure both non-technical users (homeowners, students, installers) and technical reviewers (professors, ML engineers) can audit every chart and claim without black-box opacity, the dashboard includes a dedicated **Context, Explanation & ML Value Intelligence Layer**:

- **Global Simple Mode vs. Technical Mode**: Toggle in the sidebar across all 8 dashboard views—translating metrics (`kW` vs `kWh`, `MAE`, `RMSE`, `R²`, `WAPE`, residuals, empirical prediction intervals) into plain English or full statistical/methodology depth while sharing identical verified facts.
- **Page Explanations, Dynamic Key Takeaways & "Explain This Chart"**: Every major page and chart dynamically summarizes what is shown, how to read it, actual conclusions computed from the active selection, and what the evidence does *and does not* prove.
- **Dedicated `Why ML? — Evidence & Intelligence` Page (`src/ml_value_page.py`)**:
  - **Phase I Utility Baselines**: Compares Dummy Mean (`0.2901 kW`), Simple Linear Irradiance Statistical Baseline (`0.1085 kW`, univariate OLS — not a `pvlib` simulation), Ridge (`0.1120 kW`), HistGBR (`0.0699 kW`), and validation-selected Random Forest (`0.0704 kW`, **-35.1% MAE vs Linear Irradiance**, **-75.7% vs Dummy**), plus 6-stage detector component ablation and exact 66-inverter-interval broad low-output audit (`0/66` Peer Only vs `63/66` pre-persistence ML / `11/66` ML Only / `15/66` Combined persistent).
  - **Feature Information-Value Ablations**: Chronological zero-leakage ablations matching exact production model pools & rows across Phase I utility, Residential ERA5, and Day-Ahead ECMWF IFS (confirming NWP forecasts cut October hourly MAE by **26.3%–50.6%** over solar geometry alone, while Group 3 reproduces production metrics bit-for-bit).
  - **Honest Negative Findings & 4 Real-Data Case Studies**: Explicitly documents where ML lost or was rejected alongside verified wins (full report: `reports/ml_value_and_explanation_layer.md`; 3–5 min professor brief: `presentation/why_ml_in_this_project.md`).
- **Grounded Hybrid Solar Intelligence Assistant (`src/solar_assistant.py`)**: Offline-capable **deterministic retrieval engine** (not a generative LLM by default; explicitly disclosed) hydrated directly from verified JSON reports + live active page/chart context, with strict epistemic guardrails and report citations (optional `OPENAI_API_KEY` / `GEMINI_API_KEY` support never required).

```bash
# Reproduce ML Value, Baseline & Feature Ablation Evidence + Figure
python scripts/run_ml_value_analysis.py
```

---

## Domain Limitations & Boundaries

1. **Short Observation Horizon (Utility 34 Days; Residential 6 Months)**: Phase I SCADA is confined to early summer (May 15 – June 17, 2020), and residential telemetry covers May–October 2026 only. Extrapolating losses annually or assuming winter generalization without full-year validation is invalid.
2. **Approximate Coordinates**: Utility coordinates ($14.35^\circ\text{ N}, 77.49^\circ\text{ E}$) represent the literature-reported Kottapalle region; residential coordinates are private neighborhood approximations (`HOME_003` shares `HOME_002`'s representative Lucknow grid).
3. **Absence of Ground-Truth Maintenance Telemetry**: Without maintenance tickets or inverter error logs, deviations are flagged as **candidate anomalies** requiring physical inspection, not proven component failures.

---

## Documentation & Evaluation Deliverables

| Deliverable | Link | Purpose |
| :--- | :--- | :--- |
| **Easy-to-Explain Evaluation PPT (15 Slides)** | [Adaptive_Solar_Project_Evaluation_Easy_Explain.pptx](presentation/Adaptive_Solar_Project_Evaluation_Easy_Explain.pptx) | Student-friendly B.Tech evaluation deck with Technology Stack slide, diagrams & plain-English slides |
| **Detailed Technical Presentation (15 Slides)** | [Adaptive_Solar_Performance_Loss_Intelligence_Evaluation.pptx](presentation/Adaptive_Solar_Performance_Loss_Intelligence_Evaluation.pptx) | Deep academic evaluation deck covering all phases, ablations & QA |
| **Easy-Explain Speaker Notes** | [project_evaluation_speaker_notes.md](presentation/project_evaluation_speaker_notes.md) | 30–60s natural speaking scripts, terminology guides & likely professor Q&A per slide |
| **Formal University Project Report (Word)** | [Adaptive_Solar_Performance_Loss_Intelligence_Project_Report.docx](reports/Adaptive_Solar_Performance_Loss_Intelligence_Project_Report.docx) | Editable Times New Roman university-format report (15–20 pages) |
| **Formal University Project Report (PDF)** | [Adaptive_Solar_Performance_Loss_Intelligence_Project_Report.pdf](reports/Adaptive_Solar_Performance_Loss_Intelligence_Project_Report.pdf) | Print-ready PDF export with verified pagination & Table of Contents |
| **Project Structure & File Guide** | [PROJECT_STRUCTURE_GUIDE.md](docs/PROJECT_STRUCTURE_GUIDE.md) | Complete repository map, execution flows & 10 must-know files for viva |
| **One-Page Folder Quick Reference** | [PROJECT_FOLDER_QUICK_REFERENCE.md](docs/PROJECT_FOLDER_QUICK_REFERENCE.md) | Fast one-page lookup of every folder, command & model track |
| **Final Evaluation & Viva Cheat Sheet** | [FINAL_EVALUATION_CHEAT_SHEET.md](presentation/FINAL_EVALUATION_CHEAT_SHEET.md) | 1-min intro, 3-min demo flow, core concepts & 20 viva Q&A |
| **Live Next-Day Forecasting Methodology** | [live_next_day_forecasting.md](reports/live_next_day_forecasting.md) | No-lag operational architecture, ECMWF 06Z contract, Dec 1 test & seasonal caveats |
| **ML Value & Explanation Layer Audit** | [ml_value_and_explanation_layer.md](reports/ml_value_and_explanation_layer.md) | Verified ML-vs-baseline benchmarks, ablations & honest negative findings |
| **Demo Runbooks & Scripts** | [day_ahead_forecast_demo_runbook.md](presentation/day_ahead_forecast_demo_runbook.md) · [final_showcase_script.md](presentation/final_showcase_script.md) | Step-by-step live dashboard walkthroughs |

---

## Local Setup, Privacy & Model Artifact Portability

To protect homeowner privacy and comply with repository hygiene rules, **raw datasets, private metadata, weather API caches, secrets, and binary `.joblib` models are intentionally excluded from GitHub via `.gitignore`**. A fresh public clone will therefore not immediately contain local `.joblib` models or raw private telemetry.

### Provisioning Local Artifacts Safely
1. **Utility-Scale SCADA (Public Kaggle Dataset)**:
   - Download `Plant_1_Generation_Data.csv`, `Plant_1_Weather_Sensor_Data.csv`, `Plant_2_Generation_Data.csv`, and `Plant_2_Weather_Sensor_Data.csv` into `data/raw/`.
   - Run:
     ```bash
     python scripts/build_dataset.py
     python scripts/train_models.py          # generates models/best_solar_model.joblib
     python scripts/detect_anomalies.py
     ```
2. **Residential Rooftop Cohort (Private Local Exports)**:
   - Copy [data/residential_portfolio/metadata/plants.template.json](data/residential_portfolio/metadata/plants.template.json) to `data/residential_portfolio/metadata/plants.json` (gitignored) and populate approximate neighborhood coordinates only (never street addresses or personal names).
   - Place raw inverter exports under `data/home_havells/raw/home_1/`, `home_2/`, `home_3/` (gitignored).
   - Regenerate all residential & live operational models locally:
     ```bash
     python scripts/run_residential_pipeline.py   # generates models/residential_best_model.joblib
     python scripts/run_day_ahead_backtest.py     # generates models/residential_day_ahead_model.joblib
     python scripts/train_live_nolag_models.py    # generates models/live_nolag/*.joblib + manifest.json
     ```
3. **Optional SOLARMAN API**: Copy `.env.example` to `.env` (gitignored) only if testing authenticated read-only inverter cloud connectivity; the dashboard and live ECMWF forecasting operate without `.env`.
4. **Verify Installation**: Run `pytest -v` (offline test suite) and `streamlit run app.py`.
