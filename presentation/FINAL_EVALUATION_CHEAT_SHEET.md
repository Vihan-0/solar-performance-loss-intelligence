# Final Project Evaluation & Viva Cheat Sheet

**Project:** Adaptive Solar Performance & Loss Intelligence  
**Course:** Statistical Machine Learning — Bennett University (July–December 2026)  
**How to Use This Sheet:** Every concept starts in plain English, followed by the exact technical term and verified project numbers.

---

## 1. One-Minute Project Introduction
> "Solar power changes every hour with clouds, rain, sunlight, and heat—so low electricity output does not automatically mean a broken panel or inverter. My project, **Adaptive Solar Performance & Loss Intelligence**, uses machine learning to estimate how much electricity solar installations *should* produce under real weather. Across 44 utility-scale inverters, our Random Forest model cut prediction error by 35.1% versus a simple sunlight formula and combined with peer comparison and a 45-minute persistence filter to flag 89.44 kWh of sustained candidate losses while filtering out 47.58 kWh of short cloud noise. I then extended the platform to three real residential rooftops in Lucknow (11 kWp total), audited all 533 plant-days with ERA5 weather, and built a real live next-day forecasting pipeline using ECMWF IFS HRES weather forecasts and no-lag Random Forest models inside a five-page Streamlit app verified by 106 automated tests."

---

## 2. Three-Minute Project Walkthrough
1. **Overview (30s):** Show the 3 calm portfolio cards (`11 kWp` residential + `44 utility inverters`, `7,728 kWh` residential trusted energy, `89.44 kWh` utility candidate shortfall) and explain the Simple vs. Technical Mode toggle.
2. **Generation Forecast (75s):**
   - On **Next-Day Forecast**, show that **Tomorrow (Dec 2)** honestly reports `RUN_NOT_YET_AVAILABLE` until the `D-1 06:00 UTC` ECMWF run finishes publishing—proving zero faking.
   - Switch **Select Forecast Date** to **Today (Dec 1)** to show the verified full-day forecast issued Nov 30 (`29.07 kWh` total: `13.09 / 8.23 / 7.76 kWh`, peak `12:30 IST`), the 24-hour energy chart, weather cards, and collapsed **"How was this forecast generated?"** provenance.
   - Switch to **Historical Backtest** (`2026-10-15`: `38.11 kWh` predicted vs `40.47 kWh` actual) to show held-out October validation and September-calibrated empirical intervals.
3. **Performance & Diagnostics (35s):** Show Residential (3 Lucknow homes, Sept 25–26 monsoon storm proof, `533`-day audit, `HOME_003` communication gaps) and Utility-Scale (Plant 2 driving `92.6%` of shortfall, 44-inverter priority table).
4. **Why ML? Evidence + Assistant (40s):** Highlight `-35.1%` MAE vs linear baseline, `0/66` vs `63/66` pre-persistence broad low-output proof, honest ERA5 vs ECMWF trade-off (`+5.5%` to `+31.4%`), and ask the deterministic Solar Intelligence Assistant one live question.

---

## 3. Core Technical Concepts (Simple English First, Then Technical Term)

- **Main Technical Architecture:** Eight sequential stages—Data Sources → Cleaning & Validation → Feature Engineering → Chronological ML Models → Residual Analysis → Peer & Persistence Filtering → Forecasting & Diagnostics → Streamlit Dashboard—split cleanly into a Utility SCADA branch and a Residential/Forecast branch.
- **Why Machine Learning Is Used:** A basic sunlight rule misses panel heat losses, nonlinear inverter behavior, time-of-day shading/geometry, and plant-wide drops. ML cut Phase I error by **35.1%** vs a linear irradiance formula (`0.1085 → 0.0704 kW`) and caught broad plant drops where peer-only comparison failed (`0/66`).
- **Why Random Forest Is Used:** Random Forest builds 200 independent decision trees and averages their predictions (*bagged tree ensemble*). It won September/June validation on Phase I (`Val MAE = 0.1055 kW`) and all three live no-lag operational homes because it captures nonlinear irradiance-temperature curves reliably without heavy tuning.
- **Ridge vs. Random Forest vs. HistGradientBoosting:**
  - *Ridge Regression* = straight-line weighted formula with L2 penalty shrinking large weights (stable, extrapolates smoothly).
  - *Random Forest* = many independent trees voting together by averaging (robust against noise).
  - *HistGradientBoosting* = trees built one after another where each tree corrects the previous errors (fast, powerful, can slightly overfit small seasonal shifts).
- **kW vs. kWh:**
  - *kW (kilowatt)* = instantaneous power right now (like a car's speed in km/h). Used in Phase I 15-min SCADA.
  - *kWh (kilowatt-hour)* = total electricity generated over a time window (like distance traveled in km; `kW × hours`). Used for daily/hourly energy and billing units.
- **ERA5 vs. ECMWF IFS HRES Forecast:**
  - *ERA5* = historical *reanalysis* (reconstructed past weather after the day happened; great for auditing past losses, impossible for tomorrow).
  - *ECMWF IFS HRES* = real future *Numerical Weather Prediction (NWP)* run issued the evening before (`D-1 06:00 UTC`, ~9 km grid) for genuine day-ahead forecasting.
- **MAE, RMSE, R², and WAPE:**
  - *MAE (Mean Absolute Error)* = average size of mistake (`0.0704 kW` = ~70 W per inverter in Phase I).
  - *RMSE (Root Mean Squared Error)* = similar to MAE, but penalizes big occasional errors more heavily (`0.1704 kW`).
  - *R² (Coefficient of Determination)* = fraction of output variation explained (`1.0` = perfect, `0.0` = flat average; Phase I = `0.7337`, Plant 1 = `0.963`).
  - *WAPE (Weighted Absolute Percentage Error)* = total absolute error divided by total actual generation (`16.46%` in Phase I).
- **Why Chronological Splitting Matters:** Solar readings 15 minutes apart are strongly correlated. Random shuffling puts adjacent timestamps in both train and test, letting the model peek at the same day's weather (*temporal data leakage*). Chronological splits force the model to predict genuinely unseen future days.
- **Why Validation and Test Must Stay Separate:** Validation chooses the winning model/hyperparameters; Test is a locked final exam used only once at the end. Changing your chosen model after seeing Test scores turns Test into a second validation set (*test-set leakage*).
- **What Data Leakage Is:** Any hidden future information or target proxy sneaking into predictors—like using `DAILY_YIELD` to predict `AC_POWER`, fitting scalers on the full dataset, or feeding ERA5 hindsight weather into a "day-ahead forecast."
- **Why the Operational Live Model Has No Generation Lags:** Live inverter telemetry polling is not currently active, so yesterday's actual meter reading is unavailable at runtime. Using stale October data as yesterday's lag would be invalid; therefore live inference uses separately validated 22-feature **No-Lag Random Forest** models (`Oct hMAE = 0.3677 / 0.1881 / 0.2806 kWh`).
- **How Candidate Anomaly Detection Works:** Flags an inverter when EITHER its ML residual OR its peer-cohort residual exceeds calibrated irradiance-aware thresholds AND stays flagged for **>= 45 minutes** (`>= 3` consecutive 15-min intervals) without crossing time gaps.
- **Why Fault Diagnosis Is Not Claimed:** Neither dataset contains physical maintenance tickets or confirmed fault labels. Low output can stem from soiling, shading, grid curtailment, communication dropouts, or inverter trips—so we honestly report *candidate underperformance*.
- **Main Project Limitations:** (1) No ground-truth fault labels, (2) small residential cohort (`N = 3` homes in Lucknow, 6 months May–Oct), (3) no live inverter telemetry polling yet, (4) winter forecasts outside May–Oct are experimental without validated live uncertainty bands, (5) unknown panel tilt/azimuth and shared weather grid for `HOME_003`.

---

## 4. 20 Likely Viva Questions & Concise Defensible Answers

1. **Q: What problem does your project actually solve?**  
   **A:** It separates normal weather-driven solar dips from sustained unexpected underperformance and provides weather-driven day-ahead generation forecasts without requiring onsite residential weather sensors.
2. **Q: Why did you audit raw units before modeling?**  
   **A:** Kaggle labeled `AC_POWER` as kW, but values reached ~1,410 on 1.5 kW Growatt inverters. Verifying against peer-reviewed specs proved it was in Watts; dividing by 1,000 prevented a 1,000× energy error.
3. **Q: Why did you join utility generation and weather on `(DATE_TIME, PLANT_ID)` instead of `SOURCE_KEY`?**  
   **A:** Generation has 22 inverter `SOURCE_KEY`s per timestamp, while weather has 1 separate weather-station `SOURCE_KEY`. Joining on `SOURCE_KEY` produces empty or broken merges; joining on `(DATE_TIME, PLANT_ID)` preserves exact row counts (`len(merged) == len(gen)`).
4. **Q: Why did HistGradientBoosting have slightly lower Phase I Test MAE (`0.0699` vs `0.0704 kW`), yet you kept Random Forest?**  
   **A:** Random Forest won Validation MAE (`0.1055` vs `0.1092 kW`). Switching models after seeing held-out Test scores would be test-set leakage, so we kept Random Forest strictly.
5. **Q: Why did adding Open-Meteo weather hurt your Phase I utility model?**  
   **A:** External gridded weather (`~11 km`) increased Validation MAE by `+1.99%` (`0.1055 → 0.1076 kW`) because the plants already have onsite pyranometers and module thermocouples right on the array.
6. **Q: Why is Plant 2's R² only `0.381` compared to Plant 1's `0.963`?**  
   **A:** Plant 2 experienced frequent midday near-zero dropouts under bright sun (`27.87%` of high-sun intervals). The weather model rightly expects power during bright sun, so those real dropouts create large residuals—which our detector uses to rank Plant 2 as `92.6%` of fleet shortfall.
7. **Q: Why do you need BOTH ML residuals and Peer Comparison?**  
   **A:** Peer comparison is strong on partial single-inverter drops (raising synthetic `>=45m` detection from `52.1%` to `86.8%`), but goes completely blind when the whole plant drops together (`0/66` on broad low-output intervals), where ML residuals exceeded thresholds on `63/66` instantaneously (`11/66` ML-only / `15/66` combined after persistence).
8. **Q: Why a 45-minute persistence filter instead of 15 minutes?**  
   **A:** Passing clouds cause short 15–30 minute dips. Requiring 3 consecutive 15-minute intervals (`>= 45 min`) suppressed `100%` (`96/96`) of brief synthetic drops and filtered `47.58 kWh` of transient historical noise.
9. **Q: How did you validate your anomaly detector without fault labels?**  
   **A:** By injecting 240 controlled synthetic power drops (`-20%` to `-80%`, `15–90 min`) into isolated in-memory copies of real data—and clearly labeling those results as synthetic sensitivity rather than real-world fault accuracy.
10. **Q: What happened on September 25–26, 2026 across the three Lucknow homes?**  
    **A:** All three homes dropped simultaneously to `0.16–0.49 kWh/kWp` during `135–154 mm` of heavy monsoon rain and recovered together on Sept 28 (`4.25–5.26 kWh/kWp`)—confirming a weather-consistent drop, not hardware failure.
11. **Q: Why did `HOME_003` have lower accuracy (`R² = 0.749`) than `HOME_001` (`0.852`) and `HOME_002` (`0.844`)?**  
    **A:** `HOME_003` had 254 daytime communication gaps, started 17 days later (smaller training set), and uses a shared representative Lucknow weather grid because its exact coordinates are unknown.
12. **Q: On `HOME_003` ERA5, Ridge beat HistGradientBoosting on October Test (`0.2188` vs `0.2792 kWh`). Why didn't you pick Ridge?**  
    **A:** HistGradientBoosting won September Validation. Keeping the validation winner preserves leak-free evaluation, while we transparently report Ridge's October score as an honest finding.
13. **Q: What does Leave-One-Plant-Out (LOPO) test, and what is its limitation?**  
    **A:** It trains on 2 homes without `plant_id` and predicts an unseen 3rd home scaled by installed DC capacity (`kWp`), reaching `R² = 0.88–0.89` (ERA5) and `0.815–0.868` (ECMWF). Because `N = 3` in one city, it shows local transfer only—not nationwide generalization.
14. **Q: Why did you align residential ECMWF forecasts to `00:30–23:30 IST` instead of `00:00–23:00 IST`?**  
    **A:** India (`UTC+05:30`) is offset by 30 minutes from UTC whole hours where ECMWF outputs radiation. Integrating 5-min inverter energy into `(H-1:30, H:30]` IST buckets eliminates a 30-minute phase error and matches `00:00–24:00 IST` daily totals within `<= 0.00005 kWh` across all 533 plant-days.
15. **Q: Why is day-ahead ECMWF error `+5.5%` to `+31.4%` higher than matched ERA5?**  
    **A:** ERA5 is retrospective hindsight weather, while ECMWF predicts clouds 13–36 hours ahead. Forecast error is higher as expected, but only ECMWF can actually forecast tomorrow.
16. **Q: How does your live forecast work without live inverter data?**  
    **A:** It runs separately trained and parity-verified **No-Lag Random Forest** models (`models/live_nolag/`, 22 ECMWF weather + solar geometry + capacity features, zero lags) on live `D-1 06:00 UTC` ECMWF single runs.
17. **Q: Why did Today (Dec 1) show `29.07 kWh` while Tomorrow (Dec 2) showed `RUN_NOT_YET_AVAILABLE` at 9 AM?**  
    **A:** Tomorrow (Dec 2) requires the Dec 1 `06:00 UTC` (`11:30 IST`) ECMWF run, which hasn't initialized or published by 9 AM IST. Rather than faking or silently substituting another model, the app honestly flags `RUN_NOT_YET_AVAILABLE`, while Today (Dec 1) shows the verified full-day forecast issued Nov 30 (`2026-11-30T06:00Z`).
18. **Q: Why aren't there 80% / 90% confidence intervals on the live December 1 forecast?**  
    **A:** Our empirical intervals were calibrated on September monsoon errors and checked in October. Winter sun angles and fog have not been evaluated yet, so we honestly withhold live uncertainty bands and show October MAE strictly as reference.
19. **Q: Is your Solar Intelligence Assistant using ChatGPT or an external LLM?**  
    **A:** No—it is a deterministic, offline retrieval engine grounded strictly in our verified JSON and Markdown reports so it never fabricates metrics or requires external API keys.
20. **Q: How did you protect homeowner privacy on GitHub?**  
    **A:** Raw residential Excel/CSV exports, private `plants.json` coordinates, `.env`, API caches, and binary models are strictly gitignored; ingestion scrubs names and serial numbers; and automated tests verify zero coordinate or PII leakage.

---

## 5. Technology Stack — Viva Preparation (17 Direct Q&A)

> **Quick Mental Map (Never Mix These Up!):**  
> **Python** = programming language · **Streamlit** = web dashboard framework · **Pandas, NumPy, Plotly, Matplotlib, Scikit-learn, Joblib, PyArrow, Requests, Pytest** = Python libraries · **Open-Meteo** = external weather REST API · **ECMWF IFS HRES** = global NWP weather forecast model · **ERA5** = historical atmospheric reanalysis dataset · **Parquet & JSON** = file storage formats · **Git** = local version control · **GitHub** = remote repository host (not the app runtime server).

1. **Q: Why Python?**  
   **A:** Python is the standard language for statistical machine learning and scientific data processing. Its clean readability and mature libraries (`pandas`, `numpy`, `scikit-learn`, `streamlit`, `pytest`) allowed us to build ingestion, modeling, live forecasting, and the web UI in a single unified codebase.
2. **Q: Why Streamlit?**  
   **A:** Streamlit is a Python web dashboard framework that turns our Python analysis modules directly into an interactive five-page browser application (`app.py`). It lets us render live charts, selectors, and explanations rapidly without maintaining a separate frontend codebase or REST server.
3. **Q: Why Pandas?**  
   **A:** Pandas is our tabular data library for reading CSV, Excel (`.xlsx` via `openpyxl`), and Parquet files, normalizing inconsistent timestamp formats, enforcing safe `(DATE_TIME, PLANT_ID)` joins, aggregating 5-minute residential logs to hourly kWh, and auditing data gaps.
4. **Q: Why NumPy?**  
   **A:** NumPy provides fast vectorized numerical arrays underlying Pandas and Scikit-learn. We use it directly for cyclical time encodings (`sin`/`cos`), solar elevation/azimuth trigonometry (`src/solar_geometry.py`), trapezoidal energy integration, residuals, and error metrics.
5. **Q: Why Scikit-learn?**  
   **A:** Scikit-learn is our core machine learning library (`src/modeling.py`, `src/residential_modeling.py`, `src/day_ahead_forecasting.py`). It provides standardized implementations of Ridge, Random Forest, HistGradientBoosting, and Dummy baselines plus `Pipeline` and `ColumnTransformer`, which prevent data leakage by fitting scalers and encoders strictly on training folds.
6. **Q: Why Random Forest through Scikit-learn?**  
   **A:** Random Forest averages 200 independent decision trees to model nonlinear relationships between sunlight, panel temperature, and inverter output reliably on tabular data. Implementing it via Scikit-learn (`RandomForestRegressor`) gives deterministic seeds (`random_state=42`), seamless pipeline integration, fast CPU training (seconds), and clean serialization with Joblib.
7. **Q: Why Plotly?**  
   **A:** Plotly generates interactive HTML/JavaScript charts inside Streamlit (`app.py`, `src/forecast_page.py`, `src/residential_dashboard.py`, `src/ml_value_page.py`), letting evaluators zoom, hover over exact timestamps/kWh values, and compare traces dynamically—while we pair it with Matplotlib for crisp static figures in our Word report and PowerPoint slides.
8. **Q: What is the difference between Open-Meteo and ECMWF?**  
   **A:** **Open-Meteo** is an external public **weather REST API service** (we call it over HTTP using Python's `requests` library). **ECMWF** (European Centre for Medium-Range Weather Forecasts) is the meteorological agency that produces the underlying physics-based weather datasets and forecast models (like IFS HRES and ERA5) that Open-Meteo serves.
9. **Q: What is the difference between ERA5 and ECMWF IFS?**  
   **A:** **ERA5** (~11 km) is a *retrospective historical reanalysis* reconstructed *after* the weather already happened—ideal for diagnosing past residential performance, but impossible for predicting tomorrow. **ECMWF IFS HRES** (~9 km) is a real *Numerical Weather Prediction (NWP) forecast model* issued ahead of time (`D-1 06:00 UTC`) to predict future skies for genuine day-ahead forecasting.
10. **Q: Why Parquet instead of only CSV?**  
    **A:** Apache Parquet (read/written via `pyarrow`) is a compressed, columnar binary format that preserves exact column data types (like timezone-aware timestamps and floats) and loads much faster than CSV—avoiding slow text reparsing and date-format bugs across repeated pipeline runs.
11. **Q: Why Joblib?**  
    **A:** Joblib serializes our trained Scikit-learn pipelines and large NumPy-backed Random Forest trees to disk (`.joblib`) efficiently. That allows the Streamlit app and live forecasting module to load verified models in milliseconds without retraining from scratch on every run.
12. **Q: What is Git?**  
    **A:** Git is a local distributed version control system that tracks every code change across commits and branches (such as `showcase-v2`), lets us inspect diffs before committing, and enforces `.gitignore` rules so private homeowner data and secrets are never tracked.
13. **Q: What is GitHub?**  
    **A:** GitHub is the remote cloud repository platform hosting our Git branches, source code, tests, documentation, and presentation deliverables (`github.com/Vihan-0/solar-performance-loss-intelligence`). It is a code hosting and collaboration platform—**not** the runtime server executing our Streamlit dashboard.
14. **Q: What is Pytest?**  
    **A:** Pytest is our automated Python testing framework running **106 tests** across 12 modules in `tests/` (including Streamlit `AppTest` UI checks). It automatically verifies unit conversions, join row-count preservation, zero leakage, mocked weather API error handling, and dashboard rendering offline.
15. **Q: Does this project use a separate React frontend?**  
    **A:** **No.** The interactive web interface is built entirely in Python with **Streamlit** and **Plotly** (`app.py` and `src/`). There is no React, Next.js, or standalone JavaScript frontend.
16. **Q: Does this project use a dedicated FastAPI backend?**  
    **A:** **No.** There is no FastAPI or Flask backend server. Streamlit calls our modular Python data, ML, and forecasting modules in `src/` directly in-process, which keeps deployment lightweight and eliminates unnecessary API glue code for an academic platform.
17. **Q: Does this project require a GPU?**  
    **A:** **No.** Every model, experiment, test, and live forecast runs strictly on a standard laptop **CPU** (verified on a 12th Gen Intel Core i5-12500H with 8 GB RAM on Windows 11). Classical tabular models (Ridge, Random Forest, HistGradientBoosting) train in a few seconds on CPU without any GPU dependency.
