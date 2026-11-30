# Live Operational Next-Day Residential Solar Generation Forecasting

**Project**: Adaptive Solar Performance & Loss Intelligence  
**Branch**: `showcase-v2`  
**Model Version**: `v1.0-nolag-ecmwf-ifs-06z`  
**Operational Scope**: Experimental next-day residential PV generation forecasting for the three Lucknow rooftop installations (`HOME_001` 5 kWp, `HOME_002` 3 kWp, `HOME_003` 3 kWp; 11 kWp cohort sum).

---

## 1. Live Forecast Architecture

The live operational next-day forecasting pipeline is cleanly separated from both Phase I utility-scale anomaly detection (`models/best_solar_model.joblib`), Phase III historical ERA5 diagnostics (`src/residential_ml.py`), and the archived lag-enabled day-ahead backtest (`models/residential_day_ahead_model.joblib`):

- **Training & Parity Verification**: `scripts/train_live_nolag_models.py` trains, parity-verifies, and persists one self-contained artifact per installation under `models/live_nolag/` plus `models/live_nolag/manifest.json`.
- **Operational Inference Engine**: `src/live_forecasting.py` separates target-date resolution (`Asia/Kolkata`), fixed `D-1 06:00 UTC` run scheduling, Open-Meteo Single Runs API ingestion with retries/backoff, strict 24-hour alignment validation, feature transformation (reusing `src/residential_forecasting.py`), model loading, hourly/daily/cohort aggregation, bounded run caching, and explicit status classification.
- **Dashboard Interface**: `src/forecast_page.py` exposes two cleanly separated modes on the **Generation Forecast** page — **Next-Day Forecast** (primary live experience) and **Historical Backtest** (preserved archived October 2026 evaluation).

---

## 2. Why the No-Lag Model Configuration Is Used

The historical production day-ahead backtest (`models/residential_day_ahead_model.joblib`) uses three previous-day generation lag features (`lag1d_kwh_per_kwp`, `lag3d_mean_kwh_per_kwp`, `lag7d_mean_kwh_per_kwp`) computed strictly prior to `D-1 18:00 IST`.

Because **authenticated live inverter telemetry polling is not currently active**, current previous-day actual generation is not available at live runtime. Using stale October generation records as if they were yesterday's actuals would be scientifically invalid. Therefore, live operational forecasting uses the independently audited **ECMWF Forecast Weather + Solar Geometry (No Site Lags)** model configuration (`DAY_AHEAD_FEATURES_CROSS_SITE`), while keeping the lag-enabled backtest models and reports completely unchanged.

---

## 3. Exact Model Artifacts & Feature Schema

Persisted artifacts under `models/live_nolag/` (gitignored):
- `models/live_nolag/HOME_001_nolag_ecmwf_ifs.joblib`
- `models/live_nolag/HOME_002_nolag_ecmwf_ifs.joblib`
- `models/live_nolag/HOME_003_nolag_ecmwf_ifs.joblib`
- `models/live_nolag/manifest.json`

**Exact 22-Feature Ordered Schema (`DAY_AHEAD_FEATURES_CROSS_SITE`)**:
1. Forecast radiation & sky (preceding-hour integrated / midpoint averaged): `shortwave_radiation_fc`, `direct_radiation_fc`, `diffuse_radiation_fc`, `cloud_cover_fc`, `sunshine_duration_fc`, `precipitation_fc`
2. Forecast meteorology: `temperature_2m_fc`, `relative_humidity_2m_fc`, `wind_speed_10m_fc`, `wind_dir_sin_fc`, `wind_dir_cos_fc`
3. Solar & astronomical geometry (computed at bucket midpoint `valid_time_ist - 30 min`): `solar_elevation_deg`, `solar_azimuth_sin`, `solar_azimuth_cos`, `sin_hour`, `cos_hour`, `sin_doy`, `cos_doy`, `daylight_duration_hr`, `hours_since_sunrise`, `hours_until_sunset`
4. System scale: `installed_dc_kwp` (used by `CapacityScaledForecaster` to rescale `kWh / kWp` predictions to `kWh`)

**Strictly Excluded**: `lag1d_kwh_per_kwp`, `lag3d_mean_kwh_per_kwp`, `lag7d_mean_kwh_per_kwp`, `plant_id`, Global Tilted Irradiance (`GTI`), ERA5 reanalysis variables, and any target-day actuals.

**Output Target & Post-Processing**:
- Target: `hourly_energy_kwh` per `(H-1:30, H:30]` IST 1-hour bucket (`24` hourly values `00:30..23:30 IST`).
- Post-processing (identical to training): strict nighttime zeroing when `solar_elevation_deg <= 0` and `shortwave_radiation_fc <= 0`, non-negative clipping at `0.0 kWh`, daily total = sum of 24 hourly predictions, cohort total = exact sum of `HOME_001 + HOME_002 + HOME_003` (never averaged).

---

## 4. Training & Validation Protocol

- **Data Source**: Archived `data/residential_portfolio/processed/day_ahead_dataset.parquet` built strictly from `D-1 06:00 UTC` ECMWF IFS HRES archived single runs.
- **Chronological Partitioning** (strict disjointness asserted):
  - **Train**: May 1 – August 31, 2026 (`HOME_003` from May 18)
  - **Validation (Model Selection & Sept→Oct Interval Calibration)**: September 1 – September 30, 2026
  - **Held-Out Test**: October 1 – October 31, 2026 (`HOME_001` through Oct 29) — never used for training, hyperparameter selection, or estimator selection.
- **Candidate Pool** (`build_forecast_models()`, `random_state=42`):
  - `Ridge Regression (ECMWF IFS)` (`StandardScaler` + `Ridge(alpha=15.0)`)
  - `Random Forest (ECMWF IFS)` (`n_estimators=200`, `max_depth=12`, `min_samples_leaf=4`)
  - `HistGradientBoosting (ECMWF IFS)` (`max_iter=150`, `max_depth=5`, `min_samples_leaf=12`, `l2_regularization=1.0`)
- **Selection Criterion**: Lowest September 2026 validation hourly MAE per installation.

---

## 5. Verified October 2026 Held-Out No-Lag Test Performance

`scripts/train_live_nolag_models.py` enforces a hard parity gate against `reports/ml_value_evidence.json`. All three installations reproduced the audited October metrics and sample counts bit-for-bit:

| Installation | Installed DC | Val-Selected Estimator | Train / Val / Oct Test Hours | Oct Clean / Total Days | Sept Val hMAE | Oct Test hMAE | Oct Test $R^2$ | Oct Test Daily MAE | Oct Test Daily WAPE |
| :--- | :---: | :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `HOME_001` | 5 kWp | Random Forest (`ecmwf_ifs`) | 1,660 / 379 / 339 | 27 / 29 | 0.4567 kWh | **0.3677 kWh** | **0.8080** | **3.503 kWh** | 17.86% |
| `HOME_002` | 3 kWp | Random Forest (`ecmwf_ifs`) | 1,682 / 371 / 360 | 29 / 31 | 0.3019 kWh | **0.1881 kWh** | **0.8400** | **1.397 kWh** | 12.56% |
| `HOME_003` | 3 kWp | Random Forest (`ecmwf_ifs`) | 1,282 / 282 / 285 | 5 / 31 | 0.3094 kWh | **0.2806 kWh** | **0.7628** | **3.384 kWh** | 24.21% |

*(Existing lag-based production models in `models/residential_day_ahead_model.joblib` remain completely untouched: October test hourly MAE `0.3853 / 0.2156 / 0.2813 kWh`; matched ERA5 `0.3653 / 0.1727 / 0.2140 kWh`.)*

---

## 6. Weather Source & API Contract

- **Endpoint**: `https://single-runs-api.open-meteo.com/v1/forecast`
- **Weather Model**: `ecmwf_ifs` (**ECMWF IFS HRES**, ~9 km horizontal resolution)
- **Variables Requested**: `shortwave_radiation`, `direct_radiation`, `diffuse_radiation`, `cloud_cover`, `temperature_2m`, `relative_humidity_2m`, `precipitation`, `wind_speed_10m`, `wind_direction_10m`, `sunshine_duration`
- **Non-Substitution Policy**: Never substitutes Open-Meteo Best Match, blended current forecasts, ECMWF IFS 0.25°, ECMWF AIFS, GFS, or a different run cycle (`00 UTC`, `12 UTC`) when the required `D-1 06:00 UTC` run is unavailable.
- **Locations & Privacy**: Reads private coordinates from gitignored runtime metadata (`load_plant_registry()`), deduplicates identical coordinates (`HOME_002` and `HOME_003`), strips raw coordinates from logs/errors/cache metadata/UI, and explicitly discloses that `HOME_003` uses the representative Lucknow weather grid shared with `HOME_002`.

---

## 7. Forecast Issue Schedule

For target local calendar day `D` in `Asia/Kolkata`:
- **Required ECMWF Run**: `D-1 06:00 UTC` (= `D-1 11:30 IST`)
- **Expected Target-Day Leads**: `13.0–36.0 hours` (`D 00:30 IST` through `D 23:30 IST`)
- **Intended Operational Cutoff**: `D-1 18:00 IST` (`12:30 UTC`)
- **Dissemination Note**: Open-Meteo documents a typical **4–6 hour** dissemination window for global ECMWF runs (an operational expectation, not a guarantee). Between `00:00 IST` and ~`16:00–17:30 IST` on calendar day `D`, the `D 06:00 UTC` run for tomorrow (`D+1`) has not yet completed publication; during that window the system honestly reports `RUN_NOT_YET_AVAILABLE`.

---

## 8. UTC / IST Timestamp & Radiation Alignment

Reuses `parse_single_run_location_payload` and `_add_solar_and_daylight_features` from `src/residential_forecasting.py`:
- Because `Asia/Kolkata` is `UTC+05:30` and ECMWF outputs exact UTC whole hours, local target date `D` maps to exactly 24 valid times **`D 00:30 IST`** (`19:00 UTC D-1`) through **`D 23:30 IST`** (`18:00 UTC D`).
- Preceding-hour integrated variables (`shortwave_radiation`, `direct_radiation`, `diffuse_radiation`, `precipitation`, `sunshine_duration`) at `H:30 IST` directly cover `(H-1:30, H:30]` IST with zero half-hour shift.
- Instantaneous variables (`cloud_cover`, `temperature_2m`, `relative_humidity_2m`, `wind_speed_10m`) use preceding-hour midpoint averaging `0.5 * (x[t-1] + x[t])` across consecutive 1-hour steps.
- Solar position (`solar_elevation_deg`, `solar_azimuth`) and cyclical time features are computed at bucket midpoint (`valid_time_ist - 30 min`).

---

## 9. Data-Quality, Reliability & Status Handling

Every live forecast run passes strict validation (`validate_live_weather_frame`) and reports an explicit status:
- `FETCHING`: Request in progress.
- `READY`: All 24 hourly timestamps (`00:30–23:30 IST`, `Asia/Kolkata`), lead window (`13.0–36.0 h`), and all 10 weather variables verified complete with zero NaNs (distinguishes **Fresh** vs **Cached** retrieval timestamp).
- `RUN_NOT_YET_AVAILABLE`: Requested `D-1 06:00 UTC` run not yet published on Open-Meteo.
- `API_UNAVAILABLE`: Network timeout, HTTP 5xx/429 after bounded retries/backoff, or invalid JSON.
- `INCOMPLETE_WEATHER_DATA`: Fewer than 24 hours or any NaN in required weather inputs (no silent interpolation).
- `MODEL_ARTIFACT_UNAVAILABLE`: Missing, corrupt, or schema-mismatched artifact under `models/live_nolag/`.
- `VALIDATION_FAILED`: Half-hour shift, wrong timezone, duplicate timestamps, invalid leads, or non-finite predictions.

Successful runs are cached per `(plant_id, target_date, run_param_utc)` under gitignored `data/residential_portfolio/processed/live_ecmwf_cache/` (bounded to max 60 files) so Streamlit reruns do not call the API repeatedly; users can force a fresh request via **Refresh Next-Day Forecast**.

---

## 10. Real External API Smoke Test Results

Two genuine live API smoke tests were executed against `https://single-runs-api.open-meteo.com/v1/forecast` (`models=ecmwf_ifs`):

1. **Test 1 — Live Published Run (`2026-11-30 23:55 IST`)**:
   - **Target Date**: `2026-12-01` (`Asia/Kolkata`)
   - **Requested Run**: `2026-11-30T06:00:00Z` (`2026-11-30 11:30 IST`, leads `13.0–36.0 h`)
   - **Result**: **`READY`** (retrieved `2026-11-30T18:25:25Z`, 24/24 hours, 10/10 variables complete)
   - **Forecast Weather**: `3.77 kWh/m²` solar radiation, `1.1%` daytime cloud cover, `13.5–23.7 °C`, `0.0 mm` precipitation
   - **Per-Home Predictions**:
     - `HOME_001` (5 kWp): **`13.09 kWh`** (peak `12:30 IST`: `2.305 kWh`)
     - `HOME_002` (3 kWp): **`8.23 kWh`** (peak `12:30 IST`: `1.369 kWh`)
     - `HOME_003` (3 kWp): **`7.76 kWh`** (peak `12:30 IST`: `1.268 kWh`)
   - **Cohort Portfolio Sum (11 kWp)**: **`29.07 kWh`** (peak `12:30 IST`: `4.942 kWh`; daylight ramp `07:30–17:30 IST`, exact `0.0000 kWh` at all dark hours).
2. **Test 2 — Post-Midnight Rollover Unavailable-Run Verification (`2026-12-01 00:00 IST`)**:
   - **Target Date**: `2026-12-02` (`Asia/Kolkata`)
   - **Requested Run**: `2026-12-01T06:00:00Z` (`2026-12-01 11:30 IST`, not yet initialized)
   - **API Response**: `HTTP 400: The requested model run is not available. Model: ecmwf_ifs, run: 2026-12-01T06:00Z`
   - **Result**: **`RUN_NOT_YET_AVAILABLE`** — cleanly displayed with requested run timestamp and retry button, zero substitution, zero fabricated forecast.

---

## 11. Independent No-Lag Uncertainty Audit & Seasonal Limitations

We calibrated empirical prediction intervals strictly on **September 2026 validation residuals** for the no-lag operational models and evaluated coverage on **October 2026 held-out test data** (`reports/live_nolag_model_evaluation.json`):

| Scope | Cal Days | Test Days | 80% Oct Coverage | 80% Mean Width | 90% Oct Coverage | 90% Mean Width |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: |
| `HOME_001` (5 kWp) | 27 | 27 | 88.9% | 13.40 kWh | 100.0% | 25.90 kWh |
| `HOME_002` (3 kWp) | 26 | 29 | 96.5% | 8.41 kWh | 100.0% | 17.14 kWh |
| `HOME_003` (3 kWp) | 30 | 5 (31 all) | 100.0% | 11.92 kWh | 100.0% | 22.24 kWh |
| **Cohort Sum (11 kWp)** | 30 | 29 | **93.1%** | **26.67 kWh** | **96.5%** | **35.21 kWh** |

**Live-Season Uncertainty Decision**:
- These September→October intervals are **not** guaranteed confidence intervals and are **not** validated for winter operation (November–February), where sun angles, day length, and North Indian winter haze/fog regimes fall outside the evaluated May–October 2026 training/calibration window.
- Accordingly, **live post-October forecasts do NOT render a calibrated uncertainty band**. They display the point forecast, the explicit banner *"Experimental operational forecast — seasonal generalization beyond the evaluated May–October period has not yet been validated."*, and the historical October no-lag test MAE strictly as reference context.

---

## 12. Known Gaps & Future Engineering Path

1. **Missing Live Inverter Telemetry Polling**: Without authenticated live daily meter ingestion, previous-day generation lags and automated next-day forecast-vs-actual scoring cannot run automatically.
2. **Seasonal Retraining & Recalibration**: Full 12-month data collection (including North Indian winter fog and spring dust seasons) is required before lifting the experimental seasonal notice or enabling live prediction intervals.
3. **Single Fixed Cycle (`06:00 UTC`)**: Between `00:00 IST` and ~`16:00–17:30 IST`, tomorrow's `06:00 UTC` run is unavailable; operationalizing an independently trained `00:00 UTC` fallback model could extend daytime availability in a future release.
4. **Unknown `HOME_003` Exact Coordinates & Panel Tilt/Azimuth**: `HOME_003` relies on the shared Aliganj/Lucknow grid point, and panel tilt/azimuth remain unknown across all three homes.
