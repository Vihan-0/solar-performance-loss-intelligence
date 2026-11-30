# Project Folder Quick Reference (One-Page Viva Cheat Sheet)

**Project:** Adaptive Solar Performance & Loss Intelligence  |  **Branch:** `showcase-v2`  |  **Tests:** 106 Passing (`pytest`)

| Folder / File | What Lives Here | Role in System | On GitHub? |
| :--- | :--- | :--- | :---: |
| **`app.py`** | Main Streamlit entry point | Launches 5 primary pages + collapsed Advanced Tools + Simple/Technical mode | Yes |
| **`src/`** | 26 reusable Python modules | Core ML, data cleaning, anomaly detection, ECMWF live forecasting, UI pages & Assistant | Yes |
| **`scripts/`** | 24 executable CLI scripts | Audit raw data, train models, run backtests/ablations, verify metrics, build PPT/Word report | Yes |
| **`tests/`** | 14 `pytest` test files (106 tests) | Verifies joins, units, zero leakage, regression metrics, mocked live API & Streamlit UI | Yes |
| **`reports/`** | Audited JSON, Markdown, Word/PDF report & PNG charts | Ground-truth metrics, formal 15–20p report, live forecast QA & figures | Yes |
| **`presentation/`** | 2 PowerPoint decks, speaker notes, runbooks & viva sheet | Easy-explain 14-slide PPT, technical 15-slide PPT, speaking scripts & Q&A prep | Yes |
| **`docs/`** | Codebase map & this quick sheet | Explains exact folders, files & execution flows for viva defense | Yes |
| **`data/`** | Raw SCADA CSVs, 3-home raw exports, Parquet, weather caches, `plants.json` | Local datasets & bounded live forecast cache *(only `plants.template.json` is tracked)* | **Ignored** |
| **`models/`** | Serialized `.joblib` models + `live_nolag/manifest.json` | Trained utility, residential ERA5, backtest & live no-lag operational models | **Ignored** |
| **`.env` / `.env.example`** | Optional SOLARMAN credentials / safe placeholder template | Secret isolation (`.env` never committed; dashboard works without it) | `.env` **Ignored** |

---

## Key Commands to Remember
- **Run Dashboard (Local + Wi-Fi):** `.\.venv\Scripts\streamlit.exe run app.py --server.address 0.0.0.0 --server.port 8501`
- **Run All 106 Tests:** `.\.venv\Scripts\pytest.exe -v`
- **Verify Phase I Metrics:** `.\.venv\Scripts\python.exe scripts/verify_model_and_metrics.py`
- **Train Live No-Lag Models:** `.\.venv\Scripts\python.exe scripts/train_live_nolag_models.py`

## 4 Separate Model Tracks (Never Mixed)
1. **Phase I Utility RF** (`models/best_solar_model.joblib`) → 15-min AC power (`kW`), `Test MAE = 0.0704 kW`, `R² = 0.7337`.
2. **Residential Historical ERA5** (`models/residential_best_model.joblib`) → Past diagnostic expected `kWh`, `Oct R² = 0.75–0.85`.
3. **Day-Ahead Backtest (With Lags)** (`models/residential_day_ahead_model.joblib`) → Archived Oct `ecmwf_ifs`, `hMAE = 0.22–0.39 kWh`.
4. **Live Operational No-Lag RF** (`models/live_nolag/*.joblib`) → Live `D-1 06:00 UTC` `ecmwf_ifs` (22 features, zero lags), `Oct hMAE = 0.188–0.368 kWh`, verified Dec 1 live prediction **`29.07 kWh`** (`13.09 / 8.23 / 7.76 kWh`).
