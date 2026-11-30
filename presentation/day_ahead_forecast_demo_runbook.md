# Day-Ahead Forecasting & Installer Portfolio Live Demo Runbook

## 1. Launch Command
```powershell
.\.venv\Scripts\streamlit.exe run app.py
```
Open `http://localhost:8501` in your browser.

## 2. 4-Minute Showcase Walkthrough Script
1. **Overview & Loss Summary (30s)**: Briefly anchor Phase I utility-scale proof (`Test MAE = 0.0704 kW`, `R² = 0.7337`, `89.4 kWh` persistent shortfall, `47.6 kWh` transient noise suppressed — completely preserved).
2. **Switch Sidebar → Residential Solar Intelligence → Tab 1: `🌤️ Day-Ahead Forecast & Installer Portfolio` (90s)**:
   - Point out the prominent **`DAY-AHEAD FORECAST — ECMWF IFS HRES`** badge and the 4 honest data-mode pills (Backtest vs Reanalysis vs Optional SOLARMAN).
   - Highlight the **Installer Portfolio KPI Row**: `3 Installations`, `11.0 kWp Total DC`, Next-Day Portfolio Forecast Total (`kWh`) with **80% / 90% Empirical Prediction Interval**, and `D-1 18:00 IST` / `06:00 UTC` run provenance.
   - Pick a clear October test day (e.g., `2026-10-15`) and a cloudy/rainy October day (e.g., `2026-10-30`) in the **Target Date Selector** to show the **24-Hour Next-Day PV Generation Forecast Chart** with shaded 80% & 90% empirical uncertainty bands vs actual inverter generation.
   - Scroll to the **Installer Fleet Table** showing capacity-normalised `kWh/kWp` yields, gap status (`HOME_003` communication gaps flagged as telemetry quality, NOT hardware faults), and investigation priorities.
3. **Tab 4: `🤖 Temporal & Leave-One-Plant-Out ML` (60s)**:
   - Contrast **ECMWF IFS Day-Ahead** (`R² = 0.76–0.82` single-site; `0.815–0.868` cross-site cold-start) against **ERA5 Reanalysis Reference** (`R² = 0.75–0.85`). Explain why ERA5 is NOT a day-ahead forecast.
   - Show **Empirical Prediction Interval Coverage** (`92.6%–100%` in October from September monsoon calibration) and explain honest non-stationarity.
4. **Tab 5: `⛈️ Real Event Investigation` (45s)**:
   - Show the **Sept 25–26 three-home simultaneous collapse** (`135–154 mm` storm) and the exact **`533 / 533` mutually exclusive plant-day partition** (`483` normal + `50` flagged).
## 3. Live Next-Day Operational Forecast Demo Flow (Generation Forecast Page)
1. **Open `Generation Forecast` → `Next-Day Forecast` (Primary Mode)**:
   - Select **`Entire Portfolio (11 kWp · 3 Homes)`** or **`HOME_001 (5 kWp)`** and click **`Refresh Next-Day Forecast`**.
   - Explain that tomorrow's target date is calculated automatically in `Asia/Kolkata`, and the backend queries Open-Meteo Single Runs API (`ecmwf_ifs`, `D-1 06:00 UTC` = `11:30 IST`).
   - **If the `06:00 UTC` run is published (typical evening/night showcase after ~16:00–17:30 IST)**: Show the live **`Expected Electricity Generation (kWh)`**, the **24-hour hourly energy chart (`kWh/hour`)**, plain-English **"What does this forecast mean?"** bullets, compact **Weather Context** cards, and **Residential Cohort Breakdown**.
   - **If demonstrating earlier in the day before `06:00 UTC` finishes publishing**: Highlight the intentional **`RUN_NOT_YET_AVAILABLE`** card — proving the system refuses to silently substitute another weather model, blended forecast, or archived October prediction.
2. **Open `How was this forecast generated?`**:
   - Point out the separate **No-Lag Operational Model (`v1.0-nolag-ecmwf-ifs-06z`)**, exact 22 features (zero generation lags because live inverter telemetry polling is not active), UTC/IST run initialization, exact `00:30–23:30 IST` alignment, October no-lag test benchmark (`0.3677 / 0.1881 / 0.2806 kWh`), and explicit post-October experimental seasonal notice.
3. **Switch to `Historical Backtest`**:
   - Demonstrate archived October 2026 forecast vs actual output (`2026-10-15`: `38.11 kWh` vs `40.47 kWh`), September-calibrated empirical intervals for the lag-enabled backtest model, and matched ERA5 parity.
4. **Reproducibility Check**: Run `.\.venv\Scripts\pytest.exe -v` (`105 passed`, including offline mocked live-forecasting unit, leakage, regression, and UI tests) and `.\.venv\Scripts\python.exe scripts/train_live_nolag_models.py` to reproduce exact parity.


