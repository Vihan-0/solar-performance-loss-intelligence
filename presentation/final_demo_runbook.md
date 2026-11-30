# Final Live Demonstration Runbook

**Project**: Adaptive Solar Performance & Loss Intelligence (`showcase-v2`)  
**Local URL**: `http://localhost:8501`  
**Execution Mode**: 100% local & offline-capable (all Parquet datasets, trained joblib pipeline, and JSON/PNG showcase artifacts are precomputed on disk).

---

## 1. Pre-Demo Launch & Verification (30 Seconds)

Run from the repository root in PowerShell:

```powershell
# 1. Activate virtual environment
.\.venv\Scripts\Activate.ps1

# 2. Verify all 55 automated unit & integration tests pass (~9 seconds)
pytest -v

# 3. Verify saved model artifact matches benchmark reports
python scripts/verify_model_and_metrics.py

# 4. Launch Streamlit application (if not already running)
streamlit run app.py
```

Open **`http://localhost:8501`** in Chrome/Edge.  
*(If port 8501 is busy, run `streamlit run app.py --server.port 8502`.)*

---

## 2. Structured 5-Minute Live Walkthrough

### Screen 1: Overview & Loss Summary (60 seconds)
1. Point out the **Provenance Badges** at the top:
   - `HISTORICAL OBSERVATIONS` (44 inverters, 16,236 held-out intervals)
   - `MODEL PREDICTIONS` (Random Forest baseline)
   - `SYNTHETIC BENCHMARK` (isolated sandbox only)
2. Highlight the **Stage 1 vs. Stage 2 Architecture Strip**: clearly distinguishes continuous expected-power regression from dual-baseline + `≥45m` persistence anomaly detection.
3. Point to the **4 KPI Cards**:
   - Measured Generation: **`1,736.3 kWh`**
   - Model-Predicted Expected: **`1,724.5 kWh`**
   - Persistent Potential Shortfall: **`89.44 kWh` (`5.19%` loss)** (`47.58 kWh` transient cloud noise suppressed)
   - Model Test $R^2$: **`0.7337`** (explicitly explained variance, not accuracy)
4. Hover over a red diamond marker on the Fleet Generation chart to show live multi-inverter dropout counts, and point out that **Plant 2 accounts for 92.6% (`82.80 kWh`)** of fleet persistent shortfall (with Rank #1 inverter `Qf4GUc1pJu5T6c6` at `12.04 kWh`, empirical peak capacity `1.29 kW`).

---

### Screen 2: Model & Methodology — Explainability, Diagnostics & Ablation (90 seconds)
1. Navigate to **"Model & Methodology"** in the sidebar.
2. **Section 4**: Show the **Stage 1 (Regression) vs. Stage 2 (Anomaly Detection)** comparison card.
3. **Section 5 (4-Model Chronological Benchmark)**:
   - Show **Validation** and **Held-Out Test** side-by-side for `Random Forest`, `HistGradientBoosting`, `Ridge`, and `Dummy (Mean)`.
   - Emphasize: *Random Forest won Validation MAE (`0.1055 kW`). Even though HistGBR edged Test MAE by `0.5 W` (`0.0699` vs `0.0704 kW`), we intentionally did NOT change selection on test data.*
4. **Section 6 (Permutation Feature Importance)**:
   - Show the interactive horizontal bar chart with error bars on validation data (`15,896` rows, MAE scoring).
   - Point out `#1 IRRADIATION (+0.3079 kW)`, `#2 PLANT_ID (+0.0297 kW)`, `#3 SOURCE_KEY (+0.0194 kW)`, `#4 AMBIENT_TEMPERATURE`, `#5 TEMP_DIFF`.
   - Mention the two scientific caveats: **predictive dependence ≠ physical causation**, and **`sin/cos_day_of_year = 0.0000 kW`** because validation dates sit strictly past the June 4 training cutoff in tree splits.
5. **Section 7 (Model Diagnostics Tabs)**:
   - **Tab 1 (Actual vs. Predicted)**: Contrast Plant 1 (`R² = 0.9630`) vs. Plant 2 (`R² = 0.3812`) and point directly to the vertical rose column at `x ≈ 0 kW` (`27.9%` high-sun near-zero outages).
   - **Tab 2 (Residuals & Irradiance Regimes)**: Show near-zero overall bias (`-2.9 W`) alongside Plant 2's high-sun MAE (`0.505 kW`) vs Plant 1 (`0.073 kW`).
   - **Tab 3 (Inverter-Level $R^2$)**: Show all 44 inverters and point out the 4 negative-$R^2$ Plant 2 inverters (`-0.566` to `-0.103`) — exact match to urgency ranks #1–#4.
6. **Section 8 (Detector Ablation Table)**:
   - Highlight structural complementarity on the observed heuristic subset of **`66` candidate broad low-output inverter-intervals** (`3` Plant 2 timestamps × `22` inverters simultaneously `≤50 W` under irradiance `>0.3 kW/m²`, NOT labeled faults): **Peer Cohort Only** flagged **`0 / 66`**, while **ML Only** flagged **`11 / 66`** and **Combined** flagged **`15 / 66`** after `≥45m` persistence (`63 / 66` pre-persistence ML). Conversely, on single-inverter synthetic `≥45m` drops, **Combined** achieves **`86.8%`** vs **`52.1%`** for ML Only.

---

### Screen 3: Interactive Synthetic Demo & Sensitivity Heatmap (60 seconds)
1. Navigate to **"Interactive Synthetic Demo"**.
2. Demonstrate **Case 1 (Transient Suppression)**: Set severity `-60%`, duration `2 intervals (30 min)`, click **Run Synthetic Detection Test** → shows **SUPPRESSED AS TRANSIENT (<45m)** (`0` flagged shortfall).
3. Demonstrate **Case 2 (Persistent Detection)**: Change duration to `4 intervals (60 min)`, click **Run Synthetic Detection Test** → flips to **PERSISTENT ANOMALY TRIGGERED**, displays `45 min` detection delay, flagged shortfall kWh, and plots Historical (unmodified dotted) vs Model Prediction (dashed) vs Synthetic Injected Drop (green + red markers).
4. Scroll down to the **Systematic 240-Event Severity × Duration Sensitivity Heatmap**:
   - Point out the red dashed **45-minute persistence boundary**: `100.0%` (`96/96`) suppression on `15m`/`30m`, `86.8%` (`125/144`) detection on `≥45m` with `45.6 min` mean delay.
   - Explicitly note: **Synthetic benchmark results ≠ real-world accuracy**, and `3.91%` unmodified historical alert rate ≠ false-positive rate.

---

### Screen 4: Plant & Inverter Explorer + Prioritization (45 seconds)
1. Open **"Plant & Inverter Explorer"** → `Plant 4136001`, Inverter `Qf4GUc1pJu5T6c6` → show how actual power collapses to `0 kW` while ML baseline, peer cohort, and pyranometer irradiance remain high.
2. Open **"Inverter Loss Prioritization"** → show 44-inverter urgency ranking and CSV export button.

---

### Screen 5: Phase II | Residential Solar Intelligence (45 seconds)
1. Open **"Phase II | Residential Solar Intelligence"** → highlight Havells 5.0 kW export (`997` rows, 7 days, `3.58 kW` peak, `134.94 kWh`), dynamic PII scrubbing, 3-way energy reconciliation (`134.90` / `134.94` / `135.90 kWh`), and the honest **Forecast Readiness Scorecard** (Phase III roadmap, zero fabricated forecasts).

---

## 3. Reproducing All Showcase Experiments From Scratch (Optional)

```powershell
python scripts/run_explainability.py       # -> reports/feature_importance.json + reports/figures/feature_importance.png
python scripts/run_diagnostics.py          # -> reports/model_diagnostics.{md,json} + reports/figures/diagnostics_*.png
python scripts/run_synthetic_benchmark.py  # -> reports/synthetic_benchmark/{summary.json,event_results.csv,sensitivity_heatmap.png}
python scripts/run_ablation.py             # -> reports/detector_ablation.{md,json} + reports/figures/detector_ablation.png
python scripts/generate_presentation.py    # -> presentation/Adaptive_Solar_Performance_Loss_Intelligence_Evaluation.pptx
pytest -v                                  # -> 55 passed, 0 failed
```

## 4. Offline Backup Visuals (If Live Browser/Projector Fails)
All key figures are stored as high-resolution PNGs under `reports/figures/`:
- `feature_importance.png`
- `diagnostics_model_comparison.png`
- `diagnostics_actual_vs_predicted.png`
- `diagnostics_residuals_and_bias.png`
- `diagnostics_inverter_performance.png`
- `synthetic_sensitivity_heatmap.png`
- `detector_ablation.png`
- `audit_view_1_overview.png` through `audit_view_6_methodology.png`
