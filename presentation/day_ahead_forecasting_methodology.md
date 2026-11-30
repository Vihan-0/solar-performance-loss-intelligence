# Day-Ahead Residential Solar Forecasting Methodology & Viva Guide

**Project**: Adaptive Solar Performance & Loss Intelligence (Final Academic Showcase)  
**Scope**: Operational Day-Ahead Residential PV Forecasting (`ecmwf_ifs`) + Empirical Uncertainty + Installer Portfolio Intelligence (11 kWp across 3 Lucknow rooftops).

---

## 1. Why Historical Reanalysis (ERA5) Is NOT Day-Ahead Forecast Input

- **ERA5 Reanalysis** assimilates *realized* historical meteorological observations after the fact. It answers: *'Given the weather that actually happened, how much power should the rooftop have generated?'* (ideal for performance-loss diagnostics and Sept 25–26 storm attribution).
- **Operational Day-Ahead Forecasting** must use *only* weather forecasts issued before the target day begins (`D-1 18:00 IST`). Using ERA5 as forecast input creates severe hindsight bias.
- Our identical-observation apples-to-apples comparison proves the difference on the exact same `(H-1:30, H:30]` IST October test intervals: true day-ahead ECMWF IFS forecasts exhibit **+5.5% (`HOME_001`)**, **+24.8% (`HOME_002`)**, and **+31.4% (`HOME_003`)** higher hourly MAE than matched ERA5 reanalysis — directly isolating genuine 13–36 h NWP forecast uncertainty.

## 2. How Archived Weather Forecast Runs Were Reconstructed

- Queried **Open-Meteo Single Runs API** (`https://single-runs-api.open-meteo.com/v1/forecast`, model `ecmwf_ifs` — ECMWF IFS HRES 9 km).
- For every target local date `D` (`2026-05-01` → `2026-10-31`, `184/184` runs available, `0` missing), selected strictly the `D-1 06:00 UTC` (`D-1 11:30 IST`) initialization cycle, assumed operationally disseminated prior to the `18:00 IST` issue cutoff (4–6 h standard ECMWF dissemination; assumption documented explicitly).
- **UTC+05:30 Half-Hour Alignment**: Discovered empirically that `ecmwf_ifs` steps on UTC whole hours (`D 00:30..23:30 IST`, leads `13.0–36.0 h`). Integrated 5-minute inverter power directly into matching `(H-1:30, H:30]` IST hourly buckets for zero phase offset and zero weather interpolation.
- Excluded Global Tilted Irradiance (tilt/azimuth unknown) and truncated `D-1` lag features strictly at `18:00 IST`.

## 3. Direct Answers to the Five Final Success Criteria

1. **How much electricity should each residential installation generate tomorrow?**  
   Our separate `src/residential_forecasting.py` pipeline produces 24-hour (`00:30..23:30 IST`) expected PV curves and summed daily kWh totals for `HOME_001` (5 kWp), `HOME_002` (3 kWp), and `HOME_003` (3 kWp), plus the 11 kWp portfolio total.
2. **How accurate is that forecast against actual inverter output (Held-Out October 2026)?**  
   - `HOME_001` (Ridge, selected on Sept Val): Hourly MAE `0.3853 kWh` (`7.71%` DC), R² `0.8048`, Daily MAE **`3.39 kWh`** (`WAPE 17.3%`).
   - `HOME_002` (Ridge, selected on Sept Val): Hourly MAE `0.2156 kWh` (`7.19%` DC), R² `0.8222`, Daily MAE **`1.57 kWh`** (`WAPE 14.1%`).
   - `HOME_003` (Random Forest, selected on Sept Val): Hourly MAE `0.2813 kWh` (`9.38%` DC), R² `0.7593`, Daily MAE **`3.41 kWh`** (`WAPE 24.4%`).
3. **How uncertain is the prediction?**  
   Calibrated strictly on September 2026 validation residuals, nominal **80%** daily empirical prediction intervals achieved **`95.1%`** coverage on clean October test days (mean width `11.18 kWh`) and nominal **90%** achieved **`100.0%`** (mean width `18.88 kWh`). Conservative over-coverage transparently reflects monsoon-to-autumn seasonal shift.
4. **How does the model perform on different / unseen homes?**  
   Cold-start three-plant LOPO day-ahead testing on unseen October achieved: `HOME_003` R² `0.815` (Daily WAPE `17.4%`), `HOME_002` R² `0.868` (`10.1%`), and `HOME_001` (`3 → 5 kWp` transfer) R² `0.868` (`11.3%`) — with explicit `N = 3` limited-sample honesty.
5. **How can a solar installer monitor a portfolio of residential systems?**  
   Through the dedicated **Installer Portfolio & Day-Ahead Forecast** tab showing all 3 sites (11 kWp total), next-day portfolio energy with empirical uncertainty bands, capacity-normalised `kWh/kWp` yield comparisons (never ranking solely by raw kWh), communication/gap status (`HOME_003` 254 gaps flagged cleanly as data-quality rather than hardware faults), and per-home 24-hour forecast inspection.

