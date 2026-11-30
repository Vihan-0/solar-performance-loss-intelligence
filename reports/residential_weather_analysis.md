# Residential Historical Weather Enrichment & Alignment Report (Lucknow, May–Oct 2026)

**Source**: Open-Meteo Historical Weather API (`https://archive-api.open-meteo.com/v1/archive` — ECMWF ERA5 Reanalysis)  
**Timezone**: `Asia/Kolkata` (UTC+05:30)  
**Coverage**: `2026-05-01` → `2026-10-31` (4,416 hourly reanalysis records per plant, cached locally in Parquet + JSON)  
**Reanalysis Caveat**: Open-Meteo ERA5 provides ~11 km gridded historical meteorological reanalysis — **NOT** onsite rooftop pyranometer or ambient temperature sensors, and **NOT** archived day-ahead NWP forecasts.

---

## 1. Per-Plant Location & ERA5 Grid Mapping

| Plant ID | Locality Label | Coordinate Status | Requested Coords | ERA5 Grid Coords | Elevation (m) | Hourly Rows | Aligned Inverter Hours |
| :--- | :--- | :--- | :---: | :---: | :---: | ---: | ---: |
| `HOME_001` | Sector F, Jankipuram | Approximate neighborhood | `(26.9280, 80.9440)` | `(26.889278, 80.92018)` | 121.0 | 4,416 | 2,610 / 2,610 (100%) |
| `HOME_002` | Aliganj | Approximate neighborhood | `(26.8431, 80.9239)` | `(26.81898, 80.93023)` | 127.0 | 4,416 | 2,637 / 2,637 (100%) |
| `HOME_003` | Lucknow Local Area (Shared Representative Grid Point) | **Representative shared grid point (HOME_002)** | `(26.8431, 80.9239)` | `(26.81898, 80.93023)` | 127.0 | 4,416 | 2,272 / 2,272 (100%) |

- **Two Distinct Lucknow ERA5 Grid Cells**: `HOME_001` (Jankipuram, north Lucknow) maps to ERA5 grid cell `(26.8893, 80.9202)`, while `HOME_002` (Aliganj) and `HOME_003` (shared representative local weather point — NOT exact rooftop coordinates) map to `(26.8190, 80.9302)` (~7.8 km south).
- **Geocoding Audit Note**: Open-Meteo geocoding for `'Jankipuram'` was previously audited as ambiguous (returning village matches outside UP); explicit verified Lucknow coordinates are therefore stored in local gitignored metadata.

---

## 2. Temporal Alignment Semantics (Zero Fabrication of 5-Minute Weather)

- **No 5-minute weather fabrication**: Hourly ERA5 values are NEVER interpolated into synthetic 5-minute weather series. Instead, trusted 5-minute inverter energy segments are integrated into exact preceding-hour buckets `(H-1:00, H:00]`.
- **Preceding-hour integrated variables** (`shortwave_radiation`, `direct_radiation`, `diffuse_radiation`, `precipitation`, `sunshine_duration`): aligned directly to `hour_end_ts == weather_time`.
- **Instantaneous hourly variables** (`temperature_2m`, `relative_humidity_2m`, `cloud_cover`): averaged across interval endpoints `0.5 * (x[H-1] + x[H])` to match conditions over `(H-1, H]`, while retaining raw `*_instant` columns.
- **Solar Geometry**: Astronomical solar elevation and azimuth (Spencer/NOAA equations) are computed at the exact bucket midpoint `(H - 30 min)`.

---

## 3. Out-of-Sample Weather-Regime Sensitivity (Validation + Held-Out Test, All 3 Plants)

| Weather Regime | Hours | MAE (kWh) | MAE (kWh/kWp) | NMAE (% DC) | RMSE (kWh) | WAPE (%) | R² | Mean Bias (kWh) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Clear Sky (<25% Cloud, Dry) | 1006 | 0.2642 | 0.0728 | 7.28% | 0.3586 | 20.4% | 0.8490 | -0.1129 |
| Partly Cloudy (25-75% Cloud, Dry) | 298 | 0.3983 | 0.1080 | 10.80% | 0.5404 | 31.8% | 0.6457 | -0.0552 |
| Overcast (>75% Cloud, Dry) | 290 | 0.3271 | 0.0910 | 9.10% | 0.4694 | 38.7% | 0.6165 | -0.0764 |
| Rainy (>0.1 mm/h Precip) | 355 | 0.3702 | 0.1024 | 10.24% | 0.4979 | 39.5% | 0.6579 | -0.1046 |

![Daily Specific Yield vs Lucknow Weather](figures/residential_daily_generation_vs_weather.png)

