# Day-Ahead Archived Weather Forecast Availability Report (May–October 2026)

**API Endpoint**: `https://single-runs-api.open-meteo.com/v1/forecast`  
**NWP Model**: `ecmwf_ifs` (ECMWF IFS HRES 9 km archived individual runs)  
**Fixed Operational Issue Cutoff**: `18:00 IST` on `D-1` (day preceding target date `D`)  
**Selected Run Initialization**: `D-1 06:00 UTC` (`D-1 11:30 IST`)  
**Availability**: **`184 / 184` days (100.0%)**, **`0` missing runs**  
**Forecast Lead-Time Range**: `13.0 h` → `36.0 h` (`D 00:30 IST` → `D 23:30 IST`)

---

## 1. Release-Time & Temporal Alignment Semantics

- **Release-Time Assumption**: ECMWF global IFS HRES runs typically disseminate 4-6 hours after initialization (10:00-12:00 UTC = 15:30-17:30 IST), so the D-1 06:00 UTC run is assumed available before the 18:00 IST issue cutoff. Open-Meteo Single Runs API archives initialization timestamps, not exact historical public release timestamps.
- **UTC+05:30 Half-Hour Alignment Discovery**: Because Asia/Kolkata is UTC+05:30 and ECMWF IFS outputs exact UTC whole hours, each local target date D contains 24 valid times from D 00:30 IST (19:00 UTC D-1, lead 13.0 h) through D 23:30 IST (18:00 UTC D, lead 36.0 h). Preceding-hour radiation and precipitation at H:30 IST represent (H-1:30, H:30] IST, aligned directly to exact (H-1:30, H:30] IST trapezoidal inverter energy buckets with zero phase shift.
- **No Global Tilted Irradiance (GTI)**: Panel tilt and azimuth are unknown for all three rooftops, so GTI is strictly excluded. Models use forecast GHI (`shortwave_radiation`), `direct_radiation`, `diffuse_radiation`, and midpoint astronomical solar position instead.
- **No Silent Substitution**: Missing runs would be marked `run_available = False` and excluded; zero runs were missing across May 1 – Oct 31, 2026. Historical Forecast stitched endpoints were NOT used.

## 2. Monthly Archived Run Availability

| Month | Requested Target Days | Available `D-1 06:00 UTC` Runs | Missing Runs | Availability |
| :---: | :---: | :---: | :---: | :---: |
| 2026-05 | 31 | 31 | 0 | 100.0% |
| 2026-06 | 30 | 30 | 0 | 100.0% |
| 2026-07 | 31 | 31 | 0 | 100.0% |
| 2026-08 | 31 | 31 | 0 | 100.0% |
| 2026-09 | 30 | 30 | 0 | 100.0% |
| 2026-10 | 31 | 31 | 0 | 100.0% |

## 3. Variable Completeness & Plant Grid Mapping

| Forecast Variable | Non-Null Records | Total Records | Completeness | Alignment Semantic |
| :--- | ---: | ---: | :---: | :--- |
| `shortwave_radiation_fc` | 13,248 | 13,248 | 100.0% | Preceding-hour mean `(H-1:30, H:30]` IST |
| `direct_radiation_fc` | 13,248 | 13,248 | 100.0% | Preceding-hour mean `(H-1:30, H:30]` IST |
| `diffuse_radiation_fc` | 13,248 | 13,248 | 100.0% | Preceding-hour mean `(H-1:30, H:30]` IST |
| `cloud_cover_fc` | 13,248 | 13,248 | 100.0% | Midpoint average `0.5 * (x[H-1:30] + x[H:30])` |
| `temperature_2m_fc` | 13,248 | 13,248 | 100.0% | Midpoint average `0.5 * (x[H-1:30] + x[H:30])` |
| `relative_humidity_2m_fc` | 13,248 | 13,248 | 100.0% | Midpoint average `0.5 * (x[H-1:30] + x[H:30])` |
| `precipitation_fc` | 13,248 | 13,248 | 100.0% | Preceding-hour sum `(H-1:30, H:30]` IST |
| `wind_speed_10m_fc` | 13,248 | 13,248 | 100.0% | Midpoint average `0.5 * (x[H-1:30] + x[H:30])` |
| `wind_direction_10m_fc` | 13,248 | 13,248 | 100.0% | Valid-time instantaneous wind direction (sin/cos encoded) |
| `sunshine_duration_fc` | 13,248 | 13,248 | 100.0% | Preceding-hour sum `(H-1:30, H:30]` IST |

| Plant ID | Requested Coords | ECMWF IFS Grid Coords | Elevation (m) | Coordinate Label | Forecast Rows |
| :--- | :---: | :---: | :---: | :--- | ---: |
| `HOME_001` | `(26.9280, 80.9440)` | `(26.889278, 80.92018)` | 121.0 | Approximate neighborhood | 4,416 |
| `HOME_002` | `(26.8431, 80.9239)` | `(26.81898, 80.93023)` | 127.0 | Approximate neighborhood | 4,416 |
| `HOME_003` | `(26.8431, 80.9239)` | `(26.81898, 80.93023)` | 127.0 | **Approximate shared representative grid (HOME_002)** | 4,416 |
