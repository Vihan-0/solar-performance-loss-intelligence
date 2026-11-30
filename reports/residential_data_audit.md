# Three-Plant Residential Solar Data Audit & Reconciliation Report

**Project**: Adaptive Solar Performance & Loss Intelligence (Phase III — Multi-Plant Residential Track)  
**Active Installations**: `HOME_001` (5 kWp), `HOME_002` (3 kWp), `HOME_003` (3 kWp) — Lucknow, Uttar Pradesh, India  
**Intended Coverage Window**: May 1, 2026 – October 31, 2026 (verified empirically from raw timestamps below)  
**Privacy Guarantee**: Personal names, street addresses, and inverter serial numbers are stripped/masked from all processed datasets, charts, and reports.

---

## 1. Portfolio Overview & Empirical Coverage Verification

Raw exports were audited in-place inside `data/home_havells/raw/home_1/`, `home_2/`, and `home_3/`. Unknown inverter AC ratings, panel tilt, and panel azimuth are kept explicitly marked **Unknown** (never assumed equal to DC capacity).

| Plant ID | Installed DC | Inverter AC Rating | Files Imported | Raw Primary Rows | Duplicates Removed | Clean Rows | First Timestamp (IST) | Last Timestamp (IST) | Days Observed | Peak AC Power | Peak % DC | Trusted Energy (kWh) | Mean Daily (kWh/kWp) |
| :--- | :---: | :---: | :---: | ---: | ---: | ---: | :--- | :--- | :---: | ---: | :---: | ---: | ---: |
| `HOME_001` | 5.0 kWp | 5.0 kW | 8 | 32,861 | 4,459 | 28,402 | `2026-05-01 05:20:00` | `2026-10-29 16:40:00` | 182 | 3,700 W | 74.0% | 3,494.82 | 3.84 |
| `HOME_002` | 3.0 kWp | Unknown | 6 | 28,316 | 0 | 28,316 | `2026-05-01 05:25:00` | `2026-10-31 17:15:00` | 184 | 3,120 W | 104.0% | 2,245.32 | 4.07 |
| `HOME_003` | 3.0 kWp | Unknown | 6 | 23,070 | 0 | 23,070 | `2026-05-18 14:45:00` | `2026-10-31 17:15:00` | 167 | 2,740 W | 91.3% | 1,987.80 | 3.97 |

**Key Empirical Coverage Findings (Verified Directly From Timestamps)**:
- **`HOME_001` (5 kWp)**: 182 of 184 days covered (**May 1 – Oct 29, 2026**; Oct 30–31 absent). Contains 7 plant-level XLSX exports (including one duplicate September export with 4,459 identical timestamps cleanly removed) plus 1 overlapping 63-channel inverter CSV (Oct 20–26).
- **`HOME_002` (3 kWp)**: Complete 6-month coverage (**May 1 – Oct 31, 2026**, 184/184 days, 0 duplicates). Peak power reached `3,120 W` (`104.0%` of 3 kWp DC in July), confirming why AC ratings must not be guessed equal to DC capacity. Despite a later portal screenshot showing devices offline, the historical May–Oct export is the cleanest telemetry stream in the portfolio (only 16 daytime gaps > 10 min).
- **`HOME_003` (3 kWp)**: Partial May coverage (**May 18 14:45 – Oct 31, 2026**, 167/184 days; May 1–17 absent, May 18 starts mid-afternoon). Exports contain 8 columns (including consumption/grid/feed-in power), and exhibit frequent daytime communication gaps (254 intervals > 10 min, escalating to 56–59/month in Aug–Oct).

---

## 2. Per-File Audit, Quantisation & Unit Consistency

| Plant | Masked File Token | Kind | Format | Cols | Raw Rows | Null Power | Neg Power | Unit | % Multiples of 100 W | % Multiples of 10 W | Min Step (W) | Peak (kW) | Date Range (IST) |
| :--- | :--- | :--- | :---: | :---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: | ---: | :--- |
| `HOME_001` | `HOME_001_csv_e033fe75` | `inverter_detailed_csv` | CSV | 63 | 997 | 0 | 0 | W | 10.2% | 100.0% | 10.0 | 3.58 | `2026-10-20 06:02` → `2026-10-26 17:57` |
| `HOME_001` | `HOME_001_xlsx_207ac172` | `plant_power_export` | XLSX | 4 | 4,459 | 9 | 0 | W | 100.0% | 100.0% | 100.0 | 3.60 | `2026-09-01 05:45` → `2026-09-30 18:20` |
| `HOME_001` | `HOME_001_xlsx_787bf1f0` | `plant_power_export` | XLSX | 4 | 4,459 | 9 | 0 | W | 100.0% | 100.0% | 100.0 | 3.60 | `2026-09-01 05:45` → `2026-09-30 18:20` |
| `HOME_001` | `HOME_001_xlsx_02f0d0a6` | `plant_power_export` | XLSX | 4 | 4,815 | 14 | 0 | W | 100.0% | 100.0% | 100.0 | 3.60 | `2026-08-01 05:25` → `2026-08-31 18:50` |
| `HOME_001` | `HOME_001_xlsx_b75aa921` | `plant_power_export` | XLSX | 4 | 4,965 | 13 | 0 | W | 100.0% | 100.0% | 100.0 | 3.70 | `2026-07-01 05:15` → `2026-07-31 19:15` |
| `HOME_001` | `HOME_001_xlsx_09592c5d` | `plant_power_export` | XLSX | 4 | 5,013 | 7 | 0 | W | 100.0% | 100.0% | 100.0 | 3.60 | `2026-06-01 05:05` → `2026-06-30 19:30` |
| `HOME_001` | `HOME_001_xlsx_9c1960c5` | `plant_power_export` | XLSX | 4 | 5,085 | 15 | 0 | W | 100.0% | 100.0% | 100.0 | 3.60 | `2026-05-01 05:20` → `2026-05-31 19:20` |
| `HOME_001` | `HOME_001_xlsx_a06f349b` | `plant_power_export` | XLSX | 4 | 4,065 | 5 | 0 | W | 100.0% | 100.0% | 100.0 | 3.60 | `2026-10-01 05:50` → `2026-10-29 16:40` |
| `HOME_002` | `HOME_002_xlsx_86b1cb63` | `plant_power_export` | XLSX | 4 | 4,305 | 2 | 0 | W | 9.3% | 100.0% | 10.0 | 3.07 | `2026-09-01 05:45` → `2026-09-30 18:15` |
| `HOME_002` | `HOME_002_xlsx_3dda8287` | `plant_power_export` | XLSX | 4 | 4,760 | 0 | 0 | W | 8.9% | 100.0% | 10.0 | 3.00 | `2026-08-01 05:25` → `2026-08-31 18:45` |
| `HOME_002` | `HOME_002_xlsx_9e17bb35` | `plant_power_export` | XLSX | 4 | 5,029 | 3 | 0 | W | 8.9% | 100.0% | 10.0 | 3.12 | `2026-07-01 05:20` → `2026-07-31 19:20` |
| `HOME_002` | `HOME_002_xlsx_fce7e1f0` | `plant_power_export` | XLSX | 4 | 4,935 | 1 | 0 | W | 9.7% | 100.0% | 10.0 | 2.78 | `2026-06-01 05:05` → `2026-06-30 19:30` |
| `HOME_002` | `HOME_002_xlsx_e15b89b1` | `plant_power_export` | XLSX | 4 | 5,020 | 0 | 0 | W | 8.5% | 100.0% | 10.0 | 2.85 | `2026-05-01 05:25` → `2026-05-31 19:25` |
| `HOME_002` | `HOME_002_xlsx_6edf5daa` | `plant_power_export` | XLSX | 4 | 4,267 | 1 | 0 | W | 9.6% | 100.0% | 10.0 | 2.48 | `2026-10-01 05:50` → `2026-10-31 17:15` |
| `HOME_003` | `HOME_003_xlsx_d7528762` | `plant_power_export` | XLSX | 8 | 4,630 | 2 | 0 | W | 10.3% | 100.0% | 10.0 | 2.74 | `2026-06-01 05:05` → `2026-06-30 19:30` |
| `HOME_003` | `HOME_003_xlsx_3b864fa3` | `plant_power_export` | XLSX | 8 | 4,825 | 2 | 0 | W | 10.0% | 100.0% | 10.0 | 2.74 | `2026-07-01 05:20` → `2026-07-31 19:10` |
| `HOME_003` | `HOME_003_xlsx_810d2992` | `plant_power_export` | XLSX | 8 | 4,314 | 3 | 0 | W | 10.1% | 100.0% | 10.0 | 2.73 | `2026-08-01 05:25` → `2026-08-31 18:25` |
| `HOME_003` | `HOME_003_xlsx_77765602` | `plant_power_export` | XLSX | 8 | 3,580 | 4 | 0 | W | 9.7% | 100.0% | 10.0 | 2.74 | `2026-09-01 05:45` → `2026-09-30 18:10` |
| `HOME_003` | `HOME_003_xlsx_9b968765` | `plant_power_export` | XLSX | 8 | 3,820 | 2 | 0 | W | 10.8% | 100.0% | 10.0 | 2.58 | `2026-10-01 05:55` → `2026-10-31 17:15` |
| `HOME_003` | `HOME_003_xlsx_2b7bd5e8` | `plant_power_export` | XLSX | 8 | 1,901 | 2 | 0 | W | 10.4% | 100.0% | 10.0 | 2.73 | `2026-05-18 14:45` → `2026-05-31 19:15` |

**Quantisation Audit Verdict**:
- **`HOME_001` plant-level XLSX exports**: **100.0%** of all non-zero readings are exact multiples of **100 W** (`min_step = 100 W`). Confirmed across all 6 months.
- **`HOME_001` 63-channel inverter CSV**: **10 W resolution** (`100.0%` multiples of 10 W; only `10.2%` multiples of 100 W).
- **`HOME_002` & `HOME_003` plant-level XLSX exports**: **10 W resolution** (`100.0%` multiples of 10 W; ~9–10% multiples of 100 W) — finer portal quantization than `HOME_001`'s 100 W XLSX exports.
- **Unit & Sign Hygiene**: 100% of files report Watts (`W`), converted canonically to kilowatts (`power_kw = power_w / 1000.0`). Zero negative power values across all 79,788 clean records.

---

## 3. HOME_001 Source Reconciliation (63-Channel Inverter CSV vs. Plant-Level Excel)

- **Overlap Period**: `2026-10-20` → `2026-10-26` (7 days).
- **Timestamp Alignment Behavior**: Only **3** rows match to the exact second, while **997 / 997** CSV rows fall within ±5 minutes of a plant-level Excel timestamp. This occurs because the 63-channel CSV records raw device clock times (`:02`, `:07`, `:12`, 5m05s cadence) whereas plant-level Excel exports snap timestamps onto uniform portal 5-minute boundaries (`:00`, `:05`, `:10`).
- **Pointwise Power Difference (Nearest ±5 min)**: Mean `(XLSX − CSV) = -51.44 W`, MAE = `72.15 W`, Max Abs Diff = `3230.0 W` (driven by 100 W quantization, ~2 min clock phase offset, and brief midday grid/inverter ramp transitions on Oct 21 & Oct 23).
- **7-Day Energy Agreement**: Canonical XLSX trapezoidal total = **`131.71 kWh`** vs. inverter hardware daily counter register = **`134.94 kWh`** (difference **`-2.40%`**), CSV trapezoidal = `135.86 kWh`, cumulative lifetime odometer delta = `134.90 kWh`.
- **Canonical Source-Selection Decision**: Retained plant-level Excel exports (`plant_power_export`) as the canonical 6-month continuous stream to preserve uniform 5-minute portal timestamps and prevent double-counting or splicing discontinuities against unsnapped device-clock timestamps (:02/:07/:12) in the 7-day 63-channel CSV. The 63-channel CSV (`inverter_detailed_csv`, 10 W resolution + hardware energy registers) is kept strictly as an independent reconciliation and electrical/thermal diagnostics reference.

---

## 4. Sampling Intervals, Data Quality & Integration Exclusions (> 10 min)

| Plant ID | Median Δt | Exact 5-min % | P95 Δt (≤60m) | Null Power | Daytime Gaps (>10m) | Nocturnal Gaps | Missing 5-min Slots (Daytime) | Trusted Energy (kWh) | Excluded Daytime Upper Bound (kWh) |
| :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `HOME_001` | 5.0 min | 96.93% | 5.0 min | 63 | **23** | 181 | 985 | 3,494.82 | 42.99 |
| `HOME_002` | 5.0 min | 95.22% | 5.0 min | 7 | **16** | 183 | 1,242 | 2,245.32 | 7.69 |
| `HOME_003` | 5.0 min | 91.57% | 10.0 min | 15 | **254** | 166 | 2,594 | 1,987.80 | 92.04 |

All interval energy totals use exact trapezoidal integration (`dE = 0.5 * (P_{i-1} + P_i) * dt_hr`) and strictly **exclude intervals > 10 minutes** (never fabricating synthetic power across outages).

---

## 5. Monthly Coverage & Estimated Energy (May–October 2026)

| Month | Plant ID | Days Observed | Records | Trusted Energy (kWh) | Specific Yield (kWh/kWp) | Mean Daily (kWh) | Mean Daily (kWh/kWp) | Peak Power (kW) | Daytime Gaps (>10m) |
| :---: | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2026-05 | `HOME_001` | 31 | 5,085 | 758.66 | 151.73 | 24.47 | 4.89 | 3.60 | 4 |
| 2026-05 | `HOME_002` | 31 | 5,020 | 480.33 | 160.11 | 15.49 | 5.17 | 2.85 | 1 |
| 2026-05 | `HOME_003` | 14 | 1,901 | 214.30 | 71.44 | 15.31 | 5.10 | 2.73 | 21 |
| 2026-06 | `HOME_001` | 30 | 5,013 | 713.56 | 142.71 | 23.79 | 4.76 | 3.60 | 3 |
| 2026-06 | `HOME_002` | 30 | 4,935 | 464.29 | 154.76 | 15.48 | 5.16 | 2.78 | 2 |
| 2026-06 | `HOME_003` | 30 | 4,630 | 464.25 | 154.75 | 15.47 | 5.16 | 2.74 | 36 |
| 2026-07 | `HOME_001` | 31 | 4,965 | 507.69 | 101.54 | 16.38 | 3.27 | 3.70 | 4 |
| 2026-07 | `HOME_002` | 31 | 5,029 | 333.19 | 111.06 | 10.75 | 3.58 | 3.12 | 0 |
| 2026-07 | `HOME_003` | 31 | 4,825 | 358.24 | 119.41 | 11.56 | 3.85 | 2.74 | 24 |
| 2026-08 | `HOME_001` | 31 | 4,815 | 468.04 | 93.61 | 15.10 | 3.02 | 3.60 | 7 |
| 2026-08 | `HOME_002` | 31 | 4,760 | 306.57 | 102.19 | 9.89 | 3.30 | 3.00 | 3 |
| 2026-08 | `HOME_003` | 31 | 4,314 | 313.90 | 104.63 | 10.13 | 3.38 | 2.73 | 56 |
| 2026-09 | `HOME_001` | 30 | 4,459 | 488.22 | 97.64 | 16.27 | 3.25 | 3.60 | 3 |
| 2026-09 | `HOME_002` | 30 | 4,305 | 316.99 | 105.66 | 10.57 | 3.52 | 3.07 | 7 |
| 2026-09 | `HOME_003` | 30 | 3,580 | 278.47 | 92.82 | 9.28 | 3.09 | 2.74 | 58 |
| 2026-10 | `HOME_001` | 29 | 4,065 | 558.65 | 111.73 | 19.26 | 3.85 | 3.60 | 2 |
| 2026-10 | `HOME_002` | 31 | 4,267 | 343.95 | 114.65 | 11.10 | 3.70 | 2.48 | 3 |
| 2026-10 | `HOME_003` | 31 | 3,820 | 358.63 | 119.54 | 11.57 | 3.86 | 2.58 | 59 |
