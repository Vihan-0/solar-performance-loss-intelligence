# Three-Plant Residential Real Event Investigation Report

**Scope**: Forensic investigation of Sept 25–26, 2026 across all three Lucknow homes PLUS portfolio-wide unusual-event scan across May–October 2026 (`HOME_001`, `HOME_002`, `HOME_003`).  
**Epistemic Discipline**: Every flagged event is classified strictly into one of four categories: *(1) Weather-consistent low generation*, *(2) Data-quality or communication issue*, *(3) Unexplained candidate underperformance*, or *(4) Insufficient evidence*. **No event is labeled a confirmed inverter hardware failure without physical inspection or inverter fault logs.**

---

## 1. Preserved Case Study: September 25–26, 2026 (`HOME_001` + Three-Home Cross-Verification)

**Classification**: **Weather-consistent low generation**  
**Conclusion**: Classified as Weather-consistent low generation: Historical Open-Meteo ERA5 reanalysis for Lucknow is strongly consistent with severe monsoon cloud/rain attenuation causing the Sept 25–26 drop: combined 2-day precipitation reached 153.8 mm (107.0 mm on Sept 25, 46.8 mm on Sept 26), daytime cloud cover averaged 100.0%, sunshine duration was 0.00 hours, and daily shortwave radiation collapsed to 0.76 and 1.27 kWh/m2. Zero daytime communication gaps (>10 min) occurred on HOME_001 on either day, and output recovered to 8.32 kWh (Sept 27) and 24.11 kWh (Sept 28) once skies cleared. Because the September Excel export lacks Inverter Status / Grid Voltage telemetry, transient wet-weather grid excursions cannot be fully ruled out, but there is NO evidence of a confirmed hardware failure.

### HOME_001 Daily Window Comparison (Leak-Free Weather-Conditioned Reference Model)

| Date | Actual Trusted (kWh) | Weather-Expected (kWh) | Deviation (kWh) | Peak (W) | Daytime Gaps | Shortwave (kWh/m²) | Cloud (%) | Precip (mm) | Sunshine (h) |
| :---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| 2026-09-12 | 23.65 | 22.57 | -1.08 | 3600 | 0 | 5.75 | 31.9% | 0.5 | 10.97 |
| 2026-09-23 | 14.26 | 16.61 | +2.35 | 3600 | 0 | 5.18 | 62.5% | 10.6 | 10.76 |
| 2026-09-24 | 15.19 | 14.74 | -0.45 | 3600 | 0 | 2.92 | 92.8% | 3.0 | 3.78 |
| 2026-09-25 **★** | 1.32 | 8.63 | +7.30 | 400 | 0 | 0.76 | 100.0% | 107.0 | 0.00 |
| 2026-09-26 **★** | 1.54 | 9.63 | +8.09 | 900 | 0 | 1.27 | 99.9% | 46.8 | 0.00 |
| 2026-09-27 | 8.32 | 8.63 | +0.31 | 2300 | 0 | 1.61 | 87.9% | 5.8 | 0.72 |
| 2026-09-28 | 24.11 | 22.89 | -1.22 | 3600 | 0 | 5.30 | 13.7% | 0.3 | 11.00 |

### Three-Home Simultaneous Proof (Sept 24–28, 2026 Across Lucknow)

| Date | HOME_001 (5 kWp) kWh / kWh·kWp⁻¹ | HOME_002 (3 kWp) kWh / kWh·kWp⁻¹ | HOME_003 (3 kWp) kWh / kWh·kWp⁻¹ | Lucknow Rain (mm) | Interpretation |
| :---: | :---: | :---: | :---: | :---: | :--- |
| 2026-09-24 | 15.19 / **3.04** | 9.83 / **3.28** | 7.20 / **2.40** | 2.1–3.0 | Normal/Clear-sky baseline |
| 2026-09-25 | 1.32 / **0.27** | 1.27 / **0.42** | 1.40 / **0.47** | 93.8–107.0 | Severe monsoon storm — all 3 homes collapsed simultaneously |
| 2026-09-26 | 1.54 / **0.31** | 0.47 / **0.16** | 1.46 / **0.49** | 41.1–46.8 | Severe monsoon storm — all 3 homes collapsed simultaneously |
| 2026-09-27 | 8.32 / **1.66** | 5.74 / **1.91** | 5.73 / **1.91** | 5.8–6.5 | Post-storm transition |
| 2026-09-28 | 24.11 / **4.82** | 15.78 / **5.26** | 12.75 / **4.25** | 0.2–0.3 | Normal/Clear-sky baseline |

![Sept 25–26 Forensic Investigation](figures/residential_sept25_26_investigation.png)

---

## 2. Portfolio-Wide Plant-Day Classification (All 533 Observed Plant-Days, Mutually Exclusive)

Every one of the **`533` observed plant-days** (`HOME_001`: 182 + `HOME_002`: 184 + `HOME_003`: 167 = `533`) is assigned to exactly one mutually exclusive category: **`483` (`90.62%`)** operated within normal weather-expected bounds without triggering any anomaly/gap flag, while **`50` (`9.38%`)** flagged unusual plant-days were classified into the four diagnostic event categories below:

| Mutually Exclusive Plant-Day Category | HOME_001 (182 d) | HOME_002 (184 d) | HOME_003 (167 d) | Portfolio Total | Share of 533 | Flagged Subset? |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| **Normal / within expected operating range** | 176 | 174 | 133 | **483** | 90.62% | No (Normal) |
| **Weather-consistent low generation** | 2 | 3 | 0 | **5** | 0.94% | Yes (Flagged) |
| **Data-quality or communication issue** | 2 | 2 | 30 | **34** | 6.38% | Yes (Flagged) |
| **Unexplained candidate underperformance** | 0 | 0 | 0 | **0** | 0.00% | Yes (Flagged) |
| **Insufficient evidence** | 2 | 5 | 4 | **11** | 2.06% | Yes (Flagged) |
| **TOTAL AUDITED PLANT-DAYS** | **182** | **184** | **167** | **533** | **100.00%** | **50 flagged / 483 normal** |

- **Exact Accounting Verification**: `483` Normal + `34` Data-quality/communication + `11` Insufficient evidence + `5` Weather-consistent low generation + `0` Unexplained dry-sky full days = **`533` / `533` plant-days** (100.0%).
- **Sept 26 `HOME_002` Classification Note**: On `2026-09-26` (severe storm day, `0.48 kWh`), `HOME_002` logged its first reading at `10:25 AM` (`7.42` trusted daylight hours, 0 gaps thereafter). Our conservative `<8.0 h` partial-day rule classified it under `Data-quality or communication issue` rather than assuming why `06:00–10:25` was absent (late storm wake-up vs logger gap).
- **Midday Zero-Output Streaks (≥30 min between 09:00–15:55)**: `55` occurrences detected (split between monsoon storm days and dry-day candidate grid outages/anti-islanding shutdowns such as `HOME_001` on `2026-05-17 12:05–13:00`, 60 min at 0 W during 6.82 kWh/m² clear sky).
- **Sustained Multi-Day Negative Deviations (≥3 consecutive clean days <80% expected)**: `0` episodes detected.

### Notable Data-Quality & Communication Gap Events (Top 10)

| Plant | Date | Actual (kWh) | Specific Yield | Peer Median | Gaps (>10m) | Missing 5m Slots | Classification | Evidence |
| :--- | :---: | ---: | ---: | ---: | :---: | ---: | :--- | :--- |
| `HOME_001` | 2026-08-07 | 19.18 | 3.84 | 4.35 | 5 | 71 | Data-quality or communication issue | 5 daytime communication gaps (>10 min) and 71 missing 5-min intervals prevent complete daily energy accounting (no interpolation fabricated). |
| `HOME_003` | 2026-05-20 | 11.14 | 3.71 | 4.69 | 5 | 54 | Data-quality or communication issue | 5 daytime communication gaps (>10 min) and 54 missing 5-min intervals prevent complete daily energy accounting (no interpolation fabricated). |
| `HOME_003` | 2026-08-20 | 8.04 | 2.68 | 4.59 | 4 | 61 | Data-quality or communication issue | 4 daytime communication gaps (>10 min) and 61 missing 5-min intervals prevent complete daily energy accounting (no interpolation fabricated). |
| `HOME_003` | 2026-10-28 | 8.85 | 2.95 | 2.70 | 8 | 21 | Data-quality or communication issue | 8 daytime communication gaps (>10 min) and 21 missing 5-min intervals prevent complete daily energy accounting (no interpolation fabricated). |
| `HOME_003` | 2026-06-27 | 16.25 | 5.42 | 4.90 | 7 | 22 | Data-quality or communication issue | 7 daytime communication gaps (>10 min) and 22 missing 5-min intervals prevent complete daily energy accounting (no interpolation fabricated). |
| `HOME_003` | 2026-08-27 | 10.44 | 3.48 | 3.63 | 6 | 31 | Data-quality or communication issue | 6 daytime communication gaps (>10 min) and 31 missing 5-min intervals prevent complete daily energy accounting (no interpolation fabricated). |
| `HOME_003` | 2026-09-04 | 6.86 | 2.29 | 3.07 | 5 | 41 | Data-quality or communication issue | 5 daytime communication gaps (>10 min) and 41 missing 5-min intervals prevent complete daily energy accounting (no interpolation fabricated). |
| `HOME_003` | 2026-10-01 | 14.68 | 4.89 | 5.10 | 6 | 28 | Data-quality or communication issue | 6 daytime communication gaps (>10 min) and 28 missing 5-min intervals prevent complete daily energy accounting (no interpolation fabricated). |
| `HOME_003` | 2026-10-07 | 11.35 | 3.78 | 3.83 | 6 | 28 | Data-quality or communication issue | 6 daytime communication gaps (>10 min) and 28 missing 5-min intervals prevent complete daily energy accounting (no interpolation fabricated). |
| `HOME_003` | 2026-09-30 | 13.93 | 4.64 | 4.74 | 6 | 20 | Data-quality or communication issue | 6 daytime communication gaps (>10 min) and 20 missing 5-min intervals prevent complete daily energy accounting (no interpolation fabricated). |

### Notable Weather-Consistent Low-Generation Days

| Plant | Date | Actual (kWh) | Specific Yield | Shortwave (kWh/m²) | Precip (mm) | Gaps | Classification |
| :--- | :---: | ---: | ---: | ---: | ---: | :---: | :--- |
| `HOME_001` | 2026-09-25 | 1.32 | 0.27 | 0.76 | 107.0 | 0 | Weather-consistent low generation |
| `HOME_001` | 2026-09-26 | 1.54 | 0.31 | 1.27 | 46.8 | 0 | Weather-consistent low generation |
| `HOME_002` | 2026-09-25 | 1.27 | 0.42 | 0.76 | 93.8 | 0 | Weather-consistent low generation |
| `HOME_002` | 2026-10-31 | 2.35 | 0.78 | 1.56 | 8.8 | 0 | Weather-consistent low generation |
| `HOME_002` | 2026-10-30 | 3.14 | 1.05 | 1.93 | 9.7 | 0 | Weather-consistent low generation |

### Notable Midday Zero-Output Streaks on High-Radiation Days (Candidate Grid Trips / Anti-Islanding)

| Plant | Date | Window (IST) | Duration (min) | Shortwave (kWh/m²) | Precip (mm) | Classification |
| :--- | :---: | :---: | ---: | ---: | ---: | :--- |
| `HOME_001` | 2026-05-13 | 14:20–14:45 | 30 | 6.33 | 0.0 | Unexplained candidate underperformance |
| `HOME_001` | 2026-05-17 | 12:05–13:00 | 60 | 6.82 | 0.0 | Unexplained candidate underperformance |
| `HOME_001` | 2026-07-31 | 09:35–10:25 | 55 | 6.27 | 2.1 | Unexplained candidate underperformance |
| `HOME_001` | 2026-08-29 | 14:40–15:55 | 80 | 4.84 | 7.3 | Unexplained candidate underperformance |
| `HOME_001` | 2026-09-17 | 13:00–13:55 | 60 | 5.55 | 4.7 | Unexplained candidate underperformance |
| `HOME_001` | 2026-09-19 | 15:00–15:55 | 60 | 4.30 | 4.5 | Unexplained candidate underperformance |
| `HOME_001` | 2026-09-23 | 15:05–15:35 | 35 | 5.18 | 10.6 | Unexplained candidate underperformance |
| `HOME_002` | 2026-05-02 | 12:50–13:20 | 35 | 6.55 | 0.0 | Unexplained candidate underperformance |
| `HOME_002` | 2026-05-08 | 11:55–12:25 | 35 | 6.50 | 0.0 | Unexplained candidate underperformance |
| `HOME_002` | 2026-05-13 | 11:40–12:05 | 30 | 6.29 | 0.0 | Unexplained candidate underperformance |

### Dry-Sky Full-Day Unexplained Candidate Underperformance Days

Zero full-day dry-sky unexplained underperformance episodes met all strict criteria (full-day telemetry ≥8 h, 0 gaps, rain <5 mm, shortwave ≥4 kWh/m², and severe deviation vs both weather model and Lucknow peers). Low-output full days were explained by severe monsoon weather (`5` days), truncated/gap-affected telemetry (`34` days, led by `HOME_003` logger dropouts), or localized rain/mixed evidence (`11` days classified `Insufficient evidence`), while transient midday zero-output streaks on sunny days point to candidate residential grid outages / anti-islanding shutdowns.
