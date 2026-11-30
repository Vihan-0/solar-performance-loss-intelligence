# Detector Ablation Study: ML Residual vs. Peer Cohort vs. Combined Dual-Baseline

**Project**: Adaptive Solar Performance & Loss Intelligence  
**Feasibility Assessment**: **Cleanly Separable** — the existing detection architecture (`src/detect.py`) computes `res_model` vs `thresh_model` and `res_cohort` vs `thresh_cohort` independently before applying the `>= 45 min` (`min_consecutive=3`) persistence filter. Evaluating all three configurations requires zero modification to underlying thresholds, baselines, or persistence logic.

---

## 1. Configurations Evaluated

| Configuration | Candidate Exceedance Rule | Persistence Rule |
| :--- | :--- | :--- |
| **Config A — ML Residual Only** | `res_model > thresh_model` | `>= 3` consecutive 15-min intervals (`>= 45m`), gap reset |
| **Config B — Peer Cohort Only** | `res_cohort > thresh_cohort` | `>= 3` consecutive 15-min intervals (`>= 45m`), gap reset |
| **Config C — Combined (Production)** | `(res_model > thresh_model) OR (res_cohort > thresh_cohort)` | `>= 3` consecutive 15-min intervals (`>= 45m`), gap reset |

All three configurations were evaluated on:
1. **Identical Historical Held-Out Test Data**: June 11–17, 2020 (`16,236` daylight observations across 44 inverters).
2. **Identical Controlled Synthetic Scenarios**: Same `240` daytime injected events (`20/40/60/80%` × `15/30/45/60/90 min`, `seed = 42`, 4 representative inverters across Plant 1 & Plant 2).

---

## 2. Historical Held-Out Test Ablation Results

> **Methodological Caution**: Historical SCADA telemetry lacks ground-truth maintenance logs. Differences in historical alert counts and shortfall quantify **operational coverage and structural complementarity**, NOT proven real-world fault-detection accuracy.

| Configuration | Raw Candidate Intervals (Pre-Filter) | Persistent Alert Intervals | Persistent Alert-Hours | Distinct Episodes | Affected Inverters (of 44) | Persistent Shortfall (kWh, Model Ref) | Plant 1 Shortfall (kWh) | Plant 2 Shortfall (kWh) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Config A: ML Residual Only (+ Persistence)** | 790 | 487 | 121.75 h | 41 | 19 | 77.68 | 6.04 (8.0h) | 71.64 (113.8h) |
| **Config B: Peer Cohort Only (+ Persistence)** | 745 | 587 | 146.75 h | 57 | 25 | 83.48 | 6.59 (11.2h) | 76.89 (135.5h) |
| **Config C: Combined ML + Peer (+ Persistence)** | 969 | 635 | 158.75 h | 61 | 25 | 89.44 | 6.64 (11.5h) | 82.80 (147.2h) |

### 2.1 Structural Complementarity on Observed Broad Low-Output Subset (Real Historical Data, Not Labeled Faults)

| Overlap Category (Persistent Intervals in Held-Out Test) | Intervals | Share of Combined (%) | Potential Shortfall (kWh, Model Ref) |
| :--- | :---: | :---: | :---: |
| Flagged by BOTH ML Only AND Peer Cohort Only | 466 | 73.4% | 74.44 |
| Flagged EXCLUSIVELY by ML Only (missed by Peer Cohort) | 21 | 3.3% | 3.24 |
| Flagged EXCLUSIVELY by Peer Cohort Only (missed by ML) | 121 | 19.1% | 9.04 |
| Additional Intervals Unlocked by Combined OR Before Persistence | 27 | 4.3% | 2.72 |

**Empirical Proof of Plant-Wide Blind Spot in Peer-Only Detection**:
- In the held-out test week, there were **66** active-sunlight (`IRRADIATION > 0.3 kW/m²`) inverter-intervals where `>= 50%` of the plant's inverters simultaneously produced `<= 50 W`.
- During these widespread simultaneous plant dropouts, **Config B (Peer Cohort Only)** flagged only **0 / 66** intervals because the peer median itself collapsed to ~0 kW.
- In contrast, **Config A (ML Residual Only)** flagged **11 / 66** and **Config C (Combined)** flagged **15 / 66**.
- Conversely, **Config B (Peer Cohort Only)** uniquely surfaced **121** persistent intervals (`9.04 kWh`) of localized single-inverter underperformance where Plant 2's wider ML thresholds (`0.199–0.334 kW`) did not trigger but the tighter peer cohort threshold (`0.084–0.085 kW`) did.

---

## 3. Controlled Synthetic Benchmark Ablation Results (Identical 240 Injected Events)

> **Synthetic Benchmark Label**: The table below measures algorithmic sensitivity on controlled multiplicative power drops injected into isolated in-memory copies of held-out test data — NOT real-world fault-detection accuracy.

| Configuration | Transient (<45m) Suppressed | Persistent (>=45m) Detected | Persistent Detection Rate | Mean Detection Delay (>=45m) | Timestamp Lag (>=45m) | Flagged Synthetic Shortfall (kWh) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Config A: ML Residual Only (+ Persistence)** | 96/96 (100.0%) | 75/144 | **52.1%** | 47.4 min | 32.4 min | 32.35 |
| **Config B: Peer Cohort Only (+ Persistence)** | 96/96 (100.0%) | 125/144 | **86.8%** | 45.6 min | 30.6 min | 40.31 |
| **Config C: Combined ML + Peer (+ Persistence)** | 96/96 (100.0%) | 125/144 | **86.8%** | 45.6 min | 30.6 min | 40.36 |

### 3.1 Synthetic Detection Rate (>=45m Events) by Reduction Severity

| Configuration | -20% Drop | -40% Drop | -60% Drop | -80% Drop |
| :--- | :---: | :---: | :---: | :---: |
| **Config A: ML Residual Only (+ Persistence)** | 25.0% (9/36) | 50.0% (18/36) | 52.8% (19/36) | 80.6% (29/36) |
| **Config B: Peer Cohort Only (+ Persistence)** | 69.4% (25/36) | 88.9% (32/36) | 91.7% (33/36) | 97.2% (35/36) |
| **Config C: Combined ML + Peer (+ Persistence)** | 69.4% (25/36) | 88.9% (32/36) | 91.7% (33/36) | 97.2% (35/36) |

![Detector Ablation Comparison](figures/detector_ablation.png)

---

## 4. Key Engineering Takeaways & Limitations

1. **Why Config A (ML Only) Alone Is Insufficient**: On single-inverter moderate derates (`-20%` and `-40%`), ML residual thresholds must tolerate weather-prediction variance (especially in Plant 2 where Medium-sun ML threshold is `0.3336 kW`), resulting in lower sensitivity to subtle single-inverter derates. Furthermore, if an inverter was chronically derated throughout training, the inverter-conditioned ML model partially absorbs that bias.
2. **Why Config B (Peer Cohort Only) Alone Is Insufficient**: While peer comparison achieves tighter single-inverter sensitivity (`0.061–0.121 kW` thresholds), it suffers a fundamental structural blind spot during simultaneous multi-inverter outages or plant-wide curtailment, where the peer median drops alongside the affected units.
3. **Why Config C (Combined Dual-Baseline + Persistence) Works Best Structurally**: Combining both baselines with logical `OR` prior to the `>= 45 min` persistence filter captures **both** single-inverter partial derates (via peer comparison) and simultaneous multi-inverter outages (via the weather ML baseline) while maintaining **100% suppression** of `< 45 min` isolated synthetic transients.
4. **Trade-Off & Honest Limitation**: Because Config C uses logical `OR`, it naturally generates a higher historical alert volume (`158.75` alert-hours vs `121.75` ML-only and `146.75` Peer-only). Without physical maintenance tickets, we cannot quantify the precision/false-positive trade-off on historical data; operator deployment should log field verification outcomes to tune regime quantiles over time.
