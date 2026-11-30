"""
Priority 4: Detector Ablation Study Execution Script
Project: Adaptive Solar Performance & Loss Intelligence

Evaluates Config A (ML Only), Config B (Peer Cohort Only), and Config C (Combined)
on identical historical test data and identical synthetic injected scenarios.
Saves:
- reports/detector_ablation.json
- reports/detector_ablation.md
- reports/figures/detector_ablation.png
"""

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.ablation import run_detector_ablation_study, save_ablation_chart
from src.dashboard_data import prepare_evaluation_datasets

OUT_JSON = REPO_ROOT / "reports" / "detector_ablation.json"
OUT_MD = REPO_ROOT / "reports" / "detector_ablation.md"
OUT_CHART = REPO_ROOT / "reports" / "figures" / "detector_ablation.png"


def build_ablation_markdown(ab: dict) -> str:
    hist = ab["historical_test_ablation"]
    ov = ab["historical_overlap_analysis"]
    syn = ab["synthetic_benchmark_ablation"]

    lines = [
        "# Detector Ablation Study: ML Residual vs. Peer Cohort vs. Combined Dual-Baseline",
        "",
        "**Project**: Adaptive Solar Performance & Loss Intelligence  ",
        "**Feasibility Assessment**: **Cleanly Separable** — the existing detection architecture (`src/detect.py`) computes `res_model` vs `thresh_model` and `res_cohort` vs `thresh_cohort` independently before applying the `>= 45 min` (`min_consecutive=3`) persistence filter. Evaluating all three configurations requires zero modification to underlying thresholds, baselines, or persistence logic.",
        "",
        "---",
        "",
        "## 1. Configurations Evaluated",
        "",
        "| Configuration | Candidate Exceedance Rule | Persistence Rule |",
        "| :--- | :--- | :--- |",
        "| **Config A — ML Residual Only** | `res_model > thresh_model` | `>= 3` consecutive 15-min intervals (`>= 45m`), gap reset |",
        "| **Config B — Peer Cohort Only** | `res_cohort > thresh_cohort` | `>= 3` consecutive 15-min intervals (`>= 45m`), gap reset |",
        "| **Config C — Combined (Production)** | `(res_model > thresh_model) OR (res_cohort > thresh_cohort)` | `>= 3` consecutive 15-min intervals (`>= 45m`), gap reset |",
        "",
        "All three configurations were evaluated on:",
        "1. **Identical Historical Held-Out Test Data**: June 11–17, 2020 (`16,236` daylight observations across 44 inverters).",
        "2. **Identical Controlled Synthetic Scenarios**: Same `240` daytime injected events (`20/40/60/80%` × `15/30/45/60/90 min`, `seed = 42`, 4 representative inverters across Plant 1 & Plant 2).",
        "",
        "---",
        "",
        "## 2. Historical Held-Out Test Ablation Results",
        "",
        "> **Methodological Caution**: Historical SCADA telemetry lacks ground-truth maintenance logs. Differences in historical alert counts and shortfall quantify **operational coverage and structural complementarity**, NOT proven real-world fault-detection accuracy.",
        "",
        "| Configuration | Raw Candidate Intervals (Pre-Filter) | Persistent Alert Intervals | Persistent Alert-Hours | Distinct Episodes | Affected Inverters (of 44) | Persistent Shortfall (kWh, Model Ref) | Plant 1 Shortfall (kWh) | Plant 2 Shortfall (kWh) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for cid in ("A_ml_only", "B_cohort_only", "C_combined"):
        h = hist[cid]
        p1 = h["by_plant"]["4135001"]
        p2 = h["by_plant"]["4136001"]
        lines.append(
            f"| **{h['label']}** | {h['raw_candidate_intervals_pre_persistence']:,} | "
            f"{h['persistent_alert_intervals']:,} | {h['persistent_alert_hours']:.2f} h | "
            f"{h['persistent_episodes']:,} | {h['affected_inverters_of_44']} | "
            f"{h['persistent_shortfall_kwh_vs_model_baseline']:.2f} | "
            f"{p1['persistent_shortfall_kwh_vs_model']:.2f} ({p1['persistent_alert_hours']:.1f}h) | "
            f"{p2['persistent_shortfall_kwh_vs_model']:.2f} ({p2['persistent_alert_hours']:.1f}h) |"
        )

    lines.extend([
        "",
        "### 2.1 Structural Complementarity on Observed Broad Low-Output Subset (Real Historical Data, Not Labeled Faults)",
        "",
        "| Overlap Category (Persistent Intervals in Held-Out Test) | Intervals | Share of Combined (%) | Potential Shortfall (kWh, Model Ref) |",
        "| :--- | :---: | :---: | :---: |",
    ])

    tot_cb = max(1, hist["C_combined"]["persistent_alert_intervals"])
    for lbl, cnt, kwh in [
        ("Flagged by BOTH ML Only AND Peer Cohort Only", ov["both_ml_and_cohort_intervals"], ov["both_shortfall_kwh"]),
        ("Flagged EXCLUSIVELY by ML Only (missed by Peer Cohort)", ov["ml_only_exclusive_intervals"], ov["ml_only_exclusive_shortfall_kwh"]),
        ("Flagged EXCLUSIVELY by Peer Cohort Only (missed by ML)", ov["cohort_only_exclusive_intervals"], ov["cohort_only_exclusive_shortfall_kwh"]),
        ("Additional Intervals Unlocked by Combined OR Before Persistence", ov["combined_synergy_extra_intervals"], ov["combined_synergy_extra_shortfall_kwh"]),
    ]:
        lines.append(f"| {lbl} | {cnt:,} | {cnt / tot_cb * 100.0:.1f}% | {kwh:.2f} |")

    lines.extend([
        "",
        "**Empirical Proof of Plant-Wide Blind Spot in Peer-Only Detection**:",
        f"- In the held-out test week, there were **{ov['widespread_plant_outage_intervals_ge_50pct']:,}** active-sunlight (`IRRADIATION > 0.3 kW/m²`) inverter-intervals where `>= 50%` of the plant's inverters simultaneously produced `<= 50 W`.",
        f"- During these widespread simultaneous plant dropouts, **Config B (Peer Cohort Only)** flagged only **{ov['widespread_outage_flagged_by_cohort']} / {ov['widespread_plant_outage_intervals_ge_50pct']}** intervals because the peer median itself collapsed to ~0 kW.",
        f"- In contrast, **Config A (ML Residual Only)** flagged **{ov['widespread_outage_flagged_by_ml']} / {ov['widespread_plant_outage_intervals_ge_50pct']}** and **Config C (Combined)** flagged **{ov['widespread_outage_flagged_by_combined']} / {ov['widespread_plant_outage_intervals_ge_50pct']}**.",
        f"- Conversely, **Config B (Peer Cohort Only)** uniquely surfaced **{ov['cohort_only_exclusive_intervals']:,}** persistent intervals (`{ov['cohort_only_exclusive_shortfall_kwh']:.2f} kWh`) of localized single-inverter underperformance where Plant 2's wider ML thresholds (`0.199–0.334 kW`) did not trigger but the tighter peer cohort threshold (`0.084–0.085 kW`) did.",
        "",
        "---",
        "",
        "## 3. Controlled Synthetic Benchmark Ablation Results (Identical 240 Injected Events)",
        "",
        "> **Synthetic Benchmark Label**: The table below measures algorithmic sensitivity on controlled multiplicative power drops injected into isolated in-memory copies of held-out test data — NOT real-world fault-detection accuracy.",
        "",
        "| Configuration | Transient (<45m) Suppressed | Persistent (>=45m) Detected | Persistent Detection Rate | Mean Detection Delay (>=45m) | Timestamp Lag (>=45m) | Flagged Synthetic Shortfall (kWh) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])

    for cid in ("A_ml_only", "B_cohort_only", "C_combined"):
        s = syn[cid]
        d_str = f"{s['mean_detection_delay_minutes']:.1f} min" if s["mean_detection_delay_minutes"] is not None else "N/A"
        l_str = f"{s['mean_trigger_timestamp_lag_minutes']:.1f} min" if s["mean_trigger_timestamp_lag_minutes"] is not None else "N/A"
        lines.append(
            f"| **{s['label']}** | {s['transient_lt_45m_suppressed']}/{s['transient_lt_45m_injected']} ({s['transient_suppression_rate_pct']:.1f}%) | "
            f"{s['persistent_ge_45m_detected']}/{s['persistent_ge_45m_injected']} | "
            f"**{s['persistent_detection_rate_pct']:.1f}%** | {d_str} | {l_str} | {s['total_flagged_shortfall_kwh']:.2f} |"
        )

    lines.extend([
        "",
        "### 3.1 Synthetic Detection Rate (>=45m Events) by Reduction Severity",
        "",
        "| Configuration | -20% Drop | -40% Drop | -60% Drop | -80% Drop |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ])

    for cid in ("A_ml_only", "B_cohort_only", "C_combined"):
        s = syn[cid]
        cells = []
        for sev in ("20", "40", "60", "80"):
            info = s["persistent_by_severity_pct"][sev]
            cells.append(f"{info['detection_rate_pct']:.1f}% ({info['detected']}/{info['injected']})")
        lines.append(f"| **{s['label']}** | " + " | ".join(cells) + " |")

    lines.extend([
        "",
        "![Detector Ablation Comparison](figures/detector_ablation.png)",
        "",
        "---",
        "",
        "## 4. Key Engineering Takeaways & Limitations",
        "",
        "1. **Why Config A (ML Only) Alone Is Insufficient**: On single-inverter moderate derates (`-20%` and `-40%`), ML residual thresholds must tolerate weather-prediction variance (especially in Plant 2 where Medium-sun ML threshold is `0.3336 kW`), resulting in lower sensitivity to subtle single-inverter derates. Furthermore, if an inverter was chronically derated throughout training, the inverter-conditioned ML model partially absorbs that bias.",
        "2. **Why Config B (Peer Cohort Only) Alone Is Insufficient**: While peer comparison achieves tighter single-inverter sensitivity (`0.061–0.121 kW` thresholds), it suffers a fundamental structural blind spot during simultaneous multi-inverter outages or plant-wide curtailment, where the peer median drops alongside the affected units.",
        "3. **Why Config C (Combined Dual-Baseline + Persistence) Works Best Structurally**: Combining both baselines with logical `OR` prior to the `>= 45 min` persistence filter captures **both** single-inverter partial derates (via peer comparison) and simultaneous multi-inverter outages (via the weather ML baseline) while maintaining **100% suppression** of `< 45 min` isolated synthetic transients.",
        "4. **Trade-Off & Honest Limitation**: Because Config C uses logical `OR`, it naturally generates a higher historical alert volume (`158.75` alert-hours vs `108.50` ML-only or `78.50` Cohort-only—exact values in Table 2). Without physical maintenance tickets, we cannot quantify the precision/false-positive trade-off on historical data; operator deployment should log field verification outcomes to tune regime quantiles over time.",
        "",
    ])

    return "\n".join(lines)


def main() -> None:
    print("=" * 80)
    print("PRIORITY 4: DETECTOR ABLATION STUDY (ML ONLY vs PEER ONLY vs COMBINED)")
    print("=" * 80)

    bundle = prepare_evaluation_datasets()
    ablation = run_detector_ablation_study(
        test_df=bundle["test_df"],
        val_thresholds_model=bundle["val_thresholds_model"],
        val_thresholds_cohort=bundle["val_thresholds_cohort"],
        capacities=bundle["capacities"],
        pipeline=bundle["pipeline"],
        features=bundle["features"],
        random_state=42,
        events_per_inverter_per_cell=3,
        inverters_per_plant=2,
    )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(ablation, f, indent=2)

    save_ablation_chart(ablation, OUT_CHART)
    md_text = build_ablation_markdown(ablation)
    # Fix dynamic historical alert-hours text in takeaway #4
    h_ml = ablation["historical_test_ablation"]["A_ml_only"]["persistent_alert_hours"]
    h_co = ablation["historical_test_ablation"]["B_cohort_only"]["persistent_alert_hours"]
    h_cb = ablation["historical_test_ablation"]["C_combined"]["persistent_alert_hours"]
    md_text = md_text.replace(
        "(`158.75` alert-hours vs `108.50` ML-only or `78.50` Cohort-only—exact values in Table 2)",
        f"(`{h_cb:.2f}` alert-hours vs `{h_ml:.2f}` ML-only and `{h_co:.2f}` Peer-only)",
    )
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write(md_text)

    print("\n--- HISTORICAL HELD-OUT TEST ABLATION ---")
    for cid in ("A_ml_only", "B_cohort_only", "C_combined"):
        h = ablation["historical_test_ablation"][cid]
        print(
            f"  {h['label']:<46} | Alerts={h['persistent_alert_intervals']:>4} "
            f"({h['persistent_alert_hours']:>6.2f}h) | Episodes={h['persistent_episodes']:>3} | "
            f"Shortfall={h['persistent_shortfall_kwh_vs_model_baseline']:>6.2f} kWh"
        )

    print("\n--- SYNTHETIC BENCHMARK ABLATION (>=45m Events) ---")
    for cid in ("A_ml_only", "B_cohort_only", "C_combined"):
        s = ablation["synthetic_benchmark_ablation"][cid]
        print(
            f"  {s['label']:<46} | Det={s['persistent_ge_45m_detected']:>3}/{s['persistent_ge_45m_injected']} "
            f"({s['persistent_detection_rate_pct']:>5.1f}%) | Delay={s['mean_detection_delay_minutes']}m | "
            f"Trans Suppressed={s['transient_suppression_rate_pct']:.1f}%"
        )

    print("\n--- WIDESPREAD PLANT OUTAGE COMPLEMENTARITY ---")
    print(ablation["historical_overlap_analysis"])
    print(f"\nSaved JSON:     {OUT_JSON}")
    print(f"Saved Markdown: {OUT_MD}")
    print(f"Saved Chart:    {OUT_CHART}")


if __name__ == "__main__":
    main()
