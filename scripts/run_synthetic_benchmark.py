"""
Priority 3: Synthetic Anomaly Benchmark Execution Script
Project: Adaptive Solar Performance & Loss Intelligence

Runs the repeatable Severity (20/40/60/80%) x Duration (15/30/45/60/90 min)
synthetic benchmark on isolated in-memory copies of held-out test data and saves:
- reports/synthetic_benchmark/event_results.csv
- reports/synthetic_benchmark/summary.json
- reports/synthetic_benchmark/sensitivity_heatmap.png
- reports/figures/synthetic_sensitivity_heatmap.png (copy for unified figure gallery)
"""

import json
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.dashboard_data import prepare_evaluation_datasets
from src.synthetic_benchmark import (
    DEFAULT_DURATIONS_MIN,
    DEFAULT_SEVERITIES_PCT,
    run_synthetic_benchmark_suite,
    save_sensitivity_heatmap,
)

OUT_DIR = REPO_ROOT / "reports" / "synthetic_benchmark"
FIGURES_DIR = REPO_ROOT / "reports" / "figures"


def main() -> None:
    print("=" * 80)
    print("PRIORITY 3: ROBUST SYNTHETIC ANOMALY BENCHMARK SUITE")
    print("=" * 80)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    bundle = prepare_evaluation_datasets()
    events_df, summary = run_synthetic_benchmark_suite(
        test_df=bundle["test_df"],
        val_thresholds_model=bundle["val_thresholds_model"],
        val_thresholds_cohort=bundle["val_thresholds_cohort"],
        capacities=bundle["capacities"],
        pipeline=bundle["pipeline"],
        features=bundle["features"],
        severities_pct=DEFAULT_SEVERITIES_PCT,
        durations_min=DEFAULT_DURATIONS_MIN,
        events_per_inverter_per_cell=3,
        inverters_per_plant=2,
        random_state=42,
        min_consecutive=3,
        detector_mode="combined",
    )

    csv_path = OUT_DIR / "event_results.csv"
    json_path = OUT_DIR / "summary.json"
    heatmap_path = OUT_DIR / "sensitivity_heatmap.png"
    gallery_heatmap_path = FIGURES_DIR / "synthetic_sensitivity_heatmap.png"

    events_df.to_csv(csv_path, index=False)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    save_sensitivity_heatmap(summary, heatmap_path)
    shutil.copy2(heatmap_path, gallery_heatmap_path)

    ov = summary["overall_synthetic_summary"]
    unmod = summary["unmodified_historical_alert_frequency"]

    print(f"Representative Inverters: {summary['representative_inverters']}")
    print(f"Total Injected Events:    {ov['total_injected_events']}")
    print(
        f"Transient (<45m):         {ov['transient_lt_45m_suppressed']}/{ov['transient_lt_45m_injected']} "
        f"suppressed ({ov['transient_suppression_rate_pct']:.1f}%)"
    )
    print(
        f"Persistent (>=45m):       {ov['persistent_ge_45m_detected']}/{ov['persistent_ge_45m_injected']} "
        f"detected ({ov['persistent_detection_rate_pct']:.1f}%)"
    )
    print(
        f"Mean Detection Delay:     {ov['mean_detection_delay_minutes_ge_45m']} min "
        f"(timestamp lag: {ov['mean_trigger_timestamp_lag_minutes_ge_45m']} min)"
    )
    print(
        f"Unmodified Alert Rate:    {unmod['fleet_persistent_alert_intervals']}/{unmod['fleet_daylight_intervals']} "
        f"intervals ({unmod['fleet_alert_rate_pct_of_daylight']:.2f}% of daylight; "
        f"{unmod['fleet_persistent_alert_hours']} alert-hours)"
    )

    print("\nSeverity x Duration Detection Rate Matrix (%):")
    header = f"{'Severity':<10} | " + " | ".join(f"{d:>7}m" for d in DEFAULT_DURATIONS_MIN)
    print(header)
    print("-" * len(header))
    cell_map = {(c["severity_pct"], c["duration_minutes"]): c for c in summary["grid_matrix"]}
    for s in DEFAULT_SEVERITIES_PCT:
        vals = [f"{cell_map[(s, d)]['detection_rate_pct']:6.1f}%" for d in DEFAULT_DURATIONS_MIN]
        print(f"-{s:<8}% | " + " | ".join(vals))

    print(f"\nSaved CSV:     {csv_path}")
    print(f"Saved JSON:    {json_path}")
    print(f"Saved Heatmap: {heatmap_path}")


if __name__ == "__main__":
    main()
