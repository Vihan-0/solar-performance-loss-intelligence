"""
Generate verified ML Value, Baseline Comparison & Feature Ablation Evidence Artifact + Figure.
Outputs:
- reports/ml_value_evidence.json
- reports/figures/ml_value_baseline_comparison.png
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.ml_value_analysis import ML_VALUE_JSON_PATH, run_all_ml_value_analyses


def generate_ml_value_figure(payload: dict, out_path: Path) -> None:
    """Generates a clean 3-panel publication figure comparing baselines vs ML across all 3 tiers."""
    plt.rcParams.update(
        {
            "figure.facecolor": "#0B1114",
            "axes.facecolor": "#141E24",
            "axes.edgecolor": "#23333E",
            "axes.labelcolor": "#E2E8F0",
            "text.color": "#F8FAFC",
            "xtick.color": "#CBD5E1",
            "ytick.color": "#CBD5E1",
            "grid.color": "#23333E",
            "grid.alpha": 0.65,
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=180)

    # Panel 1: Phase I Utility-Scale Held-Out Test MAE (kW)
    p1 = payload["phase1_utility"]
    p1_labels = ["Dummy\nMean", "Linear\nIrradiance", "Ridge\n(10 feat)", "HistGB\n(10 feat)", "RandomForest\n★ (Val-Sel)"]
    p1_keys = [
        "Dummy (Mean Baseline)",
        "Simple Linear (Irradiance Only)",
        "Ridge Regression",
        "HistGradientBoosting",
        "Random Forest",
    ]
    p1_vals = [p1["test_metrics"][k]["mae"] for k in p1_keys]
    p1_colors = ["#64748B", "#F59E0B", "#38BDF8", "#818CF8", "#10B981"]
    bars1 = axes[0].bar(p1_labels, p1_vals, color=p1_colors, width=0.58)
    axes[0].set_title("Phase I Utility (44 Inverters)\nHeld-Out Test MAE (kW) ↓", fontsize=11, fontweight="bold", pad=10)
    axes[0].set_ylabel("Test MAE (kW, lower is better)")
    axes[0].grid(axis="y", linestyle="--")
    axes[0].set_ylim(0, max(p1_vals) * 1.22)
    for b, v in zip(bars1, p1_vals):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.4f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    # Panel 2: Residential Historical ERA5 (Time-of-Day vs Val-Selected ML vs Ridge)
    rh = payload["residential_historical_era5"]["per_plant_value"]
    homes = ["HOME_001\n(5 kWp)", "HOME_002\n(3 kWp)", "HOME_003\n(3 kWp)"]
    h_keys = ["HOME_001", "HOME_002", "HOME_003"]
    tod_vals = [rh[h]["baseline_test_metrics"]["mae_kwh"] for h in h_keys]
    sel_vals = [rh[h]["selected_test_metrics"]["mae_kwh"] for h in h_keys]
    ridge_vals = [rh[h]["ridge_oct_mae_kwh"] for h in h_keys]
    x = np.arange(len(homes))
    w = 0.26
    b2a = axes[1].bar(x - w, tod_vals, width=w, label="Time-of-Day Baseline", color="#64748B")
    b2b = axes[1].bar(x, sel_vals, width=w, label="Val-Selected ERA5 ML", color="#10B981")
    b2c = axes[1].bar(x + w, ridge_vals, width=w, label="Ridge ERA5 (Simpler)", color="#38BDF8")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(homes)
    axes[1].set_title("Phase III Residential ERA5 (Diagnostic)\nOct Held-Out Hourly MAE (kWh) ↓", fontsize=11, fontweight="bold", pad=10)
    axes[1].set_ylabel("Hourly MAE (kWh, lower is better)")
    axes[1].grid(axis="y", linestyle="--")
    axes[1].set_ylim(0, max(tod_vals) * 1.28)
    axes[1].legend(fontsize=8, frameon=False, loc="upper right")
    for bars in (b2a, b2b, b2c):
        for b in bars:
            v = b.get_height()
            axes[1].text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)

    # Panel 3: Day-Ahead ECMWF IFS vs Time-of-Day vs Matched ERA5 Reference (Identical :30 IST Intervals)
    da = payload["residential_day_ahead_ecmwf"]["per_plant_value"]
    da_tod = [da[h]["time_of_day_test_metrics"]["mae_kwh"] for h in h_keys]
    da_ifs = [da[h]["day_ahead_test_metrics"]["mae_kwh"] for h in h_keys]
    da_era = [da[h]["matched_era5_test_metrics"]["mae_kwh"] for h in h_keys]
    b3a = axes[2].bar(x - w, da_tod, width=w, label="Time-of-Day Baseline", color="#64748B")
    b3b = axes[2].bar(x, da_ifs, width=w, label="Day-Ahead ECMWF IFS", color="#818CF8")
    b3c = axes[2].bar(x + w, da_era, width=w, label="Matched ERA5 Ref (Retro)", color="#F59E0B")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(homes)
    axes[2].set_title("Day-Ahead ECMWF IFS vs Matched ERA5\nIdentical Oct (:30 IST) Hourly MAE ↓", fontsize=11, fontweight="bold", pad=10)
    axes[2].set_ylabel("Hourly MAE (kWh, lower is better)")
    axes[2].grid(axis="y", linestyle="--")
    axes[2].set_ylim(0, max(da_tod) * 1.28)
    axes[2].legend(fontsize=8, frameon=False, loc="upper right")
    for bars in (b3a, b3b, b3c):
        for b in bars:
            v = b.get_height()
            axes[2].text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)

    fig.suptitle(
        "Empirical ML Value Across All Three Tiers: Baselines vs. Weather-Conditioned ML vs. Retrospective Reference",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    payload = run_all_ml_value_analyses(ML_VALUE_JSON_PATH)
    fig_path = REPO_ROOT / "reports" / "figures" / "ml_value_baseline_comparison.png"
    generate_ml_value_figure(payload, fig_path)

    p1 = payload["phase1_utility"]
    print("=== PHASE I UTILITY ML VALUE ===")
    for k in p1["model_order"]:
        tm = p1["test_metrics"][k]
        print(f"  {k:34s} | Test MAE={tm['mae']:.4f} kW | RMSE={tm['rmse']:.4f} | R2={tm['r2']:.4f} | WAPE={tm['wape_pct']:.2f}%")
    print("  RF vs Dummy:", p1["incremental_value"]["rf_vs_dummy_test"]["verdict"])
    print("  RF vs Simple Linear Irradiance:", p1["incremental_value"]["rf_vs_linear_irradiance_test"]["verdict"])
    print("  Feature Ablation (Phase I):")
    for lbl, r in p1["feature_information_ablation"].items():
        print(f"    {lbl:64s} | Val MAE={r['val_metrics']['mae']:.4f} | Test MAE={r['test_metrics']['mae']:.4f} | R2={r['test_metrics']['r2']:.4f}")

    print("\n=== RESIDENTIAL HISTORICAL ERA5 FEATURE ABLATION ===")
    for pid, grp in payload["residential_historical_era5"]["feature_information_ablation"].items():
        print(f"  {pid}:")
        for gname, gm in grp.items():
            print(f"    {gname:52s} | {gm['val_selected_estimator']:12s} | Test hMAE={gm['test_mae_kwh']:.4f} | R2={gm['test_r2']:.4f}")

    print("\n=== DAY-AHEAD ECMWF IFS FEATURE ABLATION ===")
    for pid, grp in payload["residential_day_ahead_ecmwf"]["feature_information_ablation"].items():
        print(f"  {pid}:")
        for gname, gm in grp.items():
            print(f"    {gname:56s} | {gm['val_selected_estimator']:12s} | Test hMAE={gm['test_mae_kwh']:.4f} | R2={gm['test_r2']:.4f} | dMAE={gm['test_daily_mae_kwh']:.2f}")

    print(f"\nSaved JSON: {ML_VALUE_JSON_PATH}")
    print(f"Saved Figure: {fig_path}")


if __name__ == "__main__":
    main()
