"""
Priority 4: Detector Ablation Study Module
Project: Adaptive Solar Performance & Loss Intelligence

Cleanly separates and evaluates the three detector configurations on identical
historical held-out test data and identical controlled synthetic scenarios:

- Config A (ML Residual Only + Persistence):
    cand_model = (res_model > thresh_model), min_consecutive = 3 (>=45 min)
- Config B (Capacity-Normalized Peer Cohort Only + Persistence):
    cand_cohort = (res_cohort > thresh_cohort), min_consecutive = 3 (>=45 min)
- Config C (Combined Dual-Baseline + Persistence — Production Architecture):
    cand_combined = (cand_model | cand_cohort), min_consecutive = 3 (>=45 min)

Methodological Safeguards:
- Historical comparisons report candidate alert volume, episode counts, and
  estimated potential shortfall — NEVER claiming higher real-world accuracy
  without ground-truth maintenance labels.
- Synthetic comparisons evaluate identical injected events (fixed seed & windows)
  across all three configurations.
"""

from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd

from src.detect import apply_persistence_filter
from src.loss import aggregate_plant_loss_summary
from src.synthetic_benchmark import (
    DEFAULT_DURATIONS_MIN,
    DEFAULT_SEVERITIES_PCT,
    run_synthetic_benchmark_suite,
    select_representative_inverters,
)

ABLATION_CONFIGS = [
    ("A_ml_only", "Config A: ML Residual Only (+ Persistence)", "ml_only"),
    ("B_cohort_only", "Config B: Peer Cohort Only (+ Persistence)", "cohort_only"),
    ("C_combined", "Config C: Combined ML + Peer (+ Persistence)", "combined"),
]


def count_persistent_episodes(
    df: pd.DataFrame,
    flag_col: str,
    max_interval_minutes: float = 15.0,
) -> int:
    """
    Counts distinct contiguous persistent episodes across all inverters
    (breaking episodes on False or timestamp gaps > max_interval_minutes).
    """
    episodes = 0
    for _, grp in df.groupby(["PLANT_ID", "SOURCE_KEY"], observed=True):
        sub = grp.sort_values("TIMESTAMP")
        flags = sub[flag_col].astype(bool).values
        ts = sub["TIMESTAMP"].values
        in_ep = False
        for i in range(len(sub)):
            if i > 0:
                dt = (ts[i] - ts[i - 1]) / np.timedelta64(1, "m")
                if dt > max_interval_minutes + 1e-3:
                    in_ep = False
            if flags[i]:
                if not in_ep:
                    episodes += 1
                    in_ep = True
            else:
                in_ep = False
    return int(episodes)


def run_detector_ablation_study(
    test_df: pd.DataFrame,
    val_thresholds_model: Dict[Tuple[int, str], float],
    val_thresholds_cohort: Dict[Tuple[int, str], float],
    capacities: Dict[Tuple[int, str], float],
    pipeline: Any,
    features: List[str],
    random_state: int = 42,
    events_per_inverter_per_cell: int = 3,
    inverters_per_plant: int = 2,
) -> Dict[str, Any]:
    """
    Executes the full 3-configuration detector ablation on identical historical
    held-out test data and identical synthetic injected scenarios.
    """
    eval_df = test_df.copy(deep=True)
    eval_df["cand_model"] = eval_df["res_model"] > eval_df["thresh_model"]
    eval_df["cand_cohort"] = eval_df["res_cohort"] > eval_df["thresh_cohort"]
    eval_df["cand_combined"] = eval_df["cand_model"] | eval_df["cand_cohort"]

    eval_df["pers_ml_only"] = apply_persistence_filter(eval_df, "cand_model", min_consecutive=3)
    eval_df["pers_cohort_only"] = apply_persistence_filter(eval_df, "cand_cohort", min_consecutive=3)
    eval_df["pers_combined"] = apply_persistence_filter(eval_df, "cand_combined", min_consecutive=3)

    # 1. Historical held-out test comparison
    flag_col_map = {
        "ml_only": "pers_ml_only",
        "cohort_only": "pers_cohort_only",
        "combined": "pers_combined",
    }
    raw_cand_map = {
        "ml_only": "cand_model",
        "cohort_only": "cand_cohort",
        "combined": "cand_combined",
    }

    historical_results: Dict[str, Any] = {}
    for cfg_id, label, mode in ABLATION_CONFIGS:
        fcol = flag_col_map[mode]
        ccol = raw_cand_map[mode]
        plant_sum_model_ref = aggregate_plant_loss_summary(
            eval_df,
            expected_col="expected_model",
            actual_col="AC_POWER_KW",
            persistent_flag_col=fcol,
        )
        # Also compute cohort-baseline shortfall for transparency
        plant_sum_cohort_ref = aggregate_plant_loss_summary(
            eval_df,
            expected_col="expected_cohort",
            actual_col="AC_POWER_KW",
            persistent_flag_col=fcol,
        )
        affected_inverters = int(
            eval_df.groupby(["PLANT_ID", "SOURCE_KEY"], observed=True)[fcol].any().sum()
        )
        pers_intervals = int(eval_df[fcol].sum())
        raw_cand_intervals = int(eval_df[ccol].sum())
        episodes = count_persistent_episodes(eval_df, fcol)

        by_plant = {}
        for _, prow in plant_sum_model_ref.iterrows():
            pid = str(prow["PLANT_ID"])
            by_plant[pid] = {
                "persistent_intervals": int(prow["persistent_anomaly_intervals"]),
                "persistent_alert_hours": float(prow["persistent_anomaly_hours"]),
                "persistent_shortfall_kwh_vs_model": float(prow["persistent_shortfall_kwh"]),
                "loss_percentage_vs_model": float(prow["loss_percentage"]),
            }

        historical_results[cfg_id] = {
            "label": label,
            "mode": mode,
            "raw_candidate_intervals_pre_persistence": raw_cand_intervals,
            "persistent_alert_intervals": pers_intervals,
            "persistent_alert_hours": round(pers_intervals * 0.25, 2),
            "persistent_episodes": episodes,
            "affected_inverters_of_44": affected_inverters,
            "persistent_shortfall_kwh_vs_model_baseline": round(
                float(plant_sum_model_ref["persistent_shortfall_kwh"].sum()), 2
            ),
            "persistent_shortfall_kwh_vs_cohort_baseline": round(
                float(plant_sum_cohort_ref["persistent_shortfall_kwh"].sum()), 2
            ),
            "by_plant": by_plant,
        }

    # Venn / complementarity analysis on historical persistent intervals
    p_ml = eval_df["pers_ml_only"].astype(bool)
    p_co = eval_df["pers_cohort_only"].astype(bool)
    p_cb = eval_df["pers_combined"].astype(bool)
    pos_res_model = np.maximum(0.0, eval_df["expected_model"] - eval_df["AC_POWER_KW"]) * 0.25

    # Check simultaneous plant-wide dropouts where >= 50% of plant inverters produce <= 50W under IRRADIATION > 0.3
    eval_df["is_high_sun_zero"] = (eval_df["IRRADIATION"] > 0.3) & (eval_df["AC_POWER_KW"] <= 0.050)
    plant_zero_share = eval_df.groupby(["PLANT_ID", "TIMESTAMP"], observed=True)["is_high_sun_zero"].transform("mean")
    widespread_outage_mask = eval_df["is_high_sun_zero"] & (plant_zero_share >= 0.50)

    overlap_analysis = {
        "ml_only_exclusive_intervals": int((p_ml & ~p_co).sum()),
        "cohort_only_exclusive_intervals": int((p_co & ~p_ml).sum()),
        "both_ml_and_cohort_intervals": int((p_ml & p_co).sum()),
        "combined_synergy_extra_intervals": int((p_cb & ~p_ml & ~p_co).sum()),
        "ml_only_exclusive_shortfall_kwh": round(float(pos_res_model[p_ml & ~p_co].sum()), 2),
        "cohort_only_exclusive_shortfall_kwh": round(float(pos_res_model[p_co & ~p_ml].sum()), 2),
        "both_shortfall_kwh": round(float(pos_res_model[p_ml & p_co].sum()), 2),
        "combined_synergy_extra_shortfall_kwh": round(float(pos_res_model[p_cb & ~p_ml & ~p_co].sum()), 2),
        "widespread_plant_outage_intervals_ge_50pct": int(widespread_outage_mask.sum()),
        "widespread_outage_flagged_by_ml": int((widespread_outage_mask & p_ml).sum()),
        "widespread_outage_flagged_by_cohort": int((widespread_outage_mask & p_co).sum()),
        "widespread_outage_flagged_by_combined": int((widespread_outage_mask & p_cb).sum()),
    }

    # 2. Identical Synthetic Injected Scenarios across A, B, C
    rep_inverters = select_representative_inverters(eval_df, per_plant=inverters_per_plant)
    synthetic_results: Dict[str, Any] = {}

    for cfg_id, label, mode in ABLATION_CONFIGS:
        ev_df, syn_sum = run_synthetic_benchmark_suite(
            test_df=eval_df,
            val_thresholds_model=val_thresholds_model,
            val_thresholds_cohort=val_thresholds_cohort,
            capacities=capacities,
            pipeline=pipeline,
            features=features,
            severities_pct=DEFAULT_SEVERITIES_PCT,
            durations_min=DEFAULT_DURATIONS_MIN,
            events_per_inverter_per_cell=events_per_inverter_per_cell,
            inverters_per_plant=inverters_per_plant,
            random_state=random_state,
            min_consecutive=3,
            detector_mode=mode,
            representative_inverters=rep_inverters,
        )
        pers_ev = ev_df[ev_df["duration_minutes"] >= 45]
        by_sev = {}
        for s in DEFAULT_SEVERITIES_PCT:
            s_sub = pers_ev[pers_ev["reduction_pct"] == float(s)]
            n_s = int(len(s_sub))
            n_d = int(s_sub["event_detected"].sum())
            d_del = s_sub.loc[s_sub["event_detected"], "detection_delay_minutes"].dropna()
            by_sev[str(s)] = {
                "injected": n_s,
                "detected": n_d,
                "detection_rate_pct": round(n_d / n_s * 100.0, 2) if n_s else 0.0,
                "mean_delay_minutes": round(float(d_del.mean()), 2) if len(d_del) else None,
            }

        ov = syn_sum["overall_synthetic_summary"]
        synthetic_results[cfg_id] = {
            "label": label,
            "mode": mode,
            "total_injected_events": ov["total_injected_events"],
            "transient_lt_45m_suppressed": ov["transient_lt_45m_suppressed"],
            "transient_lt_45m_injected": ov["transient_lt_45m_injected"],
            "transient_suppression_rate_pct": ov["transient_suppression_rate_pct"],
            "persistent_ge_45m_detected": ov["persistent_ge_45m_detected"],
            "persistent_ge_45m_injected": ov["persistent_ge_45m_injected"],
            "persistent_detection_rate_pct": ov["persistent_detection_rate_pct"],
            "mean_detection_delay_minutes": ov["mean_detection_delay_minutes_ge_45m"],
            "mean_trigger_timestamp_lag_minutes": ov["mean_trigger_timestamp_lag_minutes_ge_45m"],
            "total_flagged_shortfall_kwh": round(float(pers_ev["flagged_shortfall_kwh"].sum()), 3),
            "persistent_by_severity_pct": by_sev,
        }

    return {
        "study_label": "Detector Ablation Study (Clean Separation Without Altering Underlying Detection Logic)",
        "feasible": True,
        "random_state": int(random_state),
        "representative_inverters": [
            {"plant_id": int(pid), "source_key": str(skey)} for pid, skey in rep_inverters
        ],
        "historical_test_ablation": historical_results,
        "historical_overlap_analysis": overlap_analysis,
        "synthetic_benchmark_ablation": synthetic_results,
        "scientific_caution": (
            "Differences in historical alert counts and shortfall across Configurations A, B, and C "
            "reflect detector coverage and structural complementarity, NOT proven superiority in "
            "real-world fault-detection accuracy, because historical ground-truth fault labels do not exist."
        ),
    }


def save_ablation_chart(ablation: Dict[str, Any], output_path: Path | str) -> Path:
    """Saves a 2-panel dark-theme chart summarizing historical and synthetic ablation results."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cfg_ids = ["A_ml_only", "B_cohort_only", "C_combined"]
    labels = ["Config A\nML Only", "Config B\nPeer Cohort Only", "Config C\nCombined (ML | Peer)"]
    colors = ["#38bdf8", "#a78bfa", "#10b981"]

    hist = ablation["historical_test_ablation"]
    syn = ablation["synthetic_benchmark_ablation"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9), dpi=180)
    fig.patch.set_facecolor("#0b1114")

    for ax in (ax1, ax2):
        ax.set_facecolor("#111b20")
        ax.grid(axis="y", color="#334155", linestyle=":", linewidth=0.7, alpha=0.6)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("bottom", "left"):
            ax.spines[sp].set_color("#334155")
        ax.tick_params(colors="#cbd5e1", labelsize=9)

    # Panel 1: Historical Persistent Shortfall (kWh) & Alert-Hours
    x = np.arange(len(cfg_ids))
    shortfalls = [hist[c]["persistent_shortfall_kwh_vs_model_baseline"] for c in cfg_ids]
    hours = [hist[c]["persistent_alert_hours"] for c in cfg_ids]
    bars = ax1.bar(x, shortfalls, width=0.52, color=colors)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, color="#f1f5f9")
    ax1.set_ylabel("Historical Persistent Shortfall (kWh, Model Ref)", color="#cbd5e1")
    ax1.set_title("Historical Held-Out Test: Shortfall & Alert-Hours", color="#ffffff", fontweight="bold", fontsize=10.5)
    ax1.set_ylim(0, max(shortfalls) * 1.28)
    for bar, sf, hr in zip(bars, shortfalls, hours):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            sf + max(shortfalls) * 0.03,
            f"{sf:.2f} kWh\n({hr:.1f} alert-hrs)",
            ha="center",
            va="bottom",
            color="#e2e8f0",
            fontsize=8.5,
            fontweight="bold",
        )

    # Panel 2: Synthetic Persistent (>=45m) Detection Rate by Severity
    sevs = [str(s) for s in DEFAULT_SEVERITIES_PCT]
    x_s = np.arange(len(sevs))
    w = 0.25
    for idx, (cid, col, short_lbl) in enumerate(
        zip(cfg_ids, colors, ["Config A: ML Only", "Config B: Peer Only", "Config C: Combined"])
    ):
        rates = [syn[cid]["persistent_by_severity_pct"][s]["detection_rate_pct"] for s in sevs]
        b = ax2.bar(x_s + (idx - 1) * w, rates, width=w, color=col, label=short_lbl)
        for bar, r in zip(b, rates):
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                r + 2.0,
                f"{r:.0f}%",
                ha="center",
                va="bottom",
                color="#e2e8f0",
                fontsize=7.5,
            )

    ax2.set_xticks(x_s)
    ax2.set_xticklabels([f"-{s}%" for s in sevs], color="#f1f5f9")
    ax2.set_xlabel("Injected Power Reduction Severity (Duration ≥ 45 min)", color="#cbd5e1")
    ax2.set_ylabel("Synthetic Event Detection Rate (%)", color="#cbd5e1")
    ax2.set_title("Synthetic Benchmark (≥45m): Sensitivity by Severity", color="#ffffff", fontweight="bold", fontsize=10.5)
    ax2.set_ylim(0, 118)
    ax2.legend(facecolor="#111b20", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.3, loc="lower right")

    fig.suptitle(
        "Detector Ablation Study: ML Residual vs. Peer Cohort vs. Combined Dual-Baseline",
        color="#ffffff",
        fontsize=12.8,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0.0, 0.02, 1.0, 0.93])
    fig.savefig(out_path, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path
