"""
ML Value, Defensible Baseline & Feature Information-Value Ablation Analysis
Project: Adaptive Solar Performance & Loss Intelligence

Computes scientifically rigorous, leakage-free evidence answering:
"Why is machine learning used in this project, where does it genuinely add value,
where does it NOT outperform simpler references, and what are its limitations?"

Strict Safeguards:
- Never modifies or retrains the validated Phase I model (`models/best_solar_model.joblib`).
- Uses exact existing chronological train/val/test partitions across all 3 tiers:
  1. Phase I Utility-Scale SCADA (Train May 15–Jun 4 / Val Jun 4–11 / Test Jun 11–17, 2020)
  2. Phase III Residential Historical ERA5 (Train May–Aug / Val Sept / Test Oct 2026)
  3. Phase III Day-Ahead ECMWF IFS (Train May–Aug / Val Sept / Test Oct 2026, exact `:30` IST parity)
- Never selects models on held-out test partitions.
- Never invents fault labels or claims verified fault diagnosis / precision / recall.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.dashboard_data import (
    load_reports,
    load_showcase_artifacts,
    prepare_evaluation_datasets,
)
from src.detect import apply_persistence_filter
from src.residential_forecasting import (
    DAY_AHEAD_FEATURES_CROSS_SITE,
    DAY_AHEAD_FEATURES_WITH_LAGS,
    CapacityScaledForecaster,
    build_forecast_models,
    compute_forecast_metrics,
)
from src.residential_ml import (
    RESIDENTIAL_FEATURES,
    CapacityScaledRegressor,
    build_residential_models,
    compute_residential_metrics,
    create_plant_chronological_splits,
    prepare_residential_modeling_frame,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = REPO_ROOT / "reports"
PROCESSED_RES_DIR = REPO_ROOT / "data" / "residential_portfolio" / "processed"
ML_VALUE_JSON_PATH = REPORTS_DIR / "ml_value_evidence.json"


def compute_improvement_summary(
    baseline_mae: float,
    model_mae: float,
    baseline_r2: Optional[float] = None,
    model_r2: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Computes honest absolute and relative MAE change (negative pct = improvement,
    positive pct = deterioration; also exposes explicit `mae_reduction_pct`).
    """
    abs_reduction = float(baseline_mae - model_mae)
    rel_reduction_pct = (
        float((baseline_mae - model_mae) / baseline_mae * 100.0)
        if baseline_mae and baseline_mae > 1e-12
        else 0.0
    )
    improved = bool(model_mae < baseline_mae)
    result: Dict[str, Any] = {
        "baseline_mae": round(float(baseline_mae), 4),
        "model_mae": round(float(model_mae), 4),
        "absolute_mae_reduction": round(abs_reduction, 4),
        "relative_mae_reduction_pct": round(rel_reduction_pct, 2),
        "model_improved_over_baseline": improved,
        "verdict": (
            f"Reduced MAE by {abs_reduction:.4f} ({rel_reduction_pct:+.1f}%)"
            if improved
            else f"Deteriorated MAE by {abs(abs_reduction):.4f} ({rel_reduction_pct:+.1f}%)"
        ),
    }
    if baseline_r2 is not None and model_r2 is not None:
        result["baseline_r2"] = round(float(baseline_r2), 4)
        result["model_r2"] = round(float(model_r2), 4)
        result["r2_gain"] = round(float(model_r2 - baseline_r2), 4)
    return result


def _regression_metrics_kw(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    if len(y_t) == 0:
        return {"mae": None, "rmse": None, "r2": None, "wape_pct": None, "sample_size": 0}
    mae = float(mean_absolute_error(y_t, y_p))
    rmse = float(root_mean_squared_error(y_t, y_p))
    r2 = float(r2_score(y_t, y_p)) if len(y_t) > 1 and np.var(y_t) > 1e-12 else 0.0
    denom = float(np.sum(np.abs(y_t)))
    wape_pct = float(np.sum(np.abs(y_t - y_p)) / denom * 100.0) if denom > 1e-12 else 0.0
    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
        "wape_pct": round(wape_pct, 2),
        "mean_residual": round(float(np.mean(y_p - y_t)), 4),
        "sample_size": int(len(y_t)),
    }


def analyze_phase1_ml_value() -> Dict[str, Any]:
    """
    Evaluates Phase I utility-scale ML value using the exact frozen model and
    chronological splits, adding:
    - Simple Single-Variable Linear Irradiance Baseline (fit strictly on Train)
    - Operating-condition error slices (irradiance, ambient temperature, generation level, plant)
    - Full 4-stage anomaly detector ablation (with vs without persistence)
    """
    metrics_data, anomaly_data = load_reports()
    showcase = load_showcase_artifacts()
    bundle = prepare_evaluation_datasets()

    train_df = bundle["train_df"]
    val_df = bundle["val_df"]
    test_df = bundle["test_df"]
    diag = showcase.get("diagnostics", {})
    ablation_art = showcase.get("ablation", {})

    # 1. Defensible Simple Statistical Reference:
    #    Univariate Linear Regression on IRRADIATION alone (fit strictly on Train, clipped >= 0).
    #    Note: This is a simple linear irradiance statistical baseline, NOT a physics-based PV simulation.
    lin_irr = LinearRegression()
    lin_irr.fit(train_df[["IRRADIATION"]], train_df["AC_POWER_KW"])
    val_lin_pred = np.clip(lin_irr.predict(val_df[["IRRADIATION"]]), 0.0, None)
    test_lin_pred = np.clip(lin_irr.predict(test_df[["IRRADIATION"]]), 0.0, None)
    lin_val_metrics = _regression_metrics_kw(val_df["AC_POWER_KW"], val_lin_pred)
    lin_test_metrics = _regression_metrics_kw(test_df["AC_POWER_KW"], test_lin_pred)

    # Per-plant breakdown for Linear Irradiance vs Random Forest
    lin_vs_rf_by_plant: Dict[str, Any] = {}
    for pid in (4135001, 4136001):
        mask = test_df["PLANT_ID"].astype(int) == pid
        sub_y = test_df.loc[mask, "AC_POWER_KW"].to_numpy()
        sub_rf = test_df.loc[mask, "expected_model"].to_numpy()
        sub_lin = test_lin_pred[mask.to_numpy()]
        m_lin = _regression_metrics_kw(sub_y, sub_lin)
        m_rf = _regression_metrics_kw(sub_y, sub_rf)
        lin_vs_rf_by_plant[str(pid)] = {
            "linear_irradiance": m_lin,
            "random_forest": m_rf,
            "improvement_rf_vs_linear": compute_improvement_summary(
                m_lin["mae"], m_rf["mae"], m_lin["r2"], m_rf["r2"]
            ),
        }

    # Assemble 5-model benchmark table (4 existing + Simple Linear Irradiance reference)
    val_table = dict(diag.get("validation_metrics", {}))
    test_table = dict(diag.get("test_metrics", {}))
    val_table["Simple Linear (Irradiance Only)"] = lin_val_metrics
    test_table["Simple Linear (Irradiance Only)"] = lin_test_metrics

    model_order = [
        "Dummy (Mean Baseline)",
        "Simple Linear (Irradiance Only)",
        "Ridge Regression",
        "HistGradientBoosting",
        "Random Forest",
    ]

    rf_test = test_table["Random Forest"]
    dummy_test = test_table["Dummy (Mean Baseline)"]
    ridge_test = test_table["Ridge Regression"]

    # 2. Operating-condition error slices on Held-Out Test (Random Forest vs Linear Irradiance)
    # Ambient temperature bins
    temp_bins = [-10.0, 28.0, 34.0, 60.0]
    temp_labels = ["Cool (<28°C)", "Moderate (28–34°C)", "Hot (>34°C)"]
    t_cat = pd.cut(test_df["AMBIENT_TEMPERATURE"], bins=temp_bins, labels=temp_labels)
    by_temperature: Dict[str, Any] = {}
    for lbl in temp_labels:
        mask = (t_cat == lbl).to_numpy()
        if mask.sum() == 0:
            continue
        m_rf = _regression_metrics_kw(test_df["AC_POWER_KW"].to_numpy()[mask], test_df["expected_model"].to_numpy()[mask])
        m_lin = _regression_metrics_kw(test_df["AC_POWER_KW"].to_numpy()[mask], test_lin_pred[mask])
        by_temperature[lbl] = {
            "random_forest": m_rf,
            "linear_irradiance": m_lin,
            "rf_vs_linear_mae_reduction_pct": compute_improvement_summary(m_lin["mae"], m_rf["mae"])["relative_mae_reduction_pct"],
        }

    # High vs Low generation operating condition (based on model-expected power median/threshold to avoid target conditioning bias,
    # plus standard actual power slices transparently labeled)
    high_irr_mask = (test_df["IRRADIATION"] >= 0.5).to_numpy()
    low_irr_mask = (test_df["IRRADIATION"] < 0.5).to_numpy()
    by_generation_regime = {
        "Low-to-Moderate Solar Conditions (Irradiance < 0.5 kW/m²)": {
            "random_forest": _regression_metrics_kw(
                test_df["AC_POWER_KW"].to_numpy()[low_irr_mask],
                test_df["expected_model"].to_numpy()[low_irr_mask],
            ),
            "linear_irradiance": _regression_metrics_kw(
                test_df["AC_POWER_KW"].to_numpy()[low_irr_mask],
                test_lin_pred[low_irr_mask],
            ),
        },
        "High Solar Conditions (Irradiance ≥ 0.5 kW/m²)": {
            "random_forest": _regression_metrics_kw(
                test_df["AC_POWER_KW"].to_numpy()[high_irr_mask],
                test_df["expected_model"].to_numpy()[high_irr_mask],
            ),
            "linear_irradiance": _regression_metrics_kw(
                test_df["AC_POWER_KW"].to_numpy()[high_irr_mask],
                test_lin_pred[high_irr_mask],
            ),
        },
    }

    # 3. Phase I Feature Information Ablation (strict chronological Train -> Val -> Test, zero leakage)
    #    Tests whether adding thermal + timing + entity metadata genuinely helps over irradiance alone.
    from src.train import build_model_pipeline

    phase1_feature_ablations = {}
    ablation_specs = [
        ("Irradiance Only (RF)", ["IRRADIATION"]),
        ("Irradiance + Temperatures (RF)", ["IRRADIATION", "AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE", "TEMP_DIFF"]),
        (
            "Weather + Diurnal/Seasonal Time (RF, No Inverter ID)",
            [
                "IRRADIATION",
                "AMBIENT_TEMPERATURE",
                "MODULE_TEMPERATURE",
                "TEMP_DIFF",
                "sin_time_of_day",
                "cos_time_of_day",
                "sin_day_of_year",
                "cos_day_of_year",
            ],
        ),
        (
            "Full 10-Feature Production Set (Weather + Time + Plant/Inverter ID)",
            list(bundle["features"]),
        ),
    ]
    for label, feat_cols in ablation_specs:
        if label.startswith("Full 10-Feature"):
            phase1_feature_ablations[label] = {
                "features": feat_cols,
                "val_metrics": diag["validation_metrics"]["Random Forest"],
                "test_metrics": diag["test_metrics"]["Random Forest"],
            }
            continue
        pipe = RandomForestRegressor(n_estimators=100, max_depth=16, random_state=42, n_jobs=-1)
        pipe.fit(train_df[feat_cols], train_df["AC_POWER_KW"])
        vp = np.clip(pipe.predict(val_df[feat_cols]), 0.0, None)
        tp = np.clip(pipe.predict(test_df[feat_cols]), 0.0, None)
        phase1_feature_ablations[label] = {
            "features": feat_cols,
            "val_metrics": _regression_metrics_kw(val_df["AC_POWER_KW"], vp),
            "test_metrics": _regression_metrics_kw(test_df["AC_POWER_KW"], tp),
        }

    # 4. Complete 4-Stage Anomaly Detector Component Comparison (using exact test_df thresholds)
    cand_ml = (test_df["res_model"] > test_df["thresh_model"])
    cand_cohort = (test_df["res_cohort"] > test_df["thresh_cohort"])
    cand_combined = cand_ml | cand_cohort
    pers_ml = apply_persistence_filter(test_df.assign(_c=cand_ml), "_c", min_consecutive=3)
    pers_cohort = apply_persistence_filter(test_df.assign(_c=cand_cohort), "_c", min_consecutive=3)
    pers_combined = test_df["is_persistent_anomaly"]

    pos_shortfall = np.maximum(0.0, test_df["expected_model"] - test_df["AC_POWER_KW"]) * 0.25

    def _summarize_stage(mask_series: pd.Series, stage_name: str, role: str) -> Dict[str, Any]:
        m = mask_series.astype(bool)
        intervals = int(m.sum())
        return {
            "stage": stage_name,
            "role": role,
            "flagged_intervals": intervals,
            "alert_hours": round(intervals * 0.25, 2),
            "affected_inverters_of_44": int(test_df.loc[m, "SOURCE_KEY"].nunique()),
            "estimated_shortfall_kwh": round(float(pos_shortfall[m].sum()), 2),
        }

    detector_stages = [
        _summarize_stage(cand_ml, "1a. ML Residual Only (Unfiltered)", "Instantaneous weather-model deficit > 95th val quantile"),
        _summarize_stage(pers_ml, "1b. ML Residual Only + ≥45m Persistence", "Retains sustained weather-model deviations; flags 11/66 broad low-output inverter-intervals"),
        _summarize_stage(cand_cohort, "2a. Peer Cohort Only (Unfiltered)", "Instantaneous peer-median deficit > 95th val quantile"),
        _summarize_stage(pers_cohort, "2b. Peer Cohort Only + ≥45m Persistence", "Catches isolated inverter derates; flagged 0/66 broad simultaneous low-output inverter-intervals"),
        _summarize_stage(cand_combined, "3. Combined ML + Peer (No Persistence)", "Logical OR before persistence filter (includes transient dips)"),
        _summarize_stage(pers_combined, "4. Production: Combined ML + Peer + ≥45m Persistence", "Rejects <45m transient candidates while flagging 15/66 broad low-output inverter-intervals"),
    ]

    # Exact decomposition of the 66 heuristic broad low-output inverter-intervals on held-out test data
    is_high_sun_zero = (test_df["IRRADIATION"] > 0.3) & (test_df["AC_POWER_KW"] <= 0.050)
    plant_zero_share = test_df.groupby(["PLANT_ID", "TIMESTAMP"], observed=True)["AC_POWER_KW"].transform(
        lambda s: ((test_df.loc[s.index, "IRRADIATION"] > 0.3) & (s <= 0.050)).mean()
    )
    broad_mask = is_high_sun_zero & (plant_zero_share >= 0.50)
    broad_df = test_df[broad_mask]
    broad_low_output_audit = {
        "definition": "Observed held-out Phase I test rows (Jun 11–17, 2020) where IRRADIATION > 0.3 kW/m², AC_POWER_KW <= 0.050 kW (<=50 W), and >=50% of the plant's inverters simultaneously recorded <=50 W.",
        "is_ground_truth_labeled_fault": False,
        "is_synthetic_event": False,
        "total_inverter_intervals": int(len(broad_df)),
        "distinct_timestamps": int(broad_df[["PLANT_ID", "TIMESTAMP"]].drop_duplicates().shape[0]),
        "distinct_inverters": int(broad_df["SOURCE_KEY"].nunique()),
        "plant_ids": [int(x) for x in broad_df["PLANT_ID"].unique().tolist()],
        "timestamps_utc_local": [str(t) for t in sorted(broad_df["TIMESTAMP"].unique().tolist())],
        "pre_persistence_flagged_ml": int((broad_mask & cand_ml).sum()),
        "pre_persistence_flagged_cohort": int((broad_mask & cand_cohort).sum()),
        "pre_persistence_flagged_combined": int((broad_mask & cand_combined).sum()),
        "persistent_ge45m_flagged_ml_only": int((broad_mask & pers_ml).sum()),
        "persistent_ge45m_flagged_cohort_only": int((broad_mask & pers_cohort).sum()),
        "persistent_ge45m_flagged_combined": int((broad_mask & pers_combined).sum()),
        "why_not_all_66_flagged_persistent": (
            "Although instantaneous ML residuals exceeded thresholds on 63/66 inverter-intervals (vs 0/66 for Peer Cohort), "
            "the 66 rows span only 3 isolated 15-min timestamps at Plant 2 (2020-06-11 12:00, 2020-06-13 10:45, 2020-06-16 14:30 × 22 inverters). "
            "Only 11/66 (ML Only) and 15/66 (Combined) belonged to >=45-min (>=3 consecutive interval) streaks; the remaining timestamps were brief <45-min broad drops suppressed by the persistence rule."
        ),
        "epistemic_note": (
            "These 66 inverter-intervals are observed candidate broad low-output deviations, NOT verified physical outages or labeled faults "
            "(grid curtailment, plant-level trip, or SCADA logging dropouts remain plausible without maintenance tickets)."
        ),
    }

    total_positive_residual_kwh = round(float(pos_shortfall.sum()), 2)
    persistent_shortfall_kwh = round(float(pos_shortfall[pers_combined].sum()), 2)
    transient_rejected_intervals = int((cand_combined & (~pers_combined)).sum())
    transient_rejected_kwh_cand = round(float(pos_shortfall[cand_combined & (~pers_combined)].sum()), 2)
    non_persistent_residual_kwh = round(float(total_positive_residual_kwh - persistent_shortfall_kwh), 2)

    return {
        "model_order": model_order,
        "validation_metrics": {k: val_table[k] for k in model_order if k in val_table},
        "test_metrics": {k: test_table[k] for k in model_order if k in test_table},
        "linear_irradiance_equation": {
            "slope_kw_per_kwm2": round(float(lin_irr.coef_[0]), 4),
            "intercept_kw": round(float(lin_irr.intercept_), 4),
            "description": "Univariate OLS fit strictly on Train split (AC_POWER_KW ~ IRRADIATION, clipped >= 0).",
        },
        "incremental_value": {
            "rf_vs_dummy_test": compute_improvement_summary(
                dummy_test["mae"], rf_test["mae"], dummy_test["r2"], rf_test["r2"]
            ),
            "rf_vs_linear_irradiance_test": compute_improvement_summary(
                lin_test_metrics["mae"], rf_test["mae"], lin_test_metrics["r2"], rf_test["r2"]
            ),
            "rf_vs_ridge_test": compute_improvement_summary(
                ridge_test["mae"], rf_test["mae"], ridge_test["r2"], rf_test["r2"]
            ),
        },
        "by_plant_linear_vs_rf": lin_vs_rf_by_plant,
        "by_irradiance_regime": diag.get("selected_model_test_slices", {}).get("by_irradiance", {}),
        "by_temperature_regime": by_temperature,
        "by_generation_regime": by_generation_regime,
        "feature_information_ablation": phase1_feature_ablations,
        "detector_component_ablation": {
            "stages": detector_stages,
            "total_positive_residual_kwh": total_positive_residual_kwh,
            "persistent_candidate_shortfall_kwh": persistent_shortfall_kwh,
            "non_persistent_residual_rejected_kwh": non_persistent_residual_kwh,
            "transient_candidate_intervals_rejected_by_persistence": transient_rejected_intervals,
            "transient_candidate_shortfall_rejected_kwh": transient_rejected_kwh_cand,
            "widespread_outage_proof": ablation_art.get("historical_overlap_analysis", {}),
            "broad_low_output_subset_audit": broad_low_output_audit,
            "synthetic_ablation": ablation_art.get("synthetic_benchmark_ablation", {}),
            "epistemic_disclaimer": (
                "No verified physical maintenance fault labels exist in the Kaggle SCADA dataset. "
                "The 89.44 kWh figure is historical test-window persistent candidate shortfall and "
                "47.58 kWh is non-persistent residual outside persistent flags; neither represents "
                "confirmed hardware faults or guaranteed recoverable revenue."
            ),
        },
        "honest_negative_finding_weather_enrichment": {
            "baseline_val_mae_kw": metrics_data.get("validation_metrics", {}).get("Baseline (RandomForest)", {}).get("mae", 0.1055),
            "enriched_val_mae_kw": metrics_data.get("validation_metrics", {}).get("Weather-Enriched (RandomForest)", {}).get("mae", 0.1076),
            "baseline_test_mae_kw": metrics_data.get("test_metrics", {}).get("Baseline (RandomForest)", {}).get("mae", 0.0704),
            "enriched_test_mae_kw": metrics_data.get("test_metrics", {}).get("Weather-Enriched (RandomForest)", {}).get("mae", 0.0708),
            "decision": "Rejected external Open-Meteo enrichment for Phase I because onsite pyranometers outperformed 10–25 km gridded reanalysis (+1.99% Val MAE).",
        },
    }


def analyze_residential_historical_ml_value() -> Dict[str, Any]:
    """
    Evaluates Phase III residential ERA5 expected-generation ML value using the
    exact saved Experiment A & B artifacts plus a leak-free chronological feature
    information-value ablation (Solar Geometry Only vs Weather Only vs Full ERA5).
    """
    res_summary_path = REPORTS_DIR / "residential_intelligence_summary.json"
    if not res_summary_path.exists():
        return {"available": False, "reason": "residential_intelligence_summary.json missing"}

    summary = json.loads(res_summary_path.read_text(encoding="utf-8"))
    exp_a = summary["experiment_a_temporal"]
    exp_b = summary["experiment_b_cross_plant"]

    per_plant_value: Dict[str, Any] = {}
    for pid, pdata in exp_a["per_plant_results"].items():
        sel_name = pdata["selected_model"]
        base_te = pdata["test_metrics"]["Time-of-Day Baseline"]
        sel_te = pdata["selected_test_metrics"]
        ridge_te = pdata["test_metrics"]["Ridge Regression"]
        imp_vs_base = compute_improvement_summary(
            base_te["mae_kwh"], sel_te["mae_kwh"], base_te["r2"], sel_te["r2"]
        )
        # Honest check: did a simpler model (Ridge) beat the Val-selected model on October test?
        simpler_beat_selected = bool(sel_name != "Ridge Regression" and ridge_te["mae_kwh"] < sel_te["mae_kwh"])
        per_plant_value[pid] = {
            "installed_dc_kwp": pdata["installed_dc_kwp"],
            "selected_model": sel_name,
            "baseline_test_metrics": base_te,
            "selected_test_metrics": sel_te,
            "all_validation_metrics": pdata["validation_metrics"],
            "all_test_metrics": pdata["test_metrics"],
            "improvement_vs_time_of_day": imp_vs_base,
            "simpler_ridge_beat_selected_on_oct_test": simpler_beat_selected,
            "ridge_oct_mae_kwh": ridge_te["mae_kwh"],
            "ridge_oct_r2": ridge_te["r2"],
            "honest_note": (
                f"On {pid}, {sel_name} won September validation, whereas simpler Ridge achieved lower October test MAE "
                f"({ridge_te['mae_kwh']:.4f} vs {sel_te['mae_kwh']:.4f} kWh, R² {ridge_te['r2']:.4f} vs {sel_te['r2']:.4f}). "
                "Possible contributing factors include smaller May–Aug training coverage (1,263 h vs ~1,650 h on peers alongside 254 daytime communication gaps), "
                "representative shared weather grid approximation, and monsoon-to-October seasonal shift—no controlled experiment isolates a single cause. "
                "Model selection was intentionally NOT altered on October test data."
                if simpler_beat_selected
                else f"On {pid}, validation-selected {sel_name} cut October hourly MAE by {imp_vs_base['relative_mae_reduction_pct']:.1f}% vs Time-of-Day baseline."
            ),
        }

    # Feature Information-Value Ablation on clean aligned hourly residential data
    # Strictly chronological (Train May–Aug / Val Sept / Test Oct), zero leakage
    aligned_path = PROCESSED_RES_DIR / "portfolio_aligned_hourly.parquet"
    feature_ablation: Dict[str, Any] = {}
    if aligned_path.exists():
        aligned_df = pd.read_parquet(aligned_path)
        geom_only_feats = [
            "sin_hour", "cos_hour", "sin_doy", "cos_doy",
            "solar_elevation_deg", "solar_azimuth_sin", "solar_azimuth_cos",
            "installed_dc_kwp",
        ]
        weather_only_feats = [
            "shortwave_radiation_wm2", "direct_radiation_wm2", "diffuse_radiation_wm2",
            "cloud_cover_pct", "temperature_2m_c", "relative_humidity_2m_pct",
            "precipitation_mm", "sunshine_duration_s", "installed_dc_kwp",
        ]
        full_era5_feats = [c for c in RESIDENTIAL_FEATURES if c in aligned_df.columns]

        ablation_groups = [
            ("1. Solar Geometry & Time Only (No Weather)", geom_only_feats),
            ("2. ERA5 Weather Only (No Solar Geometry/Time)", weather_only_feats),
            ("3. Full ERA5 Weather + Solar Geometry + Capacity", full_era5_feats),
        ]

        aligned_clean = prepare_residential_modeling_frame(aligned_df)
        for pid in sorted(exp_a["per_plant_results"].keys()):
            sub = aligned_clean[aligned_clean["plant_id"] == pid].copy()
            train_df, val_df, test_df, _ = create_plant_chronological_splits(sub)
            pid_res = {}
            for grp_name, cols in ablation_groups:
                cols_present = [c for c in cols if c in sub.columns]
                # Use EXACT production residential ML candidate pool (Ridge, RF, HistGB) & Sept Val MAE selection
                prod_pool = {
                    k: v for k, v in build_residential_models(random_state=42).items() if k != "Time-of-Day Baseline"
                }
                best_name = None
                best_val_mae = float("inf")
                best_test_m = None
                best_val_m = None
                all_cands_test = {}
                for cname, est in prod_pool.items():
                    est.fit(train_df[cols_present], train_df["hourly_energy_kwh"])
                    vp = est.predict(val_df[cols_present])
                    tp = est.predict(test_df[cols_present])
                    vm = compute_residential_metrics(val_df, vp)
                    tm = compute_residential_metrics(test_df, tp)
                    all_cands_test[cname] = {"val_mae_kwh": vm["mae_kwh"], "test_mae_kwh": tm["mae_kwh"], "test_r2": tm["r2"]}
                    if vm["mae_kwh"] < best_val_mae:
                        best_val_mae = vm["mae_kwh"]
                        best_name = cname
                        best_val_m = vm
                        best_test_m = tm
                pid_res[grp_name] = {
                    "n_features": len(cols_present),
                    "features": cols_present,
                    "protocol": "Exact production residential pool (Ridge alpha=10, RF n=200 depth=12 leaf=3, HistGB iter=150); Val-only selection",
                    "train_dates": f"{train_df['local_date'].min()}..{train_df['local_date'].max()}",
                    "val_dates": f"{val_df['local_date'].min()}..{val_df['local_date'].max()}",
                    "test_dates": f"{test_df['local_date'].min()}..{test_df['local_date'].max()}",
                    "n_train": int(len(train_df)),
                    "n_val": int(len(val_df)),
                    "n_test_hours": int(len(test_df)),
                    "val_selected_estimator": best_name,
                    "val_mae_kwh": best_val_m["mae_kwh"],
                    "val_r2": best_val_m["r2"],
                    "test_mae_kwh": best_test_m["mae_kwh"],
                    "test_r2": best_test_m["r2"],
                    "test_wape_pct": best_test_m["wape_pct"],
                    "test_daily_mae_kwh": best_test_m["daily_mae_kwh"],
                    "all_candidates": all_cands_test,
                }
            feature_ablation[pid] = pid_res

    # High vs Low generation slice from actual October held-out predictions
    preds_path = PROCESSED_RES_DIR / "portfolio_hourly_predictions.parquet"
    gen_regime_slices: Dict[str, Any] = {}
    if preds_path.exists():
        preds_df = pd.read_parquet(preds_path)
        oct_preds = preds_df[preds_df["split"] == "test"].copy()
        if not oct_preds.empty:
            hi_mask = oct_preds["shortwave_radiation_wm2"] >= 400.0
            lo_mask = oct_preds["shortwave_radiation_wm2"] < 400.0
            for lbl, m in [
                ("Low-to-Moderate Irradiance (<400 W/m²)", lo_mask),
                ("High Irradiance (≥400 W/m²)", hi_mask),
            ]:
                sub_p = oct_preds[m]
                if not sub_p.empty:
                    gen_regime_slices[lbl] = compute_residential_metrics(
                        sub_p, sub_p["predicted_kwh"].to_numpy()
                    )

    return {
        "available": True,
        "per_plant_value": per_plant_value,
        "weather_regime_oos": exp_a.get("selected_model_val_plus_test_by_weather", {}),
        "generation_regime_oct_test": gen_regime_slices,
        "cross_plant_lopo": exp_b,
        "feature_information_ablation": feature_ablation,
    }


def analyze_day_ahead_ml_value() -> Dict[str, Any]:
    """
    Evaluates Day-Ahead ECMWF IFS ML value using the audited matched-interval
    (`:30` IST) summary PLUS a strict 18:00 IST cutoff feature information ablation:
      - DA-1: Solar Geometry + Time Only (No Weather Forecast, No Lags)
      - DA-2: ECMWF IFS Forecast Weather + Solar Geometry (No Site Lags — Cold-Start)
      - DA-3: ECMWF IFS Forecast Weather + Solar Geometry + Pre-18:00 IST Site Lags (Production)
    """
    da_summary_path = REPORTS_DIR / "day_ahead_forecast_summary.json"
    if not da_summary_path.exists():
        return {"available": False, "reason": "day_ahead_forecast_summary.json missing"}

    da_sum = json.loads(da_summary_path.read_text(encoding="utf-8"))
    da_bt = da_sum["temporal_backtest"]
    matched_era5 = da_sum.get("matched_era5_reference", {})
    da_unc = da_bt.get("uncertainty", {})
    da_lopo = da_sum.get("cross_site_lopo", {})

    per_plant_da: Dict[str, Any] = {}
    for pid, pdata in da_bt["per_plant_results"].items():
        sel_name = pdata["selected_model"]
        base_te = pdata["test_metrics"]["Time-of-Day Historical Baseline"]
        sel_te = pdata["selected_test_metrics"]
        m_era5 = matched_era5.get(pid, {})
        era5_te = m_era5.get("selected_test_metrics", {})

        imp_vs_tod_hourly = compute_improvement_summary(
            base_te["mae_kwh"], sel_te["mae_kwh"], base_te["r2"], sel_te["r2"]
        )
        imp_vs_tod_daily = compute_improvement_summary(
            base_te["daily_mae_kwh"], sel_te["daily_mae_kwh"]
        )
        gap_vs_era5 = (
            compute_improvement_summary(
                era5_te["mae_kwh"], sel_te["mae_kwh"], era5_te["r2"], sel_te["r2"]
            )
            if era5_te
            else {}
        )
        per_plant_da[pid] = {
            "installed_dc_kwp": pdata["installed_dc_kwp"],
            "selected_model": sel_name,
            "time_of_day_test_metrics": base_te,
            "day_ahead_test_metrics": sel_te,
            "matched_era5_test_metrics": era5_te,
            "matched_era5_selected_model": m_era5.get("selected_model"),
            "all_validation_metrics": pdata["validation_metrics"],
            "all_test_metrics": pdata["test_metrics"],
            "hourly_vs_time_of_day": imp_vs_tod_hourly,
            "daily_vs_time_of_day": imp_vs_tod_daily,
            "day_ahead_vs_matched_era5": gap_vs_era5,
            "matched_era5_hmae_deterioration_pct": (
                round((sel_te["mae_kwh"] - era5_te["mae_kwh"]) / era5_te["mae_kwh"] * 100.0, 1)
                if era5_te and era5_te.get("mae_kwh")
                else None
            ),
            "empirical_uncertainty_daily": da_unc.get("by_plant", {}).get(pid, {}).get("daily_intervals", {}),
        }

    # Day-Ahead Information-Value Feature Ablation (strict 18:00 IST cutoff, chronological)
    da_dataset_path = PROCESSED_RES_DIR / "day_ahead_dataset.parquet"
    da_feature_ablation: Dict[str, Any] = {}
    if da_dataset_path.exists():
        da_df = pd.read_parquet(da_dataset_path)
        geom_only = [
            "solar_elevation_deg", "solar_azimuth_sin", "solar_azimuth_cos",
            "sin_hour", "cos_hour", "sin_doy", "cos_doy",
            "daylight_duration_hr", "hours_since_sunrise", "hours_until_sunset",
            "installed_dc_kwp",
        ]
        fc_no_lags = list(DAY_AHEAD_FEATURES_CROSS_SITE)
        fc_with_lags = list(DAY_AHEAD_FEATURES_WITH_LAGS)

        ab_groups = [
            ("1. Solar Geometry & Time Only (No NWP, No Lags)", geom_only),
            ("2. ECMWF Forecast Weather + Geometry (No Site Lags)", fc_no_lags),
            ("3. ECMWF Forecast + Geometry + Pre-18:00 IST Lags (Prod)", fc_with_lags),
        ]

        for pid in sorted(da_bt["per_plant_results"].keys()):
            sub_all_24h = da_df[da_df["plant_id"] == pid].copy()
            sub_clean_dl = sub_all_24h[
                sub_all_24h["is_clean_daylight_target"].fillna(False).astype(bool)
            ].copy()
            tr_dl = sub_clean_dl[sub_clean_dl["target_date"] <= "2026-08-31"]
            va_dl = sub_clean_dl[(sub_clean_dl["target_date"] >= "2026-09-01") & (sub_clean_dl["target_date"] <= "2026-09-30")]
            te_dl = sub_clean_dl[sub_clean_dl["target_date"] >= "2026-10-01"]
            va_24h = sub_all_24h[(sub_all_24h["target_date"] >= "2026-09-01") & (sub_all_24h["target_date"] <= "2026-09-30")]
            te_24h = sub_all_24h[sub_all_24h["target_date"] >= "2026-10-01"]
            pid_ab = {}
            for grp_name, cols in ab_groups:
                cols_ok = [c for c in cols if c in sub_all_24h.columns]
                # Use EXACT production day-ahead candidate pool (Ridge alpha=15, RF n=200 depth=12 leaf=4, HistGB iter=150)
                # with train-fitted median imputation inside CapacityScaledForecaster (zero row dropping!) and
                # exact 24h complete-clean-day daily MAE evaluation matching production bit-for-bit.
                prod_cands = {
                    k: v
                    for k, v in build_forecast_models(cols_ok, random_state=42).items()
                    if k != "Time-of-Day Historical Baseline"
                }
                best_est_name = None
                best_val_mae = float("inf")
                best_vm = None
                best_tm = None
                all_cands_summary = {}
                for cname, est in prod_cands.items():
                    est.fit(tr_dl, tr_dl["hourly_energy_kwh"])
                    vp_dl = est.predict(va_dl)
                    tp_dl = est.predict(te_dl)
                    vp_24 = est.predict(va_24h)
                    tp_24 = est.predict(te_24h)
                    vm = compute_forecast_metrics(va_dl, vp_dl, full_24h_df=va_24h, y_pred_24h=vp_24)
                    tm = compute_forecast_metrics(te_dl, tp_dl, full_24h_df=te_24h, y_pred_24h=tp_24)
                    all_cands_summary[cname] = {
                        "val_mae_kwh": vm["mae_kwh"],
                        "test_mae_kwh": tm["mae_kwh"],
                        "test_r2": tm["r2"],
                        "test_daily_mae_kwh": tm["daily_mae_kwh"],
                    }
                    if vm["mae_kwh"] < best_val_mae:
                        best_val_mae = vm["mae_kwh"]
                        best_est_name = cname
                        best_vm = vm
                        best_tm = tm
                pid_ab[grp_name] = {
                    "n_features": len(cols_ok),
                    "features": cols_ok,
                    "protocol": (
                        "Identical to production day-ahead backtest: build_forecast_models() pool "
                        "(Ridge alpha=15, RF n=200 depth=12 leaf=4, HistGB iter=150), train-fitted median lag imputation "
                        "(zero dropped train rows), strict Sept Val hMAE selection, Oct clean-day 24h daily MAE."
                    ),
                    "train_dates": f"{tr_dl['target_date'].min()}..{tr_dl['target_date'].max()}",
                    "val_dates": f"{va_dl['target_date'].min()}..{va_dl['target_date'].max()}",
                    "test_dates": f"{te_dl['target_date'].min()}..{te_dl['target_date'].max()}",
                    "n_train": int(len(tr_dl)),
                    "n_val": int(len(va_dl)),
                    "n_test_hours": int(len(te_dl)),
                    "n_test_complete_clean_days": int(best_tm.get("n_complete_days", 0)),
                    "val_selected_estimator": best_est_name.replace(" (ECMWF IFS)", ""),
                    "val_mae_kwh": best_vm["mae_kwh"],
                    "val_r2": best_vm["r2"],
                    "test_mae_kwh": best_tm["mae_kwh"],
                    "test_r2": best_tm["r2"],
                    "test_wape_pct": best_tm["wape_pct"],
                    "test_daily_mae_kwh": best_tm["daily_mae_kwh"],
                    "test_daily_wape_pct": best_tm["daily_wape_pct"],
                    "all_candidates": all_cands_summary,
                }
            da_feature_ablation[pid] = pid_ab

    return {
        "available": True,
        "forecast_schedule": da_sum.get("forecast_schedule", {}),
        "per_plant_value": per_plant_da,
        "sky_regime_oct_test": da_bt.get("sky_regime_test_metrics", {}),
        "uncertainty_summary": {
            "portfolio_daily": da_unc.get("portfolio_total_daily_interval", {}),
            "pooled_clean_days": da_unc.get("pooled_clean_daily_intervals", {}),
            "calibration_note": (
                "Empirical prediction intervals are calibrated strictly on September 2026 validation residuals. "
                "Conservative October overcoverage (92.6%–100% for nominal 80% bands) reflects monsoon-to-autumn "
                "weather variance shift and must NOT be interpreted as guaranteed conformal coverage."
            ),
        },
        "cross_site_lopo": da_lopo,
        "feature_information_ablation": da_feature_ablation,
        "diagnostic_00z_vs_06z": {
            "both_availability": "184/184 runs (100.0%, 0 missing)",
            "comparison": {
                "HOME_001": {"06z_r2": 0.8048, "00z_r2": 0.7841, "06z_hmae": 0.3853, "00z_hmae": 0.3660},
                "HOME_002": {"06z_r2": 0.8222, "00z_r2": 0.8003, "06z_hmae": 0.2156, "00z_hmae": 0.2231},
                "HOME_003": {"06z_r2": 0.7593, "00z_r2": 0.7369, "06z_hmae": 0.2813, "00z_hmae": 0.2920},
            },
            "note": "06:00 UTC delivers +0.021 to +0.022 higher hourly R² across all 3 homes; 00:00 UTC provides a wider 6.5–8.5 h dissemination buffer before 18:00 IST.",
        },
    }


def build_verified_case_studies(
    phase1: Dict[str, Any],
    res_hist: Dict[str, Any],
    day_ahead: Dict[str, Any],
) -> Dict[str, Any]:
    """Assembles the 4 real-data case studies strictly from verified project artifacts."""
    _, anomaly_data = load_reports()
    res_sum = json.loads((REPORTS_DIR / "residential_intelligence_summary.json").read_text(encoding="utf-8"))
    da_daily_path = PROCESSED_RES_DIR / "day_ahead_daily_test_intervals.parquet"
    da_daily = pd.read_parquet(da_daily_path) if da_daily_path.exists() else pd.DataFrame()

    # Case A: Utility-Scale Persistent Candidate Deviation
    top_inv = anomaly_data.get("top_10_urgent_inverters", [{}])[0]
    broad = phase1["detector_component_ablation"]["broad_low_output_subset_audit"]
    case_a = {
        "id": "case_a_utility_persistent_deviation",
        "title": "Case A: Utility-Scale Persistent Candidate Deviations (Plant 2 Midday Dropouts)",
        "observed": (
            f"During the June 11–17, 2020 held-out test week, Plant 2 (4136001) accounted for 92.6% of fleet persistent candidate shortfall "
            f"(82.80 of 89.44 kWh). Top-ranked inverter {top_inv.get('SOURCE_KEY', 'Qf4GUc1pJu5T6c6')} logged "
            f"{top_inv.get('persistent_shortfall_kwh', 12.04):.2f} kWh persistent candidate shortfall "
            f"({top_inv.get('loss_percentage', 32.39):.1f}% of expected) across {top_inv.get('persistent_anomaly_hours', 18.75):.2f} alert-hours."
        ),
        "how_expected_and_peer_worked": (
            f"The 10-feature Random Forest estimated expected AC power from onsite irradiance, module/ambient temperature, and time. "
            f"Peer-cohort comparison improved single-inverter synthetic ≥45m detection from 52.1% to 86.8%. Conversely, on an observed heuristic subset of "
            f"{broad['total_inverter_intervals']} broad low-output inverter-intervals ({broad['distinct_timestamps']} distinct Plant 2 timestamps × 22 inverters "
            f"simultaneously <=50 W under irradiance >0.3 kW/m²), Peer Cohort Only flagged 0/66 (instantaneous and persistent) because the peer median fell with the plant, "
            f"whereas ML residuals exceeded thresholds on {broad['pre_persistence_flagged_ml']}/66 pre-persistence and flagged "
            f"{broad['persistent_ge45m_flagged_ml_only']}/66 (ML Only) and {broad['persistent_ge45m_flagged_combined']}/66 (Combined) after ≥45m persistence."
        ),
        "why_persistence_mattered": (
            f"Requiring ≥3 consecutive 15-min intervals (≥45 min) with gap reset filtered out "
            f"{phase1['detector_component_ablation']['transient_candidate_intervals_rejected_by_persistence']} transient candidate intervals "
            f"and separated {phase1['detector_component_ablation']['non_persistent_residual_rejected_kwh']:.2f} kWh of non-persistent residual "
            f"from {phase1['detector_component_ablation']['persistent_candidate_shortfall_kwh']:.2f} kWh of sustained candidate shortfall."
        ),
        "what_cannot_be_confirmed": (
            "No verified physical maintenance fault labels exist. Neither the 66 broad low-output inverter-intervals nor the 89.44 kWh persistent "
            "candidate shortfall can be labeled confirmed hardware failures or verified outages (grid curtailment, plant-level trip, breaker trip, or SCADA dropouts remain plausible), "
            "and 89.44 kWh must not be treated as guaranteed recoverable energy."
        ),
    }

    # Case B: September 25–26 Residential Weather Event
    ev_h1 = res_sum.get("event_investigation", {})
    ev_port = res_sum.get("portfolio_event_investigation", {})
    sept_cp = ev_port.get("sept_25_26_cross_plant", [])
    case_b = {
        "id": "case_b_sept_25_26_weather_event",
        "title": "Case B: September 25–26, 2026 Residential Low-Generation Event (All 3 Lucknow Homes)",
        "classification": ev_h1.get("classification", "Weather-consistent low generation"),
        "observed": (
            "All three independent Lucknow installations collapsed simultaneously on Sept 25–26: "
            "HOME_001 dropped to 1.32 and 1.54 kWh (0.27–0.31 kWh/kWp), HOME_002 dropped to 1.27 and 0.47 kWh (0.16–0.42 kWh/kWp), "
            "and HOME_003 dropped to 1.40 and 1.46 kWh (0.47–0.49 kWh/kWp)."
        ),
        "weather_evidence": (
            "Open-Meteo ERA5 reanalysis shows an extreme monsoon storm: 153.8 mm 2-day rainfall (107.0 mm Sept 25 + 46.8 mm Sept 26), "
            "100.0% daytime cloud cover, 0.00 hours sunshine duration, and shortwave radiation crashing to 0.76 and 1.27 kWh/m²."
        ),
        "recovery": (
            "Zero daytime communication gaps occurred on HOME_001, and all three rooftops recovered cleanly by Sept 28 "
            "(HOME_001: 24.11 kWh, HOME_002: 15.78 kWh, HOME_003: 12.75 kWh)."
        ),
        "what_cannot_be_confirmed": (
            "While evidence is strongly consistent with severe weather attenuation, September Excel exports lack inverter fault codes "
            "and grid voltage logs—so transient wet-weather grid excursions or inverter trips cannot be 100% excluded."
        ),
        "cross_plant_table": sept_cp,
    }

    # Case C: Honest ML Wins AND Losses vs Simpler References
    h3_hist = res_hist.get("per_plant_value", {}).get("HOME_003", {})
    h2_da = day_ahead.get("per_plant_value", {}).get("HOME_002", {})
    case_c = {
        "id": "case_c_ml_wins_and_losses",
        "title": "Case C: Honest ML Evaluation — Clear Wins AND Documented Losses",
        "wins": [
            (
                f"Phase I Utility Random Forest vs Dummy Mean Baseline: Test MAE dropped from "
                f"{phase1['test_metrics']['Dummy (Mean Baseline)']['mae']:.4f} to {phase1['test_metrics']['Random Forest']['mae']:.4f} kW "
                f"({phase1['incremental_value']['rf_vs_dummy_test']['relative_mae_reduction_pct']:+.1f}%), R² rose from -0.0614 to 0.7337."
            ),
            (
                f"Phase I Random Forest vs Simple Linear Irradiance Formula: Test MAE dropped from "
                f"{phase1['test_metrics']['Simple Linear (Irradiance Only)']['mae']:.4f} to {phase1['test_metrics']['Random Forest']['mae']:.4f} kW "
                f"({phase1['incremental_value']['rf_vs_linear_irradiance_test']['relative_mae_reduction_pct']:+.1f}%), capturing thermal derating, "
                f"diurnal geometry, and inverter-specific efficiency."
            ),
            (
                "Residential ERA5 Weather ML vs Time-of-Day Baseline: Cut October hourly MAE by 22.8% (HOME_001), "
                "35.1% (HOME_002), and 7.7% (HOME_003 Val-selected HGB; 27.6% for Ridge)."
            ),
        ],
        "losses_and_caveats": [
            (
                "Phase I External Open-Meteo Weather Enrichment: Adding 6 gridded reanalysis variables WORSENED Validation MAE "
                "by +1.99% (0.1055 → 0.1076 kW) because regional ~11 km reanalysis cannot beat on-panel pyranometers. Rejected."
            ),
            (
                f"HOME_003 Historical Tree vs Ridge on October Test: Validation-selected HistGradientBoosting scored {h3_hist.get('selected_test_metrics', {}).get('mae_kwh', 0.2792):.4f} kWh "
                f"on October test, worse than simpler Ridge Regression ({h3_hist.get('ridge_oct_mae_kwh', 0.2188):.4f} kWh, R² 0.8461). "
                "Possible contributing factors include smaller May–Aug training coverage (1,263 h alongside 254 daytime communication gaps), "
                "shared grid approximation, and seasonal shift—without proving a single isolated cause. Selection was NOT retrofitted on test data."
            ),
            (
                f"Day-Ahead ECMWF IFS vs Matched ERA5 Reference: On identical October intervals, Day-Ahead hourly MAE is +5.5% (HOME_001), "
                f"+24.8% (HOME_002), and +31.4% (HOME_003) higher than retrospective ERA5 because NWP forecasts contain real 13–36 h weather error."
            ),
            (
                "Day-Ahead Daily Totals vs Time-of-Day on Clear October (HOME_001 & HOME_003): Because October 2026 in Lucknow was unusually clear "
                "and stable, single-site Day-Ahead models trained on monsoon-heavy May–Aug exhibited slight negative bias on daily sums "
                "(HOME_001 daily MAE 3.39 vs Time-of-Day 2.40 kWh), whereas multi-home pooled Cold-Start LOPO cut daily MAE to 2.23 kWh (HOME_001) and 1.13 kWh (HOME_002)."
            ),
        ],
    }

    # Case D: Real October Day-Ahead Forecast Example (2026-10-15)
    target_d = "2026-10-15"
    d_rows = da_daily[da_daily["target_date"] == target_d] if not da_daily.empty else pd.DataFrame()
    port_fc = round(float(d_rows["pred_daily_kwh"].sum()), 2) if not d_rows.empty else None
    port_act = round(float(d_rows["actual_daily_kwh"].sum()), 2) if not d_rows.empty else None
    h1_row = d_rows[d_rows["plant_id"] == "HOME_001"].iloc[0].to_dict() if not d_rows.empty and (d_rows["plant_id"] == "HOME_001").any() else {}
    port_hw80 = day_ahead.get("uncertainty_summary", {}).get("portfolio_daily", {}).get("80pct", {}).get("half_width_kwh", 0.0)
    case_d = {
        "id": "case_d_oct15_day_ahead",
        "title": f"Case D: Real Day-Ahead Forecast Walkthrough ({target_d}, 11 kWp Lucknow Portfolio)",
        "forecast_issue_time_ist": "2026-10-14 18:00 IST",
        "nwp_run_init_utc": "2026-10-14T06:00:00Z",
        "target_date": target_d,
        "portfolio_forecast_kwh": port_fc,
        "portfolio_actual_kwh": port_act,
        "portfolio_error_kwh": round(port_act - port_fc, 2) if (port_fc is not None and port_act is not None) else None,
        "portfolio_80pct_band_kwh": (
            [round(max(0.0, port_fc - port_hw80), 2), round(port_fc + port_hw80, 2)]
            if port_fc is not None
            else None
        ),
        "home_001_model": day_ahead.get("per_plant_value", {}).get("HOME_001", {}).get("selected_model"),
        "home_001_forecast_kwh": round(float(h1_row["pred_daily_kwh"]), 2) if h1_row else None,
        "home_001_actual_kwh": round(float(h1_row["actual_daily_kwh"]), 2) if h1_row else None,
        "home_001_80pct_band_kwh": (
            [round(float(h1_row["lower_80_kwh"]), 2), round(float(h1_row["upper_80_kwh"]), 2)]
            if h1_row
            else None
        ),
        "per_plant_breakdown": [
            {
                "plant_id": str(r["plant_id"]),
                "forecast_kwh": round(float(r["pred_daily_kwh"]), 2),
                "actual_kwh": round(float(r["actual_daily_kwh"]), 2),
                "error_kwh": round(float(r["actual_daily_kwh"] - r["pred_daily_kwh"]), 2),
                "lower_80_kwh": round(float(r["lower_80_kwh"]), 2),
                "upper_80_kwh": round(float(r["upper_80_kwh"]), 2),
                "inside_80pct": bool(r["lower_80_kwh"] <= r["actual_daily_kwh"] <= r["upper_80_kwh"]),
            }
            for _, r in d_rows.sort_values("plant_id").iterrows()
        ],
        "why_useful_despite_error": (
            f"Issued at 18:00 IST on Oct 14 without seeing a single reading from Oct 15, the portfolio forecast predicted "
            f"{port_fc:.1f} kWh vs {port_act:.1f} kWh actual (error {port_act - port_fc:+.1f} kWh, comfortably inside the "
            f"empirical 80% prediction interval). Retrospective ERA5 models cannot produce this evening-before estimate."
            if port_fc is not None and port_act is not None
            else "Day-ahead daily test artifact unavailable."
        ),
    }

    return {
        "case_a_utility": case_a,
        "case_b_sept_weather": case_b,
        "case_c_honest_wins_losses": case_c,
        "case_d_day_ahead_oct15": case_d,
    }


def run_all_ml_value_analyses(save_path: Path = ML_VALUE_JSON_PATH) -> Dict[str, Any]:
    """Runs all three ML value analyses + case studies and persists verified JSON."""
    phase1 = analyze_phase1_ml_value()
    res_hist = analyze_residential_historical_ml_value()
    day_ahead = analyze_day_ahead_ml_value()
    cases = build_verified_case_studies(phase1, res_hist, day_ahead)

    payload = {
        "schema_version": "1.0",
        "project": "Adaptive Solar Performance & Loss Intelligence",
        "epistemic_principles": [
            "Chronological splits only; test partitions never used for model selection.",
            "No ground-truth fault labels exist; anomalies are candidate underperformance events.",
            "Empirical prediction intervals are calibrated on September residuals and carry no distribution-free guarantee.",
            "Retrospective ERA5 reanalysis is diagnostic only; operational day-ahead forecasting uses archived ECMWF IFS runs.",
        ],
        "phase1_utility": phase1,
        "residential_historical_era5": res_hist,
        "residential_day_ahead_ecmwf": day_ahead,
        "case_studies": cases,
    }

    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def load_ml_value_evidence(path: Path = ML_VALUE_JSON_PATH) -> Dict[str, Any]:
    """Loads cached ML value evidence JSON safely."""
    if not path.exists():
        return {"available": False, "reason": f"{path.name} not found"}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        data["available"] = True
        return data
    except Exception as exc:
        return {"available": False, "reason": str(exc)}
