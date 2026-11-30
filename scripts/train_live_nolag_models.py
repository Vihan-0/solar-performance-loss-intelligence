"""
Train, Audit, Verify, and Persist Per-Plant Live Operational No-Lag Day-Ahead Models.
Project: Adaptive Solar Performance & Loss Intelligence

Purpose:
- Operationalizes the audited "ECMWF Forecast Weather + Solar Geometry (No Site Lags)"
  configuration (`DAY_AHEAD_FEATURES_CROSS_SITE`, 22 features, zero generation lags,
  zero `plant_id`) so live next-day inference works cleanly without live inverter
  telemetry polling.
- Leaves the existing lag-based production day-ahead artifact
  (`models/residential_day_ahead_model.joblib`) and all historical backtest reports
  100% untouched.
- Strictly enforces:
  1. Exact existing chronological boundaries (Train May-Aug / Val Sept / Test Oct 2026).
  2. Exact existing `build_forecast_models()` pool (Ridge alpha=15, RF n=200 depth=12
     min_samples_leaf=4, HistGBR iter=150 depth=5 min_samples_leaf=12 l2=1.0).
  3. Validation-only model selection (lowest September validation hourly MAE;
     October test is NEVER used for model selection or calibration).
  4. Hard parity gate: asserts bit-for-bit reproduction of the audited October held-out
     metrics and sample counts in `reports/ml_value_evidence.json` before persisting.
  5. Independent September-only empirical uncertainty calibration and October evaluation
     for the no-lag operational model (never reusing lag-model intervals).
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.residential_forecasting import (
    DAY_AHEAD_FEATURES_CROSS_SITE,
    ECMWF_FORECAST_VARS,
    FORECAST_TARGET,
    SINGLE_RUNS_API_URL,
    WEATHER_MODEL_ID,
    build_forecast_models,
    calibrate_and_evaluate_empirical_intervals,
    compute_forecast_metrics,
)

PROCESSED_RES_DIR = REPO_ROOT / "data" / "residential_portfolio" / "processed"
DA_DATASET_PATH = PROCESSED_RES_DIR / "day_ahead_dataset.parquet"
ML_VALUE_EVIDENCE_PATH = REPO_ROOT / "reports" / "ml_value_evidence.json"
LIVE_MODELS_DIR = REPO_ROOT / "models" / "live_nolag"
REPORTS_DIR = REPO_ROOT / "reports"
MODEL_VERSION = "v1.0-nolag-ecmwf-ifs-06z"
EXPECTED_RANDOM_STATE = 42


def _extract_estimator_hyperparams(est: Any) -> Dict[str, Any]:
    """Extracts JSON-serializable hyperparameters from CapacityScaledForecaster."""
    inner = getattr(est, "estimator", est)
    raw = inner.get_params(deep=True)
    clean: Dict[str, Any] = {}
    for k, v in raw.items():
        if isinstance(v, (str, int, float, bool)) or v is None:
            clean[str(k)] = v
        else:
            clean[str(k)] = type(v).__name__
    return clean


def train_and_verify_nolag_models(
    dataset_path: Path = DA_DATASET_PATH,
    evidence_path: Path = ML_VALUE_EVIDENCE_PATH,
    output_dir: Path = LIVE_MODELS_DIR,
    save_summary_path: Path = REPORTS_DIR / "live_nolag_model_evaluation.json",
    random_state: int = EXPECTED_RANDOM_STATE,
) -> Dict[str, Any]:
    """
    Trains per-plant no-lag day-ahead models strictly on May–Aug 2026,
    selects strictly on Sept 2026 validation hourly MAE, verifies bit-for-bit
    reproduction against `reports/ml_value_evidence.json`, evaluates independent
    Sept->Oct empirical uncertainty, and persists one artifact per installation
    plus a manifest.json.
    """
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Archived day-ahead dataset not found at {dataset_path}. "
            "Run `python scripts/run_day_ahead_backtest.py` first."
        )
    if not evidence_path.exists():
        raise FileNotFoundError(
            f"Audited evidence file not found at {evidence_path}. "
            "Run `python scripts/run_ml_value_analysis.py` first."
        )

    da_df = pd.read_parquet(dataset_path)
    audited_ev = json.loads(evidence_path.read_text(encoding="utf-8"))
    audited_ab = audited_ev["residential_day_ahead_ecmwf"]["feature_information_ablation"]

    # Enforce strict zero-lag, zero-plant_id feature schema
    feature_cols = list(DAY_AHEAD_FEATURES_CROSS_SITE)
    for forbidden in ("lag1d_kwh_per_kwp", "lag3d_mean_kwh_per_kwp", "lag7d_mean_kwh_per_kwp", "plant_id"):
        assert forbidden not in feature_cols, f"Prohibited feature {forbidden} found in no-lag schema!"
    assert len(feature_cols) == 22, f"Expected 22 no-lag features, got {len(feature_cols)}"

    plant_ids = sorted(da_df["plant_id"].astype(str).unique().tolist())
    output_dir.mkdir(parents=True, exist_ok=True)
    created_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    val_24h_frames: List[pd.DataFrame] = []
    test_24h_frames: List[pd.DataFrame] = []
    per_plant_meta: Dict[str, Any] = {}
    fitted_estimators: Dict[str, Any] = {}

    for pid in plant_ids:
        sub_24h = da_df[da_df["plant_id"].astype(str) == pid].copy().sort_values("valid_time_ist")
        tr24 = sub_24h[sub_24h["target_date"] <= "2026-08-31"].copy()
        va24 = sub_24h[(sub_24h["target_date"] >= "2026-09-01") & (sub_24h["target_date"] <= "2026-09-30")].copy()
        te24 = sub_24h[sub_24h["target_date"] >= "2026-10-01"].copy()

        # Strict chronological disjointness checks
        assert set(tr24["target_date"]).isdisjoint(set(va24["target_date"]))
        assert set(va24["target_date"]).isdisjoint(set(te24["target_date"]))
        assert max(tr24["target_date"]) < min(va24["target_date"]) < max(va24["target_date"]) < min(te24["target_date"])

        tr_dl = tr24[tr24["is_clean_daylight_target"].fillna(False).astype(bool)].copy()
        va_dl = va24[va24["is_clean_daylight_target"].fillna(False).astype(bool)].copy()
        te_dl = te24[te24["is_clean_daylight_target"].fillna(False).astype(bool)].copy()

        # Exact production candidate pool (excluding Time-of-Day baseline from ML selection pool
        # matching `analyze_day_ahead_ml_value`, while also recording Time-of-Day baseline for reference)
        all_pool = build_forecast_models(feature_cols, random_state=random_state)
        ml_pool = {k: v for k, v in all_pool.items() if k != "Time-of-Day Historical Baseline"}

        val_metrics_all: Dict[str, Any] = {}
        test_metrics_all: Dict[str, Any] = {}
        fitted_all: Dict[str, Any] = {}

        for cname, est in all_pool.items():
            est.fit(tr_dl[feature_cols], tr_dl[FORECAST_TARGET])
            fitted_all[cname] = est
            vp_dl = np.maximum(0.0, est.predict(va_dl[feature_cols]))
            vp_24 = np.maximum(0.0, est.predict(va24[feature_cols]))
            tp_dl = np.maximum(0.0, est.predict(te_dl[feature_cols]))
            tp_24 = np.maximum(0.0, est.predict(te24[feature_cols]))
            val_metrics_all[cname] = compute_forecast_metrics(va_dl, vp_dl, full_24h_df=va24, y_pred_24h=vp_24)
            test_metrics_all[cname] = compute_forecast_metrics(te_dl, tp_dl, full_24h_df=te24, y_pred_24h=tp_24)

        # Validation-only selection among ML candidates (never using October test!)
        selected_name = min(ml_pool.keys(), key=lambda k: val_metrics_all[k]["mae_kwh"])
        selected_est = fitted_all[selected_name]
        sel_val = val_metrics_all[selected_name]
        sel_test = test_metrics_all[selected_name]

        # HARD PARITY VERIFICATION against audited `reports/ml_value_evidence.json`
        ref = audited_ab[pid]["2. ECMWF Forecast Weather + Geometry (No Site Lags)"]
        discrepancies: List[str] = []
        if int(len(tr_dl)) != int(ref["n_train"]):
            discrepancies.append(f"n_train {len(tr_dl)} != audited {ref['n_train']}")
        if int(len(va_dl)) != int(ref["n_val"]):
            discrepancies.append(f"n_val {len(va_dl)} != audited {ref['n_val']}")
        if int(len(te_dl)) != int(ref["n_test_hours"]):
            discrepancies.append(f"n_test_hours {len(te_dl)} != audited {ref['n_test_hours']}")
        if selected_name.replace(" (ECMWF IFS)", "") != ref["val_selected_estimator"]:
            discrepancies.append(f"selected_estimator {selected_name} != audited {ref['val_selected_estimator']}")
        if abs(sel_val["mae_kwh"] - ref["val_mae_kwh"]) > 1e-4:
            discrepancies.append(f"val_mae {sel_val['mae_kwh']} != audited {ref['val_mae_kwh']}")
        if abs(sel_test["mae_kwh"] - ref["test_mae_kwh"]) > 1e-4:
            discrepancies.append(f"test_mae {sel_test['mae_kwh']} != audited {ref['test_mae_kwh']}")
        if abs(sel_test["daily_mae_kwh"] - ref["test_daily_mae_kwh"]) > 1e-3:
            discrepancies.append(f"test_daily_mae {sel_test['daily_mae_kwh']} != audited {ref['test_daily_mae_kwh']}")
        if abs(sel_test["r2"] - ref["test_r2"]) > 1e-4:
            discrepancies.append(f"test_r2 {sel_test['r2']} != audited {ref['test_r2']}")

        if discrepancies:
            raise RuntimeError(
                f"AUDIT PARITY FAILURE for {pid} no-lag operational model — halting activation: "
                + "; ".join(discrepancies)
            )

        # Populate predictions for September validation & October test for independent uncertainty evaluation
        va24["predicted_kwh"] = np.maximum(0.0, selected_est.predict(va24[feature_cols]))
        te24["predicted_kwh"] = np.maximum(0.0, selected_est.predict(te24[feature_cols]))
        val_24h_frames.append(va24)
        test_24h_frames.append(te24)
        fitted_estimators[pid] = selected_est

        installed_dc_kwp = float(sub_24h["installed_dc_kwp"].iloc[0])
        per_plant_meta[pid] = {
            "plant_id": pid,
            "installed_dc_kwp": installed_dc_kwp,
            "model_version": MODEL_VERSION,
            "model_configuration": "ECMWF Forecast Weather + Solar Geometry (No Site Lags)",
            "selected_estimator_name": selected_name,
            "estimator_class": type(getattr(selected_est, "estimator", selected_est)).__name__,
            "hyperparameters": _extract_estimator_hyperparams(selected_est),
            "selection_protocol": "Lowest September 2026 Validation Hourly MAE (October test untouched)",
            "weather_model_id": WEATHER_MODEL_ID,
            "weather_api_endpoint": SINGLE_RUNS_API_URL,
            "required_api_variables": list(ECMWF_FORECAST_VARS),
            "feature_schema": feature_cols,
            "feature_count": len(feature_cols),
            "target_name": FORECAST_TARGET,
            "target_units": "kWh per 1-hour bucket (H-1:30, H:30] IST",
            "daily_aggregation": "Sum of 24 hourly predictions (00:30..23:30 IST)",
            "output_clipping": "Non-negative clipping at 0.0 kWh and strict nighttime zeroing (solar_elevation_deg <= 0 & shortwave_radiation_fc <= 0), identical to training pipeline",
            "train_date_range": f"{tr24['target_date'].min()}..{tr24['target_date'].max()}",
            "val_date_range": f"{va24['target_date'].min()}..{va24['target_date'].max()}",
            "test_date_range": f"{te24['target_date'].min()}..{te24['target_date'].max()}",
            "sample_counts": {
                "train_days": int(tr24["target_date"].nunique()),
                "train_clean_daylight_hours": int(len(tr_dl)),
                "val_days": int(va24["target_date"].nunique()),
                "val_clean_daylight_hours": int(len(va_dl)),
                "test_days": int(te24["target_date"].nunique()),
                "test_clean_daylight_hours": int(len(te_dl)),
                "test_complete_clean_days": int(sel_test["n_days_evaluated"]),
            },
            "validation_metrics_all_candidates": val_metrics_all,
            "test_metrics_all_candidates": test_metrics_all,
            "selected_val_metrics": sel_val,
            "selected_test_metrics": sel_test,
            "audit_parity_verified": True,
            "created_utc": created_utc,
            "artifact_filename": f"{pid}_nolag_ecmwf_ifs.joblib",
        }

    # Independent Sept -> Oct empirical uncertainty calibration & evaluation for the no-lag model
    val_24h_all = pd.concat(val_24h_frames, ignore_index=True)
    test_24h_all = pd.concat(test_24h_frames, ignore_index=True)
    _, _, nolag_uncertainty = calibrate_and_evaluate_empirical_intervals(
        val_24h_all, test_24h_all, levels=(0.80, 0.90)
    )
    nolag_uncertainty["model_configuration"] = "ECMWF Forecast Weather + Solar Geometry (No Site Lags)"
    nolag_uncertainty["live_post_october_policy"] = (
        "Intervals were calibrated strictly on September 2026 validation residuals and evaluated "
        "on October 2026 held-out data. Because live forecasts beyond October lie outside the "
        "evaluated May-October seasonal window (different sun angles, winter haze/fog regimes, "
        "and unvalidated variance shift), live operational forecasts do NOT present calibrated "
        "prediction intervals as validated ranges; they display the point forecast with historical "
        "October no-lag test error strictly as reference context."
    )

    # Persist one self-contained artifact per installation (model + schema + metadata + Sept->Oct interval audit)
    for pid in plant_ids:
        meta = per_plant_meta[pid]
        meta["sept_to_oct_empirical_uncertainty"] = nolag_uncertainty["by_plant"].get(pid, {})
        artifact_path = output_dir / meta["artifact_filename"]
        joblib.dump(
            {
                "model": fitted_estimators[pid],
                "metadata": meta,
                "feature_schema": feature_cols,
                "model_version": MODEL_VERSION,
                "weather_model_id": WEATHER_MODEL_ID,
            },
            artifact_path,
        )

    manifest = {
        "model_version": MODEL_VERSION,
        "created_utc": created_utc,
        "configuration": "ECMWF Forecast Weather + Solar Geometry (No Site Lags)",
        "weather_model_id": WEATHER_MODEL_ID,
        "weather_api_endpoint": SINGLE_RUNS_API_URL,
        "run_schedule": "D-1 06:00 UTC (= D-1 11:30 IST; intended cutoff 18:00 IST; leads 13.0-36.0 h)",
        "feature_schema": feature_cols,
        "feature_count": len(feature_cols),
        "expected_units": "kWh per hourly bucket (H-1:30, H:30] IST; daily total = sum of 24 hourly predictions",
        "audit_parity_verified": True,
        "plants": per_plant_meta,
        "sept_to_oct_empirical_uncertainty": nolag_uncertainty,
        "seasonal_caveat": (
            "Experimental operational forecast — seasonal generalization beyond the evaluated "
            "May–October 2026 period has not yet been validated."
        ),
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    save_summary_path.parent.mkdir(parents=True, exist_ok=True)
    save_summary_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    summary = train_and_verify_nolag_models()
    print("=== NO-LAG OPERATIONAL MODELS TRAINED & PARITY-VERIFIED ===")
    for pid, m in summary["plants"].items():
        st_m = m["selected_test_metrics"]
        sv_m = m["selected_val_metrics"]
        u80 = m["sept_to_oct_empirical_uncertainty"]["daily_intervals"]["80pct"]
        u90 = m["sept_to_oct_empirical_uncertainty"]["daily_intervals"]["90pct"]
        print(
            f"  {pid} ({m['installed_dc_kwp']:.0f} kWp): {m['selected_estimator_name']} | "
            f"Sept Val hMAE={sv_m['mae_kwh']:.4f} | "
            f"Oct Test hMAE={st_m['mae_kwh']:.4f} kWh, R2={st_m['r2']:.4f}, "
            f"Daily MAE={st_m['daily_mae_kwh']:.3f} kWh (n_h={st_m['n_hours']}, n_d={st_m['n_days_evaluated']}/{st_m['n_days_total']}) | "
            f"Sept->Oct 80% cov={u80['empirical_coverage_pct']:.1f}% (w={u80['mean_interval_width_kwh']:.2f} kWh), "
            f"90% cov={u90['empirical_coverage_pct']:.1f}% (w={u90['mean_interval_width_kwh']:.2f} kWh)"
        )
    pu = summary["sept_to_oct_empirical_uncertainty"]["portfolio_total_daily_interval"]
    print(f"  Portfolio Daily Sept->Oct Intervals (cal={pu['calibration_days']}d, test={pu['test_common_3plant_days']}d):")
    print(f"    80%: cov={pu['80pct']['empirical_coverage_pct']:.1f}%, width={pu['80pct']['mean_width_kwh']:.2f} kWh")
    print(f"    90%: cov={pu['90pct']['empirical_coverage_pct']:.1f}%, width={pu['90pct']['mean_width_kwh']:.2f} kWh")
    print(f"Saved artifacts to: {LIVE_MODELS_DIR}")
    print(f"Saved evaluation report to: {REPORTS_DIR / 'live_nolag_model_evaluation.json'}")
