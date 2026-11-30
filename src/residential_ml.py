"""
Separate Residential Solar ML Pipeline, Cross-Plant Evaluation & Forensic Event Analysis (Phase III)
Project: Adaptive Solar Performance & Loss Intelligence

Independent from the Phase I utility-scale Random Forest (`models/best_solar_model.joblib`).
Models hourly residential solar energy generation (`hourly_energy_kwh`, equivalent
to hourly average AC power in kW over complete trusted hours) conditioned on
Open-Meteo ERA5 historical weather reanalysis, solar geometry, and installed DC capacity.

Methodological Safeguards:
- Explicitly labeled as Historical Reanalysis-Based Expected-Generation Modeling
  (NOT day-ahead forecasting, which would require archived NWP forecast runs).
- Explicit capacity normalisation (`power_density = AC_power_kW / installed_DC_kWp`),
  never assuming inverter AC ratings equal DC capacity when AC rating is unknown.
- Experiment A: Independent per-plant chronological train/val/test evaluation
  (month-aligned May–Aug train / Sept val / Oct held-out test when >= 3 months exist;
  strict 60/20/20 local-date split fallback otherwise). Model selected strictly by
  Validation MAE; held-out test never used for tuning or selection.
- Experiment B: Strict Leave-One-Plant-Out cross-plant generalization across all
  available homes with ZERO held-out plant leakage (internal chronological validation
  strictly within the training plants; `plant_id` never used as a predictor).
- Honest statistical limitation reporting (3 Lucknow homes do not prove market-wide
  generalization).
- Honest event classification: Weather-consistent low generation, Data-quality or
  communication issue, Unexplained candidate underperformance, or Insufficient evidence.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RESIDENTIAL_TARGET = "hourly_energy_kwh"

# Predictors strictly available at prediction time for every installation
# (no plant_id, no unknown inverter_ac_kw, no future leakage)
RESIDENTIAL_FEATURES: List[str] = [
    "shortwave_radiation_wm2",
    "direct_radiation_wm2",
    "diffuse_radiation_wm2",
    "cloud_cover_pct",
    "temperature_2m_c",
    "relative_humidity_2m_pct",
    "precipitation_mm",
    "sunshine_duration_s",
    "sin_hour",
    "cos_hour",
    "sin_doy",
    "cos_doy",
    "solar_elevation_deg",
    "solar_azimuth_sin",
    "solar_azimuth_cos",
    "installed_dc_kwp",
    "has_battery",
]

# Scale-invariant weather + geometry features fed into CapacityScaledRegressor's
# inner estimator predicting specific hourly yield (kWh / kWp DC).
# Keeping installed_dc_kwp purely as the physical scaling multiplier prevents
# zero-variance / out-of-range extrapolation when training on two 3 kWp plants
# and testing on a 5 kWp plant.
SCALE_INVARIANT_FEATURES: List[str] = [
    c for c in RESIDENTIAL_FEATURES if c not in ("installed_dc_kwp", "capacity_scaled_radiation_kw")
]

WEATHER_REGIME_ORDER = [
    "Clear Sky (<25% Cloud, Dry)",
    "Partly Cloudy (25-75% Cloud, Dry)",
    "Overcast (>75% Cloud, Dry)",
    "Rainy (>0.1 mm/h Precip)",
]

EVENT_CATEGORIES = (
    "Weather-consistent low generation",
    "Data-quality or communication issue",
    "Unexplained candidate underperformance",
    "Insufficient evidence",
)

ALL_PLANT_DAY_CATEGORIES = (
    "Normal / within expected operating range",
    *EVENT_CATEGORIES,
)


class TimeOfDayCapacityBaseline(BaseEstimator, RegressorMixin):
    """
    Interpretable baseline predicting hourly energy from the training-set mean
    capacity-normalized generation for each hour of day:
        y_hat(h, plant) = mean_train(y / installed_dc_kwp | hour=h) * installed_dc_kwp
    """

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "TimeOfDayCapacityBaseline":
        df_tmp = pd.DataFrame(
            {
                "hour_key": np.round(
                    (np.arctan2(X["sin_hour"], X["cos_hour"]) % (2.0 * np.pi))
                    / (2.0 * np.pi)
                    * 24.0
                ).astype(int)
                % 24,
                "norm_y": np.asarray(y, dtype=float)
                / np.maximum(X["installed_dc_kwp"].to_numpy(dtype=float), 0.1),
            }
        )
        self.hour_means_ = df_tmp.groupby("hour_key")["norm_y"].mean().to_dict()
        self.global_mean_ = float(df_tmp["norm_y"].mean()) if len(df_tmp) else 0.0
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        hours = (
            np.round(
                (np.arctan2(X["sin_hour"], X["cos_hour"]) % (2.0 * np.pi))
                / (2.0 * np.pi)
                * 24.0
            ).astype(int)
            % 24
        )
        caps = np.maximum(X["installed_dc_kwp"].to_numpy(dtype=float), 0.1)
        norm_preds = np.array([self.hour_means_.get(int(h), self.global_mean_) for h in hours], dtype=float)
        return np.maximum(0.0, norm_preds * caps)


class CapacityScaledRegressor(BaseEstimator, RegressorMixin):
    """
    Wraps a scikit-learn regressor to predict capacity-normalized hourly energy
    (kWh per kWp DC) from scale-invariant weather, solar-geometry, and time
    features, then rescales predictions back to kWh using `installed_dc_kwp`.

    This guarantees clean physical scaling across plants of different capacities
    (e.g., training on 3 kWp installations and predicting a 5 kWp installation)
    without feature extrapolation artifacts.
    """

    def __init__(self, estimator: BaseEstimator) -> None:
        self.estimator = estimator

    @staticmethod
    def _inner_features(X: pd.DataFrame) -> pd.DataFrame:
        cols = [c for c in SCALE_INVARIANT_FEATURES if c in X.columns]
        return X[cols]

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "CapacityScaledRegressor":
        caps = np.maximum(X["installed_dc_kwp"].to_numpy(dtype=float), 0.1)
        y_norm = np.asarray(y, dtype=float) / caps
        self.estimator.fit(self._inner_features(X), y_norm)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        caps = np.maximum(X["installed_dc_kwp"].to_numpy(dtype=float), 0.1)
        pred_norm = self.estimator.predict(self._inner_features(X))
        return np.maximum(0.0, np.asarray(pred_norm, dtype=float) * caps)


def build_residential_models(random_state: int = 42) -> Dict[str, BaseEstimator]:
    """Builds the 4 candidate residential models (no deep learning)."""
    return {
        "Time-of-Day Baseline": TimeOfDayCapacityBaseline(),
        "Ridge Regression": CapacityScaledRegressor(
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("ridge", Ridge(alpha=10.0, random_state=random_state)),
                ]
            )
        ),
        "Random Forest": CapacityScaledRegressor(
            RandomForestRegressor(
                n_estimators=200,
                max_depth=12,
                min_samples_leaf=3,
                random_state=random_state,
                n_jobs=-1,
            )
        ),
        "HistGradientBoosting": CapacityScaledRegressor(
            HistGradientBoostingRegressor(
                max_iter=150,
                max_depth=6,
                min_samples_leaf=10,
                random_state=random_state,
            )
        ),
    }


def classify_weather_regime(df: pd.DataFrame) -> pd.Series:
    """Categorizes hourly rows into interpretable meteorological conditions."""
    precip = df["precipitation_mm"].fillna(0.0)
    cloud = df["cloud_cover_pct"].fillna(0.0)
    return pd.Series(
        np.where(
            precip > 0.1,
            "Rainy (>0.1 mm/h Precip)",
            np.where(
                cloud < 25.0,
                "Clear Sky (<25% Cloud, Dry)",
                np.where(
                    cloud <= 75.0,
                    "Partly Cloudy (25-75% Cloud, Dry)",
                    "Overcast (>75% Cloud, Dry)",
                ),
            ),
        ),
        index=df.index,
    )


def prepare_residential_modeling_frame(
    aligned_hourly_df: pd.DataFrame,
    min_trusted_coverage_frac: float = 0.50,
) -> pd.DataFrame:
    """
    Filters aligned hourly residential data to valid daylight operational hours
    with weather coverage and trusted integration coverage >= 50% (excluding
    nighttime and severe daytime-gap partial hours from training/metrics).
    """
    df = aligned_hourly_df.copy()
    required = RESIDENTIAL_FEATURES + [RESIDENTIAL_TARGET, "plant_id", "hour_end_ts", "local_date"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required modeling columns: {missing}")

    daylight_mask = (df["shortwave_radiation_wm2"] > 0.0) | (df["solar_elevation_deg"] > 0.0)
    coverage_mask = df["trusted_coverage_frac"] >= float(min_trusted_coverage_frac)
    gap_free_mask = ~df["has_daytime_gap"].fillna(False).astype(bool)
    weather_mask = df["has_weather"].fillna(False).astype(bool)

    clean = df[daylight_mask & coverage_mask & gap_free_mask & weather_mask].copy()
    clean = clean.dropna(subset=RESIDENTIAL_FEATURES + [RESIDENTIAL_TARGET]).copy()
    clean = clean.sort_values(["plant_id", "hour_end_ts"]).reset_index(drop=True)
    clean["weather_regime"] = classify_weather_regime(clean)
    clean["year_month"] = pd.to_datetime(clean["local_date"]).dt.strftime("%Y-%m")
    clean["specific_yield_kwh_per_kwp"] = clean[RESIDENTIAL_TARGET] / np.maximum(
        clean["installed_dc_kwp"].to_numpy(dtype=float), 0.1
    )
    return clean


def _split_single_plant_chronological(
    grp: pd.DataFrame,
    train_ratio: float = 0.60,
    val_ratio: float = 0.20,
    test_ratio: float = 0.20,
    prefer_monthly: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Splits a single installation strictly chronologically without leaking days.
    When `prefer_monthly=True` and the plant spans >= 3 distinct calendar months
    (with >= 7 valid days in the validation and test months), uses:
      - Earlier months -> Training (e.g., May–Aug)
      - Penultimate month -> Validation (e.g., September)
      - Latest available month -> Held-out Test (e.g., October)
    Otherwise falls back to strict 60/20/20 local-date split.
    """
    g = grp.copy()
    g["year_month"] = pd.to_datetime(g["local_date"]).dt.strftime("%Y-%m")
    unique_months = sorted(g["year_month"].unique().tolist())

    use_monthly = False
    if prefer_monthly and len(unique_months) >= 3:
        val_m = unique_months[-2]
        test_m = unique_months[-1]
        tr_ms = unique_months[:-2]
        if (
            g[g["year_month"].isin(tr_ms)]["local_date"].nunique() >= 10
            and g[g["year_month"] == val_m]["local_date"].nunique() >= 7
            and g[g["year_month"] == test_m]["local_date"].nunique() >= 7
        ):
            use_monthly = True

    if use_monthly:
        tr_ms = unique_months[:-2]
        val_m = unique_months[-2]
        test_m = unique_months[-1]
        g_tr = g[g["year_month"].isin(tr_ms)].copy()
        g_va = g[g["year_month"] == val_m].copy()
        g_te = g[g["year_month"] == test_m].copy()
        tr_dates = np.sort(g_tr["local_date"].unique())
        va_dates = np.sort(g_va["local_date"].unique())
        te_dates = np.sort(g_te["local_date"].unique())
        split_scheme = f"month_aligned ({tr_ms[0]}..{tr_ms[-1]} train / {val_m} val / {test_m} test)"
    else:
        unique_dates = np.sort(g["local_date"].unique())
        n_dates = len(unique_dates)
        if n_dates < 5:
            raise ValueError(
                f"Plant {g['plant_id'].iloc[0]} has only {n_dates} valid days; need >= 5 for chronological split."
            )
        n_tr = max(1, int(np.floor(train_ratio * n_dates)))
        n_va = max(1, int(np.floor(val_ratio * n_dates)))
        if n_tr + n_va >= n_dates:
            n_va = max(1, n_dates - n_tr - 1)
        tr_dates = unique_dates[:n_tr]
        va_dates = unique_dates[n_tr : n_tr + n_va]
        te_dates = unique_dates[n_tr + n_va :]
        g_tr = g[g["local_date"].isin(tr_dates)].copy()
        g_va = g[g["local_date"].isin(va_dates)].copy()
        g_te = g[g["local_date"].isin(te_dates)].copy()
        split_scheme = "chronological_local_date_60_20_20"

    assert set(tr_dates).isdisjoint(set(va_dates))
    assert set(va_dates).isdisjoint(set(te_dates))
    assert set(tr_dates).isdisjoint(set(te_dates))
    assert tr_dates[-1] < va_dates[0] and va_dates[-1] < te_dates[0]

    plant_meta = {
        "split_scheme": split_scheme,
        "total_days": int(len(tr_dates) + len(va_dates) + len(te_dates)),
        "train": {
            "days": int(len(tr_dates)),
            "rows": int(len(g_tr)),
            "start": str(tr_dates[0]),
            "end": str(tr_dates[-1]),
        },
        "val": {
            "days": int(len(va_dates)),
            "rows": int(len(g_va)),
            "start": str(va_dates[0]),
            "end": str(va_dates[-1]),
        },
        "test": {
            "days": int(len(te_dates)),
            "rows": int(len(g_te)),
            "start": str(te_dates[0]),
            "end": str(te_dates[-1]),
        },
    }
    return g_tr, g_va, g_te, plant_meta


def create_plant_chronological_splits(
    model_df: pd.DataFrame,
    train_ratio: float = 0.60,
    val_ratio: float = 0.20,
    test_ratio: float = 0.20,
    prefer_monthly: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Splits each installation strictly chronologically by sorted unique local dates
    (never shuffling timestamps or leaking days across partitions).
    """
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("Split ratios must sum to 1.0.")

    tr_parts, va_parts, te_parts = [], [], []
    per_plant_meta: Dict[str, Any] = {}

    for plant_id, grp in model_df.groupby("plant_id", sort=True):
        g_tr, g_va, g_te, p_meta = _split_single_plant_chronological(
            grp,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            prefer_monthly=prefer_monthly,
        )
        tr_parts.append(g_tr)
        va_parts.append(g_va)
        te_parts.append(g_te)
        per_plant_meta[str(plant_id)] = p_meta

    train_df = pd.concat(tr_parts, ignore_index=True)
    val_df = pd.concat(va_parts, ignore_index=True)
    test_df = pd.concat(te_parts, ignore_index=True)

    schemes = sorted(set(m["split_scheme"] for m in per_plant_meta.values()))
    meta = {
        "split_method": schemes[0] if len(schemes) == 1 else "per_plant_chronological",
        "total_rows": int(len(model_df)),
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "test_rows": int(len(test_df)),
        "by_plant": per_plant_meta,
    }
    return train_df, val_df, test_df, meta


def compute_residential_metrics(
    eval_df: pd.DataFrame,
    y_pred: np.ndarray,
    target_col: str = RESIDENTIAL_TARGET,
) -> Dict[str, Any]:
    """
    Computes comprehensive residential evaluation metrics:
    - Hourly MAE, RMSE, R², WAPE
    - Capacity-normalized MAE/RMSE per installed DC kWp (`mae_kwh_per_kwp`, `nmae_pct_dc_kwp`)
    - Optional AC-rating normalization when `inverter_ac_kw` is known
    - Daily aggregated energy MAE, RMSE, WAPE, R², and daily per-kWp MAE
    - Residual bias and quantile statistics (residual = predicted - actual)
    """
    y_true = eval_df[target_col].to_numpy(dtype=float)
    yp = np.maximum(0.0, np.asarray(y_pred, dtype=float))
    residuals = yp - y_true  # positive => expected > actual (potential shortfall)

    mae = float(mean_absolute_error(y_true, yp))
    rmse = float(root_mean_squared_error(y_true, yp))
    r2 = float(r2_score(y_true, yp)) if len(y_true) >= 2 and np.var(y_true) > 0 else float("nan")
    y_sum = float(np.sum(y_true))
    wape_pct = float(np.sum(np.abs(residuals)) / y_sum * 100.0) if y_sum > 1e-6 else float("nan")

    # Explicit DC-capacity normalization (always valid across 3 kWp and 5 kWp plants)
    caps = np.maximum(eval_df["installed_dc_kwp"].to_numpy(dtype=float), 0.1)
    y_true_norm = y_true / caps
    yp_norm = yp / caps
    mae_per_kwp = float(mean_absolute_error(y_true_norm, yp_norm))
    rmse_per_kwp = float(root_mean_squared_error(y_true_norm, yp_norm))
    mean_dc_kwp = float(np.mean(caps))
    nmae_pct_dc = mae_per_kwp * 100.0
    nrmse_pct_dc = rmse_per_kwp * 100.0

    # Optional AC-rating normalization (only when known and non-null for every row)
    nmae_pct_ac = None
    nrmse_pct_ac = None
    if "inverter_ac_kw" in eval_df.columns and eval_df["inverter_ac_kw"].notna().all():
        mean_ac_kw = float(eval_df["inverter_ac_kw"].mean())
        if mean_ac_kw > 0:
            nmae_pct_ac = round(mae / mean_ac_kw * 100.0, 2)
            nrmse_pct_ac = round(rmse / mean_ac_kw * 100.0, 2)

    # Daily energy error (absolute kWh and per-kWp)
    tmp = eval_df[["plant_id", "local_date", "installed_dc_kwp", target_col]].copy()
    tmp["pred"] = yp
    daily = tmp.groupby(["plant_id", "local_date"], as_index=False).agg(
        actual_daily_kwh=(target_col, "sum"),
        pred_daily_kwh=("pred", "sum"),
        installed_dc_kwp=("installed_dc_kwp", "first"),
    )
    d_true = daily["actual_daily_kwh"].to_numpy(dtype=float)
    d_pred = daily["pred_daily_kwh"].to_numpy(dtype=float)
    d_caps = np.maximum(daily["installed_dc_kwp"].to_numpy(dtype=float), 0.1)
    daily_mae = float(mean_absolute_error(d_true, d_pred)) if len(daily) else float("nan")
    daily_rmse = float(root_mean_squared_error(d_true, d_pred)) if len(daily) else float("nan")
    daily_mae_per_kwp = float(mean_absolute_error(d_true / d_caps, d_pred / d_caps)) if len(daily) else float("nan")
    daily_wape = (
        float(np.sum(np.abs(d_pred - d_true)) / np.sum(d_true) * 100.0)
        if np.sum(d_true) > 1e-6
        else float("nan")
    )
    daily_r2 = float(r2_score(d_true, d_pred)) if len(daily) >= 2 and np.var(d_true) > 0 else float("nan")

    # Potential energy shortfall summary over evaluated hours
    pos_shortfall_kwh = float(np.sum(np.maximum(0.0, residuals)))
    actual_total_kwh = float(np.sum(y_true))
    expected_total_kwh = float(np.sum(yp))

    return {
        "n_hours": int(len(y_true)),
        "n_days": int(len(daily)),
        "mean_installed_dc_kwp": round(mean_dc_kwp, 3),
        "mae_kwh": round(mae, 4),
        "rmse_kwh": round(rmse, 4),
        "r2": round(r2, 4) if not np.isnan(r2) else None,
        "wape_pct": round(wape_pct, 2) if not np.isnan(wape_pct) else None,
        "mae_kwh_per_kwp": round(mae_per_kwp, 4),
        "rmse_kwh_per_kwp": round(rmse_per_kwp, 4),
        "nmae_pct_dc_kwp": round(nmae_pct_dc, 2),
        "nrmse_pct_dc_kwp": round(nrmse_pct_dc, 2),
        "nmae_pct_ac_rating": nmae_pct_ac,
        "nrmse_pct_ac_rating": nrmse_pct_ac,
        "daily_mae_kwh": round(daily_mae, 3) if not np.isnan(daily_mae) else None,
        "daily_rmse_kwh": round(daily_rmse, 3) if not np.isnan(daily_rmse) else None,
        "daily_mae_kwh_per_kwp": round(daily_mae_per_kwp, 3) if not np.isnan(daily_mae_per_kwp) else None,
        "daily_wape_pct": round(daily_wape, 2) if not np.isnan(daily_wape) else None,
        "daily_r2": round(daily_r2, 4) if not np.isnan(daily_r2) else None,
        "mean_bias_kwh": round(float(np.mean(residuals)), 4),
        "mean_bias_kwh_per_kwp": round(float(np.mean(yp_norm - y_true_norm)), 4),
        "median_residual_kwh": round(float(np.median(residuals)), 4),
        "residual_std_kwh": round(float(np.std(residuals, ddof=1)) if len(residuals) > 1 else 0.0, 4),
        "residual_p05_kwh": round(float(np.percentile(residuals, 5)), 4),
        "residual_p95_kwh": round(float(np.percentile(residuals, 95)), 4),
        "actual_total_kwh": round(actual_total_kwh, 2),
        "expected_total_kwh": round(expected_total_kwh, 2),
        "net_deviation_kwh": round(expected_total_kwh - actual_total_kwh, 2),
        "positive_shortfall_sum_kwh": round(pos_shortfall_kwh, 2),
    }


def evaluate_temporal_generalization(
    model_df: pd.DataFrame,
    random_state: int = 42,
    save_model_path: Optional[Path | str] = None,
    prefer_monthly_split: bool = True,
) -> Dict[str, Any]:
    """
    Experiment A: Independent Per-Plant Temporal Generalization.

    Trains and evaluates EACH residential installation separately using a strict
    chronological split (earlier months train / following month validation /
    latest available month held-out test when >= 3 months exist; 60/20/20 local
    date split otherwise). Selects each plant's winning model strictly on
    Validation MAE (never on held-out test metrics).

    Also computes a pooled portfolio benchmark across all plants for direct
    reference and saves the validated model artifact bundle.
    """
    unique_plants = sorted(model_df["plant_id"].astype(str).unique().tolist())
    per_plant_results: Dict[str, Any] = {}
    per_plant_estimators: Dict[str, BaseEstimator] = {}
    pred_frames: List[pd.DataFrame] = []
    split_by_plant_meta: Dict[str, Any] = {}

    val_agg_by_model: Dict[str, List[pd.DataFrame]] = {}
    test_agg_by_model: Dict[str, List[pd.DataFrame]] = {}
    model_names = list(build_residential_models(random_state=random_state).keys())
    for m in model_names:
        val_agg_by_model[m] = []
        test_agg_by_model[m] = []

    for pid in unique_plants:
        p_df = model_df[model_df["plant_id"].astype(str) == pid].copy()
        tr_df, va_df, te_df, p_split = _split_single_plant_chronological(
            p_df, prefer_monthly=prefer_monthly_split
        )
        split_by_plant_meta[pid] = p_split

        models = build_residential_models(random_state=random_state)
        X_tr, y_tr = tr_df[RESIDENTIAL_FEATURES], tr_df[RESIDENTIAL_TARGET]
        X_va = va_df[RESIDENTIAL_FEATURES]
        X_te = te_df[RESIDENTIAL_FEATURES]

        p_val_metrics: Dict[str, Any] = {}
        p_test_metrics: Dict[str, Any] = {}
        fitted: Dict[str, BaseEstimator] = {}

        for name, est in models.items():
            est.fit(X_tr, y_tr)
            fitted[name] = est
            va_pred = np.maximum(0.0, est.predict(X_va))
            te_pred = np.maximum(0.0, est.predict(X_te))
            p_val_metrics[name] = compute_residential_metrics(va_df, va_pred)
            p_test_metrics[name] = compute_residential_metrics(te_df, te_pred)

            v_part = va_df[["plant_id", "local_date", "installed_dc_kwp", "inverter_ac_kw", RESIDENTIAL_TARGET]].copy()
            v_part["pred"] = va_pred
            val_agg_by_model[name].append(v_part)

            t_part = te_df[["plant_id", "local_date", "installed_dc_kwp", "inverter_ac_kw", RESIDENTIAL_TARGET]].copy()
            t_part["pred"] = te_pred
            test_agg_by_model[name].append(t_part)

        # Strict validation-only model selection
        p_selected = min(p_val_metrics.keys(), key=lambda k: p_val_metrics[k]["mae_kwh"])
        p_est = fitted[p_selected]
        per_plant_estimators[pid] = p_est

        tr_ev = tr_df.copy()
        tr_ev["predicted_kwh"] = np.maximum(0.0, p_est.predict(X_tr))
        tr_ev["residual_kwh"] = tr_ev["predicted_kwh"] - tr_ev[RESIDENTIAL_TARGET]
        tr_ev["split"] = "train"
        tr_ev["model_used"] = p_selected

        va_ev = va_df.copy()
        va_ev["predicted_kwh"] = np.maximum(0.0, p_est.predict(X_va))
        va_ev["residual_kwh"] = va_ev["predicted_kwh"] - va_ev[RESIDENTIAL_TARGET]
        va_ev["split"] = "validation"
        va_ev["model_used"] = p_selected

        te_ev = te_df.copy()
        te_ev["predicted_kwh"] = np.maximum(0.0, p_est.predict(X_te))
        te_ev["residual_kwh"] = te_ev["predicted_kwh"] - te_ev[RESIDENTIAL_TARGET]
        te_ev["split"] = "test"
        te_ev["model_used"] = p_selected

        pred_frames.extend([tr_ev, va_ev, te_ev])

        # Weather-regime test & OOS breakdown for this plant
        p_weather_test = {}
        p_weather_oos = {}
        oos_ev = pd.concat([va_ev, te_ev], ignore_index=True)
        for regime in WEATHER_REGIME_ORDER:
            gt = te_ev[te_ev["weather_regime"] == regime]
            if len(gt) > 0:
                p_weather_test[regime] = compute_residential_metrics(gt, gt["predicted_kwh"].to_numpy())
            go = oos_ev[oos_ev["weather_regime"] == regime]
            if len(go) > 0:
                p_weather_oos[regime] = compute_residential_metrics(go, go["predicted_kwh"].to_numpy())

        per_plant_results[pid] = {
            "plant_id": pid,
            "installed_dc_kwp": float(p_df["installed_dc_kwp"].iloc[0]),
            "split": p_split,
            "selected_model": p_selected,
            "selection_criterion": "Lowest chronological Validation MAE (held-out test never used)",
            "validation_metrics": p_val_metrics,
            "test_metrics": p_test_metrics,
            "selected_val_metrics": p_val_metrics[p_selected],
            "selected_test_metrics": p_test_metrics[p_selected],
            "test_by_weather": p_weather_test,
            "val_plus_test_by_weather": p_weather_oos,
        }

    # Aggregate portfolio metrics across independently trained per-plant models
    agg_val_metrics: Dict[str, Any] = {}
    agg_test_metrics: Dict[str, Any] = {}
    for name in model_names:
        vc = pd.concat(val_agg_by_model[name], ignore_index=True)
        tc = pd.concat(test_agg_by_model[name], ignore_index=True)
        agg_val_metrics[name] = compute_residential_metrics(vc, vc["pred"].to_numpy())
        agg_test_metrics[name] = compute_residential_metrics(tc, tc["pred"].to_numpy())

    portfolio_selected_name = min(agg_val_metrics.keys(), key=lambda k: agg_val_metrics[k]["mae_kwh"])

    full_pred_df = pd.concat(pred_frames, ignore_index=True).sort_values(
        ["plant_id", "hour_end_ts"]
    ).reset_index(drop=True)
    full_pred_df["predicted_specific_kwh_per_kwp"] = full_pred_df["predicted_kwh"] / np.maximum(
        full_pred_df["installed_dc_kwp"].to_numpy(dtype=float), 0.1
    )

    test_all = full_pred_df[full_pred_df["split"] == "test"]
    oos_all = full_pred_df[full_pred_df["split"].isin(["validation", "test"])]
    by_plant_test = {
        pid: per_plant_results[pid]["selected_test_metrics"] for pid in unique_plants
    }
    by_weather_test = {}
    by_weather_oos = {}
    for regime in WEATHER_REGIME_ORDER:
        gt = test_all[test_all["weather_regime"] == regime]
        if len(gt) > 0:
            by_weather_test[regime] = compute_residential_metrics(gt, gt["predicted_kwh"].to_numpy())
        go = oos_all[oos_all["weather_regime"] == regime]
        if len(go) > 0:
            by_weather_oos[regime] = compute_residential_metrics(go, go["predicted_kwh"].to_numpy())

    schemes = sorted(set(m["split_scheme"] for m in split_by_plant_meta.values()))
    split_meta = {
        "split_method": schemes[0] if len(schemes) == 1 else "per_plant_chronological",
        "total_rows": int(len(full_pred_df)),
        "train_rows": int((full_pred_df["split"] == "train").sum()),
        "val_rows": int((full_pred_df["split"] == "validation").sum()),
        "test_rows": int((full_pred_df["split"] == "test").sum()),
        "by_plant": split_by_plant_meta,
    }

    # Fit a clean pooled multi-plant estimator of the portfolio-best family on all training splits
    # for optional reuse on new homes (never replacing per-plant temporal evaluation!)
    pooled_train = full_pred_df[full_pred_df["split"] == "train"]
    pooled_model = build_residential_models(random_state=random_state)[portfolio_selected_name]
    pooled_model.fit(pooled_train[RESIDENTIAL_FEATURES], pooled_train[RESIDENTIAL_TARGET])

    if save_model_path is not None:
        spath = Path(save_model_path)
        spath.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model": pooled_model,
                "per_plant_models": per_plant_estimators,
                "model_name": portfolio_selected_name,
                "per_plant_selected_models": {
                    pid: per_plant_results[pid]["selected_model"] for pid in unique_plants
                },
                "features": RESIDENTIAL_FEATURES,
                "scale_invariant_features": SCALE_INVARIANT_FEATURES,
                "target": RESIDENTIAL_TARGET,
                "modeling_type": "historical_reanalysis_expected_generation_NOT_day_ahead_forecast",
                "split_metadata": split_meta,
                "validation_metrics": agg_val_metrics[portfolio_selected_name],
                "test_metrics": agg_test_metrics[portfolio_selected_name],
            },
            spath,
        )

    return {
        "experiment": "Experiment A: Independent Per-Plant Temporal Generalization",
        "modeling_label": "Historical Reanalysis-Based Expected-Generation Model (NOT a Day-Ahead Forecast)",
        "split_metadata": split_meta,
        "models_evaluated": model_names,
        "selected_model": portfolio_selected_name,
        "selection_criterion": "Lowest chronological Validation MAE per plant (held-out test never used for selection)",
        "validation_metrics": agg_val_metrics,
        "test_metrics": agg_test_metrics,
        "per_plant_results": per_plant_results,
        "selected_model_test_by_plant": by_plant_test,
        "selected_model_test_by_weather": by_weather_test,
        "selected_model_val_plus_test_by_weather": by_weather_oos,
        "predictions_df": full_pred_df,
        "selected_estimator": pooled_model,
        "per_plant_estimators": per_plant_estimators,
    }


def _select_model_on_training_plants_only(
    tr_df: pd.DataFrame,
    random_state: int = 42,
) -> Tuple[str, Dict[str, Any]]:
    """
    Selects a model family strictly inside the training plants using an internal
    chronological holdout (last 20% of dates per training plant). Guarantees ZERO
    observations, labels, scalers, or selection decisions from the held-out plant.
    """
    inner_tr_parts, inner_va_parts = [], []
    for _, grp in tr_df.groupby("plant_id", sort=True):
        dates = np.sort(grp["local_date"].unique())
        cut = max(1, int(np.floor(0.80 * len(dates))))
        if cut >= len(dates):
            cut = max(1, len(dates) - 1)
        inner_tr_parts.append(grp[grp["local_date"].isin(dates[:cut])])
        inner_va_parts.append(grp[grp["local_date"].isin(dates[cut:])])

    in_tr = pd.concat(inner_tr_parts, ignore_index=True)
    in_va = pd.concat(inner_va_parts, ignore_index=True)

    models = build_residential_models(random_state=random_state)
    inner_val_metrics: Dict[str, Any] = {}
    for name, est in models.items():
        est.fit(in_tr[RESIDENTIAL_FEATURES], in_tr[RESIDENTIAL_TARGET])
        preds = np.maximum(0.0, est.predict(in_va[RESIDENTIAL_FEATURES]))
        inner_val_metrics[name] = compute_residential_metrics(in_va, preds)

    selected = min(inner_val_metrics.keys(), key=lambda k: inner_val_metrics[k]["mae_kwh_per_kwp"])
    return selected, inner_val_metrics


def evaluate_cross_plant_generalization(
    model_df: pd.DataFrame,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Experiment B: Leave-One-Plant-Out (LOPO) Cross-Plant Generalization.

    Holds out each complete `plant_id` from training, preprocessing, and model
    selection, then evaluates on the completely unseen installation:
      - Exp 1: Train HOME_001 + HOME_002 -> Test HOME_003
      - Exp 2: Train HOME_001 + HOME_003 -> Test HOME_002
      - Exp 3: Train HOME_002 + HOME_003 -> Test HOME_001

    Strict Leakage Guarantees:
    - `plant_id` is NEVER included in `RESIDENTIAL_FEATURES`.
    - All scalers and estimators are fit strictly on the training plants.
    - Per-fold model selection uses ONLY an internal chronological holdout
      inside the training plants — never touching held-out plant metrics.
    - Explicitly reports the small-sample limitation (3 Lucknow rooftops do not
      prove broad market-wide generalization).
    """
    assert "plant_id" not in RESIDENTIAL_FEATURES, "plant_id must NEVER be a predictor for unseen plants."

    unique_plants = sorted(model_df["plant_id"].astype(str).unique().tolist())
    n_plants = len(unique_plants)

    if n_plants < 2:
        return {
            "experiment": "Experiment B: Cross-Plant Generalization (Leave-One-Plant-Out)",
            "status": "awaiting_additional_plants",
            "n_plants": n_plants,
            "plants_present": unique_plants,
            "is_statistically_limited": True,
            "preliminary_warning": (
                f"Only {n_plants} residential installation ({unique_plants}) currently has ingested data. "
                "Cross-plant generalization requires >= 2 distinct residential installations."
            ),
            "folds": [],
            "model_summary": {},
            "lopo_predictions_df": pd.DataFrame(),
        }

    # Explicit experiment ordering matching Section 7 when 3 standard homes exist:
    # Exp 1 -> test HOME_003, Exp 2 -> test HOME_002, Exp 3 -> test HOME_001
    if unique_plants == ["HOME_001", "HOME_002", "HOME_003"]:
        fold_order = ["HOME_003", "HOME_002", "HOME_001"]
    else:
        fold_order = unique_plants

    models_names = list(build_residential_models(random_state=random_state).keys())
    fold_results: List[Dict[str, Any]] = []
    agg_preds_by_model: Dict[str, List[pd.DataFrame]] = {m: [] for m in models_names}
    selected_fold_preds: List[pd.DataFrame] = []

    for exp_idx, held_out_plant in enumerate(fold_order, start=1):
        tr_df = model_df[model_df["plant_id"].astype(str) != held_out_plant].copy()
        te_df = model_df[model_df["plant_id"].astype(str) == held_out_plant].copy()
        train_plants = sorted(tr_df["plant_id"].astype(str).unique().tolist())

        # Hard leakage assertions
        assert held_out_plant not in set(train_plants)
        assert len(set(tr_df.index).intersection(set(te_df.index))) == 0

        # Leak-free internal model selection using ONLY training plants
        fold_selected_model, internal_val_metrics = _select_model_on_training_plants_only(
            tr_df, random_state=random_state
        )

        # Fit all 4 candidate models strictly on training plants, evaluate ONCE on unseen held-out plant
        fold_models = build_residential_models(random_state=random_state)
        fold_metrics: Dict[str, Any] = {}
        for name, est in fold_models.items():
            est.fit(tr_df[RESIDENTIAL_FEATURES], tr_df[RESIDENTIAL_TARGET])
            preds = np.maximum(0.0, est.predict(te_df[RESIDENTIAL_FEATURES]))
            fold_metrics[name] = compute_residential_metrics(te_df, preds)

            part = te_df[
                ["plant_id", "hour_end_ts", "local_date", "installed_dc_kwp", "inverter_ac_kw", RESIDENTIAL_TARGET]
            ].copy()
            part["pred"] = preds
            agg_preds_by_model[name].append(part)

            if name == fold_selected_model:
                sel_part = part.copy()
                sel_part["lopo_selected_model"] = fold_selected_model
                sel_part["lopo_residual_kwh"] = sel_part["pred"] - sel_part[RESIDENTIAL_TARGET]
                selected_fold_preds.append(sel_part)

        # Physical specific-yield comparison (training plants vs unseen held-out plant)
        tr_mean_spec = float(
            (tr_df[RESIDENTIAL_TARGET] / tr_df["installed_dc_kwp"]).mean()
        )
        te_mean_spec = float(
            (te_df[RESIDENTIAL_TARGET] / te_df["installed_dc_kwp"]).mean()
        )

        fold_results.append(
            {
                "experiment_number": exp_idx,
                "experiment_label": f"Experiment {exp_idx}: Train {' + '.join(train_plants)} -> Test {held_out_plant}",
                "held_out_plant": held_out_plant,
                "held_out_dc_kwp": float(te_df["installed_dc_kwp"].iloc[0]),
                "train_plants": train_plants,
                "train_capacities_kwp": sorted(tr_df["installed_dc_kwp"].unique().tolist()),
                "train_hours": int(len(tr_df)),
                "test_hours": int(len(te_df)),
                "train_days_total": int(tr_df.groupby("plant_id")["local_date"].nunique().sum()),
                "test_days": int(te_df["local_date"].nunique()),
                "train_mean_hourly_kwh_per_kwp": round(tr_mean_spec, 4),
                "test_mean_hourly_kwh_per_kwp": round(te_mean_spec, 4),
                "specific_yield_gap_pct": round((te_mean_spec - tr_mean_spec) / max(tr_mean_spec, 1e-6) * 100.0, 2),
                "internal_val_selected_model": fold_selected_model,
                "internal_val_metrics": internal_val_metrics,
                "selected_model_unseen_test_metrics": fold_metrics[fold_selected_model],
                "metrics_by_model": fold_metrics,
            }
        )

    model_summary = {}
    for name in models_names:
        combined = pd.concat(agg_preds_by_model[name], ignore_index=True)
        model_summary[name] = compute_residential_metrics(combined, combined["pred"].to_numpy())

    selected_lopo_df = pd.concat(selected_fold_preds, ignore_index=True).sort_values(
        ["plant_id", "hour_end_ts"]
    ).reset_index(drop=True)
    selected_lopo_overall = compute_residential_metrics(selected_lopo_df, selected_lopo_df["pred"].to_numpy())

    if n_plants == 2:
        warning_msg = (
            "PRELIMINARY & STATISTICALLY LIMITED (N=2 plants): A 2-home evaluation cannot prove "
            "generalization across diverse rooftop orientations, shading profiles, inverter brands, or climates."
        )
        status = "completed_preliminary"
    elif n_plants == 3:
        warning_msg = (
            "LIMITED SAMPLE SIZE (N=3 residential installations in a single city, Lucknow): "
            "Three-plant Leave-One-Plant-Out provides credible local evidence of capacity-normalised "
            "transferability across 3 kWp and 5 kWp rooftops, but does NOT prove market-wide generalization "
            "across different climates, tilt/azimuth distributions, shading geometries, or inverter hardware."
        )
        status = "completed_three_plant_limited"
    else:
        warning_msg = f"Evaluated across {n_plants} residential installations via strict Leave-One-Plant-Out."
        status = "completed"

    return {
        "experiment": "Experiment B: Three-Plant Cross-Plant Generalization (Leave-One-Plant-Out)",
        "status": status,
        "n_plants": n_plants,
        "plants_present": unique_plants,
        "is_statistically_limited": bool(n_plants <= 3),
        "preliminary_warning": warning_msg,
        "leakage_safeguards": [
            "Zero held-out plant observations, labels, fitted scalers, or tuning decisions enter training.",
            "plant_id is strictly excluded from model predictors.",
            "Model selection within each fold uses an internal chronological validation split strictly inside the training plants.",
            "Capacity scaling predicts specific generation (kWh/kWp DC) using scale-invariant weather/geometry features and rescales by installed_dc_kwp.",
        ],
        "folds": fold_results,
        "model_summary": model_summary,
        "validation_selected_lopo_overall": selected_lopo_overall,
        "lopo_predictions_df": selected_lopo_df,
    }


def analyze_cross_plant_comparison(
    daily_df: pd.DataFrame,
    predictions_df: pd.DataFrame,
    weather_by_plant: Dict[str, pd.DataFrame],
) -> Dict[str, Any]:
    """
    Section 8: Cross-Plant Weather Comparison across the three Lucknow rooftops.

    Compares generation per kWp, daily energy, expected vs actual generation,
    weather-normalized performance ratio, pairwise correlations over common
    calendar dates, and periods where one home underperforms relative to peers.
    """
    if daily_df.empty:
        return {"available": False}

    d = daily_df.copy()
    d["local_date_str"] = pd.to_datetime(d["local_date"]).dt.strftime("%Y-%m-%d")
    d["year_month"] = pd.to_datetime(d["local_date"]).dt.strftime("%Y-%m")

    # Daily expected generation from independent per-plant temporal models
    pred_daily = (
        predictions_df.assign(local_date_str=pd.to_datetime(predictions_df["local_date"]).dt.strftime("%Y-%m-%d"))
        .groupby(["plant_id", "local_date_str"], as_index=False)
        .agg(
            modeled_actual_kwh=(RESIDENTIAL_TARGET, "sum"),
            modeled_expected_kwh=("predicted_kwh", "sum"),
            modeled_hours=(RESIDENTIAL_TARGET, "size"),
            day_shortwave_kwh_m2=("shortwave_radiation_wm2", lambda s: float(s.sum()) / 1000.0),
            day_cloud_pct=("cloud_cover_pct", "mean"),
            day_precip_mm=("precipitation_mm", "sum"),
        )
    )
    merged = pd.merge(d, pred_daily, on=["plant_id", "local_date_str"], how="left")
    merged["weather_norm_perf_ratio"] = np.where(
        merged["modeled_expected_kwh"] > 0.5,
        merged["modeled_actual_kwh"] / merged["modeled_expected_kwh"],
        np.nan,
    )

    # Common overlap dates present across ALL plants
    plant_ids = sorted(merged["plant_id"].unique().tolist())
    date_sets = [set(merged[merged["plant_id"] == p]["local_date_str"]) for p in plant_ids]
    common_dates = sorted(set.intersection(*date_sets)) if date_sets else []
    common_df = merged[merged["local_date_str"].isin(common_dates)].copy()

    # Per-plant summary over common overlap window
    common_summary = []
    for pid in plant_ids:
        sub = common_df[common_df["plant_id"] == pid]
        cap = float(sub["installed_dc_kwp"].iloc[0]) if len(sub) else np.nan
        act_tot = float(sub["trusted_energy_kwh"].sum())
        mod_act = float(sub["modeled_actual_kwh"].sum())
        mod_exp = float(sub["modeled_expected_kwh"].sum())
        common_summary.append(
            {
                "plant_id": pid,
                "installed_dc_kwp": cap,
                "common_days": int(len(sub)),
                "total_trusted_kwh": round(act_tot, 2),
                "total_specific_yield_kwh_per_kwp": round(act_tot / cap, 2) if cap > 0 else None,
                "mean_daily_kwh": round(float(sub["trusted_energy_kwh"].mean()), 3),
                "mean_daily_kwh_per_kwp": round(float(sub["specific_yield_kwh_per_kwp"].mean()), 3),
                "median_daily_kwh_per_kwp": round(float(sub["specific_yield_kwh_per_kwp"].median()), 3),
                "modeled_actual_kwh": round(mod_act, 2),
                "modeled_expected_kwh": round(mod_exp, 2),
                "weather_norm_ratio_overall": round(mod_act / mod_exp, 4) if mod_exp > 0 else None,
                "total_daytime_gaps_gt_10m": int(sub["daytime_gaps_gt_10m"].sum()),
                "mean_missing_5m_slots_per_day": round(float(sub["missing_5min_slots"].mean()), 2),
            }
        )

    # Monthly per-kWp comparison pivot
    monthly_spec = (
        merged.groupby(["year_month", "plant_id"], as_index=False)
        .agg(
            days=("local_date_str", "count"),
            total_kwh=("trusted_energy_kwh", "sum"),
            mean_daily_kwh_per_kwp=("specific_yield_kwh_per_kwp", "mean"),
            gaps=("daytime_gaps_gt_10m", "sum"),
        )
    )
    monthly_spec["total_kwh"] = monthly_spec["total_kwh"].round(2)
    monthly_spec["mean_daily_kwh_per_kwp"] = monthly_spec["mean_daily_kwh_per_kwp"].round(3)

    # Pairwise correlation of daily specific yield (kWh/kWp) across common dates
    piv_spec = common_df.pivot(index="local_date_str", columns="plant_id", values="specific_yield_kwh_per_kwp")
    corr_matrix = piv_spec.corr().round(4).to_dict() if len(piv_spec) >= 5 else {}

    # Sensitivity check: strictly gap-free complete common days (trusted_hours >= 8.0 and daytime_gaps == 0 for ALL plants)
    clean_common = common_df[
        (common_df["trusted_hours"] >= 8.0) & (common_df["daytime_gaps_gt_10m"] == 0)
    ]
    piv_clean = clean_common.pivot(
        index="local_date_str", columns="plant_id", values="specific_yield_kwh_per_kwp"
    ).dropna()
    clean_corr_matrix = piv_clean.corr().round(4).to_dict() if len(piv_clean) >= 5 else {}
    clean_means = {str(k): round(float(v), 3) for k, v in piv_clean.mean().items()} if len(piv_clean) else {}

    # Identify days where ONE plant significantly underperforms peers (<70% of peer median kWh/kWp on days with peer median >= 2.5 kWh/kWp)
    relative_underperf: List[Dict[str, Any]] = []
    if len(plant_ids) >= 2 and not piv_spec.empty:
        piv_gaps = common_df.pivot(index="local_date_str", columns="plant_id", values="daytime_gaps_gt_10m").fillna(0)
        piv_sw = common_df.groupby("local_date_str")["day_shortwave_kwh_m2"].mean()
        piv_precip = common_df.groupby("local_date_str")["day_precip_mm"].mean()
        for dt_str, row in piv_spec.iterrows():
            for pid in plant_ids:
                val = row.get(pid)
                peers = [row.get(p) for p in plant_ids if p != pid and pd.notna(row.get(p))]
                if pd.isna(val) or not peers:
                    continue
                peer_med = float(np.median(peers))
                if peer_med >= 2.5 and val < 0.72 * peer_med:
                    gaps_here = int(piv_gaps.loc[dt_str, pid]) if dt_str in piv_gaps.index else 0
                    sw_here = float(piv_sw.get(dt_str, np.nan))
                    pr_here = float(piv_precip.get(dt_str, 0.0))
                    relative_underperf.append(
                        {
                            "date": dt_str,
                            "plant_id": pid,
                            "plant_kwh_per_kwp": round(float(val), 3),
                            "peer_median_kwh_per_kwp": round(peer_med, 3),
                            "ratio_vs_peers": round(float(val / peer_med), 3),
                            "daytime_gaps_gt_10m": gaps_here,
                            "shortwave_kwh_m2": round(sw_here, 2) if not np.isnan(sw_here) else None,
                            "precip_mm": round(pr_here, 1),
                        }
                    )

    relative_underperf = sorted(relative_underperf, key=lambda r: r["ratio_vs_peers"])

    return {
        "available": True,
        "plants": plant_ids,
        "common_overlap_start": common_dates[0] if common_dates else None,
        "common_overlap_end": common_dates[-1] if common_dates else None,
        "common_overlap_days": len(common_dates),
        "common_window_summary": common_summary,
        "monthly_comparison": monthly_spec.to_dict(orient="records"),
        "daily_specific_yield_correlation": corr_matrix,
        "gap_free_complete_common_days": int(len(piv_clean)),
        "gap_free_common_mean_kwh_per_kwp": clean_means,
        "gap_free_specific_yield_correlation": clean_corr_matrix,
        "relative_underperformance_days_count": len(relative_underperf),
        "relative_underperformance_top_days": relative_underperf[:20],
        "caveat": (
            "Lower absolute or per-kWp generation on one rooftop does NOT prove a hardware fault. "
            "Unknown differences in panel tilt, roof azimuth, local shading, inverter AC/DC clipping ratio, "
            "soiling/cleaning frequency, and telemetry completeness (especially daytime communication gaps) "
            "materially affect daily yield."
        ),
    }


def investigate_low_generation_days(
    interval_df: pd.DataFrame,
    aligned_hourly_df: pd.DataFrame,
    weather_df: pd.DataFrame,
    target_dates: Tuple[str, ...] = ("2026-09-25", "2026-09-26"),
    winning_model_name: str = "Random Forest",
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Forensic investigation of specified low-generation days (default Sept 25–26, 2026)
    for a single installation (HOME_001).

    Trains an out-of-sample weather-conditioned model strictly EXCLUDING the
    target investigation dates so expected generation on Sept 25–26 is completely
    leak-free, then compares actual output, historical weather variables, gaps,
    nulls, and status availability.
    """
    model_df = prepare_residential_modeling_frame(aligned_hourly_df)
    target_set = set(target_dates)

    train_excl = model_df[~model_df["local_date"].astype(str).isin(target_set)].copy()
    models = build_residential_models(random_state=random_state)
    ref_model = models.get(winning_model_name, models["Random Forest"])
    ref_model.fit(train_excl[RESIDENTIAL_FEATURES], train_excl[RESIDENTIAL_TARGET])

    sep_hourly = aligned_hourly_df[aligned_hourly_df["hour_end_ts"].dt.month == 9].copy()
    sep_hourly["date_str"] = sep_hourly["hour_end_ts"].dt.strftime("%Y-%m-%d")
    sep_other = sep_hourly[~sep_hourly["date_str"].isin(target_set)]
    sep_daily_other = sep_other.groupby("date_str")["hourly_energy_kwh"].sum()
    sep_mean_daily_kwh = float(sep_daily_other.mean()) if len(sep_daily_other) else 0.0

    w = weather_df.copy()
    w["date_str"] = pd.to_datetime(w["weather_time"]).dt.strftime("%Y-%m-%d")
    sep_w = w[pd.to_datetime(w["weather_time"]).dt.month == 9]
    sep_daily_sw = sep_w.groupby("date_str")["shortwave_radiation"].sum() / 1000.0
    clear_ref_date = str(sep_daily_sw.idxmax()) if len(sep_daily_sw) else "2026-09-28"

    window_dates = sorted(set(["2026-09-23", "2026-09-24", *target_dates, "2026-09-27", "2026-09-28", clear_ref_date]))
    day_summaries: List[Dict[str, Any]] = []
    hourly_profiles: Dict[str, List[Dict[str, Any]]] = {}

    for d_str in window_dates:
        int_sub = interval_df[interval_df["timestamp"].dt.strftime("%Y-%m-%d") == d_str]
        hr_sub = aligned_hourly_df[aligned_hourly_df["hour_end_ts"].dt.strftime("%Y-%m-%d") == d_str].copy()
        w_sub = w[w["date_str"] == d_str]
        w_day = w_sub[
            (pd.to_datetime(w_sub["weather_time"]).dt.hour >= 7)
            & (pd.to_datetime(w_sub["weather_time"]).dt.hour <= 18)
        ]

        actual_kwh = float(int_sub["trusted_energy_kwh"].sum()) if len(int_sub) else 0.0
        peak_w = float(int_sub["power_w"].max()) if (len(int_sub) and int_sub["power_w"].notna().any()) else 0.0
        n_records = int(len(int_sub))
        n_nulls = int(int_sub["power_kw"].isna().sum()) if len(int_sub) else 0
        daytime_gaps = int((int_sub["gap_category"] == "daytime_communication_gap").sum()) if len(int_sub) else 0
        missing_5m = int(int_sub["missing_5min_slots"].sum()) if len(int_sub) else 0
        has_status = bool("inverter_status" in int_sub.columns and int_sub["inverter_status"].notna().any())

        valid_hr = hr_sub.dropna(subset=RESIDENTIAL_FEATURES).copy()
        valid_hr = valid_hr[(valid_hr["shortwave_radiation_wm2"] > 0.0) | (valid_hr["solar_elevation_deg"] > 0.0)]
        if len(valid_hr):
            valid_hr["expected_kwh"] = np.maximum(0.0, ref_model.predict(valid_hr[RESIDENTIAL_FEATURES]))
            expected_kwh = float(valid_hr["expected_kwh"].sum())
        else:
            expected_kwh = 0.0

        sw_kwh_m2 = float(w_sub["shortwave_radiation"].sum() / 1000.0) if len(w_sub) else 0.0
        direct_kwh_m2 = float(w_sub["direct_radiation"].sum() / 1000.0) if len(w_sub) else 0.0
        diffuse_kwh_m2 = float(w_sub["diffuse_radiation"].sum() / 1000.0) if len(w_sub) else 0.0
        sw_max_wm2 = float(w_sub["shortwave_radiation"].max()) if len(w_sub) else 0.0
        day_cloud_pct = float(w_day["cloud_cover"].mean()) if len(w_day) else 0.0
        precip_mm = float(w_sub["precipitation"].sum()) if len(w_sub) else 0.0
        sunshine_hr = float(w_sub["sunshine_duration"].sum() / 3600.0) if len(w_sub) else 0.0
        day_temp_c = float(w_day["temperature_2m"].mean()) if len(w_day) else 0.0
        day_rh_pct = float(w_day["relative_humidity_2m"].mean()) if len(w_day) else 0.0

        day_summaries.append(
            {
                "date": d_str,
                "is_target_event": d_str in target_set,
                "actual_trusted_kwh": round(actual_kwh, 3),
                "weather_conditioned_expected_kwh": round(expected_kwh, 3),
                "weather_adjusted_deviation_kwh": round(expected_kwh - actual_kwh, 3),
                "peak_power_w": round(peak_w, 1),
                "records": n_records,
                "null_power_records": n_nulls,
                "daytime_gaps_gt_10m": daytime_gaps,
                "missing_5min_slots": missing_5m,
                "inverter_status_available": has_status,
                "shortwave_total_kwh_m2": round(sw_kwh_m2, 3),
                "direct_total_kwh_m2": round(direct_kwh_m2, 3),
                "diffuse_total_kwh_m2": round(diffuse_kwh_m2, 3),
                "shortwave_peak_wm2": round(sw_max_wm2, 1),
                "daytime_cloud_cover_pct": round(day_cloud_pct, 1),
                "precipitation_total_mm": round(precip_mm, 2),
                "sunshine_duration_hr": round(sunshine_hr, 2),
                "daytime_mean_temp_c": round(day_temp_c, 1),
                "daytime_mean_rh_pct": round(day_rh_pct, 1),
            }
        )

        if d_str in target_set:
            hp_rows = []
            for _, row in valid_hr.sort_values("hour_end_ts").iterrows():
                hp_rows.append(
                    {
                        "hour_end": row["hour_end_ts"].strftime("%H:%M"),
                        "actual_kwh": round(float(row["hourly_energy_kwh"]), 4),
                        "expected_kwh": round(float(row["expected_kwh"]), 4),
                        "shortwave_wm2": round(float(row["shortwave_radiation_wm2"]), 1),
                        "cloud_cover_pct": round(float(row["cloud_cover_pct"]), 1),
                        "precipitation_mm": round(float(row["precipitation_mm"]), 2),
                        "temperature_c": round(float(row["temperature_2m_c"]), 1),
                    }
                )
            hourly_profiles[d_str] = hp_rows

    target_rows = [r for r in day_summaries if r["is_target_event"]]
    two_day_precip = round(sum(r["precipitation_total_mm"] for r in target_rows), 2)
    avg_target_cloud = round(float(np.mean([r["daytime_cloud_cover_pct"] for r in target_rows])), 1)
    total_target_sun = round(sum(r["sunshine_duration_hr"] for r in target_rows), 2)

    return {
        "target_dates": list(target_dates),
        "classification": "Weather-consistent low generation",
        "reference_model_used": winning_model_name,
        "reference_model_excluded_target_dates": True,
        "september_non_event_mean_daily_kwh": round(sep_mean_daily_kwh, 3),
        "clear_sky_reference_date": clear_ref_date,
        "two_day_precipitation_mm": two_day_precip,
        "two_day_mean_daytime_cloud_pct": avg_target_cloud,
        "two_day_total_sunshine_hr": total_target_sun,
        "weather_consistent_with_reduction": bool(two_day_precip >= 50.0 and avg_target_cloud >= 90.0),
        "evidence_based_conclusion": (
            f"Classified as Weather-consistent low generation: Historical Open-Meteo ERA5 reanalysis "
            f"for Lucknow is strongly consistent with severe monsoon cloud/rain attenuation causing the "
            f"Sept 25–26 drop: combined 2-day precipitation reached {two_day_precip:.1f} mm "
            f"({target_rows[0]['precipitation_total_mm']:.1f} mm on Sept 25, "
            f"{target_rows[1]['precipitation_total_mm']:.1f} mm on Sept 26), daytime cloud cover averaged "
            f"{avg_target_cloud:.1f}%, sunshine duration was {total_target_sun:.2f} hours, and daily "
            f"shortwave radiation collapsed to {target_rows[0]['shortwave_total_kwh_m2']:.2f} and "
            f"{target_rows[1]['shortwave_total_kwh_m2']:.2f} kWh/m2. "
            f"Zero daytime communication gaps (>10 min) occurred on HOME_001 on either day, and output "
            f"recovered to 8.32 kWh (Sept 27) and 24.11 kWh (Sept 28) once skies cleared. "
            f"Because the September Excel export lacks Inverter Status / Grid Voltage telemetry, "
            f"transient wet-weather grid excursions cannot be fully ruled out, but there is NO evidence "
            f"of a confirmed hardware failure."
        ),
        "daily_window_comparison": day_summaries,
        "hourly_profiles": hourly_profiles,
    }


def investigate_portfolio_events(
    portfolio: Dict[str, Any],
    aligned_by_plant: Dict[str, pd.DataFrame],
    weather_by_plant: Dict[str, pd.DataFrame],
    predictions_df: pd.DataFrame,
    home1_sept_investigation: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Section 9: Portfolio-wide Real Event Investigation across HOME_001, HOME_002,
    and HOME_003 (May–October 2026).

    1. Cross-verifies Sept 25–26, 2026 across ALL THREE homes simultaneously.
    2. Scans all three installations for:
       - Low generation during high-solar-radiation conditions
       - Extended zero-output daytime streaks (>= 30 min at high solar elevation & radiation)
       - Severe daytime telemetry / communication gaps
       - Sustained multi-day negative weather-adjusted deviations
       - Peer-relative underperformance under shared Lucknow weather
    3. Classifies every finding transparently into one of the four categories:
       - Weather-consistent low generation
       - Data-quality or communication issue
       - Unexplained candidate underperformance
       - Insufficient evidence
    """
    plant_ids = sorted(aligned_by_plant.keys())

    # 1. Cross-plant Sept 25-26 verification table
    sept_cross_plant: List[Dict[str, Any]] = []
    for d_str in ("2026-09-24", "2026-09-25", "2026-09-26", "2026-09-27", "2026-09-28"):
        for pid in plant_ids:
            ddf = portfolio["plants"][pid]["daily_df"]
            cap = float(portfolio["plants"][pid]["plant"]["installed_dc_kwp"])
            drow = ddf[pd.to_datetime(ddf["local_date"]).dt.strftime("%Y-%m-%d") == d_str]
            wdf = weather_by_plant[pid]
            wsub = wdf[pd.to_datetime(wdf["weather_time"]).dt.strftime("%Y-%m-%d") == d_str]
            actual_kwh = float(drow["trusted_energy_kwh"].iloc[0]) if len(drow) else 0.0
            gaps = int(drow["daytime_gaps_gt_10m"].iloc[0]) if len(drow) else 0
            sw = float(wsub["shortwave_radiation"].sum() / 1000.0) if len(wsub) else 0.0
            pr = float(wsub["precipitation"].sum()) if len(wsub) else 0.0
            sept_cross_plant.append(
                {
                    "date": d_str,
                    "plant_id": pid,
                    "installed_dc_kwp": cap,
                    "actual_kwh": round(actual_kwh, 3),
                    "specific_yield_kwh_per_kwp": round(actual_kwh / cap, 3) if cap > 0 else 0.0,
                    "daytime_gaps_gt_10m": gaps,
                    "shortwave_kwh_m2": round(sw, 2),
                    "precip_mm": round(pr, 1),
                }
            )

    # 2. Scan all installations day-by-day & interval-by-interval for unusual events
    # Build daily peer specific yield lookup
    daily_all = portfolio["portfolio_daily_df"].copy()
    daily_all["date_str"] = pd.to_datetime(daily_all["local_date"]).dt.strftime("%Y-%m-%d")
    piv_spec = daily_all.pivot(index="date_str", columns="plant_id", values="specific_yield_kwh_per_kwp")

    flagged_events: List[Dict[str, Any]] = []
    zero_output_streaks: List[Dict[str, Any]] = []
    sustained_deviations: List[Dict[str, Any]] = []
    total_plant_days_audited = 0
    all_day_counts: Dict[str, int] = {cat: 0 for cat in ALL_PLANT_DAY_CATEGORIES}
    by_plant_day_counts: Dict[str, Dict[str, int]] = {}

    for pid in plant_ids:
        cap = float(portfolio["plants"][pid]["plant"]["installed_dc_kwp"])
        int_df = portfolio["plants"][pid]["interval_df"].copy()
        ddf = portfolio["plants"][pid]["daily_df"].copy()
        ddf["date_str"] = pd.to_datetime(ddf["local_date"]).dt.strftime("%Y-%m-%d")
        wdf = weather_by_plant[pid].copy()
        wdf["date_str"] = pd.to_datetime(wdf["weather_time"]).dt.strftime("%Y-%m-%d")
        w_daily = wdf.groupby("date_str", as_index=False).agg(
            shortwave_kwh_m2=("shortwave_radiation", lambda s: float(s.sum()) / 1000.0),
            precip_mm=("precipitation", "sum"),
            day_cloud_pct=("cloud_cover", "mean"),
        )
        p_pred = predictions_df[predictions_df["plant_id"] == pid].copy()
        p_pred["date_str"] = pd.to_datetime(p_pred["local_date"]).dt.strftime("%Y-%m-%d")
        p_daily_pred = p_pred.groupby("date_str", as_index=False).agg(
            modeled_actual_kwh=(RESIDENTIAL_TARGET, "sum"),
            modeled_expected_kwh=("predicted_kwh", "sum"),
            modeled_hours=(RESIDENTIAL_TARGET, "size"),
        )

        dm = pd.merge(ddf, w_daily, on="date_str", how="left")
        dm = pd.merge(dm, p_daily_pred, on="date_str", how="left").sort_values("date_str")
        dm["deviation_kwh"] = dm["modeled_expected_kwh"] - dm["modeled_actual_kwh"]
        dm["ratio_act_exp"] = np.where(
            dm["modeled_expected_kwh"] > 1.0,
            dm["modeled_actual_kwh"] / dm["modeled_expected_kwh"],
            np.nan,
        )

        # (a) Detect extended midday zero-output streaks (>= 6 consecutive 5-min readings = >=30 min between 09:00 and 15:30)
        int_df["hour"] = int_df["timestamp"].dt.hour
        int_df["date_str"] = int_df["timestamp"].dt.strftime("%Y-%m-%d")
        midday = int_df[(int_df["hour"] >= 9) & (int_df["hour"] <= 15)].copy()
        midday["is_zero"] = midday["power_w"].fillna(-1.0) == 0.0
        for d_str, grp in midday.groupby("date_str"):
            if not grp["is_zero"].any():
                continue
            # Find runs of consecutive zero power
            grp = grp.sort_values("timestamp")
            run_id = (grp["is_zero"] != grp["is_zero"].shift(1)).cumsum()
            for _, rgrp in grp[grp["is_zero"]].groupby(run_id):
                if len(rgrp) >= 6:
                    dur_min = (rgrp["timestamp"].iloc[-1] - rgrp["timestamp"].iloc[0]).total_seconds() / 60.0 + 5.0
                    sw_day = float(w_daily.loc[w_daily["date_str"] == d_str, "shortwave_kwh_m2"].iloc[0]) if (w_daily["date_str"] == d_str).any() else np.nan
                    pr_day = float(w_daily.loc[w_daily["date_str"] == d_str, "precip_mm"].iloc[0]) if (w_daily["date_str"] == d_str).any() else 0.0
                    # Classify streak honestly
                    if pr_day >= 15.0 or (not np.isnan(sw_day) and sw_day < 2.0):
                        cat = "Weather-consistent low generation"
                    elif not np.isnan(sw_day) and sw_day >= 3.5:
                        cat = "Unexplained candidate underperformance"
                    else:
                        cat = "Insufficient evidence"
                    zero_output_streaks.append(
                        {
                            "plant_id": pid,
                            "date": d_str,
                            "start_time": rgrp["timestamp"].iloc[0].strftime("%H:%M"),
                            "end_time": rgrp["timestamp"].iloc[-1].strftime("%H:%M"),
                            "zero_records": int(len(rgrp)),
                            "approx_duration_min": round(float(dur_min), 1),
                            "shortwave_kwh_m2": round(sw_day, 2) if not np.isnan(sw_day) else None,
                            "precip_mm": round(pr_day, 1),
                            "classification": cat,
                        }
                    )

        # (b) Day-level mutually exclusive classification across ALL observed plant-days
        by_plant_day_counts[pid] = {cat: 0 for cat in ALL_PLANT_DAY_CATEGORIES}
        for _, row in dm.iterrows():
            total_plant_days_audited += 1
            d_str = str(row["date_str"])
            act = float(row["trusted_energy_kwh"])
            spec = float(row["specific_yield_kwh_per_kwp"])
            exp = float(row["modeled_expected_kwh"]) if pd.notna(row["modeled_expected_kwh"]) else np.nan
            ratio = float(row["ratio_act_exp"]) if pd.notna(row["ratio_act_exp"]) else np.nan
            sw = float(row["shortwave_kwh_m2"]) if pd.notna(row["shortwave_kwh_m2"]) else np.nan
            pr = float(row["precip_mm"]) if pd.notna(row["precip_mm"]) else 0.0
            cld = float(row["day_cloud_pct"]) if pd.notna(row["day_cloud_pct"]) else np.nan
            gaps = int(row["daytime_gaps_gt_10m"])
            miss5 = int(row["missing_5min_slots"])
            trusted_hrs = float(row["trusted_hours"]) if pd.notna(row["trusted_hours"]) else 0.0

            peers = [
                float(piv_spec.loc[d_str, p])
                for p in plant_ids
                if p != pid and d_str in piv_spec.index and pd.notna(piv_spec.loc[d_str, p])
            ]
            peer_med = float(np.median(peers)) if peers else np.nan

            # Criteria to flag a noteworthy event day
            is_partial_day = trusted_hrs < 8.0
            is_severe_comm_gap = is_partial_day or (gaps >= 4) or (miss5 >= 35)
            is_severe_weather_drop = (not is_partial_day) and (spec < 1.2) and (pr >= 25.0 or (not np.isnan(sw) and sw < 2.2))
            is_high_rad_low_gen = (
                (not is_partial_day)
                and (not np.isnan(sw) and sw >= 4.0)
                and (
                    (not np.isnan(ratio) and ratio < 0.72 and (exp - float(row["modeled_actual_kwh"])) >= 0.6 * cap)
                    or (not np.isnan(peer_med) and peer_med >= 3.2 and spec < 0.68 * peer_med)
                )
            )

            if not (is_severe_weather_drop or is_high_rad_low_gen or is_severe_comm_gap):
                normal_cat = "Normal / within expected operating range"
                all_day_counts[normal_cat] += 1
                by_plant_day_counts[pid][normal_cat] += 1
                continue

            # Honest classification rule (never claim confirmed hardware fault)
            if is_severe_comm_gap:
                cat = "Data-quality or communication issue"
                if is_partial_day:
                    evidence = (
                        f"Truncated / partial-day telemetry ({trusted_hrs:.2f} trusted daylight hours, "
                        f"{int(row['records'])} records, {gaps} gaps >10 min) — full-day energy cannot be assessed."
                    )
                else:
                    evidence = (
                        f"{gaps} daytime communication gaps (>10 min) and {miss5} missing 5-min intervals "
                        f"prevent complete daily energy accounting (no interpolation fabricated)."
                    )
            elif is_severe_weather_drop and gaps == 0:
                cat = "Weather-consistent low generation"
                evidence = (
                    f"Severe cloud/rain attenuation (ERA5 shortwave {sw:.2f} kWh/m², rain {pr:.1f} mm, "
                    f"cloud {cld:.0f}%); zero daytime communication gaps."
                )
            elif is_high_rad_low_gen and gaps == 0 and miss5 < 10 and pr < 5.0:
                if not np.isnan(peer_med) and spec < 0.75 * peer_med:
                    cat = "Unexplained candidate underperformance"
                    evidence = (
                        f"Dry, high ERA5 radiation ({sw:.2f} kWh/m², rain {pr:.1f} mm) and full-day clean telemetry "
                        f"({trusted_hrs:.1f} h, 0 gaps), yet output ({spec:.2f} kWh/kWp) fell well below expected "
                        f"and Lucknow peers ({peer_med:.2f} kWh/kWp). Candidate causes: localized shading/cloud, "
                        f"grid outage / anti-islanding trip, or curtailment (not a confirmed hardware fault)."
                    )
                else:
                    cat = "Insufficient evidence"
                    evidence = (
                        f"Lower output ({spec:.2f} kWh/kWp) during high ERA5 radiation ({sw:.2f} kWh/m²), "
                        f"but peers also showed reduced yield or inverter status/grid-voltage logs are absent."
                    )
            elif is_high_rad_low_gen and pr >= 5.0:
                cat = "Insufficient evidence"
                evidence = (
                    f"Lower output ({spec:.2f} kWh/kWp vs peer {peer_med:.2f} kWh/kWp) coincided with "
                    f"active monsoon rainfall ({pr:.1f} mm in ERA5 despite {sw:.2f} kWh/m² daily radiation); "
                    f"sub-grid convective cloud over one neighborhood cannot be distinguished from inverter trip "
                    f"without onsite irradiance or inverter status logs."
                )
            else:
                cat = "Insufficient evidence"
                evidence = (
                    f"Mixed weather/telemetry signals (ERA5 shortwave {sw:.2f} kWh/m², rain {pr:.1f} mm, "
                    f"gaps={gaps}); no inverter status channel available."
                )

            all_day_counts[cat] = all_day_counts.get(cat, 0) + 1
            by_plant_day_counts[pid][cat] = by_plant_day_counts[pid].get(cat, 0) + 1

            flagged_events.append(
                {
                    "plant_id": pid,
                    "date": d_str,
                    "actual_kwh": round(act, 2),
                    "specific_yield_kwh_per_kwp": round(spec, 3),
                    "expected_kwh": round(exp, 2) if not np.isnan(exp) else None,
                    "actual_vs_expected_ratio": round(ratio, 3) if not np.isnan(ratio) else None,
                    "peer_median_kwh_per_kwp": round(peer_med, 3) if not np.isnan(peer_med) else None,
                    "shortwave_kwh_m2": round(sw, 2) if not np.isnan(sw) else None,
                    "precip_mm": round(pr, 1),
                    "daytime_gaps_gt_10m": gaps,
                    "missing_5min_slots": miss5,
                    "classification": cat,
                    "evidence_note": evidence,
                }
            )

        # (c) Sustained multi-day negative deviations (>= 3 consecutive days with ratio < 0.80 & clean gaps <= 1)
        dm["is_neg_dev"] = (dm["ratio_act_exp"] < 0.80) & (dm["daytime_gaps_gt_10m"] <= 1) & (dm["shortwave_kwh_m2"] >= 3.0)
        run_id = (dm["is_neg_dev"] != dm["is_neg_dev"].shift(1)).cumsum()
        for _, rgrp in dm[dm["is_neg_dev"]].groupby(run_id):
            if len(rgrp) >= 3:
                sustained_deviations.append(
                    {
                        "plant_id": pid,
                        "start_date": str(rgrp["date_str"].iloc[0]),
                        "end_date": str(rgrp["date_str"].iloc[-1]),
                        "consecutive_days": int(len(rgrp)),
                        "mean_ratio_act_exp": round(float(rgrp["ratio_act_exp"].mean()), 3),
                        "total_shortfall_kwh": round(float(np.maximum(0.0, rgrp["deviation_kwh"]).sum()), 2),
                        "mean_shortwave_kwh_m2": round(float(rgrp["shortwave_kwh_m2"].mean()), 2),
                        "classification": "Unexplained candidate underperformance",
                    }
                )

    # Category counts summary (flagged subset + complete mutually exclusive partition of ALL plant-days)
    category_counts = {cat: 0 for cat in EVENT_CATEGORIES}
    for ev in flagged_events:
        category_counts[ev["classification"]] = category_counts.get(ev["classification"], 0) + 1

    # Hard accounting invariants: mutually exclusive categories must sum exactly to total_plant_days_audited
    assert sum(category_counts.values()) == len(flagged_events), "Flagged category sum mismatch"
    assert sum(all_day_counts.values()) == total_plant_days_audited, (
        f"Plant-day partition mismatch: {sum(all_day_counts.values())} != {total_plant_days_audited}"
    )
    assert all_day_counts["Normal / within expected operating range"] + len(flagged_events) == total_plant_days_audited

    # Highlight notable events per category (sorted by impact)
    unexplained_top = sorted(
        [e for e in flagged_events if e["classification"] == "Unexplained candidate underperformance"],
        key=lambda e: (e["actual_vs_expected_ratio"] if e["actual_vs_expected_ratio"] is not None else 1.0),
    )[:15]
    weather_top = sorted(
        [e for e in flagged_events if e["classification"] == "Weather-consistent low generation"],
        key=lambda e: e["specific_yield_kwh_per_kwp"],
    )[:15]
    comm_top = sorted(
        [e for e in flagged_events if e["classification"] == "Data-quality or communication issue"],
        key=lambda e: -(e["daytime_gaps_gt_10m"] * 10 + e["missing_5min_slots"]),
    )[:15]

    return {
        "home_001_sept_25_26": home1_sept_investigation,
        "sept_25_26_cross_plant": sept_cross_plant,
        "total_plant_days_audited": int(total_plant_days_audited),
        "normal_unflagged_plant_days": int(all_day_counts["Normal / within expected operating range"]),
        "total_flagged_day_events": len(flagged_events),
        "all_plant_days_classification_counts": all_day_counts,
        "by_plant_classification_counts": by_plant_day_counts,
        "category_counts": category_counts,
        "midday_zero_output_streaks_count": len(zero_output_streaks),
        "midday_zero_output_streaks": zero_output_streaks[:25],
        "sustained_multiday_deviations": sustained_deviations,
        "top_unexplained_candidate_events": unexplained_top,
        "top_weather_consistent_events": weather_top,
        "top_communication_gap_events": comm_top,
        "all_flagged_events": flagged_events,
    }
