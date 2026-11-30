"""
Day-Ahead Residential Solar Generation Forecasting & Empirical Uncertainty Engine
Project: Adaptive Solar Performance & Loss Intelligence (Final Product Upgrade)

Completely separate from:
- Phase I Utility-Scale Random Forest (`src/train.py`, `models/best_solar_model.joblib`)
- Phase III Historical ERA5 Reanalysis Expected-Generation Engine (`src/residential_ml.py`)

Core Scientific Design:
1. Archived Single-Run NWP Backtracing:
   - Uses Open-Meteo Single Runs API (`https://single-runs-api.open-meteo.com/v1/forecast`)
     with model `ecmwf_ifs` (ECMWF IFS HRES 9 km).
   - Fixed operational issue cutoff: 18:00 IST on D-1.
   - Selected run per target local date D: `D-1 06:00 UTC` (= `D-1 11:30 IST`), which
     under standard ECMWF 4-6h global dissemination is normally available prior to
     the 18:00 IST cutoff. (Release-time assumption documented explicitly; API
     archives run initialization time rather than exact public dissemination time.)
   - Never substitutes later runs or ERA5 reanalysis if a run is missing.
2. Exact UTC+05:30 Alignment (Zero 30-Minute Phase Error):
   - ECMWF IFS single runs step on exact UTC whole hours (`07:00 UTC` = `12:30 IST`, ...,
     `19:00 UTC` = `00:30 IST` on D, ..., `18:00 UTC` = `23:30 IST` on D; lead times
     13.0 h to 36.0 h).
   - 5-minute inverter trapezoidal energy segments are integrated directly into exact
     matching `(H-1:30, H:30]` IST hourly buckets so preceding-hour forecast radiation
     and precipitation align with zero interpolation and zero phase offset.
3. Strict 18:00 IST Information Cutoff:
   - Permissible lag features use ONLY actual generation recorded strictly at or before
     `D-1 18:00 IST`. Zero target-day actuals or target-day ERA5 variables enter predictors.
   - Global Tilted Irradiance (GTI) is intentionally excluded because panel tilt and
     azimuth are unknown.
4. Empirical Prediction Intervals:
   - Calibrated strictly on September 2026 validation absolute residuals (never October test).
   - Clipped at 0.0 kWh; honestly labeled "Empirical prediction interval" (not claiming
     distribution-free finite-sample conformal guarantees under temporal dependence).
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import joblib
import numpy as np
import pandas as pd
import requests
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.residential_weather import compute_solar_position

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FORECAST_CACHE_DIR = REPO_ROOT / "data" / "residential_portfolio" / "processed" / "ecmwf_ifs_runs"
SINGLE_RUNS_API_URL = "https://single-runs-api.open-meteo.com/v1/forecast"
WEATHER_MODEL_ID = "ecmwf_ifs"
DEFAULT_TZ = "Asia/Kolkata"

ECMWF_FORECAST_VARS: List[str] = [
    "shortwave_radiation",
    "direct_radiation",
    "diffuse_radiation",
    "cloud_cover",
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
    "wind_direction_10m",
    "sunshine_duration",
]

FORECAST_TARGET = "hourly_energy_kwh"

# Features available strictly by D-1 18:00 IST (including site lag features for single-plant temporal forecasting)
DAY_AHEAD_FEATURES_WITH_LAGS: List[str] = [
    "shortwave_radiation_fc",
    "direct_radiation_fc",
    "diffuse_radiation_fc",
    "cloud_cover_fc",
    "temperature_2m_fc",
    "relative_humidity_2m_fc",
    "precipitation_fc",
    "wind_speed_10m_fc",
    "wind_dir_sin_fc",
    "wind_dir_cos_fc",
    "sunshine_duration_fc",
    "solar_elevation_deg",
    "solar_azimuth_sin",
    "solar_azimuth_cos",
    "sin_hour",
    "cos_hour",
    "sin_doy",
    "cos_doy",
    "daylight_duration_hr",
    "hours_since_sunrise",
    "hours_until_sunset",
    "lag1d_kwh_per_kwp",
    "lag3d_mean_kwh_per_kwp",
    "lag7d_mean_kwh_per_kwp",
    "installed_dc_kwp",
]

# Cross-site features strictly excluding plant_id and site-specific historical lags
# (valid for cold-start prediction on a completely unseen installation)
DAY_AHEAD_FEATURES_CROSS_SITE: List[str] = [
    c
    for c in DAY_AHEAD_FEATURES_WITH_LAGS
    if c not in ("lag1d_kwh_per_kwp", "lag3d_mean_kwh_per_kwp", "lag7d_mean_kwh_per_kwp")
]

FORECAST_SKY_REGIMES = [
    "Clear Sky (<25% Forecast Cloud, Dry)",
    "Partly Cloudy (25-75% Forecast Cloud, Dry)",
    "Cloudy / Wet (>75% Cloud or >0.1 mm/h Precip)",
]


def compute_fixed_run_schedule(target_date_str: str) -> Dict[str, Any]:
    """
    Computes the exact fixed-cycle ECMWF IFS run metadata for a local target date D:
    - Target local date: D (Asia/Kolkata)
    - Selected run initialization: (D - 1 day) 06:00 UTC (= D-1 11:30 IST)
    - Assumed operational issue time: (D - 1 day) 18:00 IST (= D-1 12:30 UTC)
    - Lead-time window for local day D (00:30..23:30 IST): 13.0 h .. 36.0 h
    """
    d = pd.Timestamp(target_date_str).date()
    d_prev = d - timedelta(days=1)
    run_init_utc = pd.Timestamp(f"{d_prev} 06:00:00", tz="UTC")
    run_init_ist = run_init_utc.tz_convert(DEFAULT_TZ)
    issue_time_ist = pd.Timestamp(f"{d_prev} 18:00:00", tz=DEFAULT_TZ)
    return {
        "target_date": str(d),
        "run_param_utc": f"{d_prev}T06:00",
        "run_initialisation_utc": run_init_utc,
        "run_initialisation_ist": run_init_ist,
        "assumed_issue_time_ist": issue_time_ist,
        "issue_after_init_hours": float((issue_time_ist - run_init_ist).total_seconds() / 3600.0),
    }


def parse_single_run_location_payload(
    loc_payload: Dict[str, Any],
    plant_id: str,
    target_date_str: str,
    requested_lat: float,
    requested_lon: float,
    coordinate_source_type: str,
    retrieval_ts_utc: str,
    tz_name: str = DEFAULT_TZ,
) -> pd.DataFrame:
    """
    Parses one Open-Meteo Single Runs API location response for target local date D,
    retaining strictly the 24 hourly valid times on target date D (`00:30..23:30 IST`)
    with explicit lead hours, preceding-hour semantics, and instantaneous midpoint averages.
    """
    sched = compute_fixed_run_schedule(target_date_str)
    hourly = loc_payload.get("hourly")
    if not isinstance(hourly, dict) or "time" not in hourly:
        return pd.DataFrame()

    raw = pd.DataFrame({"valid_time_str": hourly["time"]})
    raw["valid_time_ist"] = pd.to_datetime(raw["valid_time_str"]).dt.tz_localize(tz_name)
    for var in ECMWF_FORECAST_VARS:
        raw[var] = pd.to_numeric(hourly.get(var, [np.nan] * len(raw)), errors="coerce")
    raw = raw.sort_values("valid_time_ist").reset_index(drop=True)

    # Instantaneous variables (cloud_cover, temperature_2m, relative_humidity_2m, wind_speed_10m):
    # compute preceding-hour midpoint average 0.5 * (x[t-1] + x[t]) across consecutive 1-hour steps
    dt_hr = raw["valid_time_ist"].diff().dt.total_seconds() / 3600.0
    for inst_var in ("cloud_cover", "temperature_2m", "relative_humidity_2m", "wind_speed_10m"):
        raw[f"{inst_var}_instant"] = raw[inst_var]
        prev_v = raw[inst_var].shift(1)
        raw[f"{inst_var}_fc"] = np.where(
            np.isclose(dt_hr, 1.0, atol=1e-3) & prev_v.notna() & raw[inst_var].notna(),
            0.5 * (raw[inst_var] + prev_v),
            raw[inst_var],
        )

    # Preceding-hour integrated variables match valid_time_ist directly (e.g., 12:30 IST covers 11:30..12:30 IST)
    raw["shortwave_radiation_fc"] = raw["shortwave_radiation"]
    raw["direct_radiation_fc"] = raw["direct_radiation"]
    raw["diffuse_radiation_fc"] = raw["diffuse_radiation"]
    raw["precipitation_fc"] = raw["precipitation"]
    raw["sunshine_duration_fc"] = raw["sunshine_duration"]
    raw["wind_direction_10m_fc"] = raw["wind_direction_10m"]

    # Filter strictly to local target date D (24 hourly timestamps: D 00:30 .. D 23:30 IST)
    day_mask = raw["valid_time_ist"].dt.strftime("%Y-%m-%d") == target_date_str
    day_df = raw[day_mask].copy().reset_index(drop=True)
    if day_df.empty:
        return pd.DataFrame()

    # Exact lead time in hours from run initialization UTC
    run_init_utc = sched["run_initialisation_utc"]
    day_df["forecast_lead_hours"] = (
        (day_df["valid_time_ist"].dt.tz_convert("UTC") - run_init_utc).dt.total_seconds() / 3600.0
    )

    # Verify causality: every forecast valid time must be strictly after assumed issue time (D-1 18:00 IST)
    assert (day_df["valid_time_ist"] > sched["assumed_issue_time_ist"]).all(), (
        f"Causality violation for {plant_id} on {target_date_str}"
    )

    day_df["plant_id"] = str(plant_id)
    day_df["target_date"] = target_date_str
    day_df["run_initialisation_utc"] = run_init_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
    day_df["assumed_issue_time_ist"] = sched["assumed_issue_time_ist"].isoformat()
    day_df["weather_model"] = WEATHER_MODEL_ID
    day_df["requested_latitude"] = round(float(requested_lat), 6)
    day_df["requested_longitude"] = round(float(requested_lon), 6)
    day_df["grid_latitude"] = loc_payload.get("latitude")
    day_df["grid_longitude"] = loc_payload.get("longitude")
    day_df["elevation_m"] = loc_payload.get("elevation")
    day_df["coordinate_source_type"] = str(coordinate_source_type)
    day_df["api_retrieval_timestamp_utc"] = retrieval_ts_utc
    day_df["run_available"] = True

    keep_cols = [
        "plant_id",
        "target_date",
        "run_initialisation_utc",
        "assumed_issue_time_ist",
        "valid_time_ist",
        "forecast_lead_hours",
        "weather_model",
        "requested_latitude",
        "requested_longitude",
        "grid_latitude",
        "grid_longitude",
        "elevation_m",
        "coordinate_source_type",
        "shortwave_radiation_fc",
        "direct_radiation_fc",
        "diffuse_radiation_fc",
        "cloud_cover_fc",
        "temperature_2m_fc",
        "relative_humidity_2m_fc",
        "precipitation_fc",
        "wind_speed_10m_fc",
        "wind_direction_10m_fc",
        "sunshine_duration_fc",
        "cloud_cover_instant",
        "temperature_2m_instant",
        "relative_humidity_2m_instant",
        "wind_speed_10m_instant",
        "api_retrieval_timestamp_utc",
        "run_available",
    ]
    return day_df[keep_cols]


def fetch_archived_ecmwf_runs(
    plants: Sequence[Any],
    start_date: str = "2026-05-01",
    end_date: str = "2026-10-31",
    cache_dir: Optional[Path | str] = None,
    force_refresh: bool = False,
    request_delay_sec: float = 0.20,
    timeout_seconds: float = 25.0,
    session: Optional[requests.Session] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Retrieves and caches one exact archived ECMWF IFS HRES (`ecmwf_ifs`) run
    (`D-1 06:00 UTC`, assumed issued at `D-1 18:00 IST`) per target date D in
    `[start_date, end_date]` across all configured residential installations.

    - Deduplicates API calls for installations sharing identical weather coordinates
      (e.g., HOME_002 and HOME_003 share Aliganj's representative local grid point).
    - Caches each run date's raw parsed Parquet individually so interrupted runs
      resume cleanly and reruns make zero API calls.
    - Never substitutes a later run or ERA5 if an archived run is unavailable.
    """
    cdir = Path(cache_dir) if cache_dir else DEFAULT_FORECAST_CACHE_DIR
    cdir.mkdir(parents=True, exist_ok=True)
    combined_cache = cdir / f"ecmwf_ifs_backtest_{start_date}_to_{end_date}.parquet"
    audit_cache = cdir / f"ecmwf_ifs_availability_{start_date}_to_{end_date}.json"

    if not force_refresh and combined_cache.exists() and audit_cache.exists():
        df_cached = pd.read_parquet(combined_cache)
        audit_cached = json.loads(audit_cache.read_text(encoding="utf-8"))
        audit_cached["loaded_from_cache"] = True
        return df_cached, audit_cached

    # Group plants by unique (lat, lon) to avoid redundant API requests
    unique_coords: List[Tuple[float, float]] = []
    coord_to_idx: Dict[Tuple[float, float], int] = {}
    for p in plants:
        key = (round(float(p.latitude), 6), round(float(p.longitude), 6))
        if key not in coord_to_idx:
            coord_to_idx[key] = len(unique_coords)
            unique_coords.append(key)

    lat_param = ",".join(f"{lat:.6f}" for lat, _ in unique_coords)
    lon_param = ",".join(f"{lon:.6f}" for _, lon in unique_coords)

    target_dates = [d.strftime("%Y-%m-%d") for d in pd.date_range(start_date, end_date, freq="D")]
    client = session if session is not None else requests.Session()
    all_frames: List[pd.DataFrame] = []
    run_log: List[Dict[str, Any]] = []
    api_calls_made = 0

    for d_str in target_dates:
        sched = compute_fixed_run_schedule(d_str)
        day_cache_file = cdir / f"run_{sched['run_param_utc'].replace(':', '-')}_for_{d_str}.parquet"

        if not force_refresh and day_cache_file.exists():
            day_df = pd.read_parquet(day_cache_file)
            all_frames.append(day_df)
            run_log.append(
                {
                    "target_date": d_str,
                    "run_initialisation_utc": sched["run_initialisation_utc"].strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "available": True,
                    "rows": int(len(day_df)),
                    "from_cache": True,
                    "error": None,
                }
            )
            continue

        params = {
            "latitude": lat_param,
            "longitude": lon_param,
            "models": WEATHER_MODEL_ID,
            "run": sched["run_param_utc"],
            "hourly": ",".join(ECMWF_FORECAST_VARS),
            "timezone": DEFAULT_TZ,
        }

        payload = None
        last_err = None
        for attempt in range(3):
            try:
                resp = client.get(SINGLE_RUNS_API_URL, params=params, timeout=timeout_seconds)
                api_calls_made += 1
                if resp.status_code == 200:
                    payload = resp.json()
                    break
                elif resp.status_code == 429:
                    last_err = f"HTTP 429 rate-limited (attempt {attempt + 1})"
                    time.sleep(2.0 * (attempt + 1))
                else:
                    try:
                        reason = resp.json().get("reason", resp.text[:160])
                    except Exception:
                        reason = resp.text[:160]
                    last_err = f"HTTP {resp.status_code}: {reason}"
                    if resp.status_code in (400, 404):
                        break
                    time.sleep(1.0 * (attempt + 1))
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                time.sleep(1.0 * (attempt + 1))

        if request_delay_sec > 0 and session is None:
            time.sleep(request_delay_sec)

        if payload is None:
            run_log.append(
                {
                    "target_date": d_str,
                    "run_initialisation_utc": sched["run_initialisation_utc"].strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "available": False,
                    "rows": 0,
                    "from_cache": False,
                    "error": last_err,
                }
            )
            continue

        loc_list = payload if isinstance(payload, list) else [payload]
        retrieval_ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        day_parts: List[pd.DataFrame] = []
        for p in plants:
            key = (round(float(p.latitude), 6), round(float(p.longitude), 6))
            loc_item = loc_list[coord_to_idx[key]]
            parsed = parse_single_run_location_payload(
                loc_payload=loc_item,
                plant_id=p.plant_id,
                target_date_str=d_str,
                requested_lat=p.latitude,
                requested_lon=p.longitude,
                coordinate_source_type=getattr(p, "coordinate_source_type", "approximate_neighborhood"),
                retrieval_ts_utc=retrieval_ts,
                tz_name=getattr(p, "timezone", DEFAULT_TZ),
            )
            if not parsed.empty:
                day_parts.append(parsed)

        if day_parts:
            day_df = pd.concat(day_parts, ignore_index=True)
            day_df.to_parquet(day_cache_file, index=False)
            all_frames.append(day_df)
            run_log.append(
                {
                    "target_date": d_str,
                    "run_initialisation_utc": sched["run_initialisation_utc"].strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "available": True,
                    "rows": int(len(day_df)),
                    "from_cache": False,
                    "error": None,
                }
            )
        else:
            run_log.append(
                {
                    "target_date": d_str,
                    "run_initialisation_utc": sched["run_initialisation_utc"].strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "available": False,
                    "rows": 0,
                    "from_cache": False,
                    "error": "No valid timestamps on target date in archived run",
                }
            )

    combined_df = (
        pd.concat(all_frames, ignore_index=True).sort_values(["plant_id", "valid_time_ist"]).reset_index(drop=True)
        if all_frames
        else pd.DataFrame()
    )

    # Build availability & variable completeness audit
    available_runs = [r for r in run_log if r["available"]]
    missing_runs = [r for r in run_log if not r["available"]]

    var_completeness: Dict[str, Any] = {}
    monthly_avail: Dict[str, Dict[str, int]] = {}
    for r in run_log:
        ym = r["target_date"][:7]
        monthly_avail.setdefault(ym, {"requested_days": 0, "available_runs": 0, "missing_runs": 0})
        monthly_avail[ym]["requested_days"] += 1
        if r["available"]:
            monthly_avail[ym]["available_runs"] += 1
        else:
            monthly_avail[ym]["missing_runs"] += 1

    lead_min = float(combined_df["forecast_lead_hours"].min()) if not combined_df.empty else None
    lead_max = float(combined_df["forecast_lead_hours"].max()) if not combined_df.empty else None

    if not combined_df.empty:
        for var in (
            "shortwave_radiation_fc",
            "direct_radiation_fc",
            "diffuse_radiation_fc",
            "cloud_cover_fc",
            "temperature_2m_fc",
            "relative_humidity_2m_fc",
            "precipitation_fc",
            "wind_speed_10m_fc",
            "wind_direction_10m_fc",
            "sunshine_duration_fc",
        ):
            n_non_null = int(combined_df[var].notna().sum())
            var_completeness[var] = {
                "non_null": n_non_null,
                "total": int(len(combined_df)),
                "pct_available": round(n_non_null / len(combined_df) * 100.0, 2),
            }

    grid_by_plant = {}
    if not combined_df.empty:
        for pid, grp in combined_df.groupby("plant_id", sort=True):
            grid_by_plant[str(pid)] = {
                "requested_latitude": float(grp["requested_latitude"].iloc[0]),
                "requested_longitude": float(grp["requested_longitude"].iloc[0]),
                "grid_latitude": float(grp["grid_latitude"].iloc[0]),
                "grid_longitude": float(grp["grid_longitude"].iloc[0]),
                "elevation_m": float(grp["elevation_m"].iloc[0]),
                "coordinate_source_type": str(grp["coordinate_source_type"].iloc[0]),
                "rows": int(len(grp)),
                "days_covered": int(grp["target_date"].nunique()),
            }

    audit = {
        "api_endpoint": SINGLE_RUNS_API_URL,
        "weather_model": WEATHER_MODEL_ID,
        "weather_model_description": "ECMWF IFS HRES 9 km archived individual forecast runs",
        "fixed_issue_time_ist": "18:00 IST on D-1",
        "selected_run_cycle_utc": "06:00 UTC on D-1 (= 11:30 IST on D-1)",
        "release_time_assumption": (
            "ECMWF global IFS HRES runs typically disseminate 4-6 hours after initialization "
            "(10:00-12:00 UTC = 15:30-17:30 IST), so the D-1 06:00 UTC run is assumed available "
            "before the 18:00 IST issue cutoff. Open-Meteo Single Runs API archives initialization "
            "timestamps, not exact historical public release timestamps."
        ),
        "ist_half_hour_alignment_note": (
            "Because Asia/Kolkata is UTC+05:30 and ECMWF IFS outputs exact UTC whole hours, "
            "each local target date D contains 24 valid times from D 00:30 IST (19:00 UTC D-1, "
            "lead 13.0 h) through D 23:30 IST (18:00 UTC D, lead 36.0 h). Preceding-hour radiation "
            "and precipitation at H:30 IST represent (H-1:30, H:30] IST, aligned directly to exact "
            "(H-1:30, H:30] IST trapezoidal inverter energy buckets with zero phase shift."
        ),
        "start_date": start_date,
        "end_date": end_date,
        "total_target_days_requested": len(target_dates),
        "available_run_days": len(available_runs),
        "missing_run_days": len(missing_runs),
        "missing_dates": [r["target_date"] for r in missing_runs],
        "missing_run_errors": missing_runs,
        "lead_hours_min": lead_min,
        "lead_hours_max": lead_max,
        "api_calls_made_this_run": api_calls_made,
        "loaded_from_cache": False,
        "monthly_availability": monthly_avail,
        "variable_completeness": var_completeness,
        "grid_by_plant": grid_by_plant,
    }

    if not combined_df.empty:
        combined_df.to_parquet(combined_cache, index=False)
    audit_cache.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return combined_df, audit


def aggregate_intervals_to_forecast_buckets(
    interval_df: pd.DataFrame,
    plant_id: str,
    installed_dc_kwp: float,
) -> pd.DataFrame:
    """
    Aggregates 5-minute trusted trapezoidal energy segments into exact
    `(H-1:30, H:30]` IST hourly buckets matching ECMWF IFS valid times
    (`D 00:30 IST` .. `D 23:30 IST`) with zero 30-minute phase error.
    """
    if interval_df.empty:
        return pd.DataFrame()

    df = interval_df.copy()
    ts = pd.to_datetime(df["timestamp"])
    # Map segment ending at timestamp t to bucket end H:30 IST such that (H-1:30, H:30] contains t:
    # Shift by -30 min, ceil to hour, shift back +30 min.
    # Example: 11:35 -> 11:05 -> ceil 12:00 -> 12:30; 12:30 -> 12:00 -> ceil 12:00 -> 12:30; 12:35 -> 13:30.
    df["valid_time_ist"] = (ts - pd.Timedelta(minutes=30)).dt.ceil("h") + pd.Timedelta(minutes=30)

    grouped = (
        df.groupby("valid_time_ist", sort=True)
        .agg(
            hourly_energy_kwh=("trusted_energy_kwh", "sum"),
            trusted_duration_hr=("trusted_duration_hr", "sum"),
            n_records=("power_kw", "size"),
            max_power_kw=("power_kw", "max"),
            has_daytime_gap=("gap_category", lambda s: bool((s == "daytime_communication_gap").any())),
            missing_5min_slots=("missing_5min_slots", "sum"),
        )
        .reset_index()
    )
    grouped["plant_id"] = str(plant_id)
    grouped["installed_dc_kwp"] = float(installed_dc_kwp)
    grouped["trusted_coverage_frac"] = np.clip(grouped["trusted_duration_hr"], 0.0, 1.0)
    grouped["target_date"] = grouped["valid_time_ist"].dt.strftime("%Y-%m-%d")
    return grouped


def compute_strict_cutoff_lag_features(
    interval_df: pd.DataFrame,
    target_dates: Sequence[str],
    plant_id: str,
    installed_dc_kwp: float,
) -> pd.DataFrame:
    """
    Computes daily pre-cutoff generation lag features for each target date D
    strictly from actual measurements with `timestamp <= D-1 18:00 IST`.

    Guarantees ZERO future leakage: no reading after 18:00 IST on D-1 or on
    target date D ever enters any lag feature.
    """
    df = interval_df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["local_date_str"] = df["timestamp"].dt.strftime("%Y-%m-%d")
    df["hour_min_float"] = df["timestamp"].dt.hour + df["timestamp"].dt.minute / 60.0

    # For any historical day k <= D-2, full day energy is already known before D-1 18:00 IST.
    # For day D-1 specifically, ONLY readings with timestamp <= D-1 18:00:00 IST are known at issue time!
    full_day_kwh = df.groupby("local_date_str")["trusted_energy_kwh"].sum().to_dict()
    pre18_kwh = df[df["hour_min_float"] <= 18.0].groupby("local_date_str")["trusted_energy_kwh"].sum().to_dict()

    cap = max(float(installed_dc_kwp), 0.1)
    rows = []
    for d_str in sorted(set(target_dates)):
        d = pd.Timestamp(d_str).date()
        d1 = str(d - timedelta(days=1))
        # D-1 strictly truncated at 18:00 IST (almost all solar daylight in Lucknow finishes by 18:00-19:00)
        y_d1 = pre18_kwh.get(d1, np.nan) / cap if d1 in pre18_kwh else np.nan

        # Rolling 3-day (D-3, D-2 full + D-1 pre-18:00) and 7-day (D-7..D-2 full + D-1 pre-18:00)
        vals_3 = []
        for k in range(1, 4):
            dk = str(d - timedelta(days=k))
            src = pre18_kwh if k == 1 else full_day_kwh
            if dk in src:
                vals_3.append(src[dk] / cap)
        vals_7 = []
        for k in range(1, 8):
            dk = str(d - timedelta(days=k))
            src = pre18_kwh if k == 1 else full_day_kwh
            if dk in src:
                vals_7.append(src[dk] / cap)

        rows.append(
            {
                "plant_id": str(plant_id),
                "target_date": d_str,
                "lag1d_kwh_per_kwp": float(y_d1) if not np.isnan(y_d1) else np.nan,
                "lag3d_mean_kwh_per_kwp": float(np.mean(vals_3)) if vals_3 else np.nan,
                "lag7d_mean_kwh_per_kwp": float(np.mean(vals_7)) if vals_7 else np.nan,
            }
        )
    return pd.DataFrame(rows)


def _add_solar_and_daylight_features(
    df: pd.DataFrame,
    latitude: float,
    longitude: float,
) -> pd.DataFrame:
    """Adds midpoint solar geometry, cyclical time encodings, and sunrise/sunset geometry."""
    out = df.copy()
    valid_ts = pd.to_datetime(out["valid_time_ist"])
    midpoint_ts = valid_ts - pd.Timedelta(minutes=30)
    elev, azim = compute_solar_position(midpoint_ts, latitude=latitude, longitude=longitude)
    out["solar_elevation_deg"] = np.round(elev, 3)
    out["solar_azimuth_deg"] = np.round(azim, 3)
    out["solar_azimuth_sin"] = np.sin(np.deg2rad(azim))
    out["solar_azimuth_cos"] = np.cos(np.deg2rad(azim))

    hour_float = midpoint_ts.dt.hour + midpoint_ts.dt.minute / 60.0
    doy = midpoint_ts.dt.day_of_year
    out["hour_of_day"] = valid_ts.dt.hour
    out["day_of_year"] = doy
    out["sin_hour"] = np.sin(2.0 * np.pi * hour_float / 24.0)
    out["cos_hour"] = np.cos(2.0 * np.pi * hour_float / 24.0)
    out["sin_doy"] = np.sin(2.0 * np.pi * doy / 365.25)
    out["cos_doy"] = np.cos(2.0 * np.pi * doy / 365.25)

    # Approximate astronomical sunrise, sunset, and daylight duration from declination & latitude
    lat_rad = np.deg2rad(float(latitude))
    decl = np.deg2rad(23.44) * np.sin(2.0 * np.pi * (doy - 81.0) / 365.25)
    cos_h0 = np.clip(-np.tan(lat_rad) * np.tan(decl), -1.0, 1.0)
    half_day_hr = np.rad2deg(np.arccos(cos_h0)) / 15.0
    # Solar noon in IST for longitude: 12.0 + (82.5 - lon) / 15.0
    solar_noon_ist = 12.0 + (82.5 - float(longitude)) / 15.0
    sunrise_hr = solar_noon_ist - half_day_hr
    sunset_hr = solar_noon_ist + half_day_hr

    out["daylight_duration_hr"] = np.round(2.0 * half_day_hr, 3)
    out["hours_since_sunrise"] = np.round(np.maximum(0.0, hour_float - sunrise_hr), 3)
    out["hours_until_sunset"] = np.round(np.maximum(0.0, sunset_hr - hour_float), 3)

    wind_rad = np.deg2rad(out["wind_direction_10m_fc"].fillna(0.0).to_numpy(dtype=float))
    out["wind_dir_sin_fc"] = np.sin(wind_rad)
    out["wind_dir_cos_fc"] = np.cos(wind_rad)
    return out


def classify_forecast_sky_regime(df: pd.DataFrame) -> pd.Series:
    """Categorizes forecast rows into clear, partly cloudy, or cloudy/wet forecast regimes."""
    precip = df["precipitation_fc"].fillna(0.0)
    cloud = df["cloud_cover_fc"].fillna(0.0)
    return pd.Series(
        np.where(
            (precip > 0.1) | (cloud > 75.0),
            "Cloudy / Wet (>75% Cloud or >0.1 mm/h Precip)",
            np.where(
                cloud < 25.0,
                "Clear Sky (<25% Forecast Cloud, Dry)",
                "Partly Cloudy (25-75% Forecast Cloud, Dry)",
            ),
        ),
        index=df.index,
    )


def build_day_ahead_dataset(
    portfolio: Dict[str, Any],
    forecast_df: pd.DataFrame,
    plants_by_id: Dict[str, Any],
    min_trusted_coverage_frac: float = 0.50,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Builds the complete 24-hour/day aligned day-ahead dataset for all installations:
    - Exact (H-1:30, H:30] IST actual energy buckets matched to ECMWF IFS valid_time_ist.
    - Nighttime hours (solar_elevation_deg <= 0 & shortwave_radiation_fc == 0) have actual=0.0
      when inverter is in nocturnal standby (no records during dark hours), while daylight
      hours enforce explicit coverage >= 50% and gap-free target filtering.
    - Strict pre-18:00 IST lag features joined by (plant_id, target_date).
    """
    frames: List[pd.DataFrame] = []
    coverage_audit: Dict[str, Any] = {}

    for pid, pobj in sorted(plants_by_id.items()):
        if pid not in portfolio["plants"] or portfolio["plants"][pid]["status"] != "ok":
            continue
        fc_p = forecast_df[forecast_df["plant_id"] == pid].copy()
        if fc_p.empty:
            continue

        int_df = portfolio["plants"][pid]["interval_df"]
        cap = float(pobj.installed_dc_kwp)
        actual_hr = aggregate_intervals_to_forecast_buckets(int_df, plant_id=pid, installed_dc_kwp=cap)

        # Determine dates where actual plant telemetry exists
        observed_dates = set(pd.to_datetime(portfolio["plants"][pid]["daily_df"]["local_date"]).dt.strftime("%Y-%m-%d"))
        fc_p = fc_p[fc_p["target_date"].isin(observed_dates)].copy()

        # Enrich with solar geometry & sunrise/sunset
        fc_p = _add_solar_and_daylight_features(fc_p, latitude=pobj.latitude, longitude=pobj.longitude)

        # Left-join actual hourly buckets onto the 24-hour forecast grid (no row multiplication)
        pre_n = len(fc_p)
        merged = pd.merge(
            fc_p,
            actual_hr[
                [
                    "valid_time_ist",
                    "hourly_energy_kwh",
                    "trusted_duration_hr",
                    "trusted_coverage_frac",
                    "n_records",
                    "has_daytime_gap",
                    "missing_5min_slots",
                ]
            ],
            on="valid_time_ist",
            how="left",
            validate="one_to_one",
        )
        assert len(merged) == pre_n, f"Forecast-actual join row mismatch for {pid}"

        merged["installed_dc_kwp"] = cap
        merged["is_daylight_fc"] = (merged["solar_elevation_deg"] > 0.0) | (merged["shortwave_radiation_fc"] > 0.0)
        # Nighttime hours (solar_elevation <= 0 and zero forecast radiation) have exact 0.0 kWh standby output
        night_mask = ~merged["is_daylight_fc"]
        merged["hourly_energy_kwh"] = np.where(
            night_mask & merged["hourly_energy_kwh"].isna(), 0.0, merged["hourly_energy_kwh"]
        )
        merged["trusted_coverage_frac"] = np.where(
            night_mask & merged["trusted_coverage_frac"].isna(), 1.0, merged["trusted_coverage_frac"].fillna(0.0)
        )
        merged["has_daytime_gap"] = merged["has_daytime_gap"].fillna(False).astype(bool)

        # Clean daylight target flag (excludes incomplete/gap-affected daylight targets; never fills long gaps!)
        merged["is_clean_daylight_target"] = (
            merged["is_daylight_fc"]
            & merged["hourly_energy_kwh"].notna()
            & (merged["trusted_coverage_frac"] >= float(min_trusted_coverage_frac))
            & (~merged["has_daytime_gap"])
        )

        # Join strict pre-18:00 IST lag features
        lag_df = compute_strict_cutoff_lag_features(
            int_df, target_dates=merged["target_date"].unique().tolist(), plant_id=pid, installed_dc_kwp=cap
        )
        merged = pd.merge(merged, lag_df, on=["plant_id", "target_date"], how="left", validate="many_to_one")

        # Mark complete clean days (zero daytime gaps & >= 8.0 trusted daylight hours in daily_df)
        ddf = portfolio["plants"][pid]["daily_df"].copy()
        ddf["target_date"] = pd.to_datetime(ddf["local_date"]).dt.strftime("%Y-%m-%d")
        ddf["is_complete_clean_day"] = (ddf["trusted_hours"] >= 8.0) & (ddf["daytime_gaps_gt_10m"] == 0)
        merged = pd.merge(
            merged,
            ddf[["target_date", "trusted_energy_kwh", "trusted_hours", "daytime_gaps_gt_10m", "is_complete_clean_day"]].rename(
                columns={"trusted_energy_kwh": "actual_daily_trusted_kwh"}
            ),
            on="target_date",
            how="left",
            validate="many_to_one",
        )

        merged["year_month"] = merged["target_date"].str.slice(0, 7)
        merged["sky_regime"] = classify_forecast_sky_regime(merged)
        merged["specific_yield_kwh_per_kwp"] = merged["hourly_energy_kwh"] / cap

        n_dl = int(merged["is_daylight_fc"].sum())
        n_clean_dl = int(merged["is_clean_daylight_target"].sum())
        coverage_audit[pid] = {
            "observed_days_with_forecast": int(merged["target_date"].nunique()),
            "total_24h_rows": int(len(merged)),
            "daylight_rows": n_dl,
            "clean_daylight_target_rows": n_clean_dl,
            "excluded_daylight_rows": n_dl - n_clean_dl,
            "pct_daylight_clean": round(n_clean_dl / max(n_dl, 1) * 100.0, 2),
            "complete_clean_days": int(merged.groupby("target_date")["is_complete_clean_day"].first().sum()),
        }
        frames.append(merged)

    full_df = pd.concat(frames, ignore_index=True).sort_values(["plant_id", "valid_time_ist"]).reset_index(drop=True)
    return full_df, coverage_audit


class ForecastTimeOfDayBaseline(BaseEstimator, RegressorMixin):
    """Training-only historical time-of-day capacity-normalised baseline."""

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "ForecastTimeOfDayBaseline":
        hrs = np.round(
            (np.arctan2(X["sin_hour"], X["cos_hour"]) % (2.0 * np.pi)) / (2.0 * np.pi) * 24.0
        ).astype(int) % 24
        caps = np.maximum(X["installed_dc_kwp"].to_numpy(dtype=float), 0.1)
        tmp = pd.DataFrame({"hr": hrs, "norm_y": np.asarray(y, dtype=float) / caps})
        self.hour_means_ = tmp.groupby("hr")["norm_y"].mean().to_dict()
        self.global_mean_ = float(tmp["norm_y"].mean()) if len(tmp) else 0.0
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        hrs = np.round(
            (np.arctan2(X["sin_hour"], X["cos_hour"]) % (2.0 * np.pi)) / (2.0 * np.pi) * 24.0
        ).astype(int) % 24
        caps = np.maximum(X["installed_dc_kwp"].to_numpy(dtype=float), 0.1)
        # Use 0.0 for nighttime hours not seen during daylight training (fair 24-hour baseline!)
        preds_norm = np.array([self.hour_means_.get(int(h), 0.0) for h in hrs], dtype=float)
        if "solar_elevation_deg" in X.columns and "shortwave_radiation_fc" in X.columns:
            night = (X["solar_elevation_deg"].to_numpy(dtype=float) <= 0.0) & (
                X["shortwave_radiation_fc"].to_numpy(dtype=float) <= 0.0
            )
            preds_norm = np.where(night, 0.0, preds_norm)
        return np.maximum(0.0, preds_norm * caps)


class CapacityScaledForecaster(BaseEstimator, RegressorMixin):
    """
    Predicts capacity-normalised hourly generation (kWh / kWp DC) from scale-invariant
    forecast/geometry/(optional lag) features and multiplies by `installed_dc_kwp`.
    Imputes any missing early-series lag medians strictly from training data inside the fit.
    """

    def __init__(self, estimator: BaseEstimator, feature_cols: Sequence[str]) -> None:
        self.estimator = estimator
        self.feature_cols = list(feature_cols)

    def _prepare_inner(self, X: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        inner_cols = [c for c in self.feature_cols if c != "installed_dc_kwp" and c in X.columns]
        sub = X[inner_cols].copy()
        if fit:
            self.medians_ = {c: float(sub[c].median()) if sub[c].notna().any() else 0.0 for c in inner_cols}
        for c in inner_cols:
            if sub[c].isna().any():
                sub[c] = sub[c].fillna(self.medians_.get(c, 0.0))
        return sub

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "CapacityScaledForecaster":
        caps = np.maximum(X["installed_dc_kwp"].to_numpy(dtype=float), 0.1)
        y_norm = np.asarray(y, dtype=float) / caps
        inner = self._prepare_inner(X, fit=True)
        self.estimator.fit(inner, y_norm)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        caps = np.maximum(X["installed_dc_kwp"].to_numpy(dtype=float), 0.1)
        inner = self._prepare_inner(X, fit=False)
        pred_norm = self.estimator.predict(inner)
        # Zero out strictly nighttime hours (zero elevation and zero forecast radiation)
        if "solar_elevation_deg" in X.columns and "shortwave_radiation_fc" in X.columns:
            night = (X["solar_elevation_deg"].to_numpy(dtype=float) <= 0.0) & (
                X["shortwave_radiation_fc"].to_numpy(dtype=float) <= 0.0
            )
            pred_norm = np.where(night, 0.0, pred_norm)
        return np.maximum(0.0, np.asarray(pred_norm, dtype=float) * caps)


def build_forecast_models(
    feature_cols: Sequence[str],
    random_state: int = 42,
) -> Dict[str, BaseEstimator]:
    """Builds the 4 candidate day-ahead forecasting models."""
    return {
        "Time-of-Day Historical Baseline": ForecastTimeOfDayBaseline(),
        "Ridge Regression (ECMWF IFS)": CapacityScaledForecaster(
            Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=15.0, random_state=random_state))]),
            feature_cols=feature_cols,
        ),
        "Random Forest (ECMWF IFS)": CapacityScaledForecaster(
            RandomForestRegressor(
                n_estimators=200,
                max_depth=12,
                min_samples_leaf=4,
                random_state=random_state,
                n_jobs=-1,
            ),
            feature_cols=feature_cols,
        ),
        "HistGradientBoosting (ECMWF IFS)": CapacityScaledForecaster(
            HistGradientBoostingRegressor(
                max_iter=150,
                max_depth=5,
                min_samples_leaf=12,
                l2_regularization=1.0,
                random_state=random_state,
            ),
            feature_cols=feature_cols,
        ),
    }


def compute_forecast_metrics(
    eval_daylight_df: pd.DataFrame,
    y_pred_daylight: np.ndarray,
    full_24h_df: Optional[pd.DataFrame] = None,
    y_pred_24h: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Computes hourly daylight metrics AND 24-hour summed daily total-energy metrics.
    Daily energy verification sums 24 hourly predictions per target date and compares
    against actual daily trusted energy on complete clean days (and all observed days).
    """
    y_true = eval_daylight_df[FORECAST_TARGET].to_numpy(dtype=float)
    yp = np.maximum(0.0, np.asarray(y_pred_daylight, dtype=float))
    res = yp - y_true  # predicted - actual

    mae = float(mean_absolute_error(y_true, yp))
    rmse = float(root_mean_squared_error(y_true, yp))
    r2 = float(r2_score(y_true, yp)) if len(y_true) >= 2 and np.var(y_true) > 0 else float("nan")
    y_sum = float(np.sum(y_true))
    wape = float(np.sum(np.abs(res)) / y_sum * 100.0) if y_sum > 1e-6 else float("nan")

    caps = np.maximum(eval_daylight_df["installed_dc_kwp"].to_numpy(dtype=float), 0.1)
    mae_kwp = float(mean_absolute_error(y_true / caps, yp / caps))
    rmse_kwp = float(root_mean_squared_error(y_true / caps, yp / caps))

    # Daily total energy verification from 24-hour sums
    if full_24h_df is not None and y_pred_24h is not None and not full_24h_df.empty:
        d_tmp = full_24h_df[["plant_id", "target_date", "installed_dc_kwp", "actual_daily_trusted_kwh", "is_complete_clean_day"]].copy()
        d_tmp["pred_h"] = np.maximum(0.0, np.asarray(y_pred_24h, dtype=float))
        daily = d_tmp.groupby(["plant_id", "target_date"], as_index=False).agg(
            pred_daily_kwh=("pred_h", "sum"),
            actual_daily_kwh=("actual_daily_trusted_kwh", "first"),
            installed_dc_kwp=("installed_dc_kwp", "first"),
            is_complete_clean_day=("is_complete_clean_day", "first"),
        ).dropna(subset=["actual_daily_kwh"])
    else:
        d_tmp = eval_daylight_df[["plant_id", "target_date", "installed_dc_kwp", FORECAST_TARGET]].copy()
        d_tmp["pred_h"] = yp
        daily = d_tmp.groupby(["plant_id", "target_date"], as_index=False).agg(
            pred_daily_kwh=("pred_h", "sum"),
            actual_daily_kwh=(FORECAST_TARGET, "sum"),
            installed_dc_kwp=("installed_dc_kwp", "first"),
        )
        daily["is_complete_clean_day"] = True

    # Prefer complete clean days for daily total verification; fallback to all days if none flagged
    clean_daily = daily[daily["is_complete_clean_day"].astype(bool)]
    d_eval = clean_daily if len(clean_daily) >= 3 else daily
    d_true = d_eval["actual_daily_kwh"].to_numpy(dtype=float)
    d_pred = d_eval["pred_daily_kwh"].to_numpy(dtype=float)
    d_caps = np.maximum(d_eval["installed_dc_kwp"].to_numpy(dtype=float), 0.1)

    daily_mae = float(mean_absolute_error(d_true, d_pred)) if len(d_eval) else float("nan")
    daily_rmse = float(root_mean_squared_error(d_true, d_pred)) if len(d_eval) else float("nan")
    daily_mae_kwp = float(mean_absolute_error(d_true / d_caps, d_pred / d_caps)) if len(d_eval) else float("nan")
    daily_wape = float(np.sum(np.abs(d_pred - d_true)) / np.sum(d_true) * 100.0) if np.sum(d_true) > 1e-6 else float("nan")
    daily_r2 = float(r2_score(d_true, d_pred)) if len(d_eval) >= 2 and np.var(d_true) > 0 else float("nan")

    return {
        "n_hours": int(len(y_true)),
        "n_days_evaluated": int(len(d_eval)),
        "n_days_total": int(len(daily)),
        "mae_kwh": round(mae, 4),
        "rmse_kwh": round(rmse, 4),
        "r2": round(r2, 4) if not np.isnan(r2) else None,
        "wape_pct": round(wape, 2) if not np.isnan(wape) else None,
        "mae_kwh_per_kwp": round(mae_kwp, 4),
        "rmse_kwh_per_kwp": round(rmse_kwp, 4),
        "nmae_pct_dc_kwp": round(mae_kwp * 100.0, 2),
        "daily_mae_kwh": round(daily_mae, 3) if not np.isnan(daily_mae) else None,
        "daily_rmse_kwh": round(daily_rmse, 3) if not np.isnan(daily_rmse) else None,
        "daily_mae_kwh_per_kwp": round(daily_mae_kwp, 3) if not np.isnan(daily_mae_kwp) else None,
        "daily_wape_pct": round(daily_wape, 2) if not np.isnan(daily_wape) else None,
        "daily_r2": round(daily_r2, 4) if not np.isnan(daily_r2) else None,
        "mean_bias_kwh": round(float(np.mean(res)), 4),
    }


def _empirical_abs_quantile(abs_residuals: np.ndarray, nominal_level: float) -> float:
    """
    Finite-sample adjusted empirical quantile of absolute validation residuals:
        q = quantile(|r_val|, min(1.0, ceil((n + 1) * level) / n))
    """
    arr = np.asarray(abs_residuals, dtype=float)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return 0.0
    n = len(arr)
    adj_q = min(1.0, float(np.ceil((n + 1) * nominal_level) / n))
    return float(np.quantile(arr, adj_q, method="higher" if adj_q < 1.0 else "linear"))


def calibrate_and_evaluate_empirical_intervals(
    val_24h_df: pd.DataFrame,
    test_24h_df: pd.DataFrame,
    levels: Tuple[float, ...] = (0.80, 0.90),
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Priority 4: Calibrates empirical prediction intervals STRICTLY on September 2026
    validation residuals (never touching October test data!), clips lower bounds at 0.0 kWh,
    and evaluates empirical coverage and mean interval width on October 2026 held-out test.

    Explicitly labeled "Empirical prediction interval" (NOT distribution-free guaranteed
    conformal coverage under temporal autocorrelation and limited calibration sample size).
    """
    v24 = val_24h_df.copy()
    t24 = test_24h_df.copy()

    # Daily aggregation of 24-hour predictions vs actual daily trusted energy
    def _agg_daily(df_in: pd.DataFrame) -> pd.DataFrame:
        return (
            df_in.groupby(["plant_id", "target_date"], as_index=False)
            .agg(
                installed_dc_kwp=("installed_dc_kwp", "first"),
                pred_daily_kwh=("predicted_kwh", "sum"),
                actual_daily_kwh=("actual_daily_trusted_kwh", "first"),
                is_complete_clean_day=("is_complete_clean_day", "first"),
                day_fc_shortwave_kwh_m2=("shortwave_radiation_fc", lambda s: float(s.sum()) / 1000.0),
                day_fc_cloud_pct=("cloud_cover_fc", "mean"),
                day_fc_precip_mm=("precipitation_fc", "sum"),
                run_initialisation_utc=("run_initialisation_utc", "first"),
                assumed_issue_time_ist=("assumed_issue_time_ist", "first"),
            )
            .dropna(subset=["actual_daily_kwh"])
        )

    v_daily = _agg_daily(v24)
    t_daily = _agg_daily(t24)

    # Sky class on daily forecast for clear vs cloudy evaluation
    t_daily["day_sky_class"] = np.where(
        (t_daily["day_fc_cloud_pct"] < 30.0) & (t_daily["day_fc_precip_mm"] <= 0.5),
        "Clear Forecast Days",
        "Cloudy / Wet Forecast Days",
    )

    per_plant_cal: Dict[str, Any] = {}
    daily_test_parts: List[pd.DataFrame] = []
    hourly_test_parts: List[pd.DataFrame] = []
    hourly_val_parts: List[pd.DataFrame] = []

    for pid in sorted(t_daily["plant_id"].unique().tolist()):
        vd_p = v_daily[v_daily["plant_id"] == pid].copy()
        # Use clean days for calibration when >= 10 exist; otherwise all Sept days
        vd_cal = vd_p[vd_p["is_complete_clean_day"].astype(bool)]
        if len(vd_cal) < 10:
            vd_cal = vd_p
        abs_res_daily = np.abs(vd_cal["actual_daily_kwh"].to_numpy() - vd_cal["pred_daily_kwh"].to_numpy())

        td_p = t_daily[t_daily["plant_id"] == pid].copy()
        vh_p = v24[(v24["plant_id"] == pid) & v24["is_clean_daylight_target"].astype(bool)].copy()
        th_p = t24[t24["plant_id"] == pid].copy()
        abs_res_hourly = np.abs(vh_p[FORECAST_TARGET].to_numpy() - vh_p["predicted_kwh"].to_numpy())

        # Hourly quantiles per local hour bucket when >= 10 validation samples exist; else daylight pooled quantile
        hour_q_map: Dict[float, Dict[int, float]] = {lvl: {} for lvl in levels}
        pooled_h_q: Dict[float, float] = {}
        daily_q: Dict[float, float] = {}

        for lvl in levels:
            daily_q[lvl] = _empirical_abs_quantile(abs_res_daily, lvl)
            pooled_h_q[lvl] = _empirical_abs_quantile(abs_res_hourly, lvl)
            for hr, hgrp in vh_p.groupby("hour_of_day"):
                if len(hgrp) >= 10:
                    hour_q_map[lvl][int(hr)] = _empirical_abs_quantile(
                        np.abs(hgrp[FORECAST_TARGET].to_numpy() - hgrp["predicted_kwh"].to_numpy()), lvl
                    )
                else:
                    hour_q_map[lvl][int(hr)] = pooled_h_q[lvl]

            pct_lbl = int(round(lvl * 100))
            td_p[f"lower_{pct_lbl}_kwh"] = np.maximum(0.0, td_p["pred_daily_kwh"] - daily_q[lvl])
            td_p[f"upper_{pct_lbl}_kwh"] = td_p["pred_daily_kwh"] + daily_q[lvl]
            td_p[f"width_{pct_lbl}_kwh"] = td_p[f"upper_{pct_lbl}_kwh"] - td_p[f"lower_{pct_lbl}_kwh"]
            td_p[f"covered_{pct_lbl}"] = (
                (td_p["actual_daily_kwh"] >= td_p[f"lower_{pct_lbl}_kwh"])
                & (td_p["actual_daily_kwh"] <= td_p[f"upper_{pct_lbl}_kwh"])
            )

            # Hourly intervals (0.0 on strict nighttime hours; clipped at 0.0 on daylight)
            for df_target in (th_p,):
                q_vec = np.array(
                    [hour_q_map[lvl].get(int(h), pooled_h_q[lvl]) for h in df_target["hour_of_day"]],
                    dtype=float,
                )
                is_night = ~df_target["is_daylight_fc"].astype(bool)
                q_vec = np.where(is_night, 0.0, q_vec)
                df_target[f"lower_{pct_lbl}_kwh"] = np.maximum(0.0, df_target["predicted_kwh"] - q_vec)
                df_target[f"upper_{pct_lbl}_kwh"] = np.where(is_night, 0.0, df_target["predicted_kwh"] + q_vec)
                df_target[f"width_{pct_lbl}_kwh"] = df_target[f"upper_{pct_lbl}_kwh"] - df_target[f"lower_{pct_lbl}_kwh"]
                df_target[f"covered_{pct_lbl}"] = np.where(
                    df_target["is_clean_daylight_target"].astype(bool),
                    (df_target[FORECAST_TARGET] >= df_target[f"lower_{pct_lbl}_kwh"])
                    & (df_target[FORECAST_TARGET] <= df_target[f"upper_{pct_lbl}_kwh"]),
                    np.nan,
                )

        # Evaluate October coverage on complete clean days (and all October days)
        td_clean = td_p[td_p["is_complete_clean_day"].astype(bool)]
        td_eval = td_clean if len(td_clean) >= 3 else td_p
        th_clean = th_p[th_p["is_clean_daylight_target"].astype(bool)]

        plant_entry: Dict[str, Any] = {
            "plant_id": pid,
            "calibration_split": "September 2026 validation residuals ONLY (October test never used)",
            "calibration_daily_samples": int(len(vd_cal)),
            "calibration_hourly_samples": int(len(vh_p)),
            "test_daily_samples_evaluated": int(len(td_eval)),
            "test_daily_samples_total": int(len(td_p)),
            "test_hourly_samples_evaluated": int(len(th_clean)),
            "daily_intervals": {},
            "hourly_intervals": {},
        }
        for lvl in levels:
            pct = int(round(lvl * 100))
            plant_entry["daily_intervals"][f"{pct}pct"] = {
                "nominal_pct": pct,
                "half_width_quantile_kwh": round(daily_q[lvl], 3),
                "empirical_coverage_pct": round(float(td_eval[f"covered_{pct}"].mean() * 100.0), 2),
                "empirical_coverage_all_oct_days_pct": round(float(td_p[f"covered_{pct}"].mean() * 100.0), 2),
                "mean_interval_width_kwh": round(float(td_eval[f"width_{pct}_kwh"].mean()), 3),
            }
            plant_entry["hourly_intervals"][f"{pct}pct"] = {
                "nominal_pct": pct,
                "pooled_half_width_quantile_kwh": round(pooled_h_q[lvl], 4),
                "empirical_coverage_pct": round(float(th_clean[f"covered_{pct}"].mean() * 100.0), 2),
                "mean_interval_width_kwh": round(float(th_clean[f"width_{pct}_kwh"].mean()), 4),
            }
        per_plant_cal[pid] = plant_entry
        daily_test_parts.append(td_p)
        hourly_test_parts.append(th_p)
        hourly_val_parts.append(vh_p)

    daily_test_df = pd.concat(daily_test_parts, ignore_index=True).sort_values(["plant_id", "target_date"]).reset_index(drop=True)
    hourly_test_df = pd.concat(hourly_test_parts, ignore_index=True).sort_values(["plant_id", "valid_time_ist"]).reset_index(drop=True)

    # Portfolio-wide October test coverage (overall + clear vs cloudy days)
    td_all_clean = daily_test_df[daily_test_df["is_complete_clean_day"].astype(bool)]
    th_all_clean = hourly_test_df[hourly_test_df["is_clean_daylight_target"].astype(bool)]

    overall_daily: Dict[str, Any] = {}
    overall_hourly: Dict[str, Any] = {}
    by_sky_daily: Dict[str, Any] = {}

    for lvl in levels:
        pct = int(round(lvl * 100))
        overall_daily[f"{pct}pct"] = {
            "nominal_pct": pct,
            "n_clean_days": int(len(td_all_clean)),
            "empirical_coverage_pct": round(float(td_all_clean[f"covered_{pct}"].mean() * 100.0), 2),
            "empirical_coverage_all_days_pct": round(float(daily_test_df[f"covered_{pct}"].mean() * 100.0), 2),
            "mean_interval_width_kwh": round(float(td_all_clean[f"width_{pct}_kwh"].mean()), 3),
        }
        overall_hourly[f"{pct}pct"] = {
            "nominal_pct": pct,
            "n_clean_hours": int(len(th_all_clean)),
            "empirical_coverage_pct": round(float(th_all_clean[f"covered_{pct}"].mean() * 100.0), 2),
            "mean_interval_width_kwh": round(float(th_all_clean[f"width_{pct}_kwh"].mean()), 4),
        }

    for sky_cls, grp in td_all_clean.groupby("day_sky_class", sort=True):
        by_sky_daily[str(sky_cls)] = {
            "n_days": int(len(grp)),
            **{
                f"coverage_{int(round(lvl * 100))}pct": round(float(grp[f"covered_{int(round(lvl * 100))}"].mean() * 100.0), 2)
                for lvl in levels
            },
            **{
                f"mean_width_{int(round(lvl * 100))}pct_kwh": round(float(grp[f"width_{int(round(lvl * 100))}_kwh"].mean()), 3)
                for lvl in levels
            },
        }

    # Portfolio-summed daily forecast interval across the 3 installations (11 kWp total)
    # Calibrated strictly from September portfolio-total residuals across common clean days
    v_port = (
        v_daily[v_daily["is_complete_clean_day"].astype(bool)]
        .groupby("target_date", as_index=False)
        .agg(
            n_plants=("plant_id", "nunique"),
            pred_port_kwh=("pred_daily_kwh", "sum"),
            actual_port_kwh=("actual_daily_kwh", "sum"),
        )
    )
    v_port_3 = v_port[v_port["n_plants"] == v_daily["plant_id"].nunique()]
    if len(v_port_3) < 5:
        v_port_3 = v_daily.groupby("target_date", as_index=False).agg(
            n_plants=("plant_id", "nunique"),
            pred_port_kwh=("pred_daily_kwh", "sum"),
            actual_port_kwh=("actual_daily_kwh", "sum"),
        )
    t_port = (
        daily_test_df.groupby("target_date", as_index=False)
        .agg(
            n_plants=("plant_id", "nunique"),
            pred_port_kwh=("pred_daily_kwh", "sum"),
            actual_port_kwh=("actual_daily_kwh", "sum"),
            all_clean=("is_complete_clean_day", "all"),
        )
    )
    t_port_3 = t_port[t_port["n_plants"] == daily_test_df["plant_id"].nunique()].copy()
    port_abs_res = np.abs(v_port_3["actual_port_kwh"].to_numpy() - v_port_3["pred_port_kwh"].to_numpy())
    portfolio_interval_summary: Dict[str, Any] = {
        "calibration_days": int(len(v_port_3)),
        "test_common_3plant_days": int(len(t_port_3)),
    }
    for lvl in levels:
        pct = int(round(lvl * 100))
        q_p = _empirical_abs_quantile(port_abs_res, lvl)
        if not t_port_3.empty:
            lo = np.maximum(0.0, t_port_3["pred_port_kwh"] - q_p)
            hi = t_port_3["pred_port_kwh"] + q_p
            cov = ((t_port_3["actual_port_kwh"] >= lo) & (t_port_3["actual_port_kwh"] <= hi)).mean() * 100.0
            portfolio_interval_summary[f"{pct}pct"] = {
                "half_width_kwh": round(q_p, 3),
                "empirical_coverage_pct": round(float(cov), 2),
                "mean_width_kwh": round(float((hi - lo).mean()), 3),
            }

    uncertainty_report = {
        "label": "Empirical prediction interval",
        "disclaimer": (
            "Calibrated strictly on September 2026 validation absolute residuals; October 2026 "
            "held-out test data were never used for quantile calibration. Because solar generation "
            "exhibits temporal autocorrelation, seasonal shift (monsoon Sept -> autumn Oct), and "
            "limited calibration sample size (~30 days/home), these are Empirical prediction "
            "intervals rather than distribution-free guaranteed conformal intervals."
        ),
        "overall_daily_test": overall_daily,
        "overall_hourly_test": overall_hourly,
        "daily_test_by_sky_class": by_sky_daily,
        "by_plant": per_plant_cal,
        "portfolio_total_daily_interval": portfolio_interval_summary,
    }
    return daily_test_df, hourly_test_df, uncertainty_report


def run_day_ahead_temporal_backtest(
    full_24h_df: pd.DataFrame,
    random_state: int = 42,
    save_model_path: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """
    Priority 2 & 3: Fixed-cycle day-ahead forecasting backtest per installation.
    - Train: May–August 2026 (`year_month <= '2026-08'`)
    - Validation / Uncertainty Calibration: September 2026 (`year_month == '2026-09'`)
    - Held-out Test: October 2026 (`year_month == '2026-10'`)
    Fallback to 60/20/20 chronological local dates if a synthetic fixture has < 3 months.
    """
    plant_ids = sorted(full_24h_df["plant_id"].astype(str).unique().tolist())
    per_plant_results: Dict[str, Any] = {}
    per_plant_models: Dict[str, BaseEstimator] = {}
    val_24h_frames: List[pd.DataFrame] = []
    test_24h_frames: List[pd.DataFrame] = []
    all_24h_frames: List[pd.DataFrame] = []

    model_names = list(build_forecast_models(DAY_AHEAD_FEATURES_WITH_LAGS, random_state=random_state).keys())

    for pid in plant_ids:
        p24 = full_24h_df[full_24h_df["plant_id"].astype(str) == pid].copy().sort_values("valid_time_ist")
        months = sorted(p24["year_month"].unique().tolist())

        if set(["2026-09", "2026-10"]).issubset(set(months)) and any(m <= "2026-08" for m in months):
            tr24 = p24[p24["year_month"] <= "2026-08"].copy()
            va24 = p24[p24["year_month"] == "2026-09"].copy()
            te24 = p24[p24["year_month"] == "2026-10"].copy()
            split_desc = "Train May–Aug 2026 / Val Sept 2026 / Test Oct 2026"
        else:
            udates = np.sort(p24["target_date"].unique())
            n_d = len(udates)
            n_tr = max(1, int(np.floor(0.60 * n_d)))
            n_va = max(1, int(np.floor(0.20 * n_d)))
            if n_tr + n_va >= n_d:
                n_va = max(1, n_d - n_tr - 1)
            tr24 = p24[p24["target_date"].isin(udates[:n_tr])].copy()
            va24 = p24[p24["target_date"].isin(udates[n_tr : n_tr + n_va])].copy()
            te24 = p24[p24["target_date"].isin(udates[n_tr + n_va :])].copy()
            split_desc = "Chronological 60/20/20 date split"

        # Strict chronological disjointness assertions
        assert set(tr24["target_date"]).isdisjoint(set(va24["target_date"]))
        assert set(va24["target_date"]).isdisjoint(set(te24["target_date"]))
        assert max(tr24["target_date"]) < min(va24["target_date"]) < max(va24["target_date"]) < min(te24["target_date"])

        # Train & evaluate hourly regression on clean daylight targets only; sum 24h predictions for daily energy
        tr_dl = tr24[tr24["is_clean_daylight_target"].astype(bool)].copy()
        va_dl = va24[va24["is_clean_daylight_target"].astype(bool)].copy()
        te_dl = te24[te24["is_clean_daylight_target"].astype(bool)].copy()

        models = build_forecast_models(DAY_AHEAD_FEATURES_WITH_LAGS, random_state=random_state)
        val_m: Dict[str, Any] = {}
        test_m: Dict[str, Any] = {}
        fitted: Dict[str, BaseEstimator] = {}

        X_tr, y_tr = tr_dl[DAY_AHEAD_FEATURES_WITH_LAGS], tr_dl[FORECAST_TARGET]
        for name, est in models.items():
            est.fit(X_tr, y_tr)
            fitted[name] = est
            va_dl_pred = np.maximum(0.0, est.predict(va_dl[DAY_AHEAD_FEATURES_WITH_LAGS]))
            va_24_pred = np.maximum(0.0, est.predict(va24[DAY_AHEAD_FEATURES_WITH_LAGS]))
            te_dl_pred = np.maximum(0.0, est.predict(te_dl[DAY_AHEAD_FEATURES_WITH_LAGS]))
            te_24_pred = np.maximum(0.0, est.predict(te24[DAY_AHEAD_FEATURES_WITH_LAGS]))

            val_m[name] = compute_forecast_metrics(va_dl, va_dl_pred, full_24h_df=va24, y_pred_24h=va_24_pred)
            test_m[name] = compute_forecast_metrics(te_dl, te_dl_pred, full_24h_df=te24, y_pred_24h=te_24_pred)

        # Strict validation-only model selection (lowest September validation hourly MAE)
        sel_name = min(val_m.keys(), key=lambda k: val_m[k]["mae_kwh"])
        sel_est = fitted[sel_name]
        per_plant_models[pid] = sel_est

        for part_df, sp_lbl in ((tr24, "train"), (va24, "validation"), (te24, "test")):
            part_df["predicted_kwh"] = np.maximum(0.0, sel_est.predict(part_df[DAY_AHEAD_FEATURES_WITH_LAGS]))
            part_df["residual_kwh"] = part_df["predicted_kwh"] - part_df[FORECAST_TARGET]
            part_df["split"] = sp_lbl
            part_df["model_used"] = sel_name

        val_24h_frames.append(va24)
        test_24h_frames.append(te24)
        all_24h_frames.extend([tr24, va24, te24])

        # Clear-sky vs cloudy-sky performance on held-out October test daylight hours
        te_dl_eval = te24[te24["is_clean_daylight_target"].astype(bool)]
        by_sky_test: Dict[str, Any] = {}
        for reg in FORECAST_SKY_REGIMES:
            sub = te_dl_eval[te_dl_eval["sky_regime"] == reg]
            if len(sub) >= 3:
                by_sky_test[reg] = compute_forecast_metrics(sub, sub["predicted_kwh"].to_numpy())

        per_plant_results[pid] = {
            "plant_id": pid,
            "installed_dc_kwp": float(p24["installed_dc_kwp"].iloc[0]),
            "split_description": split_desc,
            "split_counts": {
                "train_days": int(tr24["target_date"].nunique()),
                "train_clean_daylight_hours": int(len(tr_dl)),
                "val_days": int(va24["target_date"].nunique()),
                "val_clean_daylight_hours": int(len(va_dl)),
                "test_days": int(te24["target_date"].nunique()),
                "test_clean_daylight_hours": int(len(te_dl)),
            },
            "selected_model": sel_name,
            "selection_criterion": "Lowest September 2026 Validation Hourly MAE (October test never used)",
            "validation_metrics": val_m,
            "test_metrics": test_m,
            "selected_val_metrics": val_m[sel_name],
            "selected_test_metrics": test_m[sel_name],
            "test_by_sky_regime": by_sky_test,
        }

    val_24h_all = pd.concat(val_24h_frames, ignore_index=True)
    test_24h_all = pd.concat(test_24h_frames, ignore_index=True)
    all_24h_pred = pd.concat(all_24h_frames, ignore_index=True).sort_values(["plant_id", "valid_time_ist"]).reset_index(drop=True)

    # Calibrate empirical prediction intervals strictly on September val and evaluate on October test
    daily_test_intervals_df, hourly_test_intervals_df, uncertainty_report = calibrate_and_evaluate_empirical_intervals(
        val_24h_all, test_24h_all, levels=(0.80, 0.90)
    )

    # Clear vs Cloudy pooled across all 3 plants on October held-out test
    te_dl_all = test_24h_all[test_24h_all["is_clean_daylight_target"].astype(bool)]
    pooled_sky_test: Dict[str, Any] = {}
    for reg in FORECAST_SKY_REGIMES:
        sub = te_dl_all[te_dl_all["sky_regime"] == reg]
        if len(sub) >= 3:
            pooled_sky_test[reg] = compute_forecast_metrics(sub, sub["predicted_kwh"].to_numpy())

    if save_model_path is not None:
        sp = Path(save_model_path)
        sp.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "per_plant_models": per_plant_models,
                "per_plant_selected_names": {p: per_plant_results[p]["selected_model"] for p in plant_ids},
                "features_with_lags": DAY_AHEAD_FEATURES_WITH_LAGS,
                "features_cross_site": DAY_AHEAD_FEATURES_CROSS_SITE,
                "weather_model": WEATHER_MODEL_ID,
                "issue_cutoff_ist": "18:00 IST on D-1 (run D-1 06:00 UTC)",
                "uncertainty_calibration": uncertainty_report,
            },
            sp,
        )

    return {
        "experiment": "Day-Ahead Residential PV Forecasting Backtest (ECMWF IFS HRES, Issue D-1 18:00 IST)",
        "weather_model": WEATHER_MODEL_ID,
        "models_evaluated": model_names,
        "per_plant_results": per_plant_results,
        "pooled_test_by_sky_regime": pooled_sky_test,
        "uncertainty": uncertainty_report,
        "all_24h_predictions_df": all_24h_pred,
        "daily_test_intervals_df": daily_test_intervals_df,
        "hourly_test_intervals_df": hourly_test_intervals_df,
        "per_plant_estimators": per_plant_models,
    }


def run_day_ahead_cross_site_lopo(
    full_24h_df: pd.DataFrame,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Priority 3: Three-plant Leave-One-Plant-Out Day-Ahead Forecasting experiment:
    - Exp 1: Train HOME_001 + HOME_002 -> Test unseen HOME_003
    - Exp 2: Train HOME_001 + HOME_003 -> Test unseen HOME_002
    - Exp 3: Train HOME_002 + HOME_003 -> Test unseen HOME_001

    Strict No-Leakage Rules:
    - Uses ONLY `DAY_AHEAD_FEATURES_CROSS_SITE` (no `plant_id`, no site-specific historical lags).
    - Within each fold, trains on May–Aug of the 2 training plants, selects the winning model on
      September validation of ONLY the 2 training plants, refits on May–Sept of the 2 training
      plants (or evaluates on unseen held-out October test so BOTH unseen plant AND unseen future
      dates hold simultaneously!), and also reports full May–Oct unseen-plant metrics cleanly.
    """
    assert "plant_id" not in DAY_AHEAD_FEATURES_CROSS_SITE
    unique_plants = sorted(full_24h_df["plant_id"].astype(str).unique().tolist())
    if len(unique_plants) < 2:
        return {"status": "awaiting_additional_plants", "n_plants": len(unique_plants), "folds": []}

    fold_order = ["HOME_003", "HOME_002", "HOME_001"] if unique_plants == ["HOME_001", "HOME_002", "HOME_003"] else unique_plants
    folds: List[Dict[str, Any]] = []

    for exp_idx, held_out in enumerate(fold_order, start=1):
        tr_all = full_24h_df[full_24h_df["plant_id"].astype(str) != held_out].copy()
        te_all = full_24h_df[full_24h_df["plant_id"].astype(str) == held_out].copy()
        train_plants = sorted(tr_all["plant_id"].astype(str).unique().tolist())
        assert held_out not in set(train_plants)

        # Strict temporal + spatial split:
        # Internal model selection strictly on training plants' May-Aug -> Sept
        # Final unseen test on held-out plant's October (strictly unseen plant AND unseen future month!)
        # Plus full-horizon (May-Oct) unseen-plant metrics for comparison with ERA5 LOPO.
        months_tr = sorted(tr_all["year_month"].unique().tolist())
        if "2026-09" in months_tr and "2026-10" in months_tr:
            in_tr_dl = tr_all[(tr_all["year_month"] <= "2026-08") & tr_all["is_clean_daylight_target"].astype(bool)]
            in_va_dl = tr_all[(tr_all["year_month"] == "2026-09") & tr_all["is_clean_daylight_target"].astype(bool)]
            fit_tr_oct_dl = tr_all[(tr_all["year_month"] <= "2026-09") & tr_all["is_clean_daylight_target"].astype(bool)]
            te_oct_24 = te_all[te_all["year_month"] == "2026-10"].copy()
            te_oct_dl = te_oct_24[te_oct_24["is_clean_daylight_target"].astype(bool)]
        else:
            ud = np.sort(tr_all["target_date"].unique())
            c1, c2 = max(1, int(0.6 * len(ud))), max(2, int(0.8 * len(ud)))
            in_tr_dl = tr_all[tr_all["target_date"].isin(ud[:c1]) & tr_all["is_clean_daylight_target"].astype(bool)]
            in_va_dl = tr_all[tr_all["target_date"].isin(ud[c1:c2]) & tr_all["is_clean_daylight_target"].astype(bool)]
            fit_tr_oct_dl = tr_all[tr_all["target_date"].isin(ud[:c2]) & tr_all["is_clean_daylight_target"].astype(bool)]
            te_oct_24 = te_all[te_all["target_date"].isin(ud[c2:])].copy()
            te_oct_dl = te_oct_24[te_oct_24["is_clean_daylight_target"].astype(bool)]

        # 1. Model selection strictly on training plants (May-Aug -> Sept)
        sel_models = build_forecast_models(DAY_AHEAD_FEATURES_CROSS_SITE, random_state=random_state)
        in_val_scores: Dict[str, float] = {}
        for m_name, est in sel_models.items():
            est.fit(in_tr_dl[DAY_AHEAD_FEATURES_CROSS_SITE], in_tr_dl[FORECAST_TARGET])
            vp = np.maximum(0.0, est.predict(in_va_dl[DAY_AHEAD_FEATURES_CROSS_SITE]))
            vm = compute_forecast_metrics(in_va_dl, vp)
            in_val_scores[m_name] = vm["mae_kwh_per_kwp"]

        selected_model = min(in_val_scores.keys(), key=lambda k: in_val_scores[k])

        # 2. Strict Unseen-Plant + Unseen-Future-Month evaluation (Train May-Sept on 2 homes -> Test Oct on unseen 3rd home)
        oct_models = build_forecast_models(DAY_AHEAD_FEATURES_CROSS_SITE, random_state=random_state)
        unseen_oct_by_model: Dict[str, Any] = {}
        for m_name, est in oct_models.items():
            est.fit(fit_tr_oct_dl[DAY_AHEAD_FEATURES_CROSS_SITE], fit_tr_oct_dl[FORECAST_TARGET])
            p_dl = np.maximum(0.0, est.predict(te_oct_dl[DAY_AHEAD_FEATURES_CROSS_SITE]))
            p_24 = np.maximum(0.0, est.predict(te_oct_24[DAY_AHEAD_FEATURES_CROSS_SITE]))
            unseen_oct_by_model[m_name] = compute_forecast_metrics(
                te_oct_dl, p_dl, full_24h_df=te_oct_24, y_pred_24h=p_24
            )

        # 3. Full-horizon May-Oct spatial LOPO (Train May-Oct on 2 homes -> Test May-Oct on unseen 3rd home)
        tr_full_dl = tr_all[tr_all["is_clean_daylight_target"].astype(bool)]
        te_full_dl = te_all[te_all["is_clean_daylight_target"].astype(bool)]
        full_models = build_forecast_models(DAY_AHEAD_FEATURES_CROSS_SITE, random_state=random_state)
        unseen_full_by_model: Dict[str, Any] = {}
        for m_name, est in full_models.items():
            est.fit(tr_full_dl[DAY_AHEAD_FEATURES_CROSS_SITE], tr_full_dl[FORECAST_TARGET])
            p_dl = np.maximum(0.0, est.predict(te_full_dl[DAY_AHEAD_FEATURES_CROSS_SITE]))
            p_24 = np.maximum(0.0, est.predict(te_all[DAY_AHEAD_FEATURES_CROSS_SITE]))
            unseen_full_by_model[m_name] = compute_forecast_metrics(
                te_full_dl, p_dl, full_24h_df=te_all, y_pred_24h=p_24
            )

        folds.append(
            {
                "experiment_number": exp_idx,
                "experiment_label": f"Exp {exp_idx}: Train {' + '.join(train_plants)} -> Test unseen {held_out}",
                "train_plants": train_plants,
                "held_out_plant": held_out,
                "held_out_dc_kwp": float(te_all["installed_dc_kwp"].iloc[0]),
                "train_only_selected_model": selected_model,
                "train_internal_val_mae_per_kwp": {k: round(v, 4) for k, v in in_val_scores.items()},
                "selected_unseen_oct_metrics": unseen_oct_by_model[selected_model],
                "unseen_oct_by_model": unseen_oct_by_model,
                "selected_unseen_may_oct_metrics": unseen_full_by_model[selected_model],
                "unseen_may_oct_by_model": unseen_full_by_model,
            }
        )

    return {
        "experiment": "Three-Plant Cross-Site Day-Ahead Forecasting (Leave-One-Plant-Out, ECMWF IFS)",
        "status": "completed_three_plant_limited" if len(unique_plants) <= 3 else "completed",
        "n_plants": len(unique_plants),
        "is_statistically_limited": bool(len(unique_plants) <= 3),
        "limitation_note": (
            "Evaluated across 3 Lucknow rooftop installations only. Provides credible local evidence "
            "of cold-start capacity-normalised day-ahead transfer (3 kWp <-> 5 kWp), NOT proven "
            "nationwide or multi-climate generalisation."
        ),
        "folds": folds,
    }
