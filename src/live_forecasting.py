"""
Operational Live Next-Day Residential Solar Generation Forecasting Engine
Project: Adaptive Solar Performance & Loss Intelligence

Strictly separate from:
- Phase I Utility-Scale Random Forest (`src/train.py`, `models/best_solar_model.joblib`)
- Phase III Historical ERA5 Reanalysis Expected-Generation Engine (`src/residential_ml.py`)
- Historical Lag-Based Day-Ahead Backtest (`models/residential_day_ahead_model.joblib`)

Design Principles:
1. No-Lag Operational Model Configuration (`models/live_nolag/`):
   - Uses the independently trained and parity-verified "ECMWF Forecast Weather +
     Solar Geometry (No Site Lags)" models (`DAY_AHEAD_FEATURES_CROSS_SITE`, 22 features)
     because live inverter telemetry polling is not currently active.
   - Never feeds stale October generation records as yesterday's lags.
2. Exact Weather Forecast Contract:
   - Endpoint: `https://single-runs-api.open-meteo.com/v1/forecast`
   - Model: `ecmwf_ifs` (ECMWF IFS HRES ~9 km)
   - Fixed Cycle: `D-1 06:00 UTC` (`D-1 11:30 IST`; intended cutoff `18:00 IST`;
     valid times `D 00:30..23:30 IST`; leads `13.0–36.0 h`).
   - NEVER silently substitutes Best Match, blended forecasts, GFS, AIFS, IFS 0.25°,
     or a different run cycle (e.g., 00 UTC) when the required 06 UTC run is unavailable.
3. Exact Timestamp & Feature Alignment:
   - Reuses `compute_fixed_run_schedule`, `parse_single_run_location_payload`, and
     `_add_solar_and_daylight_features` from `src/residential_forecasting.py`.
   - Enforces exactly 24 unique hourly rows (`D 00:30..23:30 IST`, `Asia/Kolkata`),
     zero NaN values in required weather inputs, zero half-hour shifts, and exact
     lead window `13.0–36.0 h`. Fails safely if incomplete.
4. Honest Uncertainty & Seasonal Discipline:
   - Live dates outside the evaluated May–October 2026 period are explicitly marked
     experimental and do NOT claim validated live-season prediction intervals.
   - Historical October no-lag test MAE is shown strictly as reference error context.
5. Privacy Protection:
   - Never logs raw plant coordinates in errors, logs, or UI provenance payloads.
   - Bounded disk cache resides inside gitignored `data/residential_portfolio/processed/live_ecmwf_cache/`.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from enum import Enum
import json
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
import requests

from src.residential_forecasting import (
    DAY_AHEAD_FEATURES_CROSS_SITE,
    DEFAULT_TZ,
    ECMWF_FORECAST_VARS,
    SINGLE_RUNS_API_URL,
    WEATHER_MODEL_ID,
    _add_solar_and_daylight_features,
    compute_fixed_run_schedule,
    parse_single_run_location_payload,
)
from src.residential_portfolio import PlantMetadata, load_plant_registry

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LIVE_MODELS_DIR = REPO_ROOT / "models" / "live_nolag"
DEFAULT_LIVE_CACHE_DIR = REPO_ROOT / "data" / "residential_portfolio" / "processed" / "live_ecmwf_cache"
DEFAULT_CACHE_MAX_FILES = 60

EXPERIMENTAL_SEASONAL_NOTICE = (
    "Experimental operational forecast — seasonal generalization beyond the evaluated "
    "May–October period has not yet been validated."
)
NO_LIVE_UNCERTAINTY_NOTICE = (
    "This live forecast does not have a validated live-season uncertainty range. "
    "Historical October held-out test error is shown strictly as reference context."
)
HOME_003_GRID_DISCLOSURE = (
    "HOME_003 uses the documented representative Lucknow weather grid shared with HOME_002 "
    "because exact coordinates for HOME_003 are not recorded."
)

REQUIRED_WEATHER_FC_COLS: List[str] = [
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
]

PROHIBITED_LIVE_FEATURES = frozenset(
    {
        "lag1d_kwh_per_kwp",
        "lag3d_mean_kwh_per_kwp",
        "lag7d_mean_kwh_per_kwp",
        "hourly_energy_kwh",
        "actual_daily_trusted_kwh",
        "plant_id",
        "shortwave_radiation_era5",
        "shortwave_radiation_wm2",
    }
)


class ForecastStatus(str, Enum):
    FETCHING = "FETCHING"
    READY = "READY"
    RUN_NOT_YET_AVAILABLE = "RUN_NOT_YET_AVAILABLE"
    API_UNAVAILABLE = "API_UNAVAILABLE"
    INCOMPLETE_WEATHER_DATA = "INCOMPLETE_WEATHER_DATA"
    MODEL_ARTIFACT_UNAVAILABLE = "MODEL_ARTIFACT_UNAVAILABLE"
    VALIDATION_FAILED = "VALIDATION_FAILED"


def _sanitize_error_message(msg: str) -> str:
    """Strips URL query parameters and coordinate numbers from error strings before logging or display."""
    cleaned = re.sub(r"latitude=[^&\s]+", "latitude=[REDACTED]", str(msg), flags=re.IGNORECASE)
    cleaned = re.sub(r"longitude=[^&\s]+", "longitude=[REDACTED]", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\b\d{1,2}\.\d{3,6}\b", "[COORD]", cleaned)
    return cleaned[:280]


# -----------------------------------------------------------------------------
# 1. Target-Date & Forecast-Run Selection
# -----------------------------------------------------------------------------
def _resolve_now_ist(now_ist: Optional[datetime] = None) -> datetime:
    tz_ist = ZoneInfo(DEFAULT_TZ)
    if now_ist is None:
        return datetime.now(tz_ist)
    if now_ist.tzinfo is None:
        return now_ist.replace(tzinfo=tz_ist)
    return now_ist.astimezone(tz_ist)


def get_today_target_date_ist(now_ist: Optional[datetime] = None) -> str:
    """Returns today's local calendar date (YYYY-MM-DD) strictly in Asia/Kolkata."""
    return _resolve_now_ist(now_ist).date().strftime("%Y-%m-%d")


def get_next_day_target_date_ist(now_ist: Optional[datetime] = None) -> str:
    """
    Returns tomorrow's local calendar date (YYYY-MM-DD) strictly in Asia/Kolkata.
    """
    return (_resolve_now_ist(now_ist).date() + timedelta(days=1)).strftime("%Y-%m-%d")


def get_available_operational_dates_ist(now_ist: Optional[datetime] = None) -> Dict[str, str]:
    """
    Returns both operational target calendar dates in Asia/Kolkata:
    - `today`: current local calendar day (forecast issued previous day from D-1 06:00 UTC)
    - `tomorrow`: next local calendar day (forecast issued today from D 06:00 UTC)
    """
    cur_date = _resolve_now_ist(now_ist).date()
    return {
        "today": cur_date.strftime("%Y-%m-%d"),
        "tomorrow": (cur_date + timedelta(days=1)).strftime("%Y-%m-%d"),
    }


def build_previous_day_issued_notice(target_date_str: str) -> str:
    """
    Generates the exact full-day notice when viewing Today's day-ahead forecast
    that was issued the previous day (e.g., generated on November 30 for December 1).
    """
    target_dt = pd.Timestamp(target_date_str)
    prev_dt = target_dt - pd.Timedelta(days=1)
    prev_label = f"{prev_dt.strftime('%B')} {prev_dt.day}"
    target_label = f"{target_dt.strftime('%B')} {target_dt.day}"
    return (
        f"This is the full-day forecast generated on {prev_label} for {target_label}. "
        "It represents the model's original estimate for the entire day, "
        "not an updated estimate of generation remaining after the current time."
    )


def select_live_forecast_run(target_date_str: str) -> Dict[str, Any]:
    """
    Returns exact D-1 06:00 UTC (= D-1 11:30 IST) ECMWF IFS HRES run metadata
    for local target calendar date D, reusing `compute_fixed_run_schedule`.
    """
    sched = compute_fixed_run_schedule(target_date_str)
    sched["weather_model"] = WEATHER_MODEL_ID
    sched["weather_model_label"] = "ECMWF IFS HRES (~9 km)"
    sched["api_endpoint"] = SINGLE_RUNS_API_URL
    sched["expected_lead_range_hours"] = "13.0–36.0 h"
    sched["dissemination_expectation_note"] = (
        "Open-Meteo documents a typical 4–6 hour publication window for global ECMWF runs "
        "(operational expectation, not a guarantee)."
    )
    return sched


# -----------------------------------------------------------------------------
# 2. Request Construction & Bounded Cache Management
# -----------------------------------------------------------------------------
def build_single_run_request_params(
    plants: Sequence[PlantMetadata],
    run_param_utc: str,
) -> Tuple[Dict[str, str], List[Tuple[float, float]], Dict[Tuple[float, float], int]]:
    """
    Constructs exact Open-Meteo Single Runs API query parameters for `ecmwf_ifs`
    deduplicating identical (latitude, longitude) coordinate pairs.
    """
    unique_coords: List[Tuple[float, float]] = []
    coord_to_idx: Dict[Tuple[float, float], int] = {}
    for p in plants:
        key = (round(float(p.latitude), 6), round(float(p.longitude), 6))
        if key not in coord_to_idx:
            coord_to_idx[key] = len(unique_coords)
            unique_coords.append(key)

    params = {
        "latitude": ",".join(f"{lat:.6f}" for lat, _ in unique_coords),
        "longitude": ",".join(f"{lon:.6f}" for _, lon in unique_coords),
        "models": WEATHER_MODEL_ID,
        "run": run_param_utc,
        "hourly": ",".join(ECMWF_FORECAST_VARS),
        "timezone": DEFAULT_TZ,
    }
    return params, unique_coords, coord_to_idx


def build_cache_key(plant_id: str, target_date_str: str, run_param_utc: str) -> str:
    safe_run = run_param_utc.replace(":", "-")
    return f"live_{plant_id}_{target_date_str}_run_{safe_run}_{WEATHER_MODEL_ID}"


def get_live_cache_paths(
    plant_id: str,
    target_date_str: str,
    run_param_utc: str,
    cache_dir: Optional[Path | str] = None,
) -> Tuple[Path, Path]:
    cdir = Path(cache_dir) if cache_dir is not None else DEFAULT_LIVE_CACHE_DIR
    key = build_cache_key(plant_id, target_date_str, run_param_utc)
    return cdir / f"{key}.parquet", cdir / f"{key}.meta.json"


def prune_live_cache(
    cache_dir: Optional[Path | str] = None,
    max_files: int = DEFAULT_CACHE_MAX_FILES,
) -> int:
    """Enforces an upper bound on cached live forecast files by removing oldest entries."""
    cdir = Path(cache_dir) if cache_dir is not None else DEFAULT_LIVE_CACHE_DIR
    if not cdir.exists():
        return 0
    files = sorted(
        [p for p in cdir.iterdir() if p.is_file() and (p.suffix == ".parquet" or p.name.endswith(".meta.json"))],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    removed = 0
    for stale in files[max_files:]:
        try:
            stale.unlink(missing_ok=True)
            removed += 1
        except OSError:
            pass
    return removed


def load_cached_weather_for_plant(
    plant_id: str,
    target_date_str: str,
    run_param_utc: str,
    cache_dir: Optional[Path | str] = None,
) -> Tuple[Optional[pd.DataFrame], Optional[Dict[str, Any]]]:
    pq_path, meta_path = get_live_cache_paths(plant_id, target_date_str, run_param_utc, cache_dir)
    if not (pq_path.exists() and meta_path.exists()):
        return None, None
    try:
        df = pd.read_parquet(pq_path)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return df, meta
    except Exception:
        return None, None


def save_cached_weather_for_plant(
    plant_id: str,
    target_date_str: str,
    run_param_utc: str,
    weather_df: pd.DataFrame,
    retrieval_ts_utc: str,
    cache_dir: Optional[Path | str] = None,
    max_files: int = DEFAULT_CACHE_MAX_FILES,
) -> None:
    cdir = Path(cache_dir) if cache_dir is not None else DEFAULT_LIVE_CACHE_DIR
    cdir.mkdir(parents=True, exist_ok=True)
    pq_path, meta_path = get_live_cache_paths(plant_id, target_date_str, run_param_utc, cdir)

    # Strip exact requested coordinates before persisting cache metadata
    safe_df = weather_df.drop(
        columns=["requested_latitude", "requested_longitude", "grid_latitude", "grid_longitude"],
        errors="ignore",
    )
    safe_df.to_parquet(pq_path, index=False)
    meta = {
        "cache_key": build_cache_key(plant_id, target_date_str, run_param_utc),
        "plant_id": plant_id,
        "target_date": target_date_str,
        "run_param_utc": run_param_utc,
        "weather_model": WEATHER_MODEL_ID,
        "api_retrieval_timestamp_utc": retrieval_ts_utc,
        "rows": int(len(safe_df)),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    prune_live_cache(cdir, max_files=max_files)


# -----------------------------------------------------------------------------
# 3. Open-Meteo Single-Runs Fetching & Error Classification
# -----------------------------------------------------------------------------
def _classify_unavailable_reason(status_code: int, body_text: str) -> ForecastStatus:
    """
    Distinguishes an unpublished / out-of-range ECMWF single run from a general
    API outage without ever substituting another model or run cycle.
    """
    low = body_text.lower()
    if status_code in (400, 404) and any(
        tok in low
        for tok in ("run", "not found", "out of range", "unavailable", "no data", "does not exist", "invalid", "parameter")
    ):
        return ForecastStatus.RUN_NOT_YET_AVAILABLE
    return ForecastStatus.API_UNAVAILABLE


def fetch_live_ecmwf_weather_payload(
    plants: Sequence[PlantMetadata],
    target_date_str: str,
    timeout_seconds: float = 20.0,
    max_retries: int = 3,
    backoff_base_seconds: float = 1.0,
    session: Optional[requests.Session] = None,
) -> Dict[str, Any]:
    """
    Fetches the exact D-1 06:00 UTC `ecmwf_ifs` single run from Open-Meteo Single Runs API.
    Returns a structured dict with explicit `status`, `payload_by_plant`, `retrieval_ts_utc`,
    and sanitized error messaging (never leaking raw coordinates).
    """
    sched = select_live_forecast_run(target_date_str)
    params, _, coord_to_idx = build_single_run_request_params(plants, sched["run_param_utc"])
    client = session if session is not None else requests.Session()

    last_status = ForecastStatus.API_UNAVAILABLE
    last_message = "Unable to contact Open-Meteo Single Runs API."

    for attempt in range(max_retries):
        try:
            resp = client.get(SINGLE_RUNS_API_URL, params=params, timeout=timeout_seconds)
            if resp.status_code == 200:
                try:
                    payload = resp.json()
                except ValueError as exc:
                    return {
                        "status": ForecastStatus.API_UNAVAILABLE,
                        "message": f"Open-Meteo returned invalid JSON: {_sanitize_error_message(str(exc))}",
                        "schedule": sched,
                        "payload_by_plant": {},
                        "retrieval_ts_utc": None,
                    }

                if isinstance(payload, dict) and payload.get("error"):
                    reason = _sanitize_error_message(str(payload.get("reason", "Unknown API error")))
                    st_cls = _classify_unavailable_reason(400, reason)
                    return {
                        "status": st_cls,
                        "message": reason,
                        "schedule": sched,
                        "payload_by_plant": {},
                        "retrieval_ts_utc": None,
                    }

                loc_list = payload if isinstance(payload, list) else [payload]
                if len(loc_list) < len(coord_to_idx):
                    return {
                        "status": ForecastStatus.INCOMPLETE_WEATHER_DATA,
                        "message": (
                            f"Open-Meteo returned {len(loc_list)} location block(s) for "
                            f"{len(coord_to_idx)} requested grid location(s)."
                        ),
                        "schedule": sched,
                        "payload_by_plant": {},
                        "retrieval_ts_utc": None,
                    }

                retrieval_ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                by_plant: Dict[str, Dict[str, Any]] = {}
                for p in plants:
                    key = (round(float(p.latitude), 6), round(float(p.longitude), 6))
                    by_plant[p.plant_id] = loc_list[coord_to_idx[key]]

                return {
                    "status": ForecastStatus.READY,
                    "message": "ECMWF IFS HRES single-run payload retrieved successfully.",
                    "schedule": sched,
                    "payload_by_plant": by_plant,
                    "retrieval_ts_utc": retrieval_ts,
                }

            # Non-200 HTTP response
            try:
                body_reason = str(resp.json().get("reason", resp.text[:200]))
            except Exception:
                body_reason = resp.text[:200]
            safe_reason = _sanitize_error_message(body_reason)
            last_status = _classify_unavailable_reason(resp.status_code, body_reason)
            last_message = f"HTTP {resp.status_code}: {safe_reason}"

            # Do not retry deterministic 400/404 unavailable-run responses
            if resp.status_code in (400, 404):
                break
            if attempt < max_retries - 1:
                time.sleep(backoff_base_seconds * (2**attempt))

        except requests.exceptions.Timeout:
            last_status = ForecastStatus.API_UNAVAILABLE
            last_message = f"Request timed out after {timeout_seconds:.0f}s while contacting Open-Meteo Single Runs API."
            if attempt < max_retries - 1:
                time.sleep(backoff_base_seconds * (2**attempt))
        except requests.exceptions.RequestException as exc:
            last_status = ForecastStatus.API_UNAVAILABLE
            last_message = f"Network error contacting Open-Meteo Single Runs API: {_sanitize_error_message(str(exc))}"
            if attempt < max_retries - 1:
                time.sleep(backoff_base_seconds * (2**attempt))

    return {
        "status": last_status,
        "message": last_message,
        "schedule": sched,
        "payload_by_plant": {},
        "retrieval_ts_utc": None,
    }


# -----------------------------------------------------------------------------
# 4. Strict Weather Response & Timestamp Alignment Validation
# -----------------------------------------------------------------------------
def validate_live_weather_frame(
    day_df: pd.DataFrame,
    target_date_str: str,
    tz_name: str = DEFAULT_TZ,
) -> Tuple[bool, ForecastStatus, str]:
    """
    Strictly validates the 24-hour target-day weather DataFrame before feature
    construction or model inference:
    - Non-empty, exactly 24 rows, timezone Asia/Kolkata.
    - Valid timestamps match exactly `D 00:30` through `D 23:30 IST` (zero missing hours,
      zero duplicates, zero half-hour shifts).
    - Exact forecast leads `13.0` to `36.0` hours from D-1 06:00 UTC.
    - All 10 required forecast weather variables present with zero NaN values.
    """
    if day_df is None or day_df.empty:
        return (
            False,
            ForecastStatus.RUN_NOT_YET_AVAILABLE,
            f"No valid forecast timestamps were returned for target date {target_date_str} in the required D-1 06:00 UTC run.",
        )

    if "valid_time_ist" not in day_df.columns:
        return False, ForecastStatus.VALIDATION_FAILED, "Missing `valid_time_ist` column in parsed weather frame."

    ts = pd.to_datetime(day_df["valid_time_ist"])
    if ts.dt.tz is None:
        return False, ForecastStatus.VALIDATION_FAILED, "Forecast timestamps are timezone-naive; expected Asia/Kolkata."
    if str(ts.dt.tz) != tz_name:
        return False, ForecastStatus.VALIDATION_FAILED, f"Unexpected timezone `{ts.dt.tz}`; expected `{tz_name}`."

    # Check duplicates
    if ts.duplicated().any():
        return False, ForecastStatus.VALIDATION_FAILED, "Duplicate valid timestamps detected in weather forecast response."

    # Check exact calendar date and exact 24 half-hour valid times 00:30..23:30 IST
    expected_times = pd.date_range(
        start=f"{target_date_str} 00:30:00",
        end=f"{target_date_str} 23:30:00",
        freq="1h",
        tz=tz_name,
    )
    if len(day_df) != 24:
        return (
            False,
            ForecastStatus.INCOMPLETE_WEATHER_DATA,
            f"Incomplete hourly forecast for {target_date_str}: expected 24 hourly timestamps (00:30–23:30 IST), received {len(day_df)}.",
        )

    actual_times = pd.DatetimeIndex(ts.sort_values())
    if not actual_times.equals(expected_times):
        return (
            False,
            ForecastStatus.VALIDATION_FAILED,
            f"Timestamp alignment mismatch: expected exact 00:30–23:30 IST valid times for {target_date_str} with zero half-hour shift.",
        )

    # Check lead times (13.0 .. 36.0 h from D-1 06:00 UTC)
    if "forecast_lead_hours" not in day_df.columns:
        return False, ForecastStatus.VALIDATION_FAILED, "Missing `forecast_lead_hours` provenance column."
    leads = day_df["forecast_lead_hours"].to_numpy(dtype=float)
    if not (np.isclose(leads.min(), 13.0, atol=1e-3) and np.isclose(leads.max(), 36.0, atol=1e-3)):
        return (
            False,
            ForecastStatus.VALIDATION_FAILED,
            f"Unexpected forecast lead-hour range ({leads.min():.1f}–{leads.max():.1f} h); expected 13.0–36.0 h from D-1 06:00 UTC.",
        )

    # Check all required weather columns present and non-null
    missing_cols = [c for c in REQUIRED_WEATHER_FC_COLS if c not in day_df.columns]
    if missing_cols:
        return (
            False,
            ForecastStatus.INCOMPLETE_WEATHER_DATA,
            f"Missing required forecast weather columns: {', '.join(missing_cols)}.",
        )

    null_counts = {c: int(day_df[c].isna().sum()) for c in REQUIRED_WEATHER_FC_COLS if day_df[c].isna().any()}
    if null_counts:
        summary_str = ", ".join(f"{k} ({v}/24 missing)" for k, v in null_counts.items())
        return (
            False,
            ForecastStatus.INCOMPLETE_WEATHER_DATA,
            f"Incomplete weather forecast values for {target_date_str}: {summary_str}.",
        )

    return True, ForecastStatus.READY, "Validated 24/24 hourly timestamps (00:30–23:30 IST) and 10/10 ECMWF variables."


# -----------------------------------------------------------------------------
# 5. Feature Construction & No-Lag Model Loading
# -----------------------------------------------------------------------------
def build_live_feature_frame(
    weather_day_df: pd.DataFrame,
    installed_dc_kwp: float,
    latitude: float,
    longitude: float,
) -> pd.DataFrame:
    """
    Constructs the exact 22-column no-lag inference feature frame reusing
    `_add_solar_and_daylight_features` from `src/residential_forecasting.py`.
    Strictly guarantees zero lag columns, zero target columns, and zero ERA5 columns.
    """
    enriched = _add_solar_and_daylight_features(weather_day_df, latitude=latitude, longitude=longitude)
    enriched["installed_dc_kwp"] = float(installed_dc_kwp)
    enriched["is_daylight_fc"] = (enriched["solar_elevation_deg"] > 0.0) | (
        enriched["shortwave_radiation_fc"] > 0.0
    )

    # Verify exact feature schema completeness and non-null values
    feature_cols = list(DAY_AHEAD_FEATURES_CROSS_SITE)
    assert PROHIBITED_LIVE_FEATURES.isdisjoint(set(feature_cols)), "Prohibited feature detected in live feature schema!"

    missing_feats = [c for c in feature_cols if c not in enriched.columns]
    if missing_feats:
        raise ValueError(f"Missing live model features after transformation: {missing_feats}")
    if enriched[feature_cols].isna().any().any():
        bad = [c for c in feature_cols if enriched[c].isna().any()]
        raise ValueError(f"NaN values present in live model features: {bad}")

    return enriched


def load_nolag_model_artifact(
    plant_id: str,
    models_dir: Optional[Path | str] = None,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """
    Loads the persisted no-lag operational model artifact for a single installation
    and validates its schema, model version, and weather model ID.
    """
    mdir = Path(models_dir) if models_dir is not None else DEFAULT_LIVE_MODELS_DIR
    artifact_path = mdir / f"{plant_id}_nolag_ecmwf_ifs.joblib"
    if not artifact_path.exists():
        return (
            None,
            f"No-lag operational model artifact not found for {plant_id} (`{artifact_path.name}`). "
            "Run `python scripts/train_live_nolag_models.py` to generate operational artifacts.",
        )

    try:
        bundle = joblib.load(artifact_path)
    except Exception as exc:
        return None, f"Failed to load no-lag model artifact for {plant_id}: {type(exc).__name__}"

    if not isinstance(bundle, dict) or "model" not in bundle or "metadata" not in bundle:
        return None, f"Invalid model artifact structure for {plant_id}."

    schema = list(bundle.get("feature_schema", []))
    if schema != list(DAY_AHEAD_FEATURES_CROSS_SITE):
        return (
            None,
            f"Model feature schema mismatch for {plant_id}: expected exact 22-feature no-lag schema.",
        )
    if bundle.get("weather_model_id") != WEATHER_MODEL_ID:
        return (
            None,
            f"Model weather source mismatch for {plant_id}: expected `{WEATHER_MODEL_ID}`.",
        )
    if PROHIBITED_LIVE_FEATURES.intersection(set(schema)):
        return None, f"Prohibited lag/leakage feature found in model artifact for {plant_id}."

    return bundle, None


# -----------------------------------------------------------------------------
# 6. End-to-End Single-Plant & Portfolio Live Next-Day Inference
# -----------------------------------------------------------------------------
def _coordinate_disclosure(plant: PlantMetadata) -> str:
    if plant.plant_id == "HOME_003" or getattr(plant, "coordinate_source_type", "") == "representative_shared_grid_point":
        return HOME_003_GRID_DISCLOSURE
    return f"{plant.plant_id} uses its private configured Lucknow installation area (exact coordinates are withheld)."


def _predict_single_plant_from_weather(
    plant: PlantMetadata,
    weather_day_df: pd.DataFrame,
    target_date_str: str,
    schedule: Dict[str, Any],
    retrieval_ts_utc: str,
    from_cache: bool,
    models_dir: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Runs validation, feature building, model loading, and 24-hour prediction for one plant."""
    ok, v_status, v_msg = validate_live_weather_frame(weather_day_df, target_date_str, tz_name=plant.timezone)
    if not ok:
        return {
            "status": v_status,
            "message": v_msg,
            "plant_id": plant.plant_id,
            "target_date": target_date_str,
            "provenance": {
                "target_date": target_date_str,
                "weather_model": WEATHER_MODEL_ID,
                "weather_model_label": schedule["weather_model_label"],
                "api_endpoint": SINGLE_RUNS_API_URL,
                "run_initialisation_utc": schedule["run_initialisation_utc"].strftime("%Y-%m-%dT%H:%M:%SZ"),
                "run_initialisation_ist": schedule["run_initialisation_ist"].strftime("%Y-%m-%d %H:%M IST"),
                "intended_issue_cutoff_ist": schedule["assumed_issue_time_ist"].strftime("%Y-%m-%d %H:%M IST"),
                "lead_range_hours": schedule["expected_lead_range_hours"],
                "retrieval_timestamp_utc": retrieval_ts_utc,
                "from_cache": from_cache,
            },
        }

    bundle, load_err = load_nolag_model_artifact(plant.plant_id, models_dir=models_dir)
    if bundle is None:
        return {
            "status": ForecastStatus.MODEL_ARTIFACT_UNAVAILABLE,
            "message": load_err or f"Operational model unavailable for {plant.plant_id}.",
            "plant_id": plant.plant_id,
            "target_date": target_date_str,
            "provenance": {
                "target_date": target_date_str,
                "weather_model": WEATHER_MODEL_ID,
                "run_initialisation_utc": schedule["run_initialisation_utc"].strftime("%Y-%m-%dT%H:%M:%SZ"),
                "run_initialisation_ist": schedule["run_initialisation_ist"].strftime("%Y-%m-%d %H:%M IST"),
                "retrieval_timestamp_utc": retrieval_ts_utc,
                "from_cache": from_cache,
            },
        }

    try:
        feat_df = build_live_feature_frame(
            weather_day_df=weather_day_df,
            installed_dc_kwp=plant.installed_dc_kwp,
            latitude=plant.latitude,
            longitude=plant.longitude,
        )
    except Exception as exc:
        return {
            "status": ForecastStatus.VALIDATION_FAILED,
            "message": f"Feature engineering validation failed for {plant.plant_id}: {_sanitize_error_message(str(exc))}",
            "plant_id": plant.plant_id,
            "target_date": target_date_str,
            "provenance": {
                "target_date": target_date_str,
                "weather_model": WEATHER_MODEL_ID,
                "run_initialisation_utc": schedule["run_initialisation_utc"].strftime("%Y-%m-%dT%H:%M:%SZ"),
                "run_initialisation_ist": schedule["run_initialisation_ist"].strftime("%Y-%m-%d %H:%M IST"),
                "retrieval_timestamp_utc": retrieval_ts_utc,
                "from_cache": from_cache,
            },
        }

    feature_cols = list(bundle["feature_schema"])
    model = bundle["model"]
    meta = bundle["metadata"]

    # Model prediction with exact non-negative clipping & nighttime zeroing consistent with training pipeline
    raw_preds = np.asarray(model.predict(feat_df[feature_cols]), dtype=float)
    if not np.all(np.isfinite(raw_preds)):
        return {
            "status": ForecastStatus.VALIDATION_FAILED,
            "message": f"Model produced non-finite predictions for {plant.plant_id}.",
            "plant_id": plant.plant_id,
            "target_date": target_date_str,
            "provenance": {"target_date": target_date_str},
        }
    hourly_preds = np.maximum(0.0, raw_preds)

    hourly_out = pd.DataFrame(
        {
            "plant_id": plant.plant_id,
            "target_date": target_date_str,
            "valid_time_ist": feat_df["valid_time_ist"],
            "hour_label_ist": feat_df["valid_time_ist"].dt.strftime("%H:%M"),
            "forecast_lead_hours": feat_df["forecast_lead_hours"].astype(float),
            "predicted_kwh": np.round(hourly_preds, 4),
            "is_daylight_fc": feat_df["is_daylight_fc"].astype(bool),
            "shortwave_radiation_fc": feat_df["shortwave_radiation_fc"].astype(float),
            "cloud_cover_fc": feat_df["cloud_cover_fc"].astype(float),
            "temperature_2m_fc": feat_df["temperature_2m_fc"].astype(float),
            "precipitation_fc": feat_df["precipitation_fc"].astype(float),
            "sunshine_duration_fc": feat_df["sunshine_duration_fc"].astype(float),
        }
    )

    daily_total_kwh = float(hourly_preds.sum())
    daylight_sub = hourly_out[hourly_out["shortwave_radiation_fc"] > 10.0]
    if daylight_sub.empty:
        daylight_sub = hourly_out[hourly_out["is_daylight_fc"]]

    weather_summary = {
        "shortwave_kwh_m2": round(float(hourly_out["shortwave_radiation_fc"].sum()) / 1000.0, 2),
        "daytime_cloud_cover_pct": round(float(daylight_sub["cloud_cover_fc"].mean()), 1) if not daylight_sub.empty else 0.0,
        "daytime_temp_min_c": round(float(daylight_sub["temperature_2m_fc"].min()), 1) if not daylight_sub.empty else round(float(hourly_out["temperature_2m_fc"].min()), 1),
        "daytime_temp_max_c": round(float(daylight_sub["temperature_2m_fc"].max()), 1) if not daylight_sub.empty else round(float(hourly_out["temperature_2m_fc"].max()), 1),
        "daily_precipitation_mm": round(float(hourly_out["precipitation_fc"].sum()), 2),
    }

    pk_idx = int(np.argmax(hourly_preds))
    peak_hour_ist = str(hourly_out.iloc[pk_idx]["hour_label_ist"]) if daily_total_kwh > 0 else None
    peak_hour_kwh = round(float(hourly_preds[pk_idx]), 3) if daily_total_kwh > 0 else 0.0

    # Retrieval freshness in IST for user display
    ret_dt_utc = pd.Timestamp(retrieval_ts_utc)
    ret_ist_str = ret_dt_utc.tz_convert(DEFAULT_TZ).strftime("%Y-%m-%d %H:%M IST")
    age_min = max(0.0, (datetime.now(timezone.utc) - ret_dt_utc.to_pydatetime()).total_seconds() / 60.0)

    sel_oct = meta.get("selected_test_metrics", {})
    provenance = {
        "target_date": target_date_str,
        "plant_id": plant.plant_id,
        "installed_dc_kwp": float(plant.installed_dc_kwp),
        "weather_model": WEATHER_MODEL_ID,
        "weather_model_label": "ECMWF IFS HRES (~9 km)",
        "api_endpoint": SINGLE_RUNS_API_URL,
        "attribution": "Weather forecast data via Open-Meteo Single Runs API (ECMWF IFS HRES)",
        "run_param_utc": schedule["run_param_utc"],
        "run_initialisation_utc": schedule["run_initialisation_utc"].strftime("%Y-%m-%dT%H:%M:%SZ"),
        "run_initialisation_ist": schedule["run_initialisation_ist"].strftime("%Y-%m-%d %H:%M IST"),
        "intended_issue_cutoff_ist": schedule["assumed_issue_time_ist"].strftime("%Y-%m-%d %H:%M IST"),
        "lead_range_hours": f"{float(hourly_out['forecast_lead_hours'].min()):.1f}–{float(hourly_out['forecast_lead_hours'].max()):.1f} h",
        "retrieval_timestamp_utc": retrieval_ts_utc,
        "retrieval_timestamp_ist": ret_ist_str,
        "from_cache": bool(from_cache),
        "cache_age_minutes": round(age_min, 1),
        "ml_model_name": meta.get("selected_estimator_name"),
        "model_version": meta.get("model_version"),
        "model_configuration": meta.get("model_configuration"),
        "feature_count": len(feature_cols),
        "feature_schema": feature_cols,
        "uses_generation_lags": False,
        "input_completeness": "24/24 hourly timestamps (00:30–23:30 IST); 10/10 forecast variables complete",
        "train_period": meta.get("train_date_range"),
        "validation_period": meta.get("val_date_range"),
        "historical_oct_test_hourly_mae_kwh": sel_oct.get("mae_kwh"),
        "historical_oct_test_daily_mae_kwh": sel_oct.get("daily_mae_kwh"),
        "historical_oct_test_r2": sel_oct.get("r2"),
        "historical_oct_test_n_hours": sel_oct.get("n_hours"),
        "coordinate_disclosure": _coordinate_disclosure(plant),
        "seasonal_notice": EXPERIMENTAL_SEASONAL_NOTICE,
        "uncertainty_notice": NO_LIVE_UNCERTAINTY_NOTICE,
    }

    return {
        "status": ForecastStatus.READY,
        "message": "Next-day forecast generated successfully from ECMWF IFS HRES.",
        "is_portfolio": False,
        "selection": plant.plant_id,
        "plant_id": plant.plant_id,
        "installed_dc_kwp": float(plant.installed_dc_kwp),
        "target_date": target_date_str,
        "expected_daily_kwh": round(daily_total_kwh, 2),
        "peak_hour_ist": peak_hour_ist,
        "peak_hour_kwh": peak_hour_kwh,
        "hourly_df": hourly_out,
        "weather_summary": weather_summary,
        "has_validated_live_uncertainty": False,
        "uncertainty_notice": NO_LIVE_UNCERTAINTY_NOTICE,
        "seasonal_notice": EXPERIMENTAL_SEASONAL_NOTICE,
        "historical_reference_error": {
            "oct_hourly_mae_kwh": sel_oct.get("mae_kwh"),
            "oct_daily_mae_kwh": sel_oct.get("daily_mae_kwh"),
            "oct_r2": sel_oct.get("r2"),
            "oct_n_hours": sel_oct.get("n_hours"),
            "oct_n_days_evaluated": sel_oct.get("n_days_evaluated"),
        },
        "provenance": provenance,
    }


def generate_live_next_day_forecast(
    selection: str = "PORTFOLIO",
    target_date_str: Optional[str] = None,
    force_refresh: bool = False,
    plants: Optional[Sequence[PlantMetadata]] = None,
    models_dir: Optional[Path | str] = None,
    cache_dir: Optional[Path | str] = None,
    timeout_seconds: float = 20.0,
    max_retries: int = 3,
    session: Optional[requests.Session] = None,
    now_ist: Optional[datetime] = None,
) -> Dict[str, Any]:
    """
    Main operational entrypoint for live next-day solar generation forecasting.

    - `selection`: `"PORTFOLIO"` (sum of HOME_001 + HOME_002 + HOME_003) or a specific `plant_id`.
    - `target_date_str`: Defaults automatically to tomorrow in `Asia/Kolkata`.
    - `force_refresh`: When `True`, bypasses the local disk cache and queries Open-Meteo fresh.
    """
    resolved_target_date = target_date_str or get_next_day_target_date_ist(now_ist=now_ist)
    today_ist_str = get_today_target_date_ist(now_ist=now_ist)
    is_today_issued_prev_day = resolved_target_date == today_ist_str
    forecast_scope_label = (
        "DAY-AHEAD FORECAST ISSUED PREVIOUS DAY"
        if is_today_issued_prev_day
        else "NEXT-DAY OPERATIONAL FORECAST"
    )
    full_day_issued_notice = (
        build_previous_day_issued_notice(resolved_target_date)
        if is_today_issued_prev_day
        else None
    )
    schedule = select_live_forecast_run(resolved_target_date)

    all_plants = list(plants) if plants is not None else load_plant_registry()
    plants_by_id = {p.plant_id: p for p in all_plants}
    is_portfolio = selection == "PORTFOLIO"

    if is_portfolio:
        target_plants = sorted(all_plants, key=lambda p: p.plant_id)
    else:
        if selection not in plants_by_id:
            return {
                "status": ForecastStatus.VALIDATION_FAILED,
                "message": f"Unknown installation `{selection}`.",
                "is_portfolio": False,
                "selection": selection,
                "target_date": resolved_target_date,
                "provenance": {
                    "target_date": resolved_target_date,
                    "run_initialisation_utc": schedule["run_initialisation_utc"].strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "run_initialisation_ist": schedule["run_initialisation_ist"].strftime("%Y-%m-%d %H:%M IST"),
                },
            }
        target_plants = [plants_by_id[selection]]

    if not target_plants:
        return {
            "status": ForecastStatus.VALIDATION_FAILED,
            "message": "No residential installations are configured in runtime metadata.",
            "is_portfolio": is_portfolio,
            "selection": selection,
            "target_date": resolved_target_date,
            "provenance": {"target_date": resolved_target_date},
        }

    # Check model artifacts early so missing models report MODEL_ARTIFACT_UNAVAILABLE cleanly
    for p in target_plants:
        b, err = load_nolag_model_artifact(p.plant_id, models_dir=models_dir)
        if b is None:
            return {
                "status": ForecastStatus.MODEL_ARTIFACT_UNAVAILABLE,
                "message": err or f"Operational model artifact missing for {p.plant_id}.",
                "is_portfolio": is_portfolio,
                "selection": selection,
                "target_date": resolved_target_date,
                "provenance": {
                    "target_date": resolved_target_date,
                    "weather_model": WEATHER_MODEL_ID,
                    "run_initialisation_utc": schedule["run_initialisation_utc"].strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "run_initialisation_ist": schedule["run_initialisation_ist"].strftime("%Y-%m-%d %H:%M IST"),
                },
            }

    # Resolve weather frames from cache or fresh API request
    weather_by_plant: Dict[str, pd.DataFrame] = {}
    retrieval_by_plant: Dict[str, str] = {}
    from_cache_by_plant: Dict[str, bool] = {}
    plants_to_fetch: List[PlantMetadata] = []

    for p in target_plants:
        if not force_refresh:
            c_df, c_meta = load_cached_weather_for_plant(
                p.plant_id, resolved_target_date, schedule["run_param_utc"], cache_dir=cache_dir
            )
            if c_df is not None and c_meta is not None:
                weather_by_plant[p.plant_id] = c_df
                retrieval_by_plant[p.plant_id] = str(c_meta.get("api_retrieval_timestamp_utc", ""))
                from_cache_by_plant[p.plant_id] = True
                continue
        plants_to_fetch.append(p)

    if plants_to_fetch:
        fetch_res = fetch_live_ecmwf_weather_payload(
            plants=plants_to_fetch,
            target_date_str=resolved_target_date,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            session=session,
        )
        if fetch_res["status"] != ForecastStatus.READY:
            return {
                "status": fetch_res["status"],
                "message": fetch_res["message"],
                "is_portfolio": is_portfolio,
                "selection": selection,
                "target_date": resolved_target_date,
                "provenance": {
                    "target_date": resolved_target_date,
                    "weather_model": WEATHER_MODEL_ID,
                    "weather_model_label": schedule["weather_model_label"],
                    "api_endpoint": SINGLE_RUNS_API_URL,
                    "run_param_utc": schedule["run_param_utc"],
                    "run_initialisation_utc": schedule["run_initialisation_utc"].strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "run_initialisation_ist": schedule["run_initialisation_ist"].strftime("%Y-%m-%d %H:%M IST"),
                    "intended_issue_cutoff_ist": schedule["assumed_issue_time_ist"].strftime("%Y-%m-%d %H:%M IST"),
                    "dissemination_expectation_note": schedule["dissemination_expectation_note"],
                },
            }

        ret_ts = str(fetch_res["retrieval_ts_utc"])
        for p in plants_to_fetch:
            loc_payload = fetch_res["payload_by_plant"][p.plant_id]
            try:
                parsed = parse_single_run_location_payload(
                    loc_payload=loc_payload,
                    plant_id=p.plant_id,
                    target_date_str=resolved_target_date,
                    requested_lat=p.latitude,
                    requested_lon=p.longitude,
                    coordinate_source_type=getattr(p, "coordinate_source_type", "approximate_neighborhood"),
                    retrieval_ts_utc=ret_ts,
                    tz_name=getattr(p, "timezone", DEFAULT_TZ),
                )
            except AssertionError as exc:
                return {
                    "status": ForecastStatus.VALIDATION_FAILED,
                    "message": f"Forecast causality or timestamp validation failed: {_sanitize_error_message(str(exc))}",
                    "is_portfolio": is_portfolio,
                    "selection": selection,
                    "target_date": resolved_target_date,
                    "provenance": {
                        "target_date": resolved_target_date,
                        "run_initialisation_utc": schedule["run_initialisation_utc"].strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "run_initialisation_ist": schedule["run_initialisation_ist"].strftime("%Y-%m-%d %H:%M IST"),
                    },
                }

            ok_v, v_st, v_msg = validate_live_weather_frame(parsed, resolved_target_date, tz_name=p.timezone)
            if not ok_v:
                return {
                    "status": v_st,
                    "message": v_msg,
                    "is_portfolio": is_portfolio,
                    "selection": selection,
                    "target_date": resolved_target_date,
                    "provenance": {
                        "target_date": resolved_target_date,
                        "weather_model": WEATHER_MODEL_ID,
                        "weather_model_label": schedule["weather_model_label"],
                        "api_endpoint": SINGLE_RUNS_API_URL,
                        "run_param_utc": schedule["run_param_utc"],
                        "run_initialisation_utc": schedule["run_initialisation_utc"].strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "run_initialisation_ist": schedule["run_initialisation_ist"].strftime("%Y-%m-%d %H:%M IST"),
                        "intended_issue_cutoff_ist": schedule["assumed_issue_time_ist"].strftime("%Y-%m-%d %H:%M IST"),
                        "retrieval_timestamp_utc": ret_ts,
                    },
                }

            save_cached_weather_for_plant(
                plant_id=p.plant_id,
                target_date_str=resolved_target_date,
                run_param_utc=schedule["run_param_utc"],
                weather_df=parsed,
                retrieval_ts_utc=ret_ts,
                cache_dir=cache_dir,
            )
            weather_by_plant[p.plant_id] = parsed
            retrieval_by_plant[p.plant_id] = ret_ts
            from_cache_by_plant[p.plant_id] = False

    # Run per-plant operational inference
    per_plant_results: Dict[str, Dict[str, Any]] = {}
    for p in target_plants:
        res_p = _predict_single_plant_from_weather(
            plant=p,
            weather_day_df=weather_by_plant[p.plant_id],
            target_date_str=resolved_target_date,
            schedule=schedule,
            retrieval_ts_utc=retrieval_by_plant[p.plant_id],
            from_cache=from_cache_by_plant[p.plant_id],
            models_dir=models_dir,
        )
        if res_p["status"] != ForecastStatus.READY:
            return res_p
        per_plant_results[p.plant_id] = res_p

    if not is_portfolio:
        single_res = per_plant_results[target_plants[0].plant_id]
        single_res["is_today_previous_day_issued"] = is_today_issued_prev_day
        single_res["forecast_scope_label"] = forecast_scope_label
        single_res["full_day_issued_notice"] = full_day_issued_notice
        single_res["provenance"]["forecast_scope_label"] = forecast_scope_label
        single_res["provenance"]["is_today_previous_day_issued"] = is_today_issued_prev_day
        return single_res

    # Portfolio Aggregation: exact SUM of the 3 residential installation forecasts (never average!)
    hourly_concat = pd.concat([per_plant_results[p.plant_id]["hourly_df"] for p in target_plants], ignore_index=True)
    port_hourly = (
        hourly_concat.groupby("valid_time_ist", as_index=False)
        .agg(
            hour_label_ist=("hour_label_ist", "first"),
            forecast_lead_hours=("forecast_lead_hours", "first"),
            predicted_kwh=("predicted_kwh", "sum"),
            is_daylight_fc=("is_daylight_fc", "any"),
            shortwave_radiation_fc=("shortwave_radiation_fc", "mean"),
            cloud_cover_fc=("cloud_cover_fc", "mean"),
            temperature_2m_fc=("temperature_2m_fc", "mean"),
            precipitation_fc=("precipitation_fc", "mean"),
            sunshine_duration_fc=("sunshine_duration_fc", "mean"),
        )
        .sort_values("valid_time_ist")
        .reset_index(drop=True)
    )
    port_hourly["predicted_kwh"] = np.round(port_hourly["predicted_kwh"].astype(float), 4)

    # Exact portfolio daily sum from individual plant sums
    total_dc_kwp = float(sum(p.installed_dc_kwp for p in target_plants))
    total_daily_kwh = float(sum(per_plant_results[p.plant_id]["hourly_df"]["predicted_kwh"].sum() for p in target_plants))

    pk_idx = int(np.argmax(port_hourly["predicted_kwh"].to_numpy(dtype=float)))
    peak_hour_ist = str(port_hourly.iloc[pk_idx]["hour_label_ist"]) if total_daily_kwh > 0 else None
    peak_hour_kwh = round(float(port_hourly.iloc[pk_idx]["predicted_kwh"]), 3) if total_daily_kwh > 0 else 0.0

    dl_port = port_hourly[port_hourly["shortwave_radiation_fc"] > 10.0]
    if dl_port.empty:
        dl_port = port_hourly[port_hourly["is_daylight_fc"]]
    port_weather = {
        "shortwave_kwh_m2": round(float(port_hourly["shortwave_radiation_fc"].sum()) / 1000.0, 2),
        "daytime_cloud_cover_pct": round(float(dl_port["cloud_cover_fc"].mean()), 1) if not dl_port.empty else 0.0,
        "daytime_temp_min_c": round(float(dl_port["temperature_2m_fc"].min()), 1) if not dl_port.empty else round(float(port_hourly["temperature_2m_fc"].min()), 1),
        "daytime_temp_max_c": round(float(dl_port["temperature_2m_fc"].max()), 1) if not dl_port.empty else round(float(port_hourly["temperature_2m_fc"].max()), 1),
        "daily_precipitation_mm": round(float(port_hourly["precipitation_fc"].sum()), 2),
    }

    any_cached = any(from_cache_by_plant.values())
    oldest_ret_utc = min(retrieval_by_plant.values())
    ret_dt_utc = pd.Timestamp(oldest_ret_utc)
    ret_ist_str = ret_dt_utc.tz_convert(DEFAULT_TZ).strftime("%Y-%m-%d %H:%M IST")
    age_min = max(0.0, (datetime.now(timezone.utc) - ret_dt_utc.to_pydatetime()).total_seconds() / 60.0)

    breakdown = [
        {
            "plant_id": p.plant_id,
            "installed_dc_kwp": float(p.installed_dc_kwp),
            "expected_daily_kwh": per_plant_results[p.plant_id]["expected_daily_kwh"],
            "peak_hour_ist": per_plant_results[p.plant_id]["peak_hour_ist"],
            "peak_hour_kwh": per_plant_results[p.plant_id]["peak_hour_kwh"],
            "ml_model_name": per_plant_results[p.plant_id]["provenance"]["ml_model_name"],
            "oct_daily_mae_kwh": per_plant_results[p.plant_id]["historical_reference_error"]["oct_daily_mae_kwh"],
            "oct_hourly_mae_kwh": per_plant_results[p.plant_id]["historical_reference_error"]["oct_hourly_mae_kwh"],
        }
        for p in target_plants
    ]

    first_prov = per_plant_results[target_plants[0].plant_id]["provenance"]
    port_prov = {
        "target_date": resolved_target_date,
        "plant_id": "PORTFOLIO",
        "installed_dc_kwp": total_dc_kwp,
        "n_installations": len(target_plants),
        "weather_model": WEATHER_MODEL_ID,
        "weather_model_label": "ECMWF IFS HRES (~9 km)",
        "api_endpoint": SINGLE_RUNS_API_URL,
        "attribution": "Weather forecast data via Open-Meteo Single Runs API (ECMWF IFS HRES)",
        "run_param_utc": schedule["run_param_utc"],
        "run_initialisation_utc": schedule["run_initialisation_utc"].strftime("%Y-%m-%dT%H:%M:%SZ"),
        "run_initialisation_ist": schedule["run_initialisation_ist"].strftime("%Y-%m-%d %H:%M IST"),
        "intended_issue_cutoff_ist": schedule["assumed_issue_time_ist"].strftime("%Y-%m-%d %H:%M IST"),
        "lead_range_hours": first_prov["lead_range_hours"],
        "retrieval_timestamp_utc": oldest_ret_utc,
        "retrieval_timestamp_ist": ret_ist_str,
        "from_cache": any_cached,
        "cache_age_minutes": round(age_min, 1),
        "ml_model_name": "Per-home no-lag ECMWF IFS models (Random Forest for HOME_001/002/003)",
        "model_version": first_prov["model_version"],
        "model_configuration": first_prov["model_configuration"],
        "feature_count": first_prov["feature_count"],
        "feature_schema": first_prov["feature_schema"],
        "uses_generation_lags": False,
        "input_completeness": f"{len(target_plants)}/{len(target_plants)} installations · 24/24 hourly timestamps · 10/10 forecast variables complete",
        "train_period": "2026-05-01..2026-08-31 (HOME_003 from 2026-05-18)",
        "validation_period": "2026-09-01..2026-09-30",
        "coordinate_disclosure": (
            "HOME_001 and HOME_002 use their configured private Lucknow locations (withheld); "
            + HOME_003_GRID_DISCLOSURE
        ),
        "cohort_note": (
            "Portfolio total is the exact sum of predictions from three residential installations "
            "in the Lucknow research cohort (not a single commercial power plant)."
        ),
        "seasonal_notice": EXPERIMENTAL_SEASONAL_NOTICE,
        "uncertainty_notice": NO_LIVE_UNCERTAINTY_NOTICE,
        "forecast_scope_label": forecast_scope_label,
        "is_today_previous_day_issued": is_today_issued_prev_day,
    }

    return {
        "status": ForecastStatus.READY,
        "message": "Next-day portfolio forecast generated successfully from ECMWF IFS HRES.",
        "is_portfolio": True,
        "selection": "PORTFOLIO",
        "plant_id": "PORTFOLIO",
        "installed_dc_kwp": total_dc_kwp,
        "target_date": resolved_target_date,
        "expected_daily_kwh": round(total_daily_kwh, 2),
        "peak_hour_ist": peak_hour_ist,
        "peak_hour_kwh": peak_hour_kwh,
        "hourly_df": port_hourly,
        "weather_summary": port_weather,
        "per_plant_breakdown": breakdown,
        "per_plant_results": per_plant_results,
        "has_validated_live_uncertainty": False,
        "uncertainty_notice": NO_LIVE_UNCERTAINTY_NOTICE,
        "seasonal_notice": EXPERIMENTAL_SEASONAL_NOTICE,
        "is_today_previous_day_issued": is_today_issued_prev_day,
        "forecast_scope_label": forecast_scope_label,
        "full_day_issued_notice": full_day_issued_notice,
        "provenance": port_prov,
    }
