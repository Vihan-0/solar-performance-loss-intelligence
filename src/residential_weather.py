"""
Residential Historical Weather Enrichment & Solar Geometry Module (Phase III)
Project: Adaptive Solar Performance & Loss Intelligence

Retrieves, caches, and temporally aligns Open-Meteo ERA5 historical weather
reanalysis per residential installation using each installation's approximate
neighborhood coordinates.

Temporal Semantics Enforced:
- `shortwave_radiation`, `direct_radiation`, `diffuse_radiation`, `sunshine_duration`:
  preceding-hour averages/sums stamped at hour end `H:00` -> aligned directly to
  inverter energy aggregated over `(H-1:00, H:00]`.
- `precipitation`: preceding-hour sum stamped at `H:00` -> aligned directly.
- `temperature_2m`, `relative_humidity_2m`, `cloud_cover`: instantaneous hourly
  values at `H:00` -> midpoint preceding-hour averages `0.5 * (x[H-1] + x[H])`
  computed alongside endpoint instantaneous values.
- Clearly tagged as historical reanalysis (NEVER rooftop weather sensors).
"""

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WEATHER_CACHE_DIR = REPO_ROOT / "data" / "residential_portfolio" / "processed"
OPEN_METEO_GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

RESIDENTIAL_WEATHER_HOURLY_VARS = [
    "shortwave_radiation",
    "cloud_cover",
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "sunshine_duration",
    "direct_radiation",
    "diffuse_radiation",
]


class ResidentialWeatherError(Exception):
    """Raised when historical weather cannot be fetched and no valid cache exists."""


def geocode_open_meteo(
    query: str,
    count: int = 5,
    timeout_seconds: float = 15.0,
    session: Optional[requests.Session] = None,
) -> Dict[str, Any]:
    """
    Queries Open-Meteo Geocoding API and returns all candidate matches plus an
    explicit ambiguity flag so distant city-centre or wrong-state matches are
    never silently substituted.
    """
    client = session if session is not None else requests
    resp = client.get(
        OPEN_METEO_GEOCODING_URL,
        params={"name": query, "count": count, "language": "en", "format": "json"},
        timeout=timeout_seconds,
    )
    resp.raise_for_status()
    payload = resp.json()
    results = payload.get("results", []) or []
    return {
        "query": query,
        "result_count": len(results),
        "ambiguous_or_missing": len(results) != 1,
        "results": [
            {
                "name": item.get("name"),
                "latitude": item.get("latitude"),
                "longitude": item.get("longitude"),
                "admin1": item.get("admin1"),
                "admin2": item.get("admin2"),
                "country_code": item.get("country_code"),
                "timezone": item.get("timezone"),
            }
            for item in results
        ],
    }


def _cache_covers_range(cached_df: pd.DataFrame, start_date: str, end_date: str) -> bool:
    if cached_df.empty or "weather_time" not in cached_df.columns:
        return False
    dates = pd.to_datetime(cached_df["weather_time"]).dt.strftime("%Y-%m-%d")
    return bool(dates.min() <= start_date and dates.max() >= end_date)


def fetch_residential_weather(
    plant_id: str,
    latitude: float,
    longitude: float,
    start_date: str,
    end_date: str,
    tz_name: str = "Asia/Kolkata",
    cache_dir: Optional[Path | str] = None,
    force_refresh: bool = False,
    timeout_seconds: float = 20.0,
    session: Optional[requests.Session] = None,
    coordinate_source_type: str = "approximate_neighborhood",
    location_note: str = "",
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Fetches (or loads cached) Open-Meteo Historical Weather API hourly reanalysis
    for a specific residential installation.

    Re-fetches only if cache is absent, incomplete for `[start_date, end_date]`,
    or `force_refresh=True`. Gracefully falls back to cache on network failure.
    """
    cdir = Path(cache_dir) if cache_dir else DEFAULT_WEATHER_CACHE_DIR
    cdir.mkdir(parents=True, exist_ok=True)
    parquet_path = cdir / f"weather_{plant_id}.parquet"
    meta_path = cdir / f"weather_{plant_id}_meta.json"

    cached_df = pd.DataFrame()
    cached_meta: Dict[str, Any] = {}
    if parquet_path.exists():
        cached_df = pd.read_parquet(parquet_path)
        if meta_path.exists():
            with open(meta_path, "r", encoding="utf-8") as f:
                cached_meta = json.load(f)

    if not force_refresh and not cached_df.empty and _cache_covers_range(cached_df, start_date, end_date):
        # Filter to requested date window while keeping preceding hour before start_date if present
        cached_df = cached_df.copy()
        cached_meta["loaded_from_cache"] = True
        cached_meta.setdefault("coordinate_source_type", coordinate_source_type)
        if location_note:
            cached_meta["location_note"] = location_note
        return cached_df, cached_meta

    params = {
        "latitude": round(float(latitude), 4),
        "longitude": round(float(longitude), 4),
        "start_date": start_date,
        "end_date": end_date,
        "hourly": ",".join(RESIDENTIAL_WEATHER_HOURLY_VARS),
        "timezone": tz_name,
    }

    client = session if session is not None else requests
    try:
        resp = client.get(OPEN_METEO_ARCHIVE_URL, params=params, timeout=timeout_seconds)
        resp.raise_for_status()
        payload = resp.json()
    except (requests.RequestException, ValueError) as exc:
        if not cached_df.empty:
            cached_meta["loaded_from_cache"] = True
            cached_meta["network_fallback_warning"] = f"Live Open-Meteo refresh failed ({type(exc).__name__}); using local cached reanalysis."
            return cached_df, cached_meta
        raise ResidentialWeatherError(
            f"Failed to fetch Open-Meteo historical weather for {plant_id} ({type(exc).__name__}) and no cache exists."
        ) from exc

    hourly = payload.get("hourly")
    if not isinstance(hourly, dict) or "time" not in hourly:
        raise ResidentialWeatherError(
            f"Open-Meteo archive response for {plant_id} did not contain hourly data: {payload.get('reason', 'unknown error')}"
        )

    wdf = pd.DataFrame({"weather_time_str": hourly["time"]})
    wdf["weather_time"] = pd.to_datetime(wdf["weather_time_str"]).dt.tz_localize(tz_name)
    for var in RESIDENTIAL_WEATHER_HOURLY_VARS:
        wdf[var] = pd.to_numeric(hourly.get(var, [np.nan] * len(wdf)), errors="coerce")

    wdf = wdf.drop(columns=["weather_time_str"]).sort_values("weather_time").reset_index(drop=True)
    wdf["plant_id"] = str(plant_id)
    wdf["weather_source_type"] = "historical_reanalysis_open_meteo_era5"

    meta = {
        "plant_id": str(plant_id),
        "source": "Open-Meteo Historical Weather API (ECMWF ERA5 Reanalysis)",
        "api_endpoint": OPEN_METEO_ARCHIVE_URL,
        "is_reanalysis": True,
        "is_rooftop_sensor": False,
        "reanalysis_disclaimer": (
            "Hourly gridded historical reanalysis (ERA5, ~11 km grid), NOT onsite rooftop "
            "pyranometer or ambient sensor measurements. Cannot be used as day-ahead forecast inputs."
        ),
        "retrieval_time_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "requested_latitude": round(float(latitude), 6),
        "requested_longitude": round(float(longitude), 6),
        "coordinate_source_type": coordinate_source_type,
        "is_representative_shared_point": coordinate_source_type == "representative_shared_grid_point",
        "location_note": location_note,
        "coordinate_precision_deg": 0.001,
        "reanalysis_grid_latitude": payload.get("latitude"),
        "reanalysis_grid_longitude": payload.get("longitude"),
        "elevation_m": payload.get("elevation"),
        "timezone": payload.get("timezone", tz_name),
        "utc_offset_seconds": payload.get("utc_offset_seconds"),
        "start_date": start_date,
        "end_date": end_date,
        "hourly_rows": int(len(wdf)),
        "variables": RESIDENTIAL_WEATHER_HOURLY_VARS,
        "loaded_from_cache": False,
    }

    wdf.to_parquet(parquet_path, index=False)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return wdf, meta


def compute_solar_position(
    timestamps_local: pd.Series,
    latitude: float,
    longitude: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes approximate solar elevation (deg) and solar azimuth (deg, 0=N, 90=E,
    180=S, 270=W) for timezone-aware timestamps using standard Spencer/NOAA
    astronomical equations (pure NumPy, deterministic, zero extra dependencies).
    """
    ts_utc = pd.Series(pd.to_datetime(timestamps_local)).dt.tz_convert("UTC")
    doy = ts_utc.dt.day_of_year.to_numpy(dtype=float)
    utc_hours = (
        ts_utc.dt.hour.to_numpy(dtype=float)
        + ts_utc.dt.minute.to_numpy(dtype=float) / 60.0
        + ts_utc.dt.second.to_numpy(dtype=float) / 3600.0
    )

    # Fractional year gamma (radians)
    gamma = 2.0 * np.pi / 365.0 * (doy - 1.0 + (utc_hours - 12.0) / 24.0)

    # Equation of time (minutes)
    eqtime = 229.18 * (
        0.000075
        + 0.001868 * np.cos(gamma)
        - 0.032077 * np.sin(gamma)
        - 0.014615 * np.cos(2.0 * gamma)
        - 0.040849 * np.sin(2.0 * gamma)
    )

    # Solar declination angle (radians)
    decl = (
        0.006918
        - 0.399912 * np.cos(gamma)
        + 0.070257 * np.sin(gamma)
        - 0.006758 * np.cos(2.0 * gamma)
        + 0.000907 * np.sin(2.0 * gamma)
        - 0.002697 * np.cos(3.0 * gamma)
        + 0.00148 * np.sin(3.0 * gamma)
    )

    # True solar time (minutes) & hour angle (radians)
    tst = (utc_hours * 60.0 + eqtime + 4.0 * float(longitude)) % 1440.0
    ha_deg = tst / 4.0 - 180.0
    ha_rad = np.deg2rad(ha_deg)
    lat_rad = np.deg2rad(float(latitude))

    sin_elev = np.sin(lat_rad) * np.sin(decl) + np.cos(lat_rad) * np.cos(decl) * np.cos(ha_rad)
    sin_elev = np.clip(sin_elev, -1.0, 1.0)
    elev_rad = np.arcsin(sin_elev)
    elev_deg = np.rad2deg(elev_rad)

    # Azimuth clockwise from North
    cos_elev = np.maximum(np.cos(elev_rad), 1e-6)
    cos_az = (np.sin(decl) - np.sin(lat_rad) * np.sin(elev_rad)) / (np.cos(lat_rad) * cos_elev)
    cos_az = np.clip(cos_az, -1.0, 1.0)
    az_deg = np.rad2deg(np.arccos(cos_az))
    az_deg = np.where(ha_deg > 0.0, (360.0 - az_deg) % 360.0, az_deg)

    return elev_deg, az_deg


def align_hourly_weather_to_generation(
    hourly_gen_df: pd.DataFrame,
    weather_df: pd.DataFrame,
    latitude: float,
    longitude: float,
) -> pd.DataFrame:
    """
    Aligns Open-Meteo hourly reanalysis variables to preceding-hour inverter
    energy buckets `(H-1:00, H:00]` respecting variable-specific time semantics:
    - Preceding-hour integrated variables (`shortwave_radiation`, `direct_radiation`,
      `diffuse_radiation`, `precipitation`, `sunshine_duration`) match `hour_end_ts == weather_time`.
    - Instantaneous hourly variables (`temperature_2m`, `relative_humidity_2m`, `cloud_cover`)
      are averaged across the interval endpoints `0.5 * (x[H-1] + x[H])` to reflect
      mean conditions across `(H-1, H]`, while preserving endpoint values as `*_instant`.
    - Solar elevation & azimuth are computed at the midpoint `(H - 30 min)` of each hour.
    """
    if hourly_gen_df.empty or weather_df.empty:
        return pd.DataFrame()

    w = weather_df.sort_values("weather_time").copy()
    # Compute preceding-hour interval averages for instantaneous variables
    for inst_var in ("temperature_2m", "relative_humidity_2m", "cloud_cover"):
        if inst_var in w.columns:
            w[f"{inst_var}_instant"] = w[inst_var]
            prev_val = w[inst_var].shift(1)
            # Only average if consecutive hour (dt == 1 hour)
            dt_hr = w["weather_time"].diff().dt.total_seconds() / 3600.0
            w[f"{inst_var}_hour_mean"] = np.where(
                np.isclose(dt_hr, 1.0, atol=1e-3) & prev_val.notna(),
                0.5 * (w[inst_var] + prev_val),
                w[inst_var],
            )

    # Rename into explicit physical-unit column names
    rename_map = {
        "shortwave_radiation": "shortwave_radiation_wm2",
        "direct_radiation": "direct_radiation_wm2",
        "diffuse_radiation": "diffuse_radiation_wm2",
        "precipitation": "precipitation_mm",
        "sunshine_duration": "sunshine_duration_s",
        "temperature_2m_hour_mean": "temperature_2m_c",
        "relative_humidity_2m_hour_mean": "relative_humidity_2m_pct",
        "cloud_cover_hour_mean": "cloud_cover_pct",
    }
    w = w.rename(columns=rename_map)

    gen = hourly_gen_df.copy()
    gen["hour_end_ts"] = pd.to_datetime(gen["hour_end_ts"])
    w["weather_time"] = pd.to_datetime(w["weather_time"])

    # Strict left join preserving all plant hourly generation rows (no row multiplication)
    pre_rows = len(gen)
    keep_cols = [
        "weather_time",
        "shortwave_radiation_wm2",
        "direct_radiation_wm2",
        "diffuse_radiation_wm2",
        "cloud_cover_pct",
        "temperature_2m_c",
        "relative_humidity_2m_pct",
        "precipitation_mm",
        "sunshine_duration_s",
        "temperature_2m_instant",
        "relative_humidity_2m_instant",
        "cloud_cover_instant",
        "weather_source_type",
    ]
    keep_cols = [c for c in keep_cols if c in w.columns]
    merged = pd.merge(
        gen,
        w[keep_cols],
        left_on="hour_end_ts",
        right_on="weather_time",
        how="left",
        validate="many_to_one",
    )
    if len(merged) != pre_rows:
        raise AssertionError(f"Weather alignment row mismatch: {pre_rows} -> {len(merged)}")

    merged["has_weather"] = merged["shortwave_radiation_wm2"].notna()

    # Solar geometry at midpoint of preceding hour (hour_end_ts - 30 minutes)
    midpoint_ts = merged["hour_end_ts"] - pd.Timedelta(minutes=30)
    elev, azim = compute_solar_position(midpoint_ts, latitude=latitude, longitude=longitude)
    merged["solar_elevation_deg"] = np.round(elev, 3)
    merged["solar_azimuth_deg"] = np.round(azim, 3)
    merged["solar_azimuth_sin"] = np.sin(np.deg2rad(azim))
    merged["solar_azimuth_cos"] = np.cos(np.deg2rad(azim))

    # Cyclical time features at midpoint
    hour_float = midpoint_ts.dt.hour + midpoint_ts.dt.minute / 60.0
    doy = midpoint_ts.dt.day_of_year
    merged["hour_of_day"] = merged["hour_end_ts"].dt.hour
    merged["day_of_year"] = doy
    merged["sin_hour"] = np.sin(2.0 * np.pi * hour_float / 24.0)
    merged["cos_hour"] = np.cos(2.0 * np.pi * hour_float / 24.0)
    merged["sin_doy"] = np.sin(2.0 * np.pi * doy / 365.25)
    merged["cos_doy"] = np.cos(2.0 * np.pi * doy / 365.25)

    # Physical clear-sky capacity-scaled irradiance proxy (kW-equivalent)
    merged["capacity_scaled_radiation_kw"] = (
        merged["shortwave_radiation_wm2"] * merged["installed_dc_kwp"] / 1000.0
    )

    return merged
