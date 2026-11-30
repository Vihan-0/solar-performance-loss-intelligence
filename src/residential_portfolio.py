"""
Multi-Plant Residential Solar Portfolio Importer & Validator (Phase III)
Project: Adaptive Solar Performance & Loss Intelligence

Supports multiple anonymised residential installations (HOME_001, HOME_002, ...)
from SOLARMAN / Havells XLSX and CSV exports without mixing installations or
exposing personal names, street addresses, or device serial numbers.

Key Physical & Data-Quality Guarantees:
- Normalizes all timestamps explicitly to `Asia/Kolkata` (UTC+05:30).
- Converts raw Watts to canonical kilowatts (`power_kw = power_w / 1000.0`).
- Never interpolates across long missing periods.
- Computes interval energy strictly via trapezoidal integration over actual time
  deltas: dE = 0.5 * (P_{i-1} + P_i) * dt_hours.
- Excludes intervals > 10 minutes from default trusted energy totals and reports
  excluded intervals (daytime gaps vs nocturnal standby) separately.
- Reconciles integrated energy against hardware daily/lifetime counters whenever
  overlapping counter-bearing exports exist.
- Aggregates trusted 5-minute energy into preceding-hour buckets `(H-1, H]` to
  match Open-Meteo hourly radiation & precipitation semantics cleanly.
"""

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple
import warnings
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PORTFOLIO_DIR = REPO_ROOT / "data" / "residential_portfolio"
DEFAULT_METADATA_PATH = DEFAULT_PORTFOLIO_DIR / "metadata" / "plants.json"
DEFAULT_PROCESSED_DIR = DEFAULT_PORTFOLIO_DIR / "processed"
DEFAULT_TZ = "Asia/Kolkata"

# Compatible column aliases across SOLARMAN / Havells XLSX & CSV exports
TIMESTAMP_CANDIDATES = [
    "Updated Time",
    "System Time",
    "DATE_TIME",
    "TIMESTAMP",
    "Timestamp",
    "Time",
]
TIMEZONE_CANDIDATES = ["Time Zone", "Timezone", "TIME_ZONE"]
POWER_W_CANDIDATES = [
    "Production Power(W)",
    "Total AC Output Power(W)",
    "AC Output Power(W)",
    "AC Power(W)",
    "Active Power(W)",
    "AC_POWER_W",
]
POWER_KW_CANDIDATES = ["Production Power(kW)", "AC Power(kW)", "AC_POWER_KW"]
DAILY_COUNTER_CANDIDATES = [
    "Daily Production (Active)(kWh)",
    "Daily Energy(kWh)",
    "Daily Yield(kWh)",
]
CUMULATIVE_COUNTER_CANDIDATES = [
    "Cumulative Production (Active)(kWh)",
    "Total Production (Active)(kWh)",
    "Total Energy(kWh)",
]
STATUS_CANDIDATES = ["Inverter status", "Inverter Working Status", "Status"]

# Columns that may contain personal names, serial numbers, or credentials
SENSITIVE_COLUMNS = {
    "Plant Name",
    "SN",
    "Device SN",
    "PCU_ID",
    "Slave Address",
    "Device Name",
    "Parent Device",
    "Parent Device ",
    "User Name",
    "Owner",
    "Email",
    "Phone",
}

_UTC_OFFSET_RE = re.compile(r"^UTC([+-])(\d{1,2}):?(\d{2})$", re.IGNORECASE)


@dataclass
class PlantMetadata:
    """Anonymised configuration metadata for one residential solar installation."""

    plant_id: str
    display_name: str
    installed_dc_kwp: float
    inverter_ac_kw: Optional[float] = None
    latitude: float = 0.0
    longitude: float = 0.0
    city: str = "Unknown"
    region: str = ""
    neighborhood: str = ""
    timezone: str = DEFAULT_TZ
    system_type: str = "residential_rooftop_on_grid"
    inverter_manufacturer: str = "Unknown"
    inverter_model: str = "Unknown"
    panel_tilt_deg: Optional[float] = None
    panel_azimuth_deg: Optional[float] = None
    has_battery: bool = False
    shading_notes: str = "Unknown"
    nominal_sampling_minutes: int = 5
    coordinate_source_type: str = "approximate_neighborhood"
    coordinate_precision_note: str = "Approximate neighborhood centroid"
    source_directories: List[str] = field(default_factory=list)

    def to_public_dict(self) -> Dict[str, Any]:
        """Returns privacy-safe metadata dictionary for reports and dashboard."""
        return {
            "plant_id": self.plant_id,
            "display_name": self.display_name,
            "system_type": self.system_type,
            "installed_dc_kwp": float(self.installed_dc_kwp),
            "inverter_ac_kw": float(self.inverter_ac_kw) if self.inverter_ac_kw is not None else None,
            "inverter_manufacturer": self.inverter_manufacturer,
            "inverter_model": self.inverter_model,
            "latitude": round(float(self.latitude), 3),
            "longitude": round(float(self.longitude), 3),
            "coordinate_source_type": self.coordinate_source_type,
            "coordinate_precision_note": self.coordinate_precision_note,
            "city": self.city,
            "region": self.region,
            "neighborhood": self.neighborhood,
            "timezone": self.timezone,
            "panel_tilt_deg": self.panel_tilt_deg,
            "panel_azimuth_deg": self.panel_azimuth_deg,
            "has_battery": bool(self.has_battery),
            "shading_notes": self.shading_notes,
            "nominal_sampling_minutes": int(self.nominal_sampling_minutes),
        }


def mask_source_filename(filepath: Path | str, plant_id: str) -> str:
    """
    Produces a deterministic, privacy-safe source file token (stripping personal
    names and hardware serial numbers from filenames for all external outputs).
    """
    p = Path(filepath)
    digest = hashlib.sha256(p.name.encode("utf-8")).hexdigest()[:8]
    ext = p.suffix.lower().lstrip(".") or "dat"
    return f"{plant_id}_{ext}_{digest}"


def load_plant_registry(
    metadata_path: Optional[Path | str] = None,
) -> List[PlantMetadata]:
    """Loads local residential plant metadata registry from JSON."""
    path = Path(metadata_path) if metadata_path else DEFAULT_METADATA_PATH
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    installations = []
    for item in raw.get("installations", []):
        raw_ac = item.get("inverter_ac_kw")
        installations.append(
            PlantMetadata(
                plant_id=str(item["plant_id"]).strip(),
                display_name=str(item.get("display_name", item["plant_id"])),
                installed_dc_kwp=float(item["installed_dc_kwp"]),
                inverter_ac_kw=float(raw_ac) if raw_ac is not None else None,
                latitude=float(item["latitude"]),
                longitude=float(item["longitude"]),
                city=str(item.get("city", "Unknown")),
                region=str(item.get("region", "")),
                neighborhood=str(item.get("neighborhood", "")),
                timezone=str(item.get("timezone", DEFAULT_TZ)),
                system_type=str(item.get("system_type", "residential_rooftop_on_grid")),
                inverter_manufacturer=str(item.get("inverter_manufacturer", "Unknown")),
                inverter_model=str(item.get("inverter_model", "Unknown")),
                panel_tilt_deg=item.get("panel_tilt_deg"),
                panel_azimuth_deg=item.get("panel_azimuth_deg"),
                has_battery=bool(item.get("has_battery", False)),
                shading_notes=str(item.get("shading_notes", "Unknown")),
                nominal_sampling_minutes=int(item.get("nominal_sampling_minutes", 5)),
                coordinate_source_type=str(item.get("coordinate_source_type", "approximate_neighborhood")),
                coordinate_precision_note=str(
                    item.get("coordinate_precision_note", "Approximate neighborhood centroid")
                ),
                source_directories=[str(d) for d in item.get("source_directories", [])],
            )
        )
    return installations


def discover_plant_export_files(
    plant: PlantMetadata,
    repo_root: Optional[Path | str] = None,
) -> List[Path]:
    """
    Discovers all XLSX/XLS/CSV export files belonging to a single installation.
    Never mixes files across different plant directories.
    """
    root = Path(repo_root) if repo_root else REPO_ROOT
    search_dirs: List[Path] = []
    for d in plant.source_directories:
        p = Path(d)
        if not p.is_absolute():
            p = root / p
        search_dirs.append(p)

    # Default portfolio subdirectory for this plant_id
    default_sub = root / "data" / "residential_portfolio" / "raw" / plant.plant_id
    if default_sub not in search_dirs:
        search_dirs.append(default_sub)

    found: List[Path] = []
    seen = set()
    for directory in search_dirs:
        if not directory.exists() or not directory.is_dir():
            continue
        for pattern in ("*.xlsx", "*.xls", "*.csv"):
            for fp in sorted(directory.glob(pattern)):
                if fp.name.startswith("~$"):
                    continue
                resolved = fp.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    found.append(fp)
    return sorted(found, key=lambda p: (p.suffix.lower(), p.name))


def _find_matching_column(columns: Sequence[str], candidates: Sequence[str]) -> Optional[str]:
    stripped_map = {c.strip(): c for c in columns}
    for cand in candidates:
        if cand in stripped_map:
            return stripped_map[cand]
    lower_map = {c.strip().lower(): c for c in columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def _parse_and_normalize_timestamps(
    ts_series: pd.Series,
    tz_series: Optional[pd.Series] = None,
    target_tz: str = DEFAULT_TZ,
) -> pd.Series:
    """
    Parses timestamps and normalizes them to timezone-aware `target_tz` (default Asia/Kolkata).
    Handles UTC offset strings such as `UTC+05:30` or `UTC+00:00` cleanly.
    """
    parsed = pd.to_datetime(ts_series, errors="coerce")

    if parsed.dt.tz is not None:
        return parsed.dt.tz_convert(target_tz)

    # Check if an explicit Time Zone column specifies a fixed UTC offset
    if tz_series is not None and tz_series.notna().any():
        unique_tzs = [str(v).strip() for v in tz_series.dropna().unique() if str(v).strip()]
        if len(unique_tzs) == 1:
            tz_val = unique_tzs[0]
            m = _UTC_OFFSET_RE.match(tz_val)
            if m:
                sign = 1 if m.group(1) == "+" else -1
                offset_min = sign * (int(m.group(2)) * 60 + int(m.group(3)))
                tz_obj = pd.Timestamp("2026-01-01", tz=f"UTC{m.group(1)}{int(m.group(2)):02d}:{m.group(3)}").tz
                return parsed.dt.tz_localize(tz_obj).dt.tz_convert(target_tz)
            else:
                try:
                    return parsed.dt.tz_localize(tz_val).dt.tz_convert(target_tz)
                except Exception:
                    pass
        elif len(unique_tzs) > 1:
            # Mixed timezone rows: normalize row-by-row
            out = []
            for ts_val, tz_str in zip(parsed, tz_series):
                if pd.isna(ts_val):
                    out.append(pd.NaT)
                    continue
                tz_s = str(tz_str).strip() if pd.notna(tz_str) else target_tz
                m = _UTC_OFFSET_RE.match(tz_s)
                if m:
                    tz_fixed = f"UTC{m.group(1)}{int(m.group(2)):02d}:{m.group(3)}"
                    out.append(ts_val.tz_localize(tz_fixed).tz_convert(target_tz))
                else:
                    out.append(ts_val.tz_localize(target_tz))
            return pd.Series(out, index=ts_series.index)

    # Default naive timestamps assumed to be in installation local timezone
    return parsed.dt.tz_localize(target_tz, ambiguous="NaT", nonexistent="NaT")


def read_residential_export_file(
    filepath: Path | str,
    plant_id: str,
    target_tz: str = DEFAULT_TZ,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Reads a single SOLARMAN/Havells XLSX or CSV export, strips sensitive columns,
    normalizes timestamps to Asia/Kolkata, and converts power to canonical kW.
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Export file not found: {path}")

    ext = path.suffix.lower()
    if ext in (".xlsx", ".xls"):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning, module="openpyxl")
            raw_df = pd.read_excel(path)
    elif ext == ".csv":
        raw_df = pd.read_csv(path)
    else:
        raise ValueError(f"Unsupported residential export format: {ext}")

    raw_df = raw_df.rename(columns=lambda c: str(c).strip())
    ts_col = _find_matching_column(raw_df.columns, TIMESTAMP_CANDIDATES)
    if ts_col is None:
        raise ValueError(f"Could not detect timestamp column in {path.name}. Columns: {list(raw_df.columns)}")

    tz_col = _find_matching_column(raw_df.columns, TIMEZONE_CANDIDATES)
    pwr_w_col = _find_matching_column(raw_df.columns, POWER_W_CANDIDATES)
    pwr_kw_col = _find_matching_column(raw_df.columns, POWER_KW_CANDIDATES)
    if pwr_w_col is None and pwr_kw_col is None:
        raise ValueError(f"Could not detect AC power column in {path.name}.")

    daily_col = _find_matching_column(raw_df.columns, DAILY_COUNTER_CANDIDATES)
    cum_col = _find_matching_column(raw_df.columns, CUMULATIVE_COUNTER_CANDIDATES)
    status_col = _find_matching_column(raw_df.columns, STATUS_CANDIDATES)

    out = pd.DataFrame(index=raw_df.index)
    out["plant_id"] = str(plant_id)
    out["timestamp"] = _parse_and_normalize_timestamps(
        raw_df[ts_col],
        raw_df[tz_col] if tz_col else None,
        target_tz=target_tz,
    )

    if pwr_w_col is not None:
        pwr_w = pd.to_numeric(raw_df[pwr_w_col], errors="coerce")
        out["power_w"] = pwr_w
        out["power_kw"] = pwr_w / 1000.0
        unit_detected = "W"
    else:
        pwr_kw = pd.to_numeric(raw_df[pwr_kw_col], errors="coerce")
        out["power_kw"] = pwr_kw
        out["power_w"] = pwr_kw * 1000.0
        unit_detected = "kW"

    if daily_col is not None:
        out["daily_counter_kwh"] = pd.to_numeric(raw_df[daily_col], errors="coerce")
    if cum_col is not None:
        out["cumulative_counter_kwh"] = pd.to_numeric(raw_df[cum_col], errors="coerce")
    if status_col is not None:
        out["inverter_status"] = raw_df[status_col].astype(str)

    # Preserve internal filename strictly in internal column; public outputs use masked source_file_id
    source_file_id = mask_source_filename(path, plant_id)
    out["source_file_id"] = source_file_id
    out["_internal_source_file"] = path.name

    # Classify export kind: inverter detailed (carries meter counters or status) vs plant power
    has_counters = daily_col is not None or cum_col is not None
    export_kind = "inverter_detailed_csv" if (ext == ".csv" and has_counters) else "plant_power_export"
    out["export_kind"] = export_kind

    invalid_ts = int(out["timestamp"].isna().sum())
    out = out.dropna(subset=["timestamp"]).copy()

    # Track stripped PII columns for audit transparency
    stripped_pii_cols = sorted(set(raw_df.columns).intersection(SENSITIVE_COLUMNS))

    # Quantisation audit on non-zero power readings (e.g., 100 W vs 10 W portal step size)
    nz_w = out["power_w"].dropna()
    nz_w = nz_w[nz_w > 0]
    pct_100w = round(float((np.isclose(nz_w % 100.0, 0.0, atol=1e-6)).mean() * 100.0), 1) if len(nz_w) else None
    pct_10w = round(float((np.isclose(nz_w % 10.0, 0.0, atol=1e-6)).mean() * 100.0), 1) if len(nz_w) else None
    uniq_nz = np.sort(nz_w.unique())
    min_step_w = round(float(np.min(np.diff(uniq_nz))), 2) if len(uniq_nz) > 1 else None

    file_meta = {
        "source_file_id": source_file_id,
        "internal_file_name": path.name,
        "file_format": ext.lstrip("."),
        "export_kind": export_kind,
        "column_count": int(raw_df.shape[1]),
        "rows_raw": int(len(raw_df)),
        "invalid_timestamps_dropped": invalid_ts,
        "null_power_rows": int(out["power_kw"].isna().sum()),
        "negative_power_rows": int((out["power_kw"] < 0).sum()),
        "power_unit_detected": unit_detected,
        "pct_nonzero_multiples_of_100w": pct_100w,
        "pct_nonzero_multiples_of_10w": pct_10w,
        "min_nonzero_step_w": min_step_w,
        "has_daily_counter": daily_col is not None,
        "has_cumulative_counter": cum_col is not None,
        "has_inverter_status": status_col is not None,
        "start_time": str(out["timestamp"].min()) if len(out) else None,
        "end_time": str(out["timestamp"].max()) if len(out) else None,
        "max_power_kw": round(float(out["power_kw"].max()), 4) if out["power_kw"].notna().any() else None,
        "stripped_sensitive_columns": stripped_pii_cols,
    }

    return out, file_meta


def compute_trapezoidal_energy_segments(
    df: pd.DataFrame,
    max_trusted_interval_min: float = 10.0,
    nominal_interval_min: float = 5.0,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Computes interval energy (kWh) via trapezoidal integration over actual
    consecutive timestamp deltas for a SINGLE plant dataframe.

    Rules Enforced:
    - Never interpolates long missing periods.
    - Excludes intervals > `max_trusted_interval_min` (default 10 min) from
      default trusted energy totals.
    - Classifies excluded intervals into nocturnal standby vs daytime gaps.
    - Detects missing nominal 5-minute slots inside same-day daylight windows.
    """
    work = df.sort_values("timestamp").reset_index(drop=True).copy()
    n = len(work)
    if n == 0:
        return work, {
            "total_segments": 0,
            "trusted_segments": 0,
            "excluded_gt_10m_segments": 0,
            "nocturnal_standby_gaps": 0,
            "daytime_communication_gaps": 0,
            "missing_5min_intervals_daytime": 0,
            "trusted_energy_kwh": 0.0,
            "excluded_upper_bound_kwh": 0.0,
            "excluded_intervals_detail": [],
        }

    # Clamp negative power artifacts to NaN/0 audit (keep raw power_kw untouched; clamp only negative)
    p_kw = work["power_kw"].astype(float).clip(lower=0.0)
    prev_p = p_kw.shift(1)
    dt_sec = work["timestamp"].diff().dt.total_seconds()
    dt_min = dt_sec / 60.0
    dt_hr = dt_sec / 3600.0

    prev_ts = work["timestamp"].shift(1)
    same_local_day = work["timestamp"].dt.date == prev_ts.dt.date

    both_valid_power = p_kw.notna() & prev_p.notna()
    positive_dt = dt_min > 0.0
    is_trusted = positive_dt & (dt_min <= max_trusted_interval_min + 1e-6) & both_valid_power
    is_excluded_long = positive_dt & (dt_min > max_trusted_interval_min + 1e-6)

    # Trapezoidal segment energy in kWh (strictly 0 outside trusted intervals)
    raw_trap_kwh = 0.5 * (p_kw + prev_p) * dt_hr
    trusted_energy_kwh = np.where(is_trusted, raw_trap_kwh, 0.0)
    trusted_duration_hr = np.where(is_trusted, dt_hr, 0.0)

    # Missing 5-minute intervals within same-day windows (e.g. dt=10m -> 1 missing slot)
    missing_slots_same_day = np.where(
        same_local_day & (dt_min > nominal_interval_min + 1.0),
        np.maximum(0, np.round(dt_min / nominal_interval_min).astype(float) - 1.0),
        0.0,
    )

    # Gap classification for intervals > max_trusted_interval_min
    gap_type = np.full(n, "none", dtype=object)
    excluded_details: List[Dict[str, Any]] = []
    nocturnal_count = 0
    daytime_gap_count = 0
    excluded_daytime_energy_ub = 0.0

    for i in np.where(is_excluded_long)[0]:
        t0 = prev_ts.iloc[i]
        t1 = work["timestamp"].iloc[i]
        mins = float(dt_min.iloc[i])
        is_same_day = bool(same_local_day.iloc[i])
        # Nocturnal if crossing midnight OR spanning dusk (>=17:00) to dawn (<=08:30)
        is_nocturnal = (not is_same_day) or (t0.hour >= 17 and t1.hour <= 8)
        if is_nocturnal:
            gap_type[i] = "nocturnal_standby"
            nocturnal_count += 1
        else:
            gap_type[i] = "daytime_communication_gap"
            daytime_gap_count += 1
            seg_ub = float(raw_trap_kwh.iloc[i]) if pd.notna(raw_trap_kwh.iloc[i]) else 0.0
            excluded_daytime_energy_ub += seg_ub
            excluded_details.append(
                {
                    "start": str(t0),
                    "end": str(t1),
                    "duration_minutes": round(mins, 1),
                    "category": "daytime_communication_gap",
                    "excluded_trapezoidal_kwh": round(seg_ub, 4),
                }
            )

    work["dt_minutes"] = dt_min
    work["is_trusted_interval"] = is_trusted
    work["is_excluded_gt_10m"] = is_excluded_long
    work["gap_category"] = gap_type
    work["missing_5min_slots"] = missing_slots_same_day.astype(int)
    work["trusted_energy_kwh"] = trusted_energy_kwh
    work["trusted_duration_hr"] = trusted_duration_hr
    work["local_date"] = work["timestamp"].dt.date

    seg_summary = {
        "total_segments": int(max(0, n - 1)),
        "trusted_segments": int(is_trusted.sum()),
        "null_broken_segments": int((positive_dt & (dt_min <= max_trusted_interval_min + 1e-6) & (~both_valid_power)).sum()),
        "excluded_gt_10m_segments": int(is_excluded_long.sum()),
        "nocturnal_standby_gaps": int(nocturnal_count),
        "daytime_communication_gaps": int(daytime_gap_count),
        "missing_5min_intervals_daytime": int(np.nansum(missing_slots_same_day)),
        "trusted_energy_kwh": round(float(np.sum(trusted_energy_kwh)), 4),
        "excluded_daytime_energy_upper_bound_kwh": round(float(excluded_daytime_energy_ub), 4),
        "excluded_daytime_gaps_detail": excluded_details,
    }
    return work, seg_summary


def aggregate_to_hourly_energy(
    segmented_df: pd.DataFrame,
    plant: PlantMetadata,
) -> pd.DataFrame:
    """
    Aggregates trusted 5-minute energy segments into preceding-hour buckets
    `(H-1:00, H:00]` in the installation's local timezone (`Asia/Kolkata`).

    This aligns directly with Open-Meteo's `shortwave_radiation`, `direct_radiation`,
    `diffuse_radiation`, `precipitation`, and `sunshine_duration`, which represent
    preceding-hour means/sums stamped at `H:00`.
    """
    if segmented_df.empty:
        return pd.DataFrame()

    df = segmented_df.copy()
    # A segment ending at timestamp t belongs to the preceding-hour bucket ceil(t, 'h').
    # Example: (09:55, 10:00] -> hour_end_ts = 10:00; (10:00, 10:05] -> hour_end_ts = 11:00.
    df["hour_end_ts"] = df["timestamp"].dt.ceil("h")

    grouped = (
        df.groupby("hour_end_ts", sort=True)
        .agg(
            hourly_energy_kwh=("trusted_energy_kwh", "sum"),
            trusted_duration_hr=("trusted_duration_hr", "sum"),
            n_records=("power_kw", "size"),
            n_valid_power=("power_kw", lambda s: int(s.notna().sum())),
            n_null_power=("power_kw", lambda s: int(s.isna().sum())),
            max_power_kw=("power_kw", "max"),
            mean_sample_power_kw=("power_kw", "mean"),
            has_daytime_gap=("gap_category", lambda s: bool((s == "daytime_communication_gap").any())),
            missing_5min_slots=("missing_5min_slots", "sum"),
        )
        .reset_index()
    )

    grouped["plant_id"] = plant.plant_id
    grouped["installed_dc_kwp"] = float(plant.installed_dc_kwp)
    grouped["installed_capacity_kwp"] = float(plant.installed_dc_kwp)
    grouped["inverter_ac_kw"] = float(plant.inverter_ac_kw) if plant.inverter_ac_kw is not None else np.nan
    grouped["has_battery"] = int(bool(plant.has_battery))
    grouped["trusted_coverage_frac"] = np.clip(grouped["trusted_duration_hr"], 0.0, 1.0)
    # Hourly average AC power (kW) over trusted observed duration; NaN if zero trusted duration
    grouped["hourly_avg_power_kw"] = np.where(
        grouped["trusted_duration_hr"] > 0.0,
        grouped["hourly_energy_kwh"] / grouped["trusted_duration_hr"],
        np.nan,
    )
    grouped["observed_ac_power_kw"] = grouped["hourly_avg_power_kw"]
    grouped["power_density_kw_per_kwp"] = np.where(
        grouped["installed_dc_kwp"] > 0.0,
        grouped["hourly_avg_power_kw"] / grouped["installed_dc_kwp"],
        np.nan,
    )
    grouped["specific_yield_kwh_per_kwp"] = np.where(
        grouped["installed_dc_kwp"] > 0.0,
        grouped["hourly_energy_kwh"] / grouped["installed_dc_kwp"],
        np.nan,
    )
    grouped["local_date"] = grouped["hour_end_ts"].dt.date

    return grouped


def reconcile_against_counter_exports(
    primary_segmented_df: pd.DataFrame,
    counter_dfs: List[pd.DataFrame],
) -> Dict[str, Any]:
    """
    Reconciles primary trapezoidal integrated daily energy against overlapping
    inverter CSV exports that contain hardware `daily_counter_kwh` and/or
    `cumulative_counter_kwh` registers.
    """
    if not counter_dfs or primary_segmented_df.empty:
        return {"available": False, "overlapping_days": 0, "daily_comparison": []}

    cdf = pd.concat(counter_dfs, ignore_index=True).sort_values("timestamp").drop_duplicates(subset=["timestamp"])
    cdf["local_date"] = cdf["timestamp"].dt.date

    primary_daily = (
        primary_segmented_df.groupby("local_date")["trusted_energy_kwh"]
        .sum()
        .to_dict()
    )

    # Also compute trapezoidal energy on the counter export itself
    cdf_seg, _ = compute_trapezoidal_energy_segments(cdf, max_trusted_interval_min=10.0)
    csv_trap_daily = cdf_seg.groupby("local_date")["trusted_energy_kwh"].sum().to_dict()

    overlap_dates = sorted(set(primary_daily.keys()).intersection(set(cdf["local_date"].unique())))
    rows: List[Dict[str, Any]] = []
    for d in overlap_dates:
        c_grp = cdf[cdf["local_date"] == d]
        daily_counter = (
            float(c_grp["daily_counter_kwh"].max())
            if "daily_counter_kwh" in c_grp.columns and c_grp["daily_counter_kwh"].notna().any()
            else None
        )
        prim_trap = round(float(primary_daily.get(d, 0.0)), 3)
        csv_trap = round(float(csv_trap_daily.get(d, 0.0)), 3)
        diff_kwh = round(prim_trap - daily_counter, 3) if daily_counter is not None else None
        diff_pct = (
            round((prim_trap - daily_counter) / daily_counter * 100.0, 2)
            if (daily_counter is not None and daily_counter > 0)
            else None
        )
        rows.append(
            {
                "date": str(d),
                "primary_trusted_trap_kwh": prim_trap,
                "counter_daily_register_kwh": round(daily_counter, 3) if daily_counter is not None else None,
                "counter_export_trap_kwh": csv_trap,
                "diff_vs_counter_kwh": diff_kwh,
                "diff_vs_counter_pct": diff_pct,
            }
        )

    cum_delta = None
    if "cumulative_counter_kwh" in cdf.columns and cdf["cumulative_counter_kwh"].notna().sum() >= 2:
        valid_cum = cdf["cumulative_counter_kwh"].dropna()
        cum_delta = round(float(valid_cum.iloc[-1] - valid_cum.iloc[0]), 3)

    tot_prim = round(sum(r["primary_trusted_trap_kwh"] for r in rows), 3)
    tot_counter = round(
        sum(r["counter_daily_register_kwh"] for r in rows if r["counter_daily_register_kwh"] is not None), 3
    )
    tot_csv_trap = round(sum(r["counter_export_trap_kwh"] for r in rows), 3)

    # Compare overlapping timestamps directly (exact + nearest within 5 minutes)
    prim_s = primary_segmented_df[["timestamp", "power_w"]].dropna(subset=["timestamp"]).sort_values("timestamp")
    csv_s = cdf[["timestamp", "power_w"]].dropna(subset=["timestamp"]).sort_values("timestamp")
    ov_exact = pd.merge(prim_s, csv_s, on="timestamp", suffixes=("_primary", "_csv"))
    ov_near = pd.merge_asof(
        csv_s,
        prim_s,
        on="timestamp",
        tolerance=pd.Timedelta("5min"),
        direction="nearest",
        suffixes=("_csv", "_primary"),
    ).dropna(subset=["power_w_primary", "power_w_csv"])
    diff_near = ov_near["power_w_primary"] - ov_near["power_w_csv"] if len(ov_near) else pd.Series(dtype=float)

    timestamp_overlap_comparison = {
        "csv_total_rows": int(len(csv_s)),
        "exact_second_matches": int(len(ov_exact)),
        "nearest_5min_matches": int(len(ov_near)),
        "nearest_5min_mean_diff_w": round(float(diff_near.mean()), 2) if len(diff_near) else None,
        "nearest_5min_mae_w": round(float(diff_near.abs().mean()), 2) if len(diff_near) else None,
        "nearest_5min_max_abs_diff_w": round(float(diff_near.abs().max()), 1) if len(diff_near) else None,
        "source_selection_decision": (
            "Retained plant-level Excel exports (`plant_power_export`) as the canonical 6-month continuous stream "
            "to preserve uniform 5-minute portal timestamps and prevent double-counting or splicing discontinuities "
            "against unsnapped device-clock timestamps (:02/:07/:12) in the 7-day 63-channel CSV. "
            "The 63-channel CSV (`inverter_detailed_csv`, 10 W resolution + hardware energy registers) is kept strictly "
            "as an independent reconciliation and electrical/thermal diagnostics reference."
        ),
    }

    return {
        "available": len(rows) > 0,
        "overlapping_days": len(rows),
        "overlap_start": rows[0]["date"] if rows else None,
        "overlap_end": rows[-1]["date"] if rows else None,
        "total_primary_trap_kwh": tot_prim,
        "total_counter_daily_sum_kwh": tot_counter,
        "total_counter_export_trap_kwh": tot_csv_trap,
        "cumulative_odometer_delta_kwh": cum_delta,
        "total_diff_vs_counter_pct": round((tot_prim - tot_counter) / tot_counter * 100.0, 2)
        if tot_counter > 0
        else None,
        "timestamp_overlap_comparison": timestamp_overlap_comparison,
        "daily_comparison": rows,
    }


def ingest_plant_installation(
    plant: PlantMetadata,
    file_paths: Optional[Sequence[Path | str]] = None,
    repo_root: Optional[Path | str] = None,
    max_trusted_interval_min: float = 10.0,
) -> Dict[str, Any]:
    """
    Imports, validates, deduplicates, integrates, and summarizes all exports
    for a SINGLE residential installation.
    """
    paths = [Path(p) for p in file_paths] if file_paths is not None else discover_plant_export_files(plant, repo_root=repo_root)
    if not paths:
        return {
            "plant": plant.to_public_dict(),
            "status": "no_data_files",
            "validation_report": {
                "plant_id": plant.plant_id,
                "status": "no_data_files",
                "files_found": 0,
            },
            "interval_df": pd.DataFrame(),
            "hourly_df": pd.DataFrame(),
            "daily_df": pd.DataFrame(),
            "monthly_df": pd.DataFrame(),
        }

    plant_power_dfs: List[pd.DataFrame] = []
    counter_dfs: List[pd.DataFrame] = []
    file_reports: List[Dict[str, Any]] = []

    for fp in paths:
        parsed_df, meta = read_residential_export_file(fp, plant_id=plant.plant_id, target_tz=plant.timezone)
        file_reports.append(meta)
        if meta["export_kind"] == "inverter_detailed_csv":
            counter_dfs.append(parsed_df)
        else:
            plant_power_dfs.append(parsed_df)

    # Choose primary continuous stream: prefer plant_power_export if present; otherwise use counter_dfs
    if plant_power_dfs:
        primary_raw = pd.concat(plant_power_dfs, ignore_index=True)
        primary_stream_type = "plant_power_export"
    else:
        primary_raw = pd.concat(counter_dfs, ignore_index=True)
        primary_stream_type = "inverter_detailed_csv"

    raw_row_count = int(len(primary_raw))

    # Detect exact timestamp duplicates / overlapping exports across primary files
    dup_mask = primary_raw.duplicated(subset=["timestamp"], keep="first")
    duplicate_rows_removed = int(dup_mask.sum())
    primary_clean = (
        primary_raw.sort_values(["timestamp", "source_file_id"])
        .drop_duplicates(subset=["timestamp"], keep="first")
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    # Detect pairwise file date-range overlaps across all imported files
    overlapping_file_pairs = []
    for i in range(len(file_reports)):
        for j in range(i + 1, len(file_reports)):
            a, b = file_reports[i], file_reports[j]
            if a["start_time"] and b["start_time"]:
                a0, a1 = pd.Timestamp(a["start_time"]), pd.Timestamp(a["end_time"])
                b0, b1 = pd.Timestamp(b["start_time"]), pd.Timestamp(b["end_time"])
                if a0 <= b1 and b0 <= a1:
                    overlapping_file_pairs.append(
                        {
                            "file_a": a["source_file_id"],
                            "file_b": b["source_file_id"],
                            "overlap_start": str(max(a0, b0)),
                            "overlap_end": str(min(a1, b1)),
                            "kinds": [a["export_kind"], b["export_kind"]],
                        }
                    )

    segmented_df, seg_summary = compute_trapezoidal_energy_segments(
        primary_clean,
        max_trusted_interval_min=max_trusted_interval_min,
        nominal_interval_min=float(plant.nominal_sampling_minutes),
    )

    # Canonical residential portfolio columns (preserving absolute & capacity-normalised signals)
    segmented_df["installed_capacity_kwp"] = float(plant.installed_dc_kwp)
    segmented_df["observed_ac_power_kw"] = segmented_df["power_kw"]
    segmented_df["power_density_kw_per_kwp"] = np.where(
        float(plant.installed_dc_kwp) > 0.0,
        segmented_df["power_kw"] / float(plant.installed_dc_kwp),
        np.nan,
    )
    segmented_df["estimated_interval_energy_kwh"] = segmented_df["trusted_energy_kwh"]

    hourly_df = aggregate_to_hourly_energy(segmented_df, plant)

    # Daily & monthly energy summaries (trusted integration only)
    daily_df = (
        segmented_df.groupby("local_date", sort=True)
        .agg(
            records=("power_kw", "size"),
            valid_power_records=("power_kw", lambda s: int(s.notna().sum())),
            null_power_records=("power_kw", lambda s: int(s.isna().sum())),
            peak_power_kw=("power_kw", "max"),
            trusted_energy_kwh=("trusted_energy_kwh", "sum"),
            trusted_hours=("trusted_duration_hr", "sum"),
            daytime_gaps_gt_10m=("gap_category", lambda s: int((s == "daytime_communication_gap").sum())),
            missing_5min_slots=("missing_5min_slots", "sum"),
            first_ts=("timestamp", "min"),
            last_ts=("timestamp", "max"),
        )
        .reset_index()
    )
    daily_df["plant_id"] = plant.plant_id
    daily_df["installed_dc_kwp"] = float(plant.installed_dc_kwp)
    daily_df["trusted_energy_kwh"] = daily_df["trusted_energy_kwh"].round(4)
    daily_df["specific_yield_kwh_per_kwp"] = (daily_df["trusted_energy_kwh"] / float(plant.installed_dc_kwp)).round(4)
    daily_df["peak_power_kw"] = daily_df["peak_power_kw"].round(4)
    daily_df["peak_power_density_kw_per_kwp"] = (daily_df["peak_power_kw"] / float(plant.installed_dc_kwp)).round(4)
    daily_df["trusted_hours"] = daily_df["trusted_hours"].round(3)

    daily_df["year_month"] = pd.to_datetime(daily_df["local_date"]).dt.strftime("%Y-%m")
    monthly_df = (
        daily_df.groupby("year_month", sort=True)
        .agg(
            days_observed=("local_date", "count"),
            records=("records", "sum"),
            trusted_energy_kwh=("trusted_energy_kwh", "sum"),
            mean_daily_kwh=("trusted_energy_kwh", "mean"),
            peak_power_kw=("peak_power_kw", "max"),
            daytime_gaps_gt_10m=("daytime_gaps_gt_10m", "sum"),
            missing_5min_slots=("missing_5min_slots", "sum"),
        )
        .reset_index()
    )
    monthly_df["plant_id"] = plant.plant_id
    monthly_df["installed_dc_kwp"] = float(plant.installed_dc_kwp)
    monthly_df["trusted_energy_kwh"] = monthly_df["trusted_energy_kwh"].round(3)
    monthly_df["specific_yield_kwh_per_kwp"] = (monthly_df["trusted_energy_kwh"] / float(plant.installed_dc_kwp)).round(3)
    monthly_df["mean_daily_kwh"] = monthly_df["mean_daily_kwh"].round(3)
    monthly_df["mean_daily_kwh_per_kwp"] = (monthly_df["mean_daily_kwh"] / float(plant.installed_dc_kwp)).round(3)

    # Counter reconciliation if counter-bearing files exist alongside primary stream
    counter_reconciliation = reconcile_against_counter_exports(segmented_df, counter_dfs)

    # Strip internal file name column from public-facing interval dataframe copy?
    # Keep `_internal_source_file` internal only; remove it before saving processed Parquet so PII never leaks
    public_file_reports = [
        {k: v for k, v in fr.items() if k != "internal_file_name"} for fr in file_reports
    ]

    dt_valid = segmented_df["dt_minutes"].dropna()
    dt_day = dt_valid[dt_valid <= 60.0]
    typical_cadence_min = float(dt_valid[dt_valid <= 15.0].median()) if (dt_valid <= 15.0).any() else float(plant.nominal_sampling_minutes)
    exact_5m_pct = round(float((np.isclose(dt_valid, 5.0, atol=0.25)).mean() * 100.0), 2) if len(dt_valid) else None

    nz_prim = segmented_df["power_w"].dropna()
    nz_prim = nz_prim[nz_prim > 0]
    prim_pct_100w = round(float((np.isclose(nz_prim % 100.0, 0.0, atol=1e-6)).mean() * 100.0), 1) if len(nz_prim) else None
    prim_pct_10w = round(float((np.isclose(nz_prim % 10.0, 0.0, atol=1e-6)).mean() * 100.0), 1) if len(nz_prim) else None
    uniq_nz_prim = np.sort(nz_prim.unique())
    prim_min_step_w = round(float(np.min(np.diff(uniq_nz_prim))), 2) if len(uniq_nz_prim) > 1 else None

    peak_kw = float(segmented_df["power_kw"].max())
    peak_pct_ac = (
        round(peak_kw / float(plant.inverter_ac_kw) * 100.0, 2)
        if (plant.inverter_ac_kw is not None and plant.inverter_ac_kw > 0)
        else None
    )

    validation_report = {
        "plant_id": plant.plant_id,
        "display_name": plant.display_name,
        "status": "ok",
        "primary_stream_type": primary_stream_type,
        "installed_dc_kwp": float(plant.installed_dc_kwp),
        "inverter_ac_kw": float(plant.inverter_ac_kw) if plant.inverter_ac_kw is not None else None,
        "files_imported_total": len(file_reports),
        "primary_files_count": len(plant_power_dfs) if plant_power_dfs else len(counter_dfs),
        "reconciliation_counter_files_count": len(counter_dfs) if plant_power_dfs else 0,
        "file_summaries": public_file_reports,
        "overlapping_file_pairs": overlapping_file_pairs,
        "raw_primary_rows": raw_row_count,
        "duplicate_timestamps_removed": duplicate_rows_removed,
        "clean_primary_rows": int(len(segmented_df)),
        "null_power_rows": int(segmented_df["power_kw"].isna().sum()),
        "negative_power_rows": int((segmented_df["power_kw"] < 0).sum()),
        "quantisation_audit": {
            "pct_nonzero_multiples_of_100w": prim_pct_100w,
            "pct_nonzero_multiples_of_10w": prim_pct_10w,
            "min_nonzero_step_w": prim_min_step_w,
        },
        "timezone": plant.timezone,
        "start_timestamp": str(segmented_df["timestamp"].min()),
        "end_timestamp": str(segmented_df["timestamp"].max()),
        "days_observed": int(len(daily_df)),
        "typical_sampling_minutes": round(typical_cadence_min, 2),
        "exact_5min_intervals_pct": exact_5m_pct,
        "dt_p95_within_60m_min": round(float(dt_day.quantile(0.95)), 2) if len(dt_day) else None,
        "peak_observed_power_kw": round(peak_kw, 4),
        "peak_observed_power_w": round(float(segmented_df["power_w"].max()), 1),
        "peak_power_density_kw_per_kwp": round(peak_kw / float(plant.installed_dc_kwp), 4),
        "peak_pct_of_dc_capacity": round(peak_kw / float(plant.installed_dc_kwp) * 100.0, 2),
        "peak_pct_of_inverter_rating": peak_pct_ac,
        "mean_daily_energy_kwh": round(float(daily_df["trusted_energy_kwh"].mean()), 3),
        "mean_daily_specific_yield_kwh_per_kwp": round(float(daily_df["specific_yield_kwh_per_kwp"].mean()), 3),
        "integration_summary": seg_summary,
        "monthly_summary": monthly_df.to_dict(orient="records"),
        "counter_reconciliation": counter_reconciliation,
    }

    return {
        "plant": plant.to_public_dict(),
        "status": "ok",
        "validation_report": validation_report,
        "interval_df": segmented_df.drop(columns=["_internal_source_file"], errors="ignore"),
        "hourly_df": hourly_df,
        "daily_df": daily_df,
        "monthly_df": monthly_df,
    }


def ingest_residential_portfolio(
    metadata_path: Optional[Path | str] = None,
    repo_root: Optional[Path | str] = None,
    save_processed: bool = True,
    processed_dir: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """
    Imports and validates every configured residential installation independently,
    never mixing different plants into a single anonymous series.
    """
    plants = load_plant_registry(metadata_path=metadata_path)
    out_dir = Path(processed_dir) if processed_dir else DEFAULT_PROCESSED_DIR
    if save_processed:
        out_dir.mkdir(parents=True, exist_ok=True)

    results: Dict[str, Any] = {}
    hourly_frames: List[pd.DataFrame] = []
    daily_frames: List[pd.DataFrame] = []

    for plant in plants:
        res = ingest_plant_installation(plant, repo_root=repo_root)
        results[plant.plant_id] = res
        if res["status"] == "ok":
            hourly_frames.append(res["hourly_df"])
            daily_frames.append(res["daily_df"])
            if save_processed:
                res["interval_df"].to_parquet(out_dir / f"intervals_{plant.plant_id}.parquet", index=False)
                res["hourly_df"].to_parquet(out_dir / f"hourly_{plant.plant_id}.parquet", index=False)
                res["daily_df"].to_parquet(out_dir / f"daily_{plant.plant_id}.parquet", index=False)

    combined_hourly = pd.concat(hourly_frames, ignore_index=True) if hourly_frames else pd.DataFrame()
    combined_daily = pd.concat(daily_frames, ignore_index=True) if daily_frames else pd.DataFrame()

    if save_processed and not combined_hourly.empty:
        combined_hourly.to_parquet(out_dir / "portfolio_hourly_generation.parquet", index=False)
        combined_daily.to_parquet(out_dir / "portfolio_daily_generation.parquet", index=False)

    return {
        "n_configured_plants": len(plants),
        "n_active_plants": sum(1 for r in results.values() if r["status"] == "ok"),
        "plants": results,
        "portfolio_hourly_df": combined_hourly,
        "portfolio_daily_df": combined_daily,
    }
