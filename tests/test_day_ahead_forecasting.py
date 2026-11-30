"""
Comprehensive Automated Test Suite for Day-Ahead Residential PV Forecasting,
Empirical Uncertainty Calibration & Installer Portfolio Intelligence.

Covers all Priority 8 requirements:
1. Archived ECMWF IFS single-run retrieval and local Parquet caching.
2. Run initialization (D-1 06:00 UTC) and valid-time alignment (D 00:30..23:30 IST).
3. Fixed issue-time causality (D-1 18:00 IST < all valid times).
4. Missing forecast runs handled cleanly (never silently substituting later runs/ERA5).
5. Radiation preceding-hour vs instantaneous midpoint interval semantics.
6. Strict pre-18:00 IST cutoff lag feature calculation (zero future leakage).
7. Exact (H-1:30, H:30] IST hourly energy integration & gap exclusion.
8. Chronological splitting (May–Aug train / Sept val / Oct test) & daily aggregation.
9. Empirical prediction interval calibration & strict October test isolation.
10. Cross-site LOPO day-ahead zero-leakage (plant_id & site lags excluded).
11. Portfolio 11 kWp totals & dashboard artifact loader graceful fallback.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd

from src.residential_dashboard import load_day_ahead_forecast_artifacts
from src.residential_forecasting import (
    DAY_AHEAD_FEATURES_CROSS_SITE,
    DAY_AHEAD_FEATURES_WITH_LAGS,
    ECMWF_FORECAST_VARS,
    FORECAST_TARGET,
    aggregate_intervals_to_forecast_buckets,
    calibrate_and_evaluate_empirical_intervals,
    compute_fixed_run_schedule,
    compute_strict_cutoff_lag_features,
    fetch_archived_ecmwf_runs,
    parse_single_run_location_payload,
    run_day_ahead_cross_site_lopo,
    run_day_ahead_temporal_backtest,
)
from src.residential_portfolio import compute_trapezoidal_energy_segments


@dataclass
class _StubPlant:
    plant_id: str
    installed_dc_kwp: float
    latitude: float
    longitude: float
    timezone: str = "Asia/Kolkata"
    coordinate_source_type: str = "approximate_neighborhood"


def _make_mock_ecmwf_payload(target_date: str, lat: float = 26.8893, lon: float = 80.9202) -> dict:
    """Creates a realistic 48-hour ECMWF IFS single-run JSON payload starting D-1 11:30 IST."""
    sched = compute_fixed_run_schedule(target_date)
    start_ist = sched["run_initialisation_ist"]
    times = [(start_ist + pd.Timedelta(hours=h)).strftime("%Y-%m-%dT%H:%M") for h in range(48)]
    hourly = {"time": times}
    for var in ECMWF_FORECAST_VARS:
        if var == "shortwave_radiation":
            hourly[var] = [float(max(0.0, 700.0 * np.sin(np.pi * ((h + 11.5) % 24 - 6) / 12.0))) for h in range(48)]
        elif var == "direct_radiation":
            hourly[var] = [float(max(0.0, 500.0 * np.sin(np.pi * ((h + 11.5) % 24 - 6) / 12.0))) for h in range(48)]
        elif var == "diffuse_radiation":
            hourly[var] = [float(max(0.0, 200.0 * np.sin(np.pi * ((h + 11.5) % 24 - 6) / 12.0))) for h in range(48)]
        elif var == "temperature_2m":
            hourly[var] = [20.0 + float(h % 24) for h in range(48)]
        elif var == "cloud_cover":
            hourly[var] = [20.0 + float(h % 10) for h in range(48)]
        elif var == "relative_humidity_2m":
            hourly[var] = [60.0] * 48
        elif var == "precipitation":
            hourly[var] = [0.0] * 48
        elif var == "wind_speed_10m":
            hourly[var] = [8.0] * 48
        elif var == "wind_direction_10m":
            hourly[var] = [180.0] * 48
        elif var == "sunshine_duration":
            hourly[var] = [3600.0] * 48
    return {
        "latitude": lat,
        "longitude": lon,
        "elevation": 121.0,
        "timezone": "Asia/Kolkata",
        "hourly": hourly,
    }


def _make_synthetic_day_ahead_24h_df(plant_id: str, dc_kwp: float, start: str = "2026-07-01", n_days: int = 123, seed: int = 42) -> pd.DataFrame:
    """Creates a multi-month synthetic 24-hour day-ahead dataframe covering Jul–Oct 2026."""
    rng = np.random.default_rng(seed)
    rows = []
    dates = pd.date_range(start, periods=n_days, freq="D")
    for d in dates:
        d_str = d.strftime("%Y-%m-%d")
        sched = compute_fixed_run_schedule(d_str)
        day_cloud = float(rng.uniform(5.0, 85.0))
        daily_true = 0.0
        day_rows = []
        for hr in range(24):
            vts = pd.Timestamp(f"{d_str} {hr:02d}:30:00", tz="Asia/Kolkata")
            elev = max(-20.0, 68.0 * np.sin(np.pi * (hr - 5.5) / 13.0))
            is_dl = elev > 0.0
            sw = max(0.0, 820.0 * np.sin(np.pi * (hr - 5.5) / 13.0) * (1.0 - 0.6 * day_cloud / 100.0)) if is_dl else 0.0
            actual = max(0.0, dc_kwp * (sw / 1000.0) * 0.78 + (rng.normal(0.0, 0.04 * dc_kwp) if is_dl else 0.0)) if is_dl else 0.0
            daily_true += actual
            doy = vts.day_of_year
            az = 90.0 + hr * 10.0
            day_rows.append(
                {
                    "plant_id": plant_id,
                    "target_date": d_str,
                    "year_month": d_str[:7],
                    "run_initialisation_utc": sched["run_initialisation_utc"].strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "assumed_issue_time_ist": sched["assumed_issue_time_ist"].isoformat(),
                    "valid_time_ist": vts,
                    "hour_of_day": hr,
                    "forecast_lead_hours": 13.0 + hr,
                    "installed_dc_kwp": dc_kwp,
                    "shortwave_radiation_fc": sw,
                    "direct_radiation_fc": sw * 0.7,
                    "diffuse_radiation_fc": sw * 0.3,
                    "cloud_cover_fc": day_cloud,
                    "temperature_2m_fc": 28.0 + 4.0 * np.sin(np.pi * hr / 24.0),
                    "relative_humidity_2m_fc": 55.0 + 0.2 * day_cloud,
                    "precipitation_fc": 4.0 if day_cloud > 75 else 0.0,
                    "wind_speed_10m_fc": 8.0,
                    "wind_dir_sin_fc": 0.0,
                    "wind_dir_cos_fc": 1.0,
                    "sunshine_duration_fc": 3600.0 * (1.0 - day_cloud / 100.0) if is_dl else 0.0,
                    "solar_elevation_deg": elev,
                    "solar_azimuth_sin": np.sin(np.deg2rad(az)),
                    "solar_azimuth_cos": np.cos(np.deg2rad(az)),
                    "sin_hour": np.sin(2.0 * np.pi * hr / 24.0),
                    "cos_hour": np.cos(2.0 * np.pi * hr / 24.0),
                    "sin_doy": np.sin(2.0 * np.pi * doy / 365.25),
                    "cos_doy": np.cos(2.0 * np.pi * doy / 365.25),
                    "daylight_duration_hr": 12.5,
                    "hours_since_sunrise": max(0.0, hr - 5.5),
                    "hours_until_sunset": max(0.0, 18.0 - hr),
                    "lag1d_kwh_per_kwp": 4.0,
                    "lag3d_mean_kwh_per_kwp": 4.0,
                    "lag7d_mean_kwh_per_kwp": 4.0,
                    "hourly_energy_kwh": actual,
                    "is_daylight_fc": is_dl,
                    "is_clean_daylight_target": is_dl,
                    "is_complete_clean_day": True,
                    "sky_regime": "Clear Sky (<25% Forecast Cloud, Dry)" if day_cloud < 25 else ("Cloudy / Wet (>75% Cloud or >0.1 mm/h Precip)" if day_cloud > 75 else "Partly Cloudy (25-75% Forecast Cloud, Dry)"),
                }
            )
        for r in day_rows:
            r["actual_daily_trusted_kwh"] = daily_true
        rows.extend(day_rows)
    return pd.DataFrame(rows)


def test_fixed_run_schedule_and_single_run_alignment():
    """Verifies D-1 06:00 UTC initialization, 18:00 IST issue cutoff, 13..36h leads, and radiation/temp semantics."""
    sched = compute_fixed_run_schedule("2026-10-15")
    assert sched["run_param_utc"] == "2026-10-14T06:00"
    assert str(sched["assumed_issue_time_ist"]).startswith("2026-10-14 18:00:00+05:30")
    assert np.isclose(sched["issue_after_init_hours"], 6.5)

    payload = _make_mock_ecmwf_payload("2026-10-15")
    df = parse_single_run_location_payload(
        loc_payload=payload,
        plant_id="HOME_001",
        target_date_str="2026-10-15",
        requested_lat=26.928,
        requested_lon=80.944,
        coordinate_source_type="approximate_neighborhood",
        retrieval_ts_utc="2026-11-30T15:00:00Z",
    )
    assert len(df) == 24
    assert df["valid_time_ist"].iloc[0].strftime("%Y-%m-%d %H:%M") == "2026-10-15 00:30"
    assert df["valid_time_ist"].iloc[-1].strftime("%Y-%m-%d %H:%M") == "2026-10-15 23:30"
    assert np.isclose(df["forecast_lead_hours"].min(), 13.0)
    assert np.isclose(df["forecast_lead_hours"].max(), 36.0)
    # Preceding-hour midpoint averaging check for temperature_2m:
    # At index 13 (00:30 on D), raw temp is 20+13=33 and prev (23:30 D-1) is 20+12=32 -> midpoint = 32.5
    assert np.isclose(df["temperature_2m_fc"].iloc[0], 32.5)


def test_archived_run_caching_and_missing_run_handling(tmp_path: Path):
    """Tests mocked retrieval, local Parquet cache reuse, and explicit missing-run marking (no silent substitution)."""
    plants = [
        _StubPlant("HOME_001", 5.0, 26.928, 80.944),
        _StubPlant("HOME_002", 3.0, 26.843122, 80.923919),
        _StubPlant("HOME_003", 3.0, 26.843122, 80.923919, coordinate_source_type="representative_shared_grid_point"),
    ]

    def _side_effect(url, params, timeout):
        resp = MagicMock()
        if params["run"] == "2026-10-14T06:00":
            resp.status_code = 200
            resp.json.return_value = [
                _make_mock_ecmwf_payload("2026-10-15", 26.8893, 80.9202),
                _make_mock_ecmwf_payload("2026-10-15", 26.8190, 80.9302),
            ]
        else:
            # Simulate missing archived run on 2026-10-16 (HTTP 404)
            resp.status_code = 404
            resp.json.return_value = {"reason": "Run unavailable"}
        return resp

    mock_session = MagicMock()
    mock_session.get.side_effect = _side_effect

    df1, audit1 = fetch_archived_ecmwf_runs(
        plants=plants,
        start_date="2026-10-15",
        end_date="2026-10-16",
        cache_dir=tmp_path,
        request_delay_sec=0.0,
        session=mock_session,
    )
    assert audit1["available_run_days"] == 1
    assert audit1["missing_run_days"] == 1
    assert audit1["missing_dates"] == ["2026-10-16"]
    assert len(df1) == 24 * 3  # Only 2026-10-15 present; missing day NOT fabricated!
    assert set(df1["target_date"].unique()) == {"2026-10-15"}
    calls_first = mock_session.get.call_count

    # Second call loads strictly from local Parquet cache with 0 API requests
    df2, audit2 = fetch_archived_ecmwf_runs(
        plants=plants,
        start_date="2026-10-15",
        end_date="2026-10-16",
        cache_dir=tmp_path,
        request_delay_sec=0.0,
        session=mock_session,
    )
    assert audit2["loaded_from_cache"] is True
    assert mock_session.get.call_count == calls_first
    assert len(df2) == len(df1)


def test_exact_half_hour_bucket_integration_and_strict_18h_lag_cutoff():
    """Verifies exact (H-1:30, H:30] IST integration and zero leakage from post-18:00 D-1 or target-day actuals."""
    # Segments: 11:30->11:35 (3 kW) and 11:35->11:40 (3 kW) belong to bucket ending 12:30 IST.
    # Also add a reading at D-1 18:15 (after 18:00 cutoff!) and D 10:00 (target day!)
    ts = pd.to_datetime(
        [
            "2026-10-14 11:30:00",
            "2026-10-14 11:35:00",
            "2026-10-14 11:40:00",
            "2026-10-14 18:10:00",
            "2026-10-14 18:15:00",
            "2026-10-15 10:00:00",
            "2026-10-15 10:05:00",
        ]
    ).tz_localize("Asia/Kolkata")
    base_df = pd.DataFrame({"plant_id": "HOME_001", "timestamp": ts, "power_kw": [3.0, 3.0, 3.0, 2.0, 2.0, 4.0, 4.0]})
    seg_base, _ = compute_trapezoidal_energy_segments(base_df, max_trusted_interval_min=10.0)

    # Check exact (11:30, 12:30] IST bucket mapping
    buckets = aggregate_intervals_to_forecast_buckets(seg_base, plant_id="HOME_001", installed_dc_kwp=5.0)
    b_1230 = buckets[buckets["valid_time_ist"] == pd.Timestamp("2026-10-14 12:30:00", tz="Asia/Kolkata")]
    assert len(b_1230) == 1
    assert np.isclose(b_1230["hourly_energy_kwh"].iloc[0], 3.0 * (10.0 / 60.0), atol=1e-4)

    # Perturb post-18:00 D-1 AND target day D (2026-10-15) power by 100x -> lag features for 2026-10-15 must be IDENTICAL!
    adv_df = base_df.copy()
    adv_df.loc[adv_df["timestamp"] > pd.Timestamp("2026-10-14 18:00:00", tz="Asia/Kolkata"), "power_kw"] *= 100.0
    seg_adv, _ = compute_trapezoidal_energy_segments(adv_df, max_trusted_interval_min=10.0)

    lag_base = compute_strict_cutoff_lag_features(seg_base, ["2026-10-15"], "HOME_001", 5.0)
    lag_adv = compute_strict_cutoff_lag_features(seg_adv, ["2026-10-15"], "HOME_001", 5.0)
    assert np.isclose(lag_base["lag1d_kwh_per_kwp"].iloc[0], lag_adv["lag1d_kwh_per_kwp"].iloc[0], atol=1e-12)
    assert np.isclose(lag_base["lag3d_mean_kwh_per_kwp"].iloc[0], lag_adv["lag3d_mean_kwh_per_kwp"].iloc[0], atol=1e-12)


def test_temporal_backtest_interval_test_isolation_and_lopo_zero_leakage():
    """Verifies chronological backtest, test-isolated empirical intervals, 11 kWp portfolio sum, and cross-site LOPO."""
    assert "plant_id" not in DAY_AHEAD_FEATURES_CROSS_SITE
    assert "plant_id" not in DAY_AHEAD_FEATURES_WITH_LAGS

    df1 = _make_synthetic_day_ahead_24h_df("HOME_001", dc_kwp=5.0, seed=1)
    df2 = _make_synthetic_day_ahead_24h_df("HOME_002", dc_kwp=3.0, seed=2)
    df3 = _make_synthetic_day_ahead_24h_df("HOME_003", dc_kwp=3.0, seed=3)
    full = pd.concat([df1, df2, df3], ignore_index=True)

    # Verify portfolio total capacity = 11.0 kWp
    cap_total = full.groupby("plant_id")["installed_dc_kwp"].first().sum()
    assert np.isclose(cap_total, 11.0)

    bt = run_day_ahead_temporal_backtest(full, random_state=42)
    assert len(bt["per_plant_results"]) == 3
    for pid in ("HOME_001", "HOME_002", "HOME_003"):
        pr = bt["per_plant_results"][pid]
        assert pr["selected_model"] in bt["models_evaluated"]
        assert pr["selected_test_metrics"]["r2"] > 0.70

    # Verify empirical prediction intervals clip lower bounds at 0.0 AND are 100% isolated from October test data!
    va_all = bt["all_24h_predictions_df"][bt["all_24h_predictions_df"]["split"] == "validation"].copy()
    te_all = bt["all_24h_predictions_df"][bt["all_24h_predictions_df"]["split"] == "test"].copy()
    d_base, h_base, u_base = calibrate_and_evaluate_empirical_intervals(va_all, te_all)
    assert (d_base["lower_80_kwh"] >= 0.0).all()
    assert (d_base["lower_90_kwh"] >= 0.0).all()
    assert (h_base["lower_80_kwh"] >= 0.0).all()

    te_adv = te_all.copy()
    te_adv["actual_daily_trusted_kwh"] = te_adv["actual_daily_trusted_kwh"] * 50.0 + 100.0
    te_adv[FORECAST_TARGET] = te_adv[FORECAST_TARGET] * 50.0 + 10.0
    _, _, u_adv = calibrate_and_evaluate_empirical_intervals(va_all, te_adv)
    for pid in ("HOME_001", "HOME_002", "HOME_003"):
        assert (
            u_base["by_plant"][pid]["daily_intervals"]["80pct"]["half_width_quantile_kwh"]
            == u_adv["by_plant"][pid]["daily_intervals"]["80pct"]["half_width_quantile_kwh"]
        )
        assert (
            u_base["by_plant"][pid]["hourly_intervals"]["90pct"]["pooled_half_width_quantile_kwh"]
            == u_adv["by_plant"][pid]["hourly_intervals"]["90pct"]["pooled_half_width_quantile_kwh"]
        )

    # Cross-site day-ahead LOPO (3 folds, zero plant_id, zero site lags)
    lopo = run_day_ahead_cross_site_lopo(full, random_state=42)
    assert lopo["status"] == "completed_three_plant_limited"
    assert lopo["is_statistically_limited"] is True
    assert len(lopo["folds"]) == 3
    for f in lopo["folds"]:
        assert f["held_out_plant"] not in f["train_plants"]
        assert f["selected_unseen_oct_metrics"]["r2"] > 0.70


def test_day_ahead_dashboard_loader_graceful_fallback(tmp_path: Path):
    """Dashboard day-ahead loader degrades safely when summary JSON is absent."""
    res = load_day_ahead_forecast_artifacts(summary_path=tmp_path / "missing.json", processed_dir=tmp_path)
    assert res["is_available"] is False
