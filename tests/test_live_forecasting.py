"""
Comprehensive Unit, Leakage, Regression, Mocked-API Integration & UI Tests
for Live Next-Day Residential Solar Generation Forecasting (`src/live_forecasting.py`).

All tests in this module run 100% offline with zero external network dependency.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import joblib
import numpy as np
import pandas as pd
import pytest
import requests

from src.live_forecasting import (
    DEFAULT_LIVE_MODELS_DIR,
    EXPERIMENTAL_SEASONAL_NOTICE,
    ForecastStatus,
    PROHIBITED_LIVE_FEATURES,
    build_cache_key,
    build_live_feature_frame,
    build_previous_day_issued_notice,
    build_single_run_request_params,
    fetch_live_ecmwf_weather_payload,
    generate_live_next_day_forecast,
    get_available_operational_dates_ist,
    get_next_day_target_date_ist,
    get_today_target_date_ist,
    load_nolag_model_artifact,
    prune_live_cache,
    select_live_forecast_run,
    validate_live_weather_frame,
)
from src.residential_forecasting import (
    DAY_AHEAD_FEATURES_CROSS_SITE,
    ECMWF_FORECAST_VARS,
    SINGLE_RUNS_API_URL,
    WEATHER_MODEL_ID,
    parse_single_run_location_payload,
)
from src.residential_portfolio import PlantMetadata

REPO_ROOT = Path(__file__).resolve().parent.parent


def _synthetic_plants() -> list[PlantMetadata]:
    return [
        PlantMetadata(
            plant_id="HOME_001",
            display_name="HOME_001 (5 kWp)",
            installed_dc_kwp=5.0,
            latitude=26.928,
            longitude=80.944,
            timezone="Asia/Kolkata",
            coordinate_source_type="approximate_neighborhood",
            source_directories=[],
        ),
        PlantMetadata(
            plant_id="HOME_002",
            display_name="HOME_002 (3 kWp)",
            installed_dc_kwp=3.0,
            latitude=26.892,
            longitude=80.936,
            timezone="Asia/Kolkata",
            coordinate_source_type="approximate_neighborhood",
            source_directories=[],
        ),
        PlantMetadata(
            plant_id="HOME_003",
            display_name="HOME_003 (3 kWp)",
            installed_dc_kwp=3.0,
            latitude=26.892,
            longitude=80.936,
            timezone="Asia/Kolkata",
            coordinate_source_type="representative_shared_grid_point",
            source_directories=[],
        ),
    ]


def _make_mock_ecmwf_payload(target_date_str: str = "2026-12-01", drop_hour: int | None = None, null_var: str | None = None) -> list[dict]:
    """Builds a realistic 48-hour Open-Meteo Single Runs API response covering D-1 11:30 IST through D 23:30 IST."""
    d_prev = (pd.Timestamp(target_date_str) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    times = pd.date_range(f"{d_prev} 11:30:00", f"{target_date_str} 23:30:00", freq="1h")
    if drop_hour is not None:
        times = times[~((times.strftime("%Y-%m-%d") == target_date_str) & (times.hour == drop_hour))]

    hrs = times.hour.to_numpy(dtype=float) + 0.5
    sw = np.maximum(0.0, 620.0 * np.sin(np.pi * np.clip((hrs - 6.5) / 11.0, 0.0, 1.0)))
    sw = np.where((hrs < 7.0) | (hrs > 17.6), 0.0, sw)
    hourly = {
        "time": [t.strftime("%Y-%m-%dT%H:%M") for t in times],
        "shortwave_radiation": [round(float(x), 1) for x in sw],
        "direct_radiation": [round(float(x * 0.72), 1) for x in sw],
        "diffuse_radiation": [round(float(x * 0.28), 1) for x in sw],
        "cloud_cover": [5.0 for _ in times],
        "temperature_2m": [round(float(14.0 + 9.0 * np.sin(np.pi * np.clip((h - 6.0) / 14.0, 0.0, 1.0))), 1) for h in hrs],
        "relative_humidity_2m": [55.0 for _ in times],
        "precipitation": [0.0 for _ in times],
        "wind_speed_10m": [6.0 for _ in times],
        "wind_direction_10m": [280.0 for _ in times],
        "sunshine_duration": [3600.0 if x > 50.0 else 0.0 for x in sw],
    }
    if null_var is not None and null_var in hourly:
        hourly[null_var][-5] = None

    # 2 unique coordinate blocks (HOME_001 + shared HOME_002/HOME_003)
    return [
        {"latitude": 26.93, "longitude": 80.94, "elevation": 122.0, "hourly": dict(hourly)},
        {"latitude": 26.89, "longitude": 80.94, "elevation": 120.0, "hourly": dict(hourly)},
    ]


# -----------------------------------------------------------------------------
# 1. Target Date, Schedule & API Request Contract Tests
# -----------------------------------------------------------------------------
def test_target_date_ist_rollover_and_run_schedule():
    # 2026-11-30 18:45 UTC = 2026-12-01 00:15 IST -> tomorrow in IST is 2026-12-02!
    utc_after_ist_midnight = datetime(2026, 11, 30, 18, 45, tzinfo=timezone.utc)
    assert get_next_day_target_date_ist(utc_after_ist_midnight) == "2026-12-02"

    # 2026-11-30 17:00 UTC = 2026-11-30 22:30 IST -> tomorrow in IST is 2026-12-01!
    utc_before_ist_midnight = datetime(2026, 11, 30, 17, 0, tzinfo=timezone.utc)
    assert get_next_day_target_date_ist(utc_before_ist_midnight) == "2026-12-01"

    sched = select_live_forecast_run("2026-12-01")
    assert sched["run_param_utc"] == "2026-11-30T06:00"
    assert sched["run_initialisation_utc"].strftime("%Y-%m-%dT%H:%M:%SZ") == "2026-11-30T06:00:00Z"
    assert sched["run_initialisation_ist"].strftime("%Y-%m-%d %H:%M") == "2026-11-30 11:30"
    assert sched["assumed_issue_time_ist"].strftime("%Y-%m-%d %H:%M") == "2026-11-30 18:00"
    assert sched["weather_model"] == WEATHER_MODEL_ID == "ecmwf_ifs"
    assert sched["api_endpoint"] == SINGLE_RUNS_API_URL


def test_api_request_params_deduplication_and_exact_vars():
    plants = _synthetic_plants()
    params, unique_coords, coord_to_idx = build_single_run_request_params(plants, "2026-11-30T06:00")
    assert len(unique_coords) == 2  # HOME_002 & HOME_003 share coordinates
    assert coord_to_idx[(26.892, 80.936)] == 1
    assert params["models"] == "ecmwf_ifs"
    assert params["run"] == "2026-11-30T06:00"
    assert params["timezone"] == "Asia/Kolkata"
    assert params["hourly"].split(",") == ECMWF_FORECAST_VARS


# -----------------------------------------------------------------------------
# 2. Timestamp Alignment, Validation & Leakage Tests
# -----------------------------------------------------------------------------
def test_exact_timestamp_alignment_and_failure_modes():
    payload = _make_mock_ecmwf_payload("2026-12-01")[0]
    parsed = parse_single_run_location_payload(
        payload, "HOME_001", "2026-12-01", 26.928, 80.944, "approximate_neighborhood", "2026-11-30T18:00:00Z"
    )
    ok, st, _ = validate_live_weather_frame(parsed, "2026-12-01")
    assert ok and st == ForecastStatus.READY
    assert len(parsed) == 24
    assert parsed["valid_time_ist"].iloc[0].strftime("%Y-%m-%d %H:%M") == "2026-12-01 00:30"
    assert parsed["valid_time_ist"].iloc[-1].strftime("%Y-%m-%d %H:%M") == "2026-12-01 23:30"
    assert parsed["forecast_lead_hours"].min() == pytest.approx(13.0)
    assert parsed["forecast_lead_hours"].max() == pytest.approx(36.0)

    # Half-hour shift must fail validation!
    shifted = parsed.copy()
    shifted["valid_time_ist"] = shifted["valid_time_ist"] - pd.Timedelta(minutes=30)
    ok_s, st_s, _ = validate_live_weather_frame(shifted, "2026-12-01")
    assert not ok_s and st_s == ForecastStatus.VALIDATION_FAILED

    # Missing hour must fail with INCOMPLETE_WEATHER_DATA
    incomplete_payload = _make_mock_ecmwf_payload("2026-12-01", drop_hour=12)[0]
    parsed_inc = parse_single_run_location_payload(
        incomplete_payload, "HOME_001", "2026-12-01", 26.928, 80.944, "approximate_neighborhood", "2026-11-30T18:00:00Z"
    )
    ok_i, st_i, _ = validate_live_weather_frame(parsed_inc, "2026-12-01")
    assert not ok_i and st_i == ForecastStatus.INCOMPLETE_WEATHER_DATA

    # Missing weather variable value (NaN) must fail with INCOMPLETE_WEATHER_DATA
    nan_payload = _make_mock_ecmwf_payload("2026-12-01", null_var="shortwave_radiation")[0]
    parsed_nan = parse_single_run_location_payload(
        nan_payload, "HOME_001", "2026-12-01", 26.928, 80.944, "approximate_neighborhood", "2026-11-30T18:00:00Z"
    )
    ok_n, st_n, _ = validate_live_weather_frame(parsed_nan, "2026-12-01")
    assert not ok_n and st_n == ForecastStatus.INCOMPLETE_WEATHER_DATA


def test_live_feature_frame_zero_leakage_and_exact_nolag_schema():
    payload = _make_mock_ecmwf_payload("2026-12-01")[0]
    parsed = parse_single_run_location_payload(
        payload, "HOME_001", "2026-12-01", 26.928, 80.944, "approximate_neighborhood", "2026-11-30T18:00:00Z"
    )
    feat_df = build_live_feature_frame(parsed, installed_dc_kwp=5.0, latitude=26.928, longitude=80.944)
    assert len(feat_df) == 24
    for col in DAY_AHEAD_FEATURES_CROSS_SITE:
        assert col in feat_df.columns
        assert feat_df[col].notna().all()
    assert PROHIBITED_LIVE_FEATURES.isdisjoint(set(DAY_AHEAD_FEATURES_CROSS_SITE))
    assert "lag1d_kwh_per_kwp" not in feat_df.columns
    assert "lag3d_mean_kwh_per_kwp" not in feat_df.columns
    assert "lag7d_mean_kwh_per_kwp" not in feat_df.columns
    assert "hourly_energy_kwh" not in feat_df.columns


# -----------------------------------------------------------------------------
# 3. Persisted No-Lag Model Artifacts, Prediction & Portfolio Aggregation Tests
# -----------------------------------------------------------------------------
def test_nolag_artifacts_load_and_audit_metrics_match():
    manifest_path = DEFAULT_LIVE_MODELS_DIR / "manifest.json"
    assert manifest_path.exists(), "models/live_nolag/manifest.json missing"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["audit_parity_verified"] is True

    expected_oct = {
        "HOME_001": (0.3677, 3.503, 339),
        "HOME_002": (0.1881, 1.397, 360),
        "HOME_003": (0.2806, 3.384, 285),
    }
    for pid, (exp_hmae, exp_dmae, exp_nh) in expected_oct.items():
        bundle, err = load_nolag_model_artifact(pid)
        assert bundle is not None and err is None
        assert bundle["feature_schema"] == list(DAY_AHEAD_FEATURES_CROSS_SITE)
        assert bundle["weather_model_id"] == "ecmwf_ifs"
        tm = bundle["metadata"]["selected_test_metrics"]
        assert tm["mae_kwh"] == pytest.approx(exp_hmae, abs=1e-4)
        assert tm["daily_mae_kwh"] == pytest.approx(exp_dmae, abs=1e-2)
        assert tm["n_hours"] == exp_nh


def test_end_to_end_mocked_live_forecast_portfolio_sum_and_cache(tmp_path):
    plants = _synthetic_plants()
    mock_session = MagicMock()
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = _make_mock_ecmwf_payload("2026-12-01")
    mock_session.get.return_value = mock_resp

    cache_dir = tmp_path / "live_cache"
    res = generate_live_next_day_forecast(
        selection="PORTFOLIO",
        target_date_str="2026-12-01",
        force_refresh=False,
        plants=plants,
        cache_dir=cache_dir,
        session=mock_session,
    )
    assert res["status"] == ForecastStatus.READY
    assert res["is_portfolio"] is True
    assert res["has_validated_live_uncertainty"] is False
    assert EXPERIMENTAL_SEASONAL_NOTICE in res["seasonal_notice"]
    assert res["provenance"]["from_cache"] is False
    assert res["provenance"]["uses_generation_lags"] is False
    assert mock_session.get.call_count == 1

    # Verify non-negative hourly outputs, nighttime zeroing, and exact SUM (never average!)
    h_df = res["hourly_df"]
    assert len(h_df) == 24
    assert (h_df["predicted_kwh"] >= 0.0).all()
    assert float(h_df[h_df["hour_label_ist"] == "02:30"]["predicted_kwh"].iloc[0]) == 0.0
    assert float(h_df[h_df["hour_label_ist"] == "22:30"]["predicted_kwh"].iloc[0]) == 0.0

    sum_individual = sum(
        float(res["per_plant_results"][p.plant_id]["hourly_df"]["predicted_kwh"].sum()) for p in plants
    )
    assert res["expected_daily_kwh"] == pytest.approx(round(sum_individual, 2), abs=0.02)
    assert res["expected_daily_kwh"] > max(r["expected_daily_kwh"] for r in res["per_plant_breakdown"])

    # Privacy check: raw plant coordinates must NOT appear in provenance string or cache metadata
    prov_str = json.dumps(res["provenance"])
    assert "26.928" not in prov_str and "80.944" not in prov_str

    # Second call without force_refresh hits cache (0 extra API calls)
    res_cached = generate_live_next_day_forecast(
        selection="PORTFOLIO",
        target_date_str="2026-12-01",
        force_refresh=False,
        plants=plants,
        cache_dir=cache_dir,
        session=mock_session,
    )
    assert res_cached["status"] == ForecastStatus.READY
    assert res_cached["provenance"]["from_cache"] is True
    assert mock_session.get.call_count == 1

    # force_refresh=True bypasses cache and makes a fresh API call
    res_fresh = generate_live_next_day_forecast(
        selection="HOME_001",
        target_date_str="2026-12-01",
        force_refresh=True,
        plants=plants,
        cache_dir=cache_dir,
        session=mock_session,
    )
    assert res_fresh["status"] == ForecastStatus.READY
    assert res_fresh["provenance"]["from_cache"] is False
    assert mock_session.get.call_count == 2

    # Cache pruning test
    assert build_cache_key("HOME_001", "2026-12-01", "2026-11-30T06:00") == "live_HOME_001_2026-12-01_run_2026-11-30T06-00_ecmwf_ifs"
    removed = prune_live_cache(cache_dir, max_files=2)
    assert removed >= 2


# -----------------------------------------------------------------------------
# 4. API Error, Unavailable Run, Incomplete Weather & Missing Model Handling
# -----------------------------------------------------------------------------
def test_error_states_never_fabricate_or_substitute(tmp_path):
    plants = _synthetic_plants()
    cache_dir = tmp_path / "err_cache"

    # 1. Missing model artifact
    res_missing_m = generate_live_next_day_forecast(
        selection="HOME_001",
        target_date_str="2026-12-01",
        plants=plants,
        models_dir=tmp_path / "nonexistent_models",
        cache_dir=cache_dir,
    )
    assert res_missing_m["status"] == ForecastStatus.MODEL_ARTIFACT_UNAVAILABLE

    # 2. HTTP 400 run not available -> RUN_NOT_YET_AVAILABLE (no fallback to 00 UTC or Best Match!)
    s_unavail = MagicMock()
    r400 = MagicMock()
    r400.status_code = 400
    r400.json.return_value = {"error": True, "reason": "Requested run 2026-11-30T06:00 is not available yet"}
    s_unavail.get.return_value = r400
    res_unavail = generate_live_next_day_forecast(
        selection="HOME_001",
        target_date_str="2026-12-01",
        force_refresh=True,
        plants=plants,
        cache_dir=cache_dir,
        session=s_unavail,
    )
    assert res_unavail["status"] == ForecastStatus.RUN_NOT_YET_AVAILABLE
    assert s_unavail.get.call_count == 1  # No wasteful retries or fallback run calls

    # 3. Network timeout -> API_UNAVAILABLE with sanitized error (no coordinates)
    s_timeout = MagicMock()
    s_timeout.get.side_effect = requests.exceptions.Timeout("Timed out requesting latitude=26.928&longitude=80.944")
    res_to = fetch_live_ecmwf_weather_payload(
        plants=plants,
        target_date_str="2026-12-01",
        max_retries=2,
        backoff_base_seconds=0.0,
        session=s_timeout,
    )
    assert res_to["status"] == ForecastStatus.API_UNAVAILABLE
    assert "26.928" not in res_to["message"] and "80.944" not in res_to["message"]

    # 4. Invalid JSON -> API_UNAVAILABLE
    s_badjson = MagicMock()
    r_bad = MagicMock()
    r_bad.status_code = 200
    r_bad.json.side_effect = ValueError("Expecting value")
    s_badjson.get.return_value = r_bad
    res_bj = generate_live_next_day_forecast(
        selection="HOME_001",
        target_date_str="2026-12-01",
        force_refresh=True,
        plants=plants,
        cache_dir=cache_dir,
        session=s_badjson,
    )
    assert res_bj["status"] == ForecastStatus.API_UNAVAILABLE

    # 5. Incomplete weather data (missing hour) -> INCOMPLETE_WEATHER_DATA
    s_inc = MagicMock()
    r_inc = MagicMock()
    r_inc.status_code = 200
    r_inc.json.return_value = _make_mock_ecmwf_payload("2026-12-01", drop_hour=13)
    s_inc.get.return_value = r_inc
    res_inc = generate_live_next_day_forecast(
        selection="HOME_001",
        target_date_str="2026-12-01",
        force_refresh=True,
        plants=plants,
        cache_dir=cache_dir,
        session=s_inc,
    )
    assert res_inc["status"] == ForecastStatus.INCOMPLETE_WEATHER_DATA


# -----------------------------------------------------------------------------
# 5. Regression Tests — Existing Production & Matched ERA5 Metrics Unchanged
# -----------------------------------------------------------------------------
def test_existing_production_and_era5_metrics_unchanged():
    # Phase I Utility Random Forest
    m5 = json.loads((REPO_ROOT / "reports" / "metrics_milestone_5_comparison.json").read_text(encoding="utf-8"))
    rf_t = m5["test_metrics"]["Baseline (RandomForest)"]
    assert rf_t["mae"] == pytest.approx(0.0704, abs=1e-4)
    assert rf_t["rmse"] == pytest.approx(0.1704, abs=1e-4)
    assert rf_t["r2"] == pytest.approx(0.7337, abs=1e-4)
    assert rf_t["wape_pct"] == pytest.approx(16.46, abs=0.02)

    # Day-Ahead Production (with lags) & Matched ERA5
    da = json.loads((REPO_ROOT / "reports" / "day_ahead_forecast_summary.json").read_text(encoding="utf-8"))
    bt = da["temporal_backtest"]["per_plant_results"]
    era = da["matched_era5_reference"]
    assert bt["HOME_001"]["selected_test_metrics"]["mae_kwh"] == pytest.approx(0.3853, abs=1e-4)
    assert bt["HOME_002"]["selected_test_metrics"]["mae_kwh"] == pytest.approx(0.2156, abs=1e-4)
    assert bt["HOME_003"]["selected_test_metrics"]["mae_kwh"] == pytest.approx(0.2813, abs=1e-4)
    assert era["HOME_001"]["selected_test_metrics"]["mae_kwh"] == pytest.approx(0.3653, abs=1e-4)
    assert era["HOME_002"]["selected_test_metrics"]["mae_kwh"] == pytest.approx(0.1727, abs=1e-4)
    assert era["HOME_003"]["selected_test_metrics"]["mae_kwh"] == pytest.approx(0.2140, abs=1e-4)


# -----------------------------------------------------------------------------
# 6. Offline UI AppTest Tests (READY, Portfolio, Home, Error States, Backtest)
# -----------------------------------------------------------------------------
def test_forecast_page_ui_live_and_error_states_offline(tmp_path):
    from streamlit.testing.v1 import AppTest

    plants = _synthetic_plants()
    mock_session = MagicMock()
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = _make_mock_ecmwf_payload("2026-12-01")
    mock_session.get.return_value = mock_resp

    # Build real READY outputs offline via mocked session
    ready_port = generate_live_next_day_forecast(
        selection="PORTFOLIO", target_date_str="2026-12-01", plants=plants, cache_dir=tmp_path / "c1", session=mock_session
    )
    ready_h1 = generate_live_next_day_forecast(
        selection="HOME_001", target_date_str="2026-12-01", plants=plants, cache_dir=tmp_path / "c1", session=mock_session
    )
    assert ready_port["status"] == ForecastStatus.READY and ready_h1["status"] == ForecastStatus.READY

    # 1. READY Portfolio + HOME_001 + Historical Backtest
    def _mock_gen(selection="PORTFOLIO", **kwargs):
        return ready_port if selection == "PORTFOLIO" else ready_h1

    with patch("src.forecast_page.generate_live_next_day_forecast", side_effect=_mock_gen):
        at = AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=40)
        at.run()
        at.sidebar.radio[0].set_value("Generation Forecast").run()
        assert not at.exception
        txt = "\n".join(m.value for m in at.markdown)
        assert "Tomorrow's Solar Generation" in txt
        assert "Experimental operational forecast" in txt
        assert f"{ready_port['expected_daily_kwh']:.2f}" in txt

        # Switch to HOME_001
        at.selectbox[0].set_value("HOME_001").run()
        assert not at.exception
        txt_h1 = "\n".join(m.value for m in at.markdown)
        assert f"{ready_h1['expected_daily_kwh']:.2f}" in txt_h1

        # Switch to Historical Backtest
        at.main.radio[0].set_value("Historical Backtest").run()
        assert not at.exception
        assert "HISTORICAL FORECAST EVALUATION" in "\n".join(m.value for m in at.markdown)

    # 2. Explicit UI error states: RUN_NOT_YET_AVAILABLE, API_UNAVAILABLE, INCOMPLETE_WEATHER_DATA
    for err_status in (
        ForecastStatus.RUN_NOT_YET_AVAILABLE,
        ForecastStatus.API_UNAVAILABLE,
        ForecastStatus.INCOMPLETE_WEATHER_DATA,
    ):
        err_payload = {
            "status": err_status,
            "message": f"Simulated {err_status.value}",
            "target_date": "2026-12-01",
            "provenance": {
                "run_initialisation_utc": "2026-11-30T06:00:00Z",
                "run_initialisation_ist": "2026-11-30 11:30 IST",
            },
        }
        with patch("src.forecast_page.generate_live_next_day_forecast", return_value=err_payload):
            at_e = AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=40)
            at_e.run()
            at_e.sidebar.radio[0].set_value("Generation Forecast").run()
            assert not at_e.exception
            md_e = "\n".join(m.value for m in at_e.markdown)
            assert err_status.value in md_e


def test_today_and_tomorrow_date_selection_previous_day_run_and_no_hardcoding(tmp_path):
    from streamlit.testing.v1 import AppTest

    # 1. IST midnight rollover: 2026-11-30 18:45 UTC == 2026-12-01 00:15 IST
    utc_after_ist_midnight = datetime(2026, 11, 30, 18, 45, tzinfo=timezone.utc)
    op_dates = get_available_operational_dates_ist(utc_after_ist_midnight)
    assert op_dates == {"today": "2026-12-01", "tomorrow": "2026-12-02"}
    assert get_today_target_date_ist(utc_after_ist_midnight) == "2026-12-01"
    assert get_next_day_target_date_ist(utc_after_ist_midnight) == "2026-12-02"

    # 2. Today (Dec 1) MUST map strictly to Nov 30 06:00 UTC; Tomorrow (Dec 2) to Dec 1 06:00 UTC
    sched_today = select_live_forecast_run("2026-12-01")
    sched_tom = select_live_forecast_run("2026-12-02")
    assert sched_today["run_initialisation_utc"].strftime("%Y-%m-%dT%H:%M:%SZ") == "2026-11-30T06:00:00Z"
    assert sched_tom["run_initialisation_utc"].strftime("%Y-%m-%dT%H:%M:%SZ") == "2026-12-01T06:00:00Z"

    # 3. Exact required full-day explanation wording for Today issued previous day
    notice = build_previous_day_issued_notice("2026-12-01")
    assert notice == (
        "This is the full-day forecast generated on November 30 for December 1. "
        "It represents the model's original estimate for the entire day, "
        "not an updated estimate of generation remaining after the current time."
    )

    # 4. Zero hardcoded Dec 1 prediction constants in production code
    for src_file in (REPO_ROOT / "src" / "live_forecasting.py", REPO_ROOT / "src" / "forecast_page.py"):
        src_txt = src_file.read_text(encoding="utf-8")
        for forbidden_val in ("13.09", "8.23", "7.76", "29.07"):
            assert forbidden_val not in src_txt, f"Hardcoded prediction {forbidden_val} found in {src_file.name}"

    # 5. Cached forecast retrieval & UI switching: Tomorrow (default -> RUN_NOT_YET_AVAILABLE) vs Today (READY -> issued previous day)
    plants = _synthetic_plants()
    mock_session = MagicMock()
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = _make_mock_ecmwf_payload("2026-12-01")
    mock_session.get.return_value = mock_resp

    cache_dir = tmp_path / "today_cache"
    # Populate cache first, then verify cached retrieval
    _ = generate_live_next_day_forecast(
        selection="PORTFOLIO",
        target_date_str="2026-12-01",
        plants=plants,
        cache_dir=cache_dir,
        session=mock_session,
        now_ist=utc_after_ist_midnight,
    )
    today_cached = generate_live_next_day_forecast(
        selection="PORTFOLIO",
        target_date_str="2026-12-01",
        force_refresh=False,
        plants=plants,
        cache_dir=cache_dir,
        session=mock_session,
        now_ist=utc_after_ist_midnight,
    )
    assert today_cached["status"] == ForecastStatus.READY
    assert today_cached["provenance"]["from_cache"] is True
    assert today_cached["is_today_previous_day_issued"] is True
    assert today_cached["forecast_scope_label"] == "DAY-AHEAD FORECAST ISSUED PREVIOUS DAY"
    assert today_cached["full_day_issued_notice"] == notice
    assert len(today_cached["hourly_df"]) == 24
    assert mock_session.get.call_count == 1  # Zero extra API calls on cached retrieval

    tom_unavail = {
        "status": ForecastStatus.RUN_NOT_YET_AVAILABLE,
        "message": "HTTP 400: The requested model run is not available. Model: ecmwf_ifs, run: 2026-12-01T06:00Z",
        "target_date": "2026-12-02",
        "provenance": {
            "run_initialisation_utc": "2026-12-01T06:00:00Z",
            "run_initialisation_ist": "2026-12-01 11:30 IST",
        },
    }

    def _mock_route(selection="PORTFOLIO", target_date_str=None, **kwargs):
        if target_date_str == "2026-12-01":
            return today_cached
        return tom_unavail

    with (
        patch("src.forecast_page.get_available_operational_dates_ist", return_value={"today": "2026-12-01", "tomorrow": "2026-12-02"}),
        patch("src.forecast_page.generate_live_next_day_forecast", side_effect=_mock_route),
    ):
        at = AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=40)
        at.run()
        at.sidebar.radio[0].set_value("Generation Forecast").run()
        assert not at.exception
        # Default selection must be Tomorrow (2026-12-02) -> honest RUN_NOT_YET_AVAILABLE
        assert at.selectbox[1].value == "2026-12-02"
        md_tom = "\n".join(m.value for m in at.markdown)
        assert "RUN_NOT_YET_AVAILABLE" in md_tom

        # Switch Forecast Date selector to Today (2026-12-01) -> DAY-AHEAD FORECAST ISSUED PREVIOUS DAY + exact notice
        at.selectbox[1].set_value("2026-12-01").run()
        assert not at.exception
        md_today = "\n".join(m.value for m in at.markdown)
        assert "DAY-AHEAD FORECAST ISSUED PREVIOUS DAY" in md_today
        assert notice in md_today
        assert f"{today_cached['expected_daily_kwh']:.2f}" in md_today
        assert "Experimental operational forecast" in md_today
