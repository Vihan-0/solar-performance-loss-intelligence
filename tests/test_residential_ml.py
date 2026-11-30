"""
Comprehensive Automated Test Suite for Phase III Multi-Plant Residential ML Pipeline.

Tests:
1. Multi-file XLSX and CSV import auto-detection.
2. Multi-plant separation (distinct DC/AC capacities, never mixed).
3. Timezone normalization to Asia/Kolkata (UTC+05:30 and UTC inputs).
4. Duplicate timestamp removal and overlapping export deduplication.
5. Trapezoidal energy integration and >10 min gap exclusion (nocturnal vs daytime).
6. Missing 5-minute daytime slot detection.
7. Preceding-hour vs instantaneous weather temporal alignment & solar geometry.
8. Open-Meteo Archive weather caching & mocked offline fallback.
9. Strict chronological per-plant splitting (zero date leakage).
10. Cross-plant leave-one-plant-out generalization (n=1, n=2 preliminary warning, n=3).
11. Residential model metric calculations (MAE, RMSE, R², WAPE, NMAE, Daily MAE, Bias).
12. Strict masking of personal names, serial numbers, and raw filenames.
13. Graceful fallback when Phase III processed dashboard artifacts are absent.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd

from src.residential_dashboard import load_residential_portfolio_artifacts
from src.residential_ml import (
    RESIDENTIAL_TARGET,
    compute_residential_metrics,
    create_plant_chronological_splits,
    evaluate_cross_plant_generalization,
    evaluate_temporal_generalization,
    prepare_residential_modeling_frame,
)
from src.residential_portfolio import (
    PlantMetadata,
    aggregate_to_hourly_energy,
    compute_trapezoidal_energy_segments,
    ingest_residential_portfolio,
    mask_source_filename,
    read_residential_export_file,
)
from src.residential_weather import (
    RESIDENTIAL_WEATHER_HOURLY_VARS,
    align_hourly_weather_to_generation,
    compute_solar_position,
    fetch_residential_weather,
)


def _make_plant(
    plant_id: str,
    dc_kwp: float,
    ac_kw: float,
    raw_dir: Path,
) -> PlantMetadata:
    return PlantMetadata(
        plant_id=plant_id,
        display_name=f"{plant_id} Test Plant",
        installed_dc_kwp=dc_kwp,
        inverter_ac_kw=ac_kw,
        inverter_manufacturer="TestSolar",
        inverter_model=f"GTi-{int(ac_kw)}kW",
        latitude=26.928,
        longitude=80.944,
        city="Lucknow",
        neighborhood="Sector F, Jankipuram",
        timezone="Asia/Kolkata",
        has_battery=False,
        source_directories=[str(raw_dir)],
    )


def _make_synthetic_aligned_plant_df(
    plant_id: str,
    ac_kw: float,
    dc_kwp: float,
    n_days: int = 20,
    seed: int = 42,
) -> pd.DataFrame:
    """Generates a deterministic aligned hourly dataset matching portfolio_aligned_hourly schema."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2026-09-01", periods=n_days, freq="D", tz="Asia/Kolkata")
    rows = []
    for d in dates:
        day_cloud = float(rng.uniform(0.0, 90.0))
        for hour in range(6, 19):
            ts = d + pd.Timedelta(hours=hour)
            doy = ts.day_of_year
            elev = max(0.0, 65.0 * np.sin(np.pi * (hour - 5.5) / 13.0))
            azim = 90.0 + (hour - 6) * 15.0
            sw = max(0.0, 820.0 * np.sin(np.pi * (hour - 5.5) / 13.0) * (1.0 - 0.65 * day_cloud / 100.0))
            direct = sw * 0.72
            diffuse = sw * 0.28
            temp = 26.0 + 7.0 * np.sin(np.pi * (hour - 6.0) / 14.0)
            rh = 55.0 + 0.3 * day_cloud
            precip = 5.0 if day_cloud > 75 else 0.0
            sunshine = 3600.0 * max(0.0, 1.0 - day_cloud / 100.0)
            eff = 0.76 * (1.0 - 0.003 * max(0.0, temp - 25.0))
            energy = max(0.0, min(ac_kw, dc_kwp * (sw / 1000.0) * eff + rng.normal(0.0, 0.03 * ac_kw)))
            rows.append(
                {
                    "plant_id": plant_id,
                    "hour_end_ts": ts,
                    "local_date": ts.strftime("%Y-%m-%d"),
                    "hour_of_day": hour,
                    "day_of_year": doy,
                    "installed_dc_kwp": dc_kwp,
                    "inverter_ac_kw": ac_kw,
                    "has_battery": 0,
                    "hourly_energy_kwh": energy,
                    "trusted_duration_hr": 1.0,
                    "trusted_coverage_frac": 1.0,
                    "n_records": 12,
                    "has_daytime_gap": False,
                    "has_weather": True,
                    "shortwave_radiation_wm2": sw,
                    "direct_radiation_wm2": direct,
                    "diffuse_radiation_wm2": diffuse,
                    "temperature_2m_c": temp,
                    "relative_humidity_2m_pct": rh,
                    "cloud_cover_pct": day_cloud,
                    "precipitation_mm": precip,
                    "sunshine_duration_s": sunshine,
                    "solar_elevation_deg": elev,
                    "solar_azimuth_deg": azim,
                    "solar_azimuth_sin": np.sin(np.deg2rad(azim)),
                    "solar_azimuth_cos": np.cos(np.deg2rad(azim)),
                    "sin_hour": np.sin(2 * np.pi * hour / 24.0),
                    "cos_hour": np.cos(2 * np.pi * hour / 24.0),
                    "sin_doy": np.sin(2 * np.pi * doy / 365.25),
                    "cos_doy": np.cos(2 * np.pi * doy / 365.25),
                    "capacity_scaled_radiation_kw": dc_kwp * (sw / 1000.0),
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 1. Multi-File XLSX + CSV Import, Timezone Normalization & PII Masking
# ---------------------------------------------------------------------------
def test_multifile_xlsx_and_csv_import_and_pii_masking(tmp_path: Path):
    """Imports both XLSX and CSV files, converts W->kW, normalizes TZ, strips PII/SNs."""
    xlsx_path = tmp_path / "john doe-Detailed Data-20261001.xlsx"
    csv_path = tmp_path / "InverterSN99887766-Detailed Data-20261002.csv"

    df_xlsx = pd.DataFrame(
        {
            "Plant Name": ["John Doe Rooftop"] * 4,
            "Updated Time": [
                "2026-09-10 10:00:00",
                "2026-09-10 10:05:00",
                "2026-09-10 10:10:00",
                "2026-09-10 10:15:00",
            ],
            "Time Zone": ["UTC+05:30"] * 4,
            "Production Power(W)": [2000.0, 2200.0, 2400.0, 2600.0],
        }
    )
    df_xlsx.to_excel(xlsx_path, index=False)

    df_csv = pd.DataFrame(
        {
            "SN": ["SN99887766"] * 3,
            "Device Name": ["Secret Home Inverter"] * 3,
            "System Time": [
                "2026-09-10 04:50:00",  # UTC -> 10:20 IST
                "2026-09-10 04:55:00",  # UTC -> 10:25 IST
                "2026-09-10 05:00:00",  # UTC -> 10:30 IST
            ],
            "Time Zone": ["UTC+00:00"] * 3,
            "Total AC Output Power(W)": [2800.0, 3000.0, 3200.0],
            "Daily Production(Active)(kWh)": [4.1, 4.35, 4.6],
            "Cumulative Production(Active)(kWh)": [100.0, 100.25, 100.5],
        }
    )
    df_csv.to_csv(csv_path, index=False)

    parsed_x, meta_x = read_residential_export_file(xlsx_path, plant_id="HOME_001")
    parsed_c, meta_c = read_residential_export_file(csv_path, plant_id="HOME_001")

    assert meta_x["file_format"] == "xlsx"
    assert meta_c["file_format"] == "csv"
    assert str(parsed_x["timestamp"].dt.tz) == "Asia/Kolkata"
    assert str(parsed_c["timestamp"].dt.tz) == "Asia/Kolkata"
    # Verify UTC 04:50 converted cleanly to 10:20+05:30
    assert parsed_c["timestamp"].iloc[0].hour == 10
    assert parsed_c["timestamp"].iloc[0].minute == 20
    # Verify W -> kW conversion
    assert np.isclose(parsed_x["power_kw"].max(), 2.6)
    assert np.isclose(parsed_c["power_kw"].max(), 3.2)

    # Verify internal filename preserved only internally, while masked source_file_id & public outputs omit PII/SN
    assert meta_x["internal_file_name"] == xlsx_path.name
    public_meta_x = {k: v for k, v in meta_x.items() if k != "internal_file_name"}
    public_meta_c = {k: v for k, v in meta_c.items() if k != "internal_file_name"}
    serialized = json.dumps(public_meta_x) + json.dumps(public_meta_c) + " ".join(parsed_x.columns) + " ".join(parsed_c.columns)
    assert "john doe" not in serialized.lower()
    assert "sn99887766" not in serialized.lower()
    assert "secret home" not in serialized.lower()
    assert "john doe" not in mask_source_filename(xlsx_path, "HOME_001").lower()
    assert "sn99887766" not in mask_source_filename(csv_path, "HOME_001").lower()


# ---------------------------------------------------------------------------
# 2. Duplicate Removal, Overlap Deduplication & Multi-Plant Separation
# ---------------------------------------------------------------------------
def test_overlap_deduplication_and_multi_plant_separation(tmp_path: Path):
    """Verifies overlapping exports deduplicate cleanly and distinct kW plants stay isolated."""
    dir1 = tmp_path / "HOME_001"
    dir2 = tmp_path / "HOME_002"
    dir1.mkdir()
    dir2.mkdir()

    # HOME_001 (5 kW): two overlapping files sharing 10:05 and 10:10
    pd.DataFrame(
        {
            "Plant Name": ["Owner A"] * 3,
            "Updated Time": ["2026-09-01 10:00", "2026-09-01 10:05", "2026-09-01 10:10"],
            "Time Zone": ["UTC+05:30"] * 3,
            "Production Power(W)": [3000.0, 3100.0, 3200.0],
        }
    ).to_excel(dir1 / "part1.xlsx", index=False)

    pd.DataFrame(
        {
            "Plant Name": ["Owner A"] * 3,
            "Updated Time": ["2026-09-01 10:05", "2026-09-01 10:10", "2026-09-01 10:15"],
            "Time Zone": ["UTC+05:30"] * 3,
            "Production Power(W)": [3100.0, 3200.0, 3300.0],
        }
    ).to_excel(dir1 / "part2.xlsx", index=False)

    # HOME_002 (3 kW): completely separate installation with lower rating
    pd.DataFrame(
        {
            "Plant Name": ["Owner B"] * 3,
            "Updated Time": ["2026-09-01 10:00", "2026-09-01 10:05", "2026-09-01 10:10"],
            "Time Zone": ["UTC+05:30"] * 3,
            "Production Power(W)": [1500.0, 1600.0, 1700.0],
        }
    ).to_excel(dir2 / "home2.xlsx", index=False)

    meta_json = tmp_path / "plants.json"
    meta_json.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "installations": [
                    {
                        "plant_id": "HOME_001",
                        "installed_dc_kwp": 5.4,
                        "inverter_ac_kw": 5.0,
                        "latitude": 26.928,
                        "longitude": 80.944,
                        "city": "Lucknow",
                        "timezone": "Asia/Kolkata",
                        "source_directories": [str(dir1)],
                    },
                    {
                        "plant_id": "HOME_002",
                        "installed_dc_kwp": 3.3,
                        "inverter_ac_kw": 3.0,
                        "latitude": 26.900,
                        "longitude": 80.950,
                        "city": "Lucknow",
                        "timezone": "Asia/Kolkata",
                        "source_directories": [str(dir2)],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    portfolio = ingest_residential_portfolio(
        metadata_path=meta_json,
        repo_root=tmp_path,
        save_processed=False,
    )

    assert portfolio["n_active_plants"] == 2
    rep1 = portfolio["plants"]["HOME_001"]["validation_report"]
    rep2 = portfolio["plants"]["HOME_002"]["validation_report"]
    assert rep1["raw_primary_rows"] == 6
    assert rep1["duplicate_timestamps_removed"] == 2
    assert rep1["clean_primary_rows"] == 4
    assert rep2["clean_primary_rows"] == 3

    # Verify plants remain strictly separated with their own power & capacity profiles
    df1 = portfolio["plants"]["HOME_001"]["interval_df"]
    df2 = portfolio["plants"]["HOME_002"]["interval_df"]
    assert set(df1["plant_id"].unique()) == {"HOME_001"}
    assert set(df2["plant_id"].unique()) == {"HOME_002"}
    assert np.isclose(df1["power_kw"].max(), 3.3)
    assert np.isclose(df2["power_kw"].max(), 1.7)
    # Public validation report must never expose raw owner filenames
    assert "owner" not in json.dumps(rep1).lower()


# ---------------------------------------------------------------------------
# 3. Trapezoidal Integration, >10 Min Gap Exclusion & Missing 5m Slots
# ---------------------------------------------------------------------------
def test_trapezoidal_integration_and_gap_classification():
    """Analytically verifies trapezoidal integration, >10m exclusion, and daytime vs nocturnal gaps."""
    tz = "Asia/Kolkata"
    # Day 1: 10:00 (2 kW) -> 10:05 (4 kW) [trusted: 3 kW * 5/60 h = 0.25 kWh]
    #        10:05 -> 10:35 (4 kW) [30m daytime gap -> EXCLUDED, 5 missing 5m slots]
    #        10:35 (4 kW) -> 10:40 (4 kW) [trusted: 4 kW * 5/60 h = 0.333333 kWh]
    # Overnight: 10:40 -> next day 06:00 [nocturnal gap -> EXCLUDED, classified nocturnal]
    # Day 2: 06:00 (1 kW) -> 06:05 (1 kW) [trusted: 1 kW * 5/60 h = 0.083333 kWh]
    ts = pd.to_datetime(
        [
            "2026-09-01 10:00:00",
            "2026-09-01 10:05:00",
            "2026-09-01 10:35:00",
            "2026-09-01 10:40:00",
            "2026-09-02 06:00:00",
            "2026-09-02 06:05:00",
        ]
    ).tz_localize(tz)

    df = pd.DataFrame(
        {
            "plant_id": ["HOME_001"] * len(ts),
            "timestamp": ts,
            "power_kw": [2.0, 4.0, 4.0, 4.0, 1.0, 1.0],
        }
    )

    seg_df, summary = compute_trapezoidal_energy_segments(df, max_trusted_interval_min=10.0)

    expected_trusted = (2.0 + 4.0) / 2.0 * (5.0 / 60.0) + 4.0 * (5.0 / 60.0) + 1.0 * (5.0 / 60.0)
    assert np.isclose(summary["trusted_energy_kwh"], expected_trusted, atol=1e-4)
    assert summary["trusted_segments"] == 3
    assert summary["daytime_communication_gaps"] == 1
    assert summary["nocturnal_standby_gaps"] == 1
    assert summary["excluded_gt_10m_segments"] == 2
    assert summary["missing_5min_intervals_daytime"] == 5
    # Excluded daytime upper bound = 4 kW * 30/60 h = 2.0 kWh, NOT included in trusted_energy_kwh
    assert np.isclose(summary["excluded_daytime_energy_upper_bound_kwh"], 2.0, atol=1e-4)
    assert seg_df.loc[seg_df["gap_category"] == "daytime_communication_gap", "trusted_energy_kwh"].iloc[0] == 0.0


# ---------------------------------------------------------------------------
# 4. Weather Caching, Offline Fallback & Temporal Alignment Semantics
# ---------------------------------------------------------------------------
def test_weather_fetch_caching_and_temporal_alignment(tmp_path: Path):
    """Mocks Open-Meteo archive API, verifies local Parquet cache hit & preceding-hour semantics."""
    hours = pd.date_range("2026-09-01 00:00:00", periods=24, freq="h")
    payload = {
        "latitude": 26.8893,
        "longitude": 80.9202,
        "elevation": 121.0,
        "timezone": "Asia/Kolkata",
        "hourly": {
            "time": [h.strftime("%Y-%m-%dT%H:%M") for h in hours],
            "shortwave_radiation": [float(i * 30) for i in range(24)],
            "direct_radiation": [float(i * 20) for i in range(24)],
            "diffuse_radiation": [float(i * 10) for i in range(24)],
            "temperature_2m": [20.0 + i for i in range(24)],
            "relative_humidity_2m": [60.0] * 24,
            "cloud_cover": [float(i * 2) for i in range(24)],
            "precipitation": [0.0] * 24,
            "sunshine_duration": [3600.0] * 24,
        },
    }

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = payload
    mock_session = MagicMock()
    mock_session.get.return_value = mock_resp

    # First call hits mocked API and writes Parquet cache
    w_df1, w_meta1 = fetch_residential_weather(
        plant_id="HOME_001",
        latitude=26.928,
        longitude=80.944,
        start_date="2026-09-01",
        end_date="2026-09-01",
        cache_dir=tmp_path,
        session=mock_session,
    )
    assert mock_session.get.call_count == 1
    assert w_meta1["loaded_from_cache"] is False
    assert len(w_df1) == 24
    for col in RESIDENTIAL_WEATHER_HOURLY_VARS:
        assert col in w_df1.columns

    # Second call uses cache without calling network
    w_df2, w_meta2 = fetch_residential_weather(
        plant_id="HOME_001",
        latitude=26.928,
        longitude=80.944,
        start_date="2026-09-01",
        end_date="2026-09-01",
        cache_dir=tmp_path,
        session=mock_session,
    )
    assert mock_session.get.call_count == 1
    assert w_meta2["loaded_from_cache"] is True
    assert len(w_df2) == 24

    # Verify alignment semantics: preceding-hour radiation matches H:00; instantaneous temp averages (H-1, H)
    plant = _make_plant("HOME_001", dc_kwp=5.4, ac_kw=5.0, raw_dir=tmp_path)
    ts = pd.to_datetime(["2026-09-01 11:00:00", "2026-09-01 11:05:00", "2026-09-01 11:10:00"]).tz_localize("Asia/Kolkata")
    seg_df, _ = compute_trapezoidal_energy_segments(
        pd.DataFrame({"plant_id": "HOME_001", "timestamp": ts, "power_kw": [2.0, 2.0, 2.0]})
    )
    hourly_gen = aggregate_to_hourly_energy(seg_df, plant)
    aligned = align_hourly_weather_to_generation(hourly_gen, w_df2, latitude=26.928, longitude=80.944)

    # Segments 11:05 & 11:10 belong to preceding-hour bucket ending 12:00
    row_12 = aligned[aligned["hour_end_ts"].dt.hour == 12].iloc[0]
    # shortwave_radiation_wm2 at 12:00 = 12 * 30 = 360.0
    assert np.isclose(row_12["shortwave_radiation_wm2"], 360.0)
    # temperature_2m_c endpoint avg of H=11 (31.0) and H=12 (32.0) = 31.5
    assert np.isclose(row_12["temperature_2m_c"], 31.5)
    # Solar elevation at 11:30 IST in Lucknow Sept 1 must be high (>55 deg)
    elev, _ = compute_solar_position(pd.DatetimeIndex([pd.Timestamp("2026-09-01 11:30:00", tz="Asia/Kolkata")]), 26.928, 80.944)
    assert float(elev[0]) > 55.0


# ---------------------------------------------------------------------------
# 5. Chronological Splitting, Model Metrics & Cross-Plant LOPO Generalization
# ---------------------------------------------------------------------------
def test_chronological_splitting_and_model_metrics():
    """Ensures zero date overlap across Train/Val/Test and exact metric calculations."""
    df = _make_synthetic_aligned_plant_df("HOME_001", ac_kw=5.0, dc_kwp=5.4, n_days=25, seed=7)
    model_df = prepare_residential_modeling_frame(df)
    tr, va, te, split_meta = create_plant_chronological_splits(model_df)

    tr_dates = set(tr["local_date"])
    va_dates = set(va["local_date"])
    te_dates = set(te["local_date"])

    assert tr_dates.isdisjoint(va_dates)
    assert tr_dates.isdisjoint(te_dates)
    assert va_dates.isdisjoint(te_dates)
    assert max(tr_dates) < min(va_dates)
    assert max(va_dates) < min(te_dates)
    assert split_meta["by_plant"]["HOME_001"]["train"]["days"] > 0

    # Exact hand-checked metric verification
    eval_sample = pd.DataFrame(
        {
            "plant_id": ["HOME_001"] * 4,
            "local_date": ["2026-09-01", "2026-09-01", "2026-09-02", "2026-09-02"],
            "installed_dc_kwp": [5.0] * 4,
            "inverter_ac_kw": [5.0] * 4,
            RESIDENTIAL_TARGET: [1.0, 2.0, 3.0, 4.0],
        }
    )
    preds = np.array([1.5, 1.5, 3.5, 3.5])  # errors = [+0.5, -0.5, +0.5, -0.5]
    m = compute_residential_metrics(eval_sample, preds, target_col=RESIDENTIAL_TARGET)
    assert np.isclose(m["mae_kwh"], 0.5)
    assert np.isclose(m["rmse_kwh"], 0.5)
    assert np.isclose(m["mean_bias_kwh"], 0.0)
    assert np.isclose(m["wape_pct"], 20.0)
    assert np.isclose(m["nmae_pct_dc_kwp"], 10.0)
    assert np.isclose(m["nmae_pct_ac_rating"], 10.0)
    assert np.isclose(m["daily_mae_kwh"], 0.0)

    # Full Experiment A benchmark
    exp_a = evaluate_temporal_generalization(model_df, random_state=42)
    assert exp_a["selected_model"] in exp_a["models_evaluated"]
    assert exp_a["test_metrics"][exp_a["selected_model"]]["r2"] > 0.75
    assert "Historical Reanalysis" in exp_a["modeling_label"]
    assert "NOT a Day-Ahead Forecast" in exp_a["modeling_label"]


def test_cross_plant_generalization_honest_states():
    """Verifies Experiment B handles n=1 (awaiting), n=2 (preliminary), n=3 (limited 3-plant LOPO), and zero leakage."""
    from src.residential_ml import RESIDENTIAL_FEATURES

    assert "plant_id" not in RESIDENTIAL_FEATURES

    df1 = _make_synthetic_aligned_plant_df("HOME_001", ac_kw=5.0, dc_kwp=5.0, n_days=15, seed=1)
    df2 = _make_synthetic_aligned_plant_df("HOME_002", ac_kw=3.0, dc_kwp=3.0, n_days=15, seed=2)
    df3 = _make_synthetic_aligned_plant_df("HOME_003", ac_kw=3.0, dc_kwp=3.0, n_days=15, seed=3)

    res1 = evaluate_cross_plant_generalization(prepare_residential_modeling_frame(df1))
    assert res1["status"] == "awaiting_additional_plants"
    assert res1["n_plants"] == 1
    assert res1["folds"] == []

    res2 = evaluate_cross_plant_generalization(
        prepare_residential_modeling_frame(pd.concat([df1, df2], ignore_index=True))
    )
    assert res2["status"] == "completed_preliminary"
    assert res2["is_statistically_limited"] is True
    assert len(res2["folds"]) == 2
    assert "preliminary" in res2["preliminary_warning"].lower()
    for fold in res2["folds"]:
        assert fold["held_out_plant"] not in fold["train_plants"]

    res3 = evaluate_cross_plant_generalization(
        prepare_residential_modeling_frame(pd.concat([df1, df2, df3], ignore_index=True))
    )
    assert res3["status"] == "completed_three_plant_limited"
    assert res3["is_statistically_limited"] is True
    assert "limited sample size" in res3["preliminary_warning"].lower()
    assert len(res3["folds"]) == 3
    # Verify explicit 3-plant experiment ordering: Exp 1 -> HOME_003, Exp 2 -> HOME_002, Exp 3 -> HOME_001
    assert [f["held_out_plant"] for f in res3["folds"]] == ["HOME_003", "HOME_002", "HOME_001"]
    for fold in res3["folds"]:
        assert fold["held_out_plant"] not in fold["train_plants"]
        assert fold["internal_val_selected_model"] in fold["metrics_by_model"]
        assert fold["selected_model_unseen_test_metrics"]["r2"] > 0.70
    # Verify cross-capacity transfer (Exp 3: trained purely on two 3 kWp homes, tested on 5 kWp HOME_001)
    exp3_fold = res3["folds"][2]
    assert exp3_fold["held_out_plant"] == "HOME_001"
    assert exp3_fold["train_capacities_kwp"] == [3.0]
    assert exp3_fold["selected_model_unseen_test_metrics"]["r2"] > 0.75


def test_three_plant_ingestion_unknown_ac_and_source_reconciliation(tmp_path: Path):
    """Tests 3-plant ingestion with unknown inverter AC ratings, 100W vs 10W quantization, and CSV/XLSX overlap."""
    d1, d2, d3 = tmp_path / "home_1", tmp_path / "home_2", tmp_path / "home_3"
    for d in (d1, d2, d3):
        d.mkdir()

    # HOME_001: 100 W quantized XLSX + 10 W detailed CSV with offset seconds (must NOT double-count!)
    pd.DataFrame(
        {
            "Plant Name": ["Private Name 1"] * 4,
            "Updated Time": ["2026-10-20 10:00:00", "2026-10-20 10:05:00", "2026-10-20 10:10:00", "2026-10-20 10:15:00"],
            "Time Zone": ["UTC+05:30"] * 4,
            "Production Power(W)": [2000.0, 2100.0, 2200.0, 2300.0],
        }
    ).to_excel(d1 / "private_owner_oct.xlsx", index=False)

    pd.DataFrame(
        {
            "SN": ["SECRET_SN_123"] * 4,
            "Updated Time": ["2026-10-20 10:01:02", "2026-10-20 10:06:07", "2026-10-20 10:11:12", "2026-10-20 10:16:17"],
            "Total AC Output Power(W)": [2020.0, 2130.0, 2240.0, 2310.0],
            "Daily Production (Active)(kWh)": [3.10, 3.28, 3.46, 3.65],
            "Cumulative Production (Active)(kWh)": [500.0, 500.18, 500.36, 500.55],
        }
    ).to_csv(d1 / "InverterSECRET_SN_123.csv", index=False)

    # HOME_002 & HOME_003: 10 W resolution, unknown inverter AC rating
    pd.DataFrame(
        {
            "Plant Name": ["Private Name 2"] * 4,
            "Updated Time": ["2026-10-20 10:00:00", "2026-10-20 10:05:00", "2026-10-20 10:10:00", "2026-10-20 10:15:00"],
            "Time Zone": ["UTC+05:30"] * 4,
            "Production Power(W)": [1210.0, 1240.0, 1270.0, 1300.0],
        }
    ).to_excel(d2 / "owner2_oct.xlsx", index=False)

    pd.DataFrame(
        {
            "Plant Name": ["Private Name 3"] * 4,
            "Updated Time": ["2026-10-20 10:00:00", "2026-10-20 10:05:00", "2026-10-20 10:10:00", "2026-10-20 10:15:00"],
            "Time Zone": ["UTC+05:30"] * 4,
            "Production Power(W)": [1150.0, 1180.0, 1220.0, 1260.0],
            "Consumption Power(W)": [400.0] * 4,
        }
    ).to_excel(d3 / "owner3_oct.xlsx", index=False)

    meta_json = tmp_path / "plants.json"
    meta_json.write_text(
        json.dumps(
            {
                "schema_version": "1.1",
                "installations": [
                    {
                        "plant_id": "HOME_001",
                        "installed_dc_kwp": 5.0,
                        "inverter_ac_kw": 5.0,
                        "latitude": 26.928,
                        "longitude": 80.944,
                        "city": "Lucknow",
                        "source_directories": [str(d1)],
                    },
                    {
                        "plant_id": "HOME_002",
                        "installed_dc_kwp": 3.0,
                        "inverter_ac_kw": None,
                        "latitude": 26.843122,
                        "longitude": 80.923919,
                        "city": "Lucknow",
                        "source_directories": [str(d2)],
                    },
                    {
                        "plant_id": "HOME_003",
                        "installed_dc_kwp": 3.0,
                        "inverter_ac_kw": None,
                        "latitude": 26.843122,
                        "longitude": 80.923919,
                        "coordinate_source_type": "representative_shared_grid_point",
                        "city": "Lucknow",
                        "source_directories": [str(d3)],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    port = ingest_residential_portfolio(metadata_path=meta_json, repo_root=tmp_path, save_processed=False)
    assert port["n_active_plants"] == 3

    r1 = port["plants"]["HOME_001"]["validation_report"]
    r2 = port["plants"]["HOME_002"]["validation_report"]
    r3 = port["plants"]["HOME_003"]["validation_report"]

    # HOME_001 primary must contain ONLY 4 XLSX rows (CSV kept strictly as reconciliation reference, zero double-counting)
    assert r1["clean_primary_rows"] == 4
    assert r1["quantisation_audit"]["pct_nonzero_multiples_of_100w"] == 100.0
    assert r1["counter_reconciliation"]["available"] is True
    assert r1["counter_reconciliation"]["timestamp_overlap_comparison"]["nearest_5min_matches"] == 4

    # HOME_002 & HOME_003 keep unknown inverter AC rating as None & detect 10 W quantization
    assert r2["inverter_ac_kw"] is None
    assert r3["inverter_ac_kw"] is None
    assert r2["quantisation_audit"]["pct_nonzero_multiples_of_10w"] == 100.0
    assert r2["quantisation_audit"]["pct_nonzero_multiples_of_100w"] < 50.0

    # Verify canonical capacity-normalised columns
    iv2 = port["plants"]["HOME_002"]["interval_df"]
    assert "observed_ac_power_kw" in iv2.columns
    assert "installed_capacity_kwp" in iv2.columns
    assert "power_density_kw_per_kwp" in iv2.columns
    assert "estimated_interval_energy_kwh" in iv2.columns
    assert np.isclose(iv2["power_density_kw_per_kwp"].max(), 1.3 / 3.0)

    # Zero PII leakage across public validation reports
    pub_dump = json.dumps([r1, r2, r3]).lower()
    for secret in ("private name", "secret_sn_123", "private_owner", "owner2_oct", "owner3_oct"):
        assert secret not in pub_dump


def test_month_aligned_chronological_split_and_representative_weather_tag(tmp_path: Path):
    """Verifies month-aligned chronological splitting across >=3 months and HOME_003 representative weather metadata."""
    # Build 100-day dataset spanning 4 months (June, July, Aug, Sept)
    df = _make_synthetic_aligned_plant_df("HOME_003", ac_kw=np.nan, dc_kwp=3.0, n_days=100, seed=19)
    # Shift dates to start 2026-06-01
    shift = pd.Timestamp("2026-06-01", tz="Asia/Kolkata") - df["hour_end_ts"].min().normalize()
    df["hour_end_ts"] = df["hour_end_ts"] + shift
    df["local_date"] = df["hour_end_ts"].dt.strftime("%Y-%m-%d")
    model_df = prepare_residential_modeling_frame(df)

    tr, va, te, meta = create_plant_chronological_splits(model_df, prefer_monthly=True)
    assert "month_aligned" in meta["by_plant"]["HOME_003"]["split_scheme"]
    assert set(tr["local_date"]).isdisjoint(set(va["local_date"]))
    assert set(va["local_date"]).isdisjoint(set(te["local_date"]))
    assert max(tr["local_date"]) < min(va["local_date"]) < max(va["local_date"]) < min(te["local_date"])

    # Verify representative weather grid flag in fetch_residential_weather
    hours = pd.date_range("2026-09-01 00:00:00", periods=24, freq="h")
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "latitude": 26.8190,
        "longitude": 80.9302,
        "elevation": 127.0,
        "timezone": "Asia/Kolkata",
        "hourly": {
            "time": [h.strftime("%Y-%m-%dT%H:%M") for h in hours],
            **{v: [0.0] * 24 for v in RESIDENTIAL_WEATHER_HOURLY_VARS},
        },
    }
    mock_session = MagicMock()
    mock_session.get.return_value = mock_resp
    _, wmeta = fetch_residential_weather(
        plant_id="HOME_003",
        latitude=26.843122,
        longitude=80.923919,
        start_date="2026-09-01",
        end_date="2026-09-01",
        cache_dir=tmp_path,
        session=mock_session,
        coordinate_source_type="representative_shared_grid_point",
        location_note="Shared with HOME_002",
    )
    assert wmeta["is_representative_shared_point"] is True
    assert wmeta["coordinate_source_type"] == "representative_shared_grid_point"


def test_lopo_counterfactual_zero_held_out_leakage():
    """Perturbing held-out plant targets 999x+500 must produce identical LOPO predictions and model selection."""
    df1 = _make_synthetic_aligned_plant_df("HOME_001", ac_kw=5.0, dc_kwp=5.0, n_days=15, seed=11)
    df2 = _make_synthetic_aligned_plant_df("HOME_002", ac_kw=3.0, dc_kwp=3.0, n_days=15, seed=22)
    df3 = _make_synthetic_aligned_plant_df("HOME_003", ac_kw=3.0, dc_kwp=3.0, n_days=15, seed=33)
    mdf = prepare_residential_modeling_frame(pd.concat([df1, df2, df3], ignore_index=True))

    base = evaluate_cross_plant_generalization(mdf, random_state=42)
    base_preds = base["lopo_predictions_df"]

    for held_out in ("HOME_003", "HOME_002", "HOME_001"):
        adv_df = mdf.copy()
        adv_df.loc[adv_df["plant_id"] == held_out, RESIDENTIAL_TARGET] = (
            adv_df.loc[adv_df["plant_id"] == held_out, RESIDENTIAL_TARGET] * 999.0 + 500.0
        )
        adv = evaluate_cross_plant_generalization(adv_df, random_state=42)
        p0 = base_preds[base_preds["plant_id"] == held_out]["pred"].to_numpy()
        p1 = adv["lopo_predictions_df"][adv["lopo_predictions_df"]["plant_id"] == held_out]["pred"].to_numpy()
        assert np.allclose(p0, p1, atol=1e-12)
        sel0 = [f for f in base["folds"] if f["held_out_plant"] == held_out][0]["internal_val_selected_model"]
        sel1 = [f for f in adv["folds"] if f["held_out_plant"] == held_out][0]["internal_val_selected_model"]
        assert sel0 == sel1


def test_real_summary_event_partition_sums_exactly_if_present():
    """Verifies saved three-plant residential JSON report sums mutually exclusive plant-days exactly to 533."""
    summary_path = Path("reports/residential_intelligence_summary.json")
    if not summary_path.exists():
        return
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    pe = summary.get("portfolio_event_investigation", {})
    if not pe or "all_plant_days_classification_counts" not in pe:
        return
    all_c = pe["all_plant_days_classification_counts"]
    total = pe["total_plant_days_audited"]
    assert sum(all_c.values()) == total
    assert pe["normal_unflagged_plant_days"] + pe["total_flagged_day_events"] == total
    assert sum(pe["category_counts"].values()) == pe["total_flagged_day_events"]


def test_dashboard_artifacts_graceful_fallback(tmp_path: Path):
    """Dashboard artifact loader degrades safely when local processed files do not exist."""
    missing = load_residential_portfolio_artifacts(
        summary_path=tmp_path / "does_not_exist.json",
        processed_dir=tmp_path,
    )
    assert missing["is_available"] is False
