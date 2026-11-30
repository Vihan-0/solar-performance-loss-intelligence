"""
Showcase Upgrade Quality Control Tests
Project: Adaptive Solar Performance & Loss Intelligence

Covers:
1. Permutation feature importance reproducibility & validation-set isolation.
2. Diagnostic metric & residual-distribution calculations + split integrity checks.
3. Synthetic injection correctness on canonical AC_POWER_KW.
4. Strict immutability (no mutation of original historical dataframe).
5. Persistence threshold behavior (<45m suppressed, >=45m triggered).
6. Gap-reset behavior (missing intervals reset streak; no cross-gap bridging).
7. Zero-power and nighttime edge cases.
8. Detection-delay calculations (cumulative delay & timestamp lag).
9. Detector ablation consistency & dashboard showcase artifact loaders.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.ablation import count_persistent_episodes, run_detector_ablation_study
from src.dashboard_data import (
    load_showcase_artifacts,
    prepare_evaluation_datasets,
    simulate_synthetic_event,
)
from src.detect import apply_persistence_filter, calculate_residuals
from src.diagnostics import (
    compute_residual_distribution_stats,
    verify_timestamp_split_integrity,
)
from src.explainability import compute_permutation_feature_importance
from src.loss import compute_interval_shortfall
from src.synthetic_benchmark import (
    compute_detection_delay,
    evaluate_single_injected_event,
    find_valid_injection_windows,
    run_synthetic_benchmark_suite,
)
from src.train import create_chronological_splits, evaluate_predictions


@pytest.fixture(scope="module")
def eval_bundle():
    return prepare_evaluation_datasets()


# -----------------------------------------------------------------------------
# 1. Feature Importance Reproducibility
# -----------------------------------------------------------------------------
def test_feature_importance_reproducibility(eval_bundle):
    pipeline = eval_bundle["pipeline"]
    val_df = eval_bundle["val_df"]
    features = eval_bundle["features"]

    res1 = compute_permutation_feature_importance(
        pipeline=pipeline,
        val_df=val_df,
        features=features,
        target_col="AC_POWER_KW",
        n_repeats=3,
        random_state=42,
        max_samples=1000,
    )
    res2 = compute_permutation_feature_importance(
        pipeline=pipeline,
        val_df=val_df,
        features=features,
        target_col="AC_POWER_KW",
        n_repeats=3,
        random_state=42,
        max_samples=1000,
    )

    assert res1["partition"] == "validation"
    assert res1["baseline_val_mae_kw"] == res2["baseline_val_mae_kw"]
    assert res1["ranked_features"] == res2["ranked_features"]
    assert len(res1["ranked_features"]) == len(features)
    assert res1["ranked_features"][0]["feature"] == "IRRADIATION"
    assert res1["ranked_features"][0]["mae_increase_kw"] > 0.15
    assert "not physical causation" in res1["methodology_note"].lower() or "causal" in res1["methodology_note"].lower()


# -----------------------------------------------------------------------------
# 2. Diagnostic Metric Calculations & Split Integrity
# -----------------------------------------------------------------------------
def test_diagnostic_metrics_and_residual_stats():
    y_true = pd.Series([0.2, 0.5, 0.8, 1.0])
    y_pred = np.array([0.25, 0.45, 1.0, 1.1])  # residuals = [+0.05, -0.05, +0.20, +0.10]

    m = evaluate_predictions(y_true, y_pred)
    expected_mae = (0.05 + 0.05 + 0.20 + 0.10) / 4.0  # 0.10
    expected_rmse = np.sqrt((0.05**2 + 0.05**2 + 0.20**2 + 0.10**2) / 4.0)
    expected_wape = (0.40 / 2.50) * 100.0  # 16.0%

    assert np.isclose(m["mae"], expected_mae, atol=1e-4)
    assert np.isclose(m["rmse"], expected_rmse, atol=1e-4)
    assert np.isclose(m["wape_pct"], expected_wape, atol=1e-3)
    assert np.isclose(m["mean_residual"], 0.075, atol=1e-4)

    rstats = compute_residual_distribution_stats(y_true, y_pred)
    assert rstats["sample_size"] == 4
    assert np.isclose(rstats["mean_bias_kw"], 0.075, atol=1e-5)
    assert np.isclose(rstats["pct_within_50w"], 50.0, atol=1e-2)
    assert np.isclose(rstats["pct_within_100w"], 75.0, atol=1e-2)


def test_split_integrity_catches_timestamp_leakage():
    ts = pd.date_range("2020-06-01 08:00:00", periods=10, freq="15min")
    df = pd.DataFrame(
        {
            "TIMESTAMP": np.repeat(ts, 2),
            "PLANT_ID": [4135001, 4136001] * 10,
            "AC_POWER_KW": 0.5,
        }
    )
    tr, va, te, _ = create_chronological_splits(df, train_ratio=0.6, val_ratio=0.2, test_ratio=0.2)
    audit_clean = verify_timestamp_split_integrity(df, tr, va, te)
    assert audit_clean["passed"] is True

    # Leak 1 row from val into train -> must fail integrity audit
    tr_bad = pd.concat([tr, va.iloc[[0]]], ignore_index=True)
    va_bad = va.iloc[1:].copy()
    audit_bad = verify_timestamp_split_integrity(df, tr_bad, va_bad, te)
    assert audit_bad["passed"] is False
    assert audit_bad["train_val_timestamp_overlap"] == 1


# -----------------------------------------------------------------------------
# 3 & 4. Synthetic Injection Correctness & No Mutation of Original Data
# -----------------------------------------------------------------------------
def test_synthetic_injection_correctness_and_no_mutation(eval_bundle):
    test_df = eval_bundle["test_df"]
    orig_snapshot = test_df[["TIMESTAMP", "PLANT_ID", "SOURCE_KEY", "AC_POWER_KW", "AC_POWER", "is_persistent_anomaly"]].copy(deep=True)

    plant_id = 4135001
    source_key = "adLQvlD726eNBSB"
    p1_df = test_df[test_df["PLANT_ID"] == plant_id].copy()
    inv_df = p1_df[p1_df["SOURCE_KEY"] == source_key]
    starts = find_valid_injection_windows(inv_df, duration_intervals=4, min_irradiation=0.5)
    assert len(starts) > 0
    start_ts = starts[0]

    # Single-event simulation via dashboard helper
    sim_res = simulate_synthetic_event(
        test_df=test_df,
        plant_id=plant_id,
        source_key=source_key,
        start_time=start_ts,
        duration_intervals=4,
        reduction_pct=60.0,
        val_thresholds_model=eval_bundle["val_thresholds_model"],
        val_thresholds_cohort=eval_bundle["val_thresholds_cohort"],
        capacities=eval_bundle["capacities"],
        pipeline=eval_bundle["pipeline"],
        features=eval_bundle["features"],
    )

    # Verify canonical AC_POWER_KW was reduced by exactly 60% inside injected window
    orig_win = inv_df[inv_df["TIMESTAMP"].isin(sim_res["target_timestamps"])].sort_values("TIMESTAMP")
    sim_win = sim_res["timeline"][sim_res["timeline"]["TIMESTAMP"].isin(sim_res["target_timestamps"])].sort_values("TIMESTAMP")
    assert np.allclose(sim_win["AC_POWER_KW"].values, orig_win["AC_POWER_KW"].values * 0.40, rtol=1e-6)
    assert np.allclose(sim_win["AC_POWER"].values, sim_win["AC_POWER_KW"].values * 1000.0, rtol=1e-6)
    assert sim_res["event_detected"] is True
    assert sim_res["detection_delay_minutes"] == 45.0

    # Verify benchmark runner agrees identically with dashboard helper
    bench_ev = evaluate_single_injected_event(
        plant_df=p1_df,
        plant_id=plant_id,
        source_key=source_key,
        start_time=start_ts,
        duration_intervals=4,
        reduction_pct=60.0,
        val_thresholds_model=eval_bundle["val_thresholds_model"],
        val_thresholds_cohort=eval_bundle["val_thresholds_cohort"],
        capacities=eval_bundle["capacities"],
        pipeline=eval_bundle["pipeline"],
        features=eval_bundle["features"],
        detector_mode="combined",
    )
    assert bench_ev["event_detected"] == sim_res["event_detected"]
    assert bench_ev["persistent_intervals_flagged"] == sim_res["persistent_intervals_flagged"]
    assert bench_ev["detection_delay_minutes"] == sim_res["detection_delay_minutes"]

    # Verify ZERO mutation on original test_df
    pd.testing.assert_frame_equal(
        test_df[["TIMESTAMP", "PLANT_ID", "SOURCE_KEY", "AC_POWER_KW", "AC_POWER", "is_persistent_anomaly"]],
        orig_snapshot,
    )


def test_benchmark_suite_no_mutation_and_reproducible(eval_bundle):
    test_df = eval_bundle["test_df"]
    orig_power = test_df["AC_POWER_KW"].copy(deep=True)

    ev1, sum1 = run_synthetic_benchmark_suite(
        test_df=test_df,
        val_thresholds_model=eval_bundle["val_thresholds_model"],
        val_thresholds_cohort=eval_bundle["val_thresholds_cohort"],
        capacities=eval_bundle["capacities"],
        pipeline=eval_bundle["pipeline"],
        features=eval_bundle["features"],
        severities_pct=(40, 80),
        durations_min=(15, 45),
        events_per_inverter_per_cell=1,
        inverters_per_plant=1,
        random_state=42,
    )
    ev2, sum2 = run_synthetic_benchmark_suite(
        test_df=test_df,
        val_thresholds_model=eval_bundle["val_thresholds_model"],
        val_thresholds_cohort=eval_bundle["val_thresholds_cohort"],
        capacities=eval_bundle["capacities"],
        pipeline=eval_bundle["pipeline"],
        features=eval_bundle["features"],
        severities_pct=(40, 80),
        durations_min=(15, 45),
        events_per_inverter_per_cell=1,
        inverters_per_plant=1,
        random_state=42,
    )

    pd.testing.assert_series_equal(test_df["AC_POWER_KW"], orig_power)
    pd.testing.assert_frame_equal(ev1, ev2)
    assert sum1["overall_synthetic_summary"] == sum2["overall_synthetic_summary"]
    assert sum1["overall_synthetic_summary"]["transient_suppression_rate_pct"] == 100.0


# -----------------------------------------------------------------------------
# 5 & 6. Persistence Threshold & Gap-Reset Edge Cases
# -----------------------------------------------------------------------------
def test_persistence_threshold_exact_boundary_and_gap_reset():
    # Exact 2 intervals -> suppressed; Exact 3 intervals -> triggered
    ts_contig = pd.date_range("2020-06-15 10:00:00", periods=7, freq="15min")
    df_p = pd.DataFrame(
        {
            "TIMESTAMP": ts_contig,
            "PLANT_ID": 4135001,
            "SOURCE_KEY": "INV_BOUNDARY",
            "cand": [True, True, False, True, True, True, False],
        }
    )
    pers = apply_persistence_filter(df_p, "cand", min_consecutive=3, max_interval_minutes=15.0)
    assert list(pers) == [False, False, False, True, True, True, False]

    # Gap reset: 2 pre-gap + 30m gap + 3 post-gap -> pre-gap suppressed, post-gap triggered
    ts_gap = [
        pd.Timestamp("2020-06-15 10:00:00"),
        pd.Timestamp("2020-06-15 10:15:00"),
        # 10:30 missing -> 30 min jump
        pd.Timestamp("2020-06-15 10:45:00"),
        pd.Timestamp("2020-06-15 11:00:00"),
        pd.Timestamp("2020-06-15 11:15:00"),
    ]
    df_g = pd.DataFrame(
        {
            "TIMESTAMP": ts_gap,
            "PLANT_ID": 4135001,
            "SOURCE_KEY": "INV_GAP_RESET",
            "cand": [True, True, True, True, True],
        }
    )
    pers_g = apply_persistence_filter(df_g, "cand", min_consecutive=3, max_interval_minutes=15.0)
    assert list(pers_g) == [False, False, True, True, True]
    assert count_persistent_episodes(df_g.assign(pers=pers_g), "pers") == 1


# -----------------------------------------------------------------------------
# 7. Zero-Power and Nighttime Edge Cases
# -----------------------------------------------------------------------------
def test_zero_power_and_nighttime_edge_cases():
    # Nighttime rows must NEVER be selected as valid synthetic injection windows
    ts = pd.date_range("2020-06-15 02:00:00", periods=6, freq="15min")
    night_df = pd.DataFrame(
        {
            "TIMESTAMP": ts,
            "PLANT_ID": 4135001,
            "SOURCE_KEY": "INV_NIGHT",
            "IRRADIATION": [0.0] * 6,
            "AC_POWER_KW": [0.0] * 6,
            "is_daylight": [False] * 6,
            "is_persistent_anomaly": [False] * 6,
            "cand_combined": [False] * 6,
        }
    )
    assert find_valid_injection_windows(night_df, duration_intervals=3) == []

    # Nighttime shortfall strictly 0 even with positive expected power
    sf = compute_interval_shortfall(
        actual=pd.Series([0.0, 0.0]),
        expected=pd.Series([0.8, 0.0]),
        is_daylight=pd.Series([False, False]),
    )
    assert (sf == 0.0).all()

    # Near-zero expected power (< 0.050 kW) guards relative residual to NaN
    res, rel = calculate_residuals(
        actual=pd.Series([0.0, 0.0]),
        expected=pd.Series([0.02, 0.50]),
        min_expected_power=0.050,
    )
    assert np.isnan(rel.iloc[0])
    assert np.isclose(rel.iloc[1], 1.0)
    assert np.isclose(res.iloc[1], 0.50)


# -----------------------------------------------------------------------------
# 8. Detection-Delay Calculations
# -----------------------------------------------------------------------------
def test_detection_delay_calculations():
    # Immediate trigger on 3rd interval -> 45m cumulative delay, 30m timestamp lag
    d1 = compute_detection_delay([True, True, True, True], [True, True, True, True], min_consecutive=3)
    assert d1["detected"] is True
    assert d1["first_trigger_offset_intervals"] == 2
    assert d1["detection_delay_minutes"] == 45.0
    assert d1["trigger_timestamp_lag_minutes"] == 30.0

    # Delayed trigger: first interval missed, next 3 exceed -> 60m cumulative delay, 45m lag
    d2 = compute_detection_delay([False, True, True, True], [False, True, True, True], min_consecutive=3)
    assert d2["detected"] is True
    assert d2["first_trigger_offset_intervals"] == 3
    assert d2["detection_delay_minutes"] == 60.0
    assert d2["trigger_timestamp_lag_minutes"] == 45.0

    # Suppressed event (broken streak: 2 + 0 + 2) -> not detected, delay is None
    d3 = compute_detection_delay([True, True, False, True, True], [False] * 5, min_consecutive=3)
    assert d3["detected"] is False
    assert d3["detection_delay_minutes"] is None
    assert d3["trigger_timestamp_lag_minutes"] is None


# -----------------------------------------------------------------------------
# 9. Showcase Artifacts & Ablation Consistency
# -----------------------------------------------------------------------------
def test_showcase_artifacts_loaded_and_consistent():
    arts = load_showcase_artifacts()
    for key in ("explainability", "diagnostics", "synthetic_benchmark", "ablation"):
        assert key in arts and len(arts[key]) > 0, f"Showcase artifact '{key}' missing or empty."

    assert arts["diagnostics"]["split_integrity_audit"]["passed"] is True
    assert arts["diagnostics"]["selected_model"] == "Random Forest"
    assert len(arts["diagnostics"]["models_evaluated"]) == 4

    hist_ab = arts["ablation"]["historical_test_ablation"]
    assert (
        hist_ab["C_combined"]["persistent_alert_intervals"]
        >= hist_ab["A_ml_only"]["persistent_alert_intervals"]
    )
    assert (
        hist_ab["C_combined"]["persistent_alert_intervals"]
        >= hist_ab["B_cohort_only"]["persistent_alert_intervals"]
    )
