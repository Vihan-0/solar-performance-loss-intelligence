"""
Priority 3: Robust Synthetic Anomaly Benchmark Module
Project: Adaptive Solar Performance & Loss Intelligence

Evaluates the actual dual-baseline + persistence anomaly detection pipeline
across a controlled grid of power reductions (20%, 40%, 60%, 80%) and durations
(15, 30, 45, 60, 90 minutes) on isolated in-memory copies of held-out test data.

Methodological Safeguards:
- Original historical data is NEVER modified or overwritten.
- Reductions are injected strictly into canonical `AC_POWER_KW` (with raw
  `AC_POWER` synced for consistency) over contiguous, gap-free daytime windows.
- The actual detection pipeline (ML baseline, recomputed peer-cohort baseline,
  validation-calibrated thresholds, and >= 3 consecutive interval persistence
  filter with gap reset) is executed per event.
- Unmodified historical alert frequencies are reported explicitly as candidate
  alert frequencies — NEVER as false-positive rates (ground-truth fault labels
  do not exist).
- Synthetic detection rates are labeled as synthetic benchmark results, NOT
  real-world fault-detection accuracy.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd

from src.detect import (
    IRRADIANCE_BINS,
    IRRADIANCE_LABELS,
    apply_persistence_filter,
    calculate_residuals,
    compute_cohort_expected_power,
    compute_model_expected_power,
)

DEFAULT_SEVERITIES_PCT: Tuple[int, ...] = (20, 40, 60, 80)
DEFAULT_DURATIONS_MIN: Tuple[int, ...] = (15, 30, 45, 60, 90)


def compute_detection_delay(
    candidate_flags: Sequence[bool],
    persistent_flags: Sequence[bool],
    min_consecutive: int = 3,
    interval_minutes: int = 15,
) -> Dict[str, Optional[float]]:
    """
    Computes online detection delay for an injected contiguous window.

    Because `apply_persistence_filter` retroactively marks all intervals in a
    confirmed streak (for energy shortfall accounting), real-time alert firing
    occurs on the interval where the consecutive candidate count first reaches
    `min_consecutive`.

    Returns
    -------
    Dict with:
    - detected: bool (whether any interval in window was persistently flagged)
    - first_trigger_offset_intervals: 0-based index in window when alert fires
    - detection_delay_minutes: (offset + 1) * interval_minutes
      (cumulative exposure duration until alert fires; theoretical floor = 45.0 min
      for min_consecutive=3 at 15-min sampling)
    - trigger_timestamp_lag_minutes: offset * interval_minutes
      (timestamp delta t_trigger - t_onset; theoretical floor = 30.0 min)
    """
    cand = [bool(c) for c in candidate_flags]
    pers = [bool(p) for p in persistent_flags]

    if not any(pers):
        return {
            "detected": False,
            "first_trigger_offset_intervals": None,
            "detection_delay_minutes": None,
            "trigger_timestamp_lag_minutes": None,
        }

    streak = 0
    trigger_offset: Optional[int] = None
    for idx, is_c in enumerate(cand):
        if is_c:
            streak += 1
            if streak >= min_consecutive:
                trigger_offset = idx
                break
        else:
            streak = 0

    # Edge case: if an alert was already active entering the window (e.g. boundary streak)
    if trigger_offset is None:
        first_pers = next(i for i, p in enumerate(pers) if p)
        trigger_offset = first_pers

    return {
        "detected": True,
        "first_trigger_offset_intervals": int(trigger_offset),
        "detection_delay_minutes": float((trigger_offset + 1) * interval_minutes),
        "trigger_timestamp_lag_minutes": float(trigger_offset * interval_minutes),
    }


def select_representative_inverters(
    test_df: pd.DataFrame,
    per_plant: int = 2,
) -> List[Tuple[int, str]]:
    """
    Deterministically selects representative inverters from each plant that have
    sufficient healthy daytime test windows (lowest unmodified persistent alert
    count, tie-broken alphabetically by SOURCE_KEY).
    """
    selected: List[Tuple[int, str]] = []
    for plant_id in sorted(test_df["PLANT_ID"].astype(int).unique()):
        p_df = test_df[test_df["PLANT_ID"].astype(int) == plant_id]
        stats = (
            p_df.groupby("SOURCE_KEY", observed=True)
            .agg(
                pers_count=("is_persistent_anomaly", "sum"),
                total_rows=("AC_POWER_KW", "count"),
                mean_power=("AC_POWER_KW", "mean"),
            )
            .reset_index()
        )
        stats["SOURCE_KEY"] = stats["SOURCE_KEY"].astype(str)
        stats = stats.sort_values(
            ["pers_count", "mean_power", "SOURCE_KEY"],
            ascending=[True, False, True],
        )
        for key in stats["SOURCE_KEY"].head(per_plant).tolist():
            selected.append((int(plant_id), str(key)))
    return selected


def find_valid_injection_windows(
    inv_df: pd.DataFrame,
    duration_intervals: int,
    min_irradiation: float = 0.30,
    min_actual_power_kw: float = 0.20,
    buffer_intervals: int = 2,
) -> List[pd.Timestamp]:
    """
    Finds all valid start timestamps for a contiguous, gap-free daytime window
    of length `duration_intervals` where:
    - Every interval in the window is strictly consecutive (delta_t == 15 min)
    - Every interval is active daylight (is_daylight == True, IRRADIATION >= min_irradiation,
      and unmodified AC_POWER_KW >= min_actual_power_kw)
    - Neither the window nor its immediate +/- `buffer_intervals` neighbors have
      a pre-existing unmodified persistent anomaly or candidate exceedance, so
      injected detections are cleanly isolated from historical baseline events.
    """
    sub = inv_df.sort_values("TIMESTAMP").reset_index(drop=True)
    n = len(sub)
    if n < duration_intervals:
        return []

    ts = sub["TIMESTAMP"].values
    irr = sub["IRRADIATION"].astype(float).values
    pwr = sub["AC_POWER_KW"].astype(float).values
    daylight = sub["is_daylight"].astype(bool).values if "is_daylight" in sub.columns else (irr > 0)
    unmod_pers = (
        sub["is_persistent_anomaly"].astype(bool).values
        if "is_persistent_anomaly" in sub.columns
        else np.zeros(n, dtype=bool)
    )
    unmod_cand = (
        sub["cand_combined"].astype(bool).values
        if "cand_combined" in sub.columns
        else np.zeros(n, dtype=bool)
    )

    valid_starts: List[pd.Timestamp] = []
    for i in range(0, n - duration_intervals + 1):
        j = i + duration_intervals

        # Contiguous 15-minute spacing check (zero gaps inside window)
        if duration_intervals > 1:
            diffs_min = np.diff(ts[i:j]) / np.timedelta64(1, "m")
            if not np.all(np.isclose(diffs_min, 15.0, atol=1e-3)):
                continue

        # Active daytime power and irradiance check
        if not np.all(daylight[i:j]):
            continue
        if not np.all(irr[i:j] >= min_irradiation):
            continue
        if not np.all(pwr[i:j] >= min_actual_power_kw):
            continue

        # Clean baseline check (window + buffer has no pre-existing anomalies)
        b_start = max(0, i - buffer_intervals)
        b_end = min(n, j + buffer_intervals)
        if np.any(unmod_pers[b_start:b_end]) or np.any(unmod_cand[b_start:b_end]):
            continue

        valid_starts.append(pd.Timestamp(ts[i]))

    return valid_starts


def _sample_non_overlapping_starts(
    candidate_starts: List[pd.Timestamp],
    duration_intervals: int,
    n_samples: int,
    rng: np.random.Generator,
) -> List[pd.Timestamp]:
    """Deterministically samples up to `n_samples` non-overlapping start windows."""
    if not candidate_starts:
        return []
    order = rng.permutation(len(candidate_starts))
    min_sep = pd.Timedelta(minutes=15 * (duration_intervals + 2))
    chosen: List[pd.Timestamp] = []
    for idx in order:
        ts = candidate_starts[int(idx)]
        if all(abs(ts - prev) >= min_sep for prev in chosen):
            chosen.append(ts)
            if len(chosen) >= n_samples:
                break
    return sorted(chosen)


def evaluate_single_injected_event(
    plant_df: pd.DataFrame,
    plant_id: int,
    source_key: str,
    start_time: pd.Timestamp,
    duration_intervals: int,
    reduction_pct: float,
    val_thresholds_model: Dict[Tuple[int, str], float],
    val_thresholds_cohort: Dict[Tuple[int, str], float],
    capacities: Dict[Tuple[int, str], float],
    pipeline: Any = None,
    features: Optional[List[str]] = None,
    detector_mode: str = "combined",
    min_consecutive: int = 3,
    precomputed_expected_model: Optional[pd.Series] = None,
) -> Dict[str, Any]:
    """
    Injects a controlled reduction into canonical `AC_POWER_KW` on an isolated
    in-memory copy of `plant_df` and runs the actual detection pipeline.

    Parameters
    ----------
    detector_mode : str, default='combined'
        One of 'combined' (ML OR Cohort + persistence), 'ml_only' (ML + persistence),
        or 'cohort_only' (Peer Cohort + persistence).
    """
    if detector_mode not in ("combined", "ml_only", "cohort_only"):
        raise ValueError(f"Unsupported detector_mode: {detector_mode}")

    sim_df = plant_df.copy(deep=True)
    target_timestamps = pd.date_range(start=start_time, periods=duration_intervals, freq="15min")

    inv_mask = (sim_df["PLANT_ID"].astype(int) == int(plant_id)) & (
        sim_df["SOURCE_KEY"].astype(str) == str(source_key)
    )
    inj_mask = inv_mask & sim_df["TIMESTAMP"].isin(target_timestamps)

    if int(inj_mask.sum()) != duration_intervals:
        raise ValueError(
            f"Expected {duration_intervals} contiguous intervals starting at {start_time} "
            f"for Plant {plant_id} / {source_key}, found {int(inj_mask.sum())}."
        )

    pre_inj_power = sim_df.loc[inj_mask, "AC_POWER_KW"].astype(float).copy()
    factor = 1.0 - (float(reduction_pct) / 100.0)
    sim_df.loc[inj_mask, "AC_POWER_KW"] = np.maximum(0.0, pre_inj_power * factor)
    if "AC_POWER" in sim_df.columns:
        sim_df.loc[inj_mask, "AC_POWER"] = sim_df.loc[inj_mask, "AC_POWER_KW"] * 1000.0

    # Expected power: ML baseline depends strictly on exogenous features (never AC_POWER_KW)
    if precomputed_expected_model is not None:
        sim_df["expected_model"] = precomputed_expected_model.loc[sim_df.index].values
    else:
        if pipeline is None or features is None:
            raise ValueError("Provide either precomputed_expected_model or (pipeline, features).")
        sim_df["expected_model"] = compute_model_expected_power(pipeline, sim_df, features)

    # Recompute peer-cohort baseline AFTER injection on the isolated copy
    sim_df["expected_cohort"] = compute_cohort_expected_power(
        sim_df, capacities, power_col="AC_POWER_KW"
    )

    sim_df["res_model"], _ = calculate_residuals(
        sim_df["AC_POWER_KW"], sim_df["expected_model"], min_expected_power=0.050
    )
    sim_df["res_cohort"], _ = calculate_residuals(
        sim_df["AC_POWER_KW"], sim_df["expected_cohort"], min_expected_power=0.050
    )

    sim_df["irr_bin"] = pd.cut(sim_df["IRRADIATION"], bins=IRRADIANCE_BINS, labels=IRRADIANCE_LABELS)
    pairs = list(zip(sim_df["PLANT_ID"].astype(int), sim_df["irr_bin"].astype(str)))
    sim_df["thresh_model"] = [val_thresholds_model.get(p, 0.050) for p in pairs]
    sim_df["thresh_cohort"] = [val_thresholds_cohort.get(p, 0.050) for p in pairs]

    cand_model = sim_df["res_model"] > sim_df["thresh_model"]
    cand_cohort = sim_df["res_cohort"] > sim_df["thresh_cohort"]

    if detector_mode == "ml_only":
        sim_df["cand_active"] = cand_model
    elif detector_mode == "cohort_only":
        sim_df["cand_active"] = cand_cohort
    else:
        sim_df["cand_active"] = cand_model | cand_cohort

    # Persistence filter is strictly per inverter; evaluate on target inverter slice
    inv_slice = sim_df.loc[inv_mask].sort_values("TIMESTAMP").copy()
    inv_slice["is_persistent_active"] = apply_persistence_filter(
        inv_slice, "cand_active", min_consecutive=min_consecutive, max_interval_minutes=15.0
    )

    inj_window = inv_slice[inv_slice["TIMESTAMP"].isin(target_timestamps)].sort_values("TIMESTAMP")
    delay_info = compute_detection_delay(
        candidate_flags=inj_window["cand_active"].tolist(),
        persistent_flags=inj_window["is_persistent_active"].tolist(),
        min_consecutive=min_consecutive,
        interval_minutes=15,
    )

    injected_energy_drop_kwh = float(
        ((pre_inj_power.values - inj_window["AC_POWER_KW"].values) * 0.25).sum()
    )
    flagged_shortfall_kwh = float(
        (
            np.maximum(0.0, inj_window["expected_model"] - inj_window["AC_POWER_KW"])[
                inj_window["is_persistent_active"]
            ]
            * 0.25
        ).sum()
    )

    return {
        "plant_id": int(plant_id),
        "source_key": str(source_key),
        "detector_mode": detector_mode,
        "start_timestamp": str(target_timestamps[0]),
        "end_timestamp": str(target_timestamps[-1]),
        "duration_intervals": int(duration_intervals),
        "duration_minutes": int(duration_intervals * 15),
        "reduction_pct": float(reduction_pct),
        "mean_irradiation_kw_m2": round(float(inj_window["IRRADIATION"].mean()), 4),
        "mean_pre_injection_power_kw": round(float(pre_inj_power.mean()), 4),
        "mean_post_injection_power_kw": round(float(inj_window["AC_POWER_KW"].mean()), 4),
        "injected_energy_drop_kwh": round(injected_energy_drop_kwh, 4),
        "flagged_shortfall_kwh": round(flagged_shortfall_kwh, 4),
        "candidate_intervals_exceeded": int(inj_window["cand_active"].sum()),
        "persistent_intervals_flagged": int(inj_window["is_persistent_active"].sum()),
        "event_detected": bool(delay_info["detected"]),
        "event_suppressed": bool(not delay_info["detected"]),
        "detection_delay_minutes": delay_info["detection_delay_minutes"],
        "trigger_timestamp_lag_minutes": delay_info["trigger_timestamp_lag_minutes"],
    }


def run_synthetic_benchmark_suite(
    test_df: pd.DataFrame,
    val_thresholds_model: Dict[Tuple[int, str], float],
    val_thresholds_cohort: Dict[Tuple[int, str], float],
    capacities: Dict[Tuple[int, str], float],
    pipeline: Any,
    features: List[str],
    severities_pct: Sequence[int] = DEFAULT_SEVERITIES_PCT,
    durations_min: Sequence[int] = DEFAULT_DURATIONS_MIN,
    events_per_inverter_per_cell: int = 3,
    inverters_per_plant: int = 2,
    random_state: int = 42,
    min_consecutive: int = 3,
    detector_mode: str = "combined",
    representative_inverters: Optional[List[Tuple[int, str]]] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Runs the full controlled Severity × Duration synthetic anomaly benchmark
    on an isolated copy of held-out test data.

    Returns
    -------
    Tuple[pd.DataFrame, Dict[str, Any]]
        - Event-level results DataFrame (1 row per injected event).
        - Reproducible JSON-serializable summary dictionary.
    """
    # Snapshot hash of original dataframe to guarantee zero mutation
    orig_power_sum = float(test_df["AC_POWER_KW"].sum())
    orig_rows = len(test_df)

    work_df = test_df.copy(deep=True)
    if "expected_model" not in work_df.columns:
        work_df["expected_model"] = compute_model_expected_power(pipeline, work_df, features)

    rep_inverters = (
        list(representative_inverters)
        if representative_inverters is not None
        else select_representative_inverters(work_df, per_plant=inverters_per_plant)
    )

    # Pre-slice plant dataframes for fast isolated deep copies
    plant_frames = {
        int(pid): work_df[work_df["PLANT_ID"].astype(int) == int(pid)].copy(deep=True)
        for pid in sorted(work_df["PLANT_ID"].astype(int).unique())
    }

    rng = np.random.default_rng(random_state)

    # Pre-select identical start windows per (inverter, duration) across severities
    # so severity comparisons are strictly paired on identical daytime conditions!
    windows_by_inv_dur: Dict[Tuple[int, str, int], List[pd.Timestamp]] = {}
    for pid, skey in rep_inverters:
        inv_df = plant_frames[pid][plant_frames[pid]["SOURCE_KEY"].astype(str) == skey]
        for dur_min in durations_min:
            dur_int = int(dur_min // 15)
            candidates = find_valid_injection_windows(
                inv_df,
                duration_intervals=dur_int,
                min_irradiation=0.30,
                min_actual_power_kw=0.20,
                buffer_intervals=2,
            )
            sampled = _sample_non_overlapping_starts(
                candidates,
                duration_intervals=dur_int,
                n_samples=events_per_inverter_per_cell,
                rng=rng,
            )
            windows_by_inv_dur[(pid, skey, dur_min)] = sampled

    event_rows: List[Dict[str, Any]] = []
    event_id = 0
    for sev in severities_pct:
        for dur_min in durations_min:
            dur_int = int(dur_min // 15)
            for pid, skey in rep_inverters:
                p_frame = plant_frames[pid]
                precomp_model = p_frame["expected_model"]
                for start_ts in windows_by_inv_dur[(pid, skey, dur_min)]:
                    event_id += 1
                    res = evaluate_single_injected_event(
                        plant_df=p_frame,
                        plant_id=pid,
                        source_key=skey,
                        start_time=start_ts,
                        duration_intervals=dur_int,
                        reduction_pct=float(sev),
                        val_thresholds_model=val_thresholds_model,
                        val_thresholds_cohort=val_thresholds_cohort,
                        capacities=capacities,
                        pipeline=None,
                        features=None,
                        detector_mode=detector_mode,
                        min_consecutive=min_consecutive,
                        precomputed_expected_model=precomp_model,
                    )
                    res["event_id"] = event_id
                    event_rows.append(res)

    events_df = pd.DataFrame(event_rows)

    # Verify zero mutation on caller's test_df
    assert len(test_df) == orig_rows and np.isclose(
        float(test_df["AC_POWER_KW"].sum()), orig_power_sum, rtol=0, atol=1e-12
    ), "CRITICAL: Original test_df was mutated during synthetic benchmark!"

    # Build grid matrix summary
    grid_cells: List[Dict[str, Any]] = []
    for sev in severities_pct:
        for dur_min in durations_min:
            cell = events_df[
                (events_df["reduction_pct"] == float(sev))
                & (events_df["duration_minutes"] == int(dur_min))
            ]
            n_inj = int(len(cell))
            n_det = int(cell["event_detected"].sum()) if n_inj else 0
            n_sup = int(n_inj - n_det)
            det_rate = (n_det / n_inj * 100.0) if n_inj > 0 else 0.0
            det_delays = cell.loc[cell["event_detected"], "detection_delay_minutes"].dropna()
            mean_delay = round(float(det_delays.mean()), 2) if len(det_delays) > 0 else None
            grid_cells.append(
                {
                    "severity_pct": int(sev),
                    "duration_minutes": int(dur_min),
                    "duration_intervals": int(dur_min // 15),
                    "injected_events": n_inj,
                    "detected_events": n_det,
                    "suppressed_events": n_sup,
                    "detection_rate_pct": round(det_rate, 2),
                    "mean_detection_delay_minutes": mean_delay,
                }
            )

    # Split transient (<45 min) vs persistent (>=45 min) aggregates
    transient_mask = events_df["duration_minutes"] < (min_consecutive * 15)
    persistent_mask = ~transient_mask

    trans_df = events_df[transient_mask]
    pers_df = events_df[persistent_mask]

    pers_detected = pers_df[pers_df["event_detected"]]
    mean_pers_delay = (
        round(float(pers_detected["detection_delay_minutes"].mean()), 2)
        if len(pers_detected) > 0
        else None
    )
    mean_pers_lag = (
        round(float(pers_detected["trigger_timestamp_lag_minutes"].mean()), 2)
        if len(pers_detected) > 0
        else None
    )

    # Unmodified historical alert frequency (explicitly NOT labeled false positive rate)
    unmod_total_rows = int(len(work_df))
    unmod_pers_intervals = int(work_df["is_persistent_anomaly"].sum())
    unmod_by_plant = {}
    for pid, grp in work_df.groupby("PLANT_ID", observed=True):
        n_rows = int(len(grp))
        n_flagged = int(grp["is_persistent_anomaly"].sum())
        unmod_by_plant[str(pid)] = {
            "daylight_intervals": n_rows,
            "persistent_alert_intervals": n_flagged,
            "persistent_alert_hours": round(n_flagged * 0.25, 2),
            "alert_rate_pct_of_daylight": round(n_flagged / n_rows * 100.0, 2) if n_rows else 0.0,
        }

    unmod_by_rep_inverter = []
    for pid, skey in rep_inverters:
        sub = work_df[
            (work_df["PLANT_ID"].astype(int) == pid)
            & (work_df["SOURCE_KEY"].astype(str) == skey)
        ]
        n_rows = int(len(sub))
        n_flagged = int(sub["is_persistent_anomaly"].sum())
        unmod_by_rep_inverter.append(
            {
                "plant_id": int(pid),
                "source_key": str(skey),
                "daylight_intervals": n_rows,
                "persistent_alert_intervals": n_flagged,
                "alert_rate_pct_of_daylight": round(n_flagged / n_rows * 100.0, 2) if n_rows else 0.0,
            }
        )

    summary = {
        "benchmark_label": "Synthetic Benchmark Results (Controlled In-Memory Power Reductions — NOT Real-World Fault-Detection Accuracy)",
        "detector_mode": detector_mode,
        "random_state": int(random_state),
        "persistence_threshold_intervals": int(min_consecutive),
        "persistence_threshold_minutes": int(min_consecutive * 15),
        "severities_pct": [int(s) for s in severities_pct],
        "durations_minutes": [int(d) for d in durations_min],
        "representative_inverters": [
            {"plant_id": int(pid), "source_key": str(skey)} for pid, skey in rep_inverters
        ],
        "overall_synthetic_summary": {
            "total_injected_events": int(len(events_df)),
            "total_detected_events": int(events_df["event_detected"].sum()),
            "total_suppressed_events": int(events_df["event_suppressed"].sum()),
            "transient_lt_45m_injected": int(len(trans_df)),
            "transient_lt_45m_detected": int(trans_df["event_detected"].sum()),
            "transient_lt_45m_suppressed": int(trans_df["event_suppressed"].sum()),
            "transient_suppression_rate_pct": round(
                float(trans_df["event_suppressed"].mean() * 100.0), 2
            )
            if len(trans_df)
            else 0.0,
            "persistent_ge_45m_injected": int(len(pers_df)),
            "persistent_ge_45m_detected": int(pers_df["event_detected"].sum()),
            "persistent_ge_45m_suppressed": int(pers_df["event_suppressed"].sum()),
            "persistent_detection_rate_pct": round(
                float(pers_df["event_detected"].mean() * 100.0), 2
            )
            if len(pers_df)
            else 0.0,
            "mean_detection_delay_minutes_ge_45m": mean_pers_delay,
            "mean_trigger_timestamp_lag_minutes_ge_45m": mean_pers_lag,
        },
        "grid_matrix": grid_cells,
        "unmodified_historical_alert_frequency": {
            "interpretation_warning": (
                "An alert on unmodified historical telemetry is NOT automatically a false positive "
                "because physical maintenance logs and ground-truth fault labels are unavailable. "
                "These counts report baseline operational alert volume on unmodified held-out test data."
            ),
            "fleet_daylight_intervals": unmod_total_rows,
            "fleet_persistent_alert_intervals": unmod_pers_intervals,
            "fleet_persistent_alert_hours": round(unmod_pers_intervals * 0.25, 2),
            "fleet_alert_rate_pct_of_daylight": round(
                unmod_pers_intervals / unmod_total_rows * 100.0, 2
            )
            if unmod_total_rows
            else 0.0,
            "by_plant": unmod_by_plant,
            "by_representative_inverter": unmod_by_rep_inverter,
        },
        "delay_definition": (
            "detection_delay_minutes = (first_trigger_offset + 1) * 15 min, representing total "
            "cumulative anomalous exposure before the >=3-interval persistence filter fires "
            "(theoretical floor = 45.0 min). trigger_timestamp_lag_minutes = first_trigger_offset * 15 min "
            "(elapsed clock delta from first anomalous timestamp t0 to triggering timestamp t_trigger; "
            "theoretical floor = 30.0 min)."
        ),
        "limitations": [
            "Synthetic multiplicative step-drop reductions test algorithmic sensitivity and persistence filtering; they do not replicate complex real-world failure physics (progressive soiling ramps, intermittent arc faults, MPPT hunting, or inverter clipping).",
            "Synthetic benchmark detection rates must NEVER be reported as real-world fault-detection accuracy because historical SCADA telemetry lacks ground-truth maintenance labels.",
            "Injection windows were sampled from active daytime periods (IRRADIATION >= 0.30 kW/m², pre-injection power >= 0.20 kW) without pre-existing anomalies; low-light dawn/dusk reductions are smaller in absolute kW and harder to detect above the 30 W threshold floor.",
            "Unmodified historical alert counts reflect candidate underperformance frequency, not verified false positives, because true underlying faults in the historical week are unlabeled.",
        ],
    }

    return events_df, summary


def save_sensitivity_heatmap(
    summary: Dict[str, Any],
    output_path: Path | str,
) -> Path:
    """
    Renders and saves a dark-theme Severity × Duration synthetic detection-rate
    sensitivity heatmap with exact detected/injected counts and delay annotations.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    sevs = summary["severities_pct"]
    durs = summary["durations_minutes"]
    cell_map = {(c["severity_pct"], c["duration_minutes"]): c for c in summary["grid_matrix"]}

    mat = np.zeros((len(sevs), len(durs)), dtype=float)
    for i, s in enumerate(sevs):
        for j, d in enumerate(durs):
            mat[i, j] = cell_map[(s, d)]["detection_rate_pct"]

    fig, ax = plt.subplots(figsize=(10.2, 5.6), dpi=180)
    fig.patch.set_facecolor("#0b1114")
    ax.set_facecolor("#111b20")

    im = ax.imshow(mat, cmap="viridis", vmin=0.0, vmax=100.0, aspect="auto")

    ax.set_xticks(np.arange(len(durs)))
    ax.set_xticklabels([f"{d} min\n({d//15} int)" for d in durs], color="#f1f5f9", fontsize=9.5)
    ax.set_yticks(np.arange(len(sevs)))
    ax.set_yticklabels([f"-{s}%" for s in sevs], color="#f1f5f9", fontsize=10, fontweight="bold")
    ax.set_xlabel("Injected Event Duration (Minutes / 15-Min Intervals)", color="#cbd5e1", fontsize=10.5, labelpad=8)
    ax.set_ylabel("Injected Power Reduction Severity", color="#cbd5e1", fontsize=10.5, labelpad=8)

    # Vertical dashed line marking the 45-minute persistence threshold boundary
    if 30 in durs and 45 in durs:
        boundary_x = durs.index(30) + 0.5
        ax.axvline(boundary_x, color="#f43f5e", linestyle="--", linewidth=2.2)
        ax.text(
            boundary_x,
            -0.58,
            "← Suppressed (<45m)  |  Persistence Threshold (≥45m) →",
            color="#fda4af",
            fontsize=8.6,
            fontweight="bold",
            ha="center",
            va="bottom",
        )

    for i, s in enumerate(sevs):
        for j, d in enumerate(durs):
            c = cell_map[(s, d)]
            rate = c["detection_rate_pct"]
            txt_color = "#0b1114" if rate >= 62.0 else "#f8fafc"
            delay_str = (
                f"\n{c['mean_detection_delay_minutes']:.0f}m delay"
                if c["mean_detection_delay_minutes"] is not None
                else "\nsuppressed"
            )
            ax.text(
                j,
                i,
                f"{rate:.0f}%\n({c['detected_events']}/{c['injected_events']}){delay_str}",
                ha="center",
                va="center",
                color=txt_color,
                fontsize=8.5,
                fontweight="bold",
            )

    cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
    cbar.set_label("Synthetic Event Detection Rate (%)", color="#cbd5e1", fontsize=9.5)
    cbar.ax.tick_params(colors="#cbd5e1", labelsize=8.8)

    n_inv = len(summary["representative_inverters"])
    n_tot = summary["overall_synthetic_summary"]["total_injected_events"]
    ax.set_title(
        "Synthetic Anomaly Benchmark: Severity × Duration Detection Sensitivity",
        color="#ffffff",
        fontsize=12.8,
        fontweight="bold",
        loc="left",
        pad=26,
    )
    fig.text(
        0.125,
        0.014,
        f"Synthetic benchmark results ({n_tot} injected daytime events across {n_inv} representative inverters, "
        f"seed={summary['random_state']}); NOT real-world fault-detection accuracy.",
        color="#94a3b8",
        fontsize=8.1,
        style="italic",
    )

    for sp in ("top", "right", "bottom", "left"):
        ax.spines[sp].set_color("#334155")

    plt.tight_layout(rect=[0.0, 0.04, 1.0, 0.94])
    fig.savefig(out_path, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path
