"""
Unit, Regression & Leakage Tests for the Explanation Layer, ML Value Evidence,
and Grounded Solar Intelligence Assistant.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.explanation_engine import (
    METRIC_GLOSSARY,
    SIMPLE_MODE,
    TECHNICAL_MODE,
    build_chart_explanation,
    build_page_explanation,
    format_metric_explanation,
)
from src.ml_value_analysis import (
    ML_VALUE_JSON_PATH,
    compute_improvement_summary,
    load_ml_value_evidence,
)
from src.solar_assistant import SolarIntelligenceAssistant

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_metric_glossary_simple_vs_technical_modes():
    for key in ("kw_vs_kwh", "mae", "rmse", "r2", "wape", "uncertainty", "persistence", "data_leakage"):
        assert key in METRIC_GLOSSARY
        simple = format_metric_explanation(key, SIMPLE_MODE, value_text="0.38 kWh")
        tech = format_metric_explanation(key, TECHNICAL_MODE, value_text="0.38 kWh")
        assert "0.38 kWh" in simple
        assert "0.38 kWh" in tech
        assert simple != tech
        assert "guaranteed" not in simple.lower()
        assert "guaranteed" not in tech.lower()


def test_page_explanations_all_major_pages_and_dynamic_conclusions():
    contexts = {
        "overview": {
            "total_actual_kwh": 1736.3,
            "total_expected_kwh": 1724.5,
            "total_persistent_kwh": 89.44,
            "total_transient_kwh": 47.58,
            "test_r2": 0.7337,
            "plant2_share_pct": 92.6,
            "top_inverter_key": "Qf4GUc1pJu5T6c6",
            "top_inverter_loss_kwh": 12.04,
        },
        "ml_value": {"rf_vs_dummy_pct": 75.7, "rf_vs_lin_pct": 35.1, "da_gap_range": "+5.5% to +31.4%"},
        "residential": {
            "selected_pid": "HOME_001",
            "installed_dc_kwp": 5.0,
            "chosen_date": "2026-10-15",
            "port_fc_kwh": 38.1,
            "port_act_kwh": 40.5,
            "sel_fc_kwh": 16.33,
            "sel_act_kwh": 17.82,
            "era5_oct_r2": 0.8516,
            "da_oct_r2": 0.8048,
            "daytime_gaps": 16,
        },
        "explorer": {
            "selected_plant": 4136001,
            "selected_inverter": "Qf4GUc1pJu5T6c6",
            "inv_actual_kwh": 25.1,
            "inv_expected_kwh": 37.2,
            "inv_pers_loss_kwh": 12.04,
            "inv_flagged_hrs": 18.75,
            "inv_flagged_count": 75,
        },
        "prioritization": {"n_shown": 44, "n_total": 44, "filtered_loss_kwh": 89.44, "top_filtered_inv": "Qf4GUc1pJu5T6c6", "top_filtered_loss": 12.04},
        "synthetic": {"sim_reduction": 60, "sim_duration_min": 45, "sim_detected": True, "sim_delay": 45.0},
        "methodology": {},
        "assistant": {},
    }
    required_keys = {
        "what_is_page",
        "why_built",
        "data_shown",
        "how_it_works",
        "why_useful",
        "conclusion",
        "next_steps",
        "limitations",
        "takeaways",
    }
    for pid, ctx in contexts.items():
        s_exp = build_page_explanation(pid, SIMPLE_MODE, ctx)
        t_exp = build_page_explanation(pid, TECHNICAL_MODE, ctx)
        assert required_keys.issubset(s_exp.keys())
        assert required_keys.issubset(t_exp.keys())
        assert len(s_exp["takeaways"]) >= 2
        if pid == "residential":
            assert "38.1" in s_exp["takeaways"][0]
            assert "40.5" in s_exp["takeaways"][0]
        if pid == "overview":
            assert "89.44" in s_exp["conclusion"]


def test_chart_explanations_dynamic_and_missing_data_fallback():
    # Active data produces numerical conclusion
    ce = build_chart_explanation(
        "day_ahead_24h_curve",
        mode=SIMPLE_MODE,
        stats={
            "has_data": True,
            "plant_id": "HOME_001",
            "target_date": "2026-10-15",
            "fc_kwh": 16.33,
            "act_kwh": 17.82,
            "lo80_kwh": 9.50,
            "hi80_kwh": 23.15,
            "model": "Ridge Regression (ECMWF IFS)",
        },
    )
    assert "16.33" in ce["what_data_indicates"]
    assert "17.82" in ce["what_data_indicates"]
    assert "inside" in ce["conclusion"]

    # Missing data degrades honestly without inventing numbers
    missing = build_chart_explanation("day_ahead_24h_curve", mode=TECHNICAL_MODE, stats={"has_data": False})
    assert "cannot currently be calculated" in missing["conclusion"].lower()


def test_improvement_calculation_honest_win_and_loss():
    win = compute_improvement_summary(baseline_mae=0.1085, model_mae=0.0704, baseline_r2=0.7083, model_r2=0.7337)
    assert win["model_improved_over_baseline"] is True
    assert abs(win["relative_mae_reduction_pct"] - 35.12) < 0.1

    loss = compute_improvement_summary(baseline_mae=0.1727, model_mae=0.2156)
    assert loss["model_improved_over_baseline"] is False
    assert loss["relative_mae_reduction_pct"] < 0
    assert "Deteriorated" in loss["verdict"]


def test_ml_value_evidence_artifact_regression_and_parity():
    ev = load_ml_value_evidence(ML_VALUE_JSON_PATH)
    assert ev.get("available") is True

    # Phase I regression integrity (exact frozen numbers unchanged)
    p1_rf = ev["phase1_utility"]["test_metrics"]["Random Forest"]
    assert p1_rf["mae"] == pytest.approx(0.0704, abs=1e-4)
    assert p1_rf["rmse"] == pytest.approx(0.1704, abs=1e-4)
    assert p1_rf["r2"] == pytest.approx(0.7337, abs=1e-4)
    assert ev["phase1_utility"]["detector_component_ablation"]["persistent_candidate_shortfall_kwh"] == pytest.approx(89.44, abs=0.05)

    # Simple linear irradiance baseline is defensible and RF beats it honestly
    p1_lin = ev["phase1_utility"]["test_metrics"]["Simple Linear (Irradiance Only)"]
    assert p1_lin["mae"] < ev["phase1_utility"]["test_metrics"]["Dummy (Mean Baseline)"]["mae"]
    assert p1_rf["mae"] < p1_lin["mae"]

    # Matched ERA5 vs Day-Ahead ECMWF parity unchanged
    da_pp = ev["residential_day_ahead_ecmwf"]["per_plant_value"]
    assert da_pp["HOME_001"]["matched_era5_test_metrics"]["mae_kwh"] == pytest.approx(0.3653, abs=1e-3)
    assert da_pp["HOME_001"]["day_ahead_test_metrics"]["mae_kwh"] == pytest.approx(0.3853, abs=1e-3)
    assert da_pp["HOME_002"]["matched_era5_test_metrics"]["mae_kwh"] == pytest.approx(0.1727, abs=1e-3)
    assert da_pp["HOME_002"]["day_ahead_test_metrics"]["mae_kwh"] == pytest.approx(0.2156, abs=1e-3)
    assert da_pp["HOME_003"]["matched_era5_test_metrics"]["mae_kwh"] == pytest.approx(0.2140, abs=1e-3)
    assert da_pp["HOME_003"]["day_ahead_test_metrics"]["mae_kwh"] == pytest.approx(0.2813, abs=1e-3)

    # All 4 case studies populated from verified data
    cases = ev["case_studies"]
    assert cases["case_d_day_ahead_oct15"]["portfolio_forecast_kwh"] == pytest.approx(38.1, abs=0.2)
    assert cases["case_d_day_ahead_oct15"]["portfolio_actual_kwh"] == pytest.approx(40.5, abs=0.2)
    assert len(cases["case_c_honest_wins_losses"]["wins"]) >= 3
    assert len(cases["case_c_honest_wins_losses"]["losses_and_caveats"]) >= 3


def test_feature_ablation_zero_leakage_prohibited_columns():
    ev = load_ml_value_evidence(ML_VALUE_JSON_PATH)
    prohibited = {"AC_POWER", "AC_POWER_KW", "DC_POWER", "DAILY_YIELD", "TOTAL_YIELD"}
    for lbl, info in ev["phase1_utility"]["feature_information_ablation"].items():
        feats = set(info["features"])
        assert feats.isdisjoint(prohibited), f"Leakage column in {lbl}: {feats & prohibited}"

    # Verify weather adds real information over solar geometry alone on all 3 homes
    for pid, grp in ev["residential_historical_era5"]["feature_information_ablation"].items():
        geom_mae = grp["1. Solar Geometry & Time Only (No Weather)"]["test_mae_kwh"]
        full_mae = grp["3. Full ERA5 Weather + Solar Geometry + Capacity"]["test_mae_kwh"]
        assert full_mae < geom_mae, f"Expected full ERA5 to beat geometry-only on {pid}"

    for pid, grp in ev["residential_day_ahead_ecmwf"]["feature_information_ablation"].items():
        geom_mae = grp["1. Solar Geometry & Time Only (No NWP, No Lags)"]["test_mae_kwh"]
        nwp_mae = grp["2. ECMWF Forecast Weather + Geometry (No Site Lags)"]["test_mae_kwh"]
        assert nwp_mae < geom_mae, f"Expected ECMWF NWP to beat geometry-only on {pid}"


def test_solar_assistant_grounding_modes_live_context_and_safety():
    assistant = SolarIntelligenceAssistant()

    # 1. Live chart context priority
    live_ctx = {
        "page_id": "residential",
        "page_title": "Residential Solar Intelligence (HOME_001)",
        "selected_plant": "HOME_001 (5 kWp)",
        "selected_date": "2026-10-15",
        "active_metrics": {"portfolio_fc_kwh": 38.1, "portfolio_act_kwh": 40.5},
        "takeaways": ["Portfolio predicted 38.1 kWh vs 40.5 kWh actual."],
        "charts": {
            "day_ahead_24h_curve": build_chart_explanation(
                "day_ahead_24h_curve",
                mode=SIMPLE_MODE,
                stats={"has_data": True, "plant_id": "HOME_001", "target_date": "2026-10-15", "fc_kwh": 16.33, "act_kwh": 17.82, "lo80_kwh": 9.50, "hi80_kwh": 23.15},
            )
        },
    }
    r_chart = assistant.answer("Explain this chart in simple language", mode=SIMPLE_MODE, dashboard_context=live_ctx)
    assert r_chart["used_live_context"] is True
    assert "16.33" in r_chart["answer_md"]

    # 2. Why ML / baseline comparison grounded in exact verified numbers
    r_ml = assistant.answer("Why are we using machine learning instead of a simple formula?", mode=TECHNICAL_MODE)
    assert "35.1%" in r_ml["answer_md"]
    assert "0.0704" in r_ml["answer_md"]
    assert len(r_ml["citations"]) >= 1

    # 3. Epistemic safety on fault diagnosis & uncertainty intervals
    r_fault = assistant.answer("Can the project prove that a panel is defective?", mode=SIMPLE_MODE)
    assert "candidate" in r_fault["answer_md"].lower()
    assert "no" in r_fault["answer_md"].lower()

    r_unc = assistant.answer("Is the 80% forecast uncertainty band guaranteed?", mode=TECHNICAL_MODE)
    assert "empirical prediction interval" in r_unc["answer_md"].lower()
    assert "guaranteed" not in r_unc["answer_md"].lower()

    # 4. Day-Ahead vs ERA5 parity
    r_da = assistant.answer("Why is the day-ahead ECMWF forecast less accurate than ERA5?", mode=TECHNICAL_MODE)
    assert "+5.5%" in r_da["answer_md"]
    assert "+24.8%" in r_da["answer_md"]
    assert "+31.4%" in r_da["answer_md"]

    # 5. Professor-level viva question
    r_prof = assistant.answer("What is the actual research contribution and what would you improve for a research paper?", mode=TECHNICAL_MODE)
    assert "Adaptive Conformal" in r_prof["answer_md"] or "conformal" in r_prof["answer_md"].lower()
    assert "N = 3" in r_prof["answer_md"]

    # 6. Out-of-scope query declines gracefully without fabricating
    r_oos = assistant.answer("What was the exact inverter serial number installed on March 3, 2019 in Berlin?", mode=SIMPLE_MODE)
    assert r_oos["topic"] == "fallback_insufficient_evidence"
    assert "insufficient" in r_oos["epistemic_note"].lower()

    # 7. Assistant explicitly discloses deterministic retrieval (not a generative LLM by default)
    assert "deterministic" in assistant.llm_status["provider"].lower()
    assert "not a generative llm" in assistant.llm_status["provider"].lower()


def test_audit_broad_low_output_and_ablation_production_parity():
    ev = load_ml_value_evidence(ML_VALUE_JSON_PATH)

    # Exact 66 broad low-output inverter-interval audit (3 timestamps x 22 inverters, not labeled faults)
    broad = ev["phase1_utility"]["detector_component_ablation"]["broad_low_output_subset_audit"]
    assert broad["is_ground_truth_labeled_fault"] is False
    assert broad["is_synthetic_event"] is False
    assert broad["total_inverter_intervals"] == 66
    assert broad["distinct_timestamps"] == 3
    assert broad["distinct_inverters"] == 22
    assert broad["pre_persistence_flagged_ml"] == 63
    assert broad["pre_persistence_flagged_cohort"] == 0
    assert broad["persistent_ge45m_flagged_ml_only"] == 11
    assert broad["persistent_ge45m_flagged_cohort_only"] == 0
    assert broad["persistent_ge45m_flagged_combined"] == 15

    # Exact bit-for-bit production parity for Group 3 of both Residential ERA5 and Day-Ahead ablations
    era5_ab = ev["residential_historical_era5"]["feature_information_ablation"]
    era5_prod = ev["residential_historical_era5"]["per_plant_value"]
    for pid in ("HOME_001", "HOME_002", "HOME_003"):
        g3 = era5_ab[pid]["3. Full ERA5 Weather + Solar Geometry + Capacity"]
        assert g3["test_mae_kwh"] == pytest.approx(era5_prod[pid]["selected_test_metrics"]["mae_kwh"], abs=1e-4)

    da_ab = ev["residential_day_ahead_ecmwf"]["feature_information_ablation"]
    da_prod = ev["residential_day_ahead_ecmwf"]["per_plant_value"]
    for pid in ("HOME_001", "HOME_002", "HOME_003"):
        g3 = da_ab[pid]["3. ECMWF Forecast + Geometry + Pre-18:00 IST Lags (Prod)"]
        assert g3["test_mae_kwh"] == pytest.approx(da_prod[pid]["day_ahead_test_metrics"]["mae_kwh"], abs=1e-4)
        assert g3["test_daily_mae_kwh"] == pytest.approx(da_prod[pid]["day_ahead_test_metrics"]["daily_mae_kwh"], abs=0.01)


def test_redesigned_ux_navigation_and_forecast_page_smoke():
    """Verify the simplified 5-page + 3-Advanced-Tools architecture and dedicated Forecast page render cleanly."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=40)
    at.run()
    assert not at.exception

    # Sidebar primary navigation must expose exactly 5 clean primary destinations
    nav_options = list(at.sidebar.radio[0].options)
    assert nav_options == [
        "Overview",
        "Generation Forecast",
        "Performance & Diagnostics",
        "Why ML? Evidence",
        "Solar Intelligence Assistant",
    ]
    # Simple Mode is the default view mode
    assert at.sidebar.radio[1].value == SIMPLE_MODE

    # Dedicated Generation Forecast page must expose Next-Day Forecast (primary) and Historical Backtest modes
    at.sidebar.radio[0].set_value("Generation Forecast").run()
    assert not at.exception
    assert list(at.main.radio[0].options) == ["Next-Day Forecast", "Historical Backtest"]
    at.main.radio[0].set_value("Historical Backtest").run()
    assert not at.exception
    md_text = "\n".join(m.value for m in at.markdown).lower()
    assert "historical forecast evaluation" in md_text

    # Performance & Diagnostics (Residential + Utility-Scale)
    at.sidebar.radio[0].set_value("Performance & Diagnostics").run()
    assert not at.exception
    at.main.radio[0].set_value("Utility-Scale Performance (44 Inverters)").run()
    assert not at.exception

    # All 3 Advanced / Technical Tools remain reachable without errors
    for tool in ("Plant & Inverter Explorer", "Interactive Synthetic Demo", "Model & Methodology"):
        at.session_state["active_view"] = tool
        at.run()
        assert not at.exception, f"Advanced tool {tool} raised exception: {at.exception}"
