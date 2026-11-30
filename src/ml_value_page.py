"""
Dedicated Dashboard Page: "Why ML? — Evidence & Intelligence"
Project: Adaptive Solar Performance & Loss Intelligence

Tells a coherent, falsifiable scientific story answering a professor's core question:
"Why did you use machine learning here, and what measurable value does it add?"

Narrative Flow:
  Problem → Why ML → Phase I Evidence & Detector Ablation → Residential ERA5 Evidence
  → Day-Ahead vs Matched ERA5 Parity → Feature Information Ablations → 4 Real Case Studies
  → Practical Value, Limitations & Honest Scientific Conclusion
"""

from __future__ import annotations

from typing import Any, Callable, Dict

import numpy as np
import pandas as pd

from src.explanation_engine import (
    SIMPLE_MODE,
    TECHNICAL_MODE,
    build_chart_explanation,
    build_page_explanation,
    format_metric_explanation,
)
from src.explanation_ui import (
    render_chart_explainer,
    render_key_takeaways,
    render_page_explanation,
    update_live_dashboard_context,
)
from src.ml_value_analysis import load_ml_value_evidence


def render_ml_value_page(
    format_chart_dark_theme: Callable[..., Any],
    mode: str = SIMPLE_MODE,
) -> None:
    """Renders the dedicated ML Value, Evidence & Case Studies page."""
    import plotly.graph_objects as go
    import streamlit as st

    ev = load_ml_value_evidence()

    st.markdown(
        """
        <div style="margin-bottom:14px;">
            <h1>Why ML? Evidence</h1>
            <div style="font-size:0.98rem; color:#94a3b8;">
                Empirical evaluation of where machine learning outperforms simpler baselines — and where simpler models or retrospective references perform better.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not ev.get("available", False):
        st.warning(
            "ML value evidence artifact (`reports/ml_value_evidence.json`) is not available. "
            "Run `python scripts/run_ml_value_analysis.py` to generate verified comparisons."
        )
        return

    p1 = ev["phase1_utility"]
    rh = ev["residential_historical_era5"]
    da = ev["residential_day_ahead_ecmwf"]
    cases = ev["case_studies"]

    rf_vs_dummy_pct = p1["incremental_value"]["rf_vs_dummy_test"]["relative_mae_reduction_pct"]
    rf_vs_lin_pct = p1["incremental_value"]["rf_vs_linear_irradiance_test"]["relative_mae_reduction_pct"]
    lin_mae = p1["test_metrics"]["Simple Linear (Irradiance Only)"]["mae"]
    rf_mae = p1["test_metrics"]["Random Forest"]["mae"]

    da_gaps = [
        da["per_plant_value"][h]["matched_era5_hmae_deterioration_pct"]
        for h in ("HOME_001", "HOME_002", "HOME_003")
        if h in da.get("per_plant_value", {}) and da["per_plant_value"][h].get("matched_era5_hmae_deterioration_pct") is not None
    ]
    gap_range = f"+{min(da_gaps):.1f}% to +{max(da_gaps):.1f}%" if da_gaps else "+5.5% to +31.4%"

    page_exp = build_page_explanation(
        "ml_value",
        mode=mode,
        context={
            "rf_vs_dummy_pct": rf_vs_dummy_pct,
            "rf_vs_lin_pct": rf_vs_lin_pct,
            "da_gap_range": gap_range,
        },
    )
    update_live_dashboard_context(
        page_id="ml_value",
        page_title="Why ML? — Evidence & Intelligence",
        mode=mode,
        selected_plant="Fleet (44 Utility + 3 Lucknow Homes)",
        selected_date="2020-06-11..17 & 2026-05..10",
        active_metrics={
            "phase1_rf_test_mae_kw": rf_mae,
            "phase1_linear_irr_test_mae_kw": lin_mae,
            "phase1_rf_vs_linear_pct": rf_vs_lin_pct,
            "phase1_rf_vs_dummy_pct": rf_vs_dummy_pct,
            "day_ahead_vs_matched_era5_gap": gap_range,
        },
        takeaways=page_exp["takeaways"],
    )

    # Calm 3-Metric Top Summary (Consistent Across Simple & Technical Modes)
    st.markdown(
        f"""
        <div class="responsive-grid-3" style="margin-bottom:16px;">
            <div class="apple-card" style="margin-bottom:0; border-top: 2px solid #10b981;">
                <div class="metric-caption" style="color:#34d399;">Phase I Utility vs Linear Baseline</div>
                <div class="metric-hero" style="color:#34d399;">-{rf_vs_lin_pct:.1f}%<span class="metric-unit" style="color:#34d399;">MAE</span></div>
                <div class="metric-footnote">{lin_mae:.4f} → {rf_mae:.4f} kW (-{rf_vs_dummy_pct:.1f}% vs Dummy).</div>
            </div>
            <div class="apple-card" style="margin-bottom:0; border-top: 2px solid #38bdf8;">
                <div class="metric-caption" style="color:#38bdf8;">Day-Ahead NWP vs Geometry Only</div>
                <div class="metric-hero" style="color:#38bdf8;">-26% to -51%</div>
                <div class="metric-footnote">Hourly MAE cut across all 3 Lucknow homes (production pool).</div>
            </div>
            <div class="apple-card" style="margin-bottom:0; border-top: 2px solid #f59e0b;">
                <div class="metric-caption" style="color:#fbbf24;">Day-Ahead vs Matched ERA5 Gap</div>
                <div class="metric-hero" style="color:#fbbf24;">{gap_range}</div>
                <div class="metric-footnote">Expected NWP lead-time cost vs hindsight reanalysis.</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_key_takeaways(page_exp["takeaways"], mode=mode, max_simple=3)
    if mode != SIMPLE_MODE:
        render_page_explanation(page_exp, mode=mode)

    # Metric Glossary quick reference expander
    with st.expander("Metric quick reference (kW vs kWh, MAE, RMSE, R², WAPE, Uncertainty)", expanded=False):
        g_c1, g_c2 = st.columns(2)
        left_keys = ["kw_vs_kwh", "irradiance", "mae", "rmse", "r2", "wape"]
        right_keys = ["nmae", "residual", "persistence", "uncertainty", "specific_yield", "data_leakage"]
        with g_c1:
            for k in left_keys:
                st.markdown(f"- {format_metric_explanation(k, mode)}")
        with g_c2:
            for k in right_keys:
                st.markdown(f"- {format_metric_explanation(k, mode)}")

    # Organized Tabs Following the Scientific Story
    t_p1, t_res, t_da, t_ab, t_cases, t_conc = st.tabs(
        [
            "1. Phase I Utility ML & Detector",
            "2. Residential Historical ML & LOPO",
            "3. Day-Ahead Forecasting vs ERA5",
            "4. Feature Information Ablations",
            "5. Real-Data Case Studies (A–D)",
            "6. Honest Assessment & Limitations",
        ]
    )

    # =========================================================================
    # TAB 1: PHASE I UTILITY-SCALE ML VALUE & ANOMALY DETECTOR ABLATION
    # =========================================================================
    with t_p1:
        st.markdown("### Phase I: Utility-Scale Expected Power & Anomaly Detection (44 Inverters)")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("RF vs Dummy Baseline", f"-{rf_vs_dummy_pct:.1f}% MAE", f"0.2901 → {rf_mae:.4f} kW")
        k2.metric("RF vs Linear Irradiance", f"-{rf_vs_lin_pct:.1f}% MAE", f"{lin_mae:.4f} → {rf_mae:.4f} kW")
        k3.metric("Transient Noise Rejected", f"{p1['detector_component_ablation']['transient_candidate_intervals_rejected_by_persistence']} ints", "969 → 635 flagged ints")
        broad_a = p1["detector_component_ablation"].get("broad_low_output_subset_audit", {})
        k4.metric(
            "Broad Low-Output (66 inv-ints)",
            f"{broad_a.get('persistent_ge45m_flagged_combined', 15)}/66",
            f"Comb · ML {broad_a.get('persistent_ge45m_flagged_ml_only', 11)}/66 · Peer 0/66",
        )

        # 5-Model Benchmark Table + Chart
        c_left, c_right = st.columns([1.15, 1.0])
        with c_left:
            m_order = p1["model_order"]
            fig_p1 = go.Figure()
            bar_cols = ["#64748b", "#f59e0b", "#38bdf8", "#818cf8", "#10b981"]
            fig_p1.add_trace(
                go.Bar(
                    x=m_order,
                    y=[p1["test_metrics"][m]["mae"] for m in m_order],
                    marker_color=bar_cols,
                    text=[f"{p1['test_metrics'][m]['mae']:.4f} kW" for m in m_order],
                    textposition="outside",
                )
            )
            format_chart_dark_theme(fig_p1, height=350)
            fig_p1.update_layout(
                title="Phase I Held-Out Test MAE (kW, Lower is Better)",
                yaxis_title="Test MAE (kW)",
                yaxis=dict(range=[0, max(p1["test_metrics"][m]["mae"] for m in m_order) * 1.18]),
            )
            st.plotly_chart(fig_p1, use_container_width=True)
            render_chart_explainer(
                build_chart_explanation(
                    "ml_value_phase1_bar",
                    mode=mode,
                    stats={
                        "has_data": True,
                        "rf_vs_dummy_pct": rf_vs_dummy_pct,
                        "rf_vs_lin_pct": rf_vs_lin_pct,
                        "lin_mae": lin_mae,
                        "rf_mae": rf_mae,
                    },
                ),
                mode=mode,
                label_suffix="Phase I Baselines vs ML",
            )

        with c_right:
            rows_p1 = []
            for m in m_order:
                vm = p1["validation_metrics"][m]
                tm = p1["test_metrics"][m]
                rows_p1.append(
                    {
                        "Model": f"{m} ★" if m == "Random Forest" else m,
                        "Val MAE (kW)": vm["mae"],
                        "Test MAE (kW)": tm["mae"],
                        "Test RMSE (kW)": tm["rmse"],
                        "Test R²": tm["r2"],
                        "Test WAPE (%)": tm["wape_pct"],
                    }
                )
            st.dataframe(pd.DataFrame(rows_p1), use_container_width=True, hide_index=True)
            eq = p1["linear_irradiance_equation"]
            st.caption(
                f"Simple linear irradiance statistical baseline (univariate OLS fit strictly on Train—NOT a physics-based PV simulation such as pvlib): "
                f"`AC_POWER_KW = {eq['slope_kw_per_kwm2']:.4f} × IRRADIATION + ({eq['intercept_kw']:+.4f})`. "
                "Notice this simple linear baseline (0.1085 kW) slightly beat 10-feature Ridge (0.1120 kW), whereas nonlinear Random Forest cut Test MAE by 35.1%."
            )
            st.info(f"⚖️ **Honest Negative Result (Rejected Feature Set):** {p1['honest_negative_finding_weather_enrichment']['decision']}")

        # Operating Conditions Breakdown (Temperature + Irradiance + Plant)
        st.markdown("#### Model Error Across Operating Conditions (Random Forest vs. Simple Linear Irradiance)")
        oc1, oc2 = st.columns(2)
        with oc1:
            t_rows = []
            for lbl, d in p1["by_temperature_regime"].items():
                t_rows.append(
                    {
                        "Ambient Temp Regime": lbl,
                        "n": d["random_forest"]["sample_size"],
                        "Linear Irr MAE (kW)": d["linear_irradiance"]["mae"],
                        "Random Forest MAE (kW)": d["random_forest"]["mae"],
                        "RF Reduction (%)": f"{d['rf_vs_linear_mae_reduction_pct']:+.1f}%",
                        "RF R²": d["random_forest"]["r2"],
                    }
                )
            st.dataframe(pd.DataFrame(t_rows), use_container_width=True, hide_index=True)
        with oc2:
            g_rows = []
            for lbl, d in p1["by_generation_regime"].items():
                rf_m = d["random_forest"]
                lin_m = d["linear_irradiance"]
                red = (lin_m["mae"] - rf_m["mae"]) / lin_m["mae"] * 100.0 if lin_m["mae"] else 0.0
                g_rows.append(
                    {
                        "Solar Operating Condition": lbl,
                        "n": rf_m["sample_size"],
                        "Linear Irr MAE (kW)": lin_m["mae"],
                        "Random Forest MAE (kW)": rf_m["mae"],
                        "RF Reduction (%)": f"{red:+.1f}%",
                        "RF WAPE (%)": rf_m["wape_pct"],
                    }
                )
            st.dataframe(pd.DataFrame(g_rows), use_container_width=True, hide_index=True)

        # 4-Stage Anomaly Detector Component Comparison
        st.markdown("#### Anomaly Detector Component Comparison (ML Residual vs. Peer Cohort vs. Persistence)")
        st_df = pd.DataFrame(p1["detector_component_ablation"]["stages"])
        fig_det = go.Figure()
        fig_det.add_trace(
            go.Bar(
                x=st_df["stage"],
                y=st_df["alert_hours"],
                name="Flagged Inverter Alert-Hours",
                marker_color=["#38bdf8", "#0284c7", "#a78bfa", "#7c3aed", "#fb7185", "#10b981"],
                text=[f"{h:.1f} h" for h in st_df["alert_hours"]],
                textposition="outside",
            )
        )
        format_chart_dark_theme(fig_det, height=340)
        fig_det.update_layout(
            title="Flagged Alert-Hours Across Detector Configurations (Historical Held-Out Test)",
            yaxis_title="Inverter Alert-Hours",
            yaxis=dict(range=[0, max(st_df["alert_hours"]) * 1.18]),
        )
        st.plotly_chart(fig_det, use_container_width=True)
        st.dataframe(st_df, use_container_width=True, hide_index=True)
        if broad_a:
            st.info(
                f"🔍 **Audit of the 66 Candidate Broad Low-Output Inverter-Intervals (Not Verified Outages):** "
                f"Observed heuristic subset of original Phase I held-out test data ({broad_a['distinct_timestamps']} Plant 2 timestamps × {broad_a['distinct_inverters']} inverters "
                f"simultaneously ≤50 W under irradiance >0.3 kW/m²). Pre-persistence: ML residual flagged **{broad_a['pre_persistence_flagged_ml']}/66**, "
                f"Peer Cohort flagged **{broad_a['pre_persistence_flagged_cohort']}/66**. After ≥45m persistence: ML Only flagged **{broad_a['persistent_ge45m_flagged_ml_only']}/66**, "
                f"Peer Only flagged **{broad_a['persistent_ge45m_flagged_cohort_only']}/66**, and Combined flagged **{broad_a['persistent_ge45m_flagged_combined']}/66**. "
                "No ground-truth fault labels exist; these are candidate broad low-output deviations, not confirmed physical outages."
            )
        render_chart_explainer(
            build_chart_explanation("ml_value_detector_ablation", mode=mode, stats={"has_data": True}),
            mode=mode,
            label_suffix="Detector Component Ablation",
        )
        st.warning(f"⚠️ **Epistemic Disclaimer:** {p1['detector_component_ablation']['epistemic_disclaimer']}")

    # =========================================================================
    # TAB 2: RESIDENTIAL HISTORICAL EXPECTED-GENERATION ML VALUE & LOPO
    # =========================================================================
    with t_res:
        st.markdown("### Phase III: Residential Historical Expected-Generation ML (3 Lucknow Homes, ERA5)")
        res_rows = []
        for pid, d in rh["per_plant_value"].items():
            imp = d["improvement_vs_time_of_day"]
            res_rows.append(
                {
                    "Plant": f"{pid} ({d['installed_dc_kwp']:.0f} kWp)",
                    "Val-Selected Model": d["selected_model"],
                    "Time-of-Day Oct MAE": d["baseline_test_metrics"]["mae_kwh"],
                    "Selected ML Oct MAE": d["selected_test_metrics"]["mae_kwh"],
                    "MAE Change vs Baseline": f"{imp['relative_mae_reduction_pct']:+.1f}%",
                    "Selected Oct R²": d["selected_test_metrics"]["r2"],
                    "Simpler Ridge Oct MAE": d["ridge_oct_mae_kwh"],
                    "Simpler Ridge Oct R²": d["ridge_oct_r2"],
                }
            )
        st.dataframe(pd.DataFrame(res_rows), use_container_width=True, hide_index=True)

        for pid, d in rh["per_plant_value"].items():
            if d["simpler_ridge_beat_selected_on_oct_test"]:
                st.warning(f"⚖️ **Honest Complexity Caveat (`{pid}`):** {d['honest_note']}")
            else:
                st.success(f"✅ **`{pid}`:** {d['honest_note']}")

        c_r1, c_r2 = st.columns(2)
        with c_r1:
            st.markdown("#### Performance Across Weather Regimes (Val + Test, All 3 Homes)")
            w_rows = [
                {
                    "Weather Regime": reg,
                    "Hours": m["n_hours"],
                    "MAE (kWh)": m["mae_kwh"],
                    "NMAE (% DC)": m["nmae_pct_dc_kwp"],
                    "R²": m["r2"],
                    "WAPE (%)": m["wape_pct"],
                }
                for reg, m in rh.get("weather_regime_oos", {}).items()
            ]
            st.dataframe(pd.DataFrame(w_rows), use_container_width=True, hide_index=True)
        with c_r2:
            st.markdown("#### Low vs. High Irradiance (October Held-Out Test)")
            gr_rows = [
                {
                    "Irradiance Regime": reg,
                    "Hours": m["n_hours"],
                    "MAE (kWh)": m["mae_kwh"],
                    "NMAE (% DC)": m["nmae_pct_dc_kwp"],
                    "R²": m["r2"],
                    "WAPE (%)": m["wape_pct"],
                }
                for reg, m in rh.get("generation_regime_oct_test", {}).items()
            ]
            st.dataframe(pd.DataFrame(gr_rows), use_container_width=True, hide_index=True)

        st.markdown("#### Cross-Plant Generalization (Leave-One-Plant-Out — Zero `plant_id`, Zero Target Leakage)")
        lopo = rh["cross_plant_lopo"]
        lopo_rows = [
            {
                "Fold": f"Train {'+'.join(f['train_plants'])} → Test {f['held_out_plant']} ({f['held_out_dc_kwp']:.0f} kWp)",
                "Train-Only Model": f["internal_val_selected_model"],
                "Unseen MAE (kWh)": f["selected_model_unseen_test_metrics"]["mae_kwh"],
                "NMAE (% DC)": f["selected_model_unseen_test_metrics"]["nmae_pct_dc_kwp"],
                "Unseen R²": f["selected_model_unseen_test_metrics"]["r2"],
                "Unseen WAPE (%)": f["selected_model_unseen_test_metrics"]["wape_pct"],
            }
            for f in lopo.get("folds", [])
        ]
        st.dataframe(pd.DataFrame(lopo_rows), use_container_width=True, hide_index=True)
        st.caption(
            f"**Scope Honesty:** {lopo.get('preliminary_warning', 'Preliminary local transfer evidence from 3 Lucknow rooftops only—does NOT establish nationwide generalization.')}"
        )

    # =========================================================================
    # TAB 3: DAY-AHEAD FORECASTING ML VALUE (MATCHED :30 IST PARITY)
    # =========================================================================
    with t_da:
        st.markdown("### Day-Ahead Forecasting (ECMWF IFS HRES) vs. Matched Retrospective ERA5 Reference")
        st.info(
            "**Crucial Distinction:** Historical ERA5 reanalysis uses retrospective weather known *after* the day has occurred. "
            "Day-Ahead ECMWF IFS forecasting uses archived weather forecasts initialized at **D-1 06:00 UTC** (assumed available by **D-1 18:00 IST**, 13–36 h lead). "
            "**The value of day-ahead forecasting is NOT beating hindsight reanalysis—its value is delivering a usable prediction before the target day begins.**"
        )

        homes = [h for h in ("HOME_001", "HOME_002", "HOME_003") if h in da["per_plant_value"]]
        fig_da = go.Figure()
        fig_da.add_trace(
            go.Bar(
                x=homes,
                y=[da["per_plant_value"][h]["time_of_day_test_metrics"]["mae_kwh"] for h in homes],
                name="Time-of-Day Baseline",
                marker_color="#64748b",
            )
        )
        fig_da.add_trace(
            go.Bar(
                x=homes,
                y=[da["per_plant_value"][h]["day_ahead_test_metrics"]["mae_kwh"] for h in homes],
                name="Day-Ahead ECMWF IFS (Pre-Day)",
                marker_color="#818cf8",
            )
        )
        fig_da.add_trace(
            go.Bar(
                x=homes,
                y=[da["per_plant_value"][h]["matched_era5_test_metrics"]["mae_kwh"] for h in homes],
                name="Matched ERA5 Ref (Hindsight)",
                marker_color="#f59e0b",
            )
        )
        format_chart_dark_theme(fig_da, height=380)
        fig_da.update_layout(
            barmode="group",
            title=dict(text="Identical October Test Intervals (:30 IST): Hourly MAE (kWh, Lower is Better)", y=0.97),
            margin=dict(l=14, r=14, t=78, b=28),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            yaxis_title="Hourly MAE (kWh)",
        )
        st.plotly_chart(fig_da, use_container_width=True)
        render_chart_explainer(
            build_chart_explanation("ml_value_day_ahead_vs_era5", mode=mode, stats={"has_data": True}),
            mode=mode,
            label_suffix="Day-Ahead vs Matched ERA5",
        )

        da_rows = []
        for h in homes:
            d = da["per_plant_value"][h]
            tod_m = d["time_of_day_test_metrics"]
            ifs_m = d["day_ahead_test_metrics"]
            era_m = d["matched_era5_test_metrics"]
            u_d = d["empirical_uncertainty_daily"]
            da_rows.append(
                {
                    "Plant": h,
                    "Val-Selected Model": d["selected_model"].replace(" (ECMWF IFS)", ""),
                    "ToD hMAE": tod_m["mae_kwh"],
                    "Day-Ahead hMAE": ifs_m["mae_kwh"],
                    "Matched ERA5 hMAE": era_m["mae_kwh"],
                    "Gap vs ERA5": f"+{d['matched_era5_hmae_deterioration_pct']:.1f}%",
                    "Day-Ahead R²": ifs_m["r2"],
                    "Daily MAE / WAPE": f"{ifs_m['daily_mae_kwh']:.2f} kWh / {ifs_m['daily_wape_pct']:.1f}%",
                    "80% Cov (Width)": f"{u_d.get('80pct', {}).get('empirical_coverage_pct', 0):.1f}% ({u_d.get('80pct', {}).get('mean_width_kwh', 0):.1f} kWh)",
                }
            )
        st.dataframe(pd.DataFrame(da_rows), use_container_width=True, hide_index=True)
        st.caption(da["uncertainty_summary"]["calibration_note"])

        st.markdown("#### Diagnostic Cycle Comparison (`D-1 06:00 UTC` vs `D-1 00:00 UTC`)")
        st.caption(
            f"Run availability: **{da['diagnostic_00z_vs_06z']['both_availability']}**. "
            f"{da['diagnostic_00z_vs_06z']['note']} Production configuration kept at `D-1 06:00 UTC`."
        )

    # =========================================================================
    # TAB 4: FEATURE INFORMATION-VALUE ABLATIONS (ALL 3 TIERS)
    # =========================================================================
    with t_ab:
        st.markdown("### Feature Information-Value Ablation Experiments (Zero Leakage, Chronological Splits)")
        st.caption(
            "Removing feature blocks one at a time proves WHICH information drives accuracy—and reveals where extra features add noise rather than signal."
        )

        # Tier 1: Phase I Feature Ablation
        st.markdown("#### 1. Phase I Utility-Scale Feature Progression (Random Forest)")
        p1_ab_rows = [
            {
                "Feature Block": lbl,
                "Features (#)": len(r["features"]),
                "Val MAE (kW)": r["val_metrics"]["mae"],
                "Test MAE (kW)": r["test_metrics"]["mae"],
                "Test R²": r["test_metrics"]["r2"],
                "Test WAPE (%)": r["test_metrics"]["wape_pct"],
            }
            for lbl, r in p1["feature_information_ablation"].items()
        ]
        st.dataframe(pd.DataFrame(p1_ab_rows), use_container_width=True, hide_index=True)
        render_chart_explainer(
            build_chart_explanation(
                "ml_value_feature_ablation",
                mode=mode,
                stats={
                    "has_data": True,
                    "tier": "Phase I Utility Feature Progression",
                    "summary_text": (
                        "Adding module/ambient temperatures improved Test MAE from 0.0786 to 0.0753 kW (R² 0.7154 → 0.7516), "
                        "and adding plant/inverter identity delivered the strongest validation gain (Val MAE 0.1440 → 0.1055 kW; Test MAE 0.0704 kW)."
                    ),
                },
            ),
            mode=mode,
            label_suffix="Phase I Feature Ablation",
        )

        # Tier 2 & 3 side-by-side: Residential ERA5 & Day-Ahead ECMWF Feature Ablation
        ab_c1, ab_c2 = st.columns(2)
        with ab_c1:
            st.markdown("#### 2. Residential ERA5 Information Ablation (Exact Production Pool)")
            rh_ab_rows = []
            for pid, grp in rh.get("feature_information_ablation", {}).items():
                for gname, gm in grp.items():
                    rh_ab_rows.append(
                        {
                            "Plant": pid,
                            "Feature Set": gname,
                            "Val-Picked": gm["val_selected_estimator"],
                            "Oct h": gm.get("n_test_hours", "—"),
                            "Oct hMAE": gm["test_mae_kwh"],
                            "Oct R²": gm["test_r2"],
                        }
                    )
            st.dataframe(pd.DataFrame(rh_ab_rows), use_container_width=True, hide_index=True)
            render_chart_explainer(
                build_chart_explanation(
                    "ml_value_feature_ablation",
                    mode=mode,
                    stats={
                        "has_data": True,
                        "tier": "Residential ERA5 Information Ablation (Production-Parity Protocol)",
                        "summary_text": (
                            "Using the exact production residential pool (Ridge, RF, HistGB; Sept Val selection), removing ERA5 weather more than doubled hourly MAE on HOME_001 (0.3175 → 0.7750 kWh) "
                            "and HOME_002 (0.1972 → 0.4073 kWh). Full ERA5 + Geometry matches production Experiment A bit-for-bit on all three homes."
                        ),
                    },
                ),
                mode=mode,
                label_suffix="Residential ERA5 Ablation",
            )

        with ab_c2:
            st.markdown("#### 3. Day-Ahead ECMWF IFS Ablation (Exact Production Pool & 18:00 IST Cutoff)")
            da_ab_rows = []
            for pid, grp in da.get("feature_information_ablation", {}).items():
                for gname, gm in grp.items():
                    da_ab_rows.append(
                        {
                            "Plant": pid,
                            "Feature Set": gname,
                            "Val-Picked": gm["val_selected_estimator"],
                            "Oct h / Clean d": f"{gm.get('n_test_hours', '—')} / {gm.get('n_test_complete_clean_days', '—')}",
                            "Oct hMAE": gm["test_mae_kwh"],
                            "Oct dMAE": gm["test_daily_mae_kwh"],
                        }
                    )
            st.dataframe(pd.DataFrame(da_ab_rows), use_container_width=True, hide_index=True)
            render_chart_explainer(
                build_chart_explanation(
                    "ml_value_feature_ablation",
                    mode=mode,
                    stats={
                        "has_data": True,
                        "tier": "Day-Ahead ECMWF IFS Ablation (Production-Parity Protocol)",
                        "summary_text": (
                            "Evaluated on identical production rows (train 1,660/1,682/1,282; Oct test 339/360/285 h; clean days 27/29/5) with train-fitted median imputation. "
                            "Adding ECMWF NWP forecasts cuts hourly MAE by 26.3%–50.6% vs geometry alone (HOME_001: 0.7448→0.3677, HOME_002: 0.3767→0.1881, HOME_003: 0.3807→0.2806). "
                            "Group 3 (with lags) matches production bit-for-bit (0.3853 / 0.2156 / 0.2813 kWh); adding D-1 site lags shifted HOME_001/002 validation selection from RF to Ridge and slightly increased October hourly MAE across all three homes."
                        ),
                    },
                ),
                mode=mode,
                label_suffix="Day-Ahead Feature Ablation",
            )

    # =========================================================================
    # TAB 5: FOUR VERIFIED REAL-DATA CASE STUDIES (A, B, C, D)
    # =========================================================================
    with t_cases:
        st.markdown("### Real-Data Case Studies (Strictly Verified Project Records)")

        ca = cases["case_a_utility"]
        st.markdown(f"#### {ca['title']}")
        st.markdown(
            f"""
            <div class="apple-card" style="border-left:3px solid #f43f5e;">
                <div style="font-size:0.84rem; color:#cbd5e1; line-height:1.6;">
                    <strong>Observed:</strong> {ca['observed']}<br>
                    <strong>ML + Peer Complementarity:</strong> {ca['how_expected_and_peer_worked']}<br>
                    <strong>Persistence Impact:</strong> {ca['why_persistence_mattered']}<br>
                    <span style="color:#fbbf24;"><strong>What Cannot Be Confirmed:</strong> {ca['what_cannot_be_confirmed']}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        cb = cases["case_b_sept_weather"]
        st.markdown(f"#### {cb['title']}")
        st.markdown(
            f"""
            <div class="apple-card" style="border-left:3px solid #38bdf8;">
                <div style="font-size:0.84rem; color:#cbd5e1; line-height:1.6;">
                    <strong>Classification:</strong> <span class="pill pill-replay">{cb['classification']}</span><br>
                    <strong>Observed Across All 3 Homes:</strong> {cb['observed']}<br>
                    <strong>ERA5 Weather Evidence:</strong> {cb['weather_evidence']}<br>
                    <strong>Recovery:</strong> {cb['recovery']}<br>
                    <span style="color:#fbbf24;"><strong>What Cannot Be Confirmed:</strong> {cb['what_cannot_be_confirmed']}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        cc = cases["case_c_honest_wins_losses"]
        st.markdown(f"#### {cc['title']}")
        wc1, wc2 = st.columns(2)
        with wc1:
            wins_li = "".join(f"<li style='margin-bottom:6px;'>{w}</li>" for w in cc["wins"])
            st.markdown(
                f"""
                <div class="apple-card" style="height:100%; border-left:3px solid #10b981;">
                    <div style="font-weight:600; color:#34d399; margin-bottom:8px;">✅ Where ML Clearly Outperformed Simpler Baselines</div>
                    <ul style="font-size:0.82rem; color:#cbd5e1; line-height:1.55; padding-left:16px;">{wins_li}</ul>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with wc2:
            loss_li = "".join(f"<li style='margin-bottom:6px;'>{w}</li>" for w in cc["losses_and_caveats"])
            st.markdown(
                f"""
                <div class="apple-card" style="height:100%; border-left:3px solid #f59e0b;">
                    <div style="font-weight:600; color:#fbbf24; margin-bottom:8px;">⚖️ Where ML Performed Worse or Was Rejected</div>
                    <ul style="font-size:0.82rem; color:#cbd5e1; line-height:1.55; padding-left:16px;">{loss_li}</ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

        cd = cases["case_d_day_ahead_oct15"]
        st.markdown(f"#### {cd['title']}")
        st.markdown(
            f"""
            <div class="apple-card" style="border-left:3px solid #818cf8;">
                <div style="font-size:0.84rem; color:#cbd5e1; line-height:1.6;">
                    <strong>Issue Provenance:</strong> Issued <code>{cd['forecast_issue_time_ist']}</code> from archived run <code>{cd['nwp_run_init_utc']}</code> for target day <code>{cd['target_date']}</code>.<br>
                    <strong>11 kWp Portfolio Result:</strong> Forecast <strong>{cd['portfolio_forecast_kwh']} kWh</strong> vs Actual <strong>{cd['portfolio_actual_kwh']} kWh</strong>
                    (Error: <strong>{cd['portfolio_error_kwh']:+.2f} kWh</strong>; 80% Empirical Band: <strong>{cd['portfolio_80pct_band_kwh'][0]}–{cd['portfolio_80pct_band_kwh'][1]} kWh</strong>).<br>
                    <strong>Why Useful Despite Error:</strong> {cd['why_useful_despite_error']}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if cd.get("per_plant_breakdown"):
            st.dataframe(pd.DataFrame(cd["per_plant_breakdown"]), use_container_width=True, hide_index=True)

    # =========================================================================
    # TAB 6: PRACTICAL VALUE, LIMITATIONS & HONEST FINAL VERDICT
    # =========================================================================
    with t_conc:
        st.markdown("### What Is ML vs. Rule-Based — And What Can This Project Honestly Claim?")
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown(
                """
                <div class="apple-card" style="height:100%; border-left:3px solid #38bdf8;">
                    <div style="font-weight:600; color:#38bdf8; margin-bottom:8px;">🤖 Machine Learning Components</div>
                    <ul style="font-size:0.83rem; color:#cbd5e1; line-height:1.6; padding-left:18px;">
                        <li><strong>Phase I Expected Power Regression:</strong> 10-feature Random Forest mapping irradiance, temperatures, diurnal/seasonal cycles &amp; inverter identity to expected AC power (kW).</li>
                        <li><strong>Phase III Residential ERA5 Diagnostics:</strong> Capacity-scaled Ridge / Random Forest / HistGradientBoosting mapping ~11 km reanalysis + solar geometry to expected hourly yield (kWh/kWp).</li>
                        <li><strong>Day-Ahead ECMWF IFS Forecasting:</strong> Capacity-scaled Ridge / RF / HistGB mapping archived 06:00 UTC NWP forecasts + geometry + pre-18:00 IST lags to next-day hourly generation.</li>
                        <li><strong>Cold-Start Cross-Site LOPO:</strong> Multi-home pooled ML transferring across unseen Lucknow rooftops (3 kWp &harr; 5 kWp).</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with col_b:
            st.markdown(
                """
                <div class="apple-card" style="height:100%; border-left:3px solid #f59e0b;">
                    <div style="font-weight:600; color:#fbbf24; margin-bottom:8px;">📐 Statistical &amp; Rule-Based Components</div>
                    <ul style="font-size:0.83rem; color:#cbd5e1; line-height:1.6; padding-left:18px;">
                        <li><strong>Capacity-Normalized Peer Cohort:</strong> Non-ML median peer power scaled by 99.5th-percentile empirical capacity.</li>
                        <li><strong>Irradiance-Regime Threshold Calibration:</strong> 95th quantile of validation residuals on operating inverters.</li>
                        <li><strong>Persistence &amp; Gap Reset Filter:</strong> Deterministic &ge;3-interval (&ge;45 min) streak counter.</li>
                        <li><strong>Residential 533 Plant-Day Event Triage:</strong> Deterministic decision rules separating normal days, Wi-Fi/logger gaps, storm days, and insufficient evidence.</li>
                        <li><strong>Empirical Prediction Intervals:</strong> Validation residual quantiles clipped at 0.0 kWh.</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown(
            """
            <div class="apple-card" style="border-left:4px solid #10b981;">
                <div style="font-weight:700; color:#ffffff; margin-bottom:6px;">Honest Scientific Verdict</div>
                <div style="font-size:0.86rem; color:#cbd5e1; line-height:1.65;">
                    Machine learning is <strong>genuinely valuable</strong> in this project for three concrete jobs that simple rules cannot solve well:
                    (1) modeling nonlinear thermal + diurnal + inverter-level expected power (-35.1% MAE vs a simple linear irradiance statistical baseline in Phase I),
                    (2) generating individualized rooftop weather baselines without onsite pyranometers (-23% to -35% MAE on HOME_001/002 vs Time-of-Day), and
                    (3) producing forward-looking evening-before forecasts from archived NWP runs (-26.3% to -50.6% hourly MAE vs solar geometry alone under the production pool).<br><br>
                    Equally important, our evidence shows ML is <strong>not magic</strong>: it cannot prove hardware faults without maintenance logs,
                    simpler Ridge can outperform validation-selected trees on October test (e.g., HOME_003), gridded weather cannot beat onsite pyranometers, and 3 rooftops in one city
                    provide preliminary local transfer evidence—not nationwide proof.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
