"""
Three-Plant Residential Solar Intelligence Dashboard Renderer (Phase III).

Renders interactive multi-plant portfolio views across HOME_001 (5 kWp),
HOME_002 (3 kWp), and HOME_003 (3 kWp) using locally processed residential
datasets and verified JSON summaries while strictly preserving data-source
transparency and privacy (zero PII, zero exact addresses, zero serial numbers).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict

import numpy as np
import pandas as pd

from src.explanation_engine import (
    SIMPLE_MODE,
    build_chart_explanation,
    build_page_explanation,
)
from src.explanation_ui import (
    render_chart_explainer,
    render_key_takeaways,
    render_page_explanation,
    update_live_dashboard_context,
)


SUMMARY_JSON_PATH = Path("reports/residential_intelligence_summary.json")
DAY_AHEAD_SUMMARY_PATH = Path("reports/day_ahead_forecast_summary.json")
PROCESSED_DIR = Path("data/residential_portfolio/processed")

PLANT_COLORS = {
    "HOME_001": "#10b981",
    "HOME_002": "#38bdf8",
    "HOME_003": "#f59e0b",
}


def load_day_ahead_forecast_artifacts(
    summary_path: Path = DAY_AHEAD_SUMMARY_PATH,
    processed_dir: Path = PROCESSED_DIR,
) -> Dict[str, Any]:
    """Loads Day-Ahead ECMWF IFS forecasting backtest and uncertainty artifacts safely."""
    if not summary_path.exists():
        return {"is_available": False, "reason": "day_ahead_summary_missing"}
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"is_available": False, "reason": f"day_ahead_summary_corrupt: {exc}"}

    daily_path = processed_dir / "day_ahead_daily_test_intervals.parquet"
    hourly_path = processed_dir / "day_ahead_hourly_test_intervals.parquet"
    all_path = processed_dir / "day_ahead_all_predictions.parquet"

    return {
        "is_available": True,
        "summary": summary,
        "daily_test_df": pd.read_parquet(daily_path) if daily_path.exists() else pd.DataFrame(),
        "hourly_test_df": pd.read_parquet(hourly_path) if hourly_path.exists() else pd.DataFrame(),
        "all_24h_df": pd.read_parquet(all_path) if all_path.exists() else pd.DataFrame(),
    }


def load_residential_portfolio_artifacts(
    summary_path: Path = SUMMARY_JSON_PATH,
    processed_dir: Path = PROCESSED_DIR,
) -> Dict[str, Any]:
    """Loads Phase III processed portfolio summary and Parquet tables safely."""
    if not summary_path.exists():
        return {"is_available": False, "reason": "summary_missing"}

    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"is_available": False, "reason": f"summary_corrupt: {exc}"}

    daily_path = processed_dir / "portfolio_daily_generation.parquet"
    aligned_path = processed_dir / "portfolio_aligned_hourly.parquet"
    preds_path = processed_dir / "portfolio_hourly_predictions.parquet"
    lopo_path = processed_dir / "portfolio_lopo_predictions.parquet"

    daily_df = pd.read_parquet(daily_path) if daily_path.exists() else pd.DataFrame()
    aligned_df = pd.read_parquet(aligned_path) if aligned_path.exists() else pd.DataFrame()
    preds_df = pd.read_parquet(preds_path) if preds_path.exists() else pd.DataFrame()
    lopo_df = pd.read_parquet(lopo_path) if lopo_path.exists() else pd.DataFrame()

    return {
        "is_available": True,
        "summary": summary,
        "daily_df": daily_df,
        "aligned_df": aligned_df,
        "preds_df": preds_df,
        "lopo_df": lopo_df,
    }


def _fmt_ac_rating(val: Any) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "Unknown"
    return f"{float(val):.1f} kW AC"


def render_multi_plant_residential_dashboard(
    format_chart_dark_theme: Callable[..., Any],
    legacy_havells_res: Dict[str, Any],
    render_legacy_telemetry_fn: Callable[..., Any],
    mode: str = SIMPLE_MODE,
    embedded_in_diagnostics: bool = False,
) -> None:
    """Renders the streamlined Phase III Three-Plant Residential Diagnostics view."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    import streamlit as st

    artifacts = load_residential_portfolio_artifacts()
    da_artifacts = load_day_ahead_forecast_artifacts()

    if not embedded_in_diagnostics:
        st.markdown(
            """
            <div style="margin-bottom:10px;">
                <h1>Residential Solar Diagnostics</h1>
                <div style="font-size:0.98rem; color:#94a3b8;">
                    Historical generation, weather-adjusted performance, storm event auditing, and data quality across three Lucknow rooftops (11 kWp total, May–October 2026).
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if not artifacts.get("is_available", False):
        st.warning(
            "Phase III multi-plant residential portfolio artifacts have not been generated yet. "
            "Run `python scripts/run_residential_pipeline.py` to generate processed datasets and reports."
        )
        if legacy_havells_res.get("is_available", False):
            render_legacy_telemetry_fn(legacy_havells_res, format_chart_dark_theme)
        return

    summary = artifacts["summary"]
    plants_meta = summary.get("plants", summary.get("portfolio_summary", {}).get("plants", {}))
    val_reports = summary.get("validation_reports", summary.get("portfolio_summary", {}).get("validation_reports", {}))
    exp_a = summary["experiment_a_temporal"]
    exp_b = summary["experiment_b_cross_plant"]
    cross_comp = summary.get("cross_plant_comparison", {})
    event_h1 = summary.get("event_investigation", summary.get("sept_25_26_investigation", {}))
    event_port = summary.get("portfolio_event_investigation", {})
    weather_meta = summary.get("weather_metadata", {})

    plant_ids = sorted(plants_meta.keys())
    if not plant_ids:
        st.info("No active residential installations registered in the local portfolio yet.")
        return

    # -------------------------------------------------------------------------
    # Clean Installation Selector + Compact Metadata (Full Grid Details Collapsed in Simple Mode)
    # -------------------------------------------------------------------------
    selected_pid = st.selectbox(
        "Select Residential Installation",
        options=plant_ids,
        format_func=lambda pid: (
            f"{pid} — {plants_meta[pid]['installed_dc_kwp']:.0f} kWp "
            f"({plants_meta[pid].get('neighborhood', plants_meta[pid].get('city', 'Lucknow'))})"
        ),
        key="diag_res_plant_select",
        help="Switch between the three anonymised Lucknow rooftop installations (HOME_001, HOME_002, HOME_003).",
    )

    pmeta = plants_meta[selected_pid]
    prep = val_reports[selected_pid]
    seg = prep["integration_summary"]
    wmeta = weather_meta.get(selected_pid, {})
    per_plant_a = exp_a.get("per_plant_results", {}).get(selected_pid, {})
    sel_model_name = per_plant_a.get("selected_model", exp_a.get("selected_model", "Random Forest"))
    sel_te = per_plant_a.get("selected_test_metrics", exp_a["test_metrics"].get(sel_model_name, {}))

    lopo_fold = next(
        (f for f in exp_b.get("folds", []) if f.get("held_out_plant") == selected_pid),
        None,
    )

    is_rep_grid = bool(wmeta.get("is_representative_shared_point", False))
    coord_badge = (
        "Representative Shared Grid Point (uses HOME_002 local Lucknow weather cell — not exact rooftop coordinates)"
        if is_rep_grid
        else f"Approximate neighborhood ({pmeta.get('latitude', 0.0):.3f}°N, {pmeta.get('longitude', 0.0):.3f}°E)"
    )

    # -------------------------------------------------------------------------
    # Calm 3-Card Hero Metric Strip (Progressively Disclosed!)
    # -------------------------------------------------------------------------
    qa = prep.get("quantisation_audit", {})
    quant_lbl = "100 W step" if (qa.get("pct_nonzero_multiples_of_100w") or 0) >= 95 else "10 W step"

    st.markdown(
        f"""
        <div class="responsive-grid-3" style="margin-bottom: 16px;">
            <div class="apple-card" style="margin-bottom:0; border-top: 2px solid #10b981;">
                <div class="metric-caption" style="color:#34d399;">Trusted Generation ({prep['days_observed']} Days)</div>
                <div class="metric-hero" style="color:#34d399;">{seg['trusted_energy_kwh']:,.0f}<span class="metric-unit" style="color:#34d399;">kWh</span></div>
                <div class="metric-footnote">
                    Mean <strong>{prep.get('mean_daily_specific_yield_kwh_per_kwp', 0.0):.2f} kWh/kWp/day</strong> ({prep.get('mean_daily_energy_kwh', 0.0):.1f} kWh/day) · Peak {prep['peak_observed_power_kw']:.2f} kW.
                </div>
            </div>
            <div class="apple-card" style="margin-bottom:0; border-top: 2px solid #818cf8;">
                <div class="metric-caption" style="color:#a5b4fc;">Weather Model Fit (Oct Test)</div>
                <div class="metric-hero" style="color:#a5b4fc;">R² {sel_te.get('r2', 0.0):.3f}</div>
                <div class="metric-footnote">
                    {sel_model_name}: {sel_te.get('mae_kwh', 0.0):.3f} kWh/h avg miss ({sel_te.get('wape_pct', 0.0):.1f}% WAPE).
                </div>
            </div>
            <div class="apple-card" style="margin-bottom:0; border-top: 2px solid #38bdf8;">
                <div class="metric-caption" style="color:#38bdf8;">Telemetry Quality &amp; Gaps</div>
                <div class="metric-hero">{seg['daytime_communication_gaps']} <span class="metric-unit">Gaps &gt;10m</span></div>
                <div class="metric-footnote">
                    {prep['clean_primary_rows']:,} clean 5-min rows ({prep['start_timestamp'][:10]} → {prep['end_timestamp'][:10]}).
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if mode != SIMPLE_MODE:
        lopo_txt = (
            f"Unseen-plant LOPO ({lopo_fold['internal_val_selected_model']}): R² {lopo_fold['selected_model_unseen_test_metrics']['r2']:.3f}, "
            f"MAE {lopo_fold['selected_model_unseen_test_metrics']['mae_kwh']:.3f} kWh ({lopo_fold['selected_model_unseen_test_metrics']['nmae_pct_dc_kwp']:.2f}% DC)"
            if lopo_fold
            else "N/A"
        )
        st.caption(
            f"**Site Specs ({selected_pid}):** {pmeta.get('installed_dc_kwp'):.1f} kWp DC · Inverter AC: {_fmt_ac_rating(pmeta.get('inverter_ac_kw'))} · "
            f"Tilt/Azimuth: Unknown · Quantisation: {quant_lbl} · {coord_badge} · {lopo_txt}."
        )

    all_daily_df = artifacts["daily_df"]
    all_aligned_df = artifacts["aligned_df"]
    all_preds_df = artifacts["preds_df"]
    lopo_df = artifacts["lopo_df"]

    daily_df = all_daily_df[all_daily_df["plant_id"] == selected_pid].copy() if not all_daily_df.empty else pd.DataFrame()
    aligned_df = all_aligned_df[all_aligned_df["plant_id"] == selected_pid].copy() if not all_aligned_df.empty else pd.DataFrame()
    preds_df = all_preds_df[all_preds_df["plant_id"] == selected_pid].copy() if not all_preds_df.empty else pd.DataFrame()

    # Dynamic Residential Conclusion + Collapsed Page Guide (synchronized with matched ERA5 R²)
    da_r2_sel = None
    matched_era5_r2_sel = None
    default_port_fc = None
    default_port_act = None
    default_sel_fc = None
    default_sel_act = None
    default_dt = None
    if da_artifacts.get("is_available", False):
        da_bt_hdr = da_artifacts["summary"].get("temporal_backtest", {})
        da_r2_sel = da_bt_hdr.get("per_plant_results", {}).get(selected_pid, {}).get("selected_test_metrics", {}).get("r2")
        matched_era5_r2_sel = (
            da_artifacts["summary"]
            .get("matched_era5_reference", {})
            .get(selected_pid, {})
            .get("selected_test_metrics", {})
            .get("r2")
        )
        da_daily_hdr = da_artifacts["daily_test_df"]
        if not da_daily_hdr.empty:
            avail_d = sorted(da_daily_hdr["target_date"].unique().tolist())
            default_dt = "2026-10-15" if "2026-10-15" in avail_d else avail_d[-1]
            dr_hdr = da_daily_hdr[da_daily_hdr["target_date"] == default_dt]
            default_port_fc = float(dr_hdr["pred_daily_kwh"].sum()) if not dr_hdr.empty else None
            default_port_act = float(dr_hdr["actual_daily_kwh"].sum()) if not dr_hdr.empty else None
            ds_hdr = dr_hdr[dr_hdr["plant_id"] == selected_pid]
            if not ds_hdr.empty:
                default_sel_fc = float(ds_hdr["pred_daily_kwh"].iloc[0])
                default_sel_act = float(ds_hdr["actual_daily_kwh"].iloc[0])

    res_page_exp = build_page_explanation(
        "residential",
        mode=mode,
        context={
            "selected_pid": selected_pid,
            "installed_dc_kwp": float(pmeta.get("installed_dc_kwp", 3.0)),
            "chosen_date": default_dt,
            "port_fc_kwh": default_port_fc,
            "port_act_kwh": default_port_act,
            "sel_fc_kwh": default_sel_fc,
            "sel_act_kwh": default_sel_act,
            "era5_oct_r2": matched_era5_r2_sel if matched_era5_r2_sel is not None else sel_te.get("r2"),
            "da_oct_r2": da_r2_sel,
            "daytime_gaps": seg.get("daytime_communication_gaps"),
        },
    )
    update_live_dashboard_context(
        page_id="residential",
        page_title=f"Performance & Diagnostics — Residential ({selected_pid})",
        mode=mode,
        selected_plant=f"{selected_pid} ({pmeta.get('installed_dc_kwp', 0):.0f} kWp)",
        selected_date="May–Oct 2026",
        active_metrics={
            "trusted_energy_kwh": round(float(seg["trusted_energy_kwh"]), 1),
            "era5_oct_r2": sel_te.get("r2"),
            "matched_era5_r2": matched_era5_r2_sel,
            "day_ahead_oct_r2": da_r2_sel,
            "daytime_gaps": seg.get("daytime_communication_gaps"),
        },
        takeaways=res_page_exp["takeaways"],
    )
    render_key_takeaways(res_page_exp["takeaways"], mode=mode, max_simple=2)
    render_page_explanation(res_page_exp, mode=mode)

    # -------------------------------------------------------------------------
    # Clean 6 Historical Diagnostic Tabs (Day-Ahead Forecast now lives on Page 2!)
    # -------------------------------------------------------------------------
    tab_port, tab_home, tab_event, tab_quality, tab_ml, tab_detail = st.tabs(
        [
            "Portfolio & Per-kWp",
            f"{selected_pid}: Expected vs Actual",
            "Storm & Event Audit (533d)",
            "Data Quality & Gaps",
            "Model Benchmarks & LOPO",
            "7-Day Electrical Telemetry",
        ]
    )

    # =========================================================================
    # TAB 1: Three-Plant Portfolio Overview & Cross-Plant Weather Comparison
    # =========================================================================
    with tab_port:
        st.markdown("#### Three-Plant Lucknow Portfolio Summary (May–October 2026)")
        port_rows = []
        for pid in plant_ids:
            pm = plants_meta[pid]
            vr = val_reports[pid]
            sg = vr["integration_summary"]
            pa = exp_a.get("per_plant_results", {}).get(pid, {})
            tm = pa.get("selected_test_metrics", {})
            port_rows.append(
                {
                    "Plant ID": pid,
                    "DC Capacity (kWp)": pm["installed_dc_kwp"],
                    "Inverter AC": _fmt_ac_rating(pm.get("inverter_ac_kw")),
                    "Location": pm.get("neighborhood", pm.get("city")),
                    "Days": vr["days_observed"],
                    "Trusted Energy (kWh)": round(sg["trusted_energy_kwh"], 1),
                    "Mean Specific Yield (kWh/kWp/d)": vr.get("mean_daily_specific_yield_kwh_per_kwp"),
                    "Peak AC (W)": vr["peak_observed_power_w"],
                    "Peak (% DC)": vr.get("peak_pct_of_dc_capacity"),
                    "Daytime Gaps (>10m)": sg["daytime_communication_gaps"],
                    "Oct Test Model": pa.get("selected_model", "—"),
                    "Oct Test R²": tm.get("r2"),
                }
            )
        st.dataframe(pd.DataFrame(port_rows), use_container_width=True, hide_index=True)

        if not all_daily_df.empty:
            st.markdown("#### Daily Specific Yield Comparison (kWh / kWp DC) Under Shared Lucknow Weather")
            fig_cp = go.Figure()
            for pid in plant_ids:
                sub = all_daily_df[all_daily_df["plant_id"] == pid].sort_values("local_date")
                fig_cp.add_trace(
                    go.Scatter(
                        x=pd.to_datetime(sub["local_date"]),
                        y=sub["specific_yield_kwh_per_kwp"],
                        mode="lines",
                        name=f"{pid} ({plants_meta[pid]['installed_dc_kwp']:.0f} kWp)",
                        line=dict(color=PLANT_COLORS.get(pid, "#94a3b8"), width=1.9),
                        hovertemplate=f"{pid} | %{{x|%b %d}}<br>Specific Yield: %{{y:.2f}} kWh/kWp<extra></extra>",
                    )
                )
            format_chart_dark_theme(fig_cp, height=380)
            fig_cp.update_layout(
                yaxis_title="Daily Specific Yield (kWh / kWp DC)",
                xaxis_title="Date (May – October 2026)",
                hovermode="x unified",
            )
            st.plotly_chart(fig_cp, use_container_width=True)
            corr_map = cross_comp.get("daily_specific_yield_correlation", {})
            render_chart_explainer(
                build_chart_explanation(
                    "res_specific_yield_comparison",
                    mode=mode,
                    stats={
                        "has_data": not all_daily_df.empty,
                        "corr_h1_h2": float(corr_map.get("HOME_001", {}).get("HOME_002", 0.9624)),
                        "overlap_days": int(cross_comp.get("common_overlap_days", 165)),
                    },
                ),
                mode=mode,
                label_suffix="Three-Home Specific Yield Comparison",
            )

            # Monthly Specific Yield grouped bar chart + Common-window comparison
            c_m1, c_m2 = st.columns([1.45, 1.0])
            with c_m1:
                st.markdown("#### Monthly Specific Yield (kWh / kWp) by Installation")
                fig_mo = go.Figure()
                for pid in plant_ids:
                    ms = pd.DataFrame(val_reports[pid].get("monthly_summary", []))
                    if not ms.empty:
                        fig_mo.add_trace(
                            go.Bar(
                                x=ms["year_month"],
                                y=ms["specific_yield_kwh_per_kwp"],
                                name=f"{pid} ({plants_meta[pid]['installed_dc_kwp']:.0f} kWp)",
                                marker_color=PLANT_COLORS.get(pid, "#94a3b8"),
                                text=ms["specific_yield_kwh_per_kwp"].map(lambda v: f"{v:.0f}"),
                                textposition="outside",
                            )
                        )
                format_chart_dark_theme(fig_mo, height=340)
                fig_mo.update_layout(barmode="group", yaxis_title="Monthly Yield (kWh / kWp DC)")
                st.plotly_chart(fig_mo, use_container_width=True)
                render_chart_explainer(
                    build_chart_explanation("res_monthly_yield", mode=mode, stats={"has_data": True}),
                    mode=mode,
                    label_suffix="Monthly Specific Yield",
                )

            with c_m2:
                if cross_comp.get("available"):
                    st.markdown(
                        f"#### Common-Window Correlation ({cross_comp['common_overlap_days']} Days)"
                    )
                    corr_df = pd.DataFrame(cross_comp.get("daily_specific_yield_correlation", {}))
                    st.dataframe(corr_df.style.format("{:.4f}"), use_container_width=True)
                    st.caption(
                        "HOME_001 ↔ HOME_002 track Lucknow weather closely (r = 0.9624). "
                        "HOME_003's lower correlation (r ≈ 0.75–0.77) reflects 250 daytime communication gaps and truncated logger days, not confirmed hardware defects."
                    )
                    st.info(cross_comp.get("caveat", ""))

    # =========================================================================
    # TAB 2: Selected Home — Generation, Weather & Expected vs. Actual
    # =========================================================================
    with tab_home:
        if not daily_df.empty and not aligned_df.empty:
            w_daily = (
                aligned_df.groupby("local_date", as_index=False)
                .agg(
                    sw_kwh_m2=("shortwave_radiation_wm2", lambda s: float(s.sum()) / 1000.0),
                    precip_mm=("precipitation_mm", "sum"),
                    mean_cloud_pct=("cloud_cover_pct", "mean"),
                    mean_temp_c=("temperature_2m_c", "mean"),
                )
            )
            merged_daily = pd.merge(daily_df, w_daily, on="local_date", how="left")
            merged_daily["date_dt"] = pd.to_datetime(merged_daily["local_date"])

            st.markdown(f"#### {selected_pid}: Daily Actual Generation vs. Open-Meteo ERA5 Historical Weather")
            fig_dw = make_subplots(
                rows=2,
                cols=1,
                shared_xaxes=True,
                vertical_spacing=0.09,
                row_heights=[0.64, 0.36],
                specs=[[{"secondary_y": True}], [{"secondary_y": False}]],
                subplot_titles=(
                    f"{selected_pid} ({pmeta['installed_dc_kwp']:.0f} kWp): Daily Trusted Energy (kWh) vs. ERA5 Shortwave Radiation (kWh/m²)",
                    "ERA5 Historical Daily Precipitation (mm/day)",
                ),
            )
            bar_colors = [
                "#f43f5e" if str(d) in ("2026-09-25", "2026-09-26") else PLANT_COLORS.get(selected_pid, "#10b981")
                for d in merged_daily["local_date"]
            ]
            fig_dw.add_trace(
                go.Bar(
                    x=merged_daily["date_dt"],
                    y=merged_daily["trusted_energy_kwh"],
                    name="Actual Trusted Energy (kWh)",
                    marker_color=bar_colors,
                    hovertemplate="%{x|%b %d, %Y}<br>Actual: %{y:.2f} kWh<extra></extra>",
                ),
                row=1,
                col=1,
                secondary_y=False,
            )
            fig_dw.add_trace(
                go.Scatter(
                    x=merged_daily["date_dt"],
                    y=merged_daily["sw_kwh_m2"],
                    name="ERA5 Shortwave Radiation (kWh/m²)",
                    mode="lines",
                    line=dict(color="#fbbf24", width=1.9),
                    hovertemplate="%{x|%b %d, %Y}<br>Shortwave: %{y:.2f} kWh/m²<extra></extra>",
                ),
                row=1,
                col=1,
                secondary_y=True,
            )
            fig_dw.add_trace(
                go.Bar(
                    x=merged_daily["date_dt"],
                    y=merged_daily["precip_mm"],
                    name="ERA5 Precipitation (mm)",
                    marker_color="#38bdf8",
                    hovertemplate="%{x|%b %d, %Y}<br>Rain: %{y:.1f} mm<extra></extra>",
                ),
                row=2,
                col=1,
            )
            format_chart_dark_theme(fig_dw, height=500)
            fig_dw.update_layout(
                margin=dict(t=82, b=36),
                legend=dict(orientation="h", yanchor="bottom", y=1.07, xanchor="center", x=0.5),
            )
            fig_dw.update_yaxes(title_text="Energy (kWh)", row=1, col=1, secondary_y=False)
            fig_dw.update_yaxes(title_text="Shortwave (kWh/m²)", row=1, col=1, secondary_y=True, color="#fbbf24")
            fig_dw.update_yaxes(title_text="Rain (mm)", row=2, col=1, color="#38bdf8")
            st.plotly_chart(fig_dw, use_container_width=True)
            render_chart_explainer(
                build_chart_explanation(
                    "res_daily_weather",
                    mode=mode,
                    stats={
                        "has_data": not merged_daily.empty,
                        "plant_id": selected_pid,
                        "days": int(len(merged_daily)),
                        "mean_kwh": float(merged_daily["trusted_energy_kwh"].mean()),
                    },
                ),
                mode=mode,
                label_suffix="Daily Generation vs ERA5 Weather",
            )

        # Hourly Expected vs Actual + Weather-Adjusted Deviations & Potential Shortfall
        if not preds_df.empty:
            st.markdown(f"#### {selected_pid}: Expected vs. Actual Generation, Deviations & Potential Shortfall")
            sp_meta = per_plant_a.get("split", {})
            split_labels = {
                "test": f"Held-Out Test ({sp_meta.get('test', {}).get('start', 'Oct')} → {sp_meta.get('test', {}).get('end', '')})",
                "validation": f"Validation ({sp_meta.get('val', {}).get('start', 'Sept')} → {sp_meta.get('val', {}).get('end', '')})",
                "train": f"Training ({sp_meta.get('train', {}).get('start', 'May')} → {sp_meta.get('train', {}).get('end', '')})",
                "all": f"All Clean Daylight Hours ({len(preds_df):,} h)",
            }
            split_choice = st.radio(
                "Evaluation Partition",
                options=["test", "validation", "train", "all"],
                format_func=lambda s: split_labels[s],
                horizontal=True,
                key=f"res_split_{selected_pid}",
            )
            view_pred = preds_df if split_choice == "all" else preds_df[preds_df["split"] == split_choice].copy()
            view_pred = view_pred.sort_values("hour_end_ts")

            actual_sum = float(view_pred["hourly_energy_kwh"].sum())
            expected_sum = float(view_pred["predicted_kwh"].sum())
            shortfall_sum = float(np.maximum(view_pred["predicted_kwh"] - view_pred["hourly_energy_kwh"], 0.0).sum())
            net_dev = actual_sum - expected_sum

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Actual Generation (Clean Hours)", f"{actual_sum:.1f} kWh")
            c2.metric(f"Expected ({sel_model_name})", f"{expected_sum:.1f} kWh")
            c3.metric("Net Actual − Expected", f"{net_dev:+.1f} kWh")
            c4.metric(
                "Gross Positive Shortfall",
                f"{shortfall_sum:.1f} kWh",
                help="Sum of hourly max(0, expected − actual). Reflects candidate weather-adjusted shortfall plus ERA5 reanalysis uncertainty, not confirmed hardware faults.",
            )

            # Aggregate to daily for clean multi-month readability, or hourly when <= 450 rows
            if len(view_pred) <= 450:
                fig_ep = go.Figure()
                fig_ep.add_trace(
                    go.Scatter(
                        x=view_pred["hour_end_ts"],
                        y=view_pred["hourly_energy_kwh"],
                        name="Actual Hourly Energy (kWh)",
                        mode="lines",
                        line=dict(color="#10b981", width=2.0),
                    )
                )
                fig_ep.add_trace(
                    go.Scatter(
                        x=view_pred["hour_end_ts"],
                        y=view_pred["predicted_kwh"],
                        name=f"Weather-Expected ({sel_model_name})",
                        mode="lines",
                        line=dict(color="#38bdf8", width=1.8, dash="dot"),
                    )
                )
                format_chart_dark_theme(fig_ep, height=360)
                fig_ep.update_layout(yaxis_title="Hourly Energy (kWh)", hovermode="x unified")
                st.plotly_chart(fig_ep, use_container_width=True)
            else:
                d_view = view_pred.groupby("local_date", as_index=False).agg(
                    actual_kwh=("hourly_energy_kwh", "sum"),
                    expected_kwh=("predicted_kwh", "sum"),
                )
                fig_ep = go.Figure()
                fig_ep.add_trace(
                    go.Scatter(
                        x=pd.to_datetime(d_view["local_date"]),
                        y=d_view["actual_kwh"],
                        name="Actual Daily Modeled Energy (kWh)",
                        mode="lines",
                        line=dict(color="#10b981", width=2.0),
                    )
                )
                fig_ep.add_trace(
                    go.Scatter(
                        x=pd.to_datetime(d_view["local_date"]),
                        y=d_view["expected_kwh"],
                        name=f"Weather-Expected Daily ({sel_model_name})",
                        mode="lines",
                        line=dict(color="#38bdf8", width=1.8, dash="dot"),
                    )
                )
                format_chart_dark_theme(fig_ep, height=360)
                fig_ep.update_layout(yaxis_title="Daily Energy (kWh)", hovermode="x unified")
                st.plotly_chart(fig_ep, use_container_width=True)

            render_chart_explainer(
                build_chart_explanation(
                    "res_expected_vs_actual",
                    mode=mode,
                    stats={
                        "has_data": not view_pred.empty,
                        "plant_id": selected_pid,
                        "split": split_choice,
                        "actual_sum": actual_sum,
                        "expected_sum": expected_sum,
                        "shortfall_sum": shortfall_sum,
                        "model": sel_model_name,
                    },
                ),
                mode=mode,
                label_suffix="Expected vs Actual Generation",
            )

            # Monthly summary table for selected installation
            ms_df = pd.DataFrame(prep.get("monthly_summary", []))
            if not ms_df.empty:
                st.markdown(f"#### {selected_pid}: Monthly Coverage & Energy Summary")
                st.dataframe(ms_df, use_container_width=True, hide_index=True)

    # =========================================================================
    # TAB 3: Experiment A (Temporal) & Experiment B (Leave-One-Plant-Out)
    # =========================================================================
    with tab_ml:
        st.info(
            "📌 **Methodological Scope**: Separate residential ML engine (independent from Phase I utility Random Forest). "
            "**Historical Reanalysis-Based Expected-Generation Modeling** (NOT day-ahead forecasting). "
            "Models predict capacity-normalised hourly yield (`kWh / kWp DC`) and rescale by `installed_dc_kwp`."
        )

        st.markdown(f"#### Experiment A — {selected_pid} Independent Temporal Benchmark (Train May–Aug / Val Sept / Test Oct)")
        if per_plant_a:
            rows_a = []
            for m_name in exp_a["models_evaluated"]:
                vm = per_plant_a["validation_metrics"][m_name]
                tm = per_plant_a["test_metrics"][m_name]
                rows_a.append(
                    {
                        "Model": f"{m_name} ★" if m_name == sel_model_name else m_name,
                        "Val MAE (kWh)": vm["mae_kwh"],
                        "Val NMAE (% DC)": vm["nmae_pct_dc_kwp"],
                        "Val R²": vm["r2"],
                        "Test MAE (kWh)": tm["mae_kwh"],
                        "Test NMAE (% DC)": tm["nmae_pct_dc_kwp"],
                        "Test RMSE (kWh)": tm["rmse_kwh"],
                        "Test R²": tm["r2"],
                        "Test WAPE (%)": tm["wape_pct"],
                        "Test Daily MAE (kWh)": tm["daily_mae_kwh"],
                    }
                )
            st.dataframe(pd.DataFrame(rows_a), use_container_width=True, hide_index=True)
            st.caption(
                f"Selection Rule: Strict lowest September Validation MAE selected **{sel_model_name}** for `{selected_pid}`. "
                "Held-out October test metrics were NEVER used to pick or tune models."
            )

        st.markdown("---")
        st.markdown("#### Experiment B — Three-Plant Leave-One-Plant-Out Cross-Plant Generalization")
        st.warning(f"⚠️ **Sample-Size Honesty**: {exp_b.get('preliminary_warning', '')}")

        if exp_b.get("folds"):
            lopo_rows = []
            for f in exp_b["folds"]:
                sm = f["selected_model_unseen_test_metrics"]
                lopo_rows.append(
                    {
                        "Experiment": f"Exp {f['experiment_number']}",
                        "Train Plants": " + ".join(f["train_plants"]),
                        "Unseen Held-Out Plant": f"{f['held_out_plant']} ({f['held_out_dc_kwp']:.0f} kWp)",
                        "Train-Only Selected Model": f["internal_val_selected_model"],
                        "Yield Gap vs Train": f"{f['specific_yield_gap_pct']:+.2f}%",
                        "Unseen MAE (kWh)": sm["mae_kwh"],
                        "Unseen MAE (kWh/kWp)": sm["mae_kwh_per_kwp"],
                        "NMAE (% DC)": sm["nmae_pct_dc_kwp"],
                        "RMSE (kWh)": sm["rmse_kwh"],
                        "R²": sm["r2"],
                        "WAPE (%)": sm["wape_pct"],
                        "Daily MAE (kWh)": sm["daily_mae_kwh"],
                        "Mean Bias (kWh)": sm["mean_bias_kwh"],
                    }
                )
            st.dataframe(pd.DataFrame(lopo_rows), use_container_width=True, hide_index=True)

            # Interactive grouped LOPO chart
            fig_lopo = go.Figure()
            fold_names = [f"Exp {f['experiment_number']}: Test {f['held_out_plant']}" for f in exp_b["folds"]]
            m_cols = ["#94a3b8", "#38bdf8", "#10b981", "#f59e0b"]
            for m_name, col in zip(exp_a["models_evaluated"], m_cols):
                fig_lopo.add_trace(
                    go.Bar(
                        x=fold_names,
                        y=[f["metrics_by_model"][m_name]["nmae_pct_dc_kwp"] for f in exp_b["folds"]],
                        name=m_name,
                        marker_color=col,
                        text=[f"{f['metrics_by_model'][m_name]['nmae_pct_dc_kwp']:.2f}%" for f in exp_b["folds"]],
                        textposition="outside",
                    )
                )
            format_chart_dark_theme(fig_lopo, height=370)
            fig_lopo.update_layout(
                barmode="group",
                yaxis_title="Unseen-Plant Hourly NMAE (% of DC kWp — Lower is Better)",
                margin=dict(t=72, b=36),
                legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="center", x=0.5),
                title=dict(text="Leave-One-Plant-Out Unseen-Plant Error Across All 4 Models", y=0.97),
            )
            st.plotly_chart(fig_lopo, use_container_width=True)
            render_chart_explainer(
                build_chart_explanation("res_lopo_bar", mode=mode, stats={"has_data": True}),
                mode=mode,
                label_suffix="Leave-One-Plant-Out Cross-Plant Error",
            )

        # Weather-regime error breakdown
        w_oos = exp_a.get("selected_model_val_plus_test_by_weather", {})
        if w_oos:
            st.markdown("#### Out-of-Sample Error by Weather Regime (Validation + Test, All 3 Plants)")
            w_rows = []
            for reg, m in w_oos.items():
                w_rows.append(
                    {
                        "Weather Regime": reg,
                        "Hours": m["n_hours"],
                        "MAE (kWh)": m["mae_kwh"],
                        "MAE (kWh/kWp)": m["mae_kwh_per_kwp"],
                        "NMAE (% DC)": m["nmae_pct_dc_kwp"],
                        "WAPE (%)": m["wape_pct"],
                        "R²": m["r2"],
                        "Mean Bias (kWh)": m["mean_bias_kwh"],
                    }
                )
            st.dataframe(pd.DataFrame(w_rows), use_container_width=True, hide_index=True)

    # =========================================================================
    # TAB 4: Real Event Investigation (Sept 25–26 + Portfolio Scan)
    # =========================================================================
    with tab_event:
        st.markdown("#### Case Study 1: September 25–26, 2026 Low-Generation Event (All Three Lucknow Homes)")
        if event_h1:
            concl = str(event_h1.get("evidence_based_conclusion", ""))
            st.success(concl if concl.startswith("Classified as") else f"**Classification: {event_h1.get('classification', 'Weather-consistent low generation')}** — {concl}")

            c_ev1, c_ev2 = st.columns(2)
            with c_ev1:
                ev_df = pd.DataFrame(event_h1.get("daily_window_comparison", []))
                if not ev_df.empty:
                    st.caption("HOME_001: Actual vs. Leak-Free Weather-Expected Energy (kWh)")
                    fig_ev = go.Figure()
                    fig_ev.add_trace(
                        go.Bar(x=ev_df["date"], y=ev_df["actual_trusted_kwh"], name="HOME_001 Actual (kWh)", marker_color="#10b981")
                    )
                    fig_ev.add_trace(
                        go.Bar(x=ev_df["date"], y=ev_df["weather_conditioned_expected_kwh"], name="Weather-Expected (kWh)", marker_color="#38bdf8")
                    )
                    format_chart_dark_theme(fig_ev, height=330)
                    fig_ev.update_layout(
                        barmode="group",
                        yaxis_title="Daily Energy (kWh)",
                        margin=dict(t=46, b=36),
                        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
                    )
                    st.plotly_chart(fig_ev, use_container_width=True)

            with c_ev2:
                sept_cp = pd.DataFrame(event_port.get("sept_25_26_cross_plant", []))
                if not sept_cp.empty:
                    st.caption("All 3 Lucknow Homes: Simultaneous Sept 25–26 Collapse & Recovery")
                    fig_scp = go.Figure()
                    for pid in plant_ids:
                        sub = sept_cp[sept_cp["plant_id"] == pid]
                        fig_scp.add_trace(
                            go.Bar(
                                x=sub["date"],
                                y=sub["specific_yield_kwh_per_kwp"],
                                name=f"{pid} (kWh/kWp)",
                                marker_color=PLANT_COLORS.get(pid, "#94a3b8"),
                            )
                        )
                    format_chart_dark_theme(fig_scp, height=330)
                    fig_scp.update_layout(
                        barmode="group",
                        yaxis_title="Specific Yield (kWh / kWp)",
                        margin=dict(t=46, b=36),
                        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
                    )
                    st.plotly_chart(fig_scp, use_container_width=True)

            render_chart_explainer(
                build_chart_explanation("res_sept_event", mode=mode, stats={"has_data": True}),
                mode=mode,
                label_suffix="Sept 25–26 Storm Investigation",
            )

        st.markdown("---")
        st.markdown("#### Case Study 2: Portfolio-Wide Plant-Day Classification (All 533 Audited Plant-Days)")
        all_pd_counts = event_port.get("all_plant_days_classification_counts", {})
        total_pd = event_port.get("total_plant_days_audited", sum(all_pd_counts.values()))
        flagged_pd = event_port.get("total_flagged_day_events", 0)
        if all_pd_counts:
            cc_cols = st.columns(5)
            short_labels = {
                "Normal / within expected operating range": "Normal (Unflagged)",
                "Data-quality or communication issue": "Data Quality / Gaps",
                "Insufficient evidence": "Insufficient Evidence",
                "Weather-consistent low generation": "Weather-Consistent Low",
                "Unexplained candidate underperformance": "Unexplained Dry-Sky",
            }
            for col, (cat, cnt) in zip(cc_cols, all_pd_counts.items()):
                col.metric(short_labels.get(cat, cat), f"{cnt} d")

            st.caption(
                f"Mutually exclusive sum: **{sum(all_pd_counts.values())} / {total_pd} observed plant-days** "
                f"(**{all_pd_counts.get('Normal / within expected operating range', 0)}** normal + **{flagged_pd}** flagged unusual days). "
                f"Midday zero-output streaks (≥30 min, 09:00–15:55): **{event_port.get('midday_zero_output_streaks_count', 0)}** detected. "
                "No event is labeled a confirmed inverter hardware failure without physical inspection or inverter fault logs."
            )

            e_tab1, e_tab2, e_tab3 = st.tabs(
                [
                    "📡 Data-Quality / Communication Gap Days",
                    "🌧️ Weather-Consistent Low Days",
                    "⚡ Midday Zero-Output Streaks (Candidate Grid/Inverter Trips)",
                ]
            )
            with e_tab1:
                cg = pd.DataFrame(event_port.get("top_communication_gap_events", []))
                if not cg.empty:
                    st.dataframe(cg, use_container_width=True, hide_index=True)
            with e_tab2:
                wc = pd.DataFrame(event_port.get("top_weather_consistent_events", []))
                if not wc.empty:
                    st.dataframe(wc, use_container_width=True, hide_index=True)
            with e_tab3:
                zs = pd.DataFrame(event_port.get("midday_zero_output_streaks", []))
                if not zs.empty:
                    st.dataframe(zs, use_container_width=True, hide_index=True)

    # =========================================================================
    # TAB 5: Data Quality, Quantisation, Gaps & Source Reconciliation
    # =========================================================================
    with tab_quality:
        st.markdown(f"#### {selected_pid}: Imported Export File Audit & Quantisation")
        fs_df = pd.DataFrame(prep.get("file_summaries", []))
        if not fs_df.empty:
            st.dataframe(fs_df, use_container_width=True, hide_index=True)

        q1, q2, q3, q4 = st.columns(4)
        q1.metric("Exact 5-min Cadence", f"{prep.get('exact_5min_intervals_pct', 0.0):.2f}%")
        q2.metric("Duplicates Removed", f"{prep.get('duplicate_timestamps_removed', 0):,}")
        q3.metric("Daytime Gaps (>10 min)", f"{seg.get('daytime_communication_gaps', 0)}")
        q4.metric("Excluded Daytime UB", f"{seg.get('excluded_daytime_energy_upper_bound_kwh', 0.0):.2f} kWh")

        gaps_detail = seg.get("excluded_daytime_gaps_detail", [])
        if gaps_detail:
            st.markdown(f"#### {selected_pid}: Excluded Daytime Communication Gaps (>10 min, Top 25)")
            st.dataframe(pd.DataFrame(gaps_detail[:25]), use_container_width=True, hide_index=True)

        rec = prep.get("counter_reconciliation", {})
        if rec.get("available"):
            st.markdown("#### HOME_001 Source Reconciliation: Plant-Level Excel vs. 63-Channel Inverter CSV (Oct 20–26)")
            ov = rec.get("timestamp_overlap_comparison", {})
            st.info(ov.get("source_selection_decision", ""))
            r1, r2, r3, r4 = st.columns(4)
            r1.metric("Canonical XLSX Trap (7d)", f"{rec['total_primary_trap_kwh']:.2f} kWh")
            r2.metric("Hardware Daily Counter (7d)", f"{rec['total_counter_daily_sum_kwh']:.2f} kWh")
            r3.metric("Diff vs Counter", f"{rec['total_diff_vs_counter_pct']:+.2f}%")
            r4.metric("Nearest-5m MAE (XLSX vs CSV)", f"{ov.get('nearest_5min_mae_w', 0.0):.1f} W")
            st.dataframe(pd.DataFrame(rec.get("daily_comparison", [])), use_container_width=True, hide_index=True)

    # =========================================================================
    # TAB 6: Detailed 7-Day Electrical & Thermal Telemetry (HOME_001 CSV)
    # =========================================================================
    with tab_detail:
        if legacy_havells_res.get("is_available", False):
            st.info(
                "This view presents the 63-channel Havells inverter CSV diagnostics for `HOME_001` (Oct 20–26, 2026: "
                "MPPT DC voltage/current, AC grid voltage/frequency, radiator temperature, and hardware kWh counters)."
            )
            render_legacy_telemetry_fn(legacy_havells_res, format_chart_dark_theme)
        else:
            st.info("Detailed 63-channel inverter CSV diagnostics are currently available for `HOME_001` only.")
