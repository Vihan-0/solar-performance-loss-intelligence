"""
Dedicated First-Class Page: Generation Forecast
Project: Adaptive Solar Performance & Loss Intelligence

Two cleanly separated modes:
1. Next-Day Forecast (Primary Operational Experience):
   - Retrieves tomorrow's exact D-1 06:00 UTC ECMWF IFS HRES (~9 km) single run
     via Open-Meteo Single Runs API (`https://single-runs-api.open-meteo.com/v1/forecast`).
   - Runs the independently validated No-Lag Operational ML models (`models/live_nolag/`).
   - Displays clear status badges (READY fresh/cached, RUN_NOT_YET_AVAILABLE,
     API_UNAVAILABLE, INCOMPLETE_WEATHER_DATA, MODEL_ARTIFACT_UNAVAILABLE, VALIDATION_FAILED).
   - Explicitly marks post-October predictions as experimental and does NOT fabricate
     validated live-season uncertainty bands or fake future actuals.
2. Historical Backtest (Preserved October 2026 Evaluation):
   - Preserves the complete archived May-Oct 2026 evaluation, October actual-vs-forecast
     comparison, September-calibrated empirical intervals for the lag-based production model,
     matched ERA5 parity, and cross-site LOPO tables.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from src.explanation_engine import SIMPLE_MODE, TECHNICAL_MODE
from src.explanation_ui import (
    render_chart_explainer,
    update_live_dashboard_context,
)
from src.live_forecasting import (
    DEFAULT_LIVE_MODELS_DIR,
    EXPERIMENTAL_SEASONAL_NOTICE,
    ForecastStatus,
    HOME_003_GRID_DISCLOSURE,
    NO_LIVE_UNCERTAINTY_NOTICE,
    build_previous_day_issued_notice,
    generate_live_next_day_forecast,
    get_available_operational_dates_ist,
    get_next_day_target_date_ist,
)
from src.residential_dashboard import (
    PLANT_COLORS,
    load_day_ahead_forecast_artifacts,
    load_residential_portfolio_artifacts,
)


def _describe_cloud_label(cloud_pct: float) -> str:
    if cloud_pct < 25.0:
        return "Mostly clear skies"
    if cloud_pct <= 65.0:
        return "Partly cloudy"
    return "Mostly cloudy / overcast"


def _load_nolag_manifest() -> Dict[str, Any]:
    mpath = DEFAULT_LIVE_MODELS_DIR / "manifest.json"
    if not mpath.exists():
        return {}
    try:
        return json.loads(mpath.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _build_simple_interpretation(
    selection_label: str,
    installed_kwp: float,
    expected_kwh: float,
    peak_hour_str: Optional[str],
    peak_kwh: Optional[float],
    clear_ref_kwh: Optional[float],
    cloud_pct: Optional[float],
    precip_mm: Optional[float],
    is_portfolio: bool,
    is_live: bool = False,
    shortwave_kwh_m2: Optional[float] = None,
    oct_clear_shortwave_kwh_m2: Optional[float] = None,
    day_phrase: Optional[str] = None,
) -> List[str]:
    """Generates short, honest, data-grounded plain-English statements strictly from actual forecast outputs."""
    day_word = day_phrase if day_phrase else ("tomorrow" if is_live else "on the selected day")
    lines: List[str] = []
    if is_portfolio:
        lines.append(
            f"The combined {installed_kwp:.0f} kWp residential cohort (3 Lucknow homes) is estimated to generate "
            f"approximately **{expected_kwh:.2f} kWh** {day_word}."
        )
    else:
        lines.append(
            f"The {installed_kwp:.0f} kWp **{selection_label}** installation is estimated to generate "
            f"approximately **{expected_kwh:.2f} kWh** {day_word}."
        )

    if peak_hour_str and peak_kwh is not None and peak_kwh > 0:
        lines.append(
            f"Hourly electricity generation is expected to peak around **{peak_hour_str} IST** "
            f"(about **{peak_kwh:.2f} kWh** during that hour)."
        )

    if is_live:
        if (
            shortwave_kwh_m2 is not None
            and oct_clear_shortwave_kwh_m2 is not None
            and oct_clear_shortwave_kwh_m2 > 0.5
        ):
            rad_ratio = shortwave_kwh_m2 / oct_clear_shortwave_kwh_m2
            if rad_ratio < 0.85:
                lines.append(
                    f"Forecast solar radiation (**{shortwave_kwh_m2:.2f} kWh/m²**) is lower than the clearer-weather "
                    f"October reference average ({oct_clear_shortwave_kwh_m2:.2f} kWh/m²), consistent with seasonal sun-angle "
                    "or weather differences; actual output can still vary with local haze, shading, or panel cleanliness."
                )
            elif rad_ratio > 1.08:
                lines.append(
                    f"Forecast solar radiation (**{shortwave_kwh_m2:.2f} kWh/m²**) is above the clearer-weather October reference "
                    f"({oct_clear_shortwave_kwh_m2:.2f} kWh/m²)."
                )
            else:
                lines.append(
                    f"Forecast solar radiation (**{shortwave_kwh_m2:.2f} kWh/m²**) is comparable to a clearer-weather October day "
                    f"({oct_clear_shortwave_kwh_m2:.2f} kWh/m²)."
                )
    elif clear_ref_kwh is not None and clear_ref_kwh > 0.5:
        ratio = expected_kwh / clear_ref_kwh
        if ratio < 0.82:
            lines.append(
                f"This estimate is notably lower than the clearer-weather October average "
                f"({clear_ref_kwh:.1f} kWh), consistent with reduced forecast sunlight."
            )
        elif ratio > 1.08:
            lines.append(
                f"This estimate is slightly above the clearer-weather October average "
                f"({clear_ref_kwh:.1f} kWh)."
            )
        else:
            lines.append(
                f"This estimate is close to a typical clearer-weather October day "
                f"(average around {clear_ref_kwh:.1f} kWh)."
            )

    if precip_mm is not None and precip_mm >= 1.0:
        lines.append(
            f"The weather forecast includes approximately **{precip_mm:.1f} mm** of rainfall, "
            "which increases forecast uncertainty."
        )
    elif cloud_pct is not None and cloud_pct >= 65.0:
        lines.append(
            f"Average daytime cloud cover is forecast near **{cloud_pct:.0f}%**, "
            "so actual output may vary if clouds move earlier or later than forecast."
        )
    return lines


def _render_live_unavailable_state(res: Dict[str, Any]) -> None:
    """Renders clear, honest status guidance whenever a live forecast cannot be generated."""
    import streamlit as st

    status = res["status"]
    prov = res.get("provenance", {})
    run_utc = prov.get("run_initialisation_utc", "D-1 06:00 UTC")
    run_ist = prov.get("run_initialisation_ist", "D-1 11:30 IST")
    target_date = res.get("target_date", "tomorrow")
    msg = res.get("message", "Forecast could not be generated.")

    status_titles = {
        ForecastStatus.RUN_NOT_YET_AVAILABLE: ("Forecast Run Not Yet Available", "#f59e0b", "pill-amber"),
        ForecastStatus.API_UNAVAILABLE: ("Weather API Temporarily Unavailable", "#f43f5e", "pill-rose"),
        ForecastStatus.INCOMPLETE_WEATHER_DATA: ("Incomplete Weather Forecast Data", "#f43f5e", "pill-rose"),
        ForecastStatus.MODEL_ARTIFACT_UNAVAILABLE: ("Operational Model Artifact Unavailable", "#f43f5e", "pill-rose"),
        ForecastStatus.VALIDATION_FAILED: ("Forecast Validation Failed", "#f43f5e", "pill-rose"),
    }
    title, accent, pill_cls = status_titles.get(
        status, ("Forecast Unavailable", "#f43f5e", "pill-rose")
    )

    extra_guidance = ""
    if status == ForecastStatus.RUN_NOT_YET_AVAILABLE:
        extra_guidance = (
            f"The required ECMWF IFS HRES run (<strong>{run_utc}</strong> / <strong>{run_ist}</strong>) "
            "may still be processing or publishing on Open-Meteo (typical global dissemination takes 4–6 hours after initialization). "
            "To preserve scientific validity, this system does <strong>not</strong> silently substitute a different weather model, "
            "a blended forecast, another run cycle, or archived October data."
        )
    elif status == ForecastStatus.API_UNAVAILABLE:
        extra_guidance = (
            "The Open-Meteo Single Runs API could not be reached or returned an error. "
            "No stale or synthetic prediction was substituted. Please use <strong>Refresh Next-Day Forecast</strong> to retry manually."
        )
    elif status == ForecastStatus.INCOMPLETE_WEATHER_DATA:
        extra_guidance = (
            "One or more required hourly timestamps (00:30–23:30 IST) or forecast weather variables were missing. "
            "The pipeline intentionally refuses to generate a prediction from incomplete weather inputs."
        )
    elif status == ForecastStatus.MODEL_ARTIFACT_UNAVAILABLE:
        extra_guidance = (
            "The persisted no-lag operational model artifact could not be loaded or failed schema verification. "
            "Run <code>python scripts/train_live_nolag_models.py</code> to regenerate verified artifacts."
        )
    else:
        extra_guidance = "Forecast timestamp alignment or feature schema verification did not pass."

    st.markdown(
        f"""
        <div class="apple-card" style="border-left: 4px solid {accent}; margin-top: 8px;">
            <div style="display:flex; flex-wrap:wrap; align-items:center; gap:10px; margin-bottom:10px;">
                <span class="pill {pill_cls}">STATUS: {status.value}</span>
                <span style="font-weight:600; font-size:1.0rem; color:#ffffff;">{title}</span>
            </div>
            <div style="font-size:0.9rem; color:#e2e8f0; line-height:1.6; margin-bottom:10px;">
                <strong>Target Date:</strong> {target_date} (Asia/Kolkata) &nbsp;·&nbsp;
                <strong>Requested Run:</strong> <code>{run_utc}</code> ({run_ist})
            </div>
            <div style="font-size:0.86rem; color:#cbd5e1; line-height:1.6; margin-bottom:8px;">
                {extra_guidance}
            </div>
            <div style="font-size:0.78rem; color:#94a3b8;">
                Detail: {msg}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_live_next_day_section(
    format_chart_dark_theme: Callable[..., Any],
    mode: str,
    plants_meta: Dict[str, Any],
    da_daily_ref: Optional[pd.DataFrame] = None,
) -> None:
    """Renders the primary Live Next-Day Solar Generation experience."""
    import plotly.graph_objects as go
    import streamlit as st

    plant_ids = sorted(plants_meta.keys()) if plants_meta else ["HOME_001", "HOME_002", "HOME_003"]
    total_dc_kwp = (
        sum(float(plants_meta[p]["installed_dc_kwp"]) for p in plant_ids)
        if plants_meta
        else 11.0
    )

    op_dates = get_available_operational_dates_ist()
    today_date_str = op_dates["today"]
    tomorrow_date_str = op_dates["tomorrow"]

    def _fmt_nice_date(iso_str: str) -> str:
        dt = pd.Timestamp(iso_str)
        return f"{dt.strftime('%B')} {dt.day}, {dt.year}"

    # Controls: Select Installation + Select Forecast Date (Tomorrow default, Today selectable) + Refresh
    install_options = ["PORTFOLIO"] + plant_ids
    date_options = [tomorrow_date_str, today_date_str]

    def _fmt_install(opt: str) -> str:
        if opt == "PORTFOLIO":
            return f"Entire Portfolio ({total_dc_kwp:.0f} kWp · 3 Homes)"
        cap = float(plants_meta[opt]["installed_dc_kwp"]) if opt in plants_meta else (5.0 if opt == "HOME_001" else 3.0)
        return f"{opt} ({cap:.0f} kWp)"

    def _fmt_op_date(opt: str) -> str:
        if opt == today_date_str:
            return f"Today — {_fmt_nice_date(opt)}"
        return f"Tomorrow — {_fmt_nice_date(opt)}"

    ctrl_c1, ctrl_c2, ctrl_c3 = st.columns([1.45, 1.35, 0.95])
    with ctrl_c1:
        selected_target = st.selectbox(
            "Select Installation",
            options=install_options,
            index=0,
            format_func=_fmt_install,
            key="live_forecast_install_select",
        )
    with ctrl_c2:
        selected_date_ist = st.selectbox(
            "Select Forecast Date",
            options=date_options,
            index=0,  # Tomorrow remains default for normal operation
            format_func=_fmt_op_date,
            key="live_forecast_date_select",
        )
    with ctrl_c3:
        st.markdown("<div style='height:27px;'></div>", unsafe_allow_html=True)
        refresh_clicked = st.button(
            "Refresh Forecast",
            type="primary",
            use_container_width=True,
            key="live_forecast_refresh_btn",
        )

    is_today_selected = selected_date_ist == today_date_str
    target_date_ist = selected_date_ist
    nice_target = _fmt_nice_date(target_date_ist)
    section_heading = (
        f"Today's Solar Generation ({nice_target})"
        if is_today_selected
        else f"Tomorrow's Solar Generation ({nice_target})"
    )
    section_subtitle = (
        "Full-day forecast issued the previous day from the eligible D-1 06:00 UTC ECMWF IFS HRES run and trained no-lag ML model."
        if is_today_selected
        else "Estimate how much electricity your solar installation may generate tomorrow using the latest eligible ECMWF weather forecast and a trained ML model."
    )

    st.markdown(
        f"""
        <div style="margin: 4px 0 10px 0;">
            <h2 style="margin-top:0.2rem !important; margin-bottom:0.25rem !important;">{section_heading}</h2>
            <div style="font-size:0.93rem; color:#94a3b8;">{section_subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Keep session cache per (selection, target_date) so Streamlit reruns never hammer the API
    state_key = f"_live_fc_result_{selected_target}_{target_date_ist}"
    live_res: Optional[Dict[str, Any]] = st.session_state.get(state_key)

    if refresh_clicked or live_res is None:
        with st.spinner(f"STATUS: {ForecastStatus.FETCHING.value} — Fetching ECMWF IFS HRES run for {target_date_ist}..."):
            live_res = generate_live_next_day_forecast(
                selection=selected_target,
                target_date_str=target_date_ist,
                force_refresh=bool(refresh_clicked),
            )
            # Only cache READY results in session state; errors remain retryable
            if live_res.get("status") == ForecastStatus.READY:
                st.session_state[state_key] = live_res
            else:
                st.session_state.pop(state_key, None)

    # Explicit Experimental Seasonal Notice (always visible, never hidden)
    st.markdown(
        f"""
        <div style="display:flex; flex-wrap:wrap; align-items:center; gap:10px; margin: 6px 0 12px 0;">
            <span class="pill pill-amber">EXPERIMENTAL OPERATIONAL FORECAST</span>
            <span style="font-size:0.82rem; color:#fcd34d;">{EXPERIMENTAL_SEASONAL_NOTICE}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if live_res["status"] != ForecastStatus.READY:
        _render_live_unavailable_state(live_res)
        return

    is_portfolio = bool(live_res["is_portfolio"])
    expected_kwh = float(live_res["expected_daily_kwh"])
    installed_kwp = float(live_res["installed_dc_kwp"])
    h_df = live_res["hourly_df"]
    w_sum = live_res["weather_summary"]
    prov = live_res["provenance"]
    peak_hr = live_res.get("peak_hour_ist")
    peak_kwh = live_res.get("peak_hour_kwh")

    # Freshness badge & provenance status bar (explicit previous-day issued status when viewing Today)
    if is_today_selected:
        status_pill_text = "DAY-AHEAD FORECAST ISSUED PREVIOUS DAY"
        status_pill_cls = "pill-indigo"
        full_day_notice = live_res.get("full_day_issued_notice") or build_previous_day_issued_notice(target_date_ist)
        st.markdown(
            f"""
            <div style="display:flex; flex-wrap:wrap; align-items:center; gap:10px; margin-bottom:10px; font-size:0.80rem; color:#94a3b8;">
                <span class="pill {status_pill_cls}">{status_pill_text}</span>
                <span><strong>Target:</strong> {live_res['target_date']} (IST)</span>
                <span>·</span>
                <span><strong>Issued Cutoff:</strong> {prov['intended_issue_cutoff_ist']}</span>
                <span>·</span>
                <span><strong>Run Init:</strong> <code>{prov['run_initialisation_utc']}</code> ({prov['run_initialisation_ist']})</span>
                <span>·</span>
                <span><strong>Retrieved:</strong> {prov['retrieval_timestamp_ist']} ({'Cached' if prov.get('from_cache') else 'Fresh'})</span>
                <span>·</span>
                <span><strong>Source:</strong> {prov['weather_model_label']}</span>
            </div>
            <div class="apple-subcard" style="border-left: 3px solid #818cf8; margin-bottom:14px; font-size:0.85rem; color:#e2e8f0; line-height:1.55;">
                {full_day_notice}
            </div>
            """,
            unsafe_allow_html=True,
        )
        fresh_label = f"{status_pill_text} (retrieved {prov['retrieval_timestamp_ist']})"
    else:
        fresh_label = (
            f"READY (Cached · retrieved {prov['retrieval_timestamp_ist']})"
            if prov.get("from_cache")
            else f"READY (Fresh · retrieved {prov['retrieval_timestamp_ist']})"
        )
        fresh_pill = "pill-indigo" if prov.get("from_cache") else "pill-emerald"
        st.markdown(
            f"""
            <div style="display:flex; flex-wrap:wrap; align-items:center; gap:10px; margin-bottom:14px; font-size:0.80rem; color:#94a3b8;">
                <span class="pill {fresh_pill}">{fresh_label}</span>
                <span><strong>Target:</strong> {live_res['target_date']} (IST)</span>
                <span>·</span>
                <span><strong>Source:</strong> {prov['weather_model_label']}</span>
                <span>·</span>
                <span><strong>Run Init:</strong> <code>{prov['run_initialisation_utc']}</code> ({prov['run_initialisation_ist']})</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Reference Historical October No-Lag Error Context (never a fake live interval!)
    manifest = _load_nolag_manifest()
    if is_portfolio:
        sum_oct_dmae = sum(float(r["oct_daily_mae_kwh"] or 0.0) for r in live_res.get("per_plant_breakdown", []))
        ref_card_val = f"±{sum_oct_dmae:.1f}"
        ref_card_unit = "kWh ref"
        ref_card_note = (
            "Sum of per-home October held-out daily MAE (no-lag model reference). "
            "No validated live-season uncertainty range is claimed outside May–Oct."
        )
    else:
        ref_err = live_res.get("historical_reference_error", {})
        oct_dmae = ref_err.get("oct_daily_mae_kwh")
        oct_hmae = ref_err.get("oct_hourly_mae_kwh")
        ref_card_val = f"±{oct_dmae:.2f}" if oct_dmae is not None else "N/A"
        ref_card_unit = "kWh/day ref"
        ref_card_note = (
            f"October held-out no-lag test MAE ({oct_hmae:.4f} kWh/h). "
            "Not a validated live-season prediction interval."
            if oct_hmae is not None
            else NO_LIVE_UNCERTAINTY_NOTICE
        )

    # Main Result Cards (3 Calm Cards — Responsive Grid)
    st.markdown(
        f"""
        <div class="responsive-grid-3" style="margin-bottom:16px;">
            <div class="apple-card" style="margin-bottom:0; border-top: 2px solid #38bdf8;">
                <div class="metric-caption" style="color:#38bdf8;">Expected Electricity Generation</div>
                <div class="metric-hero" style="font-size:2.45rem; color:#ffffff;">{expected_kwh:.2f} <span class="metric-unit">kWh</span></div>
                <div class="metric-footnote" style="color:#cbd5e1;">
                    Model estimate for <strong>{live_res['target_date']}</strong> ({'Entire Portfolio · 11 kWp' if is_portfolio else f"{selected_target} · {installed_kwp:.0f} kWp"}). Estimate only, not a guarantee.
                </div>
            </div>
            <div class="apple-card" style="margin-bottom:0; border-top: 2px solid #10b981;">
                <div class="metric-caption" style="color:#34d399;">Peak Generation Window</div>
                <div class="metric-hero" style="font-size:1.85rem; color:#34d399; padding-top:4px;">{peak_hr or 'Midday'} <span class="metric-unit" style="color:#34d399;">IST</span></div>
                <div class="metric-footnote">
                    Peak hour estimate: <strong>{peak_kwh:.2f} kWh/h</strong> · {_describe_cloud_label(w_sum['daytime_cloud_cover_pct'])} ({w_sum['shortwave_kwh_m2']:.2f} kWh/m²).
                </div>
            </div>
            <div class="apple-card" style="margin-bottom:0; border-top: 2px solid #f59e0b;">
                <div class="metric-caption" style="color:#fbbf24;">October Test Error Reference</div>
                <div class="metric-hero" style="font-size:1.85rem; color:#fbbf24; padding-top:4px;">{ref_card_val} <span class="metric-unit" style="color:#fbbf24;">{ref_card_unit}</span></div>
                <div class="metric-footnote">{ref_card_note}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Clear-weather October shortwave reference (for honest seasonal comparison)
    oct_clear_sw_ref = None
    if da_daily_ref is not None and not da_daily_ref.empty and "day_fc_shortwave_kwh_m2" in da_daily_ref.columns:
        clr_rows = da_daily_ref[da_daily_ref["day_fc_cloud_pct"] < 25.0]
        if not clr_rows.empty:
            oct_clear_sw_ref = float(clr_rows["day_fc_shortwave_kwh_m2"].mean())

    # Plain-English Interpretation
    day_phrase_str = (
        f"across the full day of {nice_target} (original previous-day forecast)"
        if is_today_selected
        else "tomorrow"
    )
    interp_lines = _build_simple_interpretation(
        selection_label="Entire Portfolio" if is_portfolio else selected_target,
        installed_kwp=installed_kwp,
        expected_kwh=expected_kwh,
        peak_hour_str=peak_hr,
        peak_kwh=peak_kwh,
        clear_ref_kwh=None,
        cloud_pct=w_sum["daytime_cloud_cover_pct"],
        precip_mm=w_sum["daily_precipitation_mm"],
        is_portfolio=is_portfolio,
        is_live=True,
        shortwave_kwh_m2=w_sum["shortwave_kwh_m2"],
        oct_clear_shortwave_kwh_m2=oct_clear_sw_ref,
        day_phrase=day_phrase_str,
    )
    if selected_target == "HOME_003" or is_portfolio:
        interp_lines.append(HOME_003_GRID_DISCLOSURE)

    interp_html = "".join(f"<li style='margin-bottom:5px; color:#e2e8f0;'>{line}</li>" for line in interp_lines)
    interp_html = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", interp_html)

    st.markdown(
        f"""
        <div class="apple-card" style="padding:16px 20px; margin-bottom:18px; border-left: 3px solid #38bdf8;">
            <div style="font-weight:600; font-size:0.95rem; color:#f8fafc; margin-bottom:8px;">What does this forecast mean?</div>
            <ul style="margin:0 0 0 18px; padding:0; font-size:0.86rem; line-height:1.6;">
                {interp_html}
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Sync live context for the Solar Intelligence Assistant
    update_live_dashboard_context(
        page_id="forecast",
        page_title=f"Next-Day Live Forecast ({'Entire Portfolio' if is_portfolio else selected_target})",
        mode=mode,
        selected_plant="Entire Portfolio (11 kWp)" if is_portfolio else f"{selected_target} ({installed_kwp:.0f} kWp)",
        selected_date=live_res["target_date"],
        active_metrics={
            "expected_tomorrow_kwh": expected_kwh,
            "peak_hour_ist": peak_hr,
            "peak_hour_kwh": peak_kwh,
            "forecast_status": fresh_label,
            "run_initialisation_utc": prov["run_initialisation_utc"],
            "model_configuration": prov["model_configuration"],
        },
        takeaways=[re.sub(r"\*\*(.+?)\*\*", r"\1", s) for s in interp_lines],
    )

    # One Clear 24-Hour Hourly Energy Chart (kWh per Hour — NO fabricated actuals!)
    hr_heading = (
        f"Full-Day Hourly Generation Forecast ({live_res['target_date']})"
        if is_today_selected
        else f"Tomorrow's Hourly Generation Forecast ({live_res['target_date']})"
    )
    st.markdown(f"### {hr_heading}")
    fig_live = go.Figure()
    fig_live.add_trace(
        go.Bar(
            x=h_df["hour_label_ist"],
            y=h_df["predicted_kwh"],
            name="Expected Hourly Generation (kWh)",
            marker=dict(color="rgba(56, 189, 248, 0.32)", line=dict(color="#38bdf8", width=1.2)),
            hovertemplate="Hour ending %{x} IST<br>Expected: %{y:.2f} kWh<extra></extra>",
        )
    )
    fig_live.add_trace(
        go.Scatter(
            x=h_df["hour_label_ist"],
            y=h_df["predicted_kwh"],
            mode="lines+markers",
            name="Hourly Forecast Curve (kWh/hour)",
            line=dict(color="#38bdf8", width=2.5),
            marker=dict(size=5),
            hoverinfo="skip",
        )
    )
    format_chart_dark_theme(fig_live, height=370)
    fig_live.update_layout(
        margin=dict(l=14, r=14, t=42, b=36),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        xaxis_title="Time of Day (IST · Hour Ending)",
        yaxis_title="Electricity Generated Each Hour (kWh)",
    )
    st.plotly_chart(fig_live, use_container_width=True)

    live_graph_exp = {
        "chart_id": "live_next_day_hourly_24h",
        "what_seeing": (
            f"Tomorrow's predicted hour-by-hour electricity generation (in kWh per hour) for "
            f"{'the 11 kWp residential cohort' if is_portfolio else selected_target} on {live_res['target_date']}, "
            f"computed from ECMWF IFS HRES run {prov['run_initialisation_utc']}."
        ),
        "how_to_read": (
            "Horizontal axis = local time of day (Asia/Kolkata, 00:30–23:30 IST). "
            "Vertical axis = expected electricity energy (kWh) produced during each 1-hour bucket (not instantaneous power in kW). "
            "Summing all 24 bars gives the daily total."
        ),
        "why_exists": "Shows when solar generation is expected to ramp up, peak, and taper off tomorrow so homeowners can plan energy use.",
        "what_data_indicates": (
            f"Expected total: {expected_kwh:.2f} kWh, peaking near {peak_hr or 'midday'} IST at {peak_kwh or 0.0:.2f} kWh/h "
            f"under forecast sunlight of {w_sum['shortwave_kwh_m2']:.2f} kWh/m² and {w_sum['daytime_cloud_cover_pct']:.0f}% daytime cloud cover."
        ),
        "conclusion": (
            f"Expected output is concentrated across daylight hours peaking around {peak_hr or 'midday'} IST, "
            f"totalling approximately {expected_kwh:.2f} kWh for {live_res['target_date']}."
        ),
        "proves_and_does_not_prove": (
            "Produces a real-time day-ahead estimate from an eligible ECMWF IFS HRES forecast run and a no-lag ML model. "
            "Because live dates outside May–October have not yet been seasonally validated, this chart shows point estimates only and is not a guarantee."
        ),
    }
    render_chart_explainer(live_graph_exp, mode=mode, label_suffix="Tomorrow's Hourly Generation Curve")

    # Compact Weather Context (4 Clean Cards)
    w_heading = (
        f"What weather conditions influence this forecast ({live_res['target_date']})?"
        if is_today_selected
        else "What weather conditions influence tomorrow's forecast?"
    )
    st.markdown(f"### {w_heading}")
    st.markdown(
        f"""
        <div class="responsive-grid-4" style="margin-bottom: 14px;">
            <div class="apple-subcard">
                <div class="metric-caption">Expected Sunlight</div>
                <div class="metric-hero" style="font-size:1.35rem; color:#fbbf24;">{w_sum['shortwave_kwh_m2']:.2f} <span class="metric-unit">kWh/m²</span></div>
                <div class="metric-footnote">Forecast daily solar radiation</div>
            </div>
            <div class="apple-subcard">
                <div class="metric-caption">Cloud Conditions</div>
                <div class="metric-hero" style="font-size:1.35rem;">{w_sum['daytime_cloud_cover_pct']:.0f} <span class="metric-unit">%</span></div>
                <div class="metric-footnote">{_describe_cloud_label(w_sum['daytime_cloud_cover_pct'])}</div>
            </div>
            <div class="apple-subcard">
                <div class="metric-caption">Daytime Temperature</div>
                <div class="metric-hero" style="font-size:1.35rem;">{w_sum['daytime_temp_min_c']:.0f}–{w_sum['daytime_temp_max_c']:.0f} <span class="metric-unit">°C</span></div>
                <div class="metric-footnote">Forecast air temperature range</div>
            </div>
            <div class="apple-subcard">
                <div class="metric-caption">Expected Rainfall</div>
                <div class="metric-hero" style="font-size:1.35rem; color:#38bdf8;">{w_sum['daily_precipitation_mm']:.1f} <span class="metric-unit">mm</span></div>
                <div class="metric-footnote">{'Dry conditions forecast' if w_sum['daily_precipitation_mm'] < 0.2 else 'Rain forecast during day'}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(
        "Weather is the primary driver of expected output, but local winter haze/fog, panel cleanliness, shading, and grid outages can still cause actual output to differ."
    )

    # Portfolio Breakdown Table (when Entire Portfolio is selected)
    if is_portfolio and live_res.get("per_plant_breakdown"):
        bd_heading = (
            f"Residential Cohort Breakdown ({live_res['target_date']} · Full-Day Estimate)"
            if is_today_selected
            else "Residential Cohort Breakdown (Tomorrow)"
        )
        est_col_lbl = "Expected Full-Day" if is_today_selected else "Expected Tomorrow"
        st.markdown(f"### {bd_heading}")
        b_rows = []
        for r in live_res["per_plant_breakdown"]:
            b_rows.append(
                {
                    "Installation": r["plant_id"],
                    "Installed Capacity": f"{r['installed_dc_kwp']:.0f} kWp",
                    est_col_lbl: f"{r['expected_daily_kwh']:.2f} kWh",
                    "Peak Hour (IST)": f"{r['peak_hour_ist']} ({r['peak_hour_kwh']:.2f} kWh)",
                    "Oct Test Daily MAE (Ref)": f"±{r['oct_daily_mae_kwh']:.2f} kWh",
                }
            )
        b_rows.append(
            {
                "Installation": "Cohort Sum (3 Homes)",
                "Installed Capacity": f"{installed_kwp:.0f} kWp",
                est_col_lbl: f"{expected_kwh:.2f} kWh",
                "Peak Hour (IST)": f"{peak_hr} ({peak_kwh:.2f} kWh)",
                "Oct Test Daily MAE (Ref)": "Sum of individual models",
            }
        )
        st.dataframe(pd.DataFrame(b_rows), use_container_width=True, hide_index=True)
        st.caption(
            "This total is the exact sum of predictions from three residential rooftop installations in the Lucknow research cohort — not a single commercial connected power plant."
        )

    # Collapsed Forecast Provenance Drawer ("How was this forecast generated?")
    with st.expander("How was this forecast generated?", expanded=(mode == TECHNICAL_MODE)):
        st.markdown(
            f"""
            **Live Operational Forecast Provenance:**
            - **Weather Model & Resolution**: `{prov['weather_model']}` — **{prov['weather_model_label']}** via Open-Meteo Single Runs API (`{prov['api_endpoint']}`).
            - **Run Initialization (UTC / IST)**: `{prov['run_initialisation_utc']}` (`{prov['run_initialisation_ist']}`) · Intended operational cutoff `{prov['intended_issue_cutoff_ist']}` · Lead horizon `{prov['lead_range_hours']}`.
            - **Data Retrieval Timestamp**: `{prov['retrieval_timestamp_utc']}` (`{prov['retrieval_timestamp_ist']}` · `{'Loaded from local run cache' if prov.get('from_cache') else 'Freshly retrieved from Open-Meteo'}`).
            - **ML Model & Configuration**: `{prov['ml_model_name']}` · Version `{prov['model_version']}` · **{prov['model_configuration']}** (`{prov['feature_count']}` features; `uses_generation_lags = False` because live inverter telemetry polling is not currently active).
            - **Input Completeness & Timestamp Alignment**: {prov['input_completeness']}. Exact `(H-1:30, H:30]` IST hourly buckets matching UTC-hourly ECMWF valid times (`00:30–23:30 IST`), zero half-hour shift, zero ERA5 inputs, zero stale generation lags.
            - **Training & Validation Window**: Train `{prov['train_period']}` · Validation `{prov['validation_period']}` · Held-out Test `October 2026`.
            - **Location Privacy & Grid Disclosure**: {prov['coordinate_disclosure']}
            - **Uncertainty & Seasonal Limitations**: {EXPERIMENTAL_SEASONAL_NOTICE} {NO_LIVE_UNCERTAINTY_NOTICE}
            - **Attribution**: {prov['attribution']}.
            """
        )

        # Show exact audited October no-lag test benchmark & Sept->Oct uncertainty audit inside technical drawer
        if manifest.get("plants"):
            st.markdown("#### Audited No-Lag Operational Model Performance (Held-Out October 2026 Test)")
            m_rows = []
            for pid, pinfo in sorted(manifest["plants"].items()):
                tm = pinfo["selected_test_metrics"]
                u80 = pinfo.get("sept_to_oct_empirical_uncertainty", {}).get("daily_intervals", {}).get("80pct", {})
                u90 = pinfo.get("sept_to_oct_empirical_uncertainty", {}).get("daily_intervals", {}).get("90pct", {})
                m_rows.append(
                    {
                        "Installation": pid,
                        "Val-Selected No-Lag Model": pinfo["selected_estimator_name"].replace(" (ECMWF IFS)", ""),
                        "Oct Hourly MAE": f"{tm['mae_kwh']:.4f} kWh",
                        "Oct R²": f"{tm['r2']:.4f}",
                        "Oct Daily MAE": f"{tm['daily_mae_kwh']:.2f} kWh",
                        "Oct Sample (h / clean d)": f"{tm['n_hours']} h / {tm['n_days_evaluated']} d",
                        "Sept→Oct 80% / 90% Cov (Ref)": (
                            f"{u80.get('empirical_coverage_pct', 0):.1f}% / {u90.get('empirical_coverage_pct', 0):.1f}%"
                            if u80
                            else "—"
                        ),
                    }
                )
            st.dataframe(pd.DataFrame(m_rows), use_container_width=True, hide_index=True)
            st.caption(
                "Sept→Oct empirical coverage is shown for scientific transparency on the evaluated May–October period only; "
                "it does not establish validated coverage for November/December winter operation."
            )


def _render_historical_backtest_section(
    format_chart_dark_theme: Callable[..., Any],
    mode: str,
    da_artifacts: Dict[str, Any],
    res_artifacts: Dict[str, Any],
) -> None:
    """Renders the preserved Historical Backtest (October 2026 archived evaluation)."""
    import plotly.graph_objects as go
    import streamlit as st

    st.markdown(
        """
        <div style="display:flex; flex-wrap:wrap; align-items:center; gap:10px; margin: 4px 0 16px 0;">
            <span class="pill pill-indigo">HISTORICAL FORECAST EVALUATION (OCT 2026 BACKTEST)</span>
            <span style="font-size:0.82rem; color:#94a3b8;">
                Archived evaluation of the lag-enabled production day-ahead models against recorded October 2026 meter data.
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not da_artifacts.get("is_available", False) or not res_artifacts.get("is_available", False):
        st.warning(
            "Day-ahead historical backtest artifacts are not currently generated. "
            "Run `python scripts/run_day_ahead_backtest.py` to generate archived forecast evaluations."
        )
        return

    da_sum = da_artifacts["summary"]
    da_bt = da_sum["temporal_backtest"]
    da_unc = da_bt["uncertainty"]
    da_lopo = da_sum.get("cross_site_lopo", {})
    matched_era5 = da_sum.get("matched_era5_reference", {})
    da_daily = da_artifacts["daily_test_df"]
    da_hourly = da_artifacts["hourly_test_df"]

    plants_meta = res_artifacts["summary"].get("plants", {})
    plant_ids = sorted(plants_meta.keys())
    total_dc_kwp = sum(float(plants_meta[p]["installed_dc_kwp"]) for p in plant_ids)

    if da_daily.empty or da_hourly.empty:
        st.info("No archived forecast evaluation records are available.")
        return

    # Essential Selections Only (Installation + Valid Archived Date)
    install_options = ["PORTFOLIO"] + plant_ids

    def _fmt_install(opt: str) -> str:
        if opt == "PORTFOLIO":
            return f"Entire Portfolio ({total_dc_kwp:.0f} kWp · 3 Homes)"
        cap = float(plants_meta[opt]["installed_dc_kwp"])
        return f"{opt} ({cap:.0f} kWp)"

    sel_c1, sel_c2 = st.columns([1.2, 1.0])
    with sel_c1:
        selected_target = st.selectbox(
            "1. Select Installation",
            options=install_options,
            index=0,
            format_func=_fmt_install,
            key="forecast_install_select",
        )

    is_portfolio = selected_target == "PORTFOLIO"

    if is_portfolio:
        counts_per_date = da_daily.groupby("target_date")["plant_id"].nunique()
        valid_dates = sorted(counts_per_date[counts_per_date == len(plant_ids)].index.tolist())
    else:
        valid_dates = sorted(
            da_daily[da_daily["plant_id"] == selected_target]["target_date"].unique().tolist()
        )

    if not valid_dates:
        st.warning("No valid archived forecast dates exist for the selected installation.")
        return

    default_date_idx = valid_dates.index("2026-10-15") if "2026-10-15" in valid_dates else max(0, len(valid_dates) - 5)
    with sel_c2:
        selected_date = st.selectbox(
            "2. Select Archived Forecast Date (October 2026)",
            options=valid_dates,
            index=default_date_idx,
            format_func=lambda d: f"{d} (Historical backtest)",
            key="forecast_date_select",
        )

    day_rows = da_daily[da_daily["target_date"] == selected_date].copy()
    if is_portfolio:
        expected_kwh = float(day_rows["pred_daily_kwh"].sum())
        actual_kwh = float(day_rows["actual_daily_kwh"].sum())
        hw80 = float(da_unc.get("portfolio_total_daily_interval", {}).get("80pct", {}).get("half_width_kwh", 0.0))
        lo80 = max(0.0, expected_kwh - hw80)
        hi80 = expected_kwh + hw80
        installed_kwp = total_dc_kwp
        h_day = (
            da_hourly[da_hourly["target_date"] == selected_date]
            .groupby("valid_time_ist", as_index=False)
            .agg(
                predicted_kwh=("predicted_kwh", "sum"),
                hourly_energy_kwh=("hourly_energy_kwh", "sum"),
                shortwave_radiation_fc=("shortwave_radiation_fc", "mean"),
                cloud_cover_fc=("cloud_cover_fc", "mean"),
                temperature_2m_fc=("temperature_2m_fc", "mean"),
                precipitation_fc=("precipitation_fc", "mean"),
            )
            .sort_values("valid_time_ist")
        )
        h_bands = (
            da_hourly[da_hourly["target_date"] == selected_date]
            .groupby("valid_time_ist", as_index=False)
            .agg(lower_80_kwh=("lower_80_kwh", "sum"), upper_80_kwh=("upper_80_kwh", "sum"))
            .sort_values("valid_time_ist")
        )
        h_day = pd.merge(h_day, h_bands, on="valid_time_ist", how="left")
        clear_port_days = (
            da_daily[da_daily["day_fc_cloud_pct"] < 25.0]
            .groupby("target_date")
            .filter(lambda g: g["plant_id"].nunique() == len(plant_ids))
            .groupby("target_date")["pred_daily_kwh"]
            .sum()
        )
        clear_ref_kwh = float(clear_port_days.mean()) if not clear_port_days.empty else None
        run_init_str = str(day_rows["run_initialisation_utc"].iloc[0])
        issue_ist_str = str(day_rows["assumed_issue_time_ist"].iloc[0])[:16].replace("T", " ")
        model_label = "Per-home val-selected ECMWF IFS models (Ridge / RF, with pre-18:00 IST lags)"
    else:
        p_row = day_rows[day_rows["plant_id"] == selected_target].iloc[0]
        expected_kwh = float(p_row["pred_daily_kwh"])
        actual_kwh = float(p_row["actual_daily_kwh"])
        lo80 = float(p_row["lower_80_kwh"])
        hi80 = float(p_row["upper_80_kwh"])
        installed_kwp = float(plants_meta[selected_target]["installed_dc_kwp"])
        h_day = (
            da_hourly[(da_hourly["plant_id"] == selected_target) & (da_hourly["target_date"] == selected_date)]
            .sort_values("valid_time_ist")
            .copy()
        )
        clear_p_days = da_daily[
            (da_daily["plant_id"] == selected_target) & (da_daily["day_fc_cloud_pct"] < 25.0)
        ]["pred_daily_kwh"]
        clear_ref_kwh = float(clear_p_days.mean()) if not clear_p_days.empty else None
        run_init_str = str(p_row["run_initialisation_utc"])
        issue_ist_str = str(p_row["assumed_issue_time_ist"])[:16].replace("T", " ")
        model_label = da_bt["per_plant_results"][selected_target]["selected_model"]

    daylight_h = h_day[h_day["shortwave_radiation_fc"] > 10.0] if not h_day.empty else h_day
    sw_kwh_m2 = float(h_day["shortwave_radiation_fc"].sum()) / 1000.0 if not h_day.empty else 0.0
    cloud_pct = float(daylight_h["cloud_cover_fc"].mean()) if not daylight_h.empty else 0.0
    temp_min = float(daylight_h["temperature_2m_fc"].min()) if not daylight_h.empty else 0.0
    temp_max = float(daylight_h["temperature_2m_fc"].max()) if not daylight_h.empty else 0.0
    precip_mm = float(h_day["precipitation_fc"].sum()) if not h_day.empty else 0.0

    peak_hour_str = None
    peak_kwh = None
    if not h_day.empty and h_day["predicted_kwh"].max() > 0:
        pk_row = h_day.loc[h_day["predicted_kwh"].idxmax()]
        peak_hour_str = pk_row["valid_time_ist"].strftime("%H:%M")
        peak_kwh = float(pk_row["predicted_kwh"])

    diff_kwh = actual_kwh - expected_kwh
    abs_err_kwh = abs(diff_kwh)
    pct_err = (abs_err_kwh / actual_kwh * 100.0) if actual_kwh > 0.1 else 0.0

    # Result Cards
    st.markdown(
        f"""
        <div class="responsive-grid-3" style="margin-bottom:16px;">
            <div class="apple-card" style="margin-bottom:0; border-top: 2px solid #38bdf8;">
                <div class="metric-caption" style="color:#38bdf8;">Expected Electricity Generation</div>
                <div class="metric-hero" style="font-size:2.35rem; color:#ffffff;">{expected_kwh:.2f} <span class="metric-unit">kWh</span></div>
                <div class="metric-footnote" style="color:#cbd5e1;">
                    Archived day-ahead model estimate for <strong>{selected_date}</strong>.
                </div>
            </div>
            <div class="apple-card" style="margin-bottom:0; border-top: 2px solid #818cf8;">
                <div class="metric-caption" style="color:#a5b4fc;">Model-Estimated Range</div>
                <div class="metric-hero" style="font-size:1.75rem; color:#a5b4fc; padding-top:6px;">{lo80:.1f} – {hi80:.1f} <span class="metric-unit" style="color:#a5b4fc;">kWh</span></div>
                <div class="metric-footnote">
                    September-calibrated 80% empirical band for the archived lag-enabled model (not a guarantee).
                </div>
            </div>
            <div class="apple-card" style="margin-bottom:0; border-top: 2px solid #10b981;">
                <div class="metric-caption" style="color:#34d399;">Historical Recorded Output</div>
                <div class="metric-hero" style="font-size:1.75rem; color:#34d399; padding-top:6px;">{actual_kwh:.2f} <span class="metric-unit" style="color:#34d399;">kWh</span></div>
                <div class="metric-footnote">
                    Actual archived meter total ({diff_kwh:+.2f} kWh vs forecast · {pct_err:.1f}% diff).
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Simple Interpretation
    interp_lines = _build_simple_interpretation(
        selection_label="Entire Portfolio" if is_portfolio else selected_target,
        installed_kwp=installed_kwp,
        expected_kwh=expected_kwh,
        peak_hour_str=peak_hour_str,
        peak_kwh=peak_kwh,
        clear_ref_kwh=clear_ref_kwh,
        cloud_pct=cloud_pct,
        precip_mm=precip_mm,
        is_portfolio=is_portfolio,
        is_live=False,
    )
    interp_html = "".join(f"<li style='margin-bottom:5px; color:#e2e8f0;'>{line}</li>" for line in interp_lines)
    interp_html = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", interp_html)

    st.markdown(
        f"""
        <div class="apple-card" style="padding:16px 20px; margin-bottom:18px; border-left: 3px solid #38bdf8;">
            <div style="font-weight:600; font-size:0.95rem; color:#f8fafc; margin-bottom:8px;">What does this archived forecast show?</div>
            <ul style="margin:0 0 0 18px; padding:0; font-size:0.86rem; line-height:1.6;">
                {interp_html}
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    update_live_dashboard_context(
        page_id="forecast",
        page_title=f"Historical Backtest Forecast ({'Entire Portfolio' if is_portfolio else selected_target})",
        mode=mode,
        selected_plant="Entire Portfolio (11 kWp)" if is_portfolio else f"{selected_target} ({installed_kwp:.0f} kWp)",
        selected_date=selected_date,
        active_metrics={
            "expected_kwh": round(expected_kwh, 2),
            "model_estimated_range_kwh": f"{lo80:.1f}–{hi80:.1f}",
            "historical_actual_kwh": round(actual_kwh, 2),
            "difference_kwh": round(diff_kwh, 2),
            "forecast_status": "Historical forecast evaluation (archived October 2026)",
        },
        takeaways=[re.sub(r"\*\*(.+?)\*\*", r"\1", s) for s in interp_lines],
    )

    # Hourly Chart (Archived Forecast vs Archived Actual)
    st.markdown(f"### Archived Hourly Generation Forecast vs. Actual ({selected_date})")
    x_hours = h_day["valid_time_ist"].dt.strftime("%H:%M")

    fig_hr = go.Figure()
    if "upper_80_kwh" in h_day.columns and "lower_80_kwh" in h_day.columns:
        fig_hr.add_trace(
            go.Scatter(
                x=pd.concat([x_hours, x_hours[::-1]]),
                y=pd.concat([h_day["upper_80_kwh"], h_day["lower_80_kwh"][::-1]]),
                fill="toself",
                fillcolor="rgba(56, 189, 248, 0.20)",
                line=dict(color="rgba(56, 189, 248, 0)"),
                name="Model-Estimated Range (80% Empirical)",
                hoverinfo="skip",
            )
        )
    fig_hr.add_trace(
        go.Scatter(
            x=x_hours,
            y=h_day["predicted_kwh"],
            mode="lines+markers",
            name="Expected Generation (kWh/hour)",
            line=dict(color="#38bdf8", width=2.6),
            marker=dict(size=5),
            hovertemplate="Hour ending %{x} IST<br>Expected: %{y:.2f} kWh<extra></extra>",
        )
    )
    fig_hr.add_trace(
        go.Scatter(
            x=x_hours,
            y=h_day["hourly_energy_kwh"],
            mode="lines+markers",
            name="Actual Recorded (Historical Archive)",
            line=dict(color="#10b981", width=2.0, dash="dash"),
            marker=dict(size=4, symbol="diamond"),
            hovertemplate="Hour ending %{x} IST<br>Recorded: %{y:.2f} kWh<extra></extra>",
        )
    )
    format_chart_dark_theme(fig_hr, height=380)
    fig_hr.update_layout(
        margin=dict(l=14, r=14, t=44, b=36),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        xaxis_title="Time of Day (IST · Hour Ending)",
        yaxis_title="Electricity Generated Each Hour (kWh)",
    )
    st.plotly_chart(fig_hr, use_container_width=True)

    in_band = lo80 <= actual_kwh <= hi80
    graph_exp = {
        "chart_id": "forecast_hourly_24h",
        "what_seeing": (
            f"Hour-by-hour expected electricity generation (blue line, in kWh per hour) for "
            f"{'the 11 kWp portfolio' if is_portfolio else selected_target} on {selected_date}, "
            "the shaded 80% empirical range, and the dashed green line showing archived recorded output."
        ),
        "how_to_read": (
            "Horizontal axis = time of day (local IST hours). Vertical axis = units of electricity (kWh) generated during each 1-hour bucket "
            "(energy in kWh, not instantaneous power in kW)."
        ),
        "why_exists": "Validates how well the day-ahead weather model tracked actual generation on held-out October days.",
        "what_data_indicates": (
            f"Expected total: {expected_kwh:.2f} kWh (peak around {peak_hour_str or 'midday'} at {peak_kwh or 0.0:.2f} kWh/h). "
            f"Archived actual total: {actual_kwh:.2f} kWh ({diff_kwh:+.2f} kWh; {'inside' if in_band else 'outside'} the 80% empirical range {lo80:.1f}–{hi80:.1f} kWh)."
        ),
        "conclusion": (
            f"The archived model estimated {expected_kwh:.2f} kWh peaking around {peak_hour_str or 'midday'}, and the installation recorded "
            f"{actual_kwh:.2f} kWh (difference {diff_kwh:+.2f} kWh)."
        ),
        "proves_and_does_not_prove": (
            "Demonstrates historical day-ahead forecast tracking using archived weather runs available the evening before. "
            "Intervals are empirical September-calibrated ranges for the lag-enabled backtest model, not guaranteed bounds."
        ),
    }
    render_chart_explainer(graph_exp, mode=mode, label_suffix="Archived Hourly Generation Curve")

    # Weather Context
    st.markdown("### Archived Forecast Weather Conditions")
    st.markdown(
        f"""
        <div class="responsive-grid-4" style="margin-bottom: 16px;">
            <div class="apple-subcard">
                <div class="metric-caption">Expected Sunlight</div>
                <div class="metric-hero" style="font-size:1.35rem; color:#fbbf24;">{sw_kwh_m2:.2f} <span class="metric-unit">kWh/m²</span></div>
                <div class="metric-footnote">Forecast daily solar energy</div>
            </div>
            <div class="apple-subcard">
                <div class="metric-caption">Cloud Conditions</div>
                <div class="metric-hero" style="font-size:1.35rem;">{cloud_pct:.0f} <span class="metric-unit">%</span></div>
                <div class="metric-footnote">{_describe_cloud_label(cloud_pct)}</div>
            </div>
            <div class="apple-subcard">
                <div class="metric-caption">Daytime Temperature</div>
                <div class="metric-hero" style="font-size:1.35rem;">{temp_min:.0f}–{temp_max:.0f} <span class="metric-unit">°C</span></div>
                <div class="metric-footnote">Forecast air temperature range</div>
            </div>
            <div class="apple-subcard">
                <div class="metric-caption">Expected Rainfall</div>
                <div class="metric-hero" style="font-size:1.35rem; color:#38bdf8;">{precip_mm:.1f} <span class="metric-unit">mm</span></div>
                <div class="metric-footnote">{'Dry conditions forecast' if precip_mm < 0.2 else 'Rain forecast during day'}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if is_portfolio:
        st.markdown("### Portfolio Breakdown by Installation")
        p_rows = []
        for pid in plant_ids:
            sub_r = day_rows[day_rows["plant_id"] == pid]
            cap_p = float(plants_meta[pid]["installed_dc_kwp"])
            fc_p = float(sub_r["pred_daily_kwh"].iloc[0]) if not sub_r.empty else 0.0
            act_p = float(sub_r["actual_daily_kwh"].iloc[0]) if not sub_r.empty else 0.0
            p_rows.append(
                {
                    "Installation": pid,
                    "Installed Capacity": f"{cap_p:.0f} kWp",
                    "Expected Generation": f"{fc_p:.2f} kWh",
                    "Historical Recorded": f"{act_p:.2f} kWh",
                }
            )
        p_rows.append(
            {
                "Installation": "Portfolio Total",
                "Installed Capacity": f"{total_dc_kwp:.0f} kWp",
                "Expected Generation": f"{expected_kwh:.2f} kWh",
                "Historical Recorded": f"{actual_kwh:.2f} kWh",
            }
        )
        st.dataframe(pd.DataFrame(p_rows), use_container_width=True, hide_index=True)
        st.caption(
            "The portfolio total is the exact sum of the three individual residential installation forecasts for the selected archived date."
        )

    st.markdown("### Historical Forecast vs. Actual Generation")
    st.markdown(
        f"""
        <div class="apple-card" style="padding:16px 20px; border-left: 3px solid #10b981;">
            <div style="font-size:0.74rem; text-transform:uppercase; letter-spacing:0.05em; color:#34d399; font-weight:600; margin-bottom:6px;">
                Historical Evaluation Record · {selected_date}
            </div>
            <div style="font-size:0.92rem; color:#f8fafc; line-height:1.6; margin-bottom:10px;">
                The model estimated <strong>{expected_kwh:.2f} kWh</strong>. The installation recorded <strong>{actual_kwh:.2f} kWh</strong>.
                The difference was <strong>{diff_kwh:+.2f} kWh</strong> (absolute error <strong>{abs_err_kwh:.2f} kWh</strong>, or <strong>{pct_err:.1f}%</strong>).
            </div>
            <div style="font-size:0.78rem; color:#94a3b8;">
                This comparison is only available because <strong>{selected_date}</strong> is an archived historical evaluation date.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander(
        "Technical details — Historical Backtest Methodology & Benchmarks",
        expanded=(mode == TECHNICAL_MODE),
    ):
        st.markdown(
            f"""
            **Historical Backtest Provenance (Strictly Separate from Live No-Lag Model):**
            - **Weather Forecast Source**: Open-Meteo Single Runs API (`ecmwf_ifs` — ECMWF IFS HRES ~9 km).
            - **Run Initialization & Issue Cutoff**: Archived run `{run_init_str}` (`D-1 06:00 UTC` = `11:30 IST`), assumed issued at `{issue_ist_str} IST` (`D-1 18:00 IST`; lead times `13.0–36.0 h`).
            - **Backtest Model**: `{model_label}` (includes strictly pre-18:00 IST D-1 generation lags, which are separate from the live no-lag operational models).
            - **Chronological Partition**: Train **May–Aug 2026** · Validation & Interval Calibration **September 2026** · Held-Out Test **October 2026**.
            """
        )

        st.markdown("#### October Held-Out Test Accuracy, Matched ERA5 Parity & Empirical Uncertainty")
        tech_rows = []
        for pid in plant_ids:
            tm = da_bt["per_plant_results"][pid]["selected_test_metrics"]
            u_p = da_unc["by_plant"][pid]["daily_intervals"]
            m_e = matched_era5.get(pid, {}).get("selected_test_metrics", {})
            era_hmae = m_e.get("mae_kwh")
            gap_pct = f"+{(tm['mae_kwh'] - era_hmae) / era_hmae * 100.0:.1f}%" if era_hmae else "—"
            tech_rows.append(
                {
                    "Plant": pid,
                    "Val-Selected Model": da_bt["per_plant_results"][pid]["selected_model"].replace(" (ECMWF IFS)", ""),
                    "Oct hMAE (kWh)": tm["mae_kwh"],
                    "Matched ERA5 hMAE": era_hmae,
                    "NWP Gap vs ERA5": gap_pct,
                    "Oct R²": tm["r2"],
                    "Daily MAE / WAPE": f"{tm['daily_mae_kwh']:.2f} kWh / {tm['daily_wape_pct']:.1f}%",
                    "80% / 90% Oct Cov": f"{u_p['80pct']['empirical_coverage_pct']:.1f}% / {u_p['90pct']['empirical_coverage_pct']:.1f}%",
                }
            )
        st.dataframe(pd.DataFrame(tech_rows), use_container_width=True, hide_index=True)

        st.markdown("#### Cold-Start Cross-Site Day-Ahead LOPO (Zero `plant_id`, Zero Site Lags)")
        l_rows = []
        for f in da_lopo.get("folds", []):
            so = f["selected_unseen_oct_metrics"]
            l_rows.append(
                {
                    "Held-Out Unseen Home": f"{f['held_out_plant']} ({f['held_out_dc_kwp']:.0f} kWp)",
                    "Train-Only Model": f["train_only_selected_model"].replace(" (ECMWF IFS)", ""),
                    "Unseen Oct R²": so["r2"],
                    "Unseen Oct hMAE": so["mae_kwh"],
                    "Daily MAE (kWh)": so["daily_mae_kwh"],
                    "Daily WAPE (%)": so["daily_wape_pct"],
                }
            )
        if l_rows:
            st.dataframe(pd.DataFrame(l_rows), use_container_width=True, hide_index=True)
        st.caption(
            "Empirical prediction intervals are calibrated strictly on September 2026 validation residuals and over-covered calmer October skies (92.6%–100%). "
            "LOPO evidence spans N = 3 rooftops in Lucknow and does not establish nationwide transfer."
        )


def render_generation_forecast_page(
    format_chart_dark_theme: Callable[..., Any],
    mode: str = SIMPLE_MODE,
) -> None:
    """Renders the dedicated Generation Forecast page with Next-Day Forecast (primary) and Historical Backtest modes."""
    import streamlit as st

    da_artifacts = load_day_ahead_forecast_artifacts()
    res_artifacts = load_residential_portfolio_artifacts()
    plants_meta = res_artifacts.get("summary", {}).get("plants", {}) if res_artifacts.get("is_available") else {}
    da_daily_ref = da_artifacts.get("daily_test_df") if da_artifacts.get("is_available") else None

    st.markdown(
        """
        <div style="margin-bottom: 10px;">
            <h1>Generation Forecast</h1>
            <div style="font-size:0.98rem; color:#94a3b8; margin-top:2px;">
                Operational next-day residential PV estimates (ECMWF IFS HRES) and archived October 2026 forecast verification.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    fc_mode = st.radio(
        "Forecast Mode",
        ["Next-Day Forecast", "Historical Backtest"],
        horizontal=True,
        label_visibility="collapsed",
        key="generation_forecast_mode_radio",
    )

    if fc_mode == "Next-Day Forecast":
        _render_live_next_day_section(
            format_chart_dark_theme=format_chart_dark_theme,
            mode=mode,
            plants_meta=plants_meta,
            da_daily_ref=da_daily_ref,
        )
    else:
        _render_historical_backtest_section(
            format_chart_dark_theme=format_chart_dark_theme,
            mode=mode,
            da_artifacts=da_artifacts,
            res_artifacts=res_artifacts,
        )
