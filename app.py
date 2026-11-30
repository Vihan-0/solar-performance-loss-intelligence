"""
Adaptive Solar Performance & Loss Intelligence Dashboard
Design Direction: Apple-Inspired Solar Operations Intelligence
Theme: Deep Midnight Graphite & Restrained Glassmorphism
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

# Ensure repository root is on path
REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

from src.dashboard_data import (
    load_reports,
    load_showcase_artifacts,
    prepare_evaluation_datasets,
    simulate_synthetic_event,
)
from src.explanation_engine import (
    SIMPLE_MODE,
    build_chart_explanation,
    build_page_explanation,
)
from src.explanation_ui import (
    render_chart_explainer,
    render_explanation_mode_toggle,
    render_key_takeaways,
    render_page_explanation,
    update_live_dashboard_context,
)
from src.forecast_page import render_generation_forecast_page
from src.ml_value_page import render_ml_value_page
from src.residential import render_residential_page
from src.residential_dashboard import (
    PLANT_COLORS,
    load_day_ahead_forecast_artifacts,
    load_residential_portfolio_artifacts,
)
from src.solar_assistant import render_assistant_page

# -----------------------------------------------------------------------------
# Streamlit App Configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Adaptive Solar Performance & Loss Intelligence",
    page_icon="☀️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------------
# Apple-Inspired Glassmorphic Design System (Deep Midnight Graphite)
# -----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    /* Global Foundation: Deep Midnight Graphite with subtle emerald-slate radial gradient */
    html, body, [class*="css"], .stApp {
        font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text", "Inter", "Helvetica Neue", sans-serif;
        color: #f1f5f9;
        background: radial-gradient(circle at 50% 0%, #152228 0%, #0c1417 55%, #070b0d 100%) fixed !important;
        -webkit-font-smoothing: antialiased;
        -moz-osx-font-smoothing: grayscale;
    }

    /* Streamlit Main Content Padding */
    .block-container {
        padding-top: 3.1rem !important;
        padding-bottom: 3.5rem !important;
        max-width: 1360px !important;
    }

    /* Headings with Optical Tracking and Tight Leading */
    h1 {
        font-size: clamp(1.85rem, 2.6vw, 2.35rem) !important;
        letter-spacing: -0.028em !important;
        line-height: 1.15 !important;
        font-weight: 700 !important;
        color: #ffffff !important;
        margin-bottom: 0.35rem !important;
    }

    h2 {
        font-size: 1.35rem !important;
        letter-spacing: -0.02em !important;
        font-weight: 600 !important;
        color: #f8fafc !important;
        margin-top: 1.5rem !important;
        margin-bottom: 0.6rem !important;
    }

    h3 {
        font-size: 1.05rem !important;
        letter-spacing: -0.015em !important;
        font-weight: 600 !important;
        color: #e2e8f0 !important;
        margin-top: 1.1rem !important;
        margin-bottom: 0.4rem !important;
    }

    p, span, div {
        color: #cbd5e1;
    }

    /* Translucent Frosted Glass Card */
    .apple-card {
        background: rgba(20, 31, 37, 0.70);
        backdrop-filter: blur(20px) saturate(180%);
        -webkit-backdrop-filter: blur(20px) saturate(180%);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-top: 1px solid rgba(255, 255, 255, 0.16);
        border-radius: 14px;
        padding: 22px 26px;
        box-shadow: 0 4px 24px -2px rgba(0, 0, 0, 0.4), 0 1px 2px rgba(0, 0, 0, 0.3);
        margin-bottom: 20px;
        transition: transform 140ms cubic-bezier(0.16, 1, 0.3, 1), border-color 140ms ease;
    }

    .apple-card:hover {
        border-color: rgba(255, 255, 255, 0.14);
    }

    .apple-subcard {
        background: rgba(14, 22, 27, 0.65);
        border: 1px solid rgba(255, 255, 255, 0.06);
        border-radius: 10px;
        padding: 16px 18px;
    }

    /* Metric Typography */
    .metric-caption {
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.065em;
        color: #94a3b8;
        margin-bottom: 6px;
    }

    .metric-hero {
        font-size: 2.15rem;
        font-weight: 600;
        letter-spacing: -0.03em;
        color: #ffffff;
        line-height: 1.1;
        font-feature-settings: "tnum" 1;
    }

    .metric-unit {
        font-size: 1.05rem;
        font-weight: 400;
        color: #94a3b8;
        margin-left: 3px;
    }

    .metric-footnote {
        font-size: 0.78rem;
        color: #64748b;
        margin-top: 6px;
        line-height: 1.4;
    }

    /* Refined Apple-Style Pill Badges */
    .pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 4px 12px;
        border-radius: 9999px;
        font-size: 0.73rem;
        font-weight: 600;
        letter-spacing: 0.015em;
    }

    .pill-replay {
        background: rgba(56, 189, 248, 0.12);
        color: #38bdf8;
        border: 1px solid rgba(56, 189, 248, 0.32);
    }

    .pill-neutral {
        background: rgba(255, 255, 255, 0.06);
        color: #cbd5e1;
        border: 1px solid rgba(255, 255, 255, 0.12);
    }

    .pill-evergreen {
        background: rgba(16, 185, 129, 0.12);
        color: #34d399;
        border: 1px solid rgba(16, 185, 129, 0.3);
    }

    .pill-amber {
        background: rgba(245, 158, 11, 0.12);
        color: #fbbf24;
        border: 1px solid rgba(245, 158, 11, 0.3);
    }

    .pill-coral {
        background: rgba(244, 63, 94, 0.14);
        color: #fb7185;
        border: 1px solid rgba(244, 63, 94, 0.32);
    }

    .pill-indigo {
        background: rgba(99, 102, 241, 0.14);
        color: #a5b4fc;
        border: 1px solid rgba(99, 102, 241, 0.32);
    }

    /* Translucent Sidebar */
    [data-testid="stSidebar"] {
        background-color: rgba(10, 16, 19, 0.88) !important;
        backdrop-filter: blur(24px) saturate(160%);
        -webkit-backdrop-filter: blur(24px) saturate(160%);
        border-right: 1px solid rgba(255, 255, 255, 0.08) !important;
    }

    [data-testid="stSidebar"] h3 {
        color: #ffffff !important;
    }

    /* Subtle hairline dividers */
    hr {
        border: 0 !important;
        height: 1px !important;
        background: rgba(255, 255, 255, 0.08) !important;
        margin: 20px 0 !important;
    }

    /* Apple-Style Responsive Buttons */
    .stButton > button[kind="primary"] {
        background: #0d9488 !important;
        border: 1px solid rgba(255, 255, 255, 0.18) !important;
        color: #ffffff !important;
        border-radius: 980px !important;
        font-weight: 500 !important;
        font-size: 0.88rem !important;
        letter-spacing: -0.01em !important;
        padding: 6px 20px !important;
        box-shadow: 0 2px 10px rgba(13, 148, 136, 0.28) !important;
        transition: transform 120ms cubic-bezier(0.16, 1, 0.3, 1), background-color 120ms ease !important;
    }

    .stButton > button[kind="primary"]:hover {
        background: #0f766e !important;
    }

    .stButton > button[kind="primary"]:active {
        transform: scale(0.972) !important;
        transition: transform 80ms ease-out !important;
    }

    .stButton > button:not([kind="primary"]), .stDownloadButton > button {
        border-radius: 980px !important;
        font-weight: 500 !important;
        font-size: 0.88rem !important;
        border: 1px solid rgba(255, 255, 255, 0.12) !important;
        background: rgba(255, 255, 255, 0.07) !important;
        color: #f1f5f9 !important;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.25) !important;
        transition: transform 120ms cubic-bezier(0.16, 1, 0.3, 1), background-color 120ms ease !important;
    }

    .stButton > button:not([kind="primary"]):hover, .stDownloadButton > button:hover {
        background: rgba(255, 255, 255, 0.12) !important;
        border-color: rgba(255, 255, 255, 0.22) !important;
    }

    .stButton > button:not([kind="primary"]):active, .stDownloadButton > button:active {
        transform: scale(0.972) !important;
        transition: transform 80ms ease-out !important;
    }

    /* Style Streamlit Widgets for Dark Mode */
    .stSelectbox label, .stSlider label, .stDateInput label, .stTextInput label, .stRadio label {
        color: #cbd5e1 !important;
        font-weight: 500 !important;
        font-size: 0.82rem !important;
    }

    div[data-baseweb="select"] > div {
        background-color: rgba(18, 28, 34, 0.8) !important;
        border: 1px solid rgba(255, 255, 255, 0.12) !important;
        color: #f1f5f9 !important;
        border-radius: 8px !important;
    }

    /* Responsive Card Grids (Desktop 1440px, Tablet 768px, Mobile 390px) */
    .responsive-grid-3 {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 14px;
    }

    .responsive-grid-4 {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 12px;
    }

    @media (max-width: 960px) {
        .responsive-grid-3, .responsive-grid-4 {
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }
    }

    @media (max-width: 600px) {
        .responsive-grid-3, .responsive-grid-4 {
            grid-template-columns: 1fr;
        }
        .block-container {
            padding-left: 0.9rem !important;
            padding-right: 0.9rem !important;
            padding-top: 3.6rem !important;
        }
        .apple-card {
            padding: 16px 16px !important;
        }
        .metric-hero {
            font-size: 1.75rem !important;
        }
    }

    /* Accessibility: Respect user reduced-motion preference */
    @media (prefers-reduced-motion: reduce) {
        *, .apple-card, button, .stButton > button, .stDownloadButton > button {
            transition: none !important;
            animation: none !important;
            transform: none !important;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def format_chart_dark_theme(fig: go.Figure, height: int = 420) -> go.Figure:
    """Applies a restrained, consistent dark graphite theme to Plotly figures."""
    fig.update_layout(
        template="plotly_dark",
        height=height,
        margin=dict(l=14, r=14, t=32, b=24),
        font=dict(family="-apple-system, BlinkMacSystemFont, 'SF Pro Text', sans-serif", size=12, color="#94a3b8"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        hovermode="x unified",
        hoverlabel=dict(
            bgcolor="rgba(15, 23, 28, 0.94)",
            bordercolor="rgba(255, 255, 255, 0.12)",
            font=dict(family="-apple-system, sans-serif", size=12, color="#f8fafc"),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            font=dict(size=11, color="#cbd5e1"),
            bgcolor="rgba(0,0,0,0)",
        ),
    )
    fig.update_xaxes(
        showgrid=True,
        gridcolor="rgba(255, 255, 255, 0.06)",
        linecolor="rgba(255, 255, 255, 0.12)",
        tickfont=dict(color="#94a3b8"),
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor="rgba(255, 255, 255, 0.06)",
        linecolor="rgba(255, 255, 255, 0.12)",
        tickfont=dict(color="#94a3b8"),
    )
    return fig


@st.cache_resource(show_spinner="Loading solar intelligence engine...")
def get_cached_pipeline_data():
    """Caches pipeline datasets, pre-computed predictions, and showcase evaluation artifacts."""
    metrics_data, anomaly_data = load_reports()
    showcase_data = load_showcase_artifacts()
    data_bundles = prepare_evaluation_datasets()
    return metrics_data, anomaly_data, showcase_data, data_bundles


try:
    metrics_data, anomaly_data, showcase_data, bundle = get_cached_pipeline_data()
except Exception as e:
    st.error(f"Error loading system artifacts: {e}")
    st.info("Please verify that data processing and model training have run (Milestones 2–5).")
    st.stop()

test_df = bundle["test_df"]
inverter_summary = bundle["inverter_summary"]
plant_summary = bundle["plant_summary"]
split_meta = bundle["split_meta"]
capacities = bundle["capacities"]
val_thresh_model = bundle["val_thresholds_model"]
val_thresh_cohort = bundle["val_thresholds_cohort"]
pipeline = bundle["pipeline"]
features = bundle["features"]

# -----------------------------------------------------------------------------
# Clean 5-Destination Primary Navigation + Collapsed Advanced Tools Drawer
# -----------------------------------------------------------------------------
PRIMARY_PAGES = [
    "Overview",
    "Generation Forecast",
    "Performance & Diagnostics",
    "Why ML? Evidence",
    "Solar Intelligence Assistant",
]
ADVANCED_TOOLS = [
    "Plant & Inverter Explorer",
    "Interactive Synthetic Demo",
    "Model & Methodology",
]

if "active_view" not in st.session_state:
    st.session_state["active_view"] = "Overview"

# Sync pending programmatic navigation before rendering sidebar radio
if st.session_state.get("_pending_nav"):
    target_v = st.session_state.pop("_pending_nav")
    st.session_state["active_view"] = target_v
    if target_v in PRIMARY_PAGES:
        st.session_state["primary_nav_radio"] = target_v


def _navigate_to(view_name: str) -> None:
    st.session_state["_pending_nav"] = view_name
    st.rerun()


def _on_primary_nav_change() -> None:
    st.session_state["active_view"] = st.session_state["primary_nav_radio"]


with st.sidebar:
    st.markdown(
        """
        <div style="padding: 4px 0 8px 0;">
            <div style="font-size:1.15rem; font-weight:700; color:#ffffff; letter-spacing:-0.02em;">Solar Intelligence</div>
            <div style="font-size:0.78rem; color:#94a3b8;">Performance, Forecast &amp; Loss Platform</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("---")

    current_active = st.session_state.get("active_view", "Overview")
    primary_idx = PRIMARY_PAGES.index(current_active) if current_active in PRIMARY_PAGES else 0
    st.radio(
        "Navigation",
        PRIMARY_PAGES,
        index=primary_idx,
        key="primary_nav_radio",
        on_change=_on_primary_nav_change,
    )

    st.markdown("---")
    explanation_mode = render_explanation_mode_toggle()

    st.markdown("---")
    with st.expander("Advanced / Technical Tools", expanded=(current_active in ADVANCED_TOOLS)):
        st.caption("Deep technical workspaces for engineering inspection:")
        for tool_name in ADVANCED_TOOLS:
            btn_type = "primary" if current_active == tool_name else "secondary"
            if st.button(tool_name, key=f"adv_btn_{tool_name}", type=btn_type, use_container_width=True):
                _navigate_to(tool_name)

    if current_active != "Solar Intelligence Assistant":
        st.markdown("")
        if st.button("Ask Assistant about this page", key="sidebar_jump_assistant", use_container_width=True):
            _navigate_to("Solar Intelligence Assistant")

    st.markdown("---")
    st.markdown(
        """
        <div style="font-size:0.71rem; color:#64748b; line-height:1.45;">
            Historical diagnostics cover 3 Lucknow rooftops (May–Oct 2026) and 44 utility inverters (Jun 2020). Flags identify candidate deviations, not confirmed faults; live forecasts are experimental outside May–Oct.
        </div>
        """,
        unsafe_allow_html=True,
    )

active_view = st.session_state.get("active_view", "Overview")

# Breadcrumb bar when inside an Advanced / Technical Tool
if active_view in ADVANCED_TOOLS:
    bc1, bc2 = st.columns([3.2, 1.0])
    with bc1:
        st.markdown(
            f'<div style="margin-bottom:8px;"><span class="pill pill-indigo">ADVANCED / TECHNICAL TOOL</span> '
            f'<span style="font-size:0.84rem; color:#94a3b8; margin-left:6px;">{active_view}</span></div>',
            unsafe_allow_html=True,
        )
    with bc2:
        if st.button("← Back to Overview", key="adv_back_overview", use_container_width=True):
            _navigate_to("Overview")

# Pre-compute shared Phase I summary quantities cleanly (used by Overview & Utility Diagnostics)
fleet_totals = anomaly_data.get("fleet_totals_kwh", {})
total_actual = float(fleet_totals.get("actual_generation", plant_summary["actual_generation_kwh"].sum()))
total_expected = float(fleet_totals.get("expected_generation", plant_summary["expected_generation_kwh"].sum()))
total_potential = float(fleet_totals.get("total_potential_shortfall", test_df["shortfall_kwh"].sum()))
total_persistent = float(fleet_totals.get("persistent_shortfall", plant_summary["persistent_shortfall_kwh"].sum()))
persistent_pct = (total_persistent / total_expected * 100.0) if total_expected > 0 else 0.0
total_flagged_hours = float(plant_summary["persistent_anomaly_hours"].sum())
test_metrics_rf = metrics_data.get("test_metrics", {}).get("Baseline (RandomForest)", {})
test_r2 = float(test_metrics_rf.get("r2", 0.7337))
p1_df_row = plant_summary[plant_summary["PLANT_ID"].astype(str) == "4135001"]
p2_df_row = plant_summary[plant_summary["PLANT_ID"].astype(str) == "4136001"]
p1_row = p1_df_row.iloc[0] if not p1_df_row.empty else None
p2_row = p2_df_row.iloc[0] if not p2_df_row.empty else None
p2_share = (float(p2_row["persistent_shortfall_kwh"]) / total_persistent * 100.0) if (p2_row is not None and total_persistent > 0) else 0.0
top_inverters = anomaly_data.get("top_10_urgent_inverters", [])
top_inv = top_inverters[0] if top_inverters else {}

# =============================================================================
# PAGE 1: OVERVIEW (Calm, Unified Executive Portfolio Summary)
# =============================================================================
if active_view == "Overview":
    res_art = load_residential_portfolio_artifacts()
    da_art = load_day_ahead_forecast_artifacts()

    res_total_kwp = 11.0
    res_total_kwh = 0.0
    res_days_total = 0
    res_normal_days = 483
    if res_art.get("is_available", False):
        rsum = res_art["summary"]
        pmeta_all = rsum.get("plants", {})
        vres_all = rsum.get("validation_reports", {})
        res_total_kwp = sum(float(pmeta_all[p]["installed_dc_kwp"]) for p in pmeta_all)
        res_total_kwh = sum(float(vres_all[p]["integration_summary"]["trusted_energy_kwh"]) for p in vres_all)
        res_days_total = sum(int(vres_all[p]["days_observed"]) for p in vres_all)
        res_normal_days = int(
            rsum.get("portfolio_event_investigation", {})
            .get("all_plant_days_classification_counts", {})
            .get("Normal / within expected operating range", 483)
        )

    utility_peak_ac_kw = float(sum(capacities.values())) if capacities else 55.77
    n_utility_inv = len(capacities) if capacities else 44

    st.markdown(
        """
        <div style="margin-bottom:14px;">
            <h1>Solar Portfolio Overview</h1>
            <div style="font-size:1.0rem; color:#94a3b8; margin-top:2px;">
                At-a-glance status of monitored residential rooftops (11 kWp) and utility-scale inverters (44 units).
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 3 Calm Top Key Metric Cards
    st.markdown(
        f"""
        <div class="responsive-grid-3" style="margin-bottom:18px;">
            <div class="apple-card" style="margin-bottom:0; border-top: 2px solid #38bdf8;">
                <div class="metric-caption" style="color:#38bdf8;">Monitored Solar Portfolio</div>
                <div class="metric-hero">{res_total_kwp:.0f} <span class="metric-unit">kWp</span></div>
                <div class="metric-footnote">
                    <strong>3 Lucknow rooftops</strong> (5 + 3 + 3 kWp DC) + <strong>{n_utility_inv} utility inverters</strong> ({utility_peak_ac_kw:.1f} kW observed AC peak).
                </div>
            </div>
            <div class="apple-card" style="margin-bottom:0; border-top: 2px solid #10b981;">
                <div class="metric-caption" style="color:#34d399;">Residential Trusted Generation</div>
                <div class="metric-hero" style="color:#34d399;">{res_total_kwh:,.0f} <span class="metric-unit" style="color:#34d399;">kWh</span></div>
                <div class="metric-footnote">
                    May–Oct 2026 ({res_normal_days}/{res_days_total or 533} plant-days normal; 0 unexplained dry-sky full days).
                </div>
            </div>
            <div class="apple-card" style="margin-bottom:0; border-top: 2px solid #f43f5e;">
                <div class="metric-caption" style="color:#fb7185;">Utility Candidate Shortfall</div>
                <div class="metric-hero" style="color:#fb7185;">{total_persistent:,.2f} <span class="metric-unit" style="color:#fb7185;">kWh</span></div>
                <div class="metric-footnote" style="color:#fda4af;">
                    Jun 11–17 test week ({persistent_pct:.2f}% sustained ≥45m drops; {p2_share:.1f}% at Plant 2).
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Short, Clear Portfolio Status & Conclusion
    oct15_fc_txt = ""
    if da_art.get("is_available", False) and not da_art["daily_test_df"].empty:
        d15 = da_art["daily_test_df"][da_art["daily_test_df"]["target_date"] == "2026-10-15"]
        if not d15.empty:
            oct15_fc_txt = (
                f"In archived October day-ahead evaluation (e.g., 2026-10-15), the 11 kWp rooftop portfolio forecast "
                f"{d15['pred_daily_kwh'].sum():.1f} kWh vs {d15['actual_daily_kwh'].sum():.1f} kWh recorded."
            )

    ov_takeaways = [
        f"Residential rooftops (Lucknow, 11 kWp): {res_normal_days} of {res_days_total or 533} audited plant-days operated normally; major low-generation drops (Sept 25–26, 153.8 mm rain) were weather-consistent, while 34 gap days reflect telemetry dropouts rather than confirmed faults.",
        f"Utility fleet (44 inverters, Jun 11–17, 2020): Produced {total_actual:,.1f} kWh vs {total_expected:,.1f} kWh expected; Plant 1 tracked closely ({p1_row['loss_percentage']:.2f}% loss) while Plant 2 drove {p2_share:.1f}% of candidate shortfall (led by {top_inv.get('SOURCE_KEY', 'Qf4GUc1pJu5T6c6')}).",
    ]
    if oct15_fc_txt:
        ov_takeaways.append(oct15_fc_txt)

    ov_page_exp = build_page_explanation(
        "overview",
        mode=explanation_mode,
        context={
            "total_actual_kwh": total_actual,
            "total_expected_kwh": total_expected,
            "total_persistent_kwh": total_persistent,
            "total_transient_kwh": max(0.0, total_potential - total_persistent),
            "test_r2": test_r2,
            "plant2_share_pct": p2_share,
            "top_inverter_key": top_inv.get("SOURCE_KEY", "Qf4GUc1pJu5T6c6"),
            "top_inverter_loss_kwh": float(top_inv.get("persistent_shortfall_kwh", 12.04)),
        },
    )
    update_live_dashboard_context(
        page_id="overview",
        page_title="Overview",
        mode=explanation_mode,
        selected_plant="Combined Portfolio (11 kWp Residential + 44 Utility Inverters)",
        selected_date="May–Oct 2026 & Jun 11–17, 2020",
        active_metrics={
            "residential_kwh": round(res_total_kwh, 1),
            "utility_actual_kwh": round(total_actual, 1),
            "utility_persistent_shortfall_kwh": round(total_persistent, 2),
            "utility_test_r2": round(test_r2, 4),
        },
        takeaways=ov_takeaways,
    )
    render_key_takeaways(ov_takeaways, mode=explanation_mode, title="Portfolio Status & Key Findings")

    # Quick Action Jump Row
    qa1, qa2, qa3 = st.columns(3)
    with qa1:
        if st.button("Open Generation Forecast →", type="primary", use_container_width=True, key="ov_go_forecast"):
            _navigate_to("Generation Forecast")
    with qa2:
        if st.button("Open Performance & Diagnostics →", use_container_width=True, key="ov_go_diag"):
            _navigate_to("Performance & Diagnostics")
    with qa3:
        if st.button("Explore Why ML? Evidence →", use_container_width=True, key="ov_go_ml"):
            _navigate_to("Why ML? Evidence")

    # One Clean Portfolio Snapshot Chart (Simple Toggle: Residential vs Utility)
    st.markdown("### Portfolio Generation Snapshot")
    snap_choice = st.radio(
        "Snapshot view",
        ["Residential Rooftops (3 Lucknow Homes · May–Oct 2026)", "Utility Fleet (44 Inverters · Jun 11–17, 2020)"],
        horizontal=True,
        label_visibility="collapsed",
        key="overview_snapshot_toggle",
    )

    if snap_choice.startswith("Residential") and res_art.get("is_available", False) and not res_art["daily_df"].empty:
        all_res_daily = res_art["daily_df"]
        pmeta_all = res_art["summary"].get("plants", {})
        fig_ov_res = go.Figure()
        for pid in sorted(pmeta_all.keys()):
            sub = all_res_daily[all_res_daily["plant_id"] == pid].sort_values("local_date")
            fig_ov_res.add_trace(
                go.Scatter(
                    x=pd.to_datetime(sub["local_date"]),
                    y=sub["specific_yield_kwh_per_kwp"],
                    mode="lines",
                    name=f"{pid} ({pmeta_all[pid]['installed_dc_kwp']:.0f} kWp)",
                    line=dict(color=PLANT_COLORS.get(pid, "#38bdf8"), width=1.9),
                    hovertemplate=f"{pid} | %{{x|%b %d}}<br>Yield: %{{y:.2f}} kWh/kWp<extra></extra>",
                )
            )
        format_chart_dark_theme(fig_ov_res, height=340)
        fig_ov_res.update_layout(
            yaxis_title="Daily Yield per kWp (kWh / kWp)",
            xaxis_title="Date (May – October 2026)",
        )
        st.plotly_chart(fig_ov_res, use_container_width=True)
        render_chart_explainer(
            build_chart_explanation("res_specific_yield_comparison", mode=explanation_mode, stats={"has_data": True}),
            mode=explanation_mode,
            label_suffix="Residential Daily Specific Yield",
        )
    else:
        fleet_ts = (
            test_df.groupby("TIMESTAMP")
            .agg(
                actual_kw=("AC_POWER_KW", "sum"),
                expected_kw=("expected_model", "sum"),
                persistent_count=("is_persistent_anomaly", "sum"),
            )
            .reset_index()
        )
        fig_fleet = go.Figure()
        fig_fleet.add_trace(
            go.Scatter(
                x=fleet_ts["TIMESTAMP"],
                y=fleet_ts["expected_kw"],
                mode="lines",
                name="Expected Fleet Power (kW)",
                line=dict(color="#38bdf8", width=1.8, dash="dash"),
            )
        )
        fig_fleet.add_trace(
            go.Scatter(
                x=fleet_ts["TIMESTAMP"],
                y=fleet_ts["actual_kw"],
                mode="lines",
                name="Measured Fleet Power (kW)",
                line=dict(color="#34d399", width=2.2),
            )
        )
        high_anom_ts = fleet_ts[fleet_ts["persistent_count"] >= 3]
        if not high_anom_ts.empty:
            fig_fleet.add_trace(
                go.Scatter(
                    x=high_anom_ts["TIMESTAMP"],
                    y=high_anom_ts["actual_kw"],
                    mode="markers",
                    name="≥3 Inverters in Persistent Drop",
                    marker=dict(color="#f43f5e", size=6, symbol="diamond"),
                )
            )
        format_chart_dark_theme(fig_fleet, height=340)
        fig_fleet.update_yaxes(title_text="Fleet AC Power (kW)")
        fig_fleet.update_xaxes(title_text="Timestamp (June 11 – 17, 2020)")
        st.plotly_chart(fig_fleet, use_container_width=True)
        render_chart_explainer(
            build_chart_explanation(
                "phase1_fleet_profile",
                mode=explanation_mode,
                stats={
                    "has_data": not fleet_ts.empty,
                    "total_actual_kwh": total_actual,
                    "total_expected_kwh": total_expected,
                    "total_persistent_kwh": total_persistent,
                    "multi_inverter_events": int(len(high_anom_ts)),
                },
            ),
            mode=explanation_mode,
            label_suffix="Utility Fleet Profile",
        )

    render_page_explanation(ov_page_exp, mode=explanation_mode)

# =============================================================================
# PAGE 2: GENERATION FORECAST (Dedicated First-Class Page)
# =============================================================================
elif active_view == "Generation Forecast":
    render_generation_forecast_page(format_chart_dark_theme, mode=explanation_mode)

# =============================================================================
# PAGE 3: PERFORMANCE & DIAGNOSTICS (Residential + Utility Unified Hub)
# =============================================================================
elif active_view == "Performance & Diagnostics":
    st.markdown(
        """
        <div style="margin-bottom:12px;">
            <h1>Performance &amp; Diagnostics</h1>
            <div style="font-size:0.98rem; color:#94a3b8;">
                Inspect historical generation, weather-adjusted deviations, storm audits, data quality, and inverter prioritization.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    diag_domain = st.radio(
        "Diagnostic Domain",
        ["Residential Performance (3 Lucknow Homes)", "Utility-Scale Performance (44 Inverters)"],
        horizontal=True,
        label_visibility="collapsed",
        key="perf_diag_domain_radio",
    )

    if diag_domain.startswith("Residential"):
        render_residential_page(format_chart_dark_theme, mode=explanation_mode, embedded_in_diagnostics=True)
    else:
        # Streamlined Utility-Scale Performance (3 Hero Metrics + Fleet Chart + Facility Balance + Prioritization Table)
        st.markdown(
            f"""
            <div class="responsive-grid-3" style="margin-bottom:16px;">
                <div class="apple-card" style="margin-bottom:0; border-top: 2px solid #10b981;">
                    <div class="metric-caption" style="color:#34d399;">Measured Fleet Generation</div>
                    <div class="metric-hero" style="color:#34d399;">{total_actual:,.1f}<span class="metric-unit" style="color:#34d399;">kWh</span></div>
                    <div class="metric-footnote">Model expected: {total_expected:,.1f} kWh (Jun 11–17, 2020).</div>
                </div>
                <div class="apple-card" style="margin-bottom:0; border-top: 2px solid #f43f5e;">
                    <div class="metric-caption" style="color:#fb7185;">Persistent Candidate Shortfall</div>
                    <div class="metric-hero" style="color:#fb7185;">{total_persistent:,.2f}<span class="metric-unit" style="color:#fb7185;">kWh</span></div>
                    <div class="metric-footnote" style="color:#fda4af;">{persistent_pct:.2f}% sustained ≥45m · {total_potential - total_persistent:,.2f} kWh transient filtered.</div>
                </div>
                <div class="apple-card" style="margin-bottom:0; border-top: 2px solid #38bdf8;">
                    <div class="metric-caption" style="color:#38bdf8;">Model Test Fit (R²)</div>
                    <div class="metric-hero" style="color:#38bdf8;">{test_r2:.4f}</div>
                    <div class="metric-footnote">Test MAE 0.0704 kW · Plant 1 R² 0.963 · Plant 2 R² 0.381.</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        u_tab1, u_tab2 = st.tabs(["Plant Performance & Shortfall", "Inverter Prioritization (44 Units)"])

        with u_tab1:
            fleet_ts = (
                test_df.groupby("TIMESTAMP")
                .agg(
                    actual_kw=("AC_POWER_KW", "sum"),
                    expected_kw=("expected_model", "sum"),
                    persistent_count=("is_persistent_anomaly", "sum"),
                )
                .reset_index()
            )
            fig_fleet = go.Figure()
            fig_fleet.add_trace(
                go.Scatter(x=fleet_ts["TIMESTAMP"], y=fleet_ts["expected_kw"], mode="lines", name="Expected Power (kW)", line=dict(color="#38bdf8", width=1.8, dash="dash"))
            )
            fig_fleet.add_trace(
                go.Scatter(x=fleet_ts["TIMESTAMP"], y=fleet_ts["actual_kw"], mode="lines", name="Measured Power (kW)", line=dict(color="#34d399", width=2.2))
            )
            high_anom_ts = fleet_ts[fleet_ts["persistent_count"] >= 3]
            if not high_anom_ts.empty:
                fig_fleet.add_trace(
                    go.Scatter(x=high_anom_ts["TIMESTAMP"], y=high_anom_ts["actual_kw"], mode="markers", name="≥3 Inverters Persistent Drop", marker=dict(color="#f43f5e", size=7, symbol="diamond"))
                )
            format_chart_dark_theme(fig_fleet, height=340)
            fig_fleet.update_yaxes(title_text="Fleet AC Power (kW)")
            fig_fleet.update_xaxes(title_text="Timestamp (June 11 – 17, 2020)")
            st.plotly_chart(fig_fleet, use_container_width=True)
            render_chart_explainer(
                build_chart_explanation(
                    "phase1_fleet_profile",
                    mode=explanation_mode,
                    stats={
                        "has_data": not fleet_ts.empty,
                        "total_actual_kwh": total_actual,
                        "total_expected_kwh": total_expected,
                        "total_persistent_kwh": total_persistent,
                        "multi_inverter_events": int(len(high_anom_ts)),
                    },
                ),
                mode=explanation_mode,
                label_suffix="Utility Fleet Generation",
            )

            pc1, pc2 = st.columns([1.05, 1.15])
            with pc1:
                fig_bar = go.Figure()
                fig_bar.add_trace(go.Bar(x=[f"Plant {r['PLANT_ID']}" for _, r in plant_summary.iterrows()], y=plant_summary["actual_generation_kwh"], name="Actual (kWh)", marker_color="#0d9488"))
                fig_bar.add_trace(go.Bar(x=[f"Plant {r['PLANT_ID']}" for _, r in plant_summary.iterrows()], y=plant_summary["persistent_shortfall_kwh"], name="Persistent Shortfall (kWh)", marker_color="#f43f5e"))
                format_chart_dark_theme(fig_bar, height=270)
                fig_bar.update_layout(barmode="stack", yaxis_title="Energy (kWh)")
                st.plotly_chart(fig_bar, use_container_width=True)
            with pc2:
                disp_plants = plant_summary[["PLANT_ID", "actual_generation_kwh", "expected_generation_kwh", "persistent_shortfall_kwh", "loss_percentage", "persistent_anomaly_hours"]].copy()
                disp_plants.columns = ["Plant ID", "Actual (kWh)", "Expected (kWh)", "Shortfall (kWh)", "Loss %", "Alert Hours"]
                st.dataframe(disp_plants, use_container_width=True, hide_index=True)
                if st.button("Inspect Individual Inverters in Plant & Inverter Explorer →", key="diag_jump_explorer"):
                    _navigate_to("Plant & Inverter Explorer")

            render_chart_explainer(
                build_chart_explanation(
                    "phase1_facility_bar",
                    mode=explanation_mode,
                    stats={
                        "has_data": p1_row is not None and p2_row is not None,
                        "p1_loss_pct": float(p1_row["loss_percentage"]) if p1_row is not None else 0.0,
                        "p2_loss_pct": float(p2_row["loss_percentage"]) if p2_row is not None else 0.0,
                        "p2_share_pct": p2_share,
                        "p1_shortfall_kwh": float(p1_row["persistent_shortfall_kwh"]) if p1_row is not None else 0.0,
                        "p2_shortfall_kwh": float(p2_row["persistent_shortfall_kwh"]) if p2_row is not None else 0.0,
                    },
                ),
                mode=explanation_mode,
                label_suffix="Plant 1 vs Plant 2 Balance",
            )

        with u_tab2:
            f_col1, f_col2, f_col3 = st.columns([1, 1.2, 1.2])
            with f_col1:
                rank_plant_filter = st.selectbox("Facility Filter", options=["All Plants", "Plant 4135001", "Plant 4136001"], key="diag_rank_plant")
            with f_col2:
                min_loss_kwh = st.slider("Min Shortfall (kWh)", min_value=0.0, max_value=15.0, value=0.0, step=0.5, key="diag_rank_min")
            with f_col3:
                search_key = st.text_input("Search Inverter ID", placeholder="e.g. Qf4GUc1pJu5T6c6", key="diag_rank_search")

            filtered_ranking = inverter_summary.copy()
            if rank_plant_filter != "All Plants":
                pid_target = 4135001 if "4135001" in rank_plant_filter else 4136001
                filtered_ranking = filtered_ranking[filtered_ranking["PLANT_ID"].astype(str) == str(pid_target)]
            if min_loss_kwh > 0:
                filtered_ranking = filtered_ranking[filtered_ranking["persistent_shortfall_kwh"] >= min_loss_kwh]
            if search_key.strip():
                filtered_ranking = filtered_ranking[filtered_ranking["SOURCE_KEY"].str.contains(search_key.strip(), case=False)]

            disp_df = filtered_ranking[
                ["urgency_rank", "PLANT_ID", "SOURCE_KEY", "actual_generation_kwh", "expected_generation_kwh", "persistent_shortfall_kwh", "loss_percentage", "persistent_anomaly_hours"]
            ].copy()
            disp_df.columns = ["Rank", "Plant", "Inverter Key", "Actual (kWh)", "Expected (kWh)", "Shortfall (kWh)", "Loss %", "Alert Hours"]
            st.dataframe(disp_df, use_container_width=True, hide_index=True)
            st.download_button(
                label="Export Investigation Priorities (CSV)",
                data=disp_df.to_csv(index=False),
                file_name="inverter_investigation_ranking.csv",
                mime="text/csv",
                key="diag_export_csv",
            )
            st.caption("Shortfall reflects candidate energy deficits relative to weather expectations, not confirmed hardware faults or recoverable revenue.")

# =============================================================================
# PAGE 4: WHY ML? EVIDENCE
# =============================================================================
elif active_view == "Why ML? Evidence":
    render_ml_value_page(format_chart_dark_theme, mode=explanation_mode)

# =============================================================================
# PAGE 5: SOLAR INTELLIGENCE ASSISTANT
# =============================================================================
elif active_view == "Solar Intelligence Assistant":
    render_assistant_page(mode=explanation_mode)

# =============================================================================
# ADVANCED TOOL 1: Plant & Inverter Explorer
# =============================================================================
elif active_view == "Plant & Inverter Explorer":
    st.markdown(
        """
        <div style="margin-bottom:16px;">
            <h1>Inverter Telemetry & Anomaly Explorer</h1>
            <div style="font-size:0.98rem; color:#94a3b8;">
                Inspect high-resolution 15-minute generation profiles, baseline tracking, and understand why specific inverters were flagged.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([1, 1.4, 1.4])

    with ctrl_col1:
        selected_plant = st.selectbox(
            "Select Facility",
            options=[4135001, 4136001],
            format_func=lambda x: f"Plant {x}",
        )

    plant_inverters = sorted(test_df[test_df["PLANT_ID"] == selected_plant]["SOURCE_KEY"].unique())

    with ctrl_col2:
        # Default to highest priority inverter in Plant 2 if selected
        default_idx = 0
        if selected_plant == 4136001 and "Qf4GUc1pJu5T6c6" in plant_inverters:
            default_idx = plant_inverters.index("Qf4GUc1pJu5T6c6")
        selected_inverter = st.selectbox(
            "Select Inverter (SOURCE_KEY)",
            options=plant_inverters,
            index=default_idx,
        )

    test_dates = sorted(test_df["TIMESTAMP"].dt.date.unique())
    with ctrl_col3:
        selected_date_range = st.date_input(
            "Observation Window",
            value=(test_dates[0], test_dates[-1]),
            min_value=test_dates[0],
            max_value=test_dates[-1],
        )

    if isinstance(selected_date_range, (list, tuple)) and len(selected_date_range) == 2:
        start_date, end_date = selected_date_range
    else:
        start_date = end_date = selected_date_range

    sub_mask = (
        (test_df["PLANT_ID"] == selected_plant)
        & (test_df["SOURCE_KEY"] == selected_inverter)
        & (test_df["TIMESTAMP"].dt.date >= start_date)
        & (test_df["TIMESTAMP"].dt.date <= end_date)
    )
    inv_df = test_df[sub_mask].sort_values("TIMESTAMP")

    if inv_df.empty:
        st.info("No records observed for the selected date range and inverter.")
    else:
        power_series = inv_df["AC_POWER_KW"] if "AC_POWER_KW" in inv_df.columns else (inv_df["AC_POWER"] / 1000.0)
        inv_actual = (power_series * 0.25).sum()
        inv_expected = (inv_df["expected_model"] * 0.25).sum()
        inv_pos_residual = np.maximum(0.0, inv_df["expected_model"] - power_series)
        inv_total_shortfall = (inv_pos_residual * 0.25).sum()
        inv_pers_loss = (inv_pos_residual[inv_df["is_persistent_anomaly"]] * 0.25).sum()
        inv_flagged_hrs = inv_df["is_persistent_anomaly"].sum() * 0.25
        inv_flagged_count = int(inv_df["is_persistent_anomaly"].sum())
        inv_capacity = capacities.get((selected_plant, selected_inverter), 1.25)
        loss_pct = (inv_pers_loss / inv_expected * 100.0) if inv_expected > 0 else 0.0

        exp_page_exp = build_page_explanation(
            "explorer",
            mode=explanation_mode,
            context={
                "selected_plant": selected_plant,
                "selected_inverter": selected_inverter,
                "inv_actual_kwh": float(inv_actual),
                "inv_expected_kwh": float(inv_expected),
                "inv_pers_loss_kwh": float(inv_pers_loss),
                "inv_flagged_hrs": float(inv_flagged_hrs),
                "inv_flagged_count": inv_flagged_count,
            },
        )
        update_live_dashboard_context(
            page_id="explorer",
            page_title="Plant & Inverter Explorer",
            mode=explanation_mode,
            selected_plant=f"Plant {selected_plant} / {selected_inverter}",
            selected_date=f"{start_date} to {end_date}",
            active_metrics={
                "observed_kwh": round(float(inv_actual), 2),
                "expected_kwh": round(float(inv_expected), 2),
                "persistent_shortfall_kwh": round(float(inv_pers_loss), 2),
                "alert_hours": round(float(inv_flagged_hrs), 2),
            },
            takeaways=exp_page_exp["takeaways"],
        )
        render_key_takeaways(exp_page_exp["takeaways"], mode=explanation_mode)
        render_page_explanation(exp_page_exp, mode=explanation_mode)

        # Status Detection Evidence Banner
        if inv_flagged_count > 0:
            pers_sub = inv_df[inv_df["is_persistent_anomaly"]]
            ml_hits = int((pers_sub["res_model"] > pers_sub["thresh_model"]).sum())
            cohort_hits = int((pers_sub["res_cohort"] > pers_sub["thresh_cohort"]).sum())
            if ml_hits > 0 and cohort_hits > 0:
                trigger_text = f"exceeded the <strong>Machine Learning Baseline</strong> ({ml_hits} intervals) and/or the <strong>Peer Cohort Benchmark</strong> ({cohort_hits} intervals)"
            elif ml_hits > 0:
                trigger_text = f"exceeded the <strong>Machine Learning Baseline</strong> ({ml_hits} intervals)"
            else:
                trigger_text = f"exceeded the <strong>Peer Cohort Benchmark</strong> ({cohort_hits} intervals)"
            status_html = f"""
            <div class="apple-card" style="border-left: 4px solid #f43f5e; margin-bottom: 20px;">
                <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px;">
                    <div style="display:flex; align-items:center; gap:8px;">
                        <span class="pill pill-coral">🚨 Candidate Underperformance Detected</span>
                        <span class="pill pill-neutral">Inverter {selected_inverter}</span>
                        <span class="pill pill-neutral">Empirical Peak Capacity: {inv_capacity:.2f} kW</span>
                    </div>
                    <div style="font-size:0.8rem; color:#94a3b8;">Historical Observations + Model Predictions (Jun 11–17)</div>
                </div>
                <div style="margin-top:12px; font-size:0.88rem; color:#cbd5e1; line-height:1.6;">
                    <strong>Detection Evidence:</strong> This inverter triggered <strong>{inv_flagged_count} anomalous intervals ({inv_flagged_hrs:.2f} alert-hours)</strong>
                    of continuous candidate underperformance (&ge; 45 minutes). Generation {trigger_text}
                    under favorable solar irradiance, yielding an estimated <strong>{inv_pers_loss:,.2f} kWh</strong> persistent shortfall (out of {inv_total_shortfall:,.2f} kWh total positive residual shortfall).
                </div>
            </div>
            """
        else:
            status_html = f"""
            <div class="apple-card" style="border-left: 4px solid #10b981; margin-bottom: 20px;">
                <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px;">
                    <div style="display:flex; align-items:center; gap:8px;">
                        <span class="pill pill-evergreen">✅ Healthy Baseline Operation</span>
                        <span class="pill pill-neutral">Inverter {selected_inverter}</span>
                        <span class="pill pill-neutral">Rated Capacity: {inv_capacity:.2f} kW</span>
                    </div>
                    <div style="font-size:0.8rem; color:#94a3b8;">Historical Out-of-Time Held-Out Test</div>
                </div>
                <div style="margin-top:12px; font-size:0.88rem; color:#cbd5e1; line-height:1.6;">
                    <strong>Detection Evidence:</strong> Generation closely tracks meteorological expectations and peer cohort baselines.
                    Zero persistent candidate underperformance events were detected across the observation window.
                </div>
            </div>
            """
        st.markdown(status_html, unsafe_allow_html=True)

        # Inverter Metric Cards Strip
        st.markdown(
            f"""
            <div style="display:grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 14px; margin-bottom: 20px;">
                <div class="apple-subcard">
                    <div class="metric-caption">Observed Generation</div>
                    <div class="metric-hero" style="font-size:1.65rem;">{inv_actual:,.2f}<span class="metric-unit">kWh</span></div>
                    <div class="metric-footnote">Metered inverter active energy</div>
                </div>
                <div class="apple-subcard">
                    <div class="metric-caption">Expected Generation</div>
                    <div class="metric-hero" style="font-size:1.65rem;">{inv_expected:,.2f}<span class="metric-unit">kWh</span></div>
                    <div class="metric-footnote">Conditioned on weather potential</div>
                </div>
                <div class="apple-subcard">
                    <div class="metric-caption" style="color:#fb7185;">Persistent Shortfall</div>
                    <div class="metric-hero" style="font-size:1.65rem; color:#fb7185;">{inv_pers_loss:,.2f}<span class="metric-unit" style="color:#fb7185;">kWh</span></div>
                    <div class="metric-footnote" style="color:#fda4af;">{loss_pct:.1f}% persistent shortfall (&ge;45m)</div>
                </div>
                <div class="apple-subcard">
                    <div class="metric-caption">Inverter Alert-Hours</div>
                    <div class="metric-hero" style="font-size:1.65rem;">{inv_flagged_hrs:.2f}<span class="metric-unit">hrs</span></div>
                    <div class="metric-footnote">{inv_flagged_count} anomalous 15m intervals</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Separate Chart Panels with Explicit Units on Every Axis
        st.markdown("### Generation Profiles & Dual-Baseline Tracking")

        # Panel 1: Active Power (kW) vs Baseline & Peer Cohort
        fig_p1 = go.Figure()
        fig_p1.add_trace(
            go.Scatter(
                x=inv_df["TIMESTAMP"],
                y=inv_df["expected_model"],
                mode="lines",
                name="Expected Power (Model)",
                line=dict(color="#38bdf8", width=1.8, dash="dash"),
                hovertemplate="Model Expected: %{y:.2f} kW<extra></extra>",
            )
        )
        fig_p1.add_trace(
            go.Scatter(
                x=inv_df["TIMESTAMP"],
                y=inv_df["expected_cohort"],
                mode="lines",
                name="Peer Cohort Benchmark",
                line=dict(color="#818cf8", width=1.4, dash="dot"),
                hovertemplate="Cohort Peer Median: %{y:.2f} kW<extra></extra>",
            )
        )
        fig_p1.add_trace(
            go.Scatter(
                x=inv_df["TIMESTAMP"],
                y=power_series,
                mode="lines+markers",
                name="Actual Power (kW)",
                marker=dict(size=3, color="#34d399"),
                line=dict(color="#34d399", width=2.2),
                hovertemplate="Actual Power: %{y:.2f} kW<extra></extra>",
            )
        )

        anom_pts = inv_df[inv_df["is_persistent_anomaly"]]
        if not anom_pts.empty:
            anom_power = power_series.loc[anom_pts.index]
            fig_p1.add_trace(
                go.Scatter(
                    x=anom_pts["TIMESTAMP"],
                    y=anom_power,
                    mode="markers",
                    name="Persistent Candidate Anomaly (≥45m)",
                    marker=dict(color="#f43f5e", size=8, symbol="circle", line=dict(color="#ffffff", width=1.2)),
                    hovertemplate="🚨 Persistent Anomaly Exceedance<br>Actual: %{y:.2f} kW<extra></extra>",
                )
            )

        format_chart_dark_theme(fig_p1, height=330)
        fig_p1.update_yaxes(title_text="Active Power (kW)", range=[0, max(1.5, inv_capacity * 1.15)])
        fig_p1.update_xaxes(title_text="Timestamp")
        st.plotly_chart(fig_p1, use_container_width=True)
        render_chart_explainer(
            build_chart_explanation(
                "phase1_inverter_profile",
                mode=explanation_mode,
                stats={
                    "has_data": not inv_df.empty,
                    "inverter": selected_inverter,
                    "actual_kwh": float(inv_actual),
                    "expected_kwh": float(inv_expected),
                    "pers_loss_kwh": float(inv_pers_loss),
                    "flagged_count": inv_flagged_count,
                    "flagged_hours": float(inv_flagged_hrs),
                },
            ),
            mode=explanation_mode,
            label_suffix="Inverter Power vs Dual Baselines",
        )

        # Panel 2: Underperformance Residuals & Calibrated Thresholds
        col_res, col_weather = st.columns([1.1, 1])

        with col_res:
            st.markdown("### Underperformance Residuals & Thresholds")
            fig_res = go.Figure()
            fig_res.add_trace(
                go.Scatter(
                    x=inv_df["TIMESTAMP"],
                    y=inv_df["res_model"],
                    mode="lines",
                    name="Model Residual (Expected - Actual kW)",
                    line=dict(color="#38bdf8", width=1.5),
                    hovertemplate="Model Res: %{y:.3f} kW<extra></extra>",
                )
            )
            fig_res.add_trace(
                go.Scatter(
                    x=inv_df["TIMESTAMP"],
                    y=inv_df["thresh_model"],
                    mode="lines",
                    name="Model Threshold (95th Quantile)",
                    line=dict(color="#f43f5e", width=1.2, dash="dash"),
                    hovertemplate="Model Thresh: %{y:.3f} kW<extra></extra>",
                )
            )
            fig_res.add_trace(
                go.Scatter(
                    x=inv_df["TIMESTAMP"],
                    y=inv_df["res_cohort"],
                    mode="lines",
                    name="Cohort Residual (Peer - Actual kW)",
                    line=dict(color="#818cf8", width=1.3, dash="dot"),
                    hovertemplate="Cohort Res: %{y:.3f} kW<extra></extra>",
                )
            )
            format_chart_dark_theme(fig_res, height=270)
            fig_res.update_yaxes(title_text="Residual Deficit (kW)")
            st.plotly_chart(fig_res, use_container_width=True)
            render_chart_explainer(
                build_chart_explanation(
                    "phase1_residuals",
                    mode=explanation_mode,
                    stats={
                        "has_data": not inv_df.empty,
                        "inverter": selected_inverter,
                        "max_res_model": float(inv_df["res_model"].max()),
                        "intervals_above_thresh": int(
                            ((inv_df["res_model"] > inv_df["thresh_model"]) | (inv_df["res_cohort"] > inv_df["thresh_cohort"])).sum()
                        ),
                    },
                ),
                mode=explanation_mode,
                label_suffix="Residuals & Thresholds",
            )

        with col_weather:
            st.markdown("### Synchronous Meteorological Conditions")
            fig_met = make_subplots(specs=[[{"secondary_y": True}]])
            fig_met.add_trace(
                go.Scatter(
                    x=inv_df["TIMESTAMP"],
                    y=inv_df["IRRADIATION"],
                    name="Irradiation (kW/m²)",
                    line=dict(color="#fbbf24", width=1.8),
                    hovertemplate="Irradiance: %{y:.3f} kW/m²<extra></extra>",
                ),
                secondary_y=False,
            )
            fig_met.add_trace(
                go.Scatter(
                    x=inv_df["TIMESTAMP"],
                    y=inv_df["MODULE_TEMPERATURE"],
                    name="Module Temp (°C)",
                    line=dict(color="#f97316", width=1.4, dash="dash"),
                    hovertemplate="Module Temp: %{y:.1f} °C<extra></extra>",
                ),
                secondary_y=True,
            )
            fig_met.add_trace(
                go.Scatter(
                    x=inv_df["TIMESTAMP"],
                    y=inv_df["AMBIENT_TEMPERATURE"],
                    name="Ambient Temp (°C)",
                    line=dict(color="#94a3b8", width=1.2, dash="dot"),
                    hovertemplate="Ambient Temp: %{y:.1f} °C<extra></extra>",
                ),
                secondary_y=True,
            )
            format_chart_dark_theme(fig_met, height=270)
            fig_met.update_yaxes(title_text="Irradiation (kW/m²)", secondary_y=False)
            fig_met.update_yaxes(title_text="Temperature (°C)", secondary_y=True)
            st.plotly_chart(fig_met, use_container_width=True)
            render_chart_explainer(
                build_chart_explanation(
                    "phase1_weather",
                    mode=explanation_mode,
                    stats={
                        "has_data": not inv_df.empty,
                        "max_irr": float(inv_df["IRRADIATION"].max()),
                        "max_mod_temp": float(inv_df["MODULE_TEMPERATURE"].max()),
                        "max_amb_temp": float(inv_df["AMBIENT_TEMPERATURE"].max()),
                    },
                ),
                mode=explanation_mode,
                label_suffix="Meteorological Conditions",
            )

# -----------------------------------------------------------------------------
# VIEW 3: Inverter Loss Prioritization
# -----------------------------------------------------------------------------
elif active_view == "Inverter Loss Prioritization":
    st.markdown(
        """
        <div style="margin-bottom:16px;">
            <h1>Inverter Loss Prioritization & Investigation Ranking</h1>
            <div style="font-size:0.98rem; color:#94a3b8;">
                Rank all 44 inverters by accumulated actionable shortfall (kWh) to schedule targeted physical investigations.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    f_col1, f_col2, f_col3 = st.columns([1, 1.2, 1.2])
    with f_col1:
        rank_plant_filter = st.selectbox("Facility Filter", options=["All Plants", "Plant 4135001", "Plant 4136001"])
    with f_col2:
        min_loss_kwh = st.slider("Min Persistent Shortfall Filter (kWh)", min_value=0.0, max_value=15.0, value=0.0, step=0.5)
    with f_col3:
        search_key = st.text_input("Search Inverter ID", placeholder="e.g. Qf4GUc1pJu5T6c6")

    filtered_ranking = inverter_summary.copy()
    if rank_plant_filter != "All Plants":
        pid_target = 4135001 if "4135001" in rank_plant_filter else 4136001
        filtered_ranking = filtered_ranking[filtered_ranking["PLANT_ID"].astype(str) == str(pid_target)]

    if min_loss_kwh > 0:
        filtered_ranking = filtered_ranking[filtered_ranking["persistent_shortfall_kwh"] >= min_loss_kwh]

    if search_key.strip():
        filtered_ranking = filtered_ranking[filtered_ranking["SOURCE_KEY"].str.contains(search_key.strip(), case=False)]

    prio_exp = build_page_explanation(
        "prioritization",
        mode=explanation_mode,
        context={
            "n_shown": len(filtered_ranking),
            "n_total": len(inverter_summary),
            "filtered_loss_kwh": float(filtered_ranking["persistent_shortfall_kwh"].sum()) if not filtered_ranking.empty else 0.0,
            "top_filtered_inv": str(filtered_ranking.iloc[0]["SOURCE_KEY"]) if not filtered_ranking.empty else None,
            "top_filtered_loss": float(filtered_ranking.iloc[0]["persistent_shortfall_kwh"]) if not filtered_ranking.empty else None,
        },
    )
    update_live_dashboard_context(
        page_id="prioritization",
        page_title="Inverter Loss Prioritization",
        mode=explanation_mode,
        selected_plant=rank_plant_filter,
        selected_date="2020-06-11 to 2020-06-17",
        active_metrics={
            "inverters_displayed": len(filtered_ranking),
            "filtered_shortfall_kwh": round(float(filtered_ranking["persistent_shortfall_kwh"].sum()), 2) if not filtered_ranking.empty else 0.0,
        },
        takeaways=prio_exp["takeaways"],
    )
    render_key_takeaways(prio_exp["takeaways"], mode=explanation_mode)
    render_page_explanation(prio_exp, mode=explanation_mode)

    st.markdown(f"**Displaying {len(filtered_ranking)} of {len(inverter_summary)} monitored inverters:**")

    disp_df = filtered_ranking[
        [
            "urgency_rank",
            "PLANT_ID",
            "SOURCE_KEY",
            "actual_generation_kwh",
            "expected_generation_kwh",
            "persistent_shortfall_kwh",
            "loss_percentage",
            "persistent_anomaly_hours",
            "total_intervals",
        ]
    ].copy()

    disp_df.columns = [
        "Rank",
        "Plant",
        "Inverter Key",
        "Actual (kWh)",
        "Expected (kWh)",
        "Persistent Shortfall (kWh)",
        "Loss %",
        "Alert-Hours (hrs)",
        "Valid Intervals",
    ]

    st.dataframe(
        disp_df.style.format(
            {
                "Actual (kWh)": "{:,.2f}",
                "Expected (kWh)": "{:,.2f}",
                "Persistent Shortfall (kWh)": "{:,.2f}",
                "Loss %": "{:.1f}%",
                "Alert-Hours (hrs)": "{:.2f}h",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.caption(
        "Operational Note: Alert-hours represent accumulated inverter-level alert duration across individual inverters (≥45m episodes), "
        "not concurrent plant-wide outage time. Persistent shortfall estimates indicate candidate generation losses relative to "
        "weather potential, not guaranteed financial revenue losses."
    )

    # Export Button
    st.download_button(
        label="📥 Export Investigation Priorities (CSV)",
        data=disp_df.to_csv(index=False),
        file_name="inverter_investigation_ranking.csv",
        mime="text/csv",
    )

# -----------------------------------------------------------------------------
# VIEW 4: Interactive Synthetic Demo
# -----------------------------------------------------------------------------
elif active_view == "Interactive Synthetic Demo":
    st.markdown(
        """
        <div style="margin-bottom:14px;">
            <h1>Interactive Synthetic Underperformance Sandbox</h1>
            <div style="font-size:0.98rem; color:#94a3b8;">
                Evaluate the sensitivity of the dual-baseline detection engine by testing controlled power reductions,
                and observe how the persistence filter suppresses transient environmental fluctuations.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Clear Experimental Sandbox Badge & Responsible Disclaimer
    st.markdown(
        """
        <div class="apple-card" style="border-left: 4px solid #6366f1; margin-bottom: 22px;">
            <div style="display:flex; align-items:center; gap:8px; margin-bottom:8px;">
                <span class="pill pill-indigo">🧪 SYNTHETIC TESTBENCH SANDBOX</span>
                <span class="pill pill-neutral">Isolated In-Memory Copy</span>
            </div>
            <div style="font-size:0.86rem; color:#cbd5e1; line-height:1.55;">
                <strong>Sandbox Guarantee:</strong> Simulations are executed on an isolated in-memory copy of test data.
                Historical observation records remain strictly unaltered.
                <em>Important:</em> Passing synthetic injection tests demonstrates algorithmic rule compliance and persistence filtering,
                but does not prove real-world fault-detection accuracy without ground-truth physical maintenance tickets.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    sim_col1, sim_col2, sim_col3 = st.columns([1, 1, 1])

    with sim_col1:
        sim_plant = st.selectbox("Simulation Facility", options=[4135001, 4136001], format_func=lambda x: f"Plant {x}")
        sim_inverters = sorted(test_df[test_df["PLANT_ID"] == sim_plant]["SOURCE_KEY"].unique())
        sim_inverter = st.selectbox("Target Inverter", options=sim_inverters, index=0)

    sunny_sub = test_df[(test_df["PLANT_ID"] == sim_plant) & (test_df["SOURCE_KEY"] == sim_inverter) & (test_df["IRRADIATION"] > 0.6)].sort_values("TIMESTAMP")
    sample_timestamps = sunny_sub["TIMESTAMP"].dt.floor("15min").unique()

    with sim_col2:
        sim_reduction = st.slider("Power Reduction Severity (%)", min_value=10, max_value=100, value=60, step=5)
        sim_duration_intervals = st.slider(
            "Duration (15-min Intervals)",
            min_value=1,
            max_value=8,
            value=3,
            help="1 interval = 15m (transient dip); 2 intervals = 30m; ≥3 intervals = persistent candidate anomaly.",
        )

    with sim_col3:
        sim_start_time = st.selectbox(
            "Start Timestamp (Sunny Daylight)",
            options=sample_timestamps[:20],
            format_func=lambda x: str(x)[5:16],
        )
        st.write("")
        run_sim_btn = st.button("🚀 Run Synthetic Detection Test", type="primary", use_container_width=True)

    if "sim_auto_init" not in st.session_state:
        st.session_state["sim_auto_init"] = True

    should_run_sim = run_sim_btn or st.session_state.get("sim_auto_init", False)
    if should_run_sim:
        with st.spinner("Executing simulation and running detection pipelines..."):
            sim_result = simulate_synthetic_event(
                test_df=test_df,
                plant_id=sim_plant,
                source_key=sim_inverter,
                start_time=pd.Timestamp(sim_start_time),
                duration_intervals=sim_duration_intervals,
                reduction_pct=sim_reduction,
                val_thresholds_model=val_thresh_model,
                val_thresholds_cohort=val_thresh_cohort,
                capacities=capacities,
                pipeline=pipeline,
                features=features,
            )

        st.markdown("### Simulation Decision Analysis")

        res_col1, res_col2, res_col3, res_col4 = st.columns(4)
        with res_col1:
            st.metric("Injected Duration", f"{sim_result['duration_minutes']} mins", f"{sim_duration_intervals} intervals")
        with res_col2:
            st.metric("Power Reduction", f"-{sim_reduction}%", f"-{sim_result.get('injected_energy_drop_kwh', 0.0):.3f} kWh injected")
        with res_col3:
            delay_val = sim_result.get("detection_delay_minutes")
            st.metric(
                "Detection Delay",
                f"{delay_val:.0f} min" if delay_val is not None else "Suppressed",
                f"{sim_result.get('flagged_shortfall_kwh', 0.0):.3f} kWh flagged",
            )
        with res_col4:
            if sim_result["event_detected"]:
                st.markdown(
                    '<div style="margin-top:12px;"><span class="pill pill-coral" style="font-size:0.84rem;">🚨 PERSISTENT ANOMALY TRIGGERED</span></div>',
                    unsafe_allow_html=True,
                )
            elif sim_duration_intervals < 3:
                st.markdown(
                    '<div style="margin-top:12px;"><span class="pill pill-evergreen" style="font-size:0.84rem;">✅ SUPPRESSED AS TRANSIENT (&lt;45m)</span></div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    '<div style="margin-top:12px;"><span class="pill pill-amber" style="font-size:0.84rem;">ℹ️ BELOW CALIBRATED THRESHOLD</span></div>',
                    unsafe_allow_html=True,
                )

        if sim_result["event_detected"]:
            st.markdown(
                f"""
                <div class="apple-card" style="border-left: 4px solid #f43f5e; margin-top:14px;">
                    🎯 <strong>Persistent Candidate Event Detected (Synthetic Experiment):</strong> The injected -{sim_reduction}% drop
                    persisted for {sim_result['duration_minutes']} minutes (&ge; 45m), exceeded calibrated validation thresholds across
                    {sim_result.get('persistent_intervals_flagged', 0)} intervals (detection delay: {sim_result.get('detection_delay_minutes', 45):.0f} min),
                    and isolated {sim_result.get('flagged_shortfall_kwh', 0.0):.3f} kWh of flagged shortfall.
                </div>
                """,
                unsafe_allow_html=True,
            )
        elif sim_duration_intervals < 3:
            st.markdown(
                f"""
                <div class="apple-card" style="border-left: 4px solid #10b981; margin-top:14px;">
                    🛡️ <strong>Persistence Filter Engaged (Synthetic Experiment):</strong> Event duration was {sim_result['duration_minutes']} minutes
                    ({sim_duration_intervals} intervals). Because the persistence rule enforces &ge; 3 consecutive intervals (45m),
                    the engine suppressed the alert, protecting operators from nuisance alarms during transient cloud shadows.
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="apple-card" style="border-left: 4px solid #f59e0b; margin-top:14px;">
                    ℹ️ <strong>No Persistent Alert Triggered (Below Threshold):</strong> Although the injected drop lasted {sim_result['duration_minutes']} minutes,
                    only {sim_result.get('candidate_intervals_exceeded', 0)} of {sim_duration_intervals} intervals exceeded the validation-calibrated ML or peer-cohort
                    thresholds consecutively (fewer than 3 consecutive intervals). Increase reduction severity to observe escalation.
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Plot Simulation Timeline
        sim_timeline = sim_result["timeline"]
        t_start = pd.Timestamp(sim_start_time) - pd.Timedelta(hours=2)
        t_end = pd.Timestamp(sim_start_time) + pd.Timedelta(hours=4)
        slice_view = sim_timeline[(sim_timeline["TIMESTAMP"] >= t_start) & (sim_timeline["TIMESTAMP"] <= t_end)]
        power_series_sim = slice_view["AC_POWER_KW"] if "AC_POWER_KW" in slice_view.columns else (slice_view["AC_POWER"] / 1000.0)

        # Also extract unmodified historical trace for transparent comparison
        orig_slice = test_df[
            (test_df["PLANT_ID"] == sim_plant)
            & (test_df["SOURCE_KEY"] == sim_inverter)
            & (test_df["TIMESTAMP"] >= t_start)
            & (test_df["TIMESTAMP"] <= t_end)
        ].sort_values("TIMESTAMP")

        fig_sim = go.Figure()
        fig_sim.add_trace(
            go.Scatter(
                x=orig_slice["TIMESTAMP"],
                y=orig_slice["AC_POWER_KW"],
                mode="lines",
                name="Historical Observation (Unmodified)",
                line=dict(color="#94a3b8", width=1.4, dash="dot"),
            )
        )
        fig_sim.add_trace(
            go.Scatter(
                x=slice_view["TIMESTAMP"],
                y=slice_view["expected_model"],
                mode="lines",
                name="Model Prediction (Expected Baseline)",
                line=dict(color="#38bdf8", width=1.8, dash="dash"),
            )
        )
        fig_sim.add_trace(
            go.Scatter(
                x=slice_view["TIMESTAMP"],
                y=power_series_sim,
                mode="lines+markers",
                name="Synthetic Experiment (Injected Drop)",
                line=dict(color="#34d399", width=2.2),
                marker=dict(size=4),
            )
        )

        flagged_sim = slice_view[slice_view["is_persistent_anomaly"]]
        if not flagged_sim.empty:
            flagged_power_sim = power_series_sim.loc[flagged_sim.index]
            fig_sim.add_trace(
                go.Scatter(
                    x=flagged_sim["TIMESTAMP"],
                    y=flagged_power_sim,
                    mode="markers",
                    name="Persistent Anomaly Flag (≥45m)",
                    marker=dict(color="#f43f5e", size=9, symbol="circle", line=dict(color="#ffffff", width=1.2)),
                )
            )

        format_chart_dark_theme(fig_sim, height=360)
        fig_sim.update_layout(title=f"Synthetic Injection Timeline vs. Historical & Model Traces: Inverter {sim_inverter}")
        fig_sim.update_xaxes(title_text="Timestamp")
        fig_sim.update_yaxes(title_text="AC Power (kW)")
        st.plotly_chart(fig_sim, use_container_width=True)

        syn_exp = build_page_explanation(
            "synthetic",
            mode=explanation_mode,
            context={
                "sim_reduction": sim_reduction,
                "sim_duration_min": sim_result["duration_minutes"],
                "sim_detected": sim_result["event_detected"],
                "sim_delay": sim_result.get("detection_delay_minutes"),
            },
        )
        update_live_dashboard_context(
            page_id="synthetic",
            page_title="Interactive Synthetic Demo",
            mode=explanation_mode,
            selected_plant=f"Plant {sim_plant} / {sim_inverter}",
            selected_date=str(sim_start_time)[:16],
            active_metrics={
                "reduction_pct": sim_reduction,
                "duration_min": sim_result["duration_minutes"],
                "event_detected": sim_result["event_detected"],
            },
            takeaways=syn_exp["takeaways"],
        )
        render_chart_explainer(
            build_chart_explanation(
                "synthetic_timeline",
                mode=explanation_mode,
                stats={
                    "has_data": not slice_view.empty,
                    "reduction_pct": sim_reduction,
                    "duration_min": sim_result["duration_minutes"],
                    "event_detected": sim_result["event_detected"],
                    "delay_min": sim_result.get("detection_delay_minutes"),
                    "injected_kwh": sim_result.get("injected_energy_drop_kwh", 0.0),
                },
            ),
            mode=explanation_mode,
            label_suffix="Synthetic Injection Timeline",
        )
        render_key_takeaways(syn_exp["takeaways"], mode=explanation_mode)
        render_page_explanation(syn_exp, mode=explanation_mode)

    # Multi-Event Systematic Synthetic Sensitivity Heatmap (Priority 3 Artifact)
    syn_bench = showcase_data.get("synthetic_benchmark", {})
    if syn_bench and syn_bench.get("grid_matrix"):
        st.markdown("---")
        st.markdown("### Systematic Synthetic Anomaly Benchmark (Severity × Duration Sensitivity)")
        st.markdown(
            """
            <div style="display:flex; gap:8px; flex-wrap:wrap; margin-bottom:12px;">
                <span class="pill pill-indigo">🧪 SYNTHETIC BENCHMARK RESULTS</span>
                <span class="pill pill-neutral">240 Controlled Daytime Events · 4 Inverters · Seed 42</span>
                <span class="pill pill-amber">Not Real-World Fault-Detection Accuracy</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        ov_syn = syn_bench["overall_synthetic_summary"]
        unmod_syn = syn_bench["unmodified_historical_alert_frequency"]
        sb_c1, sb_c2, sb_c3, sb_c4 = st.columns(4)
        with sb_c1:
            st.metric("Transient (<45m) Suppressed", f"{ov_syn['transient_suppression_rate_pct']:.1f}%", f"{ov_syn['transient_lt_45m_suppressed']}/{ov_syn['transient_lt_45m_injected']} events")
        with sb_c2:
            st.metric("Persistent (≥45m) Detected", f"{ov_syn['persistent_detection_rate_pct']:.1f}%", f"{ov_syn['persistent_ge_45m_detected']}/{ov_syn['persistent_ge_45m_injected']} events")
        with sb_c3:
            st.metric("Mean Detection Delay (≥45m)", f"{ov_syn['mean_detection_delay_minutes_ge_45m']:.1f} min", f"Floor: 45m (30m lag)")
        with sb_c4:
            st.metric("Unmodified Historical Alerts", f"{unmod_syn['fleet_alert_rate_pct_of_daylight']:.2f}%", f"{unmod_syn['fleet_persistent_alert_intervals']} / {unmod_syn['fleet_daylight_intervals']:,} daylight ints")

        sevs = syn_bench["severities_pct"]
        durs = syn_bench["durations_minutes"]
        cell_map = {(c["severity_pct"], c["duration_minutes"]): c for c in syn_bench["grid_matrix"]}
        z_vals = [[cell_map[(s, d)]["detection_rate_pct"] for d in durs] for s in sevs]
        text_vals = [
            [
                f"{cell_map[(s, d)]['detection_rate_pct']:.0f}%<br>({cell_map[(s, d)]['detected_events']}/{cell_map[(s, d)]['injected_events']})"
                for d in durs
            ]
            for s in sevs
        ]
        hover_vals = [
            [
                f"Severity: -{s}% | Duration: {d} min<br>"
                f"Detected: {cell_map[(s, d)]['detected_events']}/{cell_map[(s, d)]['injected_events']} "
                f"({cell_map[(s, d)]['detection_rate_pct']:.1f}%)<br>"
                f"Mean Delay: {cell_map[(s, d)]['mean_detection_delay_minutes']} min"
                for d in durs
            ]
            for s in sevs
        ]

        fig_hm = go.Figure(
            data=go.Heatmap(
                z=z_vals,
                x=[f"{d} min ({d//15} int)" for d in durs],
                y=[f"-{s}%" for s in sevs],
                text=text_vals,
                texttemplate="%{text}",
                textfont=dict(size=12),
                customdata=hover_vals,
                hovertemplate="%{customdata}<extra></extra>",
                colorscale="Viridis",
                zmin=0,
                zmax=100,
                colorbar=dict(title="Detection Rate (%)"),
            )
        )
        fig_hm.add_vline(x=1.5, line_width=2.5, line_dash="dash", line_color="#f43f5e")
        format_chart_dark_theme(fig_hm, height=370)
        fig_hm.update_layout(
            hovermode="closest",
            title="Synthetic Sensitivity Matrix (Red Dashed Line = 45-Min Persistence Boundary)",
            xaxis_title="Injected Event Duration",
            yaxis_title="Power Reduction Severity",
            yaxis=dict(autorange="reversed"),
        )
        st.plotly_chart(fig_hm, use_container_width=True)
        render_chart_explainer(
            build_chart_explanation(
                "synthetic_heatmap",
                mode=explanation_mode,
                stats={
                    "has_data": True,
                    "transient_suppressed_pct": ov_syn["transient_suppression_rate_pct"],
                    "persistent_detected_pct": ov_syn["persistent_detection_rate_pct"],
                    "mean_delay_min": ov_syn["mean_detection_delay_minutes_ge_45m"],
                },
            ),
            mode=explanation_mode,
            label_suffix="240-Event Sensitivity Matrix",
        )

        st.caption(
            "Methodological Safeguard: Unmodified historical alert frequency (3.91% of daylight intervals; 158.75 inverter alert-hours) "
            "is NOT automatically a false-positive rate because physical maintenance labels are unavailable. "
            "Missed synthetic ≥45m drops on Plant 2 (e.g., 60–90m at 40–80%) occur when a real concurrent midday Plant 2 peer-cohort outage "
            "interrupts a 3-interval persistence streak—illustrating real operational interaction rather than synthetic perfection."
        )

# -----------------------------------------------------------------------------
# VIEW 5: Model & Methodology
# -----------------------------------------------------------------------------
elif active_view == "Model & Methodology":
    st.markdown(
        """
        <div style="margin-bottom:16px;">
            <h1>Model Architecture, Methodology & Empirical Validation</h1>
            <div style="font-size:0.98rem; color:#94a3b8;">
                Detailed architectural pipeline, leakage safeguards, unit audits, external weather evaluation, and empirical test metrics.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    meth_exp = build_page_explanation("methodology", mode=explanation_mode, context={})
    update_live_dashboard_context(
        page_id="methodology",
        page_title="Model & Methodology",
        mode=explanation_mode,
        selected_plant="Phase I Fleet (44 Inverters)",
        selected_date="May 15 – Jun 17, 2020",
        active_metrics={"val_mae_kw": 0.1055, "test_mae_kw": 0.0704, "test_r2": 0.7337},
        takeaways=meth_exp["takeaways"],
    )
    render_key_takeaways(meth_exp["takeaways"], mode=explanation_mode)
    render_page_explanation(meth_exp, mode=explanation_mode)

    # Architecture Flow Banner
    st.markdown(
        """
        <div class="apple-card" style="margin-bottom:24px;">
            <div class="metric-caption">End-to-End System Architecture</div>
            <div style="display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin-top:8px; font-size:0.82rem; font-weight:500;">
                <span class="pill pill-neutral">Raw SCADA Data</span>
                <span style="color:#64748b;">&rarr;</span>
                <span class="pill pill-neutral">Cleaning &amp; Merge Verification</span>
                <span style="color:#64748b;">&rarr;</span>
                <span class="pill pill-neutral">Leakage-Free Features</span>
                <span style="color:#64748b;">&rarr;</span>
                <span class="pill pill-replay">Regression Modeling (RandomForest)</span>
                <span style="color:#64748b;">&rarr;</span>
                <span class="pill pill-amber">Dual Residuals (Model &amp; Cohort)</span>
                <span style="color:#64748b;">&rarr;</span>
                <span class="pill pill-coral">Persistence Filter (&ge;45m)</span>
                <span style="color:#64748b;">&rarr;</span>
                <span class="pill pill-evergreen">Operational Energy Shortfall (kWh)</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### 1. Physical Scale & Unit Discrepancy Resolution")
    st.markdown(
        r"""
        - **Kaggle Metadata Discrepancy:** The raw Kaggle dataset labeled `AC_POWER` as kW, but observed inverter readings reached ~1,410.
        - **Literature Ground Truth:** A peer-reviewed study describing these identical plants (*Clean Energy*, Oxford Academic, 2026,
          [10.1093/ce/zkae050](https://academic.oup.com/ce/article/10/3/143/8698220)) establishes:
          - Plant IDs: **4135001** and **4136001** located at ~14.35° N, 77.49° E (Kottapalle, Karnataka).
          - Array Size: **176 Trina Solar 320W modules** = **56.32 kWp DC capacity** per plant.
          - Inverters: **22 Growatt MIC 1500TL-X inverters** with rated maximum AC capacity of **1.5 kW** each.
          - Plant Peak AC Power: Exactly **29.15 kW**, matching the empirical concurrent raw sum ($29,150.2 \text{ W}$).
        - **Canonical Unit Decisions:**
          - Raw `AC_POWER` was recorded in **Watts (W)**, not kW.
          - Target variable: `AC_POWER_KW = AC_POWER / 1000.0`.
          - Energy arithmetic: $\Delta E (\text{kWh}) = P (\text{kW}) \times 0.25\text{ h}$.
          - Raw `DAILY_YIELD` was recorded in **Watt-hours (Wh)**, reaching ~9,873 Wh/day (~9.87 kWh/day).
        """
    )

    st.markdown("### 2. Leakage-Free Feature Engineering")
    st.markdown(
        r"""
        To guarantee prospective generalization, the model strictly eliminates target leakage:
        - **Approved Features ($X$):**
          - Meteorological: `IRRADIATION`, `AMBIENT_TEMPERATURE`, `MODULE_TEMPERATURE`, `TEMP_DIFF` ($T_{\text{mod}} - T_{\text{amb}}$).
          - Diurnal Timing: `sin_time_of_day`, `cos_time_of_day` (fractional hours $0.0-23.75$).
          - Seasonal Timing: `sin_day_of_year`, `cos_day_of_year`.
          - Entity Categoricals: `PLANT_ID`, `SOURCE_KEY` (encoded with unseen category protection).
        - **Strictly Excluded Predictors:**
          - `DC_POWER`: Directly leaks generator output ($r > 0.9999$).
          - `DAILY_YIELD`: Running daily cumulative energy ($\int_0^t P(\tau)d\tau$); leaks daytime generation.
          - `TOTAL_YIELD`: Non-stationary lifetime odometer.
        """
    )

    st.markdown("### 3. Chronological Splitting Strategy")
    st.markdown(
        """
        - Splitting is performed on **sorted unique timestamps** (1,871 daylight intervals)—never on shuffled individual rows.
        - Concurrent records across all 22 inverters at timestamp $t$ remain strictly in the same partition.
        - **Split Proportions:** 60% Train (May 15 – June 4), 20% Validation (June 4 – June 11), 20% Held-Out Test (June 11 – June 17).
        """
    )

    st.markdown("### 4. Model Prediction vs. Anomaly Detection Architecture")
    st.markdown(
        """
        <div class="apple-card" style="margin-bottom:20px;">
            <div style="display:grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap:16px;">
                <div class="apple-subcard" style="border-top: 2px solid #38bdf8;">
                    <div style="font-weight:600; color:#38bdf8; margin-bottom:6px;">Stage 1: Expected Power Modeling (Supervised Regression)</div>
                    <div style="font-size:0.82rem; color:#cbd5e1; line-height:1.55;">
                        <strong>Goal:</strong> Estimate continuous expected AC power (<code>AC_POWER_KW</code>) given strictly exogenous weather and cyclical time inputs.<br>
                        <strong>Selected Pipeline:</strong> 10-feature Random Forest (<code>n_estimators=100, max_depth=16, random_state=42</code>; numerical passthrough + <code>OneHotEncoder</code>).<br>
                        <strong>Evaluated With:</strong> MAE, RMSE, R², WAPE on chronological Validation &amp; Held-Out Test partitions.
                    </div>
                </div>
                <div class="apple-subcard" style="border-top: 2px solid #f43f5e;">
                    <div style="font-weight:600; color:#fb7185; margin-bottom:6px;">Stage 2: Anomaly Detection (Residual + Peer + Persistence)</div>
                    <div style="font-size:0.82rem; color:#cbd5e1; line-height:1.55;">
                        <strong>Goal:</strong> Separate sustained candidate underperformance from passing cloud noise without ground-truth fault labels.<br>
                        <strong>Mechanism:</strong> Logical OR of ML residual (<code>expected_model - actual</code>) and capacity-normalized peer residual (<code>expected_cohort - actual</code>) against validation-calibrated 95th-quantile regime thresholds, followed by a strict &ge; 45-min (3-interval) persistence filter with gap reset.
                    </div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### 5. Four-Model Chronological Benchmark (Validation Selection vs. Held-Out Test)")
    diag_data = showcase_data.get("diagnostics", {})
    if diag_data and diag_data.get("validation_metrics") and diag_data.get("test_metrics"):
        vm_d = diag_data["validation_metrics"]
        tm_d = diag_data["test_metrics"]
        bench_rows = []
        for m_name in diag_data["models_evaluated"]:
            v = vm_d[m_name]
            t = tm_d[m_name]
            bench_rows.append(
                {
                    "Model": f"{m_name} ★" if m_name == diag_data.get("selected_model") else m_name,
                    "Val MAE (kW)": v["mae"],
                    "Val RMSE (kW)": v["rmse"],
                    "Val R²": v["r2"],
                    "Val WAPE (%)": v["wape_pct"],
                    "Test MAE (kW)": t["mae"],
                    "Test RMSE (kW)": t["rmse"],
                    "Test R²": t["r2"],
                    "Test WAPE (%)": t["wape_pct"],
                }
            )
        bench_df = pd.DataFrame(bench_rows)
        st.dataframe(
            bench_df.style.format(
                {
                    "Val MAE (kW)": "{:.4f}",
                    "Val RMSE (kW)": "{:.4f}",
                    "Val R²": "{:.4f}",
                    "Val WAPE (%)": "{:.2f}%",
                    "Test MAE (kW)": "{:.4f}",
                    "Test RMSE (kW)": "{:.4f}",
                    "Test R²": "{:.4f}",
                    "Test WAPE (%)": "{:.2f}%",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )
        st.caption(
            "★ Random Forest was selected strictly on Validation MAE (0.1055 kW; Jun 4–11). "
            "Although HistGradientBoosting achieved a 0.5 W lower Held-Out Test MAE (0.0699 vs 0.0704 kW), "
            "model selection was intentionally NOT changed on test metrics to prevent test-set selection bias."
        )
    else:
        test_metrics = metrics_data.get("test_metrics", {})
        bench_rows = [
            {
                "Model Variant": model_name,
                "Test MAE (kW)": m.get("mae"),
                "Test RMSE (kW)": m.get("rmse"),
                "Test R²": m.get("r2"),
                "Test WAPE (%)": m.get("wape_pct"),
            }
            for model_name, m in test_metrics.items()
        ]
        st.dataframe(pd.DataFrame(bench_rows), use_container_width=True, hide_index=True)

    st.markdown(
        """
        <div style="font-size:0.83rem; color:#94a3b8; background:rgba(255,255,255,0.03); padding:10px 14px; border-radius:8px; border:1px solid rgba(255,255,255,0.06); margin-top:8px; margin-bottom:18px;">
            <strong>Metric Interpretations:</strong><br>
            • <em>MAE (Mean Absolute Error)</em>: Average magnitude of baseline prediction error in kW (0.0704 kW = 70.4 Watts).<br>
            • <em>RMSE (Root Mean Squared Error)</em>: Penalizes large outliers such as midday inverter dropouts (0.1704 kW).<br>
            • <em>R² (Coefficient of Determination)</em>: Proportion of daylight active power variance explained (0.7337 fleet; 0.9630 Plant 1; 0.3812 Plant 2 due to chronic outages). This is explained variance, <strong>not classification accuracy</strong>.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Feature Importance Section (Priority 1 Artifact)
    exp_data = showcase_data.get("explainability", {})
    if exp_data and exp_data.get("ranked_features"):
        st.markdown("### 6. Model Explainability: Permutation Feature Importance (Validation Split)")
        fi_col1, fi_col2 = st.columns([1.3, 1.0])
        with fi_col1:
            ranked_fi = list(reversed(exp_data["ranked_features"]))
            fig_fi = go.Figure(
                go.Bar(
                    y=[r["feature"] for r in ranked_fi],
                    x=[r["mae_increase_kw"] for r in ranked_fi],
                    error_x=dict(type="data", array=[r["mae_increase_std_kw"] for r in ranked_fi], color="#e2e8f0"),
                    orientation="h",
                    marker_color=[
                        "#f59e0b" if r["rank"] == 1 else ("#38bdf8" if r["rank"] <= 5 else "#475569")
                        for r in ranked_fi
                    ],
                    text=[f"{r['mae_increase_kw']:+.4f} kW" for r in ranked_fi],
                    textposition="outside",
                    hovertemplate="%{y}<br>MAE Increase: %{x:+.5f} kW<extra></extra>",
                )
            )
            format_chart_dark_theme(fig_fi, height=370)
            fig_fi.update_layout(
                hovermode="y unified",
                title=f"Validation MAE Increase When Permuted (Base Val MAE = {exp_data['baseline_val_mae_kw']:.4f} kW)",
                xaxis_title="Validation MAE Increase (kW)",
                xaxis=dict(range=[-0.01, max(r["mae_increase_kw"] for r in ranked_fi) * 1.24]),
            )
            st.plotly_chart(fig_fi, use_container_width=True)
            top_fi_item = exp_data["ranked_features"][0]
            render_chart_explainer(
                build_chart_explanation(
                    "phase1_feature_importance",
                    mode=explanation_mode,
                    stats={
                        "has_data": True,
                        "top_feature": top_fi_item["feature"],
                        "top_mae_increase": top_fi_item["mae_increase_kw"],
                        "base_val_mae": exp_data["baseline_val_mae_kw"],
                    },
                ),
                mode=explanation_mode,
                label_suffix="Permutation Feature Importance",
            )
        with fi_col2:
            top5_html = "".join(
                f"<li style='margin-bottom:6px;'><strong style='color:#f8fafc;'>#{item['rank']} {item['feature']}</strong> "
                f"<span style='color:#38bdf8;'>({item['mae_increase_kw']:+.4f} kW)</span>: {item['explanation']}</li>"
                for item in exp_data.get("top_5_explanations", [])
            )
            st.markdown(
                f"""
                <div class="apple-card" style="height:100%; padding:16px 20px;">
                    <div class="metric-caption" style="color:#fbbf24;">Top 5 Most Influential Predictors</div>
                    <ul style="font-size:0.79rem; color:#cbd5e1; line-height:1.5; padding-left:16px; margin-top:8px;">
                        {top5_html}
                    </ul>
                    <div style="font-size:0.75rem; color:#94a3b8; margin-top:10px; padding-top:8px; border-top:1px solid rgba(255,255,255,0.08);">
                        <strong>Important Caveat:</strong> Permutation importance measures <em>predictive dependence</em> on validation data,
                        <strong>not physical causation</strong> (correlated thermal/irradiance inputs share signal).
                        Notice <code>sin/cos_day_of_year</code> = 0.0000 kW because all validation dates fall strictly after the training cutoff (Jun 4) in tree splits.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Model Diagnostics Visualizations (Priority 2 Artifact)
    if diag_data and diag_data.get("selected_model_test_slices"):
        st.markdown("### 7. Model Diagnostics: Actual vs. Predicted, Residuals & Plant Disparity")
        diag_tab1, diag_tab2, diag_tab3 = st.tabs(
            ["Actual vs. Predicted (by Plant)", "Residuals & Irradiance Regimes", "Inverter-Level R² & MAE (44 Units)"]
        )

        with diag_tab1:
            sample_diag = test_df.copy()
            fig_avp = make_subplots(
                rows=1,
                cols=2,
                subplot_titles=("Plant 1 (4135001) · R² = 0.9630", "Plant 2 (4136001) · R² = 0.3812 (Midday Dropouts)"),
                shared_yaxes=True,
            )
            for col_idx, (pid, col_hex) in enumerate([(4135001, "#34d399"), (4136001, "#fb7185")], start=1):
                sub_p = sample_diag[sample_diag["PLANT_ID"] == pid]
                fig_avp.add_trace(
                    go.Scattergl(
                        x=sub_p["AC_POWER_KW"],
                        y=sub_p["expected_model"],
                        mode="markers",
                        name=f"Plant {pid}",
                        marker=dict(color=col_hex, size=4, opacity=0.35),
                        hovertemplate="Actual: %{x:.3f} kW<br>Predicted: %{y:.3f} kW<extra></extra>",
                    ),
                    row=1,
                    col=col_idx,
                )
                fig_avp.add_trace(
                    go.Scatter(
                        x=[0, 1.45],
                        y=[0, 1.45],
                        mode="lines",
                        showlegend=(col_idx == 1),
                        name="1:1 Parity",
                        line=dict(color="#f8fafc", dash="dash", width=1.2),
                    ),
                    row=1,
                    col=col_idx,
                )
            format_chart_dark_theme(fig_avp, height=380)
            fig_avp.update_layout(hovermode="closest")
            fig_avp.update_xaxes(title_text="Actual Measured AC Power (kW)", range=[-0.03, 1.45])
            fig_avp.update_yaxes(title_text="Model Predicted Power (kW)", range=[-0.03, 1.45], row=1, col=1)
            st.plotly_chart(fig_avp, use_container_width=True)
            render_chart_explainer(
                build_chart_explanation("phase1_actual_vs_pred", mode=explanation_mode, stats={"has_data": True}),
                mode=explanation_mode,
                label_suffix="Actual vs Predicted by Plant",
            )
            st.caption(
                "Why Plant 2 R² is 0.3812 vs Plant 1 0.9630: 27.9% of Plant 2 high-irradiance test observations sit at ≤50 W "
                "(visible as the vertical cluster at x ≈ 0 kW) while the weather model rightly expects 0.5–1.3 kW. "
                "Excluding those 512 active-sunlight dropouts raises Plant 2 R² from 0.3812 to 0.6522."
            )

        with diag_tab2:
            r_col1, r_col2 = st.columns(2)
            with r_col1:
                fig_rdist = go.Figure()
                for pid, col_hex in [(4135001, "#34d399"), (4136001, "#fb7185")]:
                    sub_r = test_df[test_df["PLANT_ID"] == pid]["res_model"]
                    fig_rdist.add_trace(
                        go.Histogram(
                            x=sub_r,
                            name=f"Plant {pid}",
                            opacity=0.6,
                            marker_color=col_hex,
                            nbinsx=60,
                            histnorm="probability density",
                        )
                    )
                format_chart_dark_theme(fig_rdist, height=340)
                fig_rdist.update_layout(
                    barmode="overlay",
                    title="Test Residual Distribution (Expected − Actual)",
                    xaxis_title="Residual (kW) — Positive Tail = Underperformance",
                    yaxis_title="Density",
                    xaxis=dict(range=[-0.65, 1.15]),
                )
                st.plotly_chart(fig_rdist, use_container_width=True)
            with r_col2:
                pi_slices = diag_data["selected_model_test_slices"]["by_plant_and_irradiance"]
                reg_labels = list(pi_slices["4135001"].keys())
                fig_irr = go.Figure()
                fig_irr.add_trace(
                    go.Bar(
                        x=reg_labels,
                        y=[pi_slices["4135001"][r]["mae"] for r in reg_labels],
                        name="Plant 1 (4135001)",
                        marker_color="#34d399",
                    )
                )
                fig_irr.add_trace(
                    go.Bar(
                        x=reg_labels,
                        y=[pi_slices["4136001"][r]["mae"] for r in reg_labels],
                        name="Plant 2 (4136001)",
                        marker_color="#fb7185",
                    )
                )
                format_chart_dark_theme(fig_irr, height=340)
                fig_irr.update_layout(
                    barmode="group",
                    title="Test MAE by Irradiance Regime & Plant",
                    yaxis_title="Test MAE (kW)",
                )
                st.plotly_chart(fig_irr, use_container_width=True)
            render_chart_explainer(
                build_chart_explanation("phase1_residual_regimes", mode=explanation_mode, stats={"has_data": True}),
                mode=explanation_mode,
                label_suffix="Residuals & Irradiance Regimes",
            )

        with diag_tab3:
            inv_diag_df = pd.DataFrame(diag_data["selected_model_test_slices"]["by_inverter_sorted_by_mae_desc"])
            fig_inv_d = go.Figure()
            fig_inv_d.add_trace(
                go.Bar(
                    x=inv_diag_df["SOURCE_KEY"],
                    y=inv_diag_df["r2"],
                    marker_color=["#fb7185" if p == "4136001" else "#34d399" for p in inv_diag_df["PLANT_ID"]],
                    customdata=inv_diag_df[["PLANT_ID", "mae", "mean_residual"]],
                    hovertemplate="Inverter: %{x}<br>Plant: %{customdata[0]}<br>R²: %{y:.4f}<br>MAE: %{customdata[1]:.4f} kW<br>Mean Res: %{customdata[2]:+.4f} kW<extra></extra>",
                )
            )
            fig_inv_d.add_hline(y=0.0, line_dash="dash", line_color="#fbbf24")
            format_chart_dark_theme(fig_inv_d, height=350)
            fig_inv_d.update_layout(
                hovermode="closest",
                title="Inverter-Level Test R² Across All 44 Inverters (Green = Plant 1, Rose = Plant 2)",
                yaxis_title="Test R²",
                xaxis_title="Inverter SOURCE_KEY (Sorted by Descending Test MAE; n = 363–375 each)",
            )
            st.plotly_chart(fig_inv_d, use_container_width=True)
            render_chart_explainer(
                build_chart_explanation("phase1_inverter_r2", mode=explanation_mode, stats={"has_data": True}),
                mode=explanation_mode,
                label_suffix="Inverter-Level Test R²",
            )
            st.caption(
                "Four Plant 2 inverters (Qf4GUc1pJu5T6c6, Mx2yZCDsyf6DPfv, oZ35aAeoifZaQzV, 4UPUqMRk7TRMgml) exhibit negative test R² "
                "(-0.5660 to -0.1032) because prolonged midday outages cause actual power to collapse while the weather baseline rightly expects generation. "
                "These exact four units rank #1–#4 in operational urgency."
            )

    # Detector Ablation Section (Priority 4 Artifact)
    ab_data = showcase_data.get("ablation", {})
    if ab_data and ab_data.get("historical_test_ablation"):
        st.markdown("### 8. Detector Ablation Study (ML Only vs. Peer Cohort Only vs. Combined)")
        hist_ab = ab_data["historical_test_ablation"]
        syn_ab = ab_data["synthetic_benchmark_ablation"]
        ov_ab = ab_data["historical_overlap_analysis"]
        ab_rows = []
        for cid in ("A_ml_only", "B_cohort_only", "C_combined"):
            h = hist_ab[cid]
            s = syn_ab[cid]
            ab_rows.append(
                {
                    "Configuration": h["label"],
                    "Historical Alert-Hours": h["persistent_alert_hours"],
                    "Historical Episodes": h["persistent_episodes"],
                    "Historical Shortfall (kWh)": h["persistent_shortfall_kwh_vs_model_baseline"],
                    "Synthetic ≥45m Detection": f"{s['persistent_detection_rate_pct']:.1f}% ({s['persistent_ge_45m_detected']}/{s['persistent_ge_45m_injected']})",
                    "Synthetic Mean Delay": f"{s['mean_detection_delay_minutes']:.1f} min",
                    "Transient <45m Suppressed": f"{s['transient_suppression_rate_pct']:.1f}%",
                }
            )
        st.dataframe(pd.DataFrame(ab_rows), use_container_width=True, hide_index=True)
        st.info(
            f"🔍 **Structural Complementarity (Observed Heuristic Subset — Not Verified Outages):** Across **{ov_ab['widespread_plant_outage_intervals_ge_50pct']}** observed inverter-intervals "
            f"(3 Plant 2 timestamps × 22 inverters simultaneously ≤50 W under irradiance >0.3 kW/m²), **Peer Cohort Only flagged 0/{ov_ab['widespread_plant_outage_intervals_ge_50pct']}** "
            f"(the peer median collapsed with the plant), whereas **ML Only flagged {ov_ab['widespread_outage_flagged_by_ml']}/66** and "
            f"**Combined flagged {ov_ab['widespread_outage_flagged_by_combined']}/66** after ≥45m persistence (63/66 pre-persistence ML). Conversely, on single-inverter synthetic derates (≥45m), "
            f"**Peer Cohort raised detection from 52.1% (ML Only) to 86.8% (Combined)**. Historical differences measure coverage, not proven real-world accuracy without ground-truth fault labels."
        )

    st.markdown("### 9. External Weather Enrichment Experiment")
    st.markdown(
        """
        We integrated official Open-Meteo Historical Weather Archive data (14.35° N, 77.49° E, Asia/Kolkata timezone)
        evaluating `cloud_cover`, `relative_humidity_2m`, `precipitation`, `wind_speed_10m`, `temperature_2m`, and `shortwave_radiation_instant`.
        - **Outcome:** The weather-enriched model slightly increased validation MAE (+1.99% error, 0.1055 kW vs 0.1076 kW)
          and test MAE (0.0704 kW vs 0.0708 kW).
        - **Root Cause:** Regional 10–25 km reanalysis cannot surpass local, on-panel pyranometers and module thermocouple sensors.
        - **Decision:** In accordance with Occam's razor, the simpler 10-feature baseline model was retained.
        - **Engineering Boundary:** This experiment was an architectural ablation study on conditional power modeling; it must not be marketed as a day-ahead forecasting model.
        """
    )

    st.markdown("### 10. Investigation & Recalibration of Plant 2 High-Irradiance Threshold")
    st.info(
        "🔍 **Sanity Check Finding:** In Milestone 4, the Plant 2 high-irradiance cohort threshold calibrated to **1.119 kW**.\n\n"
        "**Root Cause:** During the validation period in Plant 2, **35.9% of all high-irradiance records were complete zero-power outages** "
        "(980 of 2,728 records). Including widespread simultaneous inverter outages in the 95th quantile inflated the cohort threshold.\n\n"
        "**Milestone 5 Fix:** We calibrated cohort thresholds exclusively on operating inverters ($P > 0.05$ kW under high sun). "
        "This reduced the cohort threshold from 1.119 kW down to **0.0846 kW (84.6 W)**, restoring full sensitivity to partial derates, "
        "while catastrophic dropouts are directly flagged by the inverter ML baseline."
    )

    st.markdown("### 11. Critical Domain Limitations")
    st.markdown(
        """
        1. **Short Observation Horizon (~34 Days):** Data spans early summer 2020. The models learn high-irradiance summer behavior and have not observed winter or monsoon dynamics.
        2. **Absence of Ground-Truth Fault Labels:** SCADA telemetry contains no maintenance tickets or error codes. Detections are candidate underperformance events, not confirmed hardware defects.
        3. **Potential Loss vs Recoverable Revenue:** Reported shortfall reflects ungenerated energy relative to weather expectations. It includes unavoidable clipping, soiling, and localized shading, and must not be treated as guaranteed recoverable savings.
        """
    )
