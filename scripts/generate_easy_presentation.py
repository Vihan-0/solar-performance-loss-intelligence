"""
Generate Easy-to-Explain 15-Slide Widescreen (16:9) Academic Evaluation Presentation
AND Supporting Clean Academic Diagrams (Methodology Flowchart + Dec 1 Live Forecast Chart).

Output Presentation (separate from the existing 15-slide technical deck):
    presentation/Adaptive_Solar_Project_Evaluation_Easy_Explain.pptx

Design Philosophy:
- Built specifically for a B.Tech CSE student explaining the project clearly to a professor.
- One clear main idea per slide, crisp readable typography, minimal text, real verified charts.
- Zero private installation addresses, coordinates, personal names, serial numbers, or credentials.
- Strictly verified project metrics only; clearly labels candidate anomalies and Dec 1 predictions.
"""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

PRESENTATION_DIR = REPO_ROOT / "presentation"
FIGURES_DIR = REPO_ROOT / "reports" / "figures"
PRESENTATION_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

OUT_PPTX = PRESENTATION_DIR / "Adaptive_Solar_Project_Evaluation_Easy_Explain.pptx"

# -----------------------------------------------------------------------------
# Clean Light-Modern Academic Palette (Easy to Read on Projectors & Laptops)
# -----------------------------------------------------------------------------
C_BG = RGBColor(248, 250, 252)         # #F8FAFC Crisp Off-White Canvas
C_NAVY = RGBColor(15, 23, 42)          # #0F172A Deep Navy (Titles / Cover)
C_NAVY_MID = RGBColor(30, 41, 59)      # #1E293B Slate-Navy Body
C_MUTED = RGBColor(71, 85, 105)        # #475569 Muted Secondary Text
C_CARD = RGBColor(255, 255, 255)       # #FFFFFF Pure White Card
C_BORDER = RGBColor(203, 213, 225)     # #CBD5E1 Subtle Border
C_BLUE = RGBColor(2, 132, 199)         # #0284C7 Primary Sky Blue
C_BLUE_BG = RGBColor(224, 242, 254)    # #E0F2FE Soft Sky Tint
C_EMERALD = RGBColor(5, 150, 105)      # #059669 Emerald Accent
C_EMERALD_BG = RGBColor(209, 250, 229) # #D1FAE5 Soft Emerald Tint
C_AMBER = RGBColor(217, 119, 6)        # #D97706 Warm Amber Accent
C_AMBER_BG = RGBColor(254, 243, 199)   # #FEF3C7 Soft Amber Tint
C_ROSE = RGBColor(225, 29, 72)         # #E11D48 Rose Accent
C_ROSE_BG = RGBColor(255, 228, 230)    # #FFE4E6 Soft Rose Tint
C_INDIGO = RGBColor(79, 70, 229)       # #4F46E5 Indigo Accent
C_INDIGO_BG = RGBColor(224, 231, 255)  # #E0E7FF Soft Indigo Tint
C_WHITE = RGBColor(255, 255, 255)

FONT_MAIN = "Calibri"


def generate_methodology_flowchart() -> Path:
    """
    Generates a clean, high-resolution, white-background System Architecture &
    Methodology Flowchart suitable for both Slide 4 and Chapter 4 of the Word Report.
    Includes the exact compulsory 8-stage backbone plus Phase I & Residential/Forecast branches.
    """
    out_path = FIGURES_DIR / "system_methodology_flowchart.png"
    fig, ax = plt.subplots(figsize=(11.5, 6.8), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0, 11.5)
    ax.set_ylim(0, 6.8)
    ax.axis("off")

    def draw_box(x, y, w, h, title, subtitle="", fc="#F8FAFC", ec="#0284C7", title_c="#0F172A", sub_c="#475569", lw=1.6, fs=9.5):
        box = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.06,rounding_size=0.12",
            facecolor=fc, edgecolor=ec, linewidth=lw,
        )
        ax.add_patch(box)
        if subtitle:
            ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center", fontsize=fs, fontweight="bold", color=title_c, family="DejaVu Sans")
            ax.text(x + w / 2, y + h * 0.28, subtitle, ha="center", va="center", fontsize=7.6, color=sub_c, family="DejaVu Sans")
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fs, fontweight="bold", color=title_c, family="DejaVu Sans")

    def arrow(x1, y1, x2, y2, color="#475569", rad=0.0):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle="-|>,head_length=6,head_width=3.8",
            color=color, linewidth=1.4,
            connectionstyle=f"arc3,rad={rad}",
        )
        ax.add_patch(arr)

    # Header banner
    ax.text(5.75, 6.52, "Adaptive Solar Performance & Loss Intelligence — End-to-End Methodology", ha="center", va="center", fontsize=12.5, fontweight="bold", color="#0F172A")

    # Left Column: Compulsory 8-Stage Spine (x=0.35..3.55)
    spine_stages = [
        ("1. Data Sources", "Utility SCADA + 3 Lucknow Homes + Weather", "#E0F2FE", "#0284C7"),
        ("2. Data Cleaning & Validation", "Unit audit (W->kW), join checks, gap flags", "#F1F5F9", "#475569"),
        ("3. Feature Engineering", "Solar geometry, weather, cyclical time", "#F1F5F9", "#475569"),
        ("4. Machine Learning Models", "Chronological split; Val-only selection", "#E0E7FF", "#4F46E5"),
        ("5. Predictions & Residuals", "Expected vs Actual power/energy gap", "#FEF3C7", "#D97706"),
        ("6. Peer & Persistence Filter", "Dual baseline + >=45-min sustained drops", "#FFE4E6", "#E11D48"),
        ("7. Intelligence & Forecasting", "Loss ranking, diagnostics & live forecast", "#D1FAE5", "#059669"),
        ("8. Streamlit Dashboard", "5 primary views + Explanation + Assistant", "#0F172A", "#0F172A"),
    ]
    y_top = 5.65
    step = 0.75
    for idx, (t, sub, fc, ec) in enumerate(spine_stages):
        y = y_top - idx * step
        tc = "#FFFFFF" if fc == "#0F172A" else "#0F172A"
        sc = "#CBD5E1" if fc == "#0F172A" else "#475569"
        draw_box(0.30, y, 3.35, 0.56, t, sub, fc=fc, ec=ec, title_c=tc, sub_c=sc, fs=8.8)
        if idx < len(spine_stages) - 1:
            arrow(1.975, y - 0.02, 1.975, y - step + 0.58, color="#64748B")

    # Right Side: Two Distinguished Execution Branches
    # Branch A: Phase I Utility-Scale Pipeline (x=4.15..7.60)
    ax.add_patch(FancyBboxPatch((4.15, 0.45), 3.45, 5.78, boxstyle="round,pad=0.05,rounding_size=0.14", facecolor="#F8FAFC", edgecolor="#94A3B8", linewidth=1.1, linestyle="--"))
    ax.text(5.875, 6.03, "Branch A: Phase I Utility-Scale (44 Inverters)", ha="center", va="center", fontsize=8.3, fontweight="bold", color="#0284C7")
    p1_boxes = [
        (5.15, "Kaggle Plant 1 & 2 SCADA", "2 plants · 44 inverters · 15-min · 34 days", "#E0F2FE", "#0284C7"),
        (4.20, "Canonical Units & Strict Join", "AC_POWER W->kW · (DATE_TIME, PLANT_ID)", "#FFFFFF", "#64748B"),
        (3.25, "10 Leakage-Free Features", "Irradiation, Temps, Cyclical Time, IDs", "#FFFFFF", "#64748B"),
        (2.30, "Random Forest Baseline", "Val MAE 0.1055 -> Test MAE 0.0704 kW", "#E0E7FF", "#4F46E5"),
        (1.35, "Dual Residual + >=45m Filter", "ML + Peer Cohort -> 89.44 kWh candidate loss", "#FFE4E6", "#E11D48"),
        (0.55, "Inverter Priority Ranking", "Plant 2 = 92.6% shortfall · 158.75 alert-hrs", "#D1FAE5", "#059669"),
    ]
    for i, (by, bt, bs, bfc, bec) in enumerate(p1_boxes):
        draw_box(4.32, by, 3.11, 0.64, bt, bs, fc=bfc, ec=bec, fs=8.4)
        if i < len(p1_boxes) - 1:
            arrow(5.875, by - 0.02, 5.875, p1_boxes[i + 1][0] + 0.66, color="#0284C7")

    # Branch B: Residential Historical & Live Next-Day Pipeline (x=7.82..11.28)
    ax.add_patch(FancyBboxPatch((7.82, 0.45), 3.46, 5.78, boxstyle="round,pad=0.05,rounding_size=0.14", facecolor="#F8FAFC", edgecolor="#059669", linewidth=1.1, linestyle="--"))
    ax.text(9.55, 6.03, "Branch B: Residential & Live Forecast (3 Homes)", ha="center", va="center", fontsize=8.3, fontweight="bold", color="#059669")
    res_boxes = [
        (5.15, "3 Lucknow Rooftops (11 kWp)", "HOME_001/002/003 · 5-min raw -> hourly kWh", "#D1FAE5", "#059669"),
        (4.20, "Two Separate Weather Tracks", "ERA5 (Diagnostic) vs ECMWF IFS HRES (Forecast)", "#FEF3C7", "#D97706"),
        (3.25, "Historical ERA5 & LOPO ML", "533 plant-days audited · R² 0.75-0.85", "#FFFFFF", "#64748B"),
        (2.30, "Day-Ahead Backtest (With Lags)", "Oct Test hMAE 0.22-0.39 kWh · Sept Intervals", "#E0E7FF", "#4F46E5"),
        (1.35, "Live No-Lag Operational Models", "D-1 06Z ECMWF · 22 features · Zero Lags", "#E0F2FE", "#0284C7"),
        (0.55, "Live Today/Tomorrow Forecast", "Dec 1 Verified Run: 29.07 kWh (12:30 IST peak)", "#D1FAE5", "#059669"),
    ]
    for i, (by, bt, bs, bfc, bec) in enumerate(res_boxes):
        draw_box(8.02, by, 3.06, 0.64, bt, bs, fc=bfc, ec=bec, fs=8.4)
        if i < len(res_boxes) - 1:
            arrow(9.55, by - 0.02, 9.55, res_boxes[i + 1][0] + 0.66, color="#059669")

    # Connector arrows from Spine to Branches
    arrow(3.67, 5.93, 4.15, 5.47, color="#0284C7")
    arrow(3.67, 0.68, 4.30, 0.85, color="#059669")

    plt.tight_layout(pad=0.2)
    fig.savefig(out_path, dpi=220, facecolor="#FFFFFF")
    plt.close(fig)
    return out_path


def generate_live_dec1_chart() -> Path:
    """
    Generates a crisp, clean chart of the verified December 1, 2026 live ECMWF IFS HRES
    model prediction by loading the cached run dynamically through `generate_live_next_day_forecast`
    (zero hardcoded predictions!).
    """
    from src.live_forecasting import ForecastStatus, generate_live_next_day_forecast

    out_path = FIGURES_DIR / "live_dec1_2026_forecast.png"
    res = generate_live_next_day_forecast(selection="PORTFOLIO", target_date_str="2026-12-01", force_refresh=False)
    assert res["status"] == ForecastStatus.READY, f"Expected cached Dec 1 forecast to be READY, got {res['status']}"

    h_df = res["hourly_df"]
    hrs = h_df["hour_label_ist"].tolist()
    vals = h_df["predicted_kwh"].to_numpy(dtype=float)
    x = np.arange(len(hrs))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2), dpi=200, gridspec_kw={"width_ratios": [1.55, 1.0]})
    fig.patch.set_facecolor("#FFFFFF")
    for ax in (ax1, ax2):
        ax.set_facecolor("#F8FAFC")
        ax.grid(color="#CBD5E1", linestyle=":", linewidth=0.8, alpha=0.8)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#94A3B8")
        ax.spines["bottom"].set_color("#94A3B8")

    # Left: 24-hour predicted cohort profile
    ax1.bar(x, vals, color="#38BDF8", alpha=0.45, edgecolor="#0284C7", linewidth=1.1, label="Predicted Hourly Energy (kWh)")
    ax1.plot(x, vals, color="#0369A1", linewidth=2.2, marker="o", markersize=3.8)
    pk_i = int(np.argmax(vals))
    ax1.annotate(
        f"Peak: {vals[pk_i]:.2f} kWh\n({hrs[pk_i]} IST)",
        xy=(pk_i, vals[pk_i]),
        xytext=(pk_i + 2.3, vals[pk_i] - 0.55),
        fontsize=8.5,
        fontweight="bold",
        color="#0F172A",
        arrowprops=dict(arrowstyle="->", color="#0F172A", lw=1.1),
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#E0F2FE", edgecolor="#0284C7"),
    )
    ax1.set_xticks(x[::2])
    ax1.set_xticklabels(hrs[::2], rotation=40, fontsize=8, color="#334155")
    ax1.set_ylabel("Predicted Energy per Hour (kWh)", fontsize=9, color="#0F172A", fontweight="bold")
    ax1.set_xlabel("Local Time of Day (IST · Hour Ending)", fontsize=9, color="#0F172A")
    ax1.set_title("Cohort 24-Hour Prediction (3 Homes · 11 kWp)", fontsize=10, fontweight="bold", color="#0F172A")

    # Right: Per-home daily prediction breakdown
    bd = res["per_plant_breakdown"]
    labels = [f"{r['plant_id']}\n({r['installed_dc_kwp']:.0f} kWp)" for r in bd] + ["Cohort Sum\n(11 kWp)"]
    totals = [r["expected_daily_kwh"] for r in bd] + [res["expected_daily_kwh"]]
    colors = ["#059669", "#0284C7", "#D97706", "#0F172A"]
    bars = ax2.bar(labels, totals, color=colors, width=0.58, alpha=0.9)
    for b, v in zip(bars, totals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.65, f"{v:.2f} kWh", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#0F172A")
    ax2.set_ylim(0, max(totals) * 1.22)
    ax2.set_ylabel("Predicted Full-Day Energy (kWh)", fontsize=9, color="#0F172A", fontweight="bold")
    ax2.set_title("Per-Installation Breakdown (Model Estimate)", fontsize=10, fontweight="bold", color="#0F172A")
    ax2.tick_params(axis="x", labelsize=8.5, colors="#334155")

    fig.suptitle(
        "Verified Live Forecast Demo Record — Target: Dec 1, 2026 | Run: 2026-11-30T06:00Z (ECMWF IFS HRES, No-Lag RF)\n"
        "Model Predictions Only (Issued Nov 30; Not Recorded Actual Output; Experimental Outside May–Oct)",
        fontsize=9.6,
        fontweight="bold",
        color="#0F172A",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.89])
    fig.savefig(out_path, dpi=200, facecolor="#FFFFFF")
    plt.close(fig)
    return out_path


# -----------------------------------------------------------------------------
# PPTX Helper Builders
# -----------------------------------------------------------------------------
def _set_bg(slide, color=C_BG):
    bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(13.333), Inches(7.5))
    bg.fill.solid()
    bg.fill.fore_color.rgb = color
    bg.line.fill.background()


def _header(slide, tag: str, title: str, slide_num: int, total_slides: int = 15, title_size: float = 26):
    # Top accent bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(13.333), Inches(0.08))
    bar.fill.solid()
    bar.fill.fore_color.rgb = C_BLUE
    bar.line.fill.background()

    tb_tag = slide.shapes.add_textbox(Inches(0.65), Inches(0.25), Inches(9.5), Inches(0.3))
    p = tb_tag.text_frame.paragraphs[0]
    p.text = tag.upper()
    p.font.name = FONT_MAIN
    p.font.size = Pt(11)
    p.font.bold = True
    p.font.color.rgb = C_BLUE

    tb_title = slide.shapes.add_textbox(Inches(0.65), Inches(0.52), Inches(12.05), Inches(0.6))
    p2 = tb_title.text_frame.paragraphs[0]
    p2.text = title
    p2.font.name = FONT_MAIN
    p2.font.size = Pt(title_size)
    p2.font.bold = True
    p2.font.color.rgb = C_NAVY

    # Footer
    tb_foot = slide.shapes.add_textbox(Inches(0.65), Inches(7.08), Inches(10.0), Inches(0.3))
    pf = tb_foot.text_frame.paragraphs[0]
    pf.text = "Adaptive Solar Performance & Loss Intelligence  |  Statistical Machine Learning  |  Bennett University"
    pf.font.name = FONT_MAIN
    pf.font.size = Pt(9.5)
    pf.font.color.rgb = C_MUTED

    tb_num = slide.shapes.add_textbox(Inches(11.6), Inches(7.08), Inches(1.1), Inches(0.3))
    pn = tb_num.text_frame.paragraphs[0]
    pn.alignment = PP_ALIGN.RIGHT
    pn.text = f"{slide_num} / {total_slides}"
    pn.font.name = FONT_MAIN
    pn.font.size = Pt(10)
    pn.font.bold = True
    pn.font.color.rgb = C_MUTED


def _card(slide, left, top, width, height, fill=C_CARD, border=C_BORDER, accent_top=None):
    sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    sh.adjustments[0] = 0.04
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill
    sh.line.color.rgb = border
    sh.line.width = Pt(1.0)
    if accent_top is not None:
        acc = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left + Inches(0.06), top, width - Inches(0.12), Inches(0.07))
        acc.fill.solid()
        acc.fill.fore_color.rgb = accent_top
        acc.line.fill.background()
    return sh


def _add_bullets(slide, left, top, width, height, title, bullets, title_color=C_NAVY, font_size=14, bullet_space=8):
    tb = slide.shapes.add_textbox(left, top, width, height)
    tf = tb.text_frame
    tf.word_wrap = True
    first = True
    if title:
        p = tf.paragraphs[0]
        p.text = title
        p.font.name = FONT_MAIN
        p.font.size = Pt(font_size + 2)
        p.font.bold = True
        p.font.color.rgb = title_color
        p.space_after = Pt(8)
        first = False
    for b in bullets:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.text = f"•  {b}"
        p.font.name = FONT_MAIN
        p.font.size = Pt(font_size)
        p.font.color.rgb = C_NAVY_MID
        p.space_after = Pt(bullet_space)
    return tb


def _add_kpi_box(slide, left, top, width, height, label, value, note, accent=C_BLUE, bg=C_CARD):
    _card(slide, left, top, width, height, fill=bg, border=C_BORDER, accent_top=accent)
    tb = slide.shapes.add_textbox(left + Inches(0.18), top + Inches(0.16), width - Inches(0.36), height - Inches(0.24))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.text = label.upper()
    p0.font.name = FONT_MAIN
    p0.font.size = Pt(10)
    p0.font.bold = True
    p0.font.color.rgb = accent
    p0.space_after = Pt(4)

    p1 = tf.add_paragraph()
    p1.text = value
    p1.font.name = FONT_MAIN
    p1.font.size = Pt(24)
    p1.font.bold = True
    p1.font.color.rgb = C_NAVY
    p1.space_after = Pt(4)

    p2 = tf.add_paragraph()
    p2.text = note
    p2.font.name = FONT_MAIN
    p2.font.size = Pt(11)
    p2.font.color.rgb = C_MUTED


def _add_picture_fit(slide, img_path: Path, left, top, max_w, max_h):
    from PIL import Image
    with Image.open(img_path) as im:
        iw, ih = im.size
    ratio = min(max_w / iw, max_h / ih)
    w = iw * ratio
    h = ih * ratio
    x = left + (max_w - w) / 2
    y = top + (max_h - h) / 2
    slide.shapes.add_picture(str(img_path), x, y, width=w, height=h)


def build_easy_presentation() -> Path:
    flowchart_path = generate_methodology_flowchart()
    live_dec1_path = generate_live_dec1_chart()

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # =========================================================================
    # SLIDE 1 — TITLE
    # =========================================================================
    s = prs.slides.add_slide(blank)
    _set_bg(s, C_NAVY)
    # Right decorative bar
    dec = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.28), Inches(7.5))
    dec.fill.solid()
    dec.fill.fore_color.rgb = C_BLUE
    dec.line.fill.background()

    tb = s.shapes.add_textbox(Inches(0.95), Inches(1.05), Inches(11.4), Inches(1.8))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "STATISTICAL MACHINE LEARNING — PROJECT EVALUATION"
    p.font.name = FONT_MAIN
    p.font.size = Pt(13)
    p.font.bold = True
    p.font.color.rgb = RGBColor(56, 189, 248)
    p.space_after = Pt(14)

    p2 = tf.add_paragraph()
    p2.text = "Adaptive Solar Performance &\nLoss Intelligence"
    p2.font.name = FONT_MAIN
    p2.font.size = Pt(40)
    p2.font.bold = True
    p2.font.color.rgb = C_WHITE

    p3 = tf.add_paragraph()
    p3.text = "Weather-Aware Expected Generation, Candidate Underperformance Detection & Live Day-Ahead Forecasting"
    p3.font.name = FONT_MAIN
    p3.font.size = Pt(16)
    p3.font.color.rgb = RGBColor(203, 213, 225)
    p3.space_before = Pt(12)

    # Editable Student & University Metadata Card
    card = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.95), Inches(4.35), Inches(11.4), Inches(2.2))
    card.adjustments[0] = 0.05
    card.fill.solid()
    card.fill.fore_color.rgb = RGBColor(30, 41, 59)
    card.line.color.rgb = RGBColor(51, 65, 85)

    tmeta = s.shapes.add_textbox(Inches(1.25), Inches(4.58), Inches(10.8), Inches(1.85))
    tfm = tmeta.text_frame
    tfm.word_wrap = True
    lines = [
        ("Submitted for:", "Statistical Machine Learning"),
        ("Submitted by:", "[Student Name]   |   Enrollment No.: [Enrollment Number]"),
        ("Institution:", "Bennett University — School of Computer Science Engineering & Technology"),
        ("Term:", "July–December 2026"),
    ]
    for idx, (k, v) in enumerate(lines):
        pm = tfm.paragraphs[0] if idx == 0 else tfm.add_paragraph()
        r1 = pm.add_run()
        r1.text = f"{k}  "
        r1.font.name = FONT_MAIN
        r1.font.size = Pt(14)
        r1.font.bold = True
        r1.font.color.rgb = RGBColor(56, 189, 248)
        r2 = pm.add_run()
        r2.text = v
        r2.font.name = FONT_MAIN
        r2.font.size = Pt(14)
        r2.font.color.rgb = C_WHITE
        pm.space_after = Pt(8)

    # =========================================================================
    # SLIDE 2 — THE PROBLEM
    # =========================================================================
    s = prs.slides.add_slide(blank)
    _set_bg(s)
    _header(s, "Motivation", "Why Low Solar Generation Does Not Automatically Mean a Fault", 2)

    _card(s, Inches(0.65), Inches(1.35), Inches(5.85), Inches(5.4), accent_top=C_AMBER)
    _add_bullets(
        s, Inches(0.92), Inches(1.62), Inches(5.3), Inches(4.9),
        "The Real-World Challenge",
        [
            "Solar output naturally rises and falls every hour with sunlight, clouds, rainfall, season, and panel heat.",
            "Looking only at raw generation numbers creates false alarms on cloudy days and misses hidden drops on bright sunny days.",
            "To judge whether a solar plant is healthy, we must compare Actual Output against Expected Output under the exact same weather.",
            "Raw difference = Expected Generation − Actual Generation.",
        ],
        title_color=C_NAVY, font_size=15, bullet_space=14,
    )

    _card(s, Inches(6.80), Inches(1.35), Inches(5.88), Inches(2.55), fill=C_EMERALD_BG, border=C_EMERALD)
    _add_bullets(
        s, Inches(7.05), Inches(1.55), Inches(5.35), Inches(2.2),
        "Real Example 1: Heavy Monsoon Storm (Not a Fault)",
        [
            "On Sept 25–26, 2026 in Lucknow (135–154 mm rain), all 3 homes dropped from ~20 kWh/day down to ~1.5 kWh/day.",
            "Weather-aware modeling confirmed this drop matched extreme cloud & rain — zero hardware fault.",
        ],
        title_color=C_EMERALD, font_size=13.5, bullet_space=10,
    )

    _card(s, Inches(6.80), Inches(4.15), Inches(5.88), Inches(2.60), fill=C_ROSE_BG, border=C_ROSE)
    _add_bullets(
        s, Inches(7.05), Inches(4.35), Inches(5.35), Inches(2.25),
        "Real Example 2: Drop Under Bright Sun (Needs Review)",
        [
            "At Utility Plant 2, several inverters produced near-0 kW during bright midday sun while neighbors produced ~1.2 kW.",
            "Comparing against ML expected power + neighboring inverters immediately flags these sustained drops for inspection.",
        ],
        title_color=C_ROSE, font_size=13.5, bullet_space=10,
    )

    # =========================================================================
    # SLIDE 3 — WHAT ARE WE BUILDING?
    # =========================================================================
    s = prs.slides.add_slide(blank)
    _set_bg(s)
    _header(s, "Project Scope", "What We Built: One Unified Solar Intelligence Platform", 3)

    # Top 6 plain-language capabilities (2 rows x 3 cards)
    caps = [
        ("1. Performance Monitoring", "Tracks clean kW power & kWh energy across utility and home systems.", C_BLUE),
        ("2. ML Expected Generation", "Learns how much electricity each system should produce given weather.", C_INDIGO),
        ("3. Candidate Loss Detection", "Flags sustained (>=45 min) drops while filtering short cloud noise.", C_ROSE),
        ("4. Residential Diagnostics", "Audits 3 real Lucknow rooftops for weather vs data-gap causes.", C_EMERALD),
        ("5. Next-Day Forecasting", "Predicts tomorrow's hourly kWh using ECMWF IFS HRES weather runs.", C_AMBER),
        ("6. Interactive Dashboard", "5-page Streamlit app with Simple/Technical explanations & Assistant.", C_NAVY),
    ]
    for i, (ct, cd, acc) in enumerate(caps):
        col = i % 3
        row = i // 3
        x = Inches(0.65 + col * 4.10)
        y = Inches(1.35 + row * 1.55)
        _card(s, x, y, Inches(3.85), Inches(1.35), accent_top=acc)
        tb = s.shapes.add_textbox(x + Inches(0.18), y + Inches(0.18), Inches(3.5), Inches(1.08))
        tf = tb.text_frame
        tf.word_wrap = True
        p0 = tf.paragraphs[0]
        p0.text = ct
        p0.font.name = FONT_MAIN
        p0.font.size = Pt(14)
        p0.font.bold = True
        p0.font.color.rgb = acc
        p1 = tf.add_paragraph()
        p1.text = cd
        p1.font.name = FONT_MAIN
        p1.font.size = Pt(12)
        p1.font.color.rgb = C_NAVY_MID
        p1.space_before = Pt(4)

    # Bottom: Two Research Domains side by side
    _card(s, Inches(0.65), Inches(4.65), Inches(5.85), Inches(2.15), fill=C_BLUE_BG, border=C_BLUE)
    _add_bullets(
        s, Inches(0.90), Inches(4.82), Inches(5.35), Inches(1.85),
        "Domain 1: Utility-Scale Solar (Phase I)",
        [
            "2 commercial plants · 44 inverters · onsite irradiance & panel temperature sensors.",
            "Focus: Predict expected AC power, filter cloud transients, rank candidate energy losses.",
        ],
        title_color=C_BLUE, font_size=13.5, bullet_space=8,
    )

    _card(s, Inches(6.80), Inches(4.65), Inches(5.88), Inches(2.15), fill=C_EMERALD_BG, border=C_EMERALD)
    _add_bullets(
        s, Inches(7.05), Inches(4.82), Inches(5.38), Inches(1.85),
        "Domain 2: Residential Rooftop Solar (Phase II–III + Live)",
        [
            "3 real Lucknow homes (5 + 3 + 3 kWp) · NO onsite weather sensors.",
            "Focus: Public ERA5 historical diagnostics, cross-plant transfer & live ECMWF next-day forecasting.",
        ],
        title_color=C_EMERALD, font_size=13.5, bullet_space=8,
    )

    # =========================================================================
    # SLIDE 4 — COMPLETE SYSTEM ARCHITECTURE
    # =========================================================================
    s = prs.slides.add_slide(blank)
    _set_bg(s)
    _header(s, "Architecture", "Complete End-to-End System Flowchart", 4)
    _card(s, Inches(0.55), Inches(1.22), Inches(12.23), Inches(5.72))
    _add_picture_fit(s, flowchart_path, Inches(0.68), Inches(1.30), Inches(11.97), Inches(5.55))

    # =========================================================================
    # SLIDE 5 — TECHNOLOGY STACK & HOW WE USED IT
    # =========================================================================
    s = prs.slides.add_slide(blank)
    _set_bg(s)
    _header(
        s,
        "Technology Stack & Implementation Mapping",
        "Technology Stack — What Powers Our Solar Intelligence System?",
        5,
        title_size=24,
    )

    def _add_tech_card(left, top, width, height, title, items, accent, fill=C_CARD, border=C_BORDER, body_pt=10.6):
        _card(s, left, top, width, height, fill=fill, border=border, accent_top=accent)
        tb = s.shapes.add_textbox(left + Inches(0.16), top + Inches(0.14), width - Inches(0.32), height - Inches(0.22))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = Inches(0.02)
        tf.margin_right = Inches(0.02)
        tf.margin_top = Inches(0.02)
        tf.margin_bottom = Inches(0.02)
        p0 = tf.paragraphs[0]
        p0.text = title
        p0.font.name = FONT_MAIN
        p0.font.size = Pt(12.5)
        p0.font.bold = True
        p0.font.color.rgb = accent
        p0.space_after = Pt(5)
        for label, desc in items:
            p = tf.add_paragraph()
            p.space_after = Pt(4)
            r_lead = p.add_run()
            r_lead.text = f"• {label}: "
            r_lead.font.name = FONT_MAIN
            r_lead.font.size = Pt(body_pt)
            r_lead.font.bold = True
            r_lead.font.color.rgb = C_NAVY
            r_body = p.add_run()
            r_body.text = desc
            r_body.font.name = FONT_MAIN
            r_body.font.size = Pt(body_pt)
            r_body.font.color.rgb = C_NAVY_MID

    # Row 1: A. Core Application | C. Machine Learning Core (Central Highlight) | B. Data & Visualization
    _add_tech_card(
        Inches(0.65), Inches(1.24), Inches(3.85), Inches(2.26),
        "A. Core Application",
        [
            ("Python (Language)", "Core language for all data cleaning, ML pipelines, API clients, and tests (src/, scripts/, app.py)."),
            ("Streamlit (App Framework)", "Turns Python directly into our 5-page interactive web dashboard — no separate React or FastAPI backend."),
        ],
        accent=C_BLUE,
    )

    _add_tech_card(
        Inches(4.74), Inches(1.24), Inches(3.85), Inches(2.26),
        "C. Machine Learning Core  ★",
        [
            ("Scikit-learn (ML Library)", "Central ML engine training & comparing Ridge, Random Forest, HistGradientBoosting, and Dummy baselines."),
            ("Leakage-Free Pipelines", "Provides Pipeline, ColumnTransformer, MAE/RMSE/R² metrics, and no-lag live forecast models."),
        ],
        accent=C_INDIGO,
        fill=C_INDIGO_BG,
        border=C_INDIGO,
    )

    _add_tech_card(
        Inches(8.83), Inches(1.24), Inches(3.85), Inches(2.26),
        "B. Data Processing & Visualization",
        [
            ("Pandas (+ openpyxl)", "Loads CSV/Excel/Parquet, merges timestamps, builds hourly kWh targets & audits data gaps."),
            ("NumPy", "Fast vectorized arrays, solar-angle math, residual calculation & energy integration."),
            ("Plotly (+ Matplotlib)", "Interactive zoom/hover UI charts in Streamlit; static figures for report & slides."),
        ],
        accent=C_EMERALD,
        body_pt=10.2,
    )

    # Row 2: D. Weather & Forecasting | E. Storage, Testing & Version Control
    _add_tech_card(
        Inches(0.65), Inches(3.64), Inches(5.85), Inches(1.90),
        "D. Weather & Forecasting (External API & Atmospheric Models)",
        [
            ("Open-Meteo (Weather API)", "Free REST API (called via requests) supplying historical & live forecast JSON."),
            ("ECMWF IFS HRES (~9 km · NWP Model)", "Global forecast model issuing D-1 06:00 UTC runs to predict tomorrow's solar generation."),
            ("ERA5 (~11 km · Reanalysis Dataset)", "Retrospective past weather dataset used for historical residential diagnostics (not future forecasting)."),
        ],
        accent=C_AMBER,
        body_pt=10.3,
    )

    _add_tech_card(
        Inches(6.80), Inches(3.64), Inches(5.88), Inches(1.90),
        "E. Storage, Testing & Version Control",
        [
            ("Parquet (pyarrow) & JSON", "Fast columnar storage for cleaned datasets + JSON manifests for metrics, runs & configs."),
            ("Joblib (Library)", "Serializes trained .joblib ML models so live predictions run instantly without retraining."),
            ("Pytest + AppTest | Git & GitHub", "106 automated unit/UI/leakage tests; Git tracks code versions; GitHub hosts the remote repo (not app runtime)."),
        ],
        accent=C_NAVY_MID,
        body_pt=10.3,
    )

    # Implementation Flow Strip (5 connected boxes)
    flow_steps = [
        ("1. Weather + Solar Data", "Open-Meteo · CSV · Excel", C_AMBER, C_AMBER_BG),
        ("2. Python + Pandas + NumPy", "Clean, Join & Features", C_EMERALD, C_EMERALD_BG),
        ("3. Scikit-learn ML Models", "Train, Validate & Joblib", C_INDIGO, C_INDIGO_BG),
        ("4. Forecast & Detection", "ECMWF + Dual Residual", C_ROSE, C_ROSE_BG),
        ("5. Streamlit + Plotly UI", "5-Page Live Dashboard", C_BLUE, C_BLUE_BG),
    ]
    box_w = 2.16
    gap_w = 0.3075
    flow_y = Inches(5.68)
    flow_h = Inches(0.68)
    for idx, (ftitle, fsub, facc, fbg) in enumerate(flow_steps):
        fx = Inches(0.65 + idx * (box_w + gap_w))
        _card(s, fx, flow_y, Inches(box_w), flow_h, fill=fbg, border=facc)
        tb = s.shapes.add_textbox(fx + Inches(0.06), flow_y + Inches(0.08), Inches(box_w - 0.12), Inches(0.54))
        tf = tb.text_frame
        tf.word_wrap = True
        p0 = tf.paragraphs[0]
        p0.alignment = PP_ALIGN.CENTER
        p0.text = ftitle
        p0.font.name = FONT_MAIN
        p0.font.size = Pt(10.0)
        p0.font.bold = True
        p0.font.color.rgb = C_NAVY
        p1 = tf.add_paragraph()
        p1.alignment = PP_ALIGN.CENTER
        p1.text = fsub
        p1.font.name = FONT_MAIN
        p1.font.size = Pt(8.8)
        p1.font.color.rgb = C_MUTED
        if idx < len(flow_steps) - 1:
            ax = fx + Inches(box_w + 0.03)
            atb = s.shapes.add_textbox(ax, flow_y + Inches(0.14), Inches(gap_w - 0.06), Inches(0.38))
            ap = atb.text_frame.paragraphs[0]
            ap.alignment = PP_ALIGN.CENTER
            ap.text = "→"
            ap.font.name = FONT_MAIN
            ap.font.size = Pt(16)
            ap.font.bold = True
            ap.font.color.rgb = C_NAVY_MID

    # Bottom Technical Distinctions Note
    _card(s, Inches(0.65), Inches(6.48), Inches(12.03), Inches(0.50), fill=C_AMBER_BG, border=C_AMBER)
    tb_note = s.shapes.add_textbox(Inches(0.82), Inches(6.54), Inches(11.70), Inches(0.40))
    tf_note = tb_note.text_frame
    tf_note.word_wrap = True
    pn = tf_note.paragraphs[0]
    r1 = pn.add_run()
    r1.text = "Key Technical Distinctions: "
    r1.font.name = FONT_MAIN
    r1.font.size = Pt(9.6)
    r1.font.bold = True
    r1.font.color.rgb = C_NAVY
    r2 = pn.add_run()
    r2.text = (
        "Python = language | Streamlit = dashboard framework | Pandas, NumPy, Plotly, Scikit-learn, Joblib, Pytest = Python libraries | "
        "Open-Meteo = external API | ECMWF IFS = NWP weather model | ERA5 = historical reanalysis | Git/GitHub = version control & remote repo (CPU-only, no GPU)."
    )
    r2.font.name = FONT_MAIN
    r2.font.size = Pt(9.4)
    r2.font.color.rgb = C_NAVY_MID

    # =========================================================================
    # SLIDE 6 — DATASETS USED
    # =========================================================================
    s = prs.slides.add_slide(blank)
    _set_bg(s)
    _header(s, "Data Foundation", "Real Datasets Used Across Utility and Residential Domains", 6)

    _card(s, Inches(0.65), Inches(1.35), Inches(5.85), Inches(4.65), accent_top=C_BLUE)
    _add_bullets(
        s, Inches(0.92), Inches(1.60), Inches(5.35), Inches(4.25),
        "Utility-Scale SCADA Dataset (Public Kaggle)",
        [
            "2 solar power plants (4135001 & 4136001) with 44 inverters (22 per plant).",
            "34 days (May 15 – June 17, 2020) recorded every 15 minutes.",
            "77,098 merged daylight observations (68,778 Plant 1 + 67,698 Plant 2 raw rows).",
            "Includes onsite pyranometer irradiation, ambient & module temperatures.",
            "Critical Audit Fix: Raw AC_POWER was in Watts (not kW); dividing by 1,000 prevented a 1,000× energy error.",
        ],
        title_color=C_BLUE, font_size=14, bullet_space=10,
    )

    _card(s, Inches(6.80), Inches(1.35), Inches(5.88), Inches(4.65), accent_top=C_EMERALD)
    _add_bullets(
        s, Inches(7.05), Inches(1.60), Inches(5.38), Inches(4.25),
        "Residential Rooftop Dataset (3 Real Lucknow Homes)",
        [
            "3 residential installations: HOME_001 (5 kWp), HOME_002 (3 kWp), HOME_003 (3 kWp) = 11 kWp total.",
            "6 months: May 1 – October 31, 2026 (533 audited plant-days; 79,788 clean 5-min readings).",
            "Raw 5-minute inverter telemetry integrated into exact hourly kWh modeling targets.",
            "Paired with Open-Meteo ERA5 (historical weather) and ECMWF IFS HRES (archived & live forecasts).",
            "Privacy: Names, serials, exact addresses & coordinates are strictly scrubbed and gitignored.",
        ],
        title_color=C_EMERALD, font_size=14, bullet_space=10,
    )

    _card(s, Inches(0.65), Inches(6.18), Inches(12.03), Inches(0.72), fill=C_AMBER_BG, border=C_AMBER)
    tb = s.shapes.add_textbox(Inches(0.90), Inches(6.30), Inches(11.5), Inches(0.45))
    p = tb.text_frame.paragraphs[0]
    p.text = "Key Granularity Note: Utility models predict 15-min AC power (kW); Residential models predict 1-hour energy buckets (kWh) matching hourly weather."
    p.font.name = FONT_MAIN
    p.font.size = Pt(12.5)
    p.font.bold = True
    p.font.color.rgb = C_NAVY

    # =========================================================================
    # SLIDE 7 — PHASE I: UTILITY-SCALE INTELLIGENCE
    # =========================================================================
    s = prs.slides.add_slide(blank)
    _set_bg(s)
    _header(s, "Phase I — Utility-Scale", "Predicting Expected AC Power Across 44 Inverters", 7)

    _card(s, Inches(0.65), Inches(1.35), Inches(5.65), Inches(3.85), accent_top=C_BLUE)
    _add_bullets(
        s, Inches(0.90), Inches(1.58), Inches(5.15), Inches(3.5),
        "Plain-English Concepts",
        [
            "Inverter: Converts DC electricity from solar panels into grid-ready AC electricity.",
            "AC Power (kW): Instantaneous rate of electricity generation at a single moment.",
            "Regression Model: Learns a mapping from sunlight, temperatures, and time of day -> Expected AC Power (kW).",
            "Why It Helps: If expected power is 1.1 kW but measured power is 0.2 kW, the 0.9 kW gap flags potential underperformance.",
        ],
        title_color=C_NAVY, font_size=13.8, bullet_space=10,
    )

    _add_kpi_box(s, Inches(0.65), Inches(5.38), Inches(2.72), Inches(1.45), "Random Forest Test MAE", "0.0704 kW", "70.4 W avg error (n=16,236)", accent=C_EMERALD)
    _add_kpi_box(s, Inches(3.58), Inches(5.38), Inches(2.72), Inches(1.45), "Improvement vs Linear", "-35.1% MAE", "0.1085 -> 0.0704 kW (R² 0.734)", accent=C_BLUE)

    # Right: Real Phase I actual vs predicted or model comparison figure
    p1_fig = FIGURES_DIR / "diagnostics_model_comparison.png"
    _card(s, Inches(6.55), Inches(1.35), Inches(6.13), Inches(5.48))
    if p1_fig.exists():
        _add_picture_fit(s, p1_fig, Inches(6.68), Inches(1.48), Inches(5.87), Inches(4.80))
    tb = s.shapes.add_textbox(Inches(6.70), Inches(6.35), Inches(5.85), Inches(0.42))
    p = tb.text_frame.paragraphs[0]
    p.text = "Plant 1 tracks tightly (R² = 0.963); Plant 2 R² = 0.381 reflects frequent unscheduled dropouts."
    p.font.name = FONT_MAIN
    p.font.size = Pt(11.5)
    p.font.color.rgb = C_MUTED

    # =========================================================================
    # SLIDE 8 — HOW CANDIDATE LOSS DETECTION WORKS
    # =========================================================================
    s = prs.slides.add_slide(blank)
    _set_bg(s)
    _header(s, "Anomaly Detection", "How Candidate Underperformance Detection Works", 8)

    # Formula banner (3 cards + equals card)
    boxes = [
        (0.65, "ML Expected Power", "Flags when an inverter drops far below its weather baseline (catches plant-wide drops).", C_BLUE, C_BLUE_BG),
        (3.75, "+  Peer Comparison", "Compares each inverter against healthy neighbors on the same plant at the same time.", C_INDIGO, C_INDIGO_BG),
        (6.85, "+  45-Min Persistence", "Requires >=3 consecutive 15-min drops to ignore brief passing clouds.", C_AMBER, C_AMBER_BG),
        (9.95, "=  Candidate Alerts", "89.44 kWh sustained shortfall (47.58 kWh short cloud noise filtered out).", C_ROSE, C_ROSE_BG),
    ]
    for bx, bt, bd, ac, bgc in boxes:
        _card(s, Inches(bx), Inches(1.40), Inches(2.85), Inches(2.15), fill=bgc, border=ac)
        tb = s.shapes.add_textbox(Inches(bx + 0.16), Inches(1.58), Inches(2.53), Inches(1.85))
        tf = tb.text_frame
        tf.word_wrap = True
        p0 = tf.paragraphs[0]
        p0.text = bt
        p0.font.name = FONT_MAIN
        p0.font.size = Pt(14)
        p0.font.bold = True
        p0.font.color.rgb = ac
        p0.space_after = Pt(8)
        p1 = tf.add_paragraph()
        p1.text = bd
        p1.font.name = FONT_MAIN
        p1.font.size = Pt(12)
        p1.font.color.rgb = C_NAVY_MID

    # Bottom left: Detector ablation figure
    ab_fig = FIGURES_DIR / "detector_ablation.png"
    _card(s, Inches(0.65), Inches(3.80), Inches(7.20), Inches(3.05))
    if ab_fig.exists():
        _add_picture_fit(s, ab_fig, Inches(0.75), Inches(3.88), Inches(7.00), Inches(2.88))

    # Bottom right: Honest Interpretation Safeguard
    _card(s, Inches(8.10), Inches(3.80), Inches(4.58), Inches(3.05), fill=C_CARD, border=C_ROSE, accent_top=C_ROSE)
    _add_bullets(
        s, Inches(8.30), Inches(4.02), Inches(4.20), Inches(2.70),
        "Important Scientific Boundary",
        [
            "Flagged intervals are candidate deviations, NOT confirmed hardware failures.",
            "Without maintenance tickets, drops could come from soiling, shading, curtailment, or inverter trips.",
            "Synthetic benchmark: 96/96 brief (<45m) dips suppressed; 125/144 sustained drops detected.",
        ],
        title_color=C_ROSE, font_size=12.5, bullet_space=8,
    )

    # =========================================================================
    # SLIDE 9 — RESIDENTIAL SOLAR INTELLIGENCE
    # =========================================================================
    s = prs.slides.add_slide(blank)
    _set_bg(s)
    _header(s, "Phase III — Residential", "Weather-Aware Intelligence Across Three Lucknow Homes", 9)

    res_fig = FIGURES_DIR / "residential_daily_generation_vs_weather.png"
    _card(s, Inches(0.65), Inches(1.35), Inches(7.10), Inches(4.15))
    if res_fig.exists():
        _add_picture_fit(s, res_fig, Inches(0.75), Inches(1.45), Inches(6.90), Inches(3.95))

    _card(s, Inches(8.00), Inches(1.35), Inches(4.68), Inches(4.15), accent_top=C_EMERALD)
    _add_bullets(
        s, Inches(8.22), Inches(1.58), Inches(4.25), Inches(3.80),
        "Key Findings (May–Oct 2026)",
        [
            "Home rooftops have no weather sensors -> integrated Open-Meteo ERA5 hourly weather.",
            "Audited 533 plant-days: 483 normal, 34 data/communication gaps, 11 insufficient evidence, 5 storm days, 0 unexplained dry-sky full days.",
            "ERA5 Oct Test R²: HOME_001 = 0.852 (HistGB), HOME_002 = 0.844 (Ridge), HOME_003 = 0.749 (HistGB).",
            "Cross-Plant LOPO (unseen home): R² 0.88–0.89 across 3 Lucknow homes (preliminary local transfer).",
        ],
        title_color=C_EMERALD, font_size=12.8, bullet_space=9,
    )

    _add_kpi_box(s, Inches(0.65), Inches(5.68), Inches(3.85), Inches(1.18), "Total Monitored Energy", "7,728 kWh", "3 Lucknow homes (11 kWp total)", accent=C_EMERALD)
    _add_kpi_box(s, Inches(4.74), Inches(5.68), Inches(3.85), Inches(1.18), "Cross-Home Synchrony", "r = 0.96–0.98", "Gap-free common days share weather", accent=C_BLUE)
    _add_kpi_box(s, Inches(8.83), Inches(5.68), Inches(3.85), Inches(1.18), "Data Quality Discipline", "254 Gaps Flagged", "HOME_003 dropouts not called faults", accent=C_AMBER)

    # =========================================================================
    # SLIDE 10 — MACHINE LEARNING MODELS USED
    # =========================================================================
    s = prs.slides.add_slide(blank)
    _set_bg(s)
    _header(s, "Algorithms", "Four Models Compared Fairly (Simple English Guide)", 10)

    models_info = [
        ("1. Dummy / Time-of-Day Baseline", "Baseline Reference", "Predicts a simple historical average (or average by hour of day) without using weather. Tells us if ML is actually adding value.", C_MUTED, C_BG),
        ("2. Ridge Regression", "Regularized Linear Model", "Learns a weighted straight-line formula from inputs while shrinking overly large weights so the model stays stable and avoids overfitting.", C_BLUE, C_BLUE_BG),
        ("3. Random Forest", "Ensemble of Many Trees", "Trains 200 independent decision trees on data subsets and averages their answers. Captures nonlinear sunlight & heat effects reliably.", C_EMERALD, C_EMERALD_BG),
        ("4. HistGradientBoosting", "Sequential Error-Correcting Trees", "Builds decision trees one after another, where each new tree focuses on fixing the prediction mistakes left by previous trees.", C_INDIGO, C_INDIGO_BG),
    ]
    for i, (mname, msub, mdesc, acc, bgc) in enumerate(models_info):
        col = i % 2
        row = i // 2
        x = Inches(0.65 + col * 6.18)
        y = Inches(1.40 + row * 2.40)
        _card(s, x, y, Inches(5.85), Inches(2.15), fill=C_CARD, border=acc, accent_top=acc)
        tb = s.shapes.add_textbox(x + Inches(0.24), y + Inches(0.22), Inches(5.38), Inches(1.80))
        tf = tb.text_frame
        tf.word_wrap = True
        p0 = tf.paragraphs[0]
        p0.text = mname
        p0.font.name = FONT_MAIN
        p0.font.size = Pt(16)
        p0.font.bold = True
        p0.font.color.rgb = acc
        p1 = tf.add_paragraph()
        p1.text = msub
        p1.font.name = FONT_MAIN
        p1.font.size = Pt(11.5)
        p1.font.bold = True
        p1.font.color.rgb = C_MUTED
        p1.space_after = Pt(6)
        p2 = tf.add_paragraph()
        p2.text = mdesc
        p2.font.name = FONT_MAIN
        p2.font.size = Pt(13)
        p2.font.color.rgb = C_NAVY_MID

    _card(s, Inches(0.65), Inches(6.22), Inches(12.03), Inches(0.66), fill=C_AMBER_BG, border=C_AMBER)
    tb = s.shapes.add_textbox(Inches(0.90), Inches(6.34), Inches(11.5), Inches(0.40))
    p = tb.text_frame.paragraphs[0]
    p.text = "Core Principle: We never assume one algorithm always wins — we compare all 4 fairly and pick the best on validation data only.  [Ref: Breiman, 2001; scikit-learn]"
    p.font.name = FONT_MAIN
    p.font.size = Pt(12.2)
    p.font.bold = True
    p.font.color.rgb = C_NAVY

    # =========================================================================
    # SLIDE 11 — HOW WE EVALUATE MACHINE LEARNING
    # =========================================================================
    s = prs.slides.add_slide(blank)
    _set_bg(s)
    _header(s, "Evaluation Rigor", "How We Measure Accuracy Without Cheating (Zero Leakage)", 11)

    _card(s, Inches(0.65), Inches(1.35), Inches(5.85), Inches(5.45), accent_top=C_BLUE)
    _add_bullets(
        s, Inches(0.90), Inches(1.58), Inches(5.35), Inches(5.05),
        "The 4 Metrics in Plain Language",
        [
            "MAE (Mean Absolute Error): Average size of mistake. Example: Phase I MAE = 0.0704 kW (~70 W per inverter).",
            "RMSE (Root Mean Squared Error): Like MAE, but penalizes occasional large misses more heavily (Phase I = 0.1704 kW).",
            "R² (Coefficient of Determination): Share of variation explained (1.0 = perfect; 0.0 = mean baseline; Phase I = 0.7337).",
            "WAPE (Weighted Absolute Percentage Error): Total absolute error divided by total actual output (Phase I = 16.46%).",
        ],
        title_color=C_BLUE, font_size=13.8, bullet_space=14,
    )

    _card(s, Inches(6.80), Inches(1.35), Inches(5.88), Inches(5.45), accent_top=C_EMERALD)
    _add_bullets(
        s, Inches(7.05), Inches(1.58), Inches(5.38), Inches(5.05),
        "Chronological Splits (No Future Peeking)",
        [
            "Training Data (Past): Model learns patterns (e.g., May–August 2026).",
            "Validation Data (Next Period): Used ONLY to choose the winning model (September 2026).",
            "Held-Out Test Data (Final Future Period): Locked final exam — NEVER used to tune or switch models (October 2026).",
            "Why Not Random Split? Random shuffling mixes adjacent timestamps from the same day, causing severe data leakage and fake high scores.",
            "Honest Proof: On Phase I & HOME_003, a runner-up scored slightly better on Test, but we kept the Validation winner to prevent test leakage.",
        ],
        title_color=C_EMERALD, font_size=13.5, bullet_space=11,
    )

    # =========================================================================
    # SLIDE 12 — DAY-AHEAD FORECASTING
    # =========================================================================
    s = prs.slides.add_slide(blank)
    _set_bg(s)
    _header(s, "Operational Forecasting", "From Retrospective ERA5 Diagnostics to Live ECMWF Forecasts", 12)

    _card(s, Inches(0.65), Inches(1.35), Inches(5.85), Inches(2.55), fill=C_INDIGO_BG, border=C_INDIGO)
    _add_bullets(
        s, Inches(0.90), Inches(1.52), Inches(5.35), Inches(2.25),
        "ERA5 Reanalysis (Past Diagnostic Reference)",
        [
            "Reconstructs past weather after the day already happened (using observations + models).",
            "Great for diagnosing past losses, but CANNOT be used to predict tomorrow.",
        ],
        title_color=C_INDIGO, font_size=13.5, bullet_space=10,
    )

    _card(s, Inches(6.80), Inches(1.35), Inches(5.88), Inches(2.55), fill=C_BLUE_BG, border=C_BLUE)
    _add_bullets(
        s, Inches(7.05), Inches(1.52), Inches(5.38), Inches(2.25),
        "ECMWF IFS HRES (~9 km) Single-Run Forecast",
        [
            "Real numerical weather prediction issued the day before (D-1 at 06:00 UTC = 11:30 IST).",
            "Predicts 24 exact hourly buckets (00:30–23:30 IST, lead 13–36 hours) via Open-Meteo Single Runs API.",
        ],
        title_color=C_BLUE, font_size=13.5, bullet_space=10,
    )

    # Operational Live Workflow strip
    _card(s, Inches(0.65), Inches(4.15), Inches(12.03), Inches(2.65), accent_top=C_EMERALD)
    _add_bullets(
        s, Inches(0.92), Inches(4.38), Inches(11.50), Inches(2.30),
        "Why Our Live Operational Model Uses Zero Generation Lags",
        [
            "Our historical backtest models used yesterday's generation lags — which requires live inverter API polling.",
            "Because live inverter telemetry is not yet connected, our live operational pipeline uses separately persisted No-Lag Random Forest models (22 weather + solar geometry + capacity features; zero lags).",
            "Exact safeguards: If the required D-1 06:00 UTC run is not published yet, the app shows RUN_NOT_YET_AVAILABLE instead of faking data or silently switching models.  [Ref: Hersbach et al., 2020; Open-Meteo Single Runs API]",
        ],
        title_color=C_EMERALD, font_size=13.5, bullet_space=10,
    )

    # =========================================================================
    # SLIDE 13 — REAL LIVE FORECAST DEMONSTRATION
    # =========================================================================
    s = prs.slides.add_slide(blank)
    _set_bg(s)
    _header(s, "Live System Demonstration", "Verified December 1, 2026 Live ECMWF Forecast Run", 13)

    _card(s, Inches(0.65), Inches(1.30), Inches(12.03), Inches(4.35))
    _add_picture_fit(s, live_dec1_path, Inches(0.75), Inches(1.38), Inches(11.83), Inches(4.18))

    _card(s, Inches(0.65), Inches(5.80), Inches(12.03), Inches(1.10), fill=C_AMBER_BG, border=C_AMBER)
    tb = s.shapes.add_textbox(Inches(0.90), Inches(5.90), Inches(11.55), Inches(0.92))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.text = "Honest Demonstration Framing (Historical Live-API Record — Model Predictions, Not Recorded Meter Output):"
    p0.font.name = FONT_MAIN
    p0.font.size = Pt(12.5)
    p0.font.bold = True
    p0.font.color.rgb = C_NAVY
    p1 = tf.add_paragraph()
    p1.text = (
        "Generated on Nov 30, 2026 (23:55 IST) from ECMWF run 2026-11-30T06:00Z -> HOME_001: 13.09 kWh, HOME_002: 8.23 kWh, HOME_003: 7.76 kWh, "
        "Cohort Sum: 29.07 kWh (peak 12:30 IST). Full-day original estimate; no live inverter telemetry; experimental outside May–Oct."
    )
    p1.font.name = FONT_MAIN
    p1.font.size = Pt(11.5)
    p1.font.color.rgb = C_NAVY_MID

    # =========================================================================
    # SLIDE 14 — EXPERIMENTAL RESULTS AND ML VALUE
    # =========================================================================
    s = prs.slides.add_slide(blank)
    _set_bg(s)
    _header(s, "Empirical Evidence", "Where Machine Learning Adds Value — and Honest Trade-Offs", 14)

    ml_fig = FIGURES_DIR / "ml_value_baseline_comparison.png"
    _card(s, Inches(0.65), Inches(1.35), Inches(6.45), Inches(5.45))
    if ml_fig.exists():
        _add_picture_fit(s, ml_fig, Inches(0.75), Inches(1.45), Inches(6.25), Inches(5.25))

    _card(s, Inches(7.35), Inches(1.35), Inches(5.33), Inches(3.25), accent_top=C_EMERALD)
    _add_bullets(
        s, Inches(7.58), Inches(1.56), Inches(4.88), Inches(2.90),
        "Verified ML Gains (Held-Out Tests)",
        [
            "Phase I Utility RF: -35.1% MAE vs linear irradiance baseline (0.1085 -> 0.0704 kW); -75.7% vs mean baseline.",
            "Residential ERA5 ML: -22.8% to -35.1% Oct MAE vs time-of-day baseline on HOME_001 & HOME_002.",
            "No-Lag Live Operational RF (Oct Test): HOME_001 = 0.3677 kWh (R² 0.808), HOME_002 = 0.1881 (R² 0.840), HOME_003 = 0.2806 (R² 0.763).",
        ],
        title_color=C_EMERALD, font_size=12.5, bullet_space=8,
    )

    _card(s, Inches(7.35), Inches(4.80), Inches(5.33), Inches(2.00), fill=C_ROSE_BG, border=C_ROSE)
    _add_bullets(
        s, Inches(7.58), Inches(4.96), Inches(4.88), Inches(1.75),
        "Honest Negative Result: Forecast vs Hindsight",
        [
            "Day-ahead ECMWF IFS has +5.5% to +31.4% higher hourly MAE than matched retrospective ERA5 (0.385 vs 0.365; 0.216 vs 0.173; 0.281 vs 0.214 kWh).",
            "Expected & worthwhile: ECMWF delivers actionable next-day lead time that hindsight ERA5 cannot provide.",
        ],
        title_color=C_ROSE, font_size=12.0, bullet_space=6,
    )

    # =========================================================================
    # SLIDE 15 — CONCLUSION, LIMITATIONS & FUTURE SCOPE
    # =========================================================================
    s = prs.slides.add_slide(blank)
    _set_bg(s)
    _header(s, "Wrap-Up", "Conclusion, Honest Limitations & Future Work", 15)

    _card(s, Inches(0.65), Inches(1.35), Inches(3.85), Inches(4.55), accent_top=C_EMERALD)
    _add_bullets(
        s, Inches(0.88), Inches(1.58), Inches(3.40), Inches(4.15),
        "What We Achieved",
        [
            "Unified utility (44 inverters) + residential (3 homes) solar ML platform.",
            "Leak-free chronological models with verified unit & join audits.",
            "Working live ECMWF next-day forecasting & October backtest.",
            "106 automated pytest checks passing; clean 5-page dashboard.",
        ],
        title_color=C_EMERALD, font_size=13.2, bullet_space=10,
    )

    _card(s, Inches(4.74), Inches(1.35), Inches(3.85), Inches(4.55), accent_top=C_AMBER)
    _add_bullets(
        s, Inches(4.97), Inches(1.58), Inches(3.40), Inches(4.15),
        "Honest Limitations",
        [
            "No ground-truth hardware fault tickets (candidate alerts only).",
            "Only 3 Lucknow homes and 6 months (May–Oct) evaluated so far.",
            "No live inverter telemetry polling yet -> no-lag live model.",
            "Winter forecasts outside May–Oct lack validated uncertainty bands.",
        ],
        title_color=C_AMBER, font_size=13.2, bullet_space=10,
    )

    _card(s, Inches(8.83), Inches(1.35), Inches(3.85), Inches(4.55), accent_top=C_BLUE)
    _add_bullets(
        s, Inches(9.06), Inches(1.58), Inches(3.40), Inches(4.15),
        "Future Scope",
        [
            "Connect authenticated live inverter telemetry for automated lag updates & scoring.",
            "Collect a full 12-month dataset across more homes & climates.",
            "Benchmark ML against physical PVLib clear-sky models.",
            "Add adaptive seasonal uncertainty calibration & labeled fault logs.",
        ],
        title_color=C_BLUE, font_size=13.2, bullet_space=10,
    )

    _card(s, Inches(0.65), Inches(6.10), Inches(12.03), Inches(0.80), fill=C_NAVY, border=C_NAVY)
    tb = s.shapes.add_textbox(Inches(0.95), Inches(6.24), Inches(11.4), Inches(0.50))
    p = tb.text_frame.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    p.text = "Key Takeaway: Pairing honest machine learning with physical weather context turns raw solar logs into reliable operational intelligence."
    p.font.name = FONT_MAIN
    p.font.size = Pt(14.5)
    p.font.bold = True
    p.font.color.rgb = C_WHITE

    prs.save(str(OUT_PPTX))
    print(f"[OK] Saved easy-to-explain presentation ({len(prs.slides)} slides): {OUT_PPTX}")
    print(f"[OK] Generated flowchart: {flowchart_path}")
    print(f"[OK] Generated Dec 1 live chart: {live_dec1_path}")
    return OUT_PPTX


if __name__ == "__main__":
    build_easy_presentation()
