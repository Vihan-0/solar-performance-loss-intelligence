"""
Generate Apple-Inspired 16:9 Presentation for Academic Evaluation Round II
Project: Adaptive Solar Performance & Loss Intelligence
"""
from pathlib import Path
import sys

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.dml.color import RGBColor

# Directory setup
REPO_ROOT = Path(__file__).resolve().parent.parent
PRESENTATION_DIR = REPO_ROOT / "presentation"
FIGURES_DIR = REPO_ROOT / "reports" / "figures"
PRESENTATION_DIR.mkdir(parents=True, exist_ok=True)

# -----------------------------------------------------------------------------
# APPLE-INSPIRED DESIGN SYSTEM TOKENS
# -----------------------------------------------------------------------------
COLOR_BG = RGBColor(11, 17, 20)           # #0B1114 Deep Midnight
COLOR_SURFACE = RGBColor(20, 30, 36)      # #141E24 Dark Graphite Card Fill
COLOR_SURFACE_ALT = RGBColor(26, 38, 46)  # #1A262E Slightly lighter card
COLOR_BORDER = RGBColor(35, 51, 62)       # #23333E Subtle card border
COLOR_TEXT_PRIMARY = RGBColor(248, 250, 252) # #F8FAFC Pure white text
COLOR_TEXT_MUTED = RGBColor(148, 163, 184)   # #94A3B8 Slate muted text
COLOR_AMBER = RGBColor(245, 158, 11)      # #F59E0B Solar Amber / Risk
COLOR_GOLD = RGBColor(251, 191, 36)       # #FBBF24 Solar Gold
COLOR_EMERALD = RGBColor(16, 185, 129)    # #10B981 Emerald / Success
COLOR_CYAN = RGBColor(56, 189, 248)       # #38BDF8 Sky Cyan / Tech
COLOR_ROSE = RGBColor(244, 63, 94)        # #F43F5E Coral / Alert

FONT_HEADING = "Segoe UI"
FONT_BODY = "Segoe UI"

def set_slide_background(slide):
    """Fills slide background with deep midnight color."""
    bg_shape = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, 0, 0, Inches(13.333), Inches(7.5)
    )
    bg_shape.fill.solid()
    bg_shape.fill.fore_color.rgb = COLOR_BG
    bg_shape.line.fill.background()
    return bg_shape

def add_header(slide, category_text, title_text):
    """Creates a consistent Apple-style top category tag and slide title."""
    # Category / Pill
    cat_box = slide.shapes.add_textbox(Inches(0.8), Inches(0.45), Inches(11.733), Inches(0.3))
    tf_c = cat_box.text_frame
    tf_c.word_wrap = True
    tf_c.margin_left = tf_c.margin_right = tf_c.margin_top = tf_c.margin_bottom = 0
    p_c = tf_c.paragraphs[0]
    p_c.text = category_text.upper()
    p_c.font.name = FONT_HEADING
    p_c.font.size = Pt(10)
    p_c.font.bold = True
    p_c.font.color.rgb = COLOR_AMBER

    # Slide Title
    title_box = slide.shapes.add_textbox(Inches(0.8), Inches(0.75), Inches(11.733), Inches(0.55))
    tf_t = title_box.text_frame
    tf_t.word_wrap = True
    tf_t.margin_left = tf_t.margin_right = tf_t.margin_top = tf_t.margin_bottom = 0
    p_t = tf_t.paragraphs[0]
    p_t.text = title_text
    p_t.font.name = FONT_HEADING
    p_t.font.size = Pt(22)
    p_t.font.bold = True
    p_t.font.color.rgb = COLOR_TEXT_PRIMARY

def add_card(slide, left, top, width, height, bg_color=COLOR_SURFACE, border_color=COLOR_BORDER):
    """Draws a rounded rectangular surface card with subtle border."""
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    card.fill.solid()
    card.fill.fore_color.rgb = bg_color
    card.line.color.rgb = border_color
    card.line.width = Pt(1)
    return card

# -----------------------------------------------------------------------------
# PRESENTATION INITIALIZATION
# -----------------------------------------------------------------------------
prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
blank_layout = prs.slide_layouts[6]

# =============================================================================
# SLIDE 1: TITLE & PROJECT VISION
# =============================================================================
s1 = prs.slides.add_slide(blank_layout)
set_slide_background(s1)

# Subtle decorative background element
glow = s1.shapes.add_shape(MSO_SHAPE.OVAL, Inches(8.5), Inches(-1.5), Inches(6.0), Inches(6.0))
glow.fill.solid()
glow.fill.fore_color.rgb = RGBColor(18, 30, 36)
glow.line.fill.background()

# Category Tag
tag_box = s1.shapes.add_textbox(Inches(1.0), Inches(1.2), Inches(11.3), Inches(0.4))
tf_tag = tag_box.text_frame
tf_tag.word_wrap = True
p_tag = tf_tag.paragraphs[0]
p_tag.text = "ACADEMIC EVALUATION ROUND II • MINI-PROJECT DEFENSE"
p_tag.font.name = FONT_HEADING
p_tag.font.size = Pt(11)
p_tag.font.bold = True
p_tag.font.color.rgb = COLOR_AMBER

# Main Title
title_box = s1.shapes.add_textbox(Inches(1.0), Inches(1.65), Inches(11.3), Inches(1.6))
tf_main = title_box.text_frame
tf_main.word_wrap = True
p_main = tf_main.paragraphs[0]
p_main.text = "Adaptive Solar Performance\n& Loss Intelligence"
p_main.font.name = FONT_HEADING
p_main.font.size = Pt(36)
p_main.font.bold = True
p_main.font.color.rgb = COLOR_TEXT_PRIMARY

# Subtitle
sub_box = s1.shapes.add_textbox(Inches(1.0), Inches(3.4), Inches(11.3), Inches(0.8))
tf_sub = sub_box.text_frame
tf_sub.word_wrap = True
p_sub = tf_sub.paragraphs[0]
p_sub.text = "Inverter-Level Baselining, Peer-Cohort Benchmarking, and Operational Shortfall Quantification"
p_sub.font.name = FONT_BODY
p_sub.font.size = Pt(16)
p_sub.font.color.rgb = COLOR_CYAN

# Scope Cards
card_w = Inches(3.55)
card_h = Inches(1.8)
card_y = Inches(4.4)

# Scope Card 1: Phase I
add_card(s1, Inches(1.0), card_y, card_w, card_h)
tb_c1 = s1.shapes.add_textbox(Inches(1.15), card_y + Inches(0.15), card_w - Inches(0.3), card_h - Inches(0.3))
tf_c1 = tb_c1.text_frame
tf_c1.word_wrap = True
p1 = tf_c1.paragraphs[0]
p1.text = "PHASE I • IMPLEMENTED"
p1.font.size = Pt(10)
p1.font.bold = True
p1.font.color.rgb = COLOR_EMERALD
p2 = tf_c1.add_paragraph()
p2.text = "Commercial Fleet Intelligence"
p2.font.size = Pt(14)
p2.font.bold = True
p2.font.color.rgb = COLOR_TEXT_PRIMARY
p3 = tf_c1.add_paragraph()
p3.text = "44 Inverters, 77k daylight records, 10-feature Random Forest baseline, dual-baseline detection & persistence filtering."
p3.font.size = Pt(10.5)
p3.font.color.rgb = COLOR_TEXT_MUTED

# Scope Card 2: Phase II
add_card(s1, Inches(4.88), card_y, card_w, card_h)
tb_c2 = s1.shapes.add_textbox(Inches(5.03), card_y + Inches(0.15), card_w - Inches(0.3), card_h - Inches(0.3))
tf_c2 = tb_c2.text_frame
tf_c2.word_wrap = True
p1 = tf_c2.paragraphs[0]
p1.text = "PHASE II • IMPLEMENTED"
p1.font.size = Pt(10)
p1.font.bold = True
p1.font.color.rgb = COLOR_CYAN
p2 = tf_c2.add_paragraph()
p2.text = "Residential Solar Intelligence"
p2.font.size = Pt(14)
p2.font.bold = True
p2.font.color.rgb = COLOR_TEXT_PRIMARY
p3 = tf_c2.add_paragraph()
p3.text = "Real Havells 5.0 kW single-phase export, dynamic PII sanitization, standby gap analysis, and 3-way energy reconciliation."
p3.font.size = Pt(10.5)
p3.font.color.rgb = COLOR_TEXT_MUTED

# Scope Card 3: Phase III
add_card(s1, Inches(8.76), card_y, card_w, card_h)
tb_c3 = s1.shapes.add_textbox(Inches(8.91), card_y + Inches(0.15), card_w - Inches(0.3), card_h - Inches(0.3))
tf_c3 = tb_c3.text_frame
tf_c3.word_wrap = True
p1 = tf_c3.paragraphs[0]
p1.text = "PHASE III • IMPLEMENTED & AUDITED"
p1.font.size = Pt(10)
p1.font.bold = True
p1.font.color.rgb = COLOR_AMBER
p2 = tf_c3.add_paragraph()
p2.text = "3-Home ML, Day-Ahead IFS & XAI"
p2.font.size = Pt(14)
p2.font.bold = True
p2.font.color.rgb = COLOR_TEXT_PRIMARY
p3 = tf_c3.add_paragraph()
p3.text = "3 Lucknow rooftops (11 kWp), archived ECMWF IFS day-ahead forecasting, empirical intervals, ML-value ablations & grounded assistant."
p3.font.size = Pt(10.5)
p3.font.color.rgb = COLOR_TEXT_MUTED

# Footer metadata
meta_box = s1.shapes.add_textbox(Inches(1.0), Inches(6.5), Inches(11.3), Inches(0.4))
tf_m = meta_box.text_frame
p_m = tf_m.paragraphs[0]
p_m.text = "Department of Computer Science & Engineering • Final Academic Showcase Defense • Chronologically Validated & Audited"
p_m.font.size = Pt(11)
p_m.font.color.rgb = COLOR_TEXT_MUTED

# =============================================================================
# SLIDE 2: PROBLEM & MOTIVATION
# =============================================================================
s2 = prs.slides.add_slide(blank_layout)
set_slide_background(s2)
add_header(s2, "The Operational Challenge", "Why Falling Solar Power Does Not Imply a Fault")

col_w = Inches(5.6)
card_y = Inches(1.5)
card_h = Inches(5.3)

# Left Column: The Problem & Traditional Pitfalls
add_card(s2, Inches(0.8), card_y, col_w, card_h)
tb_p = s2.shapes.add_textbox(Inches(1.05), card_y + Inches(0.25), col_w - Inches(0.5), card_h - Inches(0.5))
tf_p = tb_p.text_frame
tf_p.word_wrap = True

p = tf_p.paragraphs[0]
p.text = "THE PROBLEM IN SOLAR TELEMETRY"
p.font.size = Pt(11)
p.font.bold = True
p.font.color.rgb = COLOR_ROSE

p = tf_p.add_paragraph()
p.text = "Solar power generation fluctuates continuously with sun position and passing cloud cover. A drop in power is frequently normal meteorological behavior, NOT an equipment failure."
p.font.size = Pt(12)
p.font.color.rgb = COLOR_TEXT_PRIMARY

p = tf_p.add_paragraph()
p.text = "\nTWO CRITICAL INDUSTRY PITFALLS:"
p.font.size = Pt(12)
p.font.bold = True
p.font.color.rgb = COLOR_TEXT_PRIMARY

p = tf_p.add_paragraph()
p.text = "1. The False Alarm Trap (Passing Clouds):"
p.font.size = Pt(12)
p.font.bold = True
p.font.color.rgb = COLOR_AMBER
p = tf_p.add_paragraph()
p.text = "Static SCADA thresholds (e.g., P < 0.2 kW) trigger hundreds of nuisance alerts daily during cloud shadows. In our test data, 47.6 kWh of deviation was transient cloud noise."
p.font.size = Pt(11)
p.font.color.rgb = COLOR_TEXT_MUTED

p = tf_p.add_paragraph()
p.text = "2. The Invisible Degrade (Masked Underperformance):"
p.font.size = Pt(12)
p.font.bold = True
p.font.color.rgb = COLOR_AMBER
p = tf_p.add_paragraph()
p.text = "A string disconnect, severe soiling, or inverter derating (-30%) still produces 1.0 kW on sunny days. Static thresholds completely miss this, allowing thousands of kWh to be silently lost."
p.font.size = Pt(11)
p.font.color.rgb = COLOR_TEXT_MUTED

# Right Column: The Solution
add_card(s2, Inches(6.8), card_y, col_w, card_h)
tb_s = s2.shapes.add_textbox(Inches(7.05), card_y + Inches(0.25), col_w - Inches(0.5), card_h - Inches(0.5))
tf_s = tb_s.text_frame
tf_s.word_wrap = True

p = tf_s.paragraphs[0]
p.text = "OUR ENGINEERING SOLUTION"
p.font.size = Pt(11)
p.font.bold = True
p.font.color.rgb = COLOR_EMERALD

p = tf_s.add_paragraph()
p.text = "Adaptive Solar Intelligence bridges physical meteorology and machine learning to answer four fundamental operator questions:"
p.font.size = Pt(12)
p.font.color.rgb = COLOR_TEXT_PRIMARY

p = tf_s.add_paragraph()
p.text = "\n1. What SHOULD this inverter generate right now?"
p.font.size = Pt(12)
p.font.bold = True
p.font.color.rgb = COLOR_CYAN
p = tf_s.add_paragraph()
p.text = "Model-predicted active power baseline conditioned on pyranometer irradiance, module temperature, and solar geometry."
p.font.size = Pt(11)
p.font.color.rgb = COLOR_TEXT_MUTED

p = tf_s.add_paragraph()
p.text = "2. How does it compare to its immediate neighbors?"
p.font.size = Pt(12)
p.font.bold = True
p.font.color.rgb = COLOR_CYAN
p = tf_s.add_paragraph()
p.text = "Capacity-normalized peer cohort benchmark prevents the ML model from normalizing chronic long-term derating as baseline."
p.font.size = Pt(11)
p.font.color.rgb = COLOR_TEXT_MUTED

p = tf_s.add_paragraph()
p.text = "3. Has the underperformance persisted over time?"
p.font.size = Pt(12)
p.font.bold = True
p.font.color.rgb = COLOR_CYAN
p = tf_s.add_paragraph()
p.text = "Strict temporal persistence filter (>= 45 min) suppresses short cloud transients while catching sustained faults."
p.font.size = Pt(11)
p.font.color.rgb = COLOR_TEXT_MUTED

p = tf_s.add_paragraph()
p.text = "4. What is the cumulative energy lost (kWh)?"
p.font.size = Pt(12)
p.font.bold = True
p.font.color.rgb = COLOR_CYAN
p = tf_s.add_paragraph()
p.text = "Quantifies potential shortfall in kilowatt-hours and ranks inverters by urgency to prioritize maintenance dispatch."
p.font.size = Pt(11)
p.font.color.rgb = COLOR_TEXT_MUTED

# =============================================================================
# SLIDE 3: SYSTEM ARCHITECTURE
# =============================================================================
s3 = prs.slides.add_slide(blank_layout)
set_slide_background(s3)
add_header(s3, "System Architecture", "End-to-End Solar Intelligence Pipeline")

# We will create 6 sequential architectural pipeline stages as cards
stage_w = Inches(1.8)
stage_h = Inches(4.8)
stage_y = Inches(1.6)

stages = [
    ("1. INGESTION & UNITS", COLOR_CYAN, [
        ("Raw SCADA Data", "Plants 1 & 2 (4 CSVs)"),
        ("Unit Resolution", "Watts to canonical kW"),
        ("Weather Archive", "Open-Meteo ERA5 15m"),
        ("Join Invariants", "Assert zero row mult")
    ]),
    ("2. FEATURES", COLOR_CYAN, [
        ("Diurnal Encodings", "sin/cos time-of-day"),
        ("Seasonal Encodings", "sin/cos day-of-year"),
        ("Thermal Gradient", "Module - Ambient Temp"),
        ("Leakage Shield", "Exclude DC & yields")
    ]),
    ("3. VALIDATION", COLOR_CYAN, [
        ("Chronological Order", "Strict timestamp sort"),
        ("Train Set (60%)", "May 15 - Jun 4 (45k)"),
        ("Val Set (20%)", "Jun 4 - Jun 11 (16k)"),
        ("Out-of-Time Test", "Jun 11 - Jun 17 (16k)")
    ]),
    ("4. ML MODELING", COLOR_GOLD, [
        ("Regression Target", "AC_POWER_KW"),
        ("Selected Pipeline", "Random Forest (100t)"),
        ("Occam's Razor", "Baseline beats weather"),
        ("Model Recompute", "Test MAE = 70.4 W")
    ]),
    ("5. DETECTION", COLOR_AMBER, [
        ("Dual Baseline", "Inverter ML + Peer Med"),
        ("Capacity Normal", "Scale by 99th pct capacity"),
        ("Persistence Filter", ">= 3 intervals (>= 45m)"),
        ("Gap Reset", "No cross-gap bridging")
    ]),
    ("6. LOSS INTELLIGENCE", COLOR_EMERALD, [
        ("Energy Integration", "dE = P_loss x 0.25h"),
        ("Urgency Ranking", "Sorted by lost kWh"),
        ("Noise Filtered", "47.6 kWh transient rej"),
        ("Decision Support", "6-View Streamlit UI")
    ]),
]

for idx, (title, color, bullets) in enumerate(stages):
    card_x = Inches(0.8) + idx * Inches(1.97)
    add_card(s3, card_x, stage_y, stage_w, stage_h)

    tb = s3.shapes.add_textbox(card_x + Inches(0.1), stage_y + Inches(0.15), stage_w - Inches(0.2), stage_h - Inches(0.3))
    tf = tb.text_frame
    tf.word_wrap = True

    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(10.5)
    p.font.bold = True
    p.font.color.rgb = color

    for b_title, b_desc in bullets:
        p = tf.add_paragraph()
        p.text = f"\n{b_title}"
        p.font.size = Pt(10)
        p.font.bold = True
        p.font.color.rgb = COLOR_TEXT_PRIMARY

        p = tf.add_paragraph()
        p.text = b_desc
        p.font.size = Pt(9)
        p.font.color.rgb = COLOR_TEXT_MUTED

# Residential Validation Track Callout
add_card(s3, Inches(0.8), Inches(6.55), Inches(11.65), Inches(0.7), bg_color=COLOR_SURFACE_ALT, border_color=COLOR_CYAN)
tb_callout = s3.shapes.add_textbox(Inches(1.0), Inches(6.6), Inches(11.25), Inches(0.6))
tf_c = tb_callout.text_frame
tf_c.word_wrap = True
p = tf_c.paragraphs[0]
p.text = "DEDICATED RESIDENTIAL VALIDATION TRACK (PHASE II): "
p.font.size = Pt(11)
p.font.bold = True
p.font.color.rgb = COLOR_CYAN
p.add_run().text = "Real Havells 5.0 kW single-phase export (997 records, 7 days) evaluated in parallel with PII stripping, standby gap analysis, and 3-way energy reconciliation. Never merged into utility training data."
p.runs[1].font.size = Pt(10.5)
p.runs[1].font.color.rgb = COLOR_TEXT_PRIMARY

# =============================================================================
# SLIDE 4: DATASET & PREPROCESSING
# =============================================================================
s4 = prs.slides.add_slide(blank_layout)
set_slide_background(s4)
add_header(s4, "Data Engineering & Physical Grounding", "Verified Empirical Schemas & Leakage Prevention")

# 3 Cards: Left = 1,000x Discrepancy, Mid = Dataset Stats, Right = Leakage Elimination
c_w = Inches(3.68)
c_y = Inches(1.5)
c_h = Inches(5.4)

# Card 1: Physical Unit Reconciliation
add_card(s4, Inches(0.8), c_y, c_w, c_h)
tb_u = s4.shapes.add_textbox(Inches(1.0), c_y + Inches(0.2), c_w - Inches(0.4), c_h - Inches(0.4))
tf_u = tb_u.text_frame
tf_u.word_wrap = True

p = tf_u.paragraphs[0]
p.text = "1,000x UNIT RESOLUTION"
p.font.size = Pt(11)
p.font.bold = True
p.font.color.rgb = COLOR_AMBER

p = tf_u.add_paragraph()
p.text = "The raw Kaggle dataset labeled AC_POWER as kW, but empirical values peaked at 1,410.95 (Plant 1) and 1,385.42 (Plant 2)."
p.font.size = Pt(11)
p.font.color.rgb = COLOR_TEXT_MUTED

p = tf_u.add_paragraph()
p.text = "\nPublished Ground Truth:"
p.font.size = Pt(11)
p.font.bold = True
p.font.color.rgb = COLOR_TEXT_PRIMARY

p = tf_u.add_paragraph()
p.text = "A peer-reviewed benchmark (Clean Energy, Oxford Academic, 2026) verified these exact plants in Karnataka:"
p.font.size = Pt(10.5)
p.font.color.rgb = COLOR_TEXT_MUTED

p = tf_u.add_paragraph()
p.text = "• 22 Growatt MIC 1500TL-X inverters\n• Rated capacity: 1.5 kW AC each\n• Total array capacity: 33.0 kW AC\n• Empirical peak sum: 29.15 kW"
p.font.size = Pt(10.5)
p.font.color.rgb = COLOR_CYAN

p = tf_u.add_paragraph()
p.text = "\nCanonical Unit Scaling:"
p.font.size = Pt(11)
p.font.bold = True
p.font.color.rgb = COLOR_EMERALD

p = tf_u.add_paragraph()
p.text = "Raw values are Watts (W), NOT kW! Established AC_POWER_KW = AC_POWER / 1000.0 across all pipelines, preventing a 1,000x distortion in loss calculations."
p.font.size = Pt(10.5)
p.font.color.rgb = COLOR_TEXT_MUTED

# Card 2: Dataset Statistics
add_card(s4, Inches(4.78), c_y, c_w, c_h)
tb_d = s4.shapes.add_textbox(Inches(4.98), c_y + Inches(0.2), c_w - Inches(0.4), c_h - Inches(0.4))
tf_d = tb_d.text_frame
tf_d.word_wrap = True

p = tf_d.paragraphs[0]
p.text = "EMPIRICAL DATASET VOLUMES"
p.font.size = Pt(11)
p.font.bold = True
p.font.color.rgb = COLOR_CYAN

p = tf_d.add_paragraph()
p.text = "Commercial Utility Fleet (Kaggle):"
p.font.size = Pt(11)
p.font.bold = True
p.font.color.rgb = COLOR_TEXT_PRIMARY

p = tf_d.add_paragraph()
p.text = "• Plant 1 Gen: 68,778 rows (22 inverters)\n• Plant 1 Weather: 3,182 rows (1 sensor)\n• Plant 2 Gen: 67,698 rows (22 inverters)\n• Plant 2 Weather: 3,259 rows (1 sensor)\n• Joined Daylight Rows: 77,098\n• Interval: 15-min (May 15 - Jun 17, 2020)"
p.font.size = Pt(10.5)
p.font.color.rgb = COLOR_TEXT_MUTED

p = tf_d.add_paragraph()
p.text = "\nResidential Export (Havells 5.0 kW):"
p.font.size = Pt(11)
p.font.bold = True
p.font.color.rgb = COLOR_TEXT_PRIMARY

p = tf_d.add_paragraph()
p.text = "• Telemetry Records: 997 synchronous rows\n• Telemetry Channels: 63 columns\n• Cadence: 5.0-minute (Oct 20-26, 2026)\n• Data Quality: 0 nulls, 0 duplicate timestamps\n• Standby Cycles: 6 overnight gaps (~12h)\n• Daytime Communications: 0 dropouts"
p.font.size = Pt(10.5)
p.font.color.rgb = COLOR_TEXT_MUTED

# Card 3: Leakage Safeguards
add_card(s4, Inches(8.76), c_y, c_w, c_h)
tb_l = s4.shapes.add_textbox(Inches(8.96), c_y + Inches(0.2), c_w - Inches(0.4), c_h - Inches(0.4))
tf_l = tb_l.text_frame
tf_l.word_wrap = True

p = tf_l.paragraphs[0]
p.text = "STRICT LEAKAGE SAFEGUARDS"
p.font.size = Pt(11)
p.font.bold = True
p.font.color.rgb = COLOR_EMERALD

p = tf_l.add_paragraph()
p.text = "Target Leakage Elimination:"
p.font.size = Pt(11)
p.font.bold = True
p.font.color.rgb = COLOR_TEXT_PRIMARY

p = tf_l.add_paragraph()
p.text = "DC_POWER, DAILY_YIELD, and TOTAL_YIELD were strictly excluded from model features. Including them produces a trivial R2 > 0.999 that cannot detect when AC power drops relative to weather."
p.font.size = Pt(10.5)
p.font.color.rgb = COLOR_TEXT_MUTED

p = tf_l.add_paragraph()
p.text = "\nTemporal Transformation Boundaries:"
p.font.size = Pt(11)
p.font.bold = True
p.font.color.rgb = COLOR_TEXT_PRIMARY

p = tf_l.add_paragraph()
p.text = "All scalers, encoders, and threshold quantiles are fitted strictly on training data slices. Never fit or transform across split boundaries."
p.font.size = Pt(10.5)
p.font.color.rgb = COLOR_TEXT_MUTED

p = tf_l.add_paragraph()
p.text = "\nCyclical Solar Time Encodings:"
p.font.size = Pt(11)
p.font.bold = True
p.font.color.rgb = COLOR_TEXT_PRIMARY

p = tf_l.add_paragraph()
p.text = "Derived sin/cos time-of-day and day-of-year features to capture smooth diurnal solar curves without discontinuous step boundaries."
p.font.size = Pt(10.5)
p.font.color.rgb = COLOR_TEXT_MUTED

# =============================================================================
# SLIDE 5: AIML METHODOLOGY & MODEL SELECTION
# =============================================================================
s5 = prs.slides.add_slide(blank_layout)
set_slide_background(s5)
add_header(s5, "AIML Methodology & Model Selection", "Chronological Out-of-Time Benchmark")

# Left Column: Task & Features (Width: 4.8)
add_card(s5, Inches(0.8), Inches(1.5), Inches(4.8), Inches(5.4))
tb_m = s5.shapes.add_textbox(Inches(1.0), Inches(1.7), Inches(4.4), Inches(5.0))
tf_m = tb_m.text_frame
tf_m.word_wrap = True

p = tf_m.paragraphs[0]
p.text = "THE REGRESSION TASK"
p.font.size = Pt(11)
p.font.bold = True
p.font.color.rgb = COLOR_CYAN

p = tf_m.add_paragraph()
p.text = "Predict expected continuous active power P_expected (kW) conditioned on 10 exogenous meteorological and cyclical time features:"
p.font.size = Pt(11)
p.font.color.rgb = COLOR_TEXT_PRIMARY

p = tf_m.add_paragraph()
p.text = "\n10 Leakage-Free Input Features:"
p.font.size = Pt(11)
p.font.bold = True
p.font.color.rgb = COLOR_AMBER

p = tf_m.add_paragraph()
p.text = "1. IRRADIATION (pyranometer kW/m2)\n2. AMBIENT_TEMPERATURE (°C)\n3. MODULE_TEMPERATURE (°C)\n4. TEMP_DIFF (Module - Ambient °C)\n5. sin_time_of_day (diurnal cycle)\n6. cos_time_of_day (diurnal cycle)\n7. sin_day_of_year (seasonal cycle)\n8. cos_day_of_year (seasonal cycle)\n9. PLANT_ID (facility embedding)\n10. SOURCE_KEY (inverter identifier)"
p.font.size = Pt(10.5)
p.font.color.rgb = COLOR_TEXT_MUTED

p = tf_m.add_paragraph()
p.text = "\nStrict Chronological Partitioning:"
p.font.size = Pt(11)
p.font.bold = True
p.font.color.rgb = COLOR_EMERALD

p = tf_m.add_paragraph()
p.text = "• Train (60%): May 15 - Jun 4 (44,966 rows)\n• Val (20%): Jun 4 - Jun 11 (15,896 rows)\n• Test (20%): Jun 11 - Jun 17 (16,236 rows)\nNever shuffle time-series data!"
p.font.size = Pt(10.5)
p.font.color.rgb = COLOR_TEXT_MUTED

# Right Column: Model Selection Benchmark Table (Width: 6.6)
add_card(s5, Inches(5.9), Inches(1.5), Inches(6.6), Inches(5.4))
tb_t = s5.shapes.add_textbox(Inches(6.1), Inches(1.7), Inches(6.2), Inches(5.0))
tf_t = tb_t.text_frame
tf_t.word_wrap = True

p = tf_t.paragraphs[0]
p.text = "OUT-OF-TIME BENCHMARK (TEST WEEK: JUNE 11-17, 2020)"
p.font.size = Pt(11)
p.font.bold = True
p.font.color.rgb = COLOR_GOLD

p = tf_t.add_paragraph()
p.text = "Evaluated on 16,236 unseen chronological daylight observations:"
p.font.size = Pt(11)
p.font.color.rgb = COLOR_TEXT_MUTED

# Add formatted table inside slide (4-Model Benchmark: Validation Selection vs Held-Out Test)
table_shape = s5.shapes.add_table(5, 6, Inches(6.1), Inches(2.25), Inches(6.2), Inches(2.25))
table = table_shape.table

# Set column widths
table.columns[0].width = Inches(1.9)
table.columns[1].width = Inches(0.86)
table.columns[2].width = Inches(0.86)
table.columns[3].width = Inches(0.86)
table.columns[4].width = Inches(0.86)
table.columns[5].width = Inches(0.86)

headers = ["Model Pipeline", "Val MAE", "Val R²", "Test MAE", "Test R²", "Test WAPE"]
rows = [
    ["Random Forest*", "0.1055 kW", "0.7210", "0.0704 kW", "0.7337", "16.46%"],
    ["HistGBR", "0.1092 kW", "0.7181", "0.0699 kW", "0.7515", "16.35%"],
    ["Ridge Regression", "0.1481 kW", "0.6021", "0.1120 kW", "0.6982", "26.18%"],
    ["Dummy (Mean)", "0.3548 kW", "-0.0051", "0.2901 kW", "-0.0614", "67.83%"],
]

for col_idx, h in enumerate(headers):
    cell = table.cell(0, col_idx)
    cell.text = h
    cell.fill.solid()
    cell.fill.fore_color.rgb = COLOR_SURFACE_ALT
    p = cell.text_frame.paragraphs[0]
    p.font.size = Pt(9.5)
    p.font.bold = True
    p.font.color.rgb = COLOR_AMBER

for row_idx, r_data in enumerate(rows):
    is_winner = (row_idx == 0)
    for col_idx, val in enumerate(r_data):
        cell = table.cell(row_idx + 1, col_idx)
        cell.text = val
        cell.fill.solid()
        cell.fill.fore_color.rgb = RGBColor(26, 44, 40) if is_winner else COLOR_SURFACE
        p = cell.text_frame.paragraphs[0]
        p.font.size = Pt(9)
        p.font.bold = is_winner
        p.font.color.rgb = COLOR_EMERALD if is_winner else COLOR_TEXT_PRIMARY

# Add caption below table
tb_cap = s5.shapes.add_textbox(Inches(6.1), Inches(5.1), Inches(6.2), Inches(1.6))
tf_cap = tb_cap.text_frame
tf_cap.word_wrap = True
p = tf_cap.paragraphs[0]
p.text = "*Selection Rationale (Baseline RandomForest Retained):"
p.font.size = Pt(10.5)
p.font.bold = True
p.font.color.rgb = COLOR_EMERALD
p = tf_cap.add_paragraph()
p.text = "1. Lowest Validation MAE (0.1055 kW) & Highest Val R² (0.7210): Selected strictly on validation split.\n2. Honest Retention: HistGBR scored 0.5 W lower on Test MAE (0.0699 vs 0.0704 kW), but selection was NOT altered on test results to prevent selection leakage.\n3. Plant Disparity Explained: Plant 1 Test R² = 0.9630 (WAPE 5.94%) vs Plant 2 R² = 0.3812 due to 27.9% high-sun near-zero outages."
p.font.size = Pt(9.5)
p.font.color.rgb = COLOR_TEXT_MUTED

# =============================================================================
# SLIDE 6: EXPERIMENTAL RESULTS & WEATHER ENRICHMENT
# =============================================================================
s6 = prs.slides.add_slide(blank_layout)
set_slide_background(s6)
add_header(s6, "Experimental Analysis", "The Regional Weather Reanalysis Paradox")

col_w = Inches(5.6)
card_y = Inches(1.5)
card_h = Inches(5.4)

# Left Column: Weather Experiment
add_card(s6, Inches(0.8), card_y, col_w, card_h)
tb_w = s6.shapes.add_textbox(Inches(1.05), card_y + Inches(0.25), col_w - Inches(0.5), card_h - Inches(0.5))
tf_w = tb_w.text_frame
tf_w.word_wrap = True

p = tf_w.paragraphs[0]
p.text = "THE WEATHER ENRICHMENT EXPERIMENT"
p.font.size = Pt(11)
p.font.bold = True
p.font.color.rgb = COLOR_CYAN

p = tf_w.add_paragraph()
p.text = "We evaluated whether enriching onsite telemetry with regional ERA5 reanalysis weather from Open-Meteo (temperature, humidity, cloud cover, wind speed) improves power prediction."
p.font.size = Pt(11)
p.font.color.rgb = COLOR_TEXT_PRIMARY

p = tf_w.add_paragraph()
p.text = "\nEmpirical Result:"
p.font.size = Pt(11)
p.font.bold = True
p.font.color.rgb = COLOR_AMBER

p = tf_w.add_paragraph()
p.text = "Adding regional weather slightly DEGRADED validation error (+1.99% MAE, from 0.1055 to 0.1076 kW). It did NOT improve accuracy."
p.font.size = Pt(11)
p.font.color.rgb = COLOR_TEXT_PRIMARY

p = tf_w.add_paragraph()
p.text = "\nPhysical & Scientific Explanation:"
p.font.size = Pt(11)
p.font.bold = True
p.font.color.rgb = COLOR_EMERALD

p = tf_w.add_paragraph()
p.text = "1. Spatial Resolution Disparity:\nERA5 reanalysis operates on a 0.1° (~11 km) spatial grid. It cannot resolve localized cloud shadows passing over individual solar arrays."
p.font.size = Pt(10.5)
p.font.color.rgb = COLOR_TEXT_MUTED

p = tf_w.add_paragraph()
p.text = "2. Pyranometer Superiority:\nOnsite pyranometers and module thermocouples capture direct solar physics and cell temperature at the exact array location with zero spatial lag."
p.font.size = Pt(10.5)
p.font.color.rgb = COLOR_TEXT_MUTED

p = tf_w.add_paragraph()
p.text = "3. Occam's Razor Selection:\nThe simpler 10-feature baseline was retained: lower error, lower complexity, and zero external API dependencies."
p.font.size = Pt(10.5)
p.font.color.rgb = COLOR_TEXT_MUTED

# Right Column: Honest Metric Defense
add_card(s6, Inches(6.8), card_y, col_w, card_h)
tb_e = s6.shapes.add_textbox(Inches(7.05), card_y + Inches(0.25), col_w - Inches(0.5), card_h - Inches(0.5))
tf_e = tb_e.text_frame
tf_e.word_wrap = True

p = tf_e.paragraphs[0]
p.text = "HONEST METRIC INTERPRETATION"
p.font.size = Pt(11)
p.font.bold = True
p.font.color.rgb = COLOR_GOLD

p = tf_e.add_paragraph()
p.text = "Recomputed Metrics from Saved Artifact (models/best_solar_model.joblib):"
p.font.size = Pt(11)
p.font.bold = True
p.font.color.rgb = COLOR_TEXT_PRIMARY

# Metric Pill Rows
metrics = [
    ("MAE = 0.0704 kW (70.4 W)", "Mean Absolute Error: Average prediction uncertainty is just 70.4 Watts across 1,500 Watt inverters (4.7% of capacity)."),
    ("RMSE = 0.1704 kW (170.4 W)", "Root Mean Squared Error: Penalizes larger deviations during steep morning irradiance ramps."),
    ("R² = 0.7337", "Coefficient of Determination: Explains 73.4% of power variance out-of-time. We NEVER call R² 'accuracy'."),
    ("WAPE = 16.46%", "Weighted Absolute Percentage Error: Scale-independent percentage error across the entire daylight fleet.")
]

for m_title, m_desc in metrics:
    p = tf_e.add_paragraph()
    p.text = f"\n• {m_title}"
    p.font.size = Pt(11)
    p.font.bold = True
    p.font.color.rgb = COLOR_CYAN
    p = tf_e.add_paragraph()
    p.text = f"  {m_desc}"
    p.font.size = Pt(10)
    p.font.color.rgb = COLOR_TEXT_MUTED

p = tf_e.add_paragraph()
p.text = "\nZero Data Leakage Assertion:"
p.font.size = Pt(11)
p.font.bold = True
p.font.color.rgb = COLOR_EMERALD
p = tf_e.add_paragraph()
p.text = "Verified: No DC_POWER, DAILY_YIELD, or future timestamps were accessible to the model. Out-of-time evaluation guarantees defensibility."
p.font.size = Pt(10)
p.font.color.rgb = COLOR_TEXT_MUTED

# =============================================================================
# SLIDE 7: UNDERPERFORMANCE & LOSS INTELLIGENCE
# =============================================================================
s7 = prs.slides.add_slide(blank_layout)
set_slide_background(s7)
add_header(s7, "Underperformance & Loss Intelligence", "Dual Baseline, Persistence Filtering & Energy Accounting")

# Top Row: Mathematical Foundations (Left: Dual Baseline, Right: Persistence)
card_top_w = Inches(5.6)
card_top_h = Inches(2.6)

# Card 1: Dual Baseline
add_card(s7, Inches(0.8), Inches(1.5), card_top_w, card_top_h)
tb_db = s7.shapes.add_textbox(Inches(1.0), Inches(1.65), card_top_w - Inches(0.4), card_top_h - Inches(0.3))
tf_db = tb_db.text_frame
tf_db.word_wrap = True
p = tf_db.paragraphs[0]
p.text = "DUAL-BASELINE DETECTION LOGIC"
p.font.size = Pt(10.5)
p.font.bold = True
p.font.color.rgb = COLOR_CYAN

p = tf_db.add_paragraph()
p.text = "1. Inverter ML Baseline: Residual = P_expected - P_actual"
p.font.size = Pt(11)
p.font.bold = True
p.font.color.rgb = COLOR_TEXT_PRIMARY
p = tf_db.add_paragraph()
p.text = "Catches sudden drops relative to weather. Positive residual = deficit."
p.font.size = Pt(10)
p.font.color.rgb = COLOR_TEXT_MUTED

p = tf_db.add_paragraph()
p.text = "2. Peer-Cohort Baseline: P_cohort = Median({P_j / C_j}) x C_i"
p.font.size = Pt(11)
p.font.bold = True
p.font.color.rgb = COLOR_TEXT_PRIMARY
p = tf_db.add_paragraph()
p.text = "Normalized by capacity C_i. Prevents the ML model from normalizing chronic underperformance as expected behavior."
p.font.size = Pt(10)
p.font.color.rgb = COLOR_TEXT_MUTED

# Card 2: Persistence & Thresholds
add_card(s7, Inches(6.8), Inches(1.5), card_top_w, card_top_h)
tb_pf = s7.shapes.add_textbox(Inches(7.0), Inches(1.65), card_top_w - Inches(0.4), card_top_h - Inches(0.3))
tf_pf = tb_pf.text_frame
tf_pf.word_wrap = True
p = tf_pf.paragraphs[0]
p.text = "PERSISTENCE FILTER & THRESHOLD CALIBRATION"
p.font.size = Pt(10.5)
p.font.bold = True
p.font.color.rgb = COLOR_AMBER

p = tf_pf.add_paragraph()
p.text = ">= 3 Consecutive Intervals (>= 45 Minutes):"
p.font.size = Pt(11)
p.font.bold = True
p.font.color.rgb = COLOR_TEXT_PRIMARY
p = tf_pf.add_paragraph()
p.text = "Anomalies must persist across at least 3 intervals to trigger alerts. Missing timestamps immediately reset the counter."
p.font.size = Pt(10)
p.font.color.rgb = COLOR_TEXT_MUTED

p = tf_pf.add_paragraph()
p.text = "Outage-Filtered Threshold Recalibration:"
p.font.size = Pt(11)
p.font.bold = True
p.font.color.rgb = COLOR_TEXT_PRIMARY
p = tf_pf.add_paragraph()
p.text = "Plant 2 high-sun threshold recalibrated to 0.0846 kW on operating inverters, preventing outages from masking subtle derates."
p.font.size = Pt(10)
p.font.color.rgb = COLOR_TEXT_MUTED

# Bottom Row: Operational Shortfall Results (4 Metric Cards)
kpi_w = Inches(2.7)
kpi_h = Inches(2.4)
kpi_y = Inches(4.35)

kpis = [
    ("1,736.3 kWh", "Measured Generation", "Actual energy generated by 44 inverters during out-of-time test week.", COLOR_TEXT_PRIMARY),
    ("1,724.5 kWh", "Expected Generation", "Baseline generation predicted by 10-feature Random Forest model.", COLOR_CYAN),
    ("89.44 kWh (5.2%)", "Persistent Shortfall", "Actionable energy loss lasting >= 45m requiring maintenance dispatch.", COLOR_AMBER),
    ("47.58 kWh", "Transient Noise Filtered", "Passing cloud noise safely suppressed by persistence filter (34.7% of raw dev).", COLOR_EMERALD),
]

for idx, (val, title, desc, color) in enumerate(kpis):
    kx = Inches(0.8) + idx * Inches(2.98)
    add_card(s7, kx, kpi_y, kpi_w, kpi_h)

    tb = s7.shapes.add_textbox(kx + Inches(0.15), kpi_y + Inches(0.2), kpi_w - Inches(0.3), kpi_h - Inches(0.4))
    tf = tb.text_frame
    tf.word_wrap = True

    p = tf.paragraphs[0]
    p.text = val
    p.font.size = Pt(20)
    p.font.bold = True
    p.font.color.rgb = color

    p = tf.add_paragraph()
    p.text = title
    p.font.size = Pt(11)
    p.font.bold = True
    p.font.color.rgb = COLOR_TEXT_PRIMARY

    p = tf.add_paragraph()
    p.text = desc
    p.font.size = Pt(9.5)
    p.font.color.rgb = COLOR_TEXT_MUTED

# =============================================================================
# SLIDE 6B: MODEL EXPLAINABILITY & DIAGNOSTICS (UPGRADE SHOWCASE)
# =============================================================================
s6b = prs.slides.add_slide(blank_layout)
set_slide_background(s6b)
add_header(s6b, "Explainability & Deep Diagnostics", "Permutation Importance & Plant-Level Error Anatomy")

# Left: Permutation Feature Importance Figure
add_card(s6b, Inches(0.8), Inches(1.45), Inches(5.75), Inches(5.55))
fi_img = FIGURES_DIR / "feature_importance.png"
if fi_img.exists():
    s6b.shapes.add_picture(str(fi_img), Inches(0.95), Inches(1.6), Inches(5.45), Inches(3.05))
tb_fi = s6b.shapes.add_textbox(Inches(1.0), Inches(4.75), Inches(5.35), Inches(2.15))
tf_fi = tb_fi.text_frame
tf_fi.word_wrap = True
p = tf_fi.paragraphs[0]
p.text = "VALIDATION PERMUTATION IMPORTANCE (MAE SCORING)"
p.font.size = Pt(10.5)
p.font.bold = True
p.font.color.rgb = COLOR_AMBER
p = tf_fi.add_paragraph()
p.text = "• #1 IRRADIATION (+0.3079 kW / +292% MAE): Dominant physical driver.\n• #2 PLANT_ID (+0.0297 kW) & #3 SOURCE_KEY (+0.0194 kW): Capture plant outage prevalence & inverter capacities.\n• #4 AMBIENT_TEMP (+0.0039 kW) & #5 TEMP_DIFF (+0.0031 kW): Thermal context (shared signal with MODULE_TEMP).\n• Caveat: Measures predictive dependence, NOT causation. day_of_year = 0.0000 kW because validation dates sit past the training cutoff."
p.font.size = Pt(9.3)
p.font.color.rgb = COLOR_TEXT_MUTED

# Right: Actual vs Predicted Figure
add_card(s6b, Inches(6.78), Inches(1.45), Inches(5.75), Inches(5.55))
avp_img = FIGURES_DIR / "diagnostics_actual_vs_predicted.png"
if avp_img.exists():
    s6b.shapes.add_picture(str(avp_img), Inches(6.93), Inches(1.6), Inches(5.45), Inches(2.65))
tb_avp = s6b.shapes.add_textbox(Inches(6.98), Inches(4.4), Inches(5.35), Inches(2.5))
tf_avp = tb_avp.text_frame
tf_avp.word_wrap = True
p = tf_avp.paragraphs[0]
p.text = "HONEST DIAGNOSTIC EXPLANATION (NO HIDDEN POOR RESULTS)"
p.font.size = Pt(10.5)
p.font.bold = True
p.font.color.rgb = COLOR_CYAN
p = tf_avp.add_paragraph()
p.text = "• Plant 1 (4135001): MAE = 0.0299 kW, R² = 0.9630, WAPE = 5.94%.\n• Plant 2 (4136001): MAE = 0.1096 kW, R² = 0.3812, WAPE = 30.94%.\n• Root Cause: 27.9% of Plant 2 high-sun test rows drop to <=50 W while the weather model expects 0.5–1.3 kW (vertical cluster at x=0).\n• Four Plant 2 inverters have negative Test R² (-0.566 to -0.103) and rank #1–#4 in operational shortfall urgency."
p.font.size = Pt(9.3)
p.font.color.rgb = COLOR_TEXT_MUTED

# =============================================================================
# SLIDE 7B: SYNTHETIC ANOMALY BENCHMARK & DETECTOR ABLATION
# =============================================================================
s7b = prs.slides.add_slide(blank_layout)
set_slide_background(s7b)
add_header(s7b, "Experimental Validation & Ablation", "240-Event Synthetic Sweep & Dual-Baseline Complementarity")

# Left: Synthetic Sensitivity Heatmap
add_card(s7b, Inches(0.8), Inches(1.45), Inches(5.75), Inches(5.55))
hm_img = FIGURES_DIR / "synthetic_sensitivity_heatmap.png"
if hm_img.exists():
    s7b.shapes.add_picture(str(hm_img), Inches(0.95), Inches(1.6), Inches(5.45), Inches(3.0))
tb_hm = s7b.shapes.add_textbox(Inches(1.0), Inches(4.7), Inches(5.35), Inches(2.2))
tf_hm = tb_hm.text_frame
tf_hm.word_wrap = True
p = tf_hm.paragraphs[0]
p.text = "SYNTHETIC BENCHMARK (NOT REAL-WORLD ACCURACY)"
p.font.size = Pt(10.5)
p.font.bold = True
p.font.color.rgb = COLOR_EMERALD
p = tf_hm.add_paragraph()
p.text = "• Grid: -20/-40/-60/-80% x 15/30/45/60/90m (240 daytime events, 4 inverters, seed=42, isolated in-memory copy).\n• Transient (<45m): 96/96 (100.0%) suppressed — zero nuisance triggers.\n• Persistent (>=45m): 125/144 (86.8%) detected; 45.6m mean delay.\n• Unmodified Historical Alerts: 635/16,236 intervals (3.91% daylight) — candidate alert frequency, NOT false-positive rate."
p.font.size = Pt(9.2)
p.font.color.rgb = COLOR_TEXT_MUTED

# Right: Detector Ablation Study
add_card(s7b, Inches(6.78), Inches(1.45), Inches(5.75), Inches(5.55))
ab_img = FIGURES_DIR / "detector_ablation.png"
if ab_img.exists():
    s7b.shapes.add_picture(str(ab_img), Inches(6.93), Inches(1.6), Inches(5.45), Inches(2.4))
tb_ab = s7b.shapes.add_textbox(Inches(6.98), Inches(4.15), Inches(5.35), Inches(2.75))
tf_ab = tb_ab.text_frame
tf_ab.word_wrap = True
p = tf_ab.paragraphs[0]
p.text = "DETECTOR ABLATION: WHY BOTH BASELINES ARE NEEDED"
p.font.size = Pt(10.5)
p.font.bold = True
p.font.color.rgb = COLOR_AMBER
p = tf_ab.add_paragraph()
p.text = "• Config A (ML Only): 77.68 kWh (121.8h), 52.1% synthetic >=45m detection; flags 11/66 broad low-output inv-ints (63/66 pre-pers).\n• Config B (Peer Cohort Only): 83.48 kWh (146.8h), 86.8% synthetic >=45m detection; flags 0/66 broad low-output inv-ints (peer median collapses).\n• Config C (Combined OR + Persistence): 89.44 kWh (158.8h), 86.8% synthetic detection; flags 15/66 broad low-output inv-ints (heuristic subset, not labeled faults)."
p.font.size = Pt(9.2)
p.font.color.rgb = COLOR_TEXT_MUTED

# =============================================================================
# SLIDE 8: WORKING PROTOTYPE DEMONSTRATION
# =============================================================================
s8 = prs.slides.add_slide(blank_layout)
set_slide_background(s8)
add_header(s8, "Working Prototype Demonstration", "Interactive Streamlit Operations Dashboard (8 Views)")

# 4 Image Cards in a 2x2 grid displaying actual verified screenshots
img_w = Inches(5.6)
img_h = Inches(2.45)

grid_items = [
    ("Overview & Operational Loss Summary", FIGURES_DIR / "audit_view_1_overview.png", Inches(0.8), Inches(1.5)),
    ("Plant & Inverter Telemetry Explorer", FIGURES_DIR / "audit_view_3_explorer.png", Inches(6.8), Inches(1.5)),
    ("Inverter Loss Prioritization Ranking", FIGURES_DIR / "audit_view_4_prioritization.png", Inches(0.8), Inches(4.25)),
    ("Interactive Synthetic Detection Sandbox", FIGURES_DIR / "audit_view_5_synthetic.png", Inches(6.8), Inches(4.25)),
]

for title, path, gx, gy in grid_items:
    add_card(s8, gx, gy, img_w, img_h)

    # Title overlay bar
    tb = s8.shapes.add_textbox(gx + Inches(0.15), gy + Inches(0.08), img_w - Inches(0.3), Inches(0.35))
    tf = tb.text_frame
    tf.margin_top = tf.margin_bottom = tf.margin_left = tf.margin_right = 0
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(10.5)
    p.font.bold = True
    p.font.color.rgb = COLOR_AMBER

    # Embed image if exists
    if path.exists():
        s8.shapes.add_picture(str(path), gx + Inches(0.15), gy + Inches(0.42), img_w - Inches(0.3), img_h - Inches(0.52))

# =============================================================================
# SLIDE 9: PHASE II RESIDENTIAL SOLAR INTELLIGENCE
# =============================================================================
s9 = prs.slides.add_slide(blank_layout)
set_slide_background(s9)
add_header(s9, "Phase II Residential Validation", "Real Havells 5.0 kW Single-Phase Inverter Audit")

col_w = Inches(5.6)
card_y = Inches(1.5)
card_h = Inches(5.4)

# Left Column: Telemetry Audit & 3-Way Reconciliation
add_card(s9, Inches(0.8), card_y, col_w, card_h)
tb_r = s9.shapes.add_textbox(Inches(1.05), card_y + Inches(0.2), col_w - Inches(0.5), card_h - Inches(0.4))
tf_r = tb_r.text_frame
tf_r.word_wrap = True

p = tf_r.paragraphs[0]
p.text = "EMPIRICAL RESIDENTIAL TELEMETRY AUDIT"
p.font.size = Pt(11)
p.font.bold = True
p.font.color.rgb = COLOR_CYAN

p = tf_r.add_paragraph()
p.text = "• Inverter: Havells 5.0 kW single-phase grid-tied string inverter\n• Telemetry Volume: 997 synchronous readings (Oct 20-26, 2026)\n• Sampling Cadence: Nominal 5.0-minute (0 nulls, 0 duplicates)\n• Observed Peak: 3.58 kW (71.6% of rated 5.0 kW capacity)\n• Standby Detection: 6 nocturnal sleep gaps (~12h); 0 daytime dropouts\n• Privacy Protection: Serial numbers and account IDs scrubbed dynamically"
p.font.size = Pt(10)
p.font.color.rgb = COLOR_TEXT_MUTED

p = tf_r.add_paragraph()
p.text = "\nTHREE-WAY ENERGY RECONCILIATION:"
p.font.size = Pt(11)
p.font.bold = True
p.font.color.rgb = COLOR_EMERALD

p = tf_r.add_paragraph()
p.text = "1. Cumulative Odometer Delta: 7,992.0 - 7,857.1 = 134.90 kWh\n2. Daily Reset Counter Sum: Sum(Daily Yield) = 134.94 kWh\n3. Discrete Trapezoidal Integral: Sum(P x dt) = 135.90 kWh (+0.7%)"
p.font.size = Pt(10.5)
p.font.bold = True
p.font.color.rgb = COLOR_TEXT_PRIMARY

p = tf_r.add_paragraph()
p.text = "\nOperating State Distribution:"
p.font.size = Pt(11)
p.font.bold = True
p.font.color.rgb = COLOR_AMBER

p = tf_r.add_paragraph()
p.text = "Grid Connected (96.8%, 965), Waiting (2.3%, 23 at dawn/dusk), Recoverable Fault (0.7%, 7 grid excursions), Checking (0.2%, 2)."
p.font.size = Pt(10)
p.font.color.rgb = COLOR_TEXT_MUTED

# Right Column: Screenshot & Honest Roadmap
add_card(s9, Inches(6.8), card_y, col_w, card_h)

# Embed Phase II Screenshot
p2_img = FIGURES_DIR / "audit_view_2_phase_ii.png"
if p2_img.exists():
    s9.shapes.add_picture(str(p2_img), Inches(7.0), card_y + Inches(0.2), col_w - Inches(0.4), Inches(2.9))

tb_f = s9.shapes.add_textbox(Inches(7.0), card_y + Inches(3.2), col_w - Inches(0.4), Inches(2.0))
tf_f = tb_f.text_frame
tf_f.word_wrap = True

p = tf_f.paragraphs[0]
p.text = "HONEST FORECAST READINESS SCORECARD"
p.font.size = Pt(11)
p.font.bold = True
p.font.color.rgb = COLOR_GOLD

p = tf_f.add_paragraph()
p.text = "• Telemetry Pipeline: READY (Verified 7-day ingestion & sanitization)\n• External Weather: PENDING ALIGNMENT (Requires verified rooftop GPS)\n• Live Inverter API: PENDING AUTHORIZATION (Modbus TCP/Cloud webhook)\n• Validated Day-Ahead Model: PHASE III ROADMAP"
p.font.size = Pt(10)
p.font.color.rgb = COLOR_TEXT_MUTED

p = tf_f.add_paragraph()
p.text = "\nDefense Boundary: A 7-day export is valuable for baseline profiling, but CANNOT train a multi-season day-ahead forecast without extreme seasonal overfitting. We present no fabricated predictions."
p.font.size = Pt(9.5)
p.font.color.rgb = COLOR_AMBER

# =============================================================================
# SLIDE 12: PHASE III — MULTI-PLANT RESIDENTIAL ML & STORM FORENSICS
# =============================================================================
s_res3 = prs.slides.add_slide(blank_layout)
set_slide_background(s_res3)
add_header(
    s_res3,
    "Phase III: Multi-Plant Residential ML & Storm Forensics",
    "Independent Rooftop Engine · HOME_001 (59 Days, Lucknow) + Open-Meteo ERA5",
)

# Left Card: Daily Generation vs ERA5 Weather Chart + Storm Forensic Finding
add_card(s_res3, Inches(0.6), Inches(1.45), Inches(6.2), Inches(5.55))
fig_res_w = FIGURES_DIR / "residential_daily_generation_vs_weather.png"
if fig_res_w.exists():
    s_res3.shapes.add_picture(str(fig_res_w), Inches(0.75), Inches(1.62), width=Inches(5.9))

tb_rw = s_res3.shapes.add_textbox(Inches(0.8), Inches(4.95), Inches(5.8), Inches(1.95))
tf_rw = tb_rw.text_frame
tf_rw.word_wrap = True
p = tf_rw.paragraphs[0]
p.text = "THREE-PLANT AUDIT & SEPT 25-26 CROSS-HOME PROOF"
p.font.size = Pt(10.5)
p.font.bold = True
p.font.color.rgb = COLOR_AMBER

p = tf_rw.add_paragraph()
p.text = (
    "• 3 Lucknow rooftops (May-Oct 2026): HOME_001 (5 kWp, 182 d, 3,495 kWh),\n"
    "  HOME_002 (3 kWp, 184 d, 2,245 kWh), HOME_003 (3 kWp, 167 d, 1,988 kWh).\n"
    "• HOME_001 <-> HOME_002 daily specific-yield correlation: r = 0.9624.\n"
    "• Sept 25-26 Storm (135-154 mm rain, 100% cloud): ALL 3 homes collapsed\n"
    "  simultaneously (0.16-0.49 kWh/kWp) and rebounded Sept 28 (4.25-5.26)\n"
    "  -> Weather-consistent low generation, no confirmed hardware fault."
)
p.font.size = Pt(9.3)
p.font.color.rgb = COLOR_TEXT_MUTED

# Right Card: Three-Plant LOPO & Per-Plant Temporal ML
add_card(s_res3, Inches(7.0), Inches(1.45), Inches(5.73), Inches(5.55))
fig_res_lopo = FIGURES_DIR / "residential_cross_plant_lopo.png"
if fig_res_lopo.exists():
    s_res3.shapes.add_picture(str(fig_res_lopo), Inches(7.15), Inches(1.62), width=Inches(5.43))

tb_rb = s_res3.shapes.add_textbox(Inches(7.2), Inches(4.45), Inches(5.33), Inches(2.45))
tf_rb = tb_rb.text_frame
tf_rb.word_wrap = True
p = tf_rb.paragraphs[0]
p.text = "EXP A (TEMPORAL) & EXP B (3-PLANT LEAVE-ONE-PLANT-OUT)"
p.font.size = Pt(10.2)
p.font.bold = True
p.font.color.rgb = COLOR_EMERALD

p = tf_rb.add_paragraph()
p.text = (
    "• Exp A (May-Aug train / Sept val / Oct test, independent per plant):\n"
    "  HOME_001 HistGBR R²=0.852 | HOME_002 Ridge R²=0.844 | HOME_003 R²=0.749.\n"
    "• Exp B (Zero-leakage Leave-One-Plant-Out across 6,518 daylight hours):\n"
    "  Test HOME_003 R²=0.882 (5.96% DC) | Test HOME_002 R²=0.884 (5.24% DC)\n"
    "  Test HOME_001 [3->5 kWp transfer!] R²=0.892 (5.13% DC, WAPE 17.2%).\n"
    "• Honest Caveat: N=3 single-city rooftops do not prove market-wide transfer.\n"
    "• Phase I Utility Model Untouched (Test MAE = 0.0704 kW, R² = 0.7337)."
)
p.font.size = Pt(9.2)
p.font.color.rgb = COLOR_TEXT_MUTED

# =============================================================================
# SLIDE 13: DAY-AHEAD FORECASTING (ECMWF IFS HRES), UNCERTAINTY & INSTALLER PORTFOLIO
# =============================================================================
s_da = prs.slides.add_slide(blank_layout)
set_slide_background(s_da)
add_header(
    s_da,
    "Day-Ahead Residential Forecasting & Installer Portfolio",
    "Archived ECMWF IFS HRES Single Runs (Issue D-1 18:00 IST) · Empirical Uncertainty · 11 kWp Fleet",
)

# Left Card: Day-Ahead Uncertainty Fan & 24h Curve
add_card(s_da, Inches(0.6), Inches(1.45), Inches(6.2), Inches(5.55))
fig_da_unc = FIGURES_DIR / "day_ahead_uncertainty_fan.png"
if fig_da_unc.exists():
    s_da.shapes.add_picture(str(fig_da_unc), Inches(0.75), Inches(1.62), width=Inches(5.9))

tb_da1 = s_da.shapes.add_textbox(Inches(0.8), Inches(4.45), Inches(5.8), Inches(2.45))
tf_da1 = tb_da1.text_frame
tf_da1.word_wrap = True
p = tf_da1.paragraphs[0]
p.text = "ARCHIVED NWP BACKTRACING & EMPIRICAL UNCERTAINTY"
p.font.size = Pt(10.3)
p.font.bold = True
p.font.color.rgb = COLOR_CYAN

p = tf_da1.add_paragraph()
p.text = (
    "• Why ERA5 != Day-Ahead Forecast: ERA5 assimilates realized weather;\n"
    "  true forecasting uses archived ECMWF IFS HRES runs (184/184 runs,\n"
    "  D-1 06:00 UTC -> assumed issue 18:00 IST, leads 13-36 h, 0 missing).\n"
    "• Exact (H-1:30, H:30] IST alignment eliminates 30-min UTC+05:30 offset;\n"
    "  lags truncated strictly <= D-1 18:00 IST; GTI excluded (tilt unknown).\n"
    "• Empirical Prediction Intervals (calibrated strictly on Sept Val):\n"
    "  Oct clean daily coverage 95.1% (80% nom) / 100% (90% nom) — conservative\n"
    "  over-coverage honestly reflects monsoon-to-autumn seasonal shift."
)
p.font.size = Pt(9.1)
p.font.color.rgb = COLOR_TEXT_MUTED

# Right Card: Benchmark & Cold-Start Cross-Site LOPO + Installer Portfolio
add_card(s_da, Inches(7.0), Inches(1.45), Inches(5.73), Inches(5.55))
fig_da_bm = FIGURES_DIR / "day_ahead_forecast_benchmark.png"
if fig_da_bm.exists():
    s_da.shapes.add_picture(str(fig_da_bm), Inches(7.15), Inches(1.62), width=Inches(5.43))

tb_da2 = s_da.shapes.add_textbox(Inches(7.2), Inches(4.45), Inches(5.33), Inches(2.45))
tf_da2 = tb_da2.text_frame
tf_da2.word_wrap = True
p = tf_da2.paragraphs[0]
p.text = "OCT HELD-OUT BENCHMARK, COLD-START LOPO & 11 kWp FLEET"
p.font.size = Pt(10.0)
p.font.bold = True
p.font.color.rgb = COLOR_EMERALD

p = tf_da2.add_paragraph()
p.text = (
    "• Per-Plant Oct Day-Ahead (selected on Sept Val MAE):\n"
    "  HOME_001 Ridge R²=0.805 (Daily MAE 3.39 kWh, 17.3% WAPE)\n"
    "  HOME_002 Ridge R²=0.822 (1.57 kWh, 14.1%) | HOME_003 RF R²=0.759.\n"
    "• Cold-Start Cross-Site LOPO (zero plant_id, zero site lags, unseen Oct):\n"
    "  HOME_003 R²=0.815 | HOME_002 R²=0.868 | HOME_001 (3->5 kWp) R²=0.868.\n"
    "• Installer Portfolio Screen: 3 homes (11 kWp), 24h shaded bands, per-kWp\n"
    "  yields & comm-gap flags (never ranking by raw kWh or blaming gaps)."
)
p.font.size = Pt(9.1)
p.font.color.rgb = COLOR_TEXT_MUTED

# =============================================================================
# SLIDE 14: WHY ML? — EMPIRICAL EVIDENCE, ABLATIONS & HONEST LIMITATIONS
# =============================================================================
s_mlv = prs.slides.add_slide(blank_layout)
set_slide_background(s_mlv)
add_header(s_mlv, "Scientific Justification & Honest Evaluation", "Why ML? Baseline Value, Feature Ablations & Honest Negative Findings")

mlv_fig_path = FIGURES_DIR / "ml_value_baseline_comparison.png"
if mlv_fig_path.exists():
    s_mlv.shapes.add_picture(str(mlv_fig_path), Inches(0.65), Inches(1.42), width=Inches(12.03))

ev_y = Inches(5.32)
ev_h = Inches(1.85)
ev_w = Inches(3.85)

add_card(s_mlv, Inches(0.65), ev_y, ev_w, ev_h)
tb_e1 = s_mlv.shapes.add_textbox(Inches(0.80), ev_y + Inches(0.12), ev_w - Inches(0.3), ev_h - Inches(0.2))
tf_e1 = tb_e1.text_frame
tf_e1.word_wrap = True
p = tf_e1.paragraphs[0]
p.text = "WHERE ML CLEARLY WON"
p.font.size = Pt(10)
p.font.bold = True
p.font.color.rgb = COLOR_EMERALD
p = tf_e1.add_paragraph()
p.text = "• Phase I RF cut Test MAE -75.7% vs Dummy and -35.1% vs Simple Linear Irradiance Baseline (0.1085 → 0.0704 kW).\n• Broad low-output subset (66 inv-ints): ML 11/66 & Combined 15/66 persistent (63/66 pre-pers) vs Peer 0/66.\n• Residential ML cut error -23% to -35% (ERA5) and -26.3% to -50.6% vs geometry alone (ECMWF IFS)."
p.font.size = Pt(9.2)
p.font.color.rgb = COLOR_TEXT_PRIMARY

add_card(s_mlv, Inches(4.74), ev_y, ev_w, ev_h)
tb_e2 = s_mlv.shapes.add_textbox(Inches(4.89), ev_y + Inches(0.12), ev_w - Inches(0.3), ev_h - Inches(0.2))
tf_e2 = tb_e2.text_frame
tf_e2.word_wrap = True
p = tf_e2.paragraphs[0]
p.text = "WHERE ML LOST OR WAS REJECTED"
p.font.size = Pt(10)
p.font.bold = True
p.font.color.rgb = COLOR_AMBER
p = tf_e2.add_paragraph()
p.text = "• Phase I Open-Meteo enrichment worsened Val MAE (+1.99%) → rejected.\n• Simpler Ridge beat Val-picked HistGB on October for HOME_003 (0.219 vs 0.279 kWh; smaller clean sample & seasonal shift possible factors).\n• Day-Ahead IFS trails matched ERA5 (+5.5% to +31.4%)—value is pre-day lead time, not hindsight accuracy."
p.font.size = Pt(9.2)
p.font.color.rgb = COLOR_TEXT_PRIMARY

add_card(s_mlv, Inches(8.83), ev_y, ev_w, ev_h)
tb_e3 = s_mlv.shapes.add_textbox(Inches(8.98), ev_y + Inches(0.12), ev_w - Inches(0.3), ev_h - Inches(0.2))
tf_e3 = tb_e3.text_frame
tf_e3.word_wrap = True
p = tf_e3.paragraphs[0]
p.text = "EXPLAINABILITY & PROJECT ASSISTANT"
p.font.size = Pt(10)
p.font.bold = True
p.font.color.rgb = COLOR_CYAN
p = tf_e3.add_paragraph()
p.text = "• Simple Mode (plain English) + Technical Mode (professor depth) across all 8 views & every chart.\n• Grounded hybrid Solar Intelligence Assistant hydrated from verified JSONs + live UI state.\n• Strict boundaries: candidate anomalies ≠ confirmed faults; empirical bands ≠ guaranteed intervals."
p.font.size = Pt(9.2)
p.font.color.rgb = COLOR_TEXT_PRIMARY

# =============================================================================
# SLIDE 15: CONCLUSION, ROADMAP & QUESTIONS
# =============================================================================
s10 = prs.slides.add_slide(blank_layout)
set_slide_background(s10)
add_header(s10, "Summary & Future Roadmap", "Conclusions & Viva Defense Readiness")

c_w10 = Inches(3.68)
c_y10 = Inches(1.5)
c_h10 = Inches(5.4)

# Card 1: Technical Accomplishments
add_card(s10, Inches(0.8), c_y10, c_w10, c_h10)
tb_c1 = s10.shapes.add_textbox(Inches(1.0), c_y10 + Inches(0.2), c_w10 - Inches(0.4), c_h10 - Inches(0.4))
tf_c1 = tb_c1.text_frame
tf_c1.word_wrap = True

p = tf_c1.paragraphs[0]
p.text = "KEY ACCOMPLISHMENTS"
p.font.size = Pt(11)
p.font.bold = True
p.font.color.rgb = COLOR_EMERALD

p = tf_c1.add_paragraph()
p.text = "1. Solved 1,000x Unit Error:"
p.font.size = Pt(11)
p.font.bold = True
p.font.color.rgb = COLOR_TEXT_PRIMARY
p = tf_c1.add_paragraph()
p.text = "Reconciled Kaggle SCADA against Oxford academic literature (1.5 kW MIC 1500TL-X inverters)."
p.font.size = Pt(10)
p.font.color.rgb = COLOR_TEXT_MUTED

p = tf_c1.add_paragraph()
p.text = "2. Leakage-Free ML Modeling:"
p.font.size = Pt(11)
p.font.bold = True
p.font.color.rgb = COLOR_TEXT_PRIMARY
p = tf_c1.add_paragraph()
p.text = "10-feature Random Forest baseline achieves Test MAE = 70.4 W, R2 = 0.7337 on strictly chronological splits."
p.font.size = Pt(10)
p.font.color.rgb = COLOR_TEXT_MUTED

p = tf_c1.add_paragraph()
p.text = "3. Actionable Loss Quantification:"
p.font.size = Pt(11)
p.font.bold = True
p.font.color.rgb = COLOR_TEXT_PRIMARY
p = tf_c1.add_paragraph()
p.text = "Suppressed 47.6 kWh of transient cloud noise while isolating 89.4 kWh of persistent actionable shortfall."
p.font.size = Pt(10)
p.font.color.rgb = COLOR_TEXT_MUTED

p = tf_c1.add_paragraph()
p.text = "4. Three-Plant Residential ML & QA:"
p.font.size = Pt(11)
p.font.bold = True
p.font.color.rgb = COLOR_TEXT_PRIMARY
p = tf_c1.add_paragraph()
p.text = "3 Lucknow homes (May-Oct, 6,518 h): LOPO R² = 0.882-0.892 across unseen homes (3<->5 kWp), 6-view UI, 80+ passing tests."
p.font.size = Pt(10)
p.font.color.rgb = COLOR_TEXT_MUTED

# Card 2: Explicit Limitations
add_card(s10, Inches(4.78), c_y10, c_w10, c_h10)
tb_c2 = s10.shapes.add_textbox(Inches(4.98), c_y10 + Inches(0.2), c_w10 - Inches(0.4), c_h10 - Inches(0.4))
tf_c2 = tb_c2.text_frame
tf_c2.word_wrap = True

p = tf_c2.paragraphs[0]
p.text = "EXPLICIT LIMITATIONS"
p.font.size = Pt(11)
p.font.bold = True
p.font.color.rgb = COLOR_AMBER

p = tf_c2.add_paragraph()
p.text = "1. Geographic & Sample Scope:"
p.font.size = Pt(11)
p.font.bold = True
p.font.color.rgb = COLOR_TEXT_PRIMARY
p = tf_c2.add_paragraph()
p.text = "Utility fleet spans 34 summer days; residential study spans 3 Lucknow homes (May-Oct, 6 months) — does not prove nationwide generalization."
p.font.size = Pt(10)
p.font.color.rgb = COLOR_TEXT_MUTED

p = tf_c2.add_paragraph()
p.text = "2. Candidate vs Confirmed Faults:"
p.font.size = Pt(11)
p.font.bold = True
p.font.color.rgb = COLOR_TEXT_PRIMARY
p = tf_c2.add_paragraph()
p.text = "Without physical maintenance work orders or inverter error codes, detections are candidate anomalies, not confirmed hardware failures."
p.font.size = Pt(10)
p.font.color.rgb = COLOR_TEXT_MUTED

p = tf_c2.add_paragraph()
p.text = "3. Reanalysis & Unknown Geometry:"
p.font.size = Pt(11)
p.font.bold = True
p.font.color.rgb = COLOR_TEXT_PRIMARY
p = tf_c2.add_paragraph()
p.text = "ERA5 (~11 km) is historical reanalysis (not NWP forecasts); HOME_003 uses shared representative grid; tilt/azimuth/AC ratings unknown where unrecorded."
p.font.size = Pt(10)
p.font.color.rgb = COLOR_TEXT_MUTED

# Card 3: Roadmap & Defense
add_card(s10, Inches(8.76), c_y10, c_w10, c_h10)
tb_c3 = s10.shapes.add_textbox(Inches(8.96), c_y10 + Inches(0.2), c_w10 - Inches(0.4), c_h10 - Inches(0.4))
tf_c3 = tb_c3.text_frame
tf_c3.word_wrap = True

p = tf_c3.paragraphs[0]
p.text = "NEXT HORIZON & VIVA"
p.font.size = Pt(11)
p.font.bold = True
p.font.color.rgb = COLOR_CYAN

p = tf_c3.add_paragraph()
p.text = "Immediate Next Milestones:"
p.font.size = Pt(11)
p.font.bold = True
p.font.color.rgb = COLOR_TEXT_PRIMARY
p = tf_c3.add_paragraph()
p.text = "• Expand beyond Lucknow across winter months & diverse roof orientations.\n• Evaluate true Day-Ahead NWP forecasts & optional live SOLARMAN OpenAPI polling."
p.font.size = Pt(10)
p.font.color.rgb = COLOR_TEXT_MUTED

p = tf_c3.add_paragraph()
p.text = "\nEvaluation Readiness:"
p.font.size = Pt(11)
p.font.bold = True
p.font.color.rgb = COLOR_GOLD
p = tf_c3.add_paragraph()
p.text = "• 95 Automated Tests Passing (100%)\n• Utility + 3-Home ERA5 & IFS Forecast\n• Why ML? Evidence + Grounded Assistant\n• 8-View Simple/Technical Streamlit App"
p.font.size = Pt(10.5)
p.font.color.rgb = COLOR_TEXT_PRIMARY

p = tf_c3.add_paragraph()
p.text = "\nThank you. We welcome your questions."
p.font.size = Pt(12)
p.font.bold = True
p.font.color.rgb = COLOR_CYAN

# Attach speaker notes to every slide for live presenter view
SPEAKER_NOTES = [
    "Slide 1: Introduce Adaptive Solar Performance & Loss Intelligence. Clearly separate Phase I (utility fleet), Phase II (7-day Havells diagnostic audit), and Phase III (59-day multi-plant residential ML engine + optional SOLARMAN client). Highlight 78 passing automated tests.",
    "Slide 2: Contrast the False Alarm Trap (passing clouds causing 47.6 kWh of transient noise) with the Invisible Degrade (partial 30% derates staying above static thresholds). Frame the 4 operator questions.",
    "Slide 3: Walk through the 6-stage pipeline: Ingestion & Unit Fix -> Leakage-Free Features -> Strict Chronological Timestamp Split -> Random Forest Baseline -> Dual-Baseline + 45m Persistence -> Shortfall kWh & Dashboard.",
    "Slide 4: Highlight the 1,000x Kaggle unit audit (Watts mislabeled as kW, verified via Oxford Clean Energy 2026 Growatt 1.5 kW specs) and strict exclusion of DC_POWER, DAILY_YIELD, and TOTAL_YIELD.",
    "Slide 5: Present the 4-model chronological benchmark (Dummy, Ridge, HistGBR, Random Forest) across Validation and Held-Out Test. Emphasize RF won Validation MAE (0.1055 kW); HistGBR edged Test MAE by 0.5 W (0.0699 vs 0.0704 kW) but we refused to switch on test metrics to avoid leakage.",
    "Slide 6: Explain the Open-Meteo ERA5 weather enrichment experiment (+1.99% Val MAE degradation due to 11 km grid vs onsite pyranometers) and Occam's razor retention of the 10-feature baseline.",
    "Slide 7 (Explainability & Diagnostics): Walk through validation MAE permutation importance (#1 IRRADIATION +0.3079 kW, #2 PLANT_ID, #3 SOURCE_KEY, #4 AMBIENT_TEMP, #5 TEMP_DIFF; emphasize predictive dependence != causation and day_of_year=0 out-of-time split behavior). Explain Plant 1 R²=0.9630 vs Plant 2 R²=0.3812 and the 4 negative-R² Plant 2 inverters.",
    "Slide 8 (Loss Intelligence): Explain Dual-Baseline (ML + capacity-normalized Peer Cohort), 45-min persistence with gap reset, Plant 2 threshold recalibration (1.119 -> 0.0846 kW), and test-week totals (1,736.3 kWh actual, 89.44 kWh persistent shortfall, 47.58 kWh transient noise suppressed).",
    "Slide 9 (Synthetic Benchmark & Ablation): Show the 240-event Severity x Duration heatmap (100% transient <45m suppression, 86.8% persistent >=45m synthetic detection, 45.6m delay; explicitly label synthetic benchmark != real-world accuracy and 3.91% unmodified alerts != FPR). Present the 3-way ablation showing Peer Only flagged 0/66 on an observed heuristic subset of 66 broad low-output inverter-intervals (3 Plant 2 timestamps x 22 inverters; NOT labeled faults) vs 11/66 ML Only and 15/66 Combined persistent (63/66 pre-persistence ML), while Peer Cohort raised single-inverter synthetic detection from 52.1% to 86.8%.",
    "Slide 10 (Live Prototype): Walk through the 6-view Streamlit dashboard — Overview, Explorer, Prioritization, Interactive Synthetic Sandbox with Sensitivity Heatmap, Model & Methodology diagnostics, and Multi-Plant Residential Intelligence.",
    "Slide 11 (Phase II Residential 7-Day Telemetry): Highlight detailed 63-channel Havells 5.0 kW CSV audit (997 rows, Oct 20-26, 0 nulls, dynamic PII stripping, 6 nocturnal standby gaps, 3-way energy reconciliation 134.90 / 134.94 / 135.90 kWh).",
    "Slide 12 (Phase III Three-Plant Residential ML & Storm Forensics): Present the 6-month Lucknow three-plant audit (HOME_001 5 kWp 182d 3,495 kWh, HOME_002 3 kWp 184d 2,245 kWh, HOME_003 3 kWp 167d 1,988 kWh; HOME_001<->HOME_002 daily correlation r=0.9624, jumping to r=0.963-0.981 across all 3 homes on gap-free days), exact 533 plant-day partition (483 normal + 50 flagged: 34 data quality/gaps, 11 insufficient evidence, 5 weather-consistent low, 0 unexplained dry-sky full days), Sept 25-26 3-home simultaneous collapse, Experiment A per-plant temporal results (HOME_001 HistGBR R²=0.852, HOME_002 Ridge R²=0.844, HOME_003 HistGBR R²=0.749), and Experiment B zero-leakage Leave-One-Plant-Out (Test HOME_003 R²=0.882, Test HOME_002 R²=0.884, Test HOME_001 3->5 kWp transfer R²=0.892, WAPE 17.2% — honestly noting N=3 single-city limitation).",
    "Slide 13 (Day-Ahead Residential PV Forecasting & Installer Portfolio): Clearly explain why ERA5 reanalysis is NOT a day-ahead forecast (on identical (H-1:30, H:30] October test intervals, ECMWF IFS shows +5.5% to +31.4% higher hourly MAE than matched ERA5). Present the 184/184 archived ECMWF IFS HRES runs (D-1 06:00 UTC -> assumed issue 18:00 IST, plus D-1 00:00 UTC diagnostic comparison showing +0.021-0.022 R² gain for 06Z vs larger dissemination margin for 00Z), per-plant October test results (HOME_001 Ridge R²=0.805, HOME_002 Ridge R²=0.822, HOME_003 RF R²=0.759), cold-start cross-site LOPO (R²=0.815-0.868, Daily WAPE 10.1%-17.4%), September-calibrated empirical prediction intervals (honest conservative October over-coverage 95.1% / 100%), and the 11 kWp Installer Portfolio dashboard.",
    "Slide 14 (Why ML? Empirical Evidence & Honest Evaluation): Directly answer the professor's central question using the 3-panel baseline comparison chart. Show where ML clearly beat simpler references (-35.1% MAE vs simple linear irradiance statistical baseline in Phase I, -23% to -35% vs Time-of-Day in residential ERA5, -26.3% to -50.6% vs geometry alone in Day-Ahead ECMWF under the exact production pool, and flagging 11/66 ML Only / 15/66 Combined persistent [63/66 pre-pers] vs 0/66 Peer Only on an observed heuristic subset of 66 broad low-output inverter-intervals—NOT labeled faults) AND where ML lost or was rejected (Phase I Open-Meteo enrichment +1.99% rejected, Ridge beating Val-picked HistGB on HOME_003 October test, Day-Ahead lagging retrospective ERA5). Highlight the Simple/Technical explanation layer and deterministic grounded Solar Intelligence Assistant.",
    "Slide 15 (Conclusion & Limitations): Summarize empirical rigor across utility-scale anomaly detection, 3-plant ERA5 diagnostics, true day-ahead ECMWF IFS forecasting with empirical uncertainty, and the project-wide Explanation & ML Value layer; emphasize transparent limitations (no ground-truth fault labels, N=3 Lucknow rooftops, unknown tilt/azimuth/AC ratings, seasonal non-stationarity) and invite viva questions.",
]
for idx, slide in enumerate(prs.slides):
    if idx < len(SPEAKER_NOTES):
        slide.notes_slide.notes_text_frame.text = SPEAKER_NOTES[idx]

# Save Presentation
output_path = PRESENTATION_DIR / "Adaptive_Solar_Performance_Loss_Intelligence_Evaluation.pptx"
prs.save(str(output_path))
print(f"SUCCESS: Generated presentation at {output_path} ({len(prs.slides)} slides)")
