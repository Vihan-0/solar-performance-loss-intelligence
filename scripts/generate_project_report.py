"""
Generate Formal University Project Report (Word .docx) for Statistical Machine Learning
Project: Adaptive Solar Performance & Loss Intelligence

Formatting Specification (University Project Report Format):
- Total Length Target: 15-20 pages (aiming ~17-19 pages; verified via MS Word PDF export)
- Font: Times New Roman throughout (body, headings, tables, captions, footers)
- Body Text: 12 pt, 1.5 line spacing, 2.5-line paragraph spacing separation
- Chapter Headings: 16 pt, bold
- Margins: Top 25 mm, Bottom 25 mm, Right 25 mm, Left 38 mm (25 mm + 13 mm binding)
- Structure: Cover Page, Index (TOC), List of Figures (separate page), List of Tables
  (separate page), 1. Abstract (separate page, 150-200 words), 2. Background,
  3. Software / Hardware Used, 4. Methodology (with compulsory flowchart),
  5. Experimental Results, 6. Conclusion, 7. References.

Output:
    reports/Adaptive_Solar_Performance_Loss_Intelligence_Project_Report.docx
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Dict, List, Optional, Sequence, Tuple

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Mm, Pt, RGBColor

REPO_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = REPO_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
OUT_DOCX = REPORTS_DIR / "Adaptive_Solar_Performance_Loss_Intelligence_Project_Report.docx"

FONT_NAME = "Times New Roman"
COLOR_BLACK = RGBColor(0, 0, 0)
COLOR_NAVY = RGBColor(15, 23, 42)
COLOR_MUTED = RGBColor(70, 70, 70)


def _set_run_font(run, size_pt: float = 12.0, bold: bool = False, italic: bool = False, color: RGBColor = COLOR_BLACK):
    run.font.name = FONT_NAME
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    run.font.color.rgb = color
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:ascii"), FONT_NAME)
    rFonts.set(qn("w:hAnsi"), FONT_NAME)
    rFonts.set(qn("w:cs"), FONT_NAME)


def _add_page_number_footer(section):
    section.different_first_page_header_footer = True
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)

    r1 = p.add_run("Page ")
    _set_run_font(r1, size_pt=10.5, color=COLOR_MUTED)

    fld1 = OxmlElement("w:fldSimple")
    fld1.set(qn("w:instr"), "PAGE")
    r_pg = OxmlElement("w:r")
    rPr = OxmlElement("w:rPr")
    rFonts = OxmlElement("w:rFonts")
    rFonts.set(qn("w:ascii"), FONT_NAME)
    rFonts.set(qn("w:hAnsi"), FONT_NAME)
    sz = OxmlElement("w:sz")
    sz.set(qn("w:val"), "21")
    rPr.append(rFonts)
    rPr.append(sz)
    r_pg.append(rPr)
    fld1.append(r_pg)
    p._p.append(fld1)

    r2 = p.add_run(" of ")
    _set_run_font(r2, size_pt=10.5, color=COLOR_MUTED)

    fld2 = OxmlElement("w:fldSimple")
    fld2.set(qn("w:instr"), "NUMPAGES")
    r_np = OxmlElement("w:r")
    rPr2 = OxmlElement("w:rPr")
    rFonts2 = OxmlElement("w:rFonts")
    rFonts2.set(qn("w:ascii"), FONT_NAME)
    rFonts2.set(qn("w:hAnsi"), FONT_NAME)
    sz2 = OxmlElement("w:sz")
    sz2.set(qn("w:val"), "21")
    rPr2.append(rFonts2)
    rPr2.append(sz2)
    r_np.append(rPr2)
    fld2.append(r_np)
    p._p.append(fld2)


def _add_toc_field(doc: Document):
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_after = Pt(6)
    run = p.add_run()
    _set_run_font(run, size_pt=12.0)
    fldChar1 = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w"))
    instrText = parse_xml(r'<w:instrText %s xml:space="preserve"> TOC \o "1-2" \h \z \u </w:instrText>' % nsdecls("w"))
    fldChar2 = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w"))
    fldChar3 = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w"))
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)
    run._r.append(fldChar3)

    # Set updateFields=true in document settings so Word refreshes TOC on open
    settings = doc.settings.element
    if settings.find(qn("w:updateFields")) is None:
        upd = OxmlElement("w:updateFields")
        upd.set(qn("w:val"), "true")
        settings.append(upd)


def _set_cell_shading(cell, fill_hex: str):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)


def _set_table_borders(table):
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="6" w:space="0" w:color="334155"/>'
        '<w:bottom w:val="single" w:sz="6" w:space="0" w:color="334155"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
        '<w:left w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
        '<w:right w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
        '<w:insideV w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
        "</w:tblBorders>"
    )
    tblPr.append(borders)


def _set_row_cant_split(row):
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:cantSplit"))


def _set_row_header(row):
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))


def _add_chapter_heading(doc: Document, text: str, page_break_before: bool = True):
    if page_break_before:
        doc.add_page_break()
    p = doc.add_heading(text, level=1)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(12)
    p.paragraph_format.keep_with_next = True
    for r in p.runs:
        _set_run_font(r, size_pt=16.0, bold=True, color=COLOR_NAVY)
    return p


def _add_subheading(doc: Document, text: str):
    p = doc.add_heading(text, level=2)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.keep_with_next = True
    for r in p.runs:
        _set_run_font(r, size_pt=13.0, bold=True, color=COLOR_NAVY)
    return p


def _add_body(doc: Document, text: str, bold_prefix: Optional[str] = None, space_after_pt: float = 9.0):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after_pt)
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        _set_run_font(rb, size_pt=12.0, bold=True)
    r = p.add_run(text)
    _set_run_font(r, size_pt=12.0)
    return p


def _add_bullet(doc: Document, bold_prefix: str, text: str):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.left_indent = Inches(0.32)
    p.paragraph_format.first_line_indent = Inches(-0.18)
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(6)
    r0 = p.add_run("•  ")
    _set_run_font(r0, size_pt=12.0, bold=True)
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        _set_run_font(rb, size_pt=12.0, bold=True)
    r1 = p.add_run(text)
    _set_run_font(r1, size_pt=12.0)
    return p


def _add_styled_table(
    doc: Document,
    caption: str,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    col_widths: Optional[Sequence[float]] = None,
    font_size: float = 9.5,
):
    # Caption above table (academic convention)
    pc = doc.add_paragraph()
    pc.alignment = WD_ALIGN_PARAGRAPH.LEFT
    pc.paragraph_format.line_spacing = 1.3
    pc.paragraph_format.space_before = Pt(6)
    pc.paragraph_format.space_after = Pt(4)
    pc.paragraph_format.keep_with_next = True
    rc = pc.add_run(caption)
    _set_run_font(rc, size_pt=10.5, bold=True, color=COLOR_NAVY)

    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_table_borders(tbl)

    # Header row
    hdr_row = tbl.rows[0]
    _set_row_header(hdr_row)
    _set_row_cant_split(hdr_row)
    for j, htext in enumerate(headers):
        cell = hdr_row.cells[j]
        _set_cell_shading(cell, "1E293B")
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.line_spacing = 1.15
        p.paragraph_format.space_before = Pt(3)
        p.paragraph_format.space_after = Pt(3)
        r = p.add_run(str(htext))
        _set_run_font(r, size_pt=font_size, bold=True, color=RGBColor(255, 255, 255))

    for i, rdata in enumerate(rows):
        row = tbl.rows[i + 1]
        _set_row_cant_split(row)
        bg = "F8FAFC" if i % 2 == 1 else "FFFFFF"
        for j, val in enumerate(rdata):
            cell = row.cells[j]
            _set_cell_shading(cell, bg)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.line_spacing = 1.15
            p.paragraph_format.space_before = Pt(2.5)
            p.paragraph_format.space_after = Pt(2.5)
            r = p.add_run(str(val))
            _set_run_font(r, size_pt=font_size, bold=(j == 0 and str(val).startswith("Cohort")))

    if col_widths:
        for row in tbl.rows:
            for j, w in enumerate(col_widths):
                row.cells[j].width = Inches(w)


def _add_figure(doc: Document, img_path: Path, caption: str, width_inches: float = 5.05):
    if not img_path.exists():
        raise FileNotFoundError(f"Missing required report figure: {img_path}")
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(3)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(img_path), width=Inches(width_inches))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.line_spacing = 1.2
    p_cap.paragraph_format.space_before = Pt(0)
    p_cap.paragraph_format.space_after = Pt(7)
    rc = p_cap.add_run(caption)
    _set_run_font(rc, size_pt=9.5, italic=True, color=COLOR_MUTED)


def build_report(
    toc_pages: Optional[Dict[str, str]] = None,
    fig_pages: Optional[Dict[str, str]] = None,
    tbl_pages: Optional[Dict[str, str]] = None,
) -> Path:
    doc = Document()

    # Base Normal style: Times New Roman 12 pt, 1.5 line spacing
    normal = doc.styles["Normal"]
    normal.font.name = FONT_NAME
    normal.font.size = Pt(12)
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.space_after = Pt(12)

    # Page Setup: A4, Top/Bottom/Right = 25 mm, Left = 38 mm (25 mm + 13 mm binding)
    sec = doc.sections[0]
    sec.page_width = Mm(210)
    sec.page_height = Mm(297)
    sec.top_margin = Mm(25)
    sec.bottom_margin = Mm(25)
    sec.right_margin = Mm(25)
    sec.left_margin = Mm(38)
    _add_page_number_footer(sec)

    # =========================================================================
    # COVER PAGE (Page 1)
    # =========================================================================
    def _center_line(txt: str, size: float, bold: bool = False, italic: bool = False, space_before: float = 0, space_after: float = 10, color=COLOR_BLACK):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.line_spacing = 1.35
        p.paragraph_format.space_before = Pt(space_before)
        p.paragraph_format.space_after = Pt(space_after)
        r = p.add_run(txt)
        _set_run_font(r, size_pt=size, bold=bold, italic=italic, color=color)
        return p

    _center_line("PROJECT REPORT", 14, bold=True, space_before=18, space_after=14, color=COLOR_NAVY)
    _center_line("Adaptive Solar Performance & Loss Intelligence", 22, bold=True, space_before=10, space_after=10, color=COLOR_NAVY)
    _center_line(
        "Weather-Aware Expected Generation, Candidate Underperformance Detection, and Operational Day-Ahead PV Forecasting",
        12.5, italic=True, space_before=0, space_after=28, color=COLOR_MUTED,
    )
    _center_line("Submitted in partial fulfillment of the requirements for the course", 12, italic=True, space_after=6)
    _center_line("STATISTICAL MACHINE LEARNING", 15, bold=True, space_after=34, color=COLOR_NAVY)

    _center_line("Submitted by:", 12, bold=True, space_after=6)
    _center_line("[Student Name]   —   Enrollment No.: [Enrollment Number]", 12, space_after=4)
    _center_line("[Team Member Name, if applicable]   —   Enrollment No.: [Enrollment Number]", 11.5, italic=True, space_after=26, color=COLOR_MUTED)

    _center_line("Submitted to:", 12, bold=True, space_after=6)
    _center_line("[Faculty Name]", 12, space_after=4)
    _center_line("[Faculty Designation, Department of Computer Science Engineering]", 11.5, italic=True, space_after=42, color=COLOR_MUTED)

    _center_line("School of Computer Science Engineering & Technology", 14, bold=True, space_after=6, color=COLOR_NAVY)
    _center_line("BENNETT UNIVERSITY", 16, bold=True, space_after=6, color=COLOR_NAVY)
    _center_line("Greater Noida, Uttar Pradesh, India", 12, space_after=18)
    _center_line("July–December 2026", 13, bold=True, space_after=0)

    # =========================================================================
    # INDEX (Page 2 — Properly Paginated Table of Contents)
    # =========================================================================
    _add_chapter_heading(doc, "INDEX", page_break_before=True)
    tp_idx = toc_pages or {}
    toc_rows = [
        ("—", "LIST OF FIGURES", tp_idx.get("LIST OF FIGURES", "3")),
        ("—", "LIST OF TABLES", tp_idx.get("LIST OF TABLES", "4")),
        ("1", "ABSTRACT", tp_idx.get("1. ABSTRACT", "5")),
        ("2", "BACKGROUND", tp_idx.get("2. BACKGROUND", "6")),
        ("2.1", "Solar Energy Monitoring Context and Weather Variability", tp_idx.get("2.1", "6")),
        ("2.2", "Problem Statement, Objectives, and Scope", tp_idx.get("2.2", "6")),
        ("2.3", "Overview of Datasets and Literature Context", tp_idx.get("2.3", "7")),
        ("3", "SOFTWARE / HARDWARE USED", tp_idx.get("3. SOFTWARE / HARDWARE USED", "8")),
        ("4", "METHODOLOGY", tp_idx.get("4. METHODOLOGY", "9")),
        ("4.1", "Phase I — Utility-Scale SCADA Modeling and Candidate Detection", tp_idx.get("4.1", "9")),
        ("4.2", "Residential Historical ERA5 Pipeline and Cross-Plant Generalization", tp_idx.get("4.2", "10")),
        ("4.3", "Historical Backtest and Live Operational No-Lag Day-Ahead Pipeline", tp_idx.get("4.3", "11")),
        ("5", "EXPERIMENTAL RESULTS", tp_idx.get("5. EXPERIMENTAL RESULTS", "12")),
        ("5.1", "Phase I Utility-Scale Regression and Candidate Loss Detection", tp_idx.get("5.1", "12")),
        ("5.2", "Residential Historical ERA5 Modeling and Cross-Plant Evaluation", tp_idx.get("5.2", "14")),
        ("5.3", "Historical Day-Ahead ECMWF IFS vs. Matched ERA5 Parity", tp_idx.get("5.3", "15")),
        ("5.4", "Separate Operational No-Lag Models and December 1 Live Demonstration", tp_idx.get("5.4", "16")),
        ("5.5", "Consolidated Machine Learning Value Summary", tp_idx.get("5.5", "17")),
        ("6", "CONCLUSION", tp_idx.get("6. CONCLUSION", "19")),
        ("7", "REFERENCES", tp_idx.get("7. REFERENCES", "19")),
    ]
    _add_styled_table(
        doc,
        "Table of Contents",
        ["Section", "Chapter / Section Title", "Page"],
        toc_rows,
        col_widths=[0.70, 4.65, 0.55],
        font_size=10.5,
    )

    # =========================================================================
    # LIST OF FIGURES (Page 3 — Separate Page)
    # =========================================================================
    _add_chapter_heading(doc, "LIST OF FIGURES", page_break_before=True)
    fp = fig_pages or {}
    fig_list = [
        ("Figure 1", "Complete End-to-End System Architecture and Methodology Flowchart", fp.get("Figure 1", "—")),
        ("Figure 2", "Phase I Utility-Scale Four-Model Chronological Benchmark Comparison", fp.get("Figure 2", "—")),
        ("Figure 3", "Phase I Detector Component Ablation and Synthetic Sensitivity Analysis", fp.get("Figure 3", "—")),
        ("Figure 4", "Three-Plant Lucknow Residential Daily Specific Yield vs. ERA5 Weather", fp.get("Figure 4", "—")),
        ("Figure 5", "Day-Ahead ECMWF IFS Forecast Benchmark vs. Matched ERA5 Reference", fp.get("Figure 5", "—")),
        ("Figure 6", "Verified December 1, 2026 Live ECMWF IFS HRES Model Prediction Record", fp.get("Figure 6", "—")),
        ("Figure 7", "Empirical Machine Learning Value Across Utility, ERA5, and Day-Ahead Tiers", fp.get("Figure 7", "—")),
    ]
    _add_styled_table(
        doc,
        "Summary of Embedded Methodology Diagrams and Experimental Figures",
        ["Figure No.", "Figure Title", "Page"],
        fig_list,
        col_widths=[1.0, 4.35, 0.55],
        font_size=10.5,
    )

    # =========================================================================
    # LIST OF TABLES (Page 4 — Separate Page)
    # =========================================================================
    _add_chapter_heading(doc, "LIST OF TABLES", page_break_before=True)
    tp = tbl_pages or {}
    tbl_list = [
        ("Table 1", "Summary of Utility-Scale and Residential Datasets Evaluated", tp.get("Table 1", "—")),
        ("Table 2", "Software Stack, External Weather Services, and Verified Hardware Environment", tp.get("Table 2", "—")),
        ("Table 3", "Phase I Utility-Scale Chronological Benchmark Results (Held-Out Test)", tp.get("Table 3", "—")),
        ("Table 4", "Phase I Candidate Underperformance Accounting and Detector Ablation", tp.get("Table 4", "—")),
        ("Table 5", "Residential Historical ERA5 Expected-Generation Benchmarks (October Test)", tp.get("Table 5", "—")),
        ("Table 6", "Historical Day-Ahead ECMWF IFS vs. Matched ERA5 Reference Parity", tp.get("Table 6", "—")),
        ("Table 7", "Operational No-Lag Random Forest Held-Out Test Benchmarks (October 2026)", tp.get("Table 7", "—")),
        ("Table 8", "Verified December 1, 2026 Live ECMWF IFS HRES Forecast Smoke-Test Output", tp.get("Table 8", "—")),
    ]
    _add_styled_table(
        doc,
        "Summary of Quantitative Result and System Configuration Tables",
        ["Table No.", "Table Title", "Page"],
        tbl_list,
        col_widths=[0.95, 4.40, 0.55],
        font_size=10.5,
    )

    # =========================================================================
    # 1. ABSTRACT (Page 5 — Separate Page, 150-200 words strictly verified!)
    # =========================================================================
    _add_chapter_heading(doc, "1. ABSTRACT", page_break_before=True)
    abstract_text = (
        "Photovoltaic power generation fluctuates continuously with solar irradiance, cloud cover, rainfall, and module temperature. "
        "Because reduced output alone cannot distinguish normal weather variation from operational anomalies, evaluating solar installations requires comparing measured electricity against a weather-conditioned expectation. "
        "This project presents Adaptive Solar Performance & Loss Intelligence, an end-to-end statistical machine learning platform covering both utility-scale SCADA monitoring across 44 inverters (77,098 merged daylight records) and residential rooftop analysis across three Lucknow installations totaling 11 kWp over May–October 2026. "
        "Using strict chronological splits, unit verification, and leakage-free features, the utility-scale Random Forest model achieved a held-out Test MAE of 0.0704 kW (R² = 0.7337, WAPE = 16.46%), cutting error by 35.1% versus a linear irradiance baseline. "
        "Pairing model residuals with peer-inverter comparison and 45-minute persistence filtering identified 89.44 kWh of sustained candidate shortfall while suppressing 47.58 kWh of transient noise. "
        "For residential rooftops lacking onsite sensors, ERA5 reanalysis enabled historical diagnostics (R² = 0.75–0.85), while operational no-lag Random Forest models using ECMWF IFS HRES runs achieved October hourly MAE of 0.1881–0.3677 kWh and powered a verified live December 1 forecast of 29.07 kWh inside a five-page Streamlit application backed by 106 automated tests."
    )
    abs_words = len(abstract_text.split())
    assert 150 <= abs_words <= 200, f"Abstract word count {abs_words} outside required 150-200 range!"
    _add_body(doc, abstract_text, space_after_pt=14)

    p_kw = doc.add_paragraph()
    p_kw.paragraph_format.line_spacing = 1.5
    rk1 = p_kw.add_run("Keywords: ")
    _set_run_font(rk1, size_pt=12.0, bold=True)
    rk2 = p_kw.add_run(
        "Solar Photovoltaic Monitoring, Statistical Machine Learning, Random Forest Regression, "
        "Candidate Anomaly Detection, ECMWF IFS HRES, ERA5 Reanalysis, Day-Ahead PV Forecasting."
    )
    _set_run_font(rk2, size_pt=12.0, italic=True)

    # =========================================================================
    # 2. BACKGROUND
    # =========================================================================
    _add_chapter_heading(doc, "2. BACKGROUND", page_break_before=True)

    _add_subheading(doc, "2.1 Solar Energy Monitoring Context and Weather Variability")
    _add_body(
        doc,
        "Distributed rooftop installations and commercial utility-scale photovoltaic (PV) plants have become central pillars of modern clean electricity generation. "
        "Unlike dispatchable thermal generators that maintain steady output on command, solar PV output varies dynamically every minute with incoming solar irradiance, cloud movement, atmospheric humidity, rainfall, seasonal solar elevation angles, and photovoltaic module heating. "
        "As panel cell temperatures rise above standard test conditions, semiconductor conversion efficiency drops even under bright skies. Consequently, the same solar installation can legitimately produce more than 20 kWh on a clear autumn afternoon and less than 2 kWh during an intense monsoon storm."
    )
    _add_body(
        doc,
        "Because of this natural weather sensitivity, inspecting raw power or daily energy totals in isolation frequently leads to poor operational decisions. "
        "A low generation reading on an overcast day does not indicate equipment damage, whereas a 35% output decline under clear midday skies may represent a genuine operational loss caused by inverter derating, partial shading, panel soiling, string disconnection, or grid curtailment. "
        "Reliable solar analytics therefore depends on establishing a weather-adjusted baseline that estimates how much electricity each installation should generate under prevailing environmental conditions."
    )

    _add_subheading(doc, "2.2 Problem Statement, Objectives, and Scope")
    _add_body(
        doc,
        "The core problem addressed by this project is separating weather-driven solar output variation from sustained candidate underperformance while providing actionable day-ahead generation forecasts without data leakage or unverified fault claims. "
        "Standard analytical notebooks often apply random train-test splitting to time-series telemetry, mix retrospective weather reanalysis with future forecasting, or report unverified hardware fault labels without maintenance records. "
        "To resolve these gaps in a unified engineering platform, four specific objectives were defined:"
    )
    _add_bullet(doc, "Expected Power Modeling: ", "Train and compare statistical and ensemble regression models under strict chronological partitions to predict healthy inverter-level AC power and residential hourly energy.")
    _add_bullet(doc, "Candidate Loss Identification: ", "Combine model residuals, same-plant peer inverter comparisons, and a 45-minute persistence filter to isolate sustained candidate deviations from transient cloud fluctuations.")
    _add_bullet(doc, "Weather-Aware Residential Diagnostics: ", "Align multi-month residential inverter logs (with no onsite weather sensors) to public ERA5 historical weather for storm verification, data-quality auditing, and preliminary cross-plant transfer analysis.")
    _add_bullet(doc, "Operational Day-Ahead Forecasting: ", "Build a leak-free ECMWF IFS HRES single-run forecasting workflow—including dedicated no-lag operational models—and expose all insights inside an understandable, test-verified Streamlit application.")

    _add_subheading(doc, "2.3 Overview of Datasets and Literature Context")
    _add_body(
        doc,
        "The platform spans two complementary empirical domains summarized in Table 1. First, the Phase I utility-scale dataset uses publicly available SCADA telemetry from two commercial solar plants in India (Plant 4135001 and Plant 4136001) containing 44 inverters sampled every 15 minutes over 34 days [8, 9]. "
        "Empirical scale auditing cross-checked against peer-reviewed specifications of these exact installations (Growatt MIC 1500TL-X inverters rated at 1.5 kW AC each) [8] established that raw AC_POWER was stored in Watts rather than kilowatts; correcting this prevented a 1,000-fold energy accounting error. "
        "Second, the residential track uses real six-month telemetry (May–October 2026) from three on-grid rooftop systems in Lucknow (5 kWp, 3 kWp, and 3 kWp; 11 kWp combined), paired with Open-Meteo ERA5 historical reanalysis [2, 4] and ECMWF IFS HRES archived and live single-run weather forecasts [3]."
    )

    _add_styled_table(
        doc,
        "Table 1: Summary of Utility-Scale and Residential Datasets Evaluated",
        ["Domain", "Scope & Assets", "Period", "Sampling / Target", "Verified Volume & Weather Source"],
        [
            ["Utility-Scale (Phase I)", "2 plants · 44 inverters (22/plant)", "May 15 – Jun 17, 2020 (34 days)", "15-min SCADA -> AC Power (kW)", "77,098 merged daylight rows; onsite pyranometer & module sensors [8, 9]"],
            ["Residential (Phase III)", "3 Lucknow homes (5 + 3 + 3 kWp = 11 kWp)", "May 1 – Oct 31, 2026 (533 plant-days)", "5-min raw -> 1-h energy (kWh)", "79,788 clean 5-min rows (7,728 kWh); Open-Meteo ERA5 & ECMWF IFS HRES [2, 3, 4]"],
        ],
        col_widths=[1.15, 1.35, 1.05, 1.15, 1.20],
        font_size=9.0,
    )

    _add_body(
        doc,
        "Prior solar machine learning literature demonstrates that ensemble tree methods such as Random Forests [1] and gradient boosted trees effectively capture nonlinear interactions between irradiance, solar geometry, and thermal derating without requiring unknown hardware parameters such as exact panel tilt or azimuth. "
        "At the same time, regularized linear models like Ridge regression remain competitive when irradiance dominates generation or when seasonal shifts limit tree extrapolation [5]. "
        "Accordingly, this project treats machine learning empirically—comparing linear, tree-ensemble, and simple baseline models fairly rather than assuming complex algorithms always prevail."
    )

    # =========================================================================
    # 3. SOFTWARE / HARDWARE USED
    # =========================================================================
    _add_chapter_heading(doc, "3. SOFTWARE / HARDWARE USED", page_break_before=True)
    _add_body(
        doc,
        "All data ingestion, model training, verification, and dashboard rendering run locally on standard consumer CPU hardware using open-source Python scientific libraries. "
        "No dedicated graphics processing unit (GPU) or paid proprietary cloud service is required to reproduce any experiment or run the live forecasting application. "
        "Table 2 details every software library, external weather service, data format, and verified hardware specification used in this build."
    )

    _add_styled_table(
        doc,
        "Table 2: Software Stack, External Weather Services, and Verified Hardware Environment",
        ["Component", "Category", "Verified Role in Project Architecture"],
        [
            ["Python 3.13.3", "Programming Language", "Core language for ingestion, ML training, live inference, reporting, and tests (no separate React/FastAPI)."],
            ["Pandas, NumPy & OpenPyXL", "Data Libraries", "CSV/Excel/Parquet loading, timestamp alignment, join checks, trapezoidal kWh integration, solar geometry."],
            ["Scikit-learn [5]", "ML Library", "Leak-free Pipelines, ColumnTransformer, Ridge, RandomForestRegressor, HistGradientBoosting, Dummy & metrics."],
            ["Streamlit [6]", "Dashboard Framework", "Five-page interactive Python web UI, Simple/Technical Mode toggle, and headless AppTest verification."],
            ["Plotly & Matplotlib", "Visualization Libraries", "Interactive zoom/hover charts in Streamlit (Plotly) and static academic report/slide figures (Matplotlib)."],
            ["Open-Meteo (+ requests) [3, 4]", "External Weather API", "Public REST API (queried via requests) serving historical ERA5 and live/archived ECMWF single-run JSON."],
            ["ERA5 & ECMWF IFS HRES [2, 3]", "Atmospheric Models", "ERA5 (~11 km historical reanalysis for diagnostics) vs. ECMWF IFS HRES (~9 km NWP model for forecasts)."],
            ["Parquet (pyarrow), Joblib, JSON", "Storage & Serialization", "Typed columnar Parquet tables, serialized .joblib ML pipelines, and JSON configs/metric manifests."],
            ["Pytest (+ AppTest)", "Testing Framework", "Automated offline suite of 106 unit, join, leakage, regression, mocked-API, and UI rendering tests."],
            ["Git & GitHub", "Version Control / Host", "Local Git branch history (showcase-v2), .gitignore privacy rules, and GitHub remote repo (not app host)."],
            ["Verified Hardware", "Local Workstation", "12th Gen Intel Core i5-12500H CPU, 8 GB RAM (7.7 GB usable), Windows 11; CPU-only (no GPU needed)."],
        ],
        col_widths=[1.45, 1.18, 3.27],
        font_size=9.0,
    )

    _add_body(
        doc,
        "Keeping computational requirements lightweight was an explicit engineering choice. "
        "Training the Phase I Random Forest model across 44,966 rows completes in a few seconds on a standard laptop CPU, and training all three per-home no-lag operational Random Forest models takes under 12 seconds total. "
        "Storing processed tables in Apache Parquet and caching Open-Meteo single runs locally ensures deterministic offline reproducibility and avoids repetitive network requests during dashboard interaction."
    )

    # =========================================================================
    # 4. METHODOLOGY
    # =========================================================================
    _add_chapter_heading(doc, "4. METHODOLOGY", page_break_before=True)
    _add_body(
        doc,
        "The project architecture is organized around a strict eight-stage data and modeling spine that branches into two independent execution tracks: Phase I utility-scale SCADA monitoring and Phase III residential diagnostics plus live day-ahead forecasting. "
        "Figure 1 illustrates the complete end-to-end flow from raw telemetry and external meteorology through model inference, rule-based anomaly filtering, and interactive presentation."
    )

    _add_figure(
        doc,
        FIGURES_DIR / "system_methodology_flowchart.png",
        "Figure 1: Complete End-to-End System Architecture and Methodology Flowchart (8-Stage Spine with Utility-Scale and Residential/Forecast Branches).",
        width_inches=5.75,
    )

    _add_subheading(doc, "4.1 Phase I — Utility-Scale SCADA Modeling and Candidate Detection")
    _add_body(
        doc,
        "In the utility-scale track, raw generation CSVs (22 inverters per timestamp) and weather sensor CSVs (1 weather station per timestamp with a distinct SOURCE_KEY) are audited before any modeling begins. "
        "Plant 1 generation timestamps follow day-first formatting (%d-%m-%Y %H:%M), whereas weather and Plant 2 timestamps follow ISO formatting (%Y-%m-%d %H:%M:%S). "
        "After normalizing timestamps, generation and weather streams are joined strictly on (DATE_TIME, PLANT_ID)—never on SOURCE_KEY—with automated post-join assertions confirming zero row multiplication. "
        "Raw AC_POWER readings are converted from Watts to canonical kilowatts (AC_POWER_KW = AC_POWER / 1000.0), and nighttime zero-irradiance intervals are excluded so regression focuses on active daylight generation."
    )
    _add_body(
        doc,
        "Ten leakage-free predictors are constructed: IRRADIATION, AMBIENT_TEMPERATURE, MODULE_TEMPERATURE, TEMP_DIFF (module minus ambient), cyclical time-of-day encodings (sin/cos), cyclical day-of-year encodings (sin/cos), PLANT_ID, and SOURCE_KEY. "
        "Cumulative counters (DAILY_YIELD, TOTAL_YIELD) and DC_POWER are strictly excluded to eliminate target leakage. "
        "Records are partitioned chronologically by timestamp groups so all 44 inverters at any given instant stay in the same split: Training (May 15 – June 4, 2020; n = 44,966), Validation (June 4 – June 11; n = 15,896), and Held-Out Test (June 11 – June 17; n = 16,236). "
        "All preprocessing transformers are fitted strictly on training data, and model selection uses validation MAE exclusively."
    )
    _add_body(
        doc,
        "Critically, the platform separates model-based prediction from rule-based candidate detection. "
        "First, the ML baseline predicts expected AC power for each inverter and calculates the instantaneous residual (expected minus actual). "
        "Second, a capacity-normalized peer cohort computes the median operating performance of healthy neighboring inverters on the same plant at the same timestamp, calibrated on operating validation intervals (P > 0.05 kW under high sun) to prevent Plant 2 outage clusters from inflating thresholds. "
        "Third, a persistence filter flags an interval only when deviations persist for at least three consecutive 15-minute intervals (>= 45 minutes) without crossing time gaps, integrating flagged power deficits over 0.25-hour steps into candidate energy shortfall (kWh)."
    )

    _add_subheading(doc, "4.2 Residential Historical ERA5 Pipeline and Cross-Plant Generalization")
    _add_body(
        doc,
        "The residential track processes six months of raw 5-minute portal exports from three Lucknow rooftops (HOME_001: 5 kWp, HOME_002: 3 kWp, HOME_003: 3 kWp). "
        "Ingestion automatically strips personal names, device serials, and raw file paths, removes duplicate timestamps (4,459 duplicates cleaned on HOME_001), classifies communication gaps (> 10 minutes during daylight) separately from nocturnal inverter sleep, and integrates trusted 5-minute power segments via trapezoidal integration into hourly energy buckets (kWh). "
        "Because HOME_001 also had an overlapping 7-day 63-channel inverter CSV export, the CSV is kept strictly as an independent electrical reconciliation reference (-2.40% difference vs. hardware counter) rather than merged into the six-month stream."
    )
    _add_body(
        doc,
        "Hourly Open-Meteo ERA5 reanalysis weather [2, 4] is aligned in Asia/Kolkata using private local neighborhood coordinates (with HOME_003 explicitly tagged as sharing HOME_002's representative Lucknow grid point because its exact coordinates are unknown). "
        "Solar elevation, solar azimuth, and cyclical time encodings are added at bucket midpoints. "
        "All 533 observed plant-days are audited into mutually exclusive operational categories (normal, weather-consistent low generation, data-quality/communication issue, insufficient evidence, or unexplained candidate underperformance). "
        "Chronological models are trained on May–August, selected on September validation, and tested on October; an independent Leave-One-Plant-Out (LOPO) experiment trains on two homes without plant_id and evaluates capacity-normalized transfer on the unseen third home."
    )

    _add_subheading(doc, "4.3 Historical Backtest and Live Operational No-Lag Day-Ahead Pipeline")
    _add_body(
        doc,
        "True day-ahead forecasting cannot use retrospective ERA5 reanalysis. "
        "Instead, the forecasting track queries Open-Meteo's Single Runs API [3] for archived and live ECMWF IFS HRES (~9 km) individual model runs initialized at D-1 06:00 UTC (11:30 IST, intended issue cutoff 18:00 IST, lead times 13.0–36.0 hours). "
        "Because Asia/Kolkata is UTC+05:30 and ECMWF outputs exact UTC whole hours, local calendar day D aligns cleanly to 24 hourly valid times from D 00:30 IST through D 23:30 IST; 5-minute inverter energy is integrated into exact matching (H-1:30, H:30] IST buckets with zero half-hour phase offset (verified <= 0.00005 kWh difference vs. 00:00–24:00 IST across all 533 plant-days)."
    )
    _add_body(
        doc,
        "While the historical October backtest includes three pre-18:00 IST previous-day generation lag features, live operational deployment currently lacks authenticated live inverter telemetry polling. "
        "Rather than feeding stale October generation logs as yesterday's lags, a separate operational No-Lag model configuration (22 features: 11 ECMWF weather terms, 10 midpoint solar geometry/time terms, and installed_dc_kwp; zero lags; zero plant_id) is trained on identical May–August / September splits, parity-verified against October test metrics, and persisted per home under models/live_nolag/. "
        "At live runtime, src/live_forecasting.py supports selecting either Today (previous-day issued full-day estimate) or Tomorrow (default), enforces strict 24-hour/10-variable completeness, caches validated runs safely, aggregates the 3-home cohort as an exact sum, and reports explicit statuses (READY, RUN_NOT_YET_AVAILABLE, API_UNAVAILABLE, INCOMPLETE_WEATHER_DATA, MODEL_ARTIFACT_UNAVAILABLE, VALIDATION_FAILED) without ever silently substituting another weather model or run cycle."
    )

    # =========================================================================
    # 5. EXPERIMENTAL RESULTS
    # =========================================================================
    _add_chapter_heading(doc, "5. EXPERIMENTAL RESULTS", page_break_before=True)

    _add_subheading(doc, "5.1 Phase I Utility-Scale Regression and Candidate Loss Detection")
    _add_body(
        doc,
        "Table 3 summarizes the Phase I four-model chronological benchmark evaluated on the locked held-out test partition (June 11–17, 2020; n = 16,236 daylight intervals from 77,098 merged daylight observations). "
        "Random Forest was selected strictly on lowest validation MAE (0.1055 kW). On held-out test data it achieved MAE = 0.0704 kW (70.4 W), RMSE = 0.1704 kW, R² = 0.7337, and WAPE = 16.46%—reducing test MAE by 75.7% relative to the Dummy mean baseline (0.2901 kW) and by 35.1% relative to a univariate linear irradiance statistical baseline (0.1085 kW). "
        "Although HistGradientBoosting recorded a 0.5 W lower test MAE (0.0699 kW), model selection was intentionally not altered using test metrics. "
        "Separately, external Open-Meteo ERA5 enrichment increased validation MAE by +1.99% (0.1055 -> 0.1076 kW) because onsite pyranometers outperformed 11 km gridded weather; therefore, the simpler 10-feature baseline was retained."
    )

    _add_styled_table(
        doc,
        "Table 3: Phase I Utility-Scale Chronological Benchmark Results (n_val = 15,896; n_test = 16,236)",
        ["Model", "Val MAE (kW)", "Test MAE (kW)", "Test RMSE (kW)", "Test R²", "Test WAPE", "Selection"],
        [
            ["Dummy (Mean Baseline)", "0.3548", "0.2901", "0.3401", "-0.0614", "67.83%", "Reference"],
            ["Linear Irradiance (OLS)", "0.1490", "0.1085", "0.1782", "0.7089", "25.37%", "Statistical Baseline"],
            ["Ridge Regression (10 feat)", "0.1481", "0.1120", "0.1814", "0.6982", "26.18%", "Linear ML"],
            ["HistGradientBoosting", "0.1092", "0.0699", "0.1646", "0.7515", "16.35%", "Runner-Up (Val)"],
            ["Random Forest (Selected)", "0.1055", "0.0704", "0.1704", "0.7337", "16.46%", "Selected (Lowest Val MAE)"],
        ],
        col_widths=[1.45, 0.72, 0.74, 0.78, 0.62, 0.65, 0.94],
        font_size=8.8,
    )

    _add_figure(
        doc,
        FIGURES_DIR / "diagnostics_model_comparison.png",
        "Figure 2: Phase I Utility-Scale Model Comparison Across Chronological Validation and Held-Out Test Partitions.",
        width_inches=5.45,
    )

    _add_body(
        doc,
        "Plant-level diagnostics explain the overall R² of 0.7337: Plant 1 tracked weather expectations closely (Test MAE = 0.0299 kW, R² = 0.9630, WAPE = 5.94%), whereas Plant 2 exhibited lower fit (MAE = 0.1096 kW, R² = 0.3812) due to frequent midday near-zero inverter dropouts under high irradiance (27.87% of high-sun intervals). "
        "As reported in Table 4, the combined dual-baseline detector with 45-minute persistence isolated 89.44 kWh of sustained candidate shortfall across 158.75 inverter alert-hours (92.6% concentrated at Plant 2) while filtering 47.58 kWh of non-persistent transient residuals. "
        "Because no verified physical maintenance fault tickets exist in the SCADA dataset, these figures represent candidate underperformance estimates—not confirmed hardware failures or guaranteed recoverable energy. "
        "On a controlled 240-event synthetic benchmark, the combined detector suppressed 96/96 (100%) brief (< 45 min) power drops and detected 125/144 (86.8%) sustained (>= 45 min) synthetic reductions, while an audited heuristic subset of 66 broad low-output inverter-intervals (3 Plant 2 timestamps x 22 inverters) confirmed that peer comparison alone flagged 0/66 whereas ML residuals detected 63/66 instantaneously (11/66 ML-only and 15/66 combined after persistence filtering)."
    )

    _add_styled_table(
        doc,
        "Table 4: Phase I Candidate Underperformance Accounting and Detector Component Ablation",
        ["Detector Configuration", "Alert-Hours", "Persistent Candidate Shortfall", "Broad Low-Output (of 66)", "Synthetic <45m Suppressed", "Synthetic >=45m Detected"],
        [
            ["Config A: ML Residual + Persistence", "121.75 h", "77.68 kWh", "11 / 66 (63 pre-pers)", "96 / 96 (100%)", "75 / 144 (52.1%)"],
            ["Config B: Peer Cohort + Persistence", "146.75 h", "83.48 kWh", "0 / 66 (0 pre-pers)", "96 / 96 (100%)", "125 / 144 (86.8%)"],
            ["Config C: Combined ML + Peer + Pers.", "158.75 h", "89.44 kWh (+47.58 transient filtered)", "15 / 66 (63 pre-pers)", "96 / 96 (100%)", "125 / 144 (86.8%)"],
        ],
        col_widths=[1.45, 0.72, 1.18, 0.90, 0.80, 0.85],
        font_size=8.6,
    )

    _add_figure(
        doc,
        FIGURES_DIR / "detector_ablation.png",
        "Figure 3: Phase I Detector Component Ablation (Historical Candidate Shortfall and Controlled Synthetic Sensitivity).",
        width_inches=5.45,
    )

    _add_subheading(doc, "5.2 Residential Historical ERA5 Modeling and Cross-Plant Evaluation")
    _add_body(
        doc,
        "Across May–October 2026, the three Lucknow rooftops produced 7,728 kWh of trusted energy across 533 audited plant-days: 483 normal operating days (90.6%), 34 data-quality or communication-gap days (predominantly HOME_003's 254 daytime logging gaps), 11 insufficient-evidence days, 5 weather-consistent low-generation days (including the simultaneous Sept 25–26 monsoon collapse under 135–154 mm rain shown in Figure 4), and 0 unexplained dry-sky full underperformance days. "
        "Table 5 presents the October held-out ERA5 expected-generation benchmarks. On HOME_001 and HOME_002, validation-selected weather ML models reduced hourly MAE by 22.8% and 35.1% over a time-of-day baseline. "
        "On HOME_003, validation-selected HistGradientBoosting achieved Test MAE = 0.2792 kWh (R² = 0.7493, -7.7% vs. baseline); simpler Ridge regression scored a lower October test MAE of 0.2188 kWh, likely reflecting smaller gap-free training coverage, shared grid approximation, and seasonal shift—however, selection was strictly locked to September validation to avoid test-set leakage."
    )

    _add_styled_table(
        doc,
        "Table 5: Residential Historical ERA5 Expected-Generation Benchmarks (October 2026 Held-Out Test)",
        ["Installation", "Val-Selected Model", "Oct Test MAE", "Oct Test R²", "MAE vs Time-of-Day", "Honest Audit Note"],
        [
            ["HOME_001 (5 kWp)", "HistGradientBoosting", "0.3175 kWh", "0.8516", "-22.8%", "23 daytime gaps; strong ERA5 tracking"],
            ["HOME_002 (3 kWp)", "Ridge Regression", "0.1972 kWh", "0.8439", "-35.1%", "16 daytime gaps; linear model won validation"],
            ["HOME_003 (3 kWp)", "HistGradientBoosting", "0.2792 kWh", "0.7493", "-7.7%", "Alt. Ridge Oct MAE = 0.2188 kWh (not selected on test); 254 gaps"],
        ],
        col_widths=[0.98, 1.12, 0.76, 0.65, 0.85, 1.54],
        font_size=8.8,
    )

    _add_figure(
        doc,
        FIGURES_DIR / "residential_daily_generation_vs_weather.png",
        "Figure 4: Three-Plant Lucknow Residential Daily Specific Yield (kWh/kWp) Aligned with Shared ERA5 Weather (May–October 2026).",
        width_inches=5.45,
    )

    _add_body(
        doc,
        "In Leave-One-Plant-Out (LOPO) cross-plant testing (excluding plant_id and training strictly on the other two homes), unseen-home ERA5 models achieved R² = 0.8821 (HOME_003), 0.8838 (HOME_002), and 0.8917 (HOME_001), while cross-site day-ahead ECMWF LOPO achieved R² = 0.815–0.868. "
        "Because only three installations in a single city (Lucknow) were evaluated, these results serve strictly as preliminary local transfer evidence rather than proof of nationwide or multi-climate generalization."
    )

    _add_subheading(doc, "5.3 Historical Day-Ahead ECMWF IFS vs. Matched ERA5 Parity")
    _add_body(
        doc,
        "Table 6 compares the archived lag-enabled ECMWF IFS HRES day-ahead models against an identically aligned (:30 IST bucket, identical October hours and clean days) ERA5 reanalysis reference. "
        "Across all three homes, genuine day-ahead ECMWF IFS forecasts incurred +5.5% to +31.4% higher hourly MAE than matched retrospective ERA5. "
        "This outcome is physically expected and scientifically important: ERA5 benefits from hindsight weather reconstruction after cloud systems have already passed, whereas ECMWF IFS must predict cloud timing 13 to 36 hours in advance. "
        "Despite higher error than hindsight reanalysis, day-ahead forecasting delivers practical operational lead time that retrospective data can never provide."
    )

    _add_styled_table(
        doc,
        "Table 6: Historical Day-Ahead ECMWF IFS vs. Identical-Interval Matched ERA5 Reference (October 2026)",
        ["Installation", "Identical Oct Test Obs", "ECMWF IFS Model (With Lags)", "ECMWF Oct hMAE / R²", "Matched ERA5 hMAE / R²", "Forecast vs. Hindsight Gap"],
        [
            ["HOME_001 (5 kWp)", "339 h / 27 clean d", "Ridge Regression", "0.3853 kWh / 0.8048", "0.3653 kWh / 0.8257", "+5.5% higher MAE"],
            ["HOME_002 (3 kWp)", "360 h / 29 clean d", "Ridge Regression", "0.2156 kWh / 0.8222", "0.1727 kWh / 0.8759", "+24.8% higher MAE"],
            ["HOME_003 (3 kWp)", "285 h / 5 clean d", "Random Forest", "0.2813 kWh / 0.7593", "0.2140 kWh / 0.8561", "+31.4% higher MAE"],
        ],
        col_widths=[0.95, 0.95, 1.05, 1.00, 1.00, 0.95],
        font_size=8.6,
    )

    _add_figure(
        doc,
        FIGURES_DIR / "day_ahead_forecast_benchmark.png",
        "Figure 5: Day-Ahead Four-Model Benchmark and Operational ECMWF IFS Forecast vs. Matched ERA5 Reference.",
        width_inches=5.45,
    )

    _add_subheading(doc, "5.4 Separate Operational No-Lag Models and December 1 Live Demonstration")
    _add_body(
        doc,
        "Because live inverter telemetry is not currently connected, operational next-day forecasting uses a separately persisted No-Lag model configuration (`models/live_nolag/`, 22 features, zero lags) trained and selected under identical May–August / September rules without touching the lag-enabled production artifacts. "
        "As verified in Table 7, all three homes selected Random Forest on September validation and reproduced audited October test benchmarks bit-for-bit, actually achieving slightly lower hourly MAE on HOME_001 and HOME_002 than the lag-enabled models during the monsoon-to-autumn transition."
    )

    _add_styled_table(
        doc,
        "Table 7: Separate Operational No-Lag Random Forest Held-Out Test Benchmarks (October 2026)",
        ["Installation", "Val-Selected Estimator", "Train / Val / Test Hours", "Oct Hourly MAE", "Oct Test R²", "Oct Daily MAE", "Sept->Oct 80% Cov (Ref)"],
        [
            ["HOME_001 (5 kWp)", "Random Forest (No-Lag)", "1,660 / 379 / 339", "0.3677 kWh", "0.8080", "3.503 kWh", "88.9% (13.40 kWh w)"],
            ["HOME_002 (3 kWp)", "Random Forest (No-Lag)", "1,682 / 371 / 360", "0.1881 kWh", "0.8400", "1.397 kWh", "96.5% (8.41 kWh w)"],
            ["HOME_003 (3 kWp)", "Random Forest (No-Lag)", "1,282 / 282 / 285", "0.2806 kWh", "0.7628", "3.384 kWh", "100.0% (11.92 kWh w)"],
        ],
        col_widths=[0.95, 1.05, 0.90, 0.72, 0.62, 0.74, 0.92],
        font_size=8.6,
    )

    _add_body(
        doc,
        "To validate real operational execution end-to-end, a live Open-Meteo Single Runs API smoke test was executed on November 30, 2026 at 23:55 IST targeting December 1, 2026 using run 2026-11-30T06:00:00Z (leads 13.0–36.0 h; forecast weather: 3.77 kWh/m², 1.1% cloud cover, 13.5–23.7 °C, 0.0 mm rain). "
        "Table 8 and Figure 6 present the resulting ML model predictions. These values are explicitly documented as live weather API model predictions issued the previous day—not independently confirmed actual recorded electricity generation. "
        "A second live test immediately after midnight IST on December 1 targeting December 2 (run 2026-12-01T06:00:00Z, not yet initialized) cleanly returned RUN_NOT_YET_AVAILABLE without fabricating outputs. "
        "Because December lies outside the May–October evaluated season, live predictions display an experimental notice and withhold calibrated winter uncertainty bands."
    )

    _add_styled_table(
        doc,
        "Table 8: Verified December 1, 2026 Live ECMWF IFS HRES Forecast Smoke-Test Output (Model Predictions Only)",
        ["Installation", "Installed DC", "Predicted Full-Day Energy", "Peak Hour (IST)", "Peak Hourly Prediction", "Model & Weather Run"],
        [
            ["HOME_001", "5 kWp", "13.09 kWh", "12:30 IST", "2.305 kWh", "No-Lag RF · 2026-11-30T06:00Z"],
            ["HOME_002", "3 kWp", "8.23 kWh", "12:30 IST", "1.369 kWh", "No-Lag RF · 2026-11-30T06:00Z"],
            ["HOME_003", "3 kWp", "7.76 kWh", "12:30 IST", "1.268 kWh", "No-Lag RF · 2026-11-30T06:00Z"],
            ["Cohort Sum (3 Homes)", "11 kWp", "29.07 kWh", "12:30 IST", "4.942 kWh", "Exact Sum of 3 Residential Models"],
        ],
        col_widths=[1.15, 0.65, 1.05, 0.78, 0.92, 1.35],
        font_size=8.8,
    )

    _add_figure(
        doc,
        FIGURES_DIR / "live_dec1_2026_forecast.png",
        "Figure 6: Verified December 1, 2026 Live ECMWF IFS HRES Forecast Smoke-Test Record (Model Predictions Issued Nov 30; Not Recorded Actual Output).",
        width_inches=5.55,
    )

    _add_subheading(doc, "5.5 Consolidated Machine Learning Value Summary")
    _add_body(
        doc,
        "Figure 7 synthesizes empirical performance across all three modeling tiers evaluated in this project. "
        "Across utility-scale inverters, Random Forest reduced error by 35.1% versus a univariate linear irradiance baseline and 75.7% versus a mean baseline while catching plant-wide drops that peer comparison missed (0/66 vs. 63/66 pre-persistence ML residuals). "
        "Across residential rooftops, weather-conditioned models reduced October MAE by 22.8%–35.1% over time-of-day baselines on HOME_001 and HOME_002, and ECMWF IFS weather inputs reduced day-ahead forecast error by 26.3%–50.6% over solar geometry alone. "
        "At the same time, preserving validation-locked selections on HOME_003 and reporting the +5.5% to +31.4% gap between day-ahead forecasts and retrospective ERA5 demonstrates disciplined, non-cherry-picked statistical evaluation."
    )

    _add_figure(
        doc,
        FIGURES_DIR / "ml_value_baseline_comparison.png",
        "Figure 7: Consolidated Empirical Machine Learning Value Comparison Across Utility-Scale, Residential ERA5, and Day-Ahead Tiers.",
        width_inches=5.55,
    )

    # =========================================================================
    # 6. CONCLUSION
    # =========================================================================
    _add_chapter_heading(doc, "6. CONCLUSION", page_break_before=True)
    _add_body(
        doc,
        "Adaptive Solar Performance & Loss Intelligence demonstrates how statistical machine learning, disciplined data auditing, and physical weather context combine into a transparent operational platform for utility-scale solar fleets and residential rooftops. "
        "Across 44 utility inverters, fixing a raw Watts-versus-kilowatts unit discrepancy, enforcing timestamp-grouped chronological splits, and applying Random Forest regression cut held-out Test MAE by 35.1% versus a linear irradiance baseline (0.1085 to 0.0704 kW). "
        "Pairing ML residuals with calibrated peer-inverter comparison and 45-minute persistence filtering isolated 89.44 kWh of sustained candidate shortfall while suppressing 47.58 kWh of transient cloud noise."
    )
    _add_body(
        doc,
        "On the residential track, aligning three Lucknow rooftops with ERA5 reanalysis proved that severe collapses such as the September 25–26 monsoon storm were weather-consistent rather than hardware faults, while separating 254 daytime communication gaps on HOME_003 from physical underperformance. "
        "Extending the platform with Open-Meteo's Single Runs API for ECMWF IFS HRES and separately persisted no-lag Random Forest models enabled real operational next-day forecasting—verified by the December 1, 2026 live smoke test (29.07 kWh cohort sum) and honest RUN_NOT_YET_AVAILABLE handling for unpublished runs—all inside a five-page Streamlit application backed by 106 passing pytest checks."
    )
    _add_body(
        doc,
        "Equally important are the system's honest boundaries. Simpler linear models (Ridge) occasionally outperformed tree ensembles under seasonal transitions, and retrospective ERA5 remained 5.5% to 31.4% more accurate than day-ahead ECMWF forecasts—reflecting the unavoidable cost of real-time weather lead time while confirming day-ahead operational value. "
        "Without ground-truth maintenance logs, the system reports candidate anomalies rather than confirmed hardware failures; three Lucknow homes over six months do not prove nationwide generalization; and winter live forecasts remain experimental without validated uncertainty bands. "
        "Priority future work includes connecting authenticated live inverter telemetry, collecting a full 12-month multi-climate dataset, benchmarking against physical PVLib models, and calibrating adaptive seasonal uncertainty intervals."
    )
    _add_body(
        doc,
        "Academic Review Note: This report is provided as an editable project draft grounded strictly in verified repository experiments and automated tests for student review, personalization, and adherence to Bennett University academic integrity policy.",
        space_after_pt=6,
    )

    # =========================================================================
    # 7. REFERENCES
    # =========================================================================
    _add_chapter_heading(doc, "7. REFERENCES", page_break_before=True)
    refs = [
        "[1] Breiman, L. (2001). Random Forests. Machine Learning, 45(1), 5–32. DOI: 10.1023/A:1010933404324.",
        "[2] Hersbach, H., Bell, B., Berrisford, P., Hirahara, S., Horányi, A., Muñoz-Sabater, J., et al. (2020). The ERA5 global reanalysis. Quarterly Journal of the Royal Meteorological Society, 146(730), 1999–2049. DOI: 10.1002/qj.3803.",
        "[3] Open-Meteo. Single Runs API Documentation (ECMWF IFS HRES Individual Model Runs). Available at: https://open-meteo.com/en/docs/single-runs-api",
        "[4] Open-Meteo. Historical Weather API Documentation (ERA5 Reanalysis). Available at: https://open-meteo.com/en/docs/historical-weather-api",
        "[5] Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., et al. (2011). Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research, 12, 2825–2830. Official Documentation: https://scikit-learn.org/stable/",
        "[6] Streamlit Inc. Streamlit Official Documentation. Available at: https://docs.streamlit.io/",
        "[7] McKinney, W. (2010). Data Structures for Statistical Computing in Python (pandas). Proceedings of the 9th Python in Science Conference (SciPy), 56–61.",
        "[8] Clean Energy (Oxford Academic, 2026). Peer-reviewed hardware specification study documenting Plant 4135001 and Plant 4136001 (Growatt MIC 1500TL-X 1.5 kW inverters and 176 Trina Solar 320 W modules). DOI: 10.1093/ce/zkae050.",
        "[9] Kannal, A. (2020). Solar Power Generation Data (Plant 1 & Plant 2 SCADA Generation and Weather Sensor Datasets). Kaggle. Available at: https://www.kaggle.com/datasets/anikannal/solar-power-generation-data",
    ]
    for rtxt in refs:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.left_indent = Inches(0.35)
        p.paragraph_format.first_line_indent = Inches(-0.35)
        p.paragraph_format.line_spacing = 1.5
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(10)
        rr = p.add_run(rtxt)
        _set_run_font(rr, size_pt=11.5)

    OUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUT_DOCX))
    print(f"[OK] Saved formal Word report (Abstract = {abs_words} words): {OUT_DOCX}")
    return OUT_DOCX


def _docx_to_faithful_html(docx_path: Path) -> str:
    """
    Converts the generated .docx into a print-faithful A4 HTML representation
    preserving exact Times New Roman typography, 12pt body, 16pt chapter headings,
    1.5 line spacing, 25mm/38mm binding margins, page breaks, tables, and embedded images.
    """
    import base64
    import html as html_lib
    from docx.document import Document as _Doc
    from docx.oxml.table import CT_Tbl
    from docx.oxml.text.paragraph import CT_P
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    doc = Document(str(docx_path))

    def _iter_blocks(parent):
        for child in parent.element.body.iterchildren():
            if isinstance(child, CT_P):
                yield Paragraph(child, parent)
            elif isinstance(child, CT_Tbl):
                yield Table(child, parent)

    # Map relationship IDs to base64 data URIs for embedded images
    rid_to_b64: Dict[str, str] = {}
    for rid, rel in doc.part.rels.items():
        if "image" in rel.reltype:
            blob = rel.target_part.blob
            ext = Path(rel.target_ref).suffix.lstrip(".").lower() or "png"
            mime = "image/jpeg" if ext in ("jpg", "jpeg") else f"image/{ext}"
            rid_to_b64[rid] = f"data:{mime};base64,{base64.b64encode(blob).decode('ascii')}"

    parts: List[str] = []
    for blk in _iter_blocks(doc):
        if isinstance(blk, Paragraph):
            # Check for explicit page break inside paragraph runs
            p_xml = blk._p.xml
            has_br = 'w:type="page"' in p_xml
            if has_br and not blk.text.strip() and "a:blip" not in p_xml:
                parts.append('<div class="page-break"></div>')
                continue

            # Check for embedded image
            if "a:blip" in p_xml:
                import re
                m_rid = re.search(r'r:embed="(rId\d+)"', p_xml)
                if m_rid and m_rid.group(1) in rid_to_b64:
                    parts.append(
                        f'<div class="fig-wrap"><img src="{rid_to_b64[m_rid.group(1)]}" /></div>'
                    )
                    continue

            align_map = {
                WD_ALIGN_PARAGRAPH.CENTER: "center",
                WD_ALIGN_PARAGRAPH.RIGHT: "right",
                WD_ALIGN_PARAGRAPH.JUSTIFY: "justify",
            }
            al = align_map.get(blk.alignment, "left")
            style_name = blk.style.name if blk.style else "Normal"
            sb = blk.paragraph_format.space_before.pt if blk.paragraph_format.space_before else 0
            sa = blk.paragraph_format.space_after.pt if blk.paragraph_format.space_after else 10
            li = blk.paragraph_format.left_indent.inches if blk.paragraph_format.left_indent else 0
            fi = blk.paragraph_format.first_line_indent.inches if blk.paragraph_format.first_line_indent else 0

            run_html = []
            for r in blk.runs:
                txt = html_lib.escape(r.text)
                if not txt:
                    continue
                fs = f"{r.font.size.pt:.1f}pt" if r.font.size else "12pt"
                fw = "700" if r.bold else "400"
                fst = "italic" if r.italic else "normal"
                col = f"#{r.font.color.rgb}" if (r.font.color and r.font.color.rgb) else "#000000"
                run_html.append(f'<span style="font-size:{fs};font-weight:{fw};font-style:{fst};color:{col};">{txt}</span>')
            inner = "".join(run_html) or "&nbsp;"

            if style_name == "Heading 1":
                parts.append(f'<h1 style="text-align:{al};margin-top:{sb}pt;margin-bottom:{sa}pt;">{inner}</h1>')
            elif style_name == "Heading 2":
                parts.append(f'<h2 style="text-align:{al};margin-top:{sb}pt;margin-bottom:{sa}pt;">{inner}</h2>')
            else:
                parts.append(
                    f'<p style="text-align:{al};margin-top:{sb}pt;margin-bottom:{sa}pt;'
                    f'margin-left:{li:.2f}in;text-indent:{fi:.2f}in;">{inner}</p>'
                )
        else:
            # Table
            t_rows = []
            for r_idx, row in enumerate(blk.rows):
                tag = "th" if r_idx == 0 else "td"
                cells = []
                for cell in row.cells:
                    c_txt = html_lib.escape(cell.text.strip()).replace("\n", "<br/>")
                    cells.append(f"<{tag}>{c_txt}</{tag}>")
                t_rows.append(f"<tr>{''.join(cells)}</tr>")
            parts.append(f'<table><thead>{t_rows[0]}</thead><tbody>{"".join(t_rows[1:])}</tbody></table>')

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
@page {{
    size: A4;
    margin: 25mm 25mm 25mm 38mm;
    @bottom-center {{
        content: "Page " counter(page) " of " counter(pages);
        font-family: "Times New Roman", Times, serif;
        font-size: 10.5pt;
        color: #444444;
    }}
}}
@page :first {{
    @bottom-center {{ content: ""; }}
}}
body {{
    font-family: "Times New Roman", Times, serif;
    font-size: 12pt;
    line-height: 1.5;
    color: #000000;
    margin: 0;
    padding: 0;
}}
h1 {{
    font-size: 16pt;
    font-weight: 700;
    color: #0f172a;
    page-break-after: avoid;
    break-after: avoid;
    border-bottom: 1px solid #cbd5e1;
    padding-bottom: 4pt;
}}
h2 {{
    font-size: 13pt;
    font-weight: 700;
    color: #0f172a;
    page-break-after: avoid;
    break-after: avoid;
}}
p {{
    margin-top: 0;
    line-height: 1.5;
}}
.page-break {{
    page-break-before: always;
    break-before: page;
    height: 0;
}}
.fig-wrap {{
    text-align: center;
    margin: 5pt 0 2pt 0;
    page-break-inside: avoid;
    break-inside: avoid;
}}
.fig-wrap img {{
    max-width: 92%;
    max-height: 66mm;
    height: auto;
    border: 0.5pt solid #e2e8f0;
}}
table {{
    width: 100%;
    border-collapse: collapse;
    margin: 4pt 0 9pt 0;
    font-size: 9.0pt;
    line-height: 1.2;
    page-break-inside: auto;
}}
thead {{ display: table-header-group; }}
tr {{ page-break-inside: avoid; break-inside: avoid; }}
th {{
    background: #1e293b;
    color: #ffffff;
    font-weight: 700;
    text-align: left;
    padding: 3.5pt 5pt;
    border: 0.6pt solid #334155;
}}
td {{
    padding: 3pt 5pt;
    border: 0.5pt solid #cbd5e1;
    vertical-align: top;
}}
tbody tr:nth-child(even) td {{
    background: #f8fafc;
}}
</style>
</head>
<body>
{"".join(parts)}
</body>
</html>"""


def export_docx_to_pdf_via_chrome(docx_path: Path, pdf_path: Path) -> int:
    """Exports the faithful HTML rendering of docx_path to PDF via headless Chrome and returns page count."""
    import subprocess
    import tempfile
    import pymupdf

    html_str = _docx_to_faithful_html(docx_path)
    chrome_exe = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
    with tempfile.TemporaryDirectory() as tdir:
        html_file = Path(tdir) / "report.html"
        html_file.write_text(html_str, encoding="utf-8")
        cmd = [
            chrome_exe,
            "--headless=new",
            "--disable-gpu",
            "--no-first-run",
            f"--print-to-pdf={pdf_path}",
            "--no-pdf-header-footer",
            html_file.as_uri(),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if res.returncode != 0 or not pdf_path.exists():
            raise RuntimeError(f"Chrome PDF export failed: {res.stderr[:300]}")

    doc = pymupdf.open(str(pdf_path))
    n_pages = len(doc)
    doc.close()
    return n_pages


def build_and_sync_report_with_pdf() -> Tuple[Path, Path, int]:
    """Two-pass generation: renders PDF, reads exact chapter/figure/table page numbers, rebuilds .docx + .pdf."""
    import pymupdf

    out_pdf = REPORTS_DIR / "Adaptive_Solar_Performance_Loss_Intelligence_Project_Report.pdf"
    # Pass 1
    build_report()
    export_docx_to_pdf_via_chrome(OUT_DOCX, out_pdf)

    # Extract exact page numbers from Pass 1 PDF
    pdf_doc = pymupdf.open(str(out_pdf))
    toc_pages: Dict[str, str] = {}
    fig_pages: Dict[str, str] = {}
    tbl_pages: Dict[str, str] = {}

    toc_keys = [
        "LIST OF FIGURES", "LIST OF TABLES", "1. ABSTRACT", "2. BACKGROUND",
        "2.1", "2.2", "2.3", "3. SOFTWARE / HARDWARE USED", "4. METHODOLOGY",
        "4.1", "4.2", "4.3", "5. EXPERIMENTAL RESULTS", "5.1", "5.2", "5.3", "5.4", "5.5",
        "6. CONCLUSION", "7. REFERENCES",
    ]
    for pno, page in enumerate(pdf_doc, 1):
        txt = page.get_text()
        if pno >= 3:
            for k in toc_keys:
                needle = f"{k} " if k[0].isdigit() and "." in k and len(k) == 3 else k
                if k not in toc_pages and needle in txt:
                    toc_pages[k] = str(pno)
        for i in range(1, 8):
            fk = f"Figure {i}"
            if fk not in fig_pages and f"{fk}:" in txt:
                fig_pages[fk] = str(pno)
        for i in range(1, 9):
            tk = f"Table {i}"
            if tk not in tbl_pages and f"{tk}:" in txt:
                tbl_pages[tk] = str(pno)
    pdf_doc.close()

    # Pass 2 with exact synchronized page numbers
    build_report(toc_pages=toc_pages, fig_pages=fig_pages, tbl_pages=tbl_pages)
    n_pages = export_docx_to_pdf_via_chrome(OUT_DOCX, out_pdf)
    print(f"[OK] Exported synchronized PDF ({n_pages} pages): {out_pdf}")
    print(f"     TOC pages: {toc_pages}")
    print(f"     Figure pages: {fig_pages}")
    print(f"     Table pages: {tbl_pages}")
    assert 15 <= n_pages <= 20, f"Report page count {n_pages} outside required 15-20 range!"
    return OUT_DOCX, out_pdf, n_pages


if __name__ == "__main__":
    build_and_sync_report_with_pdf()
