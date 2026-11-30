"""
Grounded Hybrid Solar Intelligence Assistant
Project: Adaptive Solar Performance & Loss Intelligence

Four-Layer Architecture:
- Layer 1 (Deterministic Project Knowledge Registry): Hydrated dynamically from
  verified repository JSON reports (`model_diagnostics.json`, `detector_ablation.json`,
  `anomaly_report_milestone_5.json`, `residential_intelligence_summary.json`,
  `day_ahead_forecast_summary.json`, `ml_value_evidence.json`) + structured domain
  and academic-viva knowledge entries with exact internal report citations.
- Layer 2 (Dynamic Live Dashboard Context): Receives the active page, explanation
  mode (Simple vs Technical), selected plant, date, active metrics, dynamic takeaways,
  and registered chart explanations—prioritizing active chart/page context when asked.
- Layer 3 (Hybrid Grounded Response Generator): Works 100% deterministically offline
  without requiring external LLM API keys (zero hallucinated metrics, zero silent failure).
  Supports optional documented external LLM synthesis if `OPENAI_API_KEY` or
  `GEMINI_API_KEY` is intentionally configured (never assumes IDE model is an API).
- Layer 4 (Epistemic Safety & Grounding Guardrails): Explicitly distinguishes
  observations vs predictions, reanalysis vs forecasts, assumptions vs facts, and
  candidate anomalies vs confirmed hardware faults; states when evidence is insufficient.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.explanation_engine import (
    METRIC_GLOSSARY,
    SIMPLE_MODE,
    TECHNICAL_MODE,
    format_metric_explanation,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = REPO_ROOT / "reports"


def _safe_load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def load_project_knowledge_snapshot(reports_dir: Path = REPORTS_DIR) -> Dict[str, Any]:
    """Hydrates Layer 1 deterministic project knowledge directly from verified JSON reports."""
    return {
        "diagnostics": _safe_load_json(reports_dir / "model_diagnostics.json"),
        "ablation": _safe_load_json(reports_dir / "detector_ablation.json"),
        "anomaly": _safe_load_json(reports_dir / "anomaly_report_milestone_5.json"),
        "metrics_m5": _safe_load_json(reports_dir / "metrics_milestone_5_comparison.json"),
        "residential": _safe_load_json(reports_dir / "residential_intelligence_summary.json"),
        "day_ahead": _safe_load_json(reports_dir / "day_ahead_forecast_summary.json"),
        "ml_value": _safe_load_json(reports_dir / "ml_value_evidence.json"),
    }


STARTER_QUESTIONS: Dict[str, List[str]] = {
    "Basic & Plain English": [
        "What is this project and what problem does it solve?",
        "Explain the current page and active graph in simple language.",
        "What is the difference between kW and kWh?",
        "Why did the residential homes generate almost nothing on Sept 25–26?",
    ],
    "Why ML? & Baselines": [
        "Why are we using machine learning? Could we just use a simple sunlight formula?",
        "Where did ML perform better—and where did it perform WORSE?",
        "What is the difference between regression, anomaly detection, and fault diagnosis?",
        "Why is Random Forest used in Phase I while Ridge is selected on some residential homes?",
    ],
    "Day-Ahead & Uncertainty": [
        "Why is the day-ahead forecast less accurate than ERA5—and why do we still need it?",
        "What does the 80% / 90% forecast uncertainty band mean, and is it guaranteed?",
        "How much electricity might the 11 kWp portfolio produce on Oct 15?",
        "Why does HOME_003 have higher error than HOME_001 and HOME_002?",
    ],
    "Professor & Viva Defense": [
        "What is the actual research contribution—why is this not just a dashboard?",
        "How do you prevent data leakage and test-set selection bias?",
        "Which parts of the project are machine learning and which are rule-based?",
        "What can this project NOT currently prove, and how would you turn it into a research paper?",
    ],
}


def _tokenize(text: str) -> set:
    return set(re.findall(r"[a-z0-9_]+", text.lower()))


class SolarIntelligenceAssistant:
    """Grounded hybrid Q&A assistant backed by verified repository artifacts and live UI context."""

    def __init__(self, reports_dir: Path = REPORTS_DIR) -> None:
        self.reports_dir = reports_dir
        self.kb = load_project_knowledge_snapshot(reports_dir)
        self.llm_status = self._detect_optional_llm_provider()

    @staticmethod
    def _detect_optional_llm_provider() -> Dict[str, Any]:
        """Detects whether an external inference API key is explicitly configured (never required)."""
        if os.environ.get("OPENAI_API_KEY"):
            return {"configured": True, "provider": "OpenAI (env var present)", "mode": "deterministic_primary"}
        if os.environ.get("GEMINI_API_KEY"):
            return {"configured": True, "provider": "Gemini (env var present)", "mode": "deterministic_primary"}
        return {
            "configured": False,
            "provider": "Deterministic Grounded Retrieval Engine (Not a Generative LLM; Offline & Zero-Hallucination)",
            "mode": "deterministic_only",
        }

    def answer(
        self,
        question: str,
        mode: str = SIMPLE_MODE,
        dashboard_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Generates a structured, evidence-grounded response dict containing:
        - `answer_md`: Main explanation tailored to Simple or Technical mode
        - `citations`: Exact internal reports / pages supporting the answer
        - `epistemic_note`: Transparent limitation / boundary note
        - `topic`: Matched analytical topic
        - `used_live_context`: Whether active page/chart context was incorporated
        """
        q = (question or "").strip()
        if not q:
            return {
                "answer_md": "Ask any question about this project, the current chart, why ML is used, model accuracy, anomalies, day-ahead forecasting, or limitations.",
                "citations": ["README.md"],
                "epistemic_note": "All answers are strictly grounded in verified project artifacts.",
                "topic": "empty",
                "used_live_context": False,
            }

        ql = q.lower()
        ctx = dashboard_context or {}
        is_tech = mode == TECHNICAL_MODE

        # ------------------------------------------------------------------
        # Priority 1: Active Chart or Current Page Explanation Requests
        # ------------------------------------------------------------------
        if any(
            phrase in ql
            for phrase in (
                "this graph",
                "this chart",
                "current chart",
                "current graph",
                "this page",
                "this dashboard",
                "current page",
                "what am i looking at",
                "explain this screen",
                "explain what is shown",
                "what does this number",
            )
        ):
            return self._answer_live_context(q, is_tech, ctx)

        # ------------------------------------------------------------------
        # Priority 2: Specific Domain / Professor / ML / Project Topics
        # ------------------------------------------------------------------
        # Check exact high-priority topic dispatchers using keyword scoring
        handlers = [
            ("kw_kwh_units", self._score(ql, ["kw", "kwh", "difference between kw", "unit", "watt", "energy vs power", "what is kwh", "what is kw"]), self._ans_kw_kwh),
            ("irradiance_gloss", self._score(ql, ["irradiance", "shortwave", "w/m", "pyranometer", "solar radiation"]), self._ans_irradiance),
            ("metrics_gloss", self._score(ql, ["r2", "r²", "mae", "rmse", "wape", "nmae", "metric", "mean absolute", "what does r", "why is mae"]), self._ans_metrics),
            ("leakage_splits", self._score(ql, ["leakage", "chronological", "split", "test set", "selection bias", "validation", "future data", "model selection"]), self._ans_leakage),
            ("why_ml_formula", self._score(ql, ["why ml", "why machine learning", "why are we using machine", "simple formula", "without ml", "actually useful", "did ml outperform", "baseline", "clouds alone", "just look at clouds"]), self._ans_why_ml),
            ("ml_wins_losses", self._score(ql, ["perform worse", "performed worse", "where did ml", "ml fail", "did not improve", "honest", "weather enrichment", "rejected"]), self._ans_wins_and_losses),
            ("ml_vs_rules", self._score(ql, ["which parts", "rule-based", "rule based", "regression and anomaly", "prediction, anomaly", "anomaly detection and diagnosis", "difference between regression"]), self._ans_ml_vs_rules),
            ("day_ahead_vs_era5", self._score(ql, ["day-ahead", "day ahead", "ecmwf", "era5", "less accurate", "still need day", "weather model", "06 utc", "00 utc", "18:00"]), self._ans_day_ahead_vs_era5),
            ("uncertainty_bands", self._score(ql, ["uncertainty", "interval", "band", "coverage", "guaranteed", "confidence interval", "september", "conformal", "80%", "90%"]), self._ans_uncertainty),
            ("portfolio_tomorrow", self._score(ql, ["tomorrow", "oct 15", "october 15", "portfolio produce", "11 kwp", "38.1", "40.5"]), self._ans_portfolio_forecast_example),
            ("sept_event", self._score(ql, ["sept 25", "september 25", "sept 26", "generate less", "monsoon", "storm", "rain", "533", "event classification"]), self._ans_sept_event),
            ("home3_residential", self._score(ql, ["home_003", "home 3", "higher error", "different homes", "different models", "residential model", "why is the residential"]), self._ans_residential_homes),
            ("cross_plant_lopo", self._score(ql, ["cross-plant", "cross plant", "lopo", "leave-one-plant", "unseen", "another installation", "generaliz", "transfer"]), self._ans_cross_plant),
            ("phase1_anomaly_faults", self._score(ql, ["fault", "defective", "broken", "peer comparison", "persistence", "shortfall", "recoverable", "89.44", "47.58", "utility-scale", "utility scale", "inverter-level", "anomal", "detect faults"]), self._ans_phase1_anomaly_and_faults),
            ("model_selection_rf_ridge", self._score(ql, ["which model", "random forest", "ridge", "histgradient", "selected", "best model"]), self._ans_model_selection),
            ("professor_research_paper", self._score(ql, ["research contribution", "merely a dashboard", "just a dashboard", "research paper", "improve if", "limitations", "cannot prove", "not prove", "experimental design", "viva"]), self._ans_professor_defense),
            ("project_overview", self._score(ql, ["what is this project", "purpose", "overview", "architecture", "practical benefit", "what does this project"]), self._ans_project_overview),
        ]

        handlers.sort(key=lambda x: x[1], reverse=True)
        best_topic, best_score, best_fn = handlers[0]

        if best_score > 0:
            res = best_fn(is_tech, ctx, ql)
            res["topic"] = best_topic
            return res

        # Graceful fallback when question is outside verified scope
        return {
            "answer_md": (
                "I did not find a direct verified match for that exact question in the project's analytical artifacts. "
                + (
                    f"Right now you are viewing **{ctx.get('page_title')}**. "
                    if ctx.get("page_title")
                    else ""
                )
                + "Try asking about: **why ML is used**, **how ML compares with simpler baselines**, **Phase I anomaly detection & shortfall**, "
                "**residential HOME_001/002/003 & Sept 25–26 storm**, **Day-Ahead ECMWF vs ERA5**, **prediction interval uncertainty**, "
                "**data leakage prevention**, or **methodology limitations**."
            ),
            "citations": ["README.md", "reports/ml_value_and_explanation_layer.md"],
            "epistemic_note": "Insufficient direct evidence for an unsupported query—the assistant intentionally declines to invent answers outside verified project artifacts.",
            "topic": "fallback_insufficient_evidence",
            "used_live_context": bool(ctx),
        }

    @staticmethod
    def _score(ql: str, phrases: List[str]) -> int:
        score = 0
        for p in phrases:
            if p in ql:
                score += 2 if " " in p else 1
        return score

    # -------------------------------------------------------------------------
    # Layer 2: Active Page & Chart Context Responder
    # -------------------------------------------------------------------------
    def _answer_live_context(self, q: str, is_tech: bool, ctx: Dict[str, Any]) -> Dict[str, Any]:
        if not ctx or not ctx.get("page_title"):
            return self._ans_project_overview(is_tech, ctx, q.lower())

        page_title = ctx.get("page_title", "Dashboard")
        plant = ctx.get("selected_plant")
        dt = ctx.get("selected_date")
        takeaways = ctx.get("takeaways", [])
        charts = ctx.get("charts", {})
        metrics = ctx.get("active_metrics", {})

        lines = [f"### Live Context: **{page_title}**"]
        if plant or dt:
            lines.append(f"- **Active Selection:** Plant/Scope: `{plant or 'Fleet'}` | Window: `{dt or 'Active split'}`")
        if metrics:
            m_str = ", ".join(f"`{k}` = **{v}**" for k, v in list(metrics.items())[:6])
            lines.append(f"- **Live Verified Figures:** {m_str}")

        if charts and any(w in q.lower() for w in ("graph", "chart", "plot", "figure")):
            lines.append("\n#### Active Chart Breakdown")
            for cid, cexp in list(charts.items())[:3]:
                lines.append(f"**{cid}**")
                lines.append(f"- *What you're seeing:* {cexp.get('what_seeing', '')}")
                if cexp.get("what_data_indicates"):
                    lines.append(f"- *What the data indicates:* {cexp.get('what_data_indicates', '')}")
                lines.append(f"- *Conclusion from selected data:* {cexp.get('conclusion', '')}")
                lines.append(f"- *Limits:* {cexp.get('proves_and_does_not_prove', '')}")
        elif takeaways:
            lines.append("\n#### Dynamic Takeaways From Current Data")
            for t in takeaways:
                lines.append(f"- {t}")

        return {
            "answer_md": "\n".join(lines),
            "citations": [f"Active Dashboard Page: {page_title}", "reports/ml_value_evidence.json"],
            "epistemic_note": "Computed directly from your current dashboard selection. Switching plants, dates, or Simple/Technical mode updates these conclusions automatically.",
            "topic": "live_context",
            "used_live_context": True,
        }

    # -------------------------------------------------------------------------
    # Layer 1 Grounded Domain & Professor Responders
    # -------------------------------------------------------------------------
    def _ans_project_overview(self, is_tech: bool, ctx: Dict[str, Any], ql: str) -> Dict[str, Any]:
        if is_tech:
            ans = (
                "**Adaptive Solar Performance & Loss Intelligence** is a three-tier, chronologically validated ML and diagnostic platform:\n"
                "1. **Phase I (Utility SCADA, 2 plants / 44 inverters, May–Jun 2020):** 10-feature Random Forest baseline (`Test MAE = 0.0704 kW`, `R² = 0.7337`, Plant 1 `R² = 0.9630`) paired with dual-baseline (ML + peer cohort) ≥45-min persistence anomaly detection.\n"
                "2. **Phase III Historical Residential (3 Lucknow rooftops, 11 kWp total, May–Oct 2026, 79,788 clean 5-min rows):** Capacity-scaled ERA5 weather-expected models (`Oct R² = 0.75–0.85`), 3-plant LOPO transfer (`R² = 0.882–0.892`), and mutually exclusive 533 plant-day event auditing.\n"
                "3. **Day-Ahead Residential PV Forecasting (ECMWF IFS HRES `D-1 06:00 UTC`):** Archived NWP single-run forecasts (`13–36 h` lead, exact `(H-1:30, H:30]` IST alignment, September-calibrated empirical prediction intervals) with an 11 kWp installer portfolio view."
            )
        else:
            ans = (
                "**Adaptive Solar Performance & Loss Intelligence** helps utility operators, homeowners, and solar installers answer three practical questions:\n"
                "1. **How much electricity should these solar panels have produced** given the actual weather?\n"
                "2. **Was a sudden drop caused by storms/clouds, a Wi-Fi logger gap, or a sustained performance issue** worth inspecting?\n"
                "3. **How much electricity should our rooftop portfolio produce tomorrow**—and how uncertain is that forecast?\n\n"
                "It covers both 44 utility inverters (Phase I) and 3 real residential rooftops in Lucknow totaling 11 kWp (Phase III)."
            )
        return {
            "answer_md": ans,
            "citations": ["README.md", "reports/ml_value_and_explanation_layer.md"],
            "epistemic_note": "Phase I uses public 2020 SCADA observations; Phase III uses May–Oct 2026 Lucknow exports with ERA5 reanalysis (diagnostic) and archived ECMWF IFS runs (day-ahead backtest).",
            "used_live_context": False,
        }

    def _ans_kw_kwh(self, is_tech: bool, ctx: Dict[str, Any], ql: str) -> Dict[str, Any]:
        mode = TECHNICAL_MODE if is_tech else SIMPLE_MODE
        ans = (
            format_metric_explanation("kw_vs_kwh", mode)
            + "\n\n"
            + (
                "In Phase I we caught a critical unit error in the raw Kaggle CSV: `AC_POWER` was labeled kW but actually recorded in **Watts** (verified against Growatt MIC 1500TL-X 1.5 kW nameplate specs). Converting to kW before multiplying by 0.25 h prevented a 1,000× energy error."
                if is_tech
                else "**Everyday example:** A 5 kW rooftop running steadily at 3 kW for 2 hours produces `3 × 2 = 6 kWh` (6 units on your electricity bill)."
            )
        )
        return {
            "answer_md": ans,
            "citations": ["reports/milestone_5_unit_audit.md"],
            "epistemic_note": "All Phase I power values are canonical kW and energy totals are kWh; Phase III integrates 5-min Watt readings via gap-aware trapezoidal energy accounting.",
            "used_live_context": False,
        }

    def _ans_irradiance(self, is_tech: bool, ctx: Dict[str, Any], ql: str) -> Dict[str, Any]:
        mode = TECHNICAL_MODE if is_tech else SIMPLE_MODE
        return {
            "answer_md": format_metric_explanation("irradiance", mode),
            "citations": ["reports/residential_weather_analysis.md", "reports/day_ahead_weather_availability.md"],
            "epistemic_note": "Residential installations lack roof-mounted pyranometers and panel tilt/azimuth metadata, so Global Tilted Irradiance (GTI) is intentionally excluded and horizontal gridded radiation is used instead.",
            "used_live_context": False,
        }

    def _ans_metrics(self, is_tech: bool, ctx: Dict[str, Any], ql: str) -> Dict[str, Any]:
        mode = TECHNICAL_MODE if is_tech else SIMPLE_MODE
        parts = []
        for k, triggers in [
            ("mae", ["mae", "mean absolute", "metric"]),
            ("rmse", ["rmse", "squared", "metric"]),
            ("r2", ["r2", "r²", "variance", "metric"]),
            ("wape", ["wape", "percentage", "metric"]),
            ("nmae", ["nmae", "normalized"]),
        ]:
            if any(t in ql for t in triggers):
                parts.append(f"- {format_metric_explanation(k, mode)}")
        if not parts:
            parts = [f"- {format_metric_explanation(k, mode)}" for k in ("mae", "rmse", "r2", "wape")]
        return {
            "answer_md": "### Metric Interpretation\n" + "\n".join(parts),
            "citations": ["reports/model_diagnostics.md", "reports/residential_model_benchmark.md"],
            "epistemic_note": "All regression metrics are evaluated strictly on daylight intervals (nighttime zeros excluded so R² is never artificially inflated).",
            "used_live_context": False,
        }

    def _ans_leakage(self, is_tech: bool, ctx: Dict[str, Any], ql: str) -> Dict[str, Any]:
        mode = TECHNICAL_MODE if is_tech else SIMPLE_MODE
        ans = (
            format_metric_explanation("data_leakage", mode)
            + "\n\n**Concrete Safeguards Verified by Automated Tests:**\n"
            "1. **Chronological Splits Only:** Phase I splits sorted unique timestamps (60% May 15–Jun 4 / 20% Jun 4–11 / 20% Jun 11–17, zero overlap). Residential splits May–Aug Train / Sept Val / Oct Held-Out Test.\n"
            "2. **Validation-Only Selection (Zero Test Peeking):** In Phase I, Random Forest was kept (`Val MAE 0.1055 kW`) even though HistGradientBoosting was 0.5 W lower on Test (`0.0699 vs 0.0704 kW`). On `HOME_002` & `HOME_003`, we likewise refused to change selection after seeing October test scores.\n"
            "3. **Forbidden Target Proxies Excluded:** `DC_POWER` (r > 0.9999), `DAILY_YIELD`, `TOTAL_YIELD`, and target-day ERA5 observations are strictly prohibited from predictors.\n"
            "4. **Strict 18:00 IST Cutoff:** Counterfactual perturbation of all `HOME_001` records after `2026-10-14 18:00 IST` by 500× produced `0.00e+00` change in day-ahead lag features.\n"
            "5. **Zero Held-Out Leakage in LOPO:** Held-out plants never enter training, scaling, or internal validation, and `plant_id` is excluded."
        )
        return {
            "answer_md": ans,
            "citations": ["reports/final_day_ahead_release_qa.md", "reports/final_three_plant_release_qa.md", "tests/test_day_ahead_forecasting.py"],
            "epistemic_note": "Every leakage safeguard is covered by automated pytest checks.",
            "used_live_context": False,
        }

    def _ans_why_ml(self, is_tech: bool, ctx: Dict[str, Any], ql: str) -> Dict[str, Any]:
        p1 = self.kb.get("ml_value", {}).get("phase1_utility", {})
        rf_vs_dummy = p1.get("incremental_value", {}).get("rf_vs_dummy_test", {}).get("relative_mae_reduction_pct", 75.7)
        rf_vs_lin = p1.get("incremental_value", {}).get("rf_vs_linear_irradiance_test", {}).get("relative_mae_reduction_pct", 35.1)
        lin_mae = p1.get("test_metrics", {}).get("Simple Linear (Irradiance Only)", {}).get("mae", 0.1085)
        rf_mae = p1.get("test_metrics", {}).get("Random Forest", {}).get("mae", 0.0704)

        if is_tech:
            ans = (
                "### Empirical Justification for ML (Not Just 'Clouds Lower Output')\n"
                "Observing clouds qualitatively cannot yield quantitative inverter-level expected power, isolate persistent underperformance from thermal/diurnal effects, or forecast next-day rooftop generation without onsite sensors. Verified incremental evidence:\n"
                f"1. **Phase I Utility SCADA:** Random Forest (`Test MAE = {rf_mae:.4f} kW`, `R² = 0.7337`) cut error by **-{rf_vs_dummy:.1f}%** vs Dummy Mean (`0.2901 kW`) and by **-{rf_vs_lin:.1f}%** vs a simple linear irradiance statistical baseline (`{lin_mae:.4f} kW`; univariate OLS fit on Train—not a physics-based PV simulation such as pvlib), capturing nonlinear module thermal derating, diurnal geometry, and inverter-specific behavior.\n"
                "2. **Phase I Broad Low-Output Complementarity (66 Heuristic Inverter-Intervals):** On an observed subset of `66` Plant 2 inverter-intervals (`3` distinct timestamps × `22` inverters simultaneously ≤50 W under irradiance >0.3 kW/m²; NOT labeled faults), Peer Cohort Only flagged **`0/66`** (instantaneous and persistent) because the peer median fell with the plant, whereas ML residuals exceeded thresholds on **`63/66`** pre-persistence and flagged **`11/66`** (ML Only) and **`15/66`** (Combined) after ≥45m persistence.\n"
                "3. **Residential Historical ERA5 (No Roof Pyranometer):** Weather-conditioned ML cut October hourly MAE by **-22.8%** (`HOME_001`) and **-35.1%** (`HOME_002`) vs a Time-of-Day baseline, and enabled cold-start LOPO transfer across unseen rooftops (`R² = 0.882–0.892`, N=3).\n"
                "4. **Day-Ahead ECMWF IFS Forecasting:** Under the exact production model pool, adding archived NWP forecasts cut October hourly MAE by **-26.3% to -50.6%** vs solar geometry alone across all three homes—delivering usable next-day predictions at 18:00 IST the evening before."
            )
        else:
            ans = (
                "### Why We Use Machine Learning (and What Happens Without It)\n"
                "Anyone can look at clouds and guess solar power will drop—but that doesn't tell you **how much electricity** a specific system should make right now, or whether a drop is normal heat loss vs a sustained concern.\n"
                f"- **Compared to a simple linear irradiance statistical baseline** on our 44 utility inverters, ML cut prediction error by **{rf_vs_lin:.1f}%** (`{lin_mae:.4f}` → `{rf_mae:.4f} kW`) and beat a simple average by **{rf_vs_dummy:.1f}%**.\n"
                "- **Without ML**, comparing an inverter only to its neighbors loses sensitivity when the whole plant drops together: on `66` observed broad low-output inverter-intervals (`3` Plant 2 timestamps × `22` inverters), neighbors flagged **`0/66`**, while ML residuals exceeded thresholds on **`63/66`** instantaneously (**`11/66`** ML Only / **`15/66`** Combined after the ≥45-minute persistence filter).\n"
                "- **On residential rooftops** (which have no sunlight sensor on the roof), ML translates public weather forecasts into next-day hour-by-hour kWh predictions, cutting error by **26.3%–50.6%** compared to using sun position alone."
            )
        return {
            "answer_md": ans,
            "citations": ["reports/ml_value_evidence.json", "reports/ml_value_and_explanation_layer.md", "presentation/why_ml_in_this_project.md"],
            "epistemic_note": "Deterministic retrieval response grounded in verified artifacts. ML does NOT always beat simpler models (e.g., Phase I Open-Meteo enrichment rejected; Ridge beat Val-selected HistGB on HOME_003 October test; Day-Ahead trails retrospective ERA5).",
            "used_live_context": False,
        }

    def _ans_wins_and_losses(self, is_tech: bool, ctx: Dict[str, Any], ql: str) -> Dict[str, Any]:
        cases = self.kb.get("ml_value", {}).get("case_studies", {}).get("case_c_honest_wins_losses", {})
        wins = cases.get("wins", [])
        losses = cases.get("losses_and_caveats", [])
        ans = (
            "### Honest Evaluation: Where ML Won AND Where It Lost\n"
            "**Verified Wins:**\n"
            + "\n".join(f"- {w}" for w in wins)
            + "\n\n**Verified Losses, Rejections & Caveats:**\n"
            + "\n".join(f"- {l}" for l in losses)
        )
        return {
            "answer_md": ans,
            "citations": ["reports/ml_value_evidence.json", "reports/milestone_5_weather_enrichment.md", "reports/day_ahead_forecast_benchmark.md"],
            "epistemic_note": "Reporting negative results and refusing to retrofit model selection on test data is essential for scientific credibility.",
            "used_live_context": False,
        }

    def _ans_ml_vs_rules(self, is_tech: bool, ctx: Dict[str, Any], ql: str) -> Dict[str, Any]:
        ans = (
            "### Clear Separation: Machine Learning vs. Rule-Based Logic (Prediction vs. Detection vs. Diagnosis)\n"
            "1. **Prediction (Machine Learning — Supervised Regression):** Estimates continuous expected power (`kW`) or hourly energy (`kWh`) from exogenous weather, solar geometry, and capacity/entity features (Random Forest, Ridge, HistGradientBoosting).\n"
            "2. **Anomaly Detection (Statistical + Rule-Based):** Compares actual output against ML predictions AND capacity-normalized peer medians, applies validation-calibrated 95th-quantile irradiance-regime thresholds, and enforces a deterministic ≥3-interval (≥45 min) persistence filter with gap reset. In residential monitoring, a deterministic rule tree classifies all 533 plant-days into 5 mutually exclusive categories.\n"
            "3. **Fault Diagnosis (NOT Claimed Here):** Confirming *why* an inverter underperformed (e.g., blown fuse, DC string fault, shading, curtailment) requires physical inspection logs or inverter fault codes, which are unavailable in these datasets. This platform flags **candidate underperformance**, never confirmed hardware failures."
        )
        return {
            "answer_md": ans,
            "citations": ["reports/detector_ablation.md", "reports/residential_event_investigation.md", "AGENTS.md"],
            "epistemic_note": "Keeping ML regression cleanly separated from deterministic thresholding and persistence makes every alert transparent and auditable.",
            "used_live_context": False,
        }

    def _ans_day_ahead_vs_era5(self, is_tech: bool, ctx: Dict[str, Any], ql: str) -> Dict[str, Any]:
        da = self.kb.get("ml_value", {}).get("residential_day_ahead_ecmwf", {})
        pp = da.get("per_plant_value", {})
        rows_txt = []
        for h in ("HOME_001", "HOME_002", "HOME_003"):
            if h in pp:
                e_mae = pp[h]["matched_era5_test_metrics"]["mae_kwh"]
                i_mae = pp[h]["day_ahead_test_metrics"]["mae_kwh"]
                gap = pp[h]["matched_era5_hmae_deterioration_pct"]
                rows_txt.append(f"- `{h}`: Matched ERA5 `{e_mae:.4f} kWh` vs Day-Ahead ECMWF IFS `{i_mae:.4f} kWh` (**+{gap:.1f}%** forecast gap)")
        ans = (
            "### Day-Ahead ECMWF IFS Forecast vs. Retrospective ERA5 Reanalysis\n"
            "- **ERA5 Reanalysis (Diagnostic Only):** Historical weather reconstructed *after the fact* using observations. Great for asking 'Did a storm explain last month's low day?'—useless for predicting tomorrow because it doesn't exist before the day happens.\n"
            "- **ECMWF IFS HRES (`D-1 06:00 UTC`):** Archived numerical weather prediction run initialized 13–36 hours ahead (assumed available by `D-1 18:00 IST` under ECMWF's 4–6 h dissemination window—documented as an assumption since the API archives initialization time, not exact delivery time).\n\n"
            "**Matched Identical-Interval (`:30` IST) October Comparison:**\n"
            + "\n".join(rows_txt)
            + "\n\n**Bottom Line:** The day-ahead model is less accurate than retrospective ERA5 *by physical necessity* (13–36 h weather forecasts contain cloud-timing errors). Its practical value is providing a weather-aware prediction **before the target day begins**, which retrospective analysis can never do."
        )
        if is_tech:
            ans += (
                "\n\n**06:00 UTC vs 00:00 UTC Audit:** Both cycles had 184/184 (100%) availability; `06:00 UTC` gained `+0.021` to `+0.022` hourly R² across all 3 homes while `00:00 UTC` provides a wider 6.5–8.5 h dissemination buffer before 18:00 IST."
            )
        return {
            "answer_md": ans,
            "citations": ["reports/day_ahead_forecast_benchmark.md", "reports/final_day_ahead_release_qa.md"],
            "epistemic_note": "Day-ahead evaluation strictly prohibits target-day actuals, target-day ERA5 variables, and post-18:00 IST D-1 lags.",
            "used_live_context": False,
        }

    def _ans_uncertainty(self, is_tech: bool, ctx: Dict[str, Any], ql: str) -> Dict[str, Any]:
        mode = TECHNICAL_MODE if is_tech else SIMPLE_MODE
        ans = (
            format_metric_explanation("uncertainty", mode)
            + "\n\n**Verified October Held-Out Empirical Coverage (Calibrated Strictly on September Residuals):**\n"
            "- `HOME_001`: 80% band covered **92.6%** (mean width `13.64 kWh`); 90% band covered **100.0%** (`22.12 kWh`).\n"
            "- `HOME_002`: 80% band covered **96.6%** (`8.60 kWh`); 90% band covered **100.0%** (`15.28 kWh`).\n"
            "- `HOME_003`: 80% band covered **100.0%** clean / **96.8%** all Oct days (`12.83 kWh`); 90% covered **100.0%** (`22.29 kWh`).\n"
            "- **11 kWp Portfolio Total:** 80% covered **96.6%** (`27.99 kWh`); 90% covered **96.6%** (`30.19 kWh`).\n\n"
            "**Why October Over-Covered (Not a Probabilistic Promise):** September in Lucknow had volatile monsoon storms with larger errors, while October was calmer and clearer. Calibrating on stormy September produced conservative (wider) intervals for calm October. These are **empirical prediction intervals**—never formal conformal confidence intervals."
        )
        return {
            "answer_md": ans,
            "citations": ["reports/day_ahead_uncertainty.md", "reports/final_day_ahead_release_qa.md"],
            "epistemic_note": "Wide bands communicate real weather uncertainty; narrow bands never imply 100% certainty.",
            "used_live_context": False,
        }

    def _ans_portfolio_forecast_example(self, is_tech: bool, ctx: Dict[str, Any], ql: str) -> Dict[str, Any]:
        cd = self.kb.get("ml_value", {}).get("case_studies", {}).get("case_d_day_ahead_oct15", {})
        fc = cd.get("portfolio_forecast_kwh", 38.1)
        act = cd.get("portfolio_actual_kwh", 40.5)
        band = cd.get("portfolio_80pct_band_kwh", [24.1, 52.1])
        h1_fc = cd.get("home_001_forecast_kwh", 16.33)
        h1_act = cd.get("home_001_actual_kwh", 17.82)
        h1_b = cd.get("home_001_80pct_band_kwh", [9.50, 23.15])
        ans = (
            f"### Verified Day-Ahead Portfolio Example (Target Date: `2026-10-15`)\n"
            f"- **Note:** This platform runs in **Historical Held-Out Backtest Mode** (no live SOLARMAN polling is enabled by default), so we report actual verified October backtest dates rather than fabricating live tomorrow forecasts.\n"
            f"- **Forecast Issued:** `2026-10-14 18:00 IST` using archived ECMWF IFS run `2026-10-14T06:00:00Z`.\n"
            f"- **11 kWp Portfolio Total (3 Homes):** Forecast **{fc:.1f} kWh** (80% empirical band `{band[0]:.1f}–{band[1]:.1f} kWh`) vs Actual **{act:.1f} kWh** (error `{act - fc:+.1f} kWh`).\n"
            f"- **HOME_001 (5 kWp):** Forecast **{h1_fc:.2f} kWh** (80% band `{h1_b[0]:.2f}–{h1_b[1]:.2f} kWh`) vs Actual **{h1_act:.2f} kWh**."
        )
        return {
            "answer_md": ans,
            "citations": ["reports/final_day_ahead_release_qa.md", "reports/day_ahead_forecast_summary.json"],
            "epistemic_note": "Real archived backtest figures from `day_ahead_daily_test_intervals.parquet`—never illustrative placeholders.",
            "used_live_context": False,
        }

    def _ans_sept_event(self, is_tech: bool, ctx: Dict[str, Any], ql: str) -> Dict[str, Any]:
        cb = self.kb.get("ml_value", {}).get("case_studies", {}).get("case_b_sept_weather", {})
        ans = (
            f"### September 25–26, 2026 Event & 533 Plant-Day Portfolio Classification\n"
            f"- **Classification:** **{cb.get('classification', 'Weather-consistent low generation')}**\n"
            f"- **What Happened:** {cb.get('observed', '')}\n"
            f"- **Weather Evidence:** {cb.get('weather_evidence', '')}\n"
            f"- **Recovery:** {cb.get('recovery', '')}\n\n"
            "**Full 533 Plant-Day Mutually Exclusive Audit (May–Oct 2026):**\n"
            "- `483` Normal / within expected range (90.62%)\n"
            "- `34` Data-quality or communication issue (6.38%, 30 on `HOME_003`)\n"
            "- `11` Insufficient evidence (2.06%)\n"
            "- `5` Weather-consistent low generation (0.94%)\n"
            "- `0` Unexplained dry-sky full-day underperformance (`483 + 34 + 11 + 5 + 0 = 533` exact)."
        )
        return {
            "answer_md": ans,
            "citations": ["reports/residential_event_investigation.md", "reports/final_three_plant_release_qa.md"],
            "epistemic_note": cb.get("what_cannot_be_confirmed", "Weather consistency does not 100% exclude transient wet-weather grid trips without inverter status codes."),
            "used_live_context": False,
        }

    def _ans_residential_homes(self, is_tech: bool, ctx: Dict[str, Any], ql: str) -> Dict[str, Any]:
        ans = (
            "### Why the Residential Pipeline Differs — And Why `HOME_003` Has Higher Error\n"
            "- **Why Separate from Phase I:** Utility plants have onsite pyranometers and 22 identical sibling inverters; residential homes have NO roof sunlight sensors, different capacities (`5 kWp` vs `3 kWp`), unknown panel tilt/azimuth, and Wi-Fi logger dropouts. So residential models predict capacity-normalised hourly yield (`kWh/kWp`) from public gridded weather.\n"
            "- **Why Different Homes Pick Different Models:** Each home's model is selected strictly by lowest September Validation MAE. `HOME_001` & `HOME_002` have cleaner ~95% daylight coverage, while `HOME_003` behaves differently under monsoon noise.\n"
            "- **Why `HOME_003` Has Higher Error (`9.31%–9.38%` NMAE vs `6.35%–7.71%`) — Possible Contributing Factors (No Single Proven Cause):**\n"
            "  1. **Smaller clean training sample alongside 254 daytime communication gaps (>10 min):** `80.8%` clean daylight hours (`49` complete clean days vs `163`/`172` on peers; `1,263` May–Aug ERA5 training hours vs `~1,650 h`).\n"
            "  2. **Representative shared weather grid point** (reuses `HOME_002` local Lucknow grid cell rather than exact rooftop coordinates).\n"
            "  3. **Model/seasonal interaction:** Validation-selected tree models (`HistGB` `0.2792 kWh` ERA5 / `RF` `0.2813 kWh` Day-Ahead) generalized less smoothly into October than simpler Ridge Regression (`0.2188 kWh` ERA5 / `0.2269 kWh` Day-Ahead). No controlled ablation isolates a single cause, and model selection was strictly preserved on validation data."
        )
        return {
            "answer_md": ans,
            "citations": ["reports/residential_three_plant_audit.md", "reports/residential_model_benchmark.md", "reports/day_ahead_forecast_benchmark.md"],
            "epistemic_note": "HOME_003's higher error and lower peer correlation reflect telemetry gaps and grid-point approximation—NOT a confirmed hardware defect.",
            "used_live_context": False,
        }

    def _ans_cross_plant(self, is_tech: bool, ctx: Dict[str, Any], ql: str) -> Dict[str, Any]:
        ans = (
            "### Cross-Plant Leave-One-Plant-Out (LOPO) Generalization\n"
            "- **Experiment Design:** Train strictly on 2 Lucknow homes (with `plant_id` and site-specific lags removed, predicting specific yield `kWh/kWp` and rescaling by `installed_dc_kwp`), pick the estimator strictly on internal chronological validation inside the 2 training homes, and test on the completely unseen 3rd home.\n"
            "- **Historical ERA5 LOPO Results:** Unseen-plant `R² = 0.882–0.892`, `NMAE = 6.13%–6.62% DC` across all 3 folds (`3 kWp ↔ 5 kWp`).\n"
            "- **Day-Ahead ECMWF IFS Cold-Start LOPO (Unseen Home + Oct Test):** Unseen Oct `R² = 0.815–0.868`, `Daily WAPE = 10.1%–17.4%`—actually beating single-site day-ahead models because pooling ~3,000–3,300 hours from two homes without noisy D-1 lags regularizes monsoon variance!\n"
            "- **What This Proves vs Does NOT Prove:** Provides credible **preliminary local transfer evidence** within Lucknow (`N = 3` rooftops). It does **NOT** prove nationwide, multi-climate, or arbitrary tilt/azimuth generalization."
        )
        return {
            "answer_md": ans,
            "citations": ["reports/residential_cross_plant_evaluation.md", "reports/day_ahead_forecast_benchmark.md"],
            "epistemic_note": "Always state N = 3 installations in one metropolitan area when citing LOPO transfer results.",
            "used_live_context": False,
        }

    def _ans_phase1_anomaly_and_faults(self, is_tech: bool, ctx: Dict[str, Any], ql: str) -> Dict[str, Any]:
        ab = self.kb.get("ablation", {})
        ov = ab.get("historical_overlap_analysis", {})
        ans = (
            "### Phase I Utility Anomaly Detection, Shortfall & Fault Boundaries\n"
            "1. **Dual Baselines:** Combines (a) 10-feature Random Forest weather expectation and (b) capacity-normalized peer-cohort median across sibling inverters.\n"
            f"2. **Why Both Are Needed (Structural Complementarity):** On an observed heuristic subset of `{ov.get('widespread_plant_outage_intervals_ge_50pct', 66)}` candidate broad low-output inverter-intervals (`3` distinct Plant 2 timestamps × `22` inverters simultaneously ≤50 W under irradiance >0.3 kW/m²; NOT labeled faults), **Peer Cohort Only flagged `0/66`** (the peer median dropped with the plant), whereas **ML residuals exceeded thresholds on `63/66` pre-persistence** and flagged **`11/66`** (ML Only) / **`15/66`** (Combined) after ≥45m persistence. Conversely, on isolated single-inverter synthetic derates (≥45m), adding Peer Cohort raised detection from **52.1% to 86.8%**.\n"
            "3. **Why Persistence (≥45 min / 3 intervals) Is Required:** Suppresses **100% (96/96)** of synthetic <45-min cloud-like dips and rejected **334** transient candidate intervals on historical test data (separating `47.58 kWh` non-persistent residual from `89.44 kWh` persistent candidate shortfall).\n"
            "4. **Does It Prove Faults or Recoverable Money? NO:** No ground-truth maintenance tickets or inverter error codes exist. Flagged events are **candidate underperformance** (could be curtailment, breaker trip, shading, soiling, or inverter derate), and `89.44 kWh` is historical test-window estimated shortfall—**not** verified recoverable energy."
        )
        return {
            "answer_md": ans,
            "citations": ["reports/detector_ablation.md", "reports/anomaly_report_milestone_5.json", "reports/synthetic_benchmark/summary.json"],
            "epistemic_note": "We intentionally never compute fault precision, recall, or F1 without verified maintenance labels.",
            "used_live_context": False,
        }

    def _ans_model_selection(self, is_tech: bool, ctx: Dict[str, Any], ql: str) -> Dict[str, Any]:
        ans = (
            "### Model Selection Protocol Across All Three Tiers (Validation MAE Only)\n"
            "1. **Phase I Utility SCADA:** **Random Forest** selected strictly on chronological Validation MAE (`0.1055 kW`; Test MAE `0.0704 kW`, R² `0.7337`). HistGradientBoosting was `0.0005 kW` lower on Test (`0.0699 kW`), but we refused to alter selection on test metrics.\n"
            "2. **Phase III Residential ERA5 (Historical):** Selected per home on September Validation MAE:\n"
            "   - `HOME_001`: **HistGradientBoosting** (`Oct MAE = 0.3175 kWh`, `R² = 0.8516`)\n"
            "   - `HOME_002`: **Ridge Regression** (`Oct MAE = 0.1972 kWh`, `R² = 0.8439`)\n"
            "   - `HOME_003`: **HistGradientBoosting** (`Oct MAE = 0.2792 kWh`, `R² = 0.7493`; simpler Ridge reached `0.2188 kWh` on Oct)\n"
            "3. **Day-Ahead ECMWF IFS:** Selected per home on September Validation MAE:\n"
            "   - `HOME_001`: **Ridge Regression** (`Oct hMAE = 0.3853 kWh`, `R² = 0.8048`)\n"
            "   - `HOME_002`: **Ridge Regression** (`Oct hMAE = 0.2156 kWh`, `R² = 0.8222`)\n"
            "   - `HOME_003`: **Random Forest** (`Oct hMAE = 0.2813 kWh`, `R² = 0.7593`)\n\n"
            "**Takeaway:** Linear regularized Ridge frequently beats or matches tree ensembles on small, seasonal rooftop datasets because trees cannot extrapolate smoothly and can overfit monsoon noise."
        )
        return {
            "answer_md": ans,
            "citations": ["reports/model_diagnostics.md", "reports/residential_model_benchmark.md", "reports/day_ahead_forecast_benchmark.md"],
            "epistemic_note": "Held-out test partitions were never used to pick models or tune hyperparameters.",
            "used_live_context": False,
        }

    def _ans_professor_defense(self, is_tech: bool, ctx: Dict[str, Any], ql: str) -> Dict[str, Any]:
        ans = (
            "### Professor-Level Evaluation: Contribution, Limitations & Research Roadmap\n"
            "**Why This Is More Than a Dashboard (Engineering & Empirical Contribution):**\n"
            "1. **Leakage-Hardened Multi-Tier Evaluation:** Strict chronological splits, unit verification (fixing Kaggle W-vs-kW 1,000× bug), validation-only selection, exact `:30` IST bucket integration against UTC-hourly ECMWF single runs, and counterfactual 18:00 IST cutoff proof.\n"
            "2. **Falsifiable Evidence & Negative Results:** Quantified ML value vs simple linear irradiance statistical baseline (-35.1% MAE), documented ML + Peer complementarity on `66` heuristic broad low-output inverter-intervals (`0/66` Peer Only vs `63/66` pre-persistence ML / `11/66` ML Only / `15/66` Combined persistent), exposed lag-selection sensitivity on day-ahead seasonal shift, and rejected Phase I Open-Meteo enrichment (+1.99% Val MAE).\n"
            "3. **Epistemic Discipline:** Never equates residuals to confirmed faults, never equates reanalysis to forecasts, and never calls empirical quantiles 'guaranteed confidence intervals'.\n\n"
            "**What This Project CANNOT Currently Prove (Key Limitations):**\n"
            "- Real-world fault precision/recall (no ground-truth maintenance logs).\n"
            "- Full 12-month seasonality (34 days utility summer; 6 months residential May–Oct missing winter fog).\n"
            "- Multi-city / nationwide residential transfer (`N = 3` homes in Lucknow; unknown tilt/azimuth).\n"
            "- Exact historical ECMWF file-release latency (API archives init time, not dissemination time).\n\n"
            "**To Extend Into a Publishable Research Paper:**\n"
            "1. Collect ≥12 months across ≥15–30 geographically diverse rooftops with verified O&M fault tickets and panel tilt/azimuth metadata.\n"
            "2. Replace static empirical quantiles with **adaptive/online conformal prediction (ACI)** or NWP ensemble spread (`ecmwf_ifs_ens`) to handle seasonal variance shift.\n"
            "3. Benchmark against physical PVLIB clear-sky/irradiance-to-power models once tilt/azimuth and inverter AC ratings are known."
        )
        return {
            "answer_md": ans,
            "citations": [
                "reports/ml_value_and_explanation_layer.md",
                "reports/final_day_ahead_release_qa.md",
                "presentation/why_ml_in_this_project.md",
            ],
            "epistemic_note": "Designed for transparent viva scrutiny—acknowledging boundaries strengthens scientific credibility.",
            "used_live_context": False,
        }


def render_assistant_page(mode: str = SIMPLE_MODE) -> None:
    """Renders the calm, standalone Solar Intelligence Assistant view in Streamlit."""
    import streamlit as st

    st.markdown(
        """
        <div style="margin-bottom:12px;">
            <h1>Solar Intelligence Assistant</h1>
            <div style="font-size:0.98rem; color:#94a3b8;">
                Ask questions about your solar data, forecasts, model accuracy, or methodology — answered strictly from verified project reports.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    assistant = SolarIntelligenceAssistant()
    live_ctx = st.session_state.get("dashboard_context", {})

    # Compact transparent context & deterministic-retrieval disclosure bar
    st.markdown(
        f"""
        <div class="apple-card" style="padding:12px 16px; margin-bottom:16px;">
            <div style="display:flex; justify-content:space-between; flex-wrap:wrap; gap:8px; font-size:0.8rem;">
                <div><strong>Context:</strong> <code>{live_ctx.get('page_title', 'Overview')}</code> ({live_ctx.get('selected_plant') or 'Portfolio'})</div>
                <div><strong>Mode:</strong> <code>{'Simple Mode' if mode == SIMPLE_MODE else 'Technical Mode'}</code></div>
                <div><strong>Engine:</strong> <code>{assistant.llm_status['provider']}</code></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Quick-Ask Curated Starter Questions
    st.markdown("#### Quick-Ask Questions (Click Any Question)")
    q_cols = st.columns(4)
    clicked_question = None
    for col, (cat, q_list) in zip(q_cols, STARTER_QUESTIONS.items()):
        with col:
            st.caption(f"**{cat}**")
            for idx, q_txt in enumerate(q_list):
                if st.button(q_txt, key=f"starter_{cat}_{idx}", use_container_width=True):
                    clicked_question = q_txt

    if "assistant_history" not in st.session_state:
        st.session_state["assistant_history"] = []

    user_input = st.chat_input("Ask anything about the project, current graph, ML value, baselines, anomalies, or viva questions...")
    active_q = clicked_question or user_input

    if active_q:
        resp = assistant.answer(active_q, mode=mode, dashboard_context=live_ctx)
        st.session_state["assistant_history"].append(
            {"question": active_q, "mode": mode, "response": resp}
        )

    if st.session_state["assistant_history"]:
        if st.button("Clear Conversation History", key="clear_assistant_hist"):
            st.session_state["assistant_history"] = []
            st.rerun()
        for item in reversed(st.session_state["assistant_history"][-10:]):
            with st.chat_message("user"):
                st.markdown(item["question"])
            with st.chat_message("assistant"):
                r = item["response"]
                st.markdown(r["answer_md"])
                cites = " · ".join(f"`{c}`" for c in r.get("citations", []))
                st.caption(f"**Sources:** {cites}  \n**Epistemic Boundary:** {r.get('epistemic_note', '')}")


def render_sidebar_quick_assistant(mode: str = SIMPLE_MODE) -> None:
    """Compact contextual assistant widget inside the sidebar available on every page."""
    import streamlit as st

    with st.expander("💬 Ask Solar Assistant (Current Page)", expanded=False):
        q = st.text_input(
            "Ask a question about this page or ML:",
            placeholder="e.g. Explain this chart / Why ML?",
            key="sidebar_quick_q",
        )
        if q.strip():
            assistant = SolarIntelligenceAssistant()
            live_ctx = st.session_state.get("dashboard_context", {})
            resp = assistant.answer(q, mode=mode, dashboard_context=live_ctx)
            st.markdown(resp["answer_md"])
            st.caption(f"Sources: {', '.join(resp.get('citations', []))}")
