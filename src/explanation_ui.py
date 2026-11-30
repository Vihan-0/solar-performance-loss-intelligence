"""
Reusable Streamlit UI Components for the Project-Wide Explanation Layer
Project: Adaptive Solar Performance & Loss Intelligence

Calm, progressive-disclosure Apple-glassmorphic helpers:
- Global Simple (default) / Technical Mode switch in sidebar
- Concise dynamic Key Takeaways card (2–3 bullets in Simple Mode; up to 5 in Technical)
- Compact collapsed Page Guide expander (zero visual clutter by default)
- Compact "Explain this graph" expander under major charts (never repeats page text)
- Live Dashboard Context synchronizer for the Solar Intelligence Assistant
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from src.explanation_engine import SIMPLE_MODE, TECHNICAL_MODE


def get_explanation_mode() -> str:
    """Returns the active explanation mode ('simple' or 'technical') from Streamlit session state."""
    import streamlit as st

    return st.session_state.get("explanation_mode", SIMPLE_MODE)


def render_explanation_mode_toggle() -> str:
    """Renders the global Simple (default) vs. Technical Mode switch in the sidebar."""
    import streamlit as st

    mode_options = [SIMPLE_MODE, TECHNICAL_MODE]
    labels = {
        SIMPLE_MODE: "Simple Mode",
        TECHNICAL_MODE: "Technical Mode",
    }
    current = st.session_state.get("explanation_mode", SIMPLE_MODE)
    selected = st.radio(
        "View Mode",
        options=mode_options,
        index=mode_options.index(current) if current in mode_options else 0,
        format_func=lambda m: labels[m],
        key="explanation_mode_radio",
        help=(
            "Simple Mode (default): Plain-English conclusions and essential metrics. "
            "Technical Mode: Full ML methodology, benchmarks, and statistical limitations."
        ),
    )
    st.session_state["explanation_mode"] = selected
    return selected


def update_live_dashboard_context(
    page_id: str,
    page_title: str,
    mode: str,
    selected_plant: Optional[str] = None,
    selected_date: Optional[str] = None,
    active_metrics: Optional[Dict[str, Any]] = None,
    takeaways: Optional[List[str]] = None,
    chart_explanations: Optional[Dict[str, Dict[str, str]]] = None,
) -> None:
    """Stores active page & data context in session state so the Assistant answers contextually."""
    import streamlit as st

    prev = st.session_state.get("dashboard_context", {})
    charts = dict(prev.get("charts", {})) if prev.get("page_id") == page_id else {}
    if chart_explanations:
        charts.update(chart_explanations)
    st.session_state["dashboard_context"] = {
        "page_id": page_id,
        "page_title": page_title,
        "mode": mode,
        "selected_plant": selected_plant,
        "selected_date": selected_date,
        "active_metrics": active_metrics or {},
        "takeaways": takeaways or [],
        "charts": charts,
    }


def register_chart_context(chart_id: str, chart_exp: Dict[str, str]) -> None:
    """Appends a chart explanation to the current page's live dashboard context."""
    import streamlit as st

    ctx = st.session_state.get("dashboard_context")
    if isinstance(ctx, dict):
        ctx.setdefault("charts", {})[chart_id] = chart_exp


def render_key_takeaways(
    takeaways: List[str],
    mode: str = SIMPLE_MODE,
    title: Optional[str] = None,
    max_simple: int = 3,
) -> None:
    """Renders a calm, concise dynamic conclusion strip (shorter in Simple Mode)."""
    import streamlit as st

    if not takeaways:
        return
    limit = max_simple if mode == SIMPLE_MODE else 5
    heading = title or ("Key Takeaways" if mode == SIMPLE_MODE else "Empirical Summary")
    badge_txt = "SIMPLE" if mode == SIMPLE_MODE else "TECHNICAL"
    badge_cls = "pill-evergreen" if mode == SIMPLE_MODE else "pill-indigo"
    bullets = "".join(
        f"<li style='margin-bottom:4px; color:#e2e8f0;'>{t}</li>" for t in takeaways[:limit]
    )
    st.markdown(
        f"""
        <div class="apple-card" style="padding:14px 18px; margin-bottom:16px; border-left: 3px solid #38bdf8;">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:6px;">
                <div style="font-weight:600; font-size:0.88rem; color:#f8fafc;">{heading}</div>
                <span class="pill {badge_cls}" style="font-size:0.65rem;">{badge_txt}</span>
            </div>
            <ul style="margin:0 0 0 18px; padding:0; font-size:0.84rem; line-height:1.55;">
                {bullets}
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_page_explanation(
    page_exp: Dict[str, Any],
    mode: str = SIMPLE_MODE,
    expanded: bool = False,
) -> None:
    """Renders a clean collapsed Page Guide (progressive disclosure, never clutters top of screen)."""
    import streamlit as st

    label = (
        "About this page & limitations"
        if mode == SIMPLE_MODE
        else "Technical guide — Data, methodology & limitations"
    )
    with st.expander(label, expanded=expanded):
        if mode == SIMPLE_MODE:
            c1, c2 = st.columns(2)
            with c1:
                st.markdown(f"**Purpose**  \n{page_exp['what_is_page']}")
                st.markdown(f"**Data shown**  \n{page_exp['data_shown']}")
            with c2:
                st.markdown(f"**How it works**  \n{page_exp['how_it_works']}")
                st.markdown(f"**Limitations**  \n{page_exp['limitations']}")
        else:
            c1, c2 = st.columns(2)
            with c1:
                st.markdown(f"**What is this page?**  \n{page_exp['what_is_page']}")
                st.markdown(f"**Why built?**  \n{page_exp['why_built']}")
                st.markdown(f"**Data & scope**  \n{page_exp['data_shown']}")
                st.markdown(f"**Methodology**  \n{page_exp['how_it_works']}")
            with c2:
                st.markdown(f"**Decision enabled**  \n{page_exp['why_useful']}")
                st.markdown(f"**Conclusion**  \n{page_exp['conclusion']}")
                st.markdown(f"**Next step**  \n{page_exp['next_steps']}")
                st.markdown(f"**Limitations**  \n{page_exp['limitations']}")


def render_chart_explainer(
    chart_exp: Dict[str, str],
    mode: str = SIMPLE_MODE,
    label_suffix: str = "",
) -> None:
    """Renders one compact 'Explain this graph' control directly beneath a chart."""
    import streamlit as st

    register_chart_context(chart_exp.get("chart_id", "chart"), chart_exp)
    suffix = f" — {label_suffix}" if label_suffix else ""
    with st.expander(f"Explain this graph{suffix}", expanded=False):
        if mode == SIMPLE_MODE:
            c1, c2 = st.columns(2)
            with c1:
                st.markdown(f"**What you're seeing**  \n{chart_exp['what_seeing']}")
                st.markdown(f"**How to read it**  \n{chart_exp['how_to_read']}")
            with c2:
                st.markdown(f"**Conclusion from this data**  \n{chart_exp['conclusion']}")
                st.markdown(f"**What this proves — and does not prove**  \n{chart_exp['proves_and_does_not_prove']}")
        else:
            c1, c2 = st.columns(2)
            with c1:
                st.markdown(f"**1. What you're seeing**  \n{chart_exp['what_seeing']}")
                st.markdown(f"**2. How to read it**  \n{chart_exp['how_to_read']}")
                st.markdown(f"**3. Why this chart exists**  \n{chart_exp['why_exists']}")
            with c2:
                st.markdown(f"**4. What the data indicates**  \n{chart_exp['what_data_indicates']}")
                st.markdown(f"**5. Actual conclusion**  \n{chart_exp['conclusion']}")
                st.markdown(f"**6. Proves & does NOT prove**  \n{chart_exp['proves_and_does_not_prove']}")
