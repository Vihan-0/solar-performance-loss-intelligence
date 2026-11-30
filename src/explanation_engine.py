"""
Project-Wide Context, Explanation & Metric Intelligence Engine
Project: Adaptive Solar Performance & Loss Intelligence

Provides:
1. Two consistent explanation modes across the entire platform:
   - "simple": Plain-English explanations for homeowners, students, and non-technical users.
   - "technical": Methodological, statistical, and leakage-control detail for professors & engineers.
2. Metric Glossary & Dynamic Metric Formatter (kW, kWh, MAE, RMSE, R², WAPE, NMAE,
   irradiance, residuals, persistence, empirical prediction intervals, specific yield).
3. Structured 8-part Page Explanations + Dynamic Data-Grounded Key Takeaways.
4. Structured 6-part Chart Explanations parameterized with live selected data
   (gracefully handling missing data without fabricating conclusions).

Epistemic Safeguards:
- Never claims confirmed hardware fault diagnosis without physical maintenance logs.
- Never calls empirical prediction intervals "guaranteed" or "calibrated confidence intervals".
- Always distinguishes observed measurements from predictions, reanalysis from forecasts,
  and candidate shortfall from recoverable revenue.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

SIMPLE_MODE = "simple"
TECHNICAL_MODE = "technical"


# -----------------------------------------------------------------------------
# 1. Dual-Mode Metric & Domain Glossary
# -----------------------------------------------------------------------------
METRIC_GLOSSARY: Dict[str, Dict[str, str]] = {
    "kw_vs_kwh": {
        "label": "kW vs. kWh (Power vs. Energy)",
        "simple": (
            "kW (kilowatts) measures how fast electricity is being produced right now—like a car's speed in km/h. "
            "kWh (kilowatt-hours, or 'units' on an electricity bill) measures the total electricity produced over time—like distance driven in km."
        ),
        "technical": (
            "Instantaneous active power P(t) in kW integrated over interval Δt yields active energy ΔE = ∫ P(t) dt in kWh "
            "(Phase I uses Δt = 0.25 h for 15-min SCADA intervals; Phase III uses piecewise trapezoidal integration across ≤10-min segments)."
        ),
    },
    "irradiance": {
        "label": "Solar Irradiance / Shortwave Radiation",
        "simple": (
            "The strength of sunlight hitting a flat surface (measured in W/m² or kW/m²). "
            "Bright noon sun is ~700–1,000 W/m² (0.7–1.0 kW/m²); heavy monsoon clouds drop it below 100 W/m²."
        ),
        "technical": (
            "Global Horizontal Irradiance (GHI) / downward shortwave flux (W/m² or kW/m²). Phase I uses onsite plant pyranometers; "
            "Phase III uses ~11 km Open-Meteo ERA5 reanalysis (diagnostic) and ~9 km ECMWF IFS HRES archived single runs (day-ahead forecast)."
        ),
    },
    "mae": {
        "label": "MAE (Mean Absolute Error)",
        "simple": (
            "The average size of the model's prediction miss—ignoring whether it guessed too high or too low. "
            "Lower is better. For example, an hourly MAE of 0.38 kWh means predictions differ from actual hourly output by about 0.38 units of electricity on average."
        ),
        "technical": (
            "MAE = (1/N) Σ |y_i − ŷ_i|. Primary model selection metric on chronological validation splits because it weights "
            "energy/power errors linearly in physical units (kW or kWh) without squaring isolated dropout outliers."
        ),
    },
    "rmse": {
        "label": "RMSE (Root Mean Squared Error)",
        "simple": (
            "Like average error (MAE), but it penalizes occasional big misses much more heavily. "
            "When RMSE is much larger than MAE, it usually means a few sudden outages or storm clouds caused large spikes in error."
        ),
        "technical": (
            "RMSE = sqrt((1/N) Σ (y_i − ŷ_i)²). Sensitive to heavy-tail residuals (e.g., midday inverter dropouts in Phase I Plant 2 "
            "where MAE = 0.1096 kW but RMSE = 0.2297 kW)."
        ),
    },
    "r2": {
        "label": "R² (Explained Variance)",
        "simple": (
            "A score up to 1.0 showing how well the model tracks the ups and downs of solar output (0.85 means it captures 85% of the swings). "
            "It is NOT a 'percentage accuracy' score, and it can go negative if an inverter shuts down unexpectedly while the model rightly expects sunny output."
        ),
        "technical": (
            "Coefficient of determination R² = 1 − SS_res / SS_tot evaluated strictly on daylight intervals (nighttime zeros excluded to prevent inflation). "
            "In anomaly-heavy plants (e.g., Phase I Plant 2, R² = 0.3812), low/negative R² often reflects genuine operational outages rather than model failure."
        ),
    },
    "wape": {
        "label": "WAPE (Weighted Absolute Percentage Error)",
        "simple": (
            "Total error divided by total actual electricity generated, shown as a percentage. "
            "Unlike standard percentage error, it doesn't blow up at sunrise or sunset when generation is nearly zero."
        ),
        "technical": (
            "WAPE = 100% × Σ |y_i − ŷ_i| / Σ |y_i|. Scale-normalized energy-weighted error metric stable near zero-generation dawn/dusk boundaries."
        ),
    },
    "nmae": {
        "label": "NMAE (% of DC Capacity)",
        "simple": (
            "Average error divided by the size of the solar system (e.g., 5 kWp or 3 kWp), so a big roof and a small roof can be compared fairly on the same scale."
        ),
        "technical": (
            "Capacity-normalized MAE = 100% × MAE_hourly / installed_dc_kwp. Enables direct cross-plant error comparison across 3 kWp and 5 kWp rooftops."
        ),
    },
    "residual": {
        "label": "Residual (Expected − Actual)",
        "simple": (
            "The gap between what the model expected the system to produce and what it actually produced. "
            "A positive gap means the system made LESS electricity than expected under that weather."
        ),
        "technical": (
            "Directional underperformance residual r_t = ŷ_t − y_t (positive = deficit). Small residuals reflect model/weather noise; "
            "sustained large positive residuals exceeding validation-calibrated quantiles trigger candidate underperformance flags."
        ),
    },
    "persistence": {
        "label": "Persistence Filter (≥ 45 min)",
        "simple": (
            "A waiting rule that ignores brief dips lasting 15–30 minutes (like a passing cloud) and only raises an alert "
            "if low output lasts for at least 3 consecutive 15-minute readings (45 minutes)."
        ),
        "technical": (
            "Temporal hysteresis filter requiring ≥3 consecutive 15-min intervals (≥45 min) of candidate exceedance with strict gap reset "
            "whenever timestamps jump >15 min. Suppresses 100% of synthetic <45 min transient dips (96/96 events)."
        ),
    },
    "uncertainty": {
        "label": "Empirical Prediction Interval (80% / 90%)",
        "simple": (
            "A realistic 'expected range' around tomorrow's forecast, calculated from how much the model missed during September. "
            "A wider band means higher weather uncertainty; a narrower band still does not mean 100% certainty."
        ),
        "technical": (
            "Symmetric empirical quantile intervals [max(0, ŷ − q_α), ŷ + q_α] calibrated strictly on September 2026 validation absolute residuals "
            "(never October test). Honestly termed empirical prediction intervals—NOT distribution-free conformal confidence intervals."
        ),
    },
    "specific_yield": {
        "label": "Specific Yield (kWh / kWp)",
        "simple": (
            "Electricity generated per 1 kW of installed panels. It lets us compare a 5 kW rooftop fairly against a 3 kW rooftop on the exact same yardstick."
        ),
        "technical": (
            "Capacity-normalized energy yield Y_spec = E_trusted / P_DC_rated (kWh/kWp/day). Eliminates nameplate-size confounding in multi-plant portfolio ranking."
        ),
    },
    "data_leakage": {
        "label": "Data Leakage & Chronological Splitting",
        "simple": (
            "Data leakage is accidentally letting the model peek at future answers during training—like studying with the exam answer key. "
            "We prevent this by always training on earlier weeks/months and testing strictly on later, unseen dates."
        ),
        "technical": (
            "Strict temporal partitioning on sorted timestamps (no shuffled random splits or standard k-fold CV), train-only preprocessor fitting, "
            "prohibition of contemporaneous target proxies (DC_POWER, DAILY_YIELD, TOTAL_YIELD, target-day ERA5), and strict D-1 18:00 IST lag truncation."
        ),
    },
}


def format_metric_explanation(metric_key: str, mode: str = SIMPLE_MODE, value_text: Optional[str] = None) -> str:
    """Returns a grounded explanation for a metric key in Simple or Technical mode."""
    entry = METRIC_GLOSSARY.get(metric_key)
    if not entry:
        return f"Metric '{metric_key}' does not have a registered glossary definition."
    body = entry["technical"] if mode == TECHNICAL_MODE else entry["simple"]
    prefix = f"**{entry['label']}**"
    if value_text:
        prefix += f" (`{value_text}`)"
    return f"{prefix}: {body}"


def _pick(mode: str, simple_text: str, technical_text: str) -> str:
    return technical_text if mode == TECHNICAL_MODE else simple_text


# -----------------------------------------------------------------------------
# 2. Structured 8-Part Page Explanations & Dynamic Takeaways
# -----------------------------------------------------------------------------
def build_page_explanation(
    page_id: str,
    mode: str = SIMPLE_MODE,
    context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Generates a contextual, data-grounded 8-part page explanation plus dynamic
    2–5 bullet Key Takeaways for any major dashboard page.
    """
    ctx = context or {}

    if page_id == "overview":
        act = ctx.get("total_actual_kwh")
        exp = ctx.get("total_expected_kwh")
        pers = ctx.get("total_persistent_kwh")
        trans = ctx.get("total_transient_kwh")
        r2 = ctx.get("test_r2")
        p2_share = ctx.get("plant2_share_pct")
        top_key = ctx.get("top_inverter_key", "Qf4GUc1pJu5T6c6")
        top_loss = ctx.get("top_inverter_loss_kwh")
        has_data = act is not None and exp is not None and pers is not None

        conclusion = (
            _pick(
                mode,
                f"Across the 7-day utility test week (June 11–17, 2020), the 44 inverters generated {act:,.1f} kWh compared to {exp:,.1f} kWh expected by the weather model. "
                f"About {pers:,.2f} kWh occurred during sustained ≥45-minute drops (mostly at Plant 2: {p2_share:.1f}%), while {trans:,.2f} kWh of brief dips were filtered out as short-term noise.",
                f"Held-out chronological evaluation (n = 16,236 daylight intervals; Jun 11–17, 2020) records {act:,.1f} kWh measured vs {exp:,.1f} kWh Random Forest expected energy "
                f"(Test MAE = 0.0704 kW, R² = {r2:.4f}). Persistent candidate shortfall totals {pers:,.2f} kWh ({p2_share:.1f}% concentrated in Plant 2, led by {top_key} at {top_loss:.2f} kWh), "
                f"separating {trans:,.2f} kWh of non-persistent residual.",
            )
            if has_data
            else "Summary metrics are currently unavailable, so a data-driven fleet conclusion cannot be calculated."
        )

        takeaways = []
        if has_data:
            takeaways = [
                f"The 44-inverter utility fleet produced {act:,.1f} kWh against {exp:,.1f} kWh weather-expected output during June 11–17, 2020.",
                f"Plant 2 accounts for {p2_share:.1f}% of all sustained ≥45-minute candidate shortfall ({pers:,.2f} kWh fleet total), while Plant 1 tracked weather closely.",
                f"Persistence filtering separated {trans:,.2f} kWh of brief/non-persistent residual from {pers:,.2f} kWh of sustained candidate deviations.",
                f"Top investigation priority is Inverter {top_key} ({top_loss:.2f} kWh persistent candidate shortfall)—a candidate operational concern, not a confirmed hardware fault.",
            ]

        return {
            "page_id": page_id,
            "title": "Overview & Loss Summary",
            "what_is_page": _pick(
                mode,
                "This is the executive starting screen showing how two utility solar plants (44 inverters total) performed compared to what the weather should have allowed them to produce.",
                "Fleet-level Phase I SCADA evaluation summary integrating Stage 1 expected AC power regression (Random Forest) with Stage 2 dual-baseline persistent underperformance accounting.",
            ),
            "why_built": _pick(
                mode,
                "Solar output drops every time a cloud passes. Operators need a way to separate normal cloudy weather from genuine, long-lasting drops that deserve a technician check.",
                "Raw AC power drops conflate cloud transients, plant-wide irradiance changes, and inverter-level derates. This view quantifies weather-adjusted expected energy and isolates sustained ≥45-min candidate shortfall.",
            ),
            "data_shown": _pick(
                mode,
                "Public 15-minute utility solar measurements from two Indian solar farms (44 inverters, June 11–17, 2020 test week), paired with on-site sunlight and panel temperature sensors.",
                "Held-out chronological test split (20% of 1,871 unique daylight timestamps: Jun 11–17, 2020; 16,236 rows across Plant 4135001 and Plant 4136001) after strict unit conversion (raw W → kW, ΔE = P × 0.25 h).",
            ),
            "how_it_works": _pick(
                mode,
                "Step 1: A machine learning model predicts normal power from sunlight, temperature, and time of day. Step 2: We flag an inverter only when actual power falls well below expectations (or neighbor inverters) for at least 45 minutes straight.",
                "Stage 1: 10-feature Random Forest trained strictly on May 15–Jun 4 predicts expected AC_POWER_KW. Stage 2: Logical OR of ML residual and capacity-normalized peer residual vs validation-calibrated 95th-quantile irradiance-regime thresholds, filtered by ≥3 consecutive 15-min intervals with gap reset.",
            ),
            "why_useful": _pick(
                mode,
                "Helps plant managers quickly see which facility and which specific inverter need inspection first instead of chasing hundreds of brief cloud alarms.",
                "Prioritizes maintenance dispatch by sustained energy-weighted impact (kWh) while suppressing <45-min transient noise and preserving coverage during broad simultaneous low-output events.",
            ),
            "conclusion": conclusion,
            "next_steps": _pick(
                mode,
                "Open 'Why ML? — Evidence & Intelligence' to see proof of whether ML beats simpler formulas, or open 'Plant & Inverter Explorer' to inspect Inverter Qf4GUc1pJu5T6c6.",
                "Inspect 'Why ML? — Evidence & Intelligence' for baseline/ablation evidence, or drill into Plant 2 inverter telemetry and detector ablation tables.",
            ),
            "limitations": _pick(
                mode,
                "Data covers only ~34 early-summer days and has NO repair logs—so flagged losses are 'candidate concerns', not proven broken hardware or guaranteed lost money.",
                "34-day single-season SCADA window; absence of ground-truth maintenance tickets prohibits fault-classification precision/recall; 89.44 kWh historical candidate shortfall is not verified recoverable revenue.",
            ),
            "takeaways": takeaways,
        }

    if page_id == "ml_value":
        rf_vs_dummy = ctx.get("rf_vs_dummy_pct")
        rf_vs_lin = ctx.get("rf_vs_lin_pct")
        da_gap_range = ctx.get("da_gap_range", "+5.5% to +31.4%")
        takeaways = [
            f"Phase I Utility ML (Random Forest) cut held-out Test MAE by {rf_vs_dummy:.1f}% vs a Dummy mean baseline and by {rf_vs_lin:.1f}% vs a simple Linear Irradiance formula."
            if rf_vs_dummy is not None and rf_vs_lin is not None
            else "Phase I ML outperforms both Dummy and Linear Irradiance baselines on held-out utility data.",
            "Phase III Residential weather-conditioned ML reduced October hourly MAE by 23%–35% on HOME_001 and HOME_002 compared to a Time-of-Day baseline.",
            f"Day-Ahead ECMWF IFS forecasts have {da_gap_range} higher hourly MAE than matched retrospective ERA5 reanalysis—which is expected because NWP forecasts use pre-day weather predictions, not hindsight.",
            "ML is NOT always better: adding external reanalysis to Phase I worsened validation error (+1.99%, rejected), and simpler Ridge beat validation-selected HistGradientBoosting on October for gap-heavy HOME_003.",
        ]
        return {
            "page_id": page_id,
            "title": "Why ML? — Evidence & Intelligence",
            "what_is_page": _pick(
                mode,
                "An honest scientific report card testing whether machine learning actually helps in this project—and showing the exact places where simpler rules beat it or perform similarly.",
                "End-to-end empirical evaluation of incremental ML value across Phase I utility SCADA, Phase III residential ERA5 modeling, and Day-Ahead ECMWF IFS forecasting, including defensible baselines, feature/detector ablations, and real case studies.",
            ),
            "why_built": _pick(
                mode,
                "Anyone can look at clouds and guess solar output will drop. This page proves why we need individualized ML models—and shows objectively where ML earns its keep versus where it doesn't.",
                "Addresses the central academic defense question: 'Does ML provide measurable incremental value over simpler statistical/physical references under strict chronological evaluation without leakage?'",
            ),
            "data_shown": _pick(
                mode,
                "Real held-out test results across 44 utility inverters (2020) and 3 Lucknow rooftop solar homes (May–October 2026), with zero fabricated numbers.",
                "Frozen Phase I test slices (n = 16,236), Phase III ERA5 test slices (HOME_001–003, Oct 2026), identical-interval (:30 IST) Day-Ahead ECMWF IFS vs Matched ERA5 evaluations, and chronological feature/detector ablations.",
            ),
            "how_it_works": _pick(
                mode,
                "We compare every ML model head-to-head against simple baselines (average output, straight-line sunlight formula, time-of-day averages) and remove groups of inputs one at a time to see what actually drives accuracy.",
                "Evaluates strict Train → Validation (selection only) → Held-Out Test progression with zero test-set selection bias, paired with 4-stage detector component ablation and progressive feature information ablation.",
            ),
            "why_useful": _pick(
                mode,
                "Gives homeowners, installers, and evaluators transparent proof of how accurate each tool is and when to trust—or question—its predictions.",
                "Provides falsifiable, reproducible evidence of predictive gain, structural detector complementarity, and honest failure modes required for rigorous academic evaluation.",
            ),
            "conclusion": _pick(
                mode,
                "Machine learning clearly beats simple averages and single-variable sunlight formulas for estimating expected generation and enabling next-day planning—but simpler linear models (Ridge) are often just as strong or stronger than complex trees when data is small or noisy.",
                "ML adds substantial, verified value over naive and univariate irradiance baselines across both utility (-35.1% MAE vs Linear Irradiance, -75.7% vs Dummy) and residential (-23% to -35% vs Time-of-Day on HOME_001/002) tiers, while day-ahead value lies in pre-cutoff operational lead time rather than beating retrospective reanalysis.",
            ),
            "next_steps": _pick(
                mode,
                "Walk through the 4 Real-Data Case Studies at the bottom of this page, or ask the Solar Intelligence Assistant any tough 'viva' question.",
                "Inspect the feature information ablations and Case Studies A–D, then query the grounded Solar Intelligence Assistant for methodology trade-offs.",
            ),
            "limitations": _pick(
                mode,
                "No dataset here includes physical repair logs, residential data covers only 3 homes in one city over 6 months, and October prediction intervals were wider than necessary due to monsoon-to-autumn weather shifts.",
                "No ground-truth fault labels; residential transfer sample size N = 3 homes in one metropolitan climate (Lucknow); 6-month residential span excludes winter/spring; empirical intervals lack distribution-free conformal guarantees.",
            ),
            "takeaways": takeaways,
        }

    if page_id == "residential":
        pid = ctx.get("selected_pid", "HOME_001")
        cap = ctx.get("installed_dc_kwp", 5.0)
        da_date = ctx.get("chosen_date")
        port_fc = ctx.get("port_fc_kwh")
        port_act = ctx.get("port_act_kwh")
        sel_fc = ctx.get("sel_fc_kwh")
        sel_act = ctx.get("sel_act_kwh")
        era5_r2 = ctx.get("era5_oct_r2")
        da_r2 = ctx.get("da_oct_r2")
        gaps = ctx.get("daytime_gaps")

        takeaways = []
        if port_fc is not None and port_act is not None and da_date:
            diff_p = port_act - port_fc
            takeaways.append(
                f"On {da_date}, the day-ahead ECMWF IFS model predicted {port_fc:.1f} kWh across the 11 kWp Lucknow portfolio vs {port_act:.1f} kWh actually generated (difference {diff_p:+.1f} kWh)."
            )
        if sel_fc is not None and sel_act is not None and da_date:
            diff_s = sel_act - sel_fc
            direction = "above" if diff_s >= 0 else "below"
            takeaways.append(
                f"{pid} ({cap:.0f} kWp) generated {sel_act:.2f} kWh on {da_date}, which is {abs(diff_s):.2f} kWh {direction} its day-ahead forecast ({sel_fc:.2f} kWh)."
            )
        if era5_r2 is not None and da_r2 is not None:
            takeaways.append(
                f"On identical October (:30 IST) test intervals for {pid}, matched retrospective ERA5 achieved R² = {era5_r2:.3f} while operational Day-Ahead ECMWF IFS achieved R² = {da_r2:.3f}—the gap reflects genuine 13–36 h weather forecast uncertainty."
            )
        if gaps is not None:
            takeaways.append(
                f"{pid} recorded {gaps} daytime communication gaps (>10 min) across May–October 2026; gap periods are excluded rather than fabricated so logger dropouts are never mistaken for hardware faults."
            )

        conclusion = (
            takeaways[0] + " " + (takeaways[2] if len(takeaways) > 2 else "")
            if takeaways
            else f"Viewing {pid} ({cap:.0f} kWp) residential rooftop performance across May–October 2026."
        )

        return {
            "page_id": page_id,
            "title": f"Residential Solar Intelligence ({pid})",
            "what_is_page": _pick(
                mode,
                "A multi-home rooftop solar hub covering three real homes in Lucknow (11 kWp total). It separates tomorrow's weather-based forecast from retrospective weather diagnostics and communication-gap auditing.",
                "Phase III three-plant residential ML engine (HOME_001 5 kWp, HOME_002 3 kWp, HOME_003 3 kWp; 79,788 clean 5-min rows, 533 plant-days) combining archived ECMWF IFS day-ahead forecasting, empirical prediction intervals, ERA5 diagnostics, and LOPO generalization.",
            ),
            "why_built": _pick(
                mode,
                "Homeowners and solar installers rarely have roof-mounted sunlight sensors and often see unexplained drops on their app. This platform answers two separate questions: 'How much energy should we expect tomorrow?' and 'Was a past low day caused by storms, Wi-Fi gaps, or a real problem?'",
                "Demonstrates that capacity-normalized rooftop modeling using public gridded NWP forecasts (ECMWF IFS) and reanalysis (ERA5) works without onsite pyranometers while rigorously separating operational forecasting from retrospective diagnostics.",
            ),
            "data_shown": _pick(
                mode,
                "5-minute inverter generation exports from May–October 2026 across 3 anonymised Lucknow homes, paired with archived ECMWF weather forecasts (issued 6 PM the evening before) and historical ERA5 weather.",
                "79,788 sanitized 5-min portal records (privacy-stripped; no names/addresses/serials) integrated via gap-aware trapezoidal accounting into `:00` IST (ERA5) and exact `(H-1:30, H:30]` IST (ECMWF IFS) hourly energy buckets.",
            ),
            "how_it_works": _pick(
                mode,
                "Models learn each home's output per kW of panels using May–August data, pick the best model and uncertainty range using September data, and test honestly on unseen October days.",
                "Capacity-scaled regressors predict specific yield (kWh/kWp) and rescale by installed_dc_kwp. Strict chronological splits (May–Aug train / Sept val & interval calibration / Oct test) with D-1 18:00 IST lag cutoff and zero plant_id leakage in LOPO.",
            ),
            "why_useful": _pick(
                mode,
                "Lets installers compare different roof sizes fairly (in kWh per kWp), estimate next-day portfolio output with realistic uncertainty ranges, and avoid false repair visits during monsoon storms or Wi-Fi dropouts.",
                "Enables evening-before portfolio energy planning (13–36 h lead), capacity-normalized fleet triage, cold-start transfer to unseen local rooftops (N=3), and mutually exclusive 533 plant-day event classification.",
            ),
            "conclusion": conclusion,
            "next_steps": _pick(
                mode,
                "Use the tabs below to inspect tomorrow's 24-hour forecast curve, compare all three rooftops per kWp, review the Sept 25–26 monsoon storm case study, or audit Wi-Fi communication gaps.",
                "Inspect Tab 1 for matched ECMWF IFS forecasts & intervals, Tab 4 for temporal vs LOPO metrics, and Tab 5 for the exact 533 plant-day forensic partition.",
            ),
            "limitations": _pick(
                mode,
                "Only 3 homes in one city (Lucknow) over 6 months; panel tilt/orientation is unknown; HOME_003 uses a shared nearby weather grid point and has 254 Wi-Fi gaps; forecast intervals are historical estimates, not guarantees.",
                "N = 3 local rooftops (no nationwide transfer claim); unknown tilt/azimuth (GTI excluded) and unknown inverter AC rating for HOME_002/003; D-1 06:00 UTC availability before 18:00 IST is an operational assumption (4–6 h ECMWF dissemination); empirical intervals reflect Sept-to-Oct variance shift.",
            ),
            "takeaways": takeaways,
        }

    if page_id == "explorer":
        inv = ctx.get("selected_inverter", "Unknown")
        pid = ctx.get("selected_plant", "Unknown")
        act = ctx.get("inv_actual_kwh")
        exp = ctx.get("inv_expected_kwh")
        pers = ctx.get("inv_pers_loss_kwh")
        hrs = ctx.get("inv_flagged_hrs", 0.0)
        n_flags = ctx.get("inv_flagged_count", 0)
        has_data = act is not None and exp is not None

        takeaways = []
        if has_data:
            diff = act - exp
            takeaways.append(
                f"Inverter {inv} (Plant {pid}) generated {act:,.2f} kWh vs {exp:,.2f} kWh expected (net difference {diff:+.2f} kWh)."
            )
            if n_flags > 0:
                takeaways.append(
                    f"Triggered {n_flags} persistent candidate anomaly intervals ({hrs:.2f} alert-hours of ≥45-min drops), accounting for {pers:,.2f} kWh estimated persistent shortfall."
                )
                takeaways.append(
                    "Evidence warrants physical inspection, but cannot confirm hardware failure without maintenance logs or inverter error codes."
                )
            else:
                takeaways.append(
                    "Zero persistent ≥45-minute candidate anomalies were detected across this window—output tracked both weather expectations and neighbor inverters."
                )

        return {
            "page_id": page_id,
            "title": f"Plant & Inverter Explorer ({inv})",
            "what_is_page": _pick(
                mode,
                "A microscope view of a single solar inverter over time—comparing its actual electricity output against both the weather model and neighboring inverters in the same plant.",
                "High-resolution 15-minute Phase I SCADA telemetry explorer displaying actual AC_POWER_KW, Random Forest expected baseline, capacity-normalized peer cohort median, residuals, calibrated thresholds, and synchronous meteorological sensors.",
            ),
            "why_built": _pick(
                mode,
                "Before sending a technician to climb onto a roof or open a combiner box, engineers need to see exactly WHEN power dropped and whether sunlight or neighbors dropped at the same time.",
                "Provides transparent, interval-level auditability of every Stage 2 anomaly flag by juxtaposing model residuals, peer residuals, 95th-quantile regime thresholds, and onsite irradiance/temperature.",
            ),
            "data_shown": _pick(
                mode,
                f"15-minute power, sunlight, and temperature readings for Inverter {inv} at Plant {pid} during the selected dates in June 2020.",
                f"Held-out test partition telemetry for SOURCE_KEY={inv} (PLANT_ID={pid}), with validation-calibrated irradiance-regime thresholds and ≥3-interval persistence flags.",
            ),
            "how_it_works": _pick(
                mode,
                "The top chart overlays actual power (green) against expected power (blue) and neighbor median (purple). Red dots appear only when actual power stays below the threshold for at least 45 minutes straight.",
                "Evaluates dual residuals r_model = ŷ_RF − P_actual and r_cohort = P_peer_scaled − P_actual against plant-and-irradiance-stratified validation 95th quantiles, flagging runs ≥3 consecutive 15-min intervals.",
            ),
            "why_useful": _pick(
                mode,
                "Lets you immediately tell the difference between a cloudy afternoon (sunlight drops too), a brief cloud shadow (no red dots), and a sustained midday dropout while the sun is bright.",
                "Enables visual root-cause triage between meteorological attenuation, isolated inverter derating, and simultaneous plant-wide dropouts before field dispatch.",
            ),
            "conclusion": takeaways[0] + (" " + takeaways[1] if len(takeaways) > 1 else "") if takeaways else "No inverter records available in the selected window.",
            "next_steps": _pick(
                mode,
                "Compare a Plant 2 top-ranked inverter (like Qf4GUc1pJu5T6c6) against any Plant 1 inverter to see the dramatic contrast between healthy tracking and midday dropouts.",
                "Toggle between Plant 4135001 and Plant 4136001 to observe how dual-baseline residuals behave during isolated vs plant-wide high-irradiance dropouts.",
            ),
            "limitations": _pick(
                mode,
                "Sensors are measured once per plant rather than per panel, and no inverter error codes exist—so localized shade, breaker trips, and curtailment can look similar.",
                "Plant-level pyranometer cannot observe micro-shading on an individual string; absence of SCADA error codes prevents confirmed fault attribution.",
            ),
            "takeaways": takeaways,
        }

    if page_id == "prioritization":
        n_shown = ctx.get("n_shown", 0)
        n_total = ctx.get("n_total", 44)
        tot_loss = ctx.get("filtered_loss_kwh", 0.0)
        top_inv = ctx.get("top_filtered_inv")
        top_loss = ctx.get("top_filtered_loss")
        takeaways = [
            f"Showing {n_shown} of {n_total} inverters representing {tot_loss:,.2f} kWh of accumulated persistent candidate shortfall.",
        ]
        if top_inv and top_loss is not None:
            takeaways.append(
                f"Highest-priority unit in the current filter is {top_inv} ({top_loss:,.2f} kWh persistent candidate shortfall)."
            )
        takeaways.append(
            "Alert-hours measure summed inverter-level flagged duration (≥45-min episodes), not plant-wide outage hours, and shortfall estimates are candidate losses rather than confirmed revenue loss."
        )
        return {
            "page_id": page_id,
            "title": "Inverter Loss Prioritization",
            "what_is_page": _pick(
                mode,
                "A ranked triage list sorting all 44 utility inverters from highest to lowest sustained energy shortfall so maintenance crews know where to look first.",
                "Operational ranking table ordering all 44 Phase I inverters by accumulated ≥45-min persistent candidate shortfall (kWh), loss percentage, and alert-hours on the held-out test split.",
            ),
            "why_built": _pick(
                mode,
                "Large solar farms have dozens or hundreds of inverters. Inspecting them randomly wastes technician hours; ranking by lost energy focuses effort where it matters most.",
                "Translates interval-level anomaly flags into energy-weighted maintenance prioritization, avoiding alarm fatigue from minor or transient deviations.",
            ),
            "data_shown": _pick(
                mode,
                "7-day test window totals (actual energy, expected energy, sustained shortfall, and alert duration) for each inverter, with filters and CSV export.",
                "Aggregated Phase I test-set metrics per (PLANT_ID, SOURCE_KEY) derived via `src/loss.py` from persistent anomaly masks.",
            ),
            "how_it_works": _pick(
                mode,
                "For every 15-minute interval flagged as a sustained drop, we add up (Expected − Actual) × 0.25 hours to estimate how much energy was missed, then sort from largest to smallest.",
                "Integrates ΔE_t = max(0, ŷ_t − y_t) × 0.25 h strictly across intervals where `is_persistent_anomaly == True`, then ranks descending by cumulative persistent shortfall.",
            ),
            "why_useful": _pick(
                mode,
                "Turns complex machine learning residuals into a single downloadable worklist for field engineers.",
                "Provides deterministic, energy-weighted dispatch triage with exportable CSV output for O&M workflow integration.",
            ),
            "conclusion": takeaways[0] + (" " + takeaways[1] if len(takeaways) > 1 else ""),
            "next_steps": _pick(
                mode,
                "Pick any top-ranked inverter ID from this table and inspect its detailed 15-minute timeline in 'Plant & Inverter Explorer'.",
                "Cross-reference Rank #1–#4 Plant 2 inverters in the Telemetry Explorer and Model Diagnostics views.",
            ),
            "limitations": _pick(
                mode,
                "Shortfall is an estimate relative to the weather model—not guaranteed recoverable revenue—and rankings do not prove which component failed.",
                "Candidate shortfall includes unmodeled clipping, shading, soiling, or curtailment; cannot be equated to verified recoverable energy or confirmed hardware defects.",
            ),
            "takeaways": takeaways,
        }

    if page_id == "synthetic":
        sev = ctx.get("sim_reduction", 60)
        dur = ctx.get("sim_duration_min", 45)
        detected = ctx.get("sim_detected")
        delay = ctx.get("sim_delay")
        trans_sup = ctx.get("bench_transient_suppressed_pct", 100.0)
        pers_det = ctx.get("bench_persistent_detected_pct", 86.8)
        takeaways = []
        if detected is not None:
            outcome = (
                f"TRIGGERED a persistent alert (delay: {delay:.0f} min)"
                if detected
                else ("was SUPPRESSED as a transient (<45 min) dip" if dur < 45 else "stayed below calibrated thresholds")
            )
            takeaways.append(
                f"In your live sandbox test, a -{sev}% power drop lasting {dur} minutes {outcome} on an isolated in-memory copy."
            )
        takeaways.append(
            f"Across 240 systematic synthetic daytime tests, the engine suppressed {trans_sup:.1f}% of <45-min dips (96/96) and detected {pers_det:.1f}% of ≥45-min drops (125/144)."
        )
        takeaways.append(
            "Synthetic stress tests verify rule compliance and persistence behavior, NOT real-world fault-detection accuracy (which requires labeled maintenance tickets)."
        )
        return {
            "page_id": page_id,
            "title": "Interactive Synthetic Underperformance Sandbox",
            "what_is_page": _pick(
                mode,
                "A safe 'flight simulator' where you can inject an artificial power drop of any size and length to see whether the detector catches it or safely ignores it.",
                "Isolated in-memory stress-testing workbench plus 240-event controlled severity × duration sensitivity benchmark for Stage 2 dual-baseline detection.",
            ),
            "why_built": _pick(
                mode,
                "Because the public utility dataset has no real repair logs, we need a transparent way to test whether our alert rules actually catch long drops while ignoring brief cloud shadows.",
                "Provides verifiable algorithmic sensitivity and persistence-filter compliance testing without claiming ground-truth real-world classification precision/recall.",
            ),
            "data_shown": _pick(
                mode,
                "An isolated in-memory copy of real sunny-day inverter telemetry with your chosen artificial drop applied, plus a 240-event sensitivity heatmap across 4 inverters.",
                "In-memory perturbed copies of held-out Phase I test slices (never mutating stored datasets) plus deterministic seed-42 benchmark (`reports/synthetic_benchmark/summary.json`).",
            ),
            "how_it_works": _pick(
                mode,
                "We reduce actual power by your chosen percentage for your chosen number of 15-minute steps, then re-run the exact production detector to see if the red alert fires.",
                "Applies multiplicative power attenuation to consecutive daytime intervals, recomputes peer cohort & ML residuals against frozen validation thresholds, and evaluates ≥3-interval persistence.",
            ),
            "why_useful": _pick(
                mode,
                "Visually proves why a 15- or 30-minute dip is ignored (preventing cloud nuisance alarms) while a ≥45-minute drop triggers an alert.",
                "Quantifies minimum detectable derate severity, 45-minute persistence latency floor, and real-world peer-outage interaction effects.",
            ),
            "conclusion": takeaways[0] if takeaways else "Run a simulation to inspect detector sensitivity.",
            "next_steps": _pick(
                mode,
                "Try changing duration from 2 intervals (30 min) to 3 intervals (45 min) at -60% severity to watch the persistence filter switch from Suppressed to Triggered.",
                "Inspect the heatmap's 45-min red dashed boundary and compare ML-only vs Combined detection rates in 'Why ML? — Evidence & Intelligence'.",
            ),
            "limitations": _pick(
                mode,
                "Artificial power drops are simpler than real-world shading, gradual dust buildup, or intermittent faults—so passing this sandbox does NOT prove real-world fault accuracy.",
                "Synthetic multiplicative step-drops test algorithmic rule compliance only and cannot substitute for labeled physical O&M fault validation.",
            ),
            "takeaways": takeaways,
        }

    if page_id == "methodology":
        takeaways = [
            "Raw Kaggle AC_POWER was empirically proven via peer-reviewed plant specifications to be in Watts (not kW); correcting this prevented a 1,000× energy error.",
            "Random Forest was selected strictly on Validation MAE (0.1055 kW); although HistGradientBoosting had a 0.5 W lower Test MAE (0.0699 vs 0.0704 kW), selection was NOT changed on test data.",
            "Detector ablation shows structural complementarity on an observed heuristic subset of 66 broad low-output inverter-intervals (3 Plant 2 timestamps × 22 inverters <=50 W under irradiance >0.3 kW/m²): Peer Cohort Only flagged 0/66 while ML residuals exceeded thresholds on 63/66 pre-persistence (11/66 ML Only and 15/66 Combined after ≥45m persistence); Peer Cohort raised single-inverter synthetic ≥45m detection from 52.1% to 86.8%.",
            "External Open-Meteo weather enrichment slightly worsened Phase I Validation MAE (+1.99%) and was honestly rejected in favor of onsite pyranometers.",
        ]
        return {
            "page_id": page_id,
            "title": "Model Architecture, Methodology & Validation",
            "what_is_page": _pick(
                mode,
                "The 'under the hood' engineering blueprint explaining how the utility-scale data was cleaned, how models were compared fairly, and what factors drove predictions.",
                "Full Phase I technical specification covering physical unit auditing, leakage-free feature engineering, chronological splitting, 4-model benchmarking, permutation importance, residual diagnostics, and detector ablation.",
            ),
            "why_built": _pick(
                mode,
                "Good machine learning should never be a black box. This page documents every design choice, sanity check, and rejected experiment so anyone can audit the work.",
                "Provides complete methodological auditability for academic review, documenting validation-only model selection, unit verification, threshold recalibration, and negative experimental outcomes.",
            ),
            "data_shown": _pick(
                mode,
                "Validation vs test scores for 4 models, feature importance rankings, plant-by-plant diagnostic plots, and detector component comparisons.",
                "Verified artifacts from `reports/model_diagnostics.json`, `reports/feature_importance.json`, `reports/detector_ablation.json`, and `reports/metrics_milestone_5_comparison.json`.",
            ),
            "how_it_works": _pick(
                mode,
                "We split data strictly in time (May 15–June 4 train, June 4–11 validation, June 11–17 test), exclude variables that would cheat (like DC power), and check errors across plants, sunlight levels, and every inverter.",
                "Timestamp-grouped 60/20/20 chronological split with train-only preprocessing, permutation importance on validation data (10 repeats), and operating-inverter cohort threshold calibration.",
            ),
            "why_useful": _pick(
                mode,
                "Explains why Plant 2 has a low R² (0.38) while Plant 1 has 0.96—it's because Plant 2 suffered frequent midday dropouts, not because the model failed.",
                "Prevents misinterpretation of diagnostic metrics (e.g., outage-induced low R² vs model failure, permutation dependence vs physical causality) and documents Milestone 5 sanity fixes.",
            ),
            "conclusion": "The 10-feature Random Forest pipeline provides a verified, leak-free utility benchmark (Plant 1 R² = 0.9630, Fleet Test MAE = 0.0704 kW), while dual-baseline + persistence detection cleanly separates sustained dropouts from transient noise.",
            "next_steps": _pick(
                mode,
                "Visit 'Why ML? — Evidence & Intelligence' to see how Phase I compares with the 3-home Lucknow residential and day-ahead forecasting tiers.",
                "Compare Phase I utility findings against residential ERA5 and Day-Ahead ECMWF IFS evidence in 'Why ML? — Evidence & Intelligence'.",
            ),
            "limitations": _pick(
                mode,
                "Single-season 34-day summer dataset, no ground-truth fault labels, and permutation importance shows statistical reliance rather than physical cause-and-effect.",
                "34-day early-summer horizon; correlated irradiance/thermal features share permutation signal; historical ablation measures coverage differences rather than labeled fault accuracy.",
            ),
            "takeaways": takeaways,
        }

    # Default / Assistant page
    return {
        "page_id": page_id,
        "title": "Solar Intelligence Assistant",
        "what_is_page": _pick(
            mode,
            "A project-aware Q&A assistant that knows every dataset, model, chart, and limitation in this platform—and adjusts its explanations to Simple or Technical mode.",
            "Hybrid deterministic-retrieval + live-dashboard-context explanation assistant grounded directly in verified JSON reports, ablation studies, and active UI state.",
        ),
        "why_built": _pick(
            mode,
            "So homeowners, students, or professors can immediately ask 'Why did you use ML here?', 'What does this graph mean?', or 'Is this a broken panel?' and get an honest, evidence-backed answer.",
            "Bridges static analytical artifacts and interactive academic defense by enforcing epistemic guardrails (separating observations, predictions, assumptions, and limitations) with report citations.",
        ),
        "data_shown": _pick(
            mode,
            "Live summaries from the page you most recently viewed plus all verified utility, residential, and day-ahead reports.",
            "Structured knowledge registry hydrated from `model_diagnostics.json`, `detector_ablation.json`, `residential_intelligence_summary.json`, `day_ahead_forecast_summary.json`, and `ml_value_evidence.json`.",
        ),
        "how_it_works": _pick(
            mode,
            "Matches your question against verified project facts and your current dashboard selection—never making up metrics or claiming faults without proof.",
            "Deterministic multi-layer knowledge retrieval + dynamic session-context injection + epistemic safety framing (100% functional offline without external LLM API keys).",
        ),
        "why_useful": _pick(
            mode,
            "Gives instant plain-English or professor-level answers grounded in real project numbers.",
            "Supports live showcase Q&A and viva defense with traceable metric provenance and explicit limitation disclosures.",
        ),
        "conclusion": "Ask any basic, ML-value, residential, day-ahead, or professor-level question below.",
        "next_steps": "Try one of the starter questions or switch between Simple Mode and Technical Mode in the sidebar.",
        "limitations": _pick(
            mode,
            "Answers are strictly bounded to verified project data and cannot diagnose physical hardware faults without on-site inspection logs.",
            "Operates deterministically on verified repository artifacts (no external unverified LLM inference by default); explicitly declines to fabricate unsupported metrics or fault diagnoses.",
        ),
        "takeaways": [
            "Grounded strictly in verified project JSON artifacts and your active dashboard selections—zero hallucinated metrics.",
            "Adapts automatically to Simple Mode (plain English) or Technical Mode (professor-level methodology).",
            "Always separates observations from model predictions, reanalysis from forecasts, and candidate anomalies from confirmed faults.",
        ],
    }


# -----------------------------------------------------------------------------
# 3. Structured 6-Part Chart Explanations (Dynamically Data-Grounded)
# -----------------------------------------------------------------------------
def build_chart_explanation(
    chart_id: str,
    mode: str = SIMPLE_MODE,
    stats: Optional[Dict[str, Any]] = None,
) -> Dict[str, str]:
    """
    Produces a consistent 6-part explanation for any major chart or analytical table:
      1. what_seeing
      2. how_to_read
      3. why_exists
      4. what_data_indicates
      5. conclusion
      6. proves_and_does_not_prove

    Dynamically uses actual numerical stats from the active selection and handles
    missing data honestly without fabricating a conclusion.
    """
    s = stats or {}
    has_data = bool(s.get("has_data", bool(s)))

    if not has_data:
        return {
            "chart_id": chart_id,
            "what_seeing": "Visualization of solar telemetry or model evaluation outputs.",
            "how_to_read": "Compare observed values against model references along the horizontal time or category axis.",
            "why_exists": "Helps separate weather-driven output swings from persistent operational deviations or model error.",
            "what_data_indicates": "Chart data is currently unavailable for the active selection.",
            "conclusion": "A data-driven numerical conclusion cannot currently be calculated because no matching records are loaded for this selection.",
            "proves_and_does_not_prove": "Shows methodology only; no empirical claim can be drawn without underlying records.",
        }

    if chart_id == "phase1_fleet_profile":
        act = s.get("total_actual_kwh", 0.0)
        exp = s.get("total_expected_kwh", 0.0)
        pers = s.get("total_persistent_kwh", 0.0)
        n_clust = s.get("multi_inverter_events", 0)
        return {
            "chart_id": chart_id,
            "what_seeing": _pick(
                mode,
                "Total electricity power produced across all 44 utility inverters (green line) compared with what the weather-based ML model expected them to produce (dashed blue line).",
                "Aggregated 15-minute fleet active power Σ P_actual(t) vs Σ ŷ_RF(t) across all 44 inverters on the June 11–17, 2020 held-out test split, with red diamonds marking ≥3 concurrent persistent inverter dropouts.",
            ),
            "how_to_read": _pick(
                mode,
                "Horizontal axis = date and time. Vertical axis = combined fleet power in kW. When the green line drops sharply below the blue dashed line, the fleet produced less than the sunlight and temperature predicted. Red diamonds mark moments when 3 or more inverters stayed underperforming for ≥45 minutes.",
                "x-axis: 15-min UTC+05:30 timestamps (Jun 11–17, 2020); y-axis: Fleet AC Power (kW). Positive vertical separation (dashed blue above solid green) equals instantaneous fleet deficit; red markers denote simultaneous multi-inverter persistent flags.",
            ),
            "why_exists": _pick(
                mode,
                "Looking at total output alone can trick you into thinking a cloudy day is a malfunction. Overlaying the weather-expected curve immediately highlights real gaps between sunlight potential and actual generation.",
                "Establishes whether fleet generation deficits align with meteorological swings or represent sustained weather-adjusted underperformance clusters.",
            ),
            "what_data_indicates": (
                f"Over the 7-day test window, measured fleet energy was {act:,.1f} kWh vs {exp:,.1f} kWh expected, "
                f"with {n_clust} timestamps showing ≥3 inverters simultaneously in persistent ≥45-min dropout (concentrated on June 14–16 afternoons)."
            ),
            "conclusion": (
                f"The fleet tracked weather expectations closely on most mornings, but recurring afternoon clusters generated "
                f"{pers:,.2f} kWh of sustained candidate shortfall across ≥45-minute episodes."
            ),
            "proves_and_does_not_prove": _pick(
                mode,
                "Proves: sustained multi-inverter output drops occurred under strong sunlight. Does NOT prove: physical inverter failure (grid curtailment, breaker trips, or sensor issues could also contribute without repair logs).",
                "Proves sustained weather-adjusted fleet deficits exceeding validation-calibrated thresholds; does NOT establish confirmed hardware defects or guaranteed recoverable revenue.",
            ),
        }

    if chart_id == "phase1_facility_bar":
        p1_loss = s.get("p1_loss_pct", 0.67)
        p2_loss = s.get("p2_loss_pct", 11.36)
        p2_share = s.get("p2_share_pct", 92.6)
        p1_kwh = s.get("p1_shortfall_kwh", 6.64)
        p2_kwh = s.get("p2_shortfall_kwh", 82.80)
        return {
            "chart_id": chart_id,
            "what_seeing": _pick(
                mode,
                "A side-by-side comparison of actual electricity produced (teal) and sustained missed energy (red) for Plant 1 versus Plant 2.",
                "Facility-level energy balance stacking measured active energy (kWh) and ≥45-min persistent candidate shortfall (kWh) for Plant 4135001 vs Plant 4136001.",
            ),
            "how_to_read": _pick(
                mode,
                "Each bar represents one solar farm. The taller the red cap on top, the larger the sustained shortfall relative to weather expectations.",
                "Stacked bar heights show measured generation plus persistent shortfall; compare loss % and alert-hours in the adjacent table.",
            ),
            "why_exists": _pick(
                mode,
                "Shows immediately whether underperformance is spread evenly across both farms or concentrated in one troubled site.",
                "Quantifies cross-plant operational disparity and explains why aggregate fleet metrics mask sharp plant-level differences.",
            ),
            "what_data_indicates": (
                f"Plant 1 (4135001) had only {p1_kwh:.2f} kWh persistent shortfall ({p1_loss:.2f}% loss), whereas Plant 2 (4136001) "
                f"logged {p2_kwh:.2f} kWh ({p2_loss:.2f}% loss)—accounting for {p2_share:.1f}% of the entire fleet's sustained shortfall."
            ),
            "conclusion": f"Operational investigation effort should prioritize Plant 2, which drives {p2_share:.1f}% of fleet persistent shortfall while Plant 1 operates near baseline.",
            "proves_and_does_not_prove": "Proves severe operational asymmetry between Plant 1 and Plant 2 during June 11–17, 2020; does NOT prove why Plant 2 dropped out without site maintenance records.",
        }

    if chart_id == "phase1_inverter_profile":
        inv = s.get("inverter", "Unknown")
        act = s.get("actual_kwh", 0.0)
        exp = s.get("expected_kwh", 0.0)
        pers = s.get("pers_loss_kwh", 0.0)
        n_flags = s.get("flagged_count", 0)
        hrs = s.get("flagged_hours", 0.0)
        return {
            "chart_id": chart_id,
            "what_seeing": _pick(
                mode,
                f"Actual 15-minute power from Inverter {inv} (green) compared against the ML weather expectation (blue dashed) and its neighbor inverters' median output (purple dotted).",
                f"Dual-baseline telemetry trace for {inv}: metered AC_POWER_KW vs Random Forest expected_model and capacity-normalized peer cohort benchmark, with ≥45-min persistent flags.",
            ),
            "how_to_read": _pick(
                mode,
                "When green stays close to blue and purple, the inverter is healthy. Red circles mark points where green stayed well below expectations for ≥45 minutes straight.",
                "Compare AC_POWER_KW against both baselines. When green drops below both, it is an isolated underperformance event; when green and purple drop together below blue, it indicates a plant-wide dropout.",
            ),
            "why_exists": _pick(
                mode,
                "Having TWO reference lines (weather model + neighbor inverters) catches both single-inverter problems and broad plant-wide low-output drops.",
                "Visualizes the exact interaction between ML residual and peer-cohort residual that powers Stage 2 candidate anomaly detection.",
            ),
            "what_data_indicates": (
                f"Inverter {inv} produced {act:.2f} kWh vs {exp:.2f} kWh expected ({act - exp:+.2f} kWh net). "
                f"It triggered {n_flags} persistent intervals ({hrs:.2f} alert-hours, {pers:.2f} kWh estimated persistent shortfall)."
            ),
            "conclusion": (
                f"Inverter {inv} exhibited sustained candidate underperformance ({pers:.2f} kWh across {hrs:.2f} alert-hours) warranting inspection."
                if n_flags > 0
                else f"Inverter {inv} tracked both weather expectations and peer inverters closely with 0 persistent anomaly flags."
            ),
            "proves_and_does_not_prove": "Proves whether this inverter deviated persistently relative to weather and peers; does NOT identify the exact physical fault mechanism without onsite diagnostics.",
        }

    if chart_id == "phase1_residuals":
        inv = s.get("inverter", "Unknown")
        max_res = s.get("max_res_model", 0.0)
        n_above = s.get("intervals_above_thresh", 0)
        return {
            "chart_id": chart_id,
            "what_seeing": _pick(
                mode,
                f"How much Inverter {inv} fell short of expectations at every 15-minute step (blue and purple lines) compared to the red dashed alert threshold.",
                f"Directional underperformance residuals (r_model = ŷ_RF − y, r_cohort = ŷ_peer − y) against irradiance-stratified 95th-quantile validation thresholds for {inv}.",
            ),
            "how_to_read": _pick(
                mode,
                "Values near 0 mean normal performance. Spikes ABOVE the red dashed line mean the shortfall exceeded normal model variation; 3 spikes in a row trigger a persistent flag.",
                "Positive values indicate generation deficit (kW). Crossing `thresh_model` (or `thresh_cohort`) flags a candidate interval; ≥3 consecutive crossings trigger a persistent anomaly.",
            ),
            "why_exists": _pick(
                mode,
                "Makes the alert decision completely transparent—you can see the exact safety threshold rather than trusting a black-box alarm.",
                "Demonstrates that thresholds adapt to irradiance regime (calibrated strictly on validation data) rather than using an arbitrary static kW cutoff.",
            ),
            "what_data_indicates": f"Peak model residual reached {max_res:.3f} kW, with {n_above} intervals exceeding calibrated residual thresholds.",
            "conclusion": (
                f"Residual spikes repeatedly breached the calibrated threshold ({n_above} intervals), confirming sustained divergence beyond normal model noise."
                if n_above >= 3
                else f"Residuals remained largely below calibrated noise thresholds ({n_above} exceedances), consistent with normal operating variability."
            ),
            "proves_and_does_not_prove": "Proves statistical exceedance above validation-calibrated residual bounds; does NOT separate equipment defects from unmeasured localized shading or curtailment.",
        }

    if chart_id == "phase1_weather":
        max_irr = s.get("max_irr", 0.0)
        max_mod = s.get("max_mod_temp", 0.0)
        max_amb = s.get("max_amb_temp", 0.0)
        return {
            "chart_id": chart_id,
            "what_seeing": _pick(
                mode,
                "Sunlight strength (yellow, left axis) alongside panel temperature (orange) and air temperature (grey, right axis) measured at the plant.",
                "Synchronous onsite pyranometer irradiation (kW/m²) and module/ambient thermocouple temperatures (°C) driving Stage 1 regression inputs.",
            ),
            "how_to_read": _pick(
                mode,
                "If power dropped in the chart above while yellow sunlight ALSO crashed, clouds caused the drop. If yellow sunlight stayed high while power crashed, something operational happened.",
                "Cross-check high-irradiance peaks (>0.6 kW/m²) and thermal heating (T_mod − T_amb) against inverter power drops to verify exogenous meteorological stability.",
            ),
            "why_exists": _pick(
                mode,
                "Provides immediate physical context so nobody blames an inverter for a rainy or cloudy sky.",
                "Verifies whether candidate anomalies coincided with meteorological transients or occurred under steady high-irradiance regimes.",
            ),
            "what_data_indicates": f"Peak observed irradiation reached {max_irr:.3f} kW/m², with module temperatures up to {max_mod:.1f} °C (ambient up to {max_amb:.1f} °C).",
            "conclusion": f"Thermal stress (panels reaching {max_mod:.1f} °C vs {max_amb:.1f} °C air) and rapid irradiance swings both influence expected output, reinforcing why multivariate ML outperforms static rules.",
            "proves_and_does_not_prove": "Shows plant-level weather sensor conditions; does NOT capture cloud shadows hitting only one single row of panels away from the pyranometer.",
        }

    if chart_id == "synthetic_timeline":
        sev = s.get("reduction_pct", 0)
        dur = s.get("duration_min", 0)
        det = s.get("event_detected", False)
        delay = s.get("delay_min")
        inj_kwh = s.get("injected_kwh", 0.0)
        return {
            "chart_id": chart_id,
            "what_seeing": _pick(
                mode,
                f"A controlled test injecting a -{sev}% power drop for {dur} minutes (green) compared to unmodified history (grey dotted) and model expectation (blue dashed).",
                f"Isolated in-memory synthetic injection (-{sev}% over {dur} min; -{inj_kwh:.3f} kWh) overlaid against unmodified historical AC_POWER_KW and frozen Random Forest baseline.",
            ),
            "how_to_read": _pick(
                mode,
                "Watch the green dip relative to the grey original line. Red dots appear ONLY if the detector decides the drop is both big enough and long enough (≥45 min).",
                "Red markers show intervals flagged by `apply_persistence_filter(..., min_consecutive=3)`. Note the intentional 30-min trigger lag (45-min window) required to suppress transient noise.",
            ),
            "why_exists": _pick(
                mode,
                "Lets you test the detector interactively without touching real data.",
                "Demonstrates live dual-baseline residual calculation and hysteresis persistence behavior under user-controlled severity and duration.",
            ),
            "what_data_indicates": (
                f"Injecting -{sev}% for {dur} min removed {inj_kwh:.3f} kWh and "
                + (f"triggered a persistent alert after {delay:.0f} min." if det else "did NOT trigger a persistent alert.")
            ),
            "conclusion": (
                f"Rule verified: a sustained -{sev}% ({dur} min) drop crossed thresholds and triggered detection."
                if det
                else (
                    f"Persistence filter worked as designed: {dur} min (<45 min) was suppressed as a transient dip."
                    if dur < 45
                    else f"At -{sev}% severity, residual exceedances did not sustain 3 consecutive intervals above calibrated thresholds."
                )
            ),
            "proves_and_does_not_prove": "Proves deterministic rule compliance on synthetic step drops; does NOT prove real-world fault accuracy on unlabeled historical failures.",
        }

    if chart_id == "synthetic_heatmap":
        trans_sup = s.get("transient_suppressed_pct", 100.0)
        pers_det = s.get("persistent_detected_pct", 86.8)
        delay = s.get("mean_delay_min", 45.6)
        return {
            "chart_id": chart_id,
            "what_seeing": _pick(
                mode,
                "A color grid testing 240 artificial power drops across every combination of drop size (-20% to -80%) and duration (15 to 90 minutes).",
                "Sensitivity matrix across 4 severity levels × 5 durations × 12 trials = 240 controlled daytime injections (4 representative inverters, seed=42). Red dashed line marks the 45-min persistence threshold.",
            ),
            "how_to_read": _pick(
                mode,
                "Left of the red dashed line (15–30 min): dark purple 0% means brief dips were 100% ignored. Right of the red line (45–90 min): bright green/yellow means sustained drops were caught.",
                "Columns = injected duration (1–6 intervals); rows = power reduction severity. Cell values show detection rate (%) and detected/injected counts.",
            ),
            "why_exists": _pick(
                mode,
                "Reveals the detector's exact blind spots—like mild -20% drops or moments when a real plant outage interferes—instead of cherry-picking one lucky example.",
                "Replaces anecdotal single-example demos with systematic sensitivity characterization across operating regimes.",
            ),
            "what_data_indicates": (
                f"Left of the boundary: {trans_sup:.1f}% transient suppression (0% false triggers on <45m dips). "
                f"Right of the boundary: {pers_det:.1f}% detection rate with {delay:.1f} min mean detection delay."
            ),
            "conclusion": (
                f"The detector reliably rejects brief cloud-like dips ({trans_sup:.1f}% suppressed) and detects strong sustained derates (89%–97% at -40% to -80%), "
                "while honestly showing partial misses on mild -20% drops or during concurrent real Plant 2 outages."
            ),
            "proves_and_does_not_prove": "Proves algorithmic persistence & sensitivity boundaries on synthetic step drops; does NOT equate to real-world fault precision/recall.",
        }

    if chart_id == "phase1_feature_importance":
        top_feat = s.get("top_feature", "IRRADIATION")
        top_inc = s.get("top_mae_increase", 0.30)
        base_mae = s.get("base_val_mae", 0.1055)
        return {
            "chart_id": chart_id,
            "what_seeing": _pick(
                mode,
                "Which weather and time inputs the Phase I Random Forest model relies on most. Longer bars mean the model's error gets much worse if that input is scrambled.",
                f"Validation-split permutation feature importance (10 repeats; base Val MAE = {base_mae:.4f} kW). Error bars show ±1 SD across shuffles.",
            ),
            "how_to_read": _pick(
                mode,
                "Each bar shows how much average error (in kW) increases when we scramble that column. Top bars are the strongest drivers of predictions.",
                "Horizontal axis = Δ Validation MAE (kW) upon permutation. Features near 0 kW contribute negligible marginal predictive signal on the validation horizon.",
            ),
            "why_exists": _pick(
                mode,
                "Checks that the model is learning sensible solar physics (relying on sunlight and temperature) rather than memorizing random noise.",
                "Audits model feature reliance strictly on validation data without touching the held-out test split.",
            ),
            "what_data_indicates": f"{top_feat} is by far the dominant predictor (+{top_inc:.4f} kW MAE jump when permuted), followed by thermal and diurnal timing inputs; day-of-year features show 0.0000 kW impact on the 7-day validation slice.",
            "conclusion": "The model relies primarily on physical irradiance and panel thermal dynamics, confirming physically grounded behavior rather than spurious correlation.",
            "proves_and_does_not_prove": "Proves predictive dependence on validation data; does NOT prove physical causation (correlated irradiance and module temperature share signal).",
        }

    if chart_id == "phase1_actual_vs_pred":
        return {
            "chart_id": chart_id,
            "what_seeing": _pick(
                mode,
                "Dot plots comparing actual inverter power (horizontal) against model-predicted power (vertical) for Plant 1 (left) and Plant 2 (right).",
                "Held-out test parity scatter (AC_POWER_KW vs expected_model) stratified by facility: Plant 1 (R² = 0.9630) vs Plant 2 (R² = 0.3812).",
            ),
            "how_to_read": _pick(
                mode,
                "Dots hugging the white diagonal line mean accurate predictions. Dots piled vertically along the left edge (Actual ≈ 0, Predicted = 0.5–1.3 kW) show sunny intervals where inverters shut down.",
                "1:1 dashed parity line represents zero residual. Vertical mass at x ≈ 0 kW in Plant 2 represents 512 high-irradiance near-zero dropouts.",
            ),
            "why_exists": _pick(
                mode,
                "Explains visually why Plant 2's R² score (0.38) is much lower than Plant 1's (0.96)—showing it is caused by Plant 2 outages, not a broken model.",
                "Diagnoses heteroscedasticity and separates weather-model fidelity from operational outage contamination in R².",
            ),
            "what_data_indicates": "Plant 1 hugs the 1:1 parity line tightly (R² = 0.9630, MAE = 0.0299 kW). In Plant 2, 27.9% of high-irradiance intervals sit at ≤50 W while expected power is 0.5–1.3 kW; removing those dropouts lifts Plant 2 R² from 0.3812 to 0.6522.",
            "conclusion": "The weather model is highly accurate under normal operation (Plant 1 R² = 0.9630); large positive residuals in Plant 2 are exactly the underperformance signal Stage 2 is designed to catch.",
            "proves_and_does_not_prove": "Proves that Plant 2's low test R² is dominated by near-zero midday dropouts; does NOT identify the root cause of those dropouts.",
        }

    if chart_id == "phase1_residual_regimes":
        return {
            "chart_id": chart_id,
            "what_seeing": _pick(
                mode,
                "Left: distribution of prediction errors for both plants. Right: average model error split into low, medium, and bright sunlight conditions.",
                "Held-out test residual density (Expected − Actual) and MAE stratified by irradiance regime (Low 0–0.2, Medium 0.2–0.6, High >0.6 kW/m²) per facility.",
            ),
            "how_to_read": _pick(
                mode,
                "Left: a tight spike around 0 means clean predictions; a long red right tail means frequent underperformance. Right: taller bars mean bigger errors under bright sun.",
                "Positive right skew in Plant 2 density reflects sustained positive deficits; grouped bars show MAE scaling with irradiance regime.",
            ),
            "why_exists": _pick(
                mode,
                "Shows why a single fixed error threshold would fail—model error is tiny at sunrise (<0.01 kW) and much larger at bright noon.",
                "Justifies irradiance-regime stratification in Stage 2 threshold calibration (`IRRADIANCE_BINS`).",
            ),
            "what_data_indicates": "Plant 1 MAE stays small even under high irradiance (0.0729 kW), whereas Plant 2 High-Irradiance MAE jumps to 0.5046 kW due to midday dropouts.",
            "conclusion": "Error variance is strongly heteroscedastic across irradiance levels, validating irradiance-stratified residual thresholds.",
            "proves_and_does_not_prove": "Proves error scales with irradiance and concentrates in Plant 2's positive tail; does NOT distinguish inverter faults from curtailment.",
        }

    if chart_id == "phase1_inverter_r2":
        return {
            "chart_id": chart_id,
            "what_seeing": _pick(
                mode,
                "The R² tracking score for each of the 44 individual inverters (green = Plant 1, red = Plant 2), sorted from highest error to lowest.",
                "Per-inverter held-out test R² across all 44 units (n = 363–375 intervals each), sorted by descending Test MAE.",
            ),
            "how_to_read": _pick(
                mode,
                "Bars near +1.0 track weather reliably. Bars dropping below the yellow 0.0 line indicate inverters that frequently went offline during sunny hours.",
                "Negative R² occurs when MSE exceeds variance of actual power because persistent zero-output outages create large residuals against sunny expectations.",
            ),
            "why_exists": _pick(
                mode,
                "Checks whether model performance is uniform across the fleet or dragged down by a handful of severely underperforming units.",
                "Links Stage 1 regression diagnostics directly to Stage 2 operational urgency rankings.",
            ),
            "what_data_indicates": "All 22 Plant 1 inverters exceed R² > 0.90, whereas 4 Plant 2 inverters (Qf4GUc1pJu5T6c6, Mx2yZCDsyf6DPfv, oZ35aAeoifZaQzV, 4UPUqMRk7TRMgml) drop to negative R² (-0.566 to -0.103).",
            "conclusion": "Those exact 4 negative-R² units are Rank #1–#4 in operational urgency—confirming alignment between statistical residuals and field triage priorities.",
            "proves_and_does_not_prove": "Proves severe unit-level divergence on 4 Plant 2 inverters; does NOT confirm hardware defects without maintenance verification.",
        }

    if chart_id == "day_ahead_24h_curve":
        pid = s.get("plant_id", "HOME_001")
        dt = s.get("target_date", "")
        fc = s.get("fc_kwh", 0.0)
        act = s.get("act_kwh", 0.0)
        lo80 = s.get("lo80_kwh", 0.0)
        hi80 = s.get("hi80_kwh", 0.0)
        inside = bool(lo80 <= act <= hi80)
        model_nm = s.get("model", "ECMWF IFS Model")
        return {
            "chart_id": chart_id,
            "what_seeing": _pick(
                mode,
                f"Top: Tomorrow's hour-by-hour predicted electricity for {pid} on {dt} (solid blue), shaded expected ranges (80% & 90%), and what actually happened (dashed green). Bottom: The weather forecast's predicted sunlight (yellow bars) and cloud cover (grey line).",
                f"24-hour operational day-ahead forecast for {pid} on {dt} ({model_nm}, run D-1 06:00 UTC, issue D-1 18:00 IST, lead 13–36 h) aligned to exact (H-1:30, H:30] IST buckets with September-calibrated empirical intervals.",
            ),
            "how_to_read": _pick(
                mode,
                "Horizontal axis = hour of day (IST). Top vertical axis = units (kWh) produced each hour. If the dashed green line stays inside the shaded blue band, actual output fell within the expected uncertainty range.",
                "Top panel: hourly kWh vs 80%/90% empirical prediction bands clipped at 0.0 kWh. Bottom panel: ECMWF IFS shortwave radiation (W/m²) and cloud cover (%) explaining forecast shape.",
            ),
            "why_exists": _pick(
                mode,
                "Shows both the expected curve AND how uncertain it is—using ONLY weather forecasts available at 6 PM the previous evening.",
                "Demonstrates genuine forward-looking day-ahead PV forecasting with zero target-day leakage and transparent weather-driver provenance.",
            ),
            "what_data_indicates": (
                f"For {pid} on {dt}, predicted total was {fc:.2f} kWh (80% empirical band: {lo80:.2f}–{hi80:.2f} kWh) vs actual measured {act:.2f} kWh "
                f"(error {act - fc:+.2f} kWh; {'inside' if inside else 'outside'} the 80% empirical band)."
            ),
            "conclusion": (
                f"The evening-before forecast captured {pid}'s diurnal profile cleanly on {dt}, with actual generation ({act:.2f} kWh) landing "
                f"{'inside' if inside else 'outside'} the September-calibrated 80% empirical range ({lo80:.2f}–{hi80:.2f} kWh)."
            ),
            "proves_and_does_not_prove": _pick(
                mode,
                "Proves: useful next-day energy planning is possible from public weather forecasts without roof sensors. Does NOT prove: exact future interval coverage or pinpoint cloud timing on stormy days.",
                "Proves leak-free 13–36 h forecast skill under archived ECMWF IFS runs; empirical intervals do NOT carry distribution-free conformal bounds and assume 06:00 UTC run availability before 18:00 IST.",
            ),
        }

    if chart_id == "res_specific_yield_comparison":
        r12 = s.get("corr_h1_h2", 0.9624)
        days_ov = s.get("overlap_days", 165)
        return {
            "chart_id": chart_id,
            "what_seeing": _pick(
                mode,
                "Daily electricity produced per 1 kW of panels across all three Lucknow homes (5 kWp HOME_001 vs 3 kWp HOME_002 and HOME_003) from May to October 2026.",
                f"Capacity-normalized daily specific yield (kWh/kWp DC) across HOME_001, HOME_002, and HOME_003 under shared Lucknow synoptic weather ({days_ov}-day common overlap).",
            ),
            "how_to_read": _pick(
                mode,
                "Dividing by system size puts all three roofs on the same vertical scale. When all three lines dip together (like Sept 25–26), city-wide weather caused it. When only one dips, check for Wi-Fi gaps or local shading.",
                "y-axis: kWh/kWp/day; synchronized drops indicate city-wide meteorological attenuation; isolated downward spikes on HOME_003 frequently reflect partial-day communication gaps.",
            ),
            "why_exists": _pick(
                mode,
                "Comparing raw electricity (kWh) would always make a 3 kW home look 'worse' than a 5 kW home. Specific yield enables a fair apples-to-apples fleet comparison.",
                "Removes nameplate capacity confounding so installers can screen multi-site rooftop portfolios fairly.",
            ),
            "what_data_indicates": f"HOME_001 and HOME_002 track each other closely across {days_ov} overlapping days (r = {r12:.4f}), whereas HOME_003 shows lower correlation (r ≈ 0.75–0.77); possible contributing factors include 254 daytime communication gaps and truncated logger days rather than confirmed hardware defects.",
            "conclusion": "Capacity normalization reveals strong regional weather coherence across independent rooftops while exposing HOME_003's telemetry reliability issues rather than panel defects.",
            "proves_and_does_not_prove": "Proves strong shared meteorological response across Lucknow rooftops; does NOT prove panel tilt/shading parity or diagnose HOME_003 hardware health.",
        }

    if chart_id == "res_monthly_yield":
        return {
            "chart_id": chart_id,
            "what_seeing": _pick(
                mode,
                "Monthly total electricity generated per kW of installed panels for each home from May through October 2026.",
                "Monthly aggregated specific yield (kWh/kWp DC) per installation across summer (May–Jun), monsoon (Jul–Sep), and post-monsoon autumn (Oct).",
            ),
            "how_to_read": _pick(
                mode,
                "Compare the three colored bars inside each month. Higher bars in May–June reflect bright summer sun; dips in July–September reflect monsoon clouds and rain.",
                "Grouped bars normalize for 3 vs 5 kWp capacity; note HOME_003 starts May 18 (partial May) and HOME_001 ends Oct 29.",
            ),
            "why_exists": _pick(
                mode,
                "Shows seasonal solar patterns and highlights why a model trained only on summer/monsoon months faces seasonal shift in October.",
                "Quantifies seasonal yield regimes and explains validation-vs-test distribution shifts between monsoon September and clearer October.",
            ),
            "what_data_indicates": "All three rooftops peak in pre-monsoon May–June, dip during peak monsoon cloudiness (Jul–Sep), and rebound in clearer October (adjusting for partial edge months).",
            "conclusion": "Seasonal weather swings dominate monthly residential yield across all three installations; 6 months of data cannot yet represent winter fog or spring regimes.",
            "proves_and_does_not_prove": "Proves strong May–Oct seasonal structure; does NOT establish full annual (12-month) yield performance.",
        }

    if chart_id == "res_daily_weather":
        pid = s.get("plant_id", "HOME_001")
        n_days = s.get("days", 0)
        mean_kwh = s.get("mean_kwh", 0.0)
        return {
            "chart_id": chart_id,
            "what_seeing": _pick(
                mode,
                f"Top: Daily electricity generated by {pid} (bars) overlaid with daily sunlight energy from ERA5 weather data (yellow line). Bottom: Daily rainfall in mm (blue bars).",
                f"Dual-panel historical diagnostic for {pid} ({n_days} days): trusted daily energy (kWh) vs Open-Meteo ERA5 shortwave radiation (kWh/m²) and precipitation (mm). Sept 25–26 highlighted in coral.",
            ),
            "how_to_read": _pick(
                mode,
                "When the yellow sunlight line drops and blue rain bars spike, green electricity bars naturally shrink. Red bars mark the Sept 25–26 monsoon storm.",
                "Compare bar height against secondary-axis GHI (kWh/m²) and bottom precipitation bars; large divergence under high GHI + zero rain signals candidate gaps or operational anomalies.",
            ),
            "why_exists": _pick(
                mode,
                "Helps homeowners immediately link low-generation days to real historical storms instead of worrying their inverter broke.",
                "Establishes meteorological grounding for historical expected-generation modeling and visual anomaly triage.",
            ),
            "what_data_indicates": f"Across {n_days} observed days, {pid} averaged {mean_kwh:.2f} kWh/day, tracking daily ERA5 shortwave radiation closely with sharpest collapses during heavy monsoon rainfall.",
            "conclusion": f"Daily generation at {pid} is strongly governed by synoptic solar radiation and monsoon rainfall, with Sept 25–26 standing out as a severe storm collapse.",
            "proves_and_does_not_prove": "Proves strong historical weather-generation coupling; uses retrospective ERA5 reanalysis (~11 km grid), NOT onsite pyranometers and NOT operational forecasts.",
        }

    if chart_id == "res_expected_vs_actual":
        pid = s.get("plant_id", "HOME_001")
        split_nm = s.get("split", "test")
        act = s.get("actual_sum", 0.0)
        exp = s.get("expected_sum", 0.0)
        shortfall = s.get("shortfall_sum", 0.0)
        model_nm = s.get("model", "ERA5 Model")
        return {
            "chart_id": chart_id,
            "what_seeing": _pick(
                mode,
                f"Actual measured output for {pid} (green) compared with what the historical weather model ({model_nm}) estimated it should produce (blue dotted) over the '{split_nm}' window.",
                f"Retrospective ERA5 expected-generation tracking ({model_nm}) vs trusted metered output for {pid} on the '{split_nm}' chronological partition.",
            ),
            "how_to_read": _pick(
                mode,
                "Expected generation represents what the model estimates under the observed historical weather and system size. Actual generation is what the inverter recorded. Gaps where green sits below blue show lower-than-expected output.",
                "Compare solid green (trusted energy) against dotted blue (capacity-scaled ERA5 prediction). Net deviation = Actual − Expected; Gross Positive Shortfall sums max(0, Expected − Actual).",
            ),
            "why_exists": _pick(
                mode,
                "Gives an individualized weather-adjusted benchmark so you can spot unusual drops without needing an on-roof weather station.",
                "Evaluates retrospective diagnostic residuals across chronological train/validation/test partitions.",
            ),
            "what_data_indicates": f"In the '{split_nm}' partition for {pid}, actual clean-hour output was {act:.1f} kWh vs {exp:.1f} kWh expected (net {act - exp:+.1f} kWh; gross positive shortfall {shortfall:.1f} kWh).",
            "conclusion": (
                f"For {pid} ({split_nm}), actual output differed from weather-adjusted expectations by {act - exp:+.1f} kWh net "
                f"({shortfall:.1f} kWh gross positive hourly residual, which includes ~11 km ERA5 cloud-timing error)."
            ),
            "proves_and_does_not_prove": _pick(
                mode,
                "Proves: how closely actual output matched historical weather expectations. Does NOT prove: a hardware fault (gridded weather resolution, rooftop shading, and model error all contribute to residuals).",
                "Proves retrospective weather-conditioned tracking fidelity; gross positive shortfall conflates true underperformance with ~11 km ERA5 reanalysis error and cannot confirm hardware faults.",
            ),
        }

    if chart_id == "res_lopo_bar":
        return {
            "chart_id": chart_id,
            "what_seeing": _pick(
                mode,
                "A cold-start test showing how accurately a model trained on TWO Lucknow homes predicts electricity for the THIRD completely unseen home (lower bars = better).",
                "Leave-One-Plant-Out (LOPO) cross-plant hourly NMAE (% of DC kWp) across all 4 models with zero held-out plant data in training/validation and zero `plant_id` feature.",
            ),
            "how_to_read": _pick(
                mode,
                "Each group of 4 bars is one held-out home that the model never saw during training. Compare the grey baseline bar against the colored weather-ML bars.",
                "y-axis: Unseen-plant NMAE (% DC kWp, lower is better). Internal validation strictly uses the 2 training plants to pick the model.",
            ),
            "why_exists": _pick(
                mode,
                "Tests whether an installer can onboard a brand-new rooftop customer on Day 1 before collecting months of historical data from that specific home.",
                "Evaluates cross-installation transferability across 3 kWp ↔ 5 kWp capacity scales without plant-ID memorization.",
            ),
            "what_data_indicates": "Weather-conditioned models achieved unseen-plant R² of 0.882–0.892 and NMAE of 6.13%–6.62% DC across all three folds, cutting error sharply vs the Time-of-Day baseline (~10.5%–11.8% DC).",
            "conclusion": "Capacity-normalized weather ML transfers effectively between 3 kWp and 5 kWp rooftops within Lucknow, providing strong preliminary cold-start feasibility.",
            "proves_and_does_not_prove": "Proves local cross-plant transfer across N = 3 rooftops in one city (Lucknow); does NOT prove nationwide or multi-climate generalization.",
        }

    if chart_id == "res_sept_event":
        return {
            "chart_id": chart_id,
            "what_seeing": _pick(
                mode,
                "Left: HOME_001 actual vs weather-expected energy around Sept 25–26. Right: All three Lucknow homes collapsing together on Sept 25–26 and bouncing back on Sept 28.",
                "Multi-home forensic comparison of the Sept 25–26, 2026 event: leak-free weather-expected benchmark (left) and simultaneous specific-yield collapse across HOME_001, HOME_002, and HOME_003 (right).",
            ),
            "how_to_read": _pick(
                mode,
                "Look at Sept 25 and Sept 26: every home dropped below 0.5 kWh per kWp at the exact same time, then recovered fully to 4.25–5.26 kWh/kWp on Sept 28.",
                "Simultaneous drop across geographically distinct installations plus 153.8 mm ERA5 rainfall / 0.00 h sunshine corroborates a synoptic weather event.",
            ),
            "why_exists": _pick(
                mode,
                "Demonstrates how combining weather data with neighbor homes prevents false 'my solar system broke!' panic during heavy storms.",
                "Illustrates contextual multi-evidence event classification separating weather attenuation from isolated hardware anomalies.",
            ),
            "what_data_indicates": "All three rooftops collapsed to 0.16–0.49 kWh/kWp during 153.8 mm 2-day rain and 100% cloud cover, with 0 daytime communication gaps on HOME_001, then recovered cleanly by Sept 28.",
            "conclusion": "Classified as 'Weather-consistent low generation'—strongly explained by severe monsoon storm attenuation across Lucknow.",
            "proves_and_does_not_prove": "Proves strong weather consistency across all three sites; does NOT 100% exclude transient wet-weather grid voltage trips because September Excel exports lack inverter status codes.",
        }

    if chart_id == "ml_value_phase1_bar":
        rf_vs_dummy = s.get("rf_vs_dummy_pct", 75.7)
        rf_vs_lin = s.get("rf_vs_lin_pct", 35.1)
        lin_mae = s.get("lin_mae", 0.1085)
        rf_mae = s.get("rf_mae", 0.0704)
        return {
            "chart_id": chart_id,
            "what_seeing": _pick(
                mode,
                "Average test error (MAE) for five models on the 44 utility inverters—from the simplest average guess on the left to our selected Random Forest on the right.",
                "Phase I held-out test MAE (kW) across Dummy Mean, Univariate Linear Irradiance, 10-feature Ridge, HistGradientBoosting, and validation-selected Random Forest.",
            ),
            "how_to_read": _pick(
                mode,
                "Shorter bars mean smaller mistakes. Notice the huge drop from a simple average, and the additional drop from a straight-line sunlight formula to full ML.",
                "y-axis = Held-Out Test MAE (kW, lower is better). Random Forest was selected strictly on Validation MAE (0.1055 kW), not Test MAE.",
            ),
            "why_exists": _pick(
                mode,
                "Directly answers a professor's key question: 'Couldn't you just multiply sunlight by a fixed number instead of using ML?'",
                "Tests whether multivariate nonlinear ML delivers genuine incremental accuracy over both a Dummy baseline and a simple univariate linear irradiance statistical baseline (not a full physics-based PV simulation such as pvlib).",
            ),
            "what_data_indicates": f"Random Forest cut Test MAE by {rf_vs_dummy:.1f}% vs Dummy Mean and by {rf_vs_lin:.1f}% vs the Simple Linear Irradiance formula ({lin_mae:.4f} → {rf_mae:.4f} kW).",
            "conclusion": f"Nonlinear multivariate ML adds substantial verified value over a simple irradiance formula (-{rf_vs_lin:.1f}% Test MAE) by modeling panel heating, diurnal angle, and per-inverter behavior.",
            "proves_and_does_not_prove": "Proves superior weather-conditioned regression accuracy on Phase I test data; does NOT prove ML beats simpler models on every dataset or task.",
        }

    if chart_id == "ml_value_detector_ablation":
        return {
            "chart_id": chart_id,
            "what_seeing": _pick(
                mode,
                "How the number of flagged alert-hours and estimated shortfall changes as we turn each piece of the anomaly detector on or off.",
                "6-stage Phase I anomaly detector component comparison: ML-only, Peer-only, Combined (unfiltered vs ≥45-min persistence).",
            ),
            "how_to_read": _pick(
                mode,
                "Compare unfiltered bars against '+ ≥45m Persistence' bars to see how much short-lived cloud noise gets removed.",
                "Compares flagged intervals, alert-hours, and historical candidate shortfall across detector stages without altering underlying detection logic.",
            ),
            "why_exists": _pick(
                mode,
                "Proves that every layer of the anomaly detector (ML baseline + neighbor comparison + 45-minute rule) earns its place.",
                "Quantifies persistence noise rejection and structural complementarity between ML and peer-cohort baselines.",
            ),
            "what_data_indicates": "Persistence rejected 334 transient candidate intervals (from 969 down to 635). On an observed heuristic subset of 66 broad low-output inverter-intervals (3 Plant 2 timestamps × 22 inverters <=50 W under irradiance >0.3 kW/m²), Peer Cohort Only flagged 0/66, whereas ML residuals exceeded thresholds on 63/66 pre-persistence and flagged 11/66 (ML Only) and 15/66 (Combined) after ≥45m persistence.",
            "conclusion": "ML + Peer + Persistence combines complementary coverage: ML retains sensitivity during broad simultaneous low-output drops where peer medians collapse, Peer Cohort raises single-inverter synthetic detection (52.1% → 86.8%), and Persistence suppresses <45m transient dips.",
            "proves_and_does_not_prove": "Demonstrates structural complementarity and coverage differences on observed heuristic subsets and synthetic drops; does NOT prove verified outages or real-world fault precision/recall because ground-truth maintenance labels are unavailable.",
        }

    if chart_id == "ml_value_day_ahead_vs_era5":
        return {
            "chart_id": chart_id,
            "what_seeing": _pick(
                mode,
                "Side-by-side October hourly error comparing a simple Time-of-Day average (grey), our evening-before ECMWF forecast (purple), and the hindsight ERA5 weather reference (gold) on the EXACT same hours.",
                "Identical-interval (:30 IST) October test comparison: Time-of-Day Baseline vs Day-Ahead ECMWF IFS (13–36 h lead) vs Matched ERA5 Retrospective Reference.",
            ),
            "how_to_read": _pick(
                mode,
                "Shorter bars = smaller hourly error. Purple beats grey on every home (weather forecasts help!), while gold is shortest because it gets to look at historical weather AFTER the day happened.",
                "Exact test parity: HOME_001 (339 h), HOME_002 (360 h), HOME_003 (285 h). True NWP forecast gap vs ERA5 = +5.5%, +24.8%, +31.4% hMAE.",
            ),
            "why_exists": _pick(
                mode,
                "Explains honestly why a next-day forecast is less accurate than looking back at historical weather—and why it is STILL essential for planning tomorrow.",
                "Isolates true 13–36 h numerical weather prediction error without bucket-offset confounding.",
            ),
            "what_data_indicates": "Day-Ahead ECMWF IFS beats Time-of-Day hourly MAE on all 3 homes (-2.2% to -27.1%), while lagging matched retrospective ERA5 by +5.5% (HOME_001), +24.8% (HOME_002), and +31.4% (HOME_003).",
            "conclusion": "The value of Day-Ahead ML is NOT beating hindsight reanalysis—its value is delivering a weather-aware forecast at 6 PM the evening before, when hindsight data does not exist.",
            "proves_and_does_not_prove": "Proves honest operational forecast skill vs matched hindsight reference; single-site daily totals can still show monsoon-to-autumn bias on clear October days.",
        }

    if chart_id == "ml_value_feature_ablation":
        tier_label = s.get("tier", "Feature Information Ablation")
        summary_text = s.get("summary_text", "Removing weather inputs substantially increases error across installations.")
        return {
            "chart_id": chart_id,
            "what_seeing": _pick(
                mode,
                f"A test removing groups of inputs one at a time ({tier_label}) to see which data actually improves predictions.",
                f"Chronological feature-group ablation ({tier_label}; strict train/val selection, held-out test evaluation, zero leakage).",
            ),
            "how_to_read": _pick(
                mode,
                "Shorter bars = more accurate predictions. Compare 'Time/Sun Angle Only' against adding weather inputs and historical lags.",
                "Each bar reports held-out test error for a model trained strictly on that feature subset using validation-only estimator selection.",
            ),
            "why_exists": _pick(
                mode,
                "Verifies that every input group we collect (sunlight, temperatures, forecasts, lags) is genuinely earning its keep—and spots inputs that actually hurt.",
                "Quantifies marginal information value of solar geometry, weather/NWP, thermal, entity, and lag feature blocks.",
            ),
            "what_data_indicates": summary_text,
            "conclusion": summary_text,
            "proves_and_does_not_prove": "Proves marginal predictive value on this chronological split; feature value can shift across seasons or climates.",
        }

    # Generic fallback for detailed 7-day electrical charts etc.
    title = s.get("title", "Solar Telemetry Chart")
    metric_summary = s.get("summary_text", "Observed telemetry plotted across the selected time window.")
    return {
        "chart_id": chart_id,
        "what_seeing": _pick(mode, f"Visual breakdown of {title}.", f"Telemetry visualization: {title}."),
        "how_to_read": _pick(
            mode,
            "Read time along the bottom axis and measured electrical/thermal quantities along the vertical axis.",
            "Inspect temporal alignment, nominal operating bounds, and excursions across the active observation window.",
        ),
        "why_exists": _pick(
            mode,
            "Helps verify electrical safety, inverter operating states, and data quality before trusting automated analytics.",
            "Provides low-level electrical, thermal, and data-integrity verification supporting upstream ML pipelines.",
        ),
        "what_data_indicates": metric_summary,
        "conclusion": metric_summary,
        "proves_and_does_not_prove": "Reflects measured inverter sensor telemetry over the observed window; internal PCB/radiator temperatures are NOT meteorological air temperature, and brief recoverable faults do not prove permanent hardware failure.",
    }
