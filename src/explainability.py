"""
Model Explainability Module — Permutation Feature Importance
Project: Adaptive Solar Performance & Loss Intelligence

Computes MAE-based permutation feature importance strictly on the validation
partition using the existing trained Random Forest pipeline and original raw
feature columns.

Methodological Safeguards:
- Evaluated strictly on validation data (never the held-out test set).
- Measures predictive dependence of the fitted model on each predictor, NOT
  causal physical effect (correlated predictors such as MODULE_TEMPERATURE,
  AMBIENT_TEMPERATURE, TEMP_DIFF, and IRRADIATION share predictive signal).
- Fully deterministic via fixed random_state and optional deterministic
  validation subsampling.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline


FEATURE_DOMAIN_DESCRIPTIONS: Dict[str, str] = {
    "IRRADIATION": (
        "Onsite plane-of-array pyranometer irradiance (kW/m²). Physically drives "
        "photovoltaic photocurrent generation; permuting it removes the primary "
        "energy input signal."
    ),
    "PLANT_ID": (
        "Facility identifier distinguishing Plant 1 (4135001) and Plant 2 (4136001). "
        "Captures systemic operational and availability differences between the two "
        "plants, including Plant 2's higher daytime dropout prevalence."
    ),
    "MODULE_TEMPERATURE": (
        "Back-of-module thermocouple temperature (°C). Strongly co-varies with solar "
        "heating and captures silicon cell efficiency derating under elevated thermal load."
    ),
    "TEMP_DIFF": (
        "Thermal differential (MODULE_TEMPERATURE - AMBIENT_TEMPERATURE, °C). Acts "
        "as an independent proxy for solar irradiance absorption and convective wind cooling."
    ),
    "AMBIENT_TEMPERATURE": (
        "Ambient air temperature (°C) at the plant weather station. Provides thermal "
        "context alongside module heating and seasonal diurnal weather patterns."
    ),
    "sin_time_of_day": (
        "Sine cyclical encoding of fractional hour-of-day. Encodes morning-vs-afternoon "
        "solar azimuth asymmetry, shading patterns, and inverter thermal lag."
    ),
    "cos_time_of_day": (
        "Cosine cyclical encoding of fractional hour-of-day. Encodes proximity to "
        "solar noon versus dawn/dusk solar elevation angles."
    ),
    "sin_day_of_year": (
        "Sine cyclical encoding of calendar day-of-year. Captures slow intra-month "
        "seasonal drift and weather regime shifts across the 34-day study window."
    ),
    "cos_day_of_year": (
        "Cosine cyclical encoding of calendar day-of-year. Complements sin_day_of_year "
        "for smooth temporal encoding across calendar boundaries."
    ),
    "SOURCE_KEY": (
        "Inverter identity categorical embedding across 44 Growatt MIC 1500TL-X units. "
        "Captures inverter-specific effective peak capacity, string mismatch, and "
        "historical performance baseline."
    ),
}


def compute_permutation_feature_importance(
    pipeline: Pipeline,
    val_df: pd.DataFrame,
    features: List[str],
    target_col: str = "AC_POWER_KW",
    n_repeats: int = 10,
    random_state: int = 42,
    max_samples: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Computes MAE-based permutation feature importance on the validation partition.

    Parameters
    ----------
    pipeline : Pipeline
        Fitted scikit-learn pipeline expecting the original `features` columns.
    val_df : pd.DataFrame
        Validation partition dataframe. Must not be the held-out test partition.
    features : List[str]
        Original model feature columns (before ColumnTransformer expansion).
    target_col : str, default='AC_POWER_KW'
        Canonical target column in kW.
    n_repeats : int, default=10
        Number of random permutations per feature.
    random_state : int, default=42
        Deterministic random seed for subsampling and permutation repeats.
    max_samples : int, optional
        If provided and smaller than len(val_df), deterministically subsamples
        `max_samples` rows from `val_df` using `random_state`.

    Returns
    -------
    Dict[str, Any]
        Structured explainability payload with baseline MAE, ranked feature
        importances (MAE increase in kW and %), and top-5 explanations.
    """
    if len(val_df) == 0:
        raise ValueError("Validation dataframe is empty.")
    missing_cols = [c for c in features + [target_col] if c not in val_df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns for permutation importance: {missing_cols}")

    eval_df = val_df.copy()
    subsampled = False
    if max_samples is not None and max_samples < len(eval_df):
        eval_df = eval_df.sample(n=max_samples, random_state=random_state).copy()
        subsampled = True

    X_val = eval_df[features].copy()
    y_val = eval_df[target_col].astype(float)

    baseline_pred = pipeline.predict(X_val)
    baseline_mae = float(mean_absolute_error(y_val, baseline_pred))

    # neg_mean_absolute_error: score = -MAE, so (baseline_score - perm_score) = MAE_perm - MAE_base
    perm = permutation_importance(
        estimator=pipeline,
        X=X_val,
        y=y_val,
        scoring="neg_mean_absolute_error",
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=1,
    )

    raw_rows = []
    for idx, feat in enumerate(features):
        imp_mean = float(perm.importances_mean[idx])
        imp_std = float(perm.importances_std[idx])
        rel_pct = (imp_mean / baseline_mae * 100.0) if baseline_mae > 0 else 0.0
        raw_rows.append(
            {
                "feature": feat,
                "mae_increase_kw": round(imp_mean, 6),
                "mae_increase_w": round(imp_mean * 1000.0, 2),
                "mae_increase_std_kw": round(imp_std, 6),
                "mae_increase_std_w": round(imp_std * 1000.0, 2),
                "relative_mae_increase_pct": round(rel_pct, 2),
                "permuted_mae_kw": round(baseline_mae + imp_mean, 6),
            }
        )

    # Sort descending by mean MAE increase
    raw_rows.sort(key=lambda r: r["mae_increase_kw"], reverse=True)
    positive_total = sum(max(0.0, r["mae_increase_kw"]) for r in raw_rows)

    ranked_features = []
    for rank_idx, row in enumerate(raw_rows, start=1):
        share_pct = (
            max(0.0, row["mae_increase_kw"]) / positive_total * 100.0
            if positive_total > 0
            else 0.0
        )
        row["rank"] = rank_idx
        row["positive_importance_share_pct"] = round(share_pct, 2)
        ranked_features.append(row)

    top_5_explanations = []
    for row in ranked_features[:5]:
        feat = row["feature"]
        top_5_explanations.append(
            {
                "rank": row["rank"],
                "feature": feat,
                "mae_increase_kw": row["mae_increase_kw"],
                "mae_increase_w": row["mae_increase_w"],
                "relative_mae_increase_pct": row["relative_mae_increase_pct"],
                "explanation": FEATURE_DOMAIN_DESCRIPTIONS.get(
                    feat,
                    f"Model predictive dependence on {feat} measured via validation MAE degradation.",
                ),
            }
        )

    return {
        "method": "permutation_importance",
        "scoring": "neg_mean_absolute_error (reported as MAE increase in kW when feature is permuted)",
        "partition": "validation",
        "n_samples_evaluated": int(len(eval_df)),
        "total_validation_samples": int(len(val_df)),
        "subsampled": subsampled,
        "n_repeats": int(n_repeats),
        "random_state": int(random_state),
        "baseline_val_mae_kw": round(baseline_mae, 6),
        "baseline_val_mae_w": round(baseline_mae * 1000.0, 2),
        "methodology_note": (
            "Permutation importance quantifies predictive dependence of the fitted Random Forest "
            "pipeline on each input feature on the chronological validation split (Jun 4-11, 2020). "
            "It does NOT measure causal physical effect: correlated predictors (such as IRRADIATION, "
            "MODULE_TEMPERATURE, AMBIENT_TEMPERATURE, and TEMP_DIFF) share mutual information, which "
            "can split or attenuate individual permutation scores. Final held-out test performance "
            "was never used to select or prune features."
        ),
        "ranked_features": ranked_features,
        "top_5_explanations": top_5_explanations,
    }


def save_feature_importance_chart(
    importance_payload: Dict[str, Any],
    output_path: Path | str,
) -> Path:
    """
    Renders and saves a publication-quality dark-theme horizontal bar chart
    of MAE-based permutation feature importance with +/- 1 std error bars.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ranked = importance_payload["ranked_features"]
    # Plot most important at top
    ordered = list(reversed(ranked))
    labels = [r["feature"] for r in ordered]
    values = [r["mae_increase_kw"] for r in ordered]
    stds = [r["mae_increase_std_kw"] for r in ordered]

    fig, ax = plt.subplots(figsize=(10.5, 5.8), dpi=180)
    fig.patch.set_facecolor("#0b1114")
    ax.set_facecolor("#111b20")

    colors = []
    for r in ordered:
        if r["rank"] == 1:
            colors.append("#f59e0b")  # Solar Amber for #1
        elif r["rank"] <= 5:
            colors.append("#38bdf8")  # Sky Cyan for top 5
        else:
            colors.append("#475569")  # Muted Slate for lower ranks

    y_pos = np.arange(len(labels))
    bars = ax.barh(
        y_pos,
        values,
        xerr=stds,
        height=0.64,
        color=colors,
        edgecolor="#1e293b",
        linewidth=0.8,
        error_kw=dict(ecolor="#e2e8f0", elinewidth=1.2, capsize=3.5, alpha=0.85),
    )

    ax.axvline(0.0, color="#64748b", linewidth=1.0, linestyle="--", alpha=0.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, color="#f1f5f9", fontsize=10, fontweight="normal")
    ax.set_xlabel(
        "Validation MAE Increase When Feature Is Permuted (kW)",
        color="#cbd5e1",
        fontsize=10.5,
        labelpad=8,
    )

    base_mae = importance_payload["baseline_val_mae_kw"]
    n_rep = importance_payload["n_repeats"]
    n_samp = importance_payload["n_samples_evaluated"]
    fig.suptitle(
        "Random Forest Permutation Feature Importance (Validation Split, MAE Scoring)",
        color="#ffffff",
        fontsize=12.8,
        fontweight="bold",
        x=0.05,
        ha="left",
        y=0.965,
    )
    fig.text(
        0.05,
        0.915,
        f"Baseline Val MAE = {base_mae:.4f} kW ({base_mae*1000:.1f} W)  |  "
        f"n = {n_samp:,} validation rows  |  {n_rep} repeats  |  seed = {importance_payload['random_state']}",
        color="#94a3b8",
        fontsize=9,
    )

    max_val = max(max(v + s for v, s in zip(values, stds)), 0.01)
    min_val = min(0.0, min(v - s for v, s in zip(values, stds)))
    ax.set_xlim(min_val - max_val * 0.05, max_val * 1.24)

    for bar, r in zip(bars, ordered):
        val = r["mae_increase_kw"]
        std = r["mae_increase_std_kw"]
        x_text = max(val + std, 0.0) + max_val * 0.018
        ax.text(
            x_text,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:+.4f} kW ({val*1000:+.1f} W)",
            va="center",
            ha="left",
            color="#e2e8f0",
            fontsize=8.8,
        )

    ax.grid(axis="x", color="#334155", linestyle=":", linewidth=0.7, alpha=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", colors="#94a3b8", labelsize=9.5)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    for spine in ["bottom", "left"]:
        ax.spines[spine].set_color("#334155")

    fig.text(
        0.05,
        0.015,
        "Note: Measures predictive dependence of the fitted model, not physical causation. "
        "Correlated thermal/irradiance inputs share signal. Held-out test data was not used.",
        color="#94a3b8",
        fontsize=7.9,
        style="italic",
    )

    plt.tight_layout(rect=[0.0, 0.04, 1.0, 0.89])
    fig.savefig(out_path, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path
