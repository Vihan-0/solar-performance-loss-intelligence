"""
Priority 1: Model Explainability Execution Script
Project: Adaptive Solar Performance & Loss Intelligence

Computes MAE-based permutation feature importance on the chronological
validation split using the saved Random Forest pipeline (`models/best_solar_model.joblib`).

Outputs:
- reports/feature_importance.json
- reports/figures/feature_importance.png
"""

import json
import sys
from pathlib import Path
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.explainability import (
    compute_permutation_feature_importance,
    save_feature_importance_chart,
)
from src.train import create_chronological_splits, load_model_artifact

DATA_PATH = REPO_ROOT / "data" / "processed" / "combined_model_ready.parquet"
MODEL_PATH = REPO_ROOT / "models" / "best_solar_model.joblib"
OUT_JSON = REPO_ROOT / "reports" / "feature_importance.json"
OUT_CHART = REPO_ROOT / "reports" / "figures" / "feature_importance.png"


def main() -> None:
    print("=" * 80)
    print("PRIORITY 1: PERMUTATION FEATURE IMPORTANCE (VALIDATION SET, MAE SCORING)")
    print("=" * 80)

    pipeline, meta = load_model_artifact(MODEL_PATH)
    features = meta.get("features") or (
        meta["numerical_features"] + meta["categorical_features"]
    )
    target_col = meta.get("target", "AC_POWER_KW")

    df = pd.read_parquet(DATA_PATH)
    _, val_df, _, split_meta = create_chronological_splits(
        df, timestamp_col="TIMESTAMP", train_ratio=0.60, val_ratio=0.20, test_ratio=0.20
    )

    print(
        f"Model: {meta.get('model_name')} | Features ({len(features)}): {features}\n"
        f"Validation Partition: {len(val_df):,} rows "
        f"({split_meta['val']['start']} to {split_meta['val']['end']})"
    )

    payload = compute_permutation_feature_importance(
        pipeline=pipeline,
        val_df=val_df,
        features=features,
        target_col=target_col,
        n_repeats=10,
        random_state=42,
        max_samples=None,
    )
    payload["model_name"] = meta.get("model_name", "Baseline (RandomForest)")
    payload["validation_window"] = {
        "start": split_meta["val"]["start"],
        "end": split_meta["val"]["end"],
        "timestamps_count": split_meta["val"]["timestamps_count"],
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    save_feature_importance_chart(payload, OUT_CHART)

    print(
        f"\nBaseline Validation MAE: {payload['baseline_val_mae_kw']:.4f} kW "
        f"({payload['baseline_val_mae_w']:.1f} W)\n"
    )
    print(f"{'Rank':<5} | {'Feature':<22} | {'MAE +kW':<10} | {'Std +kW':<10} | {'Rel +MAE %':<10}")
    print("-" * 70)
    for row in payload["ranked_features"]:
        print(
            f"{row['rank']:<5} | {row['feature']:<22} | {row['mae_increase_kw']:+10.5f} | "
            f"{row['mae_increase_std_kw']:10.5f} | {row['relative_mae_increase_pct']:+9.2f}%"
        )

    print("\nTop 5 Influential Features:")
    for item in payload["top_5_explanations"]:
        print(f"  {item['rank']}. {item['feature']} ({item['mae_increase_kw']:+.4f} kW): {item['explanation']}")

    print(f"\nSaved JSON:  {OUT_JSON}")
    print(f"Saved Chart: {OUT_CHART}")


if __name__ == "__main__":
    main()
