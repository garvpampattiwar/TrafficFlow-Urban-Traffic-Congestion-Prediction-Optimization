"""Day 14: Comprehensive SHAP explainability analysis for XGBoost traffic models."""

from __future__ import annotations

import json
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import shap

from trafficflow.config import CITY_CONFIG, REPORTS_DIR, ensure_directories


def compute_shap_analysis(
    xgb_reg_model: Any,
    test_df: pd.DataFrame,
    feature_cols: List[str],
    sample_size: int = 1200,
    save_artifacts: bool = True,
) -> Dict[str, Any]:
    """
    Compute TreeSHAP global importance, district-level breakdowns, and sampled
    feature-impact records on the chronological test set.
    """
    ensure_directories()
    rng = np.random.default_rng(CITY_CONFIG.random_seed)

    n = min(sample_size, len(test_df))
    idx = np.sort(rng.choice(len(test_df), size=n, replace=False))
    sample_df = test_df.iloc[idx].copy()
    X_sample = sample_df[feature_cols].to_numpy(dtype=np.float32)

    explainer = shap.TreeExplainer(xgb_reg_model)
    shap_values = explainer.shap_values(X_sample)
    if isinstance(shap_values, list):
        shap_values = shap_values[0]

    mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
    mean_signed_shap = np.mean(shap_values, axis=0)

    global_importance = (
        pd.DataFrame(
            {
                "feature": feature_cols,
                "mean_abs_shap": np.round(mean_abs_shap, 4),
                "mean_signed_shap": np.round(mean_signed_shap, 4),
            }
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    # District-level SHAP breakdown for top 10 features
    top_features = global_importance["feature"].head(10).tolist()
    top_indices = [feature_cols.index(f) for f in top_features]

    district_rows = []
    if "district_id" in sample_df.columns:
        for dist_id, d_mask in sample_df.groupby("district_id").groups.items():
            pos = [sample_df.index.get_loc(i) for i in d_mask]
            dist_abs = np.mean(np.abs(shap_values[pos][:, top_indices]), axis=0)
            for fname, val in zip(top_features, dist_abs):
                district_rows.append(
                    {"district_id": dist_id, "feature": fname, "mean_abs_shap": round(float(val), 4)}
                )
    district_shap_df = pd.DataFrame(district_rows)

    # Beeswarm-ready long-form sample (top 12 features x up to 350 rows)
    bee_features = global_importance["feature"].head(12).tolist()
    bee_rows = min(350, len(sample_df))
    bee_records = []
    for fname in bee_features:
        col_idx = feature_cols.index(fname)
        vals = X_sample[:bee_rows, col_idx]
        s_vals = shap_values[:bee_rows, col_idx]
        v_min, v_max = float(np.min(vals)), float(np.max(vals))
        denom = (v_max - v_min) if (v_max - v_min) > 1e-8 else 1.0
        for v, sv in zip(vals, s_vals):
            bee_records.append(
                {
                    "feature": fname,
                    "feature_value": round(float(v), 4),
                    "normalized_value": round(float((v - v_min) / denom), 4),
                    "shap_value": round(float(sv), 4),
                }
            )
    beeswarm_df = pd.DataFrame(bee_records)

    base_value = float(np.ravel(explainer.expected_value)[0])

    if save_artifacts:
        global_importance.to_csv(REPORTS_DIR / "shap_global_importance.csv", index=False)
        district_shap_df.to_csv(REPORTS_DIR / "shap_district_importance.csv", index=False)
        beeswarm_df.to_parquet(REPORTS_DIR / "shap_beeswarm_sample.parquet", index=False)
        with open(REPORTS_DIR / "shap_metadata.json", "w", encoding="utf-8") as f:
            json.dump({"base_value": round(base_value, 4), "sample_size": n}, f, indent=2)

    return {
        "base_value": base_value,
        "global_importance": global_importance,
        "district_importance": district_shap_df,
        "beeswarm": beeswarm_df,
    }


def explain_single_prediction(
    xgb_reg_model: Any,
    x_row: pd.DataFrame,
    feature_cols: List[str],
    top_k: int = 8,
) -> Dict[str, Any]:
    """Compute local TreeSHAP contributions for a single segment prediction."""
    explainer = shap.TreeExplainer(xgb_reg_model)
    X_mat = x_row[feature_cols].to_numpy(dtype=np.float32)
    shap_vals = explainer.shap_values(X_mat)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[0]
    row_shap = shap_vals[0]
    base_val = float(np.ravel(explainer.expected_value)[0])

    contributions = []
    for fname, val, sv in zip(feature_cols, X_mat[0], row_shap):
        contributions.append(
            {
                "feature": fname,
                "feature_value": round(float(val), 4),
                "shap_value": round(float(sv), 4),
                "abs_shap": abs(float(sv)),
            }
        )
    contributions.sort(key=lambda d: d["abs_shap"], reverse=True)
    for item in contributions:
        item.pop("abs_shap", None)

    return {
        "base_value_kmh": round(base_val, 2),
        "predicted_speed_kmh": round(float(base_val + np.sum(row_shap)), 2),
        "top_contributions": contributions[:top_k],
    }
