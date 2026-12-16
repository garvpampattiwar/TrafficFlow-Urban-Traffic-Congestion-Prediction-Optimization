"""End-to-end automated ML & geospatial data pipeline for TrafficFlow."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

from trafficflow.cleaning import clean_traffic_data
from trafficflow.config import RAW_DATA_DIR, REPORTS_DIR, ensure_directories
from trafficflow.data_generator import generate_raw_traffic_data
from trafficflow.explainability import compute_shap_analysis
from trafficflow.features import build_feature_matrix
from trafficflow.models.lstm_model import train_and_evaluate_lstm
from trafficflow.models.tabular import train_and_evaluate_tabular_models
from trafficflow.split import chronological_split


def run_full_pipeline(
    num_days: int = 60,
    lstm_epochs: int = 16,
    force_regenerate: bool = False,
    raw_csv_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Execute the full TrafficFlow pipeline from raw ingestion through SHAP explainability.
    """
    ensure_directories()
    raw_path = raw_csv_path or (RAW_DATA_DIR / "urban_traffic_raw.csv")

    if force_regenerate or not raw_path.exists():
        raw_df = generate_raw_traffic_data(num_days=num_days, save_path=raw_path)
    else:
        raw_df = pd.read_csv(raw_path)

    clean_df, audit = clean_traffic_data(raw_df, save_processed=True)
    feat_df, feature_cols = build_feature_matrix(clean_df, drop_warmup_hours=24)

    train_df, val_df, test_df, boundaries = chronological_split(
        feat_df, time_col="timestamp", train_frac=0.70, val_frac=0.15
    )

    tabular_bundle = train_and_evaluate_tabular_models(
        train_df, val_df, test_df, feature_cols, save_artifacts=True
    )

    lstm_bundle = train_and_evaluate_lstm(
        train_df,
        val_df,
        test_df,
        feature_cols,
        seq_len=12,
        epochs=lstm_epochs,
        save_artifacts=True,
    )

    shap_bundle = compute_shap_analysis(
        tabular_bundle["reg_models"]["XGBoost"],
        test_df,
        feature_cols,
        sample_size=1200,
        save_artifacts=True,
    )

    summary = {
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "cleaning_audit": audit.to_dict(),
        "feature_count": len(feature_cols),
        "split_boundaries": {
            "train_start": boundaries.train_start.isoformat(),
            "train_end": boundaries.train_end.isoformat(),
            "val_start": boundaries.val_start.isoformat(),
            "val_end": boundaries.val_end.isoformat(),
            "test_start": boundaries.test_start.isoformat(),
            "test_end": boundaries.test_end.isoformat(),
            "train_rows": boundaries.train_rows,
            "val_rows": boundaries.val_rows,
            "test_rows": boundaries.test_rows,
        },
        "tabular_regression_metrics": tabular_bundle["reg_metrics"],
        "tabular_classification_metrics": tabular_bundle["clf_metrics"],
        "lstm_regression_metrics": lstm_bundle["reg_metrics"],
        "lstm_classification_metrics": lstm_bundle["clf_metrics"],
        "top_5_shap_features": shap_bundle["global_importance"].head(5).to_dict(orient="records"),
    }

    with open(REPORTS_DIR / "pipeline_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run TrafficFlow end-to-end training & evaluation pipeline.")
    parser.add_argument("--days", type=int, default=60, help="Days of traffic history to simulate if raw CSV missing.")
    parser.add_argument("--lstm-epochs", type=int, default=16, help="Training epochs for PyTorch TrafficLSTM.")
    parser.add_argument("--regenerate", action="store_true", help="Force regenerate raw traffic dataset.")
    args = parser.parse_args()

    summary = run_full_pipeline(
        num_days=args.days,
        lstm_epochs=args.lstm_epochs,
        force_regenerate=args.regenerate,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
