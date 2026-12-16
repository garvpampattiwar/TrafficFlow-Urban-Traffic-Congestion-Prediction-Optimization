"""Day 13: Apache Airflow DAG for automated daily TrafficFlow ingestion, training, and SHAP updates."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict

import pandas as pd

from trafficflow.cleaning import clean_traffic_data
from trafficflow.config import PROCESSED_DATA_DIR, RAW_DATA_DIR, REPORTS_DIR, ensure_directories
from trafficflow.data_generator import generate_raw_traffic_data
from trafficflow.explainability import compute_shap_analysis
from trafficflow.features import build_feature_matrix, get_feature_columns
from trafficflow.models.lstm_model import train_and_evaluate_lstm
from trafficflow.models.tabular import train_and_evaluate_tabular_models
from trafficflow.split import chronological_split


def task_ingest_traffic_data(**_context: Any) -> str:
    """Ingest or refresh raw urban probe traffic data."""
    ensure_directories()
    raw_path = RAW_DATA_DIR / "urban_traffic_raw.csv"
    generate_raw_traffic_data(num_days=60, save_path=raw_path)
    return str(raw_path)


def task_clean_and_validate_geodata(**_context: Any) -> str:
    """Run GeoPandas spatial anomaly filtering, outlier removal, and causal imputation."""
    raw_df = pd.read_csv(RAW_DATA_DIR / "urban_traffic_raw.csv")
    clean_df, audit = clean_traffic_data(raw_df, save_processed=True)
    return f"cleaned={len(clean_df)};anomalies={audit.spatial_anomalies_removed + audit.speed_outliers_flagged}"


def task_engineer_leakage_free_features(**_context: Any) -> str:
    """Compute temporal, spatial, weather, and strictly causal lag features."""
    clean_df = pd.read_parquet(PROCESSED_DATA_DIR / "traffic_cleaned.parquet")
    feat_df, _ = build_feature_matrix(clean_df, drop_warmup_hours=24)
    feat_path = PROCESSED_DATA_DIR / "traffic_features.parquet"
    feat_df.to_parquet(feat_path, index=False)
    return str(feat_path)


def task_train_tabular_and_lstm(**_context: Any) -> Dict[str, Any]:
    """Train Baseline, Random Forest, XGBoost, and PyTorch LSTM on chronological splits."""
    feat_df = pd.read_parquet(PROCESSED_DATA_DIR / "traffic_features.parquet")
    feature_cols = get_feature_columns()
    train_df, val_df, test_df, _ = chronological_split(feat_df, time_col="timestamp")
    tabular_bundle = train_and_evaluate_tabular_models(train_df, val_df, test_df, feature_cols, save_artifacts=True)
    lstm_bundle = train_and_evaluate_lstm(train_df, val_df, test_df, feature_cols, epochs=12, save_artifacts=True)
    return {
        "xgb_rmse": tabular_bundle["reg_metrics"]["XGBoost"]["rmse"],
        "lstm_rmse": lstm_bundle["reg_metrics"]["rmse"],
    }


def task_compute_shap_and_publish(**_context: Any) -> str:
    """Generate SHAP explainability artifacts and refresh report registry."""
    import joblib

    feat_df = pd.read_parquet(PROCESSED_DATA_DIR / "traffic_features.parquet")
    feature_cols = get_feature_columns()
    _, _, test_df, _ = chronological_split(feat_df, time_col="timestamp")
    bundle = joblib.load(Path(REPORTS_DIR).parent / "models" / "tabular_models.joblib")
    compute_shap_analysis(bundle["xgb_reg"], test_df, feature_cols, sample_size=1000, save_artifacts=True)
    return "published"


try:
    from airflow import DAG
    from airflow.operators.python import PythonOperator

    default_args = {
        "owner": "trafficflow-ds",
        "depends_on_past": False,
        "email_on_failure": False,
        "retries": 2,
        "retry_delay": timedelta(minutes=5),
    }

    with DAG(
        dag_id="trafficflow_daily_retraining_pipeline",
        default_args=default_args,
        description="Automated ingestion, GeoPandas cleaning, leakage-free feature engineering, ML/LSTM training & SHAP",
        schedule="@daily",
        start_date=datetime(2026, 10, 1),
        catchup=False,
        tags=["trafficflow", "geospatial", "xgboost", "lstm", "shap"],
    ) as dag:
        ingest = PythonOperator(task_id="ingest_traffic_data", python_callable=task_ingest_traffic_data)
        clean = PythonOperator(task_id="clean_and_validate_geodata", python_callable=task_clean_and_validate_geodata)
        features = PythonOperator(
            task_id="engineer_leakage_free_features", python_callable=task_engineer_leakage_free_features
        )
        train_models = PythonOperator(task_id="train_tabular_and_lstm", python_callable=task_train_tabular_and_lstm)
        shap_publish = PythonOperator(
            task_id="compute_shap_and_publish", python_callable=task_compute_shap_and_publish
        )

        ingest >> clean >> features >> train_models >> shap_publish

except ImportError:
    # Allows importing and unit-testing task callables in environments without apache-airflow installed.
    dag = None
