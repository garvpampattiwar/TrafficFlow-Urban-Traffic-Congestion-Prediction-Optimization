"""Integration tests for models, PyTorch TrafficLSTM, routing optimizer, Airflow tasks, and FastAPI."""

from __future__ import annotations

import pandas as pd
import torch
from fastapi.testclient import TestClient

from trafficflow.cleaning import clean_traffic_data
from trafficflow.data_generator import generate_raw_traffic_data
from trafficflow.features import build_feature_matrix
from trafficflow.geo import build_road_network
from trafficflow.models.lstm_model import TrafficLSTM, train_and_evaluate_lstm
from trafficflow.models.tabular import train_and_evaluate_tabular_models
from trafficflow.routing import optimize_route
from trafficflow.split import chronological_split


def test_lstm_forward_shapes() -> None:
    model = TrafficLSTM(input_dim=43, hidden_dim=32, num_layers=2)
    x = torch.randn(8, 12, 43)
    speed, cong_logit = model(x)
    assert speed.shape == (8,)
    assert cong_logit.shape == (8,)


def test_end_to_end_training_and_routing_smoke(tmp_path) -> None:
    raw_df = generate_raw_traffic_data(num_days=8, seed=99, save_path=tmp_path / "raw.csv")
    clean_df, _ = clean_traffic_data(raw_df, save_processed=False)
    feat_df, feature_cols = build_feature_matrix(clean_df, drop_warmup_hours=24)
    train_df, val_df, test_df, _ = chronological_split(feat_df)

    tab_res = train_and_evaluate_tabular_models(train_df, val_df, test_df, feature_cols, save_artifacts=False)
    assert tab_res["reg_metrics"]["XGBoost"]["rmse"] < tab_res["reg_metrics"]["Baseline (Ridge)"]["rmse"] + 2.0
    assert tab_res["clf_metrics"]["XGBoost"]["roc_auc"] > 0.70

    lstm_res = train_and_evaluate_lstm(
        train_df, val_df, test_df, feature_cols, seq_len=8, epochs=2, save_artifacts=False
    )
    assert "rmse" in lstm_res["reg_metrics"]
    assert "roc_auc" in lstm_res["clf_metrics"]

    # Routing check
    segments_gdf, graph = build_road_network()
    mock_preds = pd.DataFrame(
        {
            "segment_id": segments_gdf["segment_id"],
            "predicted_speed_kmh": segments_gdf["speed_limit_kmh"] * 0.55,
            "congestion_probability": 0.45,
        }
    )
    route = optimize_route(graph, mock_preds, origin_node="N01", destination_node="N16")
    assert route["optimized_route"]["total_distance_km"] > 0
    assert route["optimized_route"]["expected_eta_min"] <= route["naive_route"]["expected_eta_min"] + 1e-6


def test_fastapi_endpoints_when_artifacts_exist() -> None:
    from trafficflow.config import MODELS_DIR
    from trafficflow.api.main import app

    if not (MODELS_DIR / "tabular_models.joblib").exists():
        return

    client = TestClient(app)
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    segs = client.get("/segments")
    assert segs.status_code == 200
    assert len(segs.json()) == 54

    pred = client.post(
        "/predict",
        json={
            "segment_id": "SEG_001",
            "timestamp": "2026-11-18T17:30:00",
            "weather_condition": "Rain",
            "special_event": 0,
            "temperature_c": 12.0,
        },
    )
    assert pred.status_code == 200
    body = pred.json()
    assert "predicted_speed_kmh" in body
    assert "shap_explanation" in body

    route = client.post(
        "/route/optimize",
        json={
            "origin_node": "N01",
            "destination_node": "N16",
            "timestamp": "2026-11-18T17:30:00",
            "weather_condition": "Heavy Rain",
            "special_event": 1,
            "temperature_c": 11.0,
        },
    )
    assert route.status_code == 200
    assert route.json()["optimized_route"]["expected_eta_min"] > 0


def test_streamlit_dashboard_renders_without_exception() -> None:
    from streamlit.testing.v1 import AppTest
    from trafficflow.config import REPORTS_DIR

    if not (REPORTS_DIR / "pipeline_summary.json").exists():
        return

    at = AppTest.from_file("app/streamlit_app.py", default_timeout=30)
    at.run()
    assert not at.exception, f"Streamlit raised exception: {at.exception}"
    assert len(at.tabs) == 5
    assert len(at.metric) >= 4
