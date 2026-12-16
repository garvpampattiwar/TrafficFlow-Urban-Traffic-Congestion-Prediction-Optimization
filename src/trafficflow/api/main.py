"""Day 12: FastAPI REST API decoupling predictive models & routing from the Streamlit UI."""

from __future__ import annotations

from typing import Any, Dict, List, Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from trafficflow.config import REPORTS_DIR
from trafficflow.geo import build_districts_gdf, build_intersections_gdf, build_road_network
from trafficflow.inference import (
    load_reports,
    predict_network_state,
    predict_segment_with_explanation,
)
from trafficflow.routing import optimize_route

app = FastAPI(
    title="TrafficFlow Prediction & Routing API",
    description="REST API for urban congestion prediction, SHAP local explanations, and congestion-aware routing.",
    version="1.0.0",
)


class SegmentPredictRequest(BaseModel):
    segment_id: str = Field(..., examples=["SEG_001"])
    timestamp: str = Field(..., examples=["2026-11-18T08:30:00"])
    weather_condition: Literal["Clear", "Rain", "Heavy Rain", "Fog"] = "Clear"
    special_event: int = Field(0, ge=0, le=1)
    temperature_c: float = 15.0


class NetworkPredictRequest(BaseModel):
    timestamp: str = Field(..., examples=["2026-11-18T17:30:00"])
    weather_condition: Literal["Clear", "Rain", "Heavy Rain", "Fog"] = "Clear"
    special_event: int = Field(0, ge=0, le=1)
    temperature_c: float = 15.0
    model_name: Literal["xgboost", "random_forest", "baseline"] = "xgboost"


class RouteOptimizeRequest(BaseModel):
    origin_node: str = Field(..., examples=["N01"])
    destination_node: str = Field(..., examples=["N16"])
    timestamp: str = Field(..., examples=["2026-11-18T17:30:00"])
    weather_condition: Literal["Clear", "Rain", "Heavy Rain", "Fog"] = "Clear"
    special_event: int = Field(0, ge=0, le=1)
    temperature_c: float = 15.0


@app.get("/health")
def health_check() -> Dict[str, Any]:
    """Service liveness and artifact readiness check."""
    reports = load_reports()
    return {
        "status": "ok",
        "service": "trafficflow-api",
        "models_ready": "tabular_metrics" in reports,
    }


@app.get("/segments")
def list_segments() -> List[Dict[str, Any]]:
    """Return all urban road segments and static network attributes."""
    segments_gdf, _ = build_road_network()
    cols = [
        "segment_id",
        "segment_name",
        "district_id",
        "district_name",
        "road_class",
        "lanes",
        "speed_limit_kmh",
        "length_km",
        "from_node",
        "to_node",
        "mid_lat",
        "mid_lon",
    ]
    return segments_gdf[cols].to_dict(orient="records")


@app.get("/intersections")
def list_intersections() -> List[Dict[str, Any]]:
    """Return all graph intersection nodes for route optimization."""
    nodes_gdf = build_intersections_gdf()
    return nodes_gdf[["node_id", "node_name", "lat", "lon", "district_id", "district_name"]].to_dict(
        orient="records"
    )


@app.get("/districts")
def list_districts() -> List[Dict[str, Any]]:
    """Return urban district metadata."""
    districts_gdf = build_districts_gdf()
    return districts_gdf[["district_id", "district_name", "land_use", "base_demand"]].to_dict(orient="records")


@app.get("/metrics")
def get_metrics() -> Dict[str, Any]:
    """Return model evaluation metrics and pipeline cleaning audit."""
    reports = load_reports()
    if not reports:
        raise HTTPException(status_code=503, detail="Evaluation reports not generated yet.")
    return reports


@app.get("/explain/global")
def get_global_shap() -> Dict[str, Any]:
    """Return top global SHAP feature importance rankings."""
    shap_path = REPORTS_DIR / "shap_global_importance.csv"
    if not shap_path.exists():
        raise HTTPException(status_code=503, detail="SHAP artifacts not generated yet.")
    df = pd.read_csv(shap_path)
    return {"features": df.to_dict(orient="records")}


@app.post("/predict")
def predict_segment(req: SegmentPredictRequest) -> Dict[str, Any]:
    """Predict speed and congestion probability for a single segment with local TreeSHAP drivers."""
    try:
        return predict_segment_with_explanation(
            segment_id=req.segment_id,
            timestamp_str=req.timestamp,
            weather_condition=req.weather_condition,
            special_event=req.special_event,
            temperature_c=req.temperature_c,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/predict/network")
def predict_network(req: NetworkPredictRequest) -> Dict[str, Any]:
    """Predict congestion across the entire urban road network for a given time and weather."""
    pred_df = predict_network_state(
        timestamp_str=req.timestamp,
        weather_condition=req.weather_condition,
        special_event=req.special_event,
        temperature_c=req.temperature_c,
        model_name=req.model_name,
    )
    cols = [
        "segment_id",
        "segment_name",
        "district_id",
        "district_name",
        "road_class",
        "speed_limit_kmh",
        "predicted_speed_kmh",
        "congestion_probability",
        "predicted_congestion_index",
        "predicted_congestion_level",
        "eta_min",
    ]
    return {
        "timestamp": req.timestamp,
        "weather_condition": req.weather_condition,
        "model_name": req.model_name,
        "segments": pred_df[cols].to_dict(orient="records"),
    }


@app.post("/route/optimize")
def route_optimize(req: RouteOptimizeRequest) -> Dict[str, Any]:
    """Compute naive free-flow route vs TrafficFlow congestion-aware optimal route."""
    _, graph = build_road_network()
    net_preds = predict_network_state(
        timestamp_str=req.timestamp,
        weather_condition=req.weather_condition,
        special_event=req.special_event,
        temperature_c=req.temperature_c,
        model_name="xgboost",
    )
    try:
        return optimize_route(
            graph=graph,
            network_predictions=net_preds,
            origin_node=req.origin_node,
            destination_node=req.destination_node,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
