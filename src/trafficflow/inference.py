"""Unified model inference and scenario simulation helper for FastAPI and Streamlit."""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd

from trafficflow.config import CITY_CONFIG, MODELS_DIR, PROCESSED_DATA_DIR, REPORTS_DIR
from trafficflow.data_generator import HOLIDAY_DATES
from trafficflow.explainability import explain_single_prediction
from trafficflow.features import DISTRICTS, ROAD_CLASSES, WEATHER_CATEGORIES, WEATHER_SEVERITY_MAP
from trafficflow.geo import build_road_network


@lru_cache(maxsize=1)
def load_tabular_artifacts() -> Dict[str, Any]:
    """Load persisted tabular model bundle from disk."""
    path = MODELS_DIR / "tabular_models.joblib"
    if not path.exists():
        raise FileNotFoundError(
            f"Model artifact not found at {path}. Run `python -m trafficflow.pipeline` first."
        )
    return joblib.load(path)


@lru_cache(maxsize=1)
def load_cleaned_data() -> pd.DataFrame:
    """Load cleaned traffic dataset from processed parquet."""
    path = PROCESSED_DATA_DIR / "traffic_cleaned.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Processed data not found at {path}. Run pipeline first.")
    df = pd.read_parquet(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


@lru_cache(maxsize=1)
def load_reports() -> Dict[str, Any]:
    """Load tabular, LSTM, SHAP, and pipeline audit reports."""
    out: Dict[str, Any] = {}
    for key, filename in (
        ("tabular_metrics", "tabular_metrics.json"),
        ("lstm_metrics", "lstm_metrics.json"),
        ("pipeline_summary", "pipeline_summary.json"),
        ("shap_metadata", "shap_metadata.json"),
    ):
        p = REPORTS_DIR / filename
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                out[key] = json.load(f)
    return out


def _build_scenario_features(
    target_timestamp: pd.Timestamp,
    weather_condition: str = "Clear",
    special_event: int = 0,
    temperature_c: float = 15.0,
    precipitation_mm: Optional[float] = None,
    visibility_km: Optional[float] = None,
    segment_ids: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Construct leakage-free scenario feature rows for all (or selected) road segments
    using historical same-hour/same-weekend empirical priors from the cleaned dataset.
    """
    artifacts = load_tabular_artifacts()
    feature_cols: List[str] = artifacts["feature_cols"]
    clean_df = load_cleaned_data()
    segments_gdf, _ = build_road_network()

    if segment_ids:
        segments_gdf = segments_gdf[segments_gdf["segment_id"].isin(segment_ids)].copy()

    hour = int(target_timestamp.hour)
    dow = int(target_timestamp.dayofweek)
    is_weekend = int(dow >= 5)
    is_holiday = int(target_timestamp.date() in HOLIDAY_DATES)
    is_rush_hour = int((is_weekend == 0) and (is_holiday == 0) and ((7 <= hour <= 10) or (16 <= hour <= 19)))

    if precipitation_mm is None:
        precipitation_mm = {"Clear": 0.0, "Fog": 0.2, "Rain": 3.0, "Heavy Rain": 11.0}.get(weather_condition, 0.0)
    if visibility_km is None:
        visibility_km = {"Clear": 16.0, "Fog": 2.5, "Rain": 8.0, "Heavy Rain": 4.0}.get(weather_condition, 14.0)

    # Compute empirical prior averages per segment for (hour-1, is_weekend) to seed causal lags cleanly
    prev_hour = (hour - 1) % 24
    prev_2h = (hour - 2) % 24
    clean_tmp = clean_df.copy()
    clean_tmp["h"] = clean_tmp["timestamp"].dt.hour
    clean_tmp["wknd"] = (clean_tmp["timestamp"].dt.dayofweek >= 5).astype(int)

    prior_1h = (
        clean_tmp[(clean_tmp["h"] == prev_hour) & (clean_tmp["wknd"] == is_weekend)]
        .groupby("segment_id")
        .agg(
            speed_lag_1h=("speed_kmh", "mean"),
            congestion_lag_1h=("congestion_index", "mean"),
            volume_lag_1h=("traffic_volume", "mean"),
        )
    )
    prior_2h = (
        clean_tmp[(clean_tmp["h"] == prev_2h) & (clean_tmp["wknd"] == is_weekend)]
        .groupby("segment_id")["speed_kmh"]
        .mean()
        .rename("speed_lag_2h")
    )
    prior_24h = (
        clean_tmp[(clean_tmp["h"] == hour) & (clean_tmp["wknd"] == is_weekend)]
        .groupby("segment_id")["speed_kmh"]
        .mean()
        .rename("speed_lag_24h")
    )

    rows = []
    for _, seg in segments_gdf.iterrows():
        sid = seg["segment_id"]
        p1 = prior_1h.loc[sid] if sid in prior_1h.index else None
        s1 = float(p1["speed_lag_1h"]) if p1 is not None else float(seg["speed_limit_kmh"] * 0.72)
        c1 = float(p1["congestion_lag_1h"]) if p1 is not None else 0.28
        v1 = float(p1["volume_lag_1h"]) if p1 is not None else float(seg["lanes"] * 380)
        s2 = float(prior_2h.loc[sid]) if sid in prior_2h.index else s1
        s24 = float(prior_24h.loc[sid]) if sid in prior_24h.index else s1

        row = {
            "segment_id": sid,
            "segment_name": seg["segment_name"],
            "direction": seg["direction"],
            "district_id": seg["district_id"],
            "district_name": seg["district_name"],
            "road_class": seg["road_class"],
            "from_node": seg["from_node"],
            "to_node": seg["to_node"],
            "from_lat": seg["from_lat"],
            "from_lon": seg["from_lon"],
            "to_lat": seg["to_lat"],
            "to_lon": seg["to_lon"],
            "mid_lat": seg["mid_lat"],
            "mid_lon": seg["mid_lon"],
            "hour": hour,
            "day_of_week": dow,
            "hour_sin": float(np.sin(2 * np.pi * hour / 24.0)),
            "hour_cos": float(np.cos(2 * np.pi * hour / 24.0)),
            "dow_sin": float(np.sin(2 * np.pi * dow / 7.0)),
            "dow_cos": float(np.cos(2 * np.pi * dow / 7.0)),
            "is_weekend": is_weekend,
            "is_rush_hour": is_rush_hour,
            "is_holiday": is_holiday,
            "special_event": int(special_event),
            "weather_severity": WEATHER_SEVERITY_MAP.get(weather_condition, 0.0),
            "precipitation_mm": float(precipitation_mm),
            "visibility_km": float(visibility_km),
            "temperature_c": float(temperature_c),
            "lanes": int(seg["lanes"]),
            "speed_limit_kmh": float(seg["speed_limit_kmh"]),
            "length_km": float(seg["length_km"]),
            "dist_to_cbd_km": float(seg["dist_to_cbd_km"]),
            "edge_centrality": float(seg["edge_centrality"]),
            "base_demand": float(seg["base_demand"]),
            "speed_lag_1h": s1,
            "speed_lag_2h": s2,
            "speed_lag_24h": s24,
            "congestion_lag_1h": c1,
            "volume_lag_1h": v1,
            "rolling_speed_3h": (s1 + s2 + s24) / 3.0,
            "rolling_speed_6h": (s1 + s2 + s24) / 3.0,
            "rolling_speed_std_6h": abs(s1 - s2) * 0.5,
            "upstream_congestion_lag_1h": c1,
        }
        for w_cat in WEATHER_CATEGORIES:
            row[f"weather_{w_cat.lower().replace(' ', '_')}"] = int(weather_condition == w_cat)
        for rc in ROAD_CLASSES:
            row[f"road_class_{rc.lower()}"] = int(seg["road_class"] == rc)
        for dist in DISTRICTS:
            row[f"district_{dist.lower()}"] = int(seg["district_id"] == dist)
        rows.append(row)

    df_out = pd.DataFrame(rows)
    for col in feature_cols:
        if col not in df_out.columns:
            df_out[col] = 0.0
    return df_out


def predict_network_state(
    timestamp_str: str,
    weather_condition: str = "Clear",
    special_event: int = 0,
    temperature_c: float = 15.0,
    model_name: str = "xgboost",
) -> pd.DataFrame:
    """Predict speed, congestion index, congestion level, and congestion probability across all segments."""
    artifacts = load_tabular_artifacts()
    feature_cols: List[str] = artifacts["feature_cols"]
    ts = pd.to_datetime(timestamp_str)

    scenario_df = _build_scenario_features(
        target_timestamp=ts,
        weather_condition=weather_condition,
        special_event=special_event,
        temperature_c=temperature_c,
    )

    model_key = model_name.lower().strip()
    reg_map = {
        "xgboost": artifacts["xgb_reg"],
        "random_forest": artifacts["rf_reg"],
        "baseline": artifacts["baseline_reg"],
    }
    clf_map = {
        "xgboost": artifacts["xgb_clf"],
        "random_forest": artifacts["rf_clf"],
        "baseline": artifacts["baseline_clf"],
    }
    reg_model = reg_map.get(model_key, artifacts["xgb_reg"])
    clf_model = clf_map.get(model_key, artifacts["xgb_clf"])

    X = scenario_df[feature_cols].to_numpy(dtype=np.float32)
    pred_speed = np.clip(reg_model.predict(X), 3.0, scenario_df["speed_limit_kmh"].to_numpy())
    pred_prob = np.clip(clf_model.predict_proba(X)[:, 1], 0.0, 1.0)

    speed_ratio = pred_speed / scenario_df["speed_limit_kmh"].to_numpy()
    cong_index = np.clip(1.0 - speed_ratio, 0.0, 1.0)
    cong_level = np.where(
        speed_ratio < CITY_CONFIG.severe_ratio_threshold,
        "Severe",
        np.where(speed_ratio < CITY_CONFIG.congestion_ratio_threshold, "Moderate", "Low"),
    )

    scenario_df["predicted_speed_kmh"] = np.round(pred_speed, 2)
    scenario_df["congestion_probability"] = np.round(pred_prob, 4)
    scenario_df["predicted_congestion_index"] = np.round(cong_index, 4)
    scenario_df["predicted_congestion_level"] = cong_level
    scenario_df["eta_min"] = np.round((scenario_df["length_km"] / scenario_df["predicted_speed_kmh"]) * 60.0, 2)
    return scenario_df


def predict_segment_with_explanation(
    segment_id: str,
    timestamp_str: str,
    weather_condition: str = "Clear",
    special_event: int = 0,
    temperature_c: float = 15.0,
) -> Dict[str, Any]:
    """Predict congestion for a single road segment and return local TreeSHAP drivers."""
    artifacts = load_tabular_artifacts()
    feature_cols: List[str] = artifacts["feature_cols"]
    ts = pd.to_datetime(timestamp_str)

    scenario_df = _build_scenario_features(
        target_timestamp=ts,
        weather_condition=weather_condition,
        special_event=special_event,
        temperature_c=temperature_c,
        segment_ids=[segment_id],
    )
    if scenario_df.empty:
        raise ValueError(f"Unknown segment_id: {segment_id}")

    X = scenario_df[feature_cols].to_numpy(dtype=np.float32)
    speed_limit = float(scenario_df["speed_limit_kmh"].iloc[0])
    pred_speed = float(np.clip(artifacts["xgb_reg"].predict(X)[0], 3.0, speed_limit))
    pred_prob = float(np.clip(artifacts["xgb_clf"].predict_proba(X)[0, 1], 0.0, 1.0))

    ratio = pred_speed / speed_limit
    level = (
        "Severe"
        if ratio < CITY_CONFIG.severe_ratio_threshold
        else ("Moderate" if ratio < CITY_CONFIG.congestion_ratio_threshold else "Low")
    )

    shap_exp = explain_single_prediction(artifacts["xgb_reg"], scenario_df, feature_cols, top_k=8)

    return {
        "segment_id": segment_id,
        "segment_name": str(scenario_df["segment_name"].iloc[0]),
        "district_id": str(scenario_df["district_id"].iloc[0]),
        "district_name": str(scenario_df["district_name"].iloc[0]),
        "timestamp": ts.isoformat(),
        "weather_condition": weather_condition,
        "speed_limit_kmh": speed_limit,
        "predicted_speed_kmh": round(pred_speed, 2),
        "congestion_probability": round(pred_prob, 4),
        "predicted_congestion_index": round(max(0.0, 1.0 - ratio), 4),
        "predicted_congestion_level": level,
        "shap_explanation": shap_exp,
    }
