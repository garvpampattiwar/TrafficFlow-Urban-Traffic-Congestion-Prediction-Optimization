"""Leakage-free temporal, spatial, weather, and autoregressive feature engineering."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd

WEATHER_SEVERITY_MAP = {
    "Clear": 0.0,
    "Fog": 1.0,
    "Rain": 1.5,
    "Heavy Rain": 3.0,
}

ROAD_CLASSES = ("Arterial", "Collector", "Downtown", "Highway")
DISTRICTS = (
    "D1_CBD",
    "D2_WEST",
    "D3_MIDTOWN",
    "D4_EASTSIDE",
    "D5_UPTOWN_W",
    "D6_UPTOWN_E",
)
WEATHER_CATEGORIES = ("Clear", "Fog", "Heavy Rain", "Rain")


def build_feature_matrix(
    df: pd.DataFrame,
    drop_warmup_hours: int = 24,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Engineer temporal, external weather, spatial network, and strictly causal lag features.

    All lag and rolling features use `shift(1)` after sorting chronologically per segment
    so no target information from time t or t+k ever leaks into features at time t.
    """
    feat = df.copy()
    feat["timestamp"] = pd.to_datetime(feat["timestamp"])
    feat = feat.sort_values(["segment_id", "timestamp"]).reset_index(drop=True)

    # 1. Temporal cyclical & calendar features
    feat["hour"] = feat["timestamp"].dt.hour
    feat["day_of_week"] = feat["timestamp"].dt.dayofweek
    feat["hour_sin"] = np.sin(2 * np.pi * feat["hour"] / 24.0)
    feat["hour_cos"] = np.cos(2 * np.pi * feat["hour"] / 24.0)
    feat["dow_sin"] = np.sin(2 * np.pi * feat["day_of_week"] / 7.0)
    feat["dow_cos"] = np.cos(2 * np.pi * feat["day_of_week"] / 7.0)
    feat["is_weekend"] = (feat["day_of_week"] >= 5).astype(int)
    feat["is_rush_hour"] = (
        ((feat["is_weekend"] == 0) & (feat["is_holiday"] == 0))
        & (feat["hour"].between(7, 10) | feat["hour"].between(16, 19))
    ).astype(int)

    # 2. External weather features
    feat["weather_severity"] = feat["weather_condition"].map(WEATHER_SEVERITY_MAP).fillna(0.0)
    for w_cat in WEATHER_CATEGORIES:
        col_name = f"weather_{w_cat.lower().replace(' ', '_')}"
        feat[col_name] = (feat["weather_condition"] == w_cat).astype(int)

    # 3. Spatial & road network one-hot features (fixed schema for deterministic inference)
    for rc in ROAD_CLASSES:
        feat[f"road_class_{rc.lower()}"] = (feat["road_class"] == rc).astype(int)
    for dist in DISTRICTS:
        feat[f"district_{dist.lower()}"] = (feat["district_id"] == dist).astype(int)

    # 4. Strictly causal autoregressive lag & rolling features (t-1, t-2, t-24)
    grp = feat.groupby("segment_id", sort=False)
    feat["speed_lag_1h"] = grp["speed_kmh"].shift(1)
    feat["speed_lag_2h"] = grp["speed_kmh"].shift(2)
    feat["speed_lag_24h"] = grp["speed_kmh"].shift(24)
    feat["congestion_lag_1h"] = grp["congestion_index"].shift(1)
    feat["volume_lag_1h"] = grp["traffic_volume"].shift(1)

    feat["rolling_speed_3h"] = grp["speed_kmh"].transform(
        lambda s: s.shift(1).rolling(window=3, min_periods=1).mean()
    )
    feat["rolling_speed_6h"] = grp["speed_kmh"].transform(
        lambda s: s.shift(1).rolling(window=6, min_periods=1).mean()
    )
    feat["rolling_speed_std_6h"] = grp["speed_kmh"].transform(
        lambda s: s.shift(1).rolling(window=6, min_periods=2).std()
    ).fillna(0.0)

    # 5. Spatial network spillover: lagged congestion arriving at `from_node` at t-1
    node_incoming = (
        feat.groupby(["timestamp", "to_node"], as_index=False)["congestion_lag_1h"]
        .mean()
        .rename(columns={"to_node": "from_node", "congestion_lag_1h": "upstream_congestion_lag_1h"})
    )
    feat = feat.merge(node_incoming, on=["timestamp", "from_node"], how="left")
    feat["upstream_congestion_lag_1h"] = feat["upstream_congestion_lag_1h"].fillna(feat["congestion_lag_1h"])

    if drop_warmup_hours > 0:
        min_ts = feat["timestamp"].min() + pd.Timedelta(hours=drop_warmup_hours)
        feat = feat[feat["timestamp"] >= min_ts].copy()

    # Fill any isolated residual lag NaNs using causal prior values (never future values)
    lag_cols = [
        "speed_lag_1h",
        "speed_lag_2h",
        "speed_lag_24h",
        "congestion_lag_1h",
        "volume_lag_1h",
        "rolling_speed_3h",
        "rolling_speed_6h",
        "upstream_congestion_lag_1h",
    ]
    for col in lag_cols:
        if col.startswith("speed") or col.startswith("rolling_speed"):
            feat[col] = feat[col].fillna(feat["speed_limit_kmh"] * 0.75)
        elif col == "volume_lag_1h":
            feat[col] = feat[col].fillna(feat["lanes"] * 350.0)
        else:
            feat[col] = feat[col].fillna(0.25)

    feat = feat.sort_values(["timestamp", "segment_id"]).reset_index(drop=True)

    feature_columns = get_feature_columns()
    return feat, feature_columns


def get_feature_columns() -> List[str]:
    """Return the exact ordered list of model input features (excluding targets & identifiers)."""
    cols = [
        "hour",
        "day_of_week",
        "hour_sin",
        "hour_cos",
        "dow_sin",
        "dow_cos",
        "is_weekend",
        "is_rush_hour",
        "is_holiday",
        "special_event",
        "weather_severity",
        "precipitation_mm",
        "visibility_km",
        "temperature_c",
        "lanes",
        "speed_limit_kmh",
        "length_km",
        "dist_to_cbd_km",
        "edge_centrality",
        "base_demand",
        "speed_lag_1h",
        "speed_lag_2h",
        "speed_lag_24h",
        "congestion_lag_1h",
        "volume_lag_1h",
        "rolling_speed_3h",
        "rolling_speed_6h",
        "rolling_speed_std_6h",
        "upstream_congestion_lag_1h",
    ]
    cols.extend([f"weather_{w.lower().replace(' ', '_')}" for w in WEATHER_CATEGORIES])
    cols.extend([f"road_class_{rc.lower()}" for rc in ROAD_CLASSES])
    cols.extend([f"district_{d.lower()}" for d in DISTRICTS])
    return cols
