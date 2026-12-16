"""Realistic messy urban traffic dataset generator with temporal, spatial, and weather dynamics."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from trafficflow.config import CITY_CONFIG, RAW_DATA_DIR, ensure_directories
from trafficflow.geo import build_road_network

# Public holidays inside the simulation window
HOLIDAY_DATES = {
    pd.Timestamp("2026-10-12").date(),
    pd.Timestamp("2026-11-11").date(),
    pd.Timestamp("2026-11-26").date(),
    pd.Timestamp("2026-11-27").date(),
}

WEATHER_STATES = ("Clear", "Rain", "Heavy Rain", "Fog")


def _simulate_weather_timeline(timestamps: pd.DatetimeIndex, rng: np.random.Generator) -> pd.DataFrame:
    """Simulate autocorrelated hourly weather conditions across the city."""
    n = len(timestamps)
    weather = []
    precip = np.zeros(n)
    visibility = np.full(n, 16.0)
    temp = np.zeros(n)

    state = "Clear"
    transitions = {
        "Clear": (["Clear", "Rain", "Fog"], [0.90, 0.06, 0.04]),
        "Rain": (["Clear", "Rain", "Heavy Rain", "Fog"], [0.28, 0.52, 0.14, 0.06]),
        "Heavy Rain": (["Rain", "Heavy Rain", "Clear"], [0.55, 0.35, 0.10]),
        "Fog": (["Clear", "Fog", "Rain"], [0.40, 0.45, 0.15]),
    }

    for i, ts in enumerate(timestamps):
        choices, probs = transitions[state]
        state = str(rng.choice(choices, p=probs))
        weather.append(state)

        diurnal_temp = 13.5 + 5.5 * np.sin(2 * np.pi * (ts.hour - 8) / 24.0)
        seasonal_drift = -0.05 * (i / 24.0)
        temp[i] = round(diurnal_temp + seasonal_drift + rng.normal(0, 0.9), 1)

        if state == "Clear":
            precip[i] = 0.0
            visibility[i] = round(float(np.clip(rng.normal(16.0, 1.0), 11.0, 20.0)), 1)
        elif state == "Rain":
            precip[i] = round(float(rng.uniform(1.0, 5.5)), 1)
            visibility[i] = round(float(np.clip(rng.normal(8.5, 1.5), 4.0, 12.0)), 1)
        elif state == "Heavy Rain":
            precip[i] = round(float(rng.uniform(6.0, 18.0)), 1)
            visibility[i] = round(float(np.clip(rng.normal(4.0, 1.0), 1.5, 6.5)), 1)
        else:  # Fog
            precip[i] = round(float(rng.uniform(0.0, 0.6)), 1)
            visibility[i] = round(float(np.clip(rng.normal(2.5, 0.7), 0.8, 4.5)), 1)

    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "weather_condition": weather,
            "precipitation_mm": precip,
            "visibility_km": visibility,
            "temperature_c": temp,
        }
    )


def generate_raw_traffic_data(
    num_days: int = 60,
    start_date: str = "2026-10-01",
    seed: int = CITY_CONFIG.random_seed,
    save_path: Optional[Path] = None,
) -> pd.DataFrame:
    """
    Generate hourly urban traffic probe observations across all MetroFlow road segments.

    Includes realistic spatiotemporal congestion dynamics plus intentional real-world
    anomalies (missing values, impossible speed outliers, out-of-bounds GPS coordinates,
    and duplicate sensor pings) to validate the cleaning pipeline.
    """
    ensure_directories()
    rng = np.random.default_rng(seed)

    segments_gdf, _ = build_road_network()
    timestamps = pd.date_range(start=start_date, periods=num_days * 24, freq="1h")
    weather_df = _simulate_weather_timeline(timestamps, rng)

    weather_penalty_map = {
        "Clear": 1.00,
        "Fog": 0.86,
        "Rain": 0.82,
        "Heavy Rain": 0.67,
    }
    road_class_friction = {
        "Highway": 0.94,
        "Arterial": 0.86,
        "Collector": 0.82,
        "Downtown": 0.72,
    }

    records = []
    # Maintain previous hour network congestion for realistic autoregressive persistence
    prev_congestion = np.full(len(segments_gdf), 0.25)

    for t_idx, w_row in weather_df.iterrows():
        ts: pd.Timestamp = w_row["timestamp"]
        hour = ts.hour
        dow = ts.dayofweek
        is_weekend = int(dow >= 5)
        is_holiday = int(ts.date() in HOLIDAY_DATES)

        # Bimodal weekday rush hour vs midday weekend curve
        if is_weekend or is_holiday:
            rush_demand = 0.30 * np.exp(-0.5 * ((hour - 14.0) / 3.5) ** 2)
        else:
            am_peak = 0.62 * np.exp(-0.5 * ((hour - 8.5) / 1.6) ** 2)
            pm_peak = 0.70 * np.exp(-0.5 * ((hour - 17.5) / 1.9) ** 2)
            midday = 0.22 * np.exp(-0.5 * ((hour - 13.0) / 2.5) ** 2)
            rush_demand = am_peak + pm_peak + midday

        # Occasional special city event in Midtown/CBD during evening
        special_event = int((hour in (19, 20, 21)) and (rng.random() < 0.08))
        weather_cond = str(w_row["weather_condition"])
        w_factor = weather_penalty_map[weather_cond]

        new_congestion = np.zeros(len(segments_gdf))
        for s_idx, seg in segments_gdf.iterrows():
            base_dem = float(seg["base_demand"])
            cbd_prox = np.exp(-float(seg["dist_to_cbd_km"]) / 4.2)
            centrality_load = min(0.28, float(seg["edge_centrality"]) * 1.4)
            event_bump = 0.18 if (special_event and seg["district_id"] in ("D1_CBD", "D3_MIDTOWN")) else 0.0

            # Autoregressive persistence + network spillover
            raw_load = (
                0.38 * prev_congestion[s_idx]
                + 0.44 * rush_demand * base_dem * (0.65 + 0.50 * cbd_prox)
                + centrality_load
                + event_bump
                + (1.0 - w_factor) * 0.55
                + rng.normal(0.0, 0.055)
            )
            congestion_pressure = float(np.clip(raw_load, 0.04, 0.92))
            new_congestion[s_idx] = congestion_pressure

            free_flow = float(seg["speed_limit_kmh"]) * road_class_friction[seg["road_class"]]
            speed = free_flow * (1.0 - 0.78 * congestion_pressure) * w_factor
            speed = float(np.clip(speed + rng.normal(0.0, 1.8), 5.0, float(seg["speed_limit_kmh"]) + 5.0))

            # Macroscopic traffic flow approximation: volume = density * speed
            lane_cap = int(seg["lanes"]) * 950
            volume = int(np.clip(lane_cap * (0.15 + 0.85 * congestion_pressure) + rng.normal(0, 60), 40, lane_cap * 1.15))
            occupancy = round(float(np.clip(congestion_pressure * 100.0 + rng.normal(0, 2.5), 2.0, 99.0)), 1)

            # Small GPS jitter around segment midpoint (valid readings)
            lat_jitter = float(seg["mid_lat"]) + float(rng.normal(0.0, 0.00025))
            lon_jitter = float(seg["mid_lon"]) + float(rng.normal(0.0, 0.00025))

            records.append(
                {
                    "timestamp": ts,
                    "segment_id": seg["segment_id"],
                    "latitude": round(lat_jitter, 6),
                    "longitude": round(lon_jitter, 6),
                    "speed_kmh": round(speed, 2),
                    "traffic_volume": volume,
                    "occupancy_pct": occupancy,
                    "weather_condition": weather_cond,
                    "precipitation_mm": float(w_row["precipitation_mm"]),
                    "visibility_km": float(w_row["visibility_km"]),
                    "temperature_c": float(w_row["temperature_c"]),
                    "is_holiday": is_holiday,
                    "special_event": special_event,
                }
            )

        prev_congestion = new_congestion

    df = pd.DataFrame(records)

    # --- Inject realistic data messiness for Day 1-2 Cleaning & GeoPandas Validation ---
    n_rows = len(df)

    # 1. Missing speed and weather readings (~2.5%)
    miss_speed_idx = rng.choice(n_rows, size=int(0.022 * n_rows), replace=False)
    df.loc[miss_speed_idx, "speed_kmh"] = np.nan

    miss_vol_idx = rng.choice(n_rows, size=int(0.010 * n_rows), replace=False)
    df.loc[miss_vol_idx, "traffic_volume"] = np.nan

    # 2. Speed sensor outliers (~0.8% impossible speeds: negative or > 140 km/h)
    outlier_idx = rng.choice(n_rows, size=int(0.008 * n_rows), replace=False)
    half = len(outlier_idx) // 2
    df.loc[outlier_idx[:half], "speed_kmh"] = rng.uniform(-25.0, -1.0, size=half).round(2)
    df.loc[outlier_idx[half:], "speed_kmh"] = rng.uniform(145.0, 260.0, size=len(outlier_idx) - half).round(2)

    # 3. Spatial GPS anomalies (~0.7% out-of-city coordinates)
    spatial_idx = rng.choice(n_rows, size=int(0.007 * n_rows), replace=False)
    df.loc[spatial_idx, "latitude"] = df.loc[spatial_idx, "latitude"] + rng.choice([-0.8, 0.8], size=len(spatial_idx))
    df.loc[spatial_idx, "longitude"] = df.loc[spatial_idx, "longitude"] + rng.choice([-0.9, 0.9], size=len(spatial_idx))

    # 4. Duplicate sensor pings (~0.4%)
    dup_idx = rng.choice(n_rows, size=int(0.004 * n_rows), replace=False)
    df = pd.concat([df, df.iloc[dup_idx]], ignore_index=True)

    # Shuffle row order slightly inside timestamps to verify downstream chronological sorting
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    out_path = save_path or (RAW_DATA_DIR / "urban_traffic_raw.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    return df
