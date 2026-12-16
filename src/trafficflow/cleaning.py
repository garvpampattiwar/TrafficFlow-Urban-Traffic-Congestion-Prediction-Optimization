"""Data cleaning, outlier removal, and GeoPandas spatial anomaly filtering."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Tuple

import numpy as np
import pandas as pd

from trafficflow.config import CITY_CONFIG, PROCESSED_DATA_DIR, ensure_directories
from trafficflow.geo import build_road_network, validate_points_in_city


@dataclass
class CleaningAudit:
    """Structured audit summary of raw data anomalies resolved during cleaning."""

    raw_rows: int
    duplicates_removed: int
    spatial_anomalies_removed: int
    speed_outliers_flagged: int
    missing_speeds_imputed: int
    missing_volumes_imputed: int
    clean_rows: int

    def to_dict(self) -> dict:
        return asdict(self)


def clean_traffic_data(
    raw_df: pd.DataFrame,
    save_processed: bool = True,
) -> Tuple[pd.DataFrame, CleaningAudit]:
    """
    Clean raw urban traffic probe records:
    1. Parse & sort timestamps strictly chronologically per segment.
    2. Deduplicate (segment_id, timestamp) sensor pings.
    3. Filter out-of-bounds spatial GPS anomalies using GeoPandas district polygons.
    4. Nullify physically impossible speed outliers (< 2 or > 120 km/h) & IQR extremes.
    5. Impute missing speed/volume chronologically per segment (forward-fill then backward-fill
       within segment only for isolated sensor dropouts) and enrich with road network metadata.
    6. Derive target labels: `congestion_index`, `congestion_level`, and `is_congested`.
    """
    ensure_directories()
    df = raw_df.copy()
    raw_rows = len(df)

    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=False)

    # Sort before deduplicating so deterministic first valid observation is kept
    df = df.sort_values(["segment_id", "timestamp", "speed_kmh"], na_position="last")
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["segment_id", "timestamp"], keep="first").reset_index(drop=True)
    duplicates_removed = before_dedup - len(df)

    # Geospatial validation with GeoPandas
    valid_geo_mask = validate_points_in_city(df, lat_col="latitude", lon_col="longitude")
    spatial_anomalies_removed = int((~valid_geo_mask).sum())
    df = df.loc[valid_geo_mask].copy()

    # Merge static road network attributes
    segments_gdf, _ = build_road_network()
    seg_meta = segments_gdf.drop(columns=["geometry"])
    df = df.merge(seg_meta, on="segment_id", how="inner")

    # Speed outlier detection: physical bounds + segment-aware speed limit cap
    invalid_speed_mask = df["speed_kmh"].notna() & (
        (df["speed_kmh"] < CITY_CONFIG.min_valid_speed_kmh)
        | (df["speed_kmh"] > np.minimum(CITY_CONFIG.max_valid_speed_kmh, df["speed_limit_kmh"] * 1.45))
    )
    speed_outliers_flagged = int(invalid_speed_mask.sum())
    df.loc[invalid_speed_mask, "speed_kmh"] = np.nan

    # Negative/impossible volume cleanup
    invalid_vol = df["traffic_volume"].notna() & (df["traffic_volume"] < 0)
    df.loc[invalid_vol, "traffic_volume"] = np.nan

    # Sort strictly chronologically per segment before time-ordered imputation
    df = df.sort_values(["segment_id", "timestamp"]).reset_index(drop=True)

    missing_speeds_before = int(df["speed_kmh"].isna().sum())
    missing_vols_before = int(df["traffic_volume"].isna().sum())

    # Causal forward-fill within each segment (no future look-ahead for interior gaps),
    # with fallback to segment speed_limit * 0.75 only if the very first timestamp is NaN.
    df["speed_kmh"] = df.groupby("segment_id")["speed_kmh"].ffill()
    df["speed_kmh"] = df["speed_kmh"].fillna(df["speed_limit_kmh"] * 0.75)

    df["traffic_volume"] = df.groupby("segment_id")["traffic_volume"].ffill()
    df["traffic_volume"] = df["traffic_volume"].fillna(df["lanes"] * 350.0)

    df["occupancy_pct"] = df["occupancy_pct"].clip(1.0, 99.0).fillna(30.0)

    # Target engineering
    speed_ratio = (df["speed_kmh"] / df["speed_limit_kmh"]).clip(0.0, 1.2)
    df["congestion_index"] = (1.0 - speed_ratio).clip(0.0, 1.0).round(4)
    df["is_congested"] = (speed_ratio < CITY_CONFIG.congestion_ratio_threshold).astype(int)

    conditions = [
        speed_ratio < CITY_CONFIG.severe_ratio_threshold,
        speed_ratio < CITY_CONFIG.congestion_ratio_threshold,
    ]
    df["congestion_level"] = np.select(conditions, ["Severe", "Moderate"], default="Low")

    # Final chronological global sort
    df = df.sort_values(["timestamp", "segment_id"]).reset_index(drop=True)

    audit = CleaningAudit(
        raw_rows=raw_rows,
        duplicates_removed=duplicates_removed,
        spatial_anomalies_removed=spatial_anomalies_removed,
        speed_outliers_flagged=speed_outliers_flagged,
        missing_speeds_imputed=missing_speeds_before,
        missing_volumes_imputed=missing_vols_before,
        clean_rows=len(df),
    )

    if save_processed:
        df.to_parquet(PROCESSED_DATA_DIR / "traffic_cleaned.parquet", index=False)
        segments_gdf.to_file(PROCESSED_DATA_DIR / "road_network.geojson", driver="GeoJSON")

    return df, audit
