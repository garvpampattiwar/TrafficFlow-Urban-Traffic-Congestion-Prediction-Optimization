"""Tests for GeoPandas spatial network and raw traffic data cleaning."""

from __future__ import annotations

import pandas as pd

from trafficflow.cleaning import clean_traffic_data
from trafficflow.data_generator import generate_raw_traffic_data
from trafficflow.geo import build_districts_gdf, build_road_network, validate_points_in_city


def test_road_network_and_districts_valid() -> None:
    districts = build_districts_gdf()
    segments, graph = build_road_network()

    assert len(districts) == 6
    assert len(segments) == 54  # 27 bidirectional corridors * 2
    assert graph.number_of_nodes() == 16
    assert segments["district_id"].notna().all()
    assert (segments["length_km"] > 0).all()


def test_cleaning_removes_spatial_anomalies_outliers_and_dups(tmp_path) -> None:
    raw_df = generate_raw_traffic_data(num_days=4, seed=7, save_path=tmp_path / "raw.csv")
    clean_df, audit = clean_traffic_data(raw_df, save_processed=False)

    assert audit.duplicates_removed > 0
    assert audit.spatial_anomalies_removed > 0
    assert audit.speed_outliers_flagged > 0
    assert audit.missing_speeds_imputed > 0

    assert clean_df["speed_kmh"].isna().sum() == 0
    assert (clean_df["speed_kmh"] >= 2.0).all()
    assert (clean_df["speed_kmh"] <= 120.0).all()
    assert validate_points_in_city(clean_df).all()
    assert clean_df.duplicated(subset=["segment_id", "timestamp"]).sum() == 0
