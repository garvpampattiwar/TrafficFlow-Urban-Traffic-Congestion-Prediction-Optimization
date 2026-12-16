"""Rigorous tests guaranteeing zero temporal data leakage in splitting and feature engineering."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from trafficflow.cleaning import clean_traffic_data
from trafficflow.data_generator import generate_raw_traffic_data
from trafficflow.features import build_feature_matrix
from trafficflow.split import assert_no_temporal_leakage, chronological_split


def test_chronological_split_strictly_ordered(tmp_path) -> None:
    raw_df = generate_raw_traffic_data(num_days=6, seed=11, save_path=tmp_path / "raw.csv")
    clean_df, _ = clean_traffic_data(raw_df, save_processed=False)
    feat_df, _ = build_feature_matrix(clean_df, drop_warmup_hours=24)

    train_df, val_df, test_df, bounds = chronological_split(feat_df)
    assert_no_temporal_leakage(train_df, val_df, test_df)

    assert bounds.train_end < bounds.val_start
    assert bounds.val_end < bounds.test_start
    assert set(train_df["timestamp"]).isdisjoint(set(val_df["timestamp"]))
    assert set(val_df["timestamp"]).isdisjoint(set(test_df["timestamp"]))


def test_assert_no_temporal_leakage_catches_overlap() -> None:
    df1 = pd.DataFrame({"timestamp": pd.date_range("2026-10-01", periods=5, freq="1h")})
    df2 = pd.DataFrame({"timestamp": pd.date_range("2026-10-01 03:00", periods=5, freq="1h")})
    df3 = pd.DataFrame({"timestamp": pd.date_range("2026-10-02", periods=5, freq="1h")})

    with pytest.raises(ValueError, match="Temporal leakage detected"):
        assert_no_temporal_leakage(df1, df2, df3)


def test_lag_features_are_strictly_causal(tmp_path) -> None:
    """Perturbing future targets at t+1..end must not alter engineered features at time t."""
    raw_df = generate_raw_traffic_data(num_days=5, seed=21, save_path=tmp_path / "raw.csv")
    clean_df, _ = clean_traffic_data(raw_df, save_processed=False)

    cutoff_ts = clean_df["timestamp"].sort_values().unique()[60]

    feat_orig, feature_cols = build_feature_matrix(clean_df, drop_warmup_hours=24)
    orig_at_cutoff = feat_orig[feat_orig["timestamp"] <= cutoff_ts].sort_values(["timestamp", "segment_id"])

    # Corrupt all speed & volume values strictly AFTER cutoff_ts
    corrupted = clean_df.copy()
    future_mask = corrupted["timestamp"] > cutoff_ts
    corrupted.loc[future_mask, "speed_kmh"] = 1.0
    corrupted.loc[future_mask, "congestion_index"] = 0.99
    corrupted.loc[future_mask, "traffic_volume"] = 99999.0

    feat_corr, _ = build_feature_matrix(corrupted, drop_warmup_hours=24)
    corr_at_cutoff = feat_corr[feat_corr["timestamp"] <= cutoff_ts].sort_values(["timestamp", "segment_id"])

    np.testing.assert_allclose(
        orig_at_cutoff[feature_cols].to_numpy(),
        corr_at_cutoff[feature_cols].to_numpy(),
        atol=1e-6,
    )
