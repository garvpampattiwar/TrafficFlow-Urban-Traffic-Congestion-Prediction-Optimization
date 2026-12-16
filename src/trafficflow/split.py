"""Chronological train/validation/test splitting with strict temporal leakage guards."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import pandas as pd


@dataclass(frozen=True)
class SplitBoundaries:
    """Timestamps delimiting chronological train, validation, and test partitions."""

    train_start: pd.Timestamp
    train_end: pd.Timestamp
    val_start: pd.Timestamp
    val_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    train_rows: int
    val_rows: int
    test_rows: int


def chronological_split(
    df: pd.DataFrame,
    time_col: str = "timestamp",
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, SplitBoundaries]:
    """
    Split panel traffic data strictly by unique sorted timestamps so no timestamp
    ever overlaps between train, validation, and test sets.
    """
    if not (0.0 < train_frac < 1.0 and 0.0 < val_frac < 1.0 and (train_frac + val_frac) < 1.0):
        raise ValueError("train_frac and val_frac must be positive and sum to < 1.0")

    ordered = df.sort_values([time_col, "segment_id"]).reset_index(drop=True)
    unique_ts = pd.Index(ordered[time_col].sort_values().unique())
    n_ts = len(unique_ts)
    if n_ts < 10:
        raise ValueError(f"Need at least 10 unique timestamps for chronological split, got {n_ts}")

    train_cut = int(n_ts * train_frac)
    val_cut = int(n_ts * (train_frac + val_frac))

    train_end_ts = unique_ts[train_cut - 1]
    val_start_ts = unique_ts[train_cut]
    val_end_ts = unique_ts[val_cut - 1]
    test_start_ts = unique_ts[val_cut]

    train_df = ordered[ordered[time_col] <= train_end_ts].copy()
    val_df = ordered[(ordered[time_col] >= val_start_ts) & (ordered[time_col] <= val_end_ts)].copy()
    test_df = ordered[ordered[time_col] >= test_start_ts].copy()

    assert_no_temporal_leakage(train_df, val_df, test_df, time_col=time_col)

    boundaries = SplitBoundaries(
        train_start=pd.Timestamp(train_df[time_col].min()),
        train_end=pd.Timestamp(train_df[time_col].max()),
        val_start=pd.Timestamp(val_df[time_col].min()),
        val_end=pd.Timestamp(val_df[time_col].max()),
        test_start=pd.Timestamp(test_df[time_col].min()),
        test_end=pd.Timestamp(test_df[time_col].max()),
        train_rows=len(train_df),
        val_rows=len(val_df),
        test_rows=len(test_df),
    )
    return train_df, val_df, test_df, boundaries


def assert_no_temporal_leakage(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    time_col: str = "timestamp",
) -> None:
    """Verify strict chronological ordering with zero timestamp overlap across splits."""
    if train_df.empty or val_df.empty or test_df.empty:
        raise ValueError("Train, validation, and test splits must all be non-empty.")

    train_max = pd.Timestamp(train_df[time_col].max())
    val_min = pd.Timestamp(val_df[time_col].min())
    val_max = pd.Timestamp(val_df[time_col].max())
    test_min = pd.Timestamp(test_df[time_col].min())

    if not (train_max < val_min):
        raise ValueError(f"Temporal leakage detected: train max ({train_max}) >= val min ({val_min})")
    if not (val_max < test_min):
        raise ValueError(f"Temporal leakage detected: val max ({val_max}) >= test min ({test_min})")
