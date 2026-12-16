"""Day 11 Deep Learning: PyTorch LSTM for spatiotemporal traffic speed & congestion prediction."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from trafficflow.config import CITY_CONFIG, MODELS_DIR, REPORTS_DIR, ensure_directories
from trafficflow.models.tabular import classification_metrics, regression_metrics


class TrafficLSTM(nn.Module):
    """Dual-head LSTM predicting next-step segment speed (km/h) and congestion probability."""

    def __init__(self, input_dim: int, hidden_dim: int = 64, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head_shared = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.speed_head = nn.Linear(32, 1)
        self.congestion_head = nn.Linear(32, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        out, _ = self.lstm(x)
        last_hidden = out[:, -1, :]
        shared = self.head_shared(last_hidden)
        speed_pred = self.speed_head(shared).squeeze(-1)
        congestion_logit = self.congestion_head(shared).squeeze(-1)
        return speed_pred, congestion_logit


def build_segment_sequences(
    df: pd.DataFrame,
    feature_cols: List[str],
    scaler: StandardScaler,
    seq_len: int = 12,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    """
    Construct sliding temporal sequences strictly within each segment and partition.
    Target at index i is the observation at step i (using features from i-seq_len+1 .. i,
    where lag features inside step i are strictly <= t-1).
    """
    X_seqs, y_speeds, y_congs, meta_rows = [], [], [], []

    for seg_id, seg_df in df.sort_values(["segment_id", "timestamp"]).groupby("segment_id", sort=False):
        if len(seg_df) < seq_len:
            continue
        vals = scaler.transform(seg_df[feature_cols].to_numpy(dtype=np.float32))
        speeds = seg_df["speed_kmh"].to_numpy(dtype=np.float32)
        congs = seg_df["is_congested"].to_numpy(dtype=np.float32)
        timestamps = seg_df["timestamp"].to_numpy()

        for end_idx in range(seq_len - 1, len(seg_df)):
            start_idx = end_idx - seq_len + 1
            X_seqs.append(vals[start_idx : end_idx + 1])
            y_speeds.append(speeds[end_idx])
            y_congs.append(congs[end_idx])
            meta_rows.append({"timestamp": timestamps[end_idx], "segment_id": seg_id})

    return (
        np.asarray(X_seqs, dtype=np.float32),
        np.asarray(y_speeds, dtype=np.float32),
        np.asarray(y_congs, dtype=np.float32),
        pd.DataFrame(meta_rows),
    )


def train_and_evaluate_lstm(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: List[str],
    seq_len: int = 12,
    epochs: int = 18,
    batch_size: int = 256,
    lr: float = 1.5e-3,
    save_artifacts: bool = True,
) -> Dict[str, Any]:
    """
    Train PyTorch TrafficLSTM strictly on chronological train sequences, select best checkpoint
    on chronological validation sequences, and report test metrics.
    """
    ensure_directories()
    torch.manual_seed(CITY_CONFIG.random_seed)
    np.random.seed(CITY_CONFIG.random_seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Fit scaler strictly on training split
    scaler = StandardScaler()
    scaler.fit(train_df[feature_cols].to_numpy(dtype=np.float32))

    X_train, y_train_spd, y_train_cng, _ = build_segment_sequences(train_df, feature_cols, scaler, seq_len)
    X_val, y_val_spd, y_val_cng, _ = build_segment_sequences(val_df, feature_cols, scaler, seq_len)
    X_test, y_test_spd, y_test_cng, test_meta = build_segment_sequences(test_df, feature_cols, scaler, seq_len)

    train_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(X_train),
            torch.from_numpy(y_train_spd),
            torch.from_numpy(y_train_cng),
        ),
        batch_size=batch_size,
        shuffle=True,
    )

    model = TrafficLSTM(input_dim=len(feature_cols), hidden_dim=64, num_layers=2, dropout=0.2).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    huber_loss = nn.SmoothL1Loss()
    bce_loss = nn.BCEWithLogitsLoss()

    best_val_loss = float("inf")
    best_state = None
    history = []

    X_val_t = torch.from_numpy(X_val).to(device)
    y_val_spd_t = torch.from_numpy(y_val_spd).to(device)
    y_val_cng_t = torch.from_numpy(y_val_cng).to(device)

    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []
        for bx, by_s, by_c in train_loader:
            bx, by_s, by_c = bx.to(device), by_s.to(device), by_c.to(device)
            optimizer.zero_grad()
            pred_s, pred_c = model(bx)
            loss = huber_loss(pred_s, by_s) + 3.0 * bce_loss(pred_c, by_c)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            train_losses.append(float(loss.item()))

        model.eval()
        with torch.no_grad():
            val_s, val_c = model(X_val_t)
            val_loss = float((huber_loss(val_s, y_val_spd_t) + 3.0 * bce_loss(val_c, y_val_cng_t)).item())
            val_rmse = float(torch.sqrt(torch.mean((val_s - y_val_spd_t) ** 2)).item())

        scheduler.step(val_loss)
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(float(np.mean(train_losses)), 4),
                "val_loss": round(val_loss, 4),
                "val_rmse": round(val_rmse, 4),
            }
        )
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        X_test_t = torch.from_numpy(X_test).to(device)
        test_s, test_c = model(X_test_t)
        pred_speed = np.clip(test_s.cpu().numpy(), 2.0, 120.0)
        pred_prob = torch.sigmoid(test_c).cpu().numpy()

    reg_metrics = regression_metrics(y_test_spd, pred_speed)
    clf_metrics = classification_metrics(y_test_cng.astype(int), pred_prob)

    test_meta["actual_speed_kmh"] = np.round(y_test_spd, 2)
    test_meta["pred_speed_lstm"] = np.round(pred_speed, 2)
    test_meta["actual_is_congested"] = y_test_cng.astype(int)
    test_meta["pred_prob_lstm"] = np.round(pred_prob, 4)

    if save_artifacts:
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "input_dim": len(feature_cols),
                "seq_len": seq_len,
                "feature_cols": feature_cols,
                "scaler_mean": scaler.mean_.tolist(),
                "scaler_scale": scaler.scale_.tolist(),
            },
            MODELS_DIR / "traffic_lstm.pt",
        )
        with open(REPORTS_DIR / "lstm_metrics.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "regression": reg_metrics,
                    "classification": clf_metrics,
                    "history": history,
                    "device": str(device),
                },
                f,
                indent=2,
            )
        test_meta.to_parquet(REPORTS_DIR / "lstm_test_predictions.parquet", index=False)

    return {
        "model": model,
        "scaler": scaler,
        "reg_metrics": reg_metrics,
        "clf_metrics": clf_metrics,
        "history": history,
        "test_predictions": test_meta,
    }
