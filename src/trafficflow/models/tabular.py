"""Tabular ML models: Baseline (Ridge / Logistic), Random Forest, and XGBoost."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

from trafficflow.config import CITY_CONFIG, MODELS_DIR, REPORTS_DIR, ensure_directories


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute RMSE, MAE, MAPE, and R2 for speed prediction."""
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true - y_pred) / np.clip(y_true, 1.0, None))) * 100.0)
    return {
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "r2": round(r2, 4),
        "mape_pct": round(mape, 2),
    }


def classification_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    """Compute ROC-AUC, F1, Precision, Recall, Accuracy, and LogLoss for congestion prediction."""
    y_prob_clipped = np.clip(y_prob, 1e-6, 1.0 - 1e-6)
    y_pred = (y_prob_clipped >= threshold).astype(int)
    auc = float(roc_auc_score(y_true, y_prob_clipped)) if len(np.unique(y_true)) > 1 else 0.5
    return {
        "roc_auc": round(auc, 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "log_loss": round(float(log_loss(y_true, y_prob_clipped, labels=[0, 1])), 4),
    }


def train_and_evaluate_tabular_models(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: List[str],
    save_artifacts: bool = True,
) -> Dict[str, Any]:
    """
    Train Baseline (Ridge + LogisticRegression), Random Forest, and XGBoost models
    strictly using chronological train/val/test partitions.
    """
    ensure_directories()
    seed = CITY_CONFIG.random_seed

    X_train = train_df[feature_cols].to_numpy(dtype=np.float32)
    y_train_reg = train_df["speed_kmh"].to_numpy(dtype=np.float32)
    y_train_clf = train_df["is_congested"].to_numpy(dtype=int)

    X_val = val_df[feature_cols].to_numpy(dtype=np.float32)
    y_val_reg = val_df["speed_kmh"].to_numpy(dtype=np.float32)
    y_val_clf = val_df["is_congested"].to_numpy(dtype=int)

    X_test = test_df[feature_cols].to_numpy(dtype=np.float32)
    y_test_reg = test_df["speed_kmh"].to_numpy(dtype=np.float32)
    y_test_clf = test_df["is_congested"].to_numpy(dtype=int)

    # 1. Baseline Models (Ridge & LogisticRegression with StandardScaler fit on train only)
    baseline_reg = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=5.0))])
    baseline_reg.fit(X_train, y_train_reg)

    baseline_clf = Pipeline(
        [("scaler", StandardScaler()), ("model", LogisticRegression(max_iter=1000, C=1.0, random_state=seed))]
    )
    baseline_clf.fit(X_train, y_train_clf)

    # 2. Random Forest (select best max_depth on validation RMSE)
    best_rf_reg = None
    best_rf_val_rmse = float("inf")
    for depth in (10, 14):
        cand = RandomForestRegressor(
            n_estimators=120,
            max_depth=depth,
            min_samples_leaf=4,
            n_jobs=-1,
            random_state=seed,
        )
        cand.fit(X_train, y_train_reg)
        val_pred = cand.predict(X_val)
        rmse = float(np.sqrt(mean_squared_error(y_val_reg, val_pred)))
        if rmse < best_rf_val_rmse:
            best_rf_val_rmse = rmse
            best_rf_reg = cand

    rf_clf = RandomForestClassifier(
        n_estimators=120,
        max_depth=best_rf_reg.max_depth,
        min_samples_leaf=4,
        n_jobs=-1,
        random_state=seed,
    )
    rf_clf.fit(X_train, y_train_clf)

    # 3. XGBoost (tuned with early stopping on chronological validation set)
    xgb_reg = XGBRegressor(
        n_estimators=450,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_alpha=0.5,
        reg_lambda=1.5,
        early_stopping_rounds=25,
        eval_metric="rmse",
        random_state=seed,
        n_jobs=-1,
    )
    xgb_reg.fit(X_train, y_train_reg, eval_set=[(X_val, y_val_reg)], verbose=False)

    xgb_clf = XGBClassifier(
        n_estimators=450,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_alpha=0.5,
        reg_lambda=1.5,
        early_stopping_rounds=25,
        eval_metric="logloss",
        random_state=seed,
        n_jobs=-1,
    )
    xgb_clf.fit(X_train, y_train_clf, eval_set=[(X_val, y_val_clf)], verbose=False)

    # Evaluate all models on held-out chronological Test set
    models_reg = {
        "Baseline (Ridge)": baseline_reg,
        "Random Forest": best_rf_reg,
        "XGBoost": xgb_reg,
    }
    models_clf = {
        "Baseline (Logistic)": baseline_clf,
        "Random Forest": rf_clf,
        "XGBoost": xgb_clf,
    }

    reg_results = {}
    test_predictions = test_df[["timestamp", "segment_id", "district_id", "speed_kmh", "speed_limit_kmh", "is_congested"]].copy()

    for name, model in models_reg.items():
        preds = np.clip(model.predict(X_test), 2.0, 120.0)
        reg_results[name] = regression_metrics(y_test_reg, preds)
        slug = name.lower().split()[0]
        test_predictions[f"pred_speed_{slug}"] = np.round(preds, 2)

    clf_results = {}
    for name, model in models_clf.items():
        probs = model.predict_proba(X_test)[:, 1]
        clf_results[name] = classification_metrics(y_test_clf, probs)
        slug = name.lower().split()[0]
        test_predictions[f"pred_prob_{slug}"] = np.round(probs, 4)

    bundle = {
        "feature_cols": feature_cols,
        "reg_models": models_reg,
        "clf_models": models_clf,
        "reg_metrics": reg_results,
        "clf_metrics": clf_results,
        "test_predictions": test_predictions,
    }

    if save_artifacts:
        joblib.dump(
            {
                "feature_cols": feature_cols,
                "baseline_reg": baseline_reg,
                "baseline_clf": baseline_clf,
                "rf_reg": best_rf_reg,
                "rf_clf": rf_clf,
                "xgb_reg": xgb_reg,
                "xgb_clf": xgb_clf,
            },
            MODELS_DIR / "tabular_models.joblib",
        )
        test_predictions.to_parquet(REPORTS_DIR / "test_predictions.parquet", index=False)
        with open(REPORTS_DIR / "tabular_metrics.json", "w", encoding="utf-8") as f:
            json.dump({"regression": reg_results, "classification": clf_results}, f, indent=2)

    return bundle
