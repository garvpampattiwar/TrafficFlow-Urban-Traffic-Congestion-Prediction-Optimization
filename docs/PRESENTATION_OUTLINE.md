# TrafficFlow — Final Presentation Video Storyboard (5–7 Minutes)

This outline maps directly to the **Code A Nova 2026 Project 6 Evaluation Rubric** (Data Processing 20%, Modeling 25%, Visualization 25%, Deployment 20%, Communication 10%).

## Slide 1: Problem & Domain Context (45s)
- Urban traffic congestion creates nonlinear delays across interconnected arterial and downtown corridors.
- **Objective**: Predict segment-level speed and congestion probability without temporal leakage, explain the drivers via SHAP, and optimize routing dynamically.

## Slide 2: Geospatial Network & Messy Data Audit (60s)
- **GeoPandas Network (`EPSG:4326`)**: 6 urban districts, 16 intersections, 54 directed road segments with lane count, road class, speed limit, distance to CBD, and NetworkX edge betweenness centrality.
- **Data Cleaning Pipeline**:
  - Deduplication of `(segment_id, timestamp)` sensor pings.
  - GeoPandas polygon containment filtering to remove out-of-bounds GPS spatial anomalies.
  - Physical/segment-aware speed outlier removal (`< 2` or `> 120 km/h`).
  - Causal forward-fill imputation per segment (no future look-ahead).

## Slide 3: Leakage-Free Feature Engineering & Chronological Split (60s)
- **Constraint Enforcement**: Random shuffling leaks future traffic states into training. We enforce a strict **70% Train / 15% Validation / 15% Test** chronological split (`assert_no_temporal_leakage`).
- **43 Spatiotemporal Features**:
  - Cyclical time encodings (`sin/cos` hour & day-of-week), rush hour & holiday flags.
  - Weather severity, precipitation, visibility, temperature, city events.
  - Strictly causal `shift(1)` autoregressive lags (`1h`, `2h`, `24h`), `3h`/`6h` rolling speeds, and upstream intersection congestion spillover.

## Slide 4: Model Progression — Baseline to PyTorch LSTM (75s)
- Compare **Baseline (Ridge / Logistic Regression)** → **Random Forest** → **Tuned XGBoost** → **PyTorch Dual-Head `TrafficLSTM`** (12-hour temporal sequences).
- Walk through Speed Regression (`RMSE`, `MAE`, `R²`) and Congestion Classification (`ROC-AUC`, `F1`, `LogLoss`) on the held-out chronological test set.

## Slide 5: Deep Model Explainability with SHAP (60s)
- **TreeSHAP Global Importance**: Which features drive urban congestion most strongly (recent lagged corridor speed, upstream spillover, rush-hour cycles, weather severity, road class).
- **Local Waterfall Explanations**: Real-time explanation for any single road segment prediction inside the dashboard and REST API.

## Slide 6: Live Demo — Decoupled FastAPI, Airflow & Streamlit Dashboard (90s)
- **Tab 1**: Interactive **Folium** congestion hotspot map with district shading & regional filtering.
- **Tab 2**: **Congestion-Aware Route Optimizer** comparing Naive Free-Flow vs. TrafficFlow Optimal Route (travel time saved + dynamic rerouting).
- **Tab 3–5**: Plotly EDA charts, SHAP insights, **Airflow DAG** (`airflow/dags/trafficflow_pipeline_dag.py`), **FastAPI** (`/predict`, `/predict/network`, `/route/optimize`), and **GitHub Actions CI/CD**.
