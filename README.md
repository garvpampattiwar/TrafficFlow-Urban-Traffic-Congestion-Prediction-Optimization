# TrafficFlow — Urban Traffic Congestion Prediction & Optimization

**Code A Nova | Internship Program 2026 | Project 6 (15-Day Extended Production Track)**

TrafficFlow is an end-to-end geospatial data science and machine learning system for predicting urban traffic congestion, explaining spatiotemporal congestion drivers via SHAP, and recommending congestion-aware optimal routes through an interactive **Streamlit + Folium** dashboard backed by a **FastAPI** REST service and an **Apache Airflow** pipeline.

---

## Architecture & Tech Stack

| Layer | Technology | Purpose |
| :--- | :--- | :--- |
| **Geospatial & Cleaning** | `GeoPandas`, `Shapely`, `PyProj`, `Pandas` | 6 urban districts (`EPSG:4326`), 16 intersections, 54 directed corridors, spatial join (`sjoin`), GPS anomaly filtering, outlier & causal imputation |
| **Feature Engineering** | `Pandas`, `NumPy`, `NetworkX` | 43 leakage-free features: cyclical time, weather severity, road centrality, strictly causal `shift(1)` lags & upstream spillover |
| **ML & Deep Learning** | `Scikit-Learn`, `XGBoost`, `PyTorch` | Baseline (`Ridge` / `LogisticRegression`), `RandomForest`, `XGBoost` (early stopping), and dual-head `TrafficLSTM` |
| **Explainability** | `SHAP` (`TreeExplainer`) | Global feature importance, district-level SHAP breakdown, beeswarm summary, and local per-segment waterfall explanations |
| **Routing Optimization** | `NetworkX` | Compares naive free-flow shortest path vs. congestion-aware optimal routing using predicted segment speeds |
| **REST API (Day 12)** | `FastAPI`, `Uvicorn`, `Pydantic` | Decoupled inference & routing endpoints (`/health`, `/segments`, `/metrics`, `/explain/global`, `/predict`, `/predict/network`, `/route/optimize`) |
| **Dashboard (Days 7–10)** | `Streamlit`, `Folium`, `streamlit-folium`, `Plotly` | Interactive hotspot map, smart route optimizer, EDA analytics, model/SHAP diagnostics, and API explorer |
| **Orchestration & CI/CD** | `Apache Airflow`, `Pytest`, `GitHub Actions`, `Docker` | Daily retraining DAG, chronological leakage guards, automated tests, and multi-container deployment |

---

## Chronological Leakage-Free Evaluation Results

To prevent temporal data leakage, all lag/rolling features use `shift(1)` per segment, and train/validation/test partitions are split strictly by unique sorted timestamps (`70% Train` / `15% Validation` / `15% Test`, verified by `tests/test_no_leakage.py`).

### Speed Regression (Held-Out Test Set — 11,419 observations)
| Model | RMSE (km/h) | MAE (km/h) | R² | MAPE (%) |
| :--- | :---: | :---: | :---: | :---: |
| Baseline (`Ridge`) | 3.3170 | 2.5475 | 0.9497 | 8.37% |
| `Random Forest` | 3.1137 | 2.3949 | 0.9557 | 7.90% |
| `XGBoost` | 2.9189 | 2.2626 | 0.9610 | 7.41% |
| **PyTorch `TrafficLSTM`** | **2.9130** | **2.2586** | **0.9609** | **7.35%** |

### Congestion Classification (Held-Out Test Set)
| Model | ROC-AUC | F1 | Precision | Recall | LogLoss |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline (`LogisticRegression`) | 0.9726 | 0.8505 | 0.8588 | 0.8423 | 0.1891 |
| `Random Forest` | 0.9709 | 0.8494 | 0.8619 | 0.8373 | 0.2004 |
| **`XGBoost`** | **0.9732** | 0.8478 | 0.8615 | 0.8345 | **0.1872** |
| PyTorch `TrafficLSTM` | 0.9721 | 0.8422 | 0.8883 | 0.8006 | 0.1974 |

### Top Global SHAP Drivers (`XGBoost` Speed Predictor)
1. `speed_lag_1h` (mean |SHAP| = 6.4808)
2. `speed_limit_kmh` (mean |SHAP| = 3.0181)
3. `weather_severity` (mean |SHAP| = 1.5001)
4. `is_rush_hour` (mean |SHAP| = 1.1671)
5. `visibility_km` (mean |SHAP| = 0.9796)

---

## Quickstart

### 1. Install Dependencies
```bash
pip install -r requirements.txt
pip install --no-deps -e .
```

### 2. Run the Full Data, ML/LSTM & SHAP Pipeline
```bash
python -m trafficflow.pipeline --days 60 --lstm-epochs 15
```

### 3. Launch the FastAPI REST Service (Terminal 1)
```bash
uvicorn trafficflow.api.main:app --host 0.0.0.0 --port 8000
```

### 4. Launch the Interactive Streamlit Dashboard (Terminal 2)
```bash
streamlit run app/streamlit_app.py
```

### 5. Run Automated Tests & Temporal Leakage Checks
```bash
pytest -v
```

### 6. Containerized Deployment (Docker Compose)
```bash
docker compose up --build
```

---

## Project Structure

```text
├── .github/workflows/ci.yml              # GitHub Actions CI/CD (pytest + smoke pipeline)
├── airflow/dags/trafficflow_pipeline_dag.py  # Airflow daily retraining & SHAP DAG
├── app/streamlit_app.py                  # Interactive Streamlit + Folium + Plotly dashboard
├── docs/PRESENTATION_OUTLINE.md          # Final presentation video storyboard
├── notebooks/
│   ├── 01_eda_geospatial_cleaning.ipynb  # Data audit, GeoPandas mapping & EDA
│   └── 02_modeling_lstm_shap_explainability.ipynb  # Tabular ML, LSTM, SHAP & Routing
├── src/trafficflow/
│   ├── api/main.py                       # FastAPI REST service
│   ├── models/
│   │   ├── tabular.py                    # Baseline, Random Forest & XGBoost
│   │   └── lstm_model.py                 # PyTorch TrafficLSTM sequence model
│   ├── cleaning.py                       # Deduplication, spatial & outlier cleaning
│   ├── config.py                         # Paths & city bounding-box configuration
│   ├── data_generator.py                 # Messy urban traffic probe data generator
│   ├── explainability.py                 # TreeSHAP global & local explanations
│   ├── features.py                       # Leakage-free spatiotemporal features
│   ├── geo.py                            # GeoPandas districts, intersections & road graph
│   ├── inference.py                      # Unified prediction & scenario engine
│   ├── pipeline.py                       # End-to-end pipeline CLI
│   ├── routing.py                        # NetworkX congestion-aware route optimizer
│   └── split.py                          # Strict chronological splitting & leakage assertions
├── tests/
│   ├── test_cleaning_and_geo.py
│   ├── test_models_routing_api.py
│   └── test_no_leakage.py
├── Dockerfile.api
├── Dockerfile.dashboard
├── docker-compose.yml
├── pyproject.toml
└── requirements.txt
```
