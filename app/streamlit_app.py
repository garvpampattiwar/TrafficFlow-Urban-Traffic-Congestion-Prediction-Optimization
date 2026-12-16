"""TrafficFlow — Interactive Urban Traffic Congestion & Route Optimization Dashboard."""

from __future__ import annotations

import json
import os
import sys
from datetime import date
from pathlib import Path
from typing import Any, Dict, List

import folium
import httpx
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from streamlit_folium import st_folium

# Ensure `src` is importable when running `streamlit run app/streamlit_app.py` directly
ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from trafficflow.config import CITY_CONFIG, MODELS_DIR, PROCESSED_DATA_DIR, REPORTS_DIR
from trafficflow.geo import build_districts_gdf, build_intersections_gdf, build_road_network
from trafficflow.inference import (
    load_cleaned_data,
    load_reports,
    predict_network_state,
    predict_segment_with_explanation,
)
from trafficflow.pipeline import run_full_pipeline
from trafficflow.routing import optimize_route

st.set_page_config(
    page_title="TrafficFlow — Urban Congestion Prediction & Routing",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

LEVEL_COLORS = {
    "Low": "#16a34a",
    "Moderate": "#f59e0b",
    "Severe": "#dc2626",
}


def ensure_artifacts_ready() -> None:
    """Auto-run pipeline once if model, data, or report artifacts do not exist yet."""
    required = (
        REPORTS_DIR / "pipeline_summary.json",
        MODELS_DIR / "tabular_models.joblib",
        PROCESSED_DATA_DIR / "traffic_cleaned.parquet",
    )
    if not all(p.exists() for p in required):
        with st.spinner("Initializing TrafficFlow pipeline (first-time setup)..."):
            run_full_pipeline(num_days=60, lstm_epochs=12, force_regenerate=False)


def fetch_network_predictions(
    use_api: bool,
    api_url: str,
    timestamp_str: str,
    weather_condition: str,
    special_event: int,
    temperature_c: float,
    model_name: str,
) -> pd.DataFrame:
    """Fetch network predictions from FastAPI if enabled, else run local inference."""
    segments_gdf, _ = build_road_network()
    if use_api:
        try:
            resp = httpx.post(
                f"{api_url.rstrip('/')}/predict/network",
                json={
                    "timestamp": timestamp_str,
                    "weather_condition": weather_condition,
                    "special_event": special_event,
                    "temperature_c": temperature_c,
                    "model_name": model_name,
                },
                timeout=8.0,
            )
            resp.raise_for_status()
            api_df = pd.DataFrame(resp.json()["segments"])
            merged = segments_gdf.drop(columns=["geometry"]).merge(
                api_df[
                    [
                        "segment_id",
                        "predicted_speed_kmh",
                        "congestion_probability",
                        "predicted_congestion_index",
                        "predicted_congestion_level",
                        "eta_min",
                    ]
                ],
                on="segment_id",
                how="left",
            )
            return merged
        except Exception as exc:
            st.warning(f"API unreachable ({exc}); falling back to local inference engine.")

    return predict_network_state(
        timestamp_str=timestamp_str,
        weather_condition=weather_condition,
        special_event=special_event,
        temperature_c=temperature_c,
        model_name=model_name,
    )


def fetch_route_optimization(
    use_api: bool,
    api_url: str,
    origin_node: str,
    destination_node: str,
    timestamp_str: str,
    weather_condition: str,
    special_event: int,
    temperature_c: float,
    net_preds: pd.DataFrame,
) -> Dict[str, Any]:
    """Compute naive vs congestion-aware route via FastAPI or local routing engine."""
    if use_api:
        try:
            resp = httpx.post(
                f"{api_url.rstrip('/')}/route/optimize",
                json={
                    "origin_node": origin_node,
                    "destination_node": destination_node,
                    "timestamp": timestamp_str,
                    "weather_condition": weather_condition,
                    "special_event": special_event,
                    "temperature_c": temperature_c,
                },
                timeout=8.0,
            )
            resp.raise_for_status()
            return resp.json()
        except Exception:
            pass

    _, graph = build_road_network()
    return optimize_route(
        graph=graph,
        network_predictions=net_preds,
        origin_node=origin_node,
        destination_node=destination_node,
    )


def build_congestion_folium_map(
    pred_df: pd.DataFrame,
    selected_districts: List[str],
) -> folium.Map:
    """Create an interactive Folium map of district polygons, road segments, and hotspots."""
    m = folium.Map(
        location=[CITY_CONFIG.center_lat, CITY_CONFIG.center_lon],
        zoom_start=13,
        tiles="OpenStreetMap",
    )

    districts_gdf = build_districts_gdf()
    dist_stats = (
        pred_df.groupby("district_id", as_index=False)
        .agg(
            avg_speed=("predicted_speed_kmh", "mean"),
            avg_cong=("predicted_congestion_index", "mean"),
        )
    )
    districts_merged = districts_gdf.merge(dist_stats, on="district_id", how="left")

    for _, d_row in districts_merged.iterrows():
        is_active = d_row["district_id"] in selected_districts
        avg_c = float(d_row["avg_cong"]) if pd.notna(d_row["avg_cong"]) else 0.3
        fill_color = "#dc2626" if avg_c >= 0.55 else ("#f59e0b" if avg_c >= 0.35 else "#22c55e")
        folium.GeoJson(
            data=d_row["geometry"].__geo_interface__,
            style_function=lambda _, fc=fill_color, act=is_active: {
                "fillColor": fc,
                "color": "#334155" if act else "#94a3b8",
                "weight": 2 if act else 1,
                "fillOpacity": 0.16 if act else 0.04,
            },
            tooltip=(
                f"<b>{d_row['district_name']}</b> ({d_row['district_id']})<br>"
                f"Land Use: {d_row['land_use']}<br>"
                f"Avg Speed: {d_row['avg_speed']:.1f} km/h | Congestion Index: {avg_c:.2f}"
            ),
        ).add_to(m)

    filtered_segs = pred_df[pred_df["district_id"].isin(selected_districts)].copy()
    for _, row in filtered_segs.iterrows():
        level = row["predicted_congestion_level"]
        color = LEVEL_COLORS.get(level, "#3b82f6")
        weight = 7 if level == "Severe" else (5 if level == "Moderate" else 4)
        # Offset reverse direction slightly so bidirectional edges are both clickable
        offset = 0.00035 if row.get("direction", "FWD") == "FWD" else -0.00035
        coords = [
            [float(row["from_lat"]) + offset, float(row["from_lon"]) + offset],
            [float(row["to_lat"]) + offset, float(row["to_lon"]) + offset],
        ]
        popup_html = (
            f"<b>{row['segment_name']}</b> ({row['segment_id']})<br>"
            f"District: {row['district_name']}<br>"
            f"Class: {row['road_class']} ({row['lanes']} lanes)<br>"
            f"Predicted Speed: <b>{row['predicted_speed_kmh']:.1f}</b> / {row['speed_limit_kmh']:.0f} km/h<br>"
            f"Congestion Level: <b>{level}</b> (Prob: {row['congestion_probability']:.0%})<br>"
            f"Segment ETA: {row['eta_min']:.1f} min"
        )
        folium.PolyLine(
            locations=coords,
            color=color,
            weight=weight,
            opacity=0.88,
            tooltip=f"{row['segment_name']}: {row['predicted_speed_kmh']:.1f} km/h ({level})",
            popup=folium.Popup(popup_html, max_width=280),
        ).add_to(m)

        if level == "Severe":
            folium.CircleMarker(
                location=[float(row["mid_lat"]) + offset, float(row["mid_lon"]) + offset],
                radius=6,
                color="#991b1b",
                fill=True,
                fill_color="#ef4444",
                fill_opacity=0.85,
                tooltip=f"Hotspot: {row['segment_name']} ({row['predicted_speed_kmh']:.1f} km/h)",
            ).add_to(m)

    return m


def build_route_folium_map(route_result: Dict[str, Any], pred_df: pd.DataFrame) -> folium.Map:
    """Visualize Naive Free-Flow Route vs Congestion-Aware Optimal Route on Folium."""
    m = folium.Map(
        location=[CITY_CONFIG.center_lat, CITY_CONFIG.center_lon],
        zoom_start=13,
        tiles="OpenStreetMap",
    )

    # Background light road network
    for _, row in pred_df.iterrows():
        folium.PolyLine(
            locations=[[row["from_lat"], row["from_lon"]], [row["to_lat"], row["to_lon"]]],
            color="#cbd5e1",
            weight=2,
            opacity=0.5,
        ).add_to(m)

    naive_coords = route_result["naive_route"]["coordinates"]
    opt_coords = route_result["optimized_route"]["coordinates"]

    folium.PolyLine(
        locations=naive_coords,
        color="#f97316",
        weight=6,
        opacity=0.8,
        dash_array="8, 6",
        tooltip=f"Naive Route ({route_result['naive_route']['expected_eta_min']:.1f} min)",
    ).add_to(m)

    folium.PolyLine(
        locations=opt_coords,
        color="#10b981",
        weight=7,
        opacity=0.92,
        tooltip=f"TrafficFlow Optimal Route ({route_result['optimized_route']['expected_eta_min']:.1f} min)",
    ).add_to(m)

    # Origin & Destination markers
    folium.Marker(
        location=opt_coords[0],
        tooltip=f"Origin: {route_result['optimized_route']['node_names'][0]}",
        icon=folium.Icon(color="blue", icon="play", prefix="fa"),
    ).add_to(m)
    folium.Marker(
        location=opt_coords[-1],
        tooltip=f"Destination: {route_result['optimized_route']['node_names'][-1]}",
        icon=folium.Icon(color="green", icon="flag-checkered", prefix="fa"),
    ).add_to(m)

    return m


def main() -> None:
    ensure_artifacts_ready()

    st.title("🚦 TrafficFlow — Urban Traffic Congestion Prediction & Optimization")
    st.caption(
        "Geospatial Analytics (GeoPandas + Folium) • Leakage-Free Spatiotemporal ML (XGBoost + PyTorch LSTM) • "
        "SHAP Explainability • Congestion-Aware Routing & FastAPI"
    )

    districts_gdf = build_districts_gdf()
    all_district_ids = districts_gdf["district_id"].tolist()
    district_labels = {
        row["district_id"]: f"{row['district_name']} ({row['district_id']})"
        for _, row in districts_gdf.iterrows()
    }

    # --- Sidebar Controls ---
    with st.sidebar:
        st.header("🎛️ Simulation & Filter Controls")
        default_api = os.environ.get("TRAFFICFLOW_API_URL", "http://localhost:8000")
        use_api = st.toggle("Use Decoupled FastAPI Service", value=False)
        api_url = st.text_input("FastAPI Base URL", value=default_api, disabled=not use_api)

        if use_api:
            try:
                r = httpx.get(f"{api_url.rstrip('/')}/health", timeout=2.0)
                if r.status_code == 200:
                    st.success("API Connected: Healthy")
                else:
                    st.warning(f"API Status: {r.status_code}")
            except Exception:
                st.warning("API Offline — Local Engine Fallback Active")

        st.subheader("Forecast Time & Conditions")
        sel_date = st.date_input("Target Date", value=date(2026, 11, 18))
        sel_hour = st.slider("Hour of Day", min_value=0, max_value=23, value=17, format="%02d:00")
        sel_weather = st.selectbox("Weather Condition", options=["Clear", "Rain", "Heavy Rain", "Fog"], index=0)
        sel_temp = st.slider("Temperature (°C)", min_value=-5.0, max_value=35.0, value=14.0, step=0.5)
        sel_event = st.checkbox("Major City Event (Midtown/CBD)", value=False)

        st.subheader("Region & Model Selection")
        selected_districts = st.multiselect(
            "Filter Districts",
            options=all_district_ids,
            default=all_district_ids,
            format_func=lambda x: district_labels.get(x, x),
        )
        if not selected_districts:
            selected_districts = all_district_ids

        model_choice = st.selectbox(
            "Prediction Model",
            options=["xgboost", "random_forest", "baseline"],
            format_func=lambda m: {
                "xgboost": "XGBoost (Primary)",
                "random_forest": "Random Forest",
                "baseline": "Baseline (Ridge / Logistic)",
            }[m],
        )

    target_ts_str = f"{sel_date.isoformat()}T{sel_hour:02d}:00:00"
    pred_df = fetch_network_predictions(
        use_api=use_api,
        api_url=api_url,
        timestamp_str=target_ts_str,
        weather_condition=sel_weather,
        special_event=int(sel_event),
        temperature_c=sel_temp,
        model_name=model_choice,
    )
    filtered_df = pred_df[pred_df["district_id"].isin(selected_districts)].copy()

    tabs = st.tabs(
        [
            "🗺️ Geospatial Congestion Map",
            "🧭 Smart Route Optimizer",
            "📊 EDA & Temporal Analytics",
            "🧠 Models, LSTM & SHAP",
            "⚙️ Pipeline & REST API",
        ]
    )

    # --- TAB 1: Geospatial Congestion Map & Local SHAP ---
    with tabs[0]:
        c1, c2, c3, c4 = st.columns(4)
        avg_spd = float(filtered_df["predicted_speed_kmh"].mean())
        pct_congested = float((filtered_df["congestion_probability"] >= 0.5).mean() * 100.0)
        severe_cnt = int((filtered_df["predicted_congestion_level"] == "Severe").sum())
        avg_idx = float(filtered_df["predicted_congestion_index"].mean())

        c1.metric("Network Avg Speed", f"{avg_spd:.1f} km/h")
        c2.metric("Congested Segments", f"{pct_congested:.1f}%")
        c3.metric("Severe Hotspots", f"{severe_cnt}")
        c4.metric("Mean Congestion Index", f"{avg_idx:.2f}")

        map_col, detail_col = st.columns([1.45, 1.0])
        with map_col:
            st.subheader(f"Predicted Congestion Hotspots — {sel_date} {sel_hour:02d}:00 ({sel_weather})")
            f_map = build_congestion_folium_map(pred_df, selected_districts)
            st_folium(f_map, width=None, height=520, returned_objects=[])
            st.caption("Legend: 🟢 Low Congestion | 🟠 Moderate Congestion | 🔴 Severe Hotspot (pulsing marker)")

        with detail_col:
            st.subheader("Top Congestion Hotspots")
            top_hotspots = filtered_df.sort_values("congestion_probability", ascending=False)[
                [
                    "segment_id",
                    "segment_name",
                    "district_id",
                    "predicted_speed_kmh",
                    "congestion_probability",
                    "predicted_congestion_level",
                ]
            ].head(10)
            st.dataframe(top_hotspots, use_container_width=True, hide_index=True, height=240)

            st.subheader("Local SHAP Driver Explanation")
            seg_options = filtered_df.sort_values("congestion_probability", ascending=False)["segment_id"].tolist()
            seg_name_map = dict(zip(filtered_df["segment_id"], filtered_df["segment_name"]))
            chosen_seg = st.selectbox(
                "Inspect Segment Explanation",
                options=seg_options,
                format_func=lambda s: f"{s} — {seg_name_map.get(s, s)}",
            )
            local_exp = predict_segment_with_explanation(
                segment_id=chosen_seg,
                timestamp_str=target_ts_str,
                weather_condition=sel_weather,
                special_event=int(sel_event),
                temperature_c=sel_temp,
            )
            shap_items = pd.DataFrame(local_exp["shap_explanation"]["top_contributions"])
            shap_items["direction"] = np.where(shap_items["shap_value"] >= 0, "Increases Speed", "Reduces Speed")
            fig_local = px.bar(
                shap_items.sort_values("shap_value"),
                x="shap_value",
                y="feature",
                color="direction",
                orientation="h",
                color_discrete_map={"Increases Speed": "#16a34a", "Reduces Speed": "#dc2626"},
                title=f"Base {local_exp['shap_explanation']['base_value_kmh']:.1f} → Pred {local_exp['predicted_speed_kmh']:.1f} km/h",
            )
            fig_local.update_layout(height=270, margin=dict(l=10, r=10, t=35, b=10), showlegend=True)
            st.plotly_chart(fig_local, use_container_width=True)

    # --- TAB 2: Smart Route Optimizer ---
    with tabs[1]:
        st.subheader("🧭 Congestion-Aware Route Optimization")
        nodes_gdf = build_intersections_gdf()
        node_ids = nodes_gdf["node_id"].tolist()
        node_label_map = {
            row["node_id"]: f"{row['node_id']} — {row['node_name']} ({row['district_id']})"
            for _, row in nodes_gdf.iterrows()
        }

        rc1, rc2 = st.columns(2)
        origin = rc1.selectbox(
            "Origin Intersection",
            options=node_ids,
            index=0,
            format_func=lambda n: node_label_map[n],
        )
        destination = rc2.selectbox(
            "Destination Intersection",
            options=node_ids,
            index=len(node_ids) - 1,
            format_func=lambda n: node_label_map[n],
        )

        if origin == destination:
            st.warning("Please select different Origin and Destination intersections.")
        else:
            route_res = fetch_route_optimization(
                use_api=use_api,
                api_url=api_url,
                origin_node=origin,
                destination_node=destination,
                timestamp_str=target_ts_str,
                weather_condition=sel_weather,
                special_event=int(sel_event),
                temperature_c=sel_temp,
                net_preds=pred_df,
            )

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Naive Route ETA", f"{route_res['naive_route']['expected_eta_min']:.1f} min")
            m2.metric(
                "Optimal Route ETA",
                f"{route_res['optimized_route']['expected_eta_min']:.1f} min",
                delta=f"-{route_res['time_saved_min']:.1f} min",
                delta_color="normal",
            )
            m3.metric("Travel Time Saved", f"{route_res['time_saved_pct']:.1f}%")
            m4.metric(
                "Optimal Route Congestion Risk",
                f"{route_res['optimized_route']['avg_congestion_probability']:.0%}",
            )

            rmap_col, rtbl_col = st.columns([1.3, 1.0])
            with rmap_col:
                route_map = build_route_folium_map(route_res, pred_df)
                st_folium(route_map, width=None, height=470, returned_objects=[])
                st.caption("🟠 Dashed Orange: Naive Shortest-Distance Route | 🟢 Solid Green: TrafficFlow Congestion-Aware Optimal Route")

            with rtbl_col:
                st.markdown("**Optimal Path Sequence**")
                st.info(" → ".join(route_res["optimized_route"]["node_names"]))
                if route_res["routes_differ"]:
                    st.success("TrafficFlow dynamically rerouted around predicted congestion bottlenecks!")
                else:
                    st.info("The shortest path is currently also the fastest congestion-aware route.")
                seg_df = pd.DataFrame(route_res["optimized_route"]["segments"])
                st.dataframe(seg_df, use_container_width=True, hide_index=True, height=310)

    # --- TAB 3: EDA & Temporal Analytics ---
    with tabs[2]:
        st.subheader("📊 Historical Urban Mobility EDA & Cleaning Audit")
        clean_df = load_cleaned_data()
        reports = load_reports()
        audit = reports.get("pipeline_summary", {}).get("cleaning_audit", {})

        if audit:
            a1, a2, a3, a4, a5 = st.columns(5)
            a1.metric("Raw Sensor Rows", f"{audit['raw_rows']:,}")
            a2.metric("Duplicates Removed", f"{audit['duplicates_removed']:,}")
            a3.metric("GeoPandas Spatial Anomalies", f"{audit['spatial_anomalies_removed']:,}")
            a4.metric("Speed Outliers Flagged", f"{audit['speed_outliers_flagged']:,}")
            a5.metric("Clean Valid Rows", f"{audit['clean_rows']:,}")

        eda_df = clean_df[clean_df["district_id"].isin(selected_districts)].copy()
        eda_df["hour"] = eda_df["timestamp"].dt.hour
        eda_df["day_type"] = np.where(eda_df["timestamp"].dt.dayofweek >= 5, "Weekend", "Weekday")

        ch1, ch2 = st.columns(2)
        with ch1:
            hourly = eda_df.groupby(["hour", "day_type"], as_index=False)["speed_kmh"].mean()
            fig_hr = px.line(
                hourly,
                x="hour",
                y="speed_kmh",
                color="day_type",
                markers=True,
                title="Diurnal Speed Profile: Weekday Rush Hours vs Weekend",
                labels={"hour": "Hour of Day", "speed_kmh": "Mean Speed (km/h)", "day_type": "Day Type"},
            )
            st.plotly_chart(fig_hr, use_container_width=True)

        with ch2:
            fig_w = px.box(
                eda_df.sample(min(6000, len(eda_df)), random_state=42),
                x="weather_condition",
                y="speed_kmh",
                color="weather_condition",
                title="Weather Impact on Urban Corridor Speeds",
                labels={"weather_condition": "Weather", "speed_kmh": "Speed (km/h)"},
            )
            st.plotly_chart(fig_w, use_container_width=True)

        heat_df = eda_df.groupby(["district_name", "hour"], as_index=False)["congestion_index"].mean()
        heat_pivot = heat_df.pivot(index="district_name", columns="hour", values="congestion_index")
        fig_heat = px.imshow(
            heat_pivot,
            color_continuous_scale="RdYlGn_r",
            aspect="auto",
            title="Spatial-Temporal Congestion Heatmap (District × Hour)",
            labels=dict(x="Hour of Day", y="District", color="Congestion Index"),
        )
        st.plotly_chart(fig_heat, use_container_width=True)

    # --- TAB 4: Models, LSTM & SHAP Explainability ---
    with tabs[3]:
        st.subheader("🧠 Model Benchmarks (Leakage-Free Chronological Test Set)")
        reports = load_reports()
        tab_m = reports.get("tabular_metrics", {})
        lstm_m = reports.get("lstm_metrics", {})

        reg_rows = []
        for m_name, vals in tab_m.get("regression", {}).items():
            reg_rows.append({"Model": m_name, **vals})
        if "regression" in lstm_m:
            reg_rows.append({"Model": "PyTorch TrafficLSTM", **lstm_m["regression"]})

        clf_rows = []
        for m_name, vals in tab_m.get("classification", {}).items():
            clf_rows.append({"Model": m_name, **vals})
        if "classification" in lstm_m:
            clf_rows.append({"Model": "PyTorch TrafficLSTM", **lstm_m["classification"]})

        mc1, mc2 = st.columns(2)
        with mc1:
            st.markdown("**Speed Regression Metrics (Held-Out Test Split)**")
            st.dataframe(pd.DataFrame(reg_rows), use_container_width=True, hide_index=True)
        with mc2:
            st.markdown("**Congestion Classification Metrics (Held-Out Test Split)**")
            st.dataframe(pd.DataFrame(clf_rows), use_container_width=True, hide_index=True)

        p1, p2 = st.columns(2)
        with p1:
            if (REPORTS_DIR / "test_predictions.parquet").exists():
                tp = pd.read_parquet(REPORTS_DIR / "test_predictions.parquet")
                tp_agg = tp.groupby("timestamp", as_index=False)[
                    ["speed_kmh", "pred_speed_xgboost", "pred_speed_baseline"]
                ].mean()
                fig_ts = go.Figure()
                fig_ts.add_trace(go.Scatter(x=tp_agg["timestamp"], y=tp_agg["speed_kmh"], name="Actual Speed", line=dict(color="#0f172a", width=2)))
                fig_ts.add_trace(go.Scatter(x=tp_agg["timestamp"], y=tp_agg["pred_speed_xgboost"], name="XGBoost Pred", line=dict(color="#10b981", width=2)))
                fig_ts.add_trace(go.Scatter(x=tp_agg["timestamp"], y=tp_agg["pred_speed_baseline"], name="Baseline Pred", line=dict(color="#94a3b8", dash="dot")))
                fig_ts.update_layout(title="Network-Mean Speed: Actual vs Predicted (Chronological Test Set)", yaxis_title="Speed (km/h)")
                st.plotly_chart(fig_ts, use_container_width=True)

        with p2:
            if "history" in lstm_m:
                hist_df = pd.DataFrame(lstm_m["history"])
                fig_lstm = px.line(
                    hist_df,
                    x="epoch",
                    y=["train_loss", "val_loss"],
                    markers=True,
                    title="PyTorch TrafficLSTM Training & Chronological Validation Loss",
                    labels={"value": "Composite Loss", "epoch": "Epoch", "variable": "Split"},
                )
                st.plotly_chart(fig_lstm, use_container_width=True)

        st.divider()
        st.subheader("🔍 Comprehensive SHAP Value Explainability (XGBoost)")
        shap_global_path = REPORTS_DIR / "shap_global_importance.csv"
        shap_bee_path = REPORTS_DIR / "shap_beeswarm_sample.parquet"
        if shap_global_path.exists() and shap_bee_path.exists():
            sg_df = pd.read_csv(shap_global_path).head(15)
            sb_df = pd.read_parquet(shap_bee_path)

            sc1, sc2 = st.columns(2)
            with sc1:
                fig_sg = px.bar(
                    sg_df.sort_values("mean_abs_shap"),
                    x="mean_abs_shap",
                    y="feature",
                    orientation="h",
                    color="mean_signed_shap",
                    color_continuous_scale="RdYlGn",
                    title="Global Feature Importance (Mean |SHAP Value|)",
                )
                st.plotly_chart(fig_sg, use_container_width=True)
            with sc2:
                fig_bee = px.strip(
                    sb_df,
                    x="shap_value",
                    y="feature",
                    color="normalized_value",
                    title="SHAP Feature Impact Distribution (Sampled Test Observations)",
                    labels={"shap_value": "SHAP Impact on Speed (km/h)", "feature": "Feature"},
                )
                st.plotly_chart(fig_bee, use_container_width=True)

    # --- TAB 5: Pipeline & REST API ---
    with tabs[4]:
        st.subheader("⚙️ Airflow Automated Pipeline & FastAPI Decoupled Architecture")
        reports = load_reports()
        summary = reports.get("pipeline_summary", {})
        split_info = summary.get("split_boundaries", {})

        if split_info:
            st.markdown("**Chronological Split Boundaries (Zero Temporal Leakage)**")
            sc1, sc2, sc3 = st.columns(3)
            sc1.info(f"**Train (70%)**: {split_info['train_start'][:10]} → {split_info['train_end'][:10]} ({split_info['train_rows']:,} rows)")
            sc2.info(f"**Validation (15%)**: {split_info['val_start'][:10]} → {split_info['val_end'][:10]} ({split_info['val_rows']:,} rows)")
            sc3.info(f"**Test (15%)**: {split_info['test_start'][:10]} → {split_info['test_end'][:10]} ({split_info['test_rows']:,} rows)")

        st.markdown("**Airflow Daily Retraining DAG (`airflow/dags/trafficflow_pipeline_dag.py`)**")
        st.code(
            "ingest_traffic_data >> clean_and_validate_geodata >> engineer_leakage_free_features >> train_tabular_and_lstm >> compute_shap_and_publish",
            language="python",
        )
        st.markdown("**FastAPI Decoupled Endpoints (`uvicorn trafficflow.api.main:app --port 8000`)**")
        st.code(
            json.dumps(
                {
                    "GET /health": "Service readiness & model status",
                    "GET /segments": "Geospatial road network segments",
                    "GET /metrics": "Baseline, RF, XGBoost, LSTM evaluation metrics",
                    "GET /explain/global": "Global TreeSHAP importance rankings",
                    "POST /predict": "Single segment speed + local SHAP explanation",
                    "POST /predict/network": "Full city network congestion forecast",
                    "POST /route/optimize": "Naive vs Congestion-Aware optimal route",
                },
                indent=2,
            ),
            language="json",
        )


if __name__ == "__main__":
    main()
