"""Congestion-aware route optimization on the MetroFlow geospatial road network."""

from __future__ import annotations

from typing import Any, Dict, List

import networkx as nx
import pandas as pd


def optimize_route(
    graph: nx.DiGraph,
    network_predictions: pd.DataFrame,
    origin_node: str,
    destination_node: str,
) -> Dict[str, Any]:
    """
    Compare a naive shortest-time (free-flow speed limit) route against a TrafficFlow
    congestion-aware optimal route using predicted segment speeds & congestion penalties.
    """
    if origin_node not in graph.nodes:
        raise ValueError(f"Unknown origin node: {origin_node}")
    if destination_node not in graph.nodes:
        raise ValueError(f"Unknown destination node: {destination_node}")
    if origin_node == destination_node:
        raise ValueError("Origin and destination nodes must differ.")

    pred_lookup = network_predictions.set_index("segment_id").to_dict(orient="index")

    # Populate edge weights for free-flow vs congestion-aware routing
    weighted_graph = graph.copy()
    for u, v, data in weighted_graph.edges(data=True):
        seg_id = data["segment_id"]
        length_km = float(data["length_km"])
        limit_kmh = float(data["speed_limit_kmh"])
        pred_info = pred_lookup.get(seg_id, {})

        pred_speed = max(4.0, float(pred_info.get("predicted_speed_kmh", limit_kmh * 0.75)))
        cong_prob = float(pred_info.get("congestion_probability", 0.25))

        # Naive route assumes free-flow 90% of speed limit
        naive_travel_min = (length_km / (limit_kmh * 0.90)) * 60.0
        # Actual expected travel time under predicted congestion + intersection delay penalty
        actual_travel_min = (length_km / pred_speed) * 60.0 + (cong_prob * 0.65)

        data["naive_weight"] = naive_travel_min
        data["optimized_weight"] = actual_travel_min
        data["actual_travel_min"] = (length_km / pred_speed) * 60.0
        data["pred_speed_kmh"] = pred_speed
        data["congestion_probability"] = cong_prob

    naive_nodes = nx.shortest_path(weighted_graph, origin_node, destination_node, weight="naive_weight")
    opt_nodes = nx.shortest_path(weighted_graph, origin_node, destination_node, weight="optimized_weight")

    def summarize_path(nodes: List[str]) -> Dict[str, Any]:
        total_dist = 0.0
        total_actual_min = 0.0
        avg_cong_probs = []
        segments_detail = []
        coords = []

        for idx, nid in enumerate(nodes):
            n_data = weighted_graph.nodes[nid]
            coords.append([float(n_data["lat"]), float(n_data["lon"])])
            if idx < len(nodes) - 1:
                u, v = nid, nodes[idx + 1]
                edge = weighted_graph[u][v]
                total_dist += float(edge["length_km"])
                total_actual_min += float(edge["actual_travel_min"])
                avg_cong_probs.append(float(edge["congestion_probability"]))
                segments_detail.append(
                    {
                        "segment_id": edge["segment_id"],
                        "segment_name": edge["segment_name"],
                        "from_node": u,
                        "to_node": v,
                        "length_km": round(float(edge["length_km"]), 2),
                        "predicted_speed_kmh": round(float(edge["pred_speed_kmh"]), 1),
                        "congestion_probability": round(float(edge["congestion_probability"]), 3),
                        "eta_min": round(float(edge["actual_travel_min"]), 2),
                    }
                )

        return {
            "nodes": nodes,
            "node_names": [weighted_graph.nodes[n]["node_name"] for n in nodes],
            "coordinates": coords,
            "total_distance_km": round(total_dist, 2),
            "expected_eta_min": round(total_actual_min, 2),
            "avg_congestion_probability": round(sum(avg_cong_probs) / max(1, len(avg_cong_probs)), 3),
            "segments": segments_detail,
        }

    naive_summary = summarize_path(naive_nodes)
    opt_summary = summarize_path(opt_nodes)

    time_saved_min = round(max(0.0, naive_summary["expected_eta_min"] - opt_summary["expected_eta_min"]), 2)
    pct_saved = round(
        (time_saved_min / naive_summary["expected_eta_min"] * 100.0)
        if naive_summary["expected_eta_min"] > 0
        else 0.0,
        1,
    )

    return {
        "origin_node": origin_node,
        "destination_node": destination_node,
        "naive_route": naive_summary,
        "optimized_route": opt_summary,
        "routes_differ": naive_nodes != opt_nodes,
        "time_saved_min": time_saved_min,
        "time_saved_pct": pct_saved,
    }
