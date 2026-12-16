"""Geospatial road network, district polygons, and GeoPandas spatial operations."""

from __future__ import annotations

import math
from typing import Tuple

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
from shapely.geometry import LineString, Point, Polygon

from trafficflow.config import CITY_CONFIG

# 6 urban districts forming a cohesive Manhattan-inspired metro grid
DISTRICT_SPECS = [
    {
        "district_id": "D1_CBD",
        "district_name": "Financial & Civic Core",
        "land_use": "Commercial CBD",
        "base_demand": 1.30,
        "bounds": (-74.018, 40.706, -73.988, 40.732),
    },
    {
        "district_id": "D2_WEST",
        "district_name": "Harbor West Corridor",
        "land_use": "Logistics & Mixed",
        "base_demand": 1.08,
        "bounds": (-74.018, 40.732, -73.988, 40.760),
    },
    {
        "district_id": "D3_MIDTOWN",
        "district_name": "Midtown Transit Hub",
        "land_use": "High-Density Transit",
        "base_demand": 1.38,
        "bounds": (-73.988, 40.732, -73.958, 40.760),
    },
    {
        "district_id": "D4_EASTSIDE",
        "district_name": "East River Industrial",
        "land_use": "Bridge & Arterial",
        "base_demand": 1.15,
        "bounds": (-73.988, 40.706, -73.958, 40.732),
    },
    {
        "district_id": "D5_UPTOWN_W",
        "district_name": "Uptown Parkside West",
        "land_use": "Residential & University",
        "base_demand": 0.92,
        "bounds": (-74.018, 40.760, -73.988, 40.788),
    },
    {
        "district_id": "D6_UPTOWN_E",
        "district_name": "Upper East Medical",
        "land_use": "Hospital & Residential",
        "base_demand": 1.00,
        "bounds": (-73.988, 40.760, -73.958, 40.788),
    },
]

# 16 major intersections arranged in a 4x4 urban grid with slight organic coordinate offsets
INTERSECTIONS = [
    ("N01", "Battery Terminal", 40.7105, -74.0135),
    ("N02", "Civic Plaza", 40.7120, -73.9980),
    ("N03", "Fulton Exchange", 40.7115, -73.9780),
    ("N04", "East Bridge Ramp", 40.7130, -73.9630),
    ("N05", "Hudson Pier", 40.7365, -74.0120),
    ("N06", "SoHo Cross", 40.7375, -73.9970),
    ("N07", "Union Square", 40.7380, -73.9790),
    ("N08", "FDR South Gate", 40.7360, -73.9635),
    ("N09", "Chelsea Terminal", 40.7550, -74.0105),
    ("N10", "Herald Junction", 40.7545, -73.9945),
    ("N11", "Grand Central", 40.7555, -73.9765),
    ("N12", "Queensboro Approach", 40.7565, -73.9625),
    ("N13", "Riverside North", 40.7785, -74.0090),
    ("N14", "Lincoln Circle", 40.7795, -73.9930),
    ("N15", "Museum Mile", 40.7805, -73.9755),
    ("N16", "Harlem River Expressway", 40.7790, -73.9615),
]

# Undirected arterial/highway corridors (will be expanded into directed edges)
CORRIDORS = [
    ("N01", "N02", "Battery-Civic Pkwy", "Arterial", 3, 50.0),
    ("N02", "N03", "Downtown Tunnel Approach", "Highway", 4, 70.0),
    ("N03", "N04", "East Bridge Blvd", "Arterial", 3, 55.0),
    ("N05", "N06", "West Village Ave", "Collector", 2, 40.0),
    ("N06", "N07", "14th St Crosstown", "Arterial", 3, 45.0),
    ("N07", "N08", "Stuyvesant Connector", "Collector", 2, 45.0),
    ("N09", "N10", "34th St Express", "Arterial", 3, 50.0),
    ("N10", "N11", "42nd St Corridor", "Downtown", 2, 38.0),
    ("N11", "N12", "Midtown Bridge Feed", "Highway", 4, 65.0),
    ("N13", "N14", "West 72nd Blvd", "Collector", 2, 45.0),
    ("N14", "N15", "Central Park Transverse", "Arterial", 2, 50.0),
    ("N15", "N16", "Upper East Crosstown", "Collector", 2, 45.0),
    # North-South avenues
    ("N01", "N05", "West Side Highway S", "Highway", 4, 75.0),
    ("N05", "N09", "West Side Highway M", "Highway", 4, 75.0),
    ("N09", "N13", "Henry Hudson Pkwy", "Highway", 4, 80.0),
    ("N02", "N06", "Broadway Lower", "Downtown", 2, 38.0),
    ("N06", "N10", "6th Ave Midtown", "Downtown", 3, 42.0),
    ("N10", "N14", "Broadway Upper", "Arterial", 3, 48.0),
    ("N03", "N07", "Lafayette-4th Ave", "Arterial", 3, 45.0),
    ("N07", "N11", "Park Ave Transit", "Downtown", 3, 42.0),
    ("N11", "N15", "Madison-5th Corridor", "Arterial", 3, 45.0),
    ("N04", "N08", "FDR Drive South", "Highway", 4, 80.0),
    ("N08", "N12", "FDR Drive Midtown", "Highway", 4, 75.0),
    ("N12", "N16", "FDR Drive North", "Highway", 4, 80.0),
    # Key diagonal bypasses
    ("N02", "N07", "Bowery Diagonal", "Arterial", 2, 45.0),
    ("N06", "N11", "Herald-Lexington Link", "Collector", 2, 40.0),
    ("N05", "N10", "Chelsea Bypass", "Arterial", 3, 50.0),
]


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in kilometers between two WGS84 coordinates."""
    r = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)
    a = math.sin(d_phi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def build_districts_gdf() -> gpd.GeoDataFrame:
    """Build GeoDataFrame of urban traffic analysis districts."""
    rows = []
    for d in DISTRICT_SPECS:
        minx, miny, maxx, maxy = d["bounds"]
        poly = Polygon([(minx, miny), (maxx, miny), (maxx, maxy), (minx, maxy), (minx, miny)])
        rows.append(
            {
                "district_id": d["district_id"],
                "district_name": d["district_name"],
                "land_use": d["land_use"],
                "base_demand": d["base_demand"],
                "geometry": poly,
            }
        )
    return gpd.GeoDataFrame(rows, crs="EPSG:4326")


def build_intersections_gdf() -> gpd.GeoDataFrame:
    """Build GeoDataFrame of road intersections spatially joined with districts."""
    nodes = pd.DataFrame(INTERSECTIONS, columns=["node_id", "node_name", "lat", "lon"])
    gdf = gpd.GeoDataFrame(
        nodes,
        geometry=gpd.points_from_xy(nodes["lon"], nodes["lat"]),
        crs="EPSG:4326",
    )
    districts = build_districts_gdf()[["district_id", "district_name", "geometry"]]
    joined = gpd.sjoin(gdf, districts, how="left", predicate="within").drop(columns=["index_right"])
    return joined


def build_road_network() -> Tuple[gpd.GeoDataFrame, nx.DiGraph]:
    """Build directed road segment GeoDataFrame and NetworkX graph with centrality metrics."""
    node_map = {nid: (name, lat, lon) for nid, name, lat, lon in INTERSECTIONS}
    districts_gdf = build_districts_gdf()

    graph = nx.DiGraph()
    for nid, name, lat, lon in INTERSECTIONS:
        graph.add_node(nid, node_name=name, lat=lat, lon=lon)

    cbd_lat, cbd_lon = 40.7420, -73.9880  # Midtown/CBD demand centroid

    rows = []
    seg_idx = 1
    for u, v, name, road_class, lanes, speed_limit in CORRIDORS:
        for src, dst, direction in ((u, v, "FWD"), (v, u, "REV")):
            _, lat1, lon1 = node_map[src]
            _, lat2, lon2 = node_map[dst]
            mid_lat = (lat1 + lat2) / 2.0
            mid_lon = (lon1 + lon2) / 2.0
            length_km = round(max(0.35, haversine_km(lat1, lon1, lat2, lon2)), 3)
            dist_cbd_km = round(haversine_km(mid_lat, mid_lon, cbd_lat, cbd_lon), 3)
            seg_id = f"SEG_{seg_idx:03d}"
            seg_idx += 1

            geom = LineString([(lon1, lat1), (lon2, lat2)])
            rows.append(
                {
                    "segment_id": seg_id,
                    "segment_name": f"{name} ({direction})",
                    "corridor_name": name,
                    "from_node": src,
                    "to_node": dst,
                    "direction": direction,
                    "road_class": road_class,
                    "lanes": lanes,
                    "speed_limit_kmh": speed_limit,
                    "length_km": length_km,
                    "mid_lat": round(mid_lat, 6),
                    "mid_lon": round(mid_lon, 6),
                    "from_lat": lat1,
                    "from_lon": lon1,
                    "to_lat": lat2,
                    "to_lon": lon2,
                    "dist_to_cbd_km": dist_cbd_km,
                    "geometry": geom,
                }
            )
            graph.add_edge(
                src,
                dst,
                segment_id=seg_id,
                segment_name=f"{name} ({direction})",
                road_class=road_class,
                lanes=lanes,
                speed_limit_kmh=speed_limit,
                length_km=length_km,
            )

    segments_gdf = gpd.GeoDataFrame(rows, crs="EPSG:4326")

    # Compute graph centrality and attach to segments
    betweenness = nx.edge_betweenness_centrality(graph, weight="length_km")
    segments_gdf["edge_centrality"] = [
        round(betweenness.get((row["from_node"], row["to_node"]), 0.02), 5)
        for _, row in segments_gdf.iterrows()
    ]

    # Spatial join using segment midpoints to assign district metadata via GeoPandas
    midpoints_gdf = gpd.GeoDataFrame(
        segments_gdf[["segment_id"]].copy(),
        geometry=gpd.points_from_xy(segments_gdf["mid_lon"], segments_gdf["mid_lat"]),
        crs="EPSG:4326",
    )
    joined = gpd.sjoin(
        midpoints_gdf,
        districts_gdf[["district_id", "district_name", "land_use", "base_demand", "geometry"]],
        how="left",
        predicate="within",
    ).drop(columns=["index_right"])

    segments_gdf = segments_gdf.merge(
        joined.drop(columns=["geometry"]),
        on="segment_id",
        how="left",
    )
    segments_gdf["district_id"] = segments_gdf["district_id"].fillna("D3_MIDTOWN")
    segments_gdf["district_name"] = segments_gdf["district_name"].fillna("Midtown Transit Hub")
    segments_gdf["land_use"] = segments_gdf["land_use"].fillna("High-Density Transit")
    segments_gdf["base_demand"] = segments_gdf["base_demand"].fillna(1.15)

    return segments_gdf, graph


def validate_points_in_city(
    df: pd.DataFrame,
    lat_col: str = "latitude",
    lon_col: str = "longitude",
) -> pd.Series:
    """Return boolean mask indicating whether coordinates lie inside MetroFlow district bounds."""
    if df.empty:
        return pd.Series(dtype=bool)

    pts = gpd.GeoDataFrame(
        index=df.index,
        geometry=gpd.points_from_xy(df[lon_col], df[lat_col]),
        crs="EPSG:4326",
    )
    bbox_ok = (
        df[lat_col].between(CITY_CONFIG.min_lat, CITY_CONFIG.max_lat)
        & df[lon_col].between(CITY_CONFIG.min_lon, CITY_CONFIG.max_lon)
    )
    districts_union = build_districts_gdf().geometry.union_all()
    in_districts = pts.geometry.within(districts_union)
    return (bbox_ok & in_districts).fillna(False)
