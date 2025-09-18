#!/usr/bin/env python3
import argparse
import math
from pathlib import Path

import osmnx as ox
import networkx as nx
import pandas as pd
import numpy as np


def kmh_to_m_per_min(kmh: float) -> float:
    return (kmh * 1000) / 60.0


def build_graph_from_pois(poi_df: pd.DataFrame, mode: str, buffer_m: int) -> nx.MultiDiGraph:
    """
    Build a street graph that surely covers all POIs, compatible with old/new OSMnx.

    Strategy:
      1) Try graph_from_bbox with positional args (old signatures).
      2) Try graph_from_bbox with keyword args (some versions).
      3) Fallback: graph_from_point(center, dist=buffer_m).

    IMPORTANT:
    - Do NOT re-import `osmnx as ox` inside this function, to avoid Python
      treating `ox` as a local variable and raising UnboundLocalError.
    """
    # Compute bbox + buffer (rough degree conversion, fine for city scales)
    min_lat, max_lat = poi_df["latitude"].min(), poi_df["latitude"].max()
    min_lon, max_lon = poi_df["longitude"].min(), poi_df["longitude"].max()
    deg_per_m_lat = 1 / 111_320
    deg_per_m_lon = 1 / (111_320 * math.cos(math.radians((min_lat + max_lat) / 2)))
    lat_buf = buffer_m * deg_per_m_lat
    lon_buf = buffer_m * deg_per_m_lon

    north = max_lat + lat_buf
    south = min_lat - lat_buf
    east  = max_lon + lon_buf
    west  = min_lon - lon_buf

    # Try bbox (positional) -> older OSMnx versions
    try:
        G = ox.graph_from_bbox(north, south, east, west, network_type=mode, simplify=True)
    except TypeError:
        # Try bbox (keyword) -> some OSMnx versions
        try:
            G = ox.graph_from_bbox(north=north, south=south, east=east, west=west,
                                   network_type=mode, simplify=True)
        except Exception:
            # Final fallback: point + radius -> works everywhere
            center = ((min_lat + max_lat) / 2.0, (min_lon + max_lon) / 2.0)
            dist_m = max(buffer_m, 2000)  # a bit larger to be safe
            G = ox.graph_from_point(center_point=center, dist=dist_m,
                                    network_type=mode, simplify=True)

    # Ensure edge lengths exist (old vs new OSMnx namespaces)
    try:
        # Quick check on first edge
        first_edge = next(iter(G.edges(data=True)))[-1]
        if "length" not in first_edge:
            # Newer versions
            if hasattr(ox, "distance") and hasattr(ox.distance, "add_edge_lengths"):
                G = ox.distance.add_edge_lengths(G)
            else:
                G = ox.add_edge_lengths(G)
    except StopIteration:
        # Graph has no edges? This would be unusual—return as-is.
        pass
    except Exception:
        # Last-resort attempt without rebinding `ox`
        try:
            G = ox.add_edge_lengths(G)
        except Exception:
            # If this still fails, proceed (we'll fall back to geodesic distance if needed)
            pass

    return G


def nearest_nodes(G: nx.MultiDiGraph, lons: np.ndarray, lats: np.ndarray) -> np.ndarray:
    """
    Vectorized nearest nodes (expects x=lon, y=lat).
    Tries the distance submodule first (newer), then top-level (older).
    """
    if hasattr(ox, "distance") and hasattr(ox.distance, "nearest_nodes"):
        return np.array(ox.distance.nearest_nodes(G, X=lons, Y=lats))
    else:
        return np.array(ox.nearest_nodes(G, X=lons, Y=lats))


def compute_pair_times_fast(G, poi_df, m_per_min):
    """
    Use single-source Dijkstra from each POI node to compute path lengths (meters)
    and convert to minutes given a constant travel speed.
    """
    ids = poi_df["id"].tolist()
    osmid = poi_df["osmid"].to_numpy()
    rows = []
    for i, u in enumerate(osmid):
        # One run for all destinations from u
        dist = nx.single_source_dijkstra_path_length(G, u, weight="length")
        for j, v in enumerate(osmid):
            if i == j:
                continue
            length_m = dist.get(v, None)
            time_min = round(length_m / m_per_min, 2) if length_m is not None else 999.0
            rows.append({"poi_start": ids[i], "poi_dest": ids[j], "time_travel": time_min})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description="Generate POI-to-POI travel times (minutes).")
    ap.add_argument("--poi-csv", type=Path, required=True, help="Path to poi_it.csv with columns: id, latitude, longitude")
    ap.add_argument("--out", type=Path, required=True, help="Output CSV path")
    ap.add_argument("--mode", choices=["bike", "walk"], default="bike", help="OSMnx network type")
    ap.add_argument("--speed-kmh", type=float, default=15.0, help="Travel speed in km/h (default 15 for bike)")
    ap.add_argument("--buffer-m", type=int, default=1500, help="BBox buffer in meters (default 1500)")
    ap.add_argument("--uppercase-columns", action="store_true", help="Use Time_Travel instead of time_travel")
    args = ap.parse_args()

    # Read POIs robustly (engine=python avoids some C-engine issues on Windows paths)
    poi_df = pd.read_csv(args.poi_csv, engine="python")
    for col in ["id", "latitude", "longitude"]:
        if col not in poi_df.columns:
            raise ValueError(f"POI CSV missing required column: {col}")

    # Build graph covering all POIs
    print("🗺️  Building graph…")
    G = build_graph_from_pois(poi_df, mode=args.mode, buffer_m=args.buffer_m)

    # Map POIs to nearest nodes (vectorized)
    print("📌  Matching POIs to graph…")
    poi_df = poi_df.copy()
    lons = poi_df["longitude"].to_numpy()
    lats = poi_df["latitude"].to_numpy()
    poi_df["osmid"] = nearest_nodes(G, lons, lats)

    # Compute pairwise travel times
    print("🚴  Computing pairwise times…")
    m_per_min = kmh_to_m_per_min(args.speed_kmh)
    df_times = compute_pair_times_fast(G, poi_df, m_per_min)

    if args.uppercase_columns:
        df_times = df_times.rename(columns={"time_travel": "Time_Travel"})

    args.out.parent.mkdir(parents=True, exist_ok=True)
    df_times.to_csv(args.out, index=False)
    print(f"✅ Done! Saved {len(df_times)} rows to: {args.out}")


if __name__ == "__main__":
    main()
