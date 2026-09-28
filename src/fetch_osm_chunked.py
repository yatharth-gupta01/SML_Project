# -*- coding: utf-8 -*-
"""
fetch_osm_chunked.py
====================
Downloads OSM industrial infrastructure for the JH-OD-WB bounding box
by chunking the region into smaller tiles to avoid Overpass 504 timeouts.

Usage:
    python src/fetch_osm_chunked.py
"""

import sys
sys.stdout.reconfigure(encoding="utf-8")

import time
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import osmnx as ox
from shapely.geometry import Point

ROOT     = Path(__file__).resolve().parent.parent
RAW      = ROOT / "data" / "raw"
PROC     = ROOT / "data" / "processed"
OUTDIR   = ROOT / "outputs"
PROC.mkdir(parents=True, exist_ok=True)

FIRMS_CSV  = RAW / "firms_2025.csv"
TOP20_CSV  = OUTDIR / "05b_top20_persistent.csv"
OSM_GJSON  = RAW / "osm_industrial_chunked.geojson"
ENRICHED   = PROC / "firms_with_osm_features.csv"

# Bounding box (west, south, east, north)
BBOX = (84.5, 21.8, 87.8, 24.3)
UTM_CRS = "EPSG:32645"
WGS84   = "EPSG:4326"

OSM_TAG_GROUPS = [
    {"power":    "plant"},
    {"landuse":  "industrial"},
    {"landuse":  "quarry"},
    {"man_made": "works"},
    {"man_made": "mineshaft"},
    {"industrial": True},
]

OVERPASS_ENDPOINTS = [
    "https://overpass-api.de/api/interpreter",
    "https://lz4.overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
]

# ══════════════════════════════════════════════════════════════════════════════
# 1. CHUNKED OSM FETCH
# ══════════════════════════════════════════════════════════════════════════════

def get_tiles(bbox, n_x=3, n_y=3):
    w, s, e, n = bbox
    dx = (e - w) / n_x
    dy = (n - s) / n_y
    tiles = []
    for ix in range(n_x):
        for iy in range(n_y):
            tw = w + ix * dx
            ts = s + iy * dy
            te = tw + dx
            tn = ts + dy
            tiles.append((tw, ts, te, tn))
    return tiles

def fetch_tile_tag(bbox_tile, tags, endpoint):
    ox.settings.overpass_endpoint = endpoint
    ox.settings.timeout = 180
    try:
        gdf = ox.features_from_bbox(
            bbox=(bbox_tile[0], bbox_tile[1], bbox_tile[2], bbox_tile[3]),
            tags=tags
        )
        return gdf
    except Exception as e:
        if "No data" in str(e) or "empty" in str(e).lower():
            return gpd.GeoDataFrame() # empty but successful
        print(f"      [!] Error with {endpoint}: {str(e)[:80]}")
        return None

def fetch_osm_chunked():
    print("\n[1/4] Fetching OSM industrial features (chunked) ...")
    tiles = get_tiles(BBOX, 3, 3)
    print(f"  Split bounding box into {len(tiles)} tiles.")

    all_gdfs = []

    for idx_tag, tags in enumerate(OSM_TAG_GROUPS, 1):
        tag_label = str(tags)
        cache_path = RAW / f"osm_chunk_cache_tag{idx_tag}.geojson"
        
        if cache_path.exists():
            print(f"  [{idx_tag}/{len(OSM_TAG_GROUPS)}] {tag_label} -- loaded from cache")
            all_gdfs.append(gpd.read_file(cache_path))
            continue

        print(f"  [{idx_tag}/{len(OSM_TAG_GROUPS)}] Querying: {tag_label}")
        tag_gdfs = []

        for idx_tile, tile in enumerate(tiles, 1):
            print(f"    Tile {idx_tile}/{len(tiles)} {tile} ...")
            gdf_tile = None
            
            for endpoint in OVERPASS_ENDPOINTS:
                gdf_tile = fetch_tile_tag(tile, tags, endpoint)
                if gdf_tile is not None:
                    print(f"      OK -> {len(gdf_tile):,} features")
                    break
                time.sleep(3)
            
            if gdf_tile is None:
                print(f"      WARNING: Tile failed completely.")
            elif not gdf_tile.empty:
                # Ensure CRS
                if gdf_tile.crs is None:
                    gdf_tile = gdf_tile.set_crs(WGS84)
                else:
                    gdf_tile = gdf_tile.to_crs(WGS84)
                tag_gdfs.append(gdf_tile)
                
            time.sleep(1.5) # respect rate limits

        if tag_gdfs:
            combined_tag = pd.concat([g.reset_index() for g in tag_gdfs], ignore_index=True)
            combined_tag = gpd.GeoDataFrame(combined_tag, geometry="geometry", crs=WGS84)
            # Deduplicate osmid per tag group
            if "osmid" in combined_tag.columns:
                combined_tag = combined_tag.drop_duplicates(subset=["osmid"])
            combined_tag.to_file(cache_path, driver="GeoJSON")
            all_gdfs.append(combined_tag)
        else:
            print(f"    No features found for {tag_label} across any tiles.")

    if not all_gdfs:
        raise RuntimeError("No OSM features fetched.")

    combined = pd.concat([g.reset_index(drop=True) for g in all_gdfs], ignore_index=True)
    combined = gpd.GeoDataFrame(combined, geometry="geometry", crs=WGS84)
    if "osmid" in combined.columns:
        combined = combined.drop_duplicates(subset=["osmid"], keep="first")
    combined = combined.reset_index(drop=True)
    print(f"\n  Total unique OSM features: {len(combined):,}")

    def tag_type(row) -> str:
        if str(row.get("power", "")) == "plant":          return "power_plant"
        if str(row.get("landuse", "")) == "industrial":   return "landuse_industrial"
        if str(row.get("landuse", "")) == "quarry":        return "landuse_quarry"
        if str(row.get("man_made", "")) == "works":        return "man_made_works"
        if str(row.get("man_made", "")) == "mineshaft":    return "man_made_mineshaft"
        if pd.notna(row.get("industrial", None)) and str(row.get("industrial", "")) not in ("", "nan"):
            return f"industrial_{row['industrial']}"
        return "other_industrial"

    combined["osm_tag_type"] = combined.apply(tag_type, axis=1)

    keep = ["geometry", "osm_tag_type"]
    for col in ["name", "power", "landuse", "man_made", "industrial"]:
        if col in combined.columns:
            keep.append(col)
    
    return combined[keep].copy()


# ══════════════════════════════════════════════════════════════════════════════
# 2. ENRICH FIRMS
# ══════════════════════════════════════════════════════════════════════════════

def build_osm_index(gdf_osm):
    gdf_utm = gdf_osm.to_crs(UTM_CRS)
    rep_pts = gdf_utm.geometry.representative_point()
    xy = np.column_stack([rep_pts.x, rep_pts.y])
    return xy, gdf_utm

def nearest_osm_dist_km(lats, lons, osm_xy_utm):
    from pyproj import Transformer
    import scipy.spatial
    transformer = Transformer.from_crs(WGS84, UTM_CRS, always_xy=True)
    xs, ys = transformer.transform(lons, lats)
    firms_xy = np.column_stack([xs, ys])
    tree = scipy.spatial.cKDTree(osm_xy_utm)
    dists_m, _ = tree.query(firms_xy, k=1, workers=-1)
    return dists_m / 1000.0

def nearest_osm_name(lats, lons, osm_xy_utm, gdf_osm_utm):
    from pyproj import Transformer
    import scipy.spatial
    transformer = Transformer.from_crs(WGS84, UTM_CRS, always_xy=True)
    xs, ys = transformer.transform(lons, lats)
    firms_xy = np.column_stack([xs, ys])
    tree = scipy.spatial.cKDTree(osm_xy_utm)
    dists_m, idxs = tree.query(firms_xy, k=1, workers=-1)
    names = gdf_osm_utm.iloc[idxs]["name"].fillna("(unnamed)").values
    tag_types = gdf_osm_utm.iloc[idxs]["osm_tag_type"].values
    return dists_m / 1000.0, names, tag_types

def main():
    if OSM_GJSON.exists():
        print(f"\n[1/4] Loaded chunked OSM from cache {OSM_GJSON.name}")
        gdf_osm = gpd.read_file(OSM_GJSON)
        if gdf_osm.crs is None: gdf_osm = gdf_osm.set_crs(WGS84)
        else: gdf_osm = gdf_osm.to_crs(WGS84)
    else:
        gdf_osm = fetch_osm_chunked()
        gdf_osm.to_file(OSM_GJSON, driver="GeoJSON")
        print(f"\n  Saved OSM geometry to -> {OSM_GJSON}")

    print("\n[2/4] Building spatial index...")
    osm_xy_utm, gdf_osm_utm = build_osm_index(gdf_osm)

    print("\n[3/4] Enriching top-20 persistent...")
    top20 = pd.read_csv(TOP20_CSV, index_col=0)
    lat_col = "Lat" if "Lat" in top20.columns else "lat_mean"
    lon_col = "Lon" if "Lon" in top20.columns else "lon_mean"
    
    dists_km, near_names, near_tags = nearest_osm_name(
        top20[lat_col].values, top20[lon_col].values, osm_xy_utm, gdf_osm_utm
    )
    top20["dist_to_osm_km"] = np.round(dists_km, 3)
    top20["nearest_osm_name"] = near_names
    top20["nearest_osm_tag"] = near_tags
    top20.to_csv(TOP20_CSV)
    
    print(top20[[lat_col, lon_col, "Detection days", "dist_to_osm_km", "nearest_osm_name", "nearest_osm_tag"]].to_string())

    print("\n[4/4] Enriching full dataset...")
    df = pd.read_csv(FIRMS_CSV, parse_dates=["acq_date"])
    df["dist_to_osm_km"] = np.round(
        nearest_osm_dist_km(df["latitude"].values, df["longitude"].values, osm_xy_utm), 3
    )

    df["lat_r"] = df["latitude"].round(2)
    df["lon_r"] = df["longitude"].round(2)
    cell_stats = (
        df.groupby(["lat_r", "lon_r"])
          .agg(
              cell_n_dates=("acq_date", "nunique"),
              cell_n_detections=("acq_date", "count"),
              cell_frp_mean=("frp", "mean"),
              cell_frp_std=("frp", "std"),
              cell_frp_max=("frp", "max"),
              cell_night_frac=("daynight", lambda x: (x == "N").mean()),
          )
    )
    cell_stats["cell_frp_std"] = cell_stats["cell_frp_std"].fillna(0).round(3)
    cell_stats["cell_frp_mean"] = cell_stats["cell_frp_mean"].round(3)
    cell_stats["cell_frp_max"] = cell_stats["cell_frp_max"].round(3)
    cell_stats["cell_night_frac"] = cell_stats["cell_night_frac"].round(4)
    df = df.merge(cell_stats, on=["lat_r", "lon_r"], how="left")

    df["acq_month"] = df["acq_date"].dt.month
    monthly_counts = df.groupby(["lat_r", "lon_r", "acq_month"]).size().unstack(fill_value=0)
    monthly_cv = (monthly_counts.std(axis=1) / monthly_counts.mean(axis=1).replace(0, np.nan)).fillna(0)
    monthly_cv.name = "cell_monthly_cv"
    df = df.merge(monthly_cv.reset_index()[["lat_r", "lon_r", "cell_monthly_cv"]], on=["lat_r", "lon_r"], how="left")
    df["cell_monthly_cv"] = df["cell_monthly_cv"].round(4)
    df.drop(columns=["lat_r", "lon_r", "acq_month"], inplace=True)

    df.to_csv(ENRICHED, index=False)
    print(f"\n  Saved -> {ENRICHED} ({ENRICHED.stat().st_size / 1024**2:.1f} MB)")
    print("\n  Summary by type:")
    print(df.groupby("type")["dist_to_osm_km"].describe().round(3).to_string())

if __name__ == "__main__":
    main()
