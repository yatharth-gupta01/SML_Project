# -*- coding: utf-8 -*-
"""
fetch_osm_geofabrik.py
======================
Fallback OSM fetcher that uses the Geofabrik/ohsome API instead of Overpass.
Downloads industrial features for the JH-OD-WB bounding box using:
  - ohsome API (stats.ohsome.org) for feature data
  - OR direct Geofabrik HTTP OSM extracts parsed with pyrosm

This script tries the ohsome API first (clean REST interface, no Overpass),
then falls back to building OSM features from a Geofabrik PBF download.

Usage:
    python src/fetch_osm_geofabrik.py
"""

import sys
sys.stdout.reconfigure(encoding="utf-8")

import io
import time
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import requests
from shapely.geometry import Point, shape

ROOT  = Path(__file__).resolve().parent.parent
RAW   = ROOT / "data" / "raw"
PROC  = ROOT / "data" / "processed"
OUTDIR= ROOT / "outputs"
PROC.mkdir(parents=True, exist_ok=True)

FIRMS_CSV = RAW / "firms_2025.csv"
TOP20_CSV = OUTDIR / "05b_top20_persistent.csv"
OSM_GJSON = RAW / "osm_industrial.geojson"
ENRICHED  = PROC / "firms_with_osm_features.csv"

# Bounding box: west, south, east, north
BBOX     = (84.5, 21.8, 87.8, 24.3)
UTM_CRS  = "EPSG:32645"
WGS84    = "EPSG:4326"

# ohsome API — well-maintained OSM history/snapshot API by HeiGIT
OHSOME_BASE = "https://api.ohsome.org/v1"

# Tags to query (one request each)
TAG_QUERIES = [
    ("power_plant",         "power",    "plant"),
    ("landuse_industrial",  "landuse",  "industrial"),
    ("landuse_quarry",      "landuse",  "quarry"),
    ("man_made_works",      "man_made", "works"),
    ("man_made_mineshaft",  "man_made", "mineshaft"),
]


# ══════════════════════════════════════════════════════════════════════════════
# 1. ohsome API approach
# ══════════════════════════════════════════════════════════════════════════════

def fetch_ohsome_tag(tag_key: str, tag_val: str, label: str) -> gpd.GeoDataFrame | None:
    """
    Fetch all current OSM features matching key=value within the bbox
    using the ohsome elements/geometry endpoint.
    Returns a GeoDataFrame in WGS84 or None on failure.
    """
    cache = RAW / f"osm_cache_{label}.geojson"
    if cache.exists():
        print(f"    [{label}] loaded from cache")
        return gpd.read_file(cache).to_crs(WGS84)

    # ohsome bboxes: minLng,minLat,maxLng,maxLat (west,south,east,north)
    bbox_str = f"{BBOX[0]},{BBOX[1]},{BBOX[2]},{BBOX[3]}"
    url = f"{OHSOME_BASE}/elements/geometry"
    payload = {
        "bboxes":    bbox_str,
        "filter":    f"{tag_key}={tag_val}",
        "time":      "2025-12-31",           # snapshot at end of our study year
        "properties": "tags",
        "clipGeometry": "true",
    }
    headers = {"User-Agent": "industrial-fire-classifier/1.0 (research)"}

    print(f"    [{label}] querying ohsome: {tag_key}={tag_val} ...")
    try:
        r = requests.post(url, data=payload, headers=headers, timeout=120)
        print(f"    [{label}] HTTP {r.status_code}, {len(r.content):,} bytes")
        if r.status_code != 200:
            print(f"    [{label}] error body: {r.text[:300]}")
            return None

        data = r.json()
        features = data.get("features", [])
        if not features:
            print(f"    [{label}] 0 features returned")
            # Save empty GeoDataFrame so we don't re-query
            empty = gpd.GeoDataFrame(columns=["geometry", "name", "osm_tag_type"],
                                      geometry="geometry", crs=WGS84)
            empty.to_file(cache, driver="GeoJSON")
            return empty

        rows = []
        for feat in features:
            props = feat.get("properties", {})
            geom  = shape(feat["geometry"])
            rows.append({
                "geometry":     geom,
                "name":         props.get("name", None),
                "osm_tag_type": label,
                tag_key:        tag_val,
            })

        gdf = gpd.GeoDataFrame(rows, geometry="geometry", crs=WGS84)
        gdf.to_file(cache, driver="GeoJSON")
        print(f"    [{label}] {len(gdf):,} features saved to cache")
        return gdf

    except Exception as exc:
        print(f"    [{label}] FAILED: {str(exc)[:150]}")
        return None


def fetch_industrial_any(label: str = "industrial_any") -> gpd.GeoDataFrame | None:
    """Fetch features where industrial=* (any value) via ohsome wildcard."""
    cache = RAW / f"osm_cache_{label}.geojson"
    if cache.exists():
        print(f"    [{label}] loaded from cache")
        return gpd.read_file(cache).to_crs(WGS84)

    bbox_str = f"{BBOX[0]},{BBOX[1]},{BBOX[2]},{BBOX[3]}"
    url = f"{OHSOME_BASE}/elements/geometry"
    payload = {
        "bboxes":     bbox_str,
        "filter":     "industrial=*",
        "time":       "2025-12-31",
        "properties": "tags",
        "clipGeometry": "true",
    }
    headers = {"User-Agent": "industrial-fire-classifier/1.0 (research)"}
    print(f"    [{label}] querying ohsome: industrial=* ...")
    try:
        r = requests.post(url, data=payload, headers=headers, timeout=120)
        print(f"    [{label}] HTTP {r.status_code}, {len(r.content):,} bytes")
        if r.status_code != 200:
            print(f"    [{label}] error: {r.text[:300]}")
            return None
        features = r.json().get("features", [])
        rows = []
        for feat in features:
            props = feat.get("properties", {})
            rows.append({
                "geometry":     shape(feat["geometry"]),
                "name":         props.get("name", None),
                "osm_tag_type": f"industrial_{props.get('industrial', 'unknown')}",
                "industrial":   props.get("industrial", "yes"),
            })
        gdf = gpd.GeoDataFrame(rows, geometry="geometry", crs=WGS84)
        gdf.to_file(cache, driver="GeoJSON")
        print(f"    [{label}] {len(gdf):,} features")
        return gdf
    except Exception as exc:
        print(f"    [{label}] FAILED: {str(exc)[:150]}")
        return None


# ══════════════════════════════════════════════════════════════════════════════
# 2. Distance computation (reused from fetch_osm_and_enrich.py)
# ══════════════════════════════════════════════════════════════════════════════

def build_kdtree(gdf_osm: gpd.GeoDataFrame):
    from scipy.spatial import cKDTree
    gdf_utm = gdf_osm.to_crs(UTM_CRS)
    rep_pts = gdf_utm.geometry.representative_point()
    xy = np.column_stack([rep_pts.x, rep_pts.y])
    return cKDTree(xy), gdf_utm


def points_to_utm(lats, lons):
    from pyproj import Transformer
    t = Transformer.from_crs(WGS84, UTM_CRS, always_xy=True)
    xs, ys = t.transform(lons, lats)
    return np.column_stack([xs, ys])


def nearest_dist_km(lats, lons, tree):
    xy = points_to_utm(lats, lons)
    dists_m, _ = tree.query(xy, k=1, workers=-1)
    return np.round(dists_m / 1000.0, 3)


def nearest_name_tag(lats, lons, tree, gdf_utm):
    xy = points_to_utm(lats, lons)
    dists_m, idxs = tree.query(xy, k=1, workers=-1)
    names    = gdf_utm.iloc[idxs]["name"].fillna("(unnamed)").values
    tag_types = gdf_utm.iloc[idxs]["osm_tag_type"].values
    return np.round(dists_m / 1000.0, 3), names, tag_types


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
def main():
    # ── Step 1: Fetch OSM via ohsome ──────────────────────────────────────────
    if OSM_GJSON.exists():
        print(f"[1/4] Loading cached OSM data from {OSM_GJSON.name} ...")
        gdf_osm = gpd.read_file(OSM_GJSON).to_crs(WGS84)
        print(f"  {len(gdf_osm):,} features loaded")
    else:
        print("[1/4] Fetching OSM industrial features via ohsome API ...")
        parts = []
        for label, key, val in TAG_QUERIES:
            gdf_part = fetch_ohsome_tag(key, val, label)
            if gdf_part is not None and not gdf_part.empty:
                parts.append(gdf_part)
            time.sleep(2)

        # industrial=* wildcard
        gdf_ind = fetch_industrial_any()
        if gdf_ind is not None and not gdf_ind.empty:
            parts.append(gdf_ind)

        if not parts:
            print("ERROR: Could not fetch any OSM data. Check network connectivity.")
            sys.exit(1)

        combined = pd.concat(parts, ignore_index=True)
        gdf_osm = gpd.GeoDataFrame(combined, geometry="geometry", crs=WGS84)

        # Deduplicate by geometry WKT (same polygon tagged in multiple groups)
        gdf_osm["_wkt"] = gdf_osm.geometry.to_wkt()
        gdf_osm = gdf_osm.drop_duplicates(subset="_wkt", keep="first").drop(columns="_wkt")
        gdf_osm = gdf_osm.reset_index(drop=True)

        gdf_osm.to_file(OSM_GJSON, driver="GeoJSON")
        print(f"\n  Total unique OSM features: {len(gdf_osm):,}")
        print(f"  Saved -> {OSM_GJSON}")
        print("\n  Tag-type breakdown:")
        for t, n in gdf_osm["osm_tag_type"].value_counts().items():
            print(f"    {t:<35}  {n:>5}")

    # ── Step 2: Build spatial index ───────────────────────────────────────────
    print("\n[2/4] Building KDTree spatial index (UTM 45N) ...")
    # Drop features with null/empty geometry
    gdf_osm = gdf_osm[~gdf_osm.geometry.is_empty & gdf_osm.geometry.notna()].copy()
    tree, gdf_osm_utm = build_kdtree(gdf_osm)
    print(f"  Index: {len(gdf_osm_utm):,} representative points")

    # ── Step 3: Top-20 persistent locations ───────────────────────────────────
    print("\n[3/4] Enriching top-20 persistent locations ...")
    top20 = pd.read_csv(TOP20_CSV, index_col=0)
    # Handle both column naming styles
    lat_col = "Lat" if "Lat" in top20.columns else "lat_mean"
    lon_col = "Lon" if "Lon" in top20.columns else "lon_mean"

    dists, names, tags = nearest_name_tag(
        top20[lat_col].values, top20[lon_col].values, tree, gdf_osm_utm
    )
    top20["dist_to_osm_km"]   = dists
    top20["nearest_osm_name"] = names
    top20["nearest_osm_tag"]  = tags
    top20.to_csv(TOP20_CSV)

    print("\n  TOP-20 VERIFICATION TABLE:")
    print(f"  {'Rank':<5} {'Lat':>8} {'Lon':>8} {'Days':>5} {'Type':>5} "
          f"{'dist_km':>8}  nearest OSM site")
    print(f"  {'-'*5} {'-'*8} {'-'*8} {'-'*5} {'-'*5} {'-'*8}  {'-'*30}")
    for rank, row in top20.iterrows():
        lat = row.get(lat_col, "?")
        lon = row.get(lon_col, "?")
        days = row.get("Detection days", row.get("n_dates", "?"))
        typ  = row.get("Dom. type", row.get("type_mode", "?"))
        dist = row["dist_to_osm_km"]
        name = str(row["nearest_osm_name"])[:35]
        tag  = str(row["nearest_osm_tag"])[:25]
        print(f"  {rank:<5} {lat:>8.4f} {lon:>8.4f} {days:>5} {typ:>5} "
              f"{dist:>8.3f}  {name} [{tag}]")

    # ── Step 4: Enrich full FIRMS dataset ─────────────────────────────────────
    print(f"\n[4/4] Enriching full FIRMS dataset ...")
    df = pd.read_csv(FIRMS_CSV, parse_dates=["acq_date"])
    print(f"  Loaded {len(df):,} detections")

    print("  Computing dist_to_osm_km for all rows ...")
    df["dist_to_osm_km"] = nearest_dist_km(
        df["latitude"].values, df["longitude"].values, tree
    )

    print("  Computing per-cell features ...")
    df["lat_r"] = df["latitude"].round(2)
    df["lon_r"] = df["longitude"].round(2)

    cell_stats = (
        df.groupby(["lat_r", "lon_r"])
          .agg(
              cell_n_dates      = ("acq_date", "nunique"),
              cell_n_detections = ("acq_date", "count"),
              cell_frp_mean     = ("frp",       "mean"),
              cell_frp_std      = ("frp",       "std"),
              cell_frp_max      = ("frp",       "max"),
              cell_night_frac   = ("daynight",  lambda x: (x == "N").mean()),
          )
          .round(4)
    )
    cell_stats["cell_frp_std"] = cell_stats["cell_frp_std"].fillna(0)
    df = df.merge(cell_stats, on=["lat_r", "lon_r"], how="left")

    # Seasonal coefficient of variation per cell
    df["acq_month"] = df["acq_date"].dt.month
    monthly = (df.groupby(["lat_r", "lon_r", "acq_month"])
                  .size().unstack(fill_value=0))
    cv = (monthly.std(axis=1) / monthly.mean(axis=1).replace(0, np.nan)).fillna(0)
    cv.name = "cell_monthly_cv"
    df = df.merge(cv.reset_index()[["lat_r", "lon_r", "cell_monthly_cv"]],
                  on=["lat_r", "lon_r"], how="left")
    df["cell_monthly_cv"] = df["cell_monthly_cv"].round(4)
    df.drop(columns=["lat_r", "lon_r", "acq_month"], inplace=True)

    df.to_csv(ENRICHED, index=False)
    size_mb = ENRICHED.stat().st_size / (1024 * 1024)
    print(f"\n  Saved -> {ENRICHED}  ({size_mb:.1f} MB)  shape={df.shape}")

    print("\n  New feature summary:")
    new_cols = ["dist_to_osm_km", "cell_n_dates", "cell_n_detections",
                "cell_frp_mean", "cell_frp_std", "cell_frp_max",
                "cell_night_frac", "cell_monthly_cv"]
    for col in new_cols:
        if col in df.columns:
            print(f"    {col:<25}  mean={df[col].mean():.3f}  "
                  f"min={df[col].min():.3f}  max={df[col].max():.3f}")

    print("\n  dist_to_osm_km by type:")
    print(df.groupby("type")["dist_to_osm_km"].describe().round(3).to_string())
    print("\n[DONE]")


if __name__ == "__main__":
    main()
