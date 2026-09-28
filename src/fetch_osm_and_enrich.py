# -*- coding: utf-8 -*-
"""
fetch_osm_and_enrich.py
=======================
1. Downloads OSM industrial infrastructure for the JH-OD-WB bounding box.
2. Saves to data/raw/osm_industrial.geojson.
3. Computes distance to nearest OSM industrial feature for:
   a. Top-20 persistent FIRMS locations -> updates outputs/05b_top20_persistent.csv
   b. Full FIRMS dataset (94,952 rows)  -> saves data/processed/firms_with_osm_features.csv

Uses UTM Zone 45N (EPSG:32645) for accurate metre-level distance calculations.

Usage:
    python src/fetch_osm_and_enrich.py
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
from shapely.geometry import Point
import osmnx as ox

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT     = Path(__file__).resolve().parent.parent
RAW      = ROOT / "data" / "raw"
PROC     = ROOT / "data" / "processed"
OUTDIR   = ROOT / "outputs"
PROC.mkdir(parents=True, exist_ok=True)

FIRMS_CSV  = RAW / "firms_2025.csv"
TOP20_CSV  = OUTDIR / "05b_top20_persistent.csv"
OSM_GJSON  = RAW / "osm_industrial.geojson"
ENRICHED   = PROC / "firms_with_osm_features.csv"

# Bounding box (west, south, east, north)
BBOX = (84.5, 21.8, 87.8, 24.3)
# UTM Zone 45N covers 84-90 deg E — perfect for this region
UTM_CRS = "EPSG:32645"
WGS84   = "EPSG:4326"

# Try endpoints in order; fall back to next on failure
OVERPASS_ENDPOINTS = [
    "https://overpass.kumi.systems/api/interpreter",
    "https://lz4.overpass-api.de/api/interpreter",
    "https://overpass-api.de/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
]

# Query one tag group at a time to keep each request small
OSM_TAG_GROUPS = [
    {"power":    "plant"},
    {"landuse":  "industrial"},
    {"landuse":  "quarry"},
    {"man_made": "works"},
    {"man_made": "mineshaft"},
    {"industrial": True},
]

# ══════════════════════════════════════════════════════════════════════════════
# 1. FETCH OSM FEATURES
# ══════════════════════════════════════════════════════════════════════════════
def set_osmnx_endpoint(endpoint: str) -> None:
    """Point osmnx at a specific Overpass API mirror."""
    ox.settings.overpass_endpoint = endpoint
    ox.settings.timeout = 300


def fetch_tag_group(tags: dict, endpoint: str) -> gpd.GeoDataFrame | None:
    """
    Fetch a single tag group from a specific endpoint.
    Returns a GeoDataFrame or None on failure.
    """
    set_osmnx_endpoint(endpoint)
    try:
        gdf = ox.features_from_bbox(
            bbox=(BBOX[0], BBOX[1], BBOX[2], BBOX[3]),
            tags=tags,
        )
        return gdf
    except Exception as exc:
        short = str(exc)[:120].replace("\n", " ")
        print(f"    FAILED on {endpoint}: {short}")
        return None


def fetch_osm() -> gpd.GeoDataFrame:
    """Download OSM features tag-by-tag, trying multiple mirrors on failure."""
    print("\n[1/4] Fetching OSM industrial features (one tag group at a time) ...")
    print(f"  Bounding box: W={BBOX[0]} S={BBOX[1]} E={BBOX[2]} N={BBOX[3]}")

    all_gdfs: list[gpd.GeoDataFrame] = []

    for i, tags in enumerate(OSM_TAG_GROUPS, 1):
        tag_label = str(tags)
        # Per-tag cache file so a retry can resume from where it left off
        cache_path = RAW / f"osm_cache_tag{i}.geojson"

        if cache_path.exists():
            print(f"  [{i}/{len(OSM_TAG_GROUPS)}] {tag_label} -- loading from cache")
            part = gpd.read_file(cache_path)
            all_gdfs.append(part)
            continue

        print(f"  [{i}/{len(OSM_TAG_GROUPS)}] Querying: {tag_label}")
        gdf_part = None

        for endpoint in OVERPASS_ENDPOINTS:
            print(f"    Trying {endpoint} ...")
            gdf_part = fetch_tag_group(tags, endpoint)
            if gdf_part is not None:
                print(f"    OK -- {len(gdf_part):,} features")
                break
            time.sleep(5)   # polite pause before trying next mirror

        if gdf_part is None:
            print(f"  WARNING: all mirrors failed for {tag_label}, skipping.")
            continue

        # Ensure WGS84 and save per-tag cache
        if gdf_part.crs is None:
            gdf_part = gdf_part.set_crs(WGS84)
        else:
            gdf_part = gdf_part.to_crs(WGS84)

        gdf_part.to_file(cache_path, driver="GeoJSON")
        all_gdfs.append(gdf_part)
        time.sleep(3)   # be polite between queries

    if not all_gdfs:
        raise RuntimeError("No OSM features could be fetched from any endpoint.")

    # Combine all tag groups
    combined = pd.concat([g.reset_index() for g in all_gdfs], ignore_index=True)
    combined = gpd.GeoDataFrame(combined, geometry="geometry", crs=WGS84)

    # Deduplicate by osmid (same feature may appear in multiple tag groups)
    if "osmid" in combined.columns:
        combined = combined.drop_duplicates(subset="osmid", keep="first")
    elif "element_type" in combined.columns and "osmid" in combined.columns:
        combined = combined.drop_duplicates(subset=["element_type", "osmid"], keep="first")

    combined = combined.reset_index(drop=True)
    print(f"\n  Total unique OSM features after merge+dedup: {len(combined):,}")

    # Determine readable tag type for each feature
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

    print("\n  OSM tag-type breakdown:")
    for ttype, cnt in combined["osm_tag_type"].value_counts().items():
        print(f"    {ttype:<35}  {cnt:>5}")

    # Keep only essential columns
    keep = ["geometry", "osm_tag_type"]
    for col in ["name", "power", "landuse", "man_made", "industrial"]:
        if col in combined.columns:
            keep.append(col)
    return combined[keep].copy()


# ══════════════════════════════════════════════════════════════════════════════
# 2. COMPUTE DISTANCE (vectorised, projected)
# ══════════════════════════════════════════════════════════════════════════════
def build_osm_index(gdf_osm: gpd.GeoDataFrame):
    """
    Project OSM geometries to UTM and build a numpy array of representative
    points (centroids for polygons, endpoints for lines, geometry for points).
    Returns (xy_utm, gdf_osm_utm, proj_gdf).
    """
    gdf_utm = gdf_osm.to_crs(UTM_CRS)
    # Representative point for all geometry types
    rep_pts = gdf_utm.geometry.representative_point()
    xy = np.column_stack([rep_pts.x, rep_pts.y])
    return xy, gdf_utm, rep_pts


def nearest_osm_dist_km(lats, lons, osm_xy_utm):
    """
    For arrays of lat/lon (WGS84), return distance in km to nearest OSM feature.
    Uses a fast numpy broadcast for moderate sizes.
    For very large arrays, uses a chunk-wise approach.
    """
    from pyproj import Transformer
    import scipy.spatial

    transformer = Transformer.from_crs(WGS84, UTM_CRS, always_xy=True)
    xs, ys = transformer.transform(lons, lats)
    firms_xy = np.column_stack([xs, ys])

    # Use scipy KDTree for O(n log k) nearest-neighbour
    tree = scipy.spatial.cKDTree(osm_xy_utm)
    dists_m, _ = tree.query(firms_xy, k=1, workers=-1)
    return dists_m / 1000.0   # metres -> km


def nearest_osm_name(lats, lons, osm_xy_utm, gdf_osm_utm):
    """Return name and tag type of nearest OSM feature for each point."""
    from pyproj import Transformer
    import scipy.spatial

    transformer = Transformer.from_crs(WGS84, UTM_CRS, always_xy=True)
    xs, ys = transformer.transform(lons, lats)
    firms_xy = np.column_stack([xs, ys])

    tree = scipy.spatial.cKDTree(osm_xy_utm)
    dists_m, idxs = tree.query(firms_xy, k=1, workers=-1)

    names    = gdf_osm_utm.iloc[idxs]["name"].fillna("(unnamed)").values
    tag_types = gdf_osm_utm.iloc[idxs]["osm_tag_type"].values
    return dists_m / 1000.0, names, tag_types


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
def main():
    # ── Step 1: Fetch OSM ─────────────────────────────────────────────────────
    if OSM_GJSON.exists():
        print(f"\n[1/4] OSM file already exists ({OSM_GJSON.name}), loading from cache ...")
        gdf_osm = gpd.read_file(OSM_GJSON)
        if gdf_osm.crs is None:
            gdf_osm = gdf_osm.set_crs(WGS84)
        else:
            gdf_osm = gdf_osm.to_crs(WGS84)
        print(f"  Loaded {len(gdf_osm):,} features")
    else:
        gdf_osm = fetch_osm()
        gdf_osm.to_file(OSM_GJSON, driver="GeoJSON")
        print(f"\n  Saved -> {OSM_GJSON}")

    print(f"\n  Total OSM industrial features: {len(gdf_osm):,}")

    # ── Step 2: Build spatial index ───────────────────────────────────────────
    print("\n[2/4] Building UTM spatial index ...")
    osm_xy_utm, gdf_osm_utm, _ = build_osm_index(gdf_osm)
    print(f"  Index built: {len(osm_xy_utm):,} representative points")

    # ── Step 3: Top-20 persistent locations ───────────────────────────────────
    print("\n[3/4] Computing OSM distances for top-20 persistent locations ...")
    top20 = pd.read_csv(TOP20_CSV, index_col=0)

    lats = top20["Lat"].values
    lons = top20["Lon"].values

    dists_km, near_names, near_tags = nearest_osm_name(lats, lons, osm_xy_utm, gdf_osm_utm)
    top20["dist_to_osm_km"]      = np.round(dists_km, 3)
    top20["nearest_osm_name"]    = near_names
    top20["nearest_osm_tag"]     = near_tags

    top20.to_csv(TOP20_CSV)
    print("  Updated top-20 table:")
    display_cols = ["Lat", "Lon", "Detection days", "Total det.",
                    "Dom. type", "dist_to_osm_km", "nearest_osm_name", "nearest_osm_tag"]
    # Use whatever columns are in the CSV
    available = [c for c in display_cols if c in top20.columns]
    print(top20[available].to_string())
    print(f"\n  Saved -> {TOP20_CSV}")

    # ── Step 4: Enrich full FIRMS dataset ─────────────────────────────────────
    print("\n[4/4] Enriching full FIRMS dataset (94,952 rows) ...")
    df = pd.read_csv(FIRMS_CSV, parse_dates=["acq_date"])
    print(f"  Loaded {len(df):,} detections")

    # Per-point OSM distance
    print("  Computing nearest OSM distance for all points (using KDTree) ...")
    df["dist_to_osm_km"] = np.round(
        nearest_osm_dist_km(df["latitude"].values, df["longitude"].values, osm_xy_utm),
        3
    )

    # ── Per-cell persistence features ─────────────────────────────────────────
    print("  Computing per-cell persistence features ...")
    df["lat_r"] = df["latitude"].round(2)
    df["lon_r"] = df["longitude"].round(2)

    cell_stats = (
        df.groupby(["lat_r", "lon_r"])
          .agg(
              cell_n_dates      = ("acq_date",  "nunique"),
              cell_n_detections = ("acq_date",  "count"),
              cell_frp_mean     = ("frp",        "mean"),
              cell_frp_std      = ("frp",        "std"),
              cell_frp_max      = ("frp",        "max"),
              cell_night_frac   = ("daynight",   lambda x: (x == "N").mean()),
          )
    )
    cell_stats["cell_frp_std"] = cell_stats["cell_frp_std"].fillna(0).round(3)
    cell_stats["cell_frp_mean"] = cell_stats["cell_frp_mean"].round(3)
    cell_stats["cell_frp_max"]  = cell_stats["cell_frp_max"].round(3)
    cell_stats["cell_night_frac"] = cell_stats["cell_night_frac"].round(4)

    df = df.merge(cell_stats, on=["lat_r", "lon_r"], how="left")

    # ── Seasonal uniformity (low std = industrial signature) ──────────────────
    print("  Computing cell-level seasonal uniformity ...")
    df["acq_month"] = df["acq_date"].dt.month
    monthly_counts = (
        df.groupby(["lat_r", "lon_r", "acq_month"])
          .size()
          .unstack(fill_value=0)
    )
    # Coefficient of variation per cell (std/mean): lower = more uniform = more industrial
    monthly_mean = monthly_counts.mean(axis=1)
    monthly_std  = monthly_counts.std(axis=1)
    monthly_cv   = (monthly_std / monthly_mean.replace(0, np.nan)).fillna(0)
    monthly_cv.name = "cell_monthly_cv"
    df = df.merge(monthly_cv.reset_index()[["lat_r", "lon_r", "cell_monthly_cv"]],
                  on=["lat_r", "lon_r"], how="left")
    df["cell_monthly_cv"] = df["cell_monthly_cv"].round(4)

    # Clean up temporary columns
    df.drop(columns=["lat_r", "lon_r", "acq_month"], inplace=True)

    # ── Save ──────────────────────────────────────────────────────────────────
    df.to_csv(ENRICHED, index=False)
    size_mb = ENRICHED.stat().st_size / (1024 * 1024)
    print(f"\n  Saved -> {ENRICHED}  ({size_mb:.1f} MB)")
    print(f"  Shape: {df.shape}")
    print(f"\n  New columns added:")
    new_cols = ["dist_to_osm_km", "cell_n_dates", "cell_n_detections",
                "cell_frp_mean", "cell_frp_std", "cell_frp_max",
                "cell_night_frac", "cell_monthly_cv"]
    for col in new_cols:
        print(f"    {col:<25}  mean={df[col].mean():.3f}  "
              f"min={df[col].min():.3f}  max={df[col].max():.3f}")

    print("\n  dist_to_osm_km summary by type:")
    print(df.groupby("type")["dist_to_osm_km"].describe().round(3).to_string())

    print("\n[DONE] All steps complete.")


if __name__ == "__main__":
    main()
