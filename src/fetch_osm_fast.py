# -*- coding: utf-8 -*-
import sys
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
import requests
import pandas as pd
import geopandas as gpd
import numpy as np
from shapely.geometry import Point
from pathlib import Path
import time
import json
import warnings
warnings.filterwarnings('ignore')

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
OUTDIR = ROOT / "outputs"

BBOX = (21.8, 84.5, 24.3, 87.8) # south, west, north, east for Overpass

ENDPOINTS = [
    "https://overpass-api.de/api/interpreter",
    "https://lz4.overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
]

TAGS = [
    ("power", "plant"),
    ("landuse", "industrial"),
    ("landuse", "quarry"),
]

def build_query(k, v):
    s, w, n, e = BBOX
    bbox_str = f"{s},{w},{n},{e}"
    if v == ".*":
        tag_str = f"['{k}']"
    else:
        tag_str = f"['{k}'='{v}']"
    
    query = f"""[out:json][timeout:180];
(
  node{tag_str}({bbox_str});
  way{tag_str}({bbox_str});
  relation{tag_str}({bbox_str});
);
out center;"""
    return query

def fetch_tag(k, v):
    q = build_query(k, v)
    print(f"    Querying {k}={v} ...")
    for ep in ENDPOINTS:
        try:
            r = requests.post(ep, data=q, headers={'User-Agent': 'Mozilla/5.0'}, timeout=120)
            if r.status_code == 200:
                data = r.json()
                print(f"      OK from {ep}: {len(data.get('elements', []))} elements")
                return data.get('elements', [])
            else:
                print(f"      HTTP {r.status_code} from {ep}")
        except Exception as ex:
            print(f"      Failed {ep}: {str(ex)[:60]}")
    return []

def main():
    print("[1/4] Fetching OSM data via Overpass (out center) ...")
    elements = []
    for k, v in TAGS:
        cache_file = RAW / f"osm_{k}_{v.replace('.*','any')}.json"
        if cache_file.exists():
            print(f"    Loaded {k}={v} from cache")
            with open(cache_file, 'r', encoding='utf-8') as f:
                elements.extend(json.load(f))
        else:
            res = fetch_tag(k, v)
            with open(cache_file, 'w', encoding='utf-8') as f:
                json.dump(res, f)
            elements.extend(res)
            time.sleep(2)
            
    print(f"\n  Total OSM elements fetched: {len(elements)}")
    
    # Process into GeoDataFrame
    records = []
    for e in elements:
        # out center gives lat/lon on way and relation, or directly on node
        lat = e.get('center', {}).get('lat') or e.get('lat')
        lon = e.get('center', {}).get('lon') or e.get('lon')
        if not lat or not lon:
            continue
            
        tags = e.get('tags', {})
        name = tags.get('name', '')
        
        # Determine tag type
        if tags.get('power') == 'plant': ttype = 'power_plant'
        elif tags.get('landuse') == 'industrial': ttype = 'landuse_industrial'
        elif tags.get('landuse') == 'quarry': ttype = 'landuse_quarry'
        elif tags.get('man_made') == 'works': ttype = 'man_made_works'
        elif tags.get('man_made') == 'mineshaft': ttype = 'man_made_mineshaft'
        elif 'industrial' in tags: ttype = f"industrial_{tags['industrial']}"
        else: ttype = 'other'
            
        records.append({
            'id': e['id'],
            'type': e['type'],
            'name': name,
            'osm_tag_type': ttype,
            'geometry': Point(lon, lat)
        })
        
    gdf = gpd.GeoDataFrame(records, geometry='geometry', crs="EPSG:4326")
    gdf = gdf.drop_duplicates(subset=['type', 'id']).reset_index(drop=True)
    print(f"  Total unique features: {len(gdf)}")
    gdf.to_file(RAW / "osm_industrial_centers.geojson", driver="GeoJSON")
    
    # KDTree computation
    print("\n[2/4] Building KDTree spatial index (UTM 45N) ...")
    gdf_utm = gdf.to_crs("EPSG:32645")
    xy = np.column_stack([gdf_utm.geometry.x, gdf_utm.geometry.y])
    from scipy.spatial import cKDTree
    tree = cKDTree(xy)
    
    def get_nearest(lats, lons):
        from pyproj import Transformer
        t = Transformer.from_crs("EPSG:4326", "EPSG:32645", always_xy=True)
        xs, ys = t.transform(lons, lats)
        pts = np.column_stack([xs, ys])
        dists, idxs = tree.query(pts, k=1, workers=-1)
        return dists / 1000.0, gdf_utm.iloc[idxs]['name'].values, gdf_utm.iloc[idxs]['osm_tag_type'].values

    print("\n[3/4] Enriching top-20 persistent locations ...")
    top20 = pd.read_csv(OUTDIR / "05b_top20_persistent.csv", index_col=0)
    lat_col = "Lat" if "Lat" in top20.columns else "lat_mean"
    lon_col = "Lon" if "Lon" in top20.columns else "lon_mean"
    
    dists, names, tagtypes = get_nearest(top20[lat_col].values, top20[lon_col].values)
    top20["dist_to_osm_km"] = np.round(dists, 3)
    top20["nearest_osm_name"] = names
    top20["nearest_osm_tag"] = tagtypes
    top20.to_csv(OUTDIR / "05b_top20_persistent.csv")
    print(top20[[lat_col, lon_col, "Detection days", "dist_to_osm_km", "nearest_osm_name", "nearest_osm_tag"]].head(10).to_string())

    print("\n[4/4] Enriching full FIRMS dataset ...")
    df = pd.read_csv(RAW / "firms_2025.csv", parse_dates=["acq_date"])
    dists, _, _ = get_nearest(df["latitude"].values, df["longitude"].values)
    df["dist_to_osm_km"] = np.round(dists, 3)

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

    enriched_file = PROC / "firms_with_osm_features.csv"
    df.to_csv(enriched_file, index=False)
    print(f"\n  Saved -> {enriched_file} ({enriched_file.stat().st_size / 1024**2:.1f} MB)")
    print("\n  Summary by type:")
    print(df.groupby("type")["dist_to_osm_km"].describe().round(3).to_string())
    print("\n[DONE]")

if __name__ == '__main__':
    main()
