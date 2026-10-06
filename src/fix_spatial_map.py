# -*- coding: utf-8 -*-
"""
fix_spatial_map.py
==================
Regenerates outputs/02b_spatial_map.html using FastMarkerCluster + HeatMap
so it loads comfortably in a browser (<5 MB instead of 107 MB).

Usage:
    python src/fix_spatial_map.py
"""

import sys
sys.stdout.reconfigure(encoding="utf-8")

from pathlib import Path
import pandas as pd
import folium
from folium.plugins import FastMarkerCluster, HeatMap

ROOT   = Path(__file__).resolve().parent.parent
DATA   = ROOT / "data" / "raw" / "firms_2025.csv"
OUTDIR = ROOT / "outputs"

cities = {
    "Dhanbad":    (23.80, 86.43),
    "Bokaro":     (23.67, 85.96),
    "Jamshedpur": (22.80, 86.20),
    "Rourkela":   (22.25, 84.89),
    "Durgapur":   (23.48, 87.32),
    "Jharia":     (23.74, 86.41),
}

print("Loading data ...")
df = pd.read_csv(DATA, parse_dates=["acq_date"])
t0 = df[df["type"] == 0]
t2 = df[df["type"] == 2]
t3 = df[df["type"] == 3]
print(f"  Type 0: {len(t0):,}  |  Type 2: {len(t2):,}  |  Type 3: {len(t3):,}")

# ── Base map ───────────────────────────────────────────────────────────────────
m = folium.Map(
    location=[23.05, 86.15], zoom_start=8,
    tiles="OpenStreetMap",   # free tiles, no API key needed
    prefer_canvas=True,
)
# Esri Satellite imagery option
folium.TileLayer(
    tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
    attr="Esri",
    name="Esri Satellite",
).add_to(m)

# Study bounding box
folium.Rectangle(
    bounds=[[21.8, 84.5], [24.3, 87.8]],
    color="#ffeb3b", weight=1.5, fill=False,
    tooltip="Study area bounding box",
).add_to(m)

m.fit_bounds([[21.8, 84.5], [24.3, 87.8]])

# ── Layer 1: Background heatmap (FRP-weighted) — all detections ───────────────
HeatMap(
    data=df[["latitude", "longitude", "frp"]].values.tolist(),
    name="All detections — FRP heatmap (background)",
    radius=5, blur=4, min_opacity=0.2,
    gradient={0.2: "blue", 0.5: "lime", 0.75: "orange", 1.0: "red"},
    show=True,
).add_to(m)

# ── Layer 2: Type 2 (industrial proxy) — FastMarkerCluster ────────────────────
# FastMarkerCluster only stores [lat, lon] arrays in JS — no per-point HTML
fg2 = folium.FeatureGroup(name="Type 2 — Other static land / industrial (clustered)", show=True)
FastMarkerCluster(
    data=t2[["latitude", "longitude"]].values.tolist(),
    name="Type 2 industrial",
    icon_create_function="""
        function(cluster) {
            var count = cluster.getChildCount();
            var size = count > 1000 ? 'large' : count > 100 ? 'medium' : 'small';
            return L.divIcon({
                html: '<div style="background:rgba(244,67,54,0.8);border-radius:50%;'
                    + 'color:white;font-weight:bold;display:flex;align-items:center;'
                    + 'justify-content:center;">' + count + '</div>',
                className: 'marker-cluster marker-cluster-' + size,
                iconSize: L.point(40, 40)
            });
        }
    """,
).add_to(fg2)
fg2.add_to(m)

# ── Layer 3: Type 0 (vegetation) — FastMarkerCluster ─────────────────────────
fg0 = folium.FeatureGroup(name="Type 0 — Vegetation fire (clustered)", show=False)
FastMarkerCluster(
    data=t0[["latitude", "longitude"]].values.tolist(),
    name="Type 0 vegetation",
    icon_create_function="""
        function(cluster) {
            var count = cluster.getChildCount();
            var size = count > 1000 ? 'large' : count > 100 ? 'medium' : 'small';
            return L.divIcon({
                html: '<div style="background:rgba(33,150,243,0.8);border-radius:50%;'
                    + 'color:white;font-weight:bold;display:flex;align-items:center;'
                    + 'justify-content:center;">' + count + '</div>',
                className: 'marker-cluster marker-cluster-' + size,
                iconSize: L.point(40, 40)
            });
        }
    """,
).add_to(fg0)
fg0.add_to(m)

# ── Layer 4: Type 3 (offshore) — small count, individual markers OK ───────────
fg3 = folium.FeatureGroup(name="Type 3 — Offshore", show=False)
for _, row in t3.iterrows():
    folium.CircleMarker(
        location=[row["latitude"], row["longitude"]],
        radius=4, color="#4CAF50", fill=True, fill_opacity=0.7, weight=0,
        popup=f"Offshore | FRP {row['frp']:.1f} MW | {row['acq_date'].date()}",
    ).add_to(fg3)
fg3.add_to(m)

# ── Layer 5: City markers ─────────────────────────────────────────────────────
fg_cities = folium.FeatureGroup(name="Key industrial cities", show=True)
for city, (lat, lon) in cities.items():
    folium.Marker(
        [lat, lon], tooltip=city, popup=city,
        icon=folium.Icon(color="red", icon="industry", prefix="fa"),
    ).add_to(fg_cities)
fg_cities.add_to(m)

folium.LayerControl(collapsed=False).add_to(m)

# ── Legend ─────────────────────────────────────────────────────────────────────
legend_html = """
<div style="position:fixed;bottom:30px;left:30px;z-index:1000;background:rgba(30,30,30,0.92);
            padding:12px 16px;border-radius:8px;border:1px solid #555;
            color:white;font-size:13px;line-height:1.9;box-shadow:2px 2px 6px #000;">
  <b>FIRMS 2025 — Detection Type</b><br>
  <span style="color:#F44336;">&#9679;</span> Type 2 &mdash; Static land / industrial<br>
  <span style="color:#2196F3;">&#9679;</span> Type 0 &mdash; Vegetation fire<br>
  <span style="color:#4CAF50;">&#9679;</span> Type 3 &mdash; Offshore<br>
  <span style="color:#ffeb3b;">&#9633;</span> Study bounding box<br>
  <hr style="border-color:#555;margin:5px 0;">
  <span style="font-size:11px;color:#aaa;">Toggle layers top-right &bull; Click clusters to zoom</span>
</div>
"""
m.get_root().html.add_child(folium.Element(legend_html))

out = OUTDIR / "02b_spatial_map.html"
m.save(str(out))
size_mb = out.stat().st_size / (1024 * 1024)
print(f"Saved -> {out}  ({size_mb:.2f} MB)")
