# -*- coding: utf-8 -*-
"""
eda_firms.py
============
Exploratory Data Analysis of data/raw/firms_2025.csv.
Runs all 6 analyses and saves plots to outputs/.

Run directly:
    python src/eda_firms.py
"""

import sys
sys.stdout.reconfigure(encoding="utf-8")

from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # non-interactive backend for script mode
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import folium
from folium.plugins import HeatMap

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT    = Path(__file__).resolve().parent.parent
DATA    = ROOT / "data" / "raw" / "firms_2025.csv"
OUTDIR  = ROOT / "outputs"
OUTDIR.mkdir(parents=True, exist_ok=True)

# ── Plot style ─────────────────────────────────────────────────────────────────
sns.set_theme(style="darkgrid", palette="tab10", font_scale=1.15)
COLORS  = {0: "#2196F3", 1: "#FF9800", 2: "#F44336", 3: "#4CAF50"}
TYPE_LABEL = {0: "Vegetation fire (0)",
              1: "Active volcano (1)",
              2: "Other static land (2)",
              3: "Offshore (3)"}

# ══════════════════════════════════════════════════════════════════════════════
# 0. Load data
# ══════════════════════════════════════════════════════════════════════════════
print("Loading data …")
df = pd.read_csv(DATA, parse_dates=["acq_date"])
df["type_label"] = df["type"].map(TYPE_LABEL).fillna("Unknown")
print(f"  {len(df):,} rows, {df['acq_date'].min().date()} -> {df['acq_date'].max().date()}")
print(f"  Columns: {list(df.columns)}\n")

type_counts = df["type"].value_counts().sort_index()
print("Type distribution:\n", type_counts.to_string(), "\n")

# ══════════════════════════════════════════════════════════════════════════════
# 1. TYPE DISTRIBUTION
# ══════════════════════════════════════════════════════════════════════════════
print("Plot 1 — Type distribution …")
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("FIRMS 2025 — Detection Type Distribution\n"
             "Jharkhand–Odisha–West Bengal Industrial Belt", fontsize=14, fontweight="bold")

# Bar chart
ax = axes[0]
bars = ax.bar(
    [TYPE_LABEL.get(t, str(t)) for t in type_counts.index],
    type_counts.values,
    color=[COLORS.get(t, "#999") for t in type_counts.index],
    edgecolor="white", linewidth=0.8
)
ax.bar_label(bars, fmt="{:,.0f}", padding=4, fontsize=11)
ax.set_ylabel("Detection count")
ax.set_xlabel("")
ax.set_title("Absolute counts")
ax.tick_params(axis="x", labelsize=10)

# Pie chart
ax2 = axes[1]
wedges, texts, autotexts = ax2.pie(
    type_counts.values,
    labels=[TYPE_LABEL.get(t, str(t)) for t in type_counts.index],
    autopct="%1.1f%%",
    colors=[COLORS.get(t, "#999") for t in type_counts.index],
    startangle=90, pctdistance=0.82,
    wedgeprops=dict(edgecolor="white", linewidth=1.2)
)
for at in autotexts:
    at.set_fontsize(11)
ax2.set_title("Proportion")

plt.tight_layout()
out = OUTDIR / "01_type_distribution.png"
plt.savefig(out, dpi=150, bbox_inches="tight")
plt.close()
print(f"  Saved → {out}\n")

# ══════════════════════════════════════════════════════════════════════════════
# 2. SPATIAL PLOT — matplotlib (PNG) + folium (HTML)
# ══════════════════════════════════════════════════════════════════════════════
print("Plot 2a — Spatial (matplotlib) …")
fig, ax = plt.subplots(figsize=(11, 9))
fig.patch.set_facecolor("#1a1a2e")
ax.set_facecolor("#16213e")

# Plot type 0 first (many points), type 2 on top
for t in sorted(df["type"].unique()):
    sub = df[df["type"] == t]
    ax.scatter(
        sub["longitude"], sub["latitude"],
        s=4, alpha=0.35, linewidths=0,
        color=COLORS.get(t, "#aaa"),
        label=f"{TYPE_LABEL.get(t, t)}  (n={len(sub):,})",
        zorder=t + 2
    )

# Annotate key cities
cities = {
    "Dhanbad":    (86.43, 23.80),
    "Bokaro":     (85.96, 23.67),
    "Jamshedpur": (86.20, 22.80),
    "Rourkela":   (84.89, 22.25),
    "Durgapur":   (87.32, 23.48),
    "Jharia":     (86.41, 23.74),
}
for city, (lon, lat) in cities.items():
    ax.annotate(city, xy=(lon, lat), xytext=(3, 3), textcoords="offset points",
                color="white", fontsize=8.5, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", fc="#0f3460", ec="none", alpha=0.7))
    ax.plot(lon, lat, "w^", markersize=5, zorder=10)

ax.set_xlabel("Longitude (°E)", color="white"); ax.set_ylabel("Latitude (°N)", color="white")
ax.tick_params(colors="white"); ax.spines[:].set_color("#444")
ax.set_title("FIRMS 2025 — All Detections by Type\nJH–OD–WB Industrial Belt (84.5–87.8°E, 21.8–24.3°N)",
             color="white", fontsize=13, fontweight="bold", pad=12)
legend = ax.legend(loc="lower right", fontsize=9, framealpha=0.4,
                   facecolor="#0f3460", labelcolor="white")
ax.set_xlim(84.3, 88.0); ax.set_ylim(21.6, 24.5)
plt.tight_layout()
out = OUTDIR / "02a_spatial_map.png"
plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close()
print(f"  Saved → {out}")

print("Plot 2b — Spatial (folium HTML) …")
m = folium.Map(location=[23.0, 86.2], zoom_start=8, tiles="OpenStreetMap")
folium.TileLayer(
    tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
    attr="Esri",
    name="Esri Satellite"
).add_to(m)
folium.Rectangle(
    bounds=[[21.8, 84.5], [24.3, 87.8]],
    color="#ffeb3b", weight=1.5, fill=False,
    tooltip="Study area bounding box"
).add_to(m)

color_map = {0: "blue", 2: "red", 1: "orange", 3: "green"}
for t, grp in df.groupby("type"):
    fg = folium.FeatureGroup(name=TYPE_LABEL.get(t, str(t)), show=True)
    for _, row in grp.iterrows():
        folium.CircleMarker(
            location=[row["latitude"], row["longitude"]],
            radius=2, color=color_map.get(t, "gray"),
            fill=True, fill_opacity=0.5, weight=0,
            popup=folium.Popup(
                f"<b>Type:</b> {TYPE_LABEL.get(t, t)}<br>"
                f"<b>FRP:</b> {row['frp']:.1f} MW<br>"
                f"<b>Date:</b> {row['acq_date'].date()}<br>"
                f"<b>Confidence:</b> {row['confidence']}<br>"
                f"<b>Source:</b> {row['source']}",
                max_width=200
            )
        ).add_to(fg)
    fg.add_to(m)

for city, (lon, lat) in cities.items():
    folium.Marker([lat, lon], tooltip=city,
                  icon=folium.Icon(color="white", icon="industry", prefix="fa")).add_to(m)

folium.LayerControl().add_to(m)
out_html = OUTDIR / "02b_spatial_map.html"
m.save(str(out_html))
print(f"  Saved → {out_html}\n")

# ══════════════════════════════════════════════════════════════════════════════
# 3. FRP AND bright_ti4 DISTRIBUTIONS BY TYPE
# ══════════════════════════════════════════════════════════════════════════════
print("Plot 3 — FRP & bright_ti4 distributions …")
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("FRP & Brightness Temperature — Distributions by Type", fontsize=14, fontweight="bold")

types_present = sorted(df["type"].unique())
palette = {t: COLORS.get(t, "#999") for t in types_present}

# FRP histogram (log scale)
ax = axes[0, 0]
for t in types_present:
    sub = df[(df["type"] == t) & (df["frp"] > 0)]
    ax.hist(np.log10(sub["frp"]), bins=60, alpha=0.6,
            color=palette[t], label=TYPE_LABEL.get(t, t), density=True)
ax.set_xlabel("log₁₀(FRP)  [MW]"); ax.set_ylabel("Density")
ax.set_title("FRP Distribution (log scale)")
ax.legend(fontsize=8)

# FRP boxplot
ax = axes[0, 1]
frp_data = [df[df["type"] == t]["frp"].clip(upper=500).values for t in types_present]
bp = ax.boxplot(frp_data, patch_artist=True, notch=False,
                medianprops=dict(color="white", linewidth=2))
for patch, t in zip(bp["boxes"], types_present):
    patch.set_facecolor(palette[t]); patch.set_alpha(0.75)
ax.set_xticklabels([f"Type {t}" for t in types_present], fontsize=9)
ax.set_ylabel("FRP (MW, clipped at 500)")
ax.set_title("FRP Boxplot by Type")

# bright_ti4 histogram
ax = axes[1, 0]
for t in types_present:
    sub = df[df["type"] == t]
    ax.hist(sub["bright_ti4"], bins=60, alpha=0.6,
            color=palette[t], label=TYPE_LABEL.get(t, t), density=True)
ax.set_xlabel("Brightness Temperature (K)  [bright_ti4]"); ax.set_ylabel("Density")
ax.set_title("bright_ti4 Distribution")
ax.legend(fontsize=8)

# bright_ti4 boxplot
ax = axes[1, 1]
ti4_data = [df[df["type"] == t]["bright_ti4"].clip(upper=450).values for t in types_present]
bp = ax.boxplot(ti4_data, patch_artist=True,
                medianprops=dict(color="white", linewidth=2))
for patch, t in zip(bp["boxes"], types_present):
    patch.set_facecolor(palette[t]); patch.set_alpha(0.75)
ax.set_xticklabels([f"Type {t}" for t in types_present], fontsize=9)
ax.set_ylabel("bright_ti4 (K, clipped at 450)")
ax.set_title("bright_ti4 Boxplot by Type")

plt.tight_layout()
out = OUTDIR / "03_frp_brightness_distributions.png"
plt.savefig(out, dpi=150, bbox_inches="tight")
plt.close()

# Print descriptive stats
print("  FRP summary by type:")
print(df.groupby("type")["frp"].describe().round(2).to_string(), "\n")
print(f"  Saved → {out}\n")

# ══════════════════════════════════════════════════════════════════════════════
# 4. DAY / NIGHT SPLIT BY TYPE
# ══════════════════════════════════════════════════════════════════════════════
print("Plot 4 — Day/Night split …")
dn = df.groupby(["type", "daynight"]).size().unstack(fill_value=0)
dn_pct = dn.div(dn.sum(axis=1), axis=0) * 100

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Day / Night Detection Split by Fire Type", fontsize=14, fontweight="bold")

# Absolute counts
dn.plot(kind="bar", ax=axes[0],
        color={"D": "#FFC107", "N": "#3F51B5"},
        edgecolor="white", linewidth=0.6, width=0.6)
axes[0].set_title("Absolute counts"); axes[0].set_xlabel("")
axes[0].set_ylabel("Detections"); axes[0].set_xticklabels(
    [f"Type {t}" for t in dn.index], rotation=0)
axes[0].legend(["Day (D)", "Night (N)"])

# Percentage stacked
dn_pct.plot(kind="bar", stacked=True, ax=axes[1],
            color={"D": "#FFC107", "N": "#3F51B5"},
            edgecolor="white", linewidth=0.6, width=0.6)
axes[1].set_title("Percentage split"); axes[1].set_xlabel("")
axes[1].set_ylabel("% of detections"); axes[1].set_ylim(0, 110)
axes[1].set_xticklabels([f"Type {t}" for t in dn_pct.index], rotation=0)
axes[1].legend(["Day (D)", "Night (N)"], loc="upper right")
for bar in axes[1].patches:
    h = bar.get_height()
    if h > 4:
        axes[1].text(bar.get_x() + bar.get_width()/2,
                     bar.get_y() + h/2, f"{h:.1f}%",
                     ha="center", va="center", fontsize=9, color="white", fontweight="bold")

plt.tight_layout()
out = OUTDIR / "04_daynight_split.png"
plt.savefig(out, dpi=150, bbox_inches="tight")
plt.close()

print("  Day/Night breakdown:")
print(dn.to_string())
print("\n  Percentage:")
print(dn_pct.round(1).to_string(), "\n")
print(f"  Saved → {out}\n")

# ══════════════════════════════════════════════════════════════════════════════
# 5. PERSISTENCE ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
print("Plot 5 — Persistence analysis …")

# Round lat/lon to ~375m grid (≈ 0.003° ≈ VIIRS pixel)
GRID = 0.01   # ~1 km grid — coarser, merges adjacent pixels of same source
df["lat_r"] = df["latitude"].round(2)
df["lon_r"] = df["longitude"].round(2)

persist = (
    df.groupby(["lat_r", "lon_r"])
      .agg(
          n_dates   = ("acq_date", "nunique"),
          n_detections = ("acq_date", "count"),
          type_mode = ("type", lambda x: x.mode().iloc[0]),
          frp_mean  = ("frp", "mean"),
          frp_max   = ("frp", "max"),
          lat_mean  = ("latitude", "mean"),
          lon_mean  = ("longitude", "mean"),
      )
      .reset_index()
      .sort_values("n_dates", ascending=False)
)

print(f"  Unique grid cells: {len(persist):,}")
print(f"  Max detection days at one location: {persist['n_dates'].max()}")

# Distribution of persistence
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Persistence Analysis — Detection Days per Grid Cell (~1 km grid)",
             fontsize=14, fontweight="bold")

ax = axes[0]
bins = np.arange(0, persist["n_dates"].max() + 2) - 0.5
ax.hist(persist["n_dates"], bins=bins, color="#7C4DFF", edgecolor="white", linewidth=0.4)
ax.set_xlabel("Number of distinct detection dates"); ax.set_ylabel("Number of grid cells")
ax.set_title("Distribution of persistence")
ax.set_yscale("log")
ax.xaxis.set_major_locator(mticker.MultipleLocator(20))

# Scatter: persistence vs mean FRP, coloured by dominant type
ax = axes[1]
for t in sorted(persist["type_mode"].unique()):
    sub = persist[persist["type_mode"] == t]
    ax.scatter(sub["n_dates"], sub["frp_mean"],
               s=6, alpha=0.5, color=COLORS.get(t, "#aaa"),
               label=TYPE_LABEL.get(t, t))
ax.set_xlabel("Persistent detection days"); ax.set_ylabel("Mean FRP (MW)")
ax.set_title("Persistence vs Mean FRP")
ax.legend(fontsize=8)

plt.tight_layout()
out = OUTDIR / "05a_persistence_distribution.png"
plt.savefig(out, dpi=150, bbox_inches="tight")
plt.close()
print(f"  Saved → {out}")

# Top 20 most persistent locations
top20 = persist.head(20).copy()
top20.index = range(1, 21)
top20_display = top20[[
    "lat_mean", "lon_mean", "n_dates", "n_detections", "type_mode", "frp_mean", "frp_max"
]].rename(columns={
    "lat_mean": "Lat", "lon_mean": "Lon",
    "n_dates": "Detection days", "n_detections": "Total detections",
    "type_mode": "Dominant type", "frp_mean": "Mean FRP", "frp_max": "Max FRP"
})
top20_display["Mean FRP"] = top20_display["Mean FRP"].round(1)
top20_display["Max FRP"]  = top20_display["Max FRP"].round(1)
print("\n  TOP 20 MOST PERSISTENT LOCATIONS:")
print(top20_display.to_string())
top20_display.to_csv(OUTDIR / "05b_top20_persistent.csv")

# Map the top-20 on a folium map
m2 = folium.Map(location=[23.0, 86.2], zoom_start=8, tiles="OpenStreetMap")
folium.TileLayer(
    tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
    attr="Esri",
    name="Esri Satellite"
).add_to(m2)
for _, row in top20.iterrows():
    folium.CircleMarker(
        location=[row["lat_mean"], row["lon_mean"]],
        radius=8,
        color="#FF5722",
        fill=True, fill_opacity=0.85, weight=2,
        popup=folium.Popup(
            f"<b>Rank #{_}</b><br>"
            f"Lat: {row['lat_mean']:.4f}, Lon: {row['lon_mean']:.4f}<br>"
            f"Detection days: {row['n_dates']}<br>"
            f"Type: {TYPE_LABEL.get(row['type_mode'], row['type_mode'])}<br>"
            f"Mean FRP: {row['frp_mean']:.1f} MW | Max FRP: {row['frp_max']:.1f} MW",
            max_width=250
        ),
        tooltip=f"Rank #{_} — {row['n_dates']} days"
    ).add_to(m2)
# All background points as heatmap
HeatMap(df[["latitude", "longitude"]].values.tolist(),
        radius=4, blur=3, min_opacity=0.2).add_to(m2)
folium.LayerControl().add_to(m2)
m2.fit_bounds([[21.8, 84.5], [24.3, 87.8]])
out_html2 = OUTDIR / "05c_persistence_map.html"
m2.save(str(out_html2))
print(f"  Saved → {out_html2}\n")

# ══════════════════════════════════════════════════════════════════════════════
# 6. SEASONAL TIME-SERIES
# ══════════════════════════════════════════════════════════════════════════════
print("Plot 6 — Seasonal time series …")

# Daily counts by type
daily = (
    df.groupby(["acq_date", "type"])
      .size()
      .unstack(fill_value=0)
      .sort_index()
)

# 7-day rolling mean
daily_roll = daily.rolling(7, center=True, min_periods=1).mean()

fig, axes = plt.subplots(3, 1, figsize=(15, 12), sharex=True)
fig.suptitle("FIRMS 2025 — Seasonal Pattern by Detection Type\n"
             "JH–OD–WB Industrial Belt", fontsize=14, fontweight="bold")

for i, (ax, col) in enumerate(zip(axes, [0, 2, "all"])):
    if col == "all":
        total_daily = daily.sum(axis=1)
        total_roll  = daily_roll.sum(axis=1)
        ax.fill_between(total_daily.index, total_daily.values,
                        alpha=0.2, color="#9C27B0")
        ax.plot(total_roll.index, total_roll.values,
                color="#9C27B0", linewidth=2, label="All types (7d avg)")
        ax.set_title("All Types Combined")
        ax.set_ylabel("Daily detections")
    else:
        if col in daily.columns:
            ax.fill_between(daily.index, daily[col].values,
                            alpha=0.2, color=COLORS[col])
            ax.plot(daily_roll.index, daily_roll[col].values,
                    color=COLORS[col], linewidth=2,
                    label=f"{TYPE_LABEL[col]} (7d avg)")
            ax.set_title(TYPE_LABEL[col])
            ax.set_ylabel("Daily detections")
        else:
            ax.set_title(f"Type {col} — no data")

    ax.legend(loc="upper right", fontsize=9)
    ax.grid(axis="y", alpha=0.4)

    # Annotate monsoon
    ax.axvspan(pd.Timestamp("2025-06-01"), pd.Timestamp("2025-09-30"),
               alpha=0.08, color="#2196F3", label="Monsoon (Jun–Sep)")
    ax.axvline(pd.Timestamp("2025-06-01"), color="#2196F3",
               linestyle="--", linewidth=0.8, alpha=0.6)
    ax.axvline(pd.Timestamp("2025-09-30"), color="#2196F3",
               linestyle="--", linewidth=0.8, alpha=0.6)

axes[-1].set_xlabel("Date")
plt.tight_layout()
out = OUTDIR / "06_seasonal_timeseries.png"
plt.savefig(out, dpi=150, bbox_inches="tight")
plt.close()

# Monthly summary
monthly = df.groupby([df["acq_date"].dt.to_period("M"), "type"]).size().unstack(fill_value=0)
print("  Monthly counts by type:")
print(monthly.to_string(), "\n")
print(f"  Saved → {out}\n")

# ══════════════════════════════════════════════════════════════════════════════
# DONE
# ══════════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("EDA complete. All outputs saved to:", OUTDIR)
print("=" * 60)
files = sorted(OUTDIR.iterdir())
for f in files:
    size = f.stat().st_size / 1024
    print(f"  {f.name:<45}  {size:7.1f} KB")
