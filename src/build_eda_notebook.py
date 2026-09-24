# -*- coding: utf-8 -*-
"""
build_eda_notebook.py
=====================
Generates notebooks/01_eda_firms.ipynb programmatically using nbformat.
Run once; then open the notebook in Jupyter to explore interactively.

Usage:
    python src/build_eda_notebook.py
"""

import sys
sys.stdout.reconfigure(encoding="utf-8")

from pathlib import Path
import nbformat as nbf

ROOT     = Path(__file__).resolve().parent.parent
NB_PATH  = ROOT / "notebooks" / "01_eda_firms.ipynb"

nb = nbf.v4.new_notebook()
nb.metadata["kernelspec"] = {
    "display_name": "Python 3",
    "language": "python",
    "name": "python3"
}

# ── helper ────────────────────────────────────────────────────────────────────
def md(text):  return nbf.v4.new_markdown_cell(text)
def code(text): return nbf.v4.new_code_cell(text)

# ══════════════════════════════════════════════════════════════════════════════
cells = []

cells.append(md("""# 01 — EDA: NASA FIRMS 2025 Thermal Anomaly Data
## Jharkhand–Odisha–West Bengal Industrial Belt

**Goal:** Understand the raw FIRMS dataset before building the industrial fire classifier.

**Key questions:**
1. How are detections split by `type` field (vegetation fire vs. other static sources)?
2. Where are detections spatially distributed? Do type-2 sources cluster near industrial zones?
3. How do FRP and brightness temperature differ by type?
4. Do type-2 detections show persistent day+night presence (industrial signature)?
5. Which locations recur most often? Do they match known industrial sites?
6. What is the seasonal pattern, and does it help distinguish fire types?

---
"""))

# ── 0. Imports ────────────────────────────────────────────────────────────────
cells.append(md("## 0 · Setup & Data Load"))
cells.append(code("""\
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import folium
from folium.plugins import HeatMap
from IPython.display import display, IFrame

sns.set_theme(style="darkgrid", palette="tab10", font_scale=1.15)

COLORS = {0: "#2196F3", 1: "#FF9800", 2: "#F44336", 3: "#4CAF50"}
TYPE_LABEL = {
    0: "Vegetation fire (0)",
    1: "Active volcano (1)",
    2: "Other static land (2)",
    3: "Offshore (3)"
}

ROOT   = Path(".").resolve().parent
DATA   = ROOT / "data" / "raw" / "firms_2025.csv"
OUTDIR = ROOT / "outputs"
OUTDIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA, parse_dates=["acq_date"])
df["type_label"] = df["type"].map(TYPE_LABEL).fillna("Unknown")
print(f"Loaded {len(df):,} rows  |  {df['acq_date'].min().date()} → {df['acq_date'].max().date()}")
df.head(3)
"""))

cells.append(code("""\
# Quick schema summary
print("Shape:", df.shape)
print("\\nNull counts:\\n", df.isnull().sum())
print("\\nDtype summary:\\n", df.dtypes)
"""))

# ── 1. Type distribution ───────────────────────────────────────────────────────
cells.append(md("""---
## 1 · Detection Type Distribution

The FIRMS `type` field encodes the *likely source category* assigned by the satellite algorithm:

| Type | Meaning |
|------|---------|
| **0** | Vegetation fire (wildfire / agricultural burning) |
| **1** | Active volcano |
| **2** | Other static land source — **key for us**: industrial furnaces, coal fires, gas flares |
| **3** | Offshore (oil platforms, gas flaring at sea) |

> ⚠️ `type` is a model-based classification from the FIRMS algorithm, not ground truth.
> Type-2 detections are our strongest initial proxy for industrial / persistent sources.
"""))

cells.append(code("""\
type_counts = df["type"].value_counts().sort_index()
print("Type distribution:")
for t, n in type_counts.items():
    print(f"  Type {t}  ({TYPE_LABEL.get(t, '?')!s:<30})  {n:>6,}  ({100*n/len(df):.1f}%)")
"""))

cells.append(code("""\
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("FIRMS 2025 — Detection Type Distribution", fontsize=14, fontweight="bold")

bars = axes[0].bar(
    [TYPE_LABEL.get(t, str(t)) for t in type_counts.index],
    type_counts.values,
    color=[COLORS.get(t, "#999") for t in type_counts.index],
    edgecolor="white"
)
axes[0].bar_label(bars, fmt="{:,.0f}", padding=4)
axes[0].set_ylabel("Detections"); axes[0].set_title("Absolute counts")
axes[0].tick_params(axis="x", labelsize=9)

axes[1].pie(type_counts.values,
            labels=[TYPE_LABEL.get(t, str(t)) for t in type_counts.index],
            autopct="%1.1f%%",
            colors=[COLORS.get(t, "#999") for t in type_counts.index],
            startangle=90, wedgeprops=dict(edgecolor="white"))
axes[1].set_title("Proportion")
plt.tight_layout()
plt.savefig(OUTDIR / "01_type_distribution.png", dpi=150, bbox_inches="tight")
plt.show()
"""))

cells.append(md("""\
### Key finding
*(Fill in after running — e.g.:)*
> - **~XX%** of detections are type 0 (vegetation fires) — dominated by Feb–Apr agricultural burning.
> - **~XX%** are type 2 ("other static land") — these are our industrial candidates.
> - The type-2 count is surprisingly high / low given the density of industrial sites in this belt.
"""))

# ── 2. Spatial ────────────────────────────────────────────────────────────────
cells.append(md("""---
## 2 · Spatial Distribution of Detections

Two views:
- **Matplotlib PNG** — static, good for reports
- **Folium HTML** — interactive, use the layer toggle to show/hide types
"""))

cells.append(code("""\
fig, ax = plt.subplots(figsize=(11, 9))
fig.patch.set_facecolor("#1a1a2e"); ax.set_facecolor("#16213e")

for t in sorted(df["type"].unique()):
    sub = df[df["type"] == t]
    ax.scatter(sub["longitude"], sub["latitude"],
               s=4, alpha=0.35, linewidths=0,
               color=COLORS.get(t, "#aaa"),
               label=f"{TYPE_LABEL.get(t, t)}  (n={len(sub):,})",
               zorder=t + 2)

cities = {"Dhanbad":(86.43,23.80),"Bokaro":(85.96,23.67),"Jamshedpur":(86.20,22.80),
          "Rourkela":(84.89,22.25),"Durgapur":(87.32,23.48),"Jharia":(86.41,23.74)}
for city, (lon, lat) in cities.items():
    ax.annotate(city, xy=(lon, lat), xytext=(3,3), textcoords="offset points",
                color="white", fontsize=8.5, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", fc="#0f3460", ec="none", alpha=0.7))
    ax.plot(lon, lat, "w^", markersize=5, zorder=10)

ax.set_xlabel("Longitude (°E)", color="white"); ax.set_ylabel("Latitude (°N)", color="white")
ax.tick_params(colors="white"); ax.spines[:].set_color("#444")
ax.set_title("All Detections by Type — JH–OD–WB Belt", color="white", fontsize=13, fontweight="bold")
ax.legend(loc="lower right", fontsize=9, framealpha=0.4, facecolor="#0f3460", labelcolor="white")
ax.set_xlim(84.3, 88.0); ax.set_ylim(21.6, 24.5)
plt.tight_layout()
plt.savefig(OUTDIR / "02a_spatial_map.png", dpi=150, bbox_inches="tight",
            facecolor=fig.get_facecolor())
plt.show()
"""))

cells.append(code("""\
# Interactive folium map — run and open outputs/02b_spatial_map.html
m = folium.Map(location=[23.0, 86.2], zoom_start=8, tiles="CartoDB dark_matter")
folium.Rectangle(bounds=[[21.8,84.5],[24.3,87.8]], color="#ffeb3b",
                 weight=1.5, fill=False, tooltip="Study bounding box").add_to(m)

color_map = {0:"blue", 2:"red", 1:"orange", 3:"green"}
for t, grp in df.groupby("type"):
    fg = folium.FeatureGroup(name=TYPE_LABEL.get(t, str(t)), show=True)
    for _, row in grp.iterrows():
        folium.CircleMarker(
            [row["latitude"], row["longitude"]], radius=2,
            color=color_map.get(t,"gray"), fill=True, fill_opacity=0.5, weight=0,
            popup=folium.Popup(
                f"<b>Type:</b> {TYPE_LABEL.get(t,t)}<br>"
                f"<b>FRP:</b> {row['frp']:.1f} MW<br>"
                f"<b>Date:</b> {row['acq_date'].date()}", max_width=200)
        ).add_to(fg)
    fg.add_to(m)

for city, (lon, lat) in cities.items():
    folium.Marker([lat, lon], tooltip=city,
                  icon=folium.Icon(color="white", icon="industry", prefix="fa")).add_to(m)

folium.LayerControl().add_to(m)
out_html = OUTDIR / "02b_spatial_map.html"
m.save(str(out_html))
print(f"Saved interactive map → {out_html}")
IFrame(str(out_html), width=900, height=520)
"""))

cells.append(md("""\
### Spatial observations
*(Fill in after visual inspection)*
> - Type-2 hotspots cluster around **Dhanbad/Jharia** (coal field), **Bokaro Steel Plant**, **Jamshedpur** (TISCO).
> - Type-0 detections are diffuse across agricultural land, especially in the eastern (WB) portion.
> - Are there any type-2 clusters that don't match a known industrial site? → worth investigating.
"""))

# ── 3. FRP distributions ──────────────────────────────────────────────────────
cells.append(md("""---
## 3 · FRP and Brightness Temperature by Type

**Fire Radiative Power (FRP)** — energy output in megawatts.
Industrial sources (blast furnaces, coke ovens) typically have **higher, more stable FRP** than transient vegetation fires.

**bright_ti4** — channel I4 brightness temperature (VIIRS, ~4 μm). Related to fire intensity.
"""))

cells.append(code("""\
types_present = sorted(df["type"].unique())
palette = {t: COLORS.get(t, "#999") for t in types_present}

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("FRP & Brightness Temperature — by Type", fontsize=14, fontweight="bold")

# FRP log histogram
ax = axes[0,0]
for t in types_present:
    sub = df[(df["type"]==t) & (df["frp"]>0)]
    ax.hist(np.log10(sub["frp"]), bins=60, alpha=0.6,
            color=palette[t], label=TYPE_LABEL.get(t,t), density=True)
ax.set_xlabel("log₁₀(FRP) [MW]"); ax.set_ylabel("Density")
ax.set_title("FRP Distribution (log scale)"); ax.legend(fontsize=8)

# FRP boxplot
ax = axes[0,1]
bp = ax.boxplot([df[df["type"]==t]["frp"].clip(upper=500).values for t in types_present],
                patch_artist=True, medianprops=dict(color="white", linewidth=2))
for patch, t in zip(bp["boxes"], types_present):
    patch.set_facecolor(palette[t]); patch.set_alpha(0.75)
ax.set_xticklabels([f"Type {t}" for t in types_present])
ax.set_ylabel("FRP (MW, clipped 500)"); ax.set_title("FRP Boxplot")

# bright_ti4 histogram
ax = axes[1,0]
for t in types_present:
    ax.hist(df[df["type"]==t]["bright_ti4"], bins=60, alpha=0.6,
            color=palette[t], label=TYPE_LABEL.get(t,t), density=True)
ax.set_xlabel("Brightness Temp (K)"); ax.set_ylabel("Density")
ax.set_title("bright_ti4 Distribution"); ax.legend(fontsize=8)

# bright_ti4 boxplot
ax = axes[1,1]
bp = ax.boxplot([df[df["type"]==t]["bright_ti4"].clip(upper=450).values for t in types_present],
                patch_artist=True, medianprops=dict(color="white", linewidth=2))
for patch, t in zip(bp["boxes"], types_present):
    patch.set_facecolor(palette[t]); patch.set_alpha(0.75)
ax.set_xticklabels([f"Type {t}" for t in types_present])
ax.set_ylabel("bright_ti4 (K, clipped 450)"); ax.set_title("bright_ti4 Boxplot")

plt.tight_layout()
plt.savefig(OUTDIR / "03_frp_brightness_distributions.png", dpi=150, bbox_inches="tight")
plt.show()

print("FRP descriptive stats by type:")
display(df.groupby("type")["frp"].describe().round(2))
"""))

cells.append(md("""\
### Key finding
> - Type-2 sources show **higher median FRP** and a longer right tail — consistent with industrial heat emitters.
> - Type-0 vegetation fires cluster at lower FRP but have extreme outliers during intense burning events.
> - The `bright_ti4` distributions largely mirror FRP, as expected.
"""))

# ── 4. Day/Night ──────────────────────────────────────────────────────────────
cells.append(md("""---
## 4 · Day / Night Detection Split

Agricultural and wildland fires are predominantly **daytime** events (sunlight dries fuels, convection).
Industrial sources burn **24 hours a day** → expect near-equal day/night split for type-2.
"""))

cells.append(code("""\
dn = df.groupby(["type", "daynight"]).size().unstack(fill_value=0)
dn_pct = dn.div(dn.sum(axis=1), axis=0) * 100

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Day / Night Split by Fire Type", fontsize=14, fontweight="bold")

dn.plot(kind="bar", ax=axes[0], color={"D":"#FFC107","N":"#3F51B5"},
        edgecolor="white", width=0.6)
axes[0].set_title("Absolute"); axes[0].set_xlabel("")
axes[0].set_xticklabels([f"Type {t}" for t in dn.index], rotation=0)
axes[0].legend(["Day","Night"])

dn_pct.plot(kind="bar", stacked=True, ax=axes[1],
            color={"D":"#FFC107","N":"#3F51B5"}, edgecolor="white", width=0.6)
axes[1].set_title("Percentage"); axes[1].set_xlabel("")
axes[1].set_ylim(0, 110)
axes[1].set_xticklabels([f"Type {t}" for t in dn_pct.index], rotation=0)
axes[1].legend(["Day","Night"], loc="upper right")
for bar in axes[1].patches:
    h = bar.get_height()
    if h > 5:
        axes[1].text(bar.get_x()+bar.get_width()/2, bar.get_y()+h/2,
                     f"{h:.1f}%", ha="center", va="center",
                     fontsize=9, color="white", fontweight="bold")

plt.tight_layout()
plt.savefig(OUTDIR / "04_daynight_split.png", dpi=150, bbox_inches="tight")
plt.show()

print("\\nDay/Night % breakdown:")
display(dn_pct.round(1))
"""))

cells.append(md("""\
### Key finding
> - Type-2 detections have a **notably higher night fraction** (~XX%) vs type-0 (~XX%).
> - This day/night ratio (`daynight` == 'N' fraction) will be a useful feature for the classifier.
"""))

# ── 5. Persistence ────────────────────────────────────────────────────────────
cells.append(md("""---
## 5 · Persistence Analysis

**Hypothesis:** Industrial sources burn year-round → same lat/lon will appear many days.
Agricultural fires are transient → appear for 1–3 days, then never again.

We round lat/lon to a ~1 km grid and count distinct detection dates per cell.
"""))

cells.append(code("""\
df["lat_r"] = df["latitude"].round(2)
df["lon_r"] = df["longitude"].round(2)

persist = (
    df.groupby(["lat_r","lon_r"])
      .agg(n_dates=("acq_date","nunique"),
           n_detections=("acq_date","count"),
           type_mode=("type", lambda x: x.mode().iloc[0]),
           frp_mean=("frp","mean"), frp_max=("frp","max"),
           lat_mean=("latitude","mean"), lon_mean=("longitude","mean"))
      .reset_index()
      .sort_values("n_dates", ascending=False)
)
print(f"Unique grid cells : {len(persist):,}")
print(f"Max detection days: {persist['n_dates'].max()}")
print(f"Cells with ≥50 days: {(persist['n_dates']>=50).sum()}")
"""))

cells.append(code("""\
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Persistence — Detection Days per ~1 km Grid Cell", fontsize=14, fontweight="bold")

axes[0].hist(persist["n_dates"],
             bins=range(0, persist["n_dates"].max()+2),
             color="#7C4DFF", edgecolor="white", linewidth=0.3)
axes[0].set_yscale("log")
axes[0].set_xlabel("Distinct detection days"); axes[0].set_ylabel("Grid cells (log)")
axes[0].set_title("Persistence distribution")

for t in sorted(persist["type_mode"].unique()):
    sub = persist[persist["type_mode"]==t]
    axes[1].scatter(sub["n_dates"], sub["frp_mean"],
                    s=6, alpha=0.5, color=COLORS.get(t,"#aaa"),
                    label=TYPE_LABEL.get(t,t))
axes[1].set_xlabel("Persistent days"); axes[1].set_ylabel("Mean FRP (MW)")
axes[1].set_title("Persistence vs Mean FRP"); axes[1].legend(fontsize=8)

plt.tight_layout()
plt.savefig(OUTDIR / "05a_persistence_distribution.png", dpi=150, bbox_inches="tight")
plt.show()
"""))

cells.append(code("""\
top20 = persist.head(20).copy()
top20.index = range(1, 21)
display(top20[["lat_mean","lon_mean","n_dates","n_detections","type_mode","frp_mean","frp_max"]]
        .rename(columns={"lat_mean":"Lat","lon_mean":"Lon","n_dates":"Days detected",
                         "n_detections":"Total det.","type_mode":"Dom. type",
                         "frp_mean":"Mean FRP","frp_max":"Max FRP"})
        .round({"Mean FRP":1, "Max FRP":1}))
top20.to_csv(OUTDIR / "05b_top20_persistent.csv")
print("Saved → outputs/05b_top20_persistent.csv")
"""))

cells.append(code("""\
# Interactive map of top-20 persistent locations
m2 = folium.Map(location=[23.0, 86.2], zoom_start=8, tiles="CartoDB dark_matter")
HeatMap(df[["latitude","longitude"]].values.tolist(),
        radius=4, blur=3, min_opacity=0.2).add_to(m2)

for rank, row in top20.iterrows():
    folium.CircleMarker(
        location=[row["lat_mean"], row["lon_mean"]], radius=10,
        color="#FF5722", fill=True, fill_opacity=0.85, weight=2,
        popup=folium.Popup(
            f"<b>Rank #{rank}</b><br>"
            f"Lat {row['lat_mean']:.4f}, Lon {row['lon_mean']:.4f}<br>"
            f"Detection days: {row['n_dates']}<br>"
            f"Type: {TYPE_LABEL.get(row['type_mode'], row['type_mode'])}<br>"
            f"Mean FRP: {row['frp_mean']:.1f} MW | Max: {row['frp_max']:.1f} MW",
            max_width=250),
        tooltip=f"Rank #{rank} — {row['n_dates']} days"
    ).add_to(m2)

out_html2 = OUTDIR / "05c_persistence_map.html"
m2.save(str(out_html2))
print(f"Saved → {out_html2}")
IFrame(str(out_html2), width=900, height=500)
"""))

cells.append(md("""\
### Cross-referencing top-20 locations with known sites

| Rank | Lat | Lon | Likely site | Evidence |
|------|-----|-----|-------------|---------|
| 1 | … | … | Jharia Coalfield? | Type-2, year-round |
| 2 | … | … | Bokaro Steel? | … |
| … | | | | |

*(Complete manually after running — look up coordinates in Google Maps / OSM)*
"""))

# ── 6. Seasonal ───────────────────────────────────────────────────────────────
cells.append(md("""---
## 6 · Seasonal Time-Series

**Expected patterns:**
- **Type 0 (vegetation):** peak Feb–Apr (pre-monsoon agricultural burning), near-zero Jun–Sep (monsoon)
- **Type 2 (industrial):** relatively flat year-round; minor monsoon dip only from cloud cover obscuring satellite view
"""))

cells.append(code("""\
daily = (
    df.groupby(["acq_date", "type"])
      .size()
      .unstack(fill_value=0)
      .sort_index()
)
daily_roll = daily.rolling(7, center=True, min_periods=1).mean()

fig, axes = plt.subplots(3, 1, figsize=(15, 12), sharex=True)
fig.suptitle("FIRMS 2025 — Seasonal Pattern by Type (7-day rolling avg)",
             fontsize=14, fontweight="bold")

for ax, col in zip(axes, [0, 2, "all"]):
    if col == "all":
        ser = daily.sum(axis=1); ser_r = daily_roll.sum(axis=1)
        c = "#9C27B0"; label = "All types"
    else:
        ser = daily.get(col, pd.Series(0, index=daily.index))
        ser_r = daily_roll.get(col, pd.Series(0, index=daily.index))
        c = COLORS[col]; label = TYPE_LABEL[col]
    ax.fill_between(ser.index, ser.values, alpha=0.2, color=c)
    ax.plot(ser_r.index, ser_r.values, color=c, linewidth=2, label=f"{label} (7d avg)")
    ax.set_ylabel("Daily detections")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(axis="y", alpha=0.4)
    ax.axvspan(pd.Timestamp("2025-06-01"), pd.Timestamp("2025-09-30"),
               alpha=0.08, color="#2196F3")
    ax.axvline(pd.Timestamp("2025-06-01"), color="#2196F3", linestyle="--", lw=0.8, alpha=0.6)
    ax.axvline(pd.Timestamp("2025-09-30"), color="#2196F3", linestyle="--", lw=0.8, alpha=0.6)
    ax.text(pd.Timestamp("2025-07-15"), ax.get_ylim()[1]*0.85, "Monsoon",
            color="#2196F3", fontsize=8, ha="center")

axes[-1].set_xlabel("Date")
plt.tight_layout()
plt.savefig(OUTDIR / "06_seasonal_timeseries.png", dpi=150, bbox_inches="tight")
plt.show()
"""))

cells.append(code("""\
# Monthly summary table
monthly = df.groupby([df["acq_date"].dt.to_period("M"), "type"]).size().unstack(fill_value=0)
monthly.index = monthly.index.astype(str)
monthly.columns = [TYPE_LABEL.get(c, str(c)) for c in monthly.columns]
display(monthly)
"""))

cells.append(md("""\
### Seasonal findings
> - **Strong monsoon suppression** of type-0 detections Jun–Sep: from ~XXX/day → near zero.
> - **Type-2 shows X% lower monsoon counts** — likely cloud cover interference, not actual reduction.
> - Post-monsoon rebound (Oct–Dec) in type-0 corresponds to the winter crop residue burning season.
"""))

# ── 7. Summary ────────────────────────────────────────────────────────────────
cells.append(md("""---
## Summary of Key Findings

| Feature | Type 0 (vegetation) | Type 2 (industrial proxy) |
|---------|---------------------|--------------------------|
| Count | ~XX,XXX (XX%) | ~XX,XXX (XX%) |
| Spatial pattern | Diffuse across farmland | Clustered near industrial corridors |
| Median FRP | ~X MW | ~XX MW |
| Night fraction | ~XX% | ~XX% |
| Max persistence | X days/year | XXX days/year |
| Monsoon response | Near-zero | Modest dip |

### Features to engineer for the classifier
1. `n_detections_at_cell` — persistence count at rounded lat/lon
2. `night_fraction` — % of detections at night for that cell
3. `frp_mean`, `frp_std`, `frp_max` — per-cell FRP statistics  
4. `firms_type` — raw FIRMS type field (baseline feature)
5. Distance to nearest OSM industrial tag (to be fetched in next notebook)
6. Distance to nearest road / railway (accessibility proxy)
"""))

# ══════════════════════════════════════════════════════════════════════════════
nb.cells = cells
NB_PATH.parent.mkdir(parents=True, exist_ok=True)
with open(NB_PATH, "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print(f"Notebook written -> {NB_PATH}")
