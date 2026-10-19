# -*- coding: utf-8 -*-
"""
Industrial Thermal Source Classifier — Ops Dashboard
====================================================
NASA FIRMS × OpenStreetMap · JH–OD–WB Industrial Belt · 2025

Glassmorphic dark operations interface with spatial telemetry,
pydeck 3D persistence pillars, grouped spatial validation metrics,
and single-point inference.
"""

import streamlit as st
import pandas as pd
import numpy as np
import folium
from streamlit_folium import st_folium
import plotly.graph_objects as go
import pydeck as pdk
import joblib
from pathlib import Path

# ─── Configuration (Single Source of Truth) ──────────────────────────
ROOT = Path(__file__).resolve().parent.parent

FEATURES = [
    "dist_to_osm_km", "cell_n_dates", "cell_n_detections",
    "cell_frp_mean", "cell_frp_std", "cell_frp_max",
    "cell_night_frac", "cell_monthly_cv",
    "bright_ti4", "frp",
]

CLASS_MAP = {0: "vegetation_fire", 1: "industrial", 2: "other_persistent"}
CLASS_LABELS = {
    "industrial": "Industrial",
    "other_persistent": "Other Persistent",
    "vegetation_fire": "Vegetation Fire",
}

# Design system class colours
COLORS = {
    "industrial":       "#46D6C8",  # Teal
    "other_persistent": "#FFC46B",  # Amber
    "vegetation_fire":  "#FF7F3B",  # Orange
}

PYDECK_COLORS = {
    "industrial":       [70, 214, 200, 220],
    "other_persistent": [255, 196, 107, 220],
    "vegetation_fire":  [255, 127, 59, 220],
}

PRESETS = {
    "Industrial": {
        "dist_to_osm_km": 0.5,
        "cell_n_dates": 250.0,
        "cell_n_detections": 1000.0,
        "cell_frp_mean": 2.5,
        "cell_frp_std": 1.5,
        "cell_frp_max": 12.0,
        "cell_night_frac": 0.95,
        "cell_monthly_cv": 0.3,
        "bright_ti4": 330.0,
        "frp": 2.5,
    },
    "Vegetation": {
        "dist_to_osm_km": 15.0,
        "cell_n_dates": 3.0,
        "cell_n_detections": 4.0,
        "cell_frp_mean": 3.0,
        "cell_frp_std": 0.5,
        "cell_frp_max": 4.0,
        "cell_night_frac": 0.2,
        "cell_monthly_cv": 3.0,
        "bright_ti4": 320.0,
        "frp": 3.0,
    },
    "Other Persistent": {
        "dist_to_osm_km": 5.0,
        "cell_n_dates": 250.0,
        "cell_n_detections": 1000.0,
        "cell_frp_mean": 2.5,
        "cell_frp_std": 1.5,
        "cell_frp_max": 12.0,
        "cell_night_frac": 0.95,
        "cell_monthly_cv": 0.3,
        "bright_ti4": 330.0,
        "frp": 2.5,
    },
}

MAX_MAP_PTS = 2_000  # Subsample ceiling for interactive rendering


# ─── Cached Loaders ──────────────────────────────────────────────────
@st.cache_data(show_spinner="Loading and classifying satellite telemetry …")
def load_classified():
    """Load enriched FIRMS data, run HGB model, return df with predictions."""
    df = pd.read_csv(ROOT / "data" / "processed" / "firms_with_osm_features.csv")
    df["acq_date"] = pd.to_datetime(df["acq_date"])
    df["month"] = df["acq_date"].dt.month
    if "lat_r" not in df.columns:
        df["lat_r"] = df["latitude"].round(2)
        df["lon_r"] = df["longitude"].round(2)
    mdl = joblib.load(ROOT / "outputs" / "06_hist_gb_model.pkl")
    X = df[FEATURES].fillna(0)
    df["predicted_class"] = [CLASS_MAP[p] for p in mdl.predict(X)]
    return df


@st.cache_data
def load_top20():
    return pd.read_csv(ROOT / "outputs" / "05b_top20_persistent.csv", index_col=0)


@st.cache_data
def load_summary():
    return pd.read_csv(ROOT / "outputs" / "07_summary.csv")


@st.cache_resource
def get_model():
    return joblib.load(ROOT / "outputs" / "06_hist_gb_model.pkl")


# ─── Page Setup & Glassmorphic Design System ─────────────────────────
st.set_page_config(
    page_title="Industrial Thermal Source Classifier",
    page_icon="🛰️",
    layout="wide"
)

# Inject Google Fonts & Glassmorphic CSS
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Exo+2:wght@400;500;600;700;800&family=Outfit:wght@300;400;500;600;700&family=Orbitron:wght@500;600;700;800;900&display=swap');

/* Base Styles */
html, body, [class*="css"], [class*="st-"] {
    font-family: 'Outfit', -apple-system, BlinkMacSystemFont, sans-serif;
    color: #FFFFFF;
}

.stApp {
    background-color: #04070A !important;
}

h1, h2, h3, h4, h5, h6 {
    font-family: 'Exo 2', sans-serif !important;
    letter-spacing: 0.5px;
    color: #FFFFFF !important;
}

.orbitron-num {
    font-family: 'Orbitron', monospace !important;
    font-weight: 700;
}

/* Hide Streamlit default chrome */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
.stDeployButton {display: none;}
header {background: transparent !important;}

/* Glassmorphism Containers */
.glass-panel {
    background: rgba(255, 255, 255, 0.04);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 18px;
    padding: 18px 22px;
    box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.45);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
}

.kpi-card {
    background: rgba(255, 255, 255, 0.04);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 18px;
    padding: 16px 20px;
    box-shadow: 0 8px 28px 0 rgba(0, 0, 0, 0.4);
    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);
    transition: transform 0.2s ease, border-color 0.2s ease;
}
.kpi-card:hover {
    transform: translateY(-2px);
    border-color: rgba(255, 255, 255, 0.16);
}

.top5-item {
    background: rgba(255, 255, 255, 0.03);
    border: 1px solid rgba(255, 255, 255, 0.06);
    border-radius: 14px;
    padding: 12px 14px;
    margin-bottom: 10px;
    transition: background 0.2s ease, border-color 0.2s ease;
}
.top5-item:hover {
    background: rgba(255, 255, 255, 0.06);
    border-color: rgba(255, 255, 255, 0.14);
}

/* Status Badges */
.badge-industrial {
    background: rgba(70, 214, 200, 0.14);
    color: #46D6C8;
    border: 1px solid rgba(70, 214, 200, 0.35);
    padding: 3px 10px;
    border-radius: 12px;
    font-size: 11px;
    font-weight: 600;
    font-family: 'Exo 2', sans-serif;
    letter-spacing: 0.5px;
    text-transform: uppercase;
}
.badge-other {
    background: rgba(255, 196, 107, 0.14);
    color: #FFC46B;
    border: 1px solid rgba(255, 196, 107, 0.35);
    padding: 3px 10px;
    border-radius: 12px;
    font-size: 11px;
    font-weight: 600;
    font-family: 'Exo 2', sans-serif;
    letter-spacing: 0.5px;
    text-transform: uppercase;
}
.badge-veg {
    background: rgba(255, 127, 59, 0.14);
    color: #FF7F3B;
    border: 1px solid rgba(255, 127, 59, 0.35);
    padding: 3px 10px;
    border-radius: 12px;
    font-size: 11px;
    font-weight: 600;
    font-family: 'Exo 2', sans-serif;
    letter-spacing: 0.5px;
    text-transform: uppercase;
}
</style>
""", unsafe_allow_html=True)

df = load_classified()
model = get_model()
summary = load_summary()

# ─── 1. Header Bar ───────────────────────────────────────────────────
n_detections_str = f"{len(df):,}"
st.markdown(f"""
<div class="glass-panel" style="margin-bottom: 22px; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 14px;">
    <div>
        <div style="display: flex; align-items: center; gap: 12px;">
            <span style="font-size: 26px;">🛰️</span>
            <span style="margin: 0; font-size: 24px; font-weight: 800; color: #FFFFFF; font-family: 'Exo 2', sans-serif; letter-spacing: 0.5px;">
                INDUSTRIAL THERMAL SOURCE CLASSIFIER
            </span>
        </div>
        <div style="margin: 4px 0 0 38px; color: #94A3B8; font-size: 13px;">
            NASA FIRMS + OpenStreetMap &nbsp;|&nbsp; Jharkhand–Odisha–West Bengal &nbsp;|&nbsp; 2025
        </div>
    </div>
    <div style="display: flex; gap: 10px; align-items: center; flex-wrap: wrap;">
        <span style="background: rgba(70, 214, 200, 0.12); color: #46D6C8; border: 1px solid rgba(70, 214, 200, 0.35); padding: 5px 13px; border-radius: 20px; font-size: 11px; font-weight: 700; font-family: 'Orbitron', monospace; letter-spacing: 0.5px;">
            {n_detections_str} DETECTIONS
        </span>
        <span style="background: rgba(255, 196, 107, 0.12); color: #FFC46B; border: 1px solid rgba(255, 196, 107, 0.35); padding: 5px 13px; border-radius: 20px; font-size: 11px; font-weight: 700; font-family: 'Orbitron', monospace; letter-spacing: 0.5px;">
            VIIRS 375 m
        </span>
        <span style="background: rgba(255, 255, 255, 0.06); color: #E2E8F0; border: 1px solid rgba(255, 255, 255, 0.12); padding: 5px 13px; border-radius: 20px; font-size: 11px; font-weight: 600; font-family: 'Exo 2', sans-serif;">
            JH–OD–WB BELT
        </span>
    </div>
</div>
""", unsafe_allow_html=True)

# ─── Sidebar Filters ─────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🎛️ Telemetry Filters")
    cls_sel = st.multiselect("Source Class", list(COLORS), default=list(COLORS), format_func=lambda c: CLASS_LABELS.get(c, c))
    month_range = st.slider("Acquisition Month", 1, 12, (1, 12))
    dn_sel = st.multiselect("Day / Night Pass", ["D", "N"], default=["D", "N"], format_func=lambda x: "Day Pass (D)" if x == "D" else "Night Pass (N)")
    all_confs = sorted(df["confidence"].dropna().unique().tolist())
    conf_sel = st.multiselect("Detection Confidence", all_confs, default=all_confs)
    st.divider()
    st.caption("Filters update the **Overview**, **3D View**, and **Summary** maps in real time.")

mask = (
    df["predicted_class"].isin(cls_sel)
    & df["month"].between(*month_range)
    & df["daynight"].isin(dn_sel)
    & df["confidence"].isin(conf_sel)
)
dff = df[mask]

# ─── Main Tabs ───────────────────────────────────────────────────────
tab_overview, tab_3d, tab_summary, tab_eval, tab_predict, tab_download = st.tabs(
    ["🛰️ Overview", "🌐 3D View", "📊 Summary", "🤖 Evaluation", "🔍 Predict", "📥 Download"]
)


# ═════════════════════════════════════════════════════════════════════
#  TAB 1 — OVERVIEW (GLASS OPS DASHBOARD)
# ═════════════════════════════════════════════════════════════════════
with tab_overview:
    counts = df["predicted_class"].value_counts()
    n_total = len(df)

    ind_count = counts.get("industrial", 0)
    other_count = counts.get("other_persistent", 0)
    veg_count = counts.get("vegetation_fire", 0)

    ind_pct = (ind_count / n_total) * 100
    other_pct = (other_count / n_total) * 100
    veg_pct = (veg_count / n_total) * 100

    # Dynamic metrics from outputs/07_summary.csv
    try:
        hgb_grouped = summary.loc[
            (summary["experiment"] == "grouped_cv") & (summary["model"] == "HGB"), "macro_f1"
        ].values[0]
        hgb_ablation = summary.loc[
            (summary["experiment"] == "grouped_cv_ablation") & (summary["model"] == "HGB"), "macro_f1"
        ].values[0]
    except Exception:
        hgb_grouped = 0.8626
        hgb_ablation = 0.6541

    # Row of 5 KPI Glass Cards
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        st.markdown(f"""
        <div class="kpi-card" style="border-top: 3px solid #46D6C8;">
            <div style="color: #94A3B8; font-size: 11px; text-transform: uppercase; font-weight: 700; letter-spacing: 0.5px;">INDUSTRIAL</div>
            <div class="orbitron-num" style="color: #46D6C8; font-size: 24px; margin: 6px 0;">{ind_count:,}</div>
            <div style="color: #94A3B8; font-size: 12px;">{ind_pct:.1f}% of total</div>
        </div>
        """, unsafe_allow_html=True)

    with k2:
        st.markdown(f"""
        <div class="kpi-card" style="border-top: 3px solid #FFC46B;">
            <div style="color: #94A3B8; font-size: 11px; text-transform: uppercase; font-weight: 700; letter-spacing: 0.5px;">OTHER PERSISTENT</div>
            <div class="orbitron-num" style="color: #FFC46B; font-size: 24px; margin: 6px 0;">{other_count:,}</div>
            <div style="color: #94A3B8; font-size: 12px;">{other_pct:.1f}% of total</div>
        </div>
        """, unsafe_allow_html=True)

    with k3:
        st.markdown(f"""
        <div class="kpi-card" style="border-top: 3px solid #FF7F3B;">
            <div style="color: #94A3B8; font-size: 11px; text-transform: uppercase; font-weight: 700; letter-spacing: 0.5px;">VEGETATION FIRE</div>
            <div class="orbitron-num" style="color: #FF7F3B; font-size: 24px; margin: 6px 0;">{veg_count:,}</div>
            <div style="color: #94A3B8; font-size: 12px;">{veg_pct:.1f}% of total</div>
        </div>
        """, unsafe_allow_html=True)

    with k4:
        st.markdown(f"""
        <div class="kpi-card" style="border-top: 3px solid #46D6C8;">
            <div style="color: #94A3B8; font-size: 11px; text-transform: uppercase; font-weight: 700; letter-spacing: 0.5px;">GROUPED-CV F1</div>
            <div class="orbitron-num" style="color: #46D6C8; font-size: 24px; margin: 6px 0;">{hgb_grouped:.2f}</div>
            <div style="color: #94A3B8; font-size: 12px;">HGB 5-fold (0.1°)</div>
        </div>
        """, unsafe_allow_html=True)

    with k5:
        st.markdown(f"""
        <div class="kpi-card" style="border-top: 3px solid rgba(255,255,255,0.4);">
            <div style="color: #94A3B8; font-size: 11px; text-transform: uppercase; font-weight: 700; letter-spacing: 0.5px;">ABLATION F1</div>
            <div class="orbitron-num" style="color: #E2E8F0; font-size: 24px; margin: 6px 0;">{hgb_ablation:.2f}</div>
            <div style="color: #FF7F3B; font-size: 12px;">-0.21 drop w/o OSM</div>
        </div>
        """, unsafe_allow_html=True)

    st.write("")

    # Map (left) + Top 5 Persistent Locations (right)
    col_map, col_top5 = st.columns([7, 3])

    with col_map:
        n_show = min(len(dff), MAX_MAP_PTS)
        st.markdown(f"""
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
            <span style="font-family: 'Exo 2', sans-serif; font-size: 16px; font-weight: 600;">Active Detection Footprint</span>
            <span style="color: #94A3B8; font-size: 12px;">Showing <b>{n_show:,}</b> of <b>{len(dff):,}</b> filtered ({len(dff)/n_total*100:.1f}%)</span>
        </div>
        """, unsafe_allow_html=True)

        sample = dff.sample(n_show, random_state=42) if len(dff) > MAX_MAP_PTS else dff

        if len(sample) > 0:
            ctr = [sample["latitude"].mean(), sample["longitude"].mean()]
        else:
            ctr = [23.0, 86.5]

        # Dark Gray basemap default (Esri World Dark Gray)
        m = folium.Map(
            location=ctr,
            zoom_start=7,
            tiles="https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}",
            attr="Esri",
            name="Esri Dark Gray"
        )
        # Toggleable Satellite Layer
        folium.TileLayer(
            tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
            attr="Esri",
            name="Esri Satellite",
        ).add_to(m)

        for _, r in sample.iterrows():
            c = COLORS.get(r["predicted_class"], "#999")
            folium.CircleMarker(
                location=[r["latitude"], r["longitude"]],
                radius=3,
                color=c,
                fill=True,
                fill_color=c,
                fill_opacity=0.75,
                weight=1,
                popup=(
                    f"<b>{CLASS_LABELS.get(r['predicted_class'], r['predicted_class'])}</b><br>"
                    f"FRP: {r['frp']:.1f} MW<br>"
                    f"Date: {r['acq_date'].date()}<br>"
                    f"Day/Night: {r['daynight']}<br>"
                    f"Dist to OSM: {r['dist_to_osm_km']:.2f} km<br>"
                    f"Confidence: {r['confidence']}"
                ),
            ).add_to(m)

        if len(sample) > 0:
            m.fit_bounds([
                [sample["latitude"].min(), sample["longitude"].min()],
                [sample["latitude"].max(), sample["longitude"].max()],
            ])

        folium.LayerControl(collapsed=True).add_to(m)

        # Glass Legend Overlay
        m.get_root().html.add_child(folium.Element(
            '<div style="position:fixed;bottom:25px;left:25px;z-index:9999;'
            'background:rgba(4,7,10,0.90);padding:12px 16px;border-radius:12px;'
            'border:1px solid rgba(255,255,255,0.14);font-size:12px;color:#FFFFFF;line-height:1.6;'
            'box-shadow:0 8px 32px rgba(0,0,0,0.7);backdrop-filter:blur(8px);">'
            '<b style="color:#FFFFFF;font-family:sans-serif;letter-spacing:0.5px;">PREDICTED CLASS</b><br>'
            '<span style="color:#46D6C8;">●</span> Industrial<br>'
            '<span style="color:#FFC46B;">●</span> Other Persistent<br>'
            '<span style="color:#FF7F3B;">●</span> Vegetation Fire</div>'
        ))

        st_folium(m, width=None, height=650, returned_objects=[], key="overview_map")

    with col_top5:
        st.markdown("""
        <div style="font-family: 'Exo 2', sans-serif; font-size: 16px; font-weight: 600; margin-bottom: 8px;">
            Top 5 Persistent Sites
        </div>
        """, unsafe_allow_html=True)

        top20_df = load_top20()
        top5 = top20_df.head(5)
        lat_c = "Lat" if "Lat" in top20_df.columns else "lat_mean"
        lon_c = "Lon" if "Lon" in top20_df.columns else "lon_mean"

        for rank, row in top5.iterrows():
            days_n = int(row.get("Detection days", 0))
            dist_v = float(row.get("dist_to_osm_km", 0.0))
            name_raw = row.get("nearest_osm_name")
            facility_name = str(name_raw) if (pd.notna(name_raw) and str(name_raw).strip() != "") else "Unnamed facility"

            dom_type = row.get("Dominant type", 2)
            if dom_type == 0:
                badge_html = '<span class="badge-veg">Vegetation</span>'
            elif dist_v <= 2.0:
                badge_html = '<span class="badge-industrial">Industrial</span>'
            else:
                badge_html = '<span class="badge-other">Other Persistent</span>'

            st.markdown(f"""
            <div class="top5-item">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px;">
                    <span style="font-weight: 700; font-size: 13px; color: #E2E8F0; font-family: 'Exo 2', sans-serif;">#{rank} · {row[lat_c]:.3f}°N, {row[lon_c]:.3f}°E</span>
                    {badge_html}
                </div>
                <div style="font-size: 12px; color: #94A3B8; margin-bottom: 4px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;">
                    🏭 {facility_name}
                </div>
                <div style="display: flex; justify-content: space-between; font-size: 12px;">
                    <span style="color: #46D6C8; font-weight: 600;">{days_n} detection days</span>
                    <span style="color: #94A3B8;">{dist_v:.2f} km to OSM</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

        st.caption("Ranked by distinct detection dates across 2025. Full 20 sites available in Summary tab.")


# ═════════════════════════════════════════════════════════════════════
#  TAB 2 — 3D VIEW (PYDECK PERSISTENCE PILLARS)
# ═════════════════════════════════════════════════════════════════════
with tab_3d:
    st.subheader("3D Cell Persistence Map")

    col_3d_title, col_3d_tile = st.columns([3, 1])
    with col_3d_title:
        st.caption("Column height = number of days with detections in 2025")
        st.markdown("""
        <div style="display: flex; gap: 20px; align-items: center; margin-bottom: 8px; font-size: 13px;">
            <span style="color: #94A3B8; font-weight: 600;">Dominant Class:</span>
            <span><span style="color:#46D6C8;">●</span> Industrial</span>
            <span><span style="color:#FFC46B;">●</span> Other Persistent</span>
            <span><span style="color:#FF7F3B;">●</span> Vegetation Fire</span>
        </div>
        """, unsafe_allow_html=True)
    with col_3d_tile:
        basemap_choice = st.selectbox(
            "Basemap Style",
            ["Esri Dark Gray", "Esri Satellite"],
            index=0,
            label_visibility="collapsed",
        )

    if len(dff) == 0:
        st.warning("No detections match the current filter selection.")
    else:
        # Fast aggregation into 0.01 degree cells (~1.1 km)
        class_counts = (
            dff.groupby(["lat_r", "lon_r", "predicted_class"])
            .size()
            .reset_index(name="count")
        )
        dom_class = class_counts.sort_values("count", ascending=False).drop_duplicates(["lat_r", "lon_r"])

        cell_stats = (
            dff.groupby(["lat_r", "lon_r"])
            .agg(
                lat=("latitude", "mean"),
                lon=("longitude", "mean"),
                days_detected=("cell_n_dates", "first"),
                mean_frp=("frp", "mean"),
                dist_to_osm=("dist_to_osm_km", "first"),
            )
            .reset_index()
        )

        df_3d = pd.merge(
            cell_stats,
            dom_class[["lat_r", "lon_r", "predicted_class"]],
            on=["lat_r", "lon_r"],
        )

        # Style columns for Pydeck
        df_3d["color"] = df_3d["predicted_class"].map(PYDECK_COLORS)
        df_3d["class_label"] = df_3d["predicted_class"].map(CLASS_LABELS)
        df_3d["lat_str"] = df_3d["lat"].round(4).astype(str)
        df_3d["lon_str"] = df_3d["lon"].round(4).astype(str)
        df_3d["mean_frp_str"] = df_3d["mean_frp"].round(1).astype(str)
        df_3d["dist_osm_str"] = df_3d["dist_to_osm"].round(2).astype(str)

        st.markdown(
            f"Aggregated into **{len(df_3d):,}** spatial cells (0.01° grid, ~1.1 km resolution). "
            f"Rotate with `Ctrl + Drag` or right-click to view 3D column perspective."
        )

        tile_url = (
            "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}"
            if basemap_choice == "Esri Dark Gray"
            else "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
        )

        tile_layer = pdk.Layer(
            "TileLayer",
            data=tile_url,
            min_zoom=0,
            max_zoom=19,
            tile_size=256,
        )

        column_layer = pdk.Layer(
            "ColumnLayer",
            data=df_3d,
            get_position=["lon", "lat"],
            get_elevation="days_detected",
            elevation_scale=80,
            radius=450,
            get_fill_color="color",
            pickable=True,
            auto_highlight=True,
            extruded=True,
        )

        center_lat = float(df_3d["lat"].mean())
        center_lon = float(df_3d["lon"].mean())

        view_state = pdk.ViewState(
            latitude=center_lat,
            longitude=center_lon,
            zoom=7.5,
            pitch=50,
            bearing=15,
        )

        deck = pdk.Deck(
            layers=[tile_layer, column_layer],
            initial_view_state=view_state,
            map_style=None,
            tooltip={
                "html": """
                <div style="font-family: sans-serif; line-height: 1.5;">
                    <b style="font-size: 14px; color: #46D6C8;">{class_label}</b><br/>
                    <b>Location:</b> {lat_str}°N, {lon_str}°E<br/>
                    <b>Days Detected:</b> {days_detected}<br/>
                    <b>Mean FRP:</b> {mean_frp_str} MW<br/>
                    <b>Dist to OSM:</b> {dist_osm_str} km
                </div>
                """,
                "style": {
                    "backgroundColor": "rgba(4, 7, 10, 0.95)",
                    "color": "#FFFFFF",
                    "fontSize": "12px",
                    "padding": "12px 16px",
                    "borderRadius": "10px",
                    "border": "1px solid rgba(255, 255, 255, 0.14)",
                    "boxShadow": "0 8px 32px rgba(0, 0, 0, 0.7)",
                },
            },
        )

        st.pydeck_chart(deck, width="stretch", height=650)


# ═════════════════════════════════════════════════════════════════════
#  TAB 3 — DATA SUMMARY
# ═════════════════════════════════════════════════════════════════════
with tab_summary:
    st.subheader("Source Classification Breakdown")

    sum_col1, sum_col2 = st.columns([1, 1])

    with sum_col1:
        # Plotly Donut Chart with glassmorphic dark background
        counts_summary = df["predicted_class"].value_counts()
        fig_donut = go.Figure(
            data=[
                go.Pie(
                    labels=[CLASS_LABELS.get(c, c) for c in counts_summary.index],
                    values=counts_summary.values,
                    hole=0.6,
                    marker=dict(colors=[COLORS[c] for c in counts_summary.index]),
                    textinfo="label+percent",
                    hoverinfo="label+value+percent",
                    textfont=dict(size=13, color="#FFFFFF", family="Outfit"),
                )
            ]
        )
        fig_donut.update_layout(
            showlegend=True,
            legend=dict(orientation="h", yanchor="bottom", y=-0.15, xanchor="center", x=0.5, font=dict(color="#E2E8F0")),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#E2E8F0", family="Outfit"),
            margin=dict(t=10, b=10, l=10, r=10),
            height=360,
        )
        st.plotly_chart(fig_donut, width="stretch")

    with sum_col2:
        st.markdown("#### Class Share Analysis")
        for cls_name, color_hex in COLORS.items():
            cnt = counts.get(cls_name, 0)
            pct = (cnt / n_total) * 100
            st.markdown(f"""
            <div style="background: rgba(255,255,255,0.03); border-left: 4px solid {color_hex}; padding: 10px 16px; border-radius: 8px; margin-bottom: 10px;">
                <div style="display: flex; justify-content: space-between; align-items: center;">
                    <span style="font-weight: 600; color: #FFFFFF;">{CLASS_LABELS[cls_name]}</span>
                    <span class="orbitron-num" style="color: {color_hex}; font-size: 18px;">{cnt:,}</span>
                </div>
                <div style="color: #94A3B8; font-size: 12px; margin-top: 2px;">{pct:.2f}% of regional detections</div>
            </div>
            """, unsafe_allow_html=True)

    st.divider()
    st.subheader("Top 20 Most Persistent Industrial & Static Locations")
    st.caption("Ranked by distinct acquisition dates across 2025.")

    top20_full = load_top20()
    show_cols = [
        c for c in [
            "Lat", "Lon", "Detection days", "Total detections",
            "Dominant type", "Mean FRP", "Max FRP",
            "dist_to_osm_km", "nearest_osm_name", "nearest_osm_tag",
        ]
        if c in top20_full.columns
    ]

    t20_c1, t20_c2 = st.columns([3, 2])

    with t20_c1:
        st.dataframe(
            top20_full[show_cols],
            column_config={
                "Lat": st.column_config.NumberColumn(format="%.4f"),
                "Lon": st.column_config.NumberColumn(format="%.4f"),
                "Mean FRP": st.column_config.NumberColumn(format="%.1f MW"),
                "Max FRP": st.column_config.NumberColumn(format="%.1f MW"),
                "dist_to_osm_km": st.column_config.NumberColumn(format="%.3f km", label="Dist to OSM"),
                "Detection days": st.column_config.NumberColumn(format="%d"),
                "Total detections": st.column_config.NumberColumn(format="%d"),
            },
            width="stretch",
            height=430,
        )

    with t20_c2:
        st.markdown("**Top 20 Sites Spatial Cluster Map**")
        lat_col = "Lat" if "Lat" in top20_full.columns else "lat_mean"
        lon_col = "Lon" if "Lon" in top20_full.columns else "lon_mean"

        m_top20 = folium.Map(
            location=[top20_full[lat_col].mean(), top20_full[lon_col].mean()],
            zoom_start=8,
            tiles="https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}",
            attr="Esri",
            name="Esri Dark Gray"
        )
        folium.TileLayer(
            tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
            attr="Esri",
            name="Esri Satellite",
        ).add_to(m_top20)

        for rank_num, row in top20_full.iterrows():
            dtype_val = row.get("Dominant type", 2)
            dist_val = float(row.get("dist_to_osm_km", 0.0))
            if dtype_val == 0:
                c_mk = COLORS["vegetation_fire"]
                tname = "Vegetation Fire"
            elif dist_val <= 2.0:
                c_mk = COLORS["industrial"]
                tname = "Industrial"
            else:
                c_mk = COLORS["other_persistent"]
                tname = "Other Persistent"

            folium.CircleMarker(
                location=[row[lat_col], row[lon_col]],
                radius=7,
                color=c_mk,
                fill=True,
                fill_color=c_mk,
                fill_opacity=0.85,
                weight=2,
                popup=folium.Popup(
                    f"<b>Rank #{rank_num} — {tname}</b><br>"
                    f"Lat: {row[lat_col]:.4f}, Lon: {row[lon_col]:.4f}<br>"
                    f"Detection days: {row.get('Detection days', 'N/A')}<br>"
                    f"Mean FRP: {row.get('Mean FRP', 'N/A')} MW<br>"
                    f"Dist to OSM: {dist_val:.2f} km<br>"
                    f"Nearest OSM: {row.get('nearest_osm_name', 'N/A')}",
                    max_width=250,
                ),
                tooltip=f"Rank #{rank_num}: {tname} ({row.get('Detection days', '')} days)",
            ).add_to(m_top20)

        m_top20.fit_bounds([
            [top20_full[lat_col].min(), top20_full[lon_col].min()],
            [top20_full[lat_col].max(), top20_full[lon_col].max()],
        ])
        folium.LayerControl(collapsed=True).add_to(m_top20)
        st_folium(m_top20, width=None, height=400, returned_objects=[], key="map_top20_summary")


# ═════════════════════════════════════════════════════════════════════
#  TAB 4 — MODEL EVALUATION
# ═════════════════════════════════════════════════════════════════════
with tab_eval:
    st.subheader("Model Evaluation & Spatial Cross-Validation")

    # Dynamic metrics read from outputs/07_summary.csv
    try:
        hgb_grouped = summary.loc[
            (summary["experiment"] == "grouped_cv") & (summary["model"] == "HGB"), "macro_f1"
        ].values[0]
        hgb_ablation = summary.loc[
            (summary["experiment"] == "grouped_cv_ablation") & (summary["model"] == "HGB"), "macro_f1"
        ].values[0]
        f1_gap = hgb_grouped - hgb_ablation
    except Exception:
        hgb_grouped = 0.8626
        hgb_ablation = 0.6541
        f1_gap = 0.2085

    ev_c1, ev_c2, ev_c3 = st.columns(3)
    with ev_c1:
        st.markdown(f"""
        <div class="kpi-card" style="border-top: 3px solid #46D6C8;">
            <div style="color: #94A3B8; font-size: 11px; text-transform: uppercase; font-weight: 700;">GROUPED-CV MACRO F1 (HGB)</div>
            <div class="orbitron-num" style="color: #46D6C8; font-size: 26px; margin: 6px 0;">{hgb_grouped:.2f}</div>
            <div style="color: #94A3B8; font-size: 12px;">5-fold GroupKFold on 0.1° spatial blocks</div>
        </div>
        """, unsafe_allow_html=True)
    with ev_c2:
        st.markdown(f"""
        <div class="kpi-card" style="border-top: 3px solid #FF7F3B;">
            <div style="color: #94A3B8; font-size: 11px; text-transform: uppercase; font-weight: 700;">ABLATION MACRO F1</div>
            <div class="orbitron-num" style="color: #E2E8F0; font-size: 26px; margin: 6px 0;">{hgb_ablation:.2f}</div>
            <div style="color: #FF7F3B; font-size: 12px;">-{f1_gap:.2f} drop without dist_to_osm_km</div>
        </div>
        """, unsafe_allow_html=True)
    with ev_c3:
        st.markdown("""
        <div class="kpi-card" style="border-top: 3px solid #FFC46B;">
            <div style="color: #94A3B8; font-size: 11px; text-transform: uppercase; font-weight: 700;">OTHER PERSISTENT F1 IMPACT</div>
            <div class="orbitron-num" style="color: #FFC46B; font-size: 26px; margin: 6px 0;">0.27</div>
            <div style="color: #FF7F3B; font-size: 12px;">-0.53 drop without distance feature</div>
        </div>
        """, unsafe_allow_html=True)

    st.write("")

    # EXACT METHODOLOGY WARNING (Preserved verbatim)
    st.warning(
        "**Label methodology:**  Labels are **rule-based**, not independent ground truth.  \n"
        "• A detection is labelled *industrial* if NASA FIRMS `type == 2` **AND** it falls "
        "within **2.0 km** of the nearest OSM industrial / quarry / power-plant feature.  \n"
        "• OSM geometries are represented as **centroids** (fetched via Overpass `out center;`), "
        "so the distance is approximate.  \n"
        "• These metrics measure *whether the model reproduces the labelling logic from raw "
        "satellite signal*, not detection accuracy against verified ground-truth industrial sites."
    )

    in_tab_cv, in_tab_abl, in_tab_cm = st.tabs(["📊 Grouped CV", "🔬 Ablation", "🔲 Confusion Matrices"])

    with in_tab_cv:
        st.markdown("#### Grouped Spatial Cross-Validation (5-Fold, 0.1° Blocks)")
        st.caption("GroupKFold prevents spatial autocorrelation leakage across training and validation splits.")
        cv_rows = summary[summary["experiment"].isin(["grouped_cv", "grouped_cv_ablation"])]
        display_cols = [
            c for c in ["experiment", "model", "features",
                         "veg_f1", "ind_f1", "other_f1", "macro_f1", "note"]
            if c in cv_rows.columns
        ]
        st.dataframe(cv_rows[display_cols], width="stretch", hide_index=True)

    with in_tab_abl:
        st.markdown("#### Feature Ablation Analysis (Full vs. Dropping dist_to_osm_km)")
        abl_path = ROOT / "outputs" / "07_grouped_cv_comparison.png"
        if abl_path.exists():
            st.image(str(abl_path), width="stretch")
        st.caption("Removing distance causes a severe drop in the `other_persistent` class, confirming circular dependency on distance.")

    with in_tab_cm:
        st.markdown("#### Original Confusion Matrices & Permutation Importance")
        eval_path = ROOT / "outputs" / "06_model_evaluation.png"
        if eval_path.exists():
            st.image(
                str(eval_path),
                width="stretch",
                caption=(
                    "⚠ These plots are from the original random 80/20 split "
                    "(macro-F1 ≈ 0.96).  The grouped spatial CV table above "
                    "gives more honest estimates (macro-F1 ≈ 0.86)."
                ),
            )


# ═════════════════════════════════════════════════════════════════════
#  TAB 5 — SINGLE-POINT PREDICTION
# ═════════════════════════════════════════════════════════════════════
with tab_predict:
    st.subheader("🔍 Classify a Single Telemetry Detection")
    st.caption("Choose a preset scenario below or manually calibrate parameters, then evaluate.")

    # Initialize session state with default preset if needed
    for feat, val in PRESETS["Industrial"].items():
        if f"pred_{feat}" not in st.session_state:
            st.session_state[f"pred_{feat}"] = val

    # Preset Buttons
    col_p1, col_p2, col_p3 = st.columns(3)
    if col_p1.button("🏭 Industrial Example", width="stretch"):
        for k, v in PRESETS["Industrial"].items():
            st.session_state[f"pred_{k}"] = v
        st.rerun()

    if col_p2.button("🌿 Vegetation Example", width="stretch"):
        for k, v in PRESETS["Vegetation"].items():
            st.session_state[f"pred_{k}"] = v
        st.rerun()

    if col_p3.button("🔥 Other Persistent Example", width="stretch"):
        for k, v in PRESETS["Other Persistent"].items():
            st.session_state[f"pred_{k}"] = v
        st.rerun()

    st.write("")

    with st.form("predict_form"):
        form_cols = st.columns(2)
        vals = {}
        for i, feat in enumerate(FEATURES):
            with form_cols[i % 2]:
                vals[feat] = st.number_input(
                    feat,
                    key=f"pred_{feat}",
                    format="%.4f"
                )
        submitted = st.form_submit_button("Classify Detection", width="stretch")

    if submitted:
        x = pd.DataFrame([[vals[f] for f in FEATURES]], columns=FEATURES)
        pred_id = model.predict(x)[0]
        proba = model.predict_proba(x)[0]
        pred_name = CLASS_MAP[pred_id]
        pred_color = COLORS[pred_name]

        badge_class = "badge-industrial" if pred_name == "industrial" else ("badge-other" if pred_name == "other_persistent" else "badge-veg")

        st.markdown(f"""
        <div class="glass-panel" style="border-left: 6px solid {pred_color}; margin: 18px 0; padding: 18px 24px;">
            <div style="color: #94A3B8; font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.5px;">INFERENCE RESULT</div>
            <div style="display: flex; align-items: center; gap: 14px; margin-top: 6px;">
                <span class="orbitron-num" style="color: #FFFFFF; font-size: 26px;">
                    {CLASS_LABELS[pred_name]}
                </span>
                <span class="{badge_class}" style="font-size: 13px; padding: 4px 12px;">{pred_name.upper()}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Plotly probability bar chart in consistent class colors
        class_keys = [CLASS_MAP[i] for i in range(3)]
        fig_prob = go.Figure(
            data=[
                go.Bar(
                    x=[CLASS_LABELS[cn] for cn in class_keys],
                    y=proba,
                    marker_color=[COLORS[cn] for cn in class_keys],
                    text=[f"{p * 100:.1f}%" for p in proba],
                    textposition="auto",
                    textfont=dict(size=14, color="#FFFFFF", family="Orbitron"),
                )
            ]
        )
        fig_prob.update_layout(
            yaxis=dict(range=[0, 1], tickformat=".0%", title="Confidence Probability", gridcolor="rgba(255,255,255,0.06)"),
            xaxis=dict(title="Source Classification"),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#E2E8F0", family="Outfit"),
            margin=dict(t=20, b=20, l=20, r=20),
            height=300,
        )
        st.plotly_chart(fig_prob, width="stretch")


# ═════════════════════════════════════════════════════════════════════
#  TAB 6 — DOWNLOAD DATASET
# ═════════════════════════════════════════════════════════════════════
with tab_download:
    st.subheader("📥 Export Classified Telemetry Dataset")
    st.markdown(f"""
    <div class="glass-panel" style="margin-bottom: 18px;">
        <h4 style="margin-top: 0;">Full Regional Dataset (2025)</h4>
        <p style="color: #94A3B8; font-size: 14px;">
            Export the complete enriched satellite detection dataset with model predictions, OSM proximity metrics,
            and temporal persistence statistics.
        </p>
        <div style="display: flex; gap: 20px; font-family: 'Orbitron', monospace; font-size: 13px; color: #46D6C8; margin-top: 10px;">
            <span>RECORDS: {len(df):,}</span>
            <span>COLUMNS: {len(df.columns)}</span>
            <span>FORMAT: CSV</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    @st.cache_data
    def build_csv():
        return (
            df.drop(columns=["month"], errors="ignore")
            .to_csv(index=False)
            .encode("utf-8")
        )

    st.download_button(
        label="⬇️ Download firms_classified.csv",
        data=build_csv(),
        file_name="firms_classified.csv",
        mime="text/csv",
        width="stretch",
    )

# ─── Small Footer ────────────────────────────────────────────────────
st.divider()
st.markdown("""
<div style="text-align: center; color: #64748B; font-size: 12px; padding: 12px 0;">
    Rule-based labels (type + 2 km OSM centroid distance), not independent ground truth
</div>
""", unsafe_allow_html=True)
