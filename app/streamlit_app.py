# -*- coding: utf-8 -*-
"""
Industrial Thermal Source Classifier — Ops Command Center
=========================================================
NASA FIRMS × OpenStreetMap · Eastern Industrial Belt · 2025

Futuristic industrial fleet operations dashboard inspired by maritime & offshore
telemetry command systems:
- Atmospheric dark glassmorphic control architecture
- Floating top telemetry status capsule & live operational pill
- Real-time satellite orbit tracking & coordinate readouts
- High-priority persistent hotspot asset monitoring cards with segmented LED bars
- 2D Folium GIS Radar & 3D Pydeck Persistence Pillars
- Grouped spatial cross-validation metrics & feature ablation diagnostics
- Single-point telemetry inference engine with pre-calibrated scenario presets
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
    "industrial": "Industrial Facility",
    "other_persistent": "Other Persistent (e.g. Coal Seam)",
    "vegetation_fire": "Vegetation / Seasonal Fire",
}

# Design system color palette (Ops Command Aesthetics)
COLORS = {
    "industrial":       "#00F5A0",  # Neon Mint / Emerald
    "other_persistent": "#FFC46B",  # Amber Gold
    "vegetation_fire":  "#FF7F3B",  # Flame Orange / Coral
}

PYDECK_COLORS = {
    "industrial":       [0, 245, 160, 230],
    "other_persistent": [255, 196, 107, 230],
    "vegetation_fire":  [255, 127, 59, 230],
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

MAX_MAP_PTS = 2_000  # Subsample ceiling for responsive map rendering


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


# ─── Helper: Segmented Progress Bar (Direct visual match to mockups) ─
def render_segmented_bar(percentage: float, color: str = "#00F5A0", total_segments: int = 12) -> str:
    """Renders a high-tech segmented LED battery/progress bar as seen in the mockups."""
    active_count = max(1, min(total_segments, int(round((percentage / 100.0) * total_segments))))
    segments_html = []
    for i in range(total_segments):
        if i < active_count:
            segments_html.append(
                f'<span style="display:inline-block; width:6px; height:12px; border-radius:2px; '
                f'background:{color}; box-shadow:0 0 8px {color}; margin-right:3px;"></span>'
            )
        else:
            segments_html.append(
                '<span style="display:inline-block; width:6px; height:12px; border-radius:2px; '
                'background:rgba(255,255,255,0.12); margin-right:3px;"></span>'
            )
    return f'<div style="display:inline-flex; align-items:center; margin-top:4px;">{"".join(segments_html)}</div>'


# ─── Page Setup & Futuristic Ops Styling ─────────────────────────────
st.set_page_config(
    page_title="Thermal Ops Command — FIRMS × OSM",
    page_icon="🛰️",
    layout="wide"
)

# Inject Google Fonts & Cinematic Ops Dashboard CSS
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Exo+2:wght@400;500;600;700;800;900&family=Outfit:wght@300;400;500;600;700&family=Orbitron:wght@500;600;700;800;900&family=JetBrains+Mono:wght@400;500;700&display=swap');

/* Main App Canvas Background with atmospheric dark vignette */
.stApp {
    background: radial-gradient(ellipse at 50% 0%, #0d1e33 0%, #060e18 45%, #020509 100%) !important;
    background-attachment: fixed !important;
    color: #FFFFFF !important;
    font-family: 'Outfit', -apple-system, BlinkMacSystemFont, sans-serif !important;
}

html, body, [class*="css"], [class*="st-"] {
    font-family: 'Outfit', -apple-system, BlinkMacSystemFont, sans-serif;
    color: #FFFFFF;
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

.mono-tag {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 11px;
}

/* Hide Streamlit default chrome */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
.stDeployButton {display: none;}
header {background: transparent !important;}

/* Glassmorphism Containers (Direct match to mockups) */
.ops-glass {
    background: linear-gradient(135deg, rgba(255, 255, 255, 0.05) 0%, rgba(255, 255, 255, 0.015) 100%);
    border: 1px solid rgba(255, 255, 255, 0.10);
    border-radius: 20px;
    padding: 20px 24px;
    box-shadow: 0 16px 40px rgba(0, 0, 0, 0.5), inset 0 1px 0 rgba(255, 255, 255, 0.12);
    backdrop-filter: blur(20px);
    -webkit-backdrop-filter: blur(20px);
}

.ops-card {
    background: linear-gradient(145deg, rgba(255, 255, 255, 0.045) 0%, rgba(255, 255, 255, 0.015) 100%);
    border: 1px solid rgba(255, 255, 255, 0.09);
    border-radius: 18px;
    padding: 16px 20px;
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.42), inset 0 1px 0 rgba(255, 255, 255, 0.08);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    transition: transform 0.25s ease, border-color 0.25s ease, box-shadow 0.25s ease;
}
.ops-card:hover {
    transform: translateY(-3px);
    border-color: rgba(255, 255, 255, 0.20);
    box-shadow: 0 16px 44px rgba(0, 0, 0, 0.6), inset 0 1px 0 rgba(255, 255, 255, 0.18);
}

/* Asset Card (inspired by Critical Equipment Health in mockups) */
.asset-item {
    background: linear-gradient(135deg, rgba(255, 255, 255, 0.035) 0%, rgba(255, 255, 255, 0.01) 100%);
    border: 1px solid rgba(255, 255, 255, 0.07);
    border-radius: 14px;
    padding: 14px 16px;
    margin-bottom: 12px;
    transition: all 0.2s ease;
}
.asset-item:hover {
    background: linear-gradient(135deg, rgba(255, 255, 255, 0.065) 0%, rgba(255, 255, 255, 0.02) 100%);
    border-color: rgba(0, 245, 160, 0.35);
    transform: translateX(3px);
}

/* Floating Capsule Pill */
.telemetry-pill {
    background: rgba(255, 255, 255, 0.05);
    border: 1px solid rgba(255, 255, 255, 0.12);
    border-radius: 9999px;
    padding: 6px 14px;
    font-size: 12px;
    display: inline-flex;
    align-items: center;
    gap: 8px;
    color: #E2E8F0;
    backdrop-filter: blur(10px);
}

/* Pulsing Status Dot */
.pulse-dot {
    display: inline-block;
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #00F5A0;
    box-shadow: 0 0 10px #00F5A0;
    animation: pulse 1.8s infinite;
}
@keyframes pulse {
    0% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(0, 245, 160, 0.7); }
    70% { transform: scale(1.15); box-shadow: 0 0 0 8px rgba(0, 245, 160, 0); }
    100% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(0, 245, 160, 0); }
}

/* High-Contrast Status Badges */
.badge-operational {
    background: rgba(0, 245, 160, 0.15);
    color: #00F5A0;
    border: 1px solid rgba(0, 245, 160, 0.45);
    padding: 4px 12px;
    border-radius: 9999px;
    font-size: 11px;
    font-weight: 700;
    font-family: 'Exo 2', sans-serif;
    letter-spacing: 0.5px;
    display: inline-flex;
    align-items: center;
    gap: 6px;
}
.badge-industrial {
    background: rgba(0, 245, 160, 0.12);
    color: #00F5A0;
    border: 1px solid rgba(0, 245, 160, 0.40);
    padding: 3px 10px;
    border-radius: 9999px;
    font-size: 11px;
    font-weight: 700;
    font-family: 'Exo 2', sans-serif;
    letter-spacing: 0.5px;
}
.badge-other {
    background: rgba(255, 196, 107, 0.12);
    color: #FFC46B;
    border: 1px solid rgba(255, 196, 107, 0.40);
    padding: 3px 10px;
    border-radius: 9999px;
    font-size: 11px;
    font-weight: 700;
    font-family: 'Exo 2', sans-serif;
    letter-spacing: 0.5px;
}
.badge-veg {
    background: rgba(255, 127, 59, 0.12);
    color: #FF7F3B;
    border: 1px solid rgba(255, 127, 59, 0.40);
    padding: 3px 10px;
    border-radius: 9999px;
    font-size: 11px;
    font-weight: 700;
    font-family: 'Exo 2', sans-serif;
    letter-spacing: 0.5px;
}
</style>
""", unsafe_allow_html=True)

# ─── Load Core Datasets ──────────────────────────────────────────────
df = load_classified()
model = get_model()
summary = load_summary()
top20 = load_top20()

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

f1_gap = hgb_grouped - hgb_ablation
n_detections_str = f"{len(df):,}"


# ═════════════════════════════════════════════════════════════════════
#  TOP COMMAND & TELEMETRY STRIP (Matching SkyLift & AtlanticX)
# ═════════════════════════════════════════════════════════════════════
st.markdown(f"""
<div class="ops-glass" style="margin-bottom: 20px; padding: 14px 22px; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 14px;">
    <!-- Brand / System Title -->
    <div style="display: flex; align-items: center; gap: 14px;">
        <div style="width: 38px; height: 38px; border-radius: 12px; background: rgba(0, 245, 160, 0.15); border: 1px solid rgba(0, 245, 160, 0.4); display: flex; align-items: center; justify-content: center; font-size: 20px; box-shadow: 0 0 16px rgba(0, 245, 160, 0.3);">
            🛰️
        </div>
        <div>
            <div style="font-family: 'Exo 2', sans-serif; font-weight: 800; font-size: 19px; letter-spacing: 1px; color: #FFFFFF;">
                THERMAL OPS <span style="color: #00F5A0; font-weight: 400; font-size: 14px; margin-left: 6px;">VIIRS × OSM</span>
            </div>
            <div style="font-size: 11px; color: #94A3B8; font-family: 'JetBrains Mono', monospace;">
                JH–OD–WB CORRIDOR &nbsp;|&nbsp; 2025 TELEMETRY FEED
            </div>
        </div>
    </div>

    <!-- Status Pills (Center) -->
    <div style="display: flex; gap: 8px; align-items: center; flex-wrap: wrap;">
        <div class="telemetry-pill">
            <span style="color: #00F5A0;">●</span>
            <span style="font-family: 'JetBrains Mono', monospace; font-size: 11px;">VIIRS 375m I-Band · SNPP & NOAA-20</span>
        </div>
        <div class="telemetry-pill">
            <span>📍</span>
            <span style="font-family: 'JetBrains Mono', monospace; font-size: 11px;">21.5°N–25.5°N, 83.5°E–88.0°E</span>
        </div>
        <div class="telemetry-pill">
            <span>📡</span>
            <span style="font-family: 'JetBrains Mono', monospace; font-size: 11px;">Annual Detections: {n_detections_str}</span>
        </div>
    </div>

    <!-- Operator Profile & Live Status (Right) -->
    <div style="display: flex; gap: 10px; align-items: center;">
        <span class="badge-operational">
            <span class="pulse-dot"></span>
            SYSTEM OPERATIONAL
        </span>
        <div class="telemetry-pill" style="border-color: rgba(255,255,255,0.18);">
            <span style="width: 22px; height: 22px; border-radius: 50%; background: #1E293B; display: inline-flex; align-items: center; justify-content: center; font-size: 11px;">👨‍💻</span>
            <span style="font-size: 12px; font-weight: 600;">GIS Operator</span>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════
#  HERO MISSION BANNER (Matching Alpha Field & Aurora Sea)
# ═════════════════════════════════════════════════════════════════════
counts = df["predicted_class"].value_counts()
n_total = len(df)
ind_count = counts.get("industrial", 0)
other_count = counts.get("other_persistent", 0)
veg_count = counts.get("vegetation_fire", 0)

ind_pct = (ind_count / n_total) * 100
other_pct = (other_count / n_total) * 100
veg_pct = (veg_count / n_total) * 100

st.markdown(f"""
<div class="ops-glass" style="margin-bottom: 22px; position: relative; overflow: hidden;">
    <div style="display: flex; justify-content: space-between; align-items: flex-start; flex-wrap: wrap; gap: 16px;">
        <div>
            <div style="display: flex; align-items: center; gap: 10px;">
                <span class="badge-operational" style="font-size: 10px; padding: 2px 8px;">SECTOR A · ACTIVE</span>
                <span style="color: #64748B; font-size: 12px; font-family: 'JetBrains Mono', monospace;">MISSION ID: VIIRS-OSM-2025</span>
            </div>
            <h1 style="font-size: 32px; font-weight: 900; margin: 8px 0 4px 0; letter-spacing: 0.5px;">
                Jharkhand–Odisha–West Bengal Corridor
            </h1>
            <div style="color: #94A3B8; font-size: 14px; max-width: 720px; line-height: 1.5;">
                Thermal hotspot ground-truthing and emitter classification combining VIIRS 375m active fire telemetry
                with OpenStreetMap heavy industrial spatial infrastructure.
            </div>
        </div>

        <!-- Metric Capsules (Right) -->
        <div style="display: flex; gap: 16px; flex-wrap: wrap;">
            <div style="text-align: right; border-right: 1px solid rgba(255,255,255,0.1); padding-right: 16px;">
                <div style="color: #94A3B8; font-size: 11px; text-transform: uppercase; font-family: 'JetBrains Mono', monospace;">TOTAL EVENTS</div>
                <div class="orbitron-num" style="color: #FFFFFF; font-size: 26px; font-weight: 800;">{n_detections_str}</div>
                <div style="color: #00F5A0; font-size: 11px;">100% VIIRS I-Band</div>
            </div>
            <div style="text-align: right; border-right: 1px solid rgba(255,255,255,0.1); padding-right: 16px;">
                <div style="color: #94A3B8; font-size: 11px; text-transform: uppercase; font-family: 'JetBrains Mono', monospace;">GRID CELLS (0.01°)</div>
                <div class="orbitron-num" style="color: #00F5A0; font-size: 26px; font-weight: 800;">{len(df[['lat_r', 'lon_r']].drop_duplicates()):,}</div>
                <div style="color: #94A3B8; font-size: 11px;">~1.1 km Resolution</div>
            </div>
            <div style="text-align: right;">
                <div style="color: #94A3B8; font-size: 11px; text-transform: uppercase; font-family: 'JetBrains Mono', monospace;">GROUPED CV F1</div>
                <div class="orbitron-num" style="color: #00F5A0; font-size: 26px; font-weight: 800;">{hgb_grouped:.2f}</div>
                <div style="color: #00F5A0; font-size: 11px;">5-Fold Leak-Free</div>
            </div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════
#  SIDEBAR / CONTROL DOCK
# ═════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style="padding: 10px 0 16px 0; border-bottom: 1px solid rgba(255,255,255,0.08); margin-bottom: 16px;">
        <div style="display: flex; align-items: center; gap: 8px;">
            <span style="font-size: 20px;">🎛️</span>
            <span style="font-family: 'Exo 2', sans-serif; font-weight: 800; font-size: 17px; letter-spacing: 0.5px;">
                TELEMETRY FILTERS
            </span>
        </div>
        <div style="color: #64748B; font-size: 11px; margin-top: 3px; font-family: 'JetBrains Mono', monospace;">
            FILTER ACTIVE CORRIDOR SENSORS
        </div>
    </div>
    """, unsafe_allow_html=True)

    cls_sel = st.multiselect(
        "Source Classification",
        list(COLORS),
        default=list(COLORS),
        format_func=lambda c: CLASS_LABELS.get(c, c),
    )
    month_range = st.slider("Observation Month (2025)", 1, 12, (1, 12))
    dn_sel = st.multiselect(
        "Day / Night Pass",
        ["D", "N"],
        default=["D", "N"],
        format_func=lambda x: "☀️ Daytime Pass (D)" if x == "D" else "🌙 Nighttime Pass (N)",
    )
    all_confs = sorted(df["confidence"].dropna().unique().tolist())
    conf_sel = st.multiselect("Detection Confidence", all_confs, default=all_confs)

    st.markdown("""
    <div class="ops-card" style="margin-top: 24px; padding: 14px;">
        <div style="color: #94A3B8; font-size: 11px; font-weight: 700; text-transform: uppercase; font-family: 'JetBrains Mono', monospace;">
            MODEL ENGINE STATUS
        </div>
        <div style="margin-top: 8px; display: flex; justify-content: space-between; font-size: 12px;">
            <span style="color: #94A3B8;">Algorithm</span>
            <span style="color: #00F5A0; font-weight: 600;">HistGradientBoosting</span>
        </div>
        <div style="margin-top: 6px; display: flex; justify-content: space-between; font-size: 12px;">
            <span style="color: #94A3B8;">Spatial Split</span>
            <span style="color: #FFFFFF; font-weight: 600;">0.1° Grouped Blocks</span>
        </div>
        <div style="margin-top: 6px; display: flex; justify-content: space-between; font-size: 12px;">
            <span style="color: #94A3B8;">Proximity Radius</span>
            <span style="color: #FFC46B; font-weight: 600;">2.0 km OSM Centroid</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

mask = (
    df["predicted_class"].isin(cls_sel)
    & df["month"].between(*month_range)
    & df["daynight"].isin(dn_sel)
    & df["confidence"].isin(conf_sel)
)
dff = df[mask]


# ═════════════════════════════════════════════════════════════════════
#  MAIN OPERATIONS TABS
# ═════════════════════════════════════════════════════════════════════
tab_overview, tab_3d, tab_summary, tab_eval, tab_predict, tab_download = st.tabs(
    ["🛰️ Operations Overview", "🌐 3D Persistence Radar", "📊 Hotspot Inventory", "🤖 Model Diagnostics", "🔍 Point Inference", "📥 Telemetry Export"]
)


# ═════════════════════════════════════════════════════════════════════
#  TAB 1 — OPERATIONS OVERVIEW (MATCHING OFFSHORE RIG / FLEET DESIGN)
# ═════════════════════════════════════════════════════════════════════
with tab_overview:
    # ─── Live Status Telemetry Cards (Direct match to Image 3 & 4) ───
    st.markdown("""
    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px;">
        <div style="font-family: 'Exo 2', sans-serif; font-size: 16px; font-weight: 800; letter-spacing: 0.5px; color: #FFFFFF;">
            LIVE TELEMETRY STATUS
        </div>
        <div style="font-size: 12px; color: #64748B; font-family: 'JetBrains Mono', monospace;">
            ANNUAL CYCLE AGGREGATION
        </div>
    </div>
    """, unsafe_allow_html=True)

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        st.markdown(f"""
        <div class="ops-card" style="border-top: 3px solid #00F5A0;">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <span style="color: #94A3B8; font-size: 11px; text-transform: uppercase; font-weight: 700; font-family: 'JetBrains Mono', monospace;">INDUSTRIAL</span>
                <span class="badge-industrial" style="padding: 2px 7px; font-size: 10px;">{ind_pct:.1f}%</span>
            </div>
            <div class="orbitron-num" style="color: #00F5A0; font-size: 26px; margin: 8px 0 4px 0;">{ind_count:,}</div>
            <div style="color: #64748B; font-size: 11px;">≤ 2.0 km OSM facility</div>
            {render_segmented_bar(ind_pct * 15, '#00F5A0')}
        </div>
        """, unsafe_allow_html=True)

    with k2:
        st.markdown(f"""
        <div class="ops-card" style="border-top: 3px solid #FFC46B;">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <span style="color: #94A3B8; font-size: 11px; text-transform: uppercase; font-weight: 700; font-family: 'JetBrains Mono', monospace;">OTHER PERSISTENT</span>
                <span class="badge-other" style="padding: 2px 7px; font-size: 10px;">{other_pct:.1f}%</span>
            </div>
            <div class="orbitron-num" style="color: #FFC46B; font-size: 26px; margin: 8px 0 4px 0;">{other_count:,}</div>
            <div style="color: #64748B; font-size: 11px;">> 2.0 km OSM (Coal Seams)</div>
            {render_segmented_bar(other_pct * 15, '#FFC46B')}
        </div>
        """, unsafe_allow_html=True)

    with k3:
        st.markdown(f"""
        <div class="ops-card" style="border-top: 3px solid #FF7F3B;">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <span style="color: #94A3B8; font-size: 11px; text-transform: uppercase; font-weight: 700; font-family: 'JetBrains Mono', monospace;">VEGETATION FIRE</span>
                <span class="badge-veg" style="padding: 2px 7px; font-size: 10px;">{veg_pct:.1f}%</span>
            </div>
            <div class="orbitron-num" style="color: #FF7F3B; font-size: 26px; margin: 8px 0 4px 0;">{veg_count:,}</div>
            <div style="color: #64748B; font-size: 11px;">Seasonal ephemeral biomass</div>
            {render_segmented_bar(veg_pct, '#FF7F3B')}
        </div>
        """, unsafe_allow_html=True)

    with k4:
        st.markdown(f"""
        <div class="ops-card" style="border-top: 3px solid #00F5A0;">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <span style="color: #94A3B8; font-size: 11px; text-transform: uppercase; font-weight: 700; font-family: 'JetBrains Mono', monospace;">GROUPED CV F1</span>
                <span style="color: #00F5A0; font-size: 10px; font-weight: 700;">HGB</span>
            </div>
            <div class="orbitron-num" style="color: #FFFFFF; font-size: 26px; margin: 8px 0 4px 0;">{hgb_grouped:.2f}</div>
            <div style="color: #00F5A0; font-size: 11px;">Spatial 5-Fold Validation</div>
            {render_segmented_bar(hgb_grouped * 100, '#00F5A0')}
        </div>
        """, unsafe_allow_html=True)

    with k5:
        st.markdown(f"""
        <div class="ops-card" style="border-top: 3px solid #FF7F3B;">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <span style="color: #94A3B8; font-size: 11px; text-transform: uppercase; font-weight: 700; font-family: 'JetBrains Mono', monospace;">ABLATION GAP</span>
                <span style="color: #FF7F3B; font-size: 10px; font-weight: 700;">-{f1_gap:.2f}</span>
            </div>
            <div class="orbitron-num" style="color: #FF7F3B; font-size: 26px; margin: 8px 0 4px 0;">{hgb_ablation:.2f}</div>
            <div style="color: #94A3B8; font-size: 11px;">Drop without OSM dist</div>
            {render_segmented_bar(hgb_ablation * 100, '#FF7F3B')}
        </div>
        """, unsafe_allow_html=True)

    st.write("")

    # ─── Main Section: Interactive GIS Map + Critical Persistent Assets Panel ───
    map_col, panel_col = st.columns([7, 3])

    with map_col:
        # Glass viewport container for map (Matching AtlanticX Radar)
        st.markdown(f"""
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
            <div style="display: flex; align-items: center; gap: 8px;">
                <span style="font-family: 'Exo 2', sans-serif; font-weight: 800; font-size: 15px; color: #FFFFFF;">
                    🛰️ REGIONAL GIS RADAR
                </span>
                <span class="telemetry-pill" style="padding: 2px 8px; font-size: 10px;">
                    {len(dff):,} / {len(df):,} IN VIEW
                </span>
            </div>
            <div style="display: flex; gap: 10px; align-items: center;">
                <span style="font-size: 11px; color: #94A3B8; font-family: 'JetBrains Mono', monospace;">
                    ESRI DARK / WORLD IMAGERY TOGGLE
                </span>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Build Folium Map
        mean_lat = dff["latitude"].mean() if len(dff) > 0 else 23.5
        mean_lon = dff["longitude"].mean() if len(dff) > 0 else 85.5

        m = folium.Map(
            location=[mean_lat, mean_lon],
            zoom_start=7,
            tiles=None,
            prefer_canvas=True,
        )

        # Esri Dark Gray (Default base)
        folium.TileLayer(
            tiles="https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}",
            attr="Esri Dark Gray",
            name="Dark Canvas (Default)",
            control=True,
            overlay=False,
        ).add_to(m)

        # Esri World Imagery (Satellite)
        folium.TileLayer(
            tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
            attr="Esri World Imagery",
            name="Satellite Imagery",
            control=True,
            overlay=False,
        ).add_to(m)

        # OpenStreetMap
        folium.TileLayer(
            tiles="OpenStreetMap",
            name="Standard Street Map",
            control=True,
            overlay=False,
        ).add_to(m)

        # Subsample for smooth client rendering
        sample = dff.sample(min(len(dff), MAX_MAP_PTS), random_state=42) if len(dff) > 0 else dff

        for _, r in sample.iterrows():
            c = COLORS.get(r["predicted_class"], "#46D6C8")
            folium.CircleMarker(
                location=[r["latitude"], r["longitude"]],
                radius=3.5,
                color=c,
                fill=True,
                fill_color=c,
                fill_opacity=0.75,
                weight=0.8,
                tooltip=(
                    f"<b>{CLASS_LABELS.get(r['predicted_class'], r['predicted_class'])}</b><br>"
                    f"Date: {r['acq_date'].strftime('%Y-%m-%d')} ({r['daynight']})<br>"
                    f"FRP: {r['frp']:.1f} MW | Brightness: {r['bright_ti4']:.1f} K<br>"
                    f"OSM Proximity: {r['dist_to_osm_km']:.2f} km"
                ),
            ).add_to(m)

        if len(dff) > 0:
            sw = [float(dff["latitude"].min()), float(dff["longitude"].min())]
            ne = [float(dff["latitude"].max()), float(dff["longitude"].max())]
            m.fit_bounds([sw, ne], padding=[15, 15])

        folium.LayerControl(position="topright", collapsed=True).add_to(m)

        st_folium(m, height=620, width="stretch", returned_objects=[])

    with panel_col:
        # Critical Equipment / Persistent Hotspots Panel (Direct match to Image 3 "Critical Equipment Health")
        st.markdown("""
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
            <div style="font-family: 'Exo 2', sans-serif; font-weight: 800; font-size: 15px; color: #FFFFFF;">
                🏭 CRITICAL PERSISTENT ASSETS
            </div>
            <span class="telemetry-pill" style="padding: 2px 8px; font-size: 10px; color: #00F5A0;">
                TOP 5
            </span>
        </div>
        """, unsafe_allow_html=True)

        # Prepare Top 5 with matching predictions
        top5 = top20.head(5).copy()
        top5["lat_r"] = top5["Lat"].round(2)
        top5["lon_r"] = top5["Lon"].round(2)

        pred_lookup = df.drop_duplicates(["lat_r", "lon_r"]).set_index(["lat_r", "lon_r"])["predicted_class"].to_dict()

        for idx, row in top5.iterrows():
            lat_r = round(row["Lat"], 2)
            lon_r = round(row["Lon"], 2)
            pred = pred_lookup.get((lat_r, lon_r), "other_persistent")
            osm_name = row["nearest_osm_name"]
            osm_display = osm_name if pd.notna(osm_name) and str(osm_name).strip() != "" else "Unnamed Facility"
            tag_name = str(row["nearest_osm_tag"]) if pd.notna(row["nearest_osm_tag"]) else "industrial"

            badge_html = (
                f'<span class="badge-industrial">INDUSTRIAL</span>'
                if pred == "industrial"
                else f'<span class="badge-other">PERSISTENT NON-OSM</span>'
            )
            color_accent = "#00F5A0" if pred == "industrial" else "#FFC46B"
            pct_days = (row["Detection days"] / 365.0) * 100

            st.markdown(f"""
            <div class="asset-item" style="border-left: 3px solid {color_accent};">
                <div style="display: flex; justify-content: space-between; align-items: flex-start;">
                    <div>
                        <div style="font-weight: 700; font-size: 13px; color: #FFFFFF; font-family: 'Exo 2', sans-serif;">
                            {osm_display[:28]}
                        </div>
                        <div style="color: #64748B; font-size: 11px; font-family: 'JetBrains Mono', monospace; margin-top: 2px;">
                            {row['Lat']:.3f}°N, {row['Lon']:.3f}°E &nbsp;({tag_name})
                        </div>
                    </div>
                    {badge_html}
                </div>

                <div style="display: flex; justify-content: space-between; align-items: center; margin-top: 10px; font-size: 11px;">
                    <span style="color: #94A3B8;">Detection Days (2025)</span>
                    <span class="orbitron-num" style="color: {color_accent}; font-weight: 700;">{int(row['Detection days'])} / 365</span>
                </div>
                {render_segmented_bar(pct_days, color_accent, total_segments=10)}

                <div style="display: flex; justify-content: space-between; margin-top: 8px; font-size: 11px; color: #94A3B8; border-top: 1px solid rgba(255,255,255,0.06); padding-top: 6px;">
                    <span>OSM Dist: <b style="color: #FFFFFF;">{row['dist_to_osm_km']:.2f} km</b></span>
                    <span>Mean FRP: <b style="color: #FFFFFF;">{row['Mean FRP']:.1f} MW</b></span>
                </div>
            </div>
            """, unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════
#  TAB 2 — 3D PERSISTENCE RADAR (PYDECK)
# ═════════════════════════════════════════════════════════════════════
with tab_3d:
    st.markdown("""
    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px;">
        <div>
            <h3 style="margin: 0; font-size: 20px;">🌐 3D Thermal Persistence Radar (0.01° Resolution)</h3>
            <div style="color: #94A3B8; font-size: 13px; margin-top: 2px;">
                Aggregated spatial persistence pillars rendered via Pydeck ColumnLayer.
            </div>
        </div>
        <div class="telemetry-pill" style="border-color: rgba(0, 245, 160, 0.35);">
            <span style="color: #00F5A0;">●</span>
            <span style="font-family: 'JetBrains Mono', monospace; font-size: 11px;">
                Column height = number of days with detections in 2025
            </span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Aggregate by 0.01 degree cells
    agg = (
        dff.groupby(["lat_r", "lon_r"])
        .agg(
            days_detected=("cell_n_dates", "max"),
            mean_frp=("frp", "mean"),
            dist_to_osm_km=("dist_to_osm_km", "first"),
            dominant_class=("predicted_class", lambda s: s.mode().iloc[0] if len(s) else "vegetation_fire"),
            n_events=("frp", "count"),
        )
        .reset_index()
    )

    agg["color"] = agg["dominant_class"].map(lambda c: PYDECK_COLORS.get(c, [0, 245, 160, 220]))
    agg["elevation"] = agg["days_detected"] * 350.0  # Meter scale for 3D extrusion

    view_state = pdk.ViewState(
        latitude=float(agg["lat_r"].mean()) if len(agg) else 23.5,
        longitude=float(agg["lon_r"].mean()) if len(agg) else 85.5,
        zoom=7.2,
        pitch=52,
        bearing=15,
    )

    column_layer = pdk.Layer(
        "ColumnLayer",
        data=agg,
        get_position=["lon_r", "lat_r"],
        get_elevation="elevation",
        elevation_scale=1,
        radius=550,
        get_fill_color="color",
        pickable=True,
        auto_highlight=True,
    )

    deck = pdk.Deck(
        layers=[column_layer],
        initial_view_state=view_state,
        map_style="https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json",
        tooltip={
            "html": (
                "<div style='font-family:Outfit,sans-serif; font-size:12px; color:#fff; background:#0B131E; padding:8px 12px; border-radius:8px; border:1px solid rgba(255,255,255,0.15);'>"
                "<b>Class:</b> {dominant_class}<br/>"
                "<b>Location:</b> {lat_r}°N, {lon_r}°E<br/>"
                "<b>Active Days in 2025:</b> {days_detected}<br/>"
                "<b>Mean FRP:</b> {mean_frp:.1f} MW<br/>"
                "<b>OSM Distance:</b> {dist_to_osm_km:.2f} km"
                "</div>"
            ),
            "style": {"zIndex": "1000"},
        },
    )

    st.pydeck_chart(deck, width="stretch", height=650)


# ═════════════════════════════════════════════════════════════════════
#  TAB 3 — HOTSPOT INVENTORY & CLUSTERS
# ═════════════════════════════════════════════════════════════════════
with tab_summary:
    st.markdown("### 📊 Corridor Hotspot Inventory & Persistent Clusters")
    st.caption("Distribution of satellite detections across classes, alongside top-20 persistent emitters.")

    sum_col1, sum_col2 = st.columns([4, 6])

    with sum_col1:
        st.markdown("#### Class Distribution (Donut)")
        # Plotly donut in exact design palette
        fig_donut = go.Figure(
            data=[
                go.Pie(
                    labels=[CLASS_LABELS.get(c, c) for c in counts.index],
                    values=counts.values,
                    hole=0.68,
                    marker=dict(
                        colors=[COLORS.get(c, "#00F5A0") for c in counts.index],
                        line=dict(color="#04070A", width=2.5),
                    ),
                    textinfo="percent+label",
                    textfont=dict(size=12, color="#E2E8F0", family="Outfit"),
                )
            ]
        )
        fig_donut.update_layout(
            showlegend=False,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#E2E8F0", family="Outfit"),
            margin=dict(t=10, b=10, l=10, r=10),
            height=320,
            annotations=[
                dict(
                    text=f"<b>{n_total:,}</b><br><span style='font-size:11px; color:#94A3B8;'>DETECTIONS</span>",
                    x=0.5, y=0.5,
                    font_size=17,
                    font_family="Orbitron",
                    font_color="#FFFFFF",
                    showarrow=False,
                )
            ],
        )
        st.plotly_chart(fig_donut, width="stretch")

    with sum_col2:
        st.markdown("#### Cluster Map (Top 20 Persistent Locations)")
        m_top20 = folium.Map(
            location=[top20["Lat"].mean(), top20["Lon"].mean()],
            zoom_start=7,
            tiles="https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}",
            attr="Esri Dark Gray",
        )
        for _, row in top20.iterrows():
            c = "#00F5A0" if row["dist_to_osm_km"] <= 2.0 else "#FFC46B"
            folium.CircleMarker(
                location=[row["Lat"], row["Lon"]],
                radius=6,
                color=c,
                fill=True,
                fill_color=c,
                fill_opacity=0.85,
                tooltip=(
                    f"<b>{row['nearest_osm_name']}</b><br>"
                    f"Days detected: {row['Detection days']}<br>"
                    f"Distance to OSM: {row['dist_to_osm_km']:.2f} km"
                ),
            ).add_to(m_top20)
        st_folium(m_top20, height=320, width="stretch", returned_objects=[])

    st.write("")
    st.markdown("#### Top 20 Persistent Emitter Locations")
    display_top20 = top20.copy()
    display_top20["Lat"] = display_top20["Lat"].round(4)
    display_top20["Lon"] = display_top20["Lon"].round(4)
    display_top20["dist_to_osm_km"] = display_top20["dist_to_osm_km"].round(2)
    display_top20["Mean FRP"] = display_top20["Mean FRP"].round(1)
    st.dataframe(display_top20, width="stretch", hide_index=True)


# ═════════════════════════════════════════════════════════════════════
#  TAB 4 — MODEL DIAGNOSTICS & EVALUATION
# ═════════════════════════════════════════════════════════════════════
with tab_eval:
    st.markdown("### 🤖 Model Diagnostics & Grouped Spatial Validation")
    st.caption("Leak-free cross-validation and feature ablation on 0.1° blocks.")

    # High-level metric cards
    ev_c1, ev_c2, ev_c3 = st.columns(3)
    with ev_c1:
        st.markdown(f"""
        <div class="ops-card" style="border-top: 3px solid #00F5A0;">
            <div style="color: #94A3B8; font-size: 11px; text-transform: uppercase; font-weight: 700; font-family: 'JetBrains Mono', monospace;">GROUPED CV MACRO F1 (HGB)</div>
            <div class="orbitron-num" style="color: #00F5A0; font-size: 26px; margin: 6px 0;">{hgb_grouped:.4f}</div>
            <div style="color: #94A3B8; font-size: 12px;">5-Fold on 0.1° Spatial Blocks</div>
        </div>
        """, unsafe_allow_html=True)
    with ev_c2:
        st.markdown(f"""
        <div class="ops-card" style="border-top: 3px solid #FF7F3B;">
            <div style="color: #94A3B8; font-size: 11px; text-transform: uppercase; font-weight: 700; font-family: 'JetBrains Mono', monospace;">ABLATION MACRO F1 (NO DISTANCE)</div>
            <div class="orbitron-num" style="color: #FF7F3B; font-size: 26px; margin: 6px 0;">{hgb_ablation:.4f}</div>
            <div style="color: #FF7F3B; font-size: 12px;">-{f1_gap:.2f} drop without dist_to_osm_km</div>
        </div>
        """, unsafe_allow_html=True)
    with ev_c3:
        st.markdown("""
        <div class="ops-card" style="border-top: 3px solid #FFC46B;">
            <div style="color: #94A3B8; font-size: 11px; text-transform: uppercase; font-weight: 700; font-family: 'JetBrains Mono', monospace;">OTHER PERSISTENT F1 IMPACT</div>
            <div class="orbitron-num" style="color: #FFC46B; font-size: 26px; margin: 6px 0;">0.2683</div>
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
#  TAB 5 — POINT TELEMETRY INFERENCE (PREDICT)
# ═════════════════════════════════════════════════════════════════════
with tab_predict:
    st.subheader("🔍 Single-Point Telemetry Inference Engine")
    st.caption("Calibrate satellite sensor parameters or select an operational scenario preset to test classification.")

    # Initialize session state with default preset if needed
    for feat, val in PRESETS["Industrial"].items():
        if f"pred_{feat}" not in st.session_state:
            st.session_state[f"pred_{feat}"] = val

    # Preset Quick-Select Buttons
    col_p1, col_p2, col_p3 = st.columns(3)
    if col_p1.button("🏭 Industrial Facility Preset", width="stretch"):
        for k, v in PRESETS["Industrial"].items():
            st.session_state[f"pred_{k}"] = v
        st.rerun()

    if col_p2.button("🌿 Vegetation Fire Preset", width="stretch"):
        for k, v in PRESETS["Vegetation"].items():
            st.session_state[f"pred_{k}"] = v
        st.rerun()

    if col_p3.button("🔥 Coal Seam (Jharia) Preset", width="stretch"):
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
        submitted = st.form_submit_button("Run Classification Inference", width="stretch")

    if submitted:
        x = pd.DataFrame([[vals[f] for f in FEATURES]], columns=FEATURES)
        pred_id = model.predict(x)[0]
        proba = model.predict_proba(x)[0]
        pred_name = CLASS_MAP[pred_id]
        pred_color = COLORS[pred_name]

        badge_class = "badge-industrial" if pred_name == "industrial" else ("badge-other" if pred_name == "other_persistent" else "badge-veg")

        st.markdown(f"""
        <div class="ops-glass" style="border-left: 6px solid {pred_color}; margin: 20px 0; padding: 20px 26px;">
            <div style="color: #94A3B8; font-size: 11px; font-weight: 700; text-transform: uppercase; font-family: 'JetBrains Mono', monospace;">INFERENCE DIAGNOSIS RESULT</div>
            <div style="display: flex; align-items: center; gap: 16px; margin-top: 8px;">
                <span class="orbitron-num" style="color: #FFFFFF; font-size: 28px;">
                    {CLASS_LABELS[pred_name]}
                </span>
                <span class="{badge_class}" style="font-size: 13px; padding: 5px 14px;">{pred_name.upper()}</span>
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
            yaxis=dict(range=[0, 1], tickformat=".0%", title="Confidence Probability", gridcolor="rgba(255,255,255,0.08)"),
            xaxis=dict(title="Source Classification"),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#E2E8F0", family="Outfit"),
            margin=dict(t=20, b=20, l=20, r=20),
            height=300,
        )
        st.plotly_chart(fig_prob, width="stretch")


# ═════════════════════════════════════════════════════════════════════
#  TAB 6 — TELEMETRY EXPORT
# ═════════════════════════════════════════════════════════════════════
with tab_download:
    st.subheader("📥 Export Classified Telemetry Dataset")
    st.markdown(f"""
    <div class="ops-glass" style="margin-bottom: 20px;">
        <h4 style="margin-top: 0; font-size: 18px;">Full Regional Telemetry (2025 Cycle)</h4>
        <p style="color: #94A3B8; font-size: 14px;">
            Export the complete enriched satellite detection dataset with model predictions, OSM proximity metrics,
            and temporal persistence statistics for downstream GIS integration.
        </p>
        <div style="display: flex; gap: 24px; font-family: 'JetBrains Mono', monospace; font-size: 13px; color: #00F5A0; margin-top: 12px;">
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
<div style="text-align: center; color: #64748B; font-size: 12px; padding: 12px 0; font-family: 'JetBrains Mono', monospace;">
    Rule-based labels (type + 2 km OSM centroid distance), not independent ground truth
</div>
""", unsafe_allow_html=True)
