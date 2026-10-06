# -*- coding: utf-8 -*-
"""
Streamlit Dashboard — Industrial Fire Classification
=====================================================
NASA FIRMS × OpenStreetMap · JH–OD–WB Industrial Belt · 2025

Run:
    streamlit run app/streamlit_app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import folium
from streamlit_folium import st_folium
import joblib
from pathlib import Path

# ─── Configuration (single source of truth) ─────────────────────────
ROOT = Path(__file__).resolve().parent.parent

FEATURES = [
    "dist_to_osm_km", "cell_n_dates", "cell_n_detections",
    "cell_frp_mean", "cell_frp_std", "cell_frp_max",
    "cell_night_frac", "cell_monthly_cv",
    "bright_ti4", "frp",
]

CLASS_MAP = {0: "vegetation_fire", 1: "industrial", 2: "other_persistent"}
COLORS = {
    "vegetation_fire": "#FF6F00",
    "industrial":      "#1565C0",
    "other_persistent": "#7B1FA2",
}

MAX_MAP_PTS = 2_000  # keep the browser responsive


# ─── Cached loaders ─────────────────────────────────────────────────
@st.cache_data(show_spinner="Loading and classifying data …")
def load_classified():
    """Load enriched FIRMS data, run HGB model, return df with predictions."""
    df = pd.read_csv(ROOT / "data" / "processed" / "firms_with_osm_features.csv")
    df["acq_date"] = pd.to_datetime(df["acq_date"])
    df["month"] = df["acq_date"].dt.month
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


# ─── Page setup ──────────────────────────────────────────────────────
st.set_page_config(page_title="Fire Classifier", page_icon="🔥", layout="wide")
st.title("🔥 Industrial Fire Classification Dashboard")
st.caption("NASA FIRMS × OpenStreetMap  ·  Jharkhand–Odisha–West Bengal  ·  2025")

df = load_classified()
model = get_model()

tab_map, tab_summary, tab_eval, tab_predict, tab_download = st.tabs(
    ["🗺️ Map", "📊 Summary", "🤖 Evaluation", "🔍 Predict", "📥 Download"]
)


# ═════════════════════════════════════════════════════════════════════
#  TAB 1 — MAP EXPLORER
# ═════════════════════════════════════════════════════════════════════
with tab_map:
    st.subheader("Detection Map (coloured by predicted class)")

    # --- Filters ---
    fc1, fc2, fc3, fc4 = st.columns(4)
    with fc1:
        cls_sel = st.multiselect("Class", list(COLORS), default=list(COLORS))
    with fc2:
        month_range = st.slider("Month", 1, 12, (1, 12))
    with fc3:
        dn_sel = st.multiselect("Day / Night", ["D", "N"], default=["D", "N"])
    with fc4:
        all_confs = sorted(df["confidence"].dropna().unique().tolist())
        conf_sel = st.multiselect("Confidence", all_confs, default=all_confs)

    mask = (
        df["predicted_class"].isin(cls_sel)
        & df["month"].between(*month_range)
        & df["daynight"].isin(dn_sel)
        & df["confidence"].isin(conf_sel)
    )
    dff = df[mask]

    n_show = min(len(dff), MAX_MAP_PTS)
    st.info(
        f"Showing **{n_show:,}** of **{len(dff):,}** filtered detections  "
        f"(total dataset: {len(df):,}).  "
        f"{'Randomly sampled for map performance.' if len(dff) > MAX_MAP_PTS else ''}"
    )

    sample = dff.sample(n_show, random_state=42) if len(dff) > MAX_MAP_PTS else dff

    # --- Build Folium map ---
    if len(sample) > 0:
        ctr = [sample["latitude"].mean(), sample["longitude"].mean()]
    else:
        ctr = [23.0, 86.5]

    m = folium.Map(location=ctr, zoom_start=7, tiles="OpenStreetMap")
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
            fill_opacity=0.7,
            weight=1,
            popup=(
                f"<b>{r['predicted_class']}</b><br>"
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

    # Legend overlay (explicit dark text on white background)
    m.get_root().html.add_child(folium.Element(
        '<div style="position:fixed;bottom:30px;left:30px;z-index:9999;'
        'background:white;padding:10px 14px;border-radius:6px;'
        'border:1px solid #ccc;font-size:13px;color:#111;line-height:1.6;'
        'box-shadow:0 2px 6px rgba(0,0,0,0.25);">'
        '<b style="color:#111;">Predicted class</b><br>'
        '<span style="color:#1565C0;">●</span> <span style="color:#111;">Industrial</span><br>'
        '<span style="color:#7B1FA2;">●</span> <span style="color:#111;">Other Persistent</span><br>'
        '<span style="color:#FF6F00;">●</span> <span style="color:#111;">Vegetation Fire</span></div>'
    ))

    st_folium(m, width=None, height=560, returned_objects=[])


# ═════════════════════════════════════════════════════════════════════
#  TAB 2 — DATA SUMMARY
# ═════════════════════════════════════════════════════════════════════
with tab_summary:
    st.subheader("Predicted Class Distribution")

    counts = df["predicted_class"].value_counts()
    mc1, mc2, mc3 = st.columns(3)
    for col, (cls, n) in zip([mc1, mc2, mc3], counts.items()):
        col.metric(cls, f"{n:,}", f"{n / len(df) * 100:.1f}%")

    st.bar_chart(counts)

    st.divider()
    st.subheader("Top 20 Most Persistent Locations")
    st.caption("Ranked by number of distinct detection days across 2025.")

    top20 = load_top20()
    show_cols = [
        c for c in [
            "Lat", "Lon", "Detection days", "Total detections",
            "Dominant type", "Mean FRP", "Max FRP",
            "dist_to_osm_km", "nearest_osm_name", "nearest_osm_tag",
        ]
        if c in top20.columns
    ]
    st.dataframe(top20[show_cols], use_container_width=True, height=500)


# ═════════════════════════════════════════════════════════════════════
#  TAB 3 — MODEL EVALUATION
# ═════════════════════════════════════════════════════════════════════
with tab_eval:
    st.subheader("Model Evaluation — Grouped Spatial CV")

    st.warning(
        "**Label methodology:**  Labels are **rule-based**, not independent ground truth.  \n"
        "• A detection is labelled *industrial* if NASA FIRMS `type == 2` **AND** it falls "
        "within **2.0 km** of the nearest OSM industrial / quarry / power-plant feature.  \n"
        "• OSM geometries are represented as **centroids** (fetched via Overpass `out center;`), "
        "so the distance is approximate.  \n"
        "• These metrics measure *whether the model reproduces the labelling logic from raw "
        "satellite signal*, not detection accuracy against verified ground-truth industrial sites."
    )

    summary = load_summary()
    cv_rows = summary[summary["experiment"].isin(["grouped_cv", "grouped_cv_ablation"])]
    display_cols = [
        c for c in ["experiment", "model", "features",
                     "veg_f1", "ind_f1", "other_f1", "macro_f1", "note"]
        if c in cv_rows.columns
    ]
    st.dataframe(cv_rows[display_cols], use_container_width=True, hide_index=True)

    st.divider()
    st.markdown("#### Full Features vs Ablation (without dist_to_osm_km)")
    abl_path = ROOT / "outputs" / "07_grouped_cv_comparison.png"
    if abl_path.exists():
        st.image(str(abl_path), use_container_width=True)

    st.divider()
    st.markdown("#### Confusion Matrices & Feature Importance")
    eval_path = ROOT / "outputs" / "06_model_evaluation.png"
    if eval_path.exists():
        st.image(
            str(eval_path),
            use_container_width=True,
            caption=(
                "⚠ These plots are from the original random 80/20 split "
                "(macro-F1 ≈ 0.96).  The grouped spatial CV table above "
                "gives more honest estimates (macro-F1 ≈ 0.86)."
            ),
        )


# ═════════════════════════════════════════════════════════════════════
#  TAB 4 — SINGLE-POINT PREDICTION
# ═════════════════════════════════════════════════════════════════════
with tab_predict:
    st.subheader("🔍 Classify a Single Detection")
    st.caption("Enter feature values and click **Predict**.")

    defaults = {
        "dist_to_osm_km": 1.0,
        "cell_n_dates": 100.0,
        "cell_n_detections": 500.0,
        "cell_frp_mean": 2.5,
        "cell_frp_std": 1.0,
        "cell_frp_max": 15.0,
        "cell_night_frac": 0.5,
        "cell_monthly_cv": 1.0,
        "bright_ti4": 310.0,
        "frp": 3.0,
    }

    with st.form("predict_form"):
        form_cols = st.columns(2)
        vals = {}
        for i, feat in enumerate(FEATURES):
            with form_cols[i % 2]:
                vals[feat] = st.number_input(
                    feat, value=defaults[feat], format="%.4f"
                )
        submitted = st.form_submit_button("Predict")

    if submitted:
        x = pd.DataFrame([[vals[f] for f in FEATURES]], columns=FEATURES)
        pred_id = model.predict(x)[0]
        proba = model.predict_proba(x)[0]
        pred_name = CLASS_MAP[pred_id]

        st.success(f"**Predicted class:  {pred_name}**")

        prob_df = pd.DataFrame(
            {"Class": [CLASS_MAP[i] for i in range(3)], "Probability": proba}
        )
        st.bar_chart(prob_df.set_index("Class"))


# ═════════════════════════════════════════════════════════════════════
#  TAB 5 — DOWNLOAD CLASSIFIED CSV
# ═════════════════════════════════════════════════════════════════════
with tab_download:
    st.subheader("📥 Download Classified Dataset")
    st.markdown(
        f"Full dataset with `predicted_class` column appended.  "
        f"**{len(df):,}** rows × {len(df.columns)} columns."
    )

    @st.cache_data
    def build_csv():
        return (
            df.drop(columns=["month"], errors="ignore")
            .to_csv(index=False)
            .encode("utf-8")
        )

    st.download_button(
        label="⬇️  Download firms_classified.csv",
        data=build_csv(),
        file_name="firms_classified.csv",
        mime="text/csv",
    )
