# -*- coding: utf-8 -*-
"""
07_validation.py
================
Comprehensive validation suite for the industrial-fire classifier.

Sections
--------
1. Top-20 persistent-location label check  (bug fix: round before merge)
2. Grouped spatial CV  — full feature set   (GroupKFold on 0.1° blocks)
3. Ablation study      — drop dist_to_osm_km
4. Threshold sensitivity (1.5 / 2.0 / 3.0 km)
5. Baseline clustering   (KMeans k=3, DBSCAN)
6. Summary table + findings text + git commit prep

Usage:
    python src/07_validation.py
"""

import sys, warnings
sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from sklearn.model_selection import GroupKFold
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (precision_recall_fscore_support,
                             adjusted_rand_score, confusion_matrix)
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler

# ── paths ────────────────────────────────────────────────────────────
ROOT     = Path(__file__).resolve().parent.parent
DATA     = ROOT / "data" / "processed" / "firms_with_osm_features.csv"
TOP20    = ROOT / "outputs" / "05b_top20_persistent.csv"
OUTDIR   = ROOT / "outputs"

CLASS_MAP   = {0: "vegetation_fire", 1: "industrial", 2: "other_persistent"}
CLASS_NAMES = ["vegetation_fire", "industrial", "other_persistent"]

FULL_FEATURES = [
    "dist_to_osm_km", "cell_n_dates", "cell_n_detections",
    "cell_frp_mean", "cell_frp_std", "cell_frp_max",
    "cell_night_frac", "cell_monthly_cv",
    "bright_ti4", "frp",
]
ABLATION_FEATURES = [f for f in FULL_FEATURES if f != "dist_to_osm_km"]


# ── helpers ──────────────────────────────────────────────────────────
def make_labels(df, threshold=2.0):
    """Vectorised 3-class label construction."""
    lab = np.full(len(df), -1, dtype=np.int8)
    t = df["type"].values
    d = df["dist_to_osm_km"].values
    lab[t == 0] = 0                       # vegetation_fire
    lab[(t == 2) & (d <= threshold)] = 1  # industrial
    lab[(t == 2) & (d > threshold)]  = 2  # other_persistent
    return lab


def spatial_groups(df):
    """Return integer group ids based on 0.1-degree blocks."""
    keys = df["latitude"].round(1).astype(str) + "_" + \
           df["longitude"].round(1).astype(str)
    return keys.factorize()[0]


def grouped_cv(X, y, groups, n_splits=5, tag=""):
    """Run 5-fold GroupKFold with RF + HGB; return per-fold metrics."""
    gkf = GroupKFold(n_splits=n_splits)
    rows = []
    for fold, (tr, te) in enumerate(gkf.split(X, y, groups)):
        Xtr, Xte = X[tr], X[te]
        ytr, yte = y[tr], y[te]
        for name, clf in [
            ("RF",  RandomForestClassifier(n_estimators=100, max_depth=15,
                        class_weight="balanced", random_state=42, n_jobs=-1)),
            ("HGB", HistGradientBoostingClassifier(max_iter=200,
                        class_weight="balanced", random_state=42)),
        ]:
            clf.fit(Xtr, ytr)
            pred = clf.predict(Xte)
            p, r, f1, sup = precision_recall_fscore_support(
                yte, pred, labels=[0, 1, 2], zero_division=0)
            for c in range(3):
                rows.append(dict(fold=fold, model=name, cls=CLASS_NAMES[c],
                                 precision=p[c], recall=r[c], f1=f1[c],
                                 support=int(sup[c])))
            rows.append(dict(fold=fold, model=name, cls="macro_avg",
                             precision=p.mean(), recall=r.mean(),
                             f1=f1.mean(), support=int(sup.sum())))
        if tag:
            print(f"    fold {fold+1}/{n_splits} done  ({tag})")
    return pd.DataFrame(rows)


def summarise_cv(cv_df):
    """Aggregate per-fold metrics → mean ± std."""
    return (cv_df.groupby(["model", "cls"])
                 .agg(p_mean=("precision","mean"), p_std=("precision","std"),
                      r_mean=("recall","mean"),    r_std=("recall","std"),
                      f1_mean=("f1","mean"),        f1_std=("f1","std"))
                 .round(4))


# ════════════════════════════════════════════════════════════════════
def main():
    print("=" * 70)
    print("07_validation.py — Comprehensive Validation Suite")
    print("=" * 70)

    df   = pd.read_csv(DATA)
    top20 = pd.read_csv(TOP20, index_col=0)
    df["label"] = make_labels(df, 2.0)
    dfv = df[df["label"] != -1].copy()
    print(f"Loaded {len(df):,} rows → {len(dfv):,} valid  "
          f"(dropped {len(df)-len(dfv)} type-3)")

    groups = spatial_groups(dfv)
    n_groups = len(np.unique(groups))
    print(f"Spatial blocks (0.1°): {n_groups}")

    # ── 1. TOP-20 VALIDATION BUG FIX ────────────────────────────────
    print("\n" + "=" * 70)
    print("SECTION 1 — Top-20 persistent-location validation (bug fix)")
    print("=" * 70)

    lat_col = "Lat" if "Lat" in top20.columns else "lat_mean"
    lon_col = "Lon" if "Lon" in top20.columns else "lon_mean"

    # FIX: round the top-20 average coords to 2 dp so they match cell keys
    top20["lat_r"] = top20[lat_col].round(2)
    top20["lon_r"] = top20[lon_col].round(2)

    dfv["lat_r"] = dfv["latitude"].round(2)
    dfv["lon_r"] = dfv["longitude"].round(2)

    # dominant label per cell
    cell_dom = (dfv.groupby(["lat_r", "lon_r"])["label"]
                   .agg(lambda s: s.mode().iloc[0])
                   .reset_index(name="cell_label"))

    top20m = top20.merge(cell_dom, on=["lat_r", "lon_r"], how="left")
    top20m["label_name"] = top20m["cell_label"].map(CLASS_MAP)

    # Also classify directly from the top-20's own columns as sanity check
    top20m["direct_label"] = "industrial"
    top20m.loc[
        (top20m["Dominant type"] == 2) & (top20m["dist_to_osm_km"] > 2.0),
        "direct_label"] = "other_persistent"
    top20m.loc[top20m["Dominant type"] == 0, "direct_label"] = "vegetation_fire"

    show = [lat_col, lon_col, "Detection days", "dist_to_osm_km",
            "nearest_osm_name", "nearest_osm_tag", "label_name", "direct_label"]
    show = [c for c in show if c in top20m.columns]
    print("\nFull corrected table:")
    print(top20m[show].to_string())

    op_locs = top20m[top20m["direct_label"] == "other_persistent"]
    print(f"\n→ {len(op_locs)} of 20 are 'other_persistent' (dist > 2.0 km):")
    if len(op_locs):
        for idx, row in op_locs.iterrows():
            print(f"   Rank {idx}: ({row[lat_col]:.4f}, {row[lon_col]:.4f})  "
                  f"dist={row['dist_to_osm_km']:.3f} km  "
                  f"nearest: {row.get('nearest_osm_name','N/A')}  "
                  f"tag: {row.get('nearest_osm_tag','N/A')}")
    else:
        print("   None — all 20 sit within 2.0 km of a tagged OSM facility.")

    top20m.to_csv(OUTDIR / "07_top20_validation.csv")
    print(f"\nSaved → outputs/07_top20_validation.csv")

    # ── 2. GROUPED SPATIAL CV — FULL FEATURES ───────────────────────
    print("\n" + "=" * 70)
    print("SECTION 2 — Grouped spatial CV (full feature set)")
    print("=" * 70)
    print(f"Features ({len(FULL_FEATURES)}): {FULL_FEATURES}")

    X_full = dfv[FULL_FEATURES].fillna(0).values
    y = dfv["label"].values

    cv_full = grouped_cv(X_full, y, groups, tag="full features")
    s_full  = summarise_cv(cv_full)
    print("\n" + s_full.to_string())

    cv_full.to_csv(OUTDIR / "07_grouped_cv_full.csv", index=False)

    # ── 3. ABLATION — WITHOUT dist_to_osm_km ────────────────────────
    print("\n" + "=" * 70)
    print("SECTION 3 — Ablation (drop dist_to_osm_km)")
    print("=" * 70)
    print(f"Features ({len(ABLATION_FEATURES)}): {ABLATION_FEATURES}")

    X_abl = dfv[ABLATION_FEATURES].fillna(0).values
    cv_abl = grouped_cv(X_abl, y, groups, tag="ablation")
    s_abl  = summarise_cv(cv_abl)
    print("\n" + s_abl.to_string())

    cv_abl.to_csv(OUTDIR / "07_grouped_cv_ablation.csv", index=False)

    # F1 gap table
    print("\nF1 gap  (full − ablation):")
    for mdl in ["RF", "HGB"]:
        print(f"  {mdl}:")
        for cls in CLASS_NAMES + ["macro_avg"]:
            ff = s_full.loc[(mdl, cls), "f1_mean"]
            fa = s_abl.loc[(mdl, cls), "f1_mean"]
            print(f"    {cls:20s}  full={ff:.4f}  abl={fa:.4f}  Δ={ff-fa:+.4f}")

    # ── 4. THRESHOLD SENSITIVITY ─────────────────────────────────────
    print("\n" + "=" * 70)
    print("SECTION 4 — Threshold sensitivity (1.5 / 2.0 / 3.0 km)")
    print("=" * 70)

    thr_rows = []
    for thr in [1.5, 2.0, 3.0]:
        df_t = df.copy()
        df_t["label"] = make_labels(df_t, thr)
        df_t = df_t[df_t["label"] != -1].copy()
        cts = df_t["label"].value_counts().sort_index()
        print(f"\n--- threshold {thr} km ---")
        print(f"  counts  veg={cts.get(0,0):,}  ind={cts.get(1,0):,}  "
              f"other={cts.get(2,0):,}")

        g_t = spatial_groups(df_t)
        y_t = df_t["label"].values

        for feat_tag, feat_list in [("full", FULL_FEATURES),
                                     ("no_dist", ABLATION_FEATURES)]:
            X_t = df_t[feat_list].fillna(0).values
            cv_t = grouped_cv(X_t, y_t, g_t, tag=f"{thr}km/{feat_tag}")
            macro = (cv_t[cv_t["cls"]=="macro_avg"]
                        .groupby("model")["f1"]
                        .agg(["mean","std"]).round(4))
            for mdl in macro.index:
                thr_rows.append(dict(
                    threshold_km=thr, features=feat_tag, model=mdl,
                    macro_f1_mean=macro.loc[mdl,"mean"],
                    macro_f1_std=macro.loc[mdl,"std"],
                    n_veg=int(cts.get(0,0)), n_ind=int(cts.get(1,0)),
                    n_other=int(cts.get(2,0))))
            print(f"  {feat_tag:8s}  "
                  f"RF={macro.loc['RF','mean']:.4f}±{macro.loc['RF','std']:.4f}  "
                  f"HGB={macro.loc['HGB','mean']:.4f}±{macro.loc['HGB','std']:.4f}")

    thr_df = pd.DataFrame(thr_rows)
    thr_df.to_csv(OUTDIR / "07_threshold_sensitivity.csv", index=False)
    print(f"\nSaved → outputs/07_threshold_sensitivity.csv")

    # ── 5. BASELINE CLUSTERING ───────────────────────────────────────
    print("\n" + "=" * 70)
    print("SECTION 5 — Baseline clustering (KMeans, DBSCAN)")
    print("=" * 70)

    radio_cols = ["bright_ti4", "bright_ti5", "frp"]
    X_radio = dfv[radio_cols].fillna(0).values
    scaler  = StandardScaler()
    X_sc    = scaler.fit_transform(X_radio)

    # KMeans
    km = KMeans(n_clusters=3, random_state=42, n_init=10)
    km_lab = km.fit_predict(X_sc)
    km_ari = adjusted_rand_score(y, km_lab)
    print(f"\nKMeans (k=3)  ARI = {km_ari:.4f}")
    km_ct = pd.crosstab(pd.Series(y, name="true").map(CLASS_MAP),
                        pd.Series(km_lab, name="km_cluster"), margins=True)
    print(km_ct.to_string())

    # DBSCAN
    db = DBSCAN(eps=0.5, min_samples=10, n_jobs=-1)
    db_lab = db.fit_predict(X_sc)
    n_clust = len(set(db_lab)) - (1 if -1 in db_lab else 0)
    n_noise = int((db_lab == -1).sum())
    mask_ok = db_lab != -1
    db_ari  = adjusted_rand_score(y[mask_ok], db_lab[mask_ok]) if mask_ok.any() else 0.0
    print(f"\nDBSCAN (eps=0.5, min_samples=10)  clusters={n_clust}  "
          f"noise={n_noise} ({n_noise/len(y)*100:.1f}%)  ARI={db_ari:.4f}")
    db_ct = pd.crosstab(pd.Series(y, name="true").map(CLASS_MAP),
                        pd.Series(db_lab, name="db_cluster"), margins=True)
    print(db_ct.to_string())

    km_ct.to_csv(OUTDIR / "07_kmeans_crosstab.csv")
    db_ct.to_csv(OUTDIR / "07_dbscan_crosstab.csv")

    # ── PLOTS ────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("Generating plots …")
    print("=" * 70)

    # --- Plot A: grouped-CV full vs ablation bar chart ---
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("Grouped Spatial CV  —  Full Features vs Ablation "
                 "(no dist_to_osm_km)", fontsize=13, fontweight="bold")
    for ax_i, mdl in enumerate(["RF", "HGB"]):
        ax = axes[ax_i]
        x = np.arange(len(CLASS_NAMES))
        w = 0.35
        ff = [s_full.loc[(mdl, c), "f1_mean"] for c in CLASS_NAMES]
        fs = [s_full.loc[(mdl, c), "f1_std"]  for c in CLASS_NAMES]
        af = [s_abl.loc[(mdl, c), "f1_mean"]  for c in CLASS_NAMES]
        afs= [s_abl.loc[(mdl, c), "f1_std"]   for c in CLASS_NAMES]
        b1 = ax.bar(x - w/2, ff, w, yerr=fs, label="Full features",
                    color="#2196F3", alpha=.85, capsize=4)
        b2 = ax.bar(x + w/2, af, w, yerr=afs, label="No dist_to_osm_km",
                    color="#FF9800", alpha=.85, capsize=4)
        for b, v in zip(b1, ff):
            ax.text(b.get_x()+b.get_width()/2, b.get_height()+.02,
                    f"{v:.3f}", ha="center", fontsize=8)
        for b, v in zip(b2, af):
            ax.text(b.get_x()+b.get_width()/2, b.get_height()+.02,
                    f"{v:.3f}", ha="center", fontsize=8)
        ax.set_title(mdl); ax.set_ylabel("F1-Score")
        ax.set_xticks(x); ax.set_xticklabels(CLASS_NAMES, rotation=12, ha="right")
        ax.set_ylim(0, 1.15); ax.legend(); ax.grid(axis="y", alpha=.3)
    plt.tight_layout()
    plt.savefig(OUTDIR / "07_grouped_cv_comparison.png", dpi=150)
    print(f"Saved → outputs/07_grouped_cv_comparison.png")

    # --- Plot B: threshold sensitivity ---
    fig, ax = plt.subplots(figsize=(10, 6))
    fig.suptitle("Threshold Sensitivity — Grouped-CV Macro F1",
                 fontsize=13, fontweight="bold")
    markers = {"full": "o", "no_dist": "s"}
    colors  = {"RF": "#2196F3", "HGB": "#4CAF50"}
    for (mdl, feat), grp in thr_df.groupby(["model", "features"]):
        ls = "-" if feat == "full" else "--"
        ax.errorbar(grp["threshold_km"], grp["macro_f1_mean"],
                    yerr=grp["macro_f1_std"], fmt=ls+markers[feat],
                    color=colors[mdl], linewidth=2, capsize=4,
                    label=f"{mdl} ({feat})", alpha=.9)
    ax.set_xlabel("Distance threshold (km)"); ax.set_ylabel("Macro F1")
    ax.set_xticks([1.5, 2.0, 3.0]); ax.legend(fontsize=9); ax.grid(alpha=.3)
    plt.tight_layout()
    plt.savefig(OUTDIR / "07_threshold_sensitivity.png", dpi=150)
    print(f"Saved → outputs/07_threshold_sensitivity.png")

    # --- Plot C: clustering scatter ---
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("Radiometric Feature Space — True Labels vs Clustering",
                 fontsize=13, fontweight="bold")
    rng = np.random.RandomState(42)
    si  = rng.choice(len(X_sc), size=min(5000, len(X_sc)), replace=False)
    cpal = {0: "#FF6F00", 1: "#1565C0", 2: "#7B1FA2"}
    for cid, cn in CLASS_MAP.items():
        m = y[si] == cid
        axes[0].scatter(X_sc[si[m],0], X_sc[si[m],2], c=cpal[cid],
                        alpha=.3, s=5, label=cn)
    axes[0].set_title("True labels"); axes[0].legend(markerscale=3, fontsize=8)
    axes[0].set_xlabel("bright_ti4 (z)"); axes[0].set_ylabel("frp (z)")

    for k in range(3):
        m = km_lab[si] == k
        axes[1].scatter(X_sc[si[m],0], X_sc[si[m],2], alpha=.3, s=5,
                        label=f"Cluster {k}")
    axes[1].set_title(f"KMeans  ARI={km_ari:.3f}")
    axes[1].set_xlabel("bright_ti4 (z)"); axes[1].set_ylabel("frp (z)")
    axes[1].legend(markerscale=3, fontsize=8)

    udb = sorted(set(db_lab[si]))
    for k in udb[:10]:
        m = db_lab[si] == k
        lab = f"Noise" if k == -1 else f"Cl {k}"
        axes[2].scatter(X_sc[si[m],0], X_sc[si[m],2], alpha=(.1 if k==-1 else .3),
                        s=5, label=lab)
    axes[2].set_title(f"DBSCAN  ARI={db_ari:.3f}")
    axes[2].set_xlabel("bright_ti4 (z)"); axes[2].set_ylabel("frp (z)")
    if len(udb) <= 10: axes[2].legend(markerscale=3, fontsize=8)
    plt.tight_layout()
    plt.savefig(OUTDIR / "07_clustering.png", dpi=150)
    print(f"Saved → outputs/07_clustering.png")

    # ── 6. SUMMARY TABLE + FINDINGS ─────────────────────────────────
    print("\n" + "=" * 70)
    print("SECTION 6 — Summary table + findings")
    print("=" * 70)

    rows = []
    # original random split (from the recorded run)
    rows.append(dict(experiment="original_random_split", model="HGB",
        features="full (10)", threshold_km=2.0,
        veg_f1=0.9619, ind_f1=0.9806, other_f1=0.9505, macro_f1=0.9643,
        note="random 80/20 split — potential spatial leakage"))

    # grouped CV full
    for mdl in ["RF", "HGB"]:
        r = dict(experiment="grouped_cv", model=mdl,
                 features="full (10)", threshold_km=2.0)
        for ci, k in [(0,"veg_f1"),(1,"ind_f1"),(2,"other_f1")]:
            r[k] = s_full.loc[(mdl, CLASS_NAMES[ci]), "f1_mean"]
        r["macro_f1"] = s_full.loc[(mdl, "macro_avg"), "f1_mean"]
        r["note"] = "GroupKFold 5-fold on 0.1° blocks"
        rows.append(r)

    # grouped CV ablation
    for mdl in ["RF", "HGB"]:
        r = dict(experiment="grouped_cv_ablation", model=mdl,
                 features="ablation (9, no dist)", threshold_km=2.0)
        for ci, k in [(0,"veg_f1"),(1,"ind_f1"),(2,"other_f1")]:
            r[k] = s_abl.loc[(mdl, CLASS_NAMES[ci]), "f1_mean"]
        r["macro_f1"] = s_abl.loc[(mdl, "macro_avg"), "f1_mean"]
        r["note"] = "dist_to_osm_km removed"
        rows.append(r)

    # thresholds
    for _, tr in thr_df.iterrows():
        rows.append(dict(experiment=f"threshold_{tr['threshold_km']}km",
            model=tr["model"], features=tr["features"],
            threshold_km=tr["threshold_km"], macro_f1=tr["macro_f1_mean"],
            note=f"veg={tr['n_veg']} ind={tr['n_ind']} other={tr['n_other']}"))

    # clustering
    rows.append(dict(experiment="clustering", model="KMeans_k3",
        features="radiometric (3)", note=f"ARI={km_ari:.4f}"))
    rows.append(dict(experiment="clustering", model="DBSCAN_eps0.5",
        features="radiometric (3)",
        note=f"ARI={db_ari:.4f}  clusters={n_clust}  noise={n_noise}"))

    summary = pd.DataFrame(rows)
    summary.to_csv(OUTDIR / "07_summary.csv", index=False)
    print(summary.to_string())
    print(f"\nSaved → outputs/07_summary.csv")

    # ── findings text ──
    hgb_macro_full = s_full.loc[("HGB","macro_avg"),"f1_mean"]
    hgb_macro_abl  = s_abl.loc[("HGB","macro_avg"),"f1_mean"]
    lines = [
        "=" * 60,
        "VALIDATION FINDINGS",
        "=" * 60,
        "",
        "1. TOP-20 VALIDATION (merge bug fixed: Lat/Lon rounded to 2 dp)",
        f"   {len(op_locs)} of 20 most persistent locations are 'other_persistent'.",
    ]
    for _, r in op_locs.iterrows():
        lines.append(f"   • Rank {r.name}: ({r[lat_col]:.4f}, {r[lon_col]:.4f})  "
                     f"dist={r['dist_to_osm_km']:.3f} km  "
                     f"nearest: {r.get('nearest_osm_name','N/A')}")
    lines.append(f"   Remaining {20-len(op_locs)} are ≤ 2.0 km from a tagged OSM facility.")

    lines += [
        "",
        "2. GROUPED SPATIAL CV (full features, 0.1° blocks, 5-fold)",
        f"   HGB macro-F1 = {hgb_macro_full:.4f}"
        f"   (original random-split was 0.9643)",
        f"   Change: {hgb_macro_full - 0.9643:+.4f}",
    ]
    if hgb_macro_full < 0.9643 - 0.01:
        lines.append("   ⚠ Performance DROP after removing spatial leakage.")

    lines += [
        "",
        "3. ABLATION (without dist_to_osm_km)",
        f"   HGB macro-F1 = {hgb_macro_abl:.4f}  "
        f"(gap vs full: {hgb_macro_full - hgb_macro_abl:+.4f})",
    ]
    for cls in CLASS_NAMES:
        ff = s_full.loc[("HGB", cls), "f1_mean"]
        fa = s_abl.loc[("HGB", cls), "f1_mean"]
        lines.append(f"   {cls:20s}  full={ff:.4f}  abl={fa:.4f}  Δ={ff-fa:+.4f}")
    if hgb_macro_full - hgb_macro_abl > 0.05:
        lines.append("   → dist_to_osm_km carries substantial signal.")
    elif hgb_macro_full - hgb_macro_abl > 0.01:
        lines.append("   → dist_to_osm_km provides moderate improvement.")
    else:
        lines.append("   → Model is robust even without dist_to_osm_km.")

    lines += [
        "",
        "4. THRESHOLD SENSITIVITY",
    ]
    for _, tr in thr_df[thr_df["model"]=="HGB"].iterrows():
        lines.append(f"   {tr['threshold_km']} km  {tr['features']:8s}  "
                     f"macro-F1={tr['macro_f1_mean']:.4f} ± {tr['macro_f1_std']:.4f}")

    lines += [
        "",
        "5. BASELINE CLUSTERING (radiometric features only: bright_ti4, bright_ti5, frp)",
        f"   KMeans (k=3):  ARI = {km_ari:.4f}",
        f"   DBSCAN:        ARI = {db_ari:.4f}, {n_clust} clusters, {n_noise} noise",
    ]
    if km_ari < 0.1:
        lines.append("   → Radiometric features alone CANNOT separate the 3 classes.")
        lines.append("     Spatial / temporal context is essential for classification.")
    lines.append("")

    findings_text = "\n".join(lines)
    print("\n" + findings_text)
    with open(OUTDIR / "07_findings.txt", "w", encoding="utf-8") as f:
        f.write(findings_text)
    print(f"Saved → outputs/07_findings.txt")

    print("\n" + "=" * 70)
    print("[DONE]  All validation analyses complete.")
    print("=" * 70)


if __name__ == "__main__":
    main()
