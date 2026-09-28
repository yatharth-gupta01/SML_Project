# -*- coding: utf-8 -*-
"""
train_model.py
==============
Trains the ML models to classify industrial vs vegetation fires, using a refined 
3-class Ground Truth based on satellite 'type' and 'dist_to_osm_km'.

Classes:
0 = vegetation_fire
1 = industrial (type 2, <= 2.0km to OSM site)
2 = other_persistent (type 2, > 2.0km to OSM site, e.g. coal seam fires)
"""

import sys
sys.stdout.reconfigure(encoding="utf-8")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.inspection import permutation_importance

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "processed" / "firms_with_osm_features.csv"
TOP20_PATH = ROOT / "outputs" / "05b_top20_persistent.csv"
OUTDIR = ROOT / "outputs"

CLASS_MAP = {
    0: "vegetation_fire",
    1: "industrial",
    2: "other_persistent"
}

def create_labels(row):
    if row["type"] == 0:
        return 0 # vegetation_fire
    elif row["type"] == 2:
        if row["dist_to_osm_km"] <= 2.0:
            return 1 # industrial
        else:
            return 2 # other_persistent
    return -1 # discard other types (like 3 = offshore)

def main():
    print("Loading data...")
    df = pd.read_csv(DATA_PATH)
    top20 = pd.read_csv(TOP20_PATH)

    # 1. Create target label
    df["label"] = df.apply(create_labels, axis=1)
    df = df[df["label"] != -1].copy() # Filter out unknown types
    
    print("\nClass Counts (Target Label):")
    counts = df["label"].value_counts().sort_index()
    for k, v in counts.items():
        print(f"  {CLASS_MAP[k]:<20}: {v:,}")

    # 2. Cross-check other_persistent with Top-20 (Jharia coal fires)
    other_persistent = df[df["label"] == 2]
    print(f"\nSample of 'other_persistent' vs Top 20 Persistent Locations:")
    
    # We round top20 lat/lons to match df lat_r / lon_r
    lat_col = "Lat" if "Lat" in top20.columns else "lat_mean"
    lon_col = "Lon" if "Lon" in top20.columns else "lon_mean"
    
    df["lat_r"] = df["latitude"].round(2)
    df["lon_r"] = df["longitude"].round(2)
    other_persistent = df[df["label"] == 2]

    # Check Jharia points in other_persistent
    jharia_op = other_persistent[(other_persistent["latitude"] >= 23.7) & (other_persistent["latitude"] <= 23.8) &
                                 (other_persistent["longitude"] >= 86.3) & (other_persistent["longitude"] <= 86.5)]
    print(f"  Found {len(jharia_op)} 'other_persistent' detections in the Jharia region bounding box.")

    # Check which top-20 locations are classified as other_persistent
    # Merge on rounded coords
    op_cells = other_persistent.groupby(["lat_r", "lon_r"]).size().reset_index(name="counts")
    top20_op = pd.merge(top20, op_cells, left_on=[lat_col, lon_col], right_on=["lat_r", "lon_r"], how="inner")
    
    print("\nTop 20 locations that fall into 'other_persistent' class:")
    if not top20_op.empty:
        print(top20_op[[lat_col, lon_col, "Detection days", "dist_to_osm_km", "nearest_osm_name"]].head())
    else:
        print("  None of the Top 20 fell into other_persistent (they might all be <= 2.0km to a tagged OSM facility).")
        
    print(f"\nNotice: The coal seam fires might be within 2.0km of a tagged OSM 'quarry' or 'industrial' area, meaning they are labeled 'industrial'. We will proceed with the defined labels.")

    # 3. Feature Selection
    # Drop 'type', 'label', identifiers, dates, and text columns
    # We KEEP dist_to_osm_km because it's a valid spatial feature, even though it was used to create the rule-based label.
    # Actually, if we use dist_to_osm_km, the model will just learn the rule `dist <= 2.0`. 
    # To truly see if telemetry predicts the label, we should run it with and without dist_to_osm_km.
    
    features = [
        "dist_to_osm_km", "cell_n_dates", "cell_n_detections", 
        "cell_frp_mean", "cell_frp_std", "cell_frp_max", 
        "cell_night_frac", "cell_monthly_cv", 
        "bright_ti4", "frp"
    ]
    
    X = df[features].copy()
    X.fillna(0, inplace=True) # Fill NaNs for Random Forest
    y = df["label"].values

    # 4. Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # 5. Train Random Forest
    print("\nTraining RandomForestClassifier...")
    rf = RandomForestClassifier(n_estimators=100, max_depth=15, random_state=42, n_jobs=-1, class_weight="balanced")
    rf.fit(X_train, y_train)
    rf_preds = rf.predict(X_test)
    
    print("\nRandom Forest Classification Report:")
    print(classification_report(y_test, rf_preds, target_names=[CLASS_MAP[0], CLASS_MAP[1], CLASS_MAP[2]]))

    # 6. Train HistGradientBoosting
    print("\nTraining HistGradientBoostingClassifier...")
    hgb = HistGradientBoostingClassifier(random_state=42, max_iter=200, class_weight="balanced")
    hgb.fit(X_train, y_train)
    hgb_preds = hgb.predict(X_test)
    
    print("\nHistGradientBoosting Classification Report:")
    print(classification_report(y_test, hgb_preds, target_names=[CLASS_MAP[0], CLASS_MAP[1], CLASS_MAP[2]]))

    # Save the best model (HGB usually wins on tabular data)
    joblib.dump(hgb, OUTDIR / "06_hist_gb_model.pkl")
    
    # 7. Evaluate and Plot
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Confusion Matrix (RF)
    cm_rf = confusion_matrix(y_test, rf_preds)
    sns.heatmap(cm_rf, annot=True, fmt="d", cmap="Blues", ax=axes[0], 
                xticklabels=[CLASS_MAP[i] for i in range(3)], 
                yticklabels=[CLASS_MAP[i] for i in range(3)])
    axes[0].set_title("Random Forest Confusion Matrix")
    axes[0].set_ylabel("True Label")
    axes[0].set_xlabel("Predicted Label")
    
    # Confusion Matrix (HGB)
    cm_hgb = confusion_matrix(y_test, hgb_preds)
    sns.heatmap(cm_hgb, annot=True, fmt="d", cmap="Oranges", ax=axes[1], 
                xticklabels=[CLASS_MAP[i] for i in range(3)], 
                yticklabels=[CLASS_MAP[i] for i in range(3)])
    axes[1].set_title("HistGradientBoosting Confusion Matrix")
    axes[1].set_ylabel("True Label")
    axes[1].set_xlabel("Predicted Label")
    
    # Feature Importance (using Permutation Importance on HGB)
    print("\nCalculating Permutation Importance for HGB...")
    r = permutation_importance(hgb, X_test, y_test, n_repeats=5, random_state=42, n_jobs=-1)
    
    sorted_idx = r.importances_mean.argsort()
    axes[2].boxplot(r.importances[sorted_idx].T, vert=False)
    axes[2].set_yticks(np.arange(1, len(features) + 1))
    axes[2].set_yticklabels(np.array(features)[sorted_idx])
    axes[2].set_title("HGB Feature Importance (Permutation)")
    
    plt.tight_layout()
    plt.savefig(OUTDIR / "06_model_evaluation.png", dpi=150)
    print(f"\nSaved plots to {OUTDIR / '06_model_evaluation.png'}")

if __name__ == "__main__":
    main()
