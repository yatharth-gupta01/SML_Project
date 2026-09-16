# Industrial Fire Detection & Classification

A machine learning pipeline that classifies NASA FIRMS satellite thermal-anomaly points as **industrial fires** vs other fire types (agricultural burning, wildfire, gas flares), enriched with OpenStreetMap infrastructure data as geospatial features.

---

## 🛰️ Project Overview

NASA's Fire Information for Resource Management System (FIRMS) provides near-real-time satellite detections of thermal anomalies worldwide. Not all detections are wildfires — industrial sites (steel mills, refineries, power plants) and gas flares produce persistent heat signatures that appear identically in raw satellite data.

This project builds a classifier that:
1. Downloads FIRMS active fire / thermal anomaly data via the FIRMS API.
2. Queries OpenStreetMap (via `osmnx`) for nearby industrial infrastructure (factories, refineries, power stations, etc.).
3. Engineers spatial features (distance to nearest OSM industrial tag, point density, FRP magnitude, persistence, etc.).
4. Trains a supervised ML model (Random Forest baseline → gradient boosting) to label each detection.
5. Visualises results on interactive maps with `folium`.

---

## 📁 Folder Structure

```
SML project/
│
├── data/
│   ├── raw/            ← Downloaded FIRMS CSV/GeoJSON and raw OSM extracts
│   └── processed/      ← Cleaned data, feature matrices, train/test splits
│
├── notebooks/          ← Exploratory Jupyter notebooks (EDA, feature engineering, model eval)
│
├── src/                ← Reusable Python modules (data loaders, feature builders, model utils)
│
├── outputs/            ← Saved maps (HTML), charts (PNG/SVG), and model artefacts (.pkl)
│
├── requirements.txt    ← Python package dependencies
├── .gitignore          ← Excludes venv, cache, and large data files
└── README.md           ← This file
```

---

## ⚙️ Setup Instructions

### 1. Clone / navigate to the project

```bash
cd "d:/SML project"
```

### 2. Create and activate the virtual environment

```bash
# Create venv
python -m venv venv

# Activate on Windows (PowerShell)
.\venv\Scripts\Activate.ps1

# Activate on Windows (CMD)
venv\Scripts\activate.bat

# Activate on macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Verify the environment

```bash
python src/check_env.py
```

A successful run prints the version of every installed package.

### 5. Launch Jupyter

```bash
jupyter notebook notebooks/
```

---

## 🔑 Key Dependencies

| Package | Role |
|---|---|
| `pandas` | Tabular data manipulation |
| `geopandas` | Geospatial dataframes & vector ops |
| `shapely` | Geometry primitives (Point, Polygon) |
| `osmnx` | OpenStreetMap data download & graph analysis |
| `scikit-learn` | ML models, preprocessing, evaluation |
| `folium` | Interactive web maps |
| `matplotlib` / `seaborn` | Static plotting & EDA charts |
| `requests` | FIRMS API calls |
| `jupyter` | Notebook interface |

---

## 📊 Data Sources

- **NASA FIRMS** — https://firms.modaps.eosdis.nasa.gov/api/  
  Requires a free MAP_KEY (register at the link above).
- **OpenStreetMap** — accessed programmatically via `osmnx` (no key required).

---

## 🚀 Workflow (planned)

```
01_fetch_firms.ipynb      ← Download FIRMS data for target region & date range
02_fetch_osm.ipynb        ← Pull OSM industrial layers around detection points
03_feature_engineering.ipynb ← Spatial join, distance features, temporal features
04_modelling.ipynb        ← Train / evaluate classifier
05_visualise.ipynb        ← Interactive map of classified detections
```
