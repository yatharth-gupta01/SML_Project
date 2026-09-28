"""
check_env.py
------------
Imports every package required by this project and prints its version.
Run this after activating your venv to confirm the environment is set up correctly.

Usage:
    python src/check_env.py
"""

import importlib
import sys


def get_version(package_name: str, attr: str = "__version__") -> str:
    """Return the version string for an installed package, or a fallback message."""
    try:
        mod = importlib.import_module(package_name)
        return getattr(mod, attr, "version attr not found")
    except ImportError as exc:
        return f"NOT INSTALLED ({exc})"


# Map friendly display names → (import name, version attribute)
PACKAGES = [
    ("pandas",       "pandas",        "__version__"),
    ("geopandas",    "geopandas",     "__version__"),
    ("shapely",      "shapely",       "__version__"),
    ("requests",     "requests",      "__version__"),
    ("scikit-learn", "sklearn",       "__version__"),
    ("folium",       "folium",        "__version__"),
    ("matplotlib",   "matplotlib",    "__version__"),
    ("seaborn",      "seaborn",       "__version__"),
    ("osmnx",        "osmnx",         "__version__"),
    ("jupyter",      "jupyter_core",  "__version__"),
]

COL_W = 14  # column width for alignment

def main() -> None:
    print("\n" + "=" * 45)
    print("  [ENV CHECK]  NASA FIRMS Classifier")
    print("=" * 45)
    print(f"  Python : {sys.version}")
    print("-" * 45)
    print(f"  {'Package':<{COL_W}}  Version")
    print(f"  {'-'*COL_W}  {'-'*20}")

    all_ok = True
    for display, import_name, version_attr in PACKAGES:
        version = get_version(import_name, version_attr)
        status = "OK" if "NOT INSTALLED" not in version else "XX"
        if "NOT INSTALLED" in version:
            all_ok = False
        print(f"  {status}  {display:<{COL_W}}  {version}")

    print("=" * 45)
    if all_ok:
        print("  [PASS]  All packages imported successfully!")
    else:
        print("  [FAIL]  Some packages are missing. Run:")
        print("          pip install -r requirements.txt")
    print("=" * 45 + "\n")


if __name__ == "__main__":
    main()
