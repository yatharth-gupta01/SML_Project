"""
fetch_firms.py
==============
Downloads NASA FIRMS VIIRS thermal-anomaly detections for the
Jharkhand-Odisha-West Bengal industrial belt for the full year 2025,
using both VIIRS S-NPP and VIIRS NOAA-20 Standard Product sources.

API cap: max 5 days per request  →  we chunk the year into 5-day windows.
Combined data is deduplicated and saved to data/raw/firms_2025.csv.

Usage:
    python src/fetch_firms.py

Requirements:
    .env file in the project root with:
        FIRMS_MAP_KEY=<your_key>
"""

import os
import sys
import time
import logging
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

# Bounding box: west, south, east, north
# Covers Dhanbad, Bokaro, Jamshedpur (JH), Rourkela (OD), Durgapur (WB)
BBOX = {
    "west":  84.5,
    "south": 21.8,
    "east":  87.8,
    "north": 24.3,
}
BBOX_STR = f"{BBOX['west']},{BBOX['south']},{BBOX['east']},{BBOX['north']}"

START_DATE = date(2025, 1, 1)
END_DATE   = date(2025, 12, 31)
CHUNK_DAYS = 5          # API maximum per request

# Both Standard Product (SP) sources for full 2025 archive
SOURCES = [
    "VIIRS_SNPP_SP",
    "VIIRS_NOAA20_SP",
]

BASE_URL   = "https://firms.modaps.eosdis.nasa.gov/api/area/csv"
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
OUTPUT_CSV = OUTPUT_DIR / "firms_2025.csv"

RETRY_LIMIT   = 3       # retries per chunk on HTTP error
RETRY_DELAY_S = 10      # seconds to wait between retries
REQUEST_DELAY_S = 0.5   # polite pause between successful requests

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def date_chunks(start: date, end: date, chunk: int):
    """Yield (chunk_start, n_days) tuples covering [start, end] inclusive."""
    current = start
    while current <= end:
        remaining = (end - current).days + 1
        n = min(chunk, remaining)
        yield current, n
        current += timedelta(days=n)


def build_url(map_key: str, source: str, bbox: str, n_days: int, start: date) -> str:
    return f"{BASE_URL}/{map_key}/{source}/{bbox}/{n_days}/{start.isoformat()}"


def fetch_chunk(url: str) -> pd.DataFrame | None:
    """
    Fetch one CSV chunk from the FIRMS API.
    Returns a DataFrame on success, None on unrecoverable error.
    """
    for attempt in range(1, RETRY_LIMIT + 1):
        try:
            resp = requests.get(url, timeout=60)
            if resp.status_code == 200:
                if resp.text.strip().startswith("latitude"):  # valid CSV header
                    from io import StringIO
                    return pd.read_csv(StringIO(resp.text))
                else:
                    # API returned an error message body (not CSV)
                    log.warning("Non-CSV response (attempt %d): %s", attempt, resp.text[:200])
            elif resp.status_code == 429:
                wait = int(resp.headers.get("Retry-After", 60))
                log.warning("Rate-limited. Sleeping %ds before retry %d…", wait, attempt)
                time.sleep(wait)
            else:
                log.warning("HTTP %d on attempt %d: %s", resp.status_code, attempt, url)
        except requests.RequestException as exc:
            log.warning("Request error attempt %d: %s", attempt, exc)

        if attempt < RETRY_LIMIT:
            time.sleep(RETRY_DELAY_S)

    log.error("All %d attempts failed for: %s", RETRY_LIMIT, url)
    return None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    # -- Load API key from .env -------------------------------------------------
    env_path = Path(__file__).resolve().parent.parent / ".env"
    load_dotenv(dotenv_path=env_path)
    map_key = os.getenv("FIRMS_MAP_KEY", "").strip()
    if not map_key:
        log.error("FIRMS_MAP_KEY not found. Add it to your .env file.")
        sys.exit(1)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # -- Build full chunk list --------------------------------------------------
    chunks = list(date_chunks(START_DATE, END_DATE, CHUNK_DAYS))
    total_requests = len(chunks) * len(SOURCES)
    log.info("Bounding box : %s", BBOX_STR)
    log.info("Date range   : %s  →  %s", START_DATE, END_DATE)
    log.info("Sources      : %s", ", ".join(SOURCES))
    log.info("Chunk size   : %d days  →  %d chunks × %d sources = %d total requests",
             CHUNK_DAYS, len(chunks), len(SOURCES), total_requests)

    # -- Fetch all chunks -------------------------------------------------------
    all_frames: list[pd.DataFrame] = []
    req_num = 0

    for source in SOURCES:
        log.info("--- Source: %s ---", source)
        for chunk_start, n_days in chunks:
            req_num += 1
            url = build_url(map_key, source, BBOX_STR, n_days, chunk_start)
            chunk_end = chunk_start + timedelta(days=n_days - 1)
            log.info("[%3d/%d]  %s  %s → %s  (%d days)",
                     req_num, total_requests, source, chunk_start, chunk_end, n_days)

            df = fetch_chunk(url)
            if df is not None and not df.empty:
                df["source"] = source          # tag which satellite
                all_frames.append(df)
                log.info("         -> %d detections", len(df))
            elif df is not None and df.empty:
                log.info("         -> 0 detections (no fire activity in window)")

            time.sleep(REQUEST_DELAY_S)

    # -- Combine & deduplicate --------------------------------------------------
    if not all_frames:
        log.error("No data downloaded. Check your API key and network connection.")
        sys.exit(1)

    log.info("Combining %d chunks…", len(all_frames))
    combined = pd.concat(all_frames, ignore_index=True)
    log.info("Total rows before dedup : %d", len(combined))

    # Deduplicate: same lat/lon/acq_date/acq_time across sources counts once
    dedup_cols = ["latitude", "longitude", "acq_date", "acq_time"]
    combined.drop_duplicates(subset=dedup_cols, keep="first", inplace=True)
    log.info("Total rows after dedup  : %d", len(combined))

    # -- Save ------------------------------------------------------------------
    combined.to_csv(OUTPUT_CSV, index=False)
    log.info("Saved -> %s", OUTPUT_CSV)
    log.info("Columns: %s", list(combined.columns))

    # -- Quick summary ---------------------------------------------------------
    log.info("=" * 55)
    log.info("FIRMS 2025 Download Summary")
    log.info("  Date range   : %s  ->  %s", combined["acq_date"].min(), combined["acq_date"].max())
    log.info("  Total points : %d", len(combined))
    log.info("  By source    :")
    for src, grp in combined.groupby("source"):
        log.info("    %-22s : %d", src, len(grp))
    log.info("=" * 55)


if __name__ == "__main__":
    main()
