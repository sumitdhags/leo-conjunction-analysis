"""Download TLE data from CelesTrak and save it in data/."""
from pathlib import Path
import sys
import time
import requests

DATA = Path(__file__).resolve().parent.parent / "data"
DATA.mkdir(exist_ok=True)

BASE = "https://celestrak.org/NORAD/elements/gp.php"

# TARGET_NORAD = 39451  # Swarm-B
TARGET_NORAD = 65718    # GEESAT-6

GROUPS = [
    "active",              # all active satellites
    "cosmos-2251-debris",
    "iridium-33-debris",
    "fengyun-1c-debris",
]


HEADERS = {"User-Agent": "leo-conjunction-assessment (student project)"}
MAX_AGE_H = 6  # don't re-download a catalogue file younger than this


def download(params, filename, force=False):
    path = DATA / filename
    if path.exists() and not force and "--force" not in sys.argv:
        age_h = (time.time() - path.stat().st_mtime) / 3600
        if age_h < MAX_AGE_H:
            print(f"  {filename} is {age_h:.1f} h old, kept (use --force to re-download)")
            return
    r = requests.get(BASE, params={**params, "FORMAT": "tle"},
                     headers=HEADERS, timeout=60)
    if r.status_code == 403:
        print(f"  403 Forbidden for {filename}: CelesTrak is limiting downloads "
              "from your connection. Keep the file you have, or wait a few hours.")
        return
    r.raise_for_status()
    text = r.text.strip()
    if not text or "No GP data found" in text:
        print(f"  no data for {params}")
        return
    (DATA / filename).write_text(text + "\n")
    n = len(text.splitlines()) // 3
    print(f"  saved {filename}: {n} objects")


if __name__ == "__main__":
    print("Downloading target...")
    download({"CATNR": TARGET_NORAD}, "target.tle", force=True)
    if "--target-only" in sys.argv:
        print("Target only: catalogue files left unchanged.")
    else:
        for g in GROUPS:
            print(f"Downloading group {g}...")
            download({"GROUP": g}, f"{g}.tle")
    print("Done. Files are in", DATA)