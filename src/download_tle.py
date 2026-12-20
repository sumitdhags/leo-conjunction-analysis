"""Download TLE data from CelesTrak and save it in data/."""
from pathlib import Path
import requests

DATA = Path(__file__).resolve().parent.parent / "data"
DATA.mkdir(exist_ok=True)

BASE = "https://celestrak.org/NORAD/elements/gp.php"

TARGET_NORAD = 39451  # Swarm-B; check the printed name

GROUPS = [
    "active",              # all active satellites
    "cosmos-2251-debris",
    "iridium-33-debris",
    "fengyun-1c-debris",
]


def download(params, filename):
    r = requests.get(BASE, params={**params, "FORMAT": "tle"}, timeout=60)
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
    download({"CATNR": TARGET_NORAD}, "target.tle")
    for g in GROUPS:
        print(f"Downloading group {g}...")
        download({"GROUP": g}, f"{g}.tle")
    print("Done. Files are in", DATA)