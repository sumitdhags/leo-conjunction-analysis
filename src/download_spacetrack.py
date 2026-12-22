"""Step 1: download the list of everything in orbit.

Inputs  : your Space-Track email and password
Outputs : data/spacetrack_*.tle             # TLEs, one file for each kind of object
          data/target.tle                   # TLE of target satellite
          data/spacetrack_download_log.txt  # when we downloaded and how many
Note    : Space-Track allows about one full download per hour, so a file
          downloaded within the last hour is reused.
"""
from datetime import datetime, timezone
from getpass import getpass
import json
import os
import sys
import time

import requests

from settings import DATA, TARGET_NORAD

SITE = "https://www.space-track.org"
# newest TLE of every object that is still in orbit and was seen in the last 30 days
QUESTION = ("/basicspacedata/query/class/gp/decay_date/null-val/epoch/%3Enow-30"
            "/orderby/norad_cat_id/format/json")
RAW = DATA / "spacetrack_raw.json"
FILES = {"PAYLOAD": "spacetrack_payload.tle", "ROCKET BODY": "spacetrack_rocket_body.tle",
         "DEBRIS": "spacetrack_debris.tle"}
OTHER = "spacetrack_unknown.tle"


def get_catalogue():
    """Get the full list, from the saved file or from the website.

    Input   : -
    Output  : a list with one record for each object
    """
    saved = RAW.exists()
    if "--from-raw" in sys.argv and not saved:
        raise SystemExit("There is no saved download yet. Run without --from-raw.")
    if saved and ("--from-raw" in sys.argv or time.time() - RAW.stat().st_mtime < 3600):
        print("Using the saved download.")
        return json.loads(RAW.read_text(encoding="utf-8"))

    user = os.environ.get("SPACETRACK_USER") or input("Space-Track email: ").strip()
    password = os.environ.get("SPACETRACK_PASS") or getpass("Space-Track password: ")
    with requests.Session() as web:
        reply = web.post(SITE + "/ajaxauth/login",
                         data={"identity": user, "password": password}, timeout=60)
        # A wrong password can still give an "OK" page, so we also read the text
        if reply.status_code != 200 or "Failed" in reply.text:
            raise SystemExit("Login failed. Check your email and password.")
        print("Logged in. Downloading (about a minute)...")
        reply = web.get(SITE + QUESTION, timeout=300)
    reply.raise_for_status()
    records = reply.json()
    if not isinstance(records, list) or not records or "TLE_LINE1" not in records[0]:
        raise SystemExit(f"Space-Track sent something unexpected: {str(records)[:200]}")
    RAW.write_text(json.dumps(records), encoding="utf-8")
    return records


def save_files(records):
    """Sort the records by kind and save them as TLE files.

    Input   : records = the list from get_catalogue
    Output  : nothing returned; files are written in data/
    """
    groups = {name: [] for name in [*FILES.values(), OTHER]}
    ours = None
    for rec in records:
        if not rec.get("TLE_LINE1") or not rec.get("TLE_LINE2"):
            continue
        text = f"{rec.get('OBJECT_NAME') or 'UNKNOWN'}\n{rec['TLE_LINE1']}\n{rec['TLE_LINE2']}\n"
        groups[FILES.get(rec.get("OBJECT_TYPE"), OTHER)].append(text)
        if int(rec["NORAD_CAT_ID"]) == TARGET_NORAD:
            ours = text

    when = datetime.fromtimestamp(RAW.stat().st_mtime, timezone.utc)
    notes = [f"Downloaded (UTC): {when:%Y-%m-%d %H:%M}", f"Query: {SITE}{QUESTION}"]
    for name, items in groups.items():
        (DATA / name).write_text("".join(items), encoding="utf-8")
        notes.append(f"{name}: {len(items)} objects")
    (DATA / "spacetrack_download_log.txt").write_text("\n".join(notes) + "\n", encoding="utf-8")
    print("\n".join(notes))

    if ours is None:
        raise SystemExit(f"Target satellite {TARGET_NORAD} is not in the download.")
    (DATA / "target.tle").write_text(ours, encoding="utf-8")
    print("Target satellite, saved in target.tle:", ours.splitlines()[0])


if __name__ == "__main__":
    DATA.mkdir(parents=True, exist_ok=True)
    save_files(get_catalogue())