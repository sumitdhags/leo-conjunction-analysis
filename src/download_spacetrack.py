"""Download the full public catalogue from Space-Track and save it as TLE files in data/.

One login and one data request per run, at most once per hour (Space-Track rule for the gp class).

Outputs:
  data/spacetrack_raw.json           raw download (kept out of Git)
  data/spacetrack_payload.tle        payloads
  data/spacetrack_rocket_body.tle    rocket bodies
  data/spacetrack_debris.tle         debris
  data/spacetrack_unknown.tle        objects of unknown type
  data/spacetrack_target.tle         the target only
  data/spacetrack_download_log.txt   query, download time and counts (for the report)

Options:
  --write-target   also overwrite data/target.tle with the Space-Track target TLE
  --from-raw       rebuild the TLE files from the saved raw JSON without downloading
"""
from datetime import datetime, timezone
from getpass import getpass
from pathlib import Path
import json
import os
import sys
import time

import requests

DATA = Path(__file__).resolve().parent.parent / "data"
DATA.mkdir(exist_ok=True)

BASE = "https://www.space-track.org"
LOGIN_URL = BASE + "/ajaxauth/login"
LOGOUT_URL = BASE + "/ajaxauth/logout"
QUERY = ("/basicspacedata/query/class/gp/decay_date/null-val/epoch/%3Enow-30"
         "/orderby/norad_cat_id/format/json")

TARGET_NORAD = 65718            # same target as data/target.tle
RAW = DATA / "spacetrack_raw.json"
LOG = DATA / "spacetrack_download_log.txt"
MIN_AGE_S = 3600                # Space-Track: gp at most about once per hour

TYPE_FILES = {
    "PAYLOAD": "spacetrack_payload.tle",
    "ROCKET BODY": "spacetrack_rocket_body.tle",
    "DEBRIS": "spacetrack_debris.tle",
}
OTHER_FILE = "spacetrack_unknown.tle"


def credentials():
    """Email and password from environment variables, or asked for in the terminal."""
    user = os.environ.get("SPACETRACK_USER") or input("Space-Track email: ").strip()
    pw = os.environ.get("SPACETRACK_PASS") or getpass("Space-Track password: ")
    return user, pw


def download():
    """Log in, download the catalogue as JSON, log out. Returns the list of records."""
    if RAW.exists():
        age_s = time.time() - RAW.stat().st_mtime
        if age_s < MIN_AGE_S:
            print(f"Last download was {age_s / 60:.0f} min ago. Space-Track allows about one per hour,")
            print("so the saved file is used instead. Run again after an hour for fresh data.")
            return json.loads(RAW.read_text(encoding="utf-8"))

    user, pw = credentials()
    with requests.Session() as s:
        s.headers["User-Agent"] = "leo-conjunction-assessment (student project)"
        r = s.post(LOGIN_URL, data={"identity": user, "password": pw}, timeout=60)
        # A failed login can still return status 200, so check the text and the cookie too
        if r.status_code != 200 or "Failed" in r.text or not s.cookies:
            sys.exit("Login failed. Check the email and password, and that the account is approved.")
        print("Logged in. Downloading the catalogue (this can take a minute or two)...")
        r = s.get(BASE + QUERY, timeout=300)
        try:
            s.get(LOGOUT_URL, timeout=30)
        except requests.RequestException:
            pass

    if r.status_code != 200:
        sys.exit(f"Download failed: HTTP {r.status_code}: {r.text[:300]}")
    try:
        records = r.json()
    except ValueError:
        sys.exit(f"The reply was not JSON: {r.text[:300]}")
    if not isinstance(records, list) or not records:
        sys.exit(f"Unexpected reply (often a rate limit message): {str(records)[:300]}")

    RAW.write_text(json.dumps(records), encoding="utf-8")
    return records


def write_files(records):
    """Split the records into TLE files by object type, plus a target file and a log."""
    groups = {f: [] for f in list(TYPE_FILES.values()) + [OTHER_FILE]}
    target, skipped = [], 0

    for rec in records:
        l1, l2 = rec.get("TLE_LINE1"), rec.get("TLE_LINE2")
        if not l1 or not l2:          # catalogue numbers above 99999 have no TLE lines
            skipped += 1
            continue
        name = (rec.get("OBJECT_NAME") or "UNKNOWN").strip()
        entry = f"{name}\n{l1.strip()}\n{l2.strip()}\n"
        groups[TYPE_FILES.get(rec.get("OBJECT_TYPE"), OTHER_FILE)].append(entry)
        if int(rec["NORAD_CAT_ID"]) == TARGET_NORAD:
            target.append(entry)

    lines = [
        f"Downloaded (UTC): {datetime.fromtimestamp(RAW.stat().st_mtime, timezone.utc):%Y-%m-%d %H:%M}",
        f"Query: {BASE}{QUERY}",
        f"Records: {len(records)}; without TLE lines (skipped): {skipped}",
    ]
    print("Files written in data/:")
    for fname, entries in groups.items():
        (DATA / fname).write_text("".join(entries))
        print(f"  {fname}: {len(entries)} objects")
        lines.append(f"{fname}: {len(entries)}")

    if target:
        (DATA / "spacetrack_target.tle").write_text(target[0])
        print(f"  spacetrack_target.tle: {target[0].splitlines()[0]}")
        if "--write-target" in sys.argv:
            (DATA / "target.tle").write_text(target[0])
            print("  target.tle replaced with the Space-Track version")
    else:
        print(f"  WARNING: target {TARGET_NORAD} not found (TLE older than 30 days, or wrong number?)")
        lines.append(f"Target {TARGET_NORAD}: not found")

    print(f"Skipped (no TLE lines): {skipped}")
    LOG.write_text("\n".join(lines) + "\n")
    print(f"Log: {LOG.name}")


if __name__ == "__main__":
    if "--from-raw" in sys.argv:
        if not RAW.exists():
            sys.exit("No saved raw file yet. Run once without --from-raw first.")
        records = json.loads(RAW.read_text(encoding="utf-8"))
    else:
        records = download()
    write_files(records)