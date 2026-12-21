"""Shortlist catalogue objects that come closest to the target over 30 days.

Outputs:
  outputs/results/shortlist_funnel.txt  counts after each filter
  outputs/results/shortlist.csv         the kept objects with their minimum distance
  data/shortlist.tle                    TLEs of the kept objects (input for Task 1 and 2)
"""
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sgp4.api import Satrec, SatrecArray

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "outputs" / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

MU = 398600.4418  # km^3/s^2
RE = 6378.137     # km

# Settings (state these in the report)
CATALOG_FILES = ["spacetrack_payload.tle", "spacetrack_rocket_body.tle",
                 "spacetrack_debris.tle", "spacetrack_unknown.tle"]
EXCLUDE_NAME_PREFIXES = ["STARLINK", "KUIPER", "GEESAT", "ONEWEB", "TBA"]  # manoeuvring constellations, target's siblings, unidentified objects
MAX_EPOCH_AGE_DAYS = 30
ALT_PAD_KM = 50.0
DAYS = 30
STEP_S = 20
N_KEEP = 25
CHUNK = 20  # objects propagated at once (keeps memory under about 100 MB)


def read_tle(path):
    """Return a list of (name, line1, line2) from a 3-line TLE file."""
    lines = [l.rstrip() for l in path.read_text().splitlines() if l.strip()]
    objs, i = [], 0
    while i < len(lines) - 2:
        if lines[i + 1].startswith("1 ") and lines[i + 2].startswith("2 "):
            objs.append((lines[i].strip(), lines[i + 1], lines[i + 2]))
            i += 3
        else:
            i += 1
    return objs


def perigee_apogee(sat):
    """Perigee and apogee altitude in km from the TLE mean elements."""
    n = sat.no_kozai / 60.0              # rad/min -> rad/s
    a = (MU / n ** 2) ** (1.0 / 3.0)     # km
    return a * (1 - sat.ecco) - RE, a * (1 + sat.ecco) - RE


def main():
    t0 = time.time()

    # Target
    name_t, l1_t, l2_t = read_tle(DATA / "target.tle")[0]
    tsat = Satrec.twoline2rv(l1_t, l2_t)
    t_peri, t_apo = perigee_apogee(tsat)
    t_epoch = tsat.jdsatepoch + tsat.jdsatepochF
    print(f"Target: {name_t} ({tsat.satnum}), {t_peri:.1f}-{t_apo:.1f} km")

    # 1. Pool, without duplicates and without the target
    pool = {}
    for fname in CATALOG_FILES:
        path = DATA / fname
        if not path.exists():
            print(f"  missing {fname}, skipped")
            continue
        for name, l1, l2 in read_tle(path):
            sat = Satrec.twoline2rv(l1, l2)
            if sat.satnum != tsat.satnum:
                pool[sat.satnum] = (name, l1, l2, sat, fname)

    rows = []
    for norad, (name, l1, l2, sat, src) in pool.items():
        peri, apo = perigee_apogee(sat)
        age = abs(t_epoch - (sat.jdsatepoch + sat.jdsatepochF))
        rows.append(dict(norad=norad, name=name, source=src,
                         perigee_km=peri, apogee_km=apo,
                         epoch_age_days=age))
    df = pd.DataFrame(rows)
    funnel = [("Pool (unique, without target)", len(df))]

    # 2. Stale filter
    df = df[df.epoch_age_days <= MAX_EPOCH_AGE_DAYS]
    funnel.append((f"Epoch within {MAX_EPOCH_AGE_DAYS} days", len(df)))

    # 3. Exclude frequent manoeuvrers
    for prefix in EXCLUDE_NAME_PREFIXES:
        df = df[~df["name"].str.upper().str.startswith(prefix)]
    funnel.append((f"Excluding {EXCLUDE_NAME_PREFIXES}", len(df)))

    # 4. Perigee/apogee filter
    lo, hi = t_peri - ALT_PAD_KM, t_apo + ALT_PAD_KM
    df = df[(df.perigee_km <= hi) & (df.apogee_km >= lo)].copy()
    funnel.append((f"Altitude overlap {lo:.0f}-{hi:.0f} km", len(df)))

    # 5. Coarse screening over 30 days
    off = np.arange(0, DAYS * 86400, STEP_S) / 86400.0   # days
    fr_all = tsat.jdsatepochF + off
    jd = tsat.jdsatepoch + np.floor(fr_all)
    fr = fr_all - np.floor(fr_all)
    e_t, r_t, _ = tsat.sgp4_array(jd, fr)
    r_t[e_t != 0] = np.nan

    ids = df.norad.tolist()
    min_d = np.full(len(ids), np.nan)
    t_min = np.full(len(ids), np.nan)
    print(f"Screening {len(ids)} objects over {DAYS} days at {STEP_S} s...")
    for k in range(0, len(ids), CHUNK):
        chunk = ids[k:k + CHUNK]
        arr = SatrecArray([pool[i][3] for i in chunk])
        e, r, _ = arr.sgp4(jd, fr)                 # (n, t), (n, t, 3)
        d = np.linalg.norm(r - r_t[None, :, :], axis=2)
        d[e != 0] = np.nan
        for j in range(len(chunk)):
            if np.all(np.isnan(d[j])):
                continue
            idx = int(np.nanargmin(d[j]))
            min_d[k + j] = d[j, idx]
            t_min[k + j] = off[idx]
        done = min(k + CHUNK, len(ids))
        if done % 100 == 0 or done == len(ids):
            print(f"  {done}/{len(ids)} done")

    df["min_dist_km"] = min_d
    df["t_min_days"] = t_min
    df = df.dropna(subset=["min_dist_km"])
    funnel.append(("Propagated without SGP4 errors", len(df)))

    # 6. Rank and keep
    df = df.sort_values("min_dist_km").head(N_KEEP)
    funnel.append((f"Kept: closest {N_KEEP}", len(df)))

    # Save results
    df.to_csv(RESULTS / "shortlist.csv", index=False, float_format="%.3f")
    with open(DATA / "shortlist.tle", "w") as f:
        for norad in df.norad:
            name, l1, l2, _, _ = pool[norad]
            f.write(f"{name}\n{l1}\n{l2}\n")
    with open(RESULTS / "shortlist_funnel.txt", "w") as f:
        for label, n in funnel:
            f.write(f"{label}: {n}\n")

    print("\nFunnel:")
    for label, n in funnel:
        print(f"  {label}: {n}")
    print("\nKept objects:")
    print(df[["norad", "name", "source", "perigee_km", "apogee_km",
              "min_dist_km", "t_min_days"]].to_string(index=False))
    print(f"\nSource mix: {df.source.value_counts().to_dict()}")
    print(f"Done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()