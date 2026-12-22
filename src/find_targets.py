"""(Optional): make a list of satellites we could choose as our target.

Inputs  : data/spacetrack_payload.tle               # from download_spacetrack.py
Outputs : outputs/results/target_candidates.csv     # satellites that fit the criteria

Note    : the list also holds dead satellites. Before choosing one, check on the
          internet that it still works, and find its mass and size.
"""
import numpy as np
import pandas as pd
from sgp4.api import Satrec

from settings import DATA, RESULTS
from tle_utils import epoch_day, orbit_size, read_tle

# ---------- Criteria ----------
LOWEST_KM, HIGHEST_KM = 500, 900      # low Earth orbits
TILT_MIN, TILT_MAX = 40, 60           # degrees; tilts a PNT constellation could use
MAX_OVAL = 0.005                      # eccentricity
MAX_AGE_DAYS = 3                      # the TLE must be fresh

# Big constellations steer often so we skip the following as targets
SKIP = ("STARLINK", "KUIPER", "ONEWEB", "GUOWANG", "HULIANWANG", "QIANFAN", "YAOGAN",
        "FLOCK", "LEMUR", "ISS", "CSS", "TIANHE", "TBA", "OBJECT")


def main():
    """Test every satellite against the criteria and save the ones that fit."""
    path = DATA / "spacetrack_payload.tle"
    if not path.exists():
        raise SystemExit("data/spacetrack_payload.tle is missing. Run download_spacetrack.py first.")
    sats = [(name, line1, Satrec.twoline2rv(line1, line2)) for name, line1, line2 in read_tle(path)]
    newest = max(epoch_day(sat) for _, _, sat in sats)       # the freshest TLE in the file

    rows = []
    for name, line1, sat in sats:
        if name.upper().startswith(SKIP) or sat.error != 0:
            continue
        _, low, high = orbit_size(sat)
        tilt = np.degrees(sat.inclo)
        age = newest - epoch_day(sat)
        if (low >= LOWEST_KM and high <= HIGHEST_KM and TILT_MIN <= tilt <= TILT_MAX
                and sat.ecco <= MAX_OVAL and age <= MAX_AGE_DAYS):
            year = line1[9:11].strip()                       # launch year, two digits in the TLE
            year = int(year) + (1900 if int(year) > 56 else 2000) if year else 0     # 0 = not known
            rows.append({"norad": sat.satnum, "name": name, "launched": year,
                         "lowest_km": round(low, 1), "highest_km": round(high, 1),
                         "tilt_deg": round(tilt, 2), "tle_age_days": round(age, 2)})
    if not rows:
        raise SystemExit("No satellite fits. Make the criteria at the top of this file wider.")

    table = pd.DataFrame(rows).sort_values(["launched", "lowest_km"], ascending=[False, True])
    RESULTS.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS / "target_candidates.csv", index=False)
    print(f"{len(table)} satellites fit. The full list is in outputs/results/target_candidates.csv")
    print(table.head(40).to_string(index=False))


if __name__ == "__main__":
    main()