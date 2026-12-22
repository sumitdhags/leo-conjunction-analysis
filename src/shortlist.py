"""(Task 1): choose 25 objects that come closest to target satellite.

Note: there are more than 30,000 objects. Checking all of them carefully is slow.
So first filter out the ones that can never come close, using quick tests.
Then, test the rest accordingly.

Inputs  : data/target.tle and the four data/spacetrack_*.tle files
Outputs : data/shortlist.tle                    # TLEs of the 25 objects
          outputs/results/shortlist.csv         # the 25 objects in a table
          outputs/results/shortlist_funnel.txt  # how many left after each test
"""
import time

import numpy as np
import pandas as pd
from sgp4.api import Satrec, SatrecArray

from settings import (ALT_PAD_KM, COARSE_STEP_S, DATA, DAYS, EXCLUDE_NAMES, MAX_EPOCH_AGE_DAYS,
                      N_KEEP, RESULTS, V_REL_MAX)
from tle_utils import clock, epoch_day, load_target, orbit_size, read_tle, where

KINDS = {"payload": "spacetrack_payload.tle", "rocket body": "spacetrack_rocket_body.tle",
         "debris": "spacetrack_debris.tle", "unknown": "spacetrack_unknown.tle"}
GROUP = 20      # test 20 objects at a time, to not run out of memory


def quick_tests(target):
    """Filter out objects that cannot come close, or that we cannot predict.

    Input   : target = target satellite
    Output  : (objects left, list of counts after each test)
    """
    # Test 1: every object once, and not the target satellite
    pool = {}
    for kind, filename in KINDS.items():
        for name, line1, line2 in read_tle(DATA / filename):
            sat = Satrec.twoline2rv(line1, line2)
            if sat.satnum != target.satnum and sat.error == 0:
                pool.setdefault(sat.satnum, (name, kind, line1, line2, sat))
    counts = [("All objects", len(pool))]

    # Test 2: TLE must be fresh
    pool = {k: o for k, o in pool.items()
            if abs(epoch_day(target) - epoch_day(o[4])) <= MAX_EPOCH_AGE_DAYS}
    counts.append((f"TLE at most {MAX_EPOCH_AGE_DAYS} days old", len(pool)))

    # Test 3: leave out the names listed in settings.py
    pool = {k: o for k, o in pool.items() if not o[0].upper().startswith(EXCLUDE_NAMES)}
    counts.append(("After leaving out " + ", ".join(EXCLUDE_NAMES), len(pool)))

    # Test 4: two objects can only meet if they reach the same height
    _, low, high = orbit_size(target)
    low, high = low - ALT_PAD_KM, high + ALT_PAD_KM
    kept = {}
    for k, o in pool.items():
        _, obj_low, obj_high = orbit_size(o[4])
        if obj_high >= low and obj_low <= high:
            kept[k] = o
    counts.append((f"Reaches heights {low:.0f} to {high:.0f} km", len(kept)))
    return kept, counts


def closest_pass(gap, speed):
    """Estimate how close an object really gets.

    Input   : gap = arrows from the target to the object (km), speed = how fast each gap changes (km/s)
    Output  : (closest distance in km, number of the check where it happens)
    Assumes : for a few seconds the gap changes along a straight line
    """
    d = np.linalg.norm(gap, axis=1)
    # A "dip" is a check that is closer than the check before and the check after
    dip = np.where((d[1:-1] < d[:-2]) & (d[1:-1] <= d[2:]))[0] + 1
    dip = dip[d[dip] < 50 + V_REL_MAX * COARSE_STEP_S / 2]       # far dips cannot be a close pass
    if len(dip) == 0:
        return float(np.nanmin(d)), int(np.nanargmin(d))
    g, s = gap[dip], speed[dip]
    # On a straight line, the closest moment is where gap and speed are at right angles
    wait = -(g * s).sum(axis=1) / (s * s).sum(axis=1)
    wait = np.clip(wait, -COARSE_STEP_S, COARSE_STEP_S)
    best = np.linalg.norm(g + s * wait[:, None], axis=1)
    j = int(np.argmin(best))
    return float(best[j]), int(dip[j])


def main():
    """Run the funnel and save the closest objects."""
    start = time.time()
    RESULTS.mkdir(parents=True, exist_ok=True)
    name, target = load_target()
    pool, counts = quick_tests(target)

    # Test 5: follow every object that is left for 30 days
    times = np.arange(0, DAYS * 86400 + 1, COARSE_STEP_S, dtype=float)
    whole, part = clock(target, times)
    our_r, our_v = where(target, target, times)
    keys, found = list(pool), []
    for i in range(0, len(keys), GROUP):
        group = keys[i:i + GROUP]
        error, r, v = SatrecArray([pool[k][4] for k in group]).sgp4(whole, part)
        for j, k in enumerate(group):
            if error[j].any():
                continue               # it falls out of orbit during the month
            miss, check = closest_pass(r[j] - our_r, v[j] - our_v)
            found.append((miss, k, times[check] / 86400))
        if i // GROUP % 20 == 0:
            print(f"  tested {i} of {len(keys)}")
    counts.append(("Stays in orbit for the whole month", len(found)))

    # Test 6: keep the closest ones
    found.sort()
    found = found[:N_KEEP]
    counts.append((f"The {N_KEEP} closest", len(found)))

    table = []
    for miss, k, day in found:
        o_name, kind, _, _, sat = pool[k]
        _, low, high = orbit_size(sat)
        table.append({"norad": k, "name": o_name, "kind": kind, "lowest_km": round(low, 1),
                      "highest_km": round(high, 1), "tilt_deg": round(np.degrees(sat.inclo), 2),
                      "tle_age_days": round(epoch_day(target) - epoch_day(sat), 2),
                      "closest_km": round(miss, 2), "closest_day": round(day, 2)})
    table = pd.DataFrame(table)
    table.to_csv(RESULTS / "shortlist.csv", index=False)
    (DATA / "shortlist.tle").write_text(
        "".join(f"{pool[k][0]}\n{pool[k][2]}\n{pool[k][3]}\n" for _, k, _ in found), encoding="utf-8")
    funnel = "\n".join(f"{label}: {n}" for label, n in counts)
    (RESULTS / "shortlist_funnel.txt").write_text(funnel + "\n", encoding="utf-8")
    print(f"Target satellite: {name}\n{funnel}\n{table.to_string(index=False)}")
    print(f"Done in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()