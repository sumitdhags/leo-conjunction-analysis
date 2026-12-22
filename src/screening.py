"""(Task 2): find every close pass and put them in order.

How it works:
    1. Check the distance to each object every 10 seconds.
    2. Find every "dip", where the distance goes down and then up again.
    3. Zoom in on each dip to find the exact moment of the closest point (TCA).
    4. Write down how close it was, how fast, and in which direction.

Inputs  : data/target.tle, data/shortlist.tle, outputs/results/shortlist.csv
Outputs : outputs/results/conjunctions.csv and .xlsx     # ordered list
          outputs/plots/passes_month.png                 # all passes in the month
          outputs/plots/closest_pass.png                 # the closest pass, zoomed in
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from settings import DAYS, FINE_STEP_S, PLOTS, REPORT_KM, RESULTS, V_REL_MAX
from tle_utils import epoch_day, load_shortlist, load_target, split, utc_text, where

# Between two checks a fast object can travel far. So we zoom in on every dip below this
# distance. Then no pass closer than REPORT_KM can hide between two checks.

ZOOM_KM = REPORT_KM + V_REL_MAX * FINE_STEP_S / 2


def exact_time(target, sat, early, late):
    """Find the exact moment of the closest point.

    Input   : early, late = two times (seconds) with the closest point between them
    Output  : time of closest approach in seconds, good to about 0.001 s
    """
    def distance(wait):                # wait = seconds after "early"; small numbers stay exact
        t = early + wait
        return float(np.linalg.norm(where(sat, target, t)[0] - where(target, target, t)[0]))
    return early + minimize_scalar(distance, bounds=(0, late - early), method="bounded",
                                   options={"xatol": 1e-4}).x


def describe(target, sat, name, kind, t):
    """Write down everything about one pass.

    Input   : t = time of closest approach (seconds)
    Output  : a dictionary, which becomes one row of the table
    """
    our_r, our_v = where(target, target, t)
    r, v = where(sat, target, t)
    up, along, side = split(our_r, our_v, r - our_r)
    return {"norad": sat.satnum, "name": name, "kind": kind, "tca_utc": utc_text(target, t),
            "tca_s": round(t, 4), "day": round(t / 86400, 3),
            "miss_km": round(float(np.linalg.norm(r - our_r)), 4),
            "up_km": round(float(up[0]), 4), "along_km": round(float(along[0]), 4),
            "side_km": round(float(side[0]), 4),
            "speed_kms": round(float(np.linalg.norm(v - our_v)), 4),
            # How many days ahead each TLE is used. More days = less sure.
            "our_forecast_days": round(t / 86400, 3),
            "object_forecast_days": round(epoch_day(target) + t / 86400 - epoch_day(sat), 3)}


def find_passes(target, sat, name, kind, times, our_r):
    """Find all close passes of one object.

    Input   : times = all the check times (seconds), our_r = our position at each check
    Output  : a list of rows, one for each pass closer than REPORT_KM
    """
    d = np.linalg.norm(where(sat, target, times)[0] - our_r, axis=1)
    dip = np.where((d[1:-1] < d[:-2]) & (d[1:-1] <= d[2:]) & (d[1:-1] < ZOOM_KM))[0] + 1
    rows = [describe(target, sat, name, kind, exact_time(target, sat, times[i - 1], times[i + 1]))
            for i in dip]
    return [row for row in rows if row["miss_km"] <= REPORT_KM]


def draw_passes(name, table):
    """Plot one dot for each pass: when it happens and how close it is."""
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for kind, part in table.groupby("kind"):
        ax.scatter(part["day"], part["miss_km"], s=18, label=kind)
    ax.set(xlabel="Days after the TLE of the target satellite", ylabel="Miss distance (km)", ylim=(0, None),
           title=f"{name}: passes closer than {REPORT_KM:.0f} km in {DAYS} days")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS / "passes_month.png", dpi=150)
    plt.close(fig)


def draw_closest(name, target, sat, row):
    """Plot the closest pass: the distance, and the path as seen from target satellite."""
    dt = np.arange(-2, 2.001, 0.01)                     # 2 seconds before to 2 seconds after
    our_r, our_v = where(target, target, row["tca_s"] + dt)
    gap = where(sat, target, row["tca_s"] + dt)[0] - our_r
    up, along, side = split(our_r, our_v, gap)
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.8))
    left.plot(dt, np.linalg.norm(gap, axis=1))
    left.axhline(row["miss_km"], color="grey", linestyle="--", label=f"closest: {row['miss_km']:.2f} km")
    left.set(xlabel="Seconds from the closest point", ylabel="Distance (km)", ylim=(0, None),
             title=f"{row['name']} ({row['norad']}), {row['tca_utc'][:19]} UTC")
    right.plot(dt, up, label="up")
    right.plot(dt, along, label="along")
    right.plot(dt, side, label="side")
    right.set(xlabel="Seconds from the closest point", ylabel="Gap (km)",
              title=f"Gap seen from {name}, in three directions")
    for ax in (left, right):
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS / "closest_pass.png", dpi=150)
    plt.close(fig)


def main():
    """Search all objects, sort the passes and save them."""
    PLOTS.mkdir(parents=True, exist_ok=True)
    name, target = load_target()
    objects = load_shortlist()
    kinds = pd.read_csv(RESULTS / "shortlist.csv").set_index("norad")["kind"]
    times = np.arange(0, DAYS * 86400 + 1, FINE_STEP_S, dtype=float)
    our_r, _ = where(target, target, times)
    rows = []
    for norad, (o_name, sat) in objects.items():
        rows += find_passes(target, sat, o_name, kinds[norad], times, our_r)
    if not rows:
        raise SystemExit(f"No pass closer than {REPORT_KM} km. Did you run shortlist.py for this satellite?")

    table = pd.DataFrame(rows).sort_values("miss_km", ignore_index=True)
    table.insert(0, "rank", table.index + 1)                 # rank 1 = the closest pass
    best = table.drop_duplicates("norad")                    # the closest pass of each object
    table.to_csv(RESULTS / "conjunctions.csv", index=False)
    with pd.ExcelWriter(RESULTS / "conjunctions.xlsx") as book:
        table.to_excel(book, sheet_name="all_passes", index=False)
        best.to_excel(book, sheet_name="closest_per_object", index=False)
    draw_passes(name, table)
    draw_closest(name, target, objects[table.loc[0, "norad"]][1], table.loc[0])
    print(f"{len(table)} passes closer than {REPORT_KM:.0f} km, from {len(best)} objects")
    print(table.head(10)[["rank", "name", "tca_utc", "miss_km", "up_km", "along_km", "side_km",
                          "speed_kms"]].to_string(index=False))


if __name__ == "__main__":
    main()