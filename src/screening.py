"""Task 2: find, refine and rank close approaches between the target and the shortlist.

Inputs:  data/target.tle, data/shortlist.tle, outputs/results/shortlist.csv
Outputs: outputs/results/conjunctions.csv
         outputs/results/conjunctions.xlsx (sheets: all_events, closest_per_object)
         outputs/plots/conjunction_timeline.png
         outputs/plots/conjunction_closest.png
"""
from datetime import datetime, timedelta
from pathlib import Path
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar
from sgp4.api import Satrec

from shortlist import read_tle  # TLE reader from Step 6

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "outputs" / "results"
PLOTS = ROOT / "outputs" / "plots"
RESULTS.mkdir(parents=True, exist_ok=True)
PLOTS.mkdir(parents=True, exist_ok=True)

# Settings (state these in the report)
DAYS = 30
STEP_S = 10            # sampling step for finding candidates
REPORT_KM = 20.0       # keep events with miss distance at or below this
V_REL_MAX = 16.0       # km/s, upper bound on LEO relative speed
CANDIDATE_KM = REPORT_KM + V_REL_MAX * STEP_S / 2   # 100 km: no event can hide between samples


def jd_at(tsat, t_s):
    """Julian date (whole, fraction) at t_s seconds after the target TLE epoch."""
    fr_all = tsat.jdsatepochF + np.asarray(t_s, dtype=float) / 86400.0
    whole = np.floor(fr_all)
    return tsat.jdsatepoch + whole, fr_all - whole


def state(sat, jd, fr):
    """SGP4 position and velocity (TEME, km and km/s) at one or more times."""
    e, r, v = sat.sgp4_array(np.atleast_1d(jd), np.atleast_1d(fr))
    return e, r, v


def rtn(r_t, v_t, dr):
    """Radial, along-track and cross-track parts of dr in the target's frame (row-wise)."""
    R = r_t / np.linalg.norm(r_t, axis=1)[:, None]
    N = np.cross(r_t, v_t)
    N /= np.linalg.norm(N, axis=1)[:, None]
    T = np.cross(N, R)
    return (dr * R).sum(1), (dr * T).sum(1), (dr * N).sum(1)


def jd_to_utc(jd_full):
    return datetime(2000, 1, 1, 12) + timedelta(days=float(jd_full) - 2451545.0)


def refine_tca(tsat, osat, t_lo, t_hi):
    """Time (s after target epoch) of minimum distance between t_lo and t_hi."""
    def dist(t):
        jd, fr = jd_at(tsat, t)
        _, rt, _ = state(tsat, jd, fr)
        _, ro, _ = state(osat, jd, fr)
        return float(np.linalg.norm(ro[0] - rt[0]))
    res = minimize_scalar(dist, bounds=(t_lo, t_hi), method="bounded",
                          options={"xatol": 1e-3})
    return res.x


def main():
    start = time.time()
    t_name, l1, l2 = read_tle(DATA / "target.tle")[0]
    tsat = Satrec.twoline2rv(l1, l2)
    objs = read_tle(DATA / "shortlist.tle")
    sl = pd.read_csv(RESULTS / "shortlist.csv")
    types = {int(n): s.replace("spacetrack_", "").replace(".tle", "")
             for n, s in zip(sl["norad"], sl["source"])}

    t_grid = np.arange(0, DAYS * 86400 + 1, STEP_S, dtype=float)
    jd, fr = jd_at(tsat, t_grid)
    e_t, r_t, v_t = state(tsat, jd, fr)
    print(f"Target: {t_name}; objects: {len(objs)}; samples per object: {len(t_grid)}")

    events = []
    for name, o1, o2 in objs:
        osat = Satrec.twoline2rv(o1, o2)
        e_o, r_o, _ = state(osat, jd, fr)
        d = np.linalg.norm(r_o - r_t, axis=1)
        d[(e_o != 0) | (e_t != 0)] = np.inf

        i = np.arange(1, len(d) - 1)
        cand = i[(d[i] < d[i - 1]) & (d[i] <= d[i + 1]) & (d[i] < CANDIDATE_KM)]

        for k in cand:
            tca = refine_tca(tsat, osat, t_grid[k - 1], t_grid[k + 1])
            jdc, frc = jd_at(tsat, tca)
            _, rt, vt = state(tsat, jdc, frc)
            _, ro, vo = state(osat, jdc, frc)
            dr, dv = ro - rt, vo - vt
            miss = float(np.linalg.norm(dr))
            if miss > REPORT_KM:
                continue
            dR, dT, dN = rtn(rt, vt, dr)
            jd_full = float(jdc + frc)
            events.append({
                "norad": osat.satnum,
                "name": name,
                "object_type": types.get(osat.satnum, ""),
                "tca_utc": jd_to_utc(jd_full).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
                "t_days": round(tca / 86400, 5),
                "miss_km": round(miss, 4),
                "radial_km": round(float(dR[0]), 4),
                "along_track_km": round(float(dT[0]), 4),
                "cross_track_km": round(float(dN[0]), 4),
                "v_rel_kms": round(float(np.linalg.norm(dv)), 4),
                "target_pred_days": round(tca / 86400, 3),
                "object_pred_days": round(jd_full - (osat.jdsatepoch + osat.jdsatepochF), 3),
            })
        print(f"  {name:28s} candidates {len(cand):4d}, events <= {REPORT_KM:.0f} km: "
              f"{sum(1 for ev in events if ev['norad'] == osat.satnum)}")

    if not events:
        print(f"No events at or below {REPORT_KM} km. Raise REPORT_KM and run again.")
        return

    df = pd.DataFrame(events).sort_values("miss_km").reset_index(drop=True)
    df.insert(0, "rank", np.arange(1, len(df) + 1))
    per_obj = df.loc[df.groupby("norad")["miss_km"].idxmin()].sort_values("miss_km")

    df.to_csv(RESULTS / "conjunctions.csv", index=False)
    with pd.ExcelWriter(RESULTS / "conjunctions.xlsx") as xw:
        df.to_excel(xw, sheet_name="all_events", index=False)
        per_obj.to_excel(xw, sheet_name="closest_per_object", index=False)

    # Plot 1: every event over the month
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for typ, g in df.groupby("object_type"):
        ax.scatter(g["t_days"], g["miss_km"], s=14, label=typ or "unknown")
    ax.set_xlabel("Days from target TLE epoch"); ax.set_ylabel("Miss distance (km)")
    ax.set_title(f"{t_name}: close approaches within {REPORT_KM:.0f} km over {DAYS} days")
    ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(PLOTS / "conjunction_timeline.png", dpi=150); plt.close(fig)

    # Plot 2: the closest event, distance vs time and relative path in the target's RTN frame
    top = df.iloc[0]
    osat = next(Satrec.twoline2rv(a, b) for n, a, b in objs
                if Satrec.twoline2rv(a, b).satnum == top["norad"])
    tca = top["t_days"] * 86400
    ts = tca + np.arange(-300, 301, 1.0)
    jdw, frw = jd_at(tsat, ts)
    _, rt, vt = state(tsat, jdw, frw)
    _, ro, _ = state(osat, jdw, frw)
    dR, dT, dN = rtn(rt, vt, ro - rt)
    dist = np.sqrt(dR**2 + dT**2 + dN**2)

    fig = plt.figure(figsize=(13, 5.5))
    ax1 = fig.add_subplot(1, 2, 1)
    ax1.plot(ts - tca, dist)
    ax1.axvline(0, color="grey", linestyle="--")
    ax1.set_xlabel("Time from TCA (s)"); ax1.set_ylabel("Distance (km)")
    ax1.set_title(f"{top['name']} ({top['norad']}): miss {top['miss_km']:.3f} km")
    ax1.grid(alpha=0.3)
    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    near = dist < 200
    ax2.plot(dT[near], dN[near], dR[near], label="object relative to target")
    ax2.scatter([0], [0], [0], color="black", s=30, label=t_name)
    j = int(np.argmin(dist))
    ax2.scatter([dT[j]], [dN[j]], [dR[j]], color="red", s=30, label="object at TCA")
    ax2.set_xlabel("Along-track (km)"); ax2.set_ylabel("Cross-track (km)"); ax2.set_zlabel("Radial (km)")
    ax2.set_title(f"Relative path, TCA {top['tca_utc']} UTC")
    ax2.legend(loc="upper left")
    fig.tight_layout(); fig.savefig(PLOTS / "conjunction_closest.png", dpi=150); plt.close(fig)

    print(f"\nEvents at or below {REPORT_KM:.0f} km: {len(df)} from {df['norad'].nunique()} objects")
    print(df.head(10)[["rank", "name", "tca_utc", "miss_km", "radial_km",
                       "along_track_km", "cross_track_km", "v_rel_kms"]].to_string(index=False))
    print(f"Saved conjunctions.csv, conjunctions.xlsx and 2 plots. Done in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()