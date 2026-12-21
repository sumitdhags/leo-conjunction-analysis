"""Task 1: propagate the target and shortlisted objects with SGP4 and plot.

Inputs:  data/target.tle, data/shortlist.tle (from shortlist.py)
Outputs: outputs/results/propagation.npz and four plots in outputs/plots/
"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from sgp4.api import Satrec, SatrecArray

from shortlist import read_tle  # reuse the TLE reader from Step 6

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "outputs" / "results"
PLOTS = ROOT / "outputs" / "plots"
RESULTS.mkdir(parents=True, exist_ok=True)
PLOTS.mkdir(parents=True, exist_ok=True)

RE = 6378.137   # km
DAYS = 30
STEP_S = 60


def time_grid(sat, days, step_s):
    """Julian dates (whole + fraction) from the TLE epoch, every step_s seconds."""
    off = np.arange(0, days * 86400 + 1, step_s) / 86400.0
    fr_all = sat.jdsatepochF + off
    jd = sat.jdsatepoch + np.floor(fr_all)
    fr = fr_all - np.floor(fr_all)
    return jd, fr, off


def gmst_deg(jd_full):
    """Greenwich mean sidereal time in degrees (simple formula, good to a fraction of a degree)."""
    return (280.46061837 + 360.98564736629 * (jd_full - 2451545.0)) % 360.0


def earth(ax):
    u, v = np.mgrid[0:2 * np.pi:40j, 0:np.pi:20j]
    ax.plot_surface(RE * np.cos(u) * np.sin(v), RE * np.sin(u) * np.sin(v),
                    RE * np.cos(v), color="lightsteelblue", alpha=0.15, linewidth=0)


def axes_3d(ax, title):
    lim = 8000
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim, lim)
    ax.set_box_aspect((1, 1, 1))
    ax.set_xlabel("x TEME (km)"); ax.set_ylabel("y TEME (km)"); ax.set_zlabel("z TEME (km)")
    ax.set_title(title)
    ax.legend(loc="upper left")


def plot_day1(r_t, r_o, n_points, title, filename, target_name):
    """Target and all objects over the first day."""
    fig = plt.figure(figsize=(9, 9))
    ax = fig.add_subplot(projection="3d")
    earth(ax)
    for k in range(r_o.shape[0]):
        ax.plot(*r_o[k, :n_points].T, linewidth=0.4, alpha=0.5)
    ax.plot(*r_t[:n_points].T, color="black", linewidth=0.8, label=target_name)
    axes_3d(ax, title)
    fig.tight_layout(); fig.savefig(PLOTS / filename, dpi=150); plt.close(fig)


def plot_month(r_t, r_o, steps_orbit, steps_day, title, filename, target_name):
    """One target orbit at day 0, 10, 20 and 30, plus every object's orbit at day 0.

    Drawing all 30 days at once fills the whole sphere and nothing can be read,
    so the month is shown as snapshots. They show the orbit plane turning
    (nodal precession from Earth's oblateness, J2).
    """
    fig = plt.figure(figsize=(9, 9))
    ax = fig.add_subplot(projection="3d")
    earth(ax)
    for k in range(r_o.shape[0]):
        ax.plot(*r_o[k, :steps_orbit].T, color="grey", linewidth=0.4, alpha=0.4)
    colors = ["black", "tab:blue", "tab:orange", "tab:red"]
    for d, c in zip([0, 10, 20, 30], colors):
        i0 = min(d * steps_day, r_t.shape[0] - steps_orbit)
        ax.plot(*r_t[i0:i0 + steps_orbit].T, color=c, linewidth=1.5,
                label=f"{target_name}, day {d}")
    axes_3d(ax, title)
    fig.tight_layout(); fig.savefig(PLOTS / filename, dpi=150); plt.close(fig)


def main():
    # Load TLEs
    t_name, t_l1, t_l2 = read_tle(DATA / "target.tle")[0]
    tsat = Satrec.twoline2rv(t_l1, t_l2)
    objs = read_tle(DATA / "shortlist.tle")
    sats = [Satrec.twoline2rv(l1, l2) for _, l1, l2 in objs]
    names = [n for n, _, _ in objs]
    norads = [s.satnum for s in sats]
    print(f"Target: {t_name}; objects: {len(sats)}")

    # Propagate
    jd, fr, t_days = time_grid(tsat, DAYS, STEP_S)
    e_t, r_t, v_t = tsat.sgp4_array(jd, fr)
    e_o, r_o, v_o = SatrecArray(sats).sgp4(jd, fr)

    r_t[e_t != 0] = np.nan; v_t[e_t != 0] = np.nan
    r_o[e_o != 0] = np.nan; v_o[e_o != 0] = np.nan
    print(f"Time steps: {len(jd)} ({DAYS} days at {STEP_S} s)")
    print(f"SGP4 errors: target {int((e_t != 0).sum())}, objects {int((e_o != 0).sum())}")

    # Save for Task 2
    np.savez_compressed(RESULTS / "propagation.npz", jd=jd, fr=fr, t_days=t_days,
                        r_target=r_t, v_target=v_t, r_obj=r_o, v_obj=v_o,
                        names=np.array(names), norads=np.array(norads),
                        target_name=t_name, target_norad=tsat.satnum)

    # Plot 1 and 2: 3D orbits over the month (snapshots) and over day 1
    steps_day = int(86400 / STEP_S)
    period_min = 2 * np.pi / tsat.no_kozai          # no_kozai is in rad/min
    steps_orbit = int(period_min * 60 / STEP_S) + 1
    plot_month(r_t, r_o, steps_orbit, steps_day,
               f"{t_name}: one orbit at day 0, 10, 20, 30 (objects at day 0 in grey)",
               "orbits_3d_month.png", t_name)
    plot_day1(r_t, r_o, steps_day + 1, f"{t_name} and {len(sats)} objects, first day (TEME)",
              "orbits_3d_day1.png", t_name)

    # Plot 3: target altitude over the month
    alt = np.linalg.norm(r_t, axis=1) - RE
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(t_days, alt, linewidth=0.6)
    ax.set_xlabel("Days from target TLE epoch"); ax.set_ylabel("Altitude (km)")
    ax.set_title(f"{t_name} altitude over {DAYS} days (SGP4)")
    ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(PLOTS / "target_altitude.png", dpi=150); plt.close(fig)

    # Plot 4: ground track over the first day (TEME rotated by GMST, approximate)
    n = steps_day + 1
    x, y, z = r_t[:n].T
    lat = np.degrees(np.arcsin(z / np.linalg.norm(r_t[:n], axis=1)))
    lon = np.degrees(np.arctan2(y, x)) - gmst_deg(jd[:n] + fr[:n])
    lon = (lon + 180.0) % 360.0 - 180.0
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.scatter(lon, lat, s=1)
    ax.set_xlim(-180, 180); ax.set_ylim(-90, 90)
    ax.set_xlabel("Longitude (deg)"); ax.set_ylabel("Latitude (deg)")
    ax.set_title(f"{t_name} ground track, first day")
    ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(PLOTS / "ground_track_day1.png", dpi=150); plt.close(fig)

    print(f"Target orbital period: {period_min:.1f} min")
    print(f"Target altitude range: {np.nanmin(alt):.1f} to {np.nanmax(alt):.1f} km")
    print("Saved outputs/results/propagation.npz and 4 plots in outputs/plots/")


if __name__ == "__main__":
    main()