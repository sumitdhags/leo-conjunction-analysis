"""(Task 1): follow all the orbits for one month and plot them.

Inputs  : data/target.tle, data/shortlist.tle
Outputs : outputs/results/propagation.npz       # every position
          outputs/plots/orbits_month.png        # all orbits on days 0, 10, 20 and 30
          outputs/plots/heights_month.png       # heights of all objects during the month
          outputs/plots/ground_track_day1.png   # path over the ground on day 1
Assumes : nobody fires an engine during the month
"""
import matplotlib
matplotlib.use("Agg")      # draw into files, not into a window
import matplotlib.pyplot as plt
import numpy as np

from settings import DAYS, PLOTS, RE, RESULTS
from tle_utils import epoch_day, load_shortlist, load_target, where

STEP_S = 60                # one position every minute


def draw_month(name, ours, others, lap):
    """Plot one lap of every orbit on four days.

    Input   : ours = our positions, others = list of positions, lap = number of checks in one lap
    Output  : plots
    Note    : 30 days drawn on top of each other would have a distorted overlapping plot.
              Covers only 4 days.
    """
    fig = plt.figure(figsize=(11, 11))
    u, w = np.mgrid[0:2 * np.pi:30j, 0:np.pi:15j]
    for n, day in enumerate((0, 10, 20, 30)):
        ax = fig.add_subplot(2, 2, n + 1, projection="3d")
        ax.plot_surface(RE * np.cos(u) * np.sin(w), RE * np.sin(u) * np.sin(w), RE * np.cos(w),
                        color="lightsteelblue", alpha=0.25, linewidth=0)
        first = min(day * 86400 // STEP_S, len(ours) - lap)
        for r in others:
            ax.plot(*r[first:first + lap].T, color="grey", linewidth=0.5, alpha=0.7)
        ax.plot(*ours[first:first + lap].T, color="crimson", linewidth=2, label=name)
        ax.set(xlim=(-7000, 7000), ylim=(-7000, 7000), zlim=(-7000, 7000), title=f"Day {day}",
               xlabel="x (km)", ylabel="y (km)", zlabel="z (km)")
        ax.set_box_aspect((1, 1, 1))
        ax.tick_params(labelsize=6)
    ax.legend(loc="lower right", fontsize=8)
    fig.suptitle(f"{name} (red) and {len(others)} other objects (grey), TEME axes")
    fig.tight_layout()
    fig.savefig(PLOTS / "orbits_month.png", dpi=150)
    plt.close(fig)


def draw_heights(name, days, ours, others):
    """Plot the height of every object for the month.

    Input   : days = times in days, ours = our positions, others = list of positions
    Output  : plot. Each band goes from the lowest to the highest point of that day.
    """
    per_day = 86400 // STEP_S
    day = days[:DAYS * per_day:per_day]

    def band(r):
        h = (np.linalg.norm(r, axis=1) - RE)[:DAYS * per_day].reshape(DAYS, per_day)
        return h.min(axis=1), h.max(axis=1)

    fig, ax = plt.subplots(figsize=(10, 5))
    for r in others:
        ax.fill_between(day, *band(r), color="grey", alpha=0.12)
    low, high = band(ours)
    ax.fill_between(day, low, high, color="crimson", alpha=0.6, label=name)
    ax.set(xlabel="Days after the TLE of the target satellite", ylabel="Height above Earth (km)",
           title="Heights during the month (each band = one object)",
           ylim=(low.min() - 100, high.max() + 100))
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS / "heights_month.png", dpi=150)
    plt.close(fig)


def draw_ground(name, target, seconds, r):
    """Plot the path over the ground for the first day.

    Input   : seconds = times, r = positions
    Output  : plot file
    """
    first_day = seconds <= 86400
    x, y, z = r[first_day].T
    # Earth turns under the orbit. This is Earth's turning angle in degrees.
    turn = 280.46061837 + 360.98564736629 * (epoch_day(target) + seconds[first_day] / 86400 - 2451545.0)
    lon = (np.degrees(np.arctan2(y, x)) - turn + 180) % 360 - 180
    lat = np.degrees(np.arcsin(z / np.linalg.norm(r[first_day], axis=1)))
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.scatter(lon, lat, s=2, color="crimson")
    ax.set(xlim=(-180, 180), ylim=(-90, 90), xlabel="Longitude (degrees)", ylabel="Latitude (degrees)",
           title=f"{name}: path over the ground, first day")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOTS / "ground_track_day1.png", dpi=150)
    plt.close(fig)


def main():
    """Follow every orbit, save the positions, and plots."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    PLOTS.mkdir(parents=True, exist_ok=True)
    name, target = load_target()
    objects = load_shortlist()
    seconds = np.arange(0, DAYS * 86400 + 1, STEP_S, dtype=float)
    ours, our_v = where(target, target, seconds)
    others = [where(sat, target, seconds)[0] for _, sat in objects.values()]
    np.savez_compressed(RESULTS / "propagation.npz", seconds=seconds, target_r=ours, target_v=our_v,
                        others_r=np.array(others), norads=np.array(list(objects)))

    lap = int(2 * np.pi / target.no_kozai * 60 / STEP_S) + 2
    draw_month(name, ours, others, lap)
    draw_heights(name, seconds / 86400, ours, others)
    draw_ground(name, target, seconds, ours)

    height = np.linalg.norm(ours, axis=1) - RE
    bad = int(np.isnan(ours).any()) + sum(int(np.isnan(r).any()) for r in others)
    print(f"{name} and {len(others)} objects, {DAYS} days, one position every {STEP_S} s")
    print(f"Orbits with SGP4 errors: {bad}")
    print(f"Height of {name}: {np.nanmin(height):.1f} to {np.nanmax(height):.1f} km")


if __name__ == "__main__":
    main()