"""(Task 4): how much propellant does the target satellite need for 5 years?

Estimate propellant via "delta-V": the total change of speed (m/s) the engine must give.

Inputs  : data/target.tle, outputs/results/burn_choice.json
Outputs : outputs/results/deltav_budget.csv  # the budget for a quiet, normal and active Sun
          outputs/results/deltav_notes.txt   # lifetimes and constellation numbers
          outputs/plots/deltav_budget.png
Note    : the satellite flies with its small area forward during its mission;
          air density from a standard table, changed by the Sun's activity
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from settings import (CAM_PER_YEAR, DRAG_COEFF, LARGE_AREA_M2, MARGIN, MASS_KG, MU, N_SATS, PLOTS, RE,
                      RESERVE_PERIGEE_KM, RESULTS, SMALL_AREA_M2, SUN_FACTOR, YEARS)
from tle_utils import load_target, orbit_size

YEAR_S = 365.25 * 86400

# Standard table (Vallado, exponential atmosphere): height (km), air density (kg/m^3), scale height (km)
AIR = [(150, 2.070e-9, 22.523), (180, 5.464e-10, 29.740), (200, 2.789e-10, 37.105),
       (250, 7.248e-11, 45.546), (300, 2.418e-11, 53.628), (350, 9.518e-12, 53.298),
       (400, 3.725e-12, 58.515), (450, 1.585e-12, 60.828), (500, 6.967e-13, 63.822),
       (600, 1.454e-13, 71.835), (700, 3.614e-14, 88.667), (800, 1.170e-14, 124.64)]


def air_density(height_km):
    """How dense is the air at this height?

    Input   : height in km (150 or more)
    Output  : kilograms of air in one cubic metre
    """
    base, density, scale = [row for row in AIR if row[0] <= height_km][-1]
    return density * np.exp(-(height_km - base) / scale)


def drag_number(area_m2):
    """How strongly the air drag slows the satellite: drag coefficient x area / mass (m^2/kg)."""
    return DRAG_COEFF * area_m2 / MASS_KG


def years_to_fall(height_km, b, sun):
    """How long until the satellite deorbits by itself?

    Input   : starting height (km), b = drag number, sun = air density factor
    Output  : years until it reaches 150 km (after that it burns up within hours)
    How     : go down 1 km at a time and add up the time for each km
    """
    seconds = 0.0
    for h in np.arange(height_km, 150, -1.0):
        a = (RE + h) * 1000
        fall_speed = air_density(h) * sun * b * np.sqrt(MU * 1e9 * a)     # metres per second
        seconds += 1000 / fall_speed
    return seconds / YEAR_S


def lower_one_side(a, new_low_km):
    """Burn needed to lower the orbit.

    Input   : a = orbit radius (km), new_low_km = new lowest height (km)
    Output  : burn size in m/s
    """
    new_a = (a + RE + new_low_km) / 2
    return (np.sqrt(MU / a) - np.sqrt(MU * (2 / a - 1 / new_a))) * 1000


def main():
    """Propellant budget."""
    PLOTS.mkdir(parents=True, exist_ok=True)
    name, sat = load_target()
    a, low, high = orbit_size(sat)
    height, speed = a - RE, np.sqrt(MU / a) * 1000            # km, m/s
    edge, face = drag_number(SMALL_AREA_M2), drag_number(LARGE_AREA_M2)
    one_cam = json.loads((RESULTS / "burn_choice.json").read_text())["burn_and_return_ms"]
    reserve = lower_one_side(a, RESERVE_PERIGEE_KM)

    rows, notes = [], []
    for sun, factor in SUN_FACTOR.items():
        # Air drag slows the satellite by 1/2 x density x speed^2 x drag number. The engine must give it back.
        drag = 0.5 * air_density(height) * factor * speed**2 * edge * YEAR_S * YEARS
        avoid = CAM_PER_YEAR * YEARS * one_cam
        rows.append({"sun": sun, "drag_makeup_ms": drag, "collision_avoidance_ms": avoid, "end_of_life_reserve_ms": reserve,
                     "margin_ms": MARGIN * (drag + avoid + reserve),
                     "total_ms": (1 + MARGIN) * (drag + avoid + reserve)})
        notes.append(f"  Sun {sun}: deorbits in {years_to_fall(height, edge, factor):.1f} years small area forward, "
                     f"{years_to_fall(height, face, factor):.2f} years large area forward")
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "deltav_budget.csv", index=False, float_format="%.3f")

    text = [f"{name}: {low:.0f} to {high:.0f} km, mean height {height:.0f} km, speed {speed / 1000:.2f} km/s",
            f"Drag number: {edge:.4f} m^2/kg small area forward, {face:.3f} m^2/kg large area forward",
            f"Air density at this height (normal Sun): {air_density(height):.2e} kg/m^3",
            f"One avoidance burn with return burn: {one_cam * 100:.1f} cm/s",
            f"Optional end burn down to {RESERVE_PERIGEE_KM:.0f} km: {reserve:.1f} m/s",
            "Time to deorbit without an engine:", *notes, "",
            f"{YEARS}-year budget (m/s):", table.round(1).to_string(index=False), "",
            f"{N_SATS} satellites: about {N_SATS * CAM_PER_YEAR} avoidance burns a year, "
            f"or {N_SATS * CAM_PER_YEAR / 52:.0f} a week"]
    (RESULTS / "deltav_notes.txt").write_text("\n".join(text) + "\n", encoding="utf-8")
    print("\n".join(text))

    fig, ax = plt.subplots(figsize=(8, 4.8))
    bottom = np.zeros(len(table))
    for column, label in (("drag_makeup_ms", "Drag make-up"), ("collision_avoidance_ms", "Collision avoidance"),
                          ("end_of_life_reserve_ms", "End-of-life reserve"), ("margin_ms", "20 % margin")):
        ax.bar(table["sun"], table[column], bottom=bottom, label=label)
        bottom += table[column].to_numpy()
    for x, total in zip(table["sun"], table["total_ms"]):
        ax.text(x, total, f"{total:.0f} m/s", ha="center", va="bottom")
    ax.set(xlabel="Solar activity", ylabel="Delta-V (m/s)", title=f"{name}: delta-V budget for {YEARS} years",
           ylim=(0, bottom.max() * 1.12))
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS / "deltav_budget.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()