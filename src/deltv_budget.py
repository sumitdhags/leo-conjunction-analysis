"""Task 4: 5-year delta-V budget for the target, and fleet numbers for a 250-satellite constellation.

Inputs:  data/target.tle, outputs/results/cam_summary.txt (Task 3)
Outputs: outputs/results/deltav_budget.csv
         outputs/results/deltav_budget.txt
         outputs/plots/deltav_budget.png
"""
from pathlib import Path
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sgp4.api import Satrec

from shortlist import read_tle

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "outputs" / "results"
PLOTS = ROOT / "outputs" / "plots"

MU = 398600.4418          # km^3/s^2
RE = 6378.137             # km
YEAR_S = 365.25 * 86400

# Settings (state these in the report)
YEARS = 5
N_SATS = 250
RHO_620 = {"low": 3e-14, "mean": 1.1e-13, "high": 4e-13}   # kg/m^3 near 620 km, by solar activity
SCALE_HEIGHT_KM = 72.0
B_ASSUMED = 0.02          # m^2/kg, Cd*A/m, used if the TLE value is implausible
CAM_PER_YEAR = 2          # collision avoidance manoeuvres per satellite per year (assumed)
DV_PER_CAM_DEFAULT = 0.36  # m/s, avoidance + return, used if Task 3 summary is missing
DISPOSAL_PERIGEE_KM = 450.0
MARGIN = 0.20


def dv_per_cam():
    """Total delta-V per CAM (avoidance + return) from the Task 3 summary, in m/s."""
    f = RESULTS / "cam_summary.txt"
    if f.exists():
        m = re.search(r"so about ([\d.]+) cm/s in total", f.read_text())
        if m:
            return float(m.group(1)) / 100.0
    return DV_PER_CAM_DEFAULT


def main():
    name, l1, l2 = read_tle(DATA / "target.tle")[0]
    sat = Satrec.twoline2rv(l1, l2)

    n = sat.no_kozai / 60.0                     # rad/s
    a = (MU / n**2) ** (1 / 3)                  # km
    h = a - RE
    v = np.sqrt(MU / a)                         # km/s

    b_tle = 2 * sat.bstar / 156.97              # m^2/kg
    use_tle = 0.001 <= b_tle <= 0.2
    B = b_tle if use_tle else B_ASSUMED

    cam_dv = dv_per_cam()

    # Disposal: one burn from the circular orbit to the disposal perigee
    rp = RE + DISPOSAL_PERIGEE_KM
    at = (a + rp) / 2
    dv_disposal = (v - np.sqrt(MU * (2 / a - 1 / at))) * 1000          # m/s
    rp_reentry = RE + 50.0
    at_re = (a + rp_reentry) / 2
    dv_reentry = (v - np.sqrt(MU * (2 / a - 1 / at_re))) * 1000         # m/s, for comparison

    rows = []
    for case, rho620 in RHO_620.items():
        rho = rho620 * np.exp(-(h - 620.0) / SCALE_HEIGHT_KM)
        a_drag = 0.5 * rho * (v * 1000) ** 2 * B                        # m/s^2
        dv_drag = a_drag * YEAR_S * YEARS
        dv_cam = CAM_PER_YEAR * YEARS * cam_dv
        subtotal = dv_drag + dv_cam + dv_disposal
        rows.append({"solar_activity": case, "density_kg_m3": rho,
                     "drag_makeup_ms": dv_drag, "collision_avoidance_ms": dv_cam,
                     "disposal_ms": dv_disposal, "margin_ms": MARGIN * subtotal,
                     "total_ms": (1 + MARGIN) * subtotal})
    df = pd.DataFrame(rows)
    df.round(4).to_csv(RESULTS / "deltav_budget.csv", index=False)

    mean = df[df["solar_activity"] == "mean"].iloc[0]
    lines = [
        f"Satellite: {name} ({sat.satnum}), mean altitude {h:.0f} km, speed {v:.3f} km/s",
        f"Ballistic coefficient B = Cd*A/m: {B:.4f} m^2/kg "
        f"({'from TLE BSTAR' if use_tle else 'assumed; TLE value ' + format(b_tle, '.4f') + ' not plausible'})",
        f"Delta-V per CAM (avoidance + return): {cam_dv * 100:.1f} cm/s; CAMs per year: {CAM_PER_YEAR}",
        f"Disposal to {DISPOSAL_PERIGEE_KM:.0f} km perigee: {dv_disposal:.1f} m/s "
        f"(direct re-entry, 50 km perigee, would need {dv_reentry:.1f} m/s)",
        "",
        f"{YEARS}-year budget (m/s):",
        df[["solar_activity", "drag_makeup_ms", "collision_avoidance_ms", "disposal_ms",
            "margin_ms", "total_ms"]].round(2).to_string(index=False),
        "",
        f"Fleet of {N_SATS} satellites, mean case:",
        f"  CAMs per year: about {N_SATS * CAM_PER_YEAR}  (about {N_SATS * CAM_PER_YEAR / 52:.0f} per week)",
        f"  CAM delta-V per year, whole fleet: {N_SATS * CAM_PER_YEAR * cam_dv:.0f} m/s",
        f"  Total {YEARS}-year delta-V, whole fleet: {N_SATS * mean['total_ms']:.0f} m/s",
    ]
    (RESULTS / "deltav_budget.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    # Plot: stacked bars per solar activity case
    parts = ["drag_makeup_ms", "collision_avoidance_ms", "disposal_ms", "margin_ms"]
    labels = ["Drag make-up", "Collision avoidance", "Disposal", f"Margin {MARGIN:.0%}"]
    fig, ax = plt.subplots(figsize=(8, 5))
    bottom = np.zeros(len(df))
    for p, lab in zip(parts, labels):
        ax.bar(df["solar_activity"], df[p], bottom=bottom, label=lab)
        bottom += df[p].values
    for x, t in zip(df["solar_activity"], df["total_ms"]):
        ax.text(x, t, f"{t:.0f} m/s", ha="center", va="bottom")
    ax.set_xlabel("Solar activity"); ax.set_ylabel("Delta-V (m/s)")
    ax.set_title(f"{name}: {YEARS}-year delta-V budget at {h:.0f} km")
    ax.legend(); ax.grid(alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig(PLOTS / "deltav_budget.png", dpi=150); plt.close(fig)
    print("\nSaved deltav_budget.csv, deltav_budget.txt and deltav_budget.png")


if __name__ == "__main__":
    main()