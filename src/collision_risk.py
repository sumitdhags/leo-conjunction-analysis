"""Task 3: collision probability for the closest events and a collision avoidance manoeuvre.

Inputs:  data/target.tle, data/shortlist.tle, outputs/results/conjunctions.csv
Outputs: outputs/results/risk_assessment.csv   Pc for the closest events
         outputs/results/cam_scan.csv          every manoeuvre option tried
         outputs/results/cam_summary.txt       chosen manoeuvre, before/after
         outputs/plots/pc_sensitivity.png
         outputs/plots/encounter_plane.png
         outputs/plots/cam_before_after.png
         outputs/plots/cam_tradeoff.png
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.integrate import dblquad, solve_ivp
from sgp4.api import Satrec

from shortlist import read_tle
from screening import jd_at, state

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "outputs" / "results"
PLOTS = ROOT / "outputs" / "plots"

# Settings (state these in the report)
N_EVENTS = 5                                     # closest events assessed
HBR_KM = 0.010                                   # combined hard-body radius, 10 m
SIGMA0_KM = np.array([0.2, 1.0, 0.2])            # 1-sigma R, T, N at TLE epoch
SIGMA_RATE_KM_DAY = np.array([0.05, 1.0, 0.05])  # growth per day of prediction
PC_ACTION = 1e-4                                 # manoeuvre threshold
PC_GOAL = 1e-6                                   # Pc goal after the manoeuvre
MISS_GOAL_KM = 5.0                               # miss distance goal after the manoeuvre
LEAD_ORBITS = [0.5, 1.5, 5.5]                    # burn time before TCA, in orbits
DV_LIST_MS = np.unique(np.concatenate([np.arange(0.001, 0.02, 0.001),
                                       np.arange(0.02, 0.2, 0.01),
                                       np.arange(0.2, 2.0001, 0.05)]))
WINDOW_S = 30.0                                  # search window around TCA after the burn
SCALES = np.logspace(-2, 1.5, 50)                # covariance scale factors for sensitivity

MU = 398600.4418      # km^3/s^2
RE = 6378.137         # km
J2 = 1.08262668e-3


# ---------- geometry and probability ----------

def rtn_matrix(r, v):
    """Rows are the R, T, N unit vectors of an object with state r, v."""
    R = r / np.linalg.norm(r)
    N = np.cross(r, v); N /= np.linalg.norm(N)
    T = np.cross(N, R)
    return np.vstack([R, T, N])


def covariance(r, v, pred_days):
    """Assumed 3x3 position covariance in TEME (km^2) and the RTN sigmas used."""
    sig = SIGMA0_KM + SIGMA_RATE_KM_DAY * abs(pred_days)
    M = rtn_matrix(r, v)
    return M.T @ np.diag(sig**2) @ M, sig


def encounter_frame(dr, dv):
    """2x3 projection onto the plane perpendicular to the relative velocity.
    x points along the miss vector, y completes the plane."""
    z = dv / np.linalg.norm(dv)
    x = dr - (dr @ z) * z; x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.vstack([x, y])


def pc_2d(m2, C2, hbr=HBR_KM):
    """Probability that the 2D Gaussian (mean m2, covariance C2) falls in a circle of radius hbr."""
    Ci = np.linalg.inv(C2)
    k = 1.0 / (2 * np.pi * np.sqrt(np.linalg.det(C2)))

    def f(yy, xx):
        d = np.array([xx - m2[0], yy - m2[1]])
        return k * np.exp(-0.5 * d @ Ci @ d)

    half = lambda xx: np.sqrt(max(hbr**2 - xx**2, 0.0))
    val, _ = dblquad(f, -hbr, hbr, lambda xx: -half(xx), half, epsabs=0, epsrel=1e-6)
    return val


def pc_approx(m2, C2, hbr=HBR_KM):
    """Check value: circle area times the density at the circle centre (valid when hbr << sigma)."""
    Ci = np.linalg.inv(C2)
    return np.pi * hbr**2 * np.exp(-0.5 * m2 @ Ci @ m2) / (2 * np.pi * np.sqrt(np.linalg.det(C2)))


def assess(tsat, osat, ev):
    """Encounter geometry and combined covariance at TCA for one event."""
    jd, fr = jd_at(tsat, ev["t_days"] * 86400)
    _, rt, vt = state(tsat, jd, fr)
    _, ro, vo = state(osat, jd, fr)
    rt, vt, ro, vo = rt[0], vt[0], ro[0], vo[0]
    Ct, st = covariance(rt, vt, ev["target_pred_days"])
    Co, so = covariance(ro, vo, ev["object_pred_days"])
    dr, dv = ro - rt, vo - vt
    P = encounter_frame(dr, dv)
    return {"P": P, "C2": P @ (Ct + Co) @ P.T, "m2": P @ dr, "st": st, "so": so}


# ---------- manoeuvre ----------

def rhs(t, y):
    """Two-body + J2 equations of motion (TEME treated as inertial over a few hours)."""
    r = y[:3]; x, yy, z = r
    rn = np.linalg.norm(r)
    a = -MU * r / rn**3
    f = 1.5 * J2 * MU * RE**2 / rn**5
    zz = 5 * z * z / rn**2
    a = a + f * np.array([x * (zz - 1), yy * (zz - 1), z * (zz - 3)])
    return np.concatenate([y[3:], a])


def propagate(y0, t_end):
    return solve_ivp(rhs, (0, t_end), y0, method="DOP853", rtol=1e-11, atol=1e-9,
                     dense_output=True).sol


def cam_scan(tsat, osat, ev, geo):
    """Try every lead time, direction and delta-V. Returns a DataFrame and the window data."""
    tca = ev["t_days"] * 86400
    period_s = 2 * np.pi / tsat.no_kozai * 60
    ts = tca + np.arange(-WINDOW_S, WINDOW_S + 1e-9, 0.01)
    jdw, frw = jd_at(tsat, ts)
    _, rt_w, _ = state(tsat, jdw, frw)
    _, ro_w, _ = state(osat, jdw, frw)
    dr_w = ro_w - rt_w                                # SGP4 relative position, no manoeuvre

    rows, shifts = [], {}
    for lead in LEAD_ORBITS:
        tb = tca - lead * period_s
        jd, fr = jd_at(tsat, tb)
        _, rb, vb = state(tsat, jd, fr)
        y0 = np.concatenate([rb[0], vb[0]])
        u = vb[0] / np.linalg.norm(vb[0])             # along-track (velocity) direction
        ref = propagate(y0, ts[-1] - tb)(ts - tb)[:3].T
        for sign in (+1, -1):
            for dv in DV_LIST_MS:
                y1 = y0.copy(); y1[3:] += sign * dv / 1000.0 * u
                new = propagate(y1, ts[-1] - tb)(ts - tb)[:3].T
                dr_new = dr_w - (new - ref)           # the target moved by (new - ref)
                d = np.linalg.norm(dr_new, axis=1)
                j = int(np.argmin(d))
                pc = pc_2d(geo["P"] @ dr_new[j], geo["C2"])
                rows.append({"lead_orbits": lead, "burn_before_tca_h": round(lead * period_s / 3600, 2),
                             "direction": "prograde" if sign > 0 else "retrograde",
                             "dv_ms": round(dv, 4), "miss_km": round(float(d[j]), 4),
                             "tca_shift_s": round(float(ts[j] - tca), 3), "pc": pc})
                shifts[(lead, sign, round(dv, 4))] = dr_new
    return pd.DataFrame(rows), ts, dr_w, shifts


def ellipse(ax, centre, C2, nsig, **kw):
    w, V = np.linalg.eigh(C2)
    a = np.linspace(0, 2 * np.pi, 200)
    pts = (V @ (nsig * np.sqrt(w)[:, None] * np.vstack([np.cos(a), np.sin(a)]))).T + centre
    ax.plot(pts[:, 0], pts[:, 1], **kw)


# ---------- main ----------

def main():
    t_name, l1, l2 = read_tle(DATA / "target.tle")[0]
    tsat = Satrec.twoline2rv(l1, l2)
    sats = {}
    for n, a, b in read_tle(DATA / "shortlist.tle"):
        s = Satrec.twoline2rv(a, b); sats[s.satnum] = s
    events = pd.read_csv(RESULTS / "conjunctions.csv").sort_values("miss_km").head(N_EVENTS)

    # 1. Pc for the closest events
    rows, geos = [], {}
    for _, ev in events.iterrows():
        geo = assess(tsat, sats[int(ev["norad"])], ev)
        geos[int(ev["rank"])] = geo
        pcs = [pc_2d(geo["m2"], k**2 * geo["C2"]) for k in SCALES]
        rows.append({
            "rank": int(ev["rank"]), "norad": int(ev["norad"]), "name": ev["name"],
            "tca_utc": ev["tca_utc"], "miss_km": ev["miss_km"], "v_rel_kms": ev["v_rel_kms"],
            "target_sigma_RTN_km": "/".join(f"{x:.2f}" for x in geo["st"]),
            "object_sigma_RTN_km": "/".join(f"{x:.2f}" for x in geo["so"]),
            "pc": pc_2d(geo["m2"], geo["C2"]),
            "pc_check": pc_approx(geo["m2"], geo["C2"]),
            "pc_max": max(pcs), "scale_at_pc_max": round(float(SCALES[int(np.argmax(pcs))]), 3),
            "pcs": pcs,
        })
    risk = pd.DataFrame(rows).sort_values("pc", ascending=False)
    risk.drop(columns="pcs").to_csv(RESULTS / "risk_assessment.csv", index=False)
    print(risk.drop(columns="pcs").to_string(index=False))

    # Plot: Pc sensitivity to the covariance size
    fig, ax = plt.subplots(figsize=(9, 5))
    for _, r in risk.iterrows():
        ax.loglog(SCALES, np.maximum(r["pcs"], 1e-30), label=f"#{r['rank']} {r['name']} ({r['miss_km']:.2f} km)")
    ax.axvline(1, color="grey", linestyle="--", label="assumed covariance")
    ax.axhline(PC_ACTION, color="red", linestyle=":", label=f"action threshold {PC_ACTION:g}")
    ax.set_ylim(1e-12, 1e-2)
    ax.set_xlabel("Covariance scale factor (sigma multiplied by)"); ax.set_ylabel("Pc")
    ax.set_title("Pc versus assumed position uncertainty")
    ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(PLOTS / "pc_sensitivity.png", dpi=150); plt.close(fig)

    # 2. Most critical event = highest Pc
    crit = risk.iloc[0]
    ev = events[events["rank"] == crit["rank"]].iloc[0]
    osat = sats[int(ev["norad"])]
    geo = geos[int(ev["rank"])]
    print(f"\nMost critical (highest Pc): #{crit['rank']} {crit['name']}, "
          f"miss {crit['miss_km']:.3f} km, Pc {crit['pc']:.2e}, max Pc {crit['pc_max']:.2e}")

    # 3. Manoeuvre scan
    scan, ts, dr_w, shifts = cam_scan(tsat, osat, ev, geo)
    scan.to_csv(RESULTS / "cam_scan.csv", index=False)
    ok = scan[(scan["pc"] <= PC_GOAL) & (scan["miss_km"] >= MISS_GOAL_KM)]
    best_per_lead = ok.sort_values("dv_ms").groupby("lead_orbits").head(1).sort_values("lead_orbits")
    print("\nSmallest burn meeting the goals, per lead time:")
    print(best_per_lead.to_string(index=False))
    if best_per_lead.empty:
        print("No option met the goals: raise the largest delta-V or the lead time.")
        return
    choice = best_per_lead.sort_values("dv_ms").iloc[0]
    sign = 1 if choice["direction"] == "prograde" else -1
    dr_new = shifts[(choice["lead_orbits"], sign, choice["dv_ms"])]

    # 4. Before / after
    d_old = np.linalg.norm(dr_w, axis=1)
    d_new = np.linalg.norm(dr_new, axis=1)
    j_new = int(np.argmin(d_new))
    m2_new = geo["P"] @ dr_new[j_new]
    summary = [
        f"Target: {t_name}",
        f"Most critical event: #{crit['rank']} {crit['name']} ({crit['norad']}), TCA {crit['tca_utc']} UTC",
        f"Before: miss {d_old.min():.3f} km, Pc {crit['pc']:.2e} (max Pc over covariance scaling {crit['pc_max']:.2e})",
        f"Manoeuvre: {choice['direction']} along-track, {choice['dv_ms'] * 100:.1f} cm/s, "
        f"{choice['lead_orbits']} orbits ({choice['burn_before_tca_h']} h) before TCA",
        f"After: miss {d_new[j_new]:.3f} km, Pc {pc_2d(m2_new, geo['C2']):.2e}, TCA shift {choice['tca_shift_s']} s",
        f"Delta-V: {choice['dv_ms'] * 100:.1f} cm/s for the avoidance burn; about the same again to return to the "
        f"original orbit, so about {2 * choice['dv_ms'] * 100:.1f} cm/s in total",
        f"Assumptions: HBR {HBR_KM * 1000:.0f} m; sigma RTN at epoch {SIGMA0_KM} km, growth {SIGMA_RATE_KM_DAY} km/day; "
        f"goals Pc <= {PC_GOAL:g} and miss >= {MISS_GOAL_KM} km; action threshold {PC_ACTION:g}",
    ]
    (RESULTS / "cam_summary.txt").write_text("\n".join(summary) + "\n")
    print("\n" + "\n".join(summary))

    # Plot: encounter plane before and after
    fig, ax = plt.subplots(figsize=(10, 5))
    for n, ls in ((1, "-"), (3, "--")):
        ellipse(ax, geo["m2"], geo["C2"], n, color="tab:blue", linestyle=ls, label=f"{n}-sigma, before")
        ellipse(ax, m2_new, geo["C2"], n, color="tab:orange", linestyle=ls, label=f"{n}-sigma, after")
    ax.scatter(*geo["m2"], color="tab:blue", zorder=3, label=f"miss before {d_old.min():.2f} km")
    ax.scatter(*m2_new, color="tab:orange", zorder=3, label=f"miss after {d_new[j_new]:.2f} km")
    ax.scatter(0, 0, color="black", marker="x", s=60, zorder=4, label=f"target (HBR {HBR_KM * 1000:.0f} m)")
    ax.grid(alpha=0.3)
    ax.set_xlabel("Encounter plane x (km), along the original miss"); ax.set_ylabel("Encounter plane y (km)")
    ax.set_title(f"Encounter plane: {crit['name']}")
    ax.legend(fontsize=8, loc="center left")
    fig.tight_layout(); fig.savefig(PLOTS / "encounter_plane.png", dpi=150); plt.close(fig)

    # Plot: distance around TCA before and after
    tca = ev["t_days"] * 86400
    near = np.abs(ts - tca) <= 5
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(ts[near] - tca, d_old[near], label=f"before: {d_old.min():.2f} km")
    ax.plot(ts[near] - tca, d_new[near], label=f"after: {d_new[j_new]:.2f} km")
    ax.set_xlabel("Time from original TCA (s)"); ax.set_ylabel("Distance (km)")
    ax.set_title(f"{crit['name']}: distance before and after a {choice['dv_ms'] * 100:.1f} cm/s burn")
    ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(PLOTS / "cam_before_after.png", dpi=150); plt.close(fig)

    # Plot: miss distance after the burn versus delta-V
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for (lead, direction), g in scan.groupby(["lead_orbits", "direction"]):
        ax.semilogx(g["dv_ms"] * 100, g["miss_km"], label=f"{lead} orbits before, {direction}")
    ax.axhline(MISS_GOAL_KM, color="grey", linestyle=":", label=f"goal {MISS_GOAL_KM} km")
    ax.set_xlabel("Delta-V (cm/s)"); ax.set_ylabel("Miss distance after burn (km)")
    ax.set_title("Manoeuvre trade-off: size and timing of the burn")
    ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(PLOTS / "cam_tradeoff.png", dpi=150); plt.close(fig)

    print("\nSaved risk_assessment.csv, cam_scan.csv, cam_summary.txt and 4 plots.")


if __name__ == "__main__":
    main()