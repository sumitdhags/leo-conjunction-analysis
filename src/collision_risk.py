"""(Task 3): how risky is each pass, and how could we move away?

The idea:
    SGP4 gives one predicted position for each object, but it is never exactly right.
    The real object is somewhere around that position, with some uncertainty.
    The covariance is a 3 x 3 table (km^2) that states how big this uncertainty is,
    what shape it has, and which way it points.

    The collision probability (Pc) depends on three things:
        1. how far apart the two predicted positions are (the miss distance)
        2. how big the uncertainties are, and which way they point (the covariances)
        3. how big the two objects are (the hit radius)

Inputs  : data/target.tle, data/shortlist.tle, outputs/results/conjunctions.csv
Outputs : outputs/results/risk_all_passes.csv    # collision probability for every pass
          outputs/results/burn_options.csv       # every burn tried
          outputs/results/before_after.csv       # the pass before and after the burn
          outputs/results/burn_choice.json       # the chosen burn (used in Task 4)
          outputs/plots/risk_vs_uncertainty.png, before_after.png, burn_tradeoff.png

Assumes : covariance from settings.py; the errors of the two objects are not linked;
          the burn is a single quick push
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import dblquad, solve_ivp

from settings import (HIT_RADIUS_KM, J2, LEAD_ORBITS, MASS_KG, MISS_GOAL_KM, MU, PC_ACTION, PC_GOAL,
                      PLOTS, RE, RECHECK_DAYS, RESULTS, SIGMA_GROWTH_KM_PER_DAY, SIGMA_START_KM,
                      THRUST_N)
from tle_utils import directions, load_shortlist, load_target, utc_text, where

SIGMA_SCALES = np.logspace(-2, 1.5, 71)       # uncertainty (sigma) from 100 times smaller to 32 times bigger
BURNS_MS    = np.round(np.concatenate([np.arange(0.005, 0.1, 0.005), np.arange(0.1, 1.001, 0.02)]), 4)
MAX_TRIES   = 200                             # how many burns we check against all objects
WINDOW_S    = np.arange(-60, 60.001, 0.02)    # we check 60 s before and after the pass


# ---------- Part A: collision probability ----------

def covariance(r, v, days):
    """Build the covariance of one object.

    Input   : r, v = place and speed, days = how many days ahead the TLE is used
    Output  : 3 x 3 table (covariance, km^2) that holds the size, shape and direction of the uncertainty
    """
    sigma = np.array(SIGMA_START_KM) + np.array(SIGMA_GROWTH_KM_PER_DAY) * abs(days)
    arrows = np.vstack([a[0] for a in directions(r, v)])      # up, along, side
    return arrows.T @ np.diag(sigma**2) @ arrows              # turn the covariance to the x, y, z axes


def flatten(gap, speed, both_cov):
    """Check the pass from straight ahead.

    Input   : gap (km), speed (km/s) between the objects, both_cov = the two covariances added
    Output  : (gap in the flat picture, covariance in the flat picture)
    Note    : the pass is over in about a second, so only the sideways distance matters
    """
    ahead = speed / np.linalg.norm(speed)
    x = gap - (gap @ ahead) * ahead
    x /= np.linalg.norm(x)
    picture = np.vstack([x, np.cross(ahead, x)])
    return picture @ gap, picture @ both_cov @ picture.T


def chance(gap2, cov2):
    """Add up the probability inside the hit circle. This is the collision probability (Pc).

    Input   : gap2 = flat gap (km), cov2 = flat covariance (km^2)
    Output  : probability between 0 (never) and 1 (always)
    """
    inv = np.linalg.inv(cov2)
    top = 1 / (2 * np.pi * np.sqrt(np.linalg.det(cov2)))

    def density(y, x):
        d = np.array([x, y]) - gap2
        return top * np.exp(-0.5 * d @ inv @ d)              # bell curve in two directions

    edge = lambda x: np.sqrt(max(HIT_RADIUS_KM**2 - x**2, 0))
    return dblquad(density, -HIT_RADIUS_KM, HIT_RADIUS_KM, lambda x: -edge(x), edge,
                   epsabs=0, epsrel=1e-5)[0]


def quick_chance(gap2, cov2):
    """A short-cut to check chance(): circle area x probability density at the middle.

    Works because the hit circle (10 m) is tiny next to the uncertainty (kilometres).
    """
    height = np.exp(-0.5 * gap2 @ np.linalg.inv(cov2) @ gap2)
    return np.pi * HIT_RADIUS_KM**2 * height / (2 * np.pi * np.sqrt(np.linalg.det(cov2)))


def risk_of(target, sat, row):
    """Work out the risk of one pass.

    Input   : row = one row of conjunctions.csv
    Output  : relative speed, added covariance, Pc, and the worst possible Pc
    """
    our_r, our_v = (a[0] for a in where(target, target, row["tca_s"]))
    r, v = (a[0] for a in where(sat, target, row["tca_s"]))
    both = covariance(our_r, our_v, row["our_forecast_days"]) + covariance(r, v, row["object_forecast_days"])
    gap2, cov2 = flatten(r - our_r, v - our_v, both)
    curve = np.array([quick_chance(gap2, k**2 * cov2) for k in SIGMA_SCALES])
    return {"speed": v - our_v, "both": both, "pc": chance(gap2, cov2),
            "pc_check": quick_chance(gap2, cov2), "curve": curve, "worst": curve.max(),
            "worst_scale": SIGMA_SCALES[curve.argmax()]}


# ---------- Part B: maneuver ----------

def pull(_, y):
    """How gravity bends the path: a round Earth plus its bulge (J2)."""
    r = y[:3]
    d = np.linalg.norm(r)
    k = 1.5 * J2 * MU * RE**2 / d**5
    q = 5 * r[2]**2 / d**2
    return np.concatenate([y[3:], -MU * r / d**3 + k * r * np.array([q - 1, q - 1, q - 3])])


def shift(target, burn_time, burn_ms, times):
    """How far does a burn move the target satellite?

    Input   : burn_time (s), burn_ms = size in m/s (plus = speed up, minus = slow down),
              times = when we want to know (s)
    Output  : how far the target moved (km), one row for each time
    Note    : SGP4 cannot do burns. So we fly twice with our own simple model, once with and
              once without the burn, and take the difference. The model's small mistakes are
              the same in both flights, so they cancel.
    """
    r, v = (a[0] for a in where(target, target, burn_time))
    push = burn_ms / 1000 * v / np.linalg.norm(v)
    end = float(np.max(times) - burn_time)
    fly = lambda speed: solve_ivp(pull, (0, end), np.concatenate([r, speed]), method="DOP853",
                                  rtol=1e-10, atol=1e-9, dense_output=True).sol(times - burn_time)[:3].T
    return fly(v + push) - fly(v)


def try_burns(target, sat, row, risk):
    """Try many burns: different times, both directions, many sizes.

    Input       : row, risk = the pass we want to avoid
    Output      : a table with the new distance and new Pc for each burn
    Short-cut   : burn twice as big moves us twice as far (true for these tiny burns), so we
                  fly one 0.1 m/s burn for each time and scale it. The chosen burn is flown in full later.
    """
    lap = 2 * np.pi / target.no_kozai * 60                    # seconds in one lap
    times = row["tca_s"] + WINDOW_S
    gap = where(sat, target, times)[0] - where(target, target, times)[0]
    rows = []
    for laps in LEAD_ORBITS:
        unit = shift(target, row["tca_s"] - laps * lap, 0.1, times) / 0.1
        for burn in np.concatenate([-BURNS_MS, BURNS_MS]):
            new_gap = gap - burn * unit                       # we move, so the gap changes the other way
            d = np.linalg.norm(new_gap, axis=1)
            i = int(d.argmin())
            rows.append({"laps_before": laps, "hours_before": round(laps * lap / 3600, 2),
                         "burn_ms": burn, "direction": "speed up" if burn > 0 else "slow down",
                         "miss_km": round(float(d[i]), 3), "at_window_edge": i in (0, len(d) - 1),
                         "pc": quick_chance(*flatten(new_gap[i], risk["speed"], risk["both"]))})
    return pd.DataFrame(rows)


def paths_after(target, objects, burn_time, length):
    """Prepare the check of the new path: where is everything after the burn time?

    Input   : objects = all 25 objects, burn_time (s), length = how long to check (s)
    Output  : (names, gaps to all objects without a burn, how far a 1 m/s burn moves the target)
    """
    times = np.arange(burn_time, burn_time + length, 1.0)
    ours = where(target, target, times)[0]
    gaps = [(where(sat, target, times)[0] - ours).astype(np.float32) for _, sat in objects.values()]
    return [name for name, _ in objects.values()], gaps, shift(target, burn_time, 0.1, times) / 0.1


def recheck(names, gaps, unit, burn_ms):
    """Make sure the burn does not push the target towards another object.

    Input   : names, gaps, unit = from paths_after, burn_ms (m/s)
    Output  : (smallest distance in km, name of that object)
    Assumes : the return burn has not happened yet
    """
    best = (np.inf, "")
    for name, gap in zip(names, gaps):
        new_gap = gap - burn_ms * unit
        d2 = (new_gap**2).sum(axis=1)
        near = np.where(d2[1:-1] < max(400, d2.min() * 1.01))[0] + 1      # all checks closer than 20 km
        if len(near) == 0:
            continue
        # straight line between the check before and the check after each of them
        a, step = new_gap[near - 1], new_gap[near + 1] - new_gap[near - 1]
        s = np.clip(-(a * step).sum(axis=1) / (step * step).sum(axis=1), 0, 1)
        best = min(best, (float(np.linalg.norm(a + s[:, None] * step, axis=1).min()), name))
    return best


# ---------- Part C: plots ----------

def draw_risk(top, risks):
    """Plot how the collision probability changes when the covariance is smaller or bigger."""
    fig, ax = plt.subplots(figsize=(9, 5))
    for _, row in top.iterrows():
        ax.loglog(SIGMA_SCALES, np.maximum(risks[row["rank"]]["curve"], 1e-30),
                  label=f"#{row['rank']} {row['name']}, {row['miss_km']:.1f} km, day {row['day']:.0f}")
    ax.axvline(1, color="grey", linestyle="--", label="covariance we assumed")
    ax.axhline(PC_ACTION, color="red", linestyle=":", label=f"limit for action ({PC_ACTION:g})")
    ax.set(ylim=(1e-12, 1e-2), xlabel="Uncertainty (sigma) compared with our assumption", ylabel="Collision probability (Pc)",
           title="Collision probability depends on how sure we are")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOTS / "risk_vs_uncertainty.png", dpi=150)
    plt.close(fig)


def draw_before_after(name, before, after, burn_ms):
    """Plot the distance to the object without and with the burn."""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    near = np.abs(WINDOW_S) <= 2
    ax.plot(WINDOW_S[near], before[near], label=f"without burn: {before.min():.2f} km")
    ax.plot(WINDOW_S[near], after[near], label=f"with burn: {after.min():.2f} km")
    ax.set(xlabel="Seconds from the first closest point", ylabel="Distance (km)", ylim=(0, None),
           title=f"{name}: before and after a {abs(burn_ms) * 100:.1f} cm/s burn")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS / "before_after.png", dpi=150)
    plt.close(fig)


def draw_tradeoff(options):
    """Plot how far each burn moves us. Early burns need less propellant."""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for laps, part in options.groupby("laps_before"):
        ax.plot(part["burn_ms"] * 100, part["miss_km"], label=f"{laps} laps before")
    ax.axhline(MISS_GOAL_KM, color="grey", linestyle=":", label=f"goal: {MISS_GOAL_KM:.0f} km")
    ax.set(xlabel="Burn (cm/s): left = slow down, right = speed up", ylabel="New miss distance (km)",
           title="Earlier burns need less propellant", ylim=(0, 60))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOTS / "burn_tradeoff.png", dpi=150)
    plt.close(fig)


# ---------- Main program ----------

def main():
    """Score every pass, pick the riskiest, and find the smallest safe burn."""
    PLOTS.mkdir(parents=True, exist_ok=True)
    name, target = load_target()
    objects = load_shortlist()
    table = pd.read_csv(RESULTS / "conjunctions.csv")

    # 1. Collision probability for every pass, then sort: the riskiest first
    risks = {row["rank"]: risk_of(target, objects[row["norad"]][1], row) for _, row in table.iterrows()}
    for column in ("pc", "pc_check", "worst", "worst_scale"):
        table[column] = [risks[r][column] for r in table["rank"]]
    table = table.sort_values("pc", ascending=False, ignore_index=True)
    table.to_csv(RESULTS / "risk_all_passes.csv", index=False)
    print(table.head(6)[["rank", "name", "tca_utc", "miss_km", "speed_kms", "pc", "pc_check", "worst",
                         "worst_scale"]].to_string(index=False, float_format="{:.4g}".format))
    draw_risk(table.drop_duplicates("norad").head(5), risks)

    # 2. The riskiest pass
    row = table.loc[0]
    risk, (o_name, sat) = risks[row["rank"]], objects[row["norad"]]
    print(f"\nRiskiest pass: {o_name} on {row['tca_utc']}, {row['miss_km']:.2f} km, Pc = {row['pc']:.1e}")
    print("Above the limit: we should move." if row["pc"] >= PC_ACTION
          else "Below the limit: no burn needed now. We still plan one, in case better data shows more risk.")

    # 3. Try burns. Keep the ones that happen after our TLE time and reach both goals.
    options = try_burns(target, sat, row, risk)
    options.to_csv(RESULTS / "burn_options.csv", index=False)
    draw_tradeoff(options)
    good = options[(options["pc"] <= PC_GOAL) & (options["miss_km"] >= MISS_GOAL_KM)
                   & (options["hours_before"] * 3600 < row["tca_s"])].copy()
    good["size"] = good["burn_ms"].abs()
    print("\nSmallest good burn for each burn time:")
    print(good.sort_values("size").drop_duplicates("laps_before")[
        ["laps_before", "hours_before", "burn_ms", "miss_km", "pc"]].to_string(index=False, float_format="{:.4g}".format))

    # 4. Take the smallest burn that also stays away from all objects on the new path
    if good.empty:
        raise SystemExit("No burn reached the goals. Try earlier or bigger burns in settings.py.")
    lap = 2 * np.pi / target.no_kozai * 60
    ready, best = {}, (-1.0, "", None)
    for _, option in good.sort_values("size").head(MAX_TRIES).iterrows():
        laps = option["laps_before"]
        if laps not in ready:                # prepare each burn time only once
            ready[laps] = paths_after(target, objects, row["tca_s"] - laps * lap,
                                      laps * lap + RECHECK_DAYS * 86400)
        near_km, near_name = recheck(*ready[laps], option["burn_ms"])
        if near_km > best[0]:
            best = (near_km, near_name, option)
        if near_km >= MISS_GOAL_KM:
            break
    near_km, near_name, pick = best
    burn_time = row["tca_s"] - pick["laps_before"] * lap
    if near_km < MISS_GOAL_KM:
        print(f"\nNote: every burn we tried has another pass closer than {MISS_GOAL_KM:.0f} km within "
              f"{RECHECK_DAYS:.0f} day after the TCA.\nWe take the burn that stays the farthest away: {near_km:.1f} km "
              f"from {near_name}. The return burn must come before that pass.")

    # 5. Fly the chosen burn in full and compare before and after
    times = row["tca_s"] + WINDOW_S
    gap = where(sat, target, times)[0] - where(target, target, times)[0]
    new_gap = gap - shift(target, burn_time, pick["burn_ms"], times)
    before, after = np.linalg.norm(gap, axis=1), np.linalg.norm(new_gap, axis=1)
    i = int(after.argmin())
    new_pc = chance(*flatten(new_gap[i], risk["speed"], risk["both"]))
    size = abs(pick["burn_ms"])
    result = {"object": o_name, "norad": int(row["norad"]), "tca_utc": row["tca_utc"],
              "burn_utc": utc_text(target, burn_time), "hours_before": float(pick["hours_before"]),
              "direction": pick["direction"], "burn_ms": float(size), "burn_and_return_ms": float(2 * size),
              "miss_before_km": float(before.min()), "miss_after_km": float(after[i]),
              "pc_before": float(row["pc"]), "pc_after": float(new_pc),
              "nearest_on_new_path_km": near_km, "nearest_object": near_name,
              # A weak thruster must push for a while: time = mass x burn / push
              "thruster_minutes": MASS_KG * size / THRUST_N / 60}
    (RESULTS / "burn_choice.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    pd.DataFrame({"what": ["Miss distance (km)", "Collision probability (Pc)"],
                  "before": [before.min(), row["pc"]], "after": [after[i], new_pc]}
                 ).to_csv(RESULTS / "before_after.csv", index=False)
    draw_before_after(o_name, before, after, pick["burn_ms"])
    print("\nChosen burn:")
    for key, value in result.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()