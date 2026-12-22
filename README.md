# Conjunction assessment and collision avoidance for one LEO satellite

This tool finds objects that pass close to ORBCOMM FM 110 (NORAD 41182), works out how risky each pass is, plans a small avoidance burn, and estimates the propellant (as delta-V) for a 5-year mission. It uses public TLE data and SGP4.

## How to run it

Python 3.10 or newer.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python src\download_spacetrack.py     # needs a free Space-Track account
python src\choose_target.py          # press Enter for ORBCOMM FM 110, or type another NORAD ID
python src\run_all.py
```

No Space-Track account? `data/target.tle`, `data/target.json` and `data/shortlist.tle` are included, so these work straight away:

```powershell
python src\propagation.py
python src\screening.py
python src\collision_risk.py
python src\deltav_budget.py
```

## What each script does

| Step | Script | Task | What it makes |
| --- | --- | --- | --- |
| 1 | `download_spacetrack.py` | 1 | TLE files in `data/` |
| 2 | `choose_target.py` | 1 | asks for the NORAD ID, mass, areas and thrust; saves `target.tle` and `target.json` |
| 3 | `check_target.py` | 1 | prints the orbit of the satellite |
| 4 | `shortlist.py` | 1 | the 25 objects that come closest |
| 5 | `propagation.py` | 1 | orbits for 30 days, `orbits_month.png`, `heights_month.png`, `ground_track_day1.png` |
| 6 | `screening.py` | 2 | `conjunctions.csv`, `conjunctions.xlsx`, `passes_month.png`, `closest_pass.png` |
| 7 | `collision_risk.py` | 3 | `risk_all_passes.csv`, `burn_options.csv`, `before_after.csv`, `burn_choice.json`, 3 plots |
| 8 | `deltav_budget.py` | 4 | `deltav_budget.csv`, `deltav_notes.txt`, `deltav_budget.png` |

`settings.py` holds every number that was chosen, with the reason. `tle_utils.py` holds small tools the scripts share. `find_targets.py` (optional) lists satellites that could be the target. `run_all.py` runs steps 3 to 8.

Tables are in `outputs/results/`, plots are in `outputs/plots/`.

## Main assumptions

- TLE positions are not exact. The 1-sigma error is assumed to be 0.2 / 1.0 / 0.2 km (up / along / side) and to grow by 0.05 / 1.0 / 0.05 km per day.
- A distance under 10 m counts as a hit.
- Nobody fires an engine during the month. Constellations that steer often (Starlink, Kuiper, OneWeb) are left out for this reason, so real traffic at this height is higher.
- The avoidance burn is one quick push along the flight direction, followed later by an equal return burn.
- The satellite flies with its small area forward, which keeps drag low.
- TLE data: Space-Track.org
