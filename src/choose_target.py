"""Step 2: choose the target satellite by its NORAD ID.

Inputs  : NORAD ID, mass, areas and thrust (typed in)
          data/spacetrack_*.tle           # from download_spacetrack.py
Outputs : data/target.tle                 # TLE of the target satellite
          data/target.json                # its ID, mass, areas and thrust, read by settings.py
Note    : press Enter to keep the value shown in [ ].
          Results of the previous target are removed, so two satellites can never be mixed.
"""
import json
import re

from sgp4.api import Satrec

from settings import DATA, DEFAULT_TARGET, RESULTS
from tle_utils import read_tle

FILES = ("payload", "rocket_body", "debris", "unknown")
OLD_RESULTS = (DATA / "shortlist.tle", RESULTS / "shortlist.csv", RESULTS / "conjunctions.csv",
               RESULTS / "burn_choice.json")


def ask_number(question, default):
    """Ask for a number bigger than zero.

    Input   : question = text to show, default = value used when we press Enter
    Output  : the number
    """
    while True:
        text = input(f"{question} [{default:g}]: ").strip()
        try:
            value = float(text) if text else float(default)
            if value > 0:
                return value
        except ValueError:
            pass
        print("  Please type a number bigger than 0, for example 3.5")


def find_tle(norad):
    """Find the TLE of one satellite in the downloaded files.

    Input   : norad = NORAD ID
    Output  : (name, line 1, line 2), or None if it is not there

    Note    : selected LANDSAT 8 for this assignment.
    """
    for kind in FILES:
        path = DATA / f"spacetrack_{kind}.tle"
        for name, line1, line2 in read_tle(path) if path.exists() else []:
            if Satrec.twoline2rv(line1, line2).satnum == norad:
                return name, line1, line2
    return None


def main():
    """Ask for the target, check that it exists, and save it."""
    if not (DATA / "spacetrack_payload.tle").exists():
        raise SystemExit("No catalogue yet. Run download_spacetrack.py first.")
    while True:
        norad = int(ask_number("NORAD ID of the target satellite", DEFAULT_TARGET["norad"]))
        tle = find_tle(norad)
        if tle:
            break
        print(f"  {norad} is not in the download. Check the ID in target_candidates.csv")
    name = tle[0]
    print(f"Found: {name} ({norad})")

    target = dict(DEFAULT_TARGET, norad=norad)
    if norad != DEFAULT_TARGET["norad"]:
        print("Enter its data. If a value is not published, use an assumption and state it in the report.")
        print("The values in [ ] belong to LANDSAT 8, so do not just press Enter.")
        target["mass_kg"] = ask_number("Mass (kg)", DEFAULT_TARGET["mass_kg"])
        target["small_area_m2"] = ask_number("Area facing forward in normal flight (m^2)", DEFAULT_TARGET["small_area_m2"])
        target["large_area_m2"] = ask_number("Largest area (m^2)", DEFAULT_TARGET["large_area_m2"])
        target["thrust_n"] = ask_number("Thrust of its engine (N)", DEFAULT_TARGET["thrust_n"])
        # Sister satellites fly together on purpose, so they are not a collision risk
        found = re.match(r"[A-Z]+", name.upper())
        guess = found.group() if found else name.upper()
        target["family"] = input(f"Family name of its sister satellites, to leave out [{guess}]: ").strip().upper() or guess

    (DATA / "target.tle").write_text("\n".join(tle) + "\n", encoding="utf-8")
    (DATA / "target.json").write_text(json.dumps(target, indent=2), encoding="utf-8")
    for path in OLD_RESULTS:
        path.unlink(missing_ok=True)
    print(f"Target saved: {name} ({norad}). Now run: python src\\run_all.py")


if __name__ == "__main__":
    main()