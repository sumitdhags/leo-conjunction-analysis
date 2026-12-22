"""Step 3: check that we have the right target satellite.

Inputs  : data/target.tle
Outputs : main orbit numbers
"""
import numpy as np

from settings import TARGET_NORAD
from tle_utils import load_target, orbit_size, utc_text


def main():
    """Print the orbit numbers. Stop if it is the wrong satellite."""
    name, sat = load_target()
    if sat.satnum != TARGET_NORAD:
        raise SystemExit(f"target.tle holds {name} ({sat.satnum}), but settings.py asks for {TARGET_NORAD}.")
    _, low, high = orbit_size(sat)
    print(f"Name:            {name} ({sat.satnum})")
    print(f"TLE made for:    {utc_text(sat, 0)} UTC")
    print(f"Lowest height:   {low:.1f} km")
    print(f"Highest height:  {high:.1f} km")
    print(f"Tilt of orbit:   {np.degrees(sat.inclo):.2f} degrees")
    print(f"One lap takes:   {2 * np.pi / sat.no_kozai:.2f} minutes")
    print(f"Drag number (BSTAR): {sat.bstar:.3e}")


if __name__ == "__main__":
    main()