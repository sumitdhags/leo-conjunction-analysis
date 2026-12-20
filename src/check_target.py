"""Print the target satellite's name, epoch, inclination and altitude."""
from pathlib import Path
import sys
from sgp4.api import Satrec

MU = 398600.4418  # km^3/s^2
RE = 6378.137     # km

path = Path(__file__).resolve().parent.parent / "data" / "target.tle"
text = path.read_text(encoding="utf-8-sig")  # utf-8-sig also strips a hidden BOM
lines = [l.rstrip() for l in text.splitlines() if l.strip()]

# Find the TLE lines instead of assuming they are lines 2 and 3
l1 = next((l for l in lines if l.startswith("1 ")), None)
l2 = next((l for l in lines if l.startswith("2 ")), None)
if l1 is None or l2 is None:
    print("target.tle does not contain a valid TLE. File content:")
    print(text[:500])
    sys.exit(1)
name = lines[lines.index(l1) - 1] if lines.index(l1) > 0 else "(no name line)"

sat = Satrec.twoline2rv(l1, l2)
if sat.error != 0 or sat.no_kozai <= 0:
    print(f"Could not read the TLE (sgp4 error {sat.error}). Lines read:")
    print(l1)
    print(l2)
    sys.exit(1)

n = sat.no_kozai / 60.0          # rad/min -> rad/s
a = (MU / n**2) ** (1 / 3)       # km
e = sat.ecco
print("Name:", name.strip())
print("NORAD ID:", sat.satnum)
print(f"Epoch (year, day of year): {sat.epochyr}, {sat.epochdays:.3f}")
print(f"Inclination: {sat.inclo * 57.29578:.2f} deg")
print(f"Perigee altitude: {a * (1 - e) - RE:.1f} km")
print(f"Apogee altitude:  {a * (1 + e) - RE:.1f} km")