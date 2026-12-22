"""Small helper tools that the other scripts share.

Words used here:
    TLE   = two lines of text that describe an orbit
    epoch = the moment a TLE was made for
    SGP4  = the standard recipe that turns a TLE into a position
    TEME  = the non-spinning set of x, y, z axes that SGP4 uses
"""
from datetime import datetime, timedelta

import numpy as np
from sgp4.api import Satrec

from settings import DATA, MU, RE


def read_tle(path):
    """Read a text file full of TLEs.

    Input   : path = the file to read
    Output  : a list; each item is (name, line 1, line 2)
    Assumes : a name, if there is one, is on the row just above line 1
    """
    rows = [r.strip() for r in path.read_text(encoding="utf-8-sig").splitlines() if r.strip()]
    found = []
    for i in range(len(rows) - 1):
        if rows[i].startswith("1 ") and rows[i + 1].startswith("2 "):
            has_name = i > 0 and not rows[i - 1].startswith(("1 ", "2 "))
            name = rows[i - 1].removeprefix("0 ") if has_name else "UNKNOWN"
            found.append((name, rows[i], rows[i + 1]))
    return found


def load_target():
    """Load the target satellite from data/target.tle.

    Input   : nothing
    Output  : (name, satellite object that SGP4 can use)
    """
    tles = read_tle(DATA / "target.tle")
    if not tles:
        raise SystemExit("data/target.tle has no TLE. Run download_spacetrack.py first.")
    name, line1, line2 = tles[0]
    return name, Satrec.twoline2rv(line1, line2)


def load_shortlist():
    """Load the chosen objects from data/shortlist.tle.

    Input   : nothing
    Output  : a dictionary: catalogue number -> (name, satellite object)
    """
    if not (DATA / "shortlist.tle").exists():
        raise SystemExit("data/shortlist.tle is missing. Run shortlist.py first.")
    out = {}
    for name, line1, line2 in read_tle(DATA / "shortlist.tle"):
        sat = Satrec.twoline2rv(line1, line2)
        out[sat.satnum] = (name, sat)
    return out


def orbit_size(sat):
    """Work out how big an orbit is.

    Input   : sat = satellite object
    Output  : (average distance from Earth's centre, lowest height, highest height), all in km
    """
    n = sat.no_kozai / 60.0            # how fast it goes round (radians per second)
    a = (MU / n**2) ** (1 / 3)         # Kepler's third law: n^2 * a^3 = MU
    return a, a * (1 - sat.ecco) - RE, a * (1 + sat.ecco) - RE


def epoch_day(sat):
    """The moment the TLE was made for, as one day number (Julian date)."""
    return sat.jdsatepoch + sat.jdsatepochF


def clock(target, seconds):
    """Turn "seconds after the target's epoch" into the day numbers SGP4 wants.

    Input   : target = target satellite, seconds = one number or a list of numbers
    Output  : (whole days, part of a day). Two parts keep the time very exact.
    """
    part = target.jdsatepochF + np.atleast_1d(np.asarray(seconds, dtype=float)) / 86400.0
    whole = np.floor(part)
    return target.jdsatepoch + whole, part - whole


def where(sat, target, seconds):
    """Ask SGP4 where an object is.

    Input   : sat = the object, target = target satellite (it sets the clock), seconds = the times
    Output  : (positions in km, speeds in km/s), one row for each time
    Assumes : the object does not fire its engine
    """
    whole, part = clock(target, seconds)
    error, r, v = sat.sgp4_array(whole, part)
    r[error != 0] = np.nan             # a failed answer must never look like a real place
    v[error != 0] = np.nan
    return r, v


def directions(r, v):
    """Make three arrows that travel with a satellite.

    Input   : r = positions, v = speeds (one row for each time)
    Output  : three sets of arrows, each 1 long:
              up (away from Earth), along (the way it flies), side (out of the orbit)
    """
    r, v = np.atleast_2d(r), np.atleast_2d(v)
    up = r / np.linalg.norm(r, axis=1, keepdims=True)
    side = np.cross(r, v)
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    along = np.cross(side, up)
    return up, along, side


def split(r, v, gap):
    """Split a gap into its up, along and side parts.

    Input   : r, v = place and speed of the target satellite, gap = arrow from the target to the object (km)
    Output  : (up part, along part, side part) in km
    """
    gap = np.atleast_2d(gap)
    return tuple((gap * arrow).sum(axis=1) for arrow in directions(r, v))


def utc_text(target, seconds):
    """Write a time as normal date text (UTC)."""
    days = epoch_day(target) + seconds / 86400.0 - 2451545.0     # 2451545 = noon, 1 Jan 2000
    return (datetime(2000, 1, 1, 12) + timedelta(days=days)).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]