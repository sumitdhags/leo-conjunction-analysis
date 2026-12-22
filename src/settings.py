"""All the numbers we can choose, kept in one place.

Note    : every other script reads its choices from here.
          To change a limit, change it here and run everything again.
          To change the satellite, run choose_target.py.
Units   : distance = km, speed = km/s, burn size = m/s,
          time = seconds (or days if the name says so)
"""
import json
from pathlib import Path

# ---------- Folders ----------
ROOT    = Path(__file__).resolve().parent.parent    # the main project folder
DATA    = ROOT / "data"                             # files we download
RESULTS = ROOT / "outputs" / "results"              # tables we make
PLOTS   = ROOT / "outputs" / "plots"                # plots we make

# ---------- Facts about the Earth ----------
MU = 398600.4418        # how strongly Earth pulls (km^3/s^2)
RE = 6378.137           # Earth's radius at the equator (km)
J2 = 1.08262668e-3      # how much Earth bulges at the equator (no unit)

# ---------- Target satellite ----------
# LANDSAT 8: a body 3 m long and 2.4 m wide, with one solar array of 9 m x 0.4 m (published by USGS).
# Assumes : mass = launch mass. The satellite is lighter today, because it has used propellant.
#           small area = front of the body (a 2.4 m circle) + the solar array
#           large area = side of the body (3 m x 2.4 m) + the solar array
#           thrust = 4 of its 8 thrusters firing together, 22 N each
DEFAULT_TARGET = {"norad": 39084, "mass_kg": 2623.0,
             "small_area_m2": 3.14159 * 1.2**2 + 9 * 0.4,
             "large_area_m2": 3.0 * 2.4 + 9 * 0.4,
             "thrust_n": 4 * 22.0, "family": "LANDSAT 9"}
# choose_target.py saves another satellite in data/target.json. Without that file: LANDSAT 8.
CHOICE = DATA / "target.json"
TARGET = json.loads(CHOICE.read_text(encoding="utf-8")) if CHOICE.exists() else DEFAULT_TARGET

TARGET_NORAD    = TARGET["norad"]           # catalogue number
MASS_KG         = TARGET["mass_kg"]
SMALL_AREA_M2   = TARGET["small_area_m2"]   # area facing forward in normal flight
LARGE_AREA_M2   = TARGET["large_area_m2"]   # largest area
THRUST_N        = TARGET["thrust_n"]        # push of the engine (newtons)
DRAG_COEFF      = 2.2                       # assumption: usual value for a satellite in low orbit

# ---------- Task 1: choosing the other objects ----------
DAYS                = 30    # how far ahead we look
N_KEEP              = 25    # objects we keep (the task asks for at least 20)
MAX_EPOCH_AGE_DAYS  = 7     # assumption: an older TLE is too out of date to trust
ALT_PAD_KM          = 30.0  # extra height added above and below the target orbit, to be safe
COARSE_STEP_S       = 20    # time between two checks in the first, quick search
# We leave these out by name:
#   STARLINK, KUIPER, ONEWEB: they steer often, so a one-month forecast is not reliable
#   family of the target: sister satellites run by the same team. For LANDSAT 8 this is only LANDSAT 9.
#   The older Landsats and their debris stay in, because nobody steers them any more.
#   TBA: objects nobody has identified yet
EXCLUDE_NAMES = ("STARLINK", "KUIPER", "ONEWEB", "TBA", TARGET["family"])

# ---------- Task 2: finding close approaches ----------
FINE_STEP_S = 10     # time between two checks in the careful search
REPORT_KM   = 20.0   # we list every pass closer than this
V_REL_MAX   = 16.0   # fastest two low orbits can pass each other (km/s)

# ---------- Task 3: collision risk and maneuver ----------
# Assumption: how wrong a TLE position can be (1-sigma), in three directions:
# up/down, along the path, and sideways. It grows every day after the TLE was made.
SIGMA_START_KM          = (0.2, 1.0, 0.2)
SIGMA_GROWTH_KM_PER_DAY = (0.05, 1.0, 0.05)
HIT_RADIUS_KM           = 0.010                 # assumption: closer than 10 m counts as a collision
PC_ACTION               = 1e-4                  # collision probability at which operators usually act
PC_GOAL                 = 1e-6                  # collision probability we want after the burn
MISS_GOAL_KM            = 5.0                   # smallest distance we want after the burn
LEAD_ORBITS             = (0.5, 1.5)            # how many orbits before the pass we burn
RECHECK_DAYS            = 1.0                   # after the pass, keep checking the new path for this long

# ---------- Task 4: propellant for 5 years ----------
YEARS           = 5
N_SATS          = 250           # size of the constellation
CAM_PER_YEAR    = 2             # assumption: avoidance burns per satellite per year
MARGIN          = 0.20          # 20 % extra, for surprises
# Assumption: how much the air density changes when the Sun is quiet or active
SUN_FACTOR      = {"low": 0.25, "mean": 1.0, "high": 3.5}
RESERVE_PERIGEE_KM = 300.0      # lowest point after an optional end-of-life burn