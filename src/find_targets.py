"""List active satellites that could be a good target.

Keeps near-circular orbits in an altitude band, drops big constellations
that manoeuvre often, and sorts by altitude. Output: outputs/results/target_candidates.csv
"""
from pathlib import Path
import pandas as pd
from sgp4.api import Satrec

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "outputs" / "results"
OUT.mkdir(parents=True, exist_ok=True)

MU, RE = 398600.4418, 6378.137
ALT_MIN, ALT_MAX = 500, 700          # km
MAX_ECC = 0.005                      # near-circular only
SKIP = ("STARLINK", "ONEWEB", "KUIPER", "FLOCK", "LEMUR", "SPIRE",
        "GUOWANG", "QIANFAN", "YAOGAN", "ISS", "CSS", "TIANHE")

lines = [l.rstrip() for l in (DATA / "active.tle").read_text().splitlines() if l.strip()]
rows = []
for i in range(0, len(lines) - 2):
    if not (lines[i + 1].startswith("1 ") and lines[i + 2].startswith("2 ")):
        continue
    name = lines[i].strip()
    if name.upper().startswith(SKIP):
        continue
    sat = Satrec.twoline2rv(lines[i + 1], lines[i + 2])
    n = sat.no_kozai / 60.0
    a = (MU / n ** 2) ** (1 / 3)
    peri, apo = a * (1 - sat.ecco) - RE, a * (1 + sat.ecco) - RE
    if ALT_MIN <= peri and apo <= ALT_MAX and sat.ecco <= MAX_ECC and 40 <= sat.inclo * 57.29578 <= 75:
        rows.append(dict(name=name, norad=sat.satnum,
                         incl_deg=round(sat.inclo * 57.29578, 2),
                         perigee_km=round(peri, 1), apogee_km=round(apo, 1),
                         bstar=sat.bstar))

df = pd.DataFrame(rows).sort_values("perigee_km")
df.to_csv(OUT / "target_candidates.csv", index=False)
print(f"{len(df)} candidates saved to outputs/results/target_candidates.csv")
print(df.head(40).to_string(index=False))