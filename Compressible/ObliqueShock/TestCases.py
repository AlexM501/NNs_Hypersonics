"""Write the (Mach, theta) pairs that have an attached oblique shock to TestCases.txt,
for a parameter sweep. Pairs where theta exceeds the maximum deflection (detached shock)
are left out."""

from pathlib import Path
import numpy as np
from OSWRelations import solveOSW

THETA_DEG = [5, 10, 15, 20, 25, 30, 35]   # wedge angles (degrees)
MACH = [2, 4, 6, 8, 10]                   # freestream Mach numbers

HERE = Path(__file__).resolve().parent
OUT_FILE = HERE / "TestCases.txt"

cases = []
for ma in MACH:
    for th in THETA_DEG:
        weak, _ = solveOSW(np.radians(th), ma)
        if np.isnan(weak[0]):                 # NaN means no attached solution
            print(f"Skipped  M = {ma:>2}, theta = {th:>2} deg  (detached shock)")
            continue
        cases.append((ma, th))

np.savetxt(OUT_FILE, np.array(cases), fmt="%g", header="Mach theta_deg")
print(f"Wrote {len(cases)} of {len(MACH) * len(THETA_DEG)} cases to {OUT_FILE}")
