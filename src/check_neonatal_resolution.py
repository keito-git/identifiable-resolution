"""Exact resolution of the binary neonatal seizure annotations (K = 2): m* = 2 iff all four cells are guaranteed."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from pilot_E_R_dependence import build_neonatal

for step in (1, 10, 30):
    rows = build_neonatal(step)
    A = np.array([r["vt"].mean(0) for r in rows]); B = np.array([r["vn"].mean(0) for r in rows])
    mu, nu = A.mean(0), B.mean(0)
    signs = []
    for i in range(2):
        for j in range(2):
            lo = np.maximum(0, A[:, i] + B[:, j] - 1).mean(); hi = np.minimum(A[:, i], B[:, j]).mean()
            base = mu[i] * nu[j]
            signs.append("+" if lo > base else "-" if hi < base else "?")
    print(step, "s pairs", len(rows), "signs", signs, "m*", 2 if "?" not in signs else 1)
