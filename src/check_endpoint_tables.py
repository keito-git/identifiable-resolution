"""Count off-diagonal cells of the IEMOCAP and Dreem tables (Table 5 analysis) whose baseline lies within 1e-12 of an end of the Frechet interval."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from pilot_E_R_dependence import build_iemocap, build_dreem, arrays

for name, rows in (("IEMOCAP", build_iemocap()), ("Dreem", build_dreem())):
    a, b, S, R = arrays(rows); g = np.array([r["g"] for r in rows]); n_end = n_cells = 0
    for gn in np.unique(g):
        A, B = a[g == gn], b[g == gn]; mu, nu = A.mean(0), B.mean(0); base = np.outer(mu, nu)
        lo = np.maximum(0, A[:, :, None] + B[:, None, :] - 1).mean(0); hi = np.minimum(A[:, :, None], B[:, None, :]).mean(0)
        for i in range(A.shape[1]):
            for j in range(A.shape[1]):
                if i == j or mu[i] < 1e-3 or nu[j] < 1e-3: continue
                n_cells += 1; n_end += abs(base[i, j] - lo[i, j]) <= 1e-12 or abs(base[i, j] - hi[i, j]) <= 1e-12
    print(name, "cells", n_cells, "baseline at an end", n_end)
