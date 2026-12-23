"""Joint reversal of unguaranteed signs (internal review R3, W2).

Cell-level guarantees (Prop. 1) are attained cell by cell. Here we ask whether
ALL unguaranteed off-diagonal signs of the 7x7 table can reverse at the same
time under one choice of per-pair couplings. LP over the credal set:
  variables X_u in U(a_u, b_u) for every distinct (a, b) pair u (weights w_u);
  M = sum_u w_u X_u;
  for every unguaranteed off-diagonal cell (i,j) with independence sign s_ij:
      s_ij * (M_ij - mu_i nu_j) <= -t
  maximize t.
t* > 0 -> joint reversal is possible (with margin t*); t* <= 0 -> not possible.
We also report, for comparison, the mean single-cell reversal margin
(how far each cell alone can go beyond the baseline in the reversed direction).
Also: (b) reverse all unguaranteed cells AND keep guaranteed ones (automatic).
Outputs results/pilot_E_joint_reversal.json."""
import json, sys
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog
sys.path.insert(0, str(Path(__file__).parent))
from pilot_E_dependence import pairs_text
import pilot_E_sleep as sl

OUT = Path(__file__).resolve().parent.parent / "results" / "pilot_E_joint_reversal.json"


def unique_pairs(a, b, dec=6):
    key = np.round(np.concatenate([a, b], 1), dec)
    uk, first, cnt = np.unique(key, axis=0, return_index=True, return_counts=True)
    # use the exact (unrounded) distributions of a representative pair, so that
    # row and column sums of every polytope stay consistent (fix: Dreem 1/3 values)
    return a[first], b[first], cnt / cnt.sum()


def analyse(name, a, b):
    K = a.shape[1]
    mu, nu = a.mean(0), b.mean(0)
    base = np.outer(mu, nu)
    ind = (a[:, :, None] * b[:, None, :]).mean(0)
    lo = np.maximum(0, a[:, :, None] + b[:, None, :] - 1).mean(0)
    hi = np.minimum(a[:, :, None], b[:, None, :]).mean(0)
    sign = np.sign(ind - base)
    off = ~np.eye(K, dtype=bool)
    ung = off & (lo <= base) & (hi >= base)
    cells = list(zip(*np.where(ung)))
    ua, ub, w = unique_pairs(a, b)
    U = len(w); nv = U * K * K + 1  # last var = t
    rows, cols, vals, beq = [], [], [], []
    r = 0
    for u in range(U):
        base_idx = u * K * K
        for i in range(K):  # row sums
            for j in range(K):
                rows.append(r); cols.append(base_idx + i * K + j); vals.append(1.0)
            beq.append(ua[u, i]); r += 1
        for j in range(K):  # column sums
            for i in range(K):
                rows.append(r); cols.append(base_idx + i * K + j); vals.append(1.0)
            beq.append(ub[u, j]); r += 1
    Aeq = sp.csr_matrix((vals, (rows, cols)), shape=(r, nv))
    rows, cols, vals, bub = [], [], [], []
    for c, (i, j) in enumerate(cells):
        s = sign[i, j]
        for u in range(U):
            rows.append(c); cols.append(u * K * K + i * K + j); vals.append(s * w[u])
        rows.append(c); cols.append(nv - 1); vals.append(1.0)
        bub.append(s * base[i, j])
    Aub = sp.csr_matrix((vals, (rows, cols)), shape=(len(cells), nv))
    cobj = np.zeros(nv); cobj[-1] = -1
    bounds = [(0, None)] * (nv - 1) + [(None, None)]
    res = linprog(cobj, A_ub=Aub, b_ub=bub, A_eq=Aeq, b_eq=beq, bounds=bounds, method="highs")
    t = float(res.x[-1]) if res.status == 0 else None
    single = [float(base[i, j] - lo[i, j]) if sign[i, j] > 0 else float(hi[i, j] - base[i, j]) for i, j in cells]
    out = dict(pairs=int(len(a)), distinct_pairs=int(U), unguaranteed_offdiag=len(cells), lp_status=int(res.status),
               t_star=t, joint_reversal_possible=(t is not None and t > 0),
               single_cell_margin_median=float(np.median(single)) if single else None,
               single_cell_margin_min=float(np.min(single)) if single else None)
    if t is not None and t > 0:
        X = res.x[:-1].reshape(U, K, K); M = np.einsum("u,uij->ij", w, X)
        out["reversed_all"] = bool(all(np.sign(M[i, j] - base[i, j]) == -sign[i, j] for i, j in cells))
        out["MI_of_joint_solution"] = float(np.sum(w * np.array([
            (X[u][X[u] > 1e-15] * np.log(X[u][X[u] > 1e-15] / np.outer(ua[u], ub[u])[X[u] > 1e-15])).sum() for u in range(U)])))
    print(f"== {name}: {out}", flush=True)
    return out


def main():
    res = {}
    names = sys.argv[1:] or ["emotionlines", "m3ed", "dailydialog_llm", "dreem"]
    if OUT.exists():
        res = json.loads(OUT.read_text())
    for nm in [x for x in names if x != "dreem"]:
        a, b = pairs_text(nm)
        res[nm] = analyse(nm, a, b)
    if "dreem" not in names:
        OUT.write_text(json.dumps(res, indent=1)); return
    pr = sl.pairs(sl.load())
    a = np.array([p[2] for p in pr]); b = np.array([p[3] for p in pr])
    res["dreem"] = analyse("dreem", a, b)
    OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
