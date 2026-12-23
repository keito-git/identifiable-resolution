"""Paper E revision (external review section 5): resolution under a bounded
dependence budget.

M(eps) = { mean_t X_t : X_t in U(a_t,b_t), mean_t KL(X_t || a_t b_t^T) <= eps }.
For a grouped cell (G,H), the least-KL coupling that moves the aggregated cell
reduces to the collapsed 2x2 tables with margins (alpha_t, 1-alpha_t),
(beta_t, 1-beta_t): a full-table coupling has KL >= the KL of its collapse, and
the proportional lift of the 2x2 solution attains it. The solution is an
exponential tilt of the 2x2 product (odds ratio e^theta shared across pairs).
r_GH = minimal mean KL for the aggregated cell to reach its baseline mu(G)nu(H)
(inf if the baseline lies strictly outside the exact Frechet interval; the KL of the
endpoint couplings if it equals an end of the interval).
The sign of (G,H) is guaranteed over M(eps) iff r_GH > eps.
m*(eps) = largest m with a partition whose cells all have r > eps;
R_m = max over partitions with m groups of min_cells r (robustness of the most
robust m-group description). Fixed (observed) distributions.
Outputs results/pilot_E_R_eps_resolution_<corpus>.json."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import pilot_E_partition_resolution as pr
from pilot_A_static_vs_temporal import EMO, K

OUT = Path(__file__).resolve().parent.parent / "results"
SUB = pr.SUBSETS; MASK = pr.MASK


def x11(al, be, th):
    """cell (1,1) of the 2x2 coupling with margins (al,1-al),(be,1-be) and odds ratio e^th."""
    r = np.exp(th)
    if abs(th) < 1e-12:
        return al * be
    A = r - 1.0
    Bq = -(r * (al + be) + (1 - al - be))
    C = r * al * be
    disc = np.maximum(Bq * Bq - 4 * A * C, 0)
    x = (-Bq - np.sqrt(disc)) / (2 * A)
    lo = np.maximum(0, al + be - 1); hi = np.minimum(al, be)
    return np.clip(x, lo, hi)


def kl22(al, be, x):
    cells = [(x, al * be), (al - x, al * (1 - be)), (be - x, (1 - al) * be), (1 - al - be + x, (1 - al) * (1 - be))]
    out = 0.0
    for p, q in cells:
        out = out + np.where(p > 1e-15, p * np.log(np.maximum(p, 1e-300) / np.maximum(q, 1e-300)), 0.0)
    return out


def cost(al, be):
    """Cancelling cost of a grouped cell from its collapsed margins (corrected 2026-12-23).
    inf if the baseline lies strictly outside the Frechet interval, 0 if the independence coupling
    equals the baseline, the KL of the endpoint couplings if the baseline equals an end of the
    interval, and the common-tilt solution by bisection otherwise."""
    tol = 1e-12
    base = al.mean() * be.mean()
    ind = (al * be).mean()
    lo_t = np.maximum(0, al + be - 1); hi_t = np.minimum(al, be)
    lo, hi = lo_t.mean(), hi_t.mean()
    s = np.sign(ind - base)
    if base < lo - tol or base > hi + tol:
        return np.inf, int(s)
    if abs(ind - base) <= tol:
        return 0.0, 0
    if abs(base - lo) <= tol:
        return float(kl22(al, be, lo_t).mean()), int(s)
    if abs(base - hi) <= tol:
        return float(kl22(al, be, hi_t).mean()), int(s)
    a_, b_ = (-60.0, 0.0) if s > 0 else (0.0, 60.0)
    for _ in range(60):
        mid = (a_ + b_) / 2
        c = x11(al, be, mid).mean()
        crossed = (c - base) * s <= 0
        if s > 0:
            a_, b_ = (mid, b_) if crossed else (a_, mid)
        else:
            a_, b_ = (a_, mid) if crossed else (mid, b_)
    th = a_ if s > 0 else b_
    return float(kl22(al, be, x11(al, be, th)).mean()), int(s)


def run(name):
    pairs = pr.load_pairs(name)
    a = np.concatenate([p[0] for p in pairs]); b = np.concatenate([p[1] for p in pairs])
    aA = a @ MASK.T; bB = b @ MASK.T
    parts = list(pr.partitions(EMO))
    need = set()
    for P in parts:
        ids = [pr.idx_of(G) for G in P]
        for i in ids:
            for j in ids:
                need.add((i, j))
    r = {}
    for (i, j) in need:
        r[(i, j)] = cost(aA[:, i], bB[:, j])[0]
    rows = []
    for P in parts:
        ids = [pr.idx_of(G) for G in P]
        rows.append((len(P), min(r[(i, j)] for i in ids for j in ids), ["+".join(G) for G in P]))
    Rm = {}
    for m in range(1, K + 1):
        R_ = [x for x in rows if x[0] == m]
        best = max(R_, key=lambda x: x[1])
        Rm[str(m)] = dict(R=(None if np.isinf(best[1]) else best[1]), exact=bool(np.isinf(best[1])), partition=best[2],
                          n_exact=int(sum(np.isinf(x[1]) for x in R_)))
    eps = np.logspace(-6, 0, 61)
    mstar = [max([m for m in range(1, K + 1) if any(x[0] == m and x[1] > e for x in rows)], default=1) for e in eps]
    fine = {f"{EMO[i]}->{EMO[j]}": (None if np.isinf(r[(1 << i) - 1, (1 << j) - 1]) else r[(1 << i) - 1, (1 << j) - 1])
            for i in range(K) for j in range(K) if ((1 << i) - 1, (1 << j) - 1) in r}
    res = dict(pairs=int(len(a)), R_m=Rm, eps=eps.tolist(), m_star_eps=mstar, fine_cell_cost=fine)
    print(f"== {name}: " + "; ".join(f"m={m}: R={v['R'] if v['R'] is None else round(v['R'],5)} exact={v['exact']} {v['partition']}" for m, v in Rm.items()), flush=True)
    (OUT / f"pilot_E_R_eps_resolution_{name}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    for nm in sys.argv[1:]:
        run(nm)
