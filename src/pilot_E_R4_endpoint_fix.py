"""Paper E, external review 4 (section 3): cancelling cost when the baseline coincides with an end of
the Frechet interval. The old cost() returned inf in that case. The corrected cost_v2() returns
  inf  if the baseline lies strictly outside the interval (sign guaranteed over the credal set),
  0    if the independence coupling equals the baseline,
  KL of the endpoint couplings  if the baseline equals the lower (upper) end of the interval,
  the tilt solution by bisection  if the baseline is interior.
For each data set, all grouped cells needed by the partitions are recomputed with both versions,
and R_m and m*(eps) are recomputed with cost_v2. Results go to new files
results/pilot_E_R4_eps_resolution_<name>.json; earlier result files are not changed."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from pilot_E_R_eps_resolution import x11, kl22
import pilot_E_partition_resolution as pr
from pilot_A_static_vs_temporal import EMO

OUT = Path(__file__).resolve().parent.parent / "results"
TOL = 1e-12


def cost_old(al, be):
    """Earlier version: inf when the baseline lies outside the interval or within 1e-12 of an end."""
    base = al.mean() * be.mean(); ind = (al * be).mean()
    lo = np.maximum(0, al + be - 1).mean(); hi = np.minimum(al, be).mean()
    if base <= lo + TOL or base >= hi - TOL:
        return np.inf, int(np.sign(ind - base))
    s = np.sign(ind - base)
    if s == 0:
        return 0.0, 0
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


def cost_v2(al, be):
    base = al.mean() * be.mean(); ind = (al * be).mean()
    lo_t = np.maximum(0, al + be - 1); hi_t = np.minimum(al, be)
    lo, hi = lo_t.mean(), hi_t.mean()
    s = np.sign(ind - base)
    if base < lo - TOL or base > hi + TOL:
        return np.inf, int(s), "outside"
    if abs(ind - base) <= TOL:
        return 0.0, 0, "independence"
    if abs(base - lo) <= TOL:
        return float(kl22(al, be, lo_t).mean()), int(s), "lower end"
    if abs(base - hi) <= TOL:
        return float(kl22(al, be, hi_t).mean()), int(s), "upper end"
    a_, b_ = (-60.0, 0.0) if s > 0 else (0.0, 60.0)
    for _ in range(60):
        mid = (a_ + b_) / 2
        crossed = (x11(al, be, mid).mean() - base) * s <= 0
        if s > 0:
            a_, b_ = (mid, b_) if crossed else (a_, mid)
        else:
            a_, b_ = (a_, mid) if crossed else (mid, b_)
    th = a_ if s > 0 else b_
    return float(kl22(al, be, x11(al, be, th)).mean()), int(s), "interior"


def analyse(name, aA, bB, parts_idx, labels, K):
    need = sorted({(i, j) for ids in parts_idx for i in ids for j in ids})
    r_old, r_new, kinds, changed = {}, {}, {}, []
    for ij in need:
        r_old[ij] = cost_old(aA[:, ij[0]], bB[:, ij[1]])[0]
        r_new[ij], _, kinds[ij] = cost_v2(aA[:, ij[0]], bB[:, ij[1]])
        same = (np.isinf(r_old[ij]) and np.isinf(r_new[ij])) or abs(r_old[ij] - r_new[ij]) <= 1e-9 * max(1, abs(r_new[ij]))
        if not same:
            changed.append(dict(cell=[int(ij[0]), int(ij[1])], old=None if np.isinf(r_old[ij]) else r_old[ij],
                                new=None if np.isinf(r_new[ij]) else r_new[ij], kind=kinds[ij]))
    def summarise(r):
        rows = [(len(ids), min(r[(i, j)] for i in ids for j in ids), lab) for ids, lab in zip(parts_idx, labels)]
        Rm = {}
        for m in range(1, K + 1):
            best = max([x for x in rows if x[0] == m], key=lambda x: x[1])
            Rm[str(m)] = dict(R=None if np.isinf(best[1]) else best[1], exact=bool(np.isinf(best[1])), partition=best[2])
        eps = np.logspace(-6, 0, 61)
        ms = [max([m for m in range(1, K + 1) if any(x[0] == m and x[1] > e for x in rows)], default=1) for e in eps]
        return Rm, eps.tolist(), ms
    Rm_o, eps, ms_o = summarise(r_old); Rm_n, _, ms_n = summarise(r_new)
    count = {k: sum(v == k for v in kinds.values()) for k in ("outside", "independence", "lower end", "upper end", "interior")}
    res = dict(name=name, cells=len(need), kinds=count, changed_cells=changed, R_m=Rm_n, R_m_old=Rm_o, eps=eps,
               m_star_eps=ms_n, m_star_eps_old=ms_o, m_star_eps_identical=ms_n == ms_o,
               R_m_identical=all(Rm_n[m]["R"] == Rm_o[m]["R"] for m in Rm_n))
    json.dump(res, open(OUT / f"pilot_E_R4_eps_resolution_{name}.json", "w"), indent=1)
    print(name, count, "changed", len(changed), "m*(eps) same", res["m_star_eps_identical"], "R_m same", res["R_m_identical"])
    return res


def emotion(name):
    pairs = pr.load_pairs(name)
    a = np.concatenate([p[0] for p in pairs]); b = np.concatenate([p[1] for p in pairs])
    parts = list(pr.partitions(EMO))
    analyse(name, a @ pr.MASK.T, b @ pr.MASK.T, [[pr.idx_of(G) for G in P] for P in parts],
            [["+".join(G) for G in P] for P in parts], len(EMO))


def dreem():
    import pilot_E_R_dreem_resolution as dr
    import pilot_E_sleep as sl
    rows = dr.build(sl.load())
    a = np.array([r[1].mean(0) for r in rows]); b = np.array([r[2].mean(0) for r in rows])
    analyse("dreem", a @ dr.MASK.T, b @ dr.MASK.T, [list(ids) for ids in dr.PIDX],
            [["+".join(dr.ST[x] for x in G) for G in P] for P in dr.PARTS], dr.K)


if __name__ == "__main__":
    # sanity check on the reviewer's two-pair example: cost = 0.5 log(32/27)
    al = np.array([0.75, 0.25]); print("example", cost_v2(al, al), 0.5 * np.log(32 / 27))
    for nm in ("emotionlines", "m3ed", "dailydialog_llm", "iemocap_impro", "iemocap_script"):
        emotion(nm)
    dreem()
