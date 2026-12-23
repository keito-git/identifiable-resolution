"""Paper E revision (internal review R2-W2/W5/W8): sleep staging (Dreem) with
the same resolution analysis as the emotion corpora, saved to JSON.
- exact 5x5 guarantee matrix and share of pairs with a unique coupling;
- m*_emp (exact), partition-level simultaneous bootstrap m*_stable (B=2000,
  recordings resampled), per-replicate m*, reproduction frequency;
- greedy agglomeration vs exhaustive (Bell(5)=52);
- observer redraw (multinomial plug-in with the observed number of scorers)
  combined with the recording bootstrap (B=500);
- m*(eps) and R_m via the 2x2 tilt reduction.
Also writes the share of pairs with a unique coupling for the text corpora.
Output results/pilot_E_R_dreem_resolution.json."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import pilot_E_sleep as sl
import pilot_E_partition_resolution as pr
from pilot_E_R_eps_resolution import cost
from pilot_E_dependence import pairs_text

OUT = Path(__file__).resolve().parent.parent / "results" / "pilot_E_R_dreem_resolution.json"
ST = sl.ST; K = 5
SUBS = list(range(1, 2 ** K)); MASK = np.array([[(s >> i) & 1 for i in range(K)] for s in SUBS], float)
rng = np.random.default_rng(20261225)
B = 2000


def parts(items):
    if not items:
        yield []; return
    f, r = items[0], items[1:]
    for p in parts(r):
        for i in range(len(p)):
            yield p[:i] + [[f] + p[i]] + p[i + 1:]
        yield [[f]] + p


PARTS = list(parts(list(range(K))))
PIDX = [np.array([sum(1 << i for i in G) - 1 for G in P]) for P in PARTS]
PM = np.array([len(P) for P in PARTS])


def build(recs):
    rows = []
    for ri, r in enumerate(recs):
        V = r["V"]
        for t in range(V.shape[1] - 1):
            pres = ~np.isnan(V[:, t, 0]) & ~np.isnan(V[:, t + 1, 0])
            if pres.sum() < 2:
                continue
            rows.append((ri, V[pres, t], V[pres, t + 1]))
    return rows


def per_rec(rec_id, a, b, nrec):
    aA = a @ MASK.T; bB = b @ MASK.T
    n = np.bincount(rec_id, minlength=nrec).astype(float)
    SA = np.zeros((nrec, len(SUBS))); SB = np.zeros_like(SA)
    np.add.at(SA, rec_id, aA); np.add.at(SB, rec_id, bB)
    LO = np.zeros((nrec, len(SUBS), len(SUBS))); UP = np.zeros_like(LO)
    for r in range(nrec):
        m = rec_id == r
        LO[r] = np.maximum(0, aA[m][:, :, None] + bB[m][:, None, :] - 1).sum(0)
        UP[r] = np.minimum(aA[m][:, :, None], bB[m][:, None, :]).sum(0)
    return n, SA, SB, LO, UP


def full_mask(g, ref=None):
    out = np.zeros(len(PARTS), bool)
    for k, ids in enumerate(PIDX):
        sub = g[np.ix_(ids, ids)]
        out[k] = (sub != 0).all() and (ref is None or (sub == ref[np.ix_(ids, ids)]).all())
    return out


def resolution(mask):
    return int(PM[mask].max()) if mask.any() else 1


def greedy(g):
    P = [[i] for i in range(K)]; best = 1
    def gid(G): return sum(1 << i for i in G) - 1
    def share(P):
        ids = [gid(G) for G in P]; sub = g[np.ix_(ids, ids)]; return (sub != 0).mean()
    while len(P) >= 2:
        if share(P) == 1 and len(P) > best:
            best = len(P)
        if len(P) == 2:
            break
        cands = []
        for i in range(len(P)):
            for j in range(i + 1, len(P)):
                Q = [G for k, G in enumerate(P) if k not in (i, j)] + [P[i] + P[j]]
                cands.append((share(Q), len(P[i]) + len(P[j]), Q))
        P = max(cands, key=lambda x: (x[0], x[1]))[2]
    return best


def main():
    recs = sl.load(); rows = build(recs); nrec = len(recs)
    rec_id = np.array([r[0] for r in rows]); a = np.array([r[1].mean(0) for r in rows]); b = np.array([r[2].mean(0) for r in rows])
    Rn = np.array([len(r[1]) for r in rows])
    stats = per_rec(rec_id, a, b, nrec)
    g0, lo, up, base = pr.guaranteed(np.ones(nrec), *stats)
    single = [(1 << i) - 1 for i in range(K)]
    res = dict(pairs=len(rows), recordings=nrec,
               unique_coupling_share=float(((a.max(1) > 0.999) | (b.max(1) > 0.999)).mean()),
               guarantee_matrix_5x5=g0[np.ix_(single, single)].tolist(),
               n_guaranteed_5x5=int((g0[np.ix_(single, single)] != 0).sum()))
    full0 = full_mask(g0); res["m_emp"] = resolution(full0)
    res["partitions_at_m_emp"] = [["+".join(ST[i] for i in G) for G in PARTS[k]] for k in np.where(full0 & (PM == res["m_emp"]))[0]]
    res["greedy_m"] = greedy(g0)
    cnt = np.zeros(len(PARTS)); m_rep = []
    for _ in range(B):
        w = np.bincount(rng.integers(0, nrec, nrec), minlength=nrec).astype(float)
        gb, *_ = pr.guaranteed(w, *stats)
        cnt += full_mask(gb, g0); m_rep.append(resolution(full_mask(gb)))
    freq = cnt / B; stable = freq >= 0.975
    res["m_stable"] = resolution(stable)
    res["partitions_at_m_stable"] = [dict(groups=["+".join(ST[i] for i in G) for G in PARTS[k]], freq=float(freq[k])) for k in np.where(stable & (PM == res["m_stable"]))[0]]
    res["m_replicate_dist"] = {str(m): float(np.mean(np.array(m_rep) == m)) for m in range(1, K + 1)}
    # observer redraw + recording bootstrap
    cnt2 = np.zeros(len(PARTS)); m2 = []
    for _ in range(500):
        a2 = np.array([rng.multinomial(r_, p) / r_ for r_, p in zip(Rn, np.clip(a, 0, 1) / a.sum(1, keepdims=True))])
        b2 = np.array([rng.multinomial(r_, p) / r_ for r_, p in zip(Rn, np.clip(b, 0, 1) / b.sum(1, keepdims=True))])
        st2 = per_rec(rec_id, a2, b2, nrec)
        w = np.bincount(rng.integers(0, nrec, nrec), minlength=nrec).astype(float)
        gb, *_ = pr.guaranteed(w, *st2)
        cnt2 += full_mask(gb, g0); m2.append(resolution(full_mask(gb)))
    res["m_stable_observer"] = resolution(cnt2 / 500 >= 0.975)
    res["m_replicate_dist_observer"] = {str(m): float(np.mean(np.array(m2) == m)) for m in range(1, K + 1)}
    # eps resolution
    aA = a @ MASK.T; bB = b @ MASK.T
    need = {(i, j) for ids in PIDX for i in ids for j in ids}
    r = {ij: cost(aA[:, ij[0]], bB[:, ij[1]])[0] for ij in need}
    prow = [(len(P), min(r[(i, j)] for i in ids for j in ids), ["+".join(ST[x] for x in G) for G in P]) for P, ids in zip(PARTS, PIDX)]
    res["R_m"] = {str(m): (lambda best: dict(R=None if np.isinf(best[1]) else best[1], exact=bool(np.isinf(best[1])), partition=best[2]))(max([x for x in prow if x[0] == m], key=lambda x: x[1])) for m in range(1, K + 1)}
    eps = np.logspace(-6, 0, 61); res["eps"] = eps.tolist()
    res["m_star_eps"] = [max([m for m in range(1, K + 1) if any(x[0] == m and x[1] > e for x in prow)], default=1) for e in eps]
    # unique coupling share for text corpora
    res["unique_coupling_share_text"] = {}
    for nm in ("emotionlines", "m3ed", "dailydialog_llm"):
        A_, B_ = pairs_text(nm)
        res["unique_coupling_share_text"][nm] = float(((A_.max(1) > 0.999) | (B_.max(1) > 0.999)).mean())
    print(json.dumps({k: v for k, v in res.items() if k not in ("eps", "m_star_eps")}, indent=0), flush=True)
    OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
