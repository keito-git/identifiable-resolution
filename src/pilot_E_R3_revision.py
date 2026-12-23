"""Paper E, external review round 2: additional analyses.
A  extremal theorem: exact rational check of the floor(K/2) construction (K=4..13).
B  clique bound m* <= floor((K+omega)/2) per data set vs exact resolution.
C  split-half replicability of the exact resolution and of the partitions
   (50 random halves of the dialogues; exact guarantees on each half).
Output results/pilot_E_R3_revision.json"""
import json, sys, itertools
from fractions import Fraction as F
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import pilot_E_partition_resolution as pr
from pilot_E_R_stable_resolution import PARTS, PIDX, PM, full_mask, resolution
from pilot_A_static_vs_temporal import EMO, K

OUT = Path(__file__).resolve().parent.parent / "results" / "pilot_E_R3_revision.json"
rng = np.random.default_rng(20261225)


# ---------- A: extremal construction ----------
def exact_bounds(dists, groups):
    """dists: list of (a=b) fine distributions (Fractions), equal weights. groups: list of index lists."""
    n = len(dists)
    def agg(p, G): return sum(p[i] for i in G)
    res = {}
    G = len(groups)
    mu = [sum(agg(p, g) for p in dists) / n for g in groups]
    sig = []
    for g in range(G):
        for h in range(G):
            lo = sum(max(F(0), agg(p, groups[g]) + agg(p, groups[h]) - 1) for p in dists) / n
            hi = sum(min(agg(p, groups[g]), agg(p, groups[h])) for p in dists) / n
            base = mu[g] * mu[h]
            sig.append(1 if lo > base else (-1 if hi < base else 0))
    return sig


def construction(Kc):
    m = Kc // 2
    sizes = [2] * m
    if Kc % 2: sizes[-1] = 3
    groups, s = [], 0
    for r in sizes:
        groups.append(list(range(s, s + r))); s += r
    delta = F(3 * (m - 1), 4 * m * m)
    dists = []
    for t in range(m):
        p = [F(0)] * Kc
        for g, Gi in enumerate(groups):
            mass = (1 - delta) if g == t else delta / (m - 1)
            for i in Gi:
                p[i] = mass / len(Gi)
        dists.append(p)
    fine = exact_bounds(dists, [[i] for i in range(Kc)])
    coarse = exact_bounds(dists, groups)
    return dict(K=Kc, m=m, delta=str(delta), fine_guaranteed=sum(x != 0 for x in fine), fine_cells=len(fine),
                coarse_guaranteed=sum(x != 0 for x in coarse), coarse_cells=len(coarse))


# ---------- B: clique bound ----------
def fine_signs(a, b):
    mu, nu = a.mean(0), b.mean(0); base = np.outer(mu, nu)
    lo = np.maximum(0, a[:, :, None] + b[:, None, :] - 1).mean(0)
    hi = np.minimum(a[:, :, None], b[:, None, :]).mean(0)
    return np.where(lo > base + 1e-12, 1, np.where(hi < base - 1e-12, -1, 0))


def clique_bound(g):
    k = g.shape[0]
    V = [i for i in range(k) if g[i, i] != 0]
    om = 0
    for r in range(len(V), 0, -1):
        for C in itertools.combinations(V, r):
            if all(g[i, j] != 0 and g[j, i] != 0 for i, j in itertools.combinations(C, 2)):
                om = r; break
        if om: break
    return om, (k + om) // 2


# ---------- C: split-half replicability ----------
def ari(p1, p2, items):
    l1 = {e: k for k, G in enumerate(p1) for e in G}; l2 = {e: k for k, G in enumerate(p2) for e in G}
    from math import comb
    n = len(items)
    cont = {}
    for e in items:
        cont[(l1[e], l2[e])] = cont.get((l1[e], l2[e]), 0) + 1
    a = {}; b = {}
    for (x, y), c in cont.items():
        a[x] = a.get(x, 0) + c; b[y] = b.get(y, 0) + c
    sij = sum(comb(c, 2) for c in cont.values()); sa = sum(comb(c, 2) for c in a.values()); sb = sum(comb(c, 2) for c in b.values())
    exp = sa * sb / comb(n, 2); mx = (sa + sb) / 2
    return 1.0 if mx == exp else (sij - exp) / (mx - exp)


def split_half(name, S=50):
    pairs = pr.load_pairs(name)
    n, SA, SB, LO, UP = pr.per_dialog_stats(pairs)
    D = len(pairs)
    g_full, *_ = pr.guaranteed(np.ones(D), n, SA, SB, LO, UP)
    mf = resolution(full_mask(g_full))
    same_m, full_m_both, part_rep, aris = [], [], [], []
    for _ in range(S):
        w = np.zeros(D); w[rng.permutation(D)[: D // 2]] = 1
        masks = []
        for ww in (w, 1 - w):
            g, *_ = pr.guaranteed(ww, n, SA, SB, LO, UP); masks.append(full_mask(g))
        m1, m2 = resolution(masks[0]), resolution(masks[1])
        same_m.append(m1 == m2); full_m_both.append(m1 == mf and m2 == mf)
        if m1 == m2 and m1 > 1:
            s1 = set(np.where(masks[0] & (PM == m1))[0]); s2 = set(np.where(masks[1] & (PM == m2))[0])
            part_rep.append(len(s1 & s2) > 0)
            best = max(ari(PARTS[i], PARTS[j], EMO) for i in s1 for j in s2)
            aris.append(best)
    return dict(m_full=mf, n_full_partitions=int((full_mask(g_full) & (PM == mf)).sum()),
                same_resolution=float(np.mean(same_m)), both_halves_full_resolution=float(np.mean(full_m_both)),
                shared_partition_given_same_m=float(np.mean(part_rep)) if part_rep else None,
                best_ari_given_same_m=float(np.mean(aris)) if aris else None, splits=S)


def main():
    res = {"A_extremal": [construction(k) for k in range(4, 14)]}
    print(res["A_extremal"], flush=True)
    from pilot_E_dependence import pairs_text
    B = {}
    for c in ["emotionlines", "iemocap_impro", "iemocap_script", "m3ed", "dailydialog_llm"]:
        a, b = pairs_text(c); g = fine_signs(a, b); om, ub = clique_bound(g)
        B[c] = dict(omega=om, bound=ub, diag_guaranteed=int((np.diag(g) != 0).sum()))
    res["B_clique"] = B; print(B, flush=True)
    C = {}
    for c in ["emotionlines", "iemocap_impro", "iemocap_script", "m3ed", "dailydialog_llm"]:
        C[c] = split_half(c); print(c, C[c], flush=True)
    res["C_split_half"] = C
    OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
