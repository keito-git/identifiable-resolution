"""Paper E (external review 2, items 7/10/11): the finest emotion grouping
whose transition structure is guaranteed by the observed soft labels.

Utterance level, adjacent pairs (a = p_t, b = p_{t+1}). For groups A, B the
collapsed 2x2 table has exact Frechet bounds per pair:
   max(0, a(A) + b(B) - 1) <= X_t(A,B) <= min(a(A), b(B)),
and any value in between is attainable by some coupling of the full table,
independently per pair, so the aggregate M(A,B) = mean_t X_t(A,B) ranges
exactly over [mean lower, mean upper]. Its sign relative to independence
mu(A) nu(B) (global marginals, as in BSETD) is GUARANTEED when the interval
lies on one side. Note this is cellwise: different cells may need different
couplings (the review's point that 0/42 is not joint reversibility).

For every set partition of the 7 emotions (Bell(7) = 877) and every cell of
the m x m group table, we record whether its sign is guaranteed, and with
sampling uncertainty: guaranteed in >= 97.5% of dialogue-bootstrap replicates
(the bound and mu(A) nu(B) recomputed together).
Resolution measures for a partition with m groups:
   full    : all m*m cells guaranteed (diagonal included)
   offdiag : all off-diagonal cells guaranteed
   info    : number of guaranteed cells
We report, per m, the best partitions, and the finest m with a fully
guaranteed partition. Valence-based reference partitions are reported too.
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from pilot_A_static_vs_temporal import EMO, K  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "results"
NBOOT = 200
rng = np.random.default_rng(20261223)
SUBSETS = list(range(1, 2 ** K))  # bitmask over EMO
MASK = np.array([[(s >> i) & 1 for i in range(K)] for s in SUBSETS], float)  # [127, K]


def partitions(items):
    if not items:
        yield []
        return
    first, rest = items[0], items[1:]
    for p in partitions(rest):
        for i in range(len(p)):
            yield p[:i] + [[first] + p[i]] + p[i + 1:]
        yield [[first]] + p


def load_pairs(name):
    if name.startswith("iemocap"):
        import pilot_A_null_worlds as nw
        ds = nw.load_dialogs(name)
    else:
        import pilot_A_null_worlds as nw
        ds = nw.load_dialogs(name)
    out = []
    for p, spk in ds:
        if len(p) >= 2:
            out.append((p[:-1], p[1:]))
    return out


def per_dialog_stats(pairs):
    """Per dialogue: n, sum a(A), sum b(B), sum lower(A,B), sum upper(A,B)."""
    n = np.zeros(len(pairs))
    SA = np.zeros((len(pairs), len(SUBSETS)))
    SB = np.zeros((len(pairs), len(SUBSETS)))
    LO = np.zeros((len(pairs), len(SUBSETS), len(SUBSETS)), np.float32)
    UP = np.zeros((len(pairs), len(SUBSETS), len(SUBSETS)), np.float32)
    for i, (a, b) in enumerate(pairs):
        aA = a @ MASK.T  # [T, 127]
        bB = b @ MASK.T
        n[i] = len(a)
        SA[i] = aA.sum(0); SB[i] = bB.sum(0)
        LO[i] = np.maximum(0, aA[:, :, None] + bB[:, None, :] - 1).sum(0)
        UP[i] = np.minimum(aA[:, :, None], bB[:, None, :]).sum(0)
    return n, SA, SB, LO, UP


def guaranteed(w, n, SA, SB, LO, UP):
    """Sign guarantee matrix [127,127]: +1 positive, -1 negative, 0 not."""
    N = w @ n
    mu = (w @ SA) / N; nu = (w @ SB) / N
    lo = np.tensordot(w, LO, 1) / N; up = np.tensordot(w, UP, 1) / N
    base = mu[:, None] * nu[None, :]
    g = np.zeros_like(base, int)
    g[lo > base + 1e-12] = 1
    g[up < base - 1e-12] = -1
    return g, lo, up, base


def idx_of(group):
    return sum(1 << EMO.index(e) for e in group) - 1


def run(name):
    pairs = load_pairs(name)
    n, SA, SB, LO, UP = per_dialog_stats(pairs)
    D = len(pairs)
    g0, lo, up, base = guaranteed(np.ones(D), n, SA, SB, LO, UP)
    # bootstrap: fraction of replicates with the same guaranteed sign
    agree = np.zeros_like(g0, float)
    for _ in range(NBOOT):
        w = np.bincount(rng.integers(0, D, D), minlength=D).astype(float)
        gb, *_ = guaranteed(w, n, SA, SB, LO, UP)
        agree += (gb == g0) & (g0 != 0)
    robust = np.where(agree / NBOOT >= 0.975, g0, 0)
    parts = list(partitions(EMO))
    rows = []
    for P in parts:
        ids = [idx_of(G) for G in P]
        m = len(P)
        sub = robust[np.ix_(ids, ids)]
        sub0 = g0[np.ix_(ids, ids)]
        off = ~np.eye(m, dtype=bool)
        rows.append(dict(groups=["+".join(G) for G in P], m=m,
                         n_guar=int((sub != 0).sum()), full=bool((sub != 0).all()),
                         offdiag=bool((sub[off] != 0).all()) if m > 1 else True,
                         full_point=bool((sub0 != 0).all()),
                         diag_pos=int((np.diag(sub) == 1).sum())))
    print(f"== {name}: dialogs={D} pairs={int(n.sum())}")
    best = {}
    for m in range(1, K + 1):
        R = [r for r in rows if r["m"] == m]
        nf = sum(r["full"] for r in R)
        nfp = sum(r["full_point"] for r in R)
        top = max(R, key=lambda r: (r["full"], r["n_guar"]))
        best[m] = dict(n_partitions=len(R), n_full=nf, n_full_point=nfp, top=top)
        print(f"   m={m}: partitions={len(R):3d} fully guaranteed={nf:3d} (point est {nfp:3d})  best: {top['groups']} guaranteed {top['n_guar']}/{m*m}")
    finest = max([m for m in best if best[m]["n_full"] > 0], default=0)
    print(f"   finest fully guaranteed resolution m* = {finest}")
    for m in (finest,):
        for r in [r for r in rows if r["m"] == m and r["full"]][:10]:
            print(f"      {r['groups']}  diag positive={r['diag_pos']}/{m}")
    refs = {"valence3": [["joy"], ["neutral", "surprise"], ["sadness", "fear", "anger", "disgust"]],
            "valence3b": [["joy", "surprise"], ["neutral"], ["sadness", "fear", "anger", "disgust"]],
            "pos_neg_neu_sur": [["joy"], ["neutral"], ["surprise"], ["sadness", "fear", "anger", "disgust"]],
            "neutral_vs_rest": [["neutral"], ["joy", "sadness", "fear", "anger", "surprise", "disgust"]]}
    for k, P in refs.items():
        ids = [idx_of(G) for G in P]
        sub = robust[np.ix_(ids, ids)]
        L = [[f"{EMO_SHORT(P[i])}->{EMO_SHORT(P[j])}:{'+' if sub[i,j]>0 else '-' if sub[i,j]<0 else '?'}" for j in range(len(P))] for i in range(len(P))]
        print(f"   ref {k}: guaranteed {int((sub!=0).sum())}/{len(P)**2}  " + " ".join(x for row in L for x in row))
    (OUT / f"pilot_E_partition_resolution_{name}.json").write_text(json.dumps(dict(best={str(k): v for k, v in best.items()}, finest=finest, rows=rows), indent=1))


def EMO_SHORT(G):
    return "+".join(e[:3] for e in G)


if __name__ == "__main__":
    for nm in sys.argv[1:]:
        run(nm)
