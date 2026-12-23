"""Paper E: (1) resolution-guarantee trade-off curve, (2) finite-observer
uncertainty.

(1) From the exhaustive K=7 results (pilot_E_partition_resolution.py, robust
    guarantees): for each m, the best share of guaranteed cells; and for
    tau in {1.0, 0.9, 0.8} the largest m with a partition whose guaranteed
    share >= tau.
(2) Observer resampling: each item's label distribution is estimated from R
    annotators. A replicate resamples dialogues (bootstrap) AND, within each
    item, R annotator labels with replacement from its empirical distribution
    (multinomial plug-in). A cell is guaranteed if it is guaranteed with the
    same sign in >= 97.5% of NREP replicates. Greedy search (validated against
    exhaustive search in 34) gives m under this stricter rule; the exhaustive
    m* partitions of 26 are re-checked.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from pilot_A_static_vs_temporal import EMO, K, load  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "results"
NREP = 100


def tradeoff(name):
    rows = json.load(open(OUT / f"pilot_E_partition_resolution_{name}.json"))["rows"]
    best = {}
    for r in rows:
        best[r["m"]] = max(best.get(r["m"], 0), r["n_guar"] / r["m"] ** 2)
    res = {"best_share": best}
    for tau in (1.0, 0.9, 0.8):
        res[f"m_tau{tau}"] = max([m for m, s in best.items() if s >= tau - 1e-12], default=0)
    return res


def dialogs_counts(name):
    if name.startswith("iemocap"):
        from iemocap_load import load_iemocap
        kind = name.split("_")[1]
        out = []
        for d in load_iemocap(Path(__file__).resolve().parent.parent / "data_iemocap_raw/view_all", "anger"):
            if d["kind"] != kind:
                continue
            V = d["V"]; ok = ~np.all(np.isnan(V[:, :, 0]), axis=0)
            c = np.nansum(V[:, ok], axis=0)  # soft counts over evaluators
            out.append(c)
        return out
    return [c for c, spk, keep in load(name)]


class Rep:
    def __init__(self, counts, seed=20261223):
        rng = np.random.default_rng(seed)
        D = len(counts)
        self.reps = []  # list of (a, b) arrays per replicate, replicate 0 = original
        def pairs_of(cs):
            A, B = [], []
            for c in cs:
                p = c / np.maximum(c.sum(1, keepdims=True), 1e-12)
                if len(p) >= 2:
                    A.append(p[:-1]); B.append(p[1:])
            return np.concatenate(A).astype(np.float32), np.concatenate(B).astype(np.float32)
        self.reps.append(pairs_of(counts))
        for _ in range(NREP):
            idx = rng.integers(0, D, D)
            cs = []
            for i in idx:
                c = counts[i]
                R = np.maximum(np.rint(c.sum(1)).astype(int), 1)
                p = c / np.maximum(c.sum(1, keepdims=True), 1e-12)
                cs.append(np.array([rng.multinomial(r, q / q.sum()) if q.sum() > 0 else np.zeros(K) for r, q in zip(R, p)], float))
            self.reps.append(pairs_of(cs))
        self.cache = {}

    def sign(self, A, B):
        key = (A, B)
        if key in self.cache:
            return self.cache[key]
        g = []
        for a, b in self.reps:
            aA = a[:, list(A)].sum(1); bB = b[:, list(B)].sum(1)
            base = aA.mean() * bB.mean()
            lo = np.maximum(0, aA + bB - 1).mean(); up = np.minimum(aA, bB).mean()
            g.append(1 if lo > base + 1e-9 else (-1 if up < base - 1e-9 else 0))
        g = np.array(g)
        v = int(g[0]) if g[0] != 0 and np.mean(g[1:] == g[0]) >= 0.975 else 0
        self.cache[key] = v
        return v

    def table(self, P):
        return np.array([[self.sign(A, B) for B in P] for A in P])


def greedy(G):
    P = [(i,) for i in range(K)]
    found = 0
    while len(P) > 1:
        if (G.table(P) != 0).all():
            found = max(found, len(P))
        best = None
        for i in range(len(P)):
            for j in range(i + 1, len(P)):
                Q = [g for k, g in enumerate(P) if k not in (i, j)] + [tuple(sorted(P[i] + P[j]))]
                sc = (G.table(Q) != 0).mean()
                mass = G.reps[0][0][:, list(P[i] + P[j])].sum()
                if best is None or (sc, mass) > (best[0], best[1]):
                    best = (sc, mass, Q)
        P = best[2]
    return found


if __name__ == "__main__":
    out = {}
    for nm in sys.argv[1:]:
        t = tradeoff(nm)
        G = Rep(dialogs_counts(nm))
        mg = greedy(G)
        ex = json.load(open(OUT / f"pilot_E_partition_resolution_{nm}.json"))
        mstar = ex["finest"]
        still = []
        for r in ex["rows"]:
            if r["m"] == mstar and r["full"]:
                P = [tuple(sorted(EMO.index(e) for e in g.split("+"))) for g in r["groups"]]
                still.append(bool((G.table(P) != 0).all()))
        out[nm] = dict(tradeoff=t, m_greedy_observer=mg, mstar_dialog_only=mstar,
                       mstar_partitions_surviving=f"{sum(still)}/{len(still)}")
        bs = " ".join(f"m{m}:{s:.2f}" for m, s in sorted(t["best_share"].items(), key=lambda x: int(x[0])))
        print(f"== {nm}: best guaranteed share by m: {bs}")
        print(f"   largest m with share>=1.0/0.9/0.8: {t['m_tau1.0']}/{t['m_tau0.9']}/{t['m_tau0.8']}")
        print(f"   with observer resampling: greedy m={mg} (dialogue bootstrap only: m*={mstar}); m* partitions still fully guaranteed: {sum(still)}/{len(still)}")
    (OUT / f"pilot_E_tradeoff_observers_{'_'.join(sys.argv[1:])}.json").write_text(json.dumps(out, indent=1, default=str))
