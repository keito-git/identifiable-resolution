"""Paper E: algorithm and properties of the guaranteed resolution.

(1) Monotonicity: if a partition is fully guaranteed, is every coarsening of
    it fully guaranteed? Checked on the exhaustive results of
    pilot_E_partition_resolution.py (K = 7).
(2) Greedy agglomeration: start from singletons; at each step merge the pair
    of groups whose merge maximises the number of guaranteed cells (ties: the
    pair with the largest mass); record the first m (from the top) at which the
    partition is fully guaranteed. Compared with the exhaustive m*.
(3) Larger K: IEMOCAP with the original 9 categories (neutral, happiness,
    excited, sadness, fear, anger, frustration, surprise, disgust), exhaustive
    over Bell(9) = 21,147 partitions vs greedy.
Guarantee rule as in pilot_E_partition_resolution.py (cellwise Frechet bounds
of the collapsed table vs mu(A) nu(B); dialogue bootstrap, 97.5% rule).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from pilot_E_partition_resolution import partitions  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "results"
NBOOT = 200


class Guarantee:
    """Cell guarantees for arbitrary group pairs, cached."""

    def __init__(self, pairs, labels, seed=20261223):
        self.labels = labels
        self.K = len(labels)
        self.a = np.concatenate([x for x, _ in pairs]); self.b = np.concatenate([y for _, y in pairs])
        self.dlg = np.concatenate([np.full(len(x), i) for i, (x, _) in enumerate(pairs)])
        D = len(pairs)
        rng = np.random.default_rng(seed)
        self.W = np.stack([np.ones(D)] + [np.bincount(rng.integers(0, D, D), minlength=D).astype(float) for _ in range(NBOOT)])
        self.n = np.bincount(self.dlg, minlength=D).astype(float)
        self.N = self.W @ self.n
        self.cache = {}

    def _dsum(self, v):
        return np.bincount(self.dlg, weights=v, minlength=len(self.n))

    def sign(self, A, B):
        key = (A, B)
        if key in self.cache:
            return self.cache[key]
        aA = self.a[:, list(A)].sum(1); bB = self.b[:, list(B)].sum(1)
        S = np.stack([self._dsum(aA), self._dsum(bB), self._dsum(np.maximum(0, aA + bB - 1)), self._dsum(np.minimum(aA, bB))])
        T = (self.W @ S.T) / self.N[:, None]  # [1+NBOOT, 4]
        base = T[:, 0] * T[:, 1]
        g = np.where(T[:, 2] > base + 1e-12, 1, np.where(T[:, 3] < base - 1e-12, -1, 0))
        s0 = g[0]
        ok = s0 != 0 and np.mean(g[1:] == s0) >= 0.975
        val = int(s0) if ok else 0
        self.cache[key] = val
        self.mass = None
        return val

    def table(self, P):
        return np.array([[self.sign(A, B) for B in P] for A in P])


def full(G, P):
    return bool((G.table(P) != 0).all())


def greedy(G):
    P = [(i,) for i in range(G.K)]
    path = []
    while len(P) > 1:
        tab = G.table(P)
        path.append((len(P), [ "+".join(G.labels[i] for i in g) for g in P], int((tab != 0).sum()), bool((tab != 0).all())))
        best = None
        for i in range(len(P)):
            for j in range(i + 1, len(P)):
                Q = [g for k, g in enumerate(P) if k not in (i, j)] + [tuple(sorted(P[i] + P[j]))]
                sc = int((G.table(Q) != 0).sum()) / len(Q) ** 2
                mass = G.a[:, list(P[i] + P[j])].sum()
                if best is None or (sc, mass) > (best[0], best[1]):
                    best = (sc, mass, Q)
        P = best[2]
    m_greedy = max([m for m, _, _, f in path if f], default=0)
    return m_greedy, path


def exhaustive(G):
    best = {}
    for P in partitions(list(range(G.K))):
        P = [tuple(sorted(g)) for g in P]
        m = len(P)
        if full(G, P):
            best.setdefault(m, []).append(["+".join(G.labels[i] for i in g) for g in P])
    m_star = max(best, default=0)
    return m_star, best


def load_pairs_7(name):
    import pilot_A_null_worlds as nw
    return [(p[:-1], p[1:]) for p, _ in nw.load_dialogs(name) if len(p) >= 2]


def load_pairs_iemocap9():
    import iemocap_load as il
    fine = ["neutral", "happiness", "excited", "sadness", "fear", "anger", "frustration", "surprise", "disgust"]
    il.EMO = fine; il.K = len(fine)
    mp = {"neutral state": "neutral", "neutral": "neutral", "happiness": "happiness", "excited": "excited",
          "sadness": "sadness", "fear": "fear", "anger": "anger", "frustration": "frustration",
          "surprise": "surprise", "disgust": "disgust"}
    def parse(rest, frustration):
        rest = rest.split("(")[0]
        return [mp[x.strip(" :\t").lower()] for x in rest.split(";") if x.strip(" :\t").lower() in mp]
    il.parse_labels = parse
    out = []
    for d in il.load_iemocap(Path(__file__).resolve().parent.parent / "data_iemocap_raw/view_all", "anger"):
        ok = ~np.all(np.isnan(d["V"][:, :, 0]), axis=0)
        p = np.nanmean(d["V"][:, ok], axis=0)
        if len(p) >= 2:
            out.append((p[:-1], p[1:]))
    return out, fine


def mono_check(name):
    rows = json.load(open(OUT / f"pilot_E_partition_resolution_{name}.json"))["rows"]
    fullset = {frozenset(frozenset(g.split("+")) for g in r["groups"]): r["full"] for r in rows}
    viol, checked = 0, 0
    for P, f in fullset.items():
        if not f:
            continue
        Pl = list(P)
        for i in range(len(Pl)):
            for j in range(i + 1, len(Pl)):
                Q = frozenset([g for k, g in enumerate(Pl) if k not in (i, j)] + [Pl[i] | Pl[j]])
                checked += 1
                if len(Q) > 1 and not fullset[Q]:
                    viol += 1
    return viol, checked


if __name__ == "__main__":
    from pilot_A_static_vs_temporal import EMO
    res = {}
    for nm in ("emotionlines", "m3ed", "dailydialog_llm", "iemocap_impro", "iemocap_script"):
        v, c = mono_check(nm)
        G = Guarantee(load_pairs_7(nm), EMO)
        t = time.time(); mg, path = greedy(G); tg = time.time() - t
        ex = json.load(open(OUT / f"pilot_E_partition_resolution_{nm}.json"))["finest"]
        print(f"== {nm}: monotonicity violations {v}/{c} single merges of fully guaranteed partitions; exhaustive m*={ex} greedy m={mg} ({tg:.1f}s)")
        for m, g, n, f in path:
            if m <= mg + 1:
                print(f"     greedy m={m}: {g} guaranteed {n}/{m*m}{' FULL' if f else ''}")
        res[nm] = dict(mono_viol=v, mono_checked=c, m_star=ex, m_greedy=mg, path=path)
    pairs, fine = load_pairs_iemocap9()
    G = Guarantee(pairs, fine)
    t = time.time(); mg, path = greedy(G); tg = time.time() - t
    t = time.time(); ms, best = exhaustive(G); te = time.time() - t
    print(f"== IEMOCAP 9 categories ({len(pairs)} dialogues): exhaustive m*={ms} ({te:.0f}s, {len(G.cache)} cells) greedy m={mg} ({tg:.1f}s)")
    for P in best.get(ms, [])[:8]:
        print(f"     exhaustive m*: {P}")
    for m, g, n, f in path:
        if m <= mg + 1:
            print(f"     greedy m={m}: {g} guaranteed {n}/{m*m}{' FULL' if f else ''}")
    res["iemocap9"] = dict(m_star=ms, m_greedy=mg, best=best.get(ms, []), path=path, n_full_by_m={m: len(v) for m, v in best.items()})
    (OUT / "pilot_E_partition_algo.json").write_text(json.dumps(res, indent=1, default=str))
