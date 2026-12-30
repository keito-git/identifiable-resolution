"""Simulation study for the CSDA version of paper E.

Synthetic multi-annotator sequences with known generative structure.
Each sequence has its own category composition (heterogeneity between sequences).
True states follow a within-sequence Markov chain; a fixed panel of R annotators labels
every item with confusion between neighbouring categories. Only the label distributions
are passed to the analysis, as in released corpora.

Scenarios
  null       : no order structure (states drawn i.i.d. from the sequence composition)
  structured : persistence rho and one directed transition 0 -> 1 of strength delta

For each setting we count guaranteed aggregated transitions under the pooled and the
order-free baselines. In the null scenario every guarantee is false. In the structured
scenario a guarantee is correct when its sign equals the population sign of the
same-annotator cell relative to the population order-free baseline.

Output: results/r6_simulation.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from r5_blocks import Blocks, is_agg_transition  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"
K, R, T = 5, 3, 20
Q = 0.7            # probability that an annotator gives the true state
TOL = 1e-12


def simulate(N, alpha, rho, delta, rng, shift=0.0):
    """Return list of label-distribution arrays (T x K) and same-annotator pair tables."""
    seqs, same = [], np.zeros((K, K))
    npairs = 0
    for _ in range(N):
        pi = rng.dirichlet(alpha * np.ones(K))
        z = np.empty(T, int)
        z[0] = rng.choice(K, p=pi)
        for t in range(1, T):
            u = rng.random()
            if u < rho:
                z[t] = z[t - 1]
            elif z[t - 1] == 0 and u < rho + delta:
                z[t] = 1
            elif rho + delta <= u < rho + delta + shift:
                z[t] = (z[t - 1] + 1) % K
            else:
                z[t] = rng.choice(K, p=pi)
        # annotators: true state w.p. Q, else one of the two neighbouring categories
        lab = np.empty((R, T), int)
        for e in range(R):
            ok = rng.random(T) < Q
            side = rng.choice([-1, 1], size=T)
            lab[e] = np.where(ok, z, (z + side) % K)
        x = np.zeros((T, K))
        for e in range(R):
            x[np.arange(T), lab[e]] += 1.0 / R
        seqs.append(x)
        for e in range(R):
            np.add.at(same, (lab[e, :-1], lab[e, 1:]), 1.0 / R)
        npairs += T - 1
    return seqs, same / npairs


def order_free_exact(B, seqs):
    """Exact order-free baseline for text-type data (Eq. 3 / Proposition 5)."""
    num = np.zeros(len(B.gi)); n = 0
    for x in seqs:
        al = x @ B.MASK.T
        g, h = al[:, B.gi], al[:, B.hj]
        Ts = x.shape[0]
        e = (Ts / (Ts - 1)) * g.mean(0) * h.mean(0) - (g * h).sum(0) / (Ts * (Ts - 1))
        num += (Ts - 1) * e; n += Ts - 1
    return num / n


def analyse(B, seqs, aggk):
    a = np.concatenate([x[:-1] for x in seqs]); b = np.concatenate([x[1:] for x in seqs])
    sid = np.concatenate([np.full(x.shape[0] - 1, s) for s, x in enumerate(seqs)])
    st = B.stats(a, b, sid)
    agg = B.summarize(st)
    agg["base_ord"] = order_free_exact(B, seqs)
    out = {}
    for base in ("base_pool", "base_ord"):
        bs = agg[base]
        sg = np.where(agg["lo"] > bs + TOL, 1, np.where(agg["hi"] < bs - TOL, -1, 0))
        out[base] = sg[aggk]
    return out


def population_truth(B, aggk, alpha, rho, delta, rng, N=20000, shift=0.0):
    seqs, same = simulate(N, alpha, rho, delta, rng, shift)
    cell = np.array([same[np.ix_([i for i in range(K) if (B.S[g] >> i) & 1],
                                  [j for j in range(K) if (B.S[h] >> j) & 1])].sum()
                     for g, h in zip(B.gi, B.hj)])
    base = order_free_exact(B, seqs)
    d = (cell - base)[aggk]
    return np.where(d > 2e-3, 1, np.where(d < -2e-3, -1, 0)), d


def main(which="main"):
    t0 = time.time()
    B = Blocks(K)
    aggk = np.array([k for k in range(len(B.gi)) if is_agg_transition(B, k)])
    reps = 100
    res = dict(K=K, R=R, T=T, Q=Q, reps=reps, candidates=int(len(aggk)), settings=[])
    rng = np.random.default_rng(20261230)
    scen = {"null": (0.0, 0.0, 0.0), "structured": (0.3, 0.3, 0.0)}
    if which == "switch":
        scen = {"switching": (0.0, 0.0, 0.6)}
    if which == "switchweak":
        scen = {"switching_weak": (0.0, 0.0, 0.15)}
    truths = {}
    for alpha in (0.5, 5.0):
        for sc, (rho, delta, shift) in scen.items():
            if sc != "null":
                truths[(alpha, sc)] = population_truth(B, aggk, alpha, rho, delta, rng, shift=shift)
            for N in (50, 200, 800):
                rec = {b: dict(n_guar=[], n_false=[], n_correct=[], n_wrong_sign=[], n_spurious=[]) for b in ("base_pool", "base_ord")}
                for _ in range(reps):
                    seqs, _ = simulate(N, alpha, rho, delta, rng, shift)
                    sg = analyse(B, seqs, aggk)
                    for base, s in sg.items():
                        g = s != 0
                        rec[base]["n_guar"].append(int(g.sum()))
                        if sc == "null":
                            rec[base]["n_false"].append(int(g.sum()))
                        else:
                            tr = truths[(alpha, sc)][0]
                            rec[base]["n_correct"].append(int((g & (s == tr)).sum()))
                            rec[base]["n_wrong_sign"].append(int((g & (tr != 0) & (s == -tr)).sum()))
                            rec[base]["n_spurious"].append(int((g & (tr == 0)).sum()))
                summ = {}
                for base, r in rec.items():
                    d = {k: float(np.mean(v)) for k, v in r.items() if v}
                    d["any_guar_share"] = float(np.mean(np.array(r["n_guar"]) > 0))
                    if sc != "null":
                        tr = truths[(alpha, sc)][0]
                        ng = np.array(r["n_guar"], float)
                        nc = np.array(r["n_correct"], float)
                        d["precision"] = float(nc.sum() / max(ng.sum(), 1))
                        d["recall"] = float(np.mean(nc) / max((tr != 0).sum(), 1))
                        d["truth_nonzero"] = int((tr != 0).sum())
                    summ[base] = d
                res["settings"].append(dict(alpha=alpha, scenario=sc, N=N, summary=summ))
                print(f"alpha={alpha} {sc} N={N}: " + "; ".join(
                    f"{b}: guar={s['n_guar']:.1f}" + (f" prec={s['precision']:.3f} rec={s['recall']:.3f}" if 'precision' in s else "")
                    for b, s in summ.items()) + f" ({time.time()-t0:.0f}s)", flush=True)
    fn = "r6_simulation.json" if which == "main" else f"r6_simulation_{which}.json"
    (OUT / fn).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "main")
