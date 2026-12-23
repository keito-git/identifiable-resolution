"""IEMOCAP new-E: where does the observed same-evaluator coupling sit inside
the identified set, computed on exactly matching margins?

For each adjacent turn pair (t, t+1) let E_t be the evaluators who labelled
both turns. Margins a_t = mean_{e in E_t} v_{e,t}, b_t = mean_{e in E_t} v_{e,t+1}.
  observed coupling   X_t^obs = mean_{e in E_t} v_{e,t} v_{e,t+1}^T  (in U(a_t, b_t))
  independence        a_t b_t^T
  cross-evaluator     mean_{e != f in E_t} v_{e,t} v_{f,t+1}^T
Persistence P(M) = (1/K) sum_i M_ii / r_i with r = sum_t a_t / n fixed, so P is
linear in M. Its maximum over the identified set is sum_i min(a_ti, b_ti)
(attainable jointly); its minimum is solved by a small LP per pair.
Also reported per kind (improvised / scripted) and lag type (all adjacent turn
pairs are cross-speaker at the turn level in dyadic dialogues).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).parent))
from iemocap_load import K, load_iemocap  # noqa: E402
from pilot_iemocap import turn_reduce  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "results"
NBOOT = 1000
SEED = 20261222
OFF = ~np.eye(K, dtype=bool)

# equality constraints of a K x K transportation polytope
A_eq = np.zeros((2 * K, K * K))
for i in range(K):
    A_eq[i, i * K:(i + 1) * K] = 1
    A_eq[K + i, i::K] = 1


def min_diag(a, b, w):
    c = np.zeros(K * K)
    for i in range(K):
        c[i * K + i] = w[i]
    res = linprog(c, A_eq=A_eq, b_eq=np.r_[a, b], bounds=(0, None), method="highs")
    X = res.x.reshape(K, K)
    return X


def per_dialog(d, lag=1):
    V, spk = turn_reduce(d)
    have = ~np.isnan(V[:, :, 0])
    Vz = np.nan_to_num(V)
    E, T, _ = V.shape
    rows = []
    for t in range(T - lag):
        es = np.flatnonzero(have[:, t] & have[:, t + lag])
        if len(es) < 2:
            continue
        x, y = Vz[es, t], Vz[es, t + lag]
        a, b = x.mean(0), y.mean(0)
        obs = np.einsum("ei,ej->ij", x, y) / len(es)
        tot = np.outer(x.sum(0), y.sum(0))
        cross = (tot - np.einsum("ei,ej->ij", x, y)) / (len(es) * (len(es) - 1))
        rows.append((a, b, obs, cross))
    return dict(kind=d["kind"], rows=rows)


def evaluate(dlg, w_dialog):
    A, B, O, C, wt = [], [], [], [], []
    for wd, d in zip(w_dialog, dlg):
        if wd == 0:
            continue
        for a, b, o, c in d["rows"]:
            A.append(a); B.append(b); O.append(o); C.append(c); wt.append(wd)
    A, B, O, C, wt = map(np.array, (A, B, O, C, wt))
    W = wt / wt.sum()
    r = (W[:, None] * A).sum(0)
    q = (W[:, None] * B).sum(0)
    inv = 1.0 / np.maximum(r, 1e-12)
    Pfun = lambda M: float((np.diag(M) * inv).mean())
    Mobs = np.einsum("n,nij->ij", W, O)
    Mcross = np.einsum("n,nij->ij", W, C)
    Mind = np.einsum("n,ni,nj->ij", W, A, B)
    hi = float((W[:, None] * np.minimum(A, B)).sum(0).dot(inv) / K)
    return dict(Mobs=Mobs, Mcross=Mcross, Mind=Mind, base=np.outer(r, q), Pfun=Pfun, hi=hi,
                A=A, B=B, W=W, inv=inv)


def summarize(ev, lo):
    P = ev["Pfun"]
    lift = lambda M: np.log2(np.maximum(M, 1e-12) / ev["base"])[OFF]
    po, pc, pi, hi = P(ev["Mobs"]), P(ev["Mcross"]), P(ev["Mind"]), ev["hi"]
    return dict(persist_obs=po, persist_cross=pc, persist_ind=pi, persist_lo=lo, persist_hi=hi,
                pos_obs=(po - lo) / (hi - lo), pos_ind=(pi - lo) / (hi - lo), pos_cross=(pc - lo) / (hi - lo),
                rank_ind_vs_obs=float(spearmanr(lift(ev["Mind"]), lift(ev["Mobs"]))[0]),
                sign_agree_ind_vs_obs=float((np.sign(lift(ev["Mind"])) == np.sign(lift(ev["Mobs"]))).mean()))


def lo_bound(ev):
    tot = 0.0
    for a, b, w in zip(ev["A"], ev["B"], ev["W"]):
        X = min_diag(a, b, ev["inv"])
        tot += w * float((np.diag(X) * ev["inv"]).sum())
    return tot / K


def run(root, frustration, tag, lag):
    dialogs = load_iemocap(Path(root), frustration)
    dlg = [per_dialog(d, lag) for d in dialogs]
    out = {}
    for kind in ("all", "impro", "script"):
        sub = [d for d in dlg if kind == "all" or d["kind"] == kind]
        D = len(sub)
        ev = evaluate(sub, np.ones(D))
        point = summarize(ev, lo_bound(ev))
        rng = np.random.default_rng(SEED)
        keys = ["persist_obs", "persist_cross", "persist_ind", "pos_obs", "pos_ind", "rank_ind_vs_obs"]
        boot = {k: [] for k in keys}
        diff = []
        for _ in range(NBOOT):
            w = rng.multinomial(D, np.ones(D) / D)
            e = evaluate(sub, w)
            P = e["Pfun"]
            po, pc, pi = P(e["Mobs"]), P(e["Mcross"]), P(e["Mind"])
            # cheap lower bound reuse: point lo (bootstrap of lo is costly)
            lo, hi = point["persist_lo"], e["hi"]
            boot["persist_obs"].append(po); boot["persist_cross"].append(pc); boot["persist_ind"].append(pi)
            boot["pos_obs"].append((po - lo) / (hi - lo)); boot["pos_ind"].append((pi - lo) / (hi - lo))
            lift = lambda M: np.log2(np.maximum(M, 1e-12) / e["base"])[OFF]
            boot["rank_ind_vs_obs"].append(float(spearmanr(lift(e["Mind"]), lift(e["Mobs"]))[0]))
            diff.append(po - pc)
        ci = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in boot.items()}
        ci["obs_minus_cross"] = [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))]
        point["obs_minus_cross"] = point["persist_obs"] - point["persist_cross"]
        out[kind] = dict(point=point, ci95=ci, n_dialogs=D, n_pairs=int(sum(len(d["rows"]) for d in sub)))
        print(f"== {tag} lag={lag} {kind} (frustration={frustration}) dialogs={D} pairs={out[kind]['n_pairs']}")
        for k, v in point.items():
            c = f" [{ci[k][0]:+.3f}, {ci[k][1]:+.3f}]" if k in ci else ""
            print(f"   {k:22s} {v:+.3f}{c}")
    (OUT / f"pilot_iemocapE_{tag}_lag{lag}_frus-{frustration}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    root, frustration, tag = sys.argv[1:4]
    for lag in (1, 2):
        run(root, frustration, tag, lag)
