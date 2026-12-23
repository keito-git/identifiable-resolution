"""IEMOCAP pilot: per-evaluator sequences (new A and new E).

Turn level (first utterance of each speaker run). For each dialogue every
evaluator labels all utterances, so the same evaluator's labels at t and t+1
give a directly observed coupling.

new A  - speaker-composition residual rho_E (as pilot_A_speaker_null.py),
         separately for improvised and scripted dialogues.
new E  - lag-1 couplings at the turn level:
           J_same  = mean_{t,e} v_{e,t} v_{e,t+1}^T        (same evaluator)
           J_cross = mean_{t,e!=e'} v_{e,t} v_{e',t+1}^T   (different evaluators)
           J_ind   = mean_t p_t p_{t+1}^T                  (BSETD independence)
         persistence (mean diag of row-normalized matrix), off-diagonal lift
         rank correlation with J_same, and the position of J_same inside the
         Frechet persistence interval [min-persist vertex, max-persist vertex].
Dialogue bootstrap for CIs.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).parent))
import pilot_A_speaker_null as sn  # noqa: E402
from iemocap_load import EMO, K, load_iemocap  # noqa: E402
from pilot_E_vertex_sampling import greedy_vertex  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "results"
NBOOT = 1000
SEED = 20261222
OFF = ~np.eye(K, dtype=bool)


def turn_reduce(d):
    spk = d["spk"]
    idx = np.where(np.r_[True, spk[1:] != spk[:-1]])[0]
    return d["V"][:, idx], spk[idx]


def per_dialog(d):
    V, spk = turn_reduce(d)
    E, T, _ = V.shape
    have = ~np.isnan(V[:, :, 0])
    Vz = np.nan_to_num(V)
    cnt = have.sum(0)
    p = Vz.sum(0) / np.maximum(cnt, 1)[:, None]
    ok = cnt >= 1
    # static: different evaluators on the same utterance
    S, nS = np.zeros((K, K)), 0.0
    for t in range(T):
        es = np.flatnonzero(have[:, t])
        if len(es) < 2:
            continue
        tot = Vz[es, t].sum(0)
        S += (np.outer(tot, tot) - sum(np.outer(Vz[e, t], Vz[e, t]) for e in es)) / (len(es) * (len(es) - 1))
        nS += 1
    # lag-1 couplings
    Js, ns, Jc, nc, Ji, ni = np.zeros((K, K)), 0.0, np.zeros((K, K)), 0.0, np.zeros((K, K)), 0.0
    A, B = [], []
    for t in range(T - 1):
        if not (ok[t] and ok[t + 1]):
            continue
        Ji += np.outer(p[t], p[t + 1]); ni += 1
        A.append(p[t]); B.append(p[t + 1])
        for e in range(E):
            if not have[e, t]:
                continue
            for f in range(E):
                if not have[f, t + 1]:
                    continue
                o = np.outer(Vz[e, t], Vz[f, t + 1])
                if e == f:
                    Js += o; ns += 1
                else:
                    Jc += o; nc += 1
    pk = np.where(ok[:, None], p, 0)
    return dict(kind=d["kind"], S=S, nS=nS, sp=pk.sum(0), n=ok.sum(),
                Js=Js, ns=ns, Jc=Jc, nc=nc, Ji=Ji, ni=ni,
                A=np.array(A).reshape(-1, K), B=np.array(B).reshape(-1, K),
                spk_stats=sn.dialog_stats(p[ok], spk[ok]))


def persist(M):
    T = M / np.maximum(M.sum(1, keepdims=True), 1e-12)
    return float(np.diag(T).mean())


def agg(rows, w):
    g = lambda k: sum(wi * r[k] for wi, r in zip(w, rows) if wi)
    mu = g("sp") / g("n")
    C0 = g("S") / g("nS") - np.outer(mu, mu)
    Js, Jc, Ji = g("Js") / g("ns"), g("Jc") / g("nc"), g("Ji") / g("ni")
    base = np.outer(Ji.sum(1), Ji.sum(0))
    lift = lambda M: np.log2(np.maximum(M, 1e-12) / base)[OFF]
    out = dict(persist_same=persist(Js), persist_cross=persist(Jc), persist_ind=persist(Ji),
               rank_cross_vs_same=float(spearmanr(lift(Jc), lift(Js))[0]),
               rank_ind_vs_same=float(spearmanr(lift(Ji), lift(Js))[0]),
               trace_same_minus_cross=float(np.trace(Js - Jc)))
    sp = sn.summarize([r["spk_stats"] for r in rows], w, C0)
    for key in ("k1_cross", "k2_same"):
        if key in sp:
            out[f"rhoE_{key}"] = sp[key]["rho_E"]
    return out, C0, Js, Jc, Ji


def frechet_position(rows):
    A = np.concatenate([r["A"] for r in rows]); B = np.concatenate([r["B"] for r in rows])
    diag = [i * K + i for i in range(K)]
    offc = [x for x in range(K * K) if x not in diag]
    hi = persist(greedy_vertex(A, B, diag + offc))
    lo = persist(greedy_vertex(A, B, offc + diag))
    return lo, hi


def report(tag, rows):
    D = len(rows)
    point, C0, Js, Jc, Ji = agg(rows, np.ones(D))
    lo, hi = frechet_position(rows)
    point["frechet_persist_lo"], point["frechet_persist_hi"] = lo, hi
    point["position_same_in_interval"] = (point["persist_same"] - lo) / (hi - lo)
    point["position_ind_in_interval"] = (point["persist_ind"] - lo) / (hi - lo)
    rng = np.random.default_rng(SEED)
    keys = [k for k in point if isinstance(point[k], float) and not k.startswith("frechet") and not k.startswith("position")]
    boot = {k: [] for k in keys}
    for _ in range(NBOOT):
        w = rng.multinomial(D, np.ones(D) / D)
        b, *_ = agg(rows, w)
        for k in keys:
            boot[k].append(b.get(k, np.nan))
    ci = {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in boot.items()}
    print(f"== {tag}: dialogs={D}")
    for k in point:
        c = f" [{ci[k][0]:+.3f}, {ci[k][1]:+.3f}]" if k in ci else ""
        print(f"   {k:28s} {point[k]:+.3f}{c}")
    return dict(point=point, ci95=ci, n_dialogs=D, Js=Js.tolist(), Jc=Jc.tolist(), Ji=Ji.tolist())


def main(root: str, frustration: str = "anger", tag: str = "session1"):
    dialogs = load_iemocap(Path(root), frustration)
    rows = [per_dialog(d) for d in dialogs]
    res = {}
    for kind in ("all", "impro", "script"):
        sub = [r for r in rows if kind == "all" or r["kind"] == kind]
        res[kind] = report(f"{tag} {kind} (frustration={frustration})", sub)
    (OUT / f"pilot_iemocap_{tag}_frus-{frustration}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
