"""Paper E outside emotion: Dreem Open Datasets (DOD-H 25 healthy, DOD-O 55
OSA patients), 5 sleep technologists per record, 30-s epochs, stages
W, N1, N2, N3, REM (-1 = unscored -> missing). Scorer hypnograms from
github.com/Dreem-Organization/dreem-learning-evaluation (MIT licence).

Hide scorer identities -> soft label p_t = share of scorers per stage.
Then, as for emotion:
 (1) identity X_ind = X_same/R + (R-1)/R X_diff; dependence of same-scorer
     adjacent judgements (MI) ;
 (2) persistence P = mean_i M_ii / mu_i: identified interval (max = sum min,
     min = LP per distinct (a,b) pair, cached), position of the same-scorer
     value, independence error;
 (3) finest fully guaranteed grouping m* over all 52 partitions of 5 stages,
     record-level bootstrap (97.5% rule) ;
 (4) minimal MI to flip each non-guaranteed off-diagonal lift sign;
 (5) persistence-tilted coupling: lambda learned on DOD-H -> tested on DOD-O
     and vice versa; and lambda transferred from IEMOCAP (2.6).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

sys.path.insert(0, str(Path(__file__).parent))
from pilot_E_dependence import sinkhorn, kl  # noqa: E402
from pilot_E_partition_resolution import partitions  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent / "data_dreem_scorers_raw/repo/scorers"
OUT = Path(__file__).resolve().parent.parent / "results"
ST = ["W", "N1", "N2", "N3", "REM"]
K = 5
OFF = ~np.eye(K, dtype=bool)
rng = np.random.default_rng(20261223)


def load():
    recs = []
    for ds in ("dodh", "dodo"):
        sc = sorted((ROOT / ds).iterdir())
        ids = sorted(p.name for p in sc[0].iterdir())
        for rid in ids:
            H = [json.loads((s / rid).read_text()) for s in sc]
            T = min(len(h) for h in H)
            V = np.full((len(sc), T, K), np.nan)
            for e, h in enumerate(H):
                h = np.array(h[:T])
                ok = (h >= 0) & (h < K)
                V[e, ok] = np.eye(K)[h[ok]]
            recs.append(dict(ds=ds, id=rid, V=V))
    return recs


def pairs(recs):
    out = []
    for r in recs:
        V = r["V"]
        for t in range(V.shape[1] - 1):
            pres = ~np.isnan(V[:, t, 0]) & ~np.isnan(V[:, t + 1, 0])
            R = pres.sum()
            if R < 2:
                continue
            vt, vn = V[pres, t], V[pres, t + 1]
            out.append((r["ds"], r["id"], vt.mean(0), vn.mean(0), np.einsum("ei,ej->ij", vt, vn) / R, R))
    return out


_cache = {}


def min_persist_pair(a, b, w):
    """min sum_i w_i X_ii over couplings of a, b (LP, cached)."""
    key = (tuple(np.round(a, 6)), tuple(np.round(b, 6)), tuple(np.round(w, 8)))
    if key in _cache:
        return _cache[key]
    c = np.zeros(K * K); c[[i * K + i for i in range(K)]] = w
    Aeq = np.zeros((2 * K, K * K))
    for i in range(K):
        Aeq[i, i * K:(i + 1) * K] = 1
        Aeq[K + i, i::K] = 1
    res = linprog(c, A_eq=Aeq, b_eq=np.r_[a, b], bounds=(0, None), method="highs")
    X = res.x.reshape(K, K)
    _cache[key] = X
    return X


def main():
    recs = load()
    P = pairs(recs)
    ds = np.array([x[0] for x in P]); rid = np.array([x[1] for x in P])
    a = np.array([x[2] for x in P]); b = np.array([x[3] for x in P]); S = np.array([x[4] for x in P])
    R = np.array([x[5] for x in P])
    I = a[:, :, None] * b[:, None, :]
    print(f"records={len(recs)} pairs={len(P)} mean scorers per pair={R.mean():.2f}")
    diff = (I * (R * R)[:, None, None] - S * R[:, None, None]) / (R * (R - 1))[:, None, None]
    err = np.abs(I - (S / R[:, None, None] + ((R - 1) / R)[:, None, None] * diff)).max()
    mi_same = kl(S, a, b).mean()
    print(f"(1) identity max err={err:.1e}; same-scorer MI={mi_same:.4f} nats/pair; share of pairs with unanimous both epochs={np.mean((a.max(1)>0.999)&(b.max(1)>0.999)):.2f}")
    out = dict(n_pairs=len(P), mi_same=float(mi_same))
    # (2) persistence interval
    mu = a.mean(0)
    w = 1 / (K * mu)
    Mi, Ms = I.mean(0), S.mean(0)
    Pi, Ps = (np.diag(Mi) * w).sum(), (np.diag(Ms) * w).sum()
    Phi = (np.minimum(a, b) * w).sum(1).mean()
    Plo = np.mean([(np.diag(min_persist_pair(x, y, w)) * w).sum() for x, y in zip(a, b)])
    pos = (Ps - Plo) / (Phi - Plo)
    print(f"(2) persistence: interval [{Plo:.3f},{Phi:.3f}] width={Phi-Plo:.3f}  same-scorer={Ps:.3f} independence={Pi:.3f} |ind-obs|={abs(Pi-Ps):.3f}  position={pos:.2f} (distinct LPs {len(_cache)})")
    out["persistence"] = dict(lo=Plo, hi=Phi, same=Ps, ind=Pi, pos=pos)
    # (3) partition resolution
    masks = {}
    def gid(G):
        return tuple(sorted(ST.index(s) for s in G))
    recids = sorted(set(rid))
    ridx = {r: np.flatnonzero(rid == r) for r in recids}
    def sign_table(sel, Ps_):
        res = {}
        mu_, nu_ = a[sel].mean(0), b[sel].mean(0)
        for P_ in Ps_:
            gs = [list(gid(G)) for G in P_]
            m = len(gs)
            g = np.zeros((m, m), int)
            for i, A in enumerate(gs):
                aA = a[sel][:, A].sum(1); muA = mu_[A].sum()
                for j, B in enumerate(gs):
                    bB = b[sel][:, B].sum(1); nuB = nu_[B].sum()
                    lo = np.maximum(0, aA + bB - 1).mean(); up = np.minimum(aA, bB).mean()
                    base = muA * nuB
                    g[i, j] = 1 if lo > base + 1e-12 else (-1 if up < base - 1e-12 else 0)
            res[tuple(map(tuple, gs))] = g
        return res
    parts = list(partitions(ST))
    g0 = sign_table(np.arange(len(P)), parts)
    agree = {k: np.zeros_like(v, float) for k, v in g0.items()}
    for _ in range(200):
        sel = np.concatenate([ridx[r] for r in rng.choice(recids, len(recids))])
        gb = sign_table(sel, parts)
        for k in g0:
            agree[k] += (gb[k] == g0[k]) & (g0[k] != 0)
    best = {}
    for k, g in g0.items():
        rob = np.where(agree[k] / 200 >= 0.975, g, 0)
        m = len(k)
        full = bool((rob != 0).all())
        best.setdefault(m, []).append((full, int((rob != 0).sum()), [ "+".join(ST[i] for i in G) for G in k]))
    print("(3) guaranteed resolution:")
    mstar = 0
    for m in sorted(best):
        nf = sum(x[0] for x in best[m])
        if nf:
            mstar = m
        top = max(best[m])
        print(f"   m={m}: partitions={len(best[m])} fully guaranteed={nf}  best={top[2]} ({top[1]}/{m*m})")
    print(f"   m* = {mstar}")
    out["mstar"] = mstar
    # (4) flip costs
    base = np.outer(a.mean(0), b.mean(0))
    lo = np.maximum(0, a[:, :, None] + b[:, None, :] - 1).mean(0); up = np.minimum(a[:, :, None], b[:, None, :]).mean(0)
    costs = {}
    for i in range(K):
        for j in range(K):
            if i == j or lo[i, j] > base[i, j] or up[i, j] < base[i, j]:
                continue
            s = np.sign(Mi[i, j] - base[i, j])
            E = np.zeros((K, K)); E[i, j] = 1
            l_, h_ = (-40.0, 0.0) if s > 0 else (0.0, 40.0)
            for _ in range(30):
                mid = (l_ + h_) / 2
                c = sinkhorn(a, b, np.exp(mid * E), 150)[:, i, j].mean()
                crossed = (c - base[i, j]) * s <= 0
                if s > 0:
                    l_, h_ = (mid, h_) if crossed else (l_, mid)
                else:
                    l_, h_ = (l_, mid) if crossed else (mid, h_)
            th = l_ if s > 0 else h_
            costs[f"{ST[i]}->{ST[j]}"] = float(kl(sinkhorn(a, b, np.exp(th * E), 150), a, b).mean())
    print(f"(4) non-guaranteed off-diagonal cells={len(costs)}/20  MI to flip: " + ", ".join(f"{k}={v:.4f}" for k, v in sorted(costs.items(), key=lambda x: x[1])))
    out["flip"] = costs
    # (5) lambda transfer
    lams = np.round(np.arange(0, 6.01, 0.1), 2)
    Xl = {l: sinkhorn(a, b, np.exp(l * np.eye(K))) for l in lams}
    def evaluate(te, lam):
        M = Xl[lam][te].mean(0); T_ = S[te].mean(0)
        Ls = np.log2(np.maximum(T_, 1e-12) / np.outer(a[te].mean(0), b[te].mean(0)))
        Lm = np.log2(np.maximum(M, 1e-12) / np.outer(a[te].mean(0), b[te].mean(0)))
        return np.linalg.norm(M - T_), abs(np.trace(M) - np.trace(T_)), (np.sign(Lm[OFF]) == np.sign(Ls[OFF])).mean()
    print("(5) persistence-tilted coupling")
    out["tilt"] = {}
    for tr_ds, te_ds in (("dodh", "dodo"), ("dodo", "dodh")):
        tr, te = ds == tr_ds, ds == te_ds
        lh = lams[int(np.argmin([np.linalg.norm(Xl[l][tr].mean(0) - S[tr].mean(0)) for l in lams]))]
        for lab, lam in (("independence", 0.0), (f"learned on {tr_ds} ({lh})", lh), ("from IEMOCAP (2.6)", 2.6)):
            f, d, sg = evaluate(te, lam)
            out["tilt"][f"{tr_ds}->{te_ds}:{lab}"] = dict(frob=f, diag=d, sign=sg)
            print(f"   test {te_ds}: {lab:26s} matrix err={f:.4f} persistence err={d:.4f} sign agreement={sg:.3f}")
    (OUT / "pilot_E_sleep.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
