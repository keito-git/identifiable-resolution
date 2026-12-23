"""Paper E, external review 2 section 8, stages 2 and 3.

Utterance-level adjacent pairs (a = p_t, b = p_{t+1}).
Stage 2 (sensitivity): for each off-diagonal cell (i,j) whose lift sign under
  the independence coupling a b^T is not guaranteed, the minimal dependence
  needed to flip the aggregate sign. The I-projection of {a b^T} onto
  {sum_t X_t,ij = c} with fixed margins is X_t = diag(u_t) exp(theta E_ij)
  diag(v_t) with a theta shared by all pairs, so a one-parameter search on
  theta (bisection) is exact. Cost = mean_t KL(X_t || a_t b_t^T) = mean
  mutual information between the two adjacent judgements (nats).
Stage 3 (learned dependence, IEMOCAP): the same-evaluator coupling
  X_same,t = mean_e v_e,t v_e,t+1^T (evaluators present at both). Tilted
  estimator X_lambda,t = diag(u) exp(lambda I) diag(v) (margins a, b;
  lambda = 0 is independence; it maximises lambda tr X - KL). lambda is
  fitted on 4 sessions (aggregate Frobenius error to X_same) and evaluated on
  the held-out session: error and lift-sign agreement against X_same, for
  lambda = 0 and the fitted lambda. Also checks X_ind = X_same/R + (R-1)/R X_diff.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from pilot_A_static_vs_temporal import EMO, K  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "results"
OFF = ~np.eye(K, dtype=bool)


def sinkhorn(a, b, G, iters=300):
    """Batch: a,b [N,K], G [K,K] -> X [N,K,K] with margins a, b."""
    v = np.ones_like(b)
    for _ in range(iters):
        Kv = v @ G.T
        u = np.where(a > 0, a / np.maximum(Kv, 1e-300), 0)
        Ku = u @ G
        v = np.where(b > 0, b / np.maximum(Ku, 1e-300), 0)
    return u[:, :, None] * G[None] * v[:, None, :]


def kl(X, a, b):
    P = a[:, :, None] * b[:, None, :]
    m = X > 1e-15
    out = np.zeros(len(X))
    for t in range(len(X)):
        mm = m[t]
        out[t] = (X[t][mm] * np.log(X[t][mm] / P[t][mm])).sum()
    return out


def pairs_text(name):
    import pilot_A_null_worlds as nw
    A, B = [], []
    for p, spk in nw.load_dialogs(name):
        if len(p) >= 2:
            A.append(p[:-1]); B.append(p[1:])
    return np.concatenate(A), np.concatenate(B)


def stage2(name):
    a, b = pairs_text(name)
    mu, nu = a.mean(0), b.mean(0)
    base = np.outer(mu, nu)
    ind = (a[:, :, None] * b[:, None, :]).mean(0)
    lo = np.maximum(0, a[:, :, None] + b[:, None, :] - 1).mean(0)
    up = np.minimum(a[:, :, None], b[:, None, :]).mean(0)
    res = {}
    print(f"== stage 2 {name}: pairs={len(a)}")
    costs = []
    for i in range(K):
        for j in range(K):
            if i == j:
                continue
            guar = lo[i, j] > base[i, j] or up[i, j] < base[i, j]
            s = np.sign(ind[i, j] - base[i, j])
            if guar:
                res[f"{EMO[i]}->{EMO[j]}"] = dict(sign=int(s), guaranteed=True)
                continue
            lo_t, hi_t = (-40.0, 0.0) if s > 0 else (0.0, 40.0)
            E = np.zeros((K, K)); E[i, j] = 1

            def cell(th):
                X = sinkhorn(a, b, np.exp(th * E), iters=150)
                return X[:, i, j].mean(), X
            for _ in range(30):
                mid = (lo_t + hi_t) / 2
                c, _ = cell(mid)
                crossed = (c - base[i, j]) * s <= 0
                if s > 0:
                    lo_t, hi_t = (mid, hi_t) if crossed else (lo_t, mid)
                else:
                    lo_t, hi_t = (lo_t, mid) if crossed else (mid, hi_t)
            th = lo_t if s > 0 else hi_t
            c, X = cell(th)
            mi = float(kl(X, a, b).mean())
            costs.append(mi)
            res[f"{EMO[i]}->{EMO[j]}"] = dict(sign=int(s), guaranteed=False, theta=th, mi_to_flip=mi)
    costs = np.array(costs)
    print(f"   non-guaranteed cells={len(costs)}  MI needed to flip (nats/pair): median={np.median(costs):.4f} min={costs.min():.4f} max={costs.max():.4f}")
    order = sorted([(v["mi_to_flip"], k) for k, v in res.items() if not v["guaranteed"]])
    print("   most fragile: " + ", ".join(f"{k}({v:.4f})" for v, k in order[:5]))
    return res, costs


def iemocap_pairs():
    from iemocap_load import load_iemocap
    out = []
    for d in load_iemocap(Path(__file__).resolve().parent.parent / "data_iemocap_raw/view_all", "anger"):
        V = d["V"]
        T = V.shape[1]
        for t in range(T - 1):
            pres = ~np.isnan(V[:, t, 0]) & ~np.isnan(V[:, t + 1, 0])
            R = pres.sum()
            if R < 2:
                continue
            vt, vn = V[pres, t], V[pres, t + 1]
            a, b = vt.mean(0), vn.mean(0)
            same = np.einsum("ei,ej->ij", vt, vn) / R
            ind = np.outer(a, b)
            diff = (ind * R * R - same * R) / (R * (R - 1))
            out.append(dict(session=d["session"], kind=d["kind"], a=a, b=b, same=same, ind=ind, diff=diff, R=R))
    return out


def stage3():
    P = iemocap_pairs()
    print(f"== stage 3 IEMOCAP: pairs with >= 2 common evaluators = {len(P)}")
    # identity check
    err = max(np.abs(x["ind"] - (x["same"] / x["R"] + (x["R"] - 1) / x["R"] * x["diff"])).max() for x in P)
    print(f"   identity X_ind = X_same/R + (R-1)/R X_diff: max abs error {err:.2e}")
    a = np.array([x["a"] for x in P]); b = np.array([x["b"] for x in P])
    S = np.array([x["same"] for x in P]); I = np.array([x["ind"] for x in P])
    sess = np.array([x["session"] for x in P]); kind = np.array([x["kind"] for x in P])
    mi_same = float(kl(S, a, b).mean())
    print(f"   actual dependence of same-evaluator judgements: mean MI = {mi_same:.4f} nats/pair")
    lams = np.round(np.arange(0, 3.01, 0.1), 2)
    Xl = {l: sinkhorn(a, b, np.exp(l * np.eye(K))) for l in lams}
    res = {"mi_same": mi_same, "folds": {}}

    def lift(M, msk):
        mu, nu = a[msk].mean(0), b[msk].mean(0)
        return np.log2(np.maximum(M, 1e-12) / np.outer(mu, nu))

    for kd in ("impro", "script", "all"):
        rows = []
        for s in sorted(set(sess)):
            km = np.ones(len(P), bool) if kd == "all" else kind == kd
            tr, te = km & (sess != s), km & (sess == s)
            target_tr = S[tr].mean(0)
            errs = [np.linalg.norm(Xl[l][tr].mean(0) - target_tr) for l in lams]
            lh = lams[int(np.argmin(errs))]
            target = S[te].mean(0)
            Ls = lift(target, te)
            out = {"lambda_hat": float(lh)}
            for lab, M in (("independence", I[te].mean(0)), ("tilted", Xl[lh][te].mean(0))):
                Lm = lift(M, te)
                out[lab] = dict(frob=float(np.linalg.norm(M - target)),
                                diag_err=float(np.abs(np.trace(M) - np.trace(target))),
                                sign_agree=float((np.sign(Lm[OFF]) == np.sign(Ls[OFF])).mean()),
                                lift_corr=float(np.corrcoef(Lm[OFF], Ls[OFF])[0, 1]))
            rows.append(out)
        res["folds"][kd] = rows
        f = lambda lab, k: np.mean([r[lab][k] for r in rows])
        print(f"   [{kd}] leave-one-session-out: lambda_hat={[r['lambda_hat'] for r in rows]}")
        for lab in ("independence", "tilted"):
            print(f"      {lab:12s} Frobenius err={f(lab,'frob'):.4f}  persistence err={f(lab,'diag_err'):.4f}  off-diag lift sign agreement={f(lab,'sign_agree'):.3f}  lift corr={f(lab,'lift_corr'):.3f}")
    return res


if __name__ == "__main__":
    out = {"stage3": stage3()}
    mis = {}
    for nm in sys.argv[1:]:
        r, c = stage2(nm)
        out[f"stage2_{nm}"] = r
    (OUT / "pilot_E_dependence.json").write_text(json.dumps(out, indent=1, default=float))
