"""Paper E, IJAR resubmission, EiC point 3: corrected comparison of coupling families.

The earlier fit of the category-specific and full tilts (pilot_E_R_dependence.fit_theta)
used a fixed 40-step multiplicative update without a convergence check. Here every tilt
family X_theta,t = argmax_{X in U(a_t,b_t)} <theta, X> - KL(X || a_t b_t^T) is fitted by
the same principle, the I-projection: theta minimizes the convex dual
    F(theta) = mean_t phi_t(theta) - <theta, T_train>,
    phi_t(theta) = <theta, X_theta,t> - KL(X_theta,t || a_t b_t^T),
whose gradient is mean_t X_theta,t - T_train restricted to the family's statistics. The
fitted coupling therefore matches the training same-annotator coupling on the family's
sufficient statistics (trace; diagonal; all cells). L-BFGS with gradient tolerance 1e-9,
Sinkhorn iterated to a margin error below 1e-12. Convergence is reported for every fit.
For K = 2, the three families have one effective degree of freedom each and must agree.
Output: results/r5_tilt_fit.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).parent))
from pilot_E_R_dependence import build_iemocap, build_dreem, build_neonatal, arrays  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "r5_tilt_fit.json"


def sinkhorn_tol(a, b, Th, tol=1e-12, maxit=20000):
    """Batch Sinkhorn with kernel exp(Th) (shared), stopping on margin error."""
    G = np.exp(Th)
    v = np.ones_like(b)
    for it in range(maxit):
        u = np.where(a > 0, a / np.maximum(v @ G.T, 1e-300), 0)
        v = np.where(b > 0, b / np.maximum(u @ G, 1e-300), 0)
        if it % 10 == 9:
            X = u[:, :, None] * G[None] * v[:, None, :]
            err = np.abs(X.sum(2) - a).max()
            if err < tol:
                return X, err, it + 1
    X = u[:, :, None] * G[None] * v[:, None, :]
    return X, np.abs(X.sum(2) - a).max(), maxit


def kl_mean(X, a, b):
    P = a[:, :, None] * b[:, None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(X > 1e-300, X * np.log(np.maximum(X, 1e-300) / np.maximum(P, 1e-300)), 0.0)
    return t.sum((1, 2)).mean()


def theta_of(x, fam, K):
    if fam == "single":
        return x[0] * np.eye(K)
    if fam == "diag":
        return np.diag(x)
    return x.reshape(K, K)


def stat(M, fam):
    if fam == "single":
        return np.array([np.trace(M)])
    if fam == "diag":
        return np.diag(M).copy()
    return M.ravel().copy()


def fit(a, b, T, fam, clip=30.0):
    K = a.shape[1]
    dim = {"single": 1, "diag": K, "full": K * K}[fam]
    tgt = stat(T, fam)
    info = {}

    def F(x):
        Th = theta_of(x, fam, K)
        X, err, _ = sinkhorn_tol(a, b, Th)
        M = X.mean(0)
        val = (X * Th[None]).sum((1, 2)).mean() - kl_mean(X, a, b) - x @ tgt
        info["err"] = err
        return val, stat(M, fam) - tgt

    res = minimize(F, np.zeros(dim), jac=True, method="L-BFGS-B", bounds=[(-clip, clip)] * dim,
                   options=dict(gtol=1e-9, ftol=1e-15, maxiter=2000))
    g = F(res.x)[1]
    return theta_of(res.x, fam, K), dict(success=bool(res.success), nit=int(res.nit), message=str(res.message),
                                        max_moment_error=float(np.abs(g).max()), sinkhorn_margin_error=float(info["err"]),
                                        at_bound=bool(np.any(np.abs(res.x) >= clip - 1e-6)))


def metrics(X, S, a, b):
    K = a.shape[1]
    M, T = X.mean(0), S.mean(0)
    mu, nu = a.mean(0), b.mean(0)
    w = np.where(mu > 0, 1 / (K * np.maximum(mu, 1e-300)), 0)
    P = lambda Z: (np.diag(Z) * w).sum()
    off = ~np.eye(K, dtype=bool)
    sg = lambda Z: np.sign(Z - np.outer(mu, nu))
    return dict(frob=float(np.linalg.norm(M - T)), P=float(abs(P(M) - P(T))),
                sign=float((sg(M)[off] == sg(T)[off]).mean()),
                pair_frob=float(np.linalg.norm(X - S, axis=(1, 2)).mean()))


def run_domain(a, b, S, splits):
    K = a.shape[1]
    out = []
    for lab, tr, te in splits:
        Ttr = S[tr].mean(0)
        r = dict(split=lab)
        Xind = a[te][:, :, None] * b[te][:, None, :]
        r["independence"] = metrics(Xind, S[te], a[te], b[te])
        for lf in (3.0, 5.0):
            X, *_ = sinkhorn_tol(a[te], b[te], lf * np.eye(K))
            r[f"tilt_fixed_{int(lf)}"] = metrics(X, S[te], a[te], b[te])
        # maximal persistence: lambda = 30 approximates the max-entropy max-trace coupling
        Xmax, *_ = sinkhorn_tol(a[te], b[te], 30 * np.eye(K), tol=1e-9, maxit=5000)
        gap = float(np.abs(np.trace(Xmax, axis1=1, axis2=2) - np.minimum(a[te], b[te]).sum(1)).max())
        r["max_persistence"] = dict(metrics(Xmax, S[te], a[te], b[te]), trace_gap_to_sum_min=gap)
        # Frobenius-grid single tilt (as in the first submission)
        lams = np.round(np.arange(0, 20.01, 0.1), 2)
        errs = [np.linalg.norm(sinkhorn_tol(a[tr], b[tr], l * np.eye(K), tol=1e-9, maxit=3000)[0].mean(0) - Ttr) for l in lams]
        lh = float(lams[int(np.argmin(errs))])
        X, *_ = sinkhorn_tol(a[te], b[te], lh * np.eye(K))
        r["tilt_single_frobgrid"] = dict(metrics(X, S[te], a[te], b[te]), param=lh)
        for fam in ("single", "diag", "full"):
            Th, conv = fit(a[tr], b[tr], Ttr, fam)
            X, *_ = sinkhorn_tol(a[te], b[te], Th)
            r[f"tilt_{fam}_moment"] = dict(metrics(X, S[te], a[te], b[te]), conv=conv,
                                           param=float(Th[0, 0]) if fam == "single" else None)
            print(f"   {lab} {fam}: {conv}", flush=True)
        out.append(r)
    keys = [k for k in out[0] if k != "split"]
    mean = {k: {mm: float(np.mean([o[k][mm] for o in out])) for mm in ("frob", "P", "sign", "pair_frob")} for k in keys}
    return dict(splits=out, mean=mean)


def main():
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    want = sys.argv[1:] or ["IEMOCAP", "Dreem", "Neonatal 10s", "Neonatal 30s"]
    B = {"IEMOCAP": build_iemocap, "Dreem": build_dreem, "Neonatal 10s": lambda: build_neonatal(10),
         "Neonatal 30s": lambda: build_neonatal(30)}
    D = {k: B[k]() for k in want}
    for name, rows in D.items():
        a, b, S, R = arrays(rows)
        sp = np.array([r["split"] for r in rows])
        if name == "IEMOCAP":
            splits = [(f"held-out {s}", sp != s, sp == s) for s in sorted(set(sp))]
        elif name == "Dreem":
            splits = [("DOD-H->DOD-O", sp == "dodh", sp == "dodo"), ("DOD-O->DOD-H", sp == "dodo", sp == "dodh")]
        else:
            neo = np.unique(sp); half = set(np.random.default_rng(1).permutation(neo)[: len(neo) // 2])
            tr = np.array([x in half for x in sp]); splits = [("half1->half2", tr, ~tr), ("half2->half1", ~tr, tr)]
        print(f"== {name} ({len(rows)} pairs)", flush=True)
        res[name] = run_domain(a, b, S, splits)
        for k, v in res[name]["mean"].items():
            print(f"   {k:24s} frob={v['frob']:.5f} P={v['P']:.5f} sign={v['sign']:.3f} pair={v['pair_frob']:.5f}", flush=True)
        OUT.write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
