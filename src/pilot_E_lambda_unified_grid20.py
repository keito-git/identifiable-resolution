"""Unified protocol for the persistence-tilted coupling X_lambda (paper E).

Earlier runs used different selection criteria and error measures per domain
(IEMOCAP/Dreem: lambda chosen by Frobenius error, error on the diagonal mass;
neonatal: lambda chosen and evaluated on the mean self-transition probability).
Here every domain uses one protocol:
  - lambda grid 0..20 (step 0.1; widened after R2); X_lambda = Sinkhorn(a, b, exp(lambda I)).
  - lambda_hat chosen on the training split by the Frobenius error of the
    aggregated matrix against the same-annotator coupling.
  - test metrics: Frobenius error, |diagonal mass error| = |tr M - tr S|,
    |P error| with P(M) = mean_i M_ii / mu_i (mean self-transition probability).
  - transfer: lambda_hat fitted on ALL data of a source domain, applied unchanged.
Splits: IEMOCAP leave-one-session-out; Dreem DOD-H <-> DOD-O; neonatal two
halves of neonates (same split seed as pilot_E_neonatal.py) at 1 s, 10 s, 30 s.
Outputs: results/pilot_E_lambda_unified_grid20.json, log via stdout."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from pilot_E_dependence import sinkhorn, iemocap_pairs
import pilot_E_sleep as sl
import pilot_E_neonatal as nn

OUT = Path(__file__).resolve().parent.parent / "results" / "pilot_E_lambda_unified_grid20.json"
LAMS = np.round(np.arange(0, 20.01, 0.1), 2)  # widened (internal review R2-W1)


def domains():
    d = {}
    P = iemocap_pairs()
    a = np.array([x["a"] for x in P]); b = np.array([x["b"] for x in P]); S = np.array([x["same"] for x in P])
    sess = np.array([x["session"] for x in P])
    d["IEMOCAP"] = dict(a=a, b=b, S=S, splits=[(f"held-out {s}", sess != s, sess == s) for s in sorted(set(sess))])
    pr = sl.pairs(sl.load())
    ds = np.array([p[0] for p in pr]); a = np.array([p[2] for p in pr]); b = np.array([p[3] for p in pr]); S = np.array([p[4] for p in pr])
    d["Dreem"] = dict(a=a, b=b, S=S, splits=[("DOD-H->DOD-O", ds == "dodh", ds == "dodo"), ("DOD-O->DOD-H", ds == "dodo", ds == "dodh")])
    A = nn.load()
    for step in (1, 10, 30):
        a_, b_, S_, rec_ = [], [], [], []
        for j in range(A.shape[2]):
            x = A[:, ::step, j]; x = x[:, ~np.isnan(x).any(0)]
            if x.shape[1] < 2:
                continue
            V = np.stack([1 - x, x], -1)
            a_.append(V[:, :-1].mean(0)); b_.append(V[:, 1:].mean(0))
            S_.append(np.einsum("etk,etl->tkl", V[:, :-1], V[:, 1:]) / 3); rec_.append(np.full(V.shape[1] - 1, j))
        a, b, S, rec = (np.concatenate(z) for z in (a_, b_, S_, rec_))
        neo = np.unique(rec); rng = np.random.default_rng(1); half = set(rng.permutation(neo)[: len(neo) // 2])
        tr = np.array([r in half for r in rec])
        d[f"Neonatal {step}s"] = dict(a=a, b=b, S=S, splits=[("half1->half2", tr, ~tr), ("half2->half1", ~tr, tr)])
    return d


def means(dom):
    """Aggregated X_lambda for every lambda and every mask needed (all, train, test)."""
    a, b = dom["a"], dom["b"]; K = a.shape[1]
    masks = {"all": np.ones(len(a), bool)}
    for i, (_, tr, te) in enumerate(dom["splits"]):
        masks[f"tr{i}"], masks[f"te{i}"] = tr, te
    agg = {k: {} for k in masks}
    for lam in LAMS:
        X = sinkhorn(a, b, np.exp(lam * np.eye(K)))
        for k, m in masks.items():
            agg[k][lam] = X[m].mean(0)
    tgt = {k: dom["S"][m].mean(0) for k, m in masks.items()}
    mu = {k: a[m].mean(0) for k, m in masks.items()}
    return agg, tgt, mu


def metrics(M, T, mu):
    K = len(mu); w = 1 / (K * mu)
    return dict(frob=float(np.linalg.norm(M - T)), diag=float(abs(np.trace(M) - np.trace(T))),
                P=float(abs((np.diag(M) * w).sum() - (np.diag(T) * w).sum())))


def main():
    D = domains(); A = {}; res = {}
    for name, dom in D.items():
        agg, tgt, mu = means(dom)
        A[name] = (agg, tgt, mu)
        res[name] = dict(lambda_all=float(LAMS[np.argmin([np.linalg.norm(agg["all"][l] - tgt["all"]) for l in LAMS])]))
    for name, dom in D.items():
        agg, tgt, mu = A[name]
        rows = []
        for i, (lab, _, _) in enumerate(dom["splits"]):
            lh = float(LAMS[np.argmin([np.linalg.norm(agg[f"tr{i}"][l] - tgt[f"tr{i}"]) for l in LAMS])])
            T, m = tgt[f"te{i}"], mu[f"te{i}"]
            r = dict(split=lab, lambda_hat=lh, independence=metrics(agg[f"te{i}"][0.0], T, m), learned=metrics(agg[f"te{i}"][lh], T, m))
            for src in D:
                if src != name and not (src.startswith("Neonatal") and name.startswith("Neonatal")):
                    r[f"from {src}"] = metrics(agg[f"te{i}"][res[src]["lambda_all"]], T, m)
            rows.append(r)
        res[name]["splits"] = rows
        print(f"== {name}: lambda(all data)={res[name]['lambda_all']}, lambda_hat per split={[r['lambda_hat'] for r in rows]}")
        for key in [k for k in rows[0] if k not in ("split", "lambda_hat")]:
            avg = {mm: np.mean([r[key][mm] for r in rows]) for mm in ("frob", "diag", "P")}
            print(f"   {key:22s} frob={avg['frob']:.4f}  diag-mass err={avg['diag']:.4f}  P err={avg['P']:.4f}")
    OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
