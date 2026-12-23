"""Paper E revision: experiments on data with traceable annotators.

(1) Chance correction of the same-annotator mutual information (ext. review 7.1/7.2):
    within each adjacent pair, the second-item labels are randomly re-assigned
    to annotators (margins of every pair kept exactly); MI of the permuted
    'same' coupling gives the dependence expected from a finite panel alone.
    Report observed, E[permuted] (20 permutations), excess, by panel size R.
(2) Does the minimal cancelling cost predict actual reversal? (7.3)
    Per table (IEMOCAP sessions x kind, Dreem DOD-H/DOD-O), every off-diagonal
    cell: independence sign, exact guarantee, minimal MI for the aggregated
    cell to reach its baseline (exponential tilt, Prop. 4), and the sign of the
    same-annotator coupling. AUC of -cost for 'same-annotator sign differs'.
(3) Coupling families (8.1/8.2/8.3), train/test splits as in the unified run:
    independence; tilt lambda learned; fixed lambda in {1,2,3,4,5,8,12};
    maximal persistence coupling (lambda = 30, max-entropy among max-trace);
    linear interpolation (1-alpha) ind + alpha Xmax, alpha learned;
    category-specific diagonal tilt (K params); full tilt (K^2 params).
    Test metrics: aggregated Frobenius, P error, off-diagonal lift sign
    agreement with the same-annotator coupling, and pair-level mean Frobenius.
Outputs results/pilot_E_R_dependence.json."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from pilot_E_dependence import sinkhorn
from iemocap_load import load_iemocap
import pilot_E_sleep as sl
import pilot_E_neonatal as nn

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "pilot_E_R_dependence.json"
rng = np.random.default_rng(20261224)


def kl_rows(X, a, b):
    P = a[:, :, None] * b[:, None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(X > 1e-15, X * np.log(np.maximum(X, 1e-300) / np.maximum(P, 1e-300)), 0.0)
    return t.sum((1, 2))


def build_iemocap():
    rows = []
    for d in load_iemocap(ROOT / "data_iemocap_raw/view_all", "anger"):
        V = d["V"]
        for t in range(V.shape[1] - 1):
            pres = ~np.isnan(V[:, t, 0]) & ~np.isnan(V[:, t + 1, 0])
            if pres.sum() < 2:
                continue
            rows.append(dict(g=f"{d['session']}-{d['kind']}", split=d["session"], vt=V[pres, t], vn=V[pres, t + 1]))
    return rows


def build_dreem():
    rows = []
    for r in sl.load():
        V = r["V"]
        for t in range(V.shape[1] - 1):
            pres = ~np.isnan(V[:, t, 0]) & ~np.isnan(V[:, t + 1, 0])
            if pres.sum() < 2:
                continue
            rows.append(dict(g=r["ds"], split=r["ds"], vt=V[pres, t], vn=V[pres, t + 1]))
    return rows


def build_neonatal(step):
    A = nn.load(); rows = []
    for j in range(A.shape[2]):
        x = A[:, ::step, j]; x = x[:, ~np.isnan(x).any(0)]
        V = np.stack([1 - x, x], -1)
        for t in range(V.shape[1] - 1):
            rows.append(dict(g=f"neo{j}", split=j, vt=V[:, t], vn=V[:, t + 1]))
    return rows


def arrays(rows):
    a = np.array([r["vt"].mean(0) for r in rows]); b = np.array([r["vn"].mean(0) for r in rows])
    S = np.array([np.einsum("ei,ej->ij", r["vt"], r["vn"]) / len(r["vt"]) for r in rows])
    R = np.array([len(r["vt"]) for r in rows])
    return a, b, S, R


def mi_chance(rows, a, b, S, R, nperm=20):
    obs = kl_rows(S, a, b)
    perm = np.zeros(len(rows))
    for _ in range(nperm):
        Sp = np.array([np.einsum("ei,ej->ij", r["vt"], r["vn"][rng.permutation(len(r["vn"]))]) / len(r["vt"]) for r in rows])
        perm += kl_rows(Sp, a, b) / nperm
    out = dict(observed=float(obs.mean()), permuted=float(perm.mean()), excess=float((obs - perm).mean()))
    for r_ in np.unique(R):
        m = R == r_
        if m.sum() >= 50:
            out[f"R={r_}"] = dict(n=int(m.sum()), observed=float(obs[m].mean()), permuted=float(perm[m].mean()), excess=float((obs[m] - perm[m]).mean()))
    return out


def cancel_cost(a, b, i, j, base, s):
    """minimal mean KL for the aggregated cell (i,j) to reach its baseline."""
    K = a.shape[1]; E = np.zeros((K, K)); E[i, j] = 1
    lo_t, hi_t = (-40.0, 0.0) if s > 0 else (0.0, 40.0)
    for _ in range(30):
        mid = (lo_t + hi_t) / 2
        c = sinkhorn(a, b, np.exp(mid * E), iters=150)[:, i, j].mean()
        crossed = (c - base) * s <= 0
        if s > 0:
            lo_t, hi_t = (mid, hi_t) if crossed else (lo_t, mid)
        else:
            lo_t, hi_t = (lo_t, mid) if crossed else (mid, hi_t)
    th = lo_t if s > 0 else hi_t
    X = sinkhorn(a, b, np.exp(th * E), iters=150)
    return float(kl_rows(X, a, b).mean())


def flip_vs_actual(groups, a, b, S):
    cells = []
    for gname in np.unique(groups):
        m = groups == gname
        A_, B_, S_ = a[m], b[m], S[m]
        K = A_.shape[1]; mu, nu = A_.mean(0), B_.mean(0); base = np.outer(mu, nu)
        ind = (A_[:, :, None] * B_[:, None, :]).mean(0); same = S_.mean(0)
        lo = np.maximum(0, A_[:, :, None] + B_[:, None, :] - 1).mean(0); hi = np.minimum(A_[:, :, None], B_[:, None, :]).mean(0)
        for i in range(K):
            for j in range(K):
                if i == j or mu[i] < 1e-3 or nu[j] < 1e-3:
                    continue
                s = np.sign(ind[i, j] - base[i, j])
                if s == 0:
                    continue
                guar = lo[i, j] > base[i, j] or hi[i, j] < base[i, j]
                cost = np.inf if guar else cancel_cost(A_, B_, i, j, base[i, j], s)
                cells.append(dict(table=str(gname), cell=[i, j], guaranteed=bool(guar), cost=cost,
                                  reversed=bool(np.sign(same[i, j] - base[i, j]) != s), lift_ind=float(np.log2(ind[i, j] / base[i, j]))))
    ung = [c for c in cells if not c["guaranteed"]]
    def auc(xs, ys):
        pos = [x for x, y in zip(xs, ys) if y]; neg = [x for x, y in zip(xs, ys) if not y]
        if not pos or not neg:
            return None
        return float(np.mean([(p > q) + 0.5 * (p == q) for p in pos for q in neg]))
    res = dict(n_cells=len(cells), n_guaranteed=sum(c["guaranteed"] for c in cells),
               reversal_rate_guaranteed=float(np.mean([c["reversed"] for c in cells if c["guaranteed"]])) if any(c["guaranteed"] for c in cells) else None,
               reversal_rate_unguaranteed=float(np.mean([c["reversed"] for c in ung])) if ung else None,
               auc_neg_cost=auc([-c["cost"] for c in ung], [c["reversed"] for c in ung]),
               auc_neg_abs_lift=auc([-abs(c["lift_ind"]) for c in ung], [c["reversed"] for c in ung]))
    if ung:
        q = np.quantile([c["cost"] for c in ung], [1 / 3, 2 / 3])
        for k, (l, h) in enumerate(((-1, q[0]), (q[0], q[1]), (q[1], np.inf))):
            sel = [c for c in ung if l < c["cost"] <= h]
            res[f"reversal_rate_cost_tercile{k+1}"] = float(np.mean([c["reversed"] for c in sel])) if sel else None
    res["cells"] = [dict(c, cost=(None if np.isinf(c["cost"]) else c["cost"])) for c in cells]
    return res


def lift_sign(M, mu, nu):
    return np.sign(M - np.outer(mu, nu))


def fit_theta(a, b, target, mask, iters=40):
    K = a.shape[1]; Th = np.zeros((K, K))
    for _ in range(iters):
        X = sinkhorn(a, b, np.exp(Th), iters=150).mean(0)
        Th = Th + mask * np.log(np.maximum(target, 1e-12) / np.maximum(X, 1e-12))
        Th = np.clip(Th, -30, 30)
    return Th


def families(a, b, S, splits):
    K = a.shape[1]; I = np.eye(K)
    lams = np.round(np.arange(0, 12.01, 0.1), 2)
    Xl = {l: sinkhorn(a, b, np.exp(l * I), iters=200) for l in lams}
    Xmax = sinkhorn(a, b, np.exp(30 * I), iters=500)
    Xind = a[:, :, None] * b[:, None, :]
    out = []
    for lab, tr, te in splits:
        T = S[te].mean(0); mu, nu = a[te].mean(0), b[te].mean(0); w = 1 / (K * mu)
        P = lambda M: (np.diag(M) * w).sum()
        def metr(Xt):
            M = Xt[te].mean(0) if Xt.shape[0] == len(a) else Xt
            Mt = Xt[te]
            off = ~np.eye(K, dtype=bool)
            return dict(frob=float(np.linalg.norm(M - T)), P=float(abs(P(M) - P(T))),
                        sign=float((lift_sign(M, mu, nu)[off] == lift_sign(T, mu, nu)[off]).mean()),
                        pair_frob=float(np.linalg.norm(Mt - S[te], axis=(1, 2)).mean()))
        Ttr = S[tr].mean(0)
        r = dict(split=lab)
        r["independence"] = metr(Xind)
        lh = lams[int(np.argmin([np.linalg.norm(Xl[l][tr].mean(0) - Ttr) for l in lams]))]
        r["tilt_learned"] = dict(metr(Xl[lh]), param=float(lh))
        for lf in (1, 2, 3, 4, 5, 8, 12):
            r[f"tilt_fixed_{lf}"] = metr(Xl[float(lf)])
        r["max_persistence"] = metr(Xmax)
        als = np.linspace(0, 1, 101)
        ah = als[int(np.argmin([np.linalg.norm(((1 - al) * Xind[tr] + al * Xmax[tr]).mean(0) - Ttr) for al in als]))]
        r["interpolation_learned"] = dict(metr((1 - ah) * Xind + ah * Xmax), param=float(ah))
        Thd = fit_theta(a[tr], b[tr], Ttr, I)
        r["diag_tilt_K"] = metr(sinkhorn(a, b, np.exp(Thd), iters=200))
        Thf = fit_theta(a[tr], b[tr], Ttr, np.ones((K, K)))
        r["full_tilt_K2"] = metr(sinkhorn(a, b, np.exp(Thf), iters=200))
        out.append(r)
    keys = [k for k in out[0] if k != "split"]
    summ = {k: {mm: float(np.mean([o[k][mm] for o in out])) for mm in ("frob", "P", "sign", "pair_frob")} for k in keys}
    return dict(splits=out, mean=summ)


def main():
    res = {}
    D = {"IEMOCAP": build_iemocap(), "Dreem": build_dreem(), "Neonatal 10s": build_neonatal(10), "Neonatal 30s": build_neonatal(30)}
    for name, rows in D.items():
        a, b, S, R = arrays(rows)
        g = np.array([r["g"] for r in rows]); sp = np.array([r["split"] for r in rows])
        res[name] = dict(pairs=len(rows))
        res[name]["mi_chance"] = mi_chance(rows, a, b, S, R)
        print(f"== {name}: MI {res[name]['mi_chance']}", flush=True)
        if name in ("IEMOCAP", "Dreem"):
            res[name]["flip_vs_actual"] = fv = flip_vs_actual(g, a, b, S)
            print(f"   flip vs actual: { {k: v for k, v in fv.items() if k != 'cells'} }", flush=True)
        if name == "IEMOCAP":
            splits = [(f"held-out {s}", sp != s, sp == s) for s in sorted(set(sp))]
        elif name == "Dreem":
            splits = [("DOD-H->DOD-O", sp == "dodh", sp == "dodo"), ("DOD-O->DOD-H", sp == "dodo", sp == "dodh")]
        else:
            neo = np.unique(sp); half = set(np.random.default_rng(1).permutation(neo)[: len(neo) // 2])
            tr = np.array([x in half for x in sp]); splits = [("half1->half2", tr, ~tr), ("half2->half1", ~tr, tr)]
        res[name]["families"] = fam = families(a, b, S, splits)
        for k, v in fam["mean"].items():
            print(f"   {k:24s} frob={v['frob']:.4f} P={v['P']:.4f} sign={v['sign']:.3f} pair_frob={v['pair_frob']:.4f}", flush=True)
        OUT.write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
