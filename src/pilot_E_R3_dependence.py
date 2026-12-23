"""Paper E, external review round 2, dependence-side analyses.
D  exact chance-level MI by enumerating all matchings of the common evaluators
   of each pair (R<=5 -> <=120 matchings), IEMOCAP and Dreem.
E  predictors of sign reversal by real evaluators among unguaranteed cells
   (IEMOCAP, 10 session x kind tables): -cost, -|lift|, -|S|, width, -|S|/D;
   AUROC with a cluster bootstrap over tables (B=2000) and paired differences.
F  temperature transform (IEMOCAP): cells guaranteed in both, newly guaranteed,
   lost, sign changed, and their disagreement with the original evaluators.
Output results/pilot_E_R3_dependence.json"""
import json, sys, itertools
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from pilot_E_R_dependence import build_iemocap, build_dreem, arrays, kl_rows

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "pilot_E_R3_dependence.json"
rng = np.random.default_rng(20261226)


def exact_chance(rows, a, b, S):
    obs = kl_rows(S, a, b); ch = np.zeros(len(rows))
    byR = {}
    for k, r in enumerate(rows):
        byR.setdefault(len(r["vt"]), []).append(k)
    for R, idx in byR.items():
        perms = list(itertools.permutations(range(R)))
        VT = np.array([rows[k]["vt"] for k in idx]); VN = np.array([rows[k]["vn"] for k in idx])
        acc = np.zeros(len(idx))
        for p in perms:
            Sp = np.einsum("nei,nej->nij", VT, VN[:, list(p)]) / R
            acc += kl_rows(Sp, a[idx], b[idx])
        ch[idx] = acc / len(perms)
    out = dict(observed=float(obs.mean()), chance_exact=float(ch.mean()), excess=float((obs - ch).mean()))
    for R in sorted(byR):
        m = np.array(byR[R])
        if len(m) >= 50:
            out[f"R={R}"] = dict(n=len(m), observed=float(obs[m].mean()), chance=float(ch[m].mean()), excess=float((obs[m] - ch[m]).mean()))
    return out


def table_stats(A, B, S):
    mu, nu = A.mean(0), B.mean(0); base = np.outer(mu, nu)
    ind = (A[:, :, None] * B[:, None, :]).mean(0)
    lo = np.maximum(0, A[:, :, None] + B[:, None, :] - 1).mean(0); hi = np.minimum(A[:, :, None], B[:, None, :]).mean(0)
    return mu, nu, base, ind, lo, hi, S.mean(0)


def auc(score, y):
    pos = score[y]; neg = score[~y]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    return float(((pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])).mean())


def predictors(rows, a, b, S, prev):
    groups = np.array([r["g"] for r in rows])
    costs = {(c["table"], tuple(c["cell"])): c["cost"] for c in prev["cells"]}
    recs = []
    for g in np.unique(groups):
        m = groups == g
        mu, nu, base, ind, lo, hi, same = table_stats(a[m], b[m], S[m])
        for i in range(len(mu)):
            for j in range(len(mu)):
                if i == j or mu[i] < 1e-3 or nu[j] < 1e-3: continue
                s = np.sign(ind[i, j] - base[i, j])
                if s == 0: continue
                if lo[i, j] > base[i, j] or hi[i, j] < base[i, j]: continue
                Sv = ind[i, j] - base[i, j]; Dv = (ind[i, j] - lo[i, j]) if s > 0 else (hi[i, j] - ind[i, j])
                recs.append(dict(table=str(g), cost=costs.get((str(g), (i, j))), lift=abs(np.log2(ind[i, j] / base[i, j])),
                                 absS=abs(Sv), width=hi[i, j] - lo[i, j], ratio=abs(Sv) / max(Dv, 1e-15),
                                 reversed=bool(np.sign(same[i, j] - base[i, j]) != s)))
    tabs = np.array([r["table"] for r in recs]); y = np.array([r["reversed"] for r in recs])
    scores = {"neg_cost": -np.array([r["cost"] for r in recs], float), "neg_abs_lift": -np.array([r["lift"] for r in recs]),
              "neg_abs_S": -np.array([r["absS"] for r in recs]), "width": np.array([r["width"] for r in recs]),
              "neg_S_over_D": -np.array([r["ratio"] for r in recs])}
    point = {k: auc(v, y) for k, v in scores.items()}
    ut = np.unique(tabs); boot = {k: [] for k in scores}; diff = {k: [] for k in scores if k != "neg_cost"}
    for _ in range(2000):
        pick = rng.choice(ut, len(ut))
        idx = np.concatenate([np.where(tabs == t)[0] for t in pick])
        vals = {k: auc(v[idx], y[idx]) for k, v in scores.items()}
        for k in scores: boot[k].append(vals[k])
        for k in diff: diff[k].append(vals["neg_cost"] - vals[k])
    ci = {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in boot.items()}
    dci = {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in diff.items()}
    rate_by_tab = {t: float(y[tabs == t].mean()) for t in ut}
    return dict(n_unguaranteed=len(recs), reversal_rate=float(y.mean()), auc=point, auc_ci=ci, cost_minus_other_ci=dci,
                reversal_rate_ci=[float(np.percentile([y[np.concatenate([np.where(tabs == t)[0] for t in rng.choice(ut, len(ut))])].mean() for _ in range(2000)], q)) for q in (2.5, 97.5)],
                tables=len(ut))


def temper(p, T):
    q = np.where(p > 0, np.power(np.maximum(p, 1e-300), 1 / T), 0)
    return q / q.sum(1, keepdims=True)


def temperature(rows, a0, b0, S):
    groups = np.array([r["g"] for r in rows]); out = {}
    for T in (0.25, 0.5, 1.5, 2.0):
        a, b = temper(a0, T), temper(b0, T)
        cnt = dict(both=[0, 0], new=[0, 0], lost=[0, 0], sign_changed=[0, 0])
        for g in np.unique(groups):
            m = groups == g
            _, _, base0, _, lo0, hi0, same = table_stats(a0[m], b0[m], S[m])
            _, _, base1, _, lo1, hi1, _ = table_stats(a[m], b[m], S[m])
            g0 = np.where(lo0 > base0 + 1e-12, 1, np.where(hi0 < base0 - 1e-12, -1, 0))
            g1 = np.where(lo1 > base1 + 1e-12, 1, np.where(hi1 < base1 - 1e-12, -1, 0))
            truth = np.sign(same - base0)
            valid = ~np.eye(len(base0), dtype=bool) & (base0 > 1e-6)
            for i, j in zip(*np.where(valid)):
                if g0[i, j] != 0 and g1[i, j] != 0:
                    key = "both" if g0[i, j] == g1[i, j] else "sign_changed"
                elif g1[i, j] != 0:
                    key = "new"
                elif g0[i, j] != 0:
                    key = "lost"
                else:
                    continue
                sgn = g1[i, j] if key != "lost" else g0[i, j]
                cnt[key][0] += 1; cnt[key][1] += int(sgn != truth[i, j])
        out[str(T)] = {k: dict(n=v[0], disagree=v[1]) for k, v in cnt.items()}
        print(T, out[str(T)], flush=True)
    return out


def main():
    prev = json.load(open(ROOT / "results" / "pilot_E_R_dependence.json"))
    res = {}
    rows = build_iemocap(); a, b, S, R = arrays(rows)
    res["D_iemocap"] = exact_chance(rows, a, b, S); print("D iemocap", res["D_iemocap"], flush=True)
    res["E_iemocap"] = predictors(rows, a, b, S, prev["IEMOCAP"]["flip_vs_actual"]); print("E", {k: v for k, v in res["E_iemocap"].items()}, flush=True)
    res["F_temperature"] = temperature(rows, a, b, S)
    rows = build_dreem(); a, b, S, R = arrays(rows)
    res["D_dreem"] = exact_chance(rows, a, b, S); print("D dreem", res["D_dreem"], flush=True)
    OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
