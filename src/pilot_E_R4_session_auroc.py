"""Paper E, external review 4 (7.1): sensitivity of the AUROC intervals of Table 5 to the resampling
unit. The improvised and scripted tables of one IEMOCAP session share actors, so the ten tables are
resampled here by session (five clusters) instead of by table. Output: results/pilot_E_R4_session_auroc.json."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import pilot_E_R3_dependence as r3
from pilot_E_R_dependence import build_iemocap, arrays

ROOT = Path(__file__).resolve().parent.parent
rng = np.random.default_rng(20261223)
prev = json.load(open(ROOT / "results" / "pilot_E_R_dependence.json"))["IEMOCAP"]["flip_vs_actual"]
rows = build_iemocap(); a, b, S, R = arrays(rows)
groups = np.array([r["g"] for r in rows])
costs = {(c["table"], tuple(c["cell"])): c["cost"] for c in prev["cells"]}
recs = []
for g in np.unique(groups):
    m = groups == g
    mu, nu, base, ind, lo, hi, same = r3.table_stats(a[m], b[m], S[m])
    for i in range(len(mu)):
        for j in range(len(mu)):
            if i == j or mu[i] < 1e-3 or nu[j] < 1e-3: continue
            s = np.sign(ind[i, j] - base[i, j])
            if s == 0 or lo[i, j] > base[i, j] or hi[i, j] < base[i, j]: continue
            Sv = ind[i, j] - base[i, j]; Dv = (ind[i, j] - lo[i, j]) if s > 0 else (hi[i, j] - ind[i, j])
            recs.append(dict(session=str(g).split("-")[0], cost=costs[(str(g), (i, j))], lift=abs(np.log2(ind[i, j] / base[i, j])),
                             absS=abs(Sv), width=hi[i, j] - lo[i, j], ratio=abs(Sv) / max(Dv, 1e-15),
                             reversed=bool(np.sign(same[i, j] - base[i, j]) != s)))
ses = np.array([r["session"] for r in recs]); y = np.array([r["reversed"] for r in recs])
scores = {"neg_cost": -np.array([r["cost"] for r in recs], float), "neg_abs_lift": -np.array([r["lift"] for r in recs]),
          "neg_abs_S": -np.array([r["absS"] for r in recs]), "width": np.array([r["width"] for r in recs]),
          "neg_S_over_D": -np.array([r["ratio"] for r in recs])}
point = {k: r3.auc(v, y) for k, v in scores.items()}
us = np.unique(ses); boot = {k: [] for k in scores}; diff = {k: [] for k in scores if k != "neg_cost"}; rate = []
for _ in range(2000):
    idx = np.concatenate([np.where(ses == t)[0] for t in rng.choice(us, len(us))])
    vals = {k: r3.auc(v[idx], y[idx]) for k, v in scores.items()}
    for k in scores: boot[k].append(vals[k])
    for k in diff: diff[k].append(vals["neg_cost"] - vals[k])
    rate.append(y[idx].mean())
pc = lambda v: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
res = dict(n_unguaranteed=len(recs), sessions=[str(s) for s in us], reversal_rate=float(y.mean()), reversal_rate_ci=pc(rate),
           auc=point, auc_ci={k: pc(v) for k, v in boot.items()}, cost_minus_other_ci={k: pc(v) for k, v in diff.items()})
json.dump(res, open(ROOT / "results" / "pilot_E_R4_session_auroc.json", "w"), indent=1)
print(json.dumps(res, indent=1))
