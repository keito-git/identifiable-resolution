"""Pre-registered new-E test on held-out IEMOCAP sessions (see memo 13).
1. position of the observed coupling in the persistence interval >= 0.7 and its
   95% CI excludes 0.5. The per-pair minimum-persistence couplings are solved
   once by LP with the full-sample weights and reused in bootstrap draws
   (feasible, so the reused lower bound can only be slightly too high).
2. |P_hi - P_obs| < |P_ind - P_obs| (CI of the difference excludes 0);
3. both hold for improvised and scripted dialogues separately.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from iemocap_load import load_iemocap
import pilot_iemocap_E as pe

root, tag = sys.argv[1], sys.argv[2]
NB = int(sys.argv[3]) if len(sys.argv) > 3 else 300
dialogs = load_iemocap(Path(root), "anger")
dlg = [pe.per_dialog(d, 1) for d in dialogs]
out = {}
for kind in ("all", "impro", "script"):
    sub = [d for d in dlg if kind == "all" or d["kind"] == kind]
    D = len(sub)
    ev0 = pe.evaluate(sub, np.ones(D))
    cache = {}
    for di, d in enumerate(sub):
        cache[di] = [np.diag(pe.min_diag(a, b, ev0["inv"])) for a, b, _, _ in d["rows"]]
    def stats(w):
        ev = pe.evaluate(sub, w)
        P = ev["Pfun"]
        num, den = 0.0, 0.0
        for di, d in enumerate(sub):
            if w[di] == 0:
                continue
            for dg in cache[di]:
                num += w[di] * float((dg * ev["inv"]).sum())
                den += w[di]
        lo, hi = num / den / pe.K, ev["hi"]
        po, pi = P(ev["Mobs"]), P(ev["Mind"])
        return dict(pos_obs=(po - lo) / (hi - lo), pos_ind=(pi - lo) / (hi - lo),
                    err_hi=abs(hi - po), err_ind=abs(pi - po), adv=abs(pi - po) - abs(hi - po),
                    P_obs=po, P_ind=pi, P_hi=hi, P_lo=lo)
    pt = stats(np.ones(D))
    rng = np.random.default_rng(20261223)
    bs = [stats(rng.multinomial(D, np.ones(D) / D)) for _ in range(NB)]
    ci = {k: [float(np.percentile([b[k] for b in bs], 2.5)), float(np.percentile([b[k] for b in bs], 97.5))] for k in pt}
    c1 = pt["pos_obs"] >= 0.7 and ci["pos_obs"][0] > 0.5
    c2 = ci["adv"][0] > 0
    out[kind] = dict(point=pt, ci95=ci, n_dialogs=D, crit1=bool(c1), crit2=bool(c2))
    print(f"== {tag} {kind}: dialogs={D}")
    for k in pt:
        print(f"   {k:8s} {pt[k]:+.3f} [{ci[k][0]:+.3f}, {ci[k][1]:+.3f}]")
    print(f"   criterion1 (pos>=0.7, CI>0.5): {c1}   criterion2 (hi closer than ind): {c2}")
crit3 = out["impro"]["crit1"] and out["impro"]["crit2"] and out["script"]["crit1"] and out["script"]["crit2"]
out["criterion3_both_kinds"] = bool(crit3)
print(f"criterion3 (1 and 2 in both kinds): {crit3}")
Path(__file__).resolve().parent.parent.joinpath("results", f"pilot_iemocapE_prereg_{tag}.json").write_text(json.dumps(out, indent=1))
