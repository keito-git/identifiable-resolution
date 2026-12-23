"""Exact count of merges of a fully guaranteed partition that are no longer fully guaranteed."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import pilot_E_partition_resolution as pr
from pilot_E_R_stable_resolution import PARTS, PIDX, full_mask
res = {}
key = {tuple(sorted(tuple(sorted(G)) for G in P)): k for k, P in enumerate(PARTS)}
for c in ["emotionlines", "iemocap_impro", "iemocap_script", "m3ed", "dailydialog_llm"]:
    pairs = pr.load_pairs(c); n, SA, SB, LO, UP = pr.per_dialog_stats(pairs)
    g, *_ = pr.guaranteed(np.ones(len(pairs)), n, SA, SB, LO, UP)
    fm = full_mask(g); tot = viol = 0
    for k in np.where(fm)[0]:
        P = [tuple(sorted(G)) for G in PARTS[k]]
        if len(P) < 3: continue
        for a in range(len(P)):
            for b in range(a + 1, len(P)):
                Q = [G for z, G in enumerate(P) if z not in (a, b)] + [tuple(sorted(P[a] + P[b]))]
                q = key[tuple(sorted(tuple(sorted(G)) for G in Q))]
                tot += 1; viol += int(not fm[q])
    res[c] = dict(merges=tot, violations=viol); print(c, res[c], flush=True)
json.dump(res, open(Path(__file__).resolve().parent.parent / "results" / "pilot_E_R3_merge_violations.json", "w"), indent=1)
