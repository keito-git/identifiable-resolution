"""Exact (no resampling) best share of guaranteed cells per number of groups,
for Figure 2 of Paper E. Output results/pilot_E_R3_tradeoff_exact.json"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import pilot_E_partition_resolution as pr
from pilot_E_R_stable_resolution import PARTS, PIDX, PM

OUT = Path(__file__).resolve().parent.parent / "results" / "pilot_E_R3_tradeoff_exact.json"
res = {}
for c in ["emotionlines", "iemocap_impro", "iemocap_script", "m3ed", "dailydialog_llm"]:
    pairs = pr.load_pairs(c); n, SA, SB, LO, UP = pr.per_dialog_stats(pairs)
    g, *_ = pr.guaranteed(np.ones(len(pairs)), n, SA, SB, LO, UP)
    best = {}
    for ids, m in zip(PIDX, PM):
        sh = float((g[np.ix_(ids, ids)] != 0).mean())
        best[int(m)] = max(best.get(int(m), 0.0), sh)
    res[c] = {str(k): v for k, v in sorted(best.items())}
    print(c, res[c], flush=True)
OUT.write_text(json.dumps(res, indent=1))
