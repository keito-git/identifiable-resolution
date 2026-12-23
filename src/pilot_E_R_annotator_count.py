"""Paper E revision (external review 6.3): resolution as a function of the
number of annotators. EmotionLines gives 5 crowd votes per utterance; we draw
R in {1,2,3,4,5} votes without replacement per utterance (hypergeometric),
recompute the label distributions, and report the exact resolution m*_emp,
the number of guaranteed cells among the 7 categories, and the share of pairs
with a unique coupling (10 draws per R). Output results/pilot_E_R_annotator_count.json."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import pilot_E_partition_resolution as pr
from pilot_E_R_temperature import m_emp

OUT = Path(__file__).resolve().parent.parent / "results" / "pilot_E_R_annotator_count.json"
rng = np.random.default_rng(20261226)


def sub(p, R):
    c = np.rint(p * 5).astype(int)
    out = np.zeros_like(p)
    for t in range(len(c)):
        votes = np.repeat(np.arange(p.shape[1]), c[t])
        if len(votes) < R:
            out[t] = p[t]; continue
        pick = rng.choice(votes, R, replace=False)
        out[t] = np.bincount(pick, minlength=p.shape[1]) / R
    return out


def main():
    pairs = pr.load_pairs("emotionlines")
    res = {}
    for R in (1, 2, 3, 4, 5):
        ms, ng, uq = [], [], []
        for d in range(10 if R < 5 else 1):
            A, B = [], []
            for a, b in pairs:
                # resample each utterance once per dialogue so that b_t and a_{t+1} stay the same item
                full = np.vstack([a, b[-1:]])
                s = sub(full, R) if R < 5 else full
                A.append(s[:-1]); B.append(s[1:])
            A = np.concatenate(A); B = np.concatenate(B)
            ms.append(m_emp(A, B))
            mu, nu = A.mean(0), B.mean(0); base = np.outer(mu, nu)
            lo = np.maximum(0, A[:, :, None] + B[:, None, :] - 1).mean(0); hi = np.minimum(A[:, :, None], B[:, None, :]).mean(0)
            ng.append(int(((lo > base + 1e-12) | (hi < base - 1e-12)).sum()))
            uq.append(float(((A.max(1) > 0.999) | (B.max(1) > 0.999)).mean()))
        res[str(R)] = dict(m_emp=ms, guaranteed_cells_7x7=ng, unique_share=float(np.mean(uq)))
        print(R, res[str(R)], flush=True)
    OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
