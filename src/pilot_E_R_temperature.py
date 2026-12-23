"""Paper E revision (external review 9.1/9.2): identifiability vs fidelity.
Label distributions are tempered, p^(1/T) / sum (T<1 concentrates, T>1 flattens
among nonzero categories), keeping the same items.
(a) IEMOCAP (per session x kind tables, 7 categories, exact bounds):
    number of guaranteed off-diagonal signs, and the share of guaranteed signs
    that agree with the sign of the same-annotator coupling computed from the
    ORIGINAL labels (fidelity), and label entropy.
(b) Exact resolution m*_emp (exhaustive, 877 partitions) for EmotionLines and
    IEMOCAP (pooled) under each T.
Output results/pilot_E_R_temperature.json."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import pilot_E_partition_resolution as pr
from pilot_E_R_dependence import build_iemocap
from pilot_E_dependence import pairs_text
from pilot_A_static_vs_temporal import EMO, K

OUT = Path(__file__).resolve().parent.parent / "results" / "pilot_E_R_temperature.json"
TS = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
PARTS = list(pr.partitions(EMO)); PIDX = [[pr.idx_of(G) for G in P] for P in PARTS]


def temper(p, T):
    q = np.where(p > 0, np.power(np.maximum(p, 1e-300), 1 / T), 0)
    return q / q.sum(1, keepdims=True)


def ent(p):
    return float(-(np.where(p > 0, p * np.log(np.maximum(p, 1e-300)), 0)).sum(1).mean())


def m_emp(a, b):
    aA = a @ pr.MASK.T; bB = b @ pr.MASK.T
    mu = aA.mean(0); nu = bB.mean(0); base = np.outer(mu, nu)
    lo = np.zeros_like(base); hi = np.zeros_like(base)
    for s in range(0, len(a), 4000):
        x = aA[s:s + 4000]; y = bB[s:s + 4000]
        lo += np.maximum(0, x[:, :, None] + y[:, None, :] - 1).sum(0); hi += np.minimum(x[:, :, None], y[:, None, :]).sum(0)
    lo /= len(a); hi /= len(a)
    g = (lo > base + 1e-12) | (hi < base - 1e-12)
    best = 1
    for ids in PIDX:
        if len(ids) > best and g[np.ix_(ids, ids)].all():
            best = len(ids)
    return best


def main():
    rows = build_iemocap()
    a0 = np.array([r["vt"].mean(0) for r in rows]); b0 = np.array([r["vn"].mean(0) for r in rows])
    S = np.array([np.einsum("ei,ej->ij", r["vt"], r["vn"]) / len(r["vt"]) for r in rows])
    grp = np.array([r["g"] for r in rows])
    el_a, el_b = pairs_text("emotionlines")
    res = {}
    off = ~np.eye(K, dtype=bool)
    for T in TS:
        a, b = temper(a0, T), temper(b0, T)
        ng = 0; agree = 0; total = 0
        for g in np.unique(grp):
            m = grp == g
            A, B = a[m], b[m]
            mu, nu = A.mean(0), B.mean(0); base = np.outer(mu, nu)
            lo = np.maximum(0, A[:, :, None] + B[:, None, :] - 1).mean(0); hi = np.minimum(A[:, :, None], B[:, None, :]).mean(0)
            sign = np.where(lo > base + 1e-12, 1, np.where(hi < base - 1e-12, -1, 0))
            # truth: same-annotator coupling of the ORIGINAL labels against the ORIGINAL baseline
            mu0, nu0 = a0[m].mean(0), b0[m].mean(0)
            truth = np.sign(S[m].mean(0) - np.outer(mu0, nu0))
            valid = off & (np.outer(mu0, nu0) > 1e-6)
            sel = valid & (sign != 0)
            ng += sel.sum(); agree += (sign[sel] == truth[sel]).sum(); total += valid.sum()
        res[str(T)] = dict(entropy_iemocap=ent(a), guaranteed_offdiag=int(ng), cells=int(total),
                           fidelity=float(agree / ng) if ng else None,
                           m_emp_iemocap=m_emp(a, b), m_emp_emotionlines=m_emp(temper(el_a, T), temper(el_b, T)),
                           entropy_emotionlines=ent(temper(el_a, T)))
        print(T, res[str(T)], flush=True)
    OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
