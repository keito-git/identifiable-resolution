"""Paper E revision (external review 6.1/6.2): separate the exact resolution
of the observed distributions from its stability under resampling, with
partition-level (simultaneous) guarantees and selection checks.

For each corpus:
  m*_emp     : exact resolution of the observed (fixed) distributions.
  m*_stable  : largest m with a partition that is FULLY guaranteed (all m^2
               cells, with the same signs as on the full data) simultaneously
               in >= 97.5% of B = 2000 dialogue-bootstrap replicates.
  per-replicate m*: distribution of the exact resolution recomputed in each
               replicate (selection included), and the reproduction frequency
               of each partition that attains m*_emp / m*_stable.
  split-half : partitions discovered on a random half of the dialogues
               (exact resolution there) are evaluated on the other half
               (fully guaranteed exactly; and simultaneous 97.5% bootstrap
               stability on that half with 500 replicates); 20 random splits.
The old cell-wise rule (each cell >= 97.5% separately) is reproduced for
comparison. Outputs results/pilot_E_R_stable_resolution_<corpus>.json."""
import json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import pilot_E_partition_resolution as pr
from pilot_A_static_vs_temporal import EMO, K

OUT = Path(__file__).resolve().parent.parent / "results"
B = 2000
rng = np.random.default_rng(20261224)
PARTS = list(pr.partitions(EMO))
PIDX = [np.array([pr.idx_of(G) for G in P]) for P in PARTS]
PM = np.array([len(P) for P in PARTS])


def full_mask(g, ref=None):
    """bool per partition: all cells guaranteed (and equal to ref signs if given)."""
    out = np.zeros(len(PARTS), bool)
    for k, ids in enumerate(PIDX):
        sub = g[np.ix_(ids, ids)]
        if ref is None:
            out[k] = (sub != 0).all()
        else:
            out[k] = (sub != 0).all() and (sub == ref[np.ix_(ids, ids)]).all()
    return out


def resolution(mask):
    return int(PM[mask].max()) if mask.any() else 1


def run(name):
    t0 = time.time()
    pairs = pr.load_pairs(name)
    n, SA, SB, LO, UP = pr.per_dialog_stats(pairs)
    D = len(pairs)
    g0, *_ = pr.guaranteed(np.ones(D), n, SA, SB, LO, UP)
    full0 = full_mask(g0)
    m_emp = resolution(full0)
    cnt_full = np.zeros(len(PARTS)); cellagree = np.zeros_like(g0, float); m_rep = []
    for b in range(B):
        w = np.bincount(rng.integers(0, D, D), minlength=D).astype(float)
        gb, *_ = pr.guaranteed(w, n, SA, SB, LO, UP)
        cnt_full += full_mask(gb, g0)
        cellagree += (gb == g0) & (g0 != 0)
        m_rep.append(resolution(full_mask(gb)))
    freq = cnt_full / B
    stable = freq >= 0.975
    m_stable = resolution(stable)
    robust_cell = np.where(cellagree / B >= 0.975, g0, 0)
    m_cellwise = resolution(full_mask(robust_cell))
    m_rep = np.array(m_rep)
    def top(m, mask):
        ks = [k for k in np.where(mask & (PM == m))[0]]
        ks.sort(key=lambda k: -freq[k])
        return [dict(groups=["+".join(G) for G in PARTS[k]], freq=float(freq[k])) for k in ks[:10]]
    res = dict(dialogs=D, m_emp=m_emp, n_full_at_m_emp=int((full0 & (PM == m_emp)).sum()),
               m_stable=m_stable, n_stable_at_m_stable=int((stable & (PM == m_stable)).sum()),
               m_cellwise_rule=m_cellwise,
               m_replicate_dist={str(m): float((m_rep == m).mean()) for m in range(1, K + 1)},
               partitions_at_m_emp=top(m_emp, full0), partitions_at_m_stable=top(m_stable, stable))
    # categories always merged among fully guaranteed partitions at m_stable
    ks = np.where(stable & (PM == m_stable))[0]
    together = {}
    for i in range(K):
        for j in range(i + 1, K):
            together[f"{EMO[i]}+{EMO[j]}"] = float(np.mean([any(EMO[i] in G and EMO[j] in G for G in PARTS[k]) for k in ks])) if len(ks) else None
    res["pair_merged_share_at_m_stable"] = together
    # split-half discovery / evaluation
    sp = []
    for s in range(20):
        perm = rng.permutation(D); A, Bh = perm[: D // 2], perm[D // 2:]
        wA = np.zeros(D); wA[A] = 1; wB = np.zeros(D); wB[Bh] = 1
        gA, *_ = pr.guaranteed(wA, n, SA, SB, LO, UP); fA = full_mask(gA); mA = resolution(fA)
        gB, *_ = pr.guaranteed(wB, n, SA, SB, LO, UP)
        cand = np.where(fA & (PM == mA))[0]
        okB = full_mask(gB, gA)[cand]
        cB = np.zeros(len(cand))
        for _ in range(500):
            w = np.zeros(D); w[Bh] = np.bincount(rng.integers(0, len(Bh), len(Bh)), minlength=len(Bh))[np.arange(len(Bh))] if False else 0
            idx = Bh[rng.integers(0, len(Bh), len(Bh))]
            w = np.bincount(idx, minlength=D).astype(float)
            gb, *_ = pr.guaranteed(w, n, SA, SB, LO, UP)
            cB += full_mask(gb, gA)[cand]
        sp.append(dict(m_discovery=mA, n_candidates=int(len(cand)), share_exact_on_eval=float(okB.mean()),
                       share_stable_on_eval=float((cB / 500 >= 0.975).mean())))
    res["split_half"] = sp
    res["split_half_summary"] = dict(m_discovery_dist={str(m): float(np.mean([x["m_discovery"] == m for x in sp])) for m in range(1, K + 1)},
                                     mean_share_exact=float(np.mean([x["share_exact_on_eval"] for x in sp])),
                                     mean_share_stable=float(np.mean([x["share_stable_on_eval"] for x in sp])))
    res["seconds"] = time.time() - t0
    print(f"== {name}: {json.dumps({k: v for k, v in res.items() if k not in ('split_half', 'pair_merged_share_at_m_stable')})}", flush=True)
    (OUT / f"pilot_E_R_stable_resolution_{name}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    for nm in sys.argv[1:]:
        run(nm)
