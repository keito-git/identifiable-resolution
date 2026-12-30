"""Paper E: guarantees of aggregated transitions under the pooled and order-free baselines.

Analyses:
 (1) A two-group partition {G, G^c} has one degree of freedom, so its four
     signs are those of the persistence of G. We therefore study OFF-DIAGONAL
     BLOCK cells (G, H) with G, H disjoint, |G| + |H| >= 3 and G u H != [K]
     (an aggregated transition that is not a statement about one group's
     persistence), and classify every guaranteed one as
       - sign-implied     : implied by the guaranteed signs of the original
                            K x K cells (LP over tables with margins mu, nu
                            whose original cells respect these signs);
       - interval-implied : implied by the original cell intervals
                            [lo_ij, hi_ij] (LP over tables with margins mu, nu
                            and these boxes);
       - hidden           : not sign-implied;
       - emergent         : not interval-implied (the guarantee exists only
                            because the couplings of single pairs are jointly
                            constrained).
 (2) Group-ambiguity sandwich (Theorem 2): with u(x) = min(x, 1 - x),
       mean_t u(alpha) u(beta) <= D^{+-}_{GH} <= mean_t min(u(alpha), u(beta)).
     We check it on every block and report the share of guaranteed blocks that
     the sufficient condition |S| > upper certifies; confusion-based grouping.
 (4) Two baselines: pooled mu(G) nu(H) and the within-sequence baseline
     B^w = sum_s (n_s / n) mu_s(G) nu_s(H). S_pooled = S_within + between-
     sequence covariance. Null worlds: item order permuted within every
     sequence (label distributions and sequence composition kept).
 (5) Data: IEMOCAP (traceable evaluators, pairs use common evaluators),
     Dreem (5 fixed technicians), EmotionLines (one HIT per dialogue, 5
     workers), M3ED (3 annotators per dialogue). DailyDialog-LLM is excluded:
     its 5 samples are drawn independently per utterance, so the independence
     coupling is the correct coupling there.
Output: results/r5_blocks_<name>.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

sys.path.insert(0, str(Path(__file__).parent))
from pilot_E_partition_resolution import partitions  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"
TOL = 1e-12


# ---------------------------------------------------------------- data
def _pairs_from_V(V):
    """V: evaluators x T x K (NaN = missing). Pairs use common evaluators (>= 2)."""
    A, B = [], []
    for t in range(V.shape[1] - 1):
        pres = ~np.isnan(V[:, t, 0]) & ~np.isnan(V[:, t + 1, 0])
        if pres.sum() < 2:
            continue
        A.append(V[pres, t].mean(0)); B.append(V[pres, t + 1].mean(0))
    return (np.array(A), np.array(B)) if A else None


def iemocap_V(kind, ncat):
    import importlib
    import iemocap_load as il
    il = importlib.reload(il)
    if ncat == 9:
        fine = ["neutral", "happiness", "excited", "sadness", "fear", "anger", "frustration", "surprise", "disgust"]
        il.EMO = fine; il.K = 9
        mp = {"neutral state": "neutral", "neutral": "neutral", "happiness": "happiness", "excited": "excited",
              "sadness": "sadness", "fear": "fear", "anger": "anger", "frustration": "frustration",
              "surprise": "surprise", "disgust": "disgust"}

        def parse(rest, frustration):
            rest = rest.split("(")[0]
            return [mp[x.strip(" :\t").lower()] for x in rest.split(";") if x.strip(" :\t").lower() in mp]
        il.parse_labels = parse
        cats = fine
    else:
        cats = list(il.EMO)
    Vs = [d["V"] for d in il.load_iemocap(ROOT / "data_iemocap_raw/view_all", "anger") if d["kind"] == kind]
    return Vs, cats


def dreem_V():
    import pilot_E_sleep as sl
    return [r["V"] for r in sl.load()], list(sl.ST)


def text_P(name):
    import pilot_A_null_worlds as nw
    from pilot_A_static_vs_temporal import EMO
    return [p for p, _ in nw.load_dialogs(name) if len(p) >= 2], list(EMO)


def turn_seqs(name):
    """M3ED utterances are sub-turn fragments; keep turns (speaker runs) as units."""
    import pilot_A_null_worlds as nw
    from pilot_A_static_vs_temporal import EMO
    out = []
    for p, spk in nw.load_dialogs(name):
        tl = [blk for _, blk in nw.turns(p, spk)]
        if len(tl) >= 2:
            out.append(tl)
    return out, list(EMO)


def build(seqs, traceable, rng=None):
    """Return pair arrays a, b and sequence index; optional within-seq permutation."""
    A, B, sid = [], [], []
    if traceable == "turns":
        for s, tl in enumerate(seqs):
            order = rng.permutation(len(tl)) if rng is not None else np.arange(len(tl))
            tl = [tl[i] for i in order]
            a = np.array([tl[k][-1] for k in range(len(tl) - 1)]); b = np.array([tl[k + 1][0] for k in range(len(tl) - 1)])
            A.append(a); B.append(b); sid.append(np.full(len(a), s))
        return np.concatenate(A), np.concatenate(B), np.concatenate(sid)
    for s, x in enumerate(seqs):
        if rng is not None:
            perm = rng.permutation(x.shape[1] if traceable else x.shape[0])
            x = x[:, perm] if traceable else x[perm]
        if traceable:
            r = _pairs_from_V(x)
            if r is None:
                continue
            a, b = r
        else:
            a, b = x[:-1], x[1:]
        A.append(a); B.append(b); sid.append(np.full(len(a), s))
    return np.concatenate(A), np.concatenate(B), np.concatenate(sid)


# ---------------------------------------------------------------- blocks
class Blocks:
    """All (G, H) with G == H or G, H disjoint, over nonempty subsets."""

    def __init__(self, K):
        self.K = K
        self.S = list(range(1, 2 ** K))
        self.MASK = np.array([[(s >> i) & 1 for i in range(K)] for s in self.S], float)
        gi, hj = [], []
        for x, s in enumerate(self.S):
            for y, t in enumerate(self.S):
                if s == t or (s & t) == 0:
                    gi.append(x); hj.append(y)
        self.gi, self.hj = np.array(gi), np.array(hj)
        self.index = {(self.S[g], self.S[h]): k for k, (g, h) in enumerate(zip(self.gi, self.hj))}

    def stats(self, a, b, sid, chunk=400):
        """Per-sequence sums of lo, hi, alpha*beta, u*u, min(u,u) for every block; and of alpha, beta."""
        al, be = a @ self.MASK.T, b @ self.MASK.T
        ua, ub = np.minimum(al, 1 - al), np.minimum(be, 1 - be)
        seqs, start = np.unique(sid, return_index=True)
        nS, nB = len(seqs), len(self.gi)
        out = {k: np.zeros((nS, nB)) for k in ("lo", "hi", "ab", "uu", "um")}
        ns = np.bincount(np.searchsorted(seqs, sid), minlength=nS).astype(float)
        sid_ix = np.searchsorted(seqs, sid)
        for c0 in range(0, len(a), chunk):
            sl = slice(c0, c0 + chunk)
            x, y = al[sl][:, self.gi], be[sl][:, self.hj]
            u, v = ua[sl][:, self.gi], ub[sl][:, self.hj]
            vals = dict(lo=np.maximum(0, x + y - 1), hi=np.minimum(x, y), ab=x * y, uu=u * v, um=np.minimum(u, v))
            for k, val in vals.items():
                np.add.at(out[k], sid_ix[sl], val)
        SA = np.zeros((nS, len(self.S))); SB = np.zeros((nS, len(self.S)))
        np.add.at(SA, sid_ix, al); np.add.at(SB, sid_ix, be)
        out.update(SA=SA, SB=SB, n=ns)
        return out

    def summarize(self, st, w=None):
        """Aggregate per-sequence sums with sequence weights w (bootstrap counts)."""
        if w is None:
            w = np.ones(len(st["n"]))
        n = (w * st["n"]).sum()
        agg = {k: (w[:, None] * st[k]).sum(0) / n for k in ("lo", "hi", "ab", "uu", "um")}
        mu = (w[:, None] * st["SA"]).sum(0) / n; nu = (w[:, None] * st["SB"]).sum(0) / n
        agg["base_pool"] = mu[self.gi] * nu[self.hj]
        ok = st["n"] > 0
        mus = np.where(ok[:, None], st["SA"] / np.maximum(st["n"][:, None], 1), 0)
        nus = np.where(ok[:, None], st["SB"] / np.maximum(st["n"][:, None], 1), 0)
        agg["base_within"] = ((w * st["n"])[:, None] * mus[:, self.gi] * nus[:, self.hj]).sum(0) / n
        if "abperm" in st:
            agg["base_perm"] = (w[:, None] * st["abperm"]).sum(0) / n
        agg["mu"], agg["nu"] = mu, nu
        return agg

    def ab_per_seq(self, a, b, sid, nseq):
        al, be = a @ self.MASK.T, b @ self.MASK.T
        out = np.zeros((nseq, len(self.gi))); cnt = np.zeros(nseq)
        for s in np.unique(sid):
            m = sid == s
            out[s] = (al[m][:, self.gi] * be[m][:, self.hj]).mean(0); cnt[s] = m.sum()
        return out, cnt

    @staticmethod
    def signs(agg, base):
        b = agg[base]
        pos = agg["lo"] > b + TOL
        neg = agg["hi"] < b - TOL
        return np.where(pos, 1, np.where(neg, -1, 0))


def single_ix(B, i):
    return B.S.index(1 << i)


def orig_tables(B, agg, sg, base):
    K = B.K
    lo = np.zeros((K, K)); hi = np.zeros((K, K)); bs = np.zeros((K, K)); sgn = np.zeros((K, K), int)
    for i in range(K):
        for j in range(K):
            k = B.index[(1 << i, 1 << j)]
            lo[i, j], hi[i, j], bs[i, j], sgn[i, j] = agg["lo"][k], agg["hi"][k], agg[base][k], sg[k]
    mu = np.array([agg["mu"][single_ix(B, i)] for i in range(K)])
    nu = np.array([agg["nu"][single_ix(B, j)] for j in range(K)])
    return lo, hi, bs, sgn, mu, nu


def implied(G, H, s, lo, hi, bs, sgn, mu, nu, base_GH, mode):
    """Is the sign s of block (G,H) implied by original-cell information? LP."""
    K = len(mu)
    Aeq = np.zeros((2 * K, K * K))
    for i in range(K):
        Aeq[i, i * K:(i + 1) * K] = 1
        Aeq[K + i, i::K] = 1
    beq = np.r_[mu, nu]
    if mode == "interval":
        bounds = [(lo.flat[k], hi.flat[k]) for k in range(K * K)]
    else:
        bounds = []
        for k in range(K * K):
            if sgn.flat[k] > 0:
                bounds.append((bs.flat[k], None))
            elif sgn.flat[k] < 0:
                bounds.append((0, bs.flat[k]))
            else:
                bounds.append((0, None))
    c = np.zeros(K * K)
    for i in range(K):
        for j in range(K):
            if (G >> i) & 1 and (H >> j) & 1:
                c[i * K + j] = 1
    res = linprog(c if s > 0 else -c, A_eq=Aeq, b_eq=beq, bounds=bounds, method="highs")
    if res.status != 0:
        return None
    val = res.fun if s > 0 else -res.fun
    if mode == "sign":
        # original sign constraints are strict (M_ij > b_ij); the closed LP gives the infimum,
        # so the block sign is implied iff the infimum does not go below the baseline.
        return bool((val >= base_GH - 1e-10) if s > 0 else (val <= base_GH + 1e-10))
    return bool((val > base_GH + 1e-10) if s > 0 else (val < base_GH - 1e-10))


def is_agg_transition(B, k):
    G, H = B.S[B.gi[k]], B.S[B.hj[k]]
    full = 2 ** B.K - 1
    return G != H and (G | H) != full and (bin(G).count("1") + bin(H).count("1")) >= 3


def analyse(B, agg, base, cats, do_lp=True):
    sg = Blocks.signs(agg, base)
    lo, hi, bs, sgn, mu, nu = orig_tables(B, agg, sg, base)
    K = B.K
    off = ~np.eye(K, dtype=bool)
    res = dict(orig_offdiag_guaranteed=int((sgn[off] != 0).sum()), orig_offdiag_total=int(off.sum()),
               orig_diag_guaranteed=int((np.diag(sgn) != 0).sum()))
    S = agg["ab"] - agg[base]
    agg_ix = [k for k in range(len(B.gi)) if is_agg_transition(B, k)]
    g_ix = [k for k in agg_ix if sg[k] != 0]
    res["agg_blocks_total"] = len(agg_ix)
    res["agg_blocks_guaranteed"] = len(g_ix)
    # Theorem 2 checks on all blocks with G != H or diagonal
    allk = np.arange(len(B.gi))
    Dm = agg["ab"] - agg["lo"]; Dp = agg["hi"] - agg["ab"]
    res["thm2_violations"] = int(((Dm < agg["uu"] - 1e-12) | (Dp < agg["uu"] - 1e-12) |
                                  (Dm > agg["um"] + 1e-12) | (Dp > agg["um"] + 1e-12)).sum())
    cert = [k for k in g_ix if abs(S[k]) > agg["um"][k]]
    res["agg_guaranteed_certified_by_sufficient"] = len(cert)
    ung = [k for k in agg_ix if sg[k] == 0]
    res["agg_unguaranteed_excluded_by_necessary"] = int(sum(abs(S[k]) <= agg["uu"][k] for k in ung))
    hidden, emergent, lp_fail = [], [], 0
    if do_lp:
        for k in g_ix:
            G, H = B.S[B.gi[k]], B.S[B.hj[k]]
            si = implied(G, H, sg[k], lo, hi, bs, sgn, mu, nu, agg[base][k], "sign")
            ii = implied(G, H, sg[k], lo, hi, bs, sgn, mu, nu, agg[base][k], "interval")
            if si is None or ii is None:
                lp_fail += 1; continue
            if not si:
                hidden.append(k)
            if not ii:
                emergent.append(k)
        res.update(agg_hidden=len(hidden), agg_emergent=len(emergent), lp_fail=lp_fail)
    hid_set = set(hidden)

    def name(s):
        return "+".join(c for i, c in enumerate(cats) if (s >> i) & 1)
    # example hidden blocks: largest |lift|
    ex = []
    for k in sorted(hidden, key=lambda k: -abs(np.log2(max(agg["ab"][k], 1e-12) / max(agg[base][k], 1e-12))))[:12]:
        G, H = B.S[B.gi[k]], B.S[B.hj[k]]
        ex.append(dict(G=name(G), H=name(H), sign=int(sg[k]), lo=float(agg["lo"][k]), hi=float(agg["hi"][k]),
                       base=float(agg[base][k]), ind=float(agg["ab"][k]),
                       emergent=k in set(emergent)))
    res["hidden_examples"] = ex
    # partitions
    per_m = {}
    for P in partitions(list(range(K))):
        m = len(P)
        if m < 2:
            continue
        masks = [sum(1 << i for i in g) for g in P]
        cells = [B.index[(x, y)] for x in masks for y in masks]
        full = all(sg[c] != 0 for c in cells)
        d = per_m.setdefault(m, dict(n=0, full=0, full_with_hidden=0, best_share=0.0, example_hidden=None))
        d["n"] += 1
        share = float(np.mean([sg[c] != 0 for c in cells]))
        d["best_share"] = max(d["best_share"], share)
        if full:
            d["full"] += 1
            nh = sum(c in hid_set for c in cells)
            if nh:
                d["full_with_hidden"] += 1
                if d["example_hidden"] is None:
                    d["example_hidden"] = dict(groups=[name(x) for x in masks], hidden_cells=int(nh))
    res["per_m"] = {str(m): v for m, v in sorted(per_m.items())}
    res["m_star"] = max([m for m, v in per_m.items() if v["full"]], default=1)
    res["m_star_hidden"] = max([m for m, v in per_m.items() if v["full_with_hidden"] and m >= 3], default=None)
    return res, sg, hidden


def confusion_grouping(a, cats):
    """Average-linkage clustering on co-labelling lift C_ij / (mu_i mu_j)."""
    from scipy.cluster.hierarchy import linkage, fcluster
    from scipy.spatial.distance import squareform
    mu = a.mean(0)
    C = (a.T @ a) / len(a)
    L = C / np.maximum(np.outer(mu, mu), 1e-12)
    np.fill_diagonal(L, 0)
    D = 1.0 / (1.0 + L)
    np.fill_diagonal(D, 0)
    Z = linkage(squareform(D, checks=False), "average")
    out = {}
    for m in range(2, len(cats)):
        lab = fcluster(Z, m, "maxclust")
        out[m] = [sum(1 << i for i in range(len(cats)) if lab[i] == c) for c in np.unique(lab)]
    return out


def run(name, nboot=200, nnull=50, do_lp=True):
    t0 = time.time()
    if name.startswith("iemocap"):
        kind, nc = name.split("_")[1], int(name.split("_")[2])
        seqs, cats = iemocap_V(kind, nc); trace = True
    elif name == "dreem":
        seqs, cats = dreem_V(); trace = True
    elif name.endswith("_turnbound"):
        seqs, cats = turn_seqs(name.replace("_turnbound", "")); trace = "turns"
    else:
        seqs, cats = text_P(name); trace = False
    K = len(cats)
    B = Blocks(K)
    a, b, sid = build(seqs, trace)
    st = B.stats(a, b, sid)
    # order-free baseline: E over within-sequence permutations of the independence coupling
    nperm = 40 if K >= 9 else 100
    rngp = np.random.default_rng(11)
    acc = np.zeros((len(seqs), len(B.gi))); cnt = np.zeros(len(seqs))
    for _ in range(nperm):
        a0, b0, s0 = build(seqs, trace, rngp)
        m_, c_ = B.ab_per_seq(a0, b0, s0, len(seqs))
        acc += m_ * (c_ > 0)[:, None]; cnt += (c_ > 0)
    seq_ids = np.unique(sid)
    mean_perm = acc[seq_ids] / np.maximum(cnt[seq_ids], 1)[:, None]
    st["abperm"] = mean_perm * st["n"][:, None]
    agg = B.summarize(st)
    res = dict(name=name, cats=cats, n_pairs=int(len(a)), n_seq=int(len(np.unique(sid))))
    # decomposition check of S (pooled = within + between)
    res["between_share_diag"] = {}
    for i in range(K):
        k = B.index[(1 << i, 1 << i)]
        Sp, Sw = agg["ab"][k] - agg["base_pool"][k], agg["ab"][k] - agg["base_within"][k]
        res["between_share_diag"][cats[i]] = dict(S_pooled=float(Sp), S_within=float(Sw),
                                                  S_perm=float(agg["ab"][k] - agg["base_perm"][k]),
                                                  lo=float(agg["lo"][k]), hi=float(agg["hi"][k]))
    out = {}
    hidden_sets = {}
    sg_full = {}
    for base in ("base_pool", "base_perm"):
        r, sg, hid = analyse(B, agg, base, cats, do_lp)
        out[base] = r; hidden_sets[base] = hid; sg_full[base] = sg
        # confusion-based grouping
        cg = confusion_grouping(a, cats)
        cgr = {}
        for m, masks in cg.items():
            cells = [B.index[(x, y)] for x in masks for y in masks]
            cgr[str(m)] = dict(groups=["+".join(c for i, c in enumerate(cats) if (x >> i) & 1) for x in masks],
                               share=float(np.mean([sg[c] != 0 for c in cells])),
                               full=bool(all(sg[c] != 0 for c in cells)),
                               hidden=int(sum(c in set(hid) for c in cells)))
        r["confusion_grouping"] = cgr
        print(f"[{name}] {base}: m*={r['m_star']} m*_hidden={r['m_star_hidden']} orig off={r['orig_offdiag_guaranteed']}/"
              f"{r['orig_offdiag_total']} diag={r['orig_diag_guaranteed']} agg guar={r['agg_blocks_guaranteed']}/"
              f"{r['agg_blocks_total']} hidden={r.get('agg_hidden')} emergent={r.get('agg_emergent')} "
              f"thm2viol={r['thm2_violations']} cert={r['agg_guaranteed_certified_by_sufficient']} ({time.time()-t0:.0f}s)", flush=True)
    res["real"] = out
    # bootstrap stability of hidden blocks and of m*
    rng = np.random.default_rng(20261226)
    nS = len(st["n"])
    for base in ("base_pool", "base_perm"):
        hid = hidden_sets[base]; sg0 = sg_full[base]
        keep = np.zeros(len(hid)); ms = []
        for _ in range(nboot):
            w = rng.multinomial(nS, np.ones(nS) / nS).astype(float)
            ab = B.summarize(st, w)
            sgb = Blocks.signs(ab, base)
            keep += np.array([sgb[k] == sg0[k] for k in hid], float) if hid else 0
        if hid:
            out[base]["hidden_stable_975"] = int((keep / nboot >= 0.975).sum())
            out[base]["hidden_stable_median_share"] = float(np.median(keep / nboot))
    # null worlds: order permuted within sequences
    nulls = {base: [] for base in ("base_pool", "base_perm", "base_within")}
    rngn = np.random.default_rng(7)
    for r_ in range(nnull):
        a0, b0, s0 = build(seqs, trace, rngn)
        stn = B.stats(a0, b0, s0)
        stn["abperm"] = mean_perm[np.searchsorted(seq_ids, np.unique(s0))] * stn["n"][:, None]
        agn = B.summarize(stn)
        for base in nulls:
            sg = Blocks.signs(agn, base)
            lo, hi, bs, sgn, mu, nu = orig_tables(B, agn, sg, base)
            off = ~np.eye(K, dtype=bool)
            aggk = [k for k in range(len(B.gi)) if is_agg_transition(B, k)]
            mstar = 1
            for P in partitions(list(range(K))):
                if len(P) <= mstar:
                    continue
                masks = [sum(1 << i for i in g) for g in P]
                if all(sg[B.index[(x, y)]] != 0 for x in masks for y in masks):
                    mstar = len(P)
            nulls[base].append(dict(orig_off=int((sgn[off] != 0).sum()), orig_diag=int((np.diag(sgn) != 0).sum()),
                                    diag_pos=int((np.diag(sgn) > 0).sum()),
                                    agg_guar=int(sum(sg[k] != 0 for k in aggk)), m_star=mstar))
    res["null_within_order_permuted"] = {
        base: {k: dict(mean=float(np.mean([x[k] for x in v])), max=int(np.max([x[k] for x in v])))
               for k in v[0]} for base, v in nulls.items()}
    print(f"[{name}] null: {json.dumps(res['null_within_order_permuted'])} ({time.time()-t0:.0f}s)", flush=True)
    (OUT / f"r5_blocks_{name}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    names = sys.argv[1:] or ["iemocap_impro_7", "iemocap_script_7", "dreem", "emotionlines", "m3ed",
                             "iemocap_impro_9", "iemocap_script_9"]
    for nm in names:
        nn = 20 if nm.endswith("_9") else 50
        run(nm, nboot=200, nnull=nn)
