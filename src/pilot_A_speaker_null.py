"""Pilot A-5: speaker-level composition null (turn level).

Question: once each speaker's own dialog-level emotion state is removed,
is anything left in the transition between speakers (response / contagion)
or within a speaker (short persistence)?

Units: turns (first utterance of each speaker run; see pilot_A_turnlevel.py).
For a lag-k pair (s, t = s + k) with speakers (a, b), the baseline is the mean
of p_s' p_t'^T over far pairs in the same dialog with spk[s'] = a,
spk[t'] = b and |t' - s'| >= FAR (either time order). Pairs with no such far
pair are dropped from both observed and baseline.
  same:  a == b  -> speaker's own composition
  cross: a != b  -> product-like composition of the two speakers
E_k = mean(p_s p_t^T) - mean(baseline) over the retained pairs.
Reports, per lag and pair type: rho_E (projection on within-speaker static W0),
trace_E (same-category excess), corr with static, asymmetry of E, and the
dialog-bootstrap 95% CI. A permutation check (shuffle turn order within dialog,
recompute E) gives the null distribution of rho_E.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import pilot_A_turnlevel as tl  # noqa: E402  (patches base.load to turn level)
from pilot_A_static_vs_temporal import K  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "results"
FAR = 5
LAGS = [1, 2, 3, 4]
NBOOT = 1000
NPERM = 200
SEED = 20261222


def dialog_stats(p, spk):
    """Per-dialog sums: for each (lag, type) -> [n, sum obs pp, sum baseline pp]."""
    T = len(p)
    res = {}
    if T < FAR + 2:
        return res
    # far-pair baseline per ordered speaker pair (a, b)
    far = {}
    for d in range(FAR, T):
        for s in range(T - d):
            t = s + d
            for (i, j) in ((s, t), (t, s)):
                key = (spk[i], spk[j])
                if key not in far:
                    far[key] = [np.zeros((K, K)), 0]
                far[key][0] += np.outer(p[i], p[j])
                far[key][1] += 1
    for k in LAGS:
        for s in range(T - k):
            t = s + k
            key = (spk[s], spk[t])
            if key not in far:
                continue
            typ = "same" if spk[s] == spk[t] else "cross"
            r = res.setdefault((k, typ), [0, np.zeros((K, K)), np.zeros((K, K))])
            r[0] += 1
            r[1] += np.outer(p[s], p[t])
            r[2] += far[key][0] / far[key][1]
    return res


def collect(dialogs, rng=None):
    rows = []
    for c, spk, keep in dialogs:
        R = c.sum(1, keepdims=True)
        p = c / np.maximum(R, 1)
        if rng is not None:
            perm = rng.permutation(len(p))
            p, spk = p[perm], spk[perm]
        rows.append(dialog_stats(p, spk))
    return rows


def static_W0(dialogs):
    """Cross-annotator static covariance minus mean of speaker compositions."""
    Snum, Sden, sp, n = np.zeros((K, K)), 0.0, np.zeros(K), 0.0
    for c, spk, keep in dialogs:
        ck = c[keep]
        Rk = ck.sum(1)
        w = 1.0 / (Rk * (Rk - 1))
        Snum += np.einsum("t,ti,tj->ij", w, ck, ck) - np.diag((w[:, None] * ck).sum(0))
        Sden += len(ck)
        p = c / np.maximum(c.sum(1, keepdims=True), 1)
        sp += p.sum(0)
        n += len(p)
    mu = sp / n
    return Snum / Sden - np.outer(mu, mu), mu


def summarize(rows, w, C0):
    off = ~np.eye(K, dtype=bool)
    out = {}
    for k in LAGS:
        for typ in ("same", "cross"):
            n, obs, bas = 0.0, np.zeros((K, K)), np.zeros((K, K))
            for wi, r in zip(w, rows):
                if wi == 0 or (k, typ) not in r:
                    continue
                v = r[(k, typ)]
                n += wi * v[0]
                obs += wi * v[1]
                bas += wi * v[2]
            if n == 0:
                continue
            E = (obs - bas) / n
            out[f"k{k}_{typ}"] = dict(
                n_pairs=n,
                rho_E=float((E * C0).sum() / (C0 * C0).sum()),
                trace_E=float(np.trace(E)),
                offsum_E=float(E[off].sum()),
                corr_E_static_off=float(np.corrcoef(E[off], C0[off])[0, 1]),
                asym_E=float(np.linalg.norm(E - E.T) / max(np.linalg.norm(E), 1e-12)),
                E=E.tolist())
    return out


def run(name):
    dialogs = tl.base.load(name)
    C0, mu = static_W0(dialogs)
    rows = collect(dialogs)
    D = len(rows)
    point = summarize(rows, np.ones(D), C0)
    rng = np.random.default_rng(SEED)
    keys = list(point.keys())
    ms = ["rho_E", "trace_E", "corr_E_static_off"]
    boot = {key: {m: [] for m in ms} for key in keys}
    for _ in range(NBOOT):
        w = rng.multinomial(D, np.ones(D) / D)
        b = summarize(rows, w, C0)
        for key in keys:
            for m in ms:
                boot[key][m].append(b[key][m] if key in b else np.nan)
    perm = {key: [] for key in keys}
    for _ in range(NPERM):
        b = summarize(collect(dialogs, rng), np.ones(D), C0)
        for key in keys:
            perm[key].append(b[key]["rho_E"] if key in b else np.nan)
    for key in keys:
        point[key]["ci95"] = {m: [float(np.nanpercentile(boot[key][m], 2.5)),
                                  float(np.nanpercentile(boot[key][m], 97.5))] for m in ms}
        pv = np.array(perm[key])
        point[key]["perm_null_rho_E"] = [float(np.nanmean(pv)), float(np.nanpercentile(pv, 2.5)),
                                         float(np.nanpercentile(pv, 97.5))]
    point["n_dialogs"] = D
    (OUT / f"pilot_A5_{name}.json").write_text(json.dumps(point, indent=1))
    print(f"== {name} (D={D})")
    for key in keys:
        p, c = point[key], point[key]["ci95"]
        print(f" {key:9s} n={int(p['n_pairs']):6d} rho_E={p['rho_E']:+.3f}[{c['rho_E'][0]:+.3f},{c['rho_E'][1]:+.3f}]"
              f" permNull={p['perm_null_rho_E'][0]:+.3f}[{p['perm_null_rho_E'][1]:+.3f},{p['perm_null_rho_E'][2]:+.3f}]"
              f" traceE={p['trace_E']:+.4f} corrE~C0={p['corr_E_static_off']:+.2f} asymE={p['asym_E']:.2f}")


if __name__ == "__main__":
    mode = sys.argv[1]
    for nm in sys.argv[2:]:
        run(f"{nm}__turn{mode}")
