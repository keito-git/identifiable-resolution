"""External review 2, main experiment for paper A: what do standard emotion
dynamics analyses 'discover' in worlds without temporal dependence?

Worlds (the speaker schedule of each dialogue is always kept):
  real   : observed dialogues
  W1     : speaker shuffle - within a dialogue, the turns (speaker runs, kept
           whole so fragments move together) of each speaker are randomly
           permuted among that speaker's turn slots. Destroys each speaker's
           own order and all cross-speaker timing; keeps speaker heterogeneity.
  W2     : self-preserving - each speaker's own turn sequence is circularly
           rotated by an independent random offset. Keeps each speaker's own
           order (except at the wrap), breaks the alignment between speakers.
Metrics (utterance level unless stated, BSETD-style independence coupling):
  lift cells      log2(M_ij / mu_i mu_j), M = mean p_t p_{t+1}^T
                  (disgust->anger, anger->disgust, joy->anger, anger->joy)
  lift_corr       correlation of the 42 off-diagonal lifts with the real ones
  acf_k (turn)    trace autocovariance at lag k / total variance, k = 1..20
  markov_gain     held-out cross-entropy gain of a 2nd- over a 1st-order
                  chain on turn-level argmax labels (add-0.5 smoothing, 2 folds)
  sync (turn)     cross-speaker lag-1 trace covariance / variance
NW random worlds of each type.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from pilot_A_static_vs_temporal import EMO, K, load  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "results"
NW = 200
KMAX = 20
SEED = 20261222
OFF = ~np.eye(K, dtype=bool)
CELLS = {"disgust->anger": (6, 4), "anger->disgust": (4, 6), "joy->anger": (1, 4), "anger->joy": (4, 1)}


def load_dialogs(name):
    if name.startswith("iemocap"):
        from iemocap_load import load_iemocap
        kind = name.split("_")[1]
        out = []
        for d in load_iemocap(Path(__file__).resolve().parent.parent / "data_iemocap_raw/view_all", "anger"):
            if d["kind"] != kind:
                continue
            V = d["V"]
            ok = ~np.all(np.isnan(V[:, :, 0]), axis=0)
            p = np.nanmean(V[:, ok], axis=0)
            out.append((p, d["spk"][ok]))
        return out
    out = []
    for c, spk, keep in load(name):
        out.append((c / np.maximum(c.sum(1, keepdims=True), 1), spk))
    return out


def turns(p, spk):
    """Split a dialogue into speaker runs: list of (speaker, block array)."""
    cut = np.flatnonzero(np.r_[True, spk[1:] != spk[:-1]])
    ends = np.r_[cut[1:], len(spk)]
    return [(spk[a], p[a:b]) for a, b in zip(cut, ends)]


def make_world(dialogs, kind, rng):
    out = []
    for p, spk in dialogs:
        tl = turns(p, spk)
        if kind == "real":
            out.append(tl)
            continue
        by = {}
        for i, (s, _) in enumerate(tl):
            by.setdefault(s, []).append(i)
        new = list(tl)
        for s, idx in by.items():
            blocks = [tl[i][1] for i in idx]
            if kind == "W1":
                order = rng.permutation(len(idx))
            else:
                r = rng.integers(len(idx)) if len(idx) > 1 else 0
                order = np.roll(np.arange(len(idx)), r)
            for slot, j in zip(idx, order):
                new[slot] = (s, blocks[j])
        out.append(new)
    return out


def metrics(world):
    # utterance level lift
    A, B, allp = [], [], []
    for tl in world:
        P = np.concatenate([b for _, b in tl])
        allp.append(P)
        if len(P) > 1:
            A.append(P[:-1]); B.append(P[1:])
    A, B = np.concatenate(A), np.concatenate(B)
    M = A.T @ B / len(A)
    mu = np.concatenate(allp).mean(0)
    lift = np.log2(np.maximum(M, 1e-12) / np.outer(mu, mu))
    # turn level (first utterance of each turn)
    T = [np.array([b[0] for _, b in tl]) for tl in world]
    S = [np.array([s for s, _ in tl]) for tl in world]
    Pt = np.concatenate(T)
    mt = Pt.mean(0)
    var = ((Pt - mt) ** 2).sum(1).mean()
    acf = []
    for k in range(1, KMAX + 1):
        num, n = 0.0, 0
        for x in T:
            if len(x) > k:
                num += ((x[:-k] - mt) * (x[k:] - mt)).sum()
                n += len(x) - k
        acf.append(num / n / var if n else np.nan)
    num, n = 0.0, 0
    for x, s in zip(T, S):
        m = s[:-1] != s[1:]
        num += ((x[:-1][m] - mt) * (x[1:][m] - mt)).sum()
        n += m.sum()
    sync = num / n / var
    # Markov order gain on argmax labels
    lab = [x.argmax(1) for x in T]
    gain = markov_gain(lab)
    res = {c: float(lift[i, j]) for c, (i, j) in CELLS.items()}
    res.update(lift_off=lift[OFF].tolist(), acf=acf, sync=float(sync), markov_gain=gain)
    return res


def markov_gain(lab, alpha=0.5):
    idx = np.arange(len(lab))
    rng = np.random.default_rng(0)
    fold = rng.permutation(len(lab)) % 2
    ce1, ce2, n = 0.0, 0.0, 0
    for f in (0, 1):
        c1 = np.full((K, K), alpha)
        c2 = np.full((K, K, K), alpha)
        for i in idx[fold != f]:
            y = lab[i]
            for t in range(2, len(y)):
                c1[y[t - 1], y[t]] += 1
                c2[y[t - 2], y[t - 1], y[t]] += 1
        p1 = c1 / c1.sum(-1, keepdims=True)
        p2 = c2 / c2.sum(-1, keepdims=True)
        for i in idx[fold == f]:
            y = lab[i]
            for t in range(2, len(y)):
                ce1 -= np.log(p1[y[t - 1], y[t]])
                ce2 -= np.log(p2[y[t - 2], y[t - 1], y[t]])
                n += 1
    return float((ce1 - ce2) / n)


def run(name):
    dialogs = load_dialogs(name)
    rng = np.random.default_rng(SEED)
    real = metrics(make_world(dialogs, "real", rng))
    worlds = {w: [metrics(make_world(dialogs, w, rng)) for _ in range(NW)] for w in ("W1", "W2")}
    out = {"real": real, "n_dialogs": len(dialogs)}
    print(f"== {name} (dialogs={len(dialogs)})")
    keys = list(CELLS) + ["sync", "markov_gain"]
    for w, ms in worlds.items():
        summ = {}
        for k in keys:
            v = np.array([m[k] for m in ms])
            summ[k] = [float(v.mean()), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
        lc = np.array([np.corrcoef(m["lift_off"], real["lift_off"])[0, 1] for m in ms])
        summ["lift_corr_with_real"] = [float(lc.mean()), float(np.percentile(lc, 2.5)), float(np.percentile(lc, 97.5))]
        acf = np.array([m["acf"] for m in ms])
        summ["acf_mean"] = acf.mean(0).tolist()
        summ["acf_lo"] = np.percentile(acf, 2.5, axis=0).tolist()
        summ["acf_hi"] = np.percentile(acf, 97.5, axis=0).tolist()
        out[w] = summ
    for k in keys:
        line = f"   {k:15s} real={real[k]:+.3f}"
        for w in worlds:
            m, lo, hi = out[w][k]
            line += f" | {w}={m:+.3f} [{lo:+.3f},{hi:+.3f}]"
        print(line)
    for w in worlds:
        print(f"   lift_corr_with_real {w}: {out[w]['lift_corr_with_real'][0]:.3f} [{out[w]['lift_corr_with_real'][1]:.3f},{out[w]['lift_corr_with_real'][2]:.3f}]")
    for k in (1, 2, 3, 6, 10, 20):
        line = f"   acf lag{k:2d} real={real['acf'][k-1]:+.3f}"
        for w in worlds:
            line += f" | {w}={out[w]['acf_mean'][k-1]:+.3f} [{out[w]['acf_lo'][k-1]:+.3f},{out[w]['acf_hi'][k-1]:+.3f}]"
        print(line)
    (OUT / f"pilot_A_null_worlds_{name}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    for nm in sys.argv[1:]:
        run(nm)
