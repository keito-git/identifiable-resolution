"""Pilot for theme A: how much of emotion-transition structure is explained by
static (same-utterance, cross-annotator) structure plus persistence?

Persistence model (no category-specific transition rule):
    C_k = rho^k * C_0,
where C_k = E[p_t p_{t+k}^T] - mu_L mu_R^T over within-dialog pairs at lag k and
C_0 = E_cross-annotator[x x'^T] - mu mu^T (two different raters on the same
utterance, removing the self-pair term).

Outputs (results/pilot_A_*.json / .csv):
  - rho_k, R^2 of C_k ~ rho_k C_0 (full and off-diagonal only)
  - off-diagonal correlation of C_k with C_0
  - asymmetry ||C_k - C_k^T|| / ||C_k|| with a dialog-reversal permutation null
  - same-speaker vs cross-speaker split
  - dialog bootstrap 95% CIs
Input data are read only; nothing is written next to them.
"""
from __future__ import annotations
import os

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(os.environ.get("EMO_DATA", Path(__file__).resolve().parent.parent / "data"))
OUT = Path(__file__).resolve().parents[1] / "results"
OUT.mkdir(exist_ok=True)
EMO = ["neutral", "joy", "sadness", "fear", "anger", "surprise", "disgust"]
K = 7
LAGS = [1, 2, 3, 4, 5, 6]
N_BOOT = 1000
N_PERM = 2000
rng = np.random.default_rng(20261221)


def load(name: str):
    """Return list of dialogs; each = (counts[T,K] float, speakers[T])."""
    if name == "emotionlines":
        df = pd.read_parquet(DATA / "emotionlines_softlabels_v2_bsetd.parquet")
        df = df.sort_values(["dialog_id", "turn_id"])
        cnt = np.stack(df.vote_counts.values).astype(float)
        spk = df.speaker_id.values
        did = df.dialog_id.values
    elif name == "emotionlines_friends":
        df = pd.read_parquet(DATA / "emotionlines_softlabels_v2_bsetd.parquet")
        df = df[df.dataset_source == "friends"].sort_values(["dialog_id", "turn_id"])
        cnt = np.stack(df.vote_counts.values).astype(float)
        spk = df.speaker_id.values
        did = df.dialog_id.values
    elif name == "emotionlines_emotionpush":
        df = pd.read_parquet(DATA / "emotionlines_softlabels_v2_bsetd.parquet")
        df = df[df.dataset_source == "emotionpush"].sort_values(["dialog_id", "turn_id"])
        cnt = np.stack(df.vote_counts.values).astype(float)
        spk = df.speaker_id.values
        did = df.dialog_id.values
    elif name == "m3ed":
        df = pd.read_parquet(DATA / "m3ed_softlabels.parquet").sort_values(["dialog_id", "turn_id"])
        P = np.stack(df.p_dist.values)
        cnt = np.round(P * df.n_raters.values[:, None])
        spk = df.speaker_id.values
        did = df.dialog_id.values
    elif name == "dailydialog_llm":
        df = pd.read_parquet(DATA / "dailydialog_softlabels_llm.parquet").sort_values(["dialog_id", "turn_id"])
        cnt = np.stack(df.vote_counts.values).astype(float)
        spk = df.speaker_id.values
        did = df.dialog_id.values
    else:
        raise ValueError(name)
    dialogs = []
    _, idx = np.unique(did, return_index=True)
    bounds = sorted(idx) + [len(did)]
    for a, b in zip(bounds[:-1], bounds[1:]):
        c = cnt[a:b]
        keep = c.sum(1) >= 2  # need >=2 raters for cross-annotator pairs
        dialogs.append((c, spk[a:b], keep))
    return dialogs


def suff_stats(dialogs, lags, reverse_mask=None):
    """Sufficient statistics summed over dialogs."""
    st = {"n_utt": 0.0, "sum_p": np.zeros(K), "S_num": np.zeros((K, K)), "S_den": 0.0}
    for k in lags:
        for tag in ("all", "same", "cross"):
            st[(k, tag, "n")] = 0.0
            st[(k, tag, "pp")] = np.zeros((K, K))
            st[(k, tag, "pl")] = np.zeros(K)
            st[(k, tag, "pr")] = np.zeros(K)
    for i, (c, spk, keep) in enumerate(dialogs):
        if reverse_mask is not None and reverse_mask[i]:
            c, spk, keep = c[::-1], spk[::-1], keep[::-1]
        R = c.sum(1, keepdims=True)
        p = c / np.maximum(R, 1)
        st["n_utt"] += len(p)
        st["sum_p"] += p.sum(0)
        ck = c[keep]
        Rk = ck.sum(1)
        # cross-annotator same-utterance second moment
        w = 1.0 / (Rk * (Rk - 1))
        st["S_num"] += np.einsum("t,ti,tj->ij", w, ck, ck) - np.diag((w[:, None] * ck).sum(0))
        st["S_den"] += len(ck)
        T = len(p)
        for k in lags:
            if T <= k:
                continue
            L, Rr = p[:-k], p[k:]
            same = spk[:-k] == spk[k:]
            for tag, m in (("all", np.ones(T - k, bool)), ("same", same), ("cross", ~same)):
                if m.sum() == 0:
                    continue
                st[(k, tag, "n")] += m.sum()
                st[(k, tag, "pp")] += L[m].T @ Rr[m]
                st[(k, tag, "pl")] += L[m].sum(0)
                st[(k, tag, "pr")] += Rr[m].sum(0)
    return st


def metrics(st, lags):
    mu = st["sum_p"] / st["n_utt"]
    S = st["S_num"] / st["S_den"]
    C0 = S - np.outer(mu, mu)
    off = ~np.eye(K, dtype=bool)
    out = {"mu": mu.tolist(), "C0": C0.tolist()}
    for k in lags:
        for tag in ("all", "same", "cross"):
            n = st[(k, tag, "n")]
            if n == 0:
                continue
            Ck = st[(k, tag, "pp")] / n - np.outer(st[(k, tag, "pl")] / n, st[(k, tag, "pr")] / n)
            rho = float((Ck * C0).sum() / (C0 * C0).sum())
            res = Ck - rho * C0
            r2 = float(1 - (res ** 2).sum() / (Ck ** 2).sum())
            # off-diagonal: separate fit (diagonal dominated by persistence of the same category)
            rho_off = float((Ck[off] * C0[off]).sum() / (C0[off] ** 2).sum())
            r2_off = float(1 - ((Ck[off] - rho_off * C0[off]) ** 2).sum() / (Ck[off] ** 2).sum())
            corr_off = float(np.corrcoef(Ck[off], C0[off])[0, 1])
            asym = float(np.linalg.norm(Ck - Ck.T) / np.linalg.norm(Ck))
            # Base-rate-only baseline: a category-blind persistence chain gives
            # off-diagonal C_k proportional to -mu_i mu_j.
            B = -np.outer(mu, mu)
            b = float((Ck[off] * B[off]).sum() / (B[off] ** 2).sum())
            r2_off_base = float(1 - ((Ck[off] - b * B[off]) ** 2).sum() / (Ck[off] ** 2).sum())
            # Lift scale (BSETD-style): log2 of second moment over independence.
            mm = np.outer(mu, mu)
            Tk = Ck + np.outer(st[(k, tag, "pl")] / n, st[(k, tag, "pr")] / n)
            lift_t = np.log2(np.maximum(Tk, 1e-12) / mm)
            lift_s = np.log2(np.maximum(S, 1e-12) / mm)
            corr_lift_off = float(np.corrcoef(lift_t[off], lift_s[off])[0, 1])
            out[f"k{k}_{tag}"] = {
                "n_pairs": n, "rho": rho, "r2": r2, "rho_off": rho_off, "r2_off": r2_off,
                "corr_off": corr_off, "asym": asym, "r2_off_base": r2_off_base,
                "corr_lift_off": corr_lift_off, "Ck": Ck.tolist(),
                "lift_t": lift_t.tolist(), "lift_s": lift_s.tolist(),
            }
    return out


def run(name: str):
    dialogs = load(name)
    base = metrics(suff_stats(dialogs, LAGS), LAGS)
    # dialog bootstrap
    keys = [f"k{k}_{t}" for k in LAGS for t in ("all", "same", "cross") if f"k{k}_{t}" in base]
    fields = ["rho", "r2", "rho_off", "r2_off", "corr_off", "asym", "r2_off_base", "corr_lift_off"]
    boot = {key: {f: [] for f in fields} for key in keys}
    nd = len(dialogs)
    for b in range(N_BOOT):
        sel = rng.integers(0, nd, nd)
        m = metrics(suff_stats([dialogs[i] for i in sel], LAGS), LAGS)
        for key in keys:
            if key in m:
                for f in fields:
                    boot[key][f].append(m[key][f])
    for key in keys:
        base[key]["ci95"] = {f: [float(np.percentile(boot[key][f], 2.5)), float(np.percentile(boot[key][f], 97.5))] for f in fields}
    # time-reversal permutation null for asymmetry at lag 1 and 2 (all pairs)
    perm = {1: [], 2: []}
    for _ in range(N_PERM):
        mask = rng.random(nd) < 0.5
        m = metrics(suff_stats(dialogs, [1, 2], reverse_mask=mask), [1, 2])
        perm[1].append(m["k1_all"]["asym"])
        perm[2].append(m["k2_all"]["asym"])
    for k in (1, 2):
        obs = base[f"k{k}_all"]["asym"]
        base[f"k{k}_all"]["asym_perm_p"] = float((1 + np.sum(np.array(perm[k]) >= obs)) / (1 + N_PERM))
        base[f"k{k}_all"]["asym_perm_null_mean"] = float(np.mean(perm[k]))
    base["n_dialogs"] = nd
    (OUT / f"pilot_A_{name}.json").write_text(json.dumps(base, indent=1))
    rows = []
    for key in keys:
        r = base[key]
        rows.append({"dataset": name, "key": key, **{f: r[f] for f in fields},
                     **{f + "_lo": r["ci95"][f][0] for f in fields}, **{f + "_hi": r["ci95"][f][1] for f in fields},
                     "n_pairs": r["n_pairs"], "asym_p": r.get("asym_perm_p")})
    pd.DataFrame(rows).to_csv(OUT / f"pilot_A_{name}.csv", index=False)
    print(name, "done", flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
