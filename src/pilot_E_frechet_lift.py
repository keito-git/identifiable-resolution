"""Pilot E-1: which lift signs survive every coupling consistent with the marginals?

For each adjacent pair (p_t, p_{t+1}) the coupling X_t is only known to lie in
U_t = {X >= 0 : X 1 = p_t, X^T 1 = p_{t+1}}. Cellwise Frechet bounds:
  L_ij = max(0, p_ti + p_{t+1,j} - 1),  U_ij = min(p_ti, p_{t+1,j}).
Each cell's bound is attained separately for every t, so the aggregate cell
M_ij = mean_t X_t,ij ranges exactly over [mean L_ij, mean U_ij].
Lift sign of (i, j) relative to independence mu_i nu_j is identified when the
whole interval lies on one side. We compare with the independence coupling
p_t p_{t+1}^T used in BSETD.
Also reports the share of pairs where X_t is unique (p_t or p_{t+1} one-hot).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import pilot_A_turnlevel as tl  # noqa: E402
from pilot_A_static_vs_temporal import EMO, K  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "results"


def run(name):
    dialogs = tl.base.load(name) if "__turn" in name else tl._orig_load(name)
    Ls, Us, Ind, nuniq, n = np.zeros((K, K)), np.zeros((K, K)), np.zeros((K, K)), 0, 0
    sl, sr = np.zeros(K), np.zeros(K)
    for c, spk, keep in dialogs:
        p = c / np.maximum(c.sum(1, keepdims=True), 1)
        if len(p) < 2:
            continue
        a, b = p[:-1], p[1:]
        Ls += np.maximum(0, a[:, :, None] + b[:, None, :] - 1).sum(0)
        Us += np.minimum(a[:, :, None], b[:, None, :]).sum(0)
        Ind += a.T @ b
        sl += a.sum(0)
        sr += b.sum(0)
        nuniq += int(((a.max(1) > 0.999) | (b.max(1) > 0.999)).sum())
        n += len(a)
    L, U, I = Ls / n, Us / n, Ind / n
    base = np.outer(sl / n, sr / n)
    off = ~np.eye(K, dtype=bool)
    ind_sign = np.sign(I - base)
    ident = (L > base) | (U < base)
    agree = ident & (np.sign(np.where(L > base, 1, -1)) == ind_sign)
    width = np.log2(np.maximum(U, 1e-12) / np.maximum(L, 1e-12))
    res = dict(n_pairs=n, unique_coupling_share=nuniq / n,
               identified_share_off=float(ident[off].mean()),
               identified_share_diag=float(ident[~off].mean()),
               identified_agree_with_independence=int(agree[off].sum()),
               identified_off=int(ident[off].sum()),
               L=L.tolist(), U=U.tolist(), indep=I.tolist(), base=base.tolist())
    (OUT / f"pilot_E1_{name}.json").write_text(json.dumps(res, indent=1))
    print(f"== {name}: pairs={n} unique-coupling share={nuniq/n:.2f} "
          f"identified off-diag signs={ident[off].sum()}/42 diag={ident[~off].sum()}/7")
    for i in range(K):
        for j in range(K):
            if i != j and ident[i, j]:
                s = "+" if L[i, j] > base[i, j] else "-"
                print(f"   {EMO[i]:>8s}->{EMO[j]:<8s} {s}  lift range [{np.log2(max(L[i,j],1e-12)/base[i,j]):+.2f}, {np.log2(U[i,j]/base[i,j]):+.2f}] indep {np.log2(I[i,j]/base[i,j]):+.2f}")


if __name__ == "__main__":
    for nm in sys.argv[1:]:
        run(nm)
