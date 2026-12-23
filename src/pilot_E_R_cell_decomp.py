"""Paper E revision: cell-level decomposition of Proposition 2 (S vs D) for the
7 original categories. S = mean(a_i b_j) - mu_i nu_j (association under the
independence coupling); D- = mean(a b - max(0,a+b-1)); D+ = mean(min(a,b) - a b).
Reports guaranteed positive/negative counts (off-diagonal and diagonal), mean
interval width, and median |S|/D for unguaranteed off-diagonal cells.
Output results/pilot_E_R_cell_decomp.json."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from pilot_E_dependence import pairs_text
from pilot_E_R_dependence import build_iemocap

OUT = Path(__file__).resolve().parent.parent / "results" / "pilot_E_R_cell_decomp.json"


def decomp(a, b):
    mu, nu = a.mean(0), b.mean(0); base = np.outer(mu, nu)
    ind = (a[:, :, None] * b[:, None, :]).mean(0)
    lo = np.maximum(0, a[:, :, None] + b[:, None, :] - 1).mean(0)
    hi = np.minimum(a[:, :, None], b[:, None, :]).mean(0)
    S = ind - base; Dm = ind - lo; Dp = hi - ind
    pos = S > Dm + 1e-12; neg = -S > Dp + 1e-12
    off = ~np.eye(len(mu), dtype=bool); dia = np.eye(len(mu), dtype=bool)
    ung = off & ~pos & ~neg
    ratio = np.where(S >= 0, S / np.maximum(Dm, 1e-15), -S / np.maximum(Dp, 1e-15))
    return dict(off_pos=int((pos & off).sum()), off_neg=int((neg & off).sum()),
                diag_pos=int((pos & dia).sum()), diag_neg=int((neg & dia).sum()),
                mean_width_off=float((hi - lo)[off].mean()), mean_abs_S_off=float(np.abs(S)[off].mean()),
                median_ratio_unguaranteed=float(np.median(ratio[ung])) if ung.any() else None,
                n_unguaranteed_off=int(ung.sum()))


def main():
    res = {}
    for c in ["emotionlines", "m3ed", "dailydialog_llm"]:
        res[c] = decomp(*pairs_text(c)); print(c, res[c], flush=True)
    OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
