"""Paper E, third domain: Helsinki neonatal EEG seizure annotations
(Stevenson et al., zenodo 4940267, CC BY 4.0; 79 neonates, 3 experts A/B/C,
per-second binary seizure labels; only the annotation CSVs are used).
Labels are subsampled every STEP seconds (1, 10, 30) to form sequences.
Same quantities as pilot_E_sleep.py for K = 2 (no partition step):
identity check, same-annotator MI, persistence interval and position,
independence error, persistence-tilted coupling with lambda learned on half
of the neonates (tested on the other half), and transferred from IEMOCAP
(2.6) and Dreem (DOD-H 4.4 / DOD-O 3.9)."""
import csv
import json
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from pilot_E_dependence import sinkhorn, kl  # noqa: E402

D = Path(__file__).resolve().parent.parent / "data_helsinki_neonatal_raw"
K = 2


def load():
    cols = []
    for x in ("A_fixed", "B", "C"):
        rows = list(csv.reader(open(D / f"annotations_2017_{x}.csv")))[1:]
        n = len(rows[0])
        M = np.full((len(rows), n), np.nan)
        for t, r in enumerate(rows):
            for j, v in enumerate(r[:n]):
                if v.strip() != "":
                    M[t, j] = float(v)
        cols.append(M)
    return np.stack(cols)  # [3, T, neonates]


def run(step, A):
    rng = np.random.default_rng(20261223)
    recs = []
    for j in range(A.shape[2]):
        x = A[:, ::step, j]
        ok = ~np.isnan(x).any(0)
        x = x[:, ok]
        V = np.stack([1 - x, x], -1)  # [3, T, 2]
        recs.append(V)
    a, b, S, rec = [], [], [], []
    for j, V in enumerate(recs):
        a.append(V[:, :-1].mean(0)); b.append(V[:, 1:].mean(0))
        S.append(np.einsum("etk,etl->tkl", V[:, :-1], V[:, 1:]) / 3); rec += [j] * (V.shape[1] - 1)
    a, b, S, rec = map(np.concatenate, (a, b, S)), None, None, None
    return recs


def main():
    A = load()
    out = {}
    for step in (1, 10, 30):
        a_, b_, S_, rec_ = [], [], [], []
        for j in range(A.shape[2]):
            x = A[:, ::step, j]
            x = x[:, ~np.isnan(x).any(0)]
            if x.shape[1] < 2:
                continue
            V = np.stack([1 - x, x], -1)
            a_.append(V[:, :-1].mean(0)); b_.append(V[:, 1:].mean(0))
            S_.append(np.einsum("etk,etl->tkl", V[:, :-1], V[:, 1:]) / 3); rec_.append(np.full(V.shape[1] - 1, j))
        a, b, S, rec = (np.concatenate(z) for z in (a_, b_, S_, rec_))
        I = a[:, :, None] * b[:, None, :]
        dis = ~((a.max(1) > 0.999) & (b.max(1) > 0.999))  # pairs where the coupling is not unique
        mu = a.mean(0); w = 1 / (K * mu)
        P = lambda M: (np.diag(M) * w).sum()
        Phi = (np.minimum(a, b) * w).sum(1).mean()
        # K = 2: min diagonal coupling is closed form: X00 = max(0, a0+b0-1), X11 = max(0, a1+b1-1)
        Plo = (np.maximum(0, a + b - 1) * w).sum(1).mean()
        Ps, Pi = P(S.mean(0)), P(I.mean(0))
        mi = kl(S[dis], a[dis], b[dis]).mean() if dis.any() else 0.0
        print(f"== step {step}s: pairs={len(a)} neonates={len(a_)} seizure share={mu[1]:.3f} pairs with disagreement={dis.mean():.3f}")
        print(f"   persistence interval [{Plo:.3f},{Phi:.3f}] width={Phi-Plo:.4f} same-annotator={Ps:.4f} independence={Pi:.4f} |ind-obs|={abs(Pi-Ps):.4f} position={(Ps-Plo)/(Phi-Plo):.2f}")
        print(f"   same-annotator MI over pairs with disagreement={mi:.4f} nats (all pairs: {kl(S,a,b).mean():.4f})")
        lams = np.round(np.arange(0, 12.01, 0.1), 2)
        Xl = {l: sinkhorn(a, b, np.exp(l * np.eye(K))) for l in lams}
        neo = np.unique(rec); rng = np.random.default_rng(1); half = set(rng.permutation(neo)[: len(neo) // 2])
        tr = np.array([r in half for r in rec]); te = ~tr
        res = {}
        for lab, sel_tr, sel_te in (("half1->half2", tr, te), ("half2->half1", te, tr)):
            lh = lams[int(np.argmin([abs(P(Xl[l][sel_tr].mean(0)) - P(S[sel_tr].mean(0))) for l in lams]))]
            line = f"   {lab}: "
            for nm, lam in (("independence", 0.0), (f"learned({lh})", lh), ("IEMOCAP 2.6", 2.6), ("Dreem 4.4", 4.4)):
                e = abs(P(Xl[lam][sel_te].mean(0)) - P(S[sel_te].mean(0)))
                res[f"{lab}:{nm}"] = e
                line += f"{nm} pers.err={e:.4f}  "
            print(line)
        out[step] = dict(Plo=Plo, Phi=Phi, same=Ps, ind=Pi, mi=mi, tilt=res)
    Path(__file__).resolve().parent.parent.joinpath("results", "pilot_E_neonatal.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
