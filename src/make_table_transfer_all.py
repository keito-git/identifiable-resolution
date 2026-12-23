"""Appendix table: mean test errors of all source-to-test transfers of the persistence tilt (grid up to 20)."""
import json
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parent.parent / "results"
d = json.load(open(R / "pilot_E_lambda_unified_grid20.json"))
OUT = Path(__file__).resolve().parent.parent / "figures" / "tab_transfer_all.tex"
OUT.parent.mkdir(exist_ok=True)
lines, ncomb, nbetter = [], 0, 0
for test, v in d.items():
    keys = [k for k in v["splits"][0] if k not in ("split", "lambda_hat")]
    mean = {k: {e: np.mean([s[k][e] for s in v["splits"]]) for e in ("frob", "diag", "P")} for k in keys}
    first = True
    for k in keys:
        name = {"independence": "Independence", "learned": "Learned in domain"}.get(k, k.replace("from ", "From ").replace("Neonatal ", "neonatal, ").replace("1s", "1 s").replace("0s", "0 s"))
        if k.startswith("from"):
            ncomb += 1; nbetter += all(mean[k][e] < mean["independence"][e] for e in mean[k])
        t = test.replace("Neonatal ", "Neonatal, ").replace("1s", "1 s").replace("0s", "0 s") if first else ""
        lines.append(f"{t} & {name} & {mean[k]['frob']:.4f} & {mean[k]['diag']:.4f} & {mean[k]['P']:.4f} \\\\")
        first = False
    lines.append("\\midrule")
lines = lines[:-1]
body = "\n".join(lines)
OUT.write_text(r"""\begin{table}[!htb]
\caption{Mean test errors of all transfers of the persistence tilt between domains.}\label{tab:transfer_all}
\centering
\footnotesize
\begin{tabular}{llccc}
\toprule
Test domain & Coupling & Frobenius error & Diagonal mass error & $P$ error \\
\midrule
""" + body + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
print("combinations", ncomb, "all three errors reduced", nbetter)
