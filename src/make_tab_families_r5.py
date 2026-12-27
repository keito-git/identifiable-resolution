"""Table of corrected coupling families (results/r5_tilt_fit.json) -> sections/tab_families_r5.tex"""
import json
from pathlib import Path
R = Path(__file__).resolve().parent.parent
d = json.load(open(R / "results/r5_tilt_fit.json"))
doms = [k for k in ["IEMOCAP", "Dreem", "Neonatal 10s", "Neonatal 30s"] if k in d]
rows = [("independence", "Independence", "0"), ("tilt_fixed_3", r"Persistence tilt, $\lambda = 3$", "0"),
        ("tilt_fixed_5", r"Persistence tilt, $\lambda = 5$", "0"), ("max_persistence", "Maximal persistence", "0"),
        ("tilt_single_frobgrid", "Persistence tilt, grid", "1"), ("tilt_single_moment", "Persistence tilt, I-projection", "1"),
        ("tilt_diag_moment", "Category-specific tilt, I-projection", "$K$"), ("tilt_full_moment", "Full tilt, I-projection", "$(K-1)^2$")]
names = {"IEMOCAP": "IEMOCAP, 7 categories", "Dreem": "Dreem, 5 stages", "Neonatal 10s": "Neonatal, 10 s", "Neonatal 30s": "Neonatal, 30 s"}
L = [r"\begin{table}[t]", r"\caption{Test errors of coupling families for the aggregated table (Agg.) and for single pairs (Pair).}\label{tab:families}",
     r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{ll" + "cc" * len(doms) + "}", r"\toprule",
     " & & " + " & ".join(r"\multicolumn{2}{c}{%s}" % names[k] for k in doms) + r" \\",
     "".join(r"\cmidrule(lr){%d-%d}" % (3 + 2 * i, 4 + 2 * i) for i in range(len(doms))),
     "Coupling & Parameters & " + " & ".join(["Agg. & Pair"] * len(doms)) + r" \\", r"\midrule"]
for key, lab, par in rows:
    cells = []
    for k in doms:
        m = d[k]["mean"][key]
        cells += ["%.4f" % m["frob"], "%.4f" % m["pair_frob"]]
    L.append(f"{lab} & {par} & " + " & ".join(cells) + r" \\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(R / "results/tab_families_r5_table.tex").write_text("\n".join(L) + "\n")
for k in doms:
    print(k, {key: (round(d[k]["mean"][key]["frob"], 5), round(d[k]["mean"][key]["pair_frob"], 5), round(d[k]["mean"][key]["P"], 5)) for key, _, _ in rows})
