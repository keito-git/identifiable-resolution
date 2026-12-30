"""Build the LaTeX table of the simulation study from results/r6_simulation*.json."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "tab_simulation.tex"

rows = []
for fn in ("r6_simulation.json", "r6_simulation_switchweak.json", "r6_simulation_switch.json"):
    for s in json.loads((RES / fn).read_text())["settings"]:
        rows.append(s)
order = {"null": 0, "structured": 1, "switching_weak": 2, "switching": 3}
label = {"null": "No order structure", "structured": "Persistence and $1 \\to 2$",
         "switching_weak": "Weak switching", "switching": "Strong switching"}
rows.sort(key=lambda s: (order[s["scenario"]], s["alpha"], s["N"]))


def wrong(d, sc):
    return d["n_false"] if sc == "null" else d["n_wrong_sign"] + d["n_spurious"]


lines = [r"\begin{tabular}{llrrrrrrr}", r"\toprule",
         r" & & & \multicolumn{3}{c}{Pooled baseline} & \multicolumn{3}{c}{Order-free baseline} \\",
         r"\cmidrule(lr){4-6}\cmidrule(lr){7-9}",
         r"Scenario & $\alpha$ & $N$ & Guaranteed & Wrong & Recall & Guaranteed & Wrong & Recall \\", r"\midrule"]
prev = None
for s in rows:
    sc = s["scenario"]
    p, o = s["summary"]["base_pool"], s["summary"]["base_ord"]
    if prev is not None and prev != sc:
        lines.append(r"\midrule")
    name = label[sc] if prev != sc else ""
    prev = sc
    rec = (lambda d: "--" if sc == "null" else f"{d['recall']:.2f}")
    lines.append(f"{name} & {s['alpha']:g} & {s['N']} & {p['n_guar']:.1f} & {wrong(p, sc):.1f} & {rec(p)} & "
                 f"{o['n_guar']:.1f} & {wrong(o, sc):.1f} & {rec(o)} \\\\")
lines += [r"\bottomrule", r"\end{tabular}"]
out.write_text("\n".join(lines) + "\n")
print("\n".join(lines))
