"""Result figures for paper E (figures4papers style, Times New Roman)."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "論文E_原稿" / "figures"
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42})
DS = [("emotionlines", "EmotionLines", "#4C72B0", "o"), ("iemocap_script", "IEMOCAP scripted", "#DD8452", "s"),
      ("iemocap_impro", "IEMOCAP improvised", "#55A868", "^"), ("dailydialog_llm", "DailyDialog-LLM", "#C44E52", "D"),
      ("m3ed", "M3ED", "#8172B3", "v")]


def tradeoff():
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    for key, lab, c, mk in DS:
        d = json.load(open(ROOT / "results" / "pilot_E_R3_tradeoff_exact.json"))[key]
        ms = [int(m) for m in d if int(m) >= 2]
        ax.plot(ms, [d[str(m)] for m in ms], marker=mk, color=c, label=lab, lw=1.4, ms=5)
    ax.axhline(1.0, color="0.5", lw=0.8, ls="--")
    ax.set_xlabel("Number of groups $m$"); ax.set_ylabel("Best share of guaranteed cells")
    ax.set_xticks(range(2, 8)); ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"fig_tradeoff.{ext}", dpi=300)


def eps_resolution(excess_mi=None):
    """m*(eps): exact resolution under a bound eps on the mean mutual information of adjacent labels."""
    import numpy as np
    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    series = DS + [("dreem", "Dreem sleep stages", "#937860", "P")]
    for k, (key, lab, c, mk) in enumerate(series):
        f = ROOT / "results" / (f"pilot_E_R_eps_resolution_{key}.json" if key != "dreem" else "pilot_E_R_dreem_resolution.json")
        if not f.exists():
            continue
        d = json.load(open(f)); eps = np.array(d["eps"]); m = np.array(d["m_star_eps"])
        ls = ["-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1))][k]
        ax.step(eps, m + (k - 2.5) * 0.05, where="post", color=c, lw=1.6, ls=ls, label=lab)
    if excess_mi:
        for v, lab in excess_mi:
            ax.axvline(v, color="0.6", ls=(0, (1, 2)), lw=0.9)
            ax.text(v * 1.08, 6.6, lab, fontsize=7, color="0.3", rotation=90, va="top")
    ax.set_xscale("log"); ax.set_xlim(1e-6, 1)
    ax.set_xlabel(r"Allowed dependence $\epsilon$ (nats per pair)"); ax.set_ylabel(r"Resolution $m^{*}(\epsilon)$")
    ax.set_yticks(range(1, 8)); ax.legend(frameon=False, fontsize=7, loc="lower left")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"fig_eps_resolution.{ext}", dpi=300)


if __name__ == "__main__":
    import sys
    tradeoff()
    if len(sys.argv) > 1:
        eps_resolution([(float(x.split(":")[0]), x.split(":")[1]) for x in sys.argv[1:]])
    else:
        eps_resolution()
