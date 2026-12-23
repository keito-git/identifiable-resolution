"""Result figures for paper E, version 2 (figures4papers style, Times New Roman).

All values are read from the result JSON files in ../results.
Usage: python3 make_figs_paperE_v2.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
TEXTW = 6.48  # text width of the CAS single-column template in inches

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 9.5, "axes.labelsize": 9.5, "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5, "legend.fontsize": 8.5, "axes.linewidth": 1.2, "xtick.major.width": 1.2,
    "ytick.major.width": 1.2, "xtick.major.size": 4, "ytick.major.size": 4,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "legend.frameon": False,
})

# Okabe-Ito colour-blind safe palette, one fixed colour per data set
DS = [("emotionlines", "EmotionLines", "#0072B2", "o", "-"),
      ("iemocap_script", "IEMOCAP scripted", "#E69F00", "s", "--"),
      ("iemocap_impro", "IEMOCAP improvised", "#009E73", "^", "-."),
      ("dailydialog_llm", "DailyDialog-LLM", "#CC79A7", "D", ":"),
      ("m3ed", "M3ED", "#D55E00", "v", (0, (5, 1)))]
DREEM = ("dreem", "Dreem sleep stages", "#56B4E9", "P", (0, (3, 1, 1, 1)))


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def tradeoff():
    d_all = json.load(open(RES / "pilot_E_R3_tradeoff_exact.json"))
    fig, ax = plt.subplots(figsize=(4.9, 2.7))
    for key, lab, c, mk, ls in DS:
        d = d_all[key]
        ms = sorted(int(m) for m in d if int(m) >= 2)
        ax.plot(ms, [100 * d[str(m)] for m in ms], marker=mk, color=c, ls=ls, label=lab, lw=1.6, ms=5,
                mec="white", mew=0.6)
    ax.set_xlabel("Number of groups $m$")
    ax.set_ylabel("Largest share of guaranteed cells (%)")
    ax.set_xticks(range(2, 8)); ax.set_ylim(0, 105)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), handlelength=2.6)
    save(fig, "fig_tradeoff")


def eps_resolution(refs):
    fig, ax = plt.subplots(figsize=(4.9, 2.7))
    series = DS + [DREEM]
    for k, (key, lab, c, mk, ls) in enumerate(series):
        f = RES / (f"pilot_E_R_eps_resolution_{key}.json" if key != "dreem" else "pilot_E_R_dreem_resolution.json")
        d = json.load(open(f))
        eps = np.array(d["eps"]); m = np.array(d["m_star_eps"])
        ax.step(eps, m + (k - 2.5) * 0.06, where="post", color=c, lw=1.6, ls=ls, label=lab)
    for v, lab in refs:
        ax.axvline(v, color="0.45", ls=(0, (1, 2)), lw=1.0)
        left = "IEMOCAP" in lab
        ax.text(v * (0.9 if left else 1.1), 7.6, lab, fontsize=7.5, color="0.25", va="center",
                ha="right" if left else "left")
    ax.set_xscale("log"); ax.set_xlim(1e-6, 1)
    ax.set_xlabel(r"Allowed dependence $\epsilon$ (nats per pair)")
    ax.set_ylabel(r"Resolution $m^{*}(\epsilon)$")
    ax.set_yticks(range(1, 8)); ax.set_ylim(0.7, 8.4)
    ax.spines["left"].set_bounds(1, 7)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.45), handlelength=2.6)
    save(fig, "fig_eps_resolution")


def persistence():
    p = json.load(open(RES / "pilot_iemocapE_prereg_s2to5.json"))
    s = json.load(open(RES / "pilot_E_sleep.json"))["persistence"]
    n = json.load(open(RES / "pilot_E_neonatal.json"))
    rows = [("IEMOCAP improvised", p["impro"]["point"]["P_lo"], p["impro"]["point"]["P_hi"],
             p["impro"]["point"]["P_obs"], p["impro"]["point"]["P_ind"]),
            ("IEMOCAP scripted", p["script"]["point"]["P_lo"], p["script"]["point"]["P_hi"],
             p["script"]["point"]["P_obs"], p["script"]["point"]["P_ind"]),
            ("Dreem sleep stages", s["lo"], s["hi"], s["same"], s["ind"])]
    for k in ("1", "10", "30"):
        rows.append((f"Neonatal seizures, {k} s", n[k]["Plo"], n[k]["Phi"], n[k]["same"], n[k]["ind"]))
    fig, ax = plt.subplots(figsize=(4.9, 2.6))
    y = np.arange(len(rows))[::-1]
    for yi, (lab, lo, hi, same, ind) in zip(y, rows):
        ax.plot([lo, hi], [yi, yi], color="0.78", lw=7, solid_capstyle="butt", zorder=1)
        ax.plot([ind], [yi], marker="s", ms=6.5, mfc="white", mec="#D55E00", mew=1.6, ls="none", zorder=3)
        ax.plot([same], [yi], marker="o", ms=6.5, color="#0072B2", ls="none", zorder=4)
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlabel("Mean self-transition probability $P$")
    ax.set_xlim(0.15, 1.02)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color="0.78", lw=7, label=r"Interval $[\underline{P}, \overline{P}]$"),
               Line2D([], [], marker="o", color="#0072B2", ls="none", ms=6.5, label="Same-annotator coupling"),
               Line2D([], [], marker="s", mfc="white", mec="#D55E00", mew=1.6, ls="none", ms=6.5,
                      label="Independence coupling")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.4, -0.2), ncol=3, handlelength=1.6,
              columnspacing=1.2)
    save(fig, "fig_persistence")
    return rows


def transfer():
    d = json.load(open(RES / "pilot_E_lambda_unified_grid20.json"))
    targets = [("IEMOCAP", "IEMOCAP"), ("Dreem", "Dreem"), ("Neonatal 10s", "Neonatal\n10 s"),
               ("Neonatal 30s", "Neonatal\n30 s")]
    keys = [("independence", "Independence", "0.72", None),
            ("learned", "Learned in domain", "#0072B2", None),
            ("from IEMOCAP", "Transferred from IEMOCAP", "#009E73", "///"),
            ("from Dreem", "Transferred from Dreem", "#E69F00", "\\\\\\"),
            ("from Neonatal 30s", "Transferred from neonatal, 30 s", "#CC79A7", "...")]
    fig, axes = plt.subplots(1, 2, figsize=(TEXTW, 2.6))
    out = {}
    width = 0.19
    for ax, metric, ylab in ((axes[0], "frob", "Frobenius error of the table"),
                             (axes[1], "P", "Absolute error of $P$")):
        seen = set()
        for i, (dom, _) in enumerate(targets):
            avail = [k for k in keys if any(k[0] in sp for sp in d[dom]["splits"])]
            for j, (key, lab, c, hatch) in enumerate(avail):
                vals = [sp[key][metric] for sp in d[dom]["splits"] if key in sp]
                x = i + (j - (len(avail) - 1) / 2) * width
                ax.bar(x, np.mean(vals), width=width, color=c, edgecolor="black", linewidth=0.7, hatch=hatch,
                       label=None if key in seen else lab, zorder=2)
                ax.plot([x] * len(vals), vals, "o", ms=2.6, mfc="white", mec="black", mew=0.7, zorder=3)
                seen.add(key)
                out[(dom, key, metric)] = (float(np.mean(vals)), min(vals), max(vals))
        ax.set_yscale("log"); ax.set_ylim(5e-6, 0.3)
        ax.set_xticks(range(len(targets))); ax.set_xticklabels([t[1] for t in targets])
        ax.set_ylabel(ylab)
    axes[0].set_title("(a) Aggregated transition table", fontsize=9.5)
    axes[1].set_title("(b) Mean self-transition probability", fontsize=9.5)
    order = [k[1] for k in keys]
    h, l = axes[0].get_legend_handles_labels()
    hl = sorted(zip(h, l), key=lambda z: order.index(z[1]))
    fig.legend([z[0] for z in hl], [z[1] for z in hl], loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=3,
               handlelength=1.8, columnspacing=1.2)
    fig.tight_layout(w_pad=2.0)
    save(fig, "fig_transfer")
    return out


if __name__ == "__main__":
    tradeoff()
    eps_resolution([(0.020, "IEMOCAP, beyond chance"), (0.089, "Dreem, beyond chance")])
    rows = persistence()
    out = transfer()
    for r in rows:
        print(r[0], [round(v, 3) for v in r[1:]])
    for k, v in sorted(out.items()):
        print(k, [round(x, 4) for x in v])
