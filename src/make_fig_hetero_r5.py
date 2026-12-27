"""Figure: guaranteed aggregated transitions under pooled vs order-free baseline, real vs permuted data.
Reads results/r5_blocks_<name>.json."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "pdf.fonttype": 42, "font.size": 9})
R = Path(__file__).resolve().parent.parent / "results"
OUT = Path(__file__).resolve().parent.parent / "figures"
sets = [("emotionlines", "EmotionLines"), ("m3ed_turnbound", "M3ED"), ("iemocap_impro_7", "IEMOCAP\nimprovised"),
        ("iemocap_script_7", "IEMOCAP\nscripted"), ("dreem", "Dreem\nsleep stages")]
vals = {k: [] for k in ("pr", "pp", "or", "op")}
for nm, _ in sets:
    r = json.load(open(R / f"r5_blocks_{nm}.json"))
    vals["pr"].append(r["real"]["base_pool"]["agg_blocks_guaranteed"])
    vals["pp"].append(r["null_within_order_permuted"]["base_pool"]["agg_guar"]["mean"])
    vals["or"].append(r["real"]["base_perm"]["agg_blocks_guaranteed"])
    vals["op"].append(r["null_within_order_permuted"]["base_perm"]["agg_guar"]["mean"])
x = np.arange(len(sets)); w = 0.2
fig, ax = plt.subplots(figsize=(5.6, 2.3))
spec = [("pr", "Pooled, real", "#4C72B0", None), ("pp", "Pooled, permuted", "#4C72B0", "///"),
        ("or", "Order-free, real", "#DD8452", None), ("op", "Order-free, permuted", "#DD8452", "///")]
for i, (k, lab, c, h) in enumerate(spec):
    v = np.array(vals[k], float)
    ax.bar(x + (i - 1.5) * w, np.where(v > 0, v, np.nan), w, label=lab, color=c if h is None else "white", edgecolor=c, hatch=h, linewidth=0.8)
    for xi, vi in zip(x + (i - 1.5) * w, v):
        if vi == 0:
            ax.text(xi, 0.6, "0", ha="center", va="bottom", fontsize=8, color=c)
ax.set_yscale("log"); ax.set_ylim(0.5, 5000)
ax.set_xticks(x); ax.set_xticklabels([s[1] for s in sets])
ax.set_ylabel("Guaranteed aggregated\ntransitions")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.25), fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "fig_hetero_r5.pdf", bbox_inches="tight"); fig.savefig(OUT / "fig_hetero_r5.png", dpi=200, bbox_inches="tight")
