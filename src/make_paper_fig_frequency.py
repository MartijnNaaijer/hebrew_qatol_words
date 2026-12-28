# -*- coding: utf-8 -*-
"""Figure 3 of the paper: lexeme frequency against rate of full spelling, MT (n >= 5).

Made 28 Dec 2026. Same data, statistics and look as `qatol_spelling_MT_exploratory.ipynb`
cell 37; only the label positions differ (kabod and shalom overlapped, shalosh ran out
of the axes). Asserts that no label touches another label or a point.
Output: results/figures/paper_fig_frequency.png. No title: the caption carries it.
"""
import os

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from qatol_set import ROOT, qatol_lexemes

PLENE, DEFEC, INK = "#1f6f8b", "#c0553f", "#33383d"
CMAP = mpl.colors.LinearSegmentedColormap.from_list("pd", [DEFEC, "#f0ebe4", PLENE])
mpl.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "axes.edgecolor": "#ababab",
    "axes.linewidth": 0.8, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.7,
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 10, "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9,
})
# label, offset in points, horizontal alignment
LABELS = {"GDWL/": ("gādôl", 6, 6, "left"), "QVN/": ("qāṭōn", 6, 6, "left"), "CLC/": ("šālōš", 0, 9, "center"),
          "MQWM/": ("māqôm", 6, 6, "left"), "<WN/": ("ʿāwōn", -4, 9, "center"), ">DWN/": ("ʾādôn", -4, 9, "center"),
          "CLWM/": ("šālôm", 4, 9, "center"), "KBWD/": ("kābôd", 0, -16, "center")}

raw = pd.read_csv(os.path.join(ROOT, "nouns_adjectives_incl_no_variation.csv"), sep="\t",
                  dtype=str, keep_default_na=False, low_memory=False)
d = raw[(raw.scroll == "MT") & (raw.type == "last") & raw.lex.isin(qatol_lexemes())]
assert len(d) == 4288
q = d.assign(plene=d.has_vowel_letter.astype(int)).groupby("lex").plene.agg(n="size", rate="mean")
q = q[q.n >= 5].copy(); q["logn"] = np.log10(q.n)
rho, prho = stats.spearmanr(q.logn, q.rate); r_, pr_ = stats.pearsonr(q.logn, q.rate)
assert len(q) == 58 and (round(rho, 2), round(prho, 3), round(r_, 2), round(pr_, 3)) == (-0.18, 0.181, -0.04, 0.768)

fig, ax = plt.subplots(figsize=(8.6, 8.6 * 3309620 / 5731510))   # the ratio it has in the paper
ax.scatter(q.logn, q.rate, s=34, c=q.rate, cmap=CMAP, vmin=0, vmax=1, edgecolor=INK, lw=.6, zorder=3)
xs = np.linspace(q.logn.min(), q.logn.max(), 50)
ax.plot(xs, np.polyval(np.polyfit(q.logn, q.rate, 1), xs), color=INK, lw=1.6, ls="--", zorder=2)
texts = [ax.annotate(t, (q.logn[k], q.rate[k]), xytext=(dx, dy), textcoords="offset points", ha=ha, fontsize=9,
                     fontweight="bold", color=PLENE if q.rate[k] > .5 else DEFEC) for k, (t, dx, dy, ha) in LABELS.items()]
ax.set_xlabel("log₁₀ MT token frequency of the lexeme"); ax.set_ylabel("plene rate")
ax.set_ylim(-.05, 1.05); ax.set_xlim(0.6, 2.9)
texts.append(ax.text(.44, .22, f"Spearman ρ = {rho:.2f} (p = {prho:.3f})\nPearson r = {r_:.2f} (p = {pr_:.3f})",
                     transform=ax.transAxes, fontsize=9.5, color=INK, bbox=dict(boxstyle="round,pad=0.4", fc="#f5f2ee", ec="#d9d2c8")))
plt.tight_layout(); fig.canvas.draw()
box = [t.get_window_extent() for t in texts]; pts = ax.transData.transform(q[["logn", "rate"]].values); rad = 3.4 * fig.dpi / 72
for i, b in enumerate(box):
    assert ax.bbox.x0 <= b.x0 and b.x1 <= fig.bbox.x1, texts[i].get_text()
    assert not any(b.overlaps(c) for c in box[i + 1:]), texts[i].get_text()
    assert not any(b.x0 - rad < x < b.x1 + rad and b.y0 - rad < y < b.y1 + rad for x, y in pts), texts[i].get_text()
out = os.path.join(ROOT, "results", "figures", "paper_fig_frequency.png")
fig.savefig(out, dpi=300); print("wrote", out)
