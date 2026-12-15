# -*- coding: utf-8 -*-
"""Figure 2 of the paper: distribution of per-lexeme MT rates (n >= 5), one panel.

Made 14 Dec 2026 to replace the two-panel Figure 2 drawn in
`qatol_spelling_MT_exploratory.ipynb` cell 19. Panel a and panel b had the same
bars (b only split them by part of speech), so the new figure is b's stacked
noun/adjective histogram with a's dashed reference line drawn over it.

The dashed line is the distribution expected if every lexeme had the corpus mean
rate: for each lexeme, 400 binomial draws at its own n and p = corpus mean
(seed 7, as in the notebook), scaled to the number of lexemes. It is a visual
reference, not a test (step 4 calls this null a straw man; step 3b shows the
U-shape sits at the edge of a beta-binomial null).
Output: results/figures/paper_fig_lexeme_hist.png. No title: the caption carries it.
"""
import os
import re

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PLENE, ADJ, INK = "#1f6f8b", "#e0a458", "#33383d"
mpl.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.edgecolor": "#ababab", "axes.linewidth": 0.8,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.7,
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 10, "axes.labelsize": 10.5, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
    "legend.frameon": False,
})

ROW = re.compile(r"^(\S+/)\s+\S+\s+\S+\s+(subs|adjv)\s")
with open(os.path.join(ROOT, "results", "qatol_xaxox_lexemes_bhsa.txt"), encoding="utf-8") as f:
    lexset = {m.group(1) for m in map(ROW.match, f) if m}
assert len(lexset) == 101

raw = pd.read_csv(os.path.join(ROOT, "nouns_adjectives_incl_no_variation.csv"), sep="\t",
                  dtype=str, keep_default_na=False, low_memory=False)
d = raw[(raw.scroll == "MT") & (raw.type == "last") & raw.lex.isin(lexset)].copy()
d["plene"] = d.has_vowel_letter.astype(int)
assert len(d) == 4288 and d.lex.nunique() == 100
mean = d.plene.mean()

p5 = d.groupby(["lex", "sp"]).plene.agg(n="size", rate="mean").reset_index()
p5 = p5[p5.n >= 5]
assert len(p5) == 58 and p5.lex.is_unique
nouns, adjs = p5[p5.sp == "subs"], p5[p5.sp == "adjv"]
mid = ((p5.rate > 0.2) & (p5.rate < 0.8)).sum()
print(f"lexemes {len(p5)}: nouns {len(nouns)} (>=0.8: {(nouns.rate >= .8).sum()}), "
      f"adjectives {len(adjs)} (<=0.2: {(adjs.rate <= .2).sum()}); 0.2-0.8: {mid}; mean {mean:.3f}")

rng = np.random.default_rng(7)
null = np.concatenate([rng.binomial(nn, mean, 400) / nn for nn in p5.n])
bins = np.linspace(0, 1, 11)

fig, ax = plt.subplots(figsize=(6.8, 4.0))
ax.hist([nouns.rate, adjs.rate], bins=bins, stacked=True, color=[PLENE, ADJ],
        edgecolor="white", label=["noun", "adjective"])
ax.hist(null, bins=bins, weights=np.full(len(null), len(p5) / len(null)),
        histtype="step", color=INK, lw=1.6, ls="--",
        label="expected if every lexeme had\nthe corpus mean rate")
ax.set_xlabel("rate of full spelling (lexemes with 5 or more tokens)")
ax.set_ylabel("number of lexemes")
ax.set_xticks(bins[::2])
ax.legend(loc="upper left", fontsize=9)
ax.grid(axis="x", visible=False)
plt.tight_layout()
out = os.path.join(ROOT, "results", "figures", "paper_fig_lexeme_hist.png")
fig.savefig(out, dpi=300, bbox_inches="tight")
print("wrote", out)
