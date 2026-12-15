# -*- coding: utf-8 -*-
"""Figure 1 of the paper: MT rate of full spelling per a-o (qatol) lexeme, n >= 5.

Redrawn 14 Dec 2026 from `qatol_spelling_MT_exploratory.ipynb` cell 17, with the
same data, order, intervals and colours, but **without the gādôl / qāṭōn
highlighting** (bold coloured tick labels and in-plot names). That pair was the
abstract's early example and was dropped after step 3; the paper does not discuss
it. No title in the image: the caption carries it.

Bars: 95% Wilson score intervals per lexeme (tokens treated as independent).
Dot size grows with log10 token count; dot colour encodes the rate.
Output: results/figures/paper_fig_lexeme_rates.png
"""
import os
import re

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

PLENE, DEFEC, INK = "#1f6f8b", "#c0553f", "#33383d"
CMAP = mpl.colors.LinearSegmentedColormap.from_list("pd", [DEFEC, "#f0ebe4", PLENE])
mpl.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.edgecolor": "#ababab", "axes.linewidth": 0.8,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.7,
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 10, "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9,
})

CONS = {">": "ʾ", "B": "b", "G": "g", "D": "d", "H": "h", "W": "w", "Z": "z",
        "X": "ḥ", "V": "ṭ", "J": "y", "K": "k", "L": "l", "M": "m",
        "N": "n", "S": "s", "<": "ʿ", "P": "p", "Y": "ṣ", "Q": "q",
        "R": "r", "C": "š", "F": "ś", "T": "t"}


def translit(voc):
    """ETCBC pointed transliteration -> scholarly transcription (as the notebook)."""
    out, i = [], 0
    while i < len(voc):
        ch = voc[i]
        if ch in CONS:
            out.append(CONS[ch]); i += 1
            if i < len(voc) and voc[i] == ".":
                i += 1
        elif ch == "@":
            out.append("ā"); i += 1
        elif ch == "O":
            if i + 1 < len(voc) and voc[i + 1] == "W":
                out.append("ô"); i += 2
            else:
                out.append("ō"); i += 1
        else:
            i += 1
    return "".join(out)


def wilson(k, n, z=1.96):
    k, n = np.asarray(k, float), np.asarray(n, float)
    p = k / n
    den = 1 + z**2 / n
    ctr = (p + z**2 / (2 * n)) / den
    hw = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return ctr - hw, ctr + hw


# lexeme set and vocalised forms, from the BHSA query output (first table only)
ROW = re.compile(r"^(\S+/)\s+(\S+)\s+\S+\s+(subs|adjv)\s+(plene|defective)\s+\d+")
voc = {}
with open(os.path.join(ROOT, "results", "qatol_xaxox_lexemes_bhsa.txt"), encoding="utf-8") as f:
    for line in f:
        m = ROW.match(line)
        if m:
            voc.setdefault(m.group(1), m.group(2))
assert len(voc) == 101, len(voc)

raw = pd.read_csv(os.path.join(ROOT, "nouns_adjectives_incl_no_variation.csv"), sep="\t",
                  dtype=str, keep_default_na=False, low_memory=False)
d = raw[(raw.scroll == "MT") & (raw.type == "last") & raw.lex.isin(voc)].copy()
d["plene"] = d.has_vowel_letter.astype(int)
assert len(d) == 4288 and d.lex.nunique() == 100, (len(d), d.lex.nunique())
mean = d.plene.mean()
assert round(mean, 3) == 0.610, mean

p = d.groupby("lex").plene.agg(n="size", k="sum", rate="mean")
p = p[p.n >= 5].copy()
p["translit"] = [translit(voc[lx]) for lx in p.index]
p["lo"], p["hi"] = wilson(p.k, p.n)
p = p.sort_values(["rate", "n"])
print(f"lexemes with n >= 5: {len(p)}   corpus mean {mean:.3f}")

fig, ax = plt.subplots(figsize=(9.2, 0.235 * len(p) + 1.4))
y = np.arange(len(p))
ax.hlines(y, p.lo, p.hi, color="#c9ced3", lw=2.4, zorder=1)
ax.scatter(p.rate, y, s=26 + 26 * np.log10(p.n), c=p.rate, cmap=CMAP,
           vmin=0, vmax=1, edgecolor=INK, linewidth=0.6, zorder=3)
ax.axvline(mean, color=INK, ls=(0, (5, 3)), lw=1.1, zorder=0)
ax.text(mean - 0.012, len(p) - 1.5, f"corpus mean {mean:.2f}",
        fontsize=8.5, color=INK, va="top", ha="right", rotation=90)
ax.set_yticks(y)
ax.set_yticklabels([f"{r.translit}  ({r.n})" for r in p.itertuples()], fontsize=8.4)
ax.set_xlim(-0.04, 1.04); ax.set_ylim(-1, len(p))
ax.set_xlabel("proportion of tokens with plene holem (waw)")
ax.grid(axis="y", visible=False)
plt.tight_layout()
out = os.path.join(ROOT, "results", "figures", "paper_fig_lexeme_rates.png")
fig.savefig(out, dpi=300, bbox_inches="tight")
print("wrote", out)
