# -*- coding: utf-8 -*-
"""The ten most frequent qatol lexemes in the MT, as a table for the paper.

Same numbers as cell 14 of qatol_spelling_MT_exploratory.ipynb ("the ten most
frequent lexemes"), recomputed from the data: MT, holem (`last`) slot, 4,288
tokens. Writes figures/table_top10_lexemes.csv and a 300-dpi PNG with no title
(the caption is set in the paper).
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT); sys.path.insert(0, os.path.join(ROOT, "src"))
import pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt
import qatol_set as qs
INK, MUTE, RULE = "#33383d", "#9aa3ab", "#ababab"
# ETCBC pointed transliteration -> scholarly transcription (as in the notebook)
CONS = {">": "ʾ", "B": "b", "G": "g", "D": "d", "H": "h", "W": "w", "Z": "z",
        "X": "ḥ", "V": "ṭ", "J": "y", "K": "k", "L": "l", "M": "m", "N": "n",
        "S": "s", "<": "ʿ", "P": "p", "Y": "ṣ", "Q": "q", "R": "r", "C": "š",
        "F": "ś", "T": "t"}

def translit(v):
    out, i = [], 0
    while i < len(v):
        ch = v[i]
        if ch in CONS:
            out.append(CONS[ch]); i += 1
            if i < len(v) and v[i] == ".": i += 1
        elif ch == "@": out.append("ā"); i += 1
        elif ch == "O":
            if i + 1 < len(v) and v[i + 1] == "W": out.append("ô"); i += 2
            else: out.append("ō"); i += 1
        else: i += 1
    return "".join(out)

voc, GLOSS = {}, {}
for l in open(qs.LEXFILE, encoding="utf-8"):
    m = qs._ROW.match(l)
    if m:
        f = l.split()
        voc[m.group(1)], GLOSS[m.group(1)] = f[1], " ".join(f[6:])

n = pd.read_csv("nouns_adjectives_incl_no_variation.csv", sep="\t", dtype=str,
                keep_default_na=False, low_memory=False)
d = n[(n.scroll == "MT") & (n.type == "last") & n.lex.isin(qs.qatol_lexemes())].copy()
assert len(d) == 4288
d["plene"] = d.has_vowel_letter.astype(int)
t = (d.groupby("lex").plene.agg(n="size", k="sum", rate="mean")
       .sort_values("n", ascending=False).head(10).reset_index())
t.insert(1, "transliteration", t.lex.map(lambda l: translit(voc[l])))
t.insert(2, "gloss", t.lex.map(GLOSS))
t.to_csv("figures/table_top10_lexemes.csv", index=False, encoding="utf-8-sig")

hdr = ["lexeme", "gloss", "tokens", "plene", "plene rate"]
rows = [[r.transliteration, f"‘{r.gloss}’", f"{r.n}", f"{r.k}", f"{r.rate:.3f}"]
        for r in t.itertuples()]
# column anchors in axes units: left edge for text columns, right edge for numbers
xr = [0.00, 0.22, 0.56, 0.74, 1.00]
al = ["left", "left", "right", "right", "right"]
RIGHT = 1.02
fig, ax = plt.subplots(figsize=(5.4, 0.3 * (len(rows) + 1) + 0.3)); ax.axis("off")
H = len(rows) + 1
yy = lambda i: 1 - (i + 0.5) / H
for j, h in enumerate(hdr):
    ax.text(xr[j], yy(0), h, ha=al[j], va="center", fontsize=9.5, fontweight="bold", color=INK)
for i, row in enumerate(rows, 1):
    for j, v in enumerate(row):
        ax.text(xr[j], yy(i), v, ha=al[j], va="center", fontsize=9.5, color=INK,
                style="italic" if j == 0 else "normal")
for y, lw in [(1, 1.0), (1 - 1 / H, 0.6), (0, 1.0)]:
    ax.plot([0, RIGHT], [y, y], color=RULE if lw < 1 else INK, lw=lw, transform=ax.transAxes)
ax.set_xlim(0, RIGHT); ax.set_ylim(0, 1)
fig.savefig("figures/table_top10_lexemes.png", dpi=300, bbox_inches="tight", facecolor="white")
print(t.to_string(index=False))
