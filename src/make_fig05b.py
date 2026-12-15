# -*- coding: utf-8 -*-
"""Fig. 5b: lexeme x book group on bare stems only (morphology held constant).

Remake of Fig. 5 of qatol_spelling_MT_exploratory.ipynb. Each row already holds
the lexeme constant; restricting to tokens with no suffix, nominal ending or
he-locale also holds morphology constant. Writes figures/ at 300 dpi.
"""
import os
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sys; sys.path.insert(0, "src")
import pandas as pd, numpy as np, matplotlib as mpl, matplotlib.pyplot as plt, qatol_set as qs
mpl.rcParams.update({"font.size": 10, "axes.titleweight": "bold", "axes.edgecolor": "#ababab"})
PLENE, DEFEC, INK, MUTE = "#1f6f8b", "#c0553f", "#33383d", "#9aa3ab"
CMAP = mpl.colors.LinearSegmentedColormap.from_list("pd", [DEFEC, "#f0ebe4", PLENE])
CONS = {">": "ʾ","B":"b","G":"g","D":"d","H":"h","W":"w","Z":"z","X":"ḥ","V":"ṭ","J":"y","K":"k","L":"l","M":"m","N":"n","S":"s","<":"ʿ","P":"p","Y":"ṣ","Q":"q","R":"r","C":"š","F":"ś","T":"t"}
def translit(v):
    out, i = [], 0
    while i < len(v):
        ch = v[i]
        if ch in CONS:
            out.append(CONS[ch]); i += 1
            if i < len(v) and v[i] == ".": i += 1
        elif ch == "@": out.append("ā"); i += 1
        elif ch == "O":
            if i+1 < len(v) and v[i+1] == "W": out.append("ô"); i += 2
            else: out.append("ō"); i += 1
        else: i += 1
    return "".join(out)
voc = {}
for l in open("results/qatol_xaxox_lexemes_bhsa.txt", encoding="utf-8"):
    m = qs._ROW.match(l)
    if m: voc[m.group(1)] = l.split()[1]

n = pd.read_csv("nouns_adjectives_incl_no_variation.csv", sep="\t", dtype=str, keep_default_na=False, low_memory=False)
d = n[(n.scroll == "MT") & (n.type == "last") & n.lex.isin(qs.qatol_lexemes())].copy()
assert len(d) == 4288
for c in ["has_prs", "has_nme", "has_hloc", "has_vowel_letter"]: d[c] = d[c].astype(int)
d["plene"] = d.has_vowel_letter
PENT = ["Genesis","Exodus","Leviticus","Numbers","Deuteronomy"]
FPRO = ["Joshua","Judges","1_Samuel","2_Samuel","1_Kings","2_Kings"]
LBH  = ["Esther","Daniel","Ezra","Nehemiah","1_Chronicles","2_Chronicles"]
GROUPS = ["Pentateuch", "Former Prophets", "Rest", "Core LBH"]
d["g"] = pd.Categorical(np.select([d.book.isin(PENT), d.book.isin(FPRO), d.book.isin(LBH)],
                                  GROUPS[:2] + ["Core LBH"], "Rest"), categories=GROUPS)
b = d[(d.has_prs + d.has_nme + d.has_hloc) == 0]          # bare stems: morphology held constant
MIN = 5
pn = b.pivot_table(index="lex", columns="g", values="plene", aggfunc="size", fill_value=0, observed=False)
pr = b.pivot_table(index="lex", columns="g", values="plene", aggfunc="mean", observed=False)
keep = pn.index[(pn >= MIN).sum(axis=1) >= 3]
order = b[b.lex.isin(keep)].groupby("lex").plene.mean().sort_values().index
pr, pn = pr.loc[order], pn.loc[order]
shown = pr.where(pn >= MIN)

fig, ax = plt.subplots(figsize=(7.6, 0.42 * len(order) + 2.3))
im = ax.imshow(shown.values.astype(float), cmap=CMAP, vmin=0, vmax=1, aspect="auto")
for i in range(pr.shape[0]):
    for j in range(pr.shape[1]):
        v, nn = pr.values[i, j], pn.values[i, j]
        if nn == 0:
            ax.text(j, i, "–", ha="center", va="center", color=MUTE, fontsize=9)
        elif nn < MIN:
            ax.text(j, i, f"({nn})", ha="center", va="center", color=MUTE, fontsize=7.4)
        else:
            ax.text(j, i, f"{v:.2f}\n({nn})", ha="center", va="center", fontsize=7.4,
                    color="white" if (v < .28 or v > .78) else INK)
ax.set_xticks(range(len(GROUPS))); ax.set_xticklabels([c.replace(" ", "\n") for c in GROUPS], fontsize=9)
ax.set_yticks(range(len(order))); ax.set_yticklabels([translit(voc[l]) for l in order], fontsize=9)
# no title or caption: both are set in the paper
ax.grid(False)
fig.colorbar(im, ax=ax, fraction=.035, pad=.03, label="plene rate")
plt.tight_layout()
fig.savefig("figures/fig05b_lexeme_by_book_group_bare_stems.png", dpi=300, bbox_inches="tight", facecolor="white")

within = (shown.max(1) - shown.min(1)); between = (shown.max(0) - shown.min(0))
print(len(order), "lexemes;", len(b), "bare tokens")
print("row (same lexeme across groups) median range", round(within.median(), 3))
print("column (same group across lexemes) median range", round(between.median(), 3))
print(shown.round(2).assign(lab=[translit(voc[l]) for l in order]).to_string())
