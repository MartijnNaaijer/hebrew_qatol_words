import io
"""Generate the eight plates of the project summary, and build the page.

    "C:/Users/geitb/anaconda3/envs/hebrew_spelling/python.exe" src/make_plates.py

Writes results/figures/plate{1..8}_*.png and results/figures/plates.html, the
latter by embedding each PNG as a data URI into src/plates_template.html. The
page is self-contained, which the Artifact CSP requires.

**File names match plate numbers.** They were realigned on 25 Aug 2026 after a
plate was inserted at position 4 and the later ones shifted; keep them in step,
or the folder and the document drift apart again.

    plate 1  predictors            which word it is, against everything else
    plate 2  ushape                per-word rates pile at the poles
    plate 3  david                 a completed change, book by book
    plate 4  lexeme_predictors     the phonological rule, tested (step 3 coding)
    plate 5  scale                 the witnesses agree on the order
    plate 6  direction             change runs one way, split by scribal practice
    plate 7  books                 the books aligned blind
    plate 8  aggregate             one number per book cannot order them

Colours are the validated categorical steps from the dataviz palette, not the
project notebooks' older pair -- that teal fell below the chroma floor. Hebrew is
never set in matplotlib, which has no bidi support; words are transliterated with
the project's own translit(), lifted from qatol_spelling_witnesses.ipynb.
"""

import os, re, sys
sys.path.insert(0, "src")
import numpy as np, pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

OUT = "results/figures"
os.makedirs(OUT, exist_ok=True)

# validated palette (scripts/validate_palette.js, light surface #fcfcfb)
PLENE, DEFEC = "#2a78d6", "#eb6834"      # spelling dimension
EBHC,  LBHC  = "#1baf7a", "#4a3aa7"      # stratum dimension
INK, SEC, GRID, SURF = "#0b0b0b", "#52514e", "#e6e5e2", "#fcfcfb"

mpl.rcParams.update({
    "figure.dpi": 160, "savefig.dpi": 160,
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": GRID, "axes.linewidth": 1.0,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1.0,
    "grid.linestyle": "-", "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 9.5, "font.family": "DejaVu Sans",
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.labelsize": 9.5, "axes.labelcolor": SEC,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "xtick.color": SEC, "ytick.color": SEC,
    "legend.frameon": False, "legend.fontsize": 9,
})
BARH = 0.55   # thin marks: bars never fill their slot


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png", bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)
    print("  wrote", name)



# ---------------------------------------------------------------- data ------
import vocalization as V
import spelling_index as si
from qatol_set import rec_blocks   # reconstruction rule of 14 Dec 2026

print("loading...")
w = V.load_bhsa(verbose=False)
vt = V.vowel_table(w, verbose=False)
hol = vt[(vt.name == "holem") & (vt.mater.isin(["", "W"]))].copy()
mt = si.load_mt(verbose=False)

# The slot-model export. Its `last` rows isolate the qatol holem -- the one slot
# in the pattern that can vary -- which is why plates 2, 4 and 5 all count from
# here rather than from every holem in the word. A qatol noun in the plural
# carries a SECOND holem in the ending -ot, which is all but always written full
# (81% against 62% for the stem vowel); counting it would mix a morphological
# ending into the measurement.
CSV = "nouns_adjectives_incl_no_variation.csv"
raw = pd.read_csv(CSV, sep="\t", dtype=str, keep_default_na=False, low_memory=False)


# ---------------------------------------------------------- fig 1 -----------
print("fig 1")
labels = ["lexeme", "suffix /\nmorphology", "book group", "part of speech"]
qatol = [0.200, 0.069, 0.031, np.nan]
corpus = [0.3024, 0.0124, 0.0074, 0.0041]
fig, ax = plt.subplots(figsize=(6.6, 3.0))
y = np.arange(len(labels))
ax.barh(y - 0.19, qatol, height=0.34, color=DEFEC, label="qatōl pattern (100 words)")
ax.barh(y + 0.19, corpus, height=0.34, color=PLENE, label="every holem (3,260 words)")
for yy, v in zip(y - 0.19, qatol):
    if np.isfinite(v):
        ax.text(v + .006, yy, f"{v:.3f}", va="center", fontsize=8.5, color=SEC)
for yy, v in zip(y + 0.19, corpus):
    ax.text(v + .006, yy, f"{v:.4f}", va="center", fontsize=8.5, color=SEC)
ax.set_yticks(y); ax.set_yticklabels(labels)
ax.invert_yaxis(); ax.set_xlim(0, .37)
ax.set_xlabel("unique cross-validated gain (Δ log-loss when dropped)")
ax.set_title("1  Which word it is, against everything else about it")
ax.grid(axis="y", visible=False)
ax.legend(loc="lower right")
save(fig, "plate1_predictors")


# ---------------------------------------------------------- plate 2 ---------
# Restricted to the qatol pattern, like plates 3-6, so the document does not
# switch scope without saying so. The corpus-wide version of this histogram
# (1,230 words) lives in step3b_holem_corpuswide.ipynb; the shape there is the
# same but weaker -- 64% of words outside 0.2-0.8 against 78% here.
print("plate 2")
def _qatol_lexemes(path="results/qatol_xaxox_lexemes_bhsa.txt"):
    """The lexeme column of the qatol list; data rows carry sp in field 3."""
    out = set()
    for line in open(path, encoding="utf-8"):
        f = line.split()
        if len(f) >= 7 and f[3] in ("subs", "adjv"):
            out.add(f[0])
    return out

QATOL = _qatol_lexemes()
_mtq = raw[(raw.lex.isin(QATOL)) & (raw.scroll == "MT") & (raw.type == "last")].copy()
_mtq["plene"] = _mtq.has_vowel_letter.astype(int)
g = _mtq.groupby("lex").plene.agg(n="size", rate="mean")
g5 = g[g.n >= 3]

fig, ax = plt.subplots(figsize=(6.6, 2.9))
ax.hist(g5.rate, bins=np.linspace(0, 1, 11), color=PLENE, edgecolor=SURF, linewidth=1.6)
ax.set_xlabel("share of that word's holems written with waw")
ax.set_ylabel("words")
ax.set_title("2  Words sit at the poles, not in the middle")
ax.grid(axis="x", visible=False)
n_pole = int(((g5.rate < .2) | (g5.rate > .8)).sum())
ax.annotate(f"{n_pole} of {len(g5)} words ({n_pole/len(g5):.0%})\nlie outside 0.2-0.8",
            xy=(.5, .78), xycoords="axes fraction", ha="center", fontsize=9, color=SEC)
print(f"    qatol words with >=3 MT tokens: {len(g5)}, "
      f"{int(g5.n.sum()):,} tokens, {n_pole/len(g5):.0%} at the poles")
save(fig, "plate2_ushape")

# ---------------------------------------------------------- fig 3 -----------
print("fig 3")
dv = mt[mt.lex.isin(["DWD==/"])].copy()
dv["plene"] = (dv.g_cons.str.contains("DWJD")).astype(int)
bb = dv.groupby("book").plene.agg(n="size", rate="mean")
bb = bb[bb.n >= 3].sort_values("rate")
fig, ax = plt.subplots(figsize=(6.6, 3.6))
cols = [PLENE if r > .5 else DEFEC for r in bb.rate]
ax.barh(np.arange(len(bb)), bb.rate, height=BARH, color=cols)
ax.set_yticks(np.arange(len(bb)))
ax.set_yticklabels([b.replace("_", " ") for b in bb.index])
for i, (b, r) in enumerate(zip(bb.index, bb.itertuples())):
    ax.text(r.rate + .015 if r.rate < .5 else r.rate - .015, i,
            f"{int(r.rate*r.n)}/{int(r.n)}", va="center",
            ha="left" if r.rate < .5 else "right",
            fontsize=8.5, color=SEC if r.rate < .5 else SURF)
ax.set_xlim(0, 1.12); ax.set_xlabel("share written with the yod (dwyd)")
ax.set_title("3  David: a step, not a slope")
ax.grid(axis="y", visible=False)
ax.legend(handles=[Line2D([], [], marker="s", ls="", ms=8, color=DEFEC, label="dwd — without yod"),
                   Line2D([], [], marker="s", ls="", ms=8, color=PLENE, label="dwyd — with yod")],
          loc="upper center", bbox_to_anchor=(.5, -.16), ncol=2)
save(fig, "plate3_david")


# --- per-lexeme plene rate, MT only, exactly step 3's base -------------------
LEXFILE = "results/qatol_xaxox_lexemes_bhsa.txt"
ROW = re.compile(r"^(\S+)\s+(\S+)\s+(\S+)\s+(subs|adjv)\s+(plene|defective)\s+(\d+)\s+(.*\S)\s*$")
LEXSET = {m.group(1) for m in (ROW.match(l) for l in open(LEXFILE, encoding="utf-8")) if m}
q = raw[raw.lex.isin(LEXSET) & (raw.scroll == "MT")].copy()
q = q[(q.type == "last") & (~rec_blocks(q.rec_signs_stem))]
q["plene"] = q.has_vowel_letter.astype(int)
rate = q.groupby("lex").plene.agg(n="size", r="mean")
print(f"MT qatol base: {int(rate.n.sum()):,} tokens, {len(rate)} lexemes, "
      f"plene {q.plene.mean():.3f}")

cod = pd.read_csv("results/qatol_lexeme_coding.tsv", sep="\t", dtype=str,
                  keep_default_na=False)
d = cod.merge(rate, left_on="lex", right_index=True, how="inner")
d["n"] = d.n.astype(int)
d = d[d.n >= 3]
print(f"coded and attested >=3x: {len(d)} lexemes")

ORDER = ["a_shift", "u_short", "uncertain"]
NAMES = {"a_shift": "ō from long *ā\n(waw expected)",
         "u_short": "ō from short *u\n(no waw expected)",
         "uncertain": "origin uncertain"}

fig, ax = plt.subplots(figsize=(7.0, 3.9))
rng = np.random.default_rng(4)
for i, k in enumerate(ORDER):
    sub = d[d.o_origin == k]
    if not len(sub):
        continue
    yy = i + rng.uniform(-.17, .17, len(sub))
    ax.scatter(sub.r, yy, s=np.clip(sub.n * 1.6, 14, 190), color=PLENE,
               alpha=.55, edgecolors=SURF, linewidths=1.2, zorder=3)
    m = np.average(sub.r, weights=sub.n)
    ax.plot([m, m], [i - .30, i + .30], color=INK, lw=2, zorder=4)
    ax.text(m, i - .38, f"{m:.2f}", ha="center", fontsize=8.5, color=INK)

# the counter-examples: the rule's failures on both sides, named
EXC = {"a_shift": [(">DWN/", "ʾādôn", 1), ("CLC/", "šālōš", -1), (">TWN/", "ʾātôn", 1)],
       "u_short": [("<RWM/", "ʿārôm", -1), ("M<WZ/", "māʿôz", 1)]}
for i, k in enumerate(ORDER):
    for lex, name, side in EXC.get(k, []):
        if lex in set(d.lex):
            r = float(d.loc[d.lex == lex, "r"].iloc[0])
            ax.annotate(name, xy=(r, i), xytext=(r, i + .40 * side),
                        ha="center", fontsize=9, color=INK, zorder=6,
                        arrowprops=dict(arrowstyle="-", color=INK, lw=.8,
                                        shrinkA=1, shrinkB=6))

ax.set_yticks(range(len(ORDER)))
ax.set_yticklabels([NAMES[k] for k in ORDER])
ax.set_ylim(len(ORDER) - .45, -.75)
ax.set_xlim(-.04, 1.04)
ax.set_xlabel("share of that word's occurrences written with the waw (Masoretic Text)")
ax.set_title("4  The phonological rule is real, and it is not the whole story")
ax.grid(axis="y", visible=False)
ax.legend(handles=[Line2D([], [], marker="o", ls="", ms=5, color=PLENE, alpha=.55, label="one word (area = occurrences)"),
                   Line2D([], [], marker="|", ls="", ms=12, mew=2, color=INK, label="group mean, token-weighted")],
          loc="upper center", bbox_to_anchor=(.5, -.24), ncol=2)
save(fig, "plate4_lexeme_predictors")

# numbers for the caption
for k in ORDER:
    s = d[d.o_origin == k]
    if len(s):
        print(f"  {k:10s} n={len(s):3d} lexemes  mean {np.average(s.r, weights=s.n):.3f}"
              f"  range {s.r.min():.2f}-{s.r.max():.2f}")
a = d[d.o_origin == "a_shift"]; u = d[d.o_origin == "u_short"]
print(f"  a_shift below 0.5: {(a.r < .5).sum()} of {len(a)};  "
      f"u_short above 0.5: {(u.r > .5).sum()} of {len(u)}")


# ---------------------------------------------------------- fig 4 -----------
print("fig 4")
LEXFILE = "results/qatol_xaxox_lexemes_bhsa.txt"
ROW = re.compile(r"^(\S+)\s+(\S+)\s+(\S+)\s+(subs|adjv)\s+(plene|defective)\s+(\d+)\s+(.*\S)\s*$")
rows = [m.groups() for m in (ROW.match(l) for l in open(LEXFILE, encoding="utf-8")) if m]
LX = pd.DataFrame(rows, columns=["lex", "voc", "heb", "sp", "cite", "freq", "gloss"]).drop_duplicates("lex")
raw = pd.read_csv("nouns_adjectives_incl_no_variation.csv", sep="\t", dtype=str,
                  keep_default_na=False, low_memory=False)
q = raw[raw.lex.isin(set(LX.lex))].copy()
q["any_rec"] = rec_blocks(q.rec_signs_stem)
_o = q[(q.type == "first") & (q.has_vowel_letter == "1")]
ODD = set(zip(_o.tf_id, _o.scroll))
dd = q[(q.type == "last") & (~q.any_rec)].copy()
dd = dd[~pd.Series(list(zip(dd.tf_id, dd.scroll)), index=dd.index).isin(ODD)].copy()
dd["plene"] = dd.has_vowel_letter.astype(int)
# The scrolls are split on Tov's grouping, so the plate shows what its caption
# claims: the ordering holds inside the Qumran scribal practice and outside it.
# Splitting the pooled DSS column raises the scale's CR from 0.966 to 0.979.
_ns = {}
exec(open("books/qsp_scrolls.txt", encoding="utf-8").read(), _ns)
_QSP = set(_ns["QSP_SCROLLS"])
QSP_LAB, OTH_LAB = "Qumran\nscribal\npractice", "Qumran,\nother\nscrolls"
dd["wclass"] = np.where(dd.scroll == "MT", "MT",
                np.where(dd.scroll == "SP", "SP",
                np.where(dd.scroll.isin(_QSP), QSP_LAB, OTH_LAB)))
cells = dd.groupby(["lex", "wclass"]).plene.agg(["size", "mean"])
cells = cells[cells["size"] >= 3]
M = (cells["mean"] >= .5).astype(float).unstack("wclass")
NFULL = len(M)
M = M.dropna()                       # display the complete rows only -- see caption
M = M.loc[M.mean(axis=1).sort_values(kind="mergesort").index, M.mean().sort_values().index]
print(f"    scale: {NFULL} lexemes have a cell somewhere; {len(M)} in all four groups")
CONS = {">": "ʾ", "B": "b", "G": "g", "D": "d", "H": "h", "W": "w", "Z": "z",
        "X": "ḥ", "V": "ṭ", "J": "y", "K": "k", "L": "l", "M": "m",
        "N": "n", "S": "s", "<": "ʿ", "P": "p", "Y": "ṣ", "Q": "q",
        "R": "r", "C": "š", "F": "ś", "T": "t"}

def translit(voc):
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

# label each row with the word itself (scholarly transcription of BHSA voc_lex)
# and its gloss -- the transcription is the project's own translit(), lifted from
# qatol_spelling_witnesses.ipynb, because matplotlib cannot set Hebrew script.
gl = LX.set_index("lex").gloss.to_dict()
vc = LX.set_index("lex").voc.to_dict()


def rowlabel(lex, width=15):
    word = translit(vc.get(lex, ""))
    g = gl.get(lex, "")
    if len(g) > width:
        g = g[:width - 1] + "…"
    return f"{word}   {g}"

fig, ax = plt.subplots(figsize=(6.4, 4.4))
A = M.values
for i in range(A.shape[0]):
    for j in range(A.shape[1]):
        if np.isfinite(A[i, j]):
            ax.add_patch(plt.Rectangle((j + .04, i + .04), .92, .92,
                                       color=PLENE if A[i, j] else DEFEC))
ax.set_xlim(0, A.shape[1]); ax.set_ylim(A.shape[0], 0)
ax.set_xticks(np.arange(A.shape[1]) + .5); ax.set_xticklabels(M.columns, fontsize=8, linespacing=1.25)
ax.set_yticks(np.arange(A.shape[0]) + .5)
ax.set_yticklabels([rowlabel(x) for x in M.index], fontsize=8)
ax.set_title("5  The witnesses agree on the order", pad=12)
ax.grid(False)
for s in ax.spines.values():
    s.set_visible(False)
ax.tick_params(length=0)
ax.legend(handles=[Line2D([], [], marker="s", ls="", ms=8, color=DEFEC, label="mostly defective"),
                   Line2D([], [], marker="s", ls="", ms=8, color=PLENE, label="mostly full")],
          loc="upper center", bbox_to_anchor=(.5, -.20), ncol=2)
save(fig, "plate5_scale")


# ---------------------------------------------------------- fig 5 -----------
print("fig 5")
# (supplied, withheld, pairs). The Scrolls are split by Tov's grouping: the
# Qumran scribal practice, the rest of Qumran, and the proto-Masoretic
# manuscripts from the other Judaean sites.
pairs = [("MT / Samaritan Pentateuch", 147, 19, 961),
         ("MT / Scrolls, all", 121, 24, 851),
         ("└ Qumran scribal practice", 84, 1, 440),
         ("└ Qumran, other scrolls", 34, 23, 343),
         ("└ proto-MT, other sites", 3, 0, 68),
         ("David, MT / Scrolls", 72, 0, 88)]
fig, ax = plt.subplots(figsize=(6.8, 3.5))
y = np.arange(len(pairs))
ax.barh(y, [-c for _, _, c, _ in pairs], height=BARH, color=DEFEC)
ax.barh(y, [a for _, a, _, _ in pairs], height=BARH, color=PLENE)
for i, (lab, a, c, npair) in enumerate(pairs):
    ax.text(a + 3, i, str(a), va="center", fontsize=8.5, color=SEC)
    ax.text(-c - 3, i, str(c), va="center", ha="right", fontsize=8.5, color=SEC)
    ax.text(200, i, f"{npair} pairs", va="center", ha="right", fontsize=8,
            color="#9aa3ab")
ax.set_yticks(y); ax.set_yticklabels([p[0] for p in pairs]); ax.invert_yaxis()
ax.axvline(0, color=SEC, lw=1)
ax.set_xlim(-45, 202); ax.set_xlabel("disagreements, same word in the same verse")
ax.set_title("6  Change runs one way")
ax.grid(axis="y", visible=False)
ax.legend(handles=[Line2D([], [], marker="s", ls="", ms=8, color=PLENE, label="waw supplied"),
                   Line2D([], [], marker="s", ls="", ms=8, color=DEFEC, label="waw withheld")],
          loc="upper center", bbox_to_anchor=(.5, -.20), ncol=2)
save(fig, "plate6_direction")


# ---------------------------------------------------------- fig 6 -----------
print("fig 6")
from sklearn.manifold import MDS
books = si.EBH + si.LBH
lbh = set(si.LBH)
v_ = mt[mt.varies & mt.book.isin(books)]
gg = v_.groupby(["book", "lex"]).plene.agg(["size", "mean"])
P = gg[gg["size"] >= 3]["mean"].unstack("lex").reindex(books)
A = P.values.astype(float)
n = len(books)
D = np.zeros((n, n))
for i in range(n):
    for j in range(i + 1, n):
        ok = np.isfinite(A[i]) & np.isfinite(A[j])
        D[i, j] = D[j, i] = np.sqrt(np.mean((A[i][ok] - A[j][ok]) ** 2))
xy = MDS(n_components=2, dissimilarity="precomputed", random_state=0,
         normalized_stress="auto").fit_transform(D)
fig, ax = plt.subplots(figsize=(6.6, 4.6))
for i, b in enumerate(books):
    late = b in lbh
    ax.scatter(*xy[i], s=95, color=LBHC if late else EBHC, zorder=3,
               edgecolors=SURF, linewidths=2)
    ax.annotate(b.replace("_", " "), xy[i], xytext=(0, 9), textcoords="offset points",
                ha="center", fontsize=8, color=INK)
ax.set_title("7  The books sort themselves — into a line, not two boxes")
ax.set_xlabel("axis 1 of the blind ordination"); ax.set_ylabel("axis 2")
ax.set_xticklabels([]); ax.set_yticklabels([]); ax.tick_params(length=0)
ax.legend(handles=[Line2D([], [], marker="o", ls="", ms=9, color=EBHC, label="conventionally Early"),
                   Line2D([], [], marker="o", ls="", ms=9, color=LBHC, label="conventionally Late")],
          loc="best")
save(fig, "plate7_books")


# ---------------------------------------------------------- fig 7 -----------
print("fig 7")
mt2 = mt[mt.book.isin(books)].copy()
mt2["internal"] = (mt2.pattern_g_cons.str[:-1].str.count("M") > 0).astype(int)
idx = mt2.groupby("book").internal.mean().reindex(books)
order = idx.sort_values().index
fig, ax = plt.subplots(figsize=(6.6, 3.8))
for i, b in enumerate(order):
    late = b in lbh
    ax.barh(i, idx[b], height=BARH, color=LBHC if late else EBHC)
ax.set_yticks(range(len(order)))
ax.set_yticklabels([b.replace("_", " ") for b in order])
for i, b in enumerate(order):
    ax.text(idx[b] + .003, i, f"{idx[b]:.3f}", va="center", fontsize=8, color=SEC)
est = list(order).index("Esther")
above = [b for b in order[est + 1:] if b not in lbh]
ax.annotate("Esther, a Late book, sits" + chr(10) + f"below {len(above)} Early ones",

            xy=(idx["Esther"], est), xytext=(idx["Esther"] + .052, est + 3.1),
            fontsize=8.5, color=INK,
            arrowprops=dict(arrowstyle="-", color=INK, lw=.9))
print("    Early books above Esther on this index:", above)
ax.set_xlim(0, max(idx) * 1.22)
ax.set_xlabel("share of words carrying an internal vowel letter")
ax.set_title("8  The aggregate rate cannot order the books")
ax.grid(axis="y", visible=False)
ax.legend(handles=[Line2D([], [], marker="s", ls="", ms=8, color=EBHC, label="conventionally Early"),
                   Line2D([], [], marker="s", ls="", ms=8, color=LBHC, label="conventionally Late")],
          loc="lower right")
save(fig, "plate8_aggregate")



# ---------------------------------------------------------- the page --------
TEMPLATE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plates_template.html")
PAGE = f"{OUT}/plates.html"
SLOTS = {
    "__PLATE1__": "plate1_predictors", "__PLATE2__": "plate2_ushape",
    "__PLATE3__": "plate3_david", "__PLATE4__": "plate4_lexeme_predictors",
    "__PLATE5__": "plate5_scale", "__PLATE6__": "plate6_direction",
    "__PLATE7__": "plate7_books", "__PLATE8__": "plate8_aggregate",
}

import base64
html = io.open(TEMPLATE, encoding="utf-8").read()
for slot, name in SLOTS.items():
    if slot not in html:
        raise SystemExit(f"template is missing {slot}")
    with open(f"{OUT}/{name}.png", "rb") as fh:
        html = html.replace(slot, "data:image/png;base64,"
                            + base64.b64encode(fh.read()).decode())
io.open(PAGE, "w", encoding="utf-8").write(html)
print(f"\nbuilt {PAGE}  ({os.path.getsize(PAGE)/1024/1024:.2f} MB)")
print("republish it with the Artifact tool to update the published page")
