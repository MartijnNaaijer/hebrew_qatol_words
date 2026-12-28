"""Paper figure for the David section, from case study 1's own code.

Executes cells 0-42 of src/david_spelling_MT_DSS.ipynb in memory (the stored
notebook is not modified), asserts its published numbers, splits the Scrolls by
Tov's Qumran scribal practice (books/qsp_scrolls.txt), and draws one untitled
two-panel figure for paper/section_david.docx:

    results/figures/paper_fig_david.png
        (a) MT, share of David tokens written with yod, book by book
        (b) the Scrolls, manuscript by manuscript (evidence-bearing tokens only),
            beside the MT of the same book

Run from anywhere with the hebrew_spelling interpreter.
"""
import os
import nbformat
from nbclient import NotebookClient

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
nb = nbformat.read(os.path.join(ROOT, "src", "david_spelling_MT_DSS.ipynb"), as_version=4)
LAST = 42
assert "Book by book" in nb.cells[LAST - 1].source

EXTRA = r'''
# ---- the published numbers ---------------------------------------------------
assert (len(dav), int(dav.plene.sum())) == (1075, 286)
assert (len(DSS), len(use)) == (399, 128)
assert (len(pairs), b01, b10) == (88, 72, 0)
sam = dav[dav.book.isin(["1_Samuel", "2_Samuel"])]; chr_ = dav[dav.book.isin(["1_Chronicles", "2_Chronicles"])]
assert (len(sam), int(sam.plene.sum()), len(chr_), int(chr_.plene.sum())) == (576, 0, 261, 261)

# ---- chances in each direction (28 Dec 2026) --------------------------------
# The MT has the yod in only 3 of the 88 pairs, so "72 against 0" cannot show
# that the change never reverses; it shows only that the scrolls are fuller.
n1_ = int((pairs.mt == 1).sum()); n0_ = len(pairs) - n1_
print(f"chances: yod added {b01}/{n0_}; dropped {b10}/{n1_}; "
      f"drops expected if independent {n1_ * (1 - pairs.dss.mean()):.2f}")
assert (n0_, n1_) == (85, 3)

# ---- pairing split by Qumran scribal practice -------------------------------
ns = {}; exec(open("books/qsp_scrolls.txt", encoding="utf-8").read(), ns)
QSP = set(ns["QSP_SCROLLS"])
pairs["qsp"] = pairs.scroll.isin(QSP)
for k, g in pairs.groupby("qsp"):
    a_ = int(((g.mt == 0) & (g.dss == 1)).sum()); c_ = int(((g.mt == 1) & (g.dss == 0)).sum())
    dd = int(((g.mt == 0) & (g.dss == 0)).sum()); pp = int(((g.mt == 1) & (g.dss == 1)).sum())
    print(f"{'QSP  ' if k else 'other'}: {len(g)} pairs, MT def->scroll yod {a_}, reverse {c_}, "
          f"both without {dd}, both with {pp}; scrolls {sorted(g.scroll.unique())}")
print("both-defective pairs by scroll:",
      pairs[(pairs.mt == 0) & (pairs.dss == 0)].groupby(["scroll", "book"]).size().to_dict())
syn_n = len(syn); print("synoptic pairs:", syn_n)

# ---- per-manuscript evidence, biblical scrolls -------------------------------
bib = use[use.biblical & use.book.notna() & ~use.book.isin(BAD_BOOKS)]
ms = (bib.groupby("scroll").agg(n=("plene", "size"), k=("plene", "sum"),
                                book=("book", lambda s: s.value_counts().index[0])))
ms = ms[ms.n >= 3].copy()
ms["qsp"] = ms.index.isin(QSP)
ms["rate"] = ms.k / ms.n
print(ms.sort_values("n", ascending=False).to_string())

# ---- the figure -------------------------------------------------------------
NAME = {"4Q51": "4QSamᵃ (4Q51), 1–2 Samuel", "4Q52": "4QSamᵇ (4Q52), 1 Samuel",
        "1Qisaa": "1QIsaᵃ, Isaiah", "11Q5": "11QPsᵃ (11Q5), Psalms",
        "5/6hev1b": "5/6ḤevPs, Psalms"}
BK = lambda b: b.replace("_", " ").replace("Song of songs", "Song of Songs")

fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.4, 5.4),
                             gridspec_kw={"width_ratios": [1.15, 1], "wspace": .55})
b = bk.copy()
b["rate"] = b.plene / b.n
b = b.sort_values(["rate", "n"], ascending=[True, False])
y = np.arange(len(b))
a1.barh(y, b.rate, color=[PLE if r > .5 else DEF for r in b.rate], height=.66, zorder=3)
for yy, (name, r) in zip(y, b.iterrows()):
    a1.text(1.03, yy, f"{int(r.plene)}/{int(r.n)}", va="center", fontsize=9, color="#444")
a1.set_yticks(y, [BK(n) for n in b.index], fontsize=9.5)
a1.set_xlim(0, 1.22); a1.set_xticks([0, .5, 1])
a1.set_xlabel("share written with yod (dwyd)", fontsize=10)
a1.set_title("(a) MT, by book", loc="left", fontsize=11)
a1.grid(axis="y", visible=False)

m = ms.sort_values(["rate", "n"], ascending=[True, False])
y = np.arange(len(m))
mt_rate = dav.groupby("book").plene.mean()
for yy, (sc, r) in zip(y, m.iterrows()):
    mr = mt_rate.get(r.book, np.nan)
    a2.scatter([mr], [yy], s=46, color="#9aa3ab", edgecolor="#33383d", lw=.6, zorder=3)
    a2.scatter([r.rate], [yy], s=58, color=PLE if r.rate > .5 else DEF,
               edgecolor="#33383d", lw=.6, zorder=4, marker="D" if r.qsp else "o")
    a2.hlines(yy, min(mr, r.rate), max(mr, r.rate), color="#c9ced3", lw=2, zorder=2)
    a2.text(1.06, yy, f"{int(r.k)}/{int(r.n)}", va="center", fontsize=9, color="#444")
a2.set_yticks(y, [NAME.get(sc, f"{sc}, {BK(r.book)}") for sc, r in m.iterrows()], fontsize=9.5)
a2.set_xlim(-.05, 1.25); a2.set_xticks([0, .5, 1])
a2.set_xlabel("share written with yod (evidence-bearing tokens)", fontsize=10)
a2.set_title("(b) Scrolls, by manuscript", loc="left", fontsize=11)
a2.grid(axis="y", visible=False)
from matplotlib.lines import Line2D
a2.legend(handles=[Line2D([], [], marker="o", ls="", color="#9aa3ab", mec="#33383d", label="MT, same book"),
                   Line2D([], [], marker="o", ls="", color="#888", mec="#33383d", label="scroll"),
                   Line2D([], [], marker="D", ls="", color="#888", mec="#33383d",
                          label="scroll, Qumran practice")],
          fontsize=8.5, loc="center", bbox_to_anchor=(.5, .38), frameon=False)
fig.savefig("results/figures/paper_fig_david.png", dpi=300, bbox_inches="tight")
plt.close(fig)
print("figure written:", len(b), "books,", len(m), "manuscripts with >= 3 evidence-bearing tokens")
'''

nb.cells = nb.cells[:LAST + 1] + [nbformat.v4.new_code_cell(EXTRA)]
client = NotebookClient(nb, timeout=3600, kernel_name="python3",
                        resources={"metadata": {"path": os.path.join(ROOT, "src")}})
client.execute()
for o in nb.cells[-1].outputs:
    if o.output_type == "stream":
        print(o.text, end="")
    elif o.output_type == "error":
        print("ERROR", o.ename, o.evalue)
