"""Build and execute src/step3c_reviewed_coding.ipynb."""
import nbformat
from nbclient import NotebookClient

NB = "src/step3c_reviewed_coding.ipynb"
cells = []
md = lambda s: cells.append(nbformat.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbformat.v4.new_code_cell(s.strip("\n")))

code('''
# --- paths ------------------------------------------------------------------
# This notebook lives in src/; the data files and the writing live one level up,
# and everything the code produces goes in results/.  Work from the project root
# so every relative path below reads the same as it always did.
import os, sys
_CWD = os.getcwd()
ROOT = os.path.dirname(_CWD) if os.path.basename(_CWD) == "src" else _CWD
SRC  = os.path.join(ROOT, "src")
os.chdir(ROOT)
if SRC not in sys.path:
    sys.path.insert(0, SRC)          # so `import spelling_index` finds src/
os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
print("root:", ROOT)
''')

md('''
# Step 3c — the origin of the ō after external review

Step 3 (`qatol_lexeme_predictors.ipynb`) coded every *qatōl* lexeme for the
origin of its ō — \\*ā (`a_shift`) or short \\*u (`u_short`) — and found that the
code alone absorbs **0.508** of the between-lexeme variance in spelling. Nine of
those codes rested on my judgement with no lexicon consulted, and nine more on a
gemination test that had no inflected form to run on.

The coding has since been through two rounds of external review and two
decisions of the authors'. `src/step3_coding/apply_review.py` applies all of
them to `results/qatol_lexeme_coding.tsv` as new columns, leaving the original
`o_origin` untouched:

1. **First review** (brief `o_origin_review_brief.md`, 25 Aug 2026; returned as
   `o_origin_review_completed.xlsx`, 27 Oct 2026). The reviewer changed 31 codes
   and graded every code *high*, *moderate* or *unresolved*.
2. **Authors' decision on *qārôb*** (4 Nov 2026): u_short, against the
   reviewer's a_shift (high), on Blau 2010 p. 136 and Huehnergard 2015 p. 44.
3. **Second review** (`o_origin_review_round2.docx`, answered 4 Nov 2026). The reviewer rejects the
   \\*qatul-with-\\*qatāl-paradigm reconstruction of Fox and Huehnergard, so
   *gādôl*, *qādôš*, *rāḥôq* and *bāgôd* stay a_shift and *ṭāhōr*, *yātôm* and
   *ḥāsōn* stay uncertain. Accepted at *moderate*: *ʾāḥôr*, *ʿārôd*, *gārôn* →
   a_shift, *yāgôr* → u_short, and *yārôq* → u_short (the reviewer ruled it the
   same lexeme as Fox's \\*qatull colour adjective).
4. **Authors' decision on *ṣāḥōr*** (4 Nov 2026): u_short at *moderate*, by
   parity with *yārôq*; the reviewer did not answer on it.

Against the original coding, **31 of 101 codes now differ**, 21 of them to
`uncertain`. The reviewed counts are a_shift 47 / u_short 23 / uncertain 31.

This notebook re-runs step 3's measurements under four codings and does not
touch step 3 itself:

| coding | what it is |
|---|---|
| `original` | step 3 as published — reproduced first, to the third decimal |
| `reviewed` | both review rounds and both authors' decisions |
| `strict` | `reviewed`, but only **high-confidence** codes kept, the rest `uncertain` — the lower bound. The authors' *qārôb* decision is kept here too |
| `reviewed, māʿôz uncertain` | the sensitivity run the reviewer asked for: *māʿôz*'s gemination may be radical (√ʿZZ), not stative |

**Ground rule 1 of the scheme still holds.** The reviewer saw no spelling data
in either round, so none of their changes was made with the outcome in view.
The two authors' decisions were made by people who have seen the data; both rest
on published reconstructions, and the `strict` and `māʿôz` rows show how much
any single code can move the result.
''')

code('''
import warnings; warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy import stats
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

pd.set_option("display.width", 180); pd.set_option("display.max_columns", 60)
pd.set_option("display.max_rows", 140)
mpl.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 110, "figure.facecolor": "white",
    "axes.facecolor": "white", "axes.edgecolor": "#ababab", "axes.linewidth": 0.8,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.7,
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
    "legend.frameon": False,
})
PLENE, DEFEC, INK, MUTE = "#1f6f8b", "#c0553f", "#33383d", "#9aa3ab"
OCOL = {"a_shift": "#4c72b0", "u_short": "#c0553f", "uncertain": "#b8b0a4"}
''')

md('''
## 1. The coding, before and after
''')

code('''
C = pd.read_csv("results/qatol_lexeme_coding.tsv", sep="\\t", dtype=str, keep_default_na=False)
C["o_mauoz"] = C.o_origin_reviewed.where(C.lex != "M<WZ/", "uncertain")
CODINGS = {"original": "o_origin", "reviewed": "o_origin_reviewed",
           "strict": "o_origin_strict", "reviewed, māʿôz uncertain": "o_mauoz"}

print("original (rows) against reviewed (columns), all 101 lexemes:")
print(pd.crosstab(C.o_origin, C.o_origin_reviewed, margins=True).to_string())
print("\\nreviewer's confidence in the reviewed code:")
print(pd.crosstab(C.o_origin_reviewed, C.o_review_confidence, margins=True).to_string())
''')

code('''
DATA = "nouns_adjectives_incl_no_variation.csv"
raw = pd.read_csv(DATA, sep="\\t", dtype=str, keep_default_na=False, low_memory=False)
keep = set(C.loc[C.include == "yes", "lex"])
d = raw[(raw.scroll == "MT") & (raw.type == "last") & raw.lex.isin(keep)].copy()
for c in ["has_prs", "has_nme", "has_hloc", "has_vowel_letter"]:
    d[c] = d[c].astype(int)
d["plene"] = d["has_vowel_letter"]
d["chap"] = d.book + " " + d.chapter
d = d.drop(columns=["sp"]).merge(C, on="lex", how="left", validate="many_to_one")
d["n_lex"] = d.groupby("lex").plene.transform("size")
d["wf_merged"] = d.wf_class.replace({"numeral": "base_noun", "uncertain": "base_noun"})
FIT = d[d.n_lex >= 3].copy()
assert (len(d), d.lex.nunique(), len(FIT), FIT.lex.nunique()) == (4286, 99, 4247, 70), \\
    "token base differs from step 3"
print(f"MT tokens {len(d)}, lexemes {d.lex.nunique()}; fit set (n >= 3) {len(FIT)} tokens, "
      f"{FIT.lex.nunique()} lexemes — identical to step 3")

changed = C[C.o_origin != C.o_origin_reviewed].lex
print(f"\\nthe {len(changed)} changed lexemes carry {d.lex.isin(changed).sum()} of these {len(d)} MT tokens; "
      f"in the fit set {FIT[FIT.lex.isin(changed)].lex.nunique()} lexemes, "
      f"{FIT.lex.isin(changed).sum()} tokens")
''')

md('''
**The reviewer's Aramaic warning does not reach the token base.** The review
sheet's evidence columns mixed Aramaic forms into *ʾātôn* ("furnace", Dan 3),
*ḥāsōn* and *māzôn*. The analysis tokens are a different matter, and are checked
here directly against the Aramaic passages.
''')

code('''
ch, vs = d.chapter.astype(int), d.verse.astype(int)
aram = (((d.book == "Daniel") & (((ch == 2) & (vs >= 4)) | ch.between(3, 7)))
        | ((d.book == "Ezra") & (((ch == 4) & (vs >= 8)) | (ch == 5) | ((ch == 6) & (vs <= 18))
                                 | ((ch == 7) & vs.between(12, 26))))
        | ((d.book == "Jeremiah") & (ch == 10) & (vs == 11))
        | ((d.book == "Genesis") & (ch == 31) & (vs == 47)))
print("analysis tokens inside an Aramaic passage:", int(aram.sum()))
for lx in [">TWN/", "XSN/", "MZWN/"]:
    s = d[d.lex == lx]
    print(f"  {lx:6s} {len(s):3d} tokens  {s.book.value_counts().to_dict()}")
''')

md('''
## 2. Reproduce step 3, then re-measure

The quantity is step 3's: the **share of the lexeme random-intercept variance**
that a lexeme-level code absorbs, morphology held as fixed effects, fit on
lexemes with n ≥ 3. The `original` row must reproduce step 3 (0.508 for the
origin alone, 0.723 for all three variables) before the others mean anything.

`coded only` repeats the measurement on the lexemes that **have** a code,
dropping the `uncertain` ones. That is the cleaner test of Freedman's rule
itself: as the reviewer moves frequent lexemes to `uncertain`, the `uncertain`
level grows into a heterogeneous bin, which absorbs variance of its own and so
blurs what the two real classes do.
''')

code('''
def lex_sd(extra, data, vc=None):
    vc = vc or {"lex": "0 + C(lex)"}
    fml = "plene ~ has_nme + has_prs" + ("" if not extra else " + " + " + ".join(
        f"C({e})" for e in extra))
    m = BinomialBayesMixedGLM.from_formula(fml, vc, data).fit_vb()
    return float(np.exp(m.vcp_mean[list(m.model.vcp_names).index("lex")]))

ve = lambda sd, base: 1 - sd ** 2 / base ** 2
base = lex_sd([], FIT)

rows = []
for name, col in CODINGS.items():
    t = FIT.assign(oo=FIT[col])
    lv = t.groupby("oo").lex.nunique()
    coded = t[t.oo != "uncertain"]
    b_c = lex_sd([], coded)
    rows.append({
        "coding": name,
        "a_shift": lv.get("a_shift", 0), "u_short": lv.get("u_short", 0),
        "uncertain": lv.get("uncertain", 0),
        "origin alone": ve(lex_sd(["oo"], t), base),
        "+ wf_class": ve(lex_sd(["wf_class", "oo"], t), base),
        "all three": ve(lex_sd(["wf_class", "oo", "sdbh_domain"], t), base),
        "coded only: lexemes": coded.lex.nunique(),
        "coded only: origin": ve(lex_sd(["oo"], coded), b_c),
    })
T = pd.DataFrame(rows).set_index("coding")
print(f"baseline lexeme SD {base:.3f} (step 3: 3.332)\\n")
print("lexemes per level in the fit set, and share of the lexeme variance explained:\\n")
print(T.to_string(float_format=lambda v: f"{v:.3f}"))

o = T.loc["original"]
assert abs(base - 3.332) < .002 and abs(o["origin alone"] - .508) < .002 \\
    and abs(o["+ wf_class"] - .717) < .002 and abs(o["all three"] - .723) < .002, \\
    "original coding does not reproduce step 3"
print("\\noriginal coding reproduces step 3 (0.508 / 0.717 / 0.723).")
''')

md('''
### 2.1 The same with the chapter modelled (step 4's specification)

Step 4 re-ran the origin's share with a chapter random effect beside the lexeme
one and got 0.512. Repeated here for the codings the paper can use.
''')

code('''
VC2 = {"lex": "0 + C(lex)", "chap": "0 + C(chap)"}
base2 = lex_sd([], FIT, VC2)
rows = []
for name in ["original", "reviewed", "strict"]:
    t = FIT.assign(oo=FIT[CODINGS[name]])
    rows.append({"coding": name, "origin alone (+ chapter)": ve(lex_sd(["oo"], t, VC2), base2)})
T2 = pd.DataFrame(rows).set_index("coding")
print(f"baseline lexeme SD with chapter modelled {base2:.3f} (step 4: 3.970)\\n")
print(T2.to_string(float_format=lambda v: f"{v:.3f}"))
assert abs(T2.loc["original"].iloc[0] - .512) < .002, "does not reproduce step 4"
''')

md('''
### 2.2 Robustness: n ≥ 5, and the overlap with word formation
''')

code('''
FIT5 = d[d.n_lex >= 5]
b5 = lex_sd([], FIT5)
def cramers_v(a, b):
    t = pd.crosstab(a, b)
    chi2 = stats.chi2_contingency(t, correction=False)[0]
    return np.sqrt((chi2 / t.values.sum()) / max(min(t.shape) - 1, 1))
rows = []
for name, col in CODINGS.items():
    rows.append({"coding": name,
                 "origin alone, n >= 5": ve(lex_sd(["oo"], FIT5.assign(oo=FIT5[col])), b5),
                 "Cramér's V with wf_class": cramers_v(C.wf_class, C[col])})
print(f"n >= 5: {len(FIT5)} tokens, {FIT5.lex.nunique()} lexemes, baseline SD {b5:.3f}\\n")
print(pd.DataFrame(rows).set_index("coding").to_string(float_format=lambda v: f"{v:.3f}"))
''')

md('''
### 2.3 Word formation in the paper's three classes (added 15 Dec 2026)

`wf_class` has six levels, and two of them are lexeme dummies in disguise:
`numeral` is *šālōš* alone and `uncertain` is, in the fit set, *ʿāwōn* and one
rare word. Both frequent words are exceptions to the rule, so those levels
"explain" them by naming them. The paper describes three classes: preformative
*m-*, suffix *-ôn*, and base noun or adjective. This cell measures what those
three explain, with the reviewed origin codes. **The paper quotes this table,
not the `all three` column above.**
''')

code('''
d["wf3"] = d.wf_class.where(d.wf_class.isin(["maqtol", "on_suffix"]), "base")
rows = {}
for lab, nmin in [("n >= 3", 3), ("n >= 5", 5)]:
    t = d[d.n_lex >= nmin].assign(oo=lambda x: x.o_origin_reviewed)
    b = lex_sd([], t)
    rows[lab] = {" + ".join(k): ve(lex_sd(v, t), b) for k, v in {
        ("origin",): ["oo"], ("formation",): ["wf3"], ("domain",): ["sdbh_domain"],
        ("origin", "formation"): ["wf3", "oo"],
        ("all three",): ["wf3", "oo", "sdbh_domain"]}.items()}
    rows[lab]["unexplained"] = 1 - rows[lab]["all three"]
T3 = pd.DataFrame(rows)
print(d[d.n_lex >= 3].groupby("wf3").lex.nunique().to_string(), "\\n")
print(T3.to_string(float_format=lambda v: f"{v:.4f}"))
''')

md('''
## 3. Where the rule fails, under the reviewed coding

Step 3's case for a lexical residue rested on lexemes that break the rule: \\*ā
yet defective, \\*u yet full. The reviewer's changes move several lexemes in and
out of those lists, so they are rebuilt here, with the reviewer's confidence
beside each code. `decided_by` says who set the reviewed code: the first review,
the second, or the authors. Where the authors overrode the reviewer (*qārôb*)
the confidence is shown as "—", because the reviewer's grade belonged to the
code that was overridden.
''')

code('''
per = (d.groupby(["lex", "translit", "gloss"]).plene.agg(n="size", k="sum", rate="mean")
         .reset_index().merge(C[["lex", "o_origin", "o_origin_reviewed", "o_review_confidence",
                                 "o_review_round2", "o_author_decision"]], on="lex"))
# who set the reviewed code; for an authors' decision the confidence column is
# the reviewer's grade of the code the authors overrode, so it is blanked
per["decided_by"] = np.select(
    [per.o_author_decision != "", per.o_review_round2.str.startswith("authors'"),
     per.o_review_round2.str.startswith("round 2") & (per.o_origin_reviewed != per.o_origin)],
    ["authors", "authors", "review 2"], "review 1")
per.loc[per.o_author_decision != "", "o_review_confidence"] = "—"
p5 = per[per.n >= 5]
for o in ["a_shift", "u_short"]:
    g = p5[p5.o_origin_reviewed == o]
    print(f"{o}: {len(g)} lexemes with n >= 5, median rate {g.rate.median():.2f}, "
          f"IQR {g.rate.quantile(.25):.2f}–{g.rate.quantile(.75):.2f}")
cols = ["translit", "gloss", "n", "rate", "o_origin", "o_review_confidence", "decided_by"]
print("\\n*ā (reviewed) yet written defectively — n >= 5, rate < 0.5:")
print(p5[(p5.o_origin_reviewed == "a_shift") & (p5.rate < .5)].sort_values("rate")[cols]
      .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
print("\\n*u (reviewed) yet written predominantly full — n >= 5, rate > 0.5:")
print(p5[(p5.o_origin_reviewed == "u_short") & (p5.rate > .5)].sort_values("rate")[cols]
      .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
print("\\nfrequent lexemes the review moved to uncertain (n >= 5):")
print(p5[(p5.o_origin_reviewed == "uncertain") & (p5.o_origin != "uncertain")]
      .sort_values("n", ascending=False)[cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
''')

code('''
pair = per[per.lex.isin([">DWN/", "CLWM/", "<WN/", "CLC/"])]
print("the pair, and the two other frequent *ā-defective lexemes, with the reviewer's grading:\\n")
print(pair.sort_values("rate")[["translit", "n", "rate", "o_origin_reviewed", "o_review_confidence"]]
      .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
''')

md('''
## 4. Figure

Step 3's Fig. C1a, redrawn on the reviewed coding. Lexemes with n ≥ 5; point
size grows with token count; the bar is the class median. The notebook copy has
a title; the paper copy, `results/figures/paper_fig_o_origin.png`, has none.
''')

code('''
order = ["a_shift", "u_short", "uncertain"]
LAB = {"a_shift": "ō < *ā", "u_short": "ō < short *u", "uncertain": "uncertain"}
fig, ax = plt.subplots(figsize=(7.6, 5.0))
XY = {}                                   # label each point where it was drawn
for i, o in enumerate(order):
    g = p5[p5.o_origin_reviewed == o]
    x = np.random.default_rng(3).normal(i, .07, len(g))
    ax.scatter(x, g.rate, s=18 + 22 * np.log10(g.n), color=OCOL[o],
               edgecolor=INK, lw=.5, alpha=.9, zorder=3)
    ax.hlines(g.rate.median(), i - .3, i + .3, color=INK, lw=2, zorder=2)
    XY.update({t: (xx, r) for t, xx, r in zip(g.translit, x, g.rate)})
ax.set_xticks(range(3))
ax.set_xticklabels([f"{LAB[o]}\\n({(p5.o_origin_reviewed == o).sum()} lexemes)" for o in order])
ax.set_ylabel("rate of full spelling"); ax.set_ylim(-.05, 1.05)
ax.grid(axis="x", visible=False)
for lx, dx, dy in [("ʾādôn", -9, 0), ("šālōš", 9, 4), ("ʿāwōn", 9, -4), ("šālôm", -14, 0),
                   ("gādôl", 9, 0), ("qāṭōn", 0, 12), ("ʿārôm", -9, 0), ("qārôb", 9, 0), ("māʿôz", 9, 0),
                   ("mātôq", 9, 0), ("ṭāhōr", -9, 0)]:
    if lx in XY:
        ax.annotate(lx, XY[lx], xytext=(dx, dy), textcoords="offset points",
                    fontsize=9, fontweight="bold", va="center",
                    ha="left" if dx > 0 else "right" if dx < 0 else "center")
plt.tight_layout()
fig.savefig("results/figures/paper_fig_o_origin.png", dpi=300, bbox_inches="tight")
ax.set_title("Fig. C1r  Rate of full spelling by origin of the ō, reviewed coding (n ≥ 5)",
             loc="left", fontsize=11)
plt.tight_layout(); plt.show()
''')

md('''
## 5. What the review changes

**The headline survives both rounds of review: the origin of the ō still
accounts for close to half of the between-lexeme variance.** 0.508 on the
original coding, **0.465** on the reviewed one, 0.477 on the strict,
high-confidence-only one, and 0.509 with *māʿôz* set aside. With the chapter
modelled, step 4's specification: 0.512 → **0.477**, strict 0.490. On the
lexemes that actually carry a code it is 0.507 reviewed and 0.614 strict, the
latter on only 28 lexemes.

**At n ≥ 5 the share is lower, 0.336 reviewed** (0.407 original, 0.387 strict,
0.379 with *māʿôz* uncertain). That is the least favourable reading and belongs
beside the main figure, not in place of it.

**What the second round moved.** Of the changes since the first round, only *ʾāḥôr*
(41 tokens), *gārôn* (7) and *qārôb* (76) reach the n ≥ 3 fit. *ʿārôd*,
*yārôq*, *ṣāḥōr* (one token each) and *yāgôr* (two) are too rare to enter it, so
they change the coding table and Cramér's V but none of the variance shares. The fall from the first round's 0.476 to 0.465 comes mostly
from *qārôb*: 76 tokens, 0.67 full, now coded \\*u, where it adds to the
exceptions instead of to the rule. In the strict coding the drop is larger
(0.515 → 0.477), because *qārôb* is the one high-confidence code that changed
sides.

**The review decouples origin from word formation.** Cramér's V with `wf_class`
falls from 0.653 to 0.520 (0.435 strict), because most of the demoted codes were
*maqtōl* and *-ôn* nouns that had been coded \\*ā *by formation*. Origin is
less of a second name for formation than step 3 said. The two together explain
0.705 reviewed and 0.722 strict, against 0.717 original. On those six
formation classes 27% of the lexical variance survives all three variables (24%
strict), but that figure leans on two near-singleton classes. **With the paper's
three classes about a third survives: 32%, and 39% at n ≥ 5** (§2.3).

**The exceptions are the stronger result after review, not the weaker.** Of the
four \\*ā lexemes written mostly defectively, three are graded *high* confidence
(*ʾādôn* 0.07, *šālōš* 0.10, *ʾātôn* 0.38). The fourth is *ʿāwōn* (0.02 on 230
tokens), graded *moderate* and newly coded. On the \\*u side, *ʿārôm* (0.69) is
high, *māʿôz* (0.79) moderate, and the first review adds *mātôq*, written full in
all 12 occurrences. **The authors' decision adds *qārôb* (0.67 on 76 tokens)**,
the most frequent \\*u-yet-full lexeme in the set. That decision goes against
the reviewer, who graded a_shift *high* and in the second round rejected the
same \\*qatul reconstruction for *gādôl*. It rests on Blau, who is independent of
Fox and Huehnergard. *ṭāhōr* (0.80) leaves the lists for `uncertain`, and so does
*ʿārōb*. The flagship pair is cited to the literature: *ʾādôn* to an extended
Common Semitic \\*ʾadān- (AHD), *šālôm* to GKC §84a k with Arabic *salām*.

**Limits.** 42 of the 70 non-`uncertain` codes are graded *moderate*, chiefly
weak-root *m*-nouns whose \\*ā the reviewer calls secondary rather than
inherited, and the five codes the second round settled. The two-way split
therefore flattens a distinction the reviewer considers real. The \\*qatul
question for *gādôl*, *qādôš*, *rāḥôq* and *ṭāhōr* is open between the reviewer
and Fox/Huehnergard. Coding those as \\*u would put four frequent, mostly-full
adjectives on the \\*u side (*gādôl* 0.76 on 523 tokens, *qādôš* 0.68, *rāḥôq*
0.73, *ṭāhōr* 0.80). That reading has not been
run. `wf_class` was not reviewed. *nākôn* (possibly a niphal participle) and
*šātōt* (whose ō may be the plural ending) may not belong in the set at all;
both are hapaxes and outside the n ≥ 3 fit.
''')

nb = nbformat.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"display_name": "Python 3 (ipykernel)", "language": "python",
                             "name": "python3"}
NotebookClient(nb, timeout=3600, kernel_name="python3",
               resources={"metadata": {"path": "src"}}).execute()
nbformat.write(nb, NB)
for c in nb.cells:
    if c.cell_type == "code":
        for o in c.outputs:
            if o.output_type == "stream":
                print(o.text)
            elif o.output_type == "error":
                print("ERROR", o.ename, o.evalue)
