# -*- coding: utf-8 -*-
"""Book groups in the MT, word by word: analysis and paper figures (3 Dec 2026).

Answers the question whether the paper covers the variation between groups of
books in the MT well enough. Step 4 treats book group as one fixed effect per
group; this script asks whether that effect differs from word to word, and in
the way diffusion predicts. Same token base as step 4 (4,288 MT tokens of the
a-o words, ō slot), same book groups, same chapter-grouped CV and the same
mixed-model machinery.

    1  reproduces step 4's published numbers before anything new
    2  lexeme x book group interaction: CV gain (chapter-grouped folds, L2) and
       a lexeme-by-group variance component in the mixed model
    3  which words move between the Pentateuch and the rest of the MT, and
       whether the movers are the words the SP fills (paired MT->SP rates)
    4  Former Prophets vs core LBH word by word (is the order beyond the
       Pentateuch real?)
    5  leave-one-book-out on step 4's +3.22 (Pentateuch vs core LBH)
       (in 5 and 6 Samuel, Kings and Chronicles are one book each)
    6  books raw vs adjusted for lexeme, morphology and chapter -- Tov's
       "generally later = fuller"
    7  (9 Dec 2026) is the shift only the disputed stative adjectives? Nouns
       with undisputed *a vs adjectives, bare vs affixed, absolute state from BHSA

Writes results/figures/paper_fig_bookgroup_movers.png and
results/figures/paper_fig_books_adjusted.png (no titles: the caption is in the
document) and results/bookgroup_numbers.txt with every number quoted in
paper/section_book_groups.docx.

Run with the hebrew_spelling interpreter, from anywhere.
"""
import os, sys, re, warnings
warnings.filterwarnings("ignore")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.chdir(ROOT); sys.path.insert(0, os.path.join(ROOT, "src"))
import numpy as np, pandas as pd
import matplotlib as mpl, matplotlib.pyplot as plt
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import log_loss
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM
from qatol_set import rec_blocks   # reconstruction rule of 14 Dec 2026

mpl.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "axes.edgecolor": "#ababab",
    "axes.linewidth": 0.8, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.7,
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 10, "legend.frameon": False})
PLENE, DEFEC, INK, MUTE = "#1f6f8b", "#c0553f", "#33383d", "#9aa3ab"

OUT = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s); OUT.append(s)

# ---- data: step 4's construction, verbatim ---------------------------------
ROW = re.compile(r"^(\S+)\s+(\S+)\s+(\S+)\s+(subs|adjv)\s+(plene|defective)\s+(\d+)\s+(.*\S)\s*$")
VOC, LEXSET = {}, set()
for l in open("results/qatol_xaxox_lexemes_bhsa.txt", encoding="utf-8"):
    m = ROW.match(l)
    if m:
        LEXSET.add(m.group(1)); VOC[m.group(1)] = m.group(2)
CONS = {">": "ʾ", "B": "b", "G": "g", "D": "d", "H": "h", "W": "w", "Z": "z", "X": "ḥ",
        "V": "ṭ", "J": "y", "K": "k", "L": "l", "M": "m", "N": "n", "S": "s", "<": "ʿ",
        "P": "p", "Y": "ṣ", "Q": "q", "R": "r", "C": "š", "F": "ś", "T": "t"}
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
TR = {l: translit(v) for l, v in VOC.items()}
TR["<WN/"] = "ʿāwōn"   # voc_lex has no holem sign for this one (as in the witness figures)

raw = pd.read_csv("nouns_adjectives_incl_no_variation.csv", sep="\t", dtype=str,
                  keep_default_na=False, low_memory=False)
q = raw[raw.lex.isin(LEXSET) & (raw.type == "last")].copy()
q["plene"] = q.has_vowel_letter.astype(int)
for c in ["has_prs", "has_nme", "has_hloc", "has_prefix"]:
    q[c] = q[c].astype(int)
q["chap"] = q.book + " " + q.chapter
q["tf_int"] = q.tf_id.astype(int)
PENT = ["Genesis", "Exodus", "Leviticus", "Numbers", "Deuteronomy"]
FPRO = ["Joshua", "Judges", "1_Samuel", "2_Samuel", "1_Kings", "2_Kings"]
LBH = ["Esther", "Daniel", "Ezra", "Nehemiah", "1_Chronicles", "2_Chronicles"]
GROUPS = ["Pentateuch", "Former Prophets", "Rest", "Core LBH"]
bg = lambda b: ("Pentateuch" if b in PENT else "Former Prophets" if b in FPRO
                else "Core LBH" if b in LBH else "Rest")
q["book_group"] = pd.Categorical(q.book.map(bg), categories=GROUPS, ordered=True)
d = q[q.scroll == "MT"].copy()
assert (len(d), d.lex.nunique(), d.chap.nunique()) == (4288, 100, 856)
d["lexbg"] = d.lex + "|" + d.book_group.astype(str)
d["pent"] = (d.book_group == "Pentateuch").astype(int)
# Samuel, Kings and Chronicles count as one book each (authors' decision, 3 Dec
# 2026) wherever the BOOK is the unit (sections 5-6, Figure 6). Chapters keep the
# original book in their key, so 1 Sam 1 and 2 Sam 1 stay two chapters.
MERGE = {"1_Samuel": "Samuel", "2_Samuel": "Samuel", "1_Kings": "Kings",
         "2_Kings": "Kings", "1_Chronicles": "Chronicles", "2_Chronicles": "Chronicles"}
d["bookm"] = d.book.replace(MERGE)
GROUP_OF = d.groupby("bookm").book_group.first().astype(str).to_dict()

def vb(fml, vc, data):
    return BinomialBayesMixedGLM.from_formula(fml, vc, data).fit_vb()
def fe(m, name):
    i = list(m.model.exog_names).index(name)
    return float(np.asarray(m.fe_mean)[i]), float(np.asarray(m.fe_sd)[i])
def vcsd(m, k):
    return float(np.exp(m.vcp_mean[list(m.model.vcp_names).index(k)]))

# ---- 1. reproduce step 4 ------------------------------------------------------
FML = ('plene ~ has_nme + has_prs + has_hloc + has_prefix '
       '+ C(book_group, Treatment(reference="Pentateuch"))')
VC2 = {"lex": "0 + C(lex)", "chap": "0 + C(chap)"}
m2 = vb(FML, VC2, d)
BGN = lambda g: f'C(book_group, Treatment(reference="Pentateuch"))[T.{g}]'
ref = {g: fe(m2, BGN(g))[0] for g in GROUPS[1:]}
say("1. step 4 reproduced (lexeme + chapter):",
    ", ".join(f"{g} {v:+.3f}" for g, v in ref.items()))
assert [round(ref[g], 2) for g in GROUPS[1:]] == [1.93, 2.73, 3.17]

two = d[d.book_group.isin(["Pentateuch", "Core LBH"])].copy()
two["late"] = (two.book_group == "Core LBH").astype(int)
F2 = "plene ~ has_nme + has_prs + late"
late_all = fe(vb(F2, VC2, two), "late")
say(f"   core LBH vs Pentateuch {late_all[0]:+.3f} (sd {late_all[1]:.3f})")
assert round(late_all[0], 2) == 3.22

# ---- 2. does the book-group effect differ by word? -------------------------
# (a) CV: chapter-grouped 10-fold, L2 C=1, exactly step 4's set-up, with and
#     without lexeme x book-group dummies.
def X_of(t, inter):
    parts = [pd.get_dummies(t.lex, prefix="lex"), t[["has_nme", "has_prs", "has_hloc"]],
             t[["has_prefix"]], pd.get_dummies(t.book_group.astype(str), prefix="bg")]
    if inter:
        parts.append(pd.get_dummies(t.lexbg, prefix="lxg"))
    return pd.concat(parts, axis=1).astype(float).values
def cv(t, inter):
    X, y = X_of(t, inter), t.plene.values
    ll = []
    for tr, te in GroupKFold(n_splits=10).split(X, y, groups=t.chap.values):
        mdl = LogisticRegression(C=1.0, max_iter=5000).fit(X[tr], y[tr])
        ll.append(log_loss(y[te], np.clip(mdl.predict_proba(X[te])[:, 1], 1e-6, 1 - 1e-6),
                           labels=[0, 1]))
    return float(np.mean(ll))
ll_add, ll_int = cv(d, False), cv(d, True)
say(f"2a. CV log-loss additive {ll_add:.4f}, + lexeme x book group {ll_int:.4f}, "
    f"gain {ll_add - ll_int:+.4f}")

# (b) mixed model: a third variance component, one deviation per lexeme-in-group
m3 = vb(FML, {**VC2, "lexbg": "0 + C(lexbg)"}, d)
say(f"2b. variance components with lexeme x group: lexeme {vcsd(m3, 'lex'):.2f}, "
    f"lexeme-in-group {vcsd(m3, 'lexbg'):.2f}, chapter {vcsd(m3, 'chap'):.2f} "
    f"(without it: lexeme {vcsd(m2, 'lex'):.2f}, chapter {vcsd(m2, 'chap'):.2f})")
say("    book-group means with it: " +
    ", ".join(f"{g} {fe(m3, BGN(g))[0]:+.2f}" for g in GROUPS[1:]))

# ---- 3. which words move between the Pentateuch and the rest of the MT -----
MIN = 5
t = d.groupby(["lex", "pent"]).plene.agg(["size", "mean"]).unstack("pent")
t.columns = [f"{a}_{'P' if b else 'R'}" for a, b in t.columns]
mv = t[(t.size_P >= MIN) & (t.size_R >= MIN)].copy()
mv["shift"] = mv.mean_R - mv.mean_P
mv["tr"] = [TR[l] for l in mv.index]
# bare stems (no suffix, ending or he locale): the same words, morphology held constant
b = d[(d.has_prs + d.has_nme + d.has_hloc) == 0]
tb = b.groupby(["lex", "pent"]).plene.agg(["size", "mean"]).unstack("pent")
mv["bare_P"], mv["bare_R"] = tb[("mean", 1)], tb[("mean", 0)]
mv["bare_nP"], mv["bare_nR"] = tb[("size", 1)], tb[("size", 0)]
# per-word test, Fisher exact, Pentateuch vs rest
mv["p"] = [stats.fisher_exact([[r.mean_P * r.size_P, r.size_P - r.mean_P * r.size_P],
                               [r.mean_R * r.size_R, r.size_R - r.mean_R * r.size_R]])[1]
           for r in mv.itertuples()]
mv["mid"] = (mv.mean_P.between(.2, .8)) | (mv.mean_R.between(.2, .8))
say(f"3. {len(mv)} lexemes with >= {MIN} tokens in the Pentateuch and in the rest of the MT")
say(mv.sort_values("mean_P")[["tr", "size_P", "mean_P", "size_R", "mean_R", "shift",
                               "bare_P", "bare_R", "p"]]
    .to_string(float_format=lambda v: f"{v:.2f}"))
up = mv[(mv["shift"] > 0) & (mv.p < .05)]; dn = mv[(mv["shift"] < 0) & (mv.p < .05)]
say(f"   significant (Fisher p < .05): {len(up)} fuller outside the Pentateuch, "
    f"{len(dn)} fuller inside it: {', '.join(dn.tr)}")
ends = mv[((mv.mean_P >= .8) & (mv.mean_R >= .8)) | ((mv.mean_P <= .2) & (mv.mean_R <= .2))]
say(f"   at the same end in both (both >= .8 or both <= .2): {len(ends)}: {', '.join(ends.tr)}")
# sign test over words, with ties dropped
k_up, k_dn = int((mv["shift"] > 0).sum()), int((mv["shift"] < 0).sum())
say(f"   sign over words: {k_up} up, {k_dn} down, binomial p "
    f"{stats.binomtest(k_up, k_up + k_dn).pvalue:.2g}")

# ... and the SP: pair MT Pentateuch tokens with SP tokens of the same verse
ODD = set(zip(*[raw.loc[raw.lex.isin(LEXSET) & (raw.type == "first")
                        & (raw.has_vowel_letter == "1"), c] for c in ("tf_id", "scroll")]))
qq = q[~rec_blocks(q.rec_signs_stem)].copy()
qq = qq[~pd.Series(list(zip(qq.tf_id, qq.scroll)), index=qq.index).isin(ODD)]
KEY = ["book", "chapter", "verse", "lex"]
def pair_up(a, b_, na, nb):
    A = a.sort_values("tf_int").copy(); A["occ"] = A.groupby(["scroll"] + KEY).cumcount()
    B = b_.sort_values("tf_int").copy(); B["occ"] = B.groupby(["scroll"] + KEY).cumcount()
    return A[KEY + ["occ", "plene"]].merge(B[KEY + ["occ", "plene"]], on=KEY + ["occ"],
                                           suffixes=("_" + na, "_" + nb))
sp = pair_up(qq[qq.scroll == "MT"], qq[qq.scroll == "SP"], "MT", "SP")
assert len(sp) == 961
sp_w = sp.groupby("lex").agg(pairs=("plene_SP", "size"), mt=("plene_MT", "mean"),
                             sp=("plene_SP", "mean"))
sp_w = sp_w[sp_w.pairs >= MIN]
j = mv.join(sp_w, how="inner")
j["sp_shift"] = j.sp - j.mt
rho = stats.spearmanr(j["shift"], j["sp_shift"])
say(f"   SP: {len(j)} of these words have >= {MIN} MT-SP pairs. Spearman between the "
    f"Pentateuch->rest-of-MT shift and the MT->SP shift: rho {rho.statistic:+.2f}, "
    f"p {rho.pvalue:.3g}")
say(j.sort_values("shift")[["tr", "mean_P", "mean_R", "shift", "pairs", "mt", "sp", "sp_shift"]]
    .to_string(float_format=lambda v: f"{v:.2f}"))
movers_both = j[(j["shift"] >= .2) & (j.sp_shift >= .2)]
say(f"   words that move >= 0.20 both in the MT outside the Pentateuch and in the SP: "
    f"{len(movers_both)} of {len(j)}: {', '.join(movers_both.tr)}")

# ... and form by form. The Pentateuch uses some of these words more often with
# affixes, so a raw shift could be composition. Standardise the rest of the MT to
# each word's Pentateuchal form mix (bare / nominal ending / suffix / he locale).
d["form"] = np.select([d.has_hloc == 1, d.has_prs == 1, d.has_nme == 1],
                      ["hloc", "prs", "nme"], "bare")
std = {}
for l in mv.index:
    g = d[d.lex == l]
    P_ = g[g.pent == 1].form.value_counts(normalize=True)
    R_ = g[g.pent == 0].groupby("form").plene.mean()
    ok = [f for f in P_.index if f in R_.index]
    std[l] = (P_[ok] * R_[ok]).sum() / P_[ok].sum() if ok else np.nan
mv["std_shift"] = pd.Series(std) - mv.mean_P
j["std_shift"] = mv.std_shift
say(f"3b. form-standardised shift: {int((mv.std_shift > .1).sum())} words >= +0.10, "
    f"{int((mv.std_shift < -.1).sum())} <= -0.10; vs MT->SP shift rho "
    f"{stats.spearmanr(j.std_shift, j.sp_shift).statistic:+.2f}, "
    f"p {stats.spearmanr(j.std_shift, j.sp_shift).pvalue:.3g}")
say(mv.sort_values("std_shift")[["tr", "mean_P", "mean_R", "shift", "std_shift"]]
    .to_string(float_format=lambda v: f"{v:.2f}"))
for l in ["YPWN/", ">XWT/", "RYWN/", "LCWN/", "KBWD/", "GDWL/", ">TWN/"]:
    g = d[d.lex == l]
    t_ = g.groupby(["form", "pent"]).plene.agg(["size", "sum"]).unstack("pent").fillna(0)
    say(f"   {TR[l]}: " + "; ".join(
        f"{f} P {int(r[('sum', 1)])}/{int(r[('size', 1)])} R {int(r[('sum', 0)])}/{int(r[('size', 0)])}"
        for f, r in t_.iterrows()))

# ---- 4. beyond the Pentateuch: Former Prophets vs core LBH ------------------
fl = d[d.book_group.isin(["Former Prophets", "Core LBH"])].copy()
fl["late"] = (fl.book_group == "Core LBH").astype(int)
fl_eff = fe(vb(F2, VC2, fl), "late")
say(f"4. core LBH vs Former Prophets, lexeme + chapter controlled: {fl_eff[0]:+.2f} "
    f"[{fl_eff[0] - 1.96 * fl_eff[1]:.2f}, {fl_eff[0] + 1.96 * fl_eff[1]:.2f}]")
t4 = fl.groupby(["lex", "late"]).plene.agg(["size", "mean"]).unstack("late")
t4 = t4[(t4[("size", 0)] >= MIN) & (t4[("size", 1)] >= MIN)]
dd = t4[("mean", 1)] - t4[("mean", 0)]
say(f"   words with >= {MIN} in both: {len(t4)}; fuller in LBH {int((dd > 0).sum())}, "
    f"fuller in FP {int((dd < 0).sum())}, equal {int((dd == 0).sum())}")
say("   " + ", ".join(f"{TR[l]} {t4.loc[l, ('mean', 0)]:.2f}->{t4.loc[l, ('mean', 1)]:.2f}"
                      for l in dd.sort_values().index))
nochr = fl[~fl.book.isin(["1_Chronicles", "2_Chronicles"])]
say(f"   without Chronicles: {fe(vb(F2, VC2, nochr), 'late')[0]:+.2f}")

# ---- 5. leave one book out: Pentateuch vs core LBH --------------------------
rows = []
two["bookm"] = two.book.replace(MERGE)
for bk in pd.unique(two.bookm):
    e = fe(vb(F2, VC2, two[two.bookm != bk]), "late")
    rows.append((bk, e[0]))
lobo = pd.DataFrame(rows, columns=["dropped", "late"])
say("5. leave one book out, core LBH vs Pentateuch: " +
    ", ".join(f"{r.dropped} {r.late:+.2f}" for r in lobo.itertuples()))
say(f"   range {lobo.late.min():+.2f} .. {lobo.late.max():+.2f}")
chr_out = fe(vb(F2, VC2, two[~two.book.isin(["1_Chronicles", "2_Chronicles"])]), "late")
say(f"   without Chronicles: {chr_out[0]:+.2f} "
    f"[{chr_out[0] - 1.96 * chr_out[1]:.2f}, {chr_out[0] + 1.96 * chr_out[1]:.2f}]")

# ---- 6. books, raw and adjusted ----------------------------------------------
# book as a random effect beside lexeme and chapter (chapter nests in book; the
# book effect is the shared part of its chapters), no book-group term at all.
mb = vb("plene ~ has_nme + has_prs + has_hloc + has_prefix",
        {"lex": "0 + C(lex)", "chap": "0 + C(chap)", "book": "0 + C(bookm)"}, d)
names = mb.model.vc_names
idx = [i for i, n in enumerate(names) if n.startswith("C(bookm)[")]
adj = pd.Series(np.asarray(mb.vc_mean)[idx],
                index=[names[i][len("C(bookm)["):-1] for i in idx])
adj_sd = pd.Series(np.asarray(mb.vc_sd)[idx], index=adj.index)
bk = d.groupby("bookm").plene.agg(n="size", raw="mean")
bk["adj"], bk["adj_sd"] = adj, adj_sd
bk["group"] = [GROUP_OF[x] for x in bk.index]
say(f"6. book SD {vcsd(mb, 'book'):.2f}, lexeme {vcsd(mb, 'lex'):.2f}, chapter {vcsd(mb, 'chap'):.2f}")
def overlap(col):
    P = bk.loc[bk.group == "Pentateuch", col]; L = bk.loc[bk.group == "Core LBH", col]
    below = [x for x in L.index if L[x] < P.max()]
    return P.max(), len(L), below
for col in ["raw", "adj"]:
    pmax, nL, below = overlap(col)
    say(f"   {col}: LBH books below the fullest Pentateuch book: {len(below)} of {nL} "
        f"({', '.join(below) or 'none'})")
rho_ra = stats.spearmanr(bk.raw, bk.adj)
say(f"   raw vs adjusted rank correlation over {len(bk)} books: rho {rho_ra.statistic:.2f}")
say(bk.sort_values("adj")[["group", "n", "raw", "adj", "adj_sd"]]
    .to_string(float_format=lambda v: f"{v:.2f}"))
rest = bk[bk.group == "Rest"]
say(f"   'Rest' spans raw {rest.raw.min():.2f}-{rest.raw.max():.2f}, "
    f"adjusted {rest.adj.min():+.2f} to {rest.adj.max():+.2f}")

# ---- 7. is the shift only the disputed stative adjectives? (9 Dec 2026) ------
# The movers include gadol, qados, rahoq, qarob: adjectives that Fox and
# Huehnergard reconstruct as *qatul with an ō that merged with ō < *ā by analogy.
# Rival: the Pentateuch's defective spellings record a vowel that had not yet
# merged, so the shift is phonology, not spelling. Two checks:
#   (a) do nouns whose ō is *ā by every account (reviewer: a_shift, high) shift
#       as well? Their vowel never changed category.
#   (b) where do the adjectives shift: bare (absolute: stressed ō under any
#       reconstruction) or affixed? And are they *u-like in the Pentateuch?
# Model per class: lexeme + chapter intercepts, suffix terms, and the shift
# outside the Pentateuch estimated separately for bare and affixed tokens.
cod7 = (pd.read_csv("results/qatol_lexeme_coding.tsv", sep="\t", dtype=str,
                    keep_default_na=False).drop_duplicates("lex").set_index("lex"))
SPOS = {m_.group(1): m_.group(4) for l in open("results/qatol_xaxox_lexemes_bhsa.txt",
        encoding="utf-8") if (m_ := ROW.match(l))}
d["pos"] = d.lex.map(SPOS)
d["orig"], d["conf"] = d.lex.map(cod7.o_origin_reviewed), d.lex.map(cod7.o_review_confidence)
d["aff"] = (d.form != "bare").astype(int)
d["rest"] = 1 - d.pent
d["rest_bare"], d["rest_aff"] = d.rest * (1 - d.aff), d.rest * d.aff
F7 = "plene ~ has_nme + has_prs + has_hloc + rest_bare + rest_aff"
W22 = set(mv.index)
SETS7 = {"adjectives (22 words)": d[d.lex.isin(W22) & (d.pos == "adjv")],
         "nouns (22 words)": d[d.lex.isin(W22) & (d.pos == "subs")],
         "nouns, *a high (22 words)": d[d.lex.isin(W22) & (d.pos == "subs")
                                        & (d.orig == "a_shift") & (d.conf == "high")],
         "adjectives (all)": d[d.pos == "adjv"], "nouns (all)": d[d.pos == "subs"]}
R7 = {}
say("7. Pentateuch -> rest shift by word class, bare vs affixed (lexeme + chapter controlled)")
for k_, s_ in SETS7.items():
    m_ = vb(F7, VC2, s_)
    rb, ra = fe(m_, "rest_bare"), fe(m_, "rest_aff")
    R7[k_] = (round(rb[0], 2), round(ra[0], 2))
    say(f"   {k_:26s} {len(s_):5d} tokens, {s_.lex.nunique():3d} lexemes: bare {rb[0]:+.2f} "
        f"[{rb[0] - 1.96 * rb[1]:.2f}, {rb[0] + 1.96 * rb[1]:.2f}], affixed {ra[0]:+.2f} "
        f"[{ra[0] - 1.96 * ra[1]:.2f}, {ra[0] + 1.96 * ra[1]:.2f}]")
say("   " + ", ".join(sorted(TR[l] for l in SETS7["nouns, *a high (22 words)"].lex.unique())))
# (b) bare adjectives: state from BHSA (the CSV has none), absolute only
from tf.fabric import Fabric
_st = Fabric(locations=os.path.expanduser("~/github/etcbc/bhsa/tf/2021"),
             silent="deep").load("st", silent="deep").F.st
ba = SETS7["adjectives (22 words)"].query("aff == 0").copy()
ba["st"] = [_st.v(int(x)) for x in ba.tf_id]
n_abs_P, n_P = int(((ba.pent == 1) & (ba.st == "a")).sum()), int((ba.pent == 1).sum())
ba = ba[ba.st == "a"]
mba = fe(vb("plene ~ rest", VC2, ba), "rest")
say(f"   bare adjectives in the Pentateuch: {n_abs_P} of {n_P} absolute. Absolute only: "
    f"shift {mba[0]:+.2f} [{mba[0] - 1.96 * mba[1]:.2f}, {mba[0] + 1.96 * mba[1]:.2f}]")
tba = ba.groupby(["lex", "pent"]).plene.agg(["size", "sum"]).unstack("pent")
say("   absolute bare, Pentateuch -> rest: " + "; ".join(
    f"{TR[l]} {int(r[('sum', 1)])}/{int(r[('size', 1)])} -> {int(r[('sum', 0)])}/{int(r[('size', 0)])}"
    for l, r in tba.iterrows()))
for l in ["KBWD/", "LCWN/", ">XWT/", "RYWN/"]:
    g = d[(d.lex == l)]
    a_ = g[g.aff == 1].groupby("pent").plene.agg(["size", "sum"])
    say(f"   {TR[l]} affixed: Pentateuch {int(a_.loc[1, 'sum'])}/{int(a_.loc[1, 'size'])}, "
        f"rest {int(a_.loc[0, 'sum'])}/{int(a_.loc[0, 'size'])}")
assert R7 == {"adjectives (22 words)": (2.91, 2.74), "nouns (22 words)": (1.74, 2.98),
              "nouns, *a high (22 words)": (1.61, 2.45), "adjectives (all)": (2.80, 2.62),
              "nouns (all)": (2.01, 2.90)}, R7
assert (n_abs_P, n_P, round(mba[0], 2)) == (184, 185, 3.75)

# ---- figure A: movers inside the MT, with the SP beside them ----------------
order = mv.sort_values(["mean_P", "mean_R"]).index.tolist()
fig = plt.figure(figsize=(10.6, 0.30 * len(order) + 1.6))
gs = fig.add_gridspec(1, 2, width_ratios=[1, 1], wspace=.05)
a0 = fig.add_subplot(gs[0]); a1 = fig.add_subplot(gs[1], sharey=a0)
y = np.arange(len(order))
def arrows(ax, xs, ys, ns=None):
    for yi, (a_, b_) in zip(y, zip(xs, ys)):
        if np.isnan(a_) or np.isnan(b_):
            continue
        if abs(b_ - a_) > 1e-9:
            ax.annotate("", xy=(b_, yi), xytext=(a_, yi),
                        arrowprops=dict(arrowstyle="-|>", lw=1.5,
                                        color=PLENE if b_ >= a_ else DEFEC, alpha=.85))
        ax.scatter([a_], [yi], s=30, color=MUTE, edgecolor=INK, lw=.6, zorder=3)
        ax.scatter([b_], [yi], s=34, color=PLENE, edgecolor=INK, lw=.6, zorder=3)
    if ns is not None:
        for yi, nn in zip(y, ns):
            if not np.isnan(nn):
                ax.text(1.27, yi, f"{int(nn)}", ha="right", va="center", fontsize=8.5, color=MUTE)
        ax.text(1.27, len(order) - .2, "n", ha="right", va="bottom", fontsize=8.5, color=MUTE)
arrows(a0, mv.loc[order, "mean_P"], mv.loc[order, "mean_R"],
       (mv.loc[order, "size_P"] + mv.loc[order, "size_R"]).astype(float))
spx = sp_w.reindex(order)
arrows(a1, spx.mt, spx.sp, spx.pairs.astype(float))
a0.set_yticks(y); a0.set_yticklabels(mv.loc[order, "tr"], fontsize=10)
a1.tick_params(axis="y", labelleft=False)
for ax, ttl in [(a0, "(a) MT: Pentateuch → rest of the MT"),
                (a1, "(b) Same verses: MT Pentateuch → SP")]:
    ax.set_xlim(-.05, 1.3); ax.set_xticks([0, .5, 1]); ax.set_ylim(-.7, len(order) - .3)
    ax.set_xlabel("rate of full spelling", fontsize=10)
    ax.set_title(ttl, loc="left", fontsize=11); ax.grid(axis="y", visible=False)
from matplotlib.lines import Line2D
a1.legend(handles=[Line2D([], [], marker="o", ls="", color=MUTE, mec=INK, label="MT Pentateuch"),
                   Line2D([], [], marker="o", ls="", color=PLENE, mec=INK,
                          label="rest of MT (a) / SP (b)")],
          fontsize=9, loc="upper left")
fig.savefig("results/figures/paper_fig_bookgroup_movers.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# ---- figure B: books, raw against adjusted ----------------------------------
GC = {"Pentateuch": DEFEC, "Core LBH": PLENE, "Former Prophets": INK, "Rest": MUTE}
MK = {"Pentateuch": "s", "Core LBH": "D", "Former Prophets": "o", "Rest": "o"}
fig, axs = plt.subplots(1, 2, figsize=(10.6, 8.2), sharey=False)
for ax, col, ttl, xl in [(axs[0], "raw", "(a) Raw rate of full spelling", "rate of full spelling"),
                         (axs[1], "adj", "(b) Same word, same form, chapter modelled",
                          "book effect, log-odds (95% interval)")]:
    s = bk.sort_values(col)
    yy = np.arange(len(s))
    for yi, (name, r) in zip(yy, s.iterrows()):
        if col == "adj":
            ax.plot([r.adj - 1.96 * r.adj_sd, r.adj + 1.96 * r.adj_sd], [yi, yi],
                    color=GC[r.group], lw=1.2, alpha=.6)
        ax.scatter([r[col]], [yi], s=38, marker=MK[r.group], color=GC[r.group],
                   edgecolor=INK, lw=.5, zorder=3)
    ax.set_yticks(yy)
    ax.set_yticklabels([n.replace("_", " ") for n in s.index], fontsize=8.3)
    for lab, n in zip(ax.get_yticklabels(), s.index):
        g = GROUP_OF[n]
        if g in ("Pentateuch", "Core LBH"):
            lab.set_color(GC[g]); lab.set_fontweight("bold")
    ax.set_title(ttl, loc="left", fontsize=11); ax.set_xlabel(xl, fontsize=10)
    ax.grid(axis="y", visible=False); ax.set_ylim(-.7, len(s) - .3)
    if col == "adj":
        ax.axvline(0, color=INK, lw=.8)
axs[1].legend(handles=[Line2D([], [], marker=MK[g], ls="", color=GC[g], mec=INK, label=g)
                       for g in GROUPS], fontsize=9, loc="lower right")
plt.tight_layout()
fig.savefig("results/figures/paper_fig_books_adjusted.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# ---- single-panel versions for paper_mn.docx (14 Dec 2026) -----------------
# The paper keeps panel (a) of figure A (panel (b) repeats the witness figure's
# SP panel) and panel (b) of figure B (panel (a)'s raw rates are given in the text).
fig, ax = plt.subplots(figsize=(6.4, 0.30 * len(order) + 1.6))
arrows(ax, mv.loc[order, "mean_P"], mv.loc[order, "mean_R"],
       (mv.loc[order, "size_P"] + mv.loc[order, "size_R"]).astype(float))
ax.set_yticks(y); ax.set_yticklabels(mv.loc[order, "tr"], fontsize=10)
ax.set_xlim(-.05, 1.3); ax.set_xticks([0, .5, 1]); ax.set_ylim(-.7, len(order) - .3)
ax.set_xlabel("rate of full spelling", fontsize=10); ax.grid(axis="y", visible=False)
ax.legend(handles=[Line2D([], [], marker="o", ls="", color=MUTE, mec=INK, label="MT Pentateuch"),
                   Line2D([], [], marker="o", ls="", color=PLENE, mec=INK, label="rest of the MT")],
          fontsize=9, loc="upper left")
plt.tight_layout()
fig.savefig("results/figures/paper_fig_bookgroup_movers_mt.png", dpi=300, bbox_inches="tight")
plt.close(fig)

fig, ax = plt.subplots(figsize=(5.6, 8.2))
s = bk.sort_values("adj"); yy = np.arange(len(s))
for yi, (name, r) in zip(yy, s.iterrows()):
    ax.plot([r.adj - 1.96 * r.adj_sd, r.adj + 1.96 * r.adj_sd], [yi, yi],
            color=GC[r.group], lw=1.2, alpha=.6)
    ax.scatter([r.adj], [yi], s=38, marker=MK[r.group], color=GC[r.group],
               edgecolor=INK, lw=.5, zorder=3)
ax.set_yticks(yy); ax.set_yticklabels([n.replace("_", " ") for n in s.index], fontsize=8.3)
for lab, n in zip(ax.get_yticklabels(), s.index):
    g = GROUP_OF[n]
    if g in ("Pentateuch", "Core LBH"):
        lab.set_color(GC[g]); lab.set_fontweight("bold")
ax.set_xlabel("book effect, log-odds (95% interval)", fontsize=10)
ax.grid(axis="y", visible=False); ax.set_ylim(-.7, len(s) - .3); ax.axvline(0, color=INK, lw=.8)
ax.legend(handles=[Line2D([], [], marker=MK[g], ls="", color=GC[g], mec=INK, label=g)
                   for g in GROUPS], fontsize=9, loc="lower right")
plt.tight_layout()
fig.savefig("results/figures/paper_fig_books_adjusted_only.png", dpi=300, bbox_inches="tight")
plt.close(fig)

open("results/bookgroup_numbers.txt", "w", encoding="utf-8").write("\n".join(OUT) + "\n")
print("\nwritten: results/figures/paper_fig_bookgroup_movers.png, "
      "results/figures/paper_fig_books_adjusted.png, results/bookgroup_numbers.txt")
