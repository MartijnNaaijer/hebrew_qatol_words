"""Paper figures for the witness section, from step 2's own code.

Executes cells 0-29 of src/qatol_spelling_witnesses.ipynb in memory (the stored
notebook is not modified), asserts that its published numbers come out, then
splits the Scrolls by Tov's Qumran scribal practice (books/qsp_scrolls.txt, the
list step 6c uses) and draws two untitled figures for
paper/section_witnesses.docx:

    results/figures/paper_fig_movers.png   which words move: MT -> Qumran-practice
                                           scrolls / other scrolls / SP
    results/figures/paper_fig_scale.png    the implicational scale over four groups

The four-group scale uses STEP 2's construction -- every cell kept, null shuffles
each witness's values among its own lexemes -- not step 6c's (cells seen in one
group dropped, null shuffles the whole matrix). Same data, different test: step 2
gives CR 0.982 vs null 0.889, step 6c 0.979 vs 0.874. The paper quotes step 2's,
because it is the stricter null and the one the text describes.

Checks added 9 Dec 2026 (reviewing paper_mn.docx), asserted and written to
results/witness_checks_numbers.txt: the scale inside each vowel-origin class,
paired change by origin, sign tests by word and by scroll, the a-o tokens of
Freedman's three early MSS and Tov's pre-Samaritan texts, and the seven maters
in the qamets slot.

Reconstruction rule changed 14 Dec 2026 (src/qatol_set.py, rec_blocks): a Scroll
token is dropped only when a stem letter after the first is restored. That brings
back 36 tokens (6,188 -> 6,224); the asserted numbers below are the new ones, with
the old ones in comments. Pre-change outputs: backup_before_rec_rule_2026-12-14/.

Run from anywhere with the hebrew_spelling interpreter.
"""
import os
import nbformat
from nbclient import NotebookClient

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
nb = nbformat.read(os.path.join(ROOT, "src", "qatol_spelling_witnesses.ipynb"), as_version=4)
LAST = 29
assert "Fig. W4" in nb.cells[LAST].source

EXTRA = r'''
# ---- the published numbers, before anything is drawn ----------------------
assert (len(mt_sp), int(tab_sp.loc[0, 1]), int(tab_sp.loc[1, 0])) == (961, 147, 19)
assert (len(mt_dss), int(tab_dss.loc[0, 1]), int(tab_dss.loc[1, 0])) == (887, 122, 25)   # 851, 121, 24 before the 14 Dec 2026 reconstruction rule
assert (tot, err, round(cr, 3)) == (148, 5, 0.966) and round(cr6, 3) == 0.980

# ---- the Qumran-practice split, as in step 6c -------------------------------
ns = {}; exec(open("books/qsp_scrolls.txt", encoding="utf-8").read(), ns)
QSP = set(ns["QSP_SCROLLS"])
mt_dss["qsp"] = mt_dss.scroll_DSS.isin(QSP)
for k, g in mt_dss.groupby("qsp"):
    b_ = int(((g.plene_MT == 0) & (g.plene_DSS == 1)).sum())
    c_ = int(((g.plene_MT == 1) & (g.plene_DSS == 0)).sum())
    print(f"{'QSP' if k else 'other'}: {len(g)} pairs, {b_} added vs {c_} dropped, "
          f"{g.scroll_DSS.nunique()} scrolls")
q_ = mt_dss[mt_dss.qsp]
share = (q_.scroll_DSS == "1Qisaa").mean()
print(f"1QIsa-a share of the Qumran-practice pairs: {share:.3f}")
assert (len(q_), len(mt_dss) - len(q_)) == (445, 442)   # 440, 411 before 14 Dec 2026

# four groups, step 2's scale and null
d4 = d.copy()
d4["w4"] = np.where(d4.wclass != "DSS", d4.wclass,
                    np.where(d4.scroll.isin(QSP), "QSP", "other"))
M4, N4, B4 = scale_matrix(d4, "w4")
cr4, err4, tot4 = guttman(B4)
rng4 = np.random.default_rng(11)
null4 = np.array([guttman(permute_columns(B4, rng4))[0] for _ in range(2000)])
print(f"four groups: {tot4} cells, {err4} errors, CR {cr4:.3f}, null mean {null4.mean():.3f}, "
      f"null >= CR in {int((null4 >= cr4).sum())} of 2000")
assert (tot4, err4, round(cr4, 3)) == (166, 3, 0.982)   # 165 cells before 14 Dec 2026

# ---- Figure 6: which words move ---------------------------------------------
MINP = 5
def mv_of(m, nb_):
    g = movers(m, "MT", nb_, min_pairs=MINP)
    return g.set_index("translit")
mq = mv_of(mt_dss[mt_dss.qsp], "DSS")
mo = mv_of(mt_dss[~mt_dss.qsp], "DSS")
ms = mv_of(mt_sp, "SP")
both = sorted(set(mq.index) | set(mo.index),
              key=lambda t: (mt_dss[mt_dss.translit == t].plene_MT.mean(), t))
fig = plt.figure(figsize=(12.4, 6.8))
gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, .34, 1], wspace=.06)
a0 = fig.add_subplot(gs[0]); a1 = fig.add_subplot(gs[1], sharey=a0); a2 = fig.add_subplot(gs[3])
axes = [a0, a1, a2]
panels = [(a0, mq, "DSS", "(a) MT → Qumran-practice", both),
          (a1, mo, "DSS", "(b) MT → other scrolls", both),
          (a2, ms, "SP", "(c) MT → Samaritan Pent.",
           ms.sort_values("MT").index.tolist())]
for ax, mv, col, ttl, order in panels:
    y = np.arange(len(order))
    for yi, t in zip(y, order):
        if t not in mv.index:
            continue
        a_, b_ = mv.loc[t, "MT"], mv.loc[t, col]
        if abs(b_ - a_) > 1e-9:
            ax.annotate("", xy=(b_, yi), xytext=(a_, yi),
                        arrowprops=dict(arrowstyle="-|>", lw=1.5,
                                        color=PLENE if b_ >= a_ else DEFEC, alpha=.85))
        ax.scatter([a_], [yi], s=30, color=MUTE, edgecolor=INK, lw=.6, zorder=3)
        ax.scatter([b_], [yi], s=34, color=PLENE, edgecolor=INK, lw=.6, zorder=3)
    for yi, t in zip(y, order):                     # pair counts at the right edge
        if t in mv.index:
            ax.text(1.27, yi, f"{int(mv.loc[t, 'pairs'])}", ha="right", va="center",
                    fontsize=8.5, color=MUTE)
    if ax is not a1:
        ax.set_yticks(y); ax.set_yticklabels(order, fontsize=10)
    else:
        ax.tick_params(axis="y", labelleft=False)
    ax.set_ylim(-.7, len(order) - .3)
    ax.set_xlim(-.05, 1.3); ax.set_xticks([0, .5, 1])
    ax.text(1.27, len(order) - .2, "pairs", ha="right", va="bottom", fontsize=8.5, color=MUTE)
    ax.set_title(ttl, loc="left", fontsize=11)
    ax.grid(axis="y", visible=False)
for ax in axes:
    ax.set_xlabel("rate of full spelling", fontsize=10)
from matplotlib.lines import Line2D
a2.legend(handles=[Line2D([], [], marker="o", ls="", color=MUTE, mec=INK, label="MT"),
                   Line2D([], [], marker="o", ls="", color=PLENE, mec=INK,
                          label="other witness")],
          fontsize=9.5, loc="upper left")
fig.savefig("results/figures/paper_fig_movers.png", dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"movers: {len(both)} rows in (a)/(b), {len(ms)} in (c), >= {MINP} pairs")
for name, mv, col in [("QSP", mq, "DSS"), ("other", mo, "DSS"), ("SP", ms, "SP")]:
    s = mv.loc[[t for t in ["ʿāwōn", "ʾādôn", "šālōš", "gādôl", "ʾāḥôt", "šālôm", "kābôd"]
                if t in mv.index], ["pairs", "MT", col, "fills", "strips"]]
    print(f"--- {name}\n{s.to_string(float_format=lambda v: f'{v:.2f}')}")

# ---- Figure 7: the implicational scale, four groups -------------------------
# Row order is fixed, not sorted by B4.mean(): that score is taken over each
# group's own attested lexemes, and the SP (Pentateuch only, 37 lexemes) came out
# a hair below the MT (70, whole canon) -- 0.703 vs 0.714 -- which read as "the SP
# is more defective". On the 37 lexemes both attest the SP is the fuller (0.703 vs
# 0.676 mostly-full; mean rate 0.682 vs 0.604; paired 147 vs 19), so MT goes on
# top. The Guttman count above does not depend on this drawing order.
cols4 = ["MT", "SP", "other", "QSP"]
assert set(cols4) == set(B4.columns)
rows4 = (B4.mean(axis=1) * 100 + M4.mean(axis=1)).sort_values().index.tolist()
keep = [r for r in rows4 if M4.loc[r, cols4].notna().sum() >= 2]
Mk = M4.loc[keep, cols4]
NAMES = {"MT": "MT", "SP": "SP", "other": "other scrolls", "QSP": "Qumran-practice"}
labs = LEX.set_index("lex").loc[keep, "translit"]
T = Mk.T.values.astype(float)
fig, ax = plt.subplots(figsize=(11.0, 3.3))
im = ax.imshow(np.ma.masked_invalid(T), cmap=CMAP, vmin=0, vmax=1, aspect="auto")
for i in range(T.shape[0]):
    for j in range(T.shape[1]):
        if np.isnan(T[i, j]):
            ax.text(j, i, "·", ha="center", va="center", color=MUTE, fontsize=8)
ax.set_yticks(range(len(cols4))); ax.set_yticklabels([NAMES[c] for c in cols4], fontsize=10)
ax.set_xticks(range(len(keep))); ax.set_xticklabels(labs, fontsize=7.6, rotation=90)
ax.set_xticks(np.arange(-.5, len(keep)), minor=True)
ax.set_yticks(np.arange(-.5, len(cols4)), minor=True)
ax.grid(which="minor", color="white", lw=.8); ax.grid(which="major", visible=False)
ax.tick_params(which="minor", length=0)
for s in ax.spines.values():
    s.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=.025, pad=.01)
cb.set_label("rate of full spelling", fontsize=9); cb.outline.set_visible(False)
plt.tight_layout()
fig.savefig("results/figures/paper_fig_scale.png", dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"scale figure: {len(keep)} of {len(rows4)} lexemes (observed in >= 2 groups); rows {cols4}")

# ============================================================================
# CHECKS ADDED 9 Dec 2026 (review of paper_mn.docx). Printed and written to
# results/witness_checks_numbers.txt. They ask whether the witness results are
# (A) only Freedman's rule applied with different strictness, (B) an artefact
# of counting tokens as independent, and (C) what Freedman's three early
# manuscripts and Tov's pre-Samaritan texts contribute.
# ============================================================================
from scipy.stats import binomtest
OUT = []
def say(x=""):
    print(x); OUT.append(str(x))
cod = (pd.read_csv("results/qatol_lexeme_coding.tsv", sep="\t", dtype=str,
                   keep_default_na=False).drop_duplicates("lex").set_index("lex"))
d4["orig"] = d4.lex.map(cod.o_origin_reviewed)
d4["orig_strict"] = d4.lex.map(cod.o_origin_strict)
assert d4.orig.notna().all()

say("A1. Implicational scale inside each vowel-origin class (four groups, step 2's")
say("    construction and null: shuffle each witness among its own lexemes, 2,000x, seed 11)")
SC = {}
for col, cls in [("orig", "a_shift"), ("orig", "u_short"), ("orig", "uncertain"),
                 ("orig_strict", "a_shift"), ("orig_strict", "u_short")]:
    Mc, Nc, Bc = scale_matrix(d4[d4[col] == cls], "w4")
    crc, errc, totc = guttman(Bc)
    r_ = np.random.default_rng(11)
    nl = np.array([guttman(permute_columns(Bc, r_))[0] for _ in range(2000)])
    ge = int((nl >= crc).sum())
    SC[(col, cls)] = (len(Mc), totc, errc, round(crc, 3), round(nl.mean(), 3), ge)
    say(f"    {col:11s} {cls:9s}: {len(Mc)} lexemes, {totc} cells, {errc} errors, CR {crc:.3f}, "
        f"null mean {nl.mean():.3f}, null >= CR in {ge}/2000 (p = {(ge + 1) / 2001:.3f})")

# Added 28 Dec 2026: how much the within-class scale owes to a few words. The trio
# are the frequent defective *a words; qarob is *u by the authors' decision, so the
# strict *u class is not purely "graded high by the reviewer".
say("")
say("A1b. The same test with a few words left out")
TRIO, QAROB = [">DWN/", "<WN/", "CLC/"], ["QRWB/"]
SB = {}
for col in ["orig", "orig_strict"]:
    for cls, drop, nm in [("a_shift", TRIO, "without adon, awon, shalosh"), ("u_short", QAROB, "without qarob")]:
        assert set(drop) <= set(d4.lex)
        Mc, Nc, Bc = scale_matrix(d4[(d4[col] == cls) & ~d4.lex.isin(drop)], "w4")
        crc, errc, totc = guttman(Bc)
        r_ = np.random.default_rng(11)
        nl = np.array([guttman(permute_columns(Bc, r_))[0] for _ in range(2000)])
        ge = int((nl >= crc).sum())
        SB[(col, cls)] = (len(Mc), totc, errc, round((ge + 1) / 2001, 3))
        say(f"    {col:11s} {cls:8s} {nm:28s}: {len(Mc)} lexemes, {totc} cells, {errc} errors, "
            f"CR {crc:.3f}, null mean {nl.mean():.3f}, p = {(ge + 1) / 2001:.3f}")
    Mc, Nc, Bc = scale_matrix(d4[d4[col] == "a_shift"], "w4")
    low = Bc[(Bc == 0).any(axis=1)]
    say(f"    {col}: *a words mostly defective in at least one group ({len(low)} of {len(Bc)}):")
    say(low.rename(index=cod.translit).to_string())
    Mc, Nc, Bc = scale_matrix(d4[d4[col] == "u_short"], "w4")
    say(f"    {col}: *u words with a cell in >= 2 groups: {int((Bc.notna().sum(axis=1) >= 2).sum())} of {len(Bc)}")

P_ = pd.concat([
    mt_dss.assign(grp=np.where(mt_dss.qsp, "QSP", "other"))
          .rename(columns={"plene_DSS": "plene_W", "scroll_DSS": "scroll_W"}),
    mt_sp.assign(grp="SP").rename(columns={"plene_SP": "plene_W", "scroll_SP": "scroll_W"})])
P_["orig"] = P_.lex.map(cod.o_origin_reviewed)
P_["up"] = (P_.plene_MT == 0) & (P_.plene_W == 1)
P_["dn"] = (P_.plene_MT == 1) & (P_.plene_W == 0)
say("")
say("A2. Paired MT -> witness, by vowel origin (reviewed coding)")
tabA2 = (P_.groupby(["grp", "orig"])
           .agg(pairs=("up", "size"), added=("up", "sum"), dropped=("dn", "sum"),
                MT=("plene_MT", "mean"), witness=("plene_W", "mean")))
say(tabA2.to_string(float_format=lambda v: f"{v:.2f}"))
say("    *u words in the pairs, per word (pairs, MT rate, witness rate):")
uw = (P_[P_.orig == "u_short"].groupby(["grp", "translit"])
        .agg(pairs=("up", "size"), added=("up", "sum"), dropped=("dn", "sum"),
             MT=("plene_MT", "mean"), witness=("plene_W", "mean")))
say(uw.to_string(float_format=lambda v: f"{v:.2f}"))

say("")
say("B. One-directionality counted by word and by scroll, not by token")
say("   (a word / scroll counts once: net up if added > dropped; exact sign test)")
SIGN = {}
for g in ["QSP", "SP", "other"]:
    s_ = P_[P_.grp == g]
    for unit, key in [("lexemes", "lex"), ("scrolls", "scroll_W")]:
        if g == "SP" and unit == "scrolls":
            continue
        u_ = s_.groupby(key)[["up", "dn"]].sum(); u_ = u_[(u_.up + u_.dn) > 0]
        nu, nd, nt = int((u_.up > u_.dn).sum()), int((u_.dn > u_.up).sum()), int((u_.up == u_.dn).sum())
        pv = binomtest(nu, nu + nd).pvalue
        SIGN[(g, unit)] = (nu, nd, nt)
        say(f"   {g:5s} {unit:8s}: net up {nu}, net down {nd}, tied {nt}; sign test p = {pv:.2g}")
    if g == "other":
        u_ = s_.groupby("scroll_W")[["up", "dn"]].sum()
        say("   other scrolls leaning defective: " + ", ".join(
            f"{k} {int(r.up)}:{int(r.dn)}" for k, r in u_[u_.dn > u_.up].iterrows()))
q1 = P_[(P_.grp == "QSP") & (P_.scroll_W != "1Qisaa")]
say(f"   QSP without 1QIsa-a: {len(q1)} pairs, {int(q1.up.sum())} added vs {int(q1.dn.sum())} dropped, "
    f"{q1.scroll_W.nunique()} scrolls")

say("")
say("C. Freedman's three early MSS and Tov's pre-Samaritan texts (all a-o tokens)")
EARLY = {"4Q17": "4QExod-Lev f (Freedman's Ex(f); pre-Samaritan, Tov 2012, 108)",
         "4Q52": "4QSam b", "4Q70": "4QJer a",
         "4Q22": "4QpaleoExod m (pre-Samaritan)", "4Q27": "4QNum b (pre-Samaritan; on the QSP list)",
         "4Q158": "4QRP a (pre-Samaritan; QSP list)", "4Q364": "4QRP b (pre-Samaritan; QSP list)"}
for sc, nm in EARLY.items():
    t_ = d[d.scroll == sc]
    if not len(t_):
        say(f"   {sc} {nm}: no a-o tokens"); continue
    say(f"   {sc} {nm}: {len(t_)} tokens, {int(t_.plene.sum())} full")
    for _, r in t_.sort_values(["book", "chapter", "verse"], key=lambda c: c.astype(str)).iterrows():
        pm = P_[(P_.scroll_W == sc) & (P_.lex == r.lex) & (P_.chapter.astype(str) == str(r.chapter))
                & (P_.verse.astype(str) == str(r.verse))]
        mt_ = "MT " + ("full" if pm.plene_MT.iloc[0] == 1 else "defective") if len(pm) else "unpaired"
        say(f"      {r.book} {r.chapter}:{r.verse}  {r.translit:8s} {r.g_cons:10s} "
            f"{'full' if r.plene == 1 else 'defective':9s} ({mt_})")

say("")
say("D. Maters in the qamets slot (excluded from the base): where they are")
raw = pd.read_csv("nouns_adjectives_incl_no_variation.csv", sep="\t", dtype=str,
                  keep_default_na=False, low_memory=False,
                  usecols=["scroll", "book", "chapter", "verse", "lex", "g_cons", "type",
                           "has_vowel_letter", "vowel_letter"])
qm = raw[raw.lex.isin(set(LEX.lex)) & (raw.type == "first") & (raw.has_vowel_letter == "1")]
for _, r in qm.iterrows():
    say(f"   {r.scroll:7s} {r.book} {r.chapter}:{r.verse}  {r.lex:6s} {r.g_cons:8s} mater {r.vowel_letter}")

# Added 28 Dec 2026: how many chances each direction of change had.
say("")
say("E. Chances: added / pairs where the MT lacks the waw; dropped / pairs where the MT has it")
CH = {}
for g in ["SP", "QSP", "other"]:
    s_ = P_[P_.grp == g]
    n0, n1 = int((s_.plene_MT == 0).sum()), int((s_.plene_MT == 1).sum())
    ex = sum(k.plene_MT.sum() * (1 - k.plene_W.mean()) for _, k in s_.groupby("lex"))
    CH[g] = (int(s_.up.sum()), n0, int(s_.dn.sum()), n1)
    say(f"   {g:5s}: added {CH[g][0]}/{n0} ({CH[g][0]/n0:.1%}), dropped {CH[g][2]}/{n1} ({CH[g][2]/n1:.1%}); "
        f"drops expected if the two spelled each word independently at their own rates: {ex:.1f}")
assert CH == {"SP": (147, 570, 19, 391), "QSP": (84, 98, 1, 347), "other": (38, 152, 24, 290)}

open("results/witness_checks_numbers.txt", "w", encoding="utf-8").write(
    "Produced by src/make_paper_figs_witnesses.py (checks added 9 Dec 2026). Do not edit.\n\n"
    + "\n".join(OUT) + "\n")
assert {k: v[1:] for k, v in SC.items()} == {
    ("orig", "a_shift"): (106, 2, 0.981, 0.942, 75), ("orig", "u_short"): (34, 0, 1.0, 0.929, 57),
    ("orig", "uncertain"): (26, 0, 1.0, 0.928, 129), ("orig_strict", "a_shift"): (48, 1, 0.979, 0.919, 50),
    ("orig_strict", "u_short"): (27, 0, 1.0, 0.941, 211)}
assert {k: v[3] for k, v in SB.items()} == {
    ("orig", "a_shift"): 0.851, ("orig", "u_short"): 0.081,
    ("orig_strict", "a_shift"): 1.0, ("orig_strict", "u_short"): 0.273}
assert SIGN == {("QSP", "lexemes"): (17, 0, 0), ("QSP", "scrolls"): (19, 0, 0),
                ("SP", "lexemes"): (21, 3, 0), ("other", "lexemes"): (10, 8, 2),
                ("other", "scrolls"): (21, 11, 0)}
assert tuple(tabA2.loc[("SP", "u_short"), ["pairs", "added", "dropped"]]) == (70, 28, 1)
assert tuple(tabA2.loc[("QSP", "u_short"), ["pairs", "added", "dropped"]]) == (38, 8, 0)
assert (len(q1), int(q1.up.sum()), int(q1.dn.sum())) == (105, 35, 0)
assert len(qm) == 7
'''

nb.cells = nb.cells[:LAST + 1] + [nbformat.v4.new_code_cell(EXTRA)]
client = NotebookClient(nb, timeout=3600, kernel_name="python3",
                        resources={"metadata": {"path": os.path.join(ROOT, "src")}})
client.execute()
for o in nb.cells[-1].outputs:
    if o.output_type == "stream":
        print(o.text, end="")
