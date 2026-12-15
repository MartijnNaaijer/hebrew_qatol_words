"""Independent re-derivation of the paper's load-bearing numbers.

Written 24 Aug 2026, after two errors were found in `step4_inference_checks.ipynb`
by re-deriving its arithmetic from scratch (see CLAUDE.md, "Findings so far
(step 3b)"). Those errors had survived in CLAUDE.md and in the paper draft
because **each figure had exactly one implementation**. This file is the answer
to that: a second implementation of the figures the argument actually rests on,
written from the notebooks' PROSE descriptions of their methods rather than from
their code, and deliberately taking a different code path.

Run it directly. Every check asserts, so a silent pass means a real pass.

    "C:/Users/geitb/anaconda3/envs/hebrew_spelling/python.exe" src/verify_headline_numbers.py

WHAT IS COVERED HERE
  step 2   implicational (Guttman) scaling: CR 0.966 over three witness
           families (148 cells, 5 errors; 147 before the 14 Dec 2026 reconstruction rule) and 0.980 over six witnesses, against
           permutation nulls of ~0.894 / ~0.907
  step 6b  the label-free alignment: ANOSIM R = +0.546 and its four ablations,
           and the leaning test at 15 of 17 books, p = 0.0044

WHAT IS COVERED ELSEWHERE, AND BY WHAT
  step 5   `step5b_which_words_carry_it.ipynb` §0 rebuilds it from the source CSV
           and reproduces its four published numbers to four decimals.
  case 1   the MT counts for David are cross-checked token-for-token against
           BHSA 2021, and independently against Tov's Table 3 (Samuel 576/0,
           Chronicles 0/261) and Andersen-Forbes' Table 1.1.
  step 3   step 4 re-runs its variance-explained figures (0.634 -> 0.636,
           0.508 -> 0.512).
  the      `vocalization.validate()` checks the derived mater flags positionally
  vowels   against `matres_mt.csv` (99.96% of 418,814 words) and reproduces four
           of Andersen-Forbes' published lexeme counts exactly.
  indices  `spelling_index.verify()` reproduces ten recorded numbers.

WHAT IS NOT COVERED BY ANY SECOND IMPLEMENTATION
  - step 3's random-intercept SD and ICC (3.62 / 0.80). The fit does not scale
    to a corpus-wide base, so step 3b could not check it; it is a single
    implementation and a variational one.
  - step 2's two-way random intercepts (lexeme SD 3.37, witness SD 2.66).
  - step 5b's per-word drop-one gains.
  - the DSS reconstruction filter, which is a judgement encoded once.
"""

from __future__ import annotations

import os
import re
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qatol_set import rec_blocks   # reconstruction rule of 14 Dec 2026

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

CSV = os.path.join(ROOT, "nouns_adjectives_incl_no_variation.csv")
LEXFILE = os.path.join(ROOT, "results", "qatol_xaxox_lexemes_bhsa.txt")
_ROW = re.compile(r"^(\S+)\s+(\S+)\s+(\S+)\s+(subs|adjv)\s+(plene|defective)\s+(\d+)\s+(.*\S)\s*$")

FAILURES: list[str] = []


def check(label: str, got, want, tol=0.0):
    ok = (abs(got - want) <= tol) if isinstance(want, float) else (got == want)
    print(f"  {'OK  ' if ok else 'FAIL'}  {label:52s} got {got}   want {want}")
    if not ok:
        FAILURES.append(label)


# ---------------------------------------------------------------- step 2 ----

def qatol_tokens() -> pd.DataFrame:
    """Rebuild step 2's token base straight from the CSV."""
    lexset = {m.group(1) for m in
              (_ROW.match(l) for l in open(LEXFILE, encoding="utf-8")) if m}
    raw = pd.read_csv(CSV, sep="\t", dtype=str, keep_default_na=False,
                      low_memory=False)
    q = raw[raw.lex.isin(lexset)].copy()
    q["any_rec"] = rec_blocks(q.rec_signs_stem)
    odd = q[(q.type == "first") & (q.has_vowel_letter == "1")]
    bad = set(zip(odd.tf_id, odd.scroll))
    d = q[(q.type == "last") & (~q.any_rec)].copy()
    d = d[~pd.Series(list(zip(d.tf_id, d.scroll)), index=d.index).isin(bad)].copy()
    d["plene"] = d.has_vowel_letter.astype(int)
    d["wclass"] = np.where(d.scroll.isin(["MT", "SP"]), d.scroll, "DSS")
    return d


def scale_cells(frame, col, min_tok=3):
    g = frame.groupby(["lex", col]).plene.agg(["size", "mean"])
    g = g[g["size"] >= min_tok]
    M = g["mean"].unstack(col)
    return (M >= 0.5).astype(float).where(M.notna())


def cr(B):
    """Coefficient of reproducibility, best step function per column.

    Different route from the notebook's: for a column ordered most-defective
    first, the errors for a cut at k are (ones strictly below k) + (zeros from k
    up), both cumulative, so the best cut is one argmin over a running sum
    rather than a loop over every possible cut.
    """
    A = B.loc[B.mean(axis=1).sort_values().index,
              B.mean().sort_values().index].values
    err = 0
    for j in range(A.shape[1]):
        obs = A[:, j][np.isfinite(A[:, j])]
        ones_below = np.concatenate([[0], np.cumsum(obs == 1)])
        zeros_from = np.concatenate([np.cumsum((obs == 0)[::-1])[::-1], [0]])
        err += int((ones_below + zeros_from).min())
    total = int(np.isfinite(A).sum())
    return 1 - err / total, err, total


def null_cr(B, nperm=2000, seed=2024):
    """Shuffle each column's values among the lexemes it observes.

    Preserves every witness's level and coverage; destroys only the agreement
    between witnesses about *which* words.
    """
    rng = np.random.default_rng(seed)
    cols = list(B.columns)
    vals = {c: B[c].to_numpy(float) for c in cols}
    out = np.empty(nperm)
    for t in range(nperm):
        P = B.copy()
        for c in cols:
            v = vals[c].copy()
            m = np.isfinite(v)
            s = v[m].copy()
            rng.shuffle(s)
            v[m] = s
            P[c] = v
        out[t] = cr(P)[0]
    return out


def verify_step2():
    print("\nSTEP 2 -- implicational (Guttman) scaling")
    d = qatol_tokens()
    check("token base", len(d), 6224)   # 6188 before the 14 Dec 2026 reconstruction rule
    check("lexemes", int(d.lex.nunique()), 100)
    check("witnesses", int(d.scroll.nunique()), 120)   # 119 before 14 Dec 2026

    B3 = scale_cells(d, "wclass")
    c3, e3, t3 = cr(B3)
    check("three families: cells", t3, 148)   # 147 before 14 Dec 2026
    check("three families: Guttman errors", e3, 5)
    check("three families: CR", round(c3, 3), 0.966, tol=0.0005)
    n3 = null_cr(B3)
    check("three families: permutation null", round(float(n3.mean()), 2), 0.89, tol=0.011)
    # the published claim is p < 0.001, not "no permutation ever reaches it";
    # with 2,000 draws the smallest attainable p is 1/2001, so test the p-value.
    p3 = (float((n3 >= c3).sum()) + 1) / (len(n3) + 1)
    check("three families: permutation p <= 0.001", p3 <= 0.001 + 1e-9, True)

    top6 = d.scroll.value_counts().head(6).index.tolist()
    B6 = scale_cells(d[d.scroll.isin(top6)], "scroll")
    c6, e6, t6 = cr(B6)
    check("six witnesses: CR", round(c6, 3), 0.980, tol=0.0005)
    n6 = null_cr(B6)
    check("six witnesses: permutation null", round(float(n6.mean()), 3), 0.907, tol=0.006)


# --------------------------------------------------------------- step 6b ----

def verify_step6b():
    print("\nSTEP 6B -- the label-free alignment")
    import spelling_index as si

    w = si.load_mt(verbose=False)
    books = si.EBH + si.LBH
    lbh = set(si.LBH)
    truth = np.array(["LBH" if b in lbh else "EBH" for b in books])
    check("books", len(books), 17)
    check("conventionally LBH", len(lbh), 6)

    def profile(drop_lex=(), min_cell=3):
        v = w[w.varies & w.book.isin(books) & ~w.lex.isin(set(drop_lex))]
        g = v.groupby(["book", "lex"]).plene.agg(["size", "mean"])
        return g[g["size"] >= min_cell]["mean"].unstack("lex").reindex(books)

    def dist(P, min_shared=5, center=False):
        A = P.values.astype(float)
        n = A.shape[0]
        D = np.full((n, n), np.nan)
        for i in range(n):
            for j in range(i + 1, n):
                ok = np.isfinite(A[i]) & np.isfinite(A[j])
                if ok.sum() < min_shared:
                    continue
                x, y = A[i][ok], A[j][ok]
                if center:
                    x, y = x - x.mean(), y - y.mean()
                D[i, j] = D[j, i] = np.sqrt(np.mean((x - y) ** 2))
        np.fill_diagonal(D, 0.0)
        return D

    def anosim(D, lab, nperm=10000, seed=0):
        n = D.shape[0]
        iu = np.triu_indices(n, 1)
        d_ = D[iu]
        keep = np.isfinite(d_)
        r = rankdata(d_[keep])
        M = r.size
        a, b = iu[0][keep], iu[1][keep]

        def R(g):
            within = g[a] == g[b]
            return (r[~within].mean() - r[within].mean()) / (M / 2.0)

        obs = R(lab)
        rng = np.random.default_rng(seed)
        null = np.array([R(rng.permutation(lab)) for _ in range(nperm)])
        return obs, (np.sum(null >= obs) + 1) / (nperm + 1)

    def leaning(D, lab):
        n = D.shape[0]
        out = np.empty(n)
        for i in range(n):
            oth = np.array([j for j in range(n) if j != i])
            de = np.nanmean(D[i, oth[lab[oth] == "EBH"]])
            dl = np.nanmean(D[i, oth[lab[oth] == "LBH"]])
            own, opp = (de, dl) if lab[i] == "EBH" else (dl, de)
            out[i] = opp - own
        return out

    P = profile()
    check("profile lexemes", P.shape[1], 383)
    D = dist(P)
    R, pR = anosim(D, truth)
    check("ANOSIM R, profile as built", round(R, 3), 0.546, tol=0.0005)
    check("ANOSIM p", round(pR, 4) <= 0.001, True)

    k = int((leaning(D, truth) > 0).sum())
    check("books leaning to their own stratum", k, 15)
    rng = np.random.default_rng(1)
    null = np.array([int((leaning(D, rng.permutation(truth)) > 0).sum())
                     for _ in range(10000)])
    p = (np.sum(null >= k) + 1) / 10001
    check("leaning p", round(p, 4), 0.0044, tol=0.002)
    check("leaning null mean ~8.5", round(float(null.mean()), 1), 8.5, tol=0.35)

    TOP10 = ["DWD==/", ">L", "<L", "L>", "BN/", ">T", "BW>[", ">MR[", "<D", "<FH["]
    for tag, kw, want in [
            ("level removed", dict(center=True), 0.361),
            ("without David", dict(drop_lex={"DWD==/"}), 0.464),
            ("without both", dict(drop_lex={"DWD==/"}, center=True), 0.271),
            ("without the ten carriers", dict(drop_lex=set(TOP10)), 0.252)]:
        Px = profile(drop_lex=kw.get("drop_lex", ()))
        Dx = dist(Px, center=kw.get("center", False))
        Rx, _ = anosim(Dx, truth, nperm=2000)
        check(f"ANOSIM R, {tag}", round(Rx, 3), want, tol=0.0005)


if __name__ == "__main__":
    print("Independent re-derivation of the paper's load-bearing numbers.")
    print("Method taken from the notebooks' prose; code path deliberately different.")
    verify_step2()
    verify_step6b()
    print()
    if FAILURES:
        print(f"{len(FAILURES)} CHECK(S) FAILED:")
        for f in FAILURES:
            print("  -", f)
        raise SystemExit(1)
    print("all checks passed")
