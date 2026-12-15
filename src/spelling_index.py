# -*- coding: utf-8 -*-
"""Orthographic dating indices, one swappable definition each.

WHY THIS EXISTS
---------------
Steps 1 and 5 each hard-coded "the aggregate spelling index" as a count of
*internal matres per word*, computed inline. That number is a defensible
operationalisation but it is **this project's own**, and both notebooks say so:
`david_spelling_MT_DSS.ipynb` §3 calls its index "not Andersen-Forbes'", and
step 5's summary names the same thing as its single largest weakness. Step 6 of
the roadmap requires re-running both against Andersen-Forbes' actual index.

With the definition inline in two notebooks, that meant editing both and hoping
they stayed comparable. Here an index is one object with one scoring function,
so a new index is a new registry entry and the analyses do not change at all.
Both indices then go through the identical aggregation by construction, which is
the only way the comparison is honest.

WHAT AN INDEX IS
----------------
`Index.score(words)` returns two columns aligned to the input rows:

    num   the numerator contribution of this row  (e.g. 1 if written plene)
    den   the denominator contribution of this row (e.g. 1 if this row is a
          spelling opportunity at all, 0 if it is not)

Everything else — chapter, book or A-F portion; rate, count, or model feature —
is aggregation, and is shared. An index that considers a row irrelevant scores
it `den = 0` rather than dropping it, so every index sees the same frame and
differences are always visible as differences in `den`.

UNITS
-----
`by="chapter"` and `by="book"` are the project's existing units. `by="portion"`
is Andersen-Forbes' unit: the seventy-six portions of their Table 7.1, read from
`af_portions.tsv` (see `step6_extract_af_portions.py`). Their table also prints
their own opportunity count per portion, so `compare_opportunity_counts()` can
check any candidate opportunity definition against theirs, portion by portion.

USAGE
-----
    import spelling_index as si
    w = si.load_mt()                          # the shared substrate, derived once
    r = si.aggregate(w, "internal_mater", by="chapter")
    r = si.aggregate(w, "variable_form", by="portion")
    si.verify(w)                              # reproduces the recorded numbers

MASORETIC CAVEAT
----------------
Every index here is computed on the transmitted consonantal text of the MT as
recorded in `matres_mt.csv`. None of them is a fact about autograph orthography.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))      # <root>/src
ROOT = os.path.dirname(HERE)                           # <root>: the data lives here
RESULTS = os.path.join(ROOT, "results")                # everything the code produces
MT_CSV = os.path.join(ROOT, "matres_mt.csv")
AF_PORTIONS = os.path.join(RESULTS, "af_portions.tsv")

# the morphology that has to match before two tokens count as spelling variants
# of one another (CLAUDE.md, "To find orthographic variants")
MORPH = ["sp", "vs", "vt", "nu", "gn", "ps", "prs", "nme", "hloc", "prefix"]
FORM = ["lex", "skel"] + MORPH


# --------------------------------------------------------------------------
# the substrate
# --------------------------------------------------------------------------
def load_mt(path: str = MT_CSV, verbose: bool = True) -> pd.DataFrame:
    """Read `matres_mt.csv` and derive the columns every index needs.

    This is the loader that was duplicated in `david_spelling_MT_DSS.ipynb`,
    `step5_dating_models.ipynb` and `step5b_which_words_carry_it.ipynb`. Read it
    as tab-separated with NA handling off: several columns use "" and "-" as
    meaningful values.

    Derived columns:
      skel        consonantal skeleton, matres removed
      n_mater     matres in the word
      n_internal  matres other than the final character
      has_int_M   1 if the word carries any internal mater
      varies      the word's form-group is spelled more than one way in the MT
      plene       1 if this token carries more matres than the most defective
                  spelling attested for its own form-group
    """
    mt = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False,
                     low_memory=False)
    n_all = len(mt)
    # the ~0.4% where the flag string is not aligned to g_cons are unusable
    w = mt[mt.pattern_g_cons.str.len() == mt.g_cons.str.len()].copy()

    w["skel"] = ["".join(c for c, q in zip(g, p) if q == "C")
                 for g, p in zip(w.g_cons, w.pattern_g_cons)]
    w["n_mater"] = w.pattern_g_cons.str.count("M")
    w["n_internal"] = [p[:-1].count("M") if len(p) > 1 else 0
                       for p in w.pattern_g_cons]
    w["has_int_M"] = (w.n_internal > 0).astype(int)

    g = w.groupby(FORM, sort=False)
    w["varies"] = g.pattern_g_cons.transform("nunique") > 1
    w["plene"] = (w.n_mater > g.n_mater.transform("min")).astype(int)

    w["chapter_id"] = w.book + " " + w.chapter.str.zfill(3)
    if verbose:
        print(f"{len(w):,} of {n_all:,} words usable ({len(w) / n_all:.4%})")
        print(f"{g.ngroups:,} form-groups, {int(w.varies.sum()):,} tokens vary "
              f"({w.varies.mean():.2%}) over {w.loc[w.varies, 'lex'].nunique():,} lexemes")
    return w


# --------------------------------------------------------------------------
# the registry
# --------------------------------------------------------------------------
@dataclass
class Index:
    """One definition of "how full is the spelling here".

    name        registry key
    description one line, what the number means
    source      where the definition comes from -- a publication, or this project
    score       words -> DataFrame[num, den] aligned to the input index
    caveats     what the definition is known not to capture
    """
    name: str
    description: str
    source: str
    score: Callable[[pd.DataFrame], pd.DataFrame]
    caveats: str = ""
    implemented: bool = True


INDICES: dict[str, Index] = {}


def register(index: Index) -> Index:
    INDICES[index.name] = index
    return index


def _frame(num, den, like) -> pd.DataFrame:
    return pd.DataFrame({"num": np.asarray(num, dtype=float),
                         "den": np.asarray(den, dtype=float)}, index=like.index)


register(Index(
    name="internal_mater",
    description="share of words carrying at least one word-internal mater",
    source="this project: david_spelling_MT_DSS.ipynb §3.1, reused as the "
           "aggregate baseline in step5_dating_models.ipynb (feature A1)",
    score=lambda w: _frame(w.has_int_M.values, np.ones(len(w)), w),
    caveats="Counts every word as evidence, including the overwhelming majority "
            "whose spelling is fixed. Word-final H and > are excluded because "
            "they are overwhelmingly morphological, but nothing else is: this is "
            "a rate over words, not over spelling opportunities.",
))

register(Index(
    name="variable_form",
    description="share of tokens written plene, counting only tokens whose "
                "form-group is spelled more than one way somewhere in the MT",
    source="this project: step5_dating_models.ipynb §1 (the variable-form "
           "inventory) and its feature A2",
    score=lambda w: _frame(np.where(w.varies, w.plene, 0),
                           w.varies.astype(float), w),
    caveats="The closest thing the project has to an opportunity-based rate: the "
            "denominator is restricted to tokens that demonstrably could have "
            "been spelled either way. But 'could have been' is established from "
            "attestation elsewhere in the MT, not from the phonology of the "
            "vowel, so a vowel with a real option that the MT never exercises is "
            "not counted, and a form that varies for non-chronological reasons "
            "(poetic <LJ/<L) is.",
))


def _not_implemented(w):
    raise NotImplementedError(
        "Andersen-Forbes' index is not fully implemented -- but the substrate "
        "it was blocked on now exists. Their unit is the spelling OPPORTUNITY: "
        "a vowel that could be written either way, established phonologically "
        "(their chapters 5 and 6), not from attestation." "\n" "\n"
        "DONE (24 Aug 2026), in src/vocalization.py:" "\n"
        "  - BHSA 2021 vocalisation joined per word. BHSA has 426,590 words, "
        "420,484 of them Hebrew, which is exactly matres_mt.csv's row count, "
        "so tf_id joins the two directly and A-F 5.6.1 (drop Aramaic) is free." "\n"
        "  - a mater-flag parser validated POSITIONALLY against the CSV's own "
        "pattern_g_cons: 99.96% of 418,814 words flag identically." "\n"
        "  - vowel_table(): 783,572 vowel slots, one row per vowel sign." "\n"
        "  - af_winnow(): rules 5.6.2.1, 5.6.2.6 and the 5.6.3 statistical "
        "invariance criterion (95% CI, 1% deviant; 0 deviants needs n>=367, "
        "1 needs 556, 2 needs 721, 3 needs 874)." "\n" "\n"
        "STILL TO DO before this index can be scored -- all of them REMOVE "
        "opportunities, so af_winnow()'s 365,337 is an UPPER BOUND on A-F's "
        "108,943:" "\n"
        "  5.6.2.4 tsere of zaqen-type nouns (needs the nominal pattern)" "\n"
        "  5.6.2.5 short i/u in a closed unstressed first syllable (needs "
        "syllabification and stress)" "\n"
        "  5.6.2.7 segolates and duals in -ayi- (same)" "\n"
        "  5.6.2.8 segolates of type qodes / seper / melek (same)" "\n"
        "  5.6.2.9 prefixed verbs with e/i from a weak root -- BHSA carries the "
        "root class, so this one is reachable next." "\n" "\n"
        "Their checkpoints, for validation at every stage (their pp. 44-49): "
        "after 5.6.2, 143,854 tokens; after 5.6.3, 107,760; after 5.6.4, "
        "95,006; FINAL 108,943 opportunities = 36,040 defective + 72,903 "
        "plene. Per-portion targets are in af_portions.tsv. Do not approximate "
        "from memory; that is the error step 6 exists to fix.")


register(Index(
    name="andersen_forbes_1986",
    description="plene share over spelling opportunities, as defined in "
                "Andersen-Forbes, Spelling in the Hebrew Bible (Rome 1986)",
    source="Andersen & Forbes 1986, chapters 5-7",
    score=_not_implemented,
    implemented=False,
    caveats="NOT IMPLEMENTED -- this is the plug-in point step 6 exists to fill. "
            "See the error message for what it requires. Do not approximate it "
            "from memory; that is the error step 6 exists to fix.",
))


# --------------------------------------------------------------------------
# units
# --------------------------------------------------------------------------
AF_BOOK = {
    "GE": "Genesis", "EX": "Exodus", "LE": "Leviticus", "NU": "Numbers",
    "DE": "Deuteronomy", "JS": "Joshua", "JD": "Judges", "1S": "1_Samuel",
    "2S": "2_Samuel", "1K": "1_Kings", "2K": "2_Kings", "IS": "Isaiah",
    "JE": "Jeremiah", "EZ": "Ezekiel", "HO": "Hosea", "JL": "Joel",
    "AM": "Amos", "OB": "Obadiah", "JN": "Jonah", "MI": "Micah",
    "NA": "Nahum", "HB": "Habakkuk", "ZP": "Zephaniah", "HG": "Haggai",
    "ZC": "Zechariah", "ML": "Malachi", "PS": "Psalms", "JB": "Job",
    "PR": "Proverbs", "RU": "Ruth", "SS": "Song_of_songs",
    "QO": "Ecclesiastes", "LA": "Lamentations", "ES": "Esther",
    "DA": "Daniel", "ER": "Ezra", "NE": "Nehemiah",
    "1C": "1_Chronicles", "2C": "2_Chronicles",
}
DASH = re.compile(r"[–—-]")


def _point(s, default_verse):
    "'10:11' -> (10, 11); '17' -> (17, default_verse)"
    if ":" in s:
        c, v = s.split(":")
        return int(c), int(v)
    return int(s), default_verse


def parse_portions(path: str = AF_PORTIONS) -> pd.DataFrame:
    """Read `af_portions.tsv` and resolve each portion to book/chapter/verse spans.

    Returns one row per (portion, book) span with start and end points. A span
    with `start_ch = 0` covers the whole book.
    """
    p = pd.read_csv(path, sep="\t", comment="#")
    spans = []
    for _, r in p.iterrows():
        for part in str(r.boundaries).split("/"):
            part = part.strip()
            m = re.match(r"^([A-Z0-9]{2})\s*(.*)$", part)
            code, rng = (m.group(1), m.group(2).strip()) if m else (part, "")
            if code not in AF_BOOK and part.strip() in AF_BOOK:
                code, rng = part.strip(), ""
            book = AF_BOOK.get(code)
            if book is None:
                raise KeyError(f"portion {r.portion}: unknown book code {code!r} "
                               f"in boundaries {r.boundaries!r}")
            if not rng:
                spans.append((r.portion, book, 0, 0, 10 ** 6, 10 ** 6, r.opps))
                continue
            a, _, b = DASH.split(rng)[0], None, DASH.split(rng)[-1]
            sc, sv = _point(a, 1)
            ec, ev = _point(b, 10 ** 6)
            spans.append((r.portion, book, sc, sv, ec, ev, r.opps))
    out = pd.DataFrame(spans, columns=["portion", "book", "start_ch", "start_vs",
                                       "end_ch", "end_vs", "af_opps"])
    if len(out.portion.unique()) != 76:
        raise ValueError(f"{len(out.portion.unique())} portions parsed, expected 76")
    return out


def assign_portion(w: pd.DataFrame, path: str = AF_PORTIONS) -> pd.Series:
    """Label every word with its Andersen-Forbes portion (NaN if outside them).

    A-F cover the whole Hebrew Bible, so words should fall outside only where a
    portion excludes material -- their Aramaic exclusions in Daniel and Ezra are
    described in the `contents` column but are NOT applied here, because the
    boundaries column does not encode them. Anything relying on those exclusions
    must apply them explicitly; `verify()` reports how much text is involved.
    """
    spans = parse_portions(path)
    ch = pd.to_numeric(w.chapter, errors="coerce").fillna(-1).astype(int).values
    vs = pd.to_numeric(w.verse, errors="coerce").fillna(-1).astype(int).values
    out = pd.Series(np.nan, index=w.index, dtype="float")
    for book, grp in spans.groupby("book"):
        in_book = (w.book == book).values
        if not in_book.any():
            continue
        for _, s in grp.iterrows():
            after = (ch > s.start_ch) | ((ch == s.start_ch) & (vs >= s.start_vs))
            before = (ch < s.end_ch) | ((ch == s.end_ch) & (vs <= s.end_vs))
            if s.start_ch == 0:
                sel = in_book
            else:
                sel = in_book & after & before
            out.values[sel] = s.portion
    return out


UNITS = {
    "chapter": lambda w: w.chapter_id,
    "book": lambda w: w.book,
    "portion": assign_portion,
}


# --------------------------------------------------------------------------
# aggregation
# --------------------------------------------------------------------------
def aggregate(w: pd.DataFrame, index: str | Index, by: str = "chapter",
              min_den: int = 0) -> pd.DataFrame:
    """Score every word by `index` and aggregate to `by`.

    Returns num, den and rate per unit. `min_den` drops units with too little
    evidence; it defaults to 0 so that nothing is silently discarded.
    """
    idx = INDICES[index] if isinstance(index, str) else index
    if not idx.implemented:
        idx.score(w)  # raises with the explanation
    sc = idx.score(w)
    unit = UNITS[by](w) if callable(UNITS[by]) else w[UNITS[by]]
    out = (sc.assign(unit=unit.values)
             .dropna(subset=["unit"])
             .groupby("unit", sort=True)[["num", "den"]].sum())
    out["rate"] = np.where(out.den > 0, out.num / out.den.replace(0, np.nan), np.nan)
    if min_den:
        out = out[out.den >= min_den]
    out.index.name = by
    return out


def compare_opportunity_counts(w: pd.DataFrame, index: str = "variable_form"
                               ) -> pd.DataFrame:
    """Our opportunity count against Andersen-Forbes', portion by portion.

    This is the check that tells you whether a candidate definition of "spelling
    opportunity" is theirs. A ratio far from 1 means the definitions differ, and
    by how much; it does not by itself say which is right.
    """
    ours = aggregate(w, index, by="portion")
    theirs = (parse_portions().groupby("portion").af_opps.first())
    out = ours.join(theirs, how="outer")
    out["ratio"] = out.den / out.af_opps
    return out.rename(columns={"den": "our_opportunities", "af_opps": "af_opportunities"})


# --------------------------------------------------------------------------
# the analysis units the existing notebooks use
# --------------------------------------------------------------------------
EBH = ["Genesis", "Exodus", "Leviticus", "Numbers", "Deuteronomy", "Joshua",
       "Judges", "1_Samuel", "2_Samuel", "1_Kings", "2_Kings"]
LBH = ["Esther", "Daniel", "Ezra", "Nehemiah", "1_Chronicles", "2_Chronicles"]


def ebh_lbh_chapters(w: pd.DataFrame, index: str = "internal_mater",
                     min_words: int = 100) -> pd.DataFrame:
    """Step 5's unit of analysis: chapters of the 17 conventional EBH/LBH books.

    Chapters under `min_words` usable words are dropped -- an aggregate rate over
    forty words is mostly sampling noise. EBH/LBH is a conventional grouping of
    books taken as given; it is not an independent dating and this function does
    not make it one.
    """
    d = w[w.book.isin(EBH + LBH)]
    rate = aggregate(d, index, by="chapter")
    meta = d.groupby("chapter_id").agg(book=("book", "first"),
                                       words=("has_int_M", "size"))
    meta.index.name = "chapter"
    out = meta.join(rate)
    out["stratum"] = np.where(out.book.isin(LBH), "LBH", "EBH")
    return out[out.words >= min_words].sort_index()


# --------------------------------------------------------------------------
# verification
# --------------------------------------------------------------------------
#          what                                   expected  where it is recorded
CHECKS = [("usable words",                          418_814, "99.6028% of 420,484; CLAUDE.md rounds to 99.60%"),
          ("form-groups",                            44_818, "CLAUDE.md"),
          ("varying tokens",                         45_424, "CLAUDE.md"),
          ("lexemes involved",                          875, "CLAUDE.md"),
          ("David defective",                           789, "case study 1"),
          ("David plene",                               286, "case study 1"),
          ("step 5 chapters",                            435, "step 5 §2.1"),
          ("step 5 LBH chapters",                        101, "step 5 §2.1"),
          ("A-F portions",                                76, "A-F Table 7.1"),
          ("A-F opportunities",                      108_943, "A-F Table 7.1, summed"),
          ("step 5 §3.2 margin ×100",                    -100, "step 5 §3.2: -1.00 within-stratum SD")]


def stratum_margin(rates: pd.Series) -> tuple[float, float, list[str]]:
    """Gap between the highest EBH book and the lowest LBH book, in pooled SDs.

    The statistic of step 5 §3.2 and §3.3 of the David notebook. Negative means
    the strata overlap: some late book scores below some early one.
    """
    a, b = rates[[x for x in EBH]], rates[[x for x in LBH]]
    pooled = np.sqrt((a.var(ddof=1) * (len(a) - 1) + b.var(ddof=1) * (len(b) - 1))
                     / (len(a) + len(b) - 2))
    m = b.min() - a.max()
    mis = [x for x in rates.index
           if (x in LBH and rates[x] < a.max()) or (x in EBH and rates[x] > b.min())]
    return float(m), float(m / pooled), sorted(mis)


def verify(w: pd.DataFrame | None = None, quiet: bool = False) -> bool:
    """Reproduce the numbers the notebooks already publish. Returns True if all pass.

    This is the guard on the refactor: it fails loudly if the shared substrate
    here ever stops matching the analyses it was extracted from.
    """
    w = load_mt(verbose=False) if w is None else w
    dav = w[(w.lex == "DWD==/") & (w.sp == "nmpr")]
    ch = ebh_lbh_chapters(w)
    spans = parse_portions()
    got = {
        "usable words": len(w),
        "form-groups": w.groupby(FORM, sort=False).ngroups,
        "varying tokens": int(w.varies.sum()),
        "lexemes involved": int(w.loc[w.varies, "lex"].nunique()),
        "David defective": int((dav.g_cons == "DWD").sum()),
        "David plene": int((dav.g_cons == "DWJD").sum()),
        "step 5 chapters": len(ch),
        "step 5 LBH chapters": int((ch.stratum == "LBH").sum()),
        "A-F portions": int(spans.portion.nunique()),
        "A-F opportunities": int(spans.groupby("portion").af_opps.first().sum()),
        # step 5 §3.2's aggregate row, rebuilt here: chapter rates >= 100 words,
        # unweighted mean per book. Reproducing this is what shows the registry
        # feeds the analyses the same numbers they computed inline.
        "step 5 §3.2 margin ×100": round(
            stratum_margin(ch.groupby("book").rate.mean())[1] * 100),
    }
    ok = True
    for name, expected, where in CHECKS:
        good = got[name] == expected
        ok &= good
        if not quiet:
            print(f"  {'ok ' if good else 'FAIL'}  {name:18s} {got[name]:>8,}"
                  f"   expected {expected:>8,}   ({where})")

    port = assign_portion(w)
    unplaced = int(port.isna().sum())
    if not quiet:
        print(f"  --    words outside every A-F portion: {unplaced:,} "
              f"({unplaced / len(w):.2%}) -- their Aramaic exclusions are not applied")
        for name, idx in INDICES.items():
            mark = "" if idx.implemented else "   [NOT IMPLEMENTED]"
            print(f"  --    index '{name}'{mark}")
    return bool(ok)


if __name__ == "__main__":
    words = load_mt()
    print("\nverification:")
    all_ok = verify(words)
    print("\nindex rates over the whole MT:")
    for nm, ix in INDICES.items():
        if ix.implemented:
            s = ix.score(words)
            print(f"  {nm:22s} {s.num.sum() / s.den.sum():.4f}   "
                  f"(denominator {int(s.den.sum()):,} of {len(words):,} words)")

    print("\nbook-level separation of the strata, step 5 §3.2's construction:")
    for nm, ix in INDICES.items():
        if not ix.implemented:
            continue
        chs = ebh_lbh_chapters(words, index=nm)
        m, sd, mis = stratum_margin(chs.groupby("book").rate.mean())
        print(f"  {nm:16s} margin {m:+.4f} ({sd:+.2f} SD)  "
              f"{'separates' if m > 0 else 'OVERLAPS'}")
        print(f"  {'':16s} misordered: {', '.join(mis) if mis else 'none'}")
    print("  Both aggregate indices overlap, so step 5's book-level failure is not")
    print("  an artefact of the internal-mater operationalisation.")

    cmp_ = compare_opportunity_counts(words)
    print("\nour opportunity set against Andersen-Forbes', over their 76 portions:")
    print(f"  ours {int(cmp_.our_opportunities.sum()):,} against theirs "
          f"{int(cmp_.af_opportunities.sum()):,}")
    print(f"  ratio per portion: median {cmp_.ratio.median():.2f}, "
          f"range {cmp_.ratio.min():.2f}-{cmp_.ratio.max():.2f}")
    print("  The ratio is not constant, so `variable_form` is not a rescaling of")
    print("  their instrument -- it weights the portions differently. That is the")
    print("  gap step 6 has to close, and the reason it cannot be waved through.")
    print("\nall checks passed" if all_ok else "\nCHECKS FAILED")
