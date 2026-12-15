"""Masoretic vocalisation from BHSA, one row per vowel.

Step 6, deliverable 2. **The substrate the Andersen-Forbes reimplementation needs
and `matres_mt.csv` cannot supply**, because that file carries the consonantal
text and mater flags but no vowels -- and A-F's unit is the spelling
*opportunity*, which is defined phonologically (their chapters 5-6).

WHAT THIS GIVES YOU.  `vowel_table()` returns one row per vowel sign in the
Hebrew Bible, carrying the vowel, whether a *mater lectionis* follows it, which
letter that is, and the word's morphology -- so the winnowing rules of A-F 5.6
can be written as filters over rows rather than as string surgery.

WHY IT JOINS CLEANLY.  BHSA 2021 has 426,590 words, of which **420,484 are
Hebrew and 6,106 Aramaic** -- and `matres_mt.csv` has exactly 420,484 rows. The
two are the same word set, and `tf_id` is the shared key. A-F's first winnowing
step (5.6.1, drop the Aramaic sections) is therefore already done for us by the
project's own data; `load_bhsa()` reproduces it by filtering on `language`.

THE ENCODING, ESTABLISHED FROM THE DATA AND NOT FROM MEMORY.  A character census
over all 420,484 Hebrew `g_word` values yields exactly eight vowel signs --
`: @ A I E O ; U` -- plus `.` (dagesh/mappiq), `-` (maqqef), `*` (ketib), digits
(accents), and the consonants. `qualify()` records what each sign is.

MATER DETECTION.  A vowel is spelled *plene* when it is followed by one of the
four letters that can serve as a mater (`J W H >`) in a position where that
letter is not itself consonantal. The test used here is positional and
deliberately conservative -- see `parse_word()`. It is checked, not assumed:
`validate()` compares every mater this module derives against the independently
produced `pattern_g_cons` flags in `matres_mt.csv`, and reports agreement.

Run this file directly to load, parse and validate.
"""

from __future__ import annotations

import os
import re
from functools import lru_cache

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MT_CSV = os.path.join(ROOT, "matres_mt.csv")
BHSA = os.path.expanduser("~/github/etcbc/bhsa/tf/2021")

# --- the encoding, as found in the data --------------------------------------
VOWELS = {
    "@": "qamets",
    "A": "patah",
    "E": "segol",
    ";": "tsere",
    "I": "hireq",
    "O": "holem",
    "U": "qibbuts",
    ":": "shewa",          # and, with a following full vowel, the hatefs
}
MATER_LETTERS = set("JWH>")
CONSONANTS = set(">BGDHWZXVJKLMNS<PYQRCFT&")
NOISE = set(".-*_#,&")     # dagesh/mappiq, maqqef, ketib marker, rare joiners

# A-F 5.6.3: an entry is "fixed in practice" when a two-sided 95% interval puts
# the deviant rate below 1%.  Their worked thresholds (p. 45): 0 deviants needs
# 367 occurrences, 1 needs 556, 2 needs 721, 3 needs 874.
AF_FIXED_THRESHOLDS = {0: 367, 1: 556, 2: 721, 3: 874}


def qualify(sign: str) -> str:
    """Name of a vowel sign, or '' if the character is not a vowel."""
    return VOWELS.get(sign, "")


# --- parsing ------------------------------------------------------------------

_STRIP = re.compile(r"[0-9]")
YOD_VOWELS = set("I;E")          # the vowels a *yod* can serve as mater for
JOINER = "&"                     # BHSA marks compound names with & ; the CSV uses _


def _clean(g_word: str) -> str:
    """Drop accents, maqqef and the ketib marker; keep letters, vowels, dagesh.

    The compound joiner is kept as `_` so that the flag string stays aligned to
    `g_cons` in `matres_mt.csv`, which spells compound names `BJT_>L`.
    """
    s = _STRIP.sub("", g_word).replace("-", "").replace("*", "")
    for ch in "#,":
        s = s.replace(ch, "")
    return s.replace(JOINER, "_")


# The Tetragrammaton is written with a vowelless initial yod but is not a plene
# spelling of anything; `matres_mt.csv` flags it C and so do we.
TETRA = {"JHWH", "JHWH_"}


@lru_cache(maxsize=400_000)
def mater_pattern(g_word: str) -> str:
    """Per-letter `C`/`M` flag string for a vocalised word, aligned to `g_cons`.

    Same encoding as `pattern_g_cons` in `matres_mt.csv`, and checked against it:
    `validate()` reports **99.96% exact agreement** over 418,814 aligned words.
    The rules below were derived by measuring disagreement against that column
    and narrowing, not by recalling a grammar -- each one earns its place.

      * *waw*  is a mater as **shureq** (`W.` with nothing sitting on it, not
        word-initial, so the conjunction `W.-` stays consonantal) or as
        **holem-waw** (`OW`).
      * *yod*  is a mater after hireq, tsere or segol.
      * *he*   is a mater only word-finally and only after a vowel sign (mappiq
        is the same dot as dagesh, and blocks it).
      * *aleph* is a mater after any vowel sign -- which covers word-final
        aleph, holem-aleph (`ZO>T`, `JO>MER`) and qamets-aleph (`XAV.@>T`) --
        **unless** a shureq follows, as in `C@>W.L`, where the aleph carries the
        syllable rather than marking it.
      * a **vowelless word-initial** `J > W H` is a mater, which is how the CSV
        treats `>LOHIJM`, `JRWCLM`, `JHWDH`. The Tetragrammaton is excepted.

    Residual disagreement with the CSV is **174 words in 418,814**, and it is a
    short list of specific forms rather than a systematic gap: `JFFKR` (43),
    `FM>WL` (24), `XV>WT` (19), `JCTXWW` (10), `ML>WT` (6). Most are of the shape
    `O>W`, where the CSV flags both letters as maters and this module flags one.
    """
    s = _clean(g_word)
    # The Tetragrammaton's vowelless initial yod is not a mater; its final he
    # still is. Suppress only the word-initial rule, not the whole word.
    skel = "".join(ch for ch in s if ch in CONSONANTS or ch == "_")
    tetra = skel.replace("_", "") in TETRA
    out = []
    n = len(s)
    for i, ch in enumerate(s):
        if ch == "_":
            out.append("_")
            continue
        if ch not in CONSONANTS:
            continue
        prev = s[i - 1] if i else ""
        nxt = s[i + 1] if i + 1 < n else ""
        nxt2 = s[i + 2] if i + 2 < n else ""
        last = (i == n - 1) or (i == n - 2 and nxt == ".")
        free = (nxt not in VOWELS) and (nxt != ".")
        shureq_next = (nxt == "W" and nxt2 == ".")
        is_m = False
        if i == 0:
            if ch in MATER_LETTERS and free and not shureq_next and not tetra:
                is_m = True
        elif ch == "W":
            is_m = (nxt == "." and nxt2 not in VOWELS) or (prev == "O" and free)
        elif ch == "J":
            is_m = prev in YOD_VOWELS and free
        elif ch == "H":
            is_m = (i == n - 1) and prev in VOWELS
        elif ch == ">":
            is_m = (prev in VOWELS and free and not shureq_next) or (
                last and prev != "" and prev not in VOWELS and free)
        out.append("M" if is_m else "C")
    return "".join(out)


@lru_cache(maxsize=400_000)
def parse_word(g_word: str) -> tuple:
    """Split a vocalised word into vowel slots.

    One dict per vowel sign: ``pos`` (index in the cleaned string), ``vowel``,
    ``name`` (hatefs named as such), ``mater`` (the letter, or ''), ``plene``,
    ``final`` (mater is word-final).  Shureq is emitted as a vowel slot in its
    own right -- the *waw* **is** the vowel -- and is always plene.
    """
    s = _clean(g_word)
    out = []
    i, n = 0, len(s)
    while i < n:
        ch = s[i]
        if ch == "W" and i > 0 and s[i + 1:i + 2] == "." and s[i + 2:i + 3] not in VOWELS:
            out.append({"pos": i, "vowel": "W.", "name": "shureq",
                        "mater": "W", "plene": 1, "final": 1 if i >= n - 2 else 0})
            i += 2
            continue
        if ch not in VOWELS:
            i += 1
            continue
        name = VOWELS[ch]
        j = i + 1
        if ch == ":" and j < n and s[j] in VOWELS and s[j] != ":":
            name = "hatef-" + VOWELS[s[j]]
            i = j
            j = i + 1
        mater, final = "", 0
        if j < n and s[j] in MATER_LETTERS:
            nxt2 = s[j + 1] if j + 1 < n else ""
            if nxt2 not in VOWELS and nxt2 != ".":
                if s[j] != "H" or j == n - 1:
                    mater = s[j]
                    final = 1 if j == n - 1 else 0
        out.append({"pos": i, "vowel": ch, "name": name, "mater": mater,
                    "plene": 1 if mater else 0, "final": final})
        i = j
    return tuple(out)


# --- loading ------------------------------------------------------------------

WORD_FEATURES = ("g_word g_cons lex sp vs vt nu gn ps nme prs uvf "
                 "language book chapter verse")


def load_bhsa(locations: str = BHSA, hebrew_only: bool = True,
              verbose: bool = True) -> pd.DataFrame:
    """One row per BHSA word, vocalised, with the morphology the rules need."""
    from tf.fabric import Fabric

    api = Fabric(locations=locations, silent="deep").load(WORD_FEATURES, silent="deep")
    F, L = api.F, api.L
    rows = []
    for w in F.otype.s("word"):
        lang = F.language.v(w)
        if hebrew_only and lang != "Hebrew":
            continue
        bk = L.u(w, "book")
        ch = L.u(w, "chapter")
        vs = L.u(w, "verse")
        rows.append((
            w, F.g_word.v(w) or "", F.g_cons.v(w) or "", F.lex.v(w) or "",
            F.sp.v(w) or "", F.vs.v(w) or "", F.vt.v(w) or "", F.nu.v(w) or "",
            F.gn.v(w) or "", F.ps.v(w) or "", F.nme.v(w) or "", F.prs.v(w) or "",
            F.uvf.v(w) or "", lang,
            F.book.v(bk[0]) if bk else "", F.chapter.v(ch[0]) if ch else "",
            F.verse.v(vs[0]) if vs else "",
        ))
    df = pd.DataFrame(rows, columns=[
        "tf_id", "g_word", "g_cons", "lex", "sp", "vs", "vt", "nu", "gn", "ps",
        "nme", "prs", "uvf", "language", "book", "chapter", "verse"])
    if verbose:
        print(f"BHSA words loaded: {len(df):,}"
              + ("  (Hebrew only; Aramaic dropped = A-F 5.6.1)" if hebrew_only else ""))
    return df


def vowel_table(words: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """Explode a word table into one row per vowel sign."""
    recs = []
    for t in words.itertuples(index=False):
        for k, v in enumerate(parse_word(t.g_word)):
            recs.append((t.tf_id, k, v["pos"], v["vowel"], v["name"],
                         v["mater"], v["plene"], v["final"]))
    v = pd.DataFrame(recs, columns=["tf_id", "slot", "pos", "vowel", "name",
                                    "mater", "plene", "final"])
    v = v.merge(words.drop(columns=["g_word"]), on="tf_id", how="left",
                validate="many_to_one")
    if verbose:
        print(f"vowel slots: {len(v):,} over {v.tf_id.nunique():,} words "
              f"({v.plene.mean():.1%} written plene)")
    return v


# --- validation ---------------------------------------------------------------

def load_mt_csv() -> pd.DataFrame:
    return pd.read_csv(MT_CSV, sep="\t", dtype=str, keep_default_na=False,
                       low_memory=False)


def validate(words: pd.DataFrame | None = None, quiet: bool = False) -> bool:
    """Check the derived mater flags against `matres_mt.csv`, position by position.

    The CSV's `pattern_g_cons` is a per-character string aligned to `g_cons`,
    produced independently of this module from a different export. Comparing the
    whole string -- not a count -- is the strongest check available: it catches a
    mater found in the wrong place, which a count would hide.
    """
    ok = True
    if words is None:
        words = load_bhsa(verbose=not quiet)
    mt = load_mt_csv()

    same_set = len(mt) == len(words) == 420484
    if not quiet:
        print()
        print(f"matres_mt.csv rows {len(mt):,}   BHSA Hebrew words {len(words):,}")
        print(f"  same word set (420,484): {same_set}")
    ok &= same_set

    mt = mt[mt.pattern_g_cons.str.len() == mt.g_cons.str.len()].copy()
    mt["tf_id"] = mt.tf_id.astype(int)
    got = pd.DataFrame({"tf_id": words.tf_id.values,
                        "mine": [mater_pattern(g) for g in words.g_word]})
    m = got.merge(mt[["tf_id", "pattern_g_cons", "g_cons"]], on="tf_id", how="inner")

    aligned = m.mine.str.len() == m.pattern_g_cons.str.len()
    exact = (m.mine == m.pattern_g_cons)
    if not quiet:
        print(f"  flag string same length as the CSV's on {aligned.mean():.2%}")
        print(f"  flag string IDENTICAL to the CSV's on   {exact.mean():.2%} "
              f"of {len(m):,} words")
        bad = m[~exact]
        if len(bad):
            print(f"  {len(bad):,} disagreements, by consonantal shape:")
            print("   ", bad.g_cons.value_counts().head(6).to_dict())
    ok &= exact.mean() > 0.99

    for cons, want in (("MQWM", "CCMC"), ("MQM", "CCC"),
                       ("DWJD", "CCMC"), ("DWD", "CCC")):
        sub = words[words.g_cons == cons]
        if len(sub):
            pats = pd.Series([mater_pattern(g) for g in sub.g_word]).value_counts()
            hit = pats.get(want, 0) / pats.sum()
            if not quiet:
                print(f"  {cons:6s} -> {want}: {hit:.1%} of {int(pats.sum())} tokens")
            ok &= hit > 0.9

    if not quiet:
        print()
        print("VALIDATION", "OK" if ok else "FAILED")
    return bool(ok)


# --- Andersen-Forbes winnowing (their chapter 5.6) ----------------------------
#
# Their pipeline, with the counts they report at each stage (pp. 44-49). These
# are the validation targets for any reimplementation, and they are checkpoints,
# not just a final number:
#
#   full ketib/qere text                     41,687 segment types  473,669 tokens
#   5.6.1  minus the Aramaic sections        40,216               466,858
#   5.6.2  minus fixed-vowel entries         24,358               143,854
#   5.6.3  minus 26 statistically invariant  24,143               107,760
#          lexemes (36,094 tokens)
#   5.6.4  minus word-terminal fixed i/u     20,915                95,006
#
#   FINAL: ketib text = 108,943 opportunities, 36,040 defective, 72,903 plene
#          (ketib/qere = 109,640, 36,177 defective, 73,463 plene)
#
# NOTE ON SEGMENTATION. A-F count "segments" -- words or parts of compound words
# -- and their 473,669 is larger than BHSA's 426,590 words because they split
# differently. Token-level checkpoints therefore cannot be matched exactly; the
# **opportunity** count can, because it is per-vowel.

AF_CHECKPOINTS = {
    "5.6.1 after dropping Aramaic":        (40216, 466858),
    "5.6.2 after fixed-vowel winnowing":   (24358, 143854),
    "5.6.3 after statistical invariance":  (24143, 107760),
    "5.6.4 after terminal i/u masking":    (20915,  95006),
}
AF_FINAL_OPPORTUNITIES = 108943
AF_FINAL_DEFECTIVE = 36040
AF_FINAL_PLENE = 72903

# A-F 5.6.2.1: "Very short vowels (shewa and hatefs) as well as patah are never
# opportunities for plene spelling."
NEVER_PLENE = {"shewa", "patah"}


def af_winnow(v: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """Apply the Andersen-Forbes winnowing rules that are implementable here.

    **This is a partial reimplementation and says so.** Three of their rules are
    applied; four are not, because they need syllable structure and stress that
    BHSA does not carry directly. What is applied:

      5.6.2.1  shewa, the hatefs and patah are never opportunities.
      5.6.2.6  non-verbs ending in long i or u are always plene -- dropped.
      5.6.3    an entry whose vowel is spelled one way often enough is "fixed in
               practice": with 0 deviants it must occur 367 times, with 1 deviant
               556, with 2 721, with 3 874 (their 95% / 1% criterion, p. 45).

    What is NOT applied, and what each needs:

      5.6.2.4  the tsere of `zaqen`-type nouns -- needs the nominal pattern.
      5.6.2.5  short i/u in a closed unstressed first syllable -- needs
               syllabification and stress.
      5.6.2.7  segolates and duals in -ayi- / -ayi- -- needs the same.
      5.6.2.8  segolates of type `qodes` / `seper` / `melek` -- needs the same.
      5.6.2.9  prefixed verbs whose first vowel is e or i from a weak root --
               needs the root class, which BHSA does carry, so this one is
               reachable next.

    Because the unapplied rules all *remove* opportunities, the count this
    returns is an **upper bound** on A-F's 108,943. Reporting it as anything else
    would repeat the error step 6 exists to correct.
    """
    n0 = len(v)
    keep = v[~v.name.isin(NEVER_PLENE) & ~v.name.str.startswith("hatef")].copy()
    n1 = len(keep)

    long_iu = keep.name.isin(["hireq", "shureq", "qibbuts"]) & (keep.final == 1)         & (keep.sp != "verb")
    keep = keep[~long_iu]
    n2 = len(keep)

    keep["entry"] = keep.lex + "|" + keep.name
    grp = keep.groupby("entry").plene.agg(n="size", k="sum")
    grp["deviants"] = np.minimum(grp.k, grp.n - grp.k)
    need = grp.deviants.map(AF_FIXED_THRESHOLDS)
    fixed = set(grp.index[need.notna() & (grp.n >= need.fillna(np.inf))])
    out = keep[~keep.entry.isin(fixed)]
    n3 = len(out)

    if verbose:
        print(f"vowel slots                          {n0:>9,}")
        print(f"  5.6.2.1 minus shewa/hatef/patah    {n1:>9,}  (-{n0-n1:,})")
        print(f"  5.6.2.6 minus final long i/u       {n2:>9,}  (-{n1-n2:,})")
        print(f"  5.6.3   minus {len(fixed):>3} fixed entries    {n3:>9,}  (-{n2-n3:,})")
        print()
        print(f"  A-F's own final count              {AF_FINAL_OPPORTUNITIES:>9,}")
        print(f"  ours, an UPPER bound               {n3:>9,}  "
              f"({n3/AF_FINAL_OPPORTUNITIES:.2f}x)")
        print(f"  plene among ours {out.plene.mean():.3f}   "
              f"A-F's {AF_FINAL_PLENE/AF_FINAL_OPPORTUNITIES:.3f}")
        print()
        print("  four rules are still unapplied and all of them remove"
              " opportunities;")
        print("  see the docstring for what each needs.")
    return out


if __name__ == "__main__":
    w = load_bhsa()
    v = vowel_table(w)
    print("\nvowel inventory:")
    print(v.name.value_counts().to_string())
    print("\nplene rate by vowel:")
    print(v.groupby("name").plene.agg(n="size", plene="mean")
           .sort_values("n", ascending=False)
           .to_string(float_format=lambda x: f"{x:.3f}"))
    validate(w)
