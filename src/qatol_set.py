# -*- coding: utf-8 -*-
"""The qatol lexeme set, defined once for the qatol-only rebuilds.

Steps 1-4 already work on the qatol nouns and adjectives. The rebuilds of steps
3b, 5, 5b, 6b and 6c (the `*_qatol.ipynb` notebooks, Oct 2026) restrict their
corpus-wide designs to the same set, and they all take it from here, so that
"qatol" means one thing in every one of them.

The set is parsed from `results/qatol_xaxox_lexemes_bhsa.txt`, which records the
Text-Fabric query that produced it. 102 rows, 101 distinct `lex` values (`MZWN/`
is listed once per language). `lex` is BHSA 2021's, so it joins `matres_mt.csv`
and BHSA directly; `sp` is restricted to subs/adjv as in the query.

**Aramaic is excluded.** `KRWZ/` 'herald' is Aramaic-only (Dan 3) and is dropped,
leaving **100 Hebrew lexemes**. `MZWN/` 'food' is kept as the Hebrew lexeme
(Gen 45:23, 2 Chr 11:23); its Aramaic homonym (Dan 4) shares the `lex` string,
so the language filter has to sit in the data, not here — and it does: every data
source is Hebrew-only (`matres_mt.csv` and `vocalization.py` keep Hebrew words
only; the MT rows of the slot CSV all join to `matres_mt.csv`'s `tf_id`). Checked
22 Oct 2026: 0 Aramaic tokens in any qatol base; `KRWZ/` has 0 tokens in any
witness, so dropping it changes no result.
"""
from __future__ import annotations

import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
LEXFILE = os.path.join(ROOT, "results", "qatol_xaxox_lexemes_bhsa.txt")

_ROW = re.compile(r"^(\S+/)\s+\S+\s+\S+\s+(subs|adjv)\s")
SP = ("subs", "adjv")
ARAMAIC_ONLY = {"KRWZ/"}


def qatol_lexemes(path: str = LEXFILE) -> set[str]:
    """The 100 Hebrew qatol `lex` values (Aramaic-only KRWZ/ dropped)."""
    with open(path, encoding="utf-8") as f:
        lx = {m.group(1) for m in map(_ROW.match, f) if m}
    assert len(lx) == 101, len(lx)
    lx -= ARAMAIC_ONLY
    assert len(lx) == 100, len(lx)
    return lx


def is_qatol(df, lex_col: str = "lex", sp_col: str = "sp"):
    """Boolean mask: qatol lexeme *and* noun/adjective part of speech."""
    return df[lex_col].isin(qatol_lexemes()) & df[sp_col].isin(SP)


def rec_blocks(rec_signs_stem):
    """Boolean mask: True where a Scroll token must be dropped as reconstructed.

    The rule for the qatol words (decided 14 Dec 2026): keep a token when no stem
    letter is an editorial restoration, or when only the **first** one is. The
    first consonant stands before the qamets, outside the o slot, so restoring it
    does not touch the evidence for or against the waw. A restored second or later
    letter drops the token. `rec_signs_stem` is aligned to `stem` ('r' restored,
    'n' extant), so prefixes play no part.

    Until 14 Dec 2026 every token with any restored stem letter was dropped
    (`rec_signs_stem.str.contains("r")`). In this data all 36 tokens that rule
    dropped have only their first letter restored, so the new rule keeps them all.
    """
    return rec_signs_stem.str[1:].str.contains("r")


if __name__ == "__main__":
    print(len(qatol_lexemes()), "Hebrew qatol lexemes")
