# How `results/qatol_lexeme_coding.tsv` was produced

Run in this order, from **this** directory (`src/step3_coding/`), with the
`hebrew_spelling` interpreter. Inputs and the final table are found relative to
the project root, so the scripts work from anywhere; the two intermediates are
written into the working directory and are not checked in. Only
`results/qatol_lexeme_coding.tsv` is.

| step | script | needs | produces |
|---|---|---|---|
| 1 | `sdbh_join.py` | `sdbh_en.json`, `sdbh_domains.json` (see below) | `sdbh_match.tsv` |
| 2 | `gemination.py` | local BHSA via Text-Fabric | `gemination_evidence.tsv` |
| 3 | `make_coding.py` | both of the above | `../../results/qatol_lexeme_coding.tsv` |
| 4 | `make_review_sheet.py` | step 3's table + local BHSA | `../../results/o_origin_review_sheet.csv` |
| 5 | `apply_review.py` | step 3's table + `../../o_origin_review_completed.xlsx` | `o_origin_reviewed`/`o_origin_strict`/`o_review_*` columns, plus `o_review_round2` (second round, answered 4 Nov 2026, `REVIEW_ROUND2`) and `o_author_decision` (`AUTHOR_DECISIONS`: *qārôb*), added to `qatol_lexeme_coding.tsv` |
| 6 | `build_step3c_notebook.py` (run **from the project root**) | step 5's table | `../step3c_reviewed_coding.ipynb`, executed |

**Step 1–3 rewrite the table without the review columns**, so re-run step 5 after
any of them. Step 5 asserts that the reviewer left `o_origin_CODED` untouched
before it joins anything.

## External source

Semantic domains come from the **UBS Dictionary of Biblical Hebrew** v0.9.2
(English), © United Bible Societies 2023, adapted from the *Semantic Dictionary
of Biblical Hebrew* © 2000–2023 UBS, released **CC BY-SA 4.0**:

```
https://raw.githubusercontent.com/ubsicap/ubs-open-license/main/dictionaries/hebrew/JSON/UBSHebrewDic-v0.9.2-en.JSON
https://raw.githubusercontent.com/ubsicap/ubs-open-license/main/dictionaries/hebrew/JSON/UBSHebrewDicLexicalDomains-v0.9.2-en.JSON
```

The 23 MB source file is not checked in; re-download it to re-run step 1.
**Any publication using these domains must carry the CC BY-SA attribution.**

## Two things worth knowing before re-running

**Entries are matched by attestation, not by gloss.** SDBH lists verse
references for every sense, and the CSV says where each lexeme actually occurs
in the MT. The entry — and then the sense — with the largest overlap wins. 98
of 101 lexemes resolve with a positive overlap and none is left ambiguous.
Matching on consonantal skeleton alone would have left 38 homograph collisions.

**The gemination diagnostic has two traps, both hit and fixed.** The final
radical is the *last* consonant of the lexeme, not the third: in `GDWL/` the
third is the mater *waw*, and taking it disables the test for every plene
lexeme. And BHSA lemmatises *qāṭān* (`QVN=/`) apart from *qāṭōn* (`QVN/`), so
the geminated plural *qəṭannîm* sits with the sister lemma; `gemination.py`
collects both and reports which one supplied the evidence.

## The `o_origin` review sheet

Step 4 is not part of producing the coding — it exists to get the coding
*checked*. `make_review_sheet.py` re-reads `qatol_lexeme_coding.tsv` and joins
BHSA back onto it, so that a reviewer with no corpus access sees the evidence
each code rests on: every inflected form of the lexeme, in Hebrew and in ETCBC
transliteration, with the forms that double R3 starred, plus the sister lemmas
(the *qāṭōn* / *qāṭān* split that the diagnostic depends on).

**It carries no spelling data and must not start to.** `o_origin` is coded blind
to the outcome (`coding_scheme_step3.md`, ground rule 1) and a reviewer can only
inherit that if the sheet withholds it.

`priority` / `why_flagged` sort the weak rows to the top — 43 of 101: the 17
`uncertain`, the 9 coded by unsupported judgement, the 9 coded `a_shift` on a
gemination test that had **no inflected form to run on**, the 7 where the dagesh
in R3 could be *lene* rather than *forte*, and the one flagged CHECK. The
accompanying brief is `o_origin_review_brief.md` at the project root, sent
as `o_origin_review_brief.docx` (built by `src/md_to_docx.py`).

The sheet is **CSV, not TSV** — it is opened and edited in Excel and sent
back, so comma-delimited with quoting round-trips where a tab file would
not. `utf-8-sig` is what makes Excel show the Hebrew.
