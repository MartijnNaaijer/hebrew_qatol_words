# The spelling of *qatōl* nouns and adjectives in Biblical Hebrew

Data and code for Martijn Naaijer and Martin Ehrensvärd, "One Lexeme at a Time:
Rethinking Full Spelling as Lexical Diffusion" (in preparation).

The paper studies when the *ō* of words such as גָּדוֹל, שָׁלוֹם and אָדוֹן is written with
*waw* in the Masoretic Text (MT), the Samaritan Pentateuch (SP) and the biblical Dead Sea
Scrolls (DSS), and the spelling of the name David (דוד / דויד).

## Layout

| path | contents |
|---|---|
| `nouns_adjectives_incl_no_variation.csv` | nouns and adjectives in MT, SP and DSS; **one row per vowel slot**, not per word |
| `matres_mt.csv` | every Hebrew word of the MT, including proper nouns; one row per word |
| `coding_scheme_step3.md` | how the lexemes were coded (origin of the *ō*, word formation, semantic domain) |
| `books/qsp_scrolls.txt` | the scrolls in the Qumran scribal practice, after Tov 2012 |
| `src/` | notebooks and scripts; `src/README.md` describes each one |
| `results/` | derived tables and the paper's figures; `results/README.md` says what made each |
| `figures/` | figures of the exploratory notebook, and Table 1 |

Both CSV files are **tab-separated**. Read them with
`pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)`: empty strings and `-` are
meaningful values.

## Where the paper's results come from

| section | code |
|---|---|
| 5.1 Exploration of the MT | `src/qatol_spelling_MT_exploratory.ipynb`, `src/make_table_top10.py`, `src/make_paper_fig_lexeme_rates.py`, `src/make_paper_fig_lexeme_hist.py` |
| 5.2 What predicts the spelling | `src/step4_inference_checks.ipynb` |
| 5.3 What kind of word uses the waw? | `src/step3c_reviewed_coding.ipynb`, `src/step3_coding/` |
| 5.4 The Pentateuch and the rest of the MT | `src/make_paper_fig_bookgroups.py` |
| 5.5 and 5.6 The witnesses and their shared order | `src/qatol_spelling_witnesses.ipynb`, `src/make_paper_figs_witnesses.py`, `src/step6c_qsp_grouping.ipynb` |
| 5.7 David | `src/david_spelling_MT_DSS.ipynb`, `src/make_paper_fig_david.py` |

The other notebooks (steps 3b, 5, 5b and 6b) are further analyses that the paper does not
rely on. The text in some notebooks quotes numbers from before the last change to the data
selection; their stored output is current.

## Running the code

    python -m pip install -r requirements.txt
    python src/make_paper_fig_lexeme_rates.py

The David notebook reads the Text-Fabric corpus `etcbc/dss` 1.9 from
`~/github/etcbc/dss/tf/1.9`, and `src/vocalization.py` and some of `src/step3_coding/` read
BHSA 2021 from `~/github/etcbc/bhsa/tf/2021`.

Not included: the books that `src/step6_extract_*.py` read (copyright), the UBS dictionary
files (see `src/step3_coding/README.md` for the download) and the external reviewer's
original sheet, which `src/step3_coding/apply_review.py` needs. The tables these scripts
produce are in `results/`.

## Sources

<a href="https://CACCHT.github.io"><img src="assets/caccht-logo.png" alt="CACCHT logo" width="72"></a>

- MT: BHSA 2021, Eep Talstra Centre for Bible and Computer, https://github.com/ETCBC/bhsa
- SP and DSS: datasets of [CACCHT](https://CACCHT.github.io) (Creating Annotated Corpora of
  Classical Hebrew Texts), both CC BY-NC 4.0
  - SP: https://github.com/DT-UCPH/sp, version 6.0.3, text provided by the Samaritanus project, Halle
  - DSS: https://github.com/ETCBC/dss, version 1.9, based on Martin Abegg's transcriptions
- Semantic domains in `results/qatol_lexeme_coding.tsv`: UBS Dictionary of Biblical Hebrew
  v0.9.2, © United Bible Societies 2023, adapted from the *Semantic Dictionary of Biblical
  Hebrew* © 2000–2023 United Bible Societies, CC BY-SA 4.0

## Licence

© 2026 Martijn Naaijer and Martin Ehrensvärd. Licensed under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) (see `LICENSE`): you may
share and adapt this material for non-commercial purposes, with attribution.

This covers our own work. Material from the sources listed above stays under its own terms;
in particular, the semantic domains (the `sdbh_*` and `domain_code` columns of
`results/qatol_lexeme_coding.tsv`) are CC BY-SA 4.0.
