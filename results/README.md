# results/

Everything in here is produced by code in `src/`, and nothing in here is edited
by hand. Two tables are *transcriptions* rather than parses -- `af_portions.tsv`
is extracted mechanically, `tov_qsp_scrolls.tsv` is typed from the page and then
re-checked against it -- but both are still written only by their script. The two source CSVs are *not* here — they are inputs, and they stay at
the project root.

| file | produced by | what it is |
|---|---|---|
| `qatol_xaxox_lexemes_bhsa.txt` | a BHSA Text-Fabric query, recorded in the file's own header | the 102 nouns/adjectives of the *qatōl* (*xaxōx*) shape — the lexeme set of case study 2 |
| `qatol_lexeme_roots_bhsa.tsv` | BHSA (`root`, `gloss`, `freq_lex`) | one row per *qatōl* lexeme; the input to the step-3 coding |
| `qatol_lexeme_coding.tsv` | `src/step3_coding/` (see its README) | **the step-3 coding**: word-formation class, origin of the ō, SDBH semantic domain, with a `*_source` column behind every hand-codable field. Domains are UBS/SDBH v0.9.2, **CC BY-SA 4.0 — attribution required in any publication** |
| *(columns added 27 Oct 2026)* | `src/step3_coding/apply_review.py` | `qatol_lexeme_coding.tsv` now also carries `o_origin_reviewed`, `o_origin_strict` (high-confidence codes only, else `uncertain`) and the reviewer's verdict and confidence (the reviewer's evidence and comments are not published). The original `o_origin` is unchanged. **4 Nov 2026:** also `o_review_round2` (second review round; *ṣāḥōr* by the authors' parity ruling) and `o_author_decision` (*qārôb*); both feed `o_origin_reviewed` |
| `o_origin_review_sheet.csv` | `src/step3_coding/make_review_sheet.py` | **the reviewer's sheet for `o_origin`** — the coding of each lexeme's *ō* origin, the evidence behind it (inflected forms from BHSA, in Hebrew and transliteration, with gemination of R3 starred), a `priority`/`why_flagged` column putting the 43 weak rows first, and four blank `REVIEW_*` columns. Carries **no spelling data**, deliberately: the coding is made blind to the outcome and the reviewer inherits that. **CSV rather than TSV, and utf-8-sig**, because it is opened, edited and sent back from Excel. Goes out with `o_origin_review_brief.docx` |
| `af_portions.tsv` | `src/step6_extract_af_portions.py` | Andersen–Forbes' seventy-six text portions (their Table 7.1), with their own opportunity count per portion (108,943 in total) — the validation target for any reimplementation of their measure |
| `figures/step4_predictor_ranking.png`, `figures/paper_fig_predictor_ranking.png` | `src/step4_inference_checks.ipynb`, Fig. S2b | the predictor ranking under chapter-grouped CV; the `paper_` copy has no title or footnote and is **Figure 4 of the paper** |
| `figures/paper_fig_o_origin.png` | `src/step3c_reviewed_coding.ipynb` | rate of full spelling by origin of the ō, **reviewed** coding, n ≥ 5, no title. Figure 5 of the paper |
| `figures/paper_fig_movers.png`, `figures/paper_fig_scale.png` | `src/make_paper_figs_witnesses.py` (runs step 2's notebook in memory and asserts its numbers) | Figures 8–9 of the paper: per-word change MT → Qumran-practice scrolls / other scrolls / SP (≥ 5 pairs), and the implicational scale over those **four** groups, transposed (49 lexemes seen in ≥ 2 groups; CR 0.982 vs null 0.889, step 2's construction). The Scrolls are split by `books/qsp_scrolls.txt`. No titles |
| `witness_checks_numbers.txt` | `src/make_paper_figs_witnesses.py` (checks added 9 Dec 2026, asserted) | Implicational scale inside each vowel-origin class; paired MT → witness by origin; one-directionality counted by word and by scroll; every a-o token in Freedman's three early MSS and Tov's pre-Samaritan texts; the seven maters in the qamets slot |
| `figures/paper_fig_david.png` | `src/make_paper_fig_david.py` (runs the David notebook in memory and asserts its numbers) | Figure 10 of the paper: (a) MT by book, (b) Scrolls by manuscript (≥ 3 evidence-bearing tokens) beside the MT of the same book, Qumran-practice scrolls as diamonds. No title |
| `figures/plate{1..8}_*.png`, `figures/plates.html` | `src/make_plates.py` | the eight-plate figure summary. **File names match plate numbers** — realigned 25 Aug 2026 after a plate was inserted at position 4; keep them in step or the folder and the document drift apart. |
| `figures/paper_fig_lexeme_rates.png`, `figures/paper_fig_lexeme_hist.png`, `figures/paper_fig_frequency.png` | `src/make_paper_fig_lexeme_rates.py`, `src/make_paper_fig_lexeme_hist.py`, `src/make_paper_fig_frequency.py` | Figures 1, 2 and 3 of the paper: rate of full spelling per lexeme, its distribution, and its relation to frequency (MT, n ≥ 5) |
| `figures/paper_fig_bookgroup_movers_mt.png`, `figures/paper_fig_books_adjusted_only.png` | `src/make_paper_fig_bookgroups.py` | Figures 6 and 7 of the paper: the words in the Pentateuch and elsewhere, and the book effects. The versions without `_mt` / `_only` have an extra panel that the paper does not use |
| `bookgroup_numbers.txt` | `src/make_paper_fig_bookgroups.py` | the numbers of section 5.4 |
| `prior_check_numbers.txt` | `src/check_priors.py` | the main mixed-model results with the default and with wider priors |
| `tov_qsp_scrolls.tsv` | `src/step6_extract_tov_qsp.py` | Tov's 28 biblical scrolls written in the **Qumran scribal practice** (*Textual Criticism of the Hebrew Bible*, 3rd rev. ed., p. 104), with the 12 clearest flagged. The external, non-circular criterion for the witness grouping that `qatol_spelling_witnesses.ipynb` §3.1 recovers from the data. Transcribed from the page, not parsed - the script re-checks it against the PDF and reports what it could not match |

Regenerating `af_portions.tsv` is one command and reproduces the file
byte-identically:

```bash
python src/step6_extract_af_portions.py
```

The notebooks in `src/` read these files as `results/<name>` — they `os.chdir`
to the project root in their first cell.
