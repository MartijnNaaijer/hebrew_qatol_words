# src/

All the analysis code. `../README.md` says which file is behind which section and figure of the
paper. The notebooks are numbered by the step of the project they belong to. Some comments refer to
`CLAUDE.md`, the project's working log, or to drafts in `paper/`; these are not published.

## The paper's figures and checks

| file | makes |
|---|---|
| `make_table_top10.py` | Table 1 |
| `make_paper_fig_lexeme_rates.py` | Figure 1 |
| `make_paper_fig_lexeme_hist.py` | Figure 2 |
| `make_paper_fig_frequency.py` | Figure 3 |
| `make_paper_fig_bookgroups.py` | Figures 6 and 7, and the numbers of section 5.4 |
| `make_paper_figs_witnesses.py` | Figures 8 and 9, and the checks of sections 5.5 and 5.6 |
| `make_paper_fig_david.py` | Figure 10 |
| `check_priors.py` | the mixed models with wider priors (Methodology) |
| `qatol_set.py` | defines the lexeme set and the rule for restored letters; imported by the others |

Figure 4 is made by `step4_inference_checks.ipynb`, Figure 5 by `step3c_reviewed_coding.ipynb`.

## Notebooks and other scripts

| file | step |
|---|---|
| `david_spelling_MT_DSS.ipynb` | 1 — case study 1, דוד/דויד in the MT and the Scrolls |
| `qatol_spelling_MT_exploratory.ipynb` | 1 — what drives *qatōl* spelling in the MT |
| `qatol_spelling_witnesses.ipynb` | 2 — the same lexemes across MT, SP and the Scrolls |
| `qatol_lexeme_predictors.ipynb` | 3 — which *kind* of word takes the waw |
| `step3c_reviewed_coding.ipynb` | 3c — step 3 re-run on the **externally reviewed** `o_origin` coding (27 Oct 2026; re-run 4 Nov 2026 after review round 2); built by `step3_coding/build_step3c_notebook.py` |
| `step3b_holem_corpuswide.ipynb` | 3b — the same question over **every holem in the Bible** |
| `step3_coding/` | 3 — the scripts behind `../results/qatol_lexeme_coding.tsv` |
| `step4_inference_checks.ipynb` | 4 — clustering, grouped CV, beta-binomial null |
| `step5_dating_models.ipynb` | 5 — aggregate rate against a lexeme-aware model |
| `step5b_which_words_carry_it.ipynb` | 5b — which words carry the dating signal |
| `spelling_index.py` | 6 — the index registry; run it directly to self-test |
| `vocalization.py` | 6 — **Masoretic vocalisation from BHSA**, one row per vowel; run it directly to self-test |
| `verify_headline_numbers.py` | — **independent re-derivation of the load-bearing figures**; run it directly, every check asserts |
| `make_plates.py` + `plates_template.html` | — the eight-plate figure summary; regenerates `results/figures/` and the page |
| `step6_extract_af_portions.py` | 6 — Andersen–Forbes' Table 7.1 out of the PDF |
| `step6_extract_tov_qsp.py` | 6 — Tov's Qumran-scribal-practice scroll list |
| `step6c_qsp_grouping.ipynb` | 6c — is the shared order a scribal school? |
| `step6b_label_free_alignment.ipynb` | 6b — aligning the books without the EBH/LBH labels |

## Paths

The data (`matres_mt.csv`, `nouns_adjectives_incl_no_variation.csv`) and
`books/` are at the project root, one level up; generated tables are in
`../results/`.

- **Notebooks** open with a paths cell that `os.chdir`s to the project root and
  puts `src/` on `sys.path`. Everything after it is relative to the root —
  `"matres_mt.csv"`, `"results/qatol_lexeme_coding.tsv"` — and
  `import spelling_index` works. Open them from `src/` or from the root; either
  way the cell lands in the same place, and re-running it is harmless.
- **Scripts** derive the root from `__file__` and ignore the working directory.

Run everything with an environment that has the packages of `../requirements.txt`, for example:

```bash
python src/spelling_index.py
```

## *qatōl*-only rebuilds (22 Oct 2026)

`qatol_set.py` defines the 101-lexeme set once. `step3b_holem_corpuswide_qatol`,
`step5_dating_models_qatol`, `step5b_which_words_carry_it_qatol`,
`step6b_label_free_alignment_qatol` and `step6c_qsp_grouping_qatol` rerun those
steps on the *qatōl* nouns/adjectives with the step-1 holem-slot outcome. The
originals are unchanged. The paper does not rely on these notebooks.
