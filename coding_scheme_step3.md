# Coding scheme for step 3 — lexeme-level predictors of *qatōl* spelling

**Status: approved and executed, 14 Aug 2026.** Decisions in §8 were answered
SDBH · code them · drop both Aramaic · n ≥ 3 · I code `o_origin` · §6 as
written. Results are in `qatol_lexeme_predictors.ipynb`; the coding itself is
`qatol_lexeme_coding.tsv`, produced by `step3_coding/`. The §6 analysis plan
was followed unamended. Supporting data: `qatol_lexeme_roots_bhsa.tsv` (BHSA
`root` and friends for all 102 lexemes, pulled for this purpose).

---

## 0. What this is for

Steps 1–2 established that the lexeme is what fixes *qatōl* spelling (lexeme
random-intercept SD 3.2–3.4 log-odds, ICC 0.76–0.78) and that the witnesses
order the lexicon the same way. Neither says *why* a given word sits where it
does. Token frequency has been tested and is null (ρ = −0.18, p = 0.18).

Step 3 codes lexeme-level properties and asks how much of that between-lexeme
variance they absorb. The quantity to report is **the reduction in the lexeme
random-intercept SD**, not a p-value on 100 units. Whatever variance survives
is what "lexical diffusion" is actually claiming.

---

## 1. Ground rules

1. **Code blind to the outcome.** No coding decision may be informed by how
   often the lexeme is written plene.
   *Honest limitation:* I have already seen per-lexeme plene rates for the 58
   lexemes with n ≥ 5, so I cannot claim to be blind. Mitigations: the
   mechanical rules in §2 leave nothing to my discretion for 69 of 102 lexemes;
   §6 fixes the analysis plan before any coding is done; and I would like you to
   check a sample of my assignments against the source (§8, decision 5).
2. **Citation orthography is never evidence.** `voc_lex` and the `orth` column
   of `qatol_xaxox_lexemes_bhsa.txt` record whether a *lexicographer* wrote the
   waw. Using them to code any variable here would make the predictor a
   relabelling of the outcome. This is the standing rule in `CLAUDE.md` and it
   is the single easiest way to produce a spectacular and worthless result.
3. **Every variable has an `uncertain` level.** No forced choices, no defaults
   that quietly become the reference category.
4. **Every non-mechanical assignment carries `source` and `note`** — a lexicon
   reference (HALOT/BDB s.v., Joüon–Muraoka §) and one line of reasoning.
5. **Output is one TSV, one row per lexeme**, `qatol_lexeme_coding.tsv`,
   checked into this directory and joined by lexeme in the notebook. Columns:
   `lex`, `wf_class`, `o_origin`, `sem_domain`, `root_type`, plus
   `*_source` / `*_note` for each hand-coded field.

---

## 2. Variable A — word-formation class (`wf_class`)

**Levels.** `maqtol` · `on_suffix` · `maqtol_on` · `base_adj` · `base_noun` ·
`numeral` · `uncertain`

**Mechanical rule.** BHSA supplies `root`, which makes the class derivable
rather than eyeballed. With `lex0` = the consonantal lexeme stripped of `/` and
the disambiguation signs:

| condition | class |
|---|---|
| `lex0` starts with M **and** `root` does not | mem-preformative → `maqtol` |
| `lex0` ends with N **and** `root` does not | `-ôn` suffix → `on_suffix` |
| both | `maqtol_on` |
| neither | `base_adj` / `base_noun` by `sp` |
| no `root` in BHSA | `uncertain` → manual |

**This is the rule that solves the trap flagged in `CLAUDE.md`.** Of the 30
mem-initial lexemes, it correctly refuses to call *mārōr* (√MRR), *mātôq*
(√MTQ) and *mānôn* (√MNH) mem-preformative — the misfire a naive "starts with
mem" heuristic makes. Likewise it separates the 15 genuinely N-final roots
(*ʾādôn* √ʾDN, *lāšôn* √LŠN, *qāṭōn* √QṬN) from the 17 real `-ôn` suffixes
(*hāmôn* √HMH, *śāśôn* √ŚWŚ, *rāṣôn* √RṢH).

**Coverage.** 69 of the 101 unique lexemes classify mechanically — 8 `maqtol`,
17 `on_suffix`, 29 `base_adj`, 15 `base_noun` — covering **3,614 of 4,288 MT
tokens (84.3%)**.
The 32 unresolved are lexemes for which BHSA supplies no root; 19 of them are
mem-initial nouns (*māʾôr*, *mābôʾ*, *māṣôr*, *māʿôz*, *māśôś*, …) that are
almost certainly *maqtōl* but should be confirmed rather than assumed.

**Caveat.** BHSA's own documentation flags `root` as unreliable (it carries a
warning marker in `list_features`). Values are a first pass to be confirmed
against a lexicon, not an authority.

---

## 3. Variable B — origin of the holem (`o_origin`)

**This is the variable the paper most needs, because it is the first objection a
reviewer will raise.**

**Levels.** `a_shift` (ō < \*ā, the Canaanite shift) · `u_short` (ō < short \*u)
· `aw_contract` (ō < \*aw) · `u_long` (ō < \*ū) · `uncertain`

**Why it exists.** Hebrew ō has more than one history. In *gādôl* < \*gadāl,
*māqôm* < \*maqām, *šālôm* < \*šalām and the `-ôn` suffix < \*-ān, the vowel is
a historically long \*ā that shifted; in the stative adjectives *qāṭōn* <
\*qaṭun, *ʾādōm* < \*ʾadum, *ʿāmōq* < \*ʿamuq, it is a short \*u in a lengthened
syllable. If plene spelling tracks that distinction, then a large part of what
the MT notebook measured as *lexical* structure is a **phonological-historical**
distinction faithfully preserved by scribes — and the abstract's flagship pair,
*gādôl* vs *qāṭōn*, is an etymological minimal pair rather than a diffusion
pair. That would not destroy the argument, but it would change it.

What survives if this is coded and the diffusion reading holds: *ʾādôn* and
*šālōš* are both `a_shift` yet nearly always defective in the MT, and the
Scrolls fill them in first (step 2, §3.2). Within-class variation of that size
is the diffusion claim, stated much more precisely than "the lexeme matters".

**Evidence hierarchy**, highest first:

1. **Comparative Semitic** cognate vowel per HALOT/BDB (Arabic *qatāl* vs
   *qatul*, Akkadian, Ugaritic).
2. **Hebrew inflectional behaviour.** \*qaṭul statives geminate the third
   radical under inflection — *ʾādōm* → *ʾădummîm*, *qāṭōn* → *qəṭannîm* —
   where \*ā-shift forms simply reduce: *gādôl* → *gədôlîm*. This is
   independent of how the holem itself is written, so it is not circular.
   It is Masoretic evidence, and inherits the project's standing caveat.
3. **Pattern membership** established in §2 (*maqtāl* nouns and the \*-ān
   suffix are `a_shift` by derivation).
4. Otherwise `uncertain`.

**Automatable pre-pass.** Criterion 2 is computable: query BHSA for inflected
forms of each lexeme and test for dagesh forte in the third radical. That
proposes `u_short` mechanically; I would then confirm each by hand. I have not
run it yet — it belongs after approval.

**Banned:** the spelling of the holem in any witness, and `voc_lex`.

---

## 4. Variable C — semantic domain (`sem_domain`)

BHSA 2021 has **no** `sem_domain` feature (checked — the semantics module is not
in this corpus), so this one cannot be outsourced to the corpus. Two routes:

**(a) External, citable — preferred if you have access.** The *Semantic
Dictionary of Biblical Hebrew* (SDBH) assigns domain codes to every lexeme.
Using its top-level codes makes the variable reproducible and referee-proof, and
removes me from the judgment entirely. Requires you to supply the codes or point
me at a machine-readable copy.

**(b) Hand taxonomy, pre-registered here.** Ten levels, assigned from the BHSA
gloss plus HALOT's primary sense, one domain per lexeme, dominant sense wins:

`cultic_ethical` · `emotion_mental` · `social_role_kinship` · `body_part` ·
`space_place_direction` · `natural_world` · `physical_property` ·
`quantity_number` · `artefact_instrument` · `uncertain`

**Warning, and it is not a small one.** This variable is heavily confounded with
§2: abstracts are mostly `on_suffix`, physical properties are mostly
`base_adj`, places are mostly `maqtol`. With ~100 lexemes there may be no way to
separate semantic domain from word formation, and the honest outcome may be
"these two are the same variable measured twice". §6 says how that gets
reported rather than hidden.

---

## 5. Also coded, mechanically (no judgment involved)

`sp` (subs/adjv) · `freq_lex` · MT token count · `root_type` (III-weak /
geminate / hollow / strong, from BHSA `root`) · `has_homograph` (whether the
lexeme carries an ETCBC `=` sign) · `language` (Hebrew/Aramaic).

---

## 6. Analysis plan — fixed now, before any coding

1. **Model.** Token-level hierarchical logistic regression, lexeme random
   intercept, morphology fixed effects as in the MT notebook, with the coded
   variables entered as **lexeme-level covariates on the intercept**. Report the
   reduction in lexeme SD and ICC. `BinomialBayesMixedGLM` for continuity;
   a proper MCMC fit is step 4's business.
2. **Both orders, always.** Enter `wf_class` → `o_origin` → `sem_domain`, then
   the reverse, and report both. With collinear predictors, order-of-entry
   determines the answer, and reporting one order is how people accidentally
   lie.
3. **Collinearity is reported before interpretation**, as Cramér's V between
   each pair of coded variables. If V > 0.7 the pair is described as one
   variable, not two.
4. **Pre-registered falsification.** If `o_origin` absorbs most of the lexeme
   variance and little within-class variation is left, then the diffusion
   reading of the *qatōl* case is weak and the notebook must say so in those
   words. The abstract's second case study would then need reframing —
   better to find that now than in Serbia.
5. **Pre-registered success condition.** Substantial residual between-lexeme
   variance *within* `o_origin` classes, plus the step-2 witness ordering
   holding within class.
6. Lexemes with fewer than 3 MT tokens are coded but excluded from the model
   fit; the exclusion is reported, not silent (see decision 4).

---

## 7. Worked examples

Fifteen lexemes, showing the mechanical output and what I would propose for the
hand-coded fields. **The `o_origin` column here is a proposal for you to correct,
not a result.**

| lexeme | gloss | root | `wf_class` (mechanical) | `o_origin` (proposed) | basis |
|---|---|---|---|---|---|
| *gādôl* | great | GDL | `base_adj` | `a_shift` | \*qaṭāl; pl. *gədôlîm*, no gemination |
| *qāṭōn* | small | QVN | `base_adj` | `u_short` | \*qaṭun; pl. *qəṭannîm*, gemination |
| *ʾādōm* | red | >DM | `base_adj` | `u_short` | \*ʾadum; f. *ʾădummâ* |
| *ʿāmōq* | deep | <MQ | `base_adj` | `u_short` | \*ʿamuq; pl. *ʿămuqqîm* |
| *šāḥōr* | black | CXR | `base_adj` | `u_short` | colour adj., \*qaṭul |
| *qādôš* | holy | QDC | `base_adj` | `a_shift` | \*qadāš |
| *qārôb* | near | QRB | `base_adj` | `a_shift` | \*qarāb |
| *rāḥôq* | remote | RXQ | `base_adj` | `a_shift` | \*raḥāq |
| *māqôm* | place | QWM | `maqtol` | `a_shift` | \*maqām, by pattern |
| *šālôm* | peace | CLM | `base_noun` | `a_shift` | \*šalām |
| *ʾādôn* | lord | >DN | `base_noun` | `a_shift` | \*ʾadān — **and defective in MT** |
| *šālōš* | three | CLC | `base_noun` → `numeral` (override) | `a_shift` | \*šalāṯ — **and defective in MT** |
| *lāšôn* | tongue | LCN | `base_noun` | `a_shift` | Arabic *lisān* |
| *hāmôn* | commotion | HMH | `on_suffix` | `a_shift` | \*-ān suffix on III-weak root |
| *ʿāwōn* | sin | — | `uncertain` | `uncertain` | √ʿWH; origin disputed, no BHSA root |

The two bolded rows are the ones that matter most: `a_shift` lexemes that the MT
nevertheless writes defectively, and that the Scrolls fill in first. If the
coding is right, they are the paper's evidence that etymology does not exhaust
the story.

---

## 8. Decisions I need from you

1. **Semantic domain: SDBH (§4a) or my hand taxonomy (§4b)?**
   *Recommendation: SDBH if you can supply the codes.* It is citable, external,
   and keeps my judgment out of a variable that is easy to fit to the outcome.
2. **The 32 lexemes with no BHSA root.** Should I code them from HALOT and mark
   them `manual`, or leave them `uncertain` and let the model drop them?
   *Recommendation: code them.* They are 16% of tokens, and 19 are transparent
   *maqtōl* nouns; leaving them out would thin the `maqtol` cell to 8 lexemes.
3. **Aramaic.** `KRWZ/` (Dan 3) is Aramaic-only and absent from the CSV;
   `MZWN/` occurs in both languages. Drop both, or keep the Hebrew *māzôn*?
   *Recommendation: drop `KRWZ/`, keep Hebrew `MZWN/`, add a `language` column.*
4. **Minimum token count for the model.** Of the 100 lexemes attested in the MT,
   42 have fewer than 5 tokens and 30 have fewer than 3. *Recommendation: code
   all, fit on n ≥ 3, report n ≥ 5 as a robustness check.*
5. **Who codes `o_origin`?** This is comparative-Semitic judgment, it is the
   variable the whole step turns on, and errors in it would be systematic rather
   than random. *Recommendation: I prepare a per-lexeme evidence sheet — BHSA
   root, inflected forms showing gemination or its absence, HALOT reference —
   and you adjudicate.* At minimum, spot-check the `u_short` assignments, since
   that class is small and carries the confound.
6. **Anything in §6 you want changed** — it is pre-registered, so it is much
   cheaper to argue about now than after the numbers exist.
