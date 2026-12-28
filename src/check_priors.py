# -*- coding: utf-8 -*-
"""Do wider priors change the mixed-model results? (Methodology, "Models with a baseline per word")

The paper's mixed models use the default priors of statsmodels' BinomialBayesMixedGLM:
normal, SD 2 for the fixed effects (fe_p) and SD 1 for the log SD of the random effects
(vcp_p). This script refits the main ones with wider priors:
  - core Late Biblical Hebrew books against the Pentateuch (section 5.2);
  - share of the variance between lexemes explained by the origin of the o, by word
    formation, by semantic domain and by all three (section 5.3).
The default setting must reproduce the paper's numbers (asserted).
Output: results/prior_check_numbers.txt. Takes less than a minute.
"""
import os
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

from qatol_set import ROOT, qatol_lexemes

SETTINGS = [(1, 2), (1, 5), (1, 10), (2, 5)]          # (vcp_p, fe_p); the first is the default
PENT = ["Genesis", "Exodus", "Leviticus", "Numbers", "Deuteronomy"]
LBH = ["Esther", "Daniel", "Ezra", "Nehemiah", "1_Chronicles", "2_Chronicles"]
LEX = {"lex": "0 + C(lex)"}
PROPS = {"origin": ["origin"], "formation": ["formation"], "domain": ["domain"],
         "all three": ["origin", "formation", "domain"]}


def load():
    raw = pd.read_csv(os.path.join(ROOT, "nouns_adjectives_incl_no_variation.csv"), sep="\t",
                      dtype=str, keep_default_na=False, low_memory=False)
    d = raw[(raw.scroll == "MT") & (raw.type == "last") & raw.lex.isin(qatol_lexemes())].copy()
    d["plene"] = d.has_vowel_letter.astype(int)
    for c in ["has_nme", "has_prs"]:
        d[c] = d[c].astype(int)
    d["chap"] = d.book + " " + d.chapter
    assert len(d) == 4288
    two = d[d.book.isin(PENT + LBH)].copy()
    two["late"] = two.book.isin(LBH).astype(int)
    cod = pd.read_csv(os.path.join(ROOT, "results", "qatol_lexeme_coding.tsv"), sep="\t", dtype=str,
                      keep_default_na=False).set_index("lex")
    f = d[(d.groupby("lex").plene.transform("size") >= 3) & (d.lex.map(cod.include) == "yes")].copy()
    f["origin"], f["domain"] = f.lex.map(cod.o_origin_reviewed), f.lex.map(cod.sdbh_domain)
    wf = f.lex.map(cod.wf_class)
    f["formation"] = wf.where(wf.isin(["maqtol", "on_suffix"]), "base")
    assert f.lex.nunique() == 70
    return two, f


def run(setting):
    warnings.filterwarnings("ignore")
    vcp_p, fe_p = setting
    two, f = load()

    def fit(formula, vc, data):
        return BinomialBayesMixedGLM.from_formula(formula, vc, data, vcp_p=vcp_p, fe_p=fe_p).fit_vb()

    def lex_sd(props):
        m = fit("plene ~ has_nme + has_prs" + "".join(f" + C({p})" for p in props), LEX, f)
        return float(np.exp(m.vcp_mean[list(m.model.vcp_names).index("lex")]))

    m = fit("plene ~ has_nme + has_prs + late", {**LEX, "chap": "0 + C(chap)"}, two)
    i = list(m.model.exog_names).index("late")
    b, s = float(m.fe_mean[i]), float(m.fe_sd[i])
    base = lex_sd([])
    return setting, (b, b - 1.96 * s, b + 1.96 * s), {k: 1 - lex_sd(v) ** 2 / base ** 2 for k, v in PROPS.items()}


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=2) as pool:
        res = list(pool.map(run, SETTINGS))
    out = ["Produced by src/check_priors.py. Do not edit.", "",
           "Prior SDs: vcp = log SD of the random effects, fe = fixed effects (default: 1 and 2).", "",
           "vcp  fe   late books vs Pentateuch (log-odds)   " + "  ".join(f"{k:>9s}" for k in PROPS) + "  unexplained"]
    for (v, f), (b, lo, hi), sh in res:
        out.append(f"{v:3d}  {f:2d}   {b:+.2f} [{lo:.2f}, {hi:.2f}]" + " " * 20 +
                   "  ".join(f"{x:9.3f}" for x in sh.values()) + f"  {1 - sh['all three']:11.3f}")
    print("\n".join(out))
    _, (b, lo, hi), sh = res[0]
    assert (round(b, 2), round(lo, 2), round(hi, 2)) == (3.22, 2.92, 3.53)
    assert [round(x, 2) for x in sh.values()] == [0.47, 0.50, 0.14, 0.68]
    with open(os.path.join(ROOT, "results", "prior_check_numbers.txt"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(out) + "\n")
