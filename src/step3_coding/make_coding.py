"""Produce qatol_lexeme_coding.tsv per coding_scheme_step3.md (approved 14 Aug 2026).

Every assignment is either mechanical (rule stated in the *_source column) or an
explicit override listed here.  Nothing is typed row by row.
"""
import io, sys, json, unicodedata as ud
import pandas as pd

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
import os
_HERE = os.path.dirname(os.path.abspath(__file__))          # <root>/src/step3_coding
ROOT = os.path.dirname(os.path.dirname(_HERE)) + "/"        # <root>/: the source CSVs
RESULTS = ROOT + "results/"                                 # what the code produces

L = (pd.read_csv(RESULTS + "qatol_lexeme_roots_bhsa.tsv", sep="\t", comment="#",
                 dtype=str, keep_default_na=False)
       .drop_duplicates("lex").reset_index(drop=True))
G = pd.read_csv("gemination_evidence.tsv", sep="\t", dtype=str, keep_default_na=False)
S = pd.read_csv("sdbh_match.tsv", sep="\t", dtype=str, keep_default_na=False)
DOM = {d["Code"]: d["SemanticDomainLocalizations"][0]["Label"]
       for d in json.load(open("sdbh_domains.json", encoding="utf-8"))}

d = L.merge(G[["lex", "r3", "verdict"]], on="lex").merge(
    S[["lex", "sdbh_lemma", "domain_code", "domain", "status"]], on="lex", how="left").fillna("")
d["lex0"] = d.lex.str.replace("/", "", regex=False).str.replace("=", "", regex=False)
d["has_root"] = ~d.root.isin(["-", "<check>"])

# ---- transliteration (same helper as the notebooks) ------------------------
CONS = {">": "ʾ", "B": "b", "G": "g", "D": "d", "H": "h", "W": "w", "Z": "z",
        "X": "ḥ", "V": "ṭ", "J": "y", "K": "k", "L": "l", "M": "m", "N": "n",
        "S": "s", "<": "ʿ", "P": "p", "Y": "ṣ", "Q": "q", "R": "r", "C": "š",
        "F": "ś", "T": "t"}
def translit(v):
    out, i = [], 0
    while i < len(v):
        c = v[i]
        if c in CONS:
            out.append(CONS[c]); i += 1
            if i < len(v) and v[i] == ".": i += 1
        elif c == "@": out.append("ā"); i += 1
        elif c == "O":
            if i + 1 < len(v) and v[i+1] == "W": out.append("ô"); i += 2
            else: out.append("ō"); i += 1
        else: i += 1
    return "".join(out)
d["translit"] = d.voc_lex.map(translit)

# ---------------------------------------------------------------- language
ARAMAIC = {"KRWZ/", "MZWN/"}          # decision 3: drop both

# ------------------------------------------------------- A. word formation
# Verbal roots attested in BHSA for the mem-initial lexemes BHSA gives no root
# for (checked with `lex sp=verb lex~^(...)\[$`); the mem is preformative.
VERB_ROOT = {"M>WR/": ">WR", "MBW>/": "BW>", "MYWR=/": "YWR", "MYWQ/": "YWQ",
             "M<WZ/": "<WZ", "MNWS/": "NWS", "M<WG/": "<WG", "MFWF/": "FWF",
             "MGWR/": "GWR", "MZWR/": "ZWR", "MZWR=/": "ZWR", "MXWL/": "XWL",
             "MCWV/": "CWV", "M<WR/": "<WR", "MNWD/": "NWD", "MYWD/": "YWD",
             "MZWN/": "ZWN"}
# non-mem lexemes without a BHSA root, but with an attested verbal root
VERB_ROOT_OTHER = {"KBWD/": "KBD", ">XWR/": ">XR", "<FWR/": "<FR",
                   "<QB==/": "<QB", ">SP=/": ">SP"}
WF_OVERRIDE = {
    "CLC/": ("numeral", "cardinal number; formation not qatōl-derivational"),
    "C>WN=/": ("on_suffix", "same skeleton as C>WN/ (root C>H): -ôn on a III-weak root"),
    # no verbal root attested in BHSA and no transparent derivation
    "MNWR/": ("uncertain", "no verbal root NWR in BHSA"),
    "MXWZ/": ("uncertain", "no verbal root XWZ in BHSA"),
    "CTT/": ("uncertain", "hapax, meaning uncertain"),
    "JQWV/": ("uncertain", "hapax, meaning uncertain"),
    "<WN/": ("uncertain", "√ʿWH; formation disputed"),
    "XMWT/": ("base_noun", "kinship term, no verbal derivation"),
    "XMWY=/": ("base_noun", "no verbal derivation attested"),
    "<RWD/": ("base_noun", "animal name"),
    "JRWQ/": ("base_noun", "no verbal derivation attested"),
}

def wf_class(r):
    if r.lex in WF_OVERRIDE:
        cls, note = WF_OVERRIDE[r.lex]
        return cls, "override", note
    root = r.root if r.has_root else VERB_ROOT.get(r.lex) or VERB_ROOT_OTHER.get(r.lex, "")
    src = "bhsa_root" if r.has_root else ("bhsa_verb_root" if root else "")
    if not root:
        return "uncertain", "", "no root available"
    mem = r.lex0.startswith("M") and not root.startswith("M")
    non = r.lex0.endswith("N") and not root.endswith("N")
    cls = ("maqtol_on" if (mem and non) else "maqtol" if mem else "on_suffix" if non
           else ("base_adj" if r.sp == "adjv" else "base_noun"))
    return cls, src, f"root {root}"

d[["wf_class", "wf_source", "wf_note"]] = d.apply(
    lambda r: pd.Series(wf_class(r)), axis=1)

# ----------------------------------------------------- B. origin of the ō
# Derivational classes carry *ā by pattern (*maqtāl, *-ān > -ôn).
DERIVED = {"maqtol", "on_suffix", "maqtol_on"}
O_OVERRIDE = {
    # gemination test cannot run (guttural or resh as R3); coded from the
    # standard analysis of the colour / physical-property statives (*qaṭul)
    "VHR/":  ("u_short", "judgement (no lexicon consulted)", "ṭāhōr, property adj.; R3=r cannot double"),
    "CXR=/": ("u_short", "judgement (no lexicon consulted)", "šāḥōr, colour adj.; R3=r cannot double"),
    "YXR/":  ("u_short", "judgement (no lexicon consulted)", "ṣāḥōr, colour adj.; R3=r cannot double"),
    "MRR/":  ("u_short", "judgement (no lexicon consulted)", "mārōr, property adj.; R3=r cannot double"),
    # maqtōl by formation but short-u vocalism from a geminate root — flagged
    "M<WZ/": ("u_short", "gemination", "māʿuzzîm: geminate root ʿZZ, not a *maqtāl ā — CHECK"),
    # well-established *qaṭāl nouns and adjectives
    "CLC/":  ("a_shift", "judgement (no lexicon consulted)", "*šalāṯ"),
    "CLWM/": ("a_shift", "judgement (no lexicon consulted)", "*šalām"),
    ">DWN/": ("a_shift", "judgement (no lexicon consulted)", "*ʾadān"),
    "LCWN/": ("a_shift", "judgement (no lexicon consulted)", "cf. Arabic lisān"),
    "KBWD/": ("a_shift", "judgement (no lexicon consulted)", "*kabād, √KBD"),
    "GDWL/": ("a_shift", "gemination", "*qaṭāl; no gemination in gədôlîm"),
    "QDWC/": ("a_shift", "gemination", "*qadāš; no gemination"),
    "QRWB/": ("a_shift", "gemination", "*qarāb; no gemination"),
    "RXWQ/": ("a_shift", "gemination", "*raḥāq; no gemination"),
    # too thin to call
    "YHB/":  ("uncertain", "", "colour adj. but only 3 tokens, R3=b, no inflected form"),
    "RVB/":  ("uncertain", "", "hapax"),
    "XSN/":  ("uncertain", "", "4 tokens, no diagnostic form"),
    "JGWR/": ("uncertain", "", "2 tokens; R3=r cannot double"),
    "XGWR/": ("uncertain", "", "hapax; R3=r cannot double"),
    "<CWT/": ("uncertain", "", "hapax"),
    "BGWD/": ("uncertain", "", "2 tokens"),
    "<WN/":  ("uncertain", "", "√ʿWH; origin disputed"),
    "CTT/":  ("uncertain", "", "hapax, meaning uncertain"),
    "JQWV/": ("uncertain", "", "hapax, meaning uncertain"),
    "XMWT/": ("uncertain", "", "kinship term; ō origin not established here"),
    ">XWT/": ("uncertain", "", "ō origin not established here"),
}

def o_origin(r):
    if r.lex in O_OVERRIDE:
        return O_OVERRIDE[r.lex]
    if r.verdict.startswith("GEMINATES"):
        weak = "weak" in r.verdict
        note = "R3 doubles under inflection" + (" (R3 is BGDKPT: dagesh could be lene)" if weak else "")
        if "sister" in r.verdict:
            note = "sister lemma doubles R3 (e.g. qāṭān → qəṭannîm)"
        return "u_short", "gemination", note
    if r.wf_class in DERIVED:
        return "a_shift", "pattern", f"{r.wf_class}: *ā by derivation"
    if r.verdict == "no gemination" and r.wf_class in {"base_adj", "base_noun"}:
        return "a_shift", "gemination", "no doubling of R3 in any inflected form"
    return "uncertain", "", r.verdict

d[["o_origin", "o_source", "o_note"]] = d.apply(lambda r: pd.Series(o_origin(r)), axis=1)

# ------------------------------------------------------- C. semantic domain
d["sdbh_domain"] = d.domain_code.map(lambda c: DOM.get(c[:6], "") if c else "")
d["sdbh_domain_fine"] = d.domain
d.loc[d.sdbh_domain == "", "sdbh_domain"] = "uncertain"
d["sdbh_status"] = d.status.replace("", "no entry")

# ------------------------------------------------------------------ output
d["language"] = d.lex.map(lambda l: "Aramaic" if l in ARAMAIC else "Hebrew")
d["include"] = (~d.lex.isin(ARAMAIC)).map({True: "yes", False: "no"})
out = d[["lex", "translit", "gloss", "sp", "freq_lex", "root", "r3",
         "wf_class", "wf_source", "wf_note",
         "o_origin", "o_source", "o_note", "gem_verdict",
         "sdbh_lemma", "sdbh_domain", "sdbh_domain_fine", "domain_code", "sdbh_status",
         "language", "include"]] if False else d.assign(gem_verdict=d.verdict)[[
         "lex", "translit", "gloss", "sp", "freq_lex", "root", "r3",
         "wf_class", "wf_source", "wf_note",
         "o_origin", "o_source", "o_note", "gem_verdict",
         "sdbh_lemma", "sdbh_domain", "sdbh_domain_fine", "domain_code", "sdbh_status",
         "language", "include"]]
out = out.sort_values("freq_lex", key=lambda s: s.astype(int), ascending=False)
out.to_csv(RESULTS + "qatol_lexeme_coding.tsv", sep="\t", index=False)

print("wf_class:"); print(out.wf_class.value_counts().to_string())
print("\no_origin:"); print(out.o_origin.value_counts().to_string())
print("\no_source:"); print(out.o_source.value_counts().to_string())
print("\nsdbh_domain:"); print(out.sdbh_domain.value_counts().to_string())
print("\ncross-tab wf_class x o_origin:")
print(pd.crosstab(out.wf_class, out.o_origin).to_string())
print(f"\nwrote {P}qatol_lexeme_coding.tsv  {out.shape}")
