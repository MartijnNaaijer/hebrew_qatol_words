"""Evidence sheet for coding `o_origin`.

The non-circular Hebrew-internal diagnostic for a *qatul stative (holem from a
short *u) is gemination of the third radical under inflection: qaton ->
qetannim, 'adom -> 'adummim, where *a-shift forms simply reduce (gadol ->
gedolim).  This reads BHSA locally and reports, per lexeme, whether any
inflected form doubles R3.

Deliberately does NOT look at voc_lex or at any spelling of the holem: those are
banned as evidence (coding_scheme_step3.md, ground rule 2).
"""
import io, sys, collections
import pandas as pd
from tf.app import use

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
import os
_HERE = os.path.dirname(os.path.abspath(__file__))          # <root>/src/step3_coding
ROOT = os.path.dirname(os.path.dirname(_HERE)) + "/"        # <root>/: the source CSVs
RESULTS = ROOT + "results/"                                 # what the code produces

A = use("etcbc/bhsa:clone", version="2021", checkout="clone", silent="deep")
F = A.api.F

L = (pd.read_csv(RESULTS + "qatol_lexeme_roots_bhsa.tsv", sep="\t", comment="#",
                 dtype=str, keep_default_na=False)
       .drop_duplicates("lex").reset_index(drop=True))
want = set(L.lex)

def skel(lex):
    return "".join(c for c in lex.replace("/", "").replace("=", "")
                   if c in ">BGDHWZXVJKLMNS<PYQRCFT")

# BHSA lemmatises qatan (QVN=/) apart from qaton (QVN/), and the geminated
# plural sits with the sister lemma.  Collect both, keeping them distinguishable.
SKEL = {r: skel(r) for r in want}
sister_of = collections.defaultdict(set)
for lx in {F.lex.v(w) for w in F.otype.s("word")}:
    if lx and lx not in want and skel(lx) in set(SKEL.values()):
        for ours_lex, s in SKEL.items():
            if s == skel(lx):
                sister_of[ours_lex].add(lx)

forms = collections.defaultdict(collections.Counter)
sisters = collections.defaultdict(collections.Counter)
sis_index = {s: k for k, v in sister_of.items() for s in v}
for w in F.otype.s("word"):
    lx = F.lex.v(w)
    if lx in want:
        forms[lx][F.g_word.v(w)] += 1
    elif lx in sis_index:
        sisters[sis_index[lx]][F.g_word.v(w)] += 1

VOWELS = set("A@E;IOU")          # full vowels; ':' (shewa) deliberately excluded

def r3_of(lex):
    # the final radical is the LAST consonant of the skeleton: a medial W in
    # e.g. GDWL/ is the mater, not a radical, and taking index 2 picks it by
    # mistake — which silently disables the diagnostic for every plene lexeme.
    cons = skel(lex)
    return cons[-1] if cons else ""

def geminates(form, r3):
    """True if r3 is preceded by a full vowel and followed by dagesh."""
    for i, ch in enumerate(form):
        if ch == r3 and i + 1 < len(form) and form[i + 1] == ".":
            if i > 0 and form[i - 1] in VOWELS:
                return True
    return False

NO_DOUBLE = set(">HXR<")          # gutturals and resh cannot take dagesh forte
BGDKPT = set("BGDKPT")

rows = []
for r in L.itertuples():
    r3 = r3_of(r.lex)
    fs = forms.get(r.lex, collections.Counter())
    sf = sisters.get(r.lex, collections.Counter())
    infl = {f: n for f, n in fs.items() if len(f) > 0}
    gem = [f for f in infl if geminates(f, r3)]
    sgem = [f for f in sf if geminates(f, r3)]
    if r3 in NO_DOUBLE:
        verdict = "impossible (guttural/resh R3)"
    elif gem:
        verdict = "GEMINATES" + (" (weak: R3 is BGDKPT)" if r3 in BGDKPT else "")
    elif sgem:
        verdict = "GEMINATES in sister lemma"
    elif not infl:
        verdict = "no forms"
    else:
        verdict = "no gemination"
    rows.append(dict(
        lex=r.lex, gloss=r.gloss, sp=r.sp, root=r.root, r3=r3,
        n_forms=len(infl), n_tokens=sum(fs.values()),
        verdict=verdict,
        gem_forms="; ".join(sorted(gem)[:4]),
        sisters=",".join(sorted(sister_of.get(r.lex, []))),
        sister_gem="; ".join(sorted(sgem)[:3]),
        sample="; ".join([f for f, _ in fs.most_common(5)]),
    ))

G = pd.DataFrame(rows)
G.to_csv("gemination_evidence.tsv", sep="\t", index=False)
print(G.verdict.str.split(" (", regex=False).str[0].value_counts().to_string())
print("\n--- lexemes showing gemination of R3 ---")
print(G[G.verdict.str.startswith("GEMINATES")]
      [["lex", "gloss", "sp", "r3", "n_tokens", "gem_forms"]].to_string(index=False))
print("\n--- adjectives with no gemination (expect *a-shift) ---")
print(G[(G.sp == "adjv") & (G.verdict == "no gemination")]
      [["lex", "gloss", "r3", "n_tokens", "sample"]].to_string(index=False))
