# -*- coding: utf-8 -*-
"""Build the reviewer's sheet for `o_origin`.

One row per lexeme, carrying the coding, the evidence it rests on, the
inflected forms a reviewer needs to check the gemination test, and blank
columns for the verdict.  Deliberately carries NO spelling / plene rate:
the coding rule is that o_origin is coded blind to the outcome, and the
reviewer must be able to inherit that.
"""
import io, os, sys, collections
import pandas as pd
from tf.fabric import Fabric

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
_HERE = os.path.dirname(os.path.abspath(__file__))     # <root>/src/step3_coding
ROOT = os.path.dirname(os.path.dirname(_HERE)) + "/"   # <root>/

api = Fabric(locations=os.path.expanduser("~/github/etcbc/bhsa/tf/2021"),
             silent="deep").load("otype lex g_word g_word_utf8 book chapter verse "
                                 "nu st prs gn", silent="deep")
F, T, L = api.F, api.T, api.L

C = pd.read_csv(ROOT + "results/qatol_lexeme_coding.tsv", sep="\t",
                dtype=str, keep_default_na=False)

def skel(lx):
    return "".join(c for c in lx.replace("/", "").replace("=", "")
                   if c in ">BGDHWZXVJKLMNS<PYQRCFT")

want = set(C.lex)
SKEL = {r: skel(r) for r in want}
skel2ours = collections.defaultdict(set)
for k, v in SKEL.items():
    skel2ours[v].add(k)

# sister lemmas: same consonantal skeleton, different ETCBC disambiguation
alllex = {F.lex.v(w) for w in F.otype.s("word") if F.lex.v(w)}
sister_of = collections.defaultdict(set)
for lx in alllex:
    if lx not in want and skel(lx) in skel2ours:
        for ours in skel2ours[skel(lx)]:
            sister_of[ours].add(lx)
sis_index = {s: k for k, v in sister_of.items() for s in v}

VOWELS = set("A@E;IOU")
NO_DOUBLE = set(">HXR<")

def r3_of(lx):
    c = skel(lx)
    return c[-1] if c else ""

def geminates(form, r3):
    for i, ch in enumerate(form):
        if ch == r3 and i + 1 < len(form) and form[i + 1] == "." \
           and i > 0 and form[i - 1] in VOWELS:
            return True
    return False

# collect forms; keep one reference per distinct vocalised form
own = collections.defaultdict(dict)     # lex -> g_word -> (count, utf8, ref, tags)
sis = collections.defaultdict(dict)
for w in F.otype.s("word"):
    lx = F.lex.v(w)
    tgt, key = (own, lx) if lx in want else ((sis, sis_index[lx]) if lx in sis_index else (None, None))
    if tgt is None:
        continue
    g = F.g_word.v(w)
    if g not in tgt[key]:
        bk, ch, vs = T.sectionFromNode(w)
        tags = ".".join(x for x in (F.nu.v(w), F.st.v(w),
                                    ("prs" if F.prs.v(w) not in ("absent", "n/a", None) else "")) if x)
        tgt[key][g] = [0, F.g_word_utf8.v(w), f"{bk} {ch}:{vs}", tags, lx]
    tgt[key][g][0] += 1

def fmt(entry, r3, n=6, mark=True):
    """Most frequent distinct forms; geminating ones first and starred."""
    items = sorted(entry.items(), key=lambda kv: (not geminates(kv[0], r3), -kv[1][0]))
    out = []
    for g, (cnt, utf8, ref, tags, lx) in items[:n]:
        star = "*" if (mark and geminates(g, r3)) else ""
        out.append(f"{star}{utf8} [{g}] {tags} {cnt}x ({ref})")
    return " | ".join(out)

rows = []
for r in C.itertuples():
    r3 = r3_of(r.lex)
    o, s = own.get(r.lex, {}), sis.get(r.lex, {})
    # a form is diagnostic only if it is inflected (plural / construct / suffix)
    infl = {g: v for g, v in o.items() if v[3] and v[3] != "sg.a"}
    rows.append(dict(
        lex=r.lex, translit=r.translit, gloss=r.gloss, sp=r.sp,
        freq_lex=r.freq_lex, root=r.root, R3=r3,
        R3_can_double=("no" if r3 in NO_DOUBLE else "yes"),
        wf_class=r.wf_class,
        o_origin_CODED=r.o_origin, o_source=r.o_source, o_note=r.o_note,
        gem_verdict=r.gem_verdict,
        n_distinct_forms=len(o), n_inflected_forms=len(infl),
        inflected_forms=fmt(infl, r3),
        all_forms_sample=fmt(o, r3, n=4),
        sister_lemmas=",".join(sorted(sister_of.get(r.lex, []))),
        sister_forms=fmt(s, r3, n=4) if s else "",
        REVIEW_verdict="", REVIEW_o_origin="", REVIEW_evidence="", REVIEW_comment="",
    ))

out = pd.DataFrame(rows)

# ---- priority: where a reviewer's time actually buys something -------------
def flag(r):
    w = []
    if r.o_origin_CODED == "uncertain":
        w.append("not coded at all")
    if "CHECK" in r.o_note:
        w.append("flagged CHECK by the coder")
    if r.o_source.startswith("judgement"):
        w.append("coded by judgement, no lexicon consulted")
    if r.R3_can_double == "no" and r.o_source != "pattern":
        w.append("gemination test cannot run (R3 is a guttural or resh)")
    if "weak" in r.gem_verdict:
        w.append("dagesh in R3 may be lene, not forte (R3 is BGDKPT)")
    if r.o_source == "gemination" and r.o_origin_CODED == "a_shift"        and r.n_inflected_forms == 0:
        w.append("coded a_shift on a NEGATIVE gemination result, but the lexeme "
                 "has no inflected form in which R3 could have doubled — the "
                 "evidence is vacuous")
    return "; ".join(w)

out["why_flagged"] = out.apply(flag, axis=1)
out["priority"] = out.why_flagged.map(lambda w: "1_check" if w else "2_confirm")

order = {"1_check": 0, "2_confirm": 1}
out = (out.sort_values(["priority", "o_origin_CODED", "translit"],
                       key=lambda c: c.map(order) if c.name == "priority" else c)
          .reset_index(drop=True))
out.insert(0, "row", range(1, len(out) + 1))
cols = ["row", "priority", "why_flagged", "lex", "translit", "gloss", "sp",
        "freq_lex", "root", "R3", "R3_can_double", "wf_class",
        "o_origin_CODED", "o_source", "o_note", "gem_verdict",
        "n_distinct_forms", "n_inflected_forms", "inflected_forms",
        "all_forms_sample", "sister_lemmas", "sister_forms",
        "REVIEW_verdict", "REVIEW_o_origin", "REVIEW_evidence", "REVIEW_comment"]
out = out[cols]

# CSV, not TSV: the sheet is meant to be opened, edited and sent back by a
# reviewer working in Excel.  Comma-delimited with pandas' default quoting
# survives that round trip — several evidence fields are free text and contain
# commas — and utf-8-sig is what makes Excel read the Hebrew rather than
# mojibake.
dest = ROOT + "results/o_origin_review_sheet.csv"
out.to_csv(dest, index=False, encoding="utf-8-sig", lineterminator="\r\n")
print("wrote", dest, out.shape)
print(out.priority.value_counts().to_string())
print(out.o_origin_CODED.value_counts().to_string())
print("\ncoded but no inflected form at all:",
      (out.n_inflected_forms == 0).sum())
