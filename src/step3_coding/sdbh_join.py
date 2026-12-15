"""Join the qatol lexemes to the UBS/SDBH dictionary and pick sense by verse overlap.

Disambiguation is done on attestation, not on glosses: SDBH gives every sense a
list of verse references, and the CSV tells us in which verses each lexeme
actually occurs in the MT.  The entry (and then the sense) whose references
overlap our attestations best wins.  Everything is reported so the choices can
be checked.
"""
import json, io, sys, unicodedata as ud, collections
import pandas as pd

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
import os
_HERE = os.path.dirname(os.path.abspath(__file__))          # <root>/src/step3_coding
ROOT = os.path.dirname(os.path.dirname(_HERE)) + "/"        # <root>/: the source CSVs
RESULTS = ROOT + "results/"                                 # what the code produces

# ---------------------------------------------------------------- our lexemes
L = (pd.read_csv(RESULTS + "qatol_lexeme_roots_bhsa.tsv", sep="\t", comment="#",
                 dtype=str, keep_default_na=False)
       .drop_duplicates("lex").reset_index(drop=True))

E = {">": "א", "B": "ב", "G": "ג", "D": "ד", "H": "ה", "W": "ו", "Z": "ז",
     "X": "ח", "V": "ט", "J": "י", "K": "כ", "L": "ל", "M": "מ", "N": "נ",
     "S": "ס", "<": "ע", "P": "פ", "Y": "צ", "Q": "ק", "R": "ר", "C": "ש",
     "F": "ש", "T": "ת"}
FIN = {"כ": "ך", "מ": "ם", "נ": "ן", "פ": "ף", "צ": "ץ"}

def heb(lex):
    out = [E[c] for c in lex.replace("/", "").replace("=", "") if c in E]
    if out and out[-1] in FIN:
        out[-1] = FIN[out[-1]]
    return "".join(out)

L["heb_cons"] = L.lex.map(heb)

# ------------------------------------------------- our MT attestations by lex
raw = pd.read_csv(ROOT + "nouns_adjectives_incl_no_variation.csv", sep="\t",
                  dtype=str, keep_default_na=False, low_memory=False)
mt = raw[(raw.scroll == "MT") & (raw.type == "last") & raw.lex.isin(set(L.lex))]

BOOKS = ["Genesis", "Exodus", "Leviticus", "Numbers", "Deuteronomy", "Joshua",
         "Judges", "Ruth", "1_Samuel", "2_Samuel", "1_Kings", "2_Kings",
         "1_Chronicles", "2_Chronicles", "Ezra", "Nehemiah", "Esther", "Job",
         "Psalms", "Proverbs", "Ecclesiastes", "Song_of_songs", "Isaiah",
         "Jeremiah", "Lamentations", "Ezekiel", "Daniel", "Hosea", "Joel",
         "Amos", "Obadiah", "Jonah", "Micah", "Nahum", "Habakkuk", "Zephaniah",
         "Haggai", "Zechariah", "Malachi"]
BOOKNUM = {b: i + 1 for i, b in enumerate(BOOKS)}
assert set(mt.book) <= set(BOOKNUM), sorted(set(mt.book) - set(BOOKNUM))

ours = collections.defaultdict(set)
for lx, b, c, v in zip(mt.lex, mt.book, mt.chapter, mt.verse):
    ours[lx].add((BOOKNUM[b], int(c), int(v)))

# ---------------------------------------------------------------- SDBH index
def strip(s):
    return "".join(c for c in ud.normalize("NFD", s)
                   if not ud.combining(c) and c not in "־ ")

ent = json.load(open("sdbh_en.json", encoding="utf-8"))
idx = collections.defaultdict(list)
for e in ent:
    idx[strip(e["Lemma"])].append(e)

def refs(ref_list):
    out = set()
    for r in ref_list or []:
        if len(r) >= 9 and r[:9].isdigit():
            out.add((int(r[:3]), int(r[3:6]), int(r[6:9])))
    return out

def senses(entry):
    """yield (domain_code, domain_label, glosses, refs, pos) per LEXMeaning"""
    for bf in entry.get("BaseForms") or []:
        pos = ", ".join(bf.get("PartsOfSpeech") or [])
        for m in bf.get("LEXMeanings") or []:
            doms = m.get("LEXDomains") or []
            code = doms[0]["DomainCode"] if doms else ""
            label = doms[0]["Domain"] if doms else ""
            gl = []
            for s in m.get("LEXSenses") or []:
                gl += s.get("Glosses") or []
            yield code, label, gl, refs(m.get("LEXReferences")), pos

rows = []
for r in L.itertuples():
    cands = idx.get(r.heb_cons, [])
    mine = ours.get(r.lex, set())
    scored = []
    for e in cands:
        sn = list(senses(e))
        all_refs = set().union(*[s[3] for s in sn]) if sn else set()
        scored.append((len(all_refs & mine), e, sn, all_refs))
    scored.sort(key=lambda t: -t[0])
    best = scored[0] if scored else None
    second = scored[1][0] if len(scored) > 1 else 0
    if not best or best[0] == 0:
        rows.append(dict(lex=r.lex, gloss=r.gloss, heb=r.heb_cons, n_cand=len(cands),
                         hit=0, margin=0, sdbh_lemma="", pos="", domain_code="",
                         domain="", sdbh_glosses="", n_senses=0, status="NO MATCH"))
        continue
    hit, e, sn, all_refs = best
    # pick the sense whose own references overlap our attestations most
    sn2 = sorted(sn, key=lambda s: -len(s[3] & mine))
    top = sn2[0]
    codes = {s[0] for s in sn if s[0]}
    rows.append(dict(
        lex=r.lex, gloss=r.gloss, heb=r.heb_cons, n_cand=len(cands),
        hit=hit, margin=hit - second, sdbh_lemma=e["Lemma"], pos=top[4],
        domain_code=top[0], domain=top[1],
        sdbh_glosses="; ".join(top[2][:4]),
        n_senses=len(sn),
        sense_hit=len(top[3] & mine), n_mine=len(mine),
        n_domains=len(codes),
        status="ok" if (hit - second) > 0 or len(cands) == 1 else "AMBIGUOUS"))

R = pd.DataFrame(rows)
R.to_csv("sdbh_match.tsv", sep="\t", index=False)
print(R.status.value_counts().to_string())
print("\ncoverage: entry chosen for", int((R.hit > 0).sum()), "of", len(R))
print("\n--- needing review (ambiguous or no match) ---")
print(R[R.status != "ok"][["lex", "gloss", "heb", "n_cand", "hit", "margin",
                           "sdbh_lemma", "domain"]].to_string(index=False))
print("\n--- top-level domain distribution ---")
R["top"] = R.domain_code.str[:3]
print(R.groupby("top").size().to_string())
