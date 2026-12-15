"""Merge the external review of o_origin into qatol_lexeme_coding.tsv (step 5).

Reads the reviewer's returned workbook, o_origin_review_completed.xlsx at the
project root (received 27 Oct 2026; the sheet make_review_sheet.py sent out,
with the four REVIEW_* columns filled), and adds six columns to the coding
table. The original `o_origin` / `o_source` / `o_note` are left exactly as they
were, so every analysis can be run on the coding before and after review.

    o_origin_reviewed   the reviewer's code where they changed it, else ours
    o_origin_strict     o_origin_reviewed where the reviewer's confidence is
                        "high", else uncertain -- the lower bound
    o_review_verdict    agree / disagree / should be uncertain / unsure
    o_review_confidence high / moderate / unresolved, parsed from the comment
    o_review_round2     what the second round or the authors' parity ruling did
    o_author_decision   the authors' own decision, where they overrode the review

The reviewer's evidence and comments are not copied: they stay in the workbook,
which is not part of the public repository.

Re-running make_coding.py rewrites the table without these columns, so run this
after it. Idempotent: the columns are replaced, not appended, on a re-run.
"""
import os
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TSV = os.path.join(ROOT, "results", "qatol_lexeme_coding.tsv")
XLSX = os.path.join(ROOT, "o_origin_review_completed.xlsx")
CODES = {"a_shift", "u_short", "uncertain"}
NEW = ["o_origin_reviewed", "o_origin_strict", "o_review_verdict",
       "o_review_confidence",
       "o_review_round2", "o_author_decision"]

# The reviewer's second round (4 Nov 2026), outcomes only. Applied on top of round 1 and before the
# authors' decisions. Each entry: (code or None for "confirmed, unchanged",
# confidence or None, note). A code is applied to o_origin_reviewed and sets
# o_review_confidence; o_origin_strict follows the usual rule (high only).
# The reviewer rejects *qatul with an analogical *qatal paradigm,
# so the words Fox/Huehnergard resolve only by that mechanism
# (VHR/ tahor, JTWM/ yatom, XSN/ hason) stay uncertain. YXR/ sahor was not
# answered; the authors code it like JRWQ/ yaroq (both Fox *qatull colours).
REVIEW_ROUND2 = {
    "GDWL/": (None, None, "round 2, 4 Nov 2026: a_shift confirmed."),
    "QDWC/": (None, None, "round 2, 4 Nov 2026: a_shift confirmed."),
    "RXWQ/": (None, None, "round 2, 4 Nov 2026: a_shift confirmed."),
    "BGWD/": (None, None, "round 2, 4 Nov 2026: a_shift confirmed."),
    ">XWR/": ("a_shift", "moderate", "round 2, 4 Nov 2026: a_shift, after Fox p. 184 (*qatal action noun)."),
    "<RWD/": ("a_shift", "moderate", "round 2, 4 Nov 2026: a_shift, after Fox p. 184 (*qatal isolated noun)."),
    "GRWN/": ("a_shift", "moderate", "round 2, 4 Nov 2026: a_shift, after Huehnergard p. 45 (*garan-, *-an)."),
    "JGWR/": ("u_short", "moderate", "round 2, 4 Nov 2026: u_short, after Blau p. 225 and Fox p. 177 (*qatul stative)."),
    "YXR/":  ("u_short", "moderate", "authors' decision 4 Nov 2026, by parity with JRWQ/ yaroq: Fox p. 285 *qatull colour adjective."),
    "JRWQ/": ("u_short", "moderate", "round 2, 4 Nov 2026: u_short; Fox p. 285 *qatull colour adjective, applied by the authors."),
}

# The authors' own rulings, applied on top of the review to both the reviewed
# and the strict code. Each overrides the reviewer and says on what authority.
AUTHOR_DECISIONS = {
    # 4 Nov 2026, against the reviewer's a_shift (high, van Putten 2024)
    "QRWB/": ("u_short",
              "authors' decision 4 Nov 2026: *qarub-, not *qarab-. Blau 2010, "
              "p. 136 (qarov 'should be derived from *qarub, rather than from "
              "qarab'); Huehnergard 2015, 'Biblical Hebrew Nominal Patterns', "
              "p. 44, section B.2.c *qatul, adjectives from stative roots: "
              "*qarub- > qarov 'near'. Overrides the reviewer's a_shift."),
}

C = pd.read_csv(TSV, sep="\t", dtype=str, keep_default_na=False)
C = C.drop(columns=[c for c in NEW + ["o_review_evidence", "o_review_comment"]
                    if c in C.columns])
R = pd.read_excel(XLSX, dtype=str, keep_default_na=False)

# the reviewer was asked not to touch our columns; check before trusting the join
assert len(R) == len(C) == 101 and set(R.lex) == set(C.lex), "lexeme sets differ"
chk = C.set_index("lex").o_origin.eq(R.set_index("lex").o_origin_CODED)
assert chk.all(), f"o_origin_CODED was edited for {list(chk.index[~chk])}"

R["o_review_confidence"] = (R.REVIEW_comment.str.extract(r"Confidence:\s*(\w+)")[0]
                            .str.lower().fillna(""))
assert R.o_review_confidence.isin({"high", "moderate", "unresolved"}).all()
rev = R.REVIEW_o_origin.str.strip()
assert set(rev[rev != ""]) <= CODES, set(rev)
R["o_origin_reviewed"] = rev.where(rev != "", R.o_origin_CODED)
R["o_origin_strict"] = R.o_origin_reviewed.where(R.o_review_confidence == "high", "uncertain")
R = R.rename(columns={"REVIEW_verdict": "o_review_verdict"})

R["o_review_round2"] = ""
for lex, (code, conf, why) in REVIEW_ROUND2.items():
    assert (R.lex == lex).sum() == 1, lex
    m = R.lex == lex
    if code is not None:
        assert code in CODES and conf in {"high", "moderate", "unresolved"}, lex
        R.loc[m, ["o_origin_reviewed", "o_review_confidence"]] = [code, conf]
        R.loc[m, "o_origin_strict"] = code if conf == "high" else "uncertain"
    R.loc[m, "o_review_round2"] = why

R["o_author_decision"] = ""
for lex, (code, why) in AUTHOR_DECISIONS.items():
    assert code in CODES and (R.lex == lex).sum() == 1, lex
    m = R.lex == lex
    R.loc[m, ["o_origin_reviewed", "o_origin_strict", "o_author_decision"]] = [code, code, why]

out = C.merge(R[["lex"] + NEW], on="lex", how="left", validate="one_to_one")
out.to_csv(TSV, sep="\t", index=False)

print(f"wrote {TSV}  {out.shape}")
print("\noriginal vs reviewed:")
print(pd.crosstab(out.o_origin, out.o_origin_reviewed, margins=True).to_string())
print("\nreviewed code by reviewer confidence:")
print(pd.crosstab(out.o_origin_reviewed, out.o_review_confidence, margins=True).to_string())
print("\nstrict (high confidence only):", out.o_origin_strict.value_counts().to_dict())
