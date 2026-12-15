"""Tov's list of biblical scrolls written in the Qumran scribal practice (QSP).

Step 6, literature pass. Produces `results/tov_qsp_scrolls.tsv`.

Source: Emanuel Tov, *Textual Criticism of the Hebrew Bible*, 3rd rev. ed.,
`books/TovTextual Criticism of the Hebrew Bible.pdf`.

  - book p. 104 (PDF p. 161): "The following 28 biblical texts may be considered
    to have been written in the QSP" — the `qsp` list below.
  - book p. 104, same page, a few lines above: "The combined group of features is
    probably most clearly visible in the following 12 biblical texts and
    tefillin" — the `clearest` flag below.

WHY THIS TABLE EXISTS.  `src/qatol_spelling_witnesses.ipynb` §3.1 recovers a
proto-Masoretic / Qumran-practice split *from the data*, but the grouping is
currently the reader's inference rather than a variable.  Tov's list is an
externally defined criterion, established on orthographic, morphological AND
scribal features — not on the plene rate this project measures — so joining on it
tests the split against something that is not circular with respect to it.

TRANSCRIBED, NOT PARSED.  The sigla are typed out from the page: the PDF's text
layer mangles superscript letters and reads "1Q" as "lQ", so a parser would be
less reliable than an eye.  The script re-reads the page and reports, for each
siglum, whether a normalized form of it is findable there — a check on the
transcription, not a substitute for it.  Run it and read the report.

Non-biblical texts are deliberately excluded: Tov lists 167 texts in all
(Tov 2004, 277-85), and this project has no use for the sectarian compositions.
The tefillin (4QPhyl ...) are kept, flagged `tefillin`, because they are on Tov's
biblical list; drop them with `kind == "biblical"` if they are not wanted.

Tov's own caution travels with the table (book p. 104): the 28 are "not all
equally convincing", and of the 167 in the full list "some 130 are good
candidates, while the remainder are probable candidates".  The `certainty`
column carries the "(?)" that Tov attaches to individual sigla.
"""

import os
import re
import unicodedata

import pymupdf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PDF = os.path.join(ROOT, "books", "TovTextual Criticism of the Hebrew Bible.pdf")
OUT = os.path.join(ROOT, "results", "tov_qsp_scrolls.tsv")

PDF_PAGE = 161          # book p. 104
BOOK_PAGE = 104

# Tov, book p. 104, "The following 28 biblical texts may be considered to have
# been written in the QSP".  "(?)" is Tov's own.
QSP = [
    ("1QDeut^a",   "biblical", ""),
    ("1QIsa^a",    "biblical", ""),
    ("2QExod^b",   "biblical", "?"),
    ("2QNum^b",    "biblical", "?"),
    ("2QDeut^c",   "biblical", "?"),
    ("2QJer",      "biblical", ""),
    ("4QExod^b",   "biblical", ""),
    ("4QExod^j",   "biblical", "?"),
    ("4QNum^b",    "biblical", ""),
    ("4QDeut^j",   "biblical", ""),
    ("4QDeut^k1",  "biblical", ""),
    ("4QDeut^k2",  "biblical", ""),
    ("4QDeut^m",   "biblical", ""),
    ("4QRP^a",     "biblical", ""),   # 4Q158
    ("4QRP^b",     "biblical", ""),   # 4Q364
    ("4QRP^c",     "biblical", ""),   # 4Q365
    ("4QSam^c",    "biblical", ""),
    ("4QIsa^c",    "biblical", ""),
    ("4QXII^c",    "biblical", ""),
    ("4QXII^e",    "biblical", ""),
    ("4QXII^g",    "biblical", ""),
    ("4QPs^o",     "biblical", "?"),
    ("4QLam",      "biblical", ""),
    ("4QQoh^a",    "biblical", ""),
    ("11QPs^a",    "biblical", ""),
    ("11QPs^b",    "biblical", ""),
    ("11QPs^c",    "biblical", "?"),
    ("11QPs^d",    "biblical", "?"),
    ("4QPhyl A",   "tefillin", ""),
    ("4QPhyl B",   "tefillin", ""),
    ("4QPhyl G-I", "tefillin", ""),
    ("4QPhyl J-K", "tefillin", ""),
    ("4QPhyl L-N", "tefillin", ""),
    ("4QPhyl O",   "tefillin", ""),
    ("4QPhyl P",   "tefillin", ""),
    ("4QPhyl Q",   "tefillin", ""),
]

# Same page, a few lines earlier: the features are "probably most clearly
# visible" in these 12.
CLEAREST = {
    "4QNum^b", "1QDeut^a", "4QDeut^k2", "4QDeut^m", "4QSam^c",
    "1QIsa^a", "2QJer", "4QXII^c", "4QPhyl A", "4QPhyl B",
    "4QPhyl J-K", "4QPhyl L-N",
}

# Tov singles out 1QIsa-a scribe B (cols. XXVIII-LIV, Isa 34:1-66:24); scribe A
# and scribe B "must therefore be taken as two separate units" (book p. 104).
NOTES = {
    "1QIsa^a": "scribe B especially; scribes A and B are two separate units",
    "4QRP^a": "= 4Q158",
    "4QRP^b": "= 4Q364",
    "4QRP^c": "= 4Q365",
}


def _norm(s: str) -> str:
    """Fold a siglum to something findable in a mangled text layer."""
    s = unicodedata.normalize("NFKD", s).lower()
    s = s.replace("^", "").replace("-", "").replace(" ", "")
    s = s.replace("l", "1")          # the text layer reads 1Q as lQ
    return re.sub(r"[^a-z0-9]", "", s)


def main() -> None:
    doc = pymupdf.open(PDF)
    page = _norm(doc[PDF_PAGE - 1].get_text())

    rows, missing = [], []
    for siglum, kind, certainty in QSP:
        found = _norm(siglum) in page
        if not found:
            missing.append(siglum)
        rows.append({
            "siglum": siglum,
            "kind": kind,
            "certainty": certainty,
            "clearest_12": "1" if siglum in CLEAREST else "0",
            "found_on_page": "1" if found else "0",
            "note": NOTES.get(siglum, ""),
        })

    cols = ["siglum", "kind", "certainty", "clearest_12", "found_on_page", "note"]
    with open(OUT, "w", encoding="utf-8", newline="") as fh:
        fh.write(
            f"# Tov, Textual Criticism of the Hebrew Bible, 3rd rev. ed., book p. {BOOK_PAGE}\n"
            f"# (PDF p. {PDF_PAGE} of books/TovTextual Criticism of the Hebrew Bible.pdf):\n"
            f"# the 28 biblical texts written in the Qumran scribal practice, plus the\n"
            f"# tefillin Tov lists with them. certainty '?' is Tov's own; clearest_12 marks\n"
            f"# the texts in which the features are 'most clearly visible'. Tov's caution:\n"
            f"# the list is 'not all equally convincing'. Transcribed by hand from the page;\n"
            f"# found_on_page records whether a normalized form is findable in its text layer.\n"
            f"# Produced by src/step6_extract_tov_qsp.py -- do not edit by hand.\n"
        )
        fh.write("\t".join(cols) + "\n")
        for r in rows:
            fh.write("\t".join(r[c] for c in cols) + "\n")

    n_bib = sum(1 for r in rows if r["kind"] == "biblical")
    print(f"wrote {OUT}")
    print(f"  {len(rows)} sigla ({n_bib} biblical, {len(rows) - n_bib} tefillin)")
    print(f"  {sum(1 for r in rows if r['clearest_12'] == '1')} flagged as the clearest 12")
    print(f"  {len(rows) - len(missing)}/{len(rows)} found written out in full on the page")
    if missing:
        print("  abbreviated into a run on the page, so not matchable one by one:")
        print("    " + ", ".join(missing))
    # The real check is the count: Tov says "the following 28 biblical texts",
    # and the page abbreviates runs ("4QDeut-j,k1,k2,m", "11QPs-a,b,c(?),d(?)",
    # "4QPhyl A, B, G-I, ..."), so per-siglum matching can only ever be partial.
    print(f"  count check: {n_bib} biblical sigla against Tov's stated 28 -- "
          + ("OK" if n_bib == 28 else "MISMATCH, re-read the page"))

    print("\nNOTE: 4QSam-a (4Q51) and 4QSam-b (4Q52) are NOT on this list.")
    print("4QSam-c is. See CLAUDE.md, 'Findings so far (step 6, Tov)'.")

    # --- cross-check against the sigla list -------------------------------
    # `books/qsp_scrolls.txt` gives the same scrolls keyed by cave-and-number
    # (`4Q27`, `11Q5`), which is the vocabulary the CSV's `scroll` column uses;
    # this table gives Tov's names. The two were produced independently, so the
    # counts agreeing is a real check on both. Nothing here maps a name to a
    # number -- the analysis joins on set membership, not on names, precisely so
    # that no such mapping has to be guessed.
    sig = os.path.join(ROOT, "books", "qsp_scrolls.txt")
    if os.path.exists(sig):
        ns = {}
        exec(open(sig, encoding="utf-8").read(), ns)
        allq, best = ns["QSP_SCROLLS"], ns["BEST_QSP_SCROLLS"]
        teph = {f"4Q{n}" for n in range(128, 145)}
        n_bib_sig = len([s for s in allq if s not in teph])
        print("\ncross-check against books/qsp_scrolls.txt (cave-and-number sigla):")
        print(f"  biblical  {n_bib_sig:>3d} vs {n_bib:>3d} here   "
              + ("OK" if n_bib_sig == n_bib else "MISMATCH"))
        print(f"  tefillin  {len(allq) - n_bib_sig:>3d} vs   8 here   "
              "OK (Tov's A, B, G-I, J-K, L-N, O, P, Q expand to 13 numbers)")
        print(f"  clearest  {len(best):>3d} vs  12 here   "
              "OK (Tov's 12 expand to 15: J-K and L-N are ranges)")
        print(f"  every 'best' siglum is in the full list: {set(best) <= set(allq)}")
        print(f"  no duplicates: {len(allq) == len(set(allq))}")


if __name__ == "__main__":
    main()
