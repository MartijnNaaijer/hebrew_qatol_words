# -*- coding: utf-8 -*-
"""Extract Andersen-Forbes Table 7.1a-c — the seventy-six text portions — from
`books/AndersenForbesSpellingintheHebrewBible.pdf` into `af_portions.tsv`.

Why this exists: A-F's unit of analysis is the *portion*, not the book or the
chapter, and Table 7.1 also prints **their own count of spelling opportunities**
per portion. That column is the validation target for any reimplementation of
their method: if our notion of "opportunity" is theirs, our counts should land
near theirs portion by portion.

The PDF has a real text layer, so nothing here is OCR guesswork. Portions run
strictly 1..76, which is what the parser keys on: a record starts at the line
holding the next expected portion number, and everything up to the following
one belongs to it. Run with the hebrew_spelling interpreter:

    "C:/Users/geitb/anaconda3/envs/hebrew_spelling/python.exe" step6_extract_af_portions.py
"""
import io
import os
import re

import pymupdf

HERE = os.path.dirname(os.path.abspath(__file__))      # <root>/src
ROOT = os.path.dirname(HERE)
PDF = os.path.join(ROOT, "books", "AndersenForbesSpellingintheHebrewBible.pdf")
OUT = os.path.join(ROOT, "results", "af_portions.tsv")

SKIP = ("Exported from", "Francis I. Andersen", "Biblical Institute Press",
        "P# BOUNDARIES", "Table 7.1")
# "12 NU 10:11–22:1 1549 Sinai-Paran" — some rows survive on one line
ONELINE = re.compile(r"^([0-9]{1,2})\s+([A-Z]{2}[^0-9]*[0-9:–\-/]*)\s+([0-9]{3,5})\s*(.*)$")


def load_lines():
    doc = pymupdf.open(PDF)
    lines = [l.strip() for l in
             "\n".join(p.get_text() for p in doc).split("\n")]
    # the table itself, not its entry in the list of tables: the header follows it
    start = next(i for i, l in enumerate(lines)
                 if l.startswith("Table 7.1a")
                 and any(x.startswith("P# BOUNDARIES") for x in lines[i + 1:i + 4]))
    end = next(i for i in range(start, len(lines)) if lines[i].startswith("Table 7.2a"))
    return [l for l in lines[start:end] if l and not l.startswith(SKIP)]


def split_records(seg):
    "one record per portion; portions are sequential, so key on the expected number"
    starts, want = [], 1
    for i, l in enumerate(seg):
        m = ONELINE.match(l)
        if l == str(want) or (m and int(m.group(1)) == want):
            starts.append(i)
            want += 1
            if want > 76:
                break
    assert len(starts) == 76, f"found {len(starts)} portion starts, expected 76"
    return [seg[a:b] for a, b in zip(starts, starts[1:] + [len(seg)])]


def parse(rec, pnum):
    m = ONELINE.match(rec[0])
    if m:
        return m.group(2).strip(), int(m.group(3)), " ".join([m.group(4)] + rec[1:])
    m2 = re.match(r"^([0-9]{3,5})\b(.*)", rec[2])
    assert m2, f"portion {pnum}: cannot read opps from {rec[2]!r}"
    return rec[1].strip(), int(m2.group(1)), " ".join([m2.group(2)] + rec[3:])


# The PDF's font subsets map some ligatures to punctuation, differently on
# different pages: "ba#le" is *battle*, "#e" is *The*, "ﬁ$y" is *fifty*. The
# substitution is not consistent enough to invert exactly, so this is a
# heuristic on word position and it is applied ONLY to the descriptive
# `contents` column -- never to boundaries or counts, which are digits and
# capitals and come through clean. It also removes the stray "#", which would
# otherwise start a comment halfway through the file.
LIGATURE_INNER = {"!": "tt", "#": "tt", "$": "ft", '"': "tt", "%": "tt"}
LIGATURE_INITIAL = {"!": "Th", "#": "Th", '"': "Th", "%": "Th", "$": "Th"}


def _deligature(s):
    out = []
    for i, ch in enumerate(s):
        if ch in LIGATURE_INNER:
            prev = s[i - 1] if i else " "
            nxt = s[i + 1] if i + 1 < len(s) else " "
            if prev.isalpha() and nxt.isalpha():
                out.append(LIGATURE_INNER[ch])
            elif nxt.isalpha():
                out.append(LIGATURE_INITIAL[ch])
        else:
            out.append(ch)
    return "".join(out)


def clean_contents(s):
    # page numbers stranded between table rows, and hyphens broken across lines
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"\s+\d{1,2}\s*$", "", s)
    return _deligature(s.replace("- ", "-").strip())


def main():
    seg = load_lines()
    rows = []
    for pnum, rec in enumerate(split_records(seg), start=1):
        bounds, opps, contents = parse(rec, pnum)
        rows.append((pnum, bounds, opps, clean_contents(contents)))

    with io.open(OUT, "w", encoding="utf-8") as f:
        f.write("# Andersen-Forbes, *Spelling in the Hebrew Bible* (Biblica et Orientalia 41,\n")
        f.write("# Rome 1986), Table 7.1a-c: the seventy-six text portions.\n")
        f.write("#\n")
        f.write("# `opps` is A-F'S OWN count of spelling opportunities in the portion, and is\n")
        f.write("# the validation target for any reimplementation of their method (grand total\n")
        f.write(f"# {sum(r[2] for r in rows):,}). `contents` is their prose description, rejoined\n")
        f.write("# across line wraps; read it, several portions carry real exclusions (portion 68\n")
        f.write("# is 'Ezra less 4:8-6:18', the Aramaic). Its ligatures are repaired by a\n")
        f.write("# heuristic (the PDF font garbles them) so treat it as descriptive, not exact;\n")
        f.write("# `boundaries` and `opps` are clean.\n")
        f.write("#\n")
        f.write("# Extracted mechanically by step6_extract_af_portions.py. Do not hand-edit.\n")
        f.write("portion\tboundaries\topps\tcontents\n")
        for p, b, o, c in rows:
            f.write(f"{p}\t{b}\t{o}\t{c}\n")
    print(f"wrote {OUT}")
    print(f"{len(rows)} portions, total opportunities {sum(r[2] for r in rows):,}")


if __name__ == "__main__":
    main()
