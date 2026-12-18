"""Mechanical inventory of numeric tokens in the LANSA manuscript source (stdlib only).

Usage: extract_numbers.py SRC_PAPER_DIR OUT_TSV
Writes one row per candidate numeric token: file, line, token, unit-context, zone.
Zone: abstract | results | discussion | introduction | methods | supplement | backmatter | table | caption-free-text.
Excludes: LaTeX comments, labels, refs, citations, urls, paths, record ids (\\rec{..}), identifiers containing digits
inside words (e.g. T8, E1b, n4000, s1), section/table/figure numbers in \\ref-like macros.
This is a candidate list for tracing, not a verdict.
"""
import re
import sys
from pathlib import Path

SRC = Path(sys.argv[1])
OUT = Path(sys.argv[2])

FILES = sorted(
    [p for p in (SRC / "sections").glob("*.tex")]
    + [p for p in (SRC / "tables").glob("*.tex")]
    + [SRC / "main.tex"]
)
ZONE = {
    "abstract.tex": "abstract", "introduction.tex": "introduction", "methods.tex": "methods",
    "results.tex": "results", "discussion.tex": "discussion", "supplement.tex": "supplement",
    "backmatter.tex": "backmatter", "main.tex": "front-matter",
}

STRIP_CMDS = re.compile(
    r"\\(label|ref|eqref|cite[a-z]*|citep|citet|url|path|rec|texttt|input|includegraphics|bibliography"
    r"|bibliographystyle|href|hyperref|setlength|renewcommand|newcommand|newlength)\*?(\[[^\]]*\])?\{[^{}]*\}"
)
NUM = re.compile(r"(?<![A-Za-z_\\\d.])[-−]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?(?![A-Za-z\d])")


def clean_line(line):
    # drop LaTeX comments (unescaped %)
    out, i = [], 0
    while i < len(line):
        c = line[i]
        if c == "%" and (i == 0 or line[i - 1] != "\\"):
            break
        out.append(c)
        i += 1
    s = "".join(out)
    prev = None
    while prev != s:
        prev = s
        s = STRIP_CMDS.sub(" ", s)
    return s


def main():
    rows = []
    for f in FILES:
        if not f.exists():
            continue
        zone = "table" if f.parent.name == "tables" else ZONE.get(f.name, "other")
        in_caption = False
        in_tab = False
        for n, raw in enumerate(f.read_text(encoding="utf-8").splitlines(), start=1):
            s = re.sub(r"(\\[A-Za-z]+)(?=[-−]?\d)", r"\1 ", clean_line(raw))
            if re.search(r"\\begin\{(tabular|longtable|table)\}", s):
                in_tab = True
            if "\\caption" in s:
                in_caption = True
            z = "caption" if in_caption else ("table" if in_tab else zone)
            if in_caption and "}" in s and s.count("}") >= s.count("{"):
                in_caption = False
            if re.search(r"\\end\{(tabular|longtable|table)\}", s):
                in_tab = False
            for m in NUM.finditer(s):
                tok = m.group(0)
                lo = max(0, m.start() - 30)
                ctx = s[lo:m.end() + 30].replace("\t", " ").strip()
                rows.append((f.relative_to(SRC).as_posix(), n, tok, z, ctx))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as fh:
        fh.write("file\tline\ttoken\tzone\tcontext\n")
        for r in rows:
            fh.write("\t".join(str(x) for x in r) + "\n")
    from collections import Counter
    print("rows", len(rows))
    for k, v in sorted(Counter(r[3] for r in rows).items()):
        print(" zone", k, v)
    for k, v in sorted(Counter(r[0] for r in rows).items()):
        print(" file", k, v)


if __name__ == "__main__":
    main()
