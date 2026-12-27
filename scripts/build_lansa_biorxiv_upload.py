#!/usr/bin/env python3
"""Build the LANSA v6.2 main PDF for bioRxiv: the pinned manuscript plus HN's author fields and archive DOI.

Reads works/lansa/info/biorxiv/AUTHOR_FIELDS.json and refuses to build while a required
field is blank or the author list is provisional. The folder works/lansa/paper/ is only read. Nothing is uploaded.

    python scripts/build_lansa_biorxiv_upload.py            # list blanks, or build upload/
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "works" / "lansa" / "paper"
PACKAGE = ROOT / "works" / "lansa" / "info" / "biorxiv"
FIELDS = PACKAGE / "AUTHOR_FIELDS.json"
STATEMENTS = (
    ("author_contributions", "Author Contributions"),
    ("acknowledgements", "Acknowledgements"),
    ("funding", "Funding"),
    ("competing_interests", "Competing Interests"),
    ("ai_use", "Multi-Agent Workflow and Use of AI"),
)
OPTIONAL = {"author_contributions", "acknowledgements"}
NO_DOI_YET = "Software repository; no archive DOI yet"


def tex(s: str) -> str:
    table = {"\\": r"\textbackslash{}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    table |= {c: "\\" + c for c in "&%$#_{}"}
    return "".join(table.get(c, c) for c in s)


def missing(f: dict[str, Any]) -> list[str]:
    """Names of the required fields that are still blank or provisional."""
    out = [] if f["authors_final"] is True else ["authors_final (names, order and every author's consent)"]
    if f["ai_use_approved"] is not True:
        out.append("ai_use_approved (HN's approval of the ai_use text)")
    for i, a in enumerate(f["authors"] or [{}], start=1):
        out += [f"authors[{i}].{k}" for k in ("name", "affiliations") if not a.get(k) or not all(s.strip() for s in ([a[k]] if k == "name" else a[k]))]
    if not any(a.get("corresponding") and a.get("email") for a in f["authors"]):
        out.append("one corresponding author with an email")
    out += [k for k, _ in STATEMENTS if k not in OPTIONAL and not f[k].strip()]
    out += [k for k in ("licence", "subject_category", "article_type", "archive_doi") if not f[k].strip()]
    if f["archive_doi"].strip() and not f["archive_doi"].strip().startswith("10."):
        out.append("archive_doi (the DOI alone, such as 10.5281/zenodo.123, not a link)")
    return out


def author_block(authors: list[dict[str, Any]]) -> str:
    places = list(dict.fromkeys(p for a in authors for p in a["affiliations"]))
    names = []
    for a in authors:
        marks = ",".join(str(places.index(p) + 1) for p in a["affiliations"]) + (",*" if a.get("corresponding") else "")
        names.append(f"{tex(a['name'])}\\textsuperscript{{{marks}}}")
    lines = [", ".join(names)]
    lines += [f"{{\\small \\textsuperscript{{{i}}}{tex(p)}}}" for i, p in enumerate(places, start=1)]
    mails = ", ".join(tex(a["email"]) for a in authors if a.get("corresponding"))
    lines.append(f"{{\\small \\textsuperscript{{*}}Correspondence: {mails}}}")
    return "\\author{" + " \\\\\n".join(lines) + "}"


def replace_once(src: str, old: str, new: str) -> str:
    if src.count(old) != 1:
        raise RuntimeError(f"expected exactly one {old!r} in the source")
    return src.replace(old, new)


def compose(src: str, f: dict[str, Any]) -> str:
    """main.tex with the author block filled and the statements placed before the references."""
    said = "".join(f"\\section*{{{title}}}\n{tex(f[key].strip())}\n\n" for key, title in STATEMENTS if f[key].strip())
    return replace_once(
        replace_once(src, "\\author{}", author_block(f["authors"])),
        "\\bibliographystyle{unsrtnat}",
        said + "\\bibliographystyle{unsrtnat}",
    )


def build(f: dict[str, Any], out_pdf: Path) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / "v6"
        shutil.copytree(SOURCE, work, ignore=shutil.ignore_patterns("*.pdf"))
        (work / "main.tex").write_text(compose((SOURCE / "main.tex").read_text(encoding="utf-8"), f), encoding="utf-8")
        bib = (SOURCE / "refs.bib").read_text(encoding="utf-8")
        doi = f"Archived version: \\url{{https://doi.org/{f['archive_doi'].strip()}}}"
        (work / "refs.bib").write_text(replace_once(bib, NO_DOI_YET, doi), encoding="utf-8")
        r = subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
                           cwd=work, capture_output=True, text=True)
        log = (work / "main.log").read_text(encoding="utf-8", errors="replace") if (work / "main.log").exists() else ""
        if r.returncode or re.search(r"undefined (references|citations)|(Reference|Citation) .* undefined", log):
            raise RuntimeError("LaTeX build failed or has undefined references:\n" + (log or r.stderr)[-2000:])
        out_pdf.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(work / "main.pdf", out_pdf)


def main() -> int:
    f = json.loads(FIELDS.read_text(encoding="utf-8"))
    blanks = missing(f)
    if blanks:
        print("NOT BUILT. Blank or provisional in AUTHOR_FIELDS.json:\n  " + "\n  ".join(blanks))
        return 1
    build(f, PACKAGE / "upload" / "LANSA_v6_2_main.pdf")
    shutil.copyfile(SOURCE / "supplement.pdf", PACKAGE / "upload" / "LANSA_v6_2_supplement.pdf")
    print(f"built {PACKAGE / 'upload' / 'LANSA_v6_2_main.pdf'}; read it through before uploading")
    return 0


if __name__ == "__main__":
    sys.exit(main())
