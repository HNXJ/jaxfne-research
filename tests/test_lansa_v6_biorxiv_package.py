"""bioRxiv package for LANSA v6: blanks stay HN's, and the build adds only the author fields."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import build_lansa_v6_biorxiv_upload as b  # noqa: E402

FILLED = {
    "authors": [
        {"name": "Test Author", "affiliations": ["Dept. A & B"], "corresponding": True, "email": "t_a@example.org"},
        {"name": "Other Author", "affiliations": ["Dept. A & B", "Institute C"]},
    ],
    "funding": "None (test).",
    "competing_interests": "None (test).",
    "ai_use": "None (test).",
    "author_contributions": "",
    "acknowledgements": "",
    "licence": "x",
    "subject_category": "x",
    "article_type": "x",
}


def test_supplement_copy_is_the_frozen_file() -> None:
    copy = b.PACKAGE / "upload" / "LANSA_v6_supplement.pdf"
    assert copy.read_bytes() == (b.FROZEN / "supplement.pdf").read_bytes()


def test_missing_names_every_blank_required_field() -> None:
    blank = {k: ([] if k == "authors" else "") for k in FILLED}
    assert {m.split(".")[-1] for m in b.missing(blank)} == {
        "name", "affiliations", "one corresponding author with an email", "funding", "competing_interests",
        "ai_use", "licence", "subject_category", "article_type",
    }
    assert b.missing(FILLED) == []
    assert set(json.loads(b.FIELDS.read_text(encoding="utf-8"))) == set(FILLED)


def test_compose_changes_only_the_author_line_and_statements() -> None:
    src = (b.FROZEN / "main.tex").read_text(encoding="utf-8")
    out = b.compose(src, FILLED)
    assert r"Dept. A \& B" in out and r"t\_a@example.org" in out
    out = out.replace(b.author_block(FILLED["authors"]), "\\author{}")
    start = out.index("\\section*{Funding}")
    assert out[:start] + out[out.index("\\bibliographystyle", start):] == src


@pytest.mark.skipif(not (shutil.which("latexmk") and shutil.which("pdftotext")), reason="needs LaTeX and poppler")
def test_build_keeps_the_frozen_text(tmp_path: Path) -> None:
    b.build(FILLED, tmp_path / "main.pdf")

    def words(pdf: Path) -> str:
        t = subprocess.run(["pdftotext", str(pdf), "-"], capture_output=True, text=True, check=True).stdout
        t = re.sub(r"\n\d{1,2}\n+\f", "\n", t)  # page numbers move with the longer title block
        return "".join(sorted(re.sub(r"\s", "", t)))

    # The underscore of the test email is drawn as a rule, so pdftotext does not return it.
    new, old = words(tmp_path / "main.pdf"), words(b.FROZEN / "main.pdf")
    added = "TestAuthor1,*,OtherAuthor1,21Dept.A&B2InstituteC*Correspondence:ta@example.org" +"".join(
        t.replace(" ", "") + "None(test)." for t in ("Funding", "Competing Interests", "Use of Generative AI"))
    assert new == "".join(sorted(old + added))
