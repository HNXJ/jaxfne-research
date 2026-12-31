"""LANSA v6.2 and its bioRxiv package: the files are the pinned ones, blanks stay HN's,
and the build adds only the author fields."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import build_lansa_biorxiv_upload as b  # noqa: E402

FILLED = {
    "authors_final": True,
    "ai_use_approved": True,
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
    "archive_doi": "10.5281/zenodo.0",
}


# HN, 2026-12-27: fix the preprint. v6.2 corrects v6.1 (0c97f303). A new text needs HN's word and a new pin.
# HN, 2026-12-28: the text with the factor runs (P23) approved as the working version; not a word on submission.
# HN, 2026-12-29: the text with layer against distance (P24) approved as the new working version; not approval for any submission or upload.
# HN, 2026-12-31: the reordered text with P25 to P32 approved as the working version ("yes for now"); not approval for any submission or upload.
PINNED = "29ffcbdf7fc8460a7bf9fd2708d8032c1a6a33851554c0012ffe082116a840cf"


def test_manuscript_is_the_pinned_v6_2() -> None:
    files = sorted((p.relative_to(b.SOURCE).as_posix(), p) for p in b.SOURCE.rglob("*") if p.suffix in {".tex", ".bib", ".pdf", ".png"})
    lines = "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {rel}\n" for rel, p in files)
    assert len(files) == 56 and hashlib.sha256(lines.encode()).hexdigest() == PINNED


def test_form_abstract_is_the_abstract_of_the_manuscript() -> None:
    tex = (b.SOURCE / "main.tex").read_text(encoding="utf-8")
    abstract = tex.split("\\begin{abstract}")[1].split("\\end{abstract}")[0].strip().replace("--", "–").replace("~", " ")
    assert abstract in (b.PACKAGE / "FORM_TEXT.md").read_text(encoding="utf-8") and len(abstract.split()) <= 200


def test_missing_names_every_blank_required_field() -> None:
    blank = {k: ([] if k == "authors" else "") for k in FILLED}
    assert {m.split(".")[-1].split(" (")[0] for m in b.missing(blank)} == {
        "authors_final", "ai_use_approved", "archive_doi",
        "name", "affiliations", "one corresponding author with an email", "funding", "competing_interests",
        "ai_use", "licence", "subject_category", "article_type",
    }
    assert b.missing(FILLED) == []
    fields = json.loads(b.FIELDS.read_text(encoding="utf-8"))
    assert set(fields) - {"notes"} == set(FILLED)
    for flag in ("authors_final", "ai_use_approved"):
        (only,) = b.missing(FILLED | {flag: False})
        assert only.startswith(flag)
    for link in ("https://doi.org/10.5281/zenodo.0", "doi.org/10.5281/zenodo.0"):
        assert [m[:11] for m in b.missing(FILLED | {"archive_doi": link})] == ["archive_doi"]
    assert b.missing(FILLED | {"authors": [FILLED["authors"][0] | {"name": " "}]}) == ["authors[1].name"]


def test_compose_changes_only_the_author_line_and_statements() -> None:
    src = (b.SOURCE / "main.tex").read_text(encoding="utf-8")
    out = b.compose(src, FILLED)
    assert r"Dept. A \& B" in out and r"t\_a@example.org" in out
    out = out.replace(b.author_block(FILLED["authors"]), "\\author{}")
    start = out.index("\\section*{Funding}")
    assert out[:start] + out[out.index("\\bibliographystyle", start):] == src


@pytest.mark.skipif(not (shutil.which("latexmk") and shutil.which("pdftotext")), reason="needs LaTeX and poppler")
def test_build_keeps_the_manuscript_text(tmp_path: Path) -> None:
    b.build(FILLED, tmp_path / "main.pdf")

    def words(pdf: Path) -> str:
        t = subprocess.run(["pdftotext", str(pdf), "-"], capture_output=True, text=True, check=True).stdout
        left = list(re.sub(r"\s", "", t))
        for c in "".join(str(n + 1) for n in range(t.count("\f"))):  # the longer title block can change the number of pages
            left.remove(c)
        return "".join(sorted(left))

    # The underscore of the test email is drawn as a rule, so pdftotext does not return it.
    new, old = words(tmp_path / "main.pdf"), words(b.SOURCE / "main.pdf")
    added = "TestAuthor1,*,OtherAuthor1,21Dept.A&B2InstituteC*Correspondence:ta@example.org" +"".join(
        t.replace(" ", "") + "None(test)." for t in ("Funding", "Competing Interests", "Multi-Agent Workflow and Use of AI"))
    added += "(archivedversion:https://doi.org/10.5281/zenodo.0)"
    assert new == "".join(sorted([*old, *added]))


def test_archive_selection_follows_imports_and_withholds_other_groups_tables() -> None:
    import build_lansa_archive as a

    tracked = set(a.git("ls-files").decode().splitlines())
    read = {p: (ROOT / p).read_text(encoding="utf-8") for p in tracked if p.endswith(".py")}
    paths = set(a.select(tracked, read))
    assert not paths & (a.WITHHELD | a.MIXED_PLANS) and a.WITHHELD | a.MIXED_PLANS <= tracked
    # Words of a sequence experiment. A LANSA plan may name the other studies only as holds.
    for p in (p for p in paths if "/SPEC_" in p):
        assert not re.search(r"Endpoint B|global.oddball", (ROOT / p).read_text(encoding="utf-8"), re.I), p
    assert {"scripts/run_lansa_p19_mouse_allen_comparison.py", "results/lansa_divergence/lansa_p19_mouse_allen_v1.json",
            "docs/laminar_motif/data/allen_v1_blocks.json", "scripts/import_lansa_lfp.py", "manifests/harness/jaxfne_reference.json",
            "docs/programme/SPEC_LANSA_P16_IH_RESONANCE.md", "LICENSE", "THIRD_PARTY.md"} <= paths
    for p in paths:
        if p.endswith(".py"):
            assert a.imported(read[p], tracked, p) <= paths
    assert not [p for p in paths if re.search(r"(?<!j)omission|fixation|oglo|propofol|paper/_archive|lansa_v6/|generate_p[0-3]|/summary.json", p)]
