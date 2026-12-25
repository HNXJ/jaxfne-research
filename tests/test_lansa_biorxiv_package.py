"""LANSA v6.1 and its bioRxiv package: only the listed corrections differ from v6,
blanks stay HN's, and the build adds only the author fields."""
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

import build_lansa_biorxiv_upload as b  # noqa: E402
import build_lansa_v6_1 as v61  # noqa: E402
from verify_lansa_v6_publication_package import verify_lansa_v6  # noqa: E402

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


def test_supplement_copy_is_the_v6_1_file() -> None:
    copy = b.PACKAGE / "upload" / "LANSA_v6_1_supplement.pdf"
    assert copy.read_bytes() == (b.SOURCE / "supplement.pdf").read_bytes()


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
        t = re.sub(r"\n\d{1,2}\n+\f", "\n", t)  # page numbers move with the longer title block
        return "".join(sorted(re.sub(r"\s", "", t)))

    # The underscore of the test email is drawn as a rule, so pdftotext does not return it.
    new, old = words(tmp_path / "main.pdf"), words(b.SOURCE / "main.pdf")
    old = list(old)
    for c in re.sub(r"\s", "", b.NO_DOI_YET):
        old.remove(c)
    added = "TestAuthor1,*,OtherAuthor1,21Dept.A&B2InstituteC*Correspondence:ta@example.org" +"".join(
        t.replace(" ", "") + "None(test)." for t in ("Funding", "Competing Interests", "Use of Generative AI"))
    added += "Archivedversion:https://doi.org/10.5281/zenodo.0"
    assert new == "".join(sorted([*old, *added]))


CORRECTED_FIGURES = {
    "figures/fig12_v6_p19_mouse_vs_macaque.png",
    "supplement_figures/figS02_empirical_profiles_and_cross_area_matrix.png",
    "supplement_figures/figS12_lean4_proof_architecture_and_3layer_map.png",
    "supplement_figures/figS14_dendritic_arborization_and_expression.png",
}


def test_v6_1_differs_from_v6_only_by_the_listed_corrections() -> None:
    def files(d: Path) -> dict[str, bytes]:
        return {p.relative_to(d).as_posix(): p.read_bytes() for p in d.rglob("*") if p.suffix in {".tex", ".bib", ".png"}}

    old, new = files(v61.V6), files(v61.OUT)
    assert {k for k in old | new if old.get(k) != new.get(k)} == {"main.tex", "refs.bib"} | CORRECTED_FIGURES
    assert new["main.tex"].decode() == v61.edit(old["main.tex"].decode(), v61.MAIN_EDITS)
    assert new["refs.bib"].decode() == v61.edit(old["refs.bib"].decode(), v61.ref_edits())


@pytest.mark.skipif(shutil.which("pdffonts") is None, reason="needs poppler")
def test_v6_1_matches_its_manifest() -> None:
    res = verify_lansa_v6(paper_dir=v61.OUT)
    assert res["status"] == "PASS", res["errors"]
    assert (v61.OUT / "PUBLICATION_MANIFEST.json").is_file()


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
