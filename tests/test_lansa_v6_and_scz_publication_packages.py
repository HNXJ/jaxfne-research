"""Deterministic publication-package verification tests for LANSA v6 and LANSA-SCZ."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from verify_lansa_v6_publication_package import verify_lansa_v6
from verify_scz_publication_package import verify_scz


needs_pdffonts = pytest.mark.skipif(shutil.which("pdffonts") is None, reason="pdffonts (poppler) is not installed")


@pytest.mark.parametrize("work", ["lansa", "lansa-scz"])
def test_package_files_match_manifest(work: str) -> None:
    """Needs no external tool, so frozen bytes are checked on every machine."""
    manifest = json.loads((REPO_ROOT / "works" / work / "paper" / "PUBLICATION_MANIFEST.json").read_text(encoding="utf-8"))
    pinned = {rel: meta["sha256"] for rel, meta in manifest["files"].items()}
    on_disk = {
        p.relative_to(REPO_ROOT).as_posix()
        for p in (REPO_ROOT / "works" / work / "paper").rglob("*")
        if p.suffix in {".tex", ".bib", ".pdf", ".png"}
    }
    assert on_disk and on_disk <= set(pinned), f"not pinned: {sorted(on_disk - set(pinned))}"
    found = {
        rel: hashlib.sha256((REPO_ROOT / rel).read_bytes()).hexdigest() if (REPO_ROOT / rel).is_file() else "missing"
        for rel in pinned
    }
    assert found == pinned


@needs_pdffonts
def test_lansa_v6_publication_package_passes() -> None:
    res = verify_lansa_v6(write_manifest=False)
    assert res["status"] == "PASS", f"LANSA v6 package errors: {res['errors']}"
    assert res["zero_type3_fonts_verified"] is True
    assert res["zero_json_leaks_in_main_tex"] is True
    assert res["figure_refs_in_main_tex"] == 15
    paper = REPO_ROOT / "works" / "lansa" / "paper"
    used = {f for tex in ("main.tex", "supplement.tex")
            for f in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", (paper / tex).read_text(encoding="utf-8"))}
    assert used == {p.relative_to(paper).as_posix() for p in paper.rglob("*.png")} and len(used) == 29


@needs_pdffonts
def test_scz_publication_package_passes() -> None:
    res = verify_scz(write_manifest=False)
    assert res["status"] == "PASS", f"SCZ package errors: {res['errors']}"
    assert res["zero_type3_fonts_verified"] is True
    assert res["zero_json_leaks_in_main_tex"] is True
    assert res["scz_m2b_verdict_preserved"] == "NULL_OR_INCONCLUSIVE"
    assert res["figure_refs_in_main_tex"] >= 4
