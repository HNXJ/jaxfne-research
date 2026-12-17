"""Verification tests for Fixation-GLO Lean 4 formalization and manuscript."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEAN_DIR = ROOT / "formal" / "fixation_glo_lean"
MS_DIR = ROOT / "paper" / "jomission_fixation_glo_v2_wx"


def test_lean_verification_receipt_integrity() -> None:
    """Verify Lean 4 sources and receipt have 0 sorry/admit/custom axioms."""
    receipt = (LEAN_DIR / "VERIFICATION_RECEIPT.md").read_text(encoding="utf-8")
    assert "Build completed successfully" in receipt
    assert "[propext, Classical.choice, Quot.sound]" in receipt

    lean_files = list((LEAN_DIR / "FixationGloLean").glob("*.lean"))
    assert len(lean_files) >= 2
    for lf in lean_files:
        text = lf.read_text(encoding="utf-8")
        assert not re.search(r"\bsorry\b", text), f"Found sorry in {lf}"
        assert not re.search(r"\badmit\b", text), f"Found admit in {lf}"
        assert not re.search(r"^\s*axiom\b", text, re.MULTILINE), f"Custom axiom in {lf}"

    axiom_lines = [
        line
        for line in receipt.splitlines()
        if "depends on axioms:" in line
    ]
    assert len(axiom_lines) == 15
    for line in axiom_lines:
        assert "[propext, Classical.choice, Quot.sound]" in line


def test_manuscript_compiled_and_disclosures_present() -> None:
    """Verify main.pdf compiled cleanly and main.tex includes provenance and audit disclosures."""
    pdf_path = MS_DIR / "main.pdf"
    assert pdf_path.exists()
    assert pdf_path.stat().st_size > 10_000

    tex = (MS_DIR / "main.tex").read_text(encoding="utf-8")
    # Explicit provenance tags
    for tag in ("p1b", "p2", "phase7", "p2\\_audit"):
        assert tag in tex, f"Missing provenance tag {tag} in main.tex"

    # Honest statistical and audit disclosures
    assert "cluster\\_perm\\_LO\\_sig: false" in tex
    assert "0.1016" in tex
    assert "valid\\_fixation\\_rate" in tex and "0.2" in tex
    assert "spiking\\_v4\\_readout" in tex
    assert "u_{ab}" in tex

    # Lean 4 table and explicit Methods equations
    assert "tab:lean" in tex
    assert "Tsodyks--Markram" in tex
    assert "W_{\\mathrm{pred}}" in tex

    # BibTeX keys in refs.bib must all be cited in main.tex (zero uncited-entry drift)
    bib_text = (MS_DIR / "refs.bib").read_text(encoding="utf-8")
    bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", bib_text))
    cited_groups = re.findall(r"\\cite\w*\{([^}]+)\}", tex)
    cited_keys = {k.strip() for grp in cited_groups for k in grp.split(",")}
    assert bib_keys == cited_keys, f"Bib mismatch: uncited={bib_keys - cited_keys}, undef={cited_keys - bib_keys}"
