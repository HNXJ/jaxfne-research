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
    assert len(axiom_lines) == 33
    for line in axiom_lines:
        assert "[propext, Classical.choice, Quot.sound]" in line


def test_manuscript_compiled_and_disclosures_present() -> None:
    """Verify main.pdf compiled cleanly and main.tex includes provenance and audit disclosures."""
    pdf_path = MS_DIR / "main.pdf"
    assert pdf_path.exists()
    assert pdf_path.stat().st_size > 10_000

    tex = (MS_DIR / "main.tex").read_text(encoding="utf-8")
    # Negative and unconfirmed results of the confirmation runs stay in the text
    assert r"\texttt{P3} & \textbf{FAILED}" in tex
    assert r"\texttt{P10} & \textbf{INCONCLUSIVE}" in tex
    assert r"\textbf{P-D} [\textbf{UNCONFIRMED}]" in tex and "0.0625" in tex
    assert "0.1016" in tex  # nonsignificant change in P3
    assert "0.885 < 0.900" in tex  # the regime that missed its threshold on seed 2026

    # Lean 4 table and explicit Methods equations
    assert "tab:lean" in tex
    assert "Tsodyks--Markram" in tex
    assert "W_{\\mathrm{pred}}" in tex

    # Every citation resolves and every entry is cited, except one left in the frozen refs.bib
    bib_text = (MS_DIR / "refs.bib").read_text(encoding="utf-8")
    bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", bib_text))
    cited_groups = re.findall(r"\\cite\w*\{([^}]+)\}", tex)
    cited_keys = {k.strip() for grp in cited_groups for k in grp.split(",")}
    assert cited_keys == bib_keys - {"Vogels2011"}, f"uncited={bib_keys - cited_keys}, undefined={cited_keys - bib_keys}"
