"""Tests for Fixation Boat pre-execution manuscript candidate v1."""

from __future__ import annotations

from pathlib import Path

from scripts.verify_fixation_v1 import ROOT, verify


def test_verify_fixation_v1_passes() -> None:
    tex = ROOT / "paper/_archive/jomission_fixation_v1/main.tex"
    bib = ROOT / "paper/_archive/jomission_fixation_v1/refs.bib"
    assert verify(tex, bib) == []


def test_verify_fixation_v1_rejects_planted_numeric_mutant(tmp_path: Path) -> None:
    tex = ROOT / "paper/_archive/jomission_fixation_v1/main.tex"
    bib = ROOT / "paper/_archive/jomission_fixation_v1/refs.bib"
    mutant_tex = tmp_path / "main.tex"
    mutant_tex.write_text(tex.read_text(encoding="utf-8").replace("250.0", "249.0"), encoding="utf-8")
    errors = verify(mutant_tex, bib)
    assert any("r2_e_mean" in e for e in errors)
