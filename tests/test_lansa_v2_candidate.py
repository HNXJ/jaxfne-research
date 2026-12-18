"""Tests for scripts/verify_lansa_v2_m3.py including planted-defect mutants."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/verify_lansa_v2_m3.py"
TEX = ROOT / "paper/_archive/jomission_lansa_v2/main.tex"
BIB = ROOT / "paper/_archive/jomission_lansa_v2/refs.bib"


def _run_verifier(tex_path: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--tex-path", str(tex_path), "--bib-path", str(BIB)],
        capture_output=True,
        text=True,
        check=False,
    )


def test_lansa_v2_verifier_passes_on_candidate() -> None:
    res = _run_verifier(TEX)
    assert res.returncode == 0, res.stderr
    assert "VERIFY_LANSA_V2_M3_PASS" in res.stdout


def test_lansa_v2_verifier_fails_on_numeric_mutant(tmp_path: Path) -> None:
    mutated = TEX.read_text(encoding="utf-8").replace("0.8595", "0.9595")
    assert mutated != TEX.read_text(encoding="utf-8")
    mutant_tex = tmp_path / "mutant_num.tex"
    mutant_tex.write_text(mutated, encoding="utf-8")
    res = _run_verifier(mutant_tex)
    assert res.returncode != 0
    assert "pve_r_ab" in res.stderr


def test_lansa_v2_verifier_fails_on_forbidden_som_token(tmp_path: Path) -> None:
    mutated = TEX.read_text(encoding="utf-8").replace("SST", "SOM", 1)
    mutant_tex = tmp_path / "mutant_som.tex"
    mutant_tex.write_text(mutated, encoding="utf-8")
    res = _run_verifier(mutant_tex)
    assert res.returncode != 0
    assert "SOM" in res.stderr


def test_lansa_v2_verifier_fails_on_chen2023_mutant(tmp_path: Path) -> None:
    mutated = TEX.read_text(encoding="utf-8").replace("0.9634", "0.5634")
    assert mutated != TEX.read_text(encoding="utf-8")
    mutant_tex = tmp_path / "mutant_chen.tex"
    mutant_tex.write_text(mutated, encoding="utf-8")
    res = _run_verifier(mutant_tex)
    assert res.returncode != 0
    assert "chen_crosscheck_r" in res.stderr
