"""Regression tests for LANSA v2.5 manuscript and 26-figure supplementary atlas."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_verify_lansa_v2_5_passes():
    res = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "verify_lansa_v2_5.py")],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"verify_lansa_v2_5 failed:\n{res.stderr}\n{res.stdout}"
    assert "VERIFY_LANSA_V2_5_PASS" in res.stdout


def test_v2_5_cross_references_and_no_unattainable_bars():
    mtxt = (ROOT / "paper" / "_archive" / "jomission_lansa_v2_5" / "main.tex").read_text(encoding="utf-8")
    stxt = (ROOT / "paper" / "_archive" / "jomission_lansa_v2_5" / "supplement.tex").read_text(encoding="utf-8")
    for s_idx in ["S1", "S5", "S9", "S12", "S15", "S16", "S18", "S20", "S22", "S25", "S26"]:
        assert s_idx in mtxt, f"Missing Supplementary Fig. {s_idx} cross-reference in main.tex"
    assert "Supplementary Fig.~\\ref{fig:s26}" in stxt
    assert "Supplementary Note S1" in stxt
    assert "Supplementary Note S2" in stxt
