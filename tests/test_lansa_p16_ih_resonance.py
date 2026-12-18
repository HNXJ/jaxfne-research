"""Unit tests for LANSA-P16: Intrinsic Superficial Ih/HCN Subthreshold Theta Resonance."""
from __future__ import annotations

import pathlib
import sys
import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import run_lansa_p16_ih_resonance as p16


def test_adex_impedance_matches_spec() -> None:
    r0 = p16.adex_impedance_summary(10.0, 4.0, 500.0)
    r1 = p16.adex_impedance_summary(10.0, 12.0, 80.0)
    r2 = p16.adex_impedance_summary(22.0, 0.0, 500.0)

    # Exact DC input resistance match between R1 (Ih) and R2 (non-resonant leak control)
    assert abs(r1["r_in_MOhm"] - r2["r_in_MOhm"]) < 1e-9
    assert abs(r1["r_in_MOhm"] - (1000.0 / 22.0)) < 1e-6
    assert abs(r0["r_in_MOhm"] - (1000.0 / 14.0)) < 1e-6

    # R1 peaks in theta (4-8 Hz) with Q > 1.5; R2 is strictly non-resonant (Q == 1.0)
    assert 4.0 <= r1["f_peak_Hz"] <= 8.0
    assert r1["q_resonance"] > 1.5
    assert r2["q_resonance"] <= 1.0 + 1e-9
    assert r2["f_peak_Hz"] == pytest.approx(0.5, abs=1e-6)
    assert r1["theta_over_ab_db"] > 4.0


def test_classify_p16_verdict_all_branches() -> None:
    def _mk(c1_lo: float, c2_lo: float, c4_lo: float) -> dict:
        return {
            "C1_Ih_vs_Base": {"delta_th_minus_ab_log10": {"ci95_lo": c1_lo}},
            "C2_Ih_vs_Leak": {"delta_th_minus_ab_log10": {"ci95_lo": c2_lo}},
            "C4_Joint_vs_Base": {"delta_th_minus_ab_log10": {"ci95_lo": c4_lo}},
        }

    assert p16.classify_p16_verdict(_mk(0.05, 0.03, 0.06)) == "IH_RESONANCE_CONFIRMED"
    assert p16.classify_p16_verdict(_mk(0.05, -0.01, 0.06)) == "LEAK_CONFOUND_ONLY"
    assert p16.classify_p16_verdict(_mk(-0.01, -0.02, 0.04)) == "JOINT_IH_SST_SUPPORTED"
    assert p16.classify_p16_verdict(_mk(-0.02, -0.01, -0.01)) == "NULL_OR_INCONCLUSIVE"


def test_paired_stats_exact() -> None:
    st = p16.paired_stats([1.0, 2.0, 3.0, 4.0, 5.0], [0.0, 1.0, 2.0, 3.0, 4.0])
    assert st["n"] == 5
    assert st["mean"] == pytest.approx(1.0)
    assert st["sd"] == pytest.approx(0.0)
    assert st["excludes_zero"] is True
