"""Tier-0 known-answer tests for scripts/pve_kin_1b_stage1_analyze.py."""
from __future__ import annotations

import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import pve_kin_1b_stage1_analyze as an  # noqa: E402


def test_k1_rate_invariance_and_multiplicity():
    k1 = an.k1_synthetic_check()
    assert k1["ok"] is True
    assert k1["rate_invariance_diff_db"] < 0.25
    assert abs(k1["p_mono_10"] - 2.0 / 1024.0) < 1e-12
    assert abs(k1["p_null_10"] - 1.0) < 1e-12
    assert abs(k1["holm_first_m4"] - 8.0 / 1024.0) < 1e-12


def test_gate1_advances_and_stops_correctly():
    adv = [
        {"label": "c1", "mean_diff_db": 1.5, "p_holm": 0.008, "passes_gate1": True},
        {"label": "c2", "mean_diff_db": 0.2, "p_holm": 0.5, "passes_gate1": False},
    ]
    g_adv = an.evaluate_gate1(adv, all_stable=True)
    assert g_adv["advance_stage2"] is True
    assert g_adv["verdict"] == "PASS_ADVANCE_STAGE2"

    # Large effect without significance or significant tiny effect must STOP
    no_adv = [
        {"label": "c1", "mean_diff_db": 0.8, "p_holm": 0.008, "passes_gate1": False},
        {"label": "c2", "mean_diff_db": 1.2, "p_holm": 0.08, "passes_gate1": False},
    ]
    g_stop = an.evaluate_gate1(no_adv, all_stable=True)
    assert g_stop["advance_stage2"] is False
    assert g_stop["verdict"] == "STOP_STAGE1"
