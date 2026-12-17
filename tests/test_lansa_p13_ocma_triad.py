"""Verification tests for LANSA-P13 tri-orientation OCMA analytical receipt."""
from __future__ import annotations

import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
JSON_PATH = ROOT / "results" / "lansa_divergence" / "lansa_p13_ocma_triad_v1.json"
FIG_PATH = ROOT / "results" / "lansa_divergence" / "fig_lansa_p13_ocma_triad.png"


def test_lansa_p13_ocma_triad_receipt() -> None:
    assert JSON_PATH.exists(), f"Missing {JSON_PATH}"
    assert FIG_PATH.exists() and FIG_PATH.stat().st_size > 10_000
    d = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    assert d["schema_version"] == "lansa_p13_ocma_triad_v1"
    assert d["simulation_type"] == "ANALYTICAL_AND_EXISTING_RECEIPTS_NO_SPIKING"

    # Theorem P13-M1 exact machine-precision closure across all 15 P12 realizations
    th = d["theorem_p13_m1_verification"]
    assert th["status"] == "PASS"
    assert th["n_realizations_checked"] == 15
    assert th["max_abs_closure_err"] < 1e-12

    # Empirical P12 decomposition: deep coherence already favors alpha/beta (+),
    # while superficial coherence favors alpha/beta (-) and cancels it in A3
    a0 = d["p12_empirical_decomposition"]["A0_Uncoupled"]
    a3 = d["p12_empirical_decomposition"]["A3_PhysDelay_Loop"]
    assert a0["neg_Delta_coh_D"]["mean"] > 0.08
    assert a3["neg_Delta_coh_D"]["mean"] > 0.12
    assert a0["Delta_coh_S"]["mean"] < -0.05
    assert a3["Delta_coh_S"]["mean"] < -0.14

    # Feedback filter selectivity: B2 (100% NMDA 100ms) beats A3 (50/50 AMPA+NMDA 50ms) by >5 dB
    fb = d["theoretical_physics_analysis"]["feedback_filter_selectivity"]
    assert fb["B2_minus_A3_selectivity_advantage_db"] > 5.0
