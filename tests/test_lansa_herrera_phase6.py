"""Read-only verification tests for LANSA Herrera Phase 6 kinetics, joint LFP, and ephaptic calibration."""
from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JSON_PATH = ROOT / "results" / "lansa_divergence" / "lansa_herrera_phase6_kinetics_and_joint_v1.json"


def _load() -> dict:
    assert JSON_PATH.exists(), f"Missing {JSON_PATH}"
    return json.loads(JSON_PATH.read_text(encoding="utf-8"))


def test_vip_audit_and_conductance_integral() -> None:
    d = _load()
    assert d["seeds_8"] == [0, 1, 2, 3, 4, 5, 6, 7]
    assert math.isclose(d["conductance_integral_ratio_R_A"], 2.902723, rel_tol=1e-4)
    assert math.isclose(d["area_preserving_weight_ratio_w6_over_w2"], 0.344504, rel_tol=1e-4)
    vip = d["vip_routing_audit"]
    assert vip["vip_edges_total"] == 397
    assert vip["vip_edges_onto_e"] == 245
    assert float(d["max_kirchhoff_err"]) < 1e-12


def test_2x2_ampa_factorial_and_simultaneous_joint_lfp() -> None:
    d = _load()
    fc = d["factorial_contrasts_8seed"]["P0_r_ab"]
    c_cond = fc["main_effect_conductance_2p903x"]
    c_kin = fc["main_effect_kinetics_tau6_vs_tau2"]
    assert c_cond["mean"] > 0.20 and c_cond["exact_sign_flip_p_two_sided"] < 0.05
    assert c_kin["mean"] < 0.0 and c_kin["exact_sign_flip_p_two_sided"] < 0.05

    p5_ref = d["arms"]["Ref_P5_ColWide_Exact"]["metrics"]
    assert p5_ref["P2_r_ab"]["mean"] > 0.10
    assert p5_ref["P2_r_gm40"]["mean"] > 0.70

    p4_h3 = d["arms"]["Ref_H3_Baseline_WDD1"]["P4_polarity_vs_gradient_diag"]
    assert p4_h3["sign_flip_power_invariance_max_abs_diff"] == 0.0
    assert p4_h3["deep_over_superficial_ab_power"]["mean"] < 1.0
    assert p4_h3["middle_over_deep_ab_power"]["mean"] > 1.0


def test_ephaptic_calibration_and_matched_surrogate() -> None:
    d = _load()
    cal = d["ephaptic_physical_calibration_3seed"]["alpha_1.0"]
    assert 0.05 < cal["E_rms_D_mV_per_mm"]["mean"] < 0.08
    surr = d["matched_ephaptic_surrogate_3seed"]["phase_randomized_surrogate_vs_alpha0"]
    endo = d["matched_ephaptic_surrogate_3seed"]["endogenous_alpha1_vs_alpha0"]
    assert surr["n_spike_diffs_vs_alpha0"]["mean"] > 35000.0
    assert endo["n_spike_diffs_vs_alpha0"]["mean"] > 35000.0
    assert abs(surr["D_over_S_ab_herrera"]["mean"] - cal["D_over_S_ab_herrera"]["mean"]) < 0.05
