from __future__ import annotations

import json
from pathlib import Path

from jomission.fixation_boat.glo_p2_mechanistic_analysis import (
    fano_mi_lower_bound_bits,
    run_p2_mechanistic_analysis,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MECH_JSON = REPO_ROOT / "results" / "fixation_boat" / "fixation_glo_p2_mechanistic_analysis_v1.json"
P3_PROPOSAL = REPO_ROOT / "docs" / "programme" / "SPEC_FIXATION_GLO_P3_BOTTLENECK_DISSECTION_PROPOSAL.md"


def test_fano_mi_lower_bound_exact_properties() -> None:
    assert fano_mi_lower_bound_bits(1.0, 4) == 2.0
    assert fano_mi_lower_bound_bits(0.25, 4) == 0.0
    assert fano_mi_lower_bound_bits(0.5, 2) == 0.0
    assert 0.85 < fano_mi_lower_bound_bits(0.788, 4) < 0.95
    assert 0.05 < fano_mi_lower_bound_bits(0.409, 4) < 0.12


def test_p2_mechanistic_analysis_receipt_and_p3_proposal() -> None:
    assert MECH_JSON.exists(), f"Missing mechanistic analysis receipt: {MECH_JSON}"
    d = json.loads(MECH_JSON.read_text(encoding="utf-8"))

    # Zero-simulation & hard holds
    assert d["schema_version"] == "fixation_glo_p2_mechanistic_analysis_v1"
    assert d["zero_new_simulations"] is True
    assert d["jaxfne_version"] == "0.5.17"
    assert d["seed_2026_executed"] is False
    assert d["held_out_seed_2026_untouched"] is True
    assert d["oglo_omission_firewall_intact"] is True
    assert d["zero_omissions_verified"] is True
    assert d["k_v_neural_arms"] == 0.0
    assert d["zero_u_ab_oracle_in_pfc"] is True

    # Pure Mathematics checks
    pm = d["pure_mathematics"]
    assert pm["basis_geometry"]["multiscale"]["spacing_ratio_primary_or_narrow"] > 8.0
    q = pm["quadrature_check_0ms"]
    assert q["l2_sq_multiscale_0ms"] < q["l2_sq_intermediate_0ms"]
    assert abs(q["l2_sq_multiscale_0ms"] - q["quadrature_prediction_0p25_N_plus_B"]) < 0.06

    # Information Theory checks: h_pre_24 > PFC_E_72 in every cell
    it = d["information_theory"]
    for arch, jit_map in it["cells"].items():
        for jit_k, rec in jit_map.items():
            assert rec["fano_mi_pos4_h_bits"] > rec["fano_mi_pos4_pfc_bits"], f"{arch} {jit_k}"
            assert rec["pos4_collapse_h_minus_pfc"]["ci95_low"] > 0.25, f"{arch} {jit_k}"

    # Systems EMS checks: inverse weight compensation & p3 interference share
    ems = d["systems_ems"]
    assert ems["downstream_compensation"]["spearman_l2_sq_vs_W_p_mean_abs_matched_12cells"] < -0.85
    ems_i0 = ems["cells"]["intermediate"]["jitter_0ms"]
    assert 0.30 < ems_i0["p3_penalty_fraction_of_aaaa_p4"] < 0.60
    assert 0.60 < ems_i0["asymmetry_2p3_share"] < 0.90

    # Reproducibility check
    recomputed = run_p2_mechanistic_analysis()
    assert recomputed["pure_mathematics"]["quadrature_check_0ms"] == q

    # P3 proposal exists and is UNSIGNED / HOLD
    assert P3_PROPOSAL.exists(), f"Missing P3 proposal: {P3_PROPOSAL}"
    prop_text = P3_PROPOSAL.read_text(encoding="utf-8")
    assert "UNSIGNED — PROPOSAL ONLY, HOLD FOR OWNER AUTHORIZATION" in prop_text
    assert "p3_bottleneck_executed: false" in prop_text
    assert "seed 2026" in prop_text.lower()
