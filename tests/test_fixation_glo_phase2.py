"""Strictly read-only tests for G-FIXATION-GLO Phase 2 (fixation_glo_phase2_2025_v1.json)."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_phase2_2025_v1.json"
FIG_DIR = ROOT / "docs" / "subprojects" / "fixation-sailor" / "figures"


def test_fixation_glo_phase2_guards_and_controls() -> None:
    assert OUT_JSON.exists(), f"Missing {OUT_JSON}"
    data = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    assert data["schema_version"] == "fixation_glo_phase2_2025_v1"
    assert data["held_out_seed_2026_untouched"] is True
    assert data["seed_2026_executed"] is False
    assert 2026 not in data["dev_seeds"]
    assert len(data["dev_seeds"]) == 5
    assert data["oglo_omission_firewall_intact"] is True
    assert data["zero_omissions_verified"] is True
    assert data["k_v_neural_arms"] == 0.0
    assert data["jit_equivalence"]["bit_identical"] is True

    ctrls = data["partA_discriminating_controls"]["controllers"]
    assert ctrls["Passive_W0_zero"]["valid_reward_rate"] == 0.0
    assert ctrls["Matched_Linear_PD_oracle_ref"]["uses_exact_velocity_oracle"] is True
    assert ctrls["Matched_Linear_PD_oracle_ref"]["valid_reward_rate"] >= 0.90
    assert ctrls["Learned_T1_B6_spiking"]["k_v"] == 0.0
    assert ctrls["Learned_T1_B6_spiking"]["valid_reward_rate"] >= 0.70

    glo = data["partA_nontrivial_960_reward_glo"]
    assert glo["rewards_acquired"] == 960
    assert glo["target_reached"] is True
    assert glo["k_v"] == 0.0
    assert len(glo["block_learning_curve_120r_bins"]) == 8


def test_fixation_glo_phase2_5seed_spiking_inference() -> None:
    data = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    part_b = data["partB_spiking_glo_5seed"]
    fano = part_b["fano_factors_p4"]
    assert fano["V1_E_mean"] > 0.1
    assert fano["H_seq_mean"] > 0.1

    for layer_key in ("V1_E", "H_seq"):
        for cname in ("AAAA", "RRRR_AA", "AAAB", "RRRR_AB", "RRRR_BA"):
            mu = float(sum(part_b["p4_psth_20ms"][layer_key][cname]["mean"]) / 27.0)
            assert 1.0 < mu < 80.0, f"{layer_key} {cname} rate {mu} out of physiological bounds"

    for layer_key in ("V1_E_contrasts", "H_seq_contrasts"):
        ct = part_b[layer_key]
        for cname in (
            "global_oddball_A_matched",
            "global_oddball_B_matched",
            "global_oddball_pooled",
            "global_standard_A_matched",
            "global_standard_B_matched",
            "global_standard_pooled",
            "local_oddball_A_matched_in_RRRR",
            "local_oddball_B_matched_in_RRRR",
            "local_oddball_pooled_in_RRRR",
            "repetition_suppression_P1_vs_P3",
        ):
            assert cname in ct
            c = ct[cname]
            assert c["n_seeds"] == 5
            assert len(c["per_seed_deltas"]) == 5
            assert c["exact_sign_flip_p_two_sided"] >= 0.0625


def test_fixation_glo_phase2_figures_exist() -> None:
    for fn in (
        "fig_glo1_discriminating_controls_and_960r.png",
        "fig_glo2_lgn_spiking_rasters_and_glo_inference.png",
    ):
        p = FIG_DIR / fn
        assert p.exists() and p.stat().st_size > 10000, f"Missing or empty figure {p}"
