"""Read-only verification suite for G-FIXATION-GLO Phase 4 (stability boundaries, T2 ON/OFF, unsignaled reversal, unified 960r)."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P4_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_phase4_2025_v1.json"
GLO_TEX = ROOT / "paper" / "_archive" / "jomission_fixation_glo_v1" / "main.tex"
GLO_PDF = ROOT / "paper" / "_archive" / "jomission_fixation_glo_v1" / "main.pdf"

FORBIDDEN_OMISSIONS = (
    re.compile(r"\bAXAB\b"),
    re.compile(r"\bAAXB\b"),
    re.compile(r"\bAAAX\b"),
    re.compile(r"\bBXBA\b"),
    re.compile(r"\bBBXA\b"),
    re.compile(r"\bBBBX\b"),
    re.compile(r"\bSTIMULUS_OMITTED\b"),
)

FORBIDDEN_CODENAMES = (
    re.compile(r"\bNode\s*0[bc]?\b"),
    re.compile(r"\bCL1\b"),
    re.compile(r"\bRoute\s*A\b"),
    re.compile(r"\bH_CL1_T[34]\b"),
    re.compile(r"\bStage\s*2[AB]\b"),
    re.compile(r"\bO38s\b"),
    re.compile(r"\bEPH1\b"),
    re.compile(r"\bT8B\b"),
    re.compile(r"\bPVE-KIN-1b\b"),
    re.compile(r"\bKTM\b"),
)


def _all_finite(obj: object) -> bool:
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return True
    if isinstance(obj, (int, float)):
        return math.isfinite(float(obj))
    if isinstance(obj, list):
        return all(_all_finite(x) for x in obj)
    if isinstance(obj, dict):
        return all(_all_finite(v) for v in obj.values())
    return True


def test_fixation_glo_phase4_json_and_firewall() -> None:
    data = json.loads(P4_JSON.read_text(encoding="utf-8"))
    assert _all_finite(data)
    assert data["held_out_seed_2026_untouched"] is True
    assert data["seed_2026_executed"] is False
    assert data["oglo_omission_firewall_intact"] is True
    assert data["zero_omissions_verified"] is True
    assert data["k_v_neural_arms"] == 0.0
    assert 2026 not in data["dev_seeds_8"]
    assert len(data["dev_seeds_8"]) == 8

    # Part A: Stability boundaries & plant-agnostic T2
    pa = data["partA_stability_and_T2_adaptive"]
    assert pa["jit_equivalence"]["bit_identical"] is True
    assert pa["fast_plant_parity_max_abs_err"] < 1e-5
    sb = pa["stability_boundaries"]
    assert sb["tau_crit_ms_T2_ON_OFF_beta0.15"] > sb["tau_crit_ms_P_only_beta0.15"]
    b0 = sb["regimes"]["beta0.00_m1.0_d0ms"]
    assert b0["P_only_max_phase_margin_deg"] < 0.0
    assert b0["P_only_stable_frac"] == 0.0
    assert b0["T2_fullwave_max_phase_margin_deg"] > 50.0
    assert b0["T2_fullwave_stable_frac"] > 0.80

    reg = pa["plant_agnostic_T2_vs_baselines"]
    assert reg["beta0.50_m1.0_d0ms"]["T2_ON_OFF_Adaptive"]["valid_reward_rate"] >= 0.70
    for rname in ("beta0.50_m1.0_d0ms", "beta0.05_m1.0_d0ms", "beta0.00_m1.0_d0ms", "beta0.10_m2.0_d0ms", "beta0.15_m1.0_d40ms"):
        assert reg[rname]["T2_minus_P_delta"] > 0.0, f"T2 failed to beat P in {rname}"
        assert reg[rname]["T2_minus_T1_delta"] > 0.0, f"T2 failed to beat T1 in {rname}"

    # Part B: Continuous unsignaled reversal & functional identity
    pb = data["partB_continuous_unsignaled_reversal"]
    intact = pb["Intact_Continuous_Stream"]
    assert intact["reversal_crossover_lag_trials"] == 7
    assert intact["matched_history_control"]["H_seq"]["pooled_matched_history"]["exact_sign_flip_p_two_sided"] <= 0.01
    assert intact["matched_history_control"]["H_err"]["pooled_matched_history"]["exact_sign_flip_p_two_sided"] <= 0.01
    assert intact["functional_identity_matrix"]["H_alt"]["partial_R2"]["local_alt"] > 0.50
    assert intact["functional_identity_matrix"]["H_seq"]["partial_R2"]["global_oddball"] > 0.50
    assert intact["functional_identity_matrix"]["H_err"]["partial_R2"]["global_oddball"] > 0.50

    # Part C: Unified 960-reward closed-loop execution
    pc = data["partC_unified_960r_closed_loop"]
    assert pc["total_valid_rewards"] == 960
    assert pc["total_conservation_err"] == 0
    assert pc["Block_A_480r"]["H_seq_odd_minus_std_hz"] > 0.0
    assert pc["Block_A_480r"]["H_err_odd_minus_std_hz"] > 0.0
    assert pc["Block_B_480r"]["H_seq_odd_minus_std_hz"] > 0.0
    assert pc["Block_B_480r"]["H_err_odd_minus_std_hz"] > 0.0


def test_fixation_glo_phase4_figures_and_manuscript() -> None:
    fig_dir = ROOT / "docs" / "subprojects" / "fixation-sailor" / "figures"
    for fname in (
        "fig_g4_1_stability_boundaries_and_t2_adaptation.png",
        "fig_g4_2_unsignaled_reversal_and_functional_identity.png",
        "fig_g4_3_unified_closed_loop_960r_and_ablations.png",
    ):
        assert (fig_dir / fname).is_file(), f"Missing {fname}"

    assert GLO_PDF.is_file() and GLO_PDF.stat().st_size > 10000
    tex = GLO_TEX.read_text(encoding="utf-8")
    for pat in FORBIDDEN_CODENAMES + FORBIDDEN_OMISSIONS:
        assert not pat.search(tex), f"Forbidden pattern {pat.pattern} found in {GLO_TEX}"
