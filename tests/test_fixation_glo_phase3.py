"""Read-only verification suite for G-FIXATION-GLO Phase 3 (demand sweep & 8-seed hierarchy)."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P3_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_phase3_2025_v1.json"
GLO_TEX = ROOT / "paper" / "_archive" / "jomission_fixation_glo_v1" / "main.tex"
GLO_PDF = ROOT / "paper" / "_archive" / "jomission_fixation_glo_v1" / "main.pdf"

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


def test_fixation_glo_phase3_firewall_and_accounting() -> None:
    data = json.loads(P3_JSON.read_text(encoding="utf-8"))
    assert _all_finite(data)
    assert data["held_out_seed_2026_untouched"] is True
    assert data["seed_2026_executed"] is False
    assert 2026 not in data["dev_seeds_8"]
    assert data["dev_seeds_8"] == [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]
    assert data["oglo_omission_firewall_intact"] is True
    assert data["zero_omissions_verified"] is True
    assert data["k_v_neural_arms"] == 0.0
    assert data["jit_equivalence"]["bit_identical"] is True
    assert data["fast_plant_parity_max_abs_err"] < 1e-5

    acc = data["part0_phase2_accounting_reconciliation"]
    assert acc["glo_block_conservation_err"] == 0
    assert acc["rrrr_conservation_err"] == 0
    assert acc["combined_acq_conservation_err"] == 0


def test_fixation_glo_phase3_demand_sweep() -> None:
    data = json.loads(P3_JSON.read_text(encoding="utf-8"))
    pa = data["partA_5axis_demand_sweep"]
    assert pa["axis1_plant_damping_W_lowdamp"]["beta_0.5"]["temporal_advantage_delta"] > 0.0
    assert pa["axis3_sensory_delay"]["delay_0ms"]["temporal_advantage_delta"] > 0.0
    assert pa["axis4_disturbance_spectrum"]["narrowband_1p5Hz"]["temporal_advantage_delta"] > 0.0
    assert pa["axis5_actuator_saturation"]["umax_1.5"]["temporal_advantage_delta"] > 0.0
    for ax in pa.values():
        for arm in ax.values():
            assert arm["Passive_W0_zero"]["valid_reward_rate"] == 0.0


def test_fixation_glo_phase3_hierarchy_dissociations() -> None:
    data = json.loads(P3_JSON.read_text(encoding="utf-8"))
    pb = data["partB_8seed_spiking_hierarchy"]
    assert pb["lgn_orientation_selectivity_index"] > 0.70
    assert pb["lgn_spike_level_osi"] > 0.65

    p1 = pb["P1_Main_GLO"]
    for pool in ("V1_E", "H_seq", "H_err"):
        assert 3.0 < p1["mean_rates_hz"][pool] < 55.0
        assert p1["fano_factors_p4"][pool] > 0.15

    assert p1["contrasts"]["H_seq"]["global_oddball_pooled"]["mean_delta_hz"] > 0.5
    assert p1["contrasts"]["H_seq"]["global_oddball_pooled"]["exact_sign_flip_p_two_sided"] <= 0.015625
    assert p1["contrasts"]["H_err"]["global_oddball_pooled"]["mean_delta_hz"] > 0.5
    assert p1["contrasts"]["H_err"]["global_oddball_pooled"]["exact_sign_flip_p_two_sided"] <= 0.015625

    p2 = pb["P2_Adaptation_Control_ContextFrozen"]
    assert p2["contrasts"]["H_seq"]["global_oddball_pooled"]["exact_sign_flip_p_two_sided"] > 0.05
    assert p2["contrasts"]["H_err"]["global_oddball_pooled"]["exact_sign_flip_p_two_sided"] > 0.05

    p3_rev = pb["P3_identical_sequence_reversal_contrasts"]
    for pool in ("V1_E", "H_seq", "H_err"):
        assert p3_rev[pool]["pooled_identical_seq_global"]["mean_delta_hz"] > 3.0
        assert p3_rev[pool]["pooled_identical_seq_global"]["exact_sign_flip_p_two_sided"] <= 0.015625
        assert p3_rev[pool]["AAAB_odd_minus_std"]["mean_delta_hz"] > 5.0

    p4a = pb["P4_ablate_H_context_inh"]
    assert p4a["contrasts"]["H_seq"]["global_oddball_pooled"]["mean_delta_hz"] < 0.0
    assert p4a["contrasts"]["H_err"]["global_oddball_pooled"]["mean_delta_hz"] < 0.0

    p4b = pb["P4_ablate_topdown_H_to_V1"]
    assert p4b["contrasts"]["H_seq"]["global_oddball_pooled"]["mean_delta_hz"] > 3.0
    assert p4b["contrasts"]["H_err"]["global_oddball_pooled"]["mean_delta_hz"] > 5.0
    assert p4b["contrasts"]["V1_E"]["global_oddball_late_window"]["mean_delta_hz"] < p1["contrasts"]["V1_E"]["global_oddball_late_window"]["mean_delta_hz"]


def test_fixation_glo_phase3_figures_and_manuscript() -> None:
    fig_dir = ROOT / "docs" / "subprojects" / "fixation-sailor" / "figures"
    for fname in (
        "fig_g3_1_computational_demand_regimes.png",
        "fig_g3_2_hierarchy_controls_and_reversals.png",
        "fig_g3_3_causal_ablations_and_8seed_power.png",
    ):
        assert (fig_dir / fname).is_file(), f"Missing {fname}"

    assert GLO_PDF.is_file() and GLO_PDF.stat().st_size > 10000
    tex = GLO_TEX.read_text(encoding="utf-8")
    for pat in FORBIDDEN_CODENAMES:
        assert not pat.search(tex), f"Forbidden codename {pat.pattern} found in {GLO_TEX}"
    assert "AXAB" not in tex and "AAAX" not in tex and "STIMULUS_OMITTED" not in tex
