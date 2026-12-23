"""Read-only verification suite for G-FIXATION-GLO Phase 5 (online adaptation repair, stopping-rule MVUE/CI, learned vs assigned context)."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P5_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_phase5_2025_v1.json"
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


def test_fixation_glo_phase5_json_and_firewall() -> None:
    data = json.loads(P5_JSON.read_text(encoding="utf-8"))
    assert _all_finite(data)
    assert data["held_out_seed_2026_untouched"] is True
    assert data["seed_2026_executed"] is False
    assert data["oglo_omission_firewall_intact"] is True
    assert data["zero_omissions_verified"] is True
    assert data["k_v_neural_arms"] == 0.0
    assert 2026 not in data["dev_seeds_8"]
    assert len(data["dev_seeds_8"]) == 8

    # Part A: Adaptation repair & stopping rule
    pa = data["partA_adaptation_diagnosis_and_stopping_rule"]
    assert pa["jit_equivalence"]["bit_identical"] is True
    assert pa["fast_plant_parity_max_abs_err"] < 1e-5
    reg = pa["regimes"]
    for rk in ("beta0.50_m1.0_d0ms", "beta0.00_m1.0_d0ms", "beta0.10_m2.0_d0ms", "beta0.15_m1.0_d40ms"):
        r0 = reg[rk]["A0_Frozen_ZeroShot"]["valid_reward_rate"]
        r4 = reg[rk]["A4_PerformanceGated_Consolidation"]["valid_reward_rate"]
        assert r4 >= r0, f"A4 ({r4}) fell below A0 ({r0}) in {rk}"

    sr = pa["stopping_rule_qualification_phase4_960r"]
    assert sr["Block_A_480r"]["p_mvue"] < sr["Block_A_480r"]["p_mle"]
    assert sr["Block_B_480r"]["p_mvue"] < sr["Block_B_480r"]["p_mle"]
    assert sr["Block_A_480r"]["ci95_exact"][0] < sr["Block_A_480r"]["p_mvue"] < sr["Block_A_480r"]["ci95_exact"][1]

    # Part B: Learned vs Assigned context
    pb = data["partB_learned_vs_assigned_context"]
    m2 = pb["M2_Unassigned_Plastic_RNN"]
    assert 3.0 <= m2["mean_hrec_hz"] <= 30.0
    assert m2["matched_history_pop_mean"]["exact_sign_flip_p_two_sided"] <= 0.01
    assert m2["matched_history_cv_readout"]["exact_sign_flip_p_two_sided"] <= 0.01
    assert pb["M2_minus_M3_cv_readout"]["exact_sign_flip_p_two_sided"] <= 0.01
    assert pb["M2_minus_M3_cv_readout"]["n_seeds_positive"] == 8


def test_fixation_glo_phase5_figures_and_manuscript() -> None:
    fig_dir = ROOT / "docs" / "subprojects" / "fixation-sailor" / "figures"
    for fname in (
        "fig_g5_1_online_adaptation_diagnosis_and_repair.png",
        "fig_g5_2_learned_vs_assigned_context_emergence.png",
    ):
        assert (fig_dir / fname).is_file(), f"Missing {fname}"

    assert GLO_PDF.is_file() and GLO_PDF.stat().st_size > 10000
    tex = GLO_TEX.read_text(encoding="utf-8")
    for pat in FORBIDDEN_CODENAMES + FORBIDDEN_OMISSIONS:
        assert not pat.search(tex), f"Forbidden pattern {pat.pattern} found in {GLO_TEX}"
