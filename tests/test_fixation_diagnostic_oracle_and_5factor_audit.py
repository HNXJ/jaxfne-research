"""Read-only verification tests for Fixation convergent oracle, cost alignment & 5-factor audit."""
from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT = ROOT / "results" / "fixation_boat" / "stage1_diagnostic_oracle_and_5factor_audit_2025.json"


def _load() -> dict:
    assert ARTIFACT.exists(), f"Missing artifact: {ARTIFACT}"
    return json.loads(ARTIFACT.read_text(encoding="utf-8"))


def test_provenance_and_parity() -> None:
    d = _load()
    assert d["seed"] == 2025
    assert d["held_out_seed_2026_untouched"] is True
    assert d["k_v"] == 0.0
    assert d["jit_equivalence"]["bit_identical"] is True
    assert d["fast_plant_parity_max_abs_err"] < 1e-5


def test_part1_crn_oracle_and_stein_es() -> None:
    d = _load()
    p1 = d["part1_convergent_diagnostic_oracle"]
    for wlbl in ("W_ep15", "W_ep100", "W_stab"):
        c = p1["crn_antithetic_fd_convergence"][wlbl]
        assert c["M_antithetic_pairs"] == 3
        assert len(c["eps_sweep"]) == 3
        for r in c["eps_sweep"]:
            assert math.isfinite(r["g_p_mean"]) and math.isfinite(r["g_p_sem"])
            assert math.isfinite(r["g_d_mean"]) and math.isfinite(r["g_d_sem"])
    for wlbl in ("W_ep15", "W_ep100"):
        es = p1["stein_es_cross_check"][wlbl]
        assert math.isfinite(es["g_p_es_mean"]) and math.isfinite(es["g_d_es_mean"])


def test_part2_cost_landscape_and_part3_five_factor() -> None:
    d = _load()
    p2 = d["part2_cost_vs_fixation_landscape"]
    for rname in ("homogeneous", "recruit_offsets"):
        r = p2[rname]
        assert len(r["grid_cells"]) == 25
        assert math.isfinite(r["spearman_J_vs_sust"])
        assert r["zero_gain_valley"]["sustained_fixation_rate"] == 0.0
        assert r["best_sustained_cell"]["sustained_fixation_rate"] >= 0.90

    p3 = d["part3_five_factor_audit"]
    f1 = p3["factor1_observability"]
    assert f1["gramian_rank_pos_1step"] == 2
    assert f1["gramian_rank_pos_2step"] == 4
    assert f1["gramian_rank_explicit_u8"] == 4
    vd = f1["empirical_velocity_decoding_R2"]
    assert vd["R2_v_from_2step_pos_4ch"] > vd["R2_v_from_instant_100LIF"]

    f3 = p3["factor3_controllability_kv0"]
    assert f3["explicit_u8_spiking_controller"]["sustained_fixation_rate"] >= 0.90
    assert f3["position_only_2step_td_spiking_controller"]["sustained_fixation_rate"] >= 0.90
