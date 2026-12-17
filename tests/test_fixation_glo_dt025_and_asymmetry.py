"""Tests for Fixation-GLO dt=0.25 ms refinement and M1/M2 AAAA-vs-AAAB full-slot decomposition."""
from __future__ import annotations

import json
import math
import pathlib

import pytest

from jomission.fixation_boat.glo_asymmetry_and_dt025 import (
    SLOT_NAMES,
    _simulate_full_slot_traces,
)
from jomission.fixation_boat.glo_hierarchy_audit import guard_seed

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_dt025_and_asymmetry_v1.json"


def test_hard_locks_and_omission_firewall() -> None:
    with pytest.raises(RuntimeError, match="Seed 2026"):
        guard_seed(2026)
    with pytest.raises(RuntimeError, match="OMISSION FIREWALL"):
        _simulate_full_slot_traces([[("A", "A", "A", "X")]], "westerberg_xiong_500ms", seeds=[2018])


def test_fixation_glo_dt025_and_asymmetry_receipt() -> None:
    assert OUT_JSON.exists(), "fixation_glo_dt025_and_asymmetry_v1.json missing"
    d = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    assert d["schema_version"] == "fixation_glo_dt025_and_asymmetry_v1"
    assert d["dev_seeds_used"] == [2018, 2019, 2020, 2021]
    assert 2026 not in d["dev_seeds_used"]
    assert d["seed_2026_executed"] is False
    assert d["held_out_seed_2026_untouched"] is True
    assert d["oglo_omission_firewall_intact"] is True
    assert d["zero_omissions_verified"] is True
    assert d["k_v_neural_arms"] == 0.0
    assert d["zero_u_ab_oracle_in_pfc"] is True
    assert d["zero_per_dt_retuning"] is True

    # Part 1: dt=0.25 ms convergence
    p1 = d["part1_dt025_convergence"]
    for mode_k in ("repaired_spiking_v4m", "repaired_u_ab_direct"):
        assert mode_k in p1
        for ar in ("PFC", "V4", "V1"):
            val025 = p1[mode_k]["E_GO_hz_convergence"][ar]["values"]["dt_0.25"]
            assert math.isfinite(val025) and val025 > 0.0, (mode_k, ar, val025)
        for rk in ("V1_E", "V4_E", "PFC_E", "V1_PV", "V4_PV", "PFC_PV"):
            rc = p1[mode_k]["mean_rates_hz_convergence"][rk]["rel_change_0.5_to_0.25"]
            assert math.isfinite(rc) and abs(rc) < 0.10, (mode_k, rk, rc)

    # Part 2: M1 vs M2 full-slot decomposition
    p2 = d["part2_m1_m2_full_slot_asymmetry"]
    for arm_k in ("spiking_v4_m_plastic", "spiking_v4_m_static", "u_ab_direct_plastic"):
        assert arm_k in p2
        for cond_k in ("M1_AAAB_std", "M1_AAAA_dev", "M2_AAAA_std", "M2_AAAB_dev"):
            for sl in SLOT_NAMES:
                assert sl in p2[arm_k]["slot_profiles"][cond_k]
                assert math.isfinite(p2[arm_k]["slot_profiles"][cond_k][sl]["rates_hz"]["PFC_E"])

    # Mechanistic check: x_std at p3/p4 is identical across M1_AAAA_dev and M2_AAAA_std,
    # while plastic W_p receptive-field overlap pulls pred_chA down at p3 in M1.
    sp_pl = p2["spiking_v4_m_plastic"]["slot_profiles"]
    assert math.isclose(
        sp_pl["M1_AAAA_dev"]["p3"]["states"]["x_std_A"],
        sp_pl["M2_AAAA_std"]["p3"]["states"]["x_std_A"],
        abs_tol=1e-3,
    )
    assert sp_pl["M1_AAAA_dev"]["p3"]["states"]["pred_chA"] < sp_pl["M2_AAAA_std"]["p3"]["states"]["pred_chA"]
    assert sp_pl["M1_AAAA_dev"]["p3"]["states"]["pred_chB"] > sp_pl["M2_AAAA_std"]["p3"]["states"]["pred_chB"]
    assert sp_pl["M1_AAAA_dev"]["p3"]["rates_hz"]["PFC_E"] > sp_pl["M2_AAAA_std"]["p3"]["rates_hz"]["PFC_E"] + 1.5
