"""Tests for Round 5: Contest 3F (4-seed 14-receptor) and Contest 4E (Gate 7 evoked propagation)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from jomission.integrated.contest3f_pharm_v6 import (
    CONTEST3F_PUBLIC_SEEDS,
    validate_c3f_seeds,
)
from jomission.integrated.fractal_contest4e import (
    CONTEST4E_PUBLIC_SEEDS,
    validate_contest4e_seeds,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_round5_seed_firewalls() -> None:
    assert CONTEST3F_PUBLIC_SEEDS == [11401, 11402, 11403, 11404]
    assert all(s >= 11300 for s in CONTEST4E_PUBLIC_SEEDS)
    assert all(s >= 11400 for s in CONTEST3F_PUBLIC_SEEDS)

    with pytest.raises(RuntimeError, match="forbidden"):
        validate_contest4e_seeds([11299])
    with pytest.raises(RuntimeError, match="forbidden"):
        validate_c3f_seeds([11399])


def test_contest3f_receipt_4seed_public_and_honest_hidden_negative() -> None:
    path = REPO_ROOT / "results" / "integrated_city" / "jdna_contest3f_pharm_v6.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["schema"] == "jdna_contest3f_pharm_v6"
    assert data["empirical_omission_data_accessed"] is False
    assert data["public_seeds"] == [11401, 11402, 11403, 11404]
    assert data["top_public_candidate"] == "F2_E4Basin_HighTC"
    assert data["winner"] is None
    assert len(data["hidden_seeds_hash_derived"]) == 7
    assert all(11410 <= s <= 11499 for s in data["hidden_seeds_hash_derived"])

    pub_pass = {r["name"] for r in data["public_results"] if r["passed"]}
    assert "F2_E4Basin_HighTC" in pub_pass
    assert "F3_E4Basin_MaxInhEE" in pub_pass

    hid0 = data["hidden_results"][0]
    assert hid0["name"] == "F2_E4Basin_HighTC"
    assert hid0["gates"]["ketamine_inverted_u_rate"] is True
    assert hid0["gates"]["in_circuit_da_and_ne_inverted_u"] is True
    assert hid0["gates"]["serotonin_bidirectional_non_collapse"] is True
    assert hid0["gates"]["coadmin_interactions_live"] is True
    assert hid0["gates"]["physics_and_pk"] is True


def test_contest4e_receipt_gate7_first_pass_and_honest_negative() -> None:
    path = REPO_ROOT / "results" / "integrated_city" / "jdna_contest4e_fractal_brains_v5.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["schema"] == "jdna_contest4e_fractal_brains_v5"
    assert data["empirical_omission_data_accessed"] is False
    assert data["winner"] is None
    assert data["finalists_selected"] == []
    assert data["elapsed_s"] > 100.0
    assert len(data["hidden_seeds_hash_derived"]) == 7
    assert all(11310 <= s <= 11399 for s in data["hidden_seeds_hash_derived"])

    by_name = {r["name"]: r for r in data["public_results"]}
    assert by_name["J0_C4D_H1_Carryover"]["gates"]["decorrelated_fano_scaling"] is True
    assert by_name["J0_C4D_H1_Carryover"]["gates"]["evoked_multiregion_propagation"] is False
    assert by_name["J4_Rho1_TrimPois_Inter075_k35"]["gates"]["evoked_multiregion_propagation"] is True
    assert by_name["J5_Rho1_TrimPois_Inter085_k40"]["gates"]["evoked_multiregion_propagation"] is True
    assert by_name["J5_Rho1_TrimPois_Inter085_k40"]["gates"]["decorrelated_fano_scaling"] is False
    for r in data["public_results"]:
        assert r["gates"]["within_region_invariance"] is True
        assert r["gates"]["zero_overflows_and_finite"] is True
        assert r["gates"]["8region_d5_compression"] is True
