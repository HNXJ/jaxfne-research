"""Tests for Round 4: Contest 3E, Dendritic Pharmacology v4 (10/10), and Contest 4D."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from jomission.integrated.contest3e_pharm_v5 import (
    CONTEST3E_PUBLIC_SEEDS,
    validate_c3e_seeds,
)
from jomission.integrated.dendritic_pharmacology_v4 import DENDRITIC_PHARM_V4_SEEDS
from jomission.integrated.fractal_contest4d import (
    CONTEST4D_PUBLIC_SEEDS,
    validate_contest4d_seeds,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_round4_seed_firewalls() -> None:
    assert all(s >= 11000 for s in CONTEST3E_PUBLIC_SEEDS)
    assert all(s >= 11100 for s in DENDRITIC_PHARM_V4_SEEDS)
    assert all(s >= 11200 for s in CONTEST4D_PUBLIC_SEEDS)

    with pytest.raises(RuntimeError, match="forbidden"):
        validate_c3e_seeds([10999])
    with pytest.raises(RuntimeError, match="forbidden"):
        validate_contest4d_seeds([11199])


def test_contest3e_receipt_10_of_10_public_and_honest_hidden_negative() -> None:
    path = REPO_ROOT / "results" / "integrated_city" / "jdna_contest3e_pharm_v5.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["schema"] == "jdna_contest3e_pharm_v5"
    assert data["empirical_omission_data_accessed"] is False
    assert data["top_public_candidate"] == "E5_MinPV_MaxEE"
    assert data["winner"] is None
    assert len(data["hidden_seeds_hash_derived"]) == 7
    assert all(11010 <= s <= 11099 for s in data["hidden_seeds_hash_derived"])

    pub_pass = {r["name"] for r in data["public_results"] if r["passed"]}
    assert "E4_LowPV_HighEE_HCN" in pub_pass
    assert "E5_MinPV_MaxEE" in pub_pass

    hid0 = data["hidden_results"][0]
    assert hid0["name"] == "E5_MinPV_MaxEE"
    assert hid0["gates"]["ketamine_inverted_u_rate"] is True
    assert hid0["gates"]["in_circuit_da_and_ne_inverted_u"] is True
    assert hid0["gates"]["serotonin_bidirectional_non_collapse"] is True
    assert hid0["gates"]["coadmin_interactions_live"] is True
    assert hid0["gates"]["physics_and_pk"] is True


def test_dendritic_pharmacology_v4_receipt_10_of_10_shunting() -> None:
    path = REPO_ROOT / "results" / "integrated_city" / "dendritic_pharmacology_v4.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["schema"] == "dendritic_pharmacology_v4"
    assert data["empirical_omission_data_accessed"] is False
    assert len(data["conditions"]) == 11
    assert data["all_passed"] is True
    assert all(data["checks"].values())
    assert data["max_kirchhoff_error_nA"] < 1e-12
    assert data["radial_meg_eeg_check"]["max_abs_meg_radial_T_per_Am"] < 1e-15
    assert (
        data["conditions"]["Propofol"]["dipole_power_Am2"]
        < data["conditions"]["Baseline"]["dipole_power_Am2"]
    )


def test_contest4d_receipt_honest_negative_and_evoked_diag() -> None:
    path = REPO_ROOT / "results" / "integrated_city" / "jdna_contest4d_fractal_brains_v4.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["schema"] == "jdna_contest4d_fractal_brains_v4"
    assert data["empirical_omission_data_accessed"] is False
    assert data["winner"] is None
    assert data["finalists_selected"] == []
    assert len(data["hidden_seeds_hash_derived"]) == 7
    assert all(11210 <= s <= 11299 for s in data["hidden_seeds_hash_derived"])

    by_name = {r["name"]: r for r in data["public_results"]}
    assert by_name["H1_InterEE_018_k2"]["n_gates_passed"] == 6
    assert by_name["H1_InterEE_018_k2"]["gates"]["decorrelated_fano_scaling"] is True
    assert by_name["H1_InterEE_018_k2"]["gates"]["evoked_multiregion_propagation"] is False
    for r in data["public_results"]:
        assert r["gates"]["within_region_invariance"] is True
        assert r["gates"]["zero_overflows_and_finite"] is True
        assert r["gates"]["8region_d5_compression"] is True
