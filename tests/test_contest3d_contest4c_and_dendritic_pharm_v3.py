"""Tests for Round 3: receptors_v3 (14 receptors), Contest 3D, Contest 4C, and dendritic v3."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from jomission.integrated.contest3d_pharm_v4 import (
    CONTEST3D_PUBLIC_SEEDS,
    validate_c3d_seeds,
)
from jomission.integrated.dendritic_pharmacology_v3 import DENDRITIC_PHARM_V3_SEEDS
from jomission.integrated.fractal_contest4c import (
    CONTEST4C_PUBLIC_SEEDS,
    validate_contest4c_seeds,
)
from jomission.integrated.receptors_v3 import (
    ALL_RECEPTOR_CONSTRUCTORS_V3,
    endocannabinoid_cb1_v3,
    norepinephrine_ne_v3,
    verify_all_14_zero_dose_identity,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_receptors_v3_14_zero_dose_and_fixes() -> None:
    assert len(ALL_RECEPTOR_CONSTRUCTORS_V3) == 14
    z = verify_all_14_zero_dose_identity()
    assert z["all_exact_zero"] is True
    assert all(v == 0.0 for v in z["deltas"].values())

    # NE v3 bell-shaped alpha2A SNR/FF peak near 0.45 > excess 2.0
    ne_opt = norepinephrine_ne_v3(0.45)
    ne_exc = norepinephrine_ne_v3(2.0)
    assert ne_opt.ne_snr_gain_mult > ne_exc.ne_snr_gain_mult
    assert ne_opt.g_ff_l4_mult > ne_exc.g_ff_l4_mult
    assert ne_exc.ne_stress_noise_mult > ne_opt.ne_stress_noise_mult

    # CB1 v3 decoupled DSI: no double-suppression on g_gabaa_mult
    cb1 = endocannabinoid_cb1_v3(0.8)
    assert cb1.g_gabaa_mult == 1.0
    assert cb1.cb1_pre_inh_mult < 1.0


def test_round3_seed_firewalls() -> None:
    assert all(s >= 10700 for s in CONTEST4C_PUBLIC_SEEDS)
    assert all(s >= 10800 for s in CONTEST3D_PUBLIC_SEEDS)
    assert all(s >= 10900 for s in DENDRITIC_PHARM_V3_SEEDS)

    with pytest.raises(RuntimeError, match="forbidden"):
        validate_contest4c_seeds([10699])
    with pytest.raises(RuntimeError, match="forbidden"):
        validate_c3d_seeds([10799])


def test_contest4c_receipt_winner_and_evoked_negative() -> None:
    path = REPO_ROOT / "results" / "integrated_city" / "jdna_contest4c_fractal_brains_v3.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["schema"] == "jdna_contest4c_fractal_brains_v3"
    assert data["empirical_omission_data_accessed"] is False
    assert data["winner"] == "G4_Compact_HighPV_LowEE"
    assert len(data["hidden_seeds_hash_derived"]) == 7
    assert all(10710 <= s <= 10799 for s in data["hidden_seeds_hash_derived"])
    assert data["hidden_results"][0]["passed"] is True
    assert all(data["hidden_results"][0]["gates"].values())
    assert data["evoked_multiregion_propagation_diag"]["zero_overflows"] is True
    assert data["evoked_multiregion_propagation_diag"]["all_finite"] is True


def test_contest3d_receipt_honest_negative_and_ne_cb1_fixes() -> None:
    path = REPO_ROOT / "results" / "integrated_city" / "jdna_contest3d_pharm_v4.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["schema"] == "jdna_contest3d_pharm_v4"
    assert data["empirical_omission_data_accessed"] is False
    assert data["winner"] is None
    assert data["top_public_candidate"] is None
    assert len(data["hidden_seeds_hash_derived"]) == 7
    assert all(10810 <= s <= 10899 for s in data["hidden_seeds_hash_derived"])
    for rec in data["public_results"]:
        assert rec["gates"]["in_circuit_da_and_ne_inverted_u"] is True
        assert rec["gates"]["ketamine_inverted_u_gamma_strict"] is True
        assert rec["gates"]["serotonin_bidirectional_non_collapse"] is True
        assert rec["gates"]["coadmin_interactions_live"] is True
        assert rec["gates"]["physics_and_pk"] is True


def test_dendritic_pharmacology_v3_receipt_physiological_noncollinear() -> None:
    path = REPO_ROOT / "results" / "integrated_city" / "dendritic_pharmacology_v3.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["schema"] == "dendritic_pharmacology_v3"
    assert data["empirical_omission_data_accessed"] is False
    assert len(data["conditions"]) == 11
    assert data["all_passed"] is False  # honest propofol dipole-power miss preserved
    assert data["checks"]["physiological_baseline_rates"] is True
    assert data["checks"]["non_collinear_m_across_contacts"] is True
    assert data["checks"]["kirchhoff_conservation_lt_1e12"] is True
    assert data["checks"]["sarvas_radial_meg_null_lt_1e15"] is True
    assert data["checks"]["c2s_full_csd_float32_all_finite"] is True
    assert data["checks"]["5ht2a_boosts_apical_vd"] is True
    assert data["checks"]["5ht2a_boosts_dipole_power"] is True
    assert data["checks"]["5ht1a_suppresses_soma_no_collapse"] is True
