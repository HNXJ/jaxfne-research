"""Tests for receptors_v2, Contest 3b, Contest 4, dendritic laminar circuit, and jaxfne 0.5.19 audit."""
from __future__ import annotations

import json
from pathlib import Path

import jax
import pytest

from jomission.integrated.contest3b_pharm_v2 import (
    CONTEST3B_PUBLIC_SEEDS,
    PharmContestV2Candidate,
    evaluate_pharm_v2_candidate,
)
from jomission.integrated.dendritic_laminar_circuit import run_dendritic_laminar_validation
from jomission.integrated.fractal_contest4 import (
    CONTEST4_PUBLIC_SEEDS,
    build_contest4_candidates,
    evaluate_contest4_candidate,
)
from jomission.integrated.pharmacology import ReceptorModulation
from jomission.integrated.receptors_v2 import (
    ExtendedReceptorModulation,
    ach_v2,
    ampakine_modulation,
    da_v2,
    endocannabinoid_cb1_modulation,
    gabab_baclofen_modulation,
    hcn_ih_blocker_modulation,
    ketamine_v2,
    norepinephrine_ne_modulation,
    propofol_v2,
    serotonin_5ht1a_modulation,
    serotonin_5ht2a_modulation,
    simulate_pkpd_bolus_infusion_trajectory,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

ALL_11_CONSTRUCTORS = [
    propofol_v2,
    ketamine_v2,
    ach_v2,
    da_v2,
    serotonin_5ht2a_modulation,
    serotonin_5ht1a_modulation,
    norepinephrine_ne_modulation,
    gabab_baclofen_modulation,
    ampakine_modulation,
    hcn_ih_blocker_modulation,
    endocannabinoid_cb1_modulation,
]


def test_all_11_receptors_zero_dose_identity() -> None:
    for fn in ALL_11_CONSTRUCTORS:
        mod0 = fn(0.0)
        assert isinstance(mod0, ExtendedReceptorModulation)
        assert mod0.max_abs_delta_from_identity() == 0.0, f"{fn.__name__}(0.0) violated identity"
        mod_neg = fn(-1.0)
        assert mod_neg.max_abs_delta_from_identity() == 0.0, f"{fn.__name__}(-1.0) violated identity"


def test_extended_receptor_compose_associative_and_base_roundtrip() -> None:
    a = propofol_v2(2.0)
    b = serotonin_5ht2a_modulation(0.7)
    c = norepinephrine_ne_modulation(0.4)
    left = a.compose(b).compose(c)
    right = a.compose(b.compose(c))
    dl, dr = left.to_dict(), right.to_dict()
    for k in dl:
        if k == "label":
            continue
        assert dl[k] == pytest.approx(dr[k], rel=1e-12, abs=1e-12)

    base = ReceptorModulation(
        g_gabaa_mult=1.3,
        tau_gabaa_mult=1.4,
        g_nmda_e_mult=0.9,
        g_nmda_pv_mult=0.6,
        vip_drive_add=0.12,
        label="roundtrip",
    )
    rt = ExtendedReceptorModulation.from_base(base).to_base()
    assert rt.to_dict() == base.to_dict()


def test_pkpd_bolus_infusion_mass_balance_float64() -> None:
    prev_x64 = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        traj = simulate_pkpd_bolus_infusion_trajectory(
            drug_fn=propofol_v2,
            dt_s=0.5,
            n_steps=100,
            bolus_mass=10.0,
            infusion_steps=30,
            infusion_rate=2.0,
        )
    finally:
        jax.config.update("jax_enable_x64", prev_x64)
    assert traj["relative_mass_balance_error"] < 1e-13
    assert traj["peak_c_effect"] > 0.0
    assert traj["n_steps"] == 100


def test_seed_firewalls_forbid_prior_ranges() -> None:
    assert all(s >= 10000 for s in CONTEST3B_PUBLIC_SEEDS)
    assert all(s >= 10000 for s in CONTEST4_PUBLIC_SEEDS)

    dummy_c3b = PharmContestV2Candidate(name="dummy", parent="root", notes="", genome={"w_pve": 0.4})
    with pytest.raises(RuntimeError, match="forbidden"):
        evaluate_pharm_v2_candidate(dummy_c3b, [2026])
    with pytest.raises(RuntimeError, match="forbidden"):
        evaluate_pharm_v2_candidate(dummy_c3b, [9501])

    dummy_c4 = build_contest4_candidates()[0]
    with pytest.raises(RuntimeError, match="forbidden"):
        evaluate_contest4_candidate(dummy_c4, [1377])
    with pytest.raises(RuntimeError, match="forbidden"):
        evaluate_contest4_candidate(dummy_c4, [9701])


def test_dendritic_laminar_circuit_invariants() -> None:
    res = run_dendritic_laminar_validation(seeds=[10351, 10352])
    assert res["all_passed"] is True
    assert res["max_kirchhoff_error_nA"] < 1e-12
    assert res["radial_meg_eeg_check"]["max_abs_meg_radial_T_per_Am"] < 1e-15
    assert res["checks"]["c2s_float32_all_finite"] is True
    assert res["weak_beside_strong_float32_test"]["passed"] is True
    assert res["checks"]["som_suppresses_apical_vd"] is True
    assert res["checks"]["som_suppresses_dipole_power"] is True
    assert res["checks"]["ht2a_boosts_apical_vd"] is True
    assert res["checks"]["ht2a_boosts_dipole_power"] is True


def test_contest3b_receipt_schema_and_winner() -> None:
    path = REPO_ROOT / "results" / "integrated_city" / "jdna_contest3b_pharm_v2.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["schema"] == "jdna_contest3b_pharm_v2"
    assert data["empirical_omission_data_accessed"] is False
    assert data["winner"] == "P5_Compact_HighEE"
    assert len(data["hidden_seeds_hash_derived"]) == 7
    assert all(10210 <= s <= 10299 for s in data["hidden_seeds_hash_derived"])
    hid0 = data["hidden_results"][0]
    assert hid0["passed"] is True
    assert all(hid0["gates"].values())
    assert hid0["delta_e_ket_sub_hz"] > hid0["delta_e_ket_anes_hz"] + 0.5


def test_contest4_receipt_preserves_honest_negative() -> None:
    path = REPO_ROOT / "results" / "integrated_city" / "jdna_contest4_fractal_brains_v1.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["schema"] == "jdna_contest4_fractal_brains_v1"
    assert data["empirical_omission_data_accessed"] is False
    assert data["winner"] is None
    assert len(data["hidden_seeds_hash_derived"]) == 7
    assert all(10310 <= s <= 10399 for s in data["hidden_seeds_hash_derived"])
    # Verify Gate 5 was not relaxed
    for rec in data["public_results"]:
        assert rec["gates"]["decorrelated_fano_scaling"] is False


def test_jaxfne_0519_release_audit_receipt() -> None:
    path = REPO_ROOT / "results" / "jaxfne_0519_release_audit.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["schema"] == "jaxfne_0519_release_audit_v1"
    assert data["imported_jaxfne_version"] == "0.5.19"
    assert data["empirical_omission_data_accessed"] is False
    assert data["exposure_scan"]["historical_receipts_exposed"] is False
    # Each stored verdict must follow from its stored measurements, whichever way it went.
    c2s = data["live_checks"]["cross_to_self_power_ratio_float32_weak_beside_strong"]
    fractal = data["live_checks"]["fractal_jdna_smoke"]
    c2s_ok = (
        c2s["all_finite"] and c2s["strong_layer_equals_plus1"] and c2s["weak_antiphase_layer_equals_minus1"]
    )
    fractal_ok = fractal["overflow_spikes"] == 0 and fractal["overflow_range"] == 0
    stored = (c2s["pass"], fractal["pass"])
    assert stored == (c2s_ok, fractal_ok)
    exposed = data["exposure_scan"]["historical_receipts_exposed"]
    assert data["overall_pass"] is (c2s_ok and fractal_ok and not exposed)
