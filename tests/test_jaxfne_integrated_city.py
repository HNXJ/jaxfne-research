"""Unit & receipt verification tests for jaxfne-integrated city (Districts 0-2)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from jomission.integrated.core import (
    INTEGRATED_CITY_DEV_8,
    AugmentationConfig,
    build_tiled_head_forward,
    validate_integrated_city_seeds,
    verify_radial_meg_nullity_and_eeg_sensitivity,
)
from jomission.integrated.pharmacology import (
    ReceptorModulation,
    ach_modulation,
    da_modulation,
    ketamine_nmda_modulation,
    make_closed_pk_mass_balance_check,
    propofol_gabaa_modulation,
    verify_pk_mass_conservation,
)

ROOT = Path(__file__).resolve().parents[1]
RECEIPT = ROOT / "results" / "integrated_city" / "jaxfne_integrated_city_v1.json"


def test_seed_guard_refuses_retired_and_locked_seeds() -> None:
    validate_integrated_city_seeds(INTEGRATED_CITY_DEV_8)
    for bad in (1377, 2018, 2026, 2050, 3027, 4027, 7027, 7034):
        with pytest.raises(RuntimeError, match="forbidden"):
            validate_integrated_city_seeds([bad])


def test_pharmacology_zero_dose_identity_and_associativity() -> None:
    assert propofol_gabaa_modulation(0.0).max_abs_delta_from_identity() == 0.0
    assert ketamine_nmda_modulation(0.0).max_abs_delta_from_identity() == 0.0
    assert ach_modulation(0.0).max_abs_delta_from_identity() == 0.0
    assert da_modulation(0.0).max_abs_delta_from_identity() == 0.0

    # Ketamine preferential PV affinity at subanesthetic dose
    k_sub = ketamine_nmda_modulation(0.25)
    assert k_sub.g_nmda_pv_mult < k_sub.g_nmda_e_mult < 1.0

    # DA inverted-U: optimal level exceeds excess level on D1 NMDA boost
    assert da_modulation(0.5).g_da_d1_nmda_mult > da_modulation(2.0).g_da_d1_nmda_mult

    # Associative composition
    a = propofol_gabaa_modulation(1.5)
    b = ketamine_nmda_modulation(0.25)
    c = ach_modulation(0.5)
    ab_c = a.compose(b).compose(c)
    a_bc = a.compose(b.compose(c))
    assert ab_c.g_gabaa_mult == pytest.approx(a_bc.g_gabaa_mult)
    assert ab_c.g_nmda_pv_mult == pytest.approx(a_bc.g_nmda_pv_mult)
    assert ab_c.vip_drive_add == pytest.approx(a_bc.vip_drive_add)


def test_radial_meg_nullity_and_eeg_sensitivity() -> None:
    res = verify_radial_meg_nullity_and_eeg_sensitivity()
    assert res["radial_nullity_passed"] is True
    assert res["eeg_sensitivity_passed"] is True
    assert res["tangential_meg_sensitivity_passed"] is True
    assert res["max_abs_meg_radial_T_per_Am"] < 1e-15


def test_pk_mass_conservation() -> None:
    closed = make_closed_pk_mass_balance_check()
    assert closed["passed"] is True
    assert closed["relative_mass_balance_error"] < 1e-13
    opened = verify_pk_mass_conservation()
    assert opened["passed"] is True


def test_tiled_head_forward_shapes() -> None:
    aug = AugmentationConfig(n_columns=6, n_sensors=12)
    head = build_tiled_head_forward(aug)
    assert head["fwd_eeg"].W.shape == (12, 6)
    assert head["fwd_meg"].W.shape == (12, 6)


def test_integrated_city_v1_receipt_if_present() -> None:
    if not RECEIPT.exists():
        pytest.skip("Receipt not yet generated")
    r = json.loads(RECEIPT.read_text(encoding="utf-8"))
    assert r["schema"] == "jaxfne_integrated_city_v1"
    assert r["empirical_omission_data_accessed"] is False
    assert r["invariants"]["all_physics_pass"] is True
    assert r["invariants"]["all_zero_dose_exact"] is True
    assert r["invariants"]["kirchhoff_all_pass"] is True
    assert r["invariants"]["parseval_all_pass"] is True
