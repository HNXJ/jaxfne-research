"""Analytical tests for SPEC_P9 E0 finite-disc vs infinite-sheet geometry and K_eph audit."""
from __future__ import annotations

import math

import numpy as np
from scipy import integrate

from jomission.laminar import eph1
from jomission.laminar.eph1_sheet_e0 import (
    DEFAULT_N5000_SIZES,
    compute_e0_report,
    disc_field_operator_at_radius,
    sheet_field_operator,
    slab_mean_E_axis_sheet,
)


def test_sheet_limit_matches_large_radius_disc_and_quadrature() -> None:
    """Closed-form infinite sheet slab average matches R=1e6 um disc and numerical quadrature."""
    r_ref = eph1.radius_um(1400, "S")
    z0 = eph1.z_soma_um("S") + eph1.PLANES_UM[2]
    for mod in eph1.MODULES:
        a_um, b_um = eph1.slab_um(mod)
        exact_sheet = slab_mean_E_axis_sheet(z0, r_ref, a_um, b_um, q_pA=1.0)

        r_big = 1e9  # asymptotic infinite-sheet limit
        q_big = (r_big / r_ref) ** 2
        disc_big = eph1.slab_mean_E_axis(z0, r_big, a_um, b_um, q_pA=q_big)
        assert math.isclose(exact_sheet, disc_big, rel_tol=5e-6, abs_tol=1e-12)

        # Direct numerical integration of E_axis(z) at finite r_quad = 1e6 um matches slab_mean_E_axis
        r_quad = 1e6
        q_quad = (r_quad / r_ref) ** 2
        disc_quad = eph1.slab_mean_E_axis(z0, r_quad, a_um, b_um, q_pA=q_quad)
        r_m = r_quad * 1e-6
        s = q_quad * 1e-12 / (math.pi * r_m * r_m)
        z0_m = z0 * 1e-6

        def _e_axis(z_m: float) -> float:
            d = z_m - z0_m
            sgn = 1.0 if d > 0.0 else (-1.0 if d < 0.0 else 0.0)
            return (s / (2.0 * eph1.SIGMA_S_PER_M)) * (d / math.sqrt(r_m * r_m + d * d) - sgn)

        a_m, b_m = a_um * 1e-6, b_um * 1e-6
        pts = [z0_m] if a_m < z0_m < b_m else []
        integral, _ = integrate.quad(_e_axis, a_m, b_m, points=pts, epsabs=1e-12, epsrel=1e-9)
        quad_mean = integral / (b_m - a_m)
        assert math.isclose(disc_quad, quad_mean, rel_tol=1e-8, abs_tol=1e-12)


def test_patch_radius_convergence_monotonic_and_sheet_ratio_above_one() -> None:
    """Dipolar sheet field exceeds finite N=5000 column disc field and converges monotonically with R."""
    report = compute_e0_report(DEFAULT_N5000_SIZES)
    ratios = report["same_layer_sheet_to_disc_ratios"]
    for rec in eph1.RECEPTOR_PLANES:
        for mod in eph1.MODULES:
            assert ratios[rec][mod] > 1.0

    # AMPA same-layer fraction of sheet limit increases monotonically with patch radius
    conv = report["patch_radius_convergence"]
    for mod in eph1.MODULES:
        fracs = [row["ampa_same_layer_frac_of_sheet"][mod] for row in conv]
        assert all(fracs[i] < fracs[i + 1] for i in range(len(fracs) - 1))
        assert fracs[-1] > 0.90

    # Sheet operator matches asymptotic large-radius disc operator elementwise
    e_sheet = sheet_field_operator(DEFAULT_N5000_SIZES)
    e_huge = disc_field_operator_at_radius(DEFAULT_N5000_SIZES, patch_radius_um=1e9)
    # Subtract per-module additive constant (cancels in any Kirchhoff-closed dipole)
    for k in range(3):
        for m in range(3):
            b_s = e_sheet[k, m * 4 : (m + 1) * 4]
            b_h = e_huge[k, m * 4 : (m + 1) * 4]
            assert np.allclose(b_s, b_h, rtol=1e-5, atol=1e-9)


def test_electrotonic_and_p7_admissibility_bounds() -> None:
    """K_eph,E = 0.12 mm sits well below passive Rall lambda and keeps sheet-scaled dV_rms < 1 mV."""
    report = compute_e0_report(DEFAULT_N5000_SIZES)
    elec = report["electrotonic_audit"]
    for mod in eph1.MODULES:
        assert 0.1 < elec["K_eph_over_lambda"][mod] < 0.6
        adm = report["p7_physiological_admissibility"][mod]
        assert 0.0 < adm["dV_rms_col_mV"] < 0.1
        assert 0.0 < adm["dV_rms_sheet_est_mV"] < 1.0
