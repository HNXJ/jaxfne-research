"""Analytical tests for SPEC_P9 E0-C1..E0-C3 (spatial coherence, radius reconciliation, K_eph audit)."""
from __future__ import annotations

import math

import numpy as np
from scipy import integrate

from jomission.laminar import eph1
from jomission.laminar.eph1_sheet_e0 import (
    DEFAULT_N5000_SIZES,
    compute_e0_report,
    disc_field_operator_at_radius,
    point_dipole_field_kernel_mm,
    sheet_field_operator,
    slab_mean_E_axis_sheet,
    spatial_coherence_field_integrals,
)


def test_sheet_limit_matches_large_radius_disc_and_quadrature() -> None:
    """Closed-form infinite sheet slab average matches R=1e9 um disc and numerical quadrature."""
    r_ref = eph1.radius_um(1400, "S")
    z0 = eph1.z_soma_um("S") + eph1.PLANES_UM[2]
    for mod in eph1.MODULES:
        a_um, b_um = eph1.slab_um(mod)
        exact_sheet = slab_mean_E_axis_sheet(z0, r_ref, a_um, b_um, q_pA=1.0)

        r_big = 1e9
        q_big = (r_big / r_ref) ** 2
        disc_big = eph1.slab_mean_E_axis(z0, r_big, a_um, b_um, q_pA=q_big)
        assert math.isclose(exact_sheet, disc_big, rel_tol=5e-6, abs_tol=1e-12)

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


def test_point_dipole_integral_matches_eph1_and_hankel_limits() -> None:
    """Verify point-dipole k_E(r) against eph1, Hankel coherent/short limits, and 2D polar quadrature."""
    # 1. Coherent integral 2 pi int_0^R r k_E(r) dr must match dipolar eph1 disc field
    r_col_mm = eph1.radius_um(1800 + 225 + 225, "M") * 1e-3
    res_col = spatial_coherence_field_integrals("M", "M", "ampa", r_max_mm=r_col_mm, r_excl_mm=1e-5, xi_values_mm=(0.05, 5.0))
    e_disc = eph1.field_operator(DEFAULT_N5000_SIZES)
    w_ampa = np.asarray(eph1.RECEPTOR_PLANES["ampa"], dtype=np.float64)
    dip_m = float(np.dot(e_disc[1, 4:8], w_ampa))
    # eph1 disc_phi_V uses s = 1 / (pi R^2); A_coh is per unit areal density, so multiply by 1/(pi R_col^2)
    assert math.isclose(res_col["A_coh"] / (math.pi * r_col_mm * r_col_mm), dip_m, rel_tol=1e-3)

    # 2. Hankel I_corr(xi) matches coherent limit |A_coh|^2 for large xi and 2 pi xi^2 P_ind for tiny xi
    res_lim = spatial_coherence_field_integrals(
        "D", "D", "ampa", r_max_mm=2.0, r_excl_mm=0.05, xi_values_mm=(0.005, 20.0)
    )
    assert math.isclose(res_lim["I_corr_by_xi_mm"]["0.005"], 2.0 * math.pi * (0.005 ** 2) * res_lim["P_ind"], rel_tol=2e-2)
    assert math.isclose(res_lim["I_corr_by_xi_mm"]["20.000"], res_lim["S_coh"], rel_tol=1e-2)

    # 3. Direct 2D polar double integral on small annulus matches Hankel I_corr(xi=0.20)
    r1_a, r1_b = 0.05, 0.35
    xi = 0.20
    res_small = spatial_coherence_field_integrals("D", "D", "ampa", r_max_mm=r1_b, r_excl_mm=r1_a, xi_values_mm=(xi,))
    rg, wg = np.polynomial.legendre.leggauss(24)
    thg, thw = np.polynomial.legendre.leggauss(24)
    r_nodes = 0.5 * (r1_a + r1_b) + 0.5 * (r1_b - r1_a) * rg
    r_weights = 0.5 * (r1_b - r1_a) * wg
    th_nodes = 0.5 * (2.0 * math.pi) * (thg + 1.0)
    th_weights = 0.5 * (2.0 * math.pi) * thw
    k_nodes = point_dipole_field_kernel_mm(r_nodes, "D", "D", "ampa")
    cos_dth = np.cos(th_nodes)
    # By rotational symmetry, integrate over r1, r2, and relative angle dtheta
    r1_grid, r2_grid = np.meshgrid(r_nodes, r_nodes, indexing="ij")
    k1_grid, k2_grid = np.meshgrid(k_nodes, k_nodes, indexing="ij")
    w_r = np.outer(r_weights * r_nodes, r_weights * r_nodes)
    # Sum over dtheta
    dr2 = r1_grid[:, :, None] ** 2 + r2_grid[:, :, None] ** 2 - 2.0 * r1_grid[:, :, None] * r2_grid[:, :, None] * cos_dth[None, None, :]
    g_theta = np.sum(np.exp(-dr2 / (2.0 * xi * xi)) * th_weights[None, None, :], axis=2)
    direct_2d = float(2.0 * math.pi * np.sum(w_r * k1_grid * k2_grid * g_theta))
    assert math.isclose(res_small["I_corr_by_xi_mm"]["0.200"], direct_2d, rel_tol=1e-3)


def test_e0_c1_c2_c3_report_invariants_and_electrotonic_bounds() -> None:
    """Verify E0-C1 ordering (ind < finite-xi < coh), E0-C2 radii, and E0-C3 alpha_20 disposition."""
    report = compute_e0_report(DEFAULT_N5000_SIZES)
    assert report["alpha_20_physiological_equivalence"] is False

    c2 = report["e0_c2_radius_reconciliation"]
    assert math.isclose(c2["R_lansa_simulated_um"], 800.0)
    assert 85.0 < c2["R_eph1_density_matched_um"]["S"] < 95.0
    assert c2["area_dilution_factor_lansa_over_eph1"] > 75.0

    for mod in eph1.MODULES:
        coh = report["e0_c1_coherence_amplification"][mod]
        # Independent < finite-xi < coherent amplification ordering
        assert coh["ind_rms_amp_from_89um"] < coh["xi_0p20mm_rms_amp_from_89um_by_c0"]["0.01"] < coh["coh_rms_amp_from_89um"]
        assert coh["ind_rms_amp_from_800um"] < coh["coh_rms_amp_from_800um"]
        # Independent sources converge rapidly (a few-fold from 89 um, ~1.0x from 800 um)
        assert 1.0 <= coh["ind_rms_amp_from_89um"] < 4.0
        assert 1.0 <= coh["ind_rms_amp_from_800um"] < 1.05

        cal = report["e0_c3_alpha_calibration_by_layer"][mod]
        assert 0.0 < cal["dV_rms_sheet_coherent_mV"] < 1.0
        assert 0.1 < report["electrotonic_audit"]["K_eph_over_lambda"][mod] < 0.6

    # Sheet operator matches asymptotic large-radius disc operator elementwise
    e_sheet = sheet_field_operator(DEFAULT_N5000_SIZES)
    e_huge = disc_field_operator_at_radius(DEFAULT_N5000_SIZES, patch_radius_um=1e9)
    assert np.allclose(e_sheet, e_huge, rtol=5e-6, atol=1e-9)
