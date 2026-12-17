"""SPEC_P9 E0 analytical pre-E1 checks: spatial coherence, column-vs-sheet geometry, and K_eph audit.

Pure analytical module (zero simulation, zero circuit tuning). Resolves E0-C1..E0-C3:
1. E0-C1 (Spatial coherence): Evaluates exact field-power convergence over r in [r_excl, R]
   for independent sources (int r k_E(r)^2 dr), finite correlation length xi > 0 via 2D Hankel
   Plancherel integral (xi^2 int kappa |k_hat(kappa; R)|^2 exp(-0.5 kappa^2 xi^2) dkappa),
   and perfectly coherent sources (|int r k_E(r) dr|^2).
2. E0-C2 (Radius reconciliation): Explicitly separates EPH-1's density-matched column radius
   R_eph1 = 89.21 um (N=5,000 at n_A = 200,000 mm^-2) from LANSA's simulated column radius
   R_lansa = 800 um (N=5,000 at n_sim = 2,486.8 mm^-2), and reports sheet amplification from
   both reference radii alongside P10's r_excl = 0.030 mm.
3. E0-C3 (Coupling calibration): Maps layer- and coherence-dependent E_rms and dV_rms to
   effective alpha_eph without equating alpha_eph = 20 to physiological calibration.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import special

from jomission.laminar import eph1

# Standard Chen 2023 / T8 N=5,000 column sizes (S/M/D = 0.28 / 0.45 / 0.27)
DEFAULT_N5000_SIZES: dict[str, dict[str, int]] = {
    "S": {"E": 1120, "PV": 140, "SOM": 140},
    "M": {"E": 1800, "PV": 225, "SOM": 225},
    "D": {"E": 1080, "PV": 135, "SOM": 135},
}

BASELINE_D_UM: dict[str, float] = {"S": 2.0, "M": 1.5, "D": 3.2}
P7_E_RMS_MV_PER_MM: dict[str, float] = {"S": 0.049, "M": 0.016, "D": 0.186}
R_LANSA_MM: float = 0.80
R_EXCL_MM: float = 0.030


def slab_mean_E_axis_sheet(
    z_disc_um: float,
    radius_ref_um: float,
    a_um: float,
    b_um: float,
    q_pA: float = 1.0,
) -> float:
    """Exact R -> inf limit of eph1.slab_mean_E_axis at fixed areal density s = q_pA / (pi R_ref^2)."""
    if b_um <= a_um:
        raise ValueError(f"Expected a_um < b_um, got ({a_um}, {b_um})")
    if radius_ref_um <= 0.0:
        raise ValueError(f"radius_ref_um must be > 0, got {radius_ref_um}")
    r_ref_m = float(radius_ref_um) * 1e-6
    s_a_per_m2 = float(q_pA) * 1e-12 / (math.pi * r_ref_m * r_ref_m)
    num = abs(float(a_um) - float(z_disc_um)) - abs(float(b_um) - float(z_disc_um))
    return float((s_a_per_m2 / (2.0 * eph1.SIGMA_S_PER_M)) * (num / float(b_um - a_um)))


def disc_field_operator_at_radius(
    sizes: dict[str, dict[str, int]],
    patch_radius_um: float | None = None,
) -> np.ndarray:
    """Compute e[k, ch] (mV/mm per unit column pA) at finite column R_m or constant-density patch_radius_um."""
    mods = tuple(sizes)
    e = np.zeros((len(mods), len(mods) * eph1.N_PLANES), dtype=np.float64)
    for c, (m, p) in enumerate(eph1.channels(mods)):
        z = eph1.z_soma_um(m) + eph1.PLANES_UM[eph1.PLANE_NAMES.index(p)]
        r_m = eph1.radius_um(sum(sizes[m].values()), m)
        if patch_radius_um is None:
            r_eval = r_m
            q_scale = 1.0
        else:
            r_eval = float(patch_radius_um)
            q_scale = (r_eval / r_m) ** 2
        for k, obs in enumerate(mods):
            e[k, c] = eph1.slab_mean_E_axis(z, r_eval, *eph1.slab_um(obs), q_pA=q_scale)
    return e


def sheet_field_operator(sizes: dict[str, dict[str, int]]) -> np.ndarray:
    """Exact R -> inf infinite cortical sheet limit of e[k, ch] at fixed column areal density."""
    mods = tuple(sizes)
    e = np.zeros((len(mods), len(mods) * eph1.N_PLANES), dtype=np.float64)
    for c, (m, p) in enumerate(eph1.channels(mods)):
        z = eph1.z_soma_um(m) + eph1.PLANES_UM[eph1.PLANE_NAMES.index(p)]
        r_m = eph1.radius_um(sum(sizes[m].values()), m)
        for k, obs in enumerate(mods):
            e[k, c] = slab_mean_E_axis_sheet(z, r_m, *eph1.slab_um(obs), q_pA=1.0)
    return e


def dipolar_field_strengths(e_op: np.ndarray, modules: tuple[str, ...] = eph1.MODULES) -> dict[str, np.ndarray]:
    """Contract e_op[obs, mod*4+plane] with Kirchhoff-closed RECEPTOR_PLANES weights."""
    n_mod = len(modules)
    out: dict[str, np.ndarray] = {}
    for rec, w in eph1.RECEPTOR_PLANES.items():
        w_vec = np.asarray(w, dtype=np.float64)
        mat = np.zeros((n_mod, n_mod), dtype=np.float64)
        for k in range(n_mod):
            for m in range(n_mod):
                block = e_op[k, m * eph1.N_PLANES : (m + 1) * eph1.N_PLANES]
                mat[k, m] = float(np.dot(block, w_vec))
        out[rec] = mat
    return out


def point_dipole_field_kernel_mm(
    r_mm: np.ndarray,
    obs_mod: str,
    src_mod: str,
    receptor: str = "ampa",
) -> np.ndarray:
    """Exact point-dipole slab-averaged axial field k_E(r) in (mV/mm) per pA at radial distance r_mm."""
    r_m = np.asarray(r_mm, dtype=np.float64) * 1e-3
    a_um, b_um = eph1.slab_um(obs_mod)
    a_m, b_m = a_um * 1e-6, b_um * 1e-6
    h_m = b_m - a_m
    z_src_base = eph1.z_soma_um(src_mod)
    w_vec = eph1.RECEPTOR_PLANES[receptor]
    acc = np.zeros_like(r_m, dtype=np.float64)
    for d_um, w in zip(eph1.PLANES_UM, w_vec):
        if w == 0.0:
            continue
        z0_m = (z_src_base + d_um) * 1e-6
        term = 1.0 / np.sqrt(r_m * r_m + (b_m - z0_m) ** 2) - 1.0 / np.sqrt(r_m * r_m + (a_m - z0_m) ** 2)
        acc += float(w) * term
    # 1 pA = 1e-12 A; V/m == mV/mm
    return acc * (1e-12 / (4.0 * math.pi * eph1.SIGMA_S_PER_M * h_m))


def _radial_gauss_grid(r_min_mm: float, r_max_mm: float, n_panels: int = 8, n_gl: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Composite log-spaced Gauss-Legendre radial grid on [r_min_mm, r_max_mm]."""
    if r_max_mm <= r_min_mm:
        raise ValueError(f"Expected r_max_mm > r_min_mm, got ({r_min_mm}, {r_max_mm})")
    edges = np.geomspace(max(r_min_mm, 1e-4), r_max_mm, n_panels + 1)
    if r_min_mm < 1e-4:
        edges = np.concatenate([[r_min_mm], edges])
    xg, wg = np.polynomial.legendre.leggauss(n_gl)
    rs, ws = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mid = 0.5 * (lo + hi)
        half = 0.5 * (hi - lo)
        rs.append(mid + half * xg)
        ws.append(half * wg)
    return np.concatenate(rs), np.concatenate(ws)


def spatial_coherence_field_integrals(
    obs_mod: str,
    src_mod: str,
    receptor: str = "ampa",
    *,
    r_max_mm: float = 20.0,
    r_excl_mm: float = R_EXCL_MM,
    xi_values_mm: tuple[float, ...] = (0.05, 0.10, 0.20, 0.50, 1.0, 2.0),
) -> dict[str, Any]:
    """Compute A_coh(R), P_ind(R), and finite-xi Hankel power I_corr(R; xi) on [r_excl_mm, r_max_mm].

    Units:
      - A_coh: (mV/mm) * mm^2 / pA   (coherent integral 2 pi int r k_E(r) dr)
      - P_ind: (mV/mm)^2 * mm^2 / pA^2 (independent integral 2 pi int r k_E(r)^2 dr)
      - I_corr(xi): (mV/mm)^2 * mm^4 / pA^2 (correlated double integral with exp(-dr^2 / 2 xi^2))
    """
    r_pts, r_wts = _radial_gauss_grid(r_excl_mm, r_max_mm, n_panels=12, n_gl=20)
    k_vals = point_dipole_field_kernel_mm(r_pts, obs_mod, src_mod, receptor)
    a_coh = float(2.0 * math.pi * np.sum(r_wts * r_pts * k_vals))
    p_ind = float(2.0 * math.pi * np.sum(r_wts * r_pts * (k_vals ** 2)))

    # 2D Hankel transform integral I_corr(xi) = xi^2 int_0^inf kappa |k_hat(kappa)|^2 exp(-0.5 kappa^2 xi^2) dkappa
    i_corr_by_xi: dict[str, float] = {}
    for xi in xi_values_mm:
        xi_f = float(xi)
        k_max = 10.0 / xi_f
        k_pts, k_wts = _radial_gauss_grid(0.0, k_max, n_panels=10, n_gl=20)
        # k_hat(kappa) = 2 pi sum_r w_r r k_E(r) J0(kappa r)
        j0_mat = special.j0(np.outer(k_pts, r_pts))
        k_hat = 2.0 * math.pi * (j0_mat @ (r_wts * r_pts * k_vals))
        integrand = (xi_f ** 2) * k_pts * (k_hat ** 2) * np.exp(-0.5 * (k_pts * xi_f) ** 2)
        i_corr_by_xi[f"{xi_f:.3f}"] = float(np.sum(k_wts * integrand))

    return {
        "r_excl_mm": float(r_excl_mm),
        "r_max_mm": float(r_max_mm),
        "A_coh": a_coh,
        "S_coh": a_coh * a_coh,
        "P_ind": p_ind,
        "I_corr_by_xi_mm": i_corr_by_xi,
    }


def compute_e0_report(
    sizes: dict[str, dict[str, int]] = DEFAULT_N5000_SIZES,
    radii_mm: tuple[float, ...] = (0.08920620580763855, 0.20, 0.40, 0.80, 1.60, 3.20, 6.40, 12.80, 25.0),
    rm_ohm_cm2: float = 20_000.0,
    ri_ohm_cm: float = 150.0,
) -> dict[str, Any]:
    """Compute complete SPEC_P9 E0 report resolving E0-C1 (coherence), E0-C2 (radii), and E0-C3 (alpha_eph)."""
    mods = tuple(sizes)
    r_m_um = {m: eph1.radius_um(sum(sizes[m].values()), m) for m in mods}
    r_eph1_mm = float(r_m_um["S"] * 1e-3)
    n_tot_5k = sum(sum(sizes[m].values()) for m in mods)
    n_areal_eph1 = float(eph1.N_AREAL_PER_MM2)
    n_areal_lansa_sim = float(n_tot_5k) / (math.pi * R_LANSA_MM * R_LANSA_MM)

    e_disc = eph1.field_operator(sizes)
    e_sheet = sheet_field_operator(sizes)
    dip_disc = dipolar_field_strengths(e_disc, mods)
    dip_sheet = dipolar_field_strengths(e_sheet, mods)
    same_layer_coh_ratios = {
        rec: {m: float(dip_sheet[rec][i, i] / dip_disc[rec][i, i]) for i, m in enumerate(mods)}
        for rec in eph1.RECEPTOR_PLANES
    }

    # E0-C1 + E0-C2: coherence-resolved amplification from R0 = 89.21 um (eph1) and R0 = 800 um (LANSA)
    coherence_by_layer: dict[str, Any] = {}
    alpha_calibration_by_layer: dict[str, Any] = {}
    xi_grid = (0.05, 0.10, 0.20, 0.50, 1.0, 2.0)
    c0_grid = (0.0, 1e-3, 1e-2, 1e-1, 1.0)
    r_inf_mm = 25.0

    for m in mods:
        # Reference baselines at R0 = 89.21 um (r_excl=0.005 mm inside column) and R0 = 800 um (r_excl=0.030 mm)
        ref_eph1 = spatial_coherence_field_integrals(m, m, "ampa", r_max_mm=r_eph1_mm, r_excl_mm=0.005, xi_values_mm=xi_grid)
        ref_lansa = spatial_coherence_field_integrals(m, m, "ampa", r_max_mm=R_LANSA_MM, r_excl_mm=R_EXCL_MM, xi_values_mm=xi_grid)
        inf_col = spatial_coherence_field_integrals(m, m, "ampa", r_max_mm=r_inf_mm, r_excl_mm=0.005, xi_values_mm=xi_grid)
        inf_lansa = spatial_coherence_field_integrals(m, m, "ampa", r_max_mm=r_inf_mm, r_excl_mm=R_EXCL_MM, xi_values_mm=xi_grid)

        ind_amp_from_eph1 = math.sqrt(inf_col["P_ind"] / ref_eph1["P_ind"])
        ind_amp_from_lansa = math.sqrt(inf_lansa["P_ind"] / ref_lansa["P_ind"])
        coh_amp_from_eph1 = abs(inf_col["A_coh"]) / abs(ref_eph1["A_coh"])
        coh_amp_from_lansa = abs(inf_lansa["A_coh"]) / abs(ref_lansa["A_coh"])

        # Mixed covariance (xi = 0.20 mm LANSA sigma_xy) across c0
        n_eff_m = n_areal_eph1 * eph1.LAYER_FRACTION[m] * 0.80  # excitatory areal density
        s_ref_by_c0 = {}
        amp_from_eph1_xi020 = {}
        amp_from_lansa_xi020 = {}
        for c0 in c0_grid:
            p0_c = ((1.0 - c0) / n_eff_m) * ref_eph1["P_ind"] + c0 * ref_eph1["I_corr_by_xi_mm"]["0.200"]
            p1_c = ((1.0 - c0) / n_eff_m) * inf_col["P_ind"] + c0 * inf_col["I_corr_by_xi_mm"]["0.200"]
            amp_from_eph1_xi020[str(c0)] = math.sqrt(p1_c / p0_c)

            p0_l = ((1.0 - c0) / n_eff_m) * ref_lansa["P_ind"] + c0 * ref_lansa["I_corr_by_xi_mm"]["0.200"]
            p1_l = ((1.0 - c0) / n_eff_m) * inf_lansa["P_ind"] + c0 * inf_lansa["I_corr_by_xi_mm"]["0.200"]
            amp_from_lansa_xi020[str(c0)] = math.sqrt(p1_l / p0_l)
            s_ref_by_c0[str(c0)] = p1_c

        coherence_by_layer[m] = {
            "ind_rms_amp_from_89um": ind_amp_from_eph1,
            "ind_rms_amp_from_800um": ind_amp_from_lansa,
            "coh_rms_amp_from_89um": coh_amp_from_eph1,
            "coh_rms_amp_from_800um": coh_amp_from_lansa,
            "xi_0p20mm_rms_amp_from_89um_by_c0": amp_from_eph1_xi020,
            "xi_0p20mm_rms_amp_from_800um_by_c0": amp_from_lansa_xi020,
        }

        # E0-C3: layer-specific effective alpha_eph bracket across coherence regimes
        e_p7 = float(P7_E_RMS_MV_PER_MM[m])
        k_eph_e = float(eph1.K_EPH_MM["E"])
        alpha_calibration_by_layer[m] = {
            "E_rms_P7_mV_per_mm": e_p7,
            "dV_rms_P7_alpha1_mV": k_eph_e * e_p7,
            "alpha_eff_independent": ind_amp_from_eph1,
            "alpha_eff_xi0p20_c0_1e3": amp_from_eph1_xi020["0.001"],
            "alpha_eff_xi0p20_c0_1e2": amp_from_eph1_xi020["0.01"],
            "alpha_eff_coherent_sheet": same_layer_coh_ratios["ampa"][m],
            "E_rms_sheet_independent_mV_per_mm": e_p7 * ind_amp_from_eph1,
            "E_rms_sheet_xi0p20_c0_1e2_mV_per_mm": e_p7 * amp_from_eph1_xi020["0.01"],
            "E_rms_sheet_coherent_mV_per_mm": e_p7 * same_layer_coh_ratios["ampa"][m],
            "dV_rms_sheet_xi0p20_c0_1e2_mV": k_eph_e * e_p7 * amp_from_eph1_xi020["0.01"],
            "dV_rms_sheet_coherent_mV": k_eph_e * e_p7 * same_layer_coh_ratios["ampa"][m],
        }

    # Electrotonic audit
    lambda_mm = {
        m: float(math.sqrt(((d_um * 1e-4) * rm_ohm_cm2) / (4.0 * ri_ohm_cm)) * 10.0)
        for m, d_um in BASELINE_D_UM.items()
    }
    k_eph_e = float(eph1.K_EPH_MM["E"])
    k_over_lambda = {m: float(k_eph_e / lam) for m, lam in lambda_mm.items()}

    return {
        "schema": "jaxfne_research.spec_p9_e0_sheet_geometry.v2",
        "e0_c2_radius_reconciliation": {
            "R_eph1_density_matched_um": r_m_um,
            "R_lansa_simulated_um": R_LANSA_MM * 1e3,
            "r_excl_p10_um": R_EXCL_MM * 1e3,
            "n_areal_eph1_per_mm2": n_areal_eph1,
            "n_areal_lansa_sim_per_mm2": n_areal_lansa_sim,
            "area_dilution_factor_lansa_over_eph1": (R_LANSA_MM * 1e3 / r_m_um["S"]) ** 2,
        },
        "coherent_sheet_to_disc_ratios_r_excl_0": same_layer_coh_ratios,
        "e0_c1_coherence_amplification": coherence_by_layer,
        "e0_c3_alpha_calibration_by_layer": alpha_calibration_by_layer,
        "alpha_20_physiological_equivalence": False,
        "alpha_20_disposition": (
            "alpha_eph=20.0 is NOT a calibrated physiological constant: effective sheet amplification "
            "varies across layers (S != M != D) and spans ~1x (independent sources) to 9.5-28.7x "
            "(fully coherent AMPA sheet) depending on spatial correlation (xi, c0)."
        ),
        "electrotonic_audit": {
            "K_eph_E_mm": k_eph_e,
            "Rm_ohm_cm2": rm_ohm_cm2,
            "Ri_ohm_cm": ri_ohm_cm,
            "lambda_mm": lambda_mm,
            "K_eph_over_lambda": k_over_lambda,
        },
    }
