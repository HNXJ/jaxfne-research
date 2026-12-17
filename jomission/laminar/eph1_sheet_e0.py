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

import hashlib
import json
import math
import pathlib
from typing import Any

import numpy as np
from scipy import optimize, special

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
            "ind_power_amp_from_89um": ind_amp_from_eph1 ** 2,
            "ind_rms_amp_from_800um": ind_amp_from_lansa,
            "ind_power_amp_from_800um": ind_amp_from_lansa ** 2,
            "coh_rms_amp_from_89um": coh_amp_from_eph1,
            "coh_power_amp_from_89um": coh_amp_from_eph1 ** 2,
            "coh_rms_amp_from_800um": coh_amp_from_lansa,
            "coh_power_amp_from_800um": coh_amp_from_lansa ** 2,
            "xi_0p20mm_rms_amp_from_89um_by_c0": amp_from_eph1_xi020,
            "xi_0p20mm_power_amp_from_89um_by_c0": {k: v ** 2 for k, v in amp_from_eph1_xi020.items()},
            "xi_0p20mm_rms_amp_from_800um_by_c0": amp_from_lansa_xi020,
            "xi_0p20mm_power_amp_from_800um_by_c0": {k: v ** 2 for k, v in amp_from_lansa_xi020.items()},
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


def _amp_pair_from_ratio(power_ratio: float) -> dict[str, float]:
    """Return explicit power_amp and rms_amp = sqrt(power_amp) side-by-side."""
    p = float(max(power_ratio, 0.0))
    return {"rms_amp": float(math.sqrt(p)), "power_amp": p}


def audit_biological_density_consistency(
    p8_json_path: pathlib.Path | None = None,
) -> dict[str, Any]:
    """Verify biological-density compensation consistency across field, synaptic in-degree, and currents.

    Distinguishes LANSA's simulated areal density (N=5,000 on R=0.80 mm, n_sim=2,486.80 mm^-2) from
    EPH-1's density-matched column (N=5,000 at n_A=200,000 mm^-2, R_eph1=89.21 um) and guards against
    double-counting eta = n_A / n_sim = 80.425x on top of eph1.field_operator.
    """
    n_tot_5k = sum(sum(d.values()) for d in DEFAULT_N5000_SIZES.values())
    n_sim = float(n_tot_5k) / (math.pi * R_LANSA_MM * R_LANSA_MM)
    n_bio = float(eph1.N_AREAL_PER_MM2)
    eta = n_bio / n_sim

    regimes = {
        "fixed_kin_fixed_w": {
            "synaptic_in_degree_exp_eta": 0.0,
            "synaptic_weight_exp_eta": 0.0,
            "single_cell_mean_current_exp_eta": 0.0,
            "single_cell_var_current_exp_eta": 0.0,
            "ind_field_power_exp_eta": 1.0,
            "ind_field_rms_exp_eta": 0.5,
            "coh_field_power_exp_eta": 2.0,
            "coh_field_rms_exp_eta": 1.0,
            "rate_consistent_without_retuning": True,
            "notes": "P10 Exp B baseline: per-cell currents & rates invariant; only areal source count scales with eta.",
        },
        "prop_kin_fixed_w": {
            "synaptic_in_degree_exp_eta": 1.0,
            "synaptic_weight_exp_eta": 0.0,
            "single_cell_mean_current_exp_eta": 1.0,
            "single_cell_var_current_exp_eta": 1.0,
            "ind_field_power_exp_eta": 2.0,
            "ind_field_rms_exp_eta": 1.0,
            "coh_field_power_exp_eta": 3.0,
            "coh_field_rms_exp_eta": 1.5,
            "rate_consistent_without_retuning": False,
            "notes": "Unrescaled proportional k_in: mean synaptic drive scales as eta (~80x), saturating/diverging rates unless E/I retuned.",
        },
        "prop_kin_balanced_inv_sqrt": {
            "synaptic_in_degree_exp_eta": 1.0,
            "synaptic_weight_exp_eta": -0.5,
            "single_cell_mean_current_exp_eta": 0.5,
            "single_cell_var_current_exp_eta": 0.0,
            "ind_field_power_exp_eta": 1.0,
            "ind_field_rms_exp_eta": 0.5,
            "coh_field_power_exp_eta": 2.0,
            "coh_field_rms_exp_eta": 1.0,
            "rate_consistent_without_retuning": True,
            "notes": "Balanced E/I 1/sqrt(K) scaling: O(sqrt(eta)) mean terms cancel in E/I balance, leaving O(1) fluctuations per cell.",
        },
        "prop_kin_meanfield_inv": {
            "synaptic_in_degree_exp_eta": 1.0,
            "synaptic_weight_exp_eta": -1.0,
            "single_cell_mean_current_exp_eta": 0.0,
            "single_cell_var_current_exp_eta": -1.0,
            "ind_field_power_exp_eta": 0.0,
            "ind_field_rms_exp_eta": 0.0,
            "coh_field_power_exp_eta": 1.0,
            "coh_field_rms_exp_eta": 0.5,
            "rate_consistent_without_retuning": True,
            "notes": "Mean-field 1/K scaling: single-cell current variance shrinks as 1/eta, cancelling N~eta in independent field power.",
        },
    }

    p8_empirical_crosscheck: dict[str, Any] = {}
    if p8_json_path is not None and p8_json_path.exists():
        p8 = json.loads(p8_json_path.read_text(encoding="utf-8"))
        b3 = p8.get("block3_indegree_weight_sweep", {})
        for arm in ("mK1_base", "mK9_w_const", "mK9_w_invK", "mK9_w_invSqrtK"):
            if arm in b3:
                r_d = b3[arm].get("rates_hz", {})
                o1 = b3[arm].get("O1_LSA_excl0.030", {})
                p8_empirical_crosscheck[arm] = {
                    "total_edges": b3[arm].get("total_edges"),
                    "S_E_hz": r_d.get("S_E", {}).get("mean"),
                    "M_E_hz": r_d.get("M_E", {}).get("mean"),
                    "D_E_hz": r_d.get("D_E", {}).get("mean"),
                    "ssim_100": o1.get("ssim_100", {}).get("mean"),
                    "P_sup_ab": o1.get("P_sup_ab", {}).get("mean"),
                }

    return {
        "n_total_n5000": n_tot_5k,
        "R_lansa_mm": R_LANSA_MM,
        "R_eph1_S_um": eph1.radius_um(1400, "S"),
        "n_areal_bio_per_mm2": n_bio,
        "n_areal_lansa_sim_per_mm2": n_sim,
        "eta_bio_over_sim": eta,
        "eph1_density_already_biological": True,
        "apply_eta_multiplier_to_eph1": False,
        "double_counting_guard": (
            "eph1.field_operator(sizes) already packs N=5,000 neurons at biological density "
            "n_A=200,000 mm^-2 inside R_eph1=89.21 um. Multiplying eph1 by eta=80.425x would "
            "double-count biological density; only radial sheet extension R_eph1 -> inf at fixed n_A applies."
        ),
        "scaling_regimes": regimes,
        "p8_empirical_indegree_crosscheck": p8_empirical_crosscheck,
    }


def _fit_radial_decay(r_mm: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """Fit Gaussian c0*exp(-r^2/(2*xi^2)) and exponential c0*exp(-r/xi) models with LOO intervals."""
    def _gauss(r: np.ndarray, c0: float, xi: float) -> np.ndarray:
        return c0 * np.exp(-0.5 * (r / xi) ** 2)

    def _exp_fn(r: np.ndarray, c0: float, xi: float) -> np.ndarray:
        return c0 * np.exp(-r / xi)

    ss_tot = float(np.sum((y - np.mean(y)) ** 2))

    popt_g, pcov_g = optimize.curve_fit(_gauss, r_mm, y, p0=(float(y[0]), 0.40), bounds=([0.0, 0.02], [1.0, 5.0]))
    pred_g = _gauss(r_mm, *popt_g)
    r2_g = 1.0 - float(np.sum((y - pred_g) ** 2)) / max(ss_tot, 1e-30)
    rmse_g = float(np.sqrt(np.mean((y - pred_g) ** 2)))
    se_g = np.sqrt(np.diag(pcov_g))

    loo_c0, loo_xi = [], []
    for drop in range(r_mm.size):
        mask = np.arange(r_mm.size) != drop
        p_i, _ = optimize.curve_fit(
            _gauss, r_mm[mask], y[mask], p0=tuple(popt_g), bounds=([0.0, 0.02], [1.0, 5.0])
        )
        loo_c0.append(float(p_i[0]))
        loo_xi.append(float(p_i[1]))

    popt_e, pcov_e = optimize.curve_fit(_exp_fn, r_mm, y, p0=(float(y[0]), 0.40), bounds=([0.0, 0.02], [1.0, 5.0]))
    pred_e = _exp_fn(r_mm, *popt_e)
    r2_e = 1.0 - float(np.sum((y - pred_e) ** 2)) / max(ss_tot, 1e-30)
    rmse_e = float(np.sqrt(np.mean((y - pred_e) ** 2)))

    return {
        "gaussian": {
            "c0": float(popt_g[0]),
            "c0_se": float(se_g[0]),
            "c0_loo_min": float(min(loo_c0)),
            "c0_loo_max": float(max(loo_c0)),
            "xi_mm": float(popt_g[1]),
            "xi_se_mm": float(se_g[1]),
            "xi_loo_min_mm": float(min(loo_xi)),
            "xi_loo_max_mm": float(max(loo_xi)),
            "r2": float(r2_g),
            "rmse": rmse_g,
        },
        "exponential": {
            "c0": float(popt_e[0]),
            "xi_mm": float(popt_e[1]),
            "r2": float(r2_e),
            "rmse": rmse_e,
        },
    }


def estimate_empirical_spatial_covariance(
    p6_json_path: pathlib.Path,
    endog_json_path: pathlib.Path,
) -> dict[str, Any]:
    """Estimate (c0, xi) from frozen P6 radial_bins and endogenous_source_covariance_v1.json."""
    p6 = json.loads(p6_json_path.read_text(encoding="utf-8"))
    bins = p6["block4_spatial_scaling_and_covariance"]["radial_current_correlation"]["radial_bins"]
    r_mid = np.array([float(b["r_mid_mm"]) for b in bins], dtype=np.float64)
    p6_fits = {
        key: _fit_radial_decay(r_mid, np.array([float(b[key]) for b in bins], dtype=np.float64))
        for key in ("within_ab", "within_gm", "between_ab", "between_gm")
    }

    endog = json.loads(endog_json_path.read_text(encoding="utf-8"))
    endog_floor: dict[str, Any] = {}
    for arm_name in ("B0_baseline", "I1_recurrent", "EPH_I1_alpha1", "EPH_I1_alpha20"):
        arm = endog["arms"][arm_name]
        arm_out: dict[str, Any] = {}
        for cov_key in ("cov_total_currents", "cov_recurrent_currents"):
            cov = arm[cov_key]
            layer_out: dict[str, Any] = {}
            for m in eph1.MODULES:
                w = cov["within"][m]
                nw = cov["null_within"][m]
                layer_out[m] = {
                    "delta_rho_ab": float(w["rho_ab"] - nw["rho_ab"]),
                    "delta_rho_gm40": float(w["rho_gm40"] - nw["rho_gm40"]),
                }
            arm_out[cov_key] = layer_out
        endog_floor[arm_name] = arm_out

    # Extract conservative lower recurrent floor from B0_baseline cov_total_currents (median across layers)
    b0_tot = endog_floor["B0_baseline"]["cov_total_currents"]
    c0_low_ab = float(np.median([max(0.0, b0_tot[m]["delta_rho_ab"]) for m in eph1.MODULES]))
    c0_low_gm = float(np.median([max(0.0, b0_tot[m]["delta_rho_gm40"]) for m in eph1.MODULES]))

    # Compute exact Hankel sheet amplification (both RMS & power) under all calibrated regimes
    xi_gm = p6_fits["within_gm"]["gaussian"]["xi_mm"]
    xi_ab = p6_fits["within_ab"]["gaussian"]["xi_mm"]
    c0_gm = p6_fits["within_gm"]["gaussian"]["c0"]
    c0_ab = p6_fits["within_ab"]["gaussian"]["c0"]
    xi_grid = (0.20, xi_gm, xi_ab)

    r_eph1_mm = eph1.radius_um(1400, "S") * 1e-3
    r_inf_mm = 25.0
    amp_table: dict[str, Any] = {}
    for m in eph1.MODULES:
        ref_eph1 = spatial_coherence_field_integrals(m, m, "ampa", r_max_mm=r_eph1_mm, r_excl_mm=0.005, xi_values_mm=xi_grid)
        ref_lansa = spatial_coherence_field_integrals(m, m, "ampa", r_max_mm=R_LANSA_MM, r_excl_mm=R_EXCL_MM, xi_values_mm=xi_grid)
        inf_col = spatial_coherence_field_integrals(m, m, "ampa", r_max_mm=r_inf_mm, r_excl_mm=0.005, xi_values_mm=xi_grid)
        inf_lansa = spatial_coherence_field_integrals(m, m, "ampa", r_max_mm=r_inf_mm, r_excl_mm=R_EXCL_MM, xi_values_mm=xi_grid)
        n_eff_m = float(eph1.N_AREAL_PER_MM2) * eph1.LAYER_FRACTION[m] * 0.80

        def _pair(ref_d: dict[str, Any], inf_d: dict[str, Any], c0: float, xi_v: float | None) -> dict[str, float]:
            if c0 <= 0.0 or xi_v is None:
                return _amp_pair_from_ratio(inf_d["P_ind"] / ref_d["P_ind"])
            if c0 >= 1.0 and math.isinf(xi_v):
                return _amp_pair_from_ratio(inf_d["S_coh"] / ref_d["S_coh"])
            xk = f"{xi_v:.3f}"
            p0 = ((1.0 - c0) / n_eff_m) * ref_d["P_ind"] + c0 * ref_d["I_corr_by_xi_mm"][xk]
            p1 = ((1.0 - c0) / n_eff_m) * inf_d["P_ind"] + c0 * inf_d["I_corr_by_xi_mm"][xk]
            return _amp_pair_from_ratio(p1 / p0)

        amp_table[m] = {
            "from_89um": {
                "independent": _pair(ref_eph1, inf_col, 0.0, None),
                "finite_coherence_lower_endog_gm": _pair(ref_eph1, inf_col, c0_low_gm, 0.20),
                "finite_coherence_lower_endog_ab": _pair(ref_eph1, inf_col, c0_low_ab, 0.20),
                "finite_coherence_p6_gamma": _pair(ref_eph1, inf_col, c0_gm, xi_gm),
                "finite_coherence_p6_ab": _pair(ref_eph1, inf_col, c0_ab, xi_ab),
                "coherent_upper_bound": _pair(ref_eph1, inf_col, 1.0, float("inf")),
            },
            "from_800um": {
                "independent": _pair(ref_lansa, inf_lansa, 0.0, None),
                "finite_coherence_lower_endog_gm": _pair(ref_lansa, inf_lansa, c0_low_gm, 0.20),
                "finite_coherence_lower_endog_ab": _pair(ref_lansa, inf_lansa, c0_low_ab, 0.20),
                "finite_coherence_p6_gamma": _pair(ref_lansa, inf_lansa, c0_gm, xi_gm),
                "finite_coherence_p6_ab": _pair(ref_lansa, inf_lansa, c0_ab, xi_ab),
                "coherent_upper_bound": _pair(ref_lansa, inf_lansa, 1.0, float("inf")),
            },
        }

    return {
        "p6_radial_bins_count": len(bins),
        "p6_radial_fits": p6_fits,
        "p6_finite_n_caveat": (
            "P6 simulates N=5,000 on R=0.80 mm (n_sim=2,486.8 mm^-2) with sigma_xy=0.20 mm; "
            "at fixed k_in this increases pairwise shared-input overlap relative to n_A=200,000 mm^-2, "
            "so P6 (c0, xi) is an empirical finite-N upper estimate."
        ),
        "endogenous_covariance_null_subtracted": endog_floor,
        "calibrated_coherence_brackets": {
            "lower_endog_ab_c0": c0_low_ab,
            "lower_endog_gm_c0": c0_low_gm,
            "lower_xi_mm": 0.20,
            "p6_gamma_c0": c0_gm,
            "p6_gamma_xi_mm": xi_gm,
            "p6_ab_c0": c0_ab,
            "p6_ab_xi_mm": xi_ab,
        },
        "sheet_amplification_by_layer": amp_table,
    }


VALID_REF_REGIMES = (
    "independent",
    "finite_coherence_lower",
    "finite_coherence_p6_gamma",
    "finite_coherence_p6_ab",
    "coherent_upper_bound",
)


def build_reference_coupling_operator(
    sizes: dict[str, dict[str, int]],
    rows: list[dict[str, Any]],
    gL_nS: np.ndarray,
    *,
    regime: str,
    gamma_rms_by_layer: dict[str, float],
    k_mm: dict[str, float] | None = None,
    k_mm_lower: dict[str, float] | None = None,
    k_mm_upper: dict[str, float] | None = None,
    local_only: bool = False,
) -> dict[str, Any]:
    """Construct explicit factorized reference field-to-membrane coupling operator C_ref[j, m].

    C_ref[j, m] = gL_j * K_eph,c(j) * Gamma_k(j)(regime) * e_ref[k(j), m],
    keeping geometric field kernel e_ref (at R_eph1, n_A=200,000 mm^-2), coherence gain Gamma_k,
    and cellular susceptibility K_eph,c explicitly separated with uncertainty brackets.
    """
    if regime not in VALID_REF_REGIMES:
        raise ValueError(f"Unknown regime {regime!r}; expected one of {VALID_REF_REGIMES}")
    mods = tuple(sizes)
    e_ref = eph1.field_operator(sizes)
    k_nom = dict(eph1.K_EPH_MM if k_mm is None else k_mm)
    k_lo = dict({"E": 0.06, "PV": 0.0, "SOM": 0.0} if k_mm_lower is None else k_mm_lower)
    k_hi = dict({"E": 0.24, "PV": 0.03, "SOM": 0.03} if k_mm_upper is None else k_mm_upper)

    e_scaled = np.zeros_like(e_ref)
    for idx_m, m in enumerate(mods):
        e_scaled[idx_m, :] = float(gamma_rms_by_layer[m]) * e_ref[idx_m, :]

    c_nom = eph1.coupling_matrix(rows, gL_nS, e_scaled, mods, alpha=1.0, k_mm=k_nom, local_only=local_only)
    c_lo = eph1.coupling_matrix(rows, gL_nS, e_scaled, mods, alpha=1.0, k_mm=k_lo, local_only=local_only)
    c_hi = eph1.coupling_matrix(rows, gL_nS, e_scaled, mods, alpha=1.0, k_mm=k_hi, local_only=local_only)

    predicted_e_rms = {m: float(P7_E_RMS_MV_PER_MM[m] * gamma_rms_by_layer[m]) for m in mods}
    predicted_dv_nom = {m: float(k_nom["E"] * predicted_e_rms[m]) for m in mods}
    predicted_dv_lo = {m: float(k_lo["E"] * predicted_e_rms[m]) for m in mods}
    predicted_dv_hi = {m: float(k_hi["E"] * predicted_e_rms[m]) for m in mods}

    return {
        "regime": regime,
        "R_ref_um": {m: eph1.radius_um(sum(sizes[m].values()), m) for m in mods},
        "density_already_biological": True,
        "apply_eta_density_multiplier": False,
        "alpha_1_equals_physiological": False,
        "alpha_20_equals_physiological": False,
        "gamma_rms_by_layer": {m: float(gamma_rms_by_layer[m]) for m in mods},
        "gamma_power_by_layer": {m: float(gamma_rms_by_layer[m]) ** 2 for m in mods},
        "k_eph_mm_nominal": k_nom,
        "k_eph_mm_uncertainty_bracket": {"lower": k_lo, "upper": k_hi},
        "e_ref": e_ref,
        "e_scaled": e_scaled,
        "C_ref": c_nom,
        "C_ref_lower": c_lo,
        "C_ref_upper": c_hi,
        "predicted_E_rms_mV_per_mm": predicted_e_rms,
        "predicted_dV_rms_nominal_mV": predicted_dv_nom,
        "predicted_dV_rms_bracket_mV": {"lower": predicted_dv_lo, "upper": predicted_dv_hi},
    }


def compute_pre_e1_closure_report(
    repo_root: pathlib.Path,
    spec_e1_path: pathlib.Path | None = None,
) -> dict[str, Any]:
    """Assemble full Pre-E1 physical calibration, empirical covariance, and reference operator receipt."""
    p6_path = repo_root / "results" / "lansa_divergence" / "lansa_p6_exact_spatial_and_ablation_v1.json"
    p8_path = repo_root / "results" / "lansa_divergence" / "lansa_p8_scientific_closure_v1.json"
    endog_path = repo_root / "results" / "lansa_divergence" / "endogenous_source_covariance_v1.json"

    density_audit = audit_biological_density_consistency(p8_path)
    cov_est = estimate_empirical_spatial_covariance(p6_path, endog_path)

    # Synthetic row list matching DEFAULT_N5000_SIZES to evaluate C_ref operator norms & Kirchhoff closure
    rows: list[dict[str, str]] = []
    for m, d in DEFAULT_N5000_SIZES.items():
        for ct_key, n_c in d.items():
            rows.extend({"layer": m, "cell_type": ct_key} for _ in range(n_c))
    gL_nS = np.full(len(rows), 10.0, dtype=np.float64)
    R_eph = eph1.source_matrix(rows, ["ampa", "gaba", "gaba_sst"], eph1.MODULES)
    kirchhoff_err = float(np.max(np.abs(R_eph.sum(axis=0))))

    amp_by_layer = cov_est["sheet_amplification_by_layer"]
    regime_map = {
        "independent": "independent",
        "finite_coherence_lower": "finite_coherence_lower_endog_gm",
        "finite_coherence_p6_gamma": "finite_coherence_p6_gamma",
        "finite_coherence_p6_ab": "finite_coherence_p6_ab",
        "coherent_upper_bound": "coherent_upper_bound",
    }
    ref_operators: dict[str, Any] = {}
    for reg_name, amp_key in regime_map.items():
        gamma_rms = {m: amp_by_layer[m]["from_89um"][amp_key]["rms_amp"] for m in eph1.MODULES}
        op = build_reference_coupling_operator(
            DEFAULT_N5000_SIZES, rows, gL_nS, regime=reg_name, gamma_rms_by_layer=gamma_rms
        )
        ref_operators[reg_name] = {
            "gamma_rms_by_layer": op["gamma_rms_by_layer"],
            "gamma_power_by_layer": op["gamma_power_by_layer"],
            "C_ref_frobenius_norm": float(np.linalg.norm(op["C_ref"])),
            "C_ref_lower_frobenius_norm": float(np.linalg.norm(op["C_ref_lower"])),
            "C_ref_upper_frobenius_norm": float(np.linalg.norm(op["C_ref_upper"])),
            "predicted_E_rms_mV_per_mm": op["predicted_E_rms_mV_per_mm"],
            "predicted_dV_rms_nominal_mV": op["predicted_dV_rms_nominal_mV"],
            "predicted_dV_rms_bracket_mV": op["predicted_dV_rms_bracket_mV"],
        }

    spec_sha = (
        hashlib.sha256(spec_e1_path.read_bytes()).hexdigest()
        if spec_e1_path is not None and spec_e1_path.exists()
        else None
    )

    return {
        "schema": "jaxfne_research.spec_p9_pre_e1_closure.v1",
        "frozen_e1_spec_path": (
            str(spec_e1_path.relative_to(repo_root))
            if spec_e1_path is not None and spec_e1_path.exists()
            else None
        ),
        "frozen_e1_spec_sha256": spec_sha,
        "e1_simulations_executed": False,
        "kirchhoff_R_max_abs_colsum": kirchhoff_err,
        "alpha_1_equals_physiological": False,
        "alpha_20_equals_physiological": False,
        "biological_density_consistency": density_audit,
        "empirical_spatial_covariance": cov_est,
        "reference_coupling_operators": ref_operators,
    }
