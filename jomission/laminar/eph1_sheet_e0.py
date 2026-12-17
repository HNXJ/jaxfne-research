"""SPEC_P9 E0 analytical pre-E1 checks: finite-column disc vs infinite cortical sheet and K_eph audit.

Pure analytical module (zero simulation, zero circuit tuning). Derives:
1. Exact infinite cortical sheet limit of ``eph1.disc_phi_V`` / ``eph1.slab_mean_E_axis``
   at fixed areal current density s = Q / (pi R_m^2).
2. Kirchhoff-closed dipolar field operators (ampa, gaba, gaba_sst) for finite N=5,000
   column radii R_m (~85-105 um) vs the infinite cortical sheet limit, plus patch-radius
   convergence R -> inf.
3. Passive Rall electrotonic length audit of K_eph,E = 0.12 mm and physiological
   admissibility of P7 E_rms scaled to macroscopic sheet geometry.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from jomission.laminar import eph1

# Standard Chen 2023 / T8 N=5,000 column sizes (S/M/D = 0.28 / 0.45 / 0.27)
DEFAULT_N5000_SIZES: dict[str, dict[str, int]] = {
    "S": {"E": 1120, "PV": 140, "SOM": 140},
    "M": {"E": 1800, "PV": 225, "SOM": 225},
    "D": {"E": 1080, "PV": 135, "SOM": 135},
}

# Baseline apical-dendrite diameters (um) from run_lansa_p9_campbell_anatomy.py
BASELINE_D_UM: dict[str, float] = {"S": 2.0, "M": 1.5, "D": 3.2}
# P7 measured E_rms [S, M, D] in mV/mm at alpha_eph = 1.0, N = 5,000 (SPEC_P9 §2.2)
P7_E_RMS_MV_PER_MM: dict[str, float] = {"S": 0.049, "M": 0.016, "D": 0.186}


def slab_mean_E_axis_sheet(
    z_disc_um: float,
    radius_ref_um: float,
    a_um: float,
    b_um: float,
    q_pA: float = 1.0,
) -> float:
    """Exact R -> inf limit of eph1.slab_mean_E_axis at fixed areal density s = q_pA / (pi R_ref^2).

    In an infinite sheet, Phi(D) = const - (s / 2 sigma) |D|; any additive R-dependent
    constant cancels identically across slab boundaries a < b (and across Kirchhoff dipoles).
    """
    if b_um <= a_um:
        raise ValueError(f"Expected a_um < b_um, got ({a_um}, {b_um})")
    if radius_ref_um <= 0.0:
        raise ValueError(f"radius_ref_um must be > 0, got {radius_ref_um}")
    r_ref_m = float(radius_ref_um) * 1e-6
    s_a_per_m2 = float(q_pA) * 1e-12 / (math.pi * r_ref_m * r_ref_m)
    num = abs(float(a_um) - float(z_disc_um)) - abs(float(b_um) - float(z_disc_um))
    # E_axis = -E_z = (Phi(b - z0) - Phi(a - z0)) / (b - a) = (s / 2 sigma) * (|a - z0| - |b - z0|) / (b - a)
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
            # Constant areal current density s = q_0 / (pi R_m^2) => Q(R) = (R / R_m)^2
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


def compute_e0_report(
    sizes: dict[str, dict[str, int]] = DEFAULT_N5000_SIZES,
    radii_mm: tuple[float, ...] = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0),
    rm_ohm_cm2: float = 20_000.0,
    ri_ohm_cm: float = 150.0,
) -> dict[str, Any]:
    """Compute complete SPEC_P9 E0 geometric and electrotonic audit report."""
    mods = tuple(sizes)
    r_m_um = {m: eph1.radius_um(sum(sizes[m].values()), m) for m in mods}
    e_disc = eph1.field_operator(sizes)
    e_sheet = sheet_field_operator(sizes)

    dip_disc = dipolar_field_strengths(e_disc, mods)
    dip_sheet = dipolar_field_strengths(e_sheet, mods)

    same_layer_ratios: dict[str, dict[str, float]] = {}
    for rec in eph1.RECEPTOR_PLANES:
        same_layer_ratios[rec] = {}
        for idx, m in enumerate(mods):
            d_val = float(dip_disc[rec][idx, idx])
            s_val = float(dip_sheet[rec][idx, idx])
            same_layer_ratios[rec][m] = float(s_val / d_val) if abs(d_val) > 1e-30 else float("nan")

    convergence_by_radius_mm: list[dict[str, Any]] = []
    for r_mm in radii_mm:
        e_r = disc_field_operator_at_radius(sizes, patch_radius_um=float(r_mm) * 1e3)
        dip_r = dipolar_field_strengths(e_r, mods)
        ampa_same = {
            m: float(dip_r["ampa"][idx, idx] / dip_sheet["ampa"][idx, idx])
            for idx, m in enumerate(mods)
        }
        convergence_by_radius_mm.append({"radius_mm": float(r_mm), "ampa_same_layer_frac_of_sheet": ampa_same})

    # Electrotonic length constant lambda = sqrt((d * Rm) / (4 * Ri))
    lambda_mm = {
        m: float(math.sqrt(((d_um * 1e-4) * rm_ohm_cm2) / (4.0 * ri_ohm_cm)) * 10.0)
        for m, d_um in BASELINE_D_UM.items()
    }
    k_eph_e = float(eph1.K_EPH_MM["E"])
    k_over_lambda = {m: float(k_eph_e / lam) for m, lam in lambda_mm.items()}

    # P7 physiological admissibility under finite column vs sheet-scaled field
    p7_admissibility: dict[str, dict[str, float]] = {}
    for m in mods:
        e_col = float(P7_E_RMS_MV_PER_MM[m])
        dv_col = k_eph_e * e_col
        ratio_ampa = same_layer_ratios["ampa"][m]
        e_sheet_est = e_col * ratio_ampa
        dv_sheet_est = k_eph_e * e_sheet_est
        p7_admissibility[m] = {
            "E_rms_col_mV_per_mm": e_col,
            "dV_rms_col_mV": dv_col,
            "sheet_over_col_ampa_ratio": ratio_ampa,
            "E_rms_sheet_est_mV_per_mm": e_sheet_est,
            "dV_rms_sheet_est_mV": dv_sheet_est,
        }

    return {
        "schema": "jaxfne_research.spec_p9_e0_sheet_geometry.v1",
        "column_radii_um": r_m_um,
        "same_layer_sheet_to_disc_ratios": same_layer_ratios,
        "dipolar_disc_mV_per_mm_per_pA": {k: v.tolist() for k, v in dip_disc.items()},
        "dipolar_sheet_mV_per_mm_per_pA": {k: v.tolist() for k, v in dip_sheet.items()},
        "patch_radius_convergence": convergence_by_radius_mm,
        "electrotonic_audit": {
            "K_eph_E_mm": k_eph_e,
            "Rm_ohm_cm2": rm_ohm_cm2,
            "Ri_ohm_cm": ri_ohm_cm,
            "lambda_mm": lambda_mm,
            "K_eph_over_lambda": k_over_lambda,
        },
        "p7_physiological_admissibility": p7_admissibility,
    }
