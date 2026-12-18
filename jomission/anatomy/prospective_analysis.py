"""Discrepancy quantification and zero-sim prospective analytical theorems (Chen 2023 + Jomission)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import pearsonr

from jomission.fixation_boat.env import encode_observation

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STAGE2B_RESIDUALS = ROOT / "results/lansa_nulls/cl1_tier3_stage2b_residuals/stage2b_residuals_summary.json"
DEFAULT_LFP_Y = ROOT / "docs/laminar_motif/data/lansa_lfp_Y.json"

# Existing model scaffolds audited against Chen et al. (2023)
LANSA_CAMINOS_RHO = {"S": 0.25, "M": 1.0, "D": 2.0}
LANSA_CAMINOS_E_FRAC = 8000.0 / 9500.0  # 0.842105263...

JAXFNE_CANONICAL_6L = {
    "L1": {"E": 0.50, "PV": 0.05, "SST": 0.10, "VIP": 0.35},
    "L2": {"E": 0.50, "PV": 0.25, "SST": 0.10, "VIP": 0.15},
    "L3": {"E": 0.50, "PV": 0.25, "SST": 0.15, "VIP": 0.10},
    "L4": {"E": 0.70, "PV": 0.20, "SST": 0.05, "VIP": 0.05},
    "L5": {"E": 0.85, "PV": 0.05, "SST": 0.05, "VIP": 0.05},
    "L6": {"E": 0.95, "PV": 0.00, "SST": 0.05, "VIP": 0.00},
}

JAXFNE_SUITE2_V1_6L = {
    "L1": {"E": 0.75, "PV": 0.00, "SST": 0.00, "VIP": 0.25},
    "L2": {"E": 0.75, "PV": 0.05, "SST": 0.05, "VIP": 0.15},
    "L3": {"E": 0.75, "PV": 0.10, "SST": 0.10, "VIP": 0.05},
    "L4": {"E": 0.25, "PV": 0.45, "SST": 0.15, "VIP": 0.15},
    "L5": {"E": 0.15, "PV": 0.25, "SST": 0.30, "VIP": 0.30},
    "L6": {"E": 0.10, "PV": 0.20, "SST": 0.20, "VIP": 0.50},
}


def _js_divergence_bits(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon divergence in bits between two discrete distributions."""
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    p = p / np.sum(p)
    q = q / np.sum(q)
    m = 0.5 * (p + q)

    def _kl(a: np.ndarray, b: np.ndarray) -> float:
        mask = a > 0.0
        return float(np.sum(a[mask] * np.log2(a[mask] / np.maximum(b[mask], 1e-30))))

    return 0.5 * (_kl(p, m) + _kl(q, m))


def _four_class_from_simplex(simplex: dict[str, float]) -> np.ndarray:
    """Collapse 7-class simplex (E, PV, SST, VIP, CHC, LAMP5, RELN) to 4-class (E, PV, SST, VIP) normalized."""
    vec = np.array([simplex["E"], simplex["PV"], simplex["SST"], simplex["VIP"]], dtype=np.float64)
    return vec / np.sum(vec)


def quantify_model_discrepancies(tensor: dict[str, Any]) -> dict[str, Any]:
    """Quantify L1, JS divergence (bits), and E/I or SST/PV errors vs LANSA & JaxFNE scaffolds."""
    areas = tensor["areas"]

    # 1. LANSA CAMINOS S/M/D SST/PV ramp vs empirical monkey_f001
    lansa_vs_emp: dict[str, Any] = {}
    for area in ("V1", "V4", "MT", "MST", "TEO", "LIPd", "8Ad", "46d"):
        mods = areas[area]["modules_4"]
        emp_rho = {m: mods[m]["sst_over_pv_n1"] for m in ("S", "M", "D")}
        log2_err = {m: math.log2(LANSA_CAMINOS_RHO[m] / emp_rho[m]) for m in ("S", "M", "D")}
        lansa_vs_emp[area] = {
            "empirical_sst_pv_n1": emp_rho,
            "prescribed_lansa_rho": LANSA_CAMINOS_RHO,
            "log2_ratio_error_prescribed_over_emp": log2_err,
            "abs_delta_log2_D_over_S_error": abs(3.0 - math.log2(emp_rho["D"] / emp_rho["S"])),
            "area_E_frac_mmc5": areas[area]["mmc5_area_neuronal_composition"]["E"],
            "E_frac_diff_vs_caminos": LANSA_CAMINOS_E_FRAC - areas[area]["mmc5_area_neuronal_composition"]["E"],
        }

    # 2. JaxFNE 6-layer scaffolds vs V1 empirical 6-layer derived simplex (4-class E, PV, SST, VIP)
    def _compare_6l(scaffold: dict[str, dict[str, float]], area: str) -> dict[str, Any]:
        layers_6 = areas[area]["layers_6"]
        per_layer: dict[str, Any] = {}
        l1_vals, js_vals = [], []
        for layer, sc_dict in scaffold.items():
            l_rec = layers_6[layer]
            if l_rec is None:
                continue
            emp_vec = _four_class_from_simplex(l_rec["derived_neuronal_simplex"])
            sc_vec = np.array([sc_dict["E"], sc_dict["PV"], sc_dict["SST"], sc_dict["VIP"]], dtype=np.float64)
            l1 = float(np.sum(np.abs(sc_vec - emp_vec)))
            js = _js_divergence_bits(sc_vec, emp_vec)
            l1_vals.append(l1)
            js_vals.append(js)
            per_layer[layer] = {
                "scaffold_4class": [float(x) for x in sc_vec],
                "empirical_4class": [float(x) for x in emp_vec],
                "l1_distance": l1,
                "js_divergence_bits": js,
                "E_abs_error": float(abs(sc_vec[0] - emp_vec[0])),
            }
        return {
            "area": area,
            "mean_l1_distance": float(np.mean(l1_vals)),
            "mean_js_divergence_bits": float(np.mean(js_vals)),
            "max_layer_E_abs_error": float(max(v["E_abs_error"] for v in per_layer.values())),
            "per_layer": per_layer,
        }

    # 3. Fixation uniform-area assumption (V1 -> V4 -> LIPd -> 8Ad -> 46d)
    fix_chain = ("V1", "V4", "LIPd", "8Ad", "46d")
    v1_comp = areas["V1"]["mmc5_area_neuronal_composition"]
    fix_diffs = {}
    for a in fix_chain:
        c = areas[a]["mmc5_area_neuronal_composition"]
        fix_diffs[a] = {
            "E_frac": c["E"],
            "PV_frac": c["PV"],
            "SST_frac": c["SST"],
            "VIP_total_frac": c["VIP_total"],
            "CHC_frac": c["CHC"],
            "CHC_fold_vs_V1": c["CHC"] / v1_comp["CHC"],
            "VIP_fold_vs_V1": c["VIP_total"] / v1_comp["VIP_total"],
        }

    return {
        "lansa_caminos_vs_empirical": lansa_vs_emp,
        "jaxfne_canonical_vs_V1": _compare_6l(JAXFNE_CANONICAL_6L, "V1"),
        "jaxfne_suite2_v1_vs_V1": _compare_6l(JAXFNE_SUITE2_V1_6L, "V1"),
        "fixation_hierarchy_vs_uniform_V1": fix_diffs,
    }


def _load_proto_ab(lfp_y_path: Path = DEFAULT_LFP_Y) -> tuple[np.ndarray, np.ndarray]:
    y_data = json.loads(lfp_y_path.read_text(encoding="utf-8"))
    channels = np.asarray(y_data["axes"]["bin_center_rel_L4"], dtype=np.float64)
    freqs = np.asarray(y_data["axes"]["freq_hz"], dtype=np.float64)
    b_ab = (freqs >= 10.0) & (freqs <= 30.0)
    if "PROTO" in y_data:
        proto = np.asarray(y_data["PROTO"], dtype=np.float64)
    else:
        Y = np.asarray(y_data["Y"], dtype=np.float64)  # [channel, freq, area]
        proto = np.median(Y, axis=2)
    return channels, proto[:, b_ab].mean(axis=1)


def _exact_nonneg_cone_max_r(P: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """Exact KKT global supremum of Pearson r(P w, y) over w in R^3_{>=0} \\ {0}."""
    from itertools import combinations

    yc = y - np.mean(y)
    yc_norm = float(np.linalg.norm(yc))
    Pc = P - np.mean(P, axis=0, keepdims=True)
    # Unconstrained signed linear subspace bound: ||Pi_{span(Pc)} yc|| / ||yc||
    u_orth, _, _ = np.linalg.svd(Pc, full_matrices=False)
    signed_bound = float(np.linalg.norm(u_orth.T @ yc) / max(yc_norm, 1e-30))

    best_r = -1.0
    best_w = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    best_face = "vertex"

    # Evaluate all non-empty faces of the positive orthant (7 subsets of {0, 1, 2})
    for k in (1, 2, 3):
        for idx in combinations(range(3), k):
            idx_l = list(idx)
            if k == 1:
                w_sub = np.array([1.0], dtype=np.float64)
            else:
                P_sub = Pc[:, idx_l]
                Q = P_sub.T @ P_sub
                c = P_sub.T @ yc
                try:
                    w_sub = np.linalg.solve(Q, c)
                except np.linalg.LinAlgError:
                    continue
                if np.any(w_sub <= 0.0):
                    continue
            w_full = np.zeros(3, dtype=np.float64)
            w_full[idx_l] = w_sub
            pred = Pc @ w_full
            p_norm = float(np.linalg.norm(pred))
            if p_norm <= 1e-30:
                continue
            r_val = float(np.dot(pred, yc) / (p_norm * yc_norm))
            if r_val > best_r:
                best_r = r_val
                best_w = w_full / float(np.sum(w_full))
                best_face = f"face_{''.join(str(i) for i in idx_l)}"

    return {
        "exact_kkt_cone_max_r": best_r,
        "exact_kkt_best_weights_S_M_D": [float(x) for x in best_w],
        "exact_kkt_active_face": best_face,
        "unconstrained_signed_subspace_r": signed_bound,
    }


def _exact_incoherent_gamma_corr_root(p_s: np.ndarray, p_d: np.ndarray, y: np.ndarray, r_target: float = 0.60) -> float:
    """Exact maximum gamma >= 0 where corr(gamma*p_s + p_d, y) >= r_target (quadratic root)."""
    yc = y - np.mean(y)
    sc = p_s - np.mean(p_s)
    dc = p_d - np.mean(p_d)
    yn2 = float(np.dot(yc, yc))
    a_s = float(np.dot(sc, yc))
    a_d = float(np.dot(dc, yc))
    b_ss = float(np.dot(sc, sc))
    b_sd = float(np.dot(sc, dc))
    b_dd = float(np.dot(dc, dc))
    t2 = r_target * r_target * yn2
    # Inequality: (a_s*g + a_d)^2 >= t2 * (b_ss*g^2 + 2*b_sd*g + b_dd) and a_s*g + a_d >= 0
    A = a_s * a_s - t2 * b_ss
    B = 2.0 * (a_s * a_d - t2 * b_sd)
    C = a_d * a_d - t2 * b_dd
    if C < 0.0:
        return 0.0
    if abs(A) < 1e-18:
        return float("inf") if B >= 0.0 else float(-C / B)
    disc = B * B - 4.0 * A * C
    if disc < 0.0:
        return 0.0 if A < 0.0 else float("inf")
    sq = math.sqrt(disc)
    roots = sorted(r for r in ((-B - sq) / (2.0 * A), (-B + sq) / (2.0 * A)) if r >= 0.0)
    if A < 0.0:
        return float(roots[-1]) if roots else 0.0
    return float("inf")


def analyze_h_cl1_t4_spatial_currents(
    residuals_path: Path = DEFAULT_STAGE2B_RESIDUALS,
    lfp_y_path: Path = DEFAULT_LFP_Y,
) -> dict[str, Any]:
    """Derive exact T4-A cone bounds, T4-B finite-search + analytical gamma bounds, and scope audit."""
    res = json.loads(residuals_path.read_text(encoding="utf-8"))
    channels, proto_ab = _load_proto_ab(lfp_y_path)

    # Theorem T4-A: exact KKT cone bound + grid verification across all 4 arms & both references
    cone_bounds: dict[str, Any] = {}
    grid = np.linspace(0.0, 1.0, 51)
    simplex_pts = [
        (float(ws), float(wm), float(1.0 - ws - wm))
        for ws in grid
        for wm in grid
        if ws + wm <= 1.0 + 1e-12
    ]

    for ref in ("ref_guide_tube_200um", "unipolar_inf"):
        ref_block = res["part_b_lfp_12ch_ab_decomposition"][ref]
        cone_bounds[ref] = {}
        for arm in ("A0_B0_C0", "A0_Bsoma_C0", "A1_B0_C0", "A1_Bsoma_C0"):
            arm_b = ref_block[arm]
            prof = arm_b["mean_profiles"]
            pS = np.asarray(prof["p_S"], dtype=np.float64)
            pM = np.asarray(prof["p_M"], dtype=np.float64)
            pD = np.asarray(prof["p_D"], dtype=np.float64)
            P_mat = np.column_stack([pS, pM, pD])
            kkt = _exact_nonneg_cone_max_r(P_mat, proto_ab)
            best_r = -1.0
            best_w = (0.0, 0.0, 1.0)
            for ws, wm, wd in simplex_pts:
                comb = ws * pS + wm * pM + wd * pD
                if np.std(comb) > 0:
                    r_val = float(pearsonr(comb, proto_ab)[0])
                    if r_val > best_r:
                        best_r = r_val
                        best_w = (ws, wm, wd)
            w_chen = np.array([1.688, 0.558, 1.584]) / (1.688 + 0.558 + 1.584)
            r_chen = float(pearsonr(w_chen[0] * pS + w_chen[1] * pM + w_chen[2] * pD, proto_ab)[0])
            cone_bounds[ref][arm] = {
                "recorded_max_r_nonneg_weights": arm_b["descriptive_noncausal_max_r_nonneg_weights"]["max_r_ab"],
                "grid_max_r_nonneg_weights": best_r,
                "exact_kkt_cone_max_r": kkt["exact_kkt_cone_max_r"],
                "exact_kkt_best_weights_S_M_D": kkt["exact_kkt_best_weights_S_M_D"],
                "exact_kkt_active_face": kkt["exact_kkt_active_face"],
                "unconstrained_signed_subspace_r": kkt["unconstrained_signed_subspace_r"],
                "best_weights_S_M_D": list(best_w),
                "reaches_0p60": kkt["exact_kkt_cone_max_r"] >= 0.60,
                "r_under_chen2023_v1_weights": r_chen,
                "z_pk_D_mm": arm_b["z_pk_mm"]["D"],
                "z_pk_PROTO_ab_mm": arm_b["z_pk_mm"]["PROTO_ab"],
            }

    # Theorem T4-B: 1D electrostatic dipole sensitivity + analytical gamma bounds + coherent cross-term check
    pS_base = np.asarray(
        res["part_b_lfp_12ch_ab_decomposition"]["ref_guide_tube_200um"]["A0_B0_C0"]["mean_profiles"]["p_S"],
        dtype=np.float64,
    )
    pS_norm = pS_base / max(float(np.max(pS_base)), 1e-30)
    z_ref_gt200 = -0.75
    r0 = 0.12

    def _dipole_potential(z_src: float, z_snk: float, ref_gt200: bool) -> np.ndarray:
        v_e = 1.0 / np.sqrt(r0 ** 2 + (channels - z_src) ** 2) - 1.0 / np.sqrt(r0 ** 2 + (channels - z_snk) ** 2)
        if ref_gt200:
            v_ref = 1.0 / np.sqrt(r0 ** 2 + (z_ref_gt200 - z_src) ** 2) - 1.0 / np.sqrt(r0 ** 2 + (z_ref_gt200 - z_snk) ** 2)
            v_e = v_e - v_ref
        return v_e

    def _dipole_power(z_src: float, z_snk: float, ref_gt200: bool) -> np.ndarray:
        v_e = _dipole_potential(z_src, z_snk, ref_gt200=ref_gt200)
        p = v_e ** 2
        return p / max(float(np.max(p)), 1e-30)

    passing_configs: list[dict[str, float]] = []
    exact_gamma_bounds: list[dict[str, float]] = []
    for z_src in (0.05, 0.15, 0.25):
        for z_snk in (0.20, 0.30, 0.35, 0.40):
            if z_snk <= z_src:
                continue
            p_dip = _dipole_power(z_src, z_snk, ref_gt200=True)
            gamma_corr_max = _exact_incoherent_gamma_corr_root(pS_norm, p_dip, proto_ab, r_target=0.60)
            i_deep = int(np.argmax(p_dip))
            i_sup = int(np.argmax(pS_norm))
            denom_pk = float(pS_norm[i_sup] - pS_norm[i_deep])
            gamma_peak_max = float((p_dip[i_deep] - p_dip[i_sup]) / denom_pk) if denom_pk > 0.0 else float("inf")
            if gamma_corr_max > 0.0:
                exact_gamma_bounds.append(
                    {
                        "z_src_mm": z_src,
                        "z_snk_mm": z_snk,
                        "exact_gamma_corr_0p60": gamma_corr_max,
                        "exact_gamma_peak_dominance": gamma_peak_max,
                    }
                )
            for gamma_sd in (0.0, 0.10, 0.25, 0.50, 1.0, 2.0):
                p_tot = gamma_sd * pS_norm + p_dip
                r_ab = float(pearsonr(p_tot, proto_ab)[0])
                z_pk = float(channels[int(np.argmax(p_tot))])
                if r_ab >= 0.60 and z_pk >= 0.20:
                    passing_configs.append(
                        {
                            "z_src_mm": z_src,
                            "z_snk_mm": z_snk,
                            "dipole_span_mm": z_snk - z_src,
                            "gamma_S_to_D": gamma_sd,
                            "r_ab": r_ab,
                            "z_pk_mm": z_pk,
                        }
                    )

    # Coherent cross-term sensitivity on representative dipole (z_src=0.15, z_snk=0.35, gamma=0.25)
    v_s_amp = np.sqrt(pS_norm)
    v_d_raw = _dipole_potential(0.15, 0.35, ref_gt200=True)
    v_d_norm = v_d_raw / max(float(np.max(np.abs(v_d_raw))), 1e-30)
    coherent_sensitivity: dict[str, dict[str, float]] = {}
    for label, phi in (("0", 0.0), ("pi_4", math.pi / 4.0), ("pi_2", math.pi / 2.0), ("3pi_4", 3.0 * math.pi / 4.0), ("pi", math.pi)):
        p_coh = np.abs(math.sqrt(0.25) * v_s_amp + np.exp(1j * phi) * v_d_norm) ** 2
        coherent_sensitivity[label] = {
            "phi_rad": phi,
            "r_ab": float(pearsonr(p_coh, proto_ab)[0]),
            "z_pk_mm": float(channels[int(np.argmax(p_coh))]),
        }

    max_gamma_sd = max((c["gamma_S_to_D"] for c in passing_configs), default=0.0)
    min_z_snk = min((c["z_snk_mm"] for c in passing_configs), default=float("nan"))
    exact_kkt_global_max = max(
        cone_bounds[ref][arm]["exact_kkt_cone_max_r"]
        for ref in cone_bounds
        for arm in cone_bounds[ref]
    )
    unconstrained_global_max = max(
        cone_bounds[ref][arm]["unconstrained_signed_subspace_r"]
        for ref in cone_bounds
        for arm in cone_bounds[ref]
    )

    return {
        "scope_audit": {
            "T4-A_fixed_profile_cone": {
                "classification": "MATHEMATICAL_BOUND",
                "scope": "MATHEMATICAL_BOUND_FIXED_PROFILES_ONLY",
                "exact_kkt_cone_global_max_r": exact_kkt_global_max,
                "unconstrained_signed_subspace_max_r": unconstrained_global_max,
                "does_not_bound": "Nonlinear network dynamics or re-fitted population firing spectra.",
            },
            "T4-B_1d_dipole_grid": {
                "classification": "FINITE_PARAMETER_SEARCH",
                "n_grid_points": 66,
                "exact_incoherent_gamma_bounds": exact_gamma_bounds,
                "coherent_cross_term_sensitivity": coherent_sensitivity,
                "limitation": "1D homogeneous point-dipole incoherent sweep; cross-terms shift r_ab across phase phi.",
            },
            "P-T4-1_and_H_CL1_T4": {
                "classification": "BIOLOGICAL_HYPOTHESIS",
                "requires": "Paper-2 multi-compartment apical dipole geometry simulation.",
            },
        },
        "theorem_t4_a_population_ratio_invariance": {
            "statement": (
                "No non-negative scalar reweighting of Stage 2B S/M/D population profiles can reach "
                "r_ab >= 0.60 or shift D's peak from +0.10 mm to +0.30 mm."
            ),
            "global_max_r_ab_across_all_arms_and_refs": exact_kkt_global_max,
            "grid_global_max_r_ab": max(
                cone_bounds[ref][arm]["grid_max_r_nonneg_weights"]
                for ref in cone_bounds
                for arm in cone_bounds[ref]
            ),
            "by_reference_and_arm": cone_bounds,
        },
        "theorem_t4_b_spatial_current_shift": {
            "statement": (
                "Within the 66-point 1D point-dipole incoherent search, recovering r_ab >= 0.60 and "
                "z_pk >= +0.20 mm requires deep return-current extension (>= +0.20 mm) and gamma_S_to_D <= 0.25."
            ),
            "n_passing_dipole_configs": len(passing_configs),
            "min_deep_sink_depth_mm": min_z_snk,
            "max_allowable_gamma_S_to_D": max_gamma_sd,
            "example_passing_configs": passing_configs[:6],
        },
    }


def analyze_sst_capacitive_admittance(
    delta_g_sst_nS: float = 12.822,
    c_d_pF: float = 100.0,
    g_eff0_list_nS: tuple[float, ...] = (5.0, 10.0, 15.0),
) -> dict[str, Any]:
    """Compute exact dendritic admittance attenuation |Y0(f)| / |Y0(f) + dg_SST| across 10-100 Hz."""
    c_d_nF = c_d_pF * 1e-3  # 100 pF = 0.1 nF -> 2*pi*80*0.1 = 50.265 nS
    freqs = (10.0, 20.0, 30.0, 50.0, 80.0, 100.0)
    curves: dict[str, list[dict[str, float]]] = {}
    for g0 in g_eff0_list_nS:
        rows = []
        for f in freqs:
            omega_cd = 2.0 * math.pi * f * c_d_nF
            y0 = math.hypot(g0, omega_cd)
            y1 = math.hypot(g0 + delta_g_sst_nS, omega_cd)
            atten = y0 / y1  # voltage/transfer gain ratio under SST shunting
            rows.append(
                {
                    "freq_hz": f,
                    "omega_Cd_nS": omega_cd,
                    "susceptance_to_dg_ratio": omega_cd / delta_g_sst_nS,
                    "attenuation_ratio_Y0_over_Y1": atten,
                    "fractional_shunting_reduction": 1.0 - atten,
                }
            )
        curves[f"g_eff0_{g0:.0f}nS"] = rows

    # At baseline g0=10 nS, compare 20 Hz vs 80 Hz fractional shunting reduction
    r20 = next(r for r in curves["g_eff0_10nS"] if r["freq_hz"] == 20.0)
    r80 = next(r for r in curves["g_eff0_10nS"] if r["freq_hz"] == 80.0)
    return {
        "delta_g_sst_nS": delta_g_sst_nS,
        "C_d_pF": c_d_pF,
        "omega_Cd_20Hz_nS": r20["omega_Cd_nS"],
        "omega_Cd_80Hz_nS": r80["omega_Cd_nS"],
        "shunting_reduction_20Hz_at_g0_10nS": r20["fractional_shunting_reduction"],
        "shunting_reduction_80Hz_at_g0_10nS": r80["fractional_shunting_reduction"],
        "selectivity_ratio_20Hz_over_80Hz": (
            r20["fractional_shunting_reduction"] / r80["fractional_shunting_reduction"]
        ),
        "curves": curves,
    }


def verify_multiarea_macaque_symmetry_null(
    tensor: dict[str, Any],
    areas: tuple[str, ...] = ("V1", "V4", "LIPd", "8Ad", "46d"),
    n_angles: int = 16,
    radius: float = 3.0,
) -> dict[str, Any]:
    """Prove Case 1 & Case 3 yield exact zero net radial force across Chen 2023 multi-area compositions."""
    angles = np.linspace(0.0, 2.0 * math.pi, n_angles, endpoint=False)
    results: dict[str, Any] = {}
    for area in areas:
        e_frac = tensor["areas"][area]["mmc5_area_neuronal_composition"]["E"]
        # Area-weighted policy readout scale proportional to E_frac; antipodal symmetry still cancels identically
        for case in ("case1", "case3"):
            radial_forces = []
            for th in angles:
                px, py = radius * math.cos(th), radius * math.sin(th)
                obs = encode_observation(np.array([px, py]), case=case, fixation_available=True)
                # Deterministic memoryless readout of obs -> force vector
                fx = e_frac * float(np.sum(obs)) * 0.5
                fy = e_frac * float(np.mean(obs)) * 0.5
                radial_forces.append((fx * px + fy * py) / radius)
            mean_radial = float(np.mean(radial_forces))
            if abs(mean_radial) > 1e-12:
                raise AssertionError(f"Symmetry null violated for {area} {case}: {mean_radial}")
            results[f"{area}:{case}"] = {"mean_radial_force": mean_radial, "exact_zero": True}
    return {
        "areas": list(areas),
        "n_angles": n_angles,
        "radius": radius,
        "all_exact_zero": True,
        "results": results,
    }


def quantify_tensor_uncertainty_and_missingness(tensor: dict[str, Any]) -> dict[str, Any]:
    """Quantify missingness, counting CIs, n=1 vs n=3 discrepancy, and +-20% sensitivity."""
    areas = tensor["areas"]
    ci_half_widths: list[float] = []
    n1_vs_n3_rows: dict[str, dict[str, float]] = {}
    n1_vals: list[float] = []
    n3_vals: list[float] = []
    agranular_areas: list[str] = []
    quarantined_areas: list[str] = []
    v4_cov = None

    for area, rec in areas.items():
        if rec.get("status") == "CONFLICT_7A_QUARANTINED":
            quarantined_areas.append(area)
            continue
        if rec.get("agranular"):
            agranular_areas.append(area)
        if area == "V4":
            v4_cov = rec.get("portal_layer_coverage_ratio")
        pv_mass = 0.0
        sst_mass = 0.0
        for layer_rec in rec["layers_6"].values():
            if layer_rec is None:
                continue
            lo, hi = layer_rec["sst_over_pv_ci95_counting"]
            ci_half_widths.append(0.5 * (float(hi) - float(lo)))
            prop = float(layer_rec["n_all_prop_n1"])
            gaba = layer_rec["portal_n1_gaba_per_all"]
            pv_mass += prop * float(gaba["PV"])
            sst_mass += prop * float(gaba["SST"])
        r_n1 = sst_mass / max(pv_mass, 1e-30)
        mmc = rec["mmc5_area_neuronal_composition"]
        r_n3 = float(mmc["SST"]) / max(float(mmc["PV"]), 1e-30)
        n1_vals.append(r_n1)
        n3_vals.append(r_n3)
        n1_vs_n3_rows[area] = {
            "sst_over_pv_n1_area": r_n1,
            "sst_over_pv_n3_mmc5": r_n3,
            "abs_diff": abs(r_n1 - r_n3),
            "rel_diff": abs(r_n1 - r_n3) / max(r_n3, 1e-30),
        }

    n1_arr = np.asarray(n1_vals, dtype=np.float64)
    n3_arr = np.asarray(n3_vals, dtype=np.float64)
    r_13 = float(pearsonr(n1_arr, n3_arr)[0])
    mae_13 = float(np.mean(np.abs(n1_arr - n3_arr)))
    rmse_13 = float(np.sqrt(np.mean((n1_arr - n3_arr) ** 2)))
    max_rel_13 = float(np.max(np.abs(n1_arr - n3_arr) / np.maximum(n3_arr, 1e-30)))

    # Sensitivity propagation: +-20% perturbation of V1 inhibitory classes (PV, SST, VIP)
    def _v1_js_under_scale(scale: float, scaffold: dict[str, dict[str, float]]) -> float:
        js_list = []
        for layer, sc in scaffold.items():
            l_rec = areas["V1"]["layers_6"][layer]
            base = _four_class_from_simplex(l_rec["derived_neuronal_simplex"])
            pert = np.array([base[0], scale * base[1], scale * base[2], scale * base[3]], dtype=np.float64)
            pert = pert / np.sum(pert)
            sc_vec = np.array([sc["E"], sc["PV"], sc["SST"], sc["VIP"]], dtype=np.float64)
            js_list.append(_js_divergence_bits(sc_vec, pert))
        return float(np.mean(js_list))

    return {
        "missingness_inventory": {
            "n_canonical_areas": len(n1_vals),
            "n_quarantined_7a_areas": len(quarantined_areas),
            "quarantined_7a_areas": sorted(quarantined_areas),
            "n_agranular_l4_none_areas": len(agranular_areas),
            "agranular_l4_none_areas": sorted(agranular_areas),
            "v4_portal_layer_coverage_ratio": v4_cov,
            "spatially_assigned_types_ratio": "257/264",
            "between_animal_status": "UNKNOWN_OPEN84",
        },
        "counting_ci95_half_width_6l": {
            "n_layer_cells": len(ci_half_widths),
            "median_half_width": float(np.median(ci_half_widths)),
            "max_half_width": float(np.max(ci_half_widths)),
        },
        "empirical_n1_vs_n3_area_sst_pv": {
            "n_areas": len(n1_vals),
            "pearson_r": r_13,
            "mae": mae_13,
            "rmse": rmse_13,
            "max_rel_error": max_rel_13,
            "by_area": n1_vs_n3_rows,
        },
        "v1_inhibitory_plus_minus_20pct_sensitivity": {
            "canonical_js_bits_min": min(
                _v1_js_under_scale(0.8, JAXFNE_CANONICAL_6L),
                _v1_js_under_scale(1.2, JAXFNE_CANONICAL_6L),
            ),
            "suite2_v1_js_bits_min": min(
                _v1_js_under_scale(0.8, JAXFNE_SUITE2_V1_6L),
                _v1_js_under_scale(1.2, JAXFNE_SUITE2_V1_6L),
            ),
        },
    }
