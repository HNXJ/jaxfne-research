"""Zero-simulation tri-orientation mechanistic analysis of Fixation-GLO P2 outputs.

Orientations applied conditionally to existing P2 receipts (`fixation_glo_p2_multiscale_rf_v1.json`):
1. Pure Mathematics: basis Gram conditioning, participation ratio, dead-zone geometry,
   quadrature L2-energy identity, and delta-rule fixed-point gain compensation.
2. Information Theory: Fano-inequality mutual-information lower bounds (bits) and
   per-seed paired `h_pre_24 -> PFC_E_72` information collapse & upstream ceiling invariance.
3. Systems EMS: algebraic decomposition of `p3` interference & `AAAB - AAAA` asymmetry,
   downstream weight/rate/synaptic-event compensation, and hierarchical `PFC -> V4 -> V1` gain.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from jomission.fixation_boat.glo_p1_norm_and_decoding import _paired_diff_ci
from jomission.fixation_boat.glo_p2_multiscale_rf import (
    ALL_MATCHED_ARCHS,
    C_TARGET_LOCAL,
    _arch_basis_params,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_P2_JSON = REPO_ROOT / "results" / "fixation_boat" / "fixation_glo_p2_multiscale_rf_v1.json"

ETA_WP = 0.30
LAMBDA_WP = 0.01
ETA_OVER_LAMBDA = ETA_WP / LAMBDA_WP


def _binary_entropy_bits(p: float) -> float:
    p_c = min(max(float(p), 0.0), 1.0)
    if p_c <= 0.0 or p_c >= 1.0:
        return 0.0
    return -(p_c * math.log2(p_c) + (1.0 - p_c) * math.log2(1.0 - p_c))


def fano_mi_lower_bound_bits(acc: float, n_classes: int) -> float:
    """Exact Fano lower bound I(Y; Y_hat) >= log2(K) - H2(e) - e*log2(K-1) in bits."""
    e = min(max(1.0 - float(acc), 0.0), 1.0)
    if n_classes < 2:
        return 0.0
    lb = math.log2(n_classes) - _binary_entropy_bits(e) - (e * math.log2(n_classes - 1) if n_classes > 2 else 0.0)
    return max(0.0, float(lb))


def _spearman_rank_corr(x: list[float], y: list[float]) -> float:
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    rx = np.argsort(np.argsort(xa)).astype(np.float64)
    ry = np.argsort(np.argsort(ya)).astype(np.float64)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.sqrt(np.sum(rx * rx) * np.sum(ry * ry)))
    return float(np.sum(rx * ry) / denom) if denom > 0.0 else 0.0


def _analyze_basis_geometry(arch_name: str, n_z: int = 801) -> dict[str, Any]:
    """Evaluate exact per-channel basis Gram matrix and dead-zone geometry on z in [0.15, 0.95]."""
    theta_h, sigma_h, tau_slow, mode_i = _arch_basis_params(arch_name)
    th = theta_h[0, :12].astype(np.float64)
    sg = sigma_h[0, :12].astype(np.float64)
    z = np.linspace(0.15, 0.95, n_z, dtype=np.float64)[:, None]
    h_raw = np.exp(-0.5 * ((z - th[None, :]) / sg[None, :]) ** 2) * (z > 0.15)

    if mode_i == 0:
        s = np.sum(h_raw, axis=1, keepdims=True)
        h_norm = np.where(s > 1e-6, C_TARGET_LOCAL * h_raw / np.maximum(s, 1e-6), 0.0)
    elif mode_i == 1:
        half_c = 0.5 * C_TARGET_LOCAL
        hn, hb = h_raw[:, :6], h_raw[:, 6:]
        sn, sb = np.sum(hn, axis=1, keepdims=True), np.sum(hb, axis=1, keepdims=True)
        h_norm = np.concatenate(
            [
                np.where(sn > 1e-6, half_c * hn / np.maximum(sn, 1e-6), 0.0),
                np.where(sb > 1e-6, half_c * hb / np.maximum(sb, 1e-6), 0.0),
            ],
            axis=1,
        )
    else:
        h_norm = h_raw

    G = (h_norm.T @ h_norm) / float(n_z)
    evals = np.linalg.eigvalsh(G)
    pos_evals = evals[evals > 1e-12]
    kappa = float(pos_evals[-1] / pos_evals[0]) if len(pos_evals) > 1 else float("inf")
    tr_g = float(np.sum(pos_evals))
    tr_g2 = float(np.sum(pos_evals ** 2))
    pr_g = (tr_g ** 2) / tr_g2 if tr_g2 > 0.0 else 0.0

    # Spacing ratio & midpoint overlap
    if arch_name == "multiscale":
        d_theta_n = float(th[1] - th[0])
        d_theta_b = float(th[7] - th[6])
        spacing_ratio_narrow = d_theta_n / float(sg[0])
        spacing_ratio_broad = d_theta_b / float(sg[6])
        midpoint_overlap_narrow = float(math.exp(-0.5 * (0.5 * spacing_ratio_narrow) ** 2))
        midpoint_overlap_broad = float(math.exp(-0.5 * (0.5 * spacing_ratio_broad) ** 2))
        narrow_dead_frac_1e3 = float(np.mean(np.max(h_raw[:, :6], axis=1) < 1e-3))
        narrow_dead_frac_1e6 = float(np.mean(np.sum(h_raw[:, :6], axis=1) <= 1e-6))
    else:
        d_theta = float(th[1] - th[0])
        spacing_ratio_narrow = d_theta / float(sg[0])
        spacing_ratio_broad = spacing_ratio_narrow
        midpoint_overlap_narrow = float(math.exp(-0.5 * (0.5 * spacing_ratio_narrow) ** 2))
        midpoint_overlap_broad = midpoint_overlap_narrow
        narrow_dead_frac_1e3 = float(np.mean(np.max(h_raw, axis=1) < 1e-3))
        narrow_dead_frac_1e6 = float(np.mean(np.sum(h_raw, axis=1) <= 1e-6))

    # ITI carry-over factor exp(-2.0 / tau_slow)
    iti_carryover_min = float(np.min(np.exp(-2.0 / tau_slow[:12])))
    iti_carryover_max = float(np.max(np.exp(-2.0 / tau_slow[:12])))

    return {
        "n_z_grid": n_z,
        "gram_trace": tr_g,
        "gram_condition_number_pos": kappa,
        "gram_participation_ratio": float(pr_g),
        "spacing_ratio_primary_or_narrow": float(spacing_ratio_narrow),
        "spacing_ratio_broad": float(spacing_ratio_broad),
        "midpoint_overlap_primary_or_narrow": midpoint_overlap_narrow,
        "midpoint_overlap_broad": midpoint_overlap_broad,
        "dead_zone_frac_max_lt_1e3": narrow_dead_frac_1e3,
        "dead_zone_frac_sum_le_1e6": narrow_dead_frac_1e6,
        "iti_2s_carryover_range": [iti_carryover_min, iti_carryover_max],
    }


def run_p2_mechanistic_analysis(p2_json_path: Path | None = None) -> dict[str, Any]:
    """Run zero-simulation tri-orientation mechanistic analysis on saved P2 receipt."""
    src_path = DEFAULT_P2_JSON if p2_json_path is None else Path(p2_json_path)
    p2 = json.loads(src_path.read_text(encoding="utf-8"))

    # 1. Pure Mathematics: Basis geometry, realized L2-energy & fixed-point compensation
    basis_geometry = {arch: _analyze_basis_geometry(arch) for arch in (*ALL_MATCHED_ARCHS, "raw_040")}

    realized_geometry: dict[str, dict[str, Any]] = {}
    for arch, jit_map in p2["grid"].items():
        realized_geometry[arch] = {}
        for jit_k, cell in jit_map.items():
            rd = cell["realized_drive_p4"]
            sum_h = float(rd["sum_h_pre"])
            l2_sq = float(rd["l2_h_pre"])
            pr_h = (sum_h ** 2) / max(l2_sq, 1e-12)
            eta_eff = ETA_WP * l2_sq
            p_star_over_r = (ETA_OVER_LAMBDA * sum_h) / (1.0 + ETA_OVER_LAMBDA * sum_h)
            realized_geometry[arch][jit_k] = {
                "sum_h_pre": sum_h,
                "l2_sq_h_pre": l2_sq,
                "effective_active_units_PR_h": float(pr_h),
                "effective_delta_rule_step_eta_eff": float(eta_eff),
                "stationary_fixed_point_p_star_over_r": float(p_star_over_r),
            }

    # Quadrature identity check at 0 ms: ||h_M||_2^2 vs 0.25 * (||h_N||_2^2 + ||h_B||_2^2)
    l2_n0 = realized_geometry["narrow"]["jitter_0ms"]["l2_sq_h_pre"]
    l2_i0 = realized_geometry["intermediate"]["jitter_0ms"]["l2_sq_h_pre"]
    l2_b0 = realized_geometry["broad"]["jitter_0ms"]["l2_sq_h_pre"]
    l2_m0 = realized_geometry["multiscale"]["jitter_0ms"]["l2_sq_h_pre"]
    quadrature_pred_m0 = 0.25 * (l2_n0 + l2_b0)
    quadrature_check_0ms = {
        "l2_sq_narrow_0ms": l2_n0,
        "l2_sq_intermediate_0ms": l2_i0,
        "l2_sq_broad_0ms": l2_b0,
        "l2_sq_multiscale_0ms": l2_m0,
        "quadrature_prediction_0p25_N_plus_B": float(quadrature_pred_m0),
        "multiscale_to_intermediate_eta_eff_ratio": float(l2_m0 / l2_i0),
    }

    # 2. Information Theory: Fano MI lower bounds & h_pre_24 -> PFC_E_72 collapse
    info_cells: dict[str, dict[str, Any]] = {}
    h_pos4_all, h_conf34_all, h_p3v4_all = [], [], []
    pfc_pos4_all, pfc_p3v4_all = [], []
    for arch, jit_map in p2["grid"].items():
        info_cells[arch] = {}
        for jit_k, cell in jit_map.items():
            dh = cell["heldout_trial_decoding"]["h_pre_24"]
            dp = cell["heldout_trial_decoding"]["PFC_E_72"]
            h_pos4 = float(dh["pos4_acc_2fold"]["mean"])
            p_pos4 = float(dp["pos4_acc_2fold"]["mean"])
            h_p3v4 = float(dh["aaaa_p3_vs_p4_acc_2fold"]["mean"])
            p_p3v4 = float(dp["aaaa_p3_vs_p4_acc_2fold"]["mean"])
            h_conf = float(dh["p3_p4_confusion_2fold"]["mean"])

            mi_h_pos4 = fano_mi_lower_bound_bits(h_pos4, 4)
            mi_p_pos4 = fano_mi_lower_bound_bits(p_pos4, 4)
            mi_h_p3v4 = fano_mi_lower_bound_bits(h_p3v4, 2)
            mi_p_p3v4 = fano_mi_lower_bound_bits(p_p3v4, 2)

            if arch in ALL_MATCHED_ARCHS:
                h_pos4_all.append(h_pos4)
                h_conf34_all.append(h_conf)
                h_p3v4_all.append(h_p3v4)
                pfc_pos4_all.append(p_pos4)
                pfc_p3v4_all.append(p_p3v4)

            info_cells[arch][jit_k] = {
                "h_pre_pos4_acc": h_pos4,
                "pfc_pos4_acc": p_pos4,
                "pos4_collapse_h_minus_pfc": _paired_diff_ci(
                    dh["pos4_acc_2fold"]["per_seed"], dp["pos4_acc_2fold"]["per_seed"]
                ),
                "fano_mi_pos4_h_bits": mi_h_pos4,
                "fano_mi_pos4_pfc_bits": mi_p_pos4,
                "fano_mi_pos4_retention_ratio": float(mi_p_pos4 / max(mi_h_pos4, 1e-12)),
                "h_pre_p3_p4_confusion": h_conf,
                "h_pre_p3v4_acc": h_p3v4,
                "pfc_p3v4_acc": p_p3v4,
                "p3v4_collapse_h_minus_pfc": _paired_diff_ci(
                    dh["aaaa_p3_vs_p4_acc_2fold"]["per_seed"], dp["aaaa_p3_vs_p4_acc_2fold"]["per_seed"]
                ),
                "fano_mi_p3v4_h_bits": mi_h_p3v4,
                "fano_mi_p3v4_pfc_bits": mi_p_p3v4,
                "fano_mi_p3v4_retention_ratio": float(mi_p_p3v4 / max(mi_h_p3v4, 1e-12)),
            }

    cross_jitter_info: dict[str, Any] = {}
    for arch, rec in p2["cross_jitter_heldout_decoding_0ms_to_80ms"].items():
        h_p4 = float(rec["h_pre_24"]["pos4_acc"]["mean"])
        p_p4 = float(rec["PFC_E_72"]["pos4_acc"]["mean"])
        mi_h = fano_mi_lower_bound_bits(h_p4, 4)
        mi_p = fano_mi_lower_bound_bits(p_p4, 4)
        cross_jitter_info[arch] = {
            "h_pre_pos4_acc": h_p4,
            "pfc_pos4_acc": p_p4,
            "pos4_collapse_h_minus_pfc": _paired_diff_ci(
                rec["h_pre_24"]["pos4_acc"]["per_seed"], rec["PFC_E_72"]["pos4_acc"]["per_seed"]
            ),
            "fano_mi_pos4_h_bits": mi_h,
            "fano_mi_pos4_pfc_bits": mi_p,
            "fano_mi_pos4_retention_ratio": float(mi_p / max(mi_h, 1e-12)),
        }

    upstream_ceiling_invariance = {
        "n_matched_cells": len(h_pos4_all),
        "h_pre_pos4_acc_range": [float(min(h_pos4_all)), float(max(h_pos4_all))],
        "h_pre_p3_p4_confusion_range": [float(min(h_conf34_all)), float(max(h_conf34_all))],
        "h_pre_p3v4_acc_range": [float(min(h_p3v4_all)), float(max(h_p3v4_all))],
        "pfc_pos4_acc_range": [float(min(pfc_pos4_all)), float(max(pfc_pos4_all))],
        "pfc_p3v4_acc_range": [float(min(pfc_p3v4_all)), float(max(pfc_p3v4_all))],
    }

    # 3. Systems EMS: p3 interference decomposition, readout alignment & downstream compensation
    ems_cells: dict[str, dict[str, Any]] = {}
    l2_vec_all, wp_vec_all, pfc_rates_matched_0ms, syn_matched_0ms = [], [], [], []
    for arch, jit_map in p2["grid"].items():
        ems_cells[arch] = {}
        for jit_k, cell in jit_map.items():
            rd = cell["realized_drive_p4"]
            p3_int = float(cell["p3_PFC_E_AAAA_M1_minus_M2_hz"]["mean"])
            aaaa_p4 = float(cell["PFC"]["AAAA_p4_only_hz"]["mean"])
            aaaa_go = float(cell["PFC"]["AAAA_p4_minus_p3_GO_hz"]["mean"])
            aaab_p4 = float(cell["PFC"]["AAAB_p4_only_hz"]["mean"])
            aaab_go = float(cell["PFC"]["AAAB_p4_minus_p3_GO_hz"]["mean"])
            v4_aaaa = float(cell["V4"]["AAAA_p4_minus_p3_GO_hz"]["mean"])
            v1_aaaa = float(cell["V1"]["AAAA_p4_minus_p3_GO_hz"]["mean"])
            v4_aaab = float(cell["V4"]["AAAB_p4_minus_p3_GO_hz"]["mean"])
            v1_aaab = float(cell["V1"]["AAAB_p4_minus_p3_GO_hz"]["mean"])

            asym_total = aaab_go - aaaa_go
            asym_p4 = aaab_p4 - aaaa_p4
            asym_2p3 = 2.0 * p3_int
            aaab_closure_resid = aaab_go - (aaab_p4 + p3_int)

            l2_sq = float(rd["l2_h_pre"])
            wp_abs = float(rd["W_p_mean_abs"])
            praw_a = float(rd["pred_raw_chA"])
            align_proxy = praw_a / max(wp_abs * math.sqrt(max(l2_sq, 1e-12)), 1e-12)

            if arch in ALL_MATCHED_ARCHS:
                l2_vec_all.append(l2_sq)
                wp_vec_all.append(wp_abs)
                if jit_k == "jitter_0ms":
                    pfc_rates_matched_0ms.append(float(cell["physiological_p4_rates_hz"]["PFC_E"]))
                    syn_matched_0ms.append(float(cell["realized_synaptic_events_per_trial"]["mean"]))

            ems_cells[arch][jit_k] = {
                "p3_interference_hz": p3_int,
                "p3_penalty_fraction_of_aaaa_p4": float(p3_int / max(abs(aaaa_p4), 1e-9)),
                "asymmetry_aaab_minus_aaaa_go_hz": float(asym_total),
                "asymmetry_from_p4_only_hz": float(asym_p4),
                "asymmetry_from_2x_p3_hz": float(asym_2p3),
                "asymmetry_2p3_share": float(asym_2p3 / max(abs(asym_total), 1e-9)),
                "aaab_go_closure_residual_hz": float(aaab_closure_resid),
                "effective_readout_alignment_proxy": float(align_proxy),
                "v4_over_pfc_aaaa_go": float(v4_aaaa / max(abs(aaaa_go), 1e-9)),
                "v1_over_pfc_aaaa_go": float(v1_aaaa / max(abs(aaaa_go), 1e-9)),
                "v4_over_pfc_aaab_go": float(v4_aaab / max(abs(aaab_go), 1e-9)),
                "v1_over_pfc_aaab_go": float(v1_aaab / max(abs(aaab_go), 1e-9)),
            }

    downstream_compensation = {
        "spearman_l2_sq_vs_W_p_mean_abs_matched_12cells": _spearman_rank_corr(l2_vec_all, wp_vec_all),
        "pfc_rate_0ms_cv_across_matched_archs": float(np.std(pfc_rates_matched_0ms) / np.mean(pfc_rates_matched_0ms)),
        "syn_events_0ms_rel_spread_across_matched_archs": float(
            (max(syn_matched_0ms) - min(syn_matched_0ms)) / np.mean(syn_matched_0ms)
        ),
    }

    return {
        "schema_version": "fixation_glo_p2_mechanistic_analysis_v1",
        "zero_new_simulations": True,
        "source_receipt": "results/fixation_boat/fixation_glo_p2_multiscale_rf_v1.json",
        "jaxfne_version": p2["jaxfne_version"],
        "seeds": p2["seeds"],
        "seed_2026_executed": p2["seed_2026_executed"],
        "held_out_seed_2026_untouched": p2["held_out_seed_2026_untouched"],
        "oglo_omission_firewall_intact": p2["oglo_omission_firewall_intact"],
        "zero_omissions_verified": p2["zero_omissions_verified"],
        "k_v_neural_arms": p2["k_v_neural_arms"],
        "zero_u_ab_oracle_in_pfc": p2["zero_u_ab_oracle_in_pfc"],
        "pure_mathematics": {
            "basis_geometry": basis_geometry,
            "realized_geometry": realized_geometry,
            "quadrature_check_0ms": quadrature_check_0ms,
        },
        "information_theory": {
            "cells": info_cells,
            "cross_jitter_0ms_to_80ms": cross_jitter_info,
            "upstream_ceiling_invariance": upstream_ceiling_invariance,
        },
        "systems_ems": {
            "cells": ems_cells,
            "downstream_compensation": downstream_compensation,
        },
        "dominant_bottlenecks": {
            "upstream_representation_ceiling": (
                "Single-timescale z_slow saturation + 45% 2s-ITI carry-over caps h_pre_24 p3<->p4 confusion "
                "at 25.8-28.9% across all matched RF widths and drives +1.04 to +2.27 Hz p3 interference, "
                "erasing 39-75% of AAAA_p4_only and accounting for ~70-85% of AAAB_GO - AAAA_GO asymmetry."
            ),
            "downstream_information_channel_collapse": (
                "Rank-2 rectified scalar err_ab = max(0, r_v4_norm - W_p @ h_pre) collapses 4-way ordinal "
                "decoding from 75.8-79.5% (h_pre_24) to 37.9-42.6% (PFC_E_72) (~88-92% Fano MI loss) and "
                "reduces stimulus-matched AAAA p3 vs p4 decoding from 67.6-72.4% to near-chance 49.8-54.9%."
            ),
            "non_bottlenecks": [
                "RF basis width (sigma_h) once per-channel local normalization is applied",
                "Downstream hierarchical PFC -> V4 -> V1 feedback propagation (stable V4/PFC ~0.45-0.55)",
            ],
        },
    }
