#!/usr/bin/env python3
"""LANSA P1-B: Thick-Tufted L_D=0.85 mm Joint Spiking + Physical LFP Dipole Resolution.

Pre-sealed specification: docs/programme/SPEC_P1B_MECHANISTIC_RESOLUTION_2026-12-14.md
Outputs: results/lansa_divergence/lansa_p1b_lfp_dipole_resolution_v1.json

Tests three Kirchhoff-conserving physical factors (max_kirchhoff_err < 1e-12):
  - Factor A: Electrode referencing (unipolar, guide_tube -0.80 mm, pia -0.55 mm) & 1D CSD
  - Factor B: In vivo high-conductance / I_h membrane resistivity (rm_S=10, rm_M=10, rm_D=5 kOhm*cm^2)
  - Factor C: Laminar-separated macaque circuit U4 (strong D->D & M->S, moderate S->S) vs U2
Plus graded ephaptic sweep (acute vs independently calibrated) & de-confounded W_Int_1200ms_randPhi F1 decoding.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import pathlib
import sys
import time
from typing import Any

import jax
import numpy as np
from scipy import signal

ROOT = pathlib.Path(__file__).resolve().parents[1]
JAXFNE_REPO = pathlib.Path("/mnt/d/repos/jaxfne")
for _p in (str(ROOT), str(ROOT / "scripts"), str(JAXFNE_REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import jaxfne  # noqa: E402
from jomission.laminar import apical_cable_plausibility as acp  # noqa: E402
from jomission.laminar import emergence_adex as em  # noqa: E402
from jomission.laminar import endogenous_covariance as ec  # noqa: E402
from jomission.laminar import source_geometry_factorial as sgf  # noqa: E402
from jomission.visual import build_lgn_filter_bank  # noqa: E402
from diagnose_phase7_negative_dprime import _build_tuned_w_tc  # noqa: E402
from run_lansa_herrera_phase2 import (  # noqa: E402
    _assign_orientation_and_tuning,
    _build_lgn_cortical_drive,
    _herrera_sl_map_and_metrics,
    _mean_sem,
)
from run_lansa_herrera_phase3 import _van_rossum_distance  # noqa: E402
from run_lansa_herrera_phase6_kinetics_and_joint_lfp import (  # noqa: E402
    _phase_randomize_q_surrogate,
    _with_5th_ext_slot,
)
from run_lansa_herrera_phase7_fable_p0_controls import (  # noqa: E402
    _e_layer_masks,
    _layer_band_powers,
    _null_surrogates_for_spikes,
    _seed_inference,
)
from run_lansa_p1_unified_circuit_and_ephaptic import (  # noqa: E402
    CHANNEL_ORDER_12,
    _build_8slot_variant,
    _calibrate_8slot,
    _evaluate_4comp_lfp_forward,
    _holm_adjust,
    _score_lfp_full_with_proto,
    _simulate_cached_p1,
    _split_5comp_to_4comp,
)
from run_lansa_phase8_p0_p3_window_and_ephaptic import _build_drive_with_phase, _dprime_and_acc  # noqa: E402
from run_lansa_realizability_audit_and_spiking_transfer import CHANNELS, FREQS, PROTO, _pearson  # noqa: E402

SPEC_PATH = ROOT / "docs" / "programme" / "SPEC_P1B_MECHANISTIC_RESOLUTION_2026-12-14.md"
PHASE6_JSON = ROOT / "results" / "lansa_divergence" / "lansa_herrera_phase6_kinetics_and_joint_v1.json"
OUT_JSON = ROOT / "results" / "lansa_divergence" / "lansa_p1b_lfp_dipole_resolution_v1.json"


def _sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _build_12ch_cable_operator_rm(
    *,
    rm_by_layer: dict[str, float],
    layer_weights: dict[str, float],
    n_cells: int = 50,
    seed: int = 20261214,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Build 12-channel realistic cable operator (L_D=0.85, pia-bounded L_S=0.35, L_M=0.12) + exact z=-0.80 mm ref."""
    rng = np.random.default_rng(int(seed))
    L_means = {"S": 0.35, "M": 0.12, "D": 0.85}
    d_means = {"S": 2.0, "M": 1.5, "D": 3.2}
    soma_ums = {"S": 16.0, "M": 14.0, "D": 22.0}
    z_all = np.concatenate([CHANNELS, [-0.80]])
    x_ranges = {
        ("S", "AMPA_basal"): (0.05, 0.20),
        ("S", "AMPA_tuft"): (0.70, 0.90),
        ("S", "GABA_PV"): (0.00, 0.05),
        ("S", "GABA_SST_VIP"): (0.65, 0.95),
        ("M", "AMPA_basal"): (0.05, 0.20),
        ("M", "AMPA_tuft"): (0.05, 0.25),
        ("M", "GABA_PV"): (0.00, 0.05),
        ("M", "GABA_SST_VIP"): (0.65, 0.95),
        ("D", "AMPA_basal"): (0.05, 0.20),
        ("D", "AMPA_tuft"): (0.70, 0.90),
        ("D", "GABA_PV"): (0.00, 0.05),
        ("D", "GABA_SST_VIP"): (0.65, 0.95),
    }
    K_pop = np.zeros((n_cells, CHANNELS.size, FREQS.size, len(CHANNEL_ORDER_12)), dtype=np.complex128)
    K_ref_gt = np.zeros((n_cells, 1, FREQS.size, len(CHANNEL_ORDER_12)), dtype=np.complex128)
    max_kcl = 0.0
    for mod in ("S", "M", "D"):
        z_lo, z_hi = sgf.LAYER_DEPTH_BOUNDS_MM[mod]
        z_somas = rng.uniform(z_lo, z_hi, size=n_cells)
        lengths = sgf._trunc_normal(rng, L_means[mod], 0.20 * L_means[mod], 0.6 * L_means[mod], 1.4 * L_means[mod], n_cells)
        diams = sgf._trunc_normal(rng, d_means[mod], 0.20 * d_means[mod], 1.0, 6.0, n_cells)
        lw = float(layer_weights[mod])
        rm_val = float(rm_by_layer[mod])
        for ci, (c_mod, c_comp) in enumerate(CHANNEL_ORDER_12):
            if c_mod != mod:
                continue
            lo_x, hi_x = x_ranges[(c_mod, c_comp)]
            x_arr = rng.uniform(lo_x, hi_x, size=n_cells)
            for mi in range(n_cells):
                len_use = float(lengths[mi])
                if mod == "S":
                    len_use = min(len_use, max(0.10, float(z_somas[mi]) - (-0.60)))
                K_cf, sol = acp.build_cable_lfp_kernel(
                    z_contacts_mm=z_all,
                    z_soma_mm=float(z_somas[mi]),
                    length_mm=len_use,
                    diam_um=float(diams[mi]),
                    rm_kohm_cm2=rm_val,
                    ra_ohm_cm=150.0,
                    cm_uf_cm2=1.0,
                    freqs_hz=FREQS,
                    x_syn_frac=float(x_arr[mi]),
                    soma_diam_um=float(soma_ums[mod]),
                    n_seg=32,
                    direction=-1.0,
                )
                max_kcl = max(max_kcl, float(sol["kirchhoff_err"]))
                K_pop[mi, :, :, ci] = lw * K_cf[:-1, :]
                K_ref_gt[mi, 0, :, ci] = lw * K_cf[-1, :]
    if max_kcl >= 1e-12:
        raise RuntimeError(f"Kirchhoff conservation violated: max_kcl={max_kcl}")
    return K_pop, K_ref_gt, max_kcl


def _apply_ref_mode(K_pop: np.ndarray, mode: str, K_ref_gt: np.ndarray | None = None) -> np.ndarray:
    """Apply linear electrode referencing (unipolar, exact guide_tube -0.80, pia -0.50) or 1D CSD (-d2V/dz2)."""
    if mode == "unipolar":
        return K_pop
    if mode == "guide_tube_m0.80":
        if K_ref_gt is None:
            raise ValueError("K_ref_gt is required for exact guide_tube_m0.80 referencing")
        return K_pop - K_ref_gt
    if mode == "pia_m0.50":
        idx_pia = int(np.argmin(np.abs(CHANNELS - (-0.50))))
        return K_pop - K_pop[:, idx_pia : idx_pia + 1, :, :]
    if mode == "csd":
        K_csd = np.zeros_like(K_pop)
        K_csd[:, 1:-1, :, :] = -(K_pop[:, 2:, :, :] - 2.0 * K_pop[:, 1:-1, :, :] + K_pop[:, :-2, :, :])
        K_csd[:, 0, :, :] = K_csd[:, 1, :, :]
        K_csd[:, -1, :, :] = K_csd[:, -2, :, :]
        return K_csd
    raise ValueError(f"Unknown ref mode: {mode}")


def _build_u4_laminar_separated(base_h3: dict[str, Any]) -> dict[str, Any]:
    """Factor C: U4_LaminarSeparated_Macaque (strong D->D & M->S, moderate S->S, fast S/M PV=4ms, slow D PV=8ms)."""
    sp = _build_8slot_variant(
        base_h3, w_dd_mult=1.0, exc_scale=1.0, tau_pv_m=4.0, tau_pv_d=8.0, tau_dd_slow=2.0, split_compartments=True
    )
    pre_lay = np.asarray([sp["neuron_layer"][i] for i in sp["edge_pre"]])
    post_lay = np.asarray([sp["neuron_layer"][i] for i in sp["edge_post"]])
    rec = sp["edge_receptor"]
    w = sp["edge_weight_nS"].copy()
    is_exc = (rec == 0) | (rec == 5) | (rec == 7)

    # Strong deep recurrent alpha/beta (3.0x D->D), strong feedforward gamma M->S (2.5x) & M->M (1.5x), moderate S->S (1.0x)
    w[is_exc & (pre_lay == "D") & (post_lay == "D")] *= 3.0
    w[is_exc & (pre_lay == "M") & (post_lay == "S")] *= 2.5
    w[is_exc & (pre_lay == "M") & (post_lay == "M")] *= 1.5
    sp["edge_weight_nS"] = w
    sp["receptor_tau_ms"] = (2.0, 4.0, 14.0, 8.0, 2.0, 2.0, 8.0, 2.0)
    return sp


def _eval_w_int_1200_f1_decoding(
    sp: dict[str, Any],
    lam_vec: np.ndarray,
    bank: Any,
    W_tc: np.ndarray,
    *,
    alpha_eph: float,
    n_per_class: int = 16,
) -> dict[str, float]:
    """De-confounded W_Int_1200ms_randPhi F1 quadrature orientation discrimination (matching Phase 8)."""
    dt_ms = 0.2
    duration_ms = 1200.0
    discard_ms = 200.0
    n_steps = int(round(duration_ms / dt_ms))
    discard_steps = int(round(discard_ms / dt_ms))
    eval_ms = int(round(duration_ms - discard_ms))
    ext_delay_steps = int(round(em.DELAY_MS / dt_ms))
    delays = np.full(sp["edge_pre"].size, ext_delay_steps, dtype=np.int32)
    sample_e_idx = np.concatenate([
        np.arange(sp["pop_slices"][f"{lay}_E"].start, sp["pop_slices"][f"{lay}_E"].start + 50, dtype=np.int32)
        for lay in em.LAYERS
    ])
    em_masks = _e_layer_masks(sp)
    I_ext0 = np.zeros(sp["n_total"], dtype=np.float32)
    eph = ec.build_eph1_operators_for_emergence_spec(sp, float(alpha_eph))
    e_all_idx = np.concatenate([
        np.arange(sp["pop_slices"][f"{lay}_E"].start, sp["pop_slices"][f"{lay}_E"].stop, dtype=np.int64)
        for lay in em.LAYERS
    ])
    w_ori = np.cos(2.0 * np.deg2rad(np.asarray(sp["neuron_theta_deg"], dtype=np.float64)[e_all_idx]))
    t_eval_s = np.arange(eval_ms, dtype=np.float64) * 1e-3
    exp_f1 = np.exp(-1j * 2.0 * math.pi * 2.0 * t_eval_s)

    rng_ph = np.random.default_rng(314159)
    scores: dict[float, list[float]] = {0.0: [], 90.0: []}
    for th in (0.0, 90.0):
        for tid in range(n_per_class):
            ph = float(rng_ph.uniform(0.0, 2.0 * math.pi))
            stim = _build_drive_with_phase(bank, W_tc, duration_ms=duration_ms, theta_deg=th, contrast=0.15, tf_hz=2.0, phase_rad=ph)
            sim = _simulate_cached_p1(
                sp["params"], n_steps=n_steps, dt_ms=dt_ms, edge_pre=sp["edge_pre"], edge_post=sp["edge_post"],
                edge_weight_nS=sp["edge_weight_nS"], edge_receptor=sp["edge_receptor"], edge_delay_steps=delays,
                receptor_reversal_mV=sp["receptor_reversal_mV"], receptor_tau_ms=tuple(sp["receptor_tau_ms"]),
                I_ext_pA=I_ext0, ext_targets=sp["ext_targets"], ext_lambda=lam_vec,
                ext_weight_nS=float(sp["ext_weight_nS"]), ext_delay_steps=ext_delay_steps,
                key=jax.random.PRNGKey(90000 + int(th) * 100 + tid), sample_e_idx=sample_e_idx,
                R_eph=eph["R_eph"], C_eph=eph["C_eph"], e_op=eph["e_op"],
                alpha_eph=float(alpha_eph), q_replay=None, record_q=False, e_layer_masks=em_masks, I_stim_1ms_pA=stim,
            )
            sp_1ms = np.asarray(sim["spikes"][discard_steps:], dtype=np.float64)[:, e_all_idx].reshape(eval_ms, 5, e_all_idx.size).sum(axis=1) * 1000.0
            f1_amp = 2.0 * np.abs(np.mean(sp_1ms * exp_f1[:, None], axis=0))
            scores[th].append(float(np.mean(f1_amp * w_ori)))

    s0 = np.asarray(scores[0.0], dtype=np.float64)
    s90 = np.asarray(scores[90.0], dtype=np.float64)
    half = n_per_class // 2
    return _dprime_and_acc(s0[:half], s90[:half], s0[half:], s90[half:])


def main() -> None:
    parser = argparse.ArgumentParser(description="LANSA P1-B: 2x2 Circuit x In-Vivo I_h rm x Referencing Dipole Resolution")
    parser.add_argument("--smoke", action="store_true", help="Run 1-seed smoke check without writing OUT_JSON")
    args = parser.parse_args()

    t0 = time.perf_counter()
    print(f"[P1-B LANSA] JAX backend: {jax.default_backend()}, jaxfne={getattr(jaxfne, '__version__', 'unknown')}", flush=True)

    p6 = json.loads(PHASE6_JSON.read_text(encoding="utf-8"))
    r_a = float(p6["conductance_integral_ratio_R_A"])
    bank = build_lgn_filter_bank(n_grid=6, dt_ms=1.0)

    dt_ms = 0.2
    duration_ms = 4000.0
    discard_ms = 500.0
    eval_s = (duration_ms - discard_ms) * 1e-3
    n_steps = int(round(duration_ms / dt_ms))
    discard_steps = int(round(discard_ms / dt_ms))
    ext_delay_steps = int(round(em.DELAY_MS / dt_ms))
    seeds_a = [0] if args.smoke else list(range(8))
    seeds_b = [0] if args.smoke else list(range(5))

    base_spec = em.build_independent_column_spec(include_vip=True, n_total=1350, seed=0)
    spec_h3 = _with_5th_ext_slot(_assign_orientation_and_tuning(base_spec, like_to_like=True, rec_balance=True), tau_ext_ms=2.0)

    n_e_counts = {lay: float(spec_h3["pop_slices"][f"{lay}_E"].stop - spec_h3["pop_slices"][f"{lay}_E"].start) for lay in ("S", "M", "D")}
    mean_ne = float(np.mean(list(n_e_counts.values())))
    chen_w = {lay: n_e_counts[lay] / mean_ne for lay in ("S", "M", "D")}

    K_invitro, K_gt_iv, kcl_iv = _build_12ch_cable_operator_rm(rm_by_layer={"S": 20.0, "M": 20.0, "D": 20.0}, layer_weights=chen_w)
    K_invivo, K_gt_ih, kcl_ih = _build_12ch_cable_operator_rm(rm_by_layer={"S": 10.0, "M": 10.0, "D": 5.0}, layer_weights=chen_w)
    print(f"[P1-B LANSA] Kirchhoff max err: in_vitro={kcl_iv:.2e}, in_vivo_Ih={kcl_ih:.2e}", flush=True)

    ref_modes = ("unipolar", "guide_tube_m0.80", "pia_m0.50", "csd")
    op_bank: dict[str, dict[str, np.ndarray]] = {
        "rm_invitro_20": {rmode: _apply_ref_mode(K_invitro, rmode, K_gt_iv) for rmode in ref_modes},
        "rm_invivo_Ih_5_10": {rmode: _apply_ref_mode(K_invivo, rmode, K_gt_ih) for rmode in ref_modes},
    }

    circuits = {
        "U2_LayerSpecific_Campagnola": _build_8slot_variant(spec_h3, w_dd_mult=1.8, exc_scale=r_a, tau_pv_m=4.5, tau_pv_d=7.5, tau_dd_slow=2.0),
        "U4_LaminarSeparated_Macaque": _build_u4_laminar_separated(spec_h3),
    }

    stims_c8 = [
        _build_lgn_cortical_drive(bank, spec_h3, duration_ms=duration_ms, theta_deg=0.0, contrast=0.8, tf_hz=2.0, seed=2000 + s)
        for s in seeds_a
    ]
    W_tc_ref = _build_tuned_w_tc(bank, spec_h3)

    part_a: dict[str, Any] = {}
    best_circuit = "U2_LayerSpecific_Campagnola"
    best_rm = "rm_invitro_20"
    best_ref = "unipolar"
    best_joint = -1e9

    for cname, sp in circuits.items():
        lam_pop = _calibrate_8slot(sp, alpha_eph=1.0)
        lv = np.zeros(sp["n_total"], dtype=np.float64)
        for pn, sl in sp["pop_slices"].items():
            lv[sl] = float(lam_pop[pn]) * (dt_ms / 1000.0)
        delays = np.full(sp["edge_pre"].size, ext_delay_steps, dtype=np.int32)
        sample_e_idx = np.concatenate([
            np.arange(sp["pop_slices"][f"{lay}_E"].start, sp["pop_slices"][f"{lay}_E"].start + 50, dtype=np.int32)
            for lay in em.LAYERS
        ])
        em_masks = _e_layer_masks(sp)
        I_ext0 = np.zeros(sp["n_total"], dtype=np.float32)
        eph = ec.build_eph1_operators_for_emergence_spec(sp, 1.0)

        per_seed = []
        for idx, s in enumerate(seeds_a):
            sim = _simulate_cached_p1(
                sp["params"], n_steps=n_steps, dt_ms=dt_ms, edge_pre=sp["edge_pre"], edge_post=sp["edge_post"],
                edge_weight_nS=sp["edge_weight_nS"], edge_receptor=sp["edge_receptor"], edge_delay_steps=delays,
                receptor_reversal_mV=sp["receptor_reversal_mV"], receptor_tau_ms=tuple(sp["receptor_tau_ms"]),
                I_ext_pA=I_ext0, ext_targets=sp["ext_targets"], ext_lambda=lv,
                ext_weight_nS=float(sp["ext_weight_nS"]), ext_delay_steps=ext_delay_steps,
                key=jax.random.PRNGKey(55000 + s), sample_e_idx=sample_e_idx,
                R_eph=eph["R_eph"], C_eph=eph["C_eph"], e_op=eph["e_op"],
                alpha_eph=1.0, q_replay=None, record_q=False, e_layer_masks=em_masks, I_stim_1ms_pA=stims_c8[idx][0],
            )
            sp_eval = np.asarray(sim["spikes"][discard_steps:], dtype=np.float64)
            e_idx = np.concatenate([np.arange(sp["pop_slices"][f"{lay}_E"].start, sp["pop_slices"][f"{lay}_E"].stop, dtype=np.int64) for lay in em.LAYERS])
            e_rate_hz = float(np.mean(np.sum(sp_eval[:, e_idx], axis=0)) / eval_s)
            if not np.isfinite(e_rate_hz) or e_rate_hz <= 0.0 or e_rate_hz > 50.0:
                raise RuntimeError(f"STOP rule triggered for {cname} seed={s}: e_rate={e_rate_hz}")

            bp = _layer_band_powers(sp_eval, sp, dt_ms=dt_ms)
            surr = _null_surrogates_for_spikes(bp["sp_b"], bp["layer_idx"], bp["ab_S_M_D"], bp["gm_S_M_D"], n_surr=20, jitter_ms=25.0, seed=72000 + s)
            i4_p = _split_5comp_to_4comp(sim["I_5comp_1ms"], f_tuft_ext=0.20)
            lfp_grid: dict[str, Any] = {}
            ftuft_grid: dict[str, Any] = {}
            sl_maps_seed: dict[str, Any] = {}
            f_mask_100 = (FREQS >= 4.0) & (FREQS <= 100.0)
            for rm_key, ref_dict in op_bank.items():
                lfp_grid[rm_key] = {}
                for rmode, K_op in ref_dict.items():
                    lfp_res = _evaluate_4comp_lfp_forward(i4_p, K_op, 50, discard_ms=int(discard_ms))
                    sc_e = _score_lfp_full_with_proto(lfp_res["P_endog"])
                    sc_m = _score_lfp_full_with_proto(lfp_res["P_m500"])
                    lfp_grid[rm_key][rmode] = {
                        "r_ab": float(sc_e["r_ab"]),
                        "r_gm40": float(sc_e["r_gm40"]),
                        "r_gm50": float(sc_e["r_gm50"]),
                        "ssim": float(sc_e["sl_map_ssim_vs_proto"]),
                        "m500_r_ab": float(sc_m["r_ab"]),
                        "m500_r_gm40": float(sc_m["r_gm40"]),
                    }
            for ft_val in (0.20, 0.50, 0.80):
                ft_key = f"ft_{ft_val:.2f}"
                ftuft_grid[ft_key] = {}
                i4_ft = i4_p if abs(ft_val - 0.20) < 1e-9 else _split_5comp_to_4comp(sim["I_5comp_1ms"], f_tuft_ext=ft_val)
                for rm_key in op_bank:
                    ftuft_grid[ft_key][rm_key] = {}
                    for rmode in ref_modes:
                        lfp_ft = _evaluate_4comp_lfp_forward(i4_ft, op_bank[rm_key][rmode], 50, discard_ms=int(discard_ms))
                        sc_ft = _score_lfp_full_with_proto(lfp_ft["P_endog"])
                        sc_ft_m = _score_lfp_full_with_proto(lfp_ft["P_m500"])
                        ftuft_grid[ft_key][rm_key][rmode] = {
                            "r_ab": float(sc_ft["r_ab"]),
                            "r_gm40": float(sc_ft["r_gm40"]),
                            "r_gm50": float(sc_ft["r_gm50"]),
                            "ssim": float(sc_ft["sl_map_ssim_vs_proto"]),
                            "m500_r_ab": float(sc_ft_m["r_ab"]),
                            "m500_r_gm40": float(sc_ft_m["r_gm40"]),
                        }
                        if ft_val in (0.20, 0.50) and rmode in ("guide_tube_m0.80", "pia_m0.50"):
                            P_sub = np.maximum(lfp_ft["P_endog"][:, f_mask_100], 0.0)
                            sl_maps_seed[f"{ft_key}|{rm_key}|{rmode}"] = (P_sub / np.maximum(np.max(P_sub, axis=0, keepdims=True), 1e-30)).tolist()
            per_seed.append({
                "seed": s, "mean_E_rate_hz": e_rate_hz, **surr,
                "lfp_grid": lfp_grid, "lfp_ftuft": ftuft_grid, "_sl_maps": sl_maps_seed,
            })

        lfp_summary: dict[str, Any] = {}
        for rm_key in op_bank:
            lfp_summary[rm_key] = {}
            for rmode in ref_modes:
                lfp_summary[rm_key][rmode] = {
                    mk: _mean_sem([r["lfp_grid"][rm_key][rmode][mk] for r in per_seed])
                    for mk in ("r_ab", "r_gm40", "r_gm50", "ssim", "m500_r_ab", "m500_r_gm40")
                }
                sc_j = lfp_summary[rm_key][rmode]["r_ab"]["mean"] + lfp_summary[rm_key][rmode]["r_gm40"]["mean"]
                if sc_j > best_joint:
                    best_joint = sc_j
                    best_circuit, best_rm, best_ref = cname, rm_key, rmode

        ftuft_summary: dict[str, Any] = {}
        for ft_val in (0.20, 0.50, 0.80):
            ft_key = f"ft_{ft_val:.2f}"
            ftuft_summary[ft_key] = {}
            for rm_key in op_bank:
                ftuft_summary[ft_key][rm_key] = {}
                for rmode in ref_modes:
                    ftuft_summary[ft_key][rm_key][rmode] = {
                        mk: _mean_sem([r["lfp_ftuft"][ft_key][rm_key][rmode][mk] for r in per_seed])
                        for mk in ("r_ab", "r_gm40", "r_gm50", "ssim", "m500_r_ab", "m500_r_gm40")
                    }

        sl_maps_mean: dict[str, Any] = {}
        for map_k in per_seed[0]["_sl_maps"]:
            sl_maps_mean[map_k] = np.mean(np.stack([np.asarray(r["_sl_maps"][map_k]) for r in per_seed], axis=0), axis=0).tolist()
        for r in per_seed:
            r.pop("_sl_maps", None)
            r.pop("lfp_ftuft", None)

        sp_sum = {
            "mean_E_rate_hz": _mean_sem([r["mean_E_rate_hz"] for r in per_seed]),
            "rate_norm_D_over_S_ab": _mean_sem([r["rate_norm_D_over_S_ab"] for r in per_seed]),
            "rate_norm_M_over_D_gm": _mean_sem([r["rate_norm_M_over_D_gm"] for r in per_seed]),
            "crossover_poisson": _mean_sem([r["band_specificity_crossover_poisson"] for r in per_seed]),
        }
        part_a[cname] = {"spiking": sp_sum, "lfp_2x2": lfp_summary, "lfp_ftuft_sweep": ftuft_summary, "sl_maps_mean_4_100hz": sl_maps_mean, "per_seed": per_seed}
        print(
            f"  [P1-B] {cname}: E={sp_sum['mean_E_rate_hz']['mean']:.2f}Hz, "
            f"rn_D/S={sp_sum['rate_norm_D_over_S_ab']['mean']:.3f}, xover={sp_sum['crossover_poisson']['mean']:.3f}",
            flush=True,
        )
        for rm_key in op_bank:
            for rmode in ref_modes:
                g = lfp_summary[rm_key][rmode]
                print(
                    f"    {rm_key} | {rmode}: r_ab={g['r_ab']['mean']:+.3f}, r_gm40={g['r_gm40']['mean']:+.3f}, "
                    f"m500={g['m500_r_ab']['mean']:+.3f}/{g['m500_r_gm40']['mean']:+.3f}",
                    flush=True,
                )
        for ft_key in ("ft_0.50", "ft_0.80"):
            for rmode in ("guide_tube_m0.80", "pia_m0.50"):
                g_ft = ftuft_summary[ft_key]["rm_invivo_Ih_5_10"][rmode]
                print(
                    f"    {ft_key} rm_invivo_Ih_5_10 | {rmode}: r_ab={g_ft['r_ab']['mean']:+.3f}, "
                    f"r_gm40={g_ft['r_gm40']['mean']:+.3f}, ssim={g_ft['ssim']['mean']:+.3f}",
                    flush=True,
                )

    # Part B: Graded Ephaptic + W_Int_1200ms_randPhi F1 Decoding on best_circuit
    print(f"[P1-B LANSA] Part B ephaptic + F1 decoding on {best_circuit} ({best_rm}, {best_ref})...", flush=True)
    sp_best = circuits[best_circuit]
    K_best = op_bank[best_rm][best_ref]
    alphas = [0.0, 0.25, 0.5, 0.75, 1.0]
    lam_alpha0 = _calibrate_8slot(sp_best, alpha_eph=0.0)

    def _run_eph_b(mode: str) -> dict[str, Any]:
        arms: dict[str, Any] = {}
        base_sp: list[np.ndarray] = []
        q_a1: list[np.ndarray] = []
        for a_val in alphas:
            lam_use = lam_alpha0 if mode == "acute_fixed_alpha0" else _calibrate_8slot(sp_best, alpha_eph=a_val)
            lv = np.zeros(sp_best["n_total"], dtype=np.float64)
            for pn, sl in sp_best["pop_slices"].items():
                lv[sl] = float(lam_use[pn]) * (dt_ms / 1000.0)
            delays = np.full(sp_best["edge_pre"].size, ext_delay_steps, dtype=np.int32)
            sample_e_idx = np.concatenate([np.arange(sp_best["pop_slices"][f"{lay}_E"].start, sp_best["pop_slices"][f"{lay}_E"].start + 50, dtype=np.int32) for lay in em.LAYERS])
            em_masks = _e_layer_masks(sp_best)
            I_ext0 = np.zeros(sp_best["n_total"], dtype=np.float32)
            eph = ec.build_eph1_operators_for_emergence_spec(sp_best, a_val)

            rows = []
            for idx, s in enumerate(seeds_b):
                rec_q = (mode == "acute_fixed_alpha0" and abs(a_val - 1.0) < 1e-9)
                sim = _simulate_cached_p1(
                    sp_best["params"], n_steps=n_steps, dt_ms=dt_ms, edge_pre=sp_best["edge_pre"], edge_post=sp_best["edge_post"],
                    edge_weight_nS=sp_best["edge_weight_nS"], edge_receptor=sp_best["edge_receptor"], edge_delay_steps=delays,
                    receptor_reversal_mV=sp_best["receptor_reversal_mV"], receptor_tau_ms=tuple(sp_best["receptor_tau_ms"]),
                    I_ext_pA=I_ext0, ext_targets=sp_best["ext_targets"], ext_lambda=lv,
                    ext_weight_nS=float(sp_best["ext_weight_nS"]), ext_delay_steps=ext_delay_steps,
                    key=jax.random.PRNGKey(65000 + s), sample_e_idx=sample_e_idx,
                    R_eph=eph["R_eph"], C_eph=eph["C_eph"], e_op=eph["e_op"],
                    alpha_eph=a_val, q_replay=None, record_q=rec_q, e_layer_masks=em_masks, I_stim_1ms_pA=stims_c8[idx][0],
                )
                if abs(a_val) < 1e-9:
                    base_sp.append(sim["spikes"][discard_steps:])
                    vr = 0.0
                else:
                    vr = float(_van_rossum_distance(base_sp[idx], sim["spikes"][discard_steps:], dt_ms=dt_ms, tau_ms=20.0))
                if rec_q and sim["q_hist"] is not None:
                    q_a1.append(sim["q_hist"])
                sp_eval = np.asarray(sim["spikes"][discard_steps:], dtype=np.float64)
                bp = _layer_band_powers(sp_eval, sp_best, dt_ms=dt_ms)
                surr = _null_surrogates_for_spikes(bp["sp_b"], bp["layer_idx"], bp["ab_S_M_D"], bp["gm_S_M_D"], n_surr=20, jitter_ms=25.0, seed=73000 + s)
                lfp_c = _evaluate_4comp_lfp_forward(_split_5comp_to_4comp(sim["I_5comp_1ms"], f_tuft_ext=0.20), K_best, 50, discard_ms=int(discard_ms))
                sc_c = _score_lfp_full_with_proto(lfp_c["P_endog"])
                rows.append({
                    "seed": s,
                    "E_rms_D_mV_mm": float(sim["E_rms_mV_per_mm"][2]),
                    "dV_rms_D_mV": float(sim["dV_eph_rms_mV"][2]),
                    "vr_norm_vs_alpha0": vr,
                    "rate_norm_D_over_S_ab": float(surr["rate_norm_D_over_S_ab"]),
                    "crossover_poisson": float(surr["band_specificity_crossover_poisson"]),
                    "lfp_r_ab": float(sc_c["r_ab"]),
                    "lfp_r_gm40": float(sc_c["r_gm40"]),
                })
            f1_dec = None
            if mode == "acute_fixed_alpha0" or a_val in (0.0, 0.5, 1.0):
                f1_dec = _eval_w_int_1200_f1_decoding(sp_best, lv, bank, W_tc_ref, alpha_eph=a_val, n_per_class=4 if args.smoke else 16)
            arms[f"alpha_{a_val:.2f}"] = {
                "alpha_eph": a_val,
                "summary": {k: _mean_sem([r[k] for r in rows]) for k in rows[0] if k != "seed"},
                "w_int_1200ms_randPhi_f1": f1_dec,
                "per_seed": rows,
            }
        if mode == "acute_fixed_alpha0" and q_a1:
            surr_rows = []
            for idx, s in enumerate(seeds_b):
                q_rand = _phase_randomize_q_surrogate(np.asarray(q_a1[idx]), 89000 + s)
                sim_s = _simulate_cached_p1(
                    sp_best["params"], n_steps=n_steps, dt_ms=dt_ms, edge_pre=sp_best["edge_pre"], edge_post=sp_best["edge_post"],
                    edge_weight_nS=sp_best["edge_weight_nS"], edge_receptor=sp_best["edge_receptor"], edge_delay_steps=delays,
                    receptor_reversal_mV=sp_best["receptor_reversal_mV"], receptor_tau_ms=tuple(sp_best["receptor_tau_ms"]),
                    I_ext_pA=I_ext0, ext_targets=sp_best["ext_targets"], ext_lambda=lv,
                    ext_weight_nS=float(sp_best["ext_weight_nS"]), ext_delay_steps=ext_delay_steps,
                    key=jax.random.PRNGKey(65000 + s), sample_e_idx=sample_e_idx,
                    R_eph=eph["R_eph"], C_eph=eph["C_eph"], e_op=eph["e_op"],
                    alpha_eph=1.0, q_replay=q_rand, record_q=False, e_layer_masks=em_masks, I_stim_1ms_pA=stims_c8[idx][0],
                )
                bp_s = _layer_band_powers(np.asarray(sim_s["spikes"][discard_steps:], dtype=np.float64), sp_best, dt_ms=dt_ms)
                sr_s = _null_surrogates_for_spikes(bp_s["sp_b"], bp_s["layer_idx"], bp_s["ab_S_M_D"], bp_s["gm_S_M_D"], n_surr=20, jitter_ms=25.0, seed=74000 + s)
                surr_rows.append({"seed": s, "crossover_poisson": float(sr_s["band_specificity_crossover_poisson"])})
            arms["surrogate_alpha_1.00"] = {"summary": {"crossover_poisson": _mean_sem([r["crossover_poisson"] for r in surr_rows])}, "per_seed": surr_rows}
        return arms

    acute_b = _run_eph_b("acute_fixed_alpha0")
    recal_b = _run_eph_b("recalibrated_per_alpha")
    if len(seeds_b) > 1:
        pvals_acute = [_seed_inference([r["crossover_poisson"] - b["crossover_poisson"] for r, b in zip(acute_b[f"alpha_{a:.2f}"]["per_seed"], acute_b["alpha_0.00"]["per_seed"])])["exact_sign_flip_p_two_sided"] for a in (0.25, 0.5, 0.75, 1.0)]
        pvals_recal = [_seed_inference([r["crossover_poisson"] - b["crossover_poisson"] for r, b in zip(recal_b[f"alpha_{a:.2f}"]["per_seed"], recal_b["alpha_0.00"]["per_seed"])])["exact_sign_flip_p_two_sided"] for a in (0.25, 0.5, 0.75, 1.0)]
        acute_b["holm_p_vs_alpha0"] = dict(zip(["0.25", "0.50", "0.75", "1.00"], _holm_adjust(pvals_acute)))
        recal_b["holm_p_vs_alpha0"] = dict(zip(["0.25", "0.50", "0.75", "1.00"], _holm_adjust(pvals_recal)))

    if args.smoke:
        print(f"[P1-B LANSA] Smoke PASS in {time.perf_counter() - t0:.2f}s (OUT_JSON untouched).")
        return

    out = {
        "schema_version": "lansa_p1b_lfp_dipole_resolution_v1",
        "pre_sealed_spec": str(SPEC_PATH.relative_to(ROOT)),
        "pre_sealed_spec_sha256": _sha256(SPEC_PATH),
        "runtime_s": float(time.perf_counter() - t0),
        "kirchhoff_max_err": {"in_vitro": float(kcl_iv), "in_vivo_Ih": float(kcl_ih)},
        "part_a_2x2_circuit_x_rm_x_ref": part_a,
        "selected_config": {"circuit": best_circuit, "rm_regime": best_rm, "ref_mode": best_ref},
        "part_b_ephaptic_acute": acute_b,
        "part_b_ephaptic_recalibrated": recal_b,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[P1-B LANSA] Complete in {out['runtime_s']:.2f}s -> {OUT_JSON.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
