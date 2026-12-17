#!/usr/bin/env python3
"""P7: Collective Current Eigenmodes, Passive/Replay/Closed-Loop Decomposition,
Matched Delay Isolation, Density vs. Radius Scaling, Spectral-Map Factorial & Ephaptic Strength.

Pre-sealed specification: docs/programme/SPEC_P7_COVARIANCE_MODES_PASSIVE_REPLAY_DELAYS_SCALING_2026-12-16.md
Outputs: results/lansa_divergence/lansa_p7_mechanistic_dissection_v1.json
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
from scipy.signal.windows import dpss

ROOT = pathlib.Path(__file__).resolve().parents[1]
import os as _os

for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
if _env_jaxfne := _os.environ.get("JAXFNE_REPO"):
    if _env_jaxfne not in sys.path:
        sys.path.append(_env_jaxfne)

from jomission.laminar import emergence_adex as em  # noqa: E402
from jomission.laminar import endogenous_covariance as ec  # noqa: E402
from run_lansa_herrera_phase2 import _mean_sem  # noqa: E402
from run_lansa_p1_unified_circuit_and_ephaptic import _simulate_cached_p1, _ssim_2d  # noqa: E402
from run_lansa_p4_natural_emergent_motif import _score_map_with_gm50  # noqa: E402
from run_lansa_p5_full_programme import _compute_irregularity_metrics, calibrate_rate_matched_drive  # noqa: E402
from run_lansa_p6_exact_spatial_and_ablation import (  # noqa: E402
    build_exact_4490_cable_kernels,
    build_p6_spec,
    exact_cellpair_lfp_decomposition,
)
from run_lansa_realizability_audit_and_spiking_transfer import CHANNELS, FREQS, PROTO  # noqa: E402

SPEC_PATH = ROOT / "docs" / "programme" / "SPEC_P7_COVARIANCE_MODES_PASSIVE_REPLAY_DELAYS_SCALING_2026-12-16.md"
OUT_JSON = ROOT / "results" / "lansa_divergence" / "lansa_p7_mechanistic_dissection_v1.json"

N_TOTAL = 5000
SEEDS_3 = [1001, 1002, 1003]


def _sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compute_spectral_map_metrics(P_mat: np.ndarray) -> dict[str, Any]:
    """Compute correlation, SSIM, band ratios, z_cross_mm, and normalized L2 map error vs PROTO."""
    P_pos = np.maximum(np.asarray(P_mat, dtype=np.float64), 0.0)
    f100 = (FREQS >= 4.0) & (FREQS <= 100.0)
    f_ab = (FREQS >= 10.0) & (FREQS <= 30.0)
    f_gm = (FREQS >= 40.0) & (FREQS <= 100.0)
    Y100 = PROTO[:, f100] / np.maximum(np.max(PROTO[:, f100], axis=0, keepdims=True), 1e-30)
    R_mat = P_pos / np.maximum(np.max(P_pos, axis=0, keepdims=True), 1e-30)

    sc = _score_map_with_gm50(P_pos)
    sc["ssim_100"] = _ssim_2d(R_mat[:, f100], Y100)
    sc["l2_map_err"] = float(np.sqrt(np.mean((R_mat[:, f100] - Y100) ** 2)))

    ab_prof = np.mean(R_mat[:, f_ab], axis=1)
    gm_prof = np.mean(R_mat[:, f_gm], axis=1)
    diff = ab_prof - gm_prof
    z_cross = None
    best_dist = 1e9
    for i in range(len(CHANNELS) - 1):
        if diff[i] <= 0.0 and diff[i + 1] > 0.0:
            frac = -diff[i] / max(diff[i + 1] - diff[i], 1e-12)
            zc = float(CHANNELS[i] + frac * (CHANNELS[i + 1] - CHANNELS[i]))
            if abs(zc) < best_dist:
                best_dist = abs(zc)
                z_cross = zc
    sc["z_cross_mm"] = z_cross
    return sc


def build_sigma_inf_kmatched_spec(
    sp_ref: dict[str, Any],
    x_pos: np.ndarray,
    y_pos: np.ndarray,
    z_pos: np.ndarray,
    *,
    seed: int = 1,
) -> dict[str, Any]:
    """Build uniform-connectivity (sigma_xy=inf) spec with EXACT per-(pre,post) edge counts of sp_ref."""
    rng = np.random.default_rng(20261216 + int(seed))
    sp = copy.deepcopy(sp_ref)
    pop_names = sp["pop_names"]
    pop_slices = sp["pop_slices"]
    ws = float(sp["w_rec_scale"])

    q_ee = 2.0 * ws
    q_e_inh = 3.0 * ws
    q_pv_e_sm = 5.0 * (8.0 / 4.0) * ws
    q_pv_e_d = 5.0 * (8.0 / 8.0) * ws
    q_pv_pv_sm = 5.0 * (8.0 / 4.0) * ws
    q_pv_pv_d = 5.0 * (8.0 / 8.0) * ws
    q_sst_inh = 5.0 * (8.0 / 15.0) * ws
    q_vip_inh = 5.0 * ws

    pre_list, post_list, w_list, rec_list, d3d_list, intra_list = [], [], [], [], [], []
    edge_counts: dict[str, int] = {}

    for b_pre in pop_names:
        l_pre, ct_pre = b_pre.split("_")
        s_pre = pop_slices[b_pre]
        idx_pre = np.arange(s_pre.start, s_pre.stop, dtype=np.int32)
        for b_post in pop_names:
            l_post, ct_post = b_post.split("_")
            k_target = int(sp_ref["edge_counts"].get(f"{b_pre}->{b_post}", 0))
            if k_target <= 0:
                continue
            s_post = pop_slices[b_post]
            idx_post = np.arange(s_post.start, s_post.stop, dtype=np.int32)
            n_pre, n_post = idx_pre.size, idx_post.size
            n_pairs = n_pre * n_post
            if b_pre == b_post:
                # Sample without self-loops
                all_flat = np.arange(n_pairs, dtype=np.int64)
                valid_flat = all_flat[(all_flat // n_post) != (all_flat % n_post)]
                chosen = rng.choice(valid_flat, size=min(k_target, valid_flat.size), replace=False)
            else:
                chosen = rng.choice(n_pairs, size=min(k_target, n_pairs), replace=False)
            ii = chosen // n_post
            jj = chosen % n_post

            if ct_pre == "E":
                rec = 5 if (l_pre == "S" and l_post == "D") else 0
                w0 = q_ee if ct_post == "E" else q_e_inh
            elif ct_pre == "PV":
                rec = 6 if l_post == "D" else 1
                w0 = (q_pv_e_d if l_post == "D" else q_pv_e_sm) if ct_post == "E" else (q_pv_pv_d if l_post == "D" else q_pv_pv_sm)
            elif ct_pre == "SST":
                rec = 2
                w0 = q_sst_inh
            else:
                rec = 3
                w0 = q_vip_inh

            p_i = idx_pre[ii]
            p_j = idx_post[jj]
            d3d = np.sqrt((x_pos[p_i] - x_pos[p_j]) ** 2 + (y_pos[p_i] - y_pos[p_j]) ** 2 + (z_pos[p_i] - z_pos[p_j]) ** 2)
            pre_list.append(p_i)
            post_list.append(p_j)
            w_list.append(np.full(ii.size, w0, dtype=np.float32))
            rec_list.append(np.full(ii.size, rec, dtype=np.int32))
            d3d_list.append(d3d)
            intra_list.append(np.full(ii.size, l_pre == l_post, dtype=np.bool_))
            edge_counts[f"{b_pre}->{b_post}"] = int(ii.size)

    d3d_all = np.concatenate(d3d_list)
    is_intra = np.concatenate(intra_list)
    delay_ms = np.clip(1.0 + d3d_all / 0.15 + rng.uniform(0.0, 1.5, size=d3d_all.size), 1.0, 9.0)
    sp["edge_pre"] = np.concatenate(pre_list)
    sp["edge_post"] = np.concatenate(post_list)
    sp["edge_weight_nS"] = np.concatenate(w_list)
    sp["edge_receptor"] = np.concatenate(rec_list)
    sp["edge_delay_steps"] = np.maximum(1, np.rint(delay_ms / 0.2).astype(np.int32))
    sp["edge_counts"] = edge_counts
    sp["delay_stats_ms"] = {
        "min_ms": float(delay_ms.min()),
        "mean_ms": float(delay_ms.mean()),
        "std_ms": float(delay_ms.std()),
        "max_ms": float(delay_ms.max()),
        "intra_mean_ms": float(delay_ms[is_intra].mean()) if np.any(is_intra) else 0.0,
        "inter_mean_ms": float(delay_ms[~is_intra].mean()) if np.any(~is_intra) else 0.0,
    }
    return sp


def build_delay_variant_spec(sp_base: dict[str, Any], *, mode: str, seed: int = 1) -> dict[str, Any]:
    """Create matched delay-isolation variants preserving exact connectivity and weights."""
    sp = copy.deepcopy(sp_base)
    n_edges = sp["edge_pre"].size
    nlay = np.asarray(sp["neuron_layer"])
    is_intra = nlay[sp["edge_pre"]] == nlay[sp["edge_post"]]

    if mode == "det_2ms":
        dsteps = np.full(n_edges, 10, dtype=np.int32)
    elif mode == "det_lam":
        dsteps = np.where(is_intra, 18, 24).astype(np.int32)  # 3.6 ms intra, 4.8 ms inter
    elif mode == "shuffled_strat":
        rng = np.random.default_rng(20261216 + int(seed))
        dsteps = np.asarray(sp_base["edge_delay_steps"], dtype=np.int32).copy()
        dsteps[is_intra] = rng.permutation(dsteps[is_intra])
        dsteps[~is_intra] = rng.permutation(dsteps[~is_intra])
    else:
        raise ValueError(f"Unknown delay mode={mode}")

    delay_ms = dsteps.astype(np.float64) * 0.2
    sp["edge_delay_steps"] = dsteps
    sp["delay_stats_ms"] = {
        "min_ms": float(delay_ms.min()),
        "mean_ms": float(delay_ms.mean()),
        "std_ms": float(delay_ms.std()),
        "max_ms": float(delay_ms.max()),
        "intra_mean_ms": float(delay_ms[is_intra].mean()) if np.any(is_intra) else 0.0,
        "inter_mean_ms": float(delay_ms[~is_intra].mean()) if np.any(~is_intra) else 0.0,
    }
    return sp


def _simulate_4490(
    sp: dict[str, Any],
    ext_hz: dict[str, float],
    all_e_idx: np.ndarray,
    seed: int,
    *,
    alpha_eph: float = 1.0,
    duration_ms: float = 5000.0,
    discard_ms: int = 1000,
) -> tuple[np.ndarray, dict[str, float], dict[str, float], dict[str, Any]]:
    dt_ms = 0.2
    n_steps = int(round(duration_ms / dt_ms))
    bin_steps = int(round(1.0 / dt_ms))
    disc_steps = discard_ms * bin_steps
    ext_delay_steps = int(round(2.0 / dt_ms))
    delays = np.asarray(sp["edge_delay_steps"], dtype=np.int32)
    lv = np.zeros(sp["n_total"], dtype=np.float64)
    for pn, sl in sp["pop_slices"].items():
        lv[sl] = float(ext_hz[pn]) * (dt_ms / 1000.0)
    eph = ec.build_eph1_operators_for_emergence_spec(sp, float(alpha_eph))
    em_masks = np.zeros((3, sp["n_total"]), dtype=np.float32)
    for li, lay in enumerate(em.LAYERS):
        em_masks[li, sp["pop_slices"][f"{lay}_E"]] = 1.0

    sim = _simulate_cached_p1(
        sp["params"], n_steps=n_steps, dt_ms=dt_ms, edge_pre=sp["edge_pre"], edge_post=sp["edge_post"],
        edge_weight_nS=sp["edge_weight_nS"], edge_receptor=sp["edge_receptor"], edge_delay_steps=delays,
        receptor_reversal_mV=sp["receptor_reversal_mV"], receptor_tau_ms=tuple(sp["receptor_tau_ms"]),
        I_ext_pA=np.zeros(sp["n_total"], dtype=np.float32), ext_targets=sp["ext_targets"],
        ext_lambda=lv, ext_weight_nS=float(sp["ext_weight_nS"]), ext_delay_steps=ext_delay_steps,
        key=jax.random.PRNGKey(71000 + int(seed)), sample_e_idx=all_e_idx,
        R_eph=eph["R_eph"], C_eph=eph["C_eph"], e_op=eph["e_op"], alpha_eph=float(alpha_eph),
        q_replay=None, record_q=False, e_layer_masks=em_masks,
        I_stim_1ms_pA=np.zeros((int(round(duration_ms)), sp["n_total"]), dtype=np.float32),
    )
    sp_eval = np.asarray(sim["spikes"][disc_steps:], dtype=np.float64)
    eval_s = sp_eval.shape[0] * (dt_ms / 1000.0)
    rates = {pn: float(np.sum(sp_eval[:, sl]) / ((sl.stop - sl.start) * eval_s)) for pn, sl in sp["pop_slices"].items()}
    irreg = _compute_irregularity_metrics(sp_eval, sp["pop_slices"], dt_ms)
    eph_stats = {
        "E_rms_mV_per_mm": [float(v) for v in sim["E_rms_mV_per_mm"]],
        "dV_eph_rms_mV": [float(v) for v in sim["dV_eph_rms_mV"]],
    }
    i5_all = np.asarray(sim["I_5comp_1ms"][discard_ms:], dtype=np.float64)
    return i5_all, rates, irreg, eph_stats


def _exact_with_map_metrics(
    i5_all: np.ndarray,
    K_exact: np.ndarray,
    n_e_layers: tuple[int, int, int],
    idx_f_proto: np.ndarray,
) -> dict[str, Any]:
    """Run exact cell-pair decomposition + spectral-map metrics (z_cross_mm, l2_map_err)."""
    # Reuse exact decomposition AND compute P_exact matrix directly for spectral-map metrics
    x_cells = i5_all[:, :, [0, 1, 3, 4]]
    T, N_E, _ = x_cells.shape
    C, F = K_exact.shape[1], K_exact.shape[2]
    tapers = dpss(1000, 2.0, Kmax=3)
    n_win = T // 1000
    n_real = float(n_win * tapers.shape[0])
    nS, nM, nD = n_e_layers
    layer_slices = (slice(0, nS), slice(nS, nS + nM), slice(nS + nM, nS + nM + nD))

    P_self = np.zeros((C, F), dtype=np.float64)
    P_layer = np.zeros((3, C, F), dtype=np.float64)
    P_exact = np.zeros((C, F), dtype=np.float64)
    S_phi_ll = np.zeros((3, 3, C, F), dtype=np.complex128)

    for wi in range(n_win):
        seg = x_cells[wi * 1000 : (wi + 1) * 1000]
        seg_c = seg - seg.mean(axis=0, keepdims=True)
        for ki in range(tapers.shape[0]):
            Q = np.fft.rfft(tapers[ki, :, None, None] * seg_c, axis=0)[idx_f_proto].transpose(1, 0, 2)
            a_i = np.einsum("ncfr,nfr->ncf", K_exact, Q)
            P_self += np.sum(a_i.real ** 2 + a_i.imag ** 2, axis=0)
            phis = [np.sum(a_i[sl], axis=0) for sl in layer_slices]
            for li in range(3):
                P_layer[li] += phis[li].real ** 2 + phis[li].imag ** 2
                for lj in range(3):
                    S_phi_ll[li, lj] += phis[li] * phis[lj].conj()
            phi_tot = phis[0] + phis[1] + phis[2]
            P_exact += phi_tot.real ** 2 + phi_tot.imag ** 2

    P_self /= n_real
    P_layer /= n_real
    P_exact /= n_real
    S_phi_ll /= n_real
    P_within = np.sum(P_layer, axis=0) - P_self
    P_between = P_exact - np.sum(P_layer, axis=0)
    closure_rel_err = float(np.max(np.abs(P_exact - (P_self + P_within + P_between))) / max(float(np.max(P_exact)), 1e-30))
    if closure_rel_err >= 1e-5:
        raise RuntimeError(f"Closure error {closure_rel_err}")

    f_ab = (FREQS >= 10.0) & (FREQS <= 30.0)
    f_gm = (FREQS >= 40.0) & (FREQS <= 100.0)
    sup_c = CHANNELS < -0.15
    S_SD = S_phi_ll[0, 2]
    coh_SD = np.abs(S_SD) / np.sqrt(np.maximum(P_layer[0] * P_layer[2], 1e-30))

    return {
        "closure_rel_err": closure_rel_err,
        "scores_exact": compute_spectral_map_metrics(P_exact),
        "scores_self": compute_spectral_map_metrics(P_self),
        "scores_self_within": compute_spectral_map_metrics(P_self + P_within),
        "power_budget": {
            "P_self_ab": float(np.mean(P_self[:, f_ab])),
            "P_within_ab": float(np.mean(P_within[:, f_ab])),
            "P_between_ab": float(np.mean(P_between[:, f_ab])),
            "P_exact_ab": float(np.mean(P_exact[:, f_ab])),
            "P_self_gm": float(np.mean(P_self[:, f_gm])),
            "P_within_gm": float(np.mean(P_within[:, f_gm])),
            "P_between_gm": float(np.mean(P_between[:, f_gm])),
            "P_exact_gm": float(np.mean(P_exact[:, f_gm])),
            "frac_within_neg_ab": float(np.mean(P_within[:, f_ab] < 0.0)),
            "frac_within_neg_gm": float(np.mean(P_within[:, f_gm] < 0.0)),
            "frac_between_neg_ab": float(np.mean(P_between[:, f_ab] < 0.0)),
            "frac_between_neg_gm": float(np.mean(P_between[:, f_gm] < 0.0)),
        },
        "sd_cross_spectrum_sup": {
            "coherency_ab": float(np.mean(coh_SD[sup_c][:, f_ab])),
            "coherency_gm": float(np.mean(coh_SD[sup_c][:, f_gm])),
            "phase_ab_deg": float(np.degrees(np.angle(np.mean(S_SD[sup_c][:, f_ab])))),
            "phase_gm_deg": float(np.degrees(np.angle(np.mean(S_SD[sup_c][:, f_gm])))),
        },
        "_P_exact": P_exact,
    }


def collective_mode_decomposition(
    i5_all: np.ndarray,
    K_exact: np.ndarray,
    n_e_layers: tuple[int, int, int],
    idx_f_proto: np.ndarray,
) -> dict[str, Any]:
    """Exact thin-SVD collective eigenmode decomposition + Hermitian PSD audit."""
    x_cells = i5_all[:, :, [0, 1, 3, 4]]
    T, N_E, _ = x_cells.shape
    C, F = K_exact.shape[1], K_exact.shape[2]
    tapers = dpss(1000, 2.0, Kmax=3)
    n_win = T // 1000
    n_real = n_win * tapers.shape[0]
    nS, nM, nD = n_e_layers
    sl_S, sl_M, sl_D = slice(0, nS), slice(nS, nS + nM), slice(nS + nM, nS + nM + nD)

    Q_all = np.zeros((n_real, N_E, F, 4), dtype=np.complex128)
    ri_idx = 0
    for wi in range(n_win):
        seg = x_cells[wi * 1000 : (wi + 1) * 1000]
        seg_c = seg - seg.mean(axis=0, keepdims=True)
        for ki in range(tapers.shape[0]):
            Q_all[ri_idx] = np.fft.rfft(tapers[ki, :, None, None] * seg_c, axis=0)[idx_f_proto].transpose(1, 0, 2)
            ri_idx += 1

    P_m1 = np.zeros((C, F), dtype=np.float64)
    P_top3 = np.zeros((C, F), dtype=np.float64)
    P_res = np.zeros((C, F), dtype=np.float64)
    P_tot_svd = np.zeros((C, F), dtype=np.float64)

    src_var_m1 = np.zeros(F, dtype=np.float64)
    src_var_top3 = np.zeros(F, dtype=np.float64)
    pr_f = np.zeros(F, dtype=np.float64)
    lfp_frac_m1 = np.zeros(F, dtype=np.float64)
    lfp_frac_top3 = np.zeros(F, dtype=np.float64)
    m1_layer_frac = np.zeros((F, 3), dtype=np.float64)
    m1_rec_frac = np.zeros((F, 4), dtype=np.float64)
    min_psd_ratio = 1.0

    for fi in range(F):
        Q_f = Q_all[:, :, fi, :].reshape(n_real, -1).T  # [4*N_E, n_real]
        G = (Q_f.conj().T @ Q_f) / float(n_real)
        eigs = np.linalg.eigvalsh(G)
        min_psd_ratio = min(min_psd_ratio, float(np.min(eigs) / max(float(np.max(eigs)), 1e-30)))

        U, svals, _ = np.linalg.svd(Q_f, full_matrices=False)
        lam = (svals ** 2) / float(n_real)
        lam_sum = max(float(np.sum(lam)), 1e-30)
        src_var_m1[fi] = float(lam[0] / lam_sum)
        src_var_top3[fi] = float(np.sum(lam[:3]) / lam_sum)
        pr_f[fi] = float((lam_sum ** 2) / max(float(np.sum(lam ** 2)), 1e-30))

        U_4 = U.reshape(N_E, 4, n_real)
        u1 = U_4[:, :, 0]
        u1_pow = u1.real ** 2 + u1.imag ** 2
        m1_layer_frac[fi, 0] = float(np.sum(u1_pow[sl_S]))
        m1_layer_frac[fi, 1] = float(np.sum(u1_pow[sl_M]))
        m1_layer_frac[fi, 2] = float(np.sum(u1_pow[sl_D]))
        m1_rec_frac[fi] = np.sum(u1_pow, axis=0)

        phi_m = np.einsum("ncr,nrm->cm", K_exact[:, :, fi, :], U_4)  # [C, n_real]
        P_mode = lam[None, :] * (phi_m.real ** 2 + phi_m.imag ** 2)
        P_m1[:, fi] = P_mode[:, 0]
        P_top3[:, fi] = np.sum(P_mode[:, :3], axis=1)
        P_res[:, fi] = np.sum(P_mode[:, 3:], axis=1)
        P_tot_svd[:, fi] = np.sum(P_mode, axis=1)

        tot_c = max(float(np.sum(P_tot_svd[:, fi])), 1e-30)
        lfp_frac_m1[fi] = float(np.sum(P_m1[:, fi]) / tot_c)
        lfp_frac_top3[fi] = float(np.sum(P_top3[:, fi]) / tot_c)

    if min_psd_ratio < -1e-10:
        raise RuntimeError(f"Gram matrix PSD check failed: min_psd_ratio={min_psd_ratio}")

    f_ab = (FREQS >= 10.0) & (FREQS <= 30.0)
    f_gm = (FREQS >= 40.0) & (FREQS <= 100.0)
    return {
        "min_psd_ratio": min_psd_ratio,
        "mode_sum_P_tot": P_tot_svd,
        "ab": {
            "src_var_m1": float(np.mean(src_var_m1[f_ab])),
            "src_var_top3": float(np.mean(src_var_top3[f_ab])),
            "pr": float(np.mean(pr_f[f_ab])),
            "lfp_frac_m1": float(np.mean(lfp_frac_m1[f_ab])),
            "lfp_frac_top3": float(np.mean(lfp_frac_top3[f_ab])),
            "m1_layer_SMD": [float(v) for v in np.mean(m1_layer_frac[f_ab], axis=0)],
            "m1_rec_4": [float(v) for v in np.mean(m1_rec_frac[f_ab], axis=0)],
        },
        "gm": {
            "src_var_m1": float(np.mean(src_var_m1[f_gm])),
            "src_var_top3": float(np.mean(src_var_top3[f_gm])),
            "pr": float(np.mean(pr_f[f_gm])),
            "lfp_frac_m1": float(np.mean(lfp_frac_m1[f_gm])),
            "lfp_frac_top3": float(np.mean(lfp_frac_top3[f_gm])),
            "m1_layer_SMD": [float(v) for v in np.mean(m1_layer_frac[f_gm], axis=0)],
            "m1_rec_4": [float(v) for v in np.mean(m1_rec_frac[f_gm], axis=0)],
        },
        "scores_m1": compute_spectral_map_metrics(P_m1),
        "scores_top3": compute_spectral_map_metrics(P_top3),
        "scores_residual": compute_spectral_map_metrics(P_res),
    }


def passive_shot_noise_exact_lfp(
    sp: dict[str, Any],
    rates_hz: dict[str, float],
    K_exact: np.ndarray,
    n_e_layers: tuple[int, int, int],
) -> dict[str, Any]:
    """Exact Stage L0 independent Poisson shot noise projected through exact 4,490-cell cable kernels."""
    taus_12 = {
        ("S", 0): 2.0, ("S", 1): 2.0, ("S", 2): float(sp["receptor_tau_ms"][1]), ("S", 3): float(sp["receptor_tau_ms"][2]),
        ("M", 0): 2.0, ("M", 1): 2.0, ("M", 2): float(sp["receptor_tau_ms"][1]), ("M", 3): float(sp["receptor_tau_ms"][2]),
        ("D", 0): 2.0, ("D", 1): 2.0, ("D", 2): float(sp["receptor_tau_ms"][6]), ("D", 3): float(sp["receptor_tau_ms"][2]),
    }
    ws = float(sp["w_rec_scale"])
    omega = 2.0 * math.pi * (FREQS / 1000.0)  # rad/ms
    nS, nM, nD = n_e_layers
    layer_slices = {"S": slice(0, nS), "M": slice(nS, nS + nM), "D": slice(nS + nM, nS + nM + nD)}

    P_shot = np.zeros((K_exact.shape[1], FREQS.size), dtype=np.float64)
    for lay in em.LAYERS:
        n_post = int(sp["counts"][f"{lay}_E"])
        sl = layer_slices[lay]
        K_l = K_exact[sl]  # [n_l, C, F, 4]
        k_l2 = np.sum(K_l.real ** 2 + K_l.imag ** 2, axis=0)  # [C, F, 4]
        for ri in range(4):
            dv = 58.0 if ri < 2 else 22.0
            s_shot_f = np.zeros(FREQS.size, dtype=np.float64)
            for pname_pre in sp["pop_names"]:
                l_pre, ct_pre = pname_pre.split("_")
                if ri < 2 and ct_pre != "E":
                    continue
                if ri == 1 and not (l_pre == "S" and lay == "D"):
                    continue
                if ri == 0 and (l_pre == "S" and lay == "D"):
                    continue
                if ri == 2 and ct_pre != "PV":
                    continue
                if ri == 3 and ct_pre not in ("SST", "VIP"):
                    continue
                k_in = float(sp["edge_counts"].get(f"{pname_pre}->{lay}_E", 0)) / float(n_post)
                if k_in <= 0.0:
                    continue
                if ri < 2:
                    w_syn = 2.0 * ws
                    tau_pre = 2.0
                elif ri == 2:
                    tau_pre = float(taus_12[(lay, 2)])
                    w_syn = 5.0 * (8.0 / tau_pre) * ws
                elif ct_pre == "SST":
                    tau_pre = float(taus_12[(lay, 3)])
                    w_syn = 5.0 * (8.0 / 15.0) * ws
                else:
                    tau_pre = float(sp["receptor_tau_ms"][3])
                    w_syn = 5.0 * ws
                # Discrete 1-ms binned exponential filter transfer |H(omega)|^2
                z_pole = np.exp(-1.0 / tau_pre - 1j * omega)
                h2 = (w_syn * dv) ** 2 / (np.abs(1.0 - z_pole) ** 2)
                s_shot_f += k_in * (float(rates_hz[pname_pre]) * 0.001) * h2
            P_shot += k_l2[:, :, ri] * s_shot_f[None, :]

    f_ab = (FREQS >= 10.0) & (FREQS <= 30.0)
    f_gm = (FREQS >= 40.0) & (FREQS <= 100.0)
    return {
        "scores": compute_spectral_map_metrics(P_shot),
        "P_ab": float(np.mean(P_shot[:, f_ab])),
        "P_gm": float(np.mean(P_shot[:, f_gm])),
    }


def replay_ladder_from_currents(
    i5_all: np.ndarray,
    K_exact: np.ndarray,
    n_e_layers: tuple[int, int, int],
    idx_f_proto: np.ndarray,
    seed: int,
) -> dict[str, Any]:
    """Compute Stage L1 (independent per-cell shift) and L2 (per-layer shift) replays."""
    rng = np.random.default_rng(20261216 + int(seed))
    T, N_E, _ = i5_all.shape

    i5_indep = np.empty_like(i5_all)
    shifts_i = rng.integers(0, T, size=N_E)
    for i in range(N_E):
        i5_indep[:, i, :] = np.roll(i5_all[:, i, :], int(shifts_i[i]), axis=0)
    l1 = _exact_with_map_metrics(i5_indep, K_exact, n_e_layers, idx_f_proto)
    del i5_indep

    nS, nM, nD = n_e_layers
    i5_within = np.empty_like(i5_all)
    shifts_l = rng.integers(0, T, size=3)
    for sl, sh in zip((slice(0, nS), slice(nS, nS + nM), slice(nS + nM, nS + nM + nD)), shifts_l):
        i5_within[:, sl, :] = np.roll(i5_all[:, sl, :], int(sh), axis=0)
    l2 = _exact_with_map_metrics(i5_within, K_exact, n_e_layers, idx_f_proto)
    del i5_within
    return {
        "L1_indep_replay": {"scores": l1["scores_exact"], "power_budget": l1["power_budget"]},
        "L2_within_replay": {"scores": l2["scores_exact"], "power_budget": l2["power_budget"]},
    }


def density_and_radius_scaling(
    i5_all: np.ndarray,
    K_exact: np.ndarray,
    K_no_falloff: np.ndarray,
    r_xy: np.ndarray,
    idx_f_proto: np.ndarray,
    seed: int,
) -> dict[str, Any]:
    """Compute fixed-R density scaling (5 draws/level) and radius scaling WITH/WITHOUT 1/r falloff."""
    rng = np.random.default_rng(20261216 + int(seed))
    x_cells = i5_all[:, :, [0, 1, 3, 4]]
    T, N_E, _ = x_cells.shape
    C, F = K_exact.shape[1], K_exact.shape[2]
    tapers = dpss(1000, 2.0, Kmax=3)
    n_win = T // 1000
    n_real = n_win * tapers.shape[0]
    f_ab = (FREQS >= 10.0) & (FREQS <= 30.0)
    f_gm = (FREQS >= 40.0) & (FREQS <= 100.0)

    a_fall = np.zeros((n_real, N_E, C, F), dtype=np.complex64)
    a_nofall = np.zeros((n_real, N_E, C, F), dtype=np.complex64)
    ri_idx = 0
    for wi in range(n_win):
        seg = x_cells[wi * 1000 : (wi + 1) * 1000]
        seg_c = seg - seg.mean(axis=0, keepdims=True)
        for ki in range(tapers.shape[0]):
            Q = np.fft.rfft(tapers[ki, :, None, None] * seg_c, axis=0)[idx_f_proto].transpose(1, 0, 2)
            a_fall[ri_idx] = np.einsum("ncfr,nfr->ncf", K_exact, Q).astype(np.complex64)
            a_nofall[ri_idx] = np.einsum("ncfr,nfr->ncf", K_no_falloff, Q).astype(np.complex64)
            ri_idx += 1

    def _eval_mask(arr: np.ndarray, mask: np.ndarray) -> tuple[float, float, float, float]:
        sub = arr[:, mask, :, :]
        ps = np.mean(np.sum(sub.real ** 2 + sub.imag ** 2, axis=1), axis=0)
        phi = np.sum(sub, axis=1)
        pe = np.mean(phi.real ** 2 + phi.imag ** 2, axis=0)
        pc = pe - ps
        return (
            float(np.mean(ps[:, f_ab])),
            float(np.mean(pc[:, f_ab])),
            float(np.mean(ps[:, f_gm])),
            float(np.mean(pc[:, f_gm])),
        )

    # 1. Fixed-R density scaling
    dens_rows = []
    for frac in (0.2, 0.4, 0.6, 0.8, 1.0):
        n_sub = max(10, int(round(frac * N_E)))
        n_draws = 1 if frac == 1.0 else 5
        vals = []
        for _ in range(n_draws):
            idx = np.arange(N_E) if frac == 1.0 else rng.choice(N_E, size=n_sub, replace=False)
            vals.append(_eval_mask(a_fall, idx))
        arr_v = np.mean(vals, axis=0)
        dens_rows.append({
            "frac": float(frac), "n_e": n_sub,
            "P_self_ab": float(arr_v[0]), "P_coh_ab": float(arr_v[1]),
            "P_self_gm": float(arr_v[2]), "P_coh_gm": float(arr_v[3]),
        })
    ns_d = np.array([r["n_e"] for r in dens_rows], dtype=np.float64)
    beta_self_dens_ab = float(np.polyfit(np.log(ns_d), np.log([r["P_self_ab"] for r in dens_rows]), 1)[0])
    beta_self_dens_gm = float(np.polyfit(np.log(ns_d), np.log([r["P_self_gm"] for r in dens_rows]), 1)[0])
    pc_ab_d = np.array([r["P_coh_ab"] for r in dens_rows])
    pc_gm_d = np.array([r["P_coh_gm"] for r in dens_rows])
    beta_coh_dens_ab = float(np.polyfit(np.log(ns_d), np.log(pc_ab_d), 1)[0]) if np.all(pc_ab_d > 0) else None
    beta_coh_dens_gm = float(np.polyfit(np.log(ns_d), np.log(pc_gm_d), 1)[0]) if np.all(pc_gm_d > 0) else None

    # 2. Radius scaling WITH and WITHOUT 3D radial volume-conductor falloff
    rad_fall, rad_nofall = [], []
    for r_mm in (0.20, 0.35, 0.50, 0.65, 0.80):
        rmask = r_xy <= r_mm
        n_r = int(np.sum(rmask))
        vf = _eval_mask(a_fall, rmask)
        vn = _eval_mask(a_nofall, rmask)
        rad_fall.append({"r_mm": r_mm, "n_e": n_r, "P_self_ab": vf[0], "P_coh_ab": vf[1], "P_self_gm": vf[2], "P_coh_gm": vf[3]})
        rad_nofall.append({"r_mm": r_mm, "n_e": n_r, "P_self_ab": vn[0], "P_coh_ab": vn[1], "P_self_gm": vn[2], "P_coh_gm": vn[3]})

    def _fit_beta(rows: list[dict[str, Any]], key: str) -> float | None:
        ns = np.array([r["n_e"] for r in rows], dtype=np.float64)
        ys = np.array([r[key] for r in rows], dtype=np.float64)
        return float(np.polyfit(np.log(ns), np.log(ys), 1)[0]) if np.all(ys > 0) else None

    del a_fall, a_nofall
    return {
        "density_rows": dens_rows,
        "beta_self_dens_ab": beta_self_dens_ab,
        "beta_self_dens_gm": beta_self_dens_gm,
        "beta_coh_dens_ab": beta_coh_dens_ab,
        "beta_coh_dens_gm": beta_coh_dens_gm,
        "radius_with_falloff": rad_fall,
        "radius_no_falloff": rad_nofall,
        "beta_coh_rad_fall_ab": _fit_beta(rad_fall, "P_coh_ab"),
        "beta_coh_rad_fall_gm": _fit_beta(rad_fall, "P_coh_gm"),
        "beta_coh_rad_nofall_ab": _fit_beta(rad_nofall, "P_coh_ab"),
        "beta_coh_rad_nofall_gm": _fit_beta(rad_nofall, "P_coh_gm"),
    }


def _agg_seed_dicts(per_seed: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate numeric dict metrics (mean/sem) across seeds; handle optional z_cross_mm."""
    out: dict[str, Any] = {}
    for k in per_seed[0]:
        vals = [p[k] for p in per_seed if p[k] is not None]
        if not vals:
            out[k] = None
        elif isinstance(vals[0], dict):
            out[k] = _agg_seed_dicts(vals)
        elif isinstance(vals[0], list):
            arr = np.asarray(vals, dtype=np.float64)
            out[k] = {"mean": np.mean(arr, axis=0).tolist(), "sem": (np.std(arr, axis=0, ddof=1) / math.sqrt(len(vals)) if len(vals) > 1 else np.zeros(arr.shape[1])).tolist()}
        else:
            out[k] = _mean_sem([float(v) for v in vals])
    return out


def run_suite_condition(
    sp: dict[str, Any],
    ext_hz: dict[str, float],
    K_pia: np.ndarray,
    all_e_idx: np.ndarray,
    seeds: list[int],
    idx_f_proto: np.ndarray,
    *,
    alpha_eph: float = 1.0,
    duration_ms: float = 5000.0,
    discard_ms: int = 1000,
    do_modes: bool = False,
    do_replay_and_passive: bool = False,
    do_scaling: bool = False,
    K_no_falloff: np.ndarray | None = None,
    r_xy: np.ndarray | None = None,
    extra_kernels: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    n_e_layers = (int(sp["counts"]["S_E"]), int(sp["counts"]["M_E"]), int(sp["counts"]["D_E"]))
    seed_rows = []
    mode_rows = []
    l0_rows, l1_rows, l2_rows = [], [], []
    scale_rows = []
    extra_rows: dict[str, list[dict[str, Any]]] = {ek: [] for ek in (extra_kernels or {})}

    for s in seeds:
        i5_all, rates, irreg, eph_stats = _simulate_4490(
            sp, ext_hz, all_e_idx, s, alpha_eph=alpha_eph, duration_ms=duration_ms, discard_ms=discard_ms,
        )
        res = _exact_with_map_metrics(i5_all, K_pia, n_e_layers, idx_f_proto)
        P_ex = res.pop("_P_exact")
        seed_rows.append({
            "closure_rel_err": res["closure_rel_err"],
            "rates_hz": rates,
            "irregularity": irreg,
            "eph_stats": eph_stats,
            "scores_exact": res["scores_exact"],
            "scores_self": res["scores_self"],
            "scores_self_within": res["scores_self_within"],
            "power_budget": res["power_budget"],
            "sd_cross_spectrum_sup": res["sd_cross_spectrum_sup"],
        })
        if do_modes:
            md = collective_mode_decomposition(i5_all, K_pia, n_e_layers, idx_f_proto)
            P_svd = md.pop("mode_sum_P_tot")
            mode_err = float(np.max(np.abs(P_svd - P_ex)) / max(float(np.max(P_ex)), 1e-30))
            if mode_err >= 1e-5:
                raise RuntimeError(f"Mode sum closure failed: {mode_err}")
            md["mode_closure_rel_err"] = mode_err
            mode_rows.append(md)
        if do_replay_and_passive:
            l0_rows.append(passive_shot_noise_exact_lfp(sp, rates, K_pia, n_e_layers))
            rep = replay_ladder_from_currents(i5_all, K_pia, n_e_layers, idx_f_proto, s)
            l1_rows.append(rep["L1_indep_replay"])
            l2_rows.append(rep["L2_within_replay"])
        if do_scaling and K_no_falloff is not None and r_xy is not None:
            scale_rows.append(density_and_radius_scaling(i5_all, K_pia, K_no_falloff, r_xy, idx_f_proto, s))
        if extra_kernels:
            for ek, K_ex in extra_kernels.items():
                rex = _exact_with_map_metrics(i5_all, K_ex, n_e_layers, idx_f_proto)
                rex.pop("_P_exact")
                extra_rows[ek].append({"closure_rel_err": rex["closure_rel_err"], "scores_exact": rex["scores_exact"], "power_budget": rex["power_budget"]})
        del i5_all

    out: dict[str, Any] = {
        "n_seeds": len(seeds),
        "delay_stats_ms": sp["delay_stats_ms"],
        "max_closure_rel_err": max(p["closure_rel_err"] for p in seed_rows),
        "rates_hz": _agg_seed_dicts([p["rates_hz"] for p in seed_rows]),
        "irregularity": _agg_seed_dicts([p["irregularity"] for p in seed_rows]),
        "eph_stats": _agg_seed_dicts([p["eph_stats"] for p in seed_rows]),
        "scores_exact": _agg_seed_dicts([p["scores_exact"] for p in seed_rows]),
        "scores_self": _agg_seed_dicts([p["scores_self"] for p in seed_rows]),
        "scores_self_within": _agg_seed_dicts([p["scores_self_within"] for p in seed_rows]),
        "power_budget": _agg_seed_dicts([p["power_budget"] for p in seed_rows]),
        "sd_cross_spectrum_sup": _agg_seed_dicts([p["sd_cross_spectrum_sup"] for p in seed_rows]),
    }
    if do_modes:
        out["modes"] = {
            "max_mode_closure_rel_err": max(m["mode_closure_rel_err"] for m in mode_rows),
            "min_psd_ratio": min(m["min_psd_ratio"] for m in mode_rows),
            "ab": _agg_seed_dicts([m["ab"] for m in mode_rows]),
            "gm": _agg_seed_dicts([m["gm"] for m in mode_rows]),
            "scores_m1": _agg_seed_dicts([m["scores_m1"] for m in mode_rows]),
            "scores_top3": _agg_seed_dicts([m["scores_top3"] for m in mode_rows]),
            "scores_residual": _agg_seed_dicts([m["scores_residual"] for m in mode_rows]),
        }
    if do_replay_and_passive:
        out["replay_ladder"] = {
            "L0_passive_shot": _agg_seed_dicts(l0_rows),
            "L1_indep_replay": _agg_seed_dicts(l1_rows),
            "L2_within_replay": _agg_seed_dicts(l2_rows),
        }
    if do_scaling:
        out["scaling"] = {
            "beta_self_dens_ab": _mean_sem([r["beta_self_dens_ab"] for r in scale_rows]),
            "beta_self_dens_gm": _mean_sem([r["beta_self_dens_gm"] for r in scale_rows]),
            "beta_coh_dens_ab": _mean_sem([r["beta_coh_dens_ab"] for r in scale_rows if r["beta_coh_dens_ab"] is not None]),
            "beta_coh_dens_gm": _mean_sem([r["beta_coh_dens_gm"] for r in scale_rows if r["beta_coh_dens_gm"] is not None]),
            "beta_coh_rad_fall_ab": _mean_sem([r["beta_coh_rad_fall_ab"] for r in scale_rows if r["beta_coh_rad_fall_ab"] is not None]),
            "beta_coh_rad_fall_gm": _mean_sem([r["beta_coh_rad_fall_gm"] for r in scale_rows if r["beta_coh_rad_fall_gm"] is not None]),
            "beta_coh_rad_nofall_ab": _mean_sem([r["beta_coh_rad_nofall_ab"] for r in scale_rows if r["beta_coh_rad_nofall_ab"] is not None]),
            "beta_coh_rad_nofall_gm": _mean_sem([r["beta_coh_rad_nofall_gm"] for r in scale_rows if r["beta_coh_rad_nofall_gm"] is not None]),
            "density_rows_seed0": scale_rows[0]["density_rows"],
            "radius_with_falloff_seed0": scale_rows[0]["radius_with_falloff"],
            "radius_no_falloff_seed0": scale_rows[0]["radius_no_falloff"],
        }
    if extra_kernels:
        out["extra_kernels"] = {
            ek: {
                "max_closure_rel_err": max(p["closure_rel_err"] for p in rows),
                "scores_exact": _agg_seed_dicts([p["scores_exact"] for p in rows]),
                "power_budget": _agg_seed_dicts([p["power_budget"] for p in rows]),
            }
            for ek, rows in extra_rows.items()
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="P7 Mechanistic Dissection")
    parser.add_argument("--smoke", action="store_true", help="Fast 1-seed smoke check")
    args = parser.parse_args()

    t0 = time.time()
    f_rws_ref = np.fft.rfftfreq(1000, d=0.001)
    idx_f_proto = np.array([int(np.argmin(np.abs(f_rws_ref - fq))) for fq in FREQS], dtype=np.int64)

    sp_020, x_pos, y_pos, z_pos = build_p6_spec(sigma_xy_mm=0.20, intralaminar_pv=True, delay_mode="3d", seed=1)
    all_e_idx, K_pia_r010, _, r_xy, kcl_010 = build_exact_4490_cable_kernels(x_pos, y_pos, z_pos, sp_020, r0_mm=0.10)
    _, K_pia_nofall, _, _, kcl_nf = build_exact_4490_cable_kernels(np.zeros_like(x_pos), np.zeros_like(y_pos), z_pos, sp_020, r0_mm=0.10)
    ext_020 = calibrate_rate_matched_drive(sp_020, n_iters=8)

    sp_inf_km = build_sigma_inf_kmatched_spec(sp_020, x_pos, y_pos, z_pos, seed=1)
    ext_inf_km = calibrate_rate_matched_drive(sp_inf_km, n_iters=8)

    if args.smoke:
        print("[P7 SMOKE] Running sigma_0.20 + sigma_inf_Kmatched (modes + replay + scaling) on seed 1001...", flush=True)
        r0 = run_suite_condition(
            sp_020, ext_020, K_pia_r010, all_e_idx, [1001], idx_f_proto,
            duration_ms=3000.0, discard_ms=1000, do_modes=True, do_replay_and_passive=True, do_scaling=True,
            K_no_falloff=K_pia_nofall, r_xy=r_xy,
        )
        r_km = run_suite_condition(
            sp_inf_km, ext_inf_km, K_pia_r010, all_e_idx, [1001], idx_f_proto,
            duration_ms=3000.0, discard_ms=1000, do_modes=True,
        )
        print(f"  kcl={max(kcl_010, kcl_nf):.2e}, closure={r0['max_closure_rel_err']:.2e}, mode_closure={r0['modes']['max_mode_closure_rel_err']:.2e}, min_psd={r0['modes']['min_psd_ratio']:.2e}", flush=True)
        print(f"  sigma_0.20: exact SSIM={r0['scores_exact']['ssim_100']['mean']:+.3f} (gm={r0['scores_exact']['r_gm40']['mean']:+.3f}) | M1 LFP frac(gm)={r0['modes']['gm']['lfp_frac_m1']['mean']:.3f}, PR={r0['modes']['gm']['pr']['mean']:.2f}", flush=True)
        print(f"  L0_shot SSIM={r0['replay_ladder']['L0_passive_shot']['scores']['ssim_100']['mean']:+.3f}, L1_indep SSIM={r0['replay_ladder']['L1_indep_replay']['scores']['ssim_100']['mean']:+.3f}, L2_within SSIM={r0['replay_ladder']['L2_within_replay']['scores']['ssim_100']['mean']:+.3f}", flush=True)
        print(f"  beta_self_dens_gm={r0['scaling']['beta_self_dens_gm']['mean']:.2f}, beta_coh_dens_gm={r0['scaling']['beta_coh_dens_gm']['mean']:.2f}", flush=True)
        print(f"  sigma_inf_Kmatched: exact SSIM={r_km['scores_exact']['ssim_100']['mean']:+.3f} (gm={r_km['scores_exact']['r_gm40']['mean']:+.3f}) | M1 LFP frac(gm)={r_km['modes']['gm']['lfp_frac_m1']['mean']:.3f}", flush=True)
        print(f"  Smoke wall={time.time()-t0:.1f}s", flush=True)
        return

    # Build remaining kernels (r0 sensitivity + M_flat)
    extra_r0 = {}
    max_kcl = max(kcl_010, kcl_nf)
    for r0v in (0.02, 0.05, 0.15, 0.20):
        _, K_rv, _, _, kcl_v = build_exact_4490_cable_kernels(x_pos, y_pos, z_pos, sp_020, r0_mm=r0v)
        max_kcl = max(max_kcl, kcl_v)
        extra_r0[f"r0_{r0v:.2f}"] = K_rv
    _, K_pia_mflat, _, _, kcl_mf = build_exact_4490_cable_kernels(x_pos, y_pos, z_pos, sp_020, uniform_morph=True, r0_mm=0.10)
    max_kcl = max(max_kcl, kcl_mf)

    # =========================================================================
    # BLOCK 1 + 2 + 4: sigma_0.10, sigma_0.20, sigma_inf_Kmatched, sigma_inf_raw
    # =========================================================================
    print("[Block 1/2/4] Running spatial connectivity & mode decomposition...", flush=True)
    res_020 = run_suite_condition(
        sp_020, ext_020, K_pia_r010, all_e_idx, SEEDS_3, idx_f_proto,
        do_modes=True, do_replay_and_passive=True, do_scaling=True,
        K_no_falloff=K_pia_nofall, r_xy=r_xy, extra_kernels=extra_r0,
    )
    sp_010, _, _, _ = build_p6_spec(sigma_xy_mm=0.10, intralaminar_pv=True, delay_mode="3d", seed=1)
    ext_010 = calibrate_rate_matched_drive(sp_010, n_iters=8)
    res_010 = run_suite_condition(
        sp_010, ext_010, K_pia_r010, all_e_idx, SEEDS_3, idx_f_proto,
        do_modes=True, do_scaling=True, K_no_falloff=K_pia_nofall, r_xy=r_xy,
    )
    res_inf_km = run_suite_condition(
        sp_inf_km, ext_inf_km, K_pia_r010, all_e_idx, SEEDS_3, idx_f_proto,
        do_modes=True, do_scaling=True, K_no_falloff=K_pia_nofall, r_xy=r_xy,
    )
    sp_inf_raw, _, _, _ = build_p6_spec(sigma_xy_mm=float("inf"), intralaminar_pv=True, delay_mode="3d", seed=1)
    ext_inf_raw = calibrate_rate_matched_drive(sp_inf_raw, n_iters=8)
    res_inf_raw = run_suite_condition(
        sp_inf_raw, ext_inf_raw, K_pia_r010, all_e_idx, SEEDS_3, idx_f_proto,
        do_modes=True, do_replay_and_passive=True, do_scaling=True, K_no_falloff=K_pia_nofall, r_xy=r_xy,
    )
    block1 = {
        "sigma_0.10_raw": res_010,
        "sigma_0.20_raw": res_020,
        "sigma_inf_Kmatched": res_inf_km,
        "sigma_inf_raw": res_inf_raw,
    }
    for k, v in block1.items():
        print(f"  [{k}] exact: ab={v['scores_exact']['r_ab']['mean']:+.3f}, gm={v['scores_exact']['r_gm40']['mean']:+.3f}, SSIM={v['scores_exact']['ssim_100']['mean']:+.3f} | M1_gm_frac={v['modes']['gm']['lfp_frac_m1']['mean']:.3f}", flush=True)

    # =========================================================================
    # BLOCK 3: Delay Mean vs. Dispersion vs. Stratified Shuffle
    # =========================================================================
    print("[Block 3] Delay mean vs dispersion vs stratified shuffle...", flush=True)
    block3 = {"Del_3d_orig": res_020}
    for dkey, dmode in (("Del_det_2ms", "det_2ms"), ("Del_det_lam", "det_lam"), ("Del_shuffled_strat", "shuffled_strat")):
        sp_dv = build_delay_variant_spec(sp_020, mode=dmode, seed=1)
        block3[dkey] = run_suite_condition(sp_dv, ext_020, K_pia_r010, all_e_idx, SEEDS_3, idx_f_proto)
        print(f"  [{dkey}] gm={block3[dkey]['scores_exact']['r_gm40']['mean']:+.3f}, SSIM={block3[dkey]['scores_exact']['ssim_100']['mean']:+.3f}, l2={block3[dkey]['scores_exact']['l2_map_err']['mean']:.3f}", flush=True)

    # =========================================================================
    # BLOCK 5: Full 2x2x2 Morphology x Kinetics x PV Factorial + Peak-Matched
    # =========================================================================
    print("[Block 5] 2x2x2 Morphology x Kinetics x PV factorial...", flush=True)
    sp_kchg, _, _, _ = build_p6_spec(uniform_kinetics=True, charge_matched=True, intralaminar_pv=True, seed=1)
    ext_kchg = calibrate_rate_matched_drive(sp_kchg, n_iters=8)
    sp_pvc, _, _, _ = build_p6_spec(uniform_kinetics=False, intralaminar_pv=False, seed=1)
    ext_pvc = calibrate_rate_matched_drive(sp_pvc, n_iters=8)
    sp_kchg_pvc, _, _, _ = build_p6_spec(uniform_kinetics=True, charge_matched=True, intralaminar_pv=False, seed=1)
    ext_kchg_pvc = calibrate_rate_matched_drive(sp_kchg_pvc, n_iters=8)
    sp_kpk, _, _, _ = build_p6_spec(uniform_kinetics=True, charge_matched=False, intralaminar_pv=True, seed=1)
    ext_kpk = calibrate_rate_matched_drive(sp_kpk, n_iters=8)

    res_bio_bio_intra = run_suite_condition(sp_020, ext_020, K_pia_r010, all_e_idx, SEEDS_3, idx_f_proto, extra_kernels={"mflat": K_pia_mflat})
    res_bio_kchg_intra = run_suite_condition(sp_kchg, ext_kchg, K_pia_r010, all_e_idx, SEEDS_3, idx_f_proto, extra_kernels={"mflat": K_pia_mflat})
    res_bio_bio_cross = run_suite_condition(sp_pvc, ext_pvc, K_pia_r010, all_e_idx, SEEDS_3, idx_f_proto, extra_kernels={"mflat": K_pia_mflat})
    res_bio_kchg_cross = run_suite_condition(sp_kchg_pvc, ext_kchg_pvc, K_pia_r010, all_e_idx, SEEDS_3, idx_f_proto, extra_kernels={"mflat": K_pia_mflat})
    res_kpk = run_suite_condition(sp_kpk, ext_kpk, K_pia_r010, all_e_idx, SEEDS_3, idx_f_proto)

    def _flat_cell(res_obj: dict[str, Any]) -> dict[str, Any]:
        return {"scores_exact": res_obj["extra_kernels"]["mflat"]["scores_exact"], "power_budget": res_obj["extra_kernels"]["mflat"]["power_budget"]}

    block5_arms = {
        "MorphBio_KinBio_PVIntra": {"morph": 1, "kin": 1, "pv": 1, "scores_exact": res_bio_bio_intra["scores_exact"], "power_budget": res_bio_bio_intra["power_budget"]},
        "MorphBio_KinFlatChg_PVIntra": {"morph": 1, "kin": -1, "pv": 1, "scores_exact": res_bio_kchg_intra["scores_exact"], "power_budget": res_bio_kchg_intra["power_budget"]},
        "MorphBio_KinBio_PVCross": {"morph": 1, "kin": 1, "pv": -1, "scores_exact": res_bio_bio_cross["scores_exact"], "power_budget": res_bio_bio_cross["power_budget"]},
        "MorphBio_KinFlatChg_PVCross": {"morph": 1, "kin": -1, "pv": -1, "scores_exact": res_bio_kchg_cross["scores_exact"], "power_budget": res_bio_kchg_cross["power_budget"]},
        "MorphFlat_KinBio_PVIntra": {"morph": -1, "kin": 1, "pv": 1, **_flat_cell(res_bio_bio_intra)},
        "MorphFlat_KinFlatChg_PVIntra": {"morph": -1, "kin": -1, "pv": 1, **_flat_cell(res_bio_kchg_intra)},
        "MorphFlat_KinBio_PVCross": {"morph": -1, "kin": 1, "pv": -1, **_flat_cell(res_bio_bio_cross)},
        "MorphFlat_KinFlatChg_PVCross": {"morph": -1, "kin": -1, "pv": -1, **_flat_cell(res_bio_kchg_cross)},
        "MorphBio_KinFlatPeak_PVIntra": {"scores_exact": res_kpk["scores_exact"], "power_budget": res_kpk["power_budget"]},
    }
    fac_8 = [v for k, v in block5_arms.items() if "KinFlatPeak" not in k]
    effects = {}
    for metric in ("ssim_100", "r_gm40", "sd_gm40", "ds_ab", "l2_map_err"):
        effects[metric] = {
            "main_morph": float(np.mean([c["morph"] * c["scores_exact"][metric]["mean"] for c in fac_8]) * 2.0),
            "main_kin": float(np.mean([c["kin"] * c["scores_exact"][metric]["mean"] for c in fac_8]) * 2.0),
            "main_pv": float(np.mean([c["pv"] * c["scores_exact"][metric]["mean"] for c in fac_8]) * 2.0),
            "int_morph_kin": float(np.mean([c["morph"] * c["kin"] * c["scores_exact"][metric]["mean"] for c in fac_8]) * 2.0),
            "int_morph_pv": float(np.mean([c["morph"] * c["pv"] * c["scores_exact"][metric]["mean"] for c in fac_8]) * 2.0),
            "int_kin_pv": float(np.mean([c["kin"] * c["pv"] * c["scores_exact"][metric]["mean"] for c in fac_8]) * 2.0),
        }

    # =========================================================================
    # BLOCK 6: Physiological Ephaptic Strength Quantification
    # =========================================================================
    print("[Block 6] Ephaptic strength alpha in {0.0, 1.0, 5.0, 20.0}...", flush=True)
    block6 = {"alpha_1.0": res_020}
    for al_lbl, al_val in (("alpha_0.0", 0.0), ("alpha_5.0", 5.0), ("alpha_20.0", 20.0)):
        block6[al_lbl] = run_suite_condition(sp_020, ext_020, K_pia_r010, all_e_idx, SEEDS_3, idx_f_proto, alpha_eph=al_val)
        print(f"  [{al_lbl}] E_rms={block6[al_lbl]['eph_stats']['E_rms_mV_per_mm']['mean']} mV/mm | SSIM={block6[al_lbl]['scores_exact']['ssim_100']['mean']:+.3f}", flush=True)

    payload = {
        "schema_version": "lansa_p7_mechanistic_dissection_v1",
        "pre_sealed_spec": str(SPEC_PATH.relative_to(ROOT)),
        "pre_sealed_spec_sha256": _sha256(SPEC_PATH),
        "kirchhoff_max_err": float(max_kcl),
        "n_total": N_TOTAL,
        "n_e_exact": int(all_e_idx.size),
        "block1_spatial_and_modes": block1,
        "block2_passive_replay_ladder": {
            "sigma_0.20_raw": {"L0_passive_shot": res_020["replay_ladder"]["L0_passive_shot"], "L1_indep_replay": res_020["replay_ladder"]["L1_indep_replay"], "L2_within_replay": res_020["replay_ladder"]["L2_within_replay"], "L3_closed_loop": {"scores": res_020["scores_exact"], "power_budget": res_020["power_budget"]}},
            "sigma_inf_raw": {"L0_passive_shot": res_inf_raw["replay_ladder"]["L0_passive_shot"], "L1_indep_replay": res_inf_raw["replay_ladder"]["L1_indep_replay"], "L2_within_replay": res_inf_raw["replay_ladder"]["L2_within_replay"], "L3_closed_loop": {"scores": res_inf_raw["scores_exact"], "power_budget": res_inf_raw["power_budget"]}},
        },
        "block3_delay_isolation": block3,
        "block4_scaling_and_r0": {
            "scaling_by_sigma": {k: v["scaling"] for k, v in block1.items()},
            "r0_sensitivity": {"r0_0.10": {"scores_exact": res_020["scores_exact"], "power_budget": res_020["power_budget"]}, **res_020["extra_kernels"]},
        },
        "block5_morph_kin_pv_factorial": {"arms": block5_arms, "effects": effects},
        "block6_ephaptic_strength": block6,
        "runtime_s": round(time.time() - t0, 2),
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_JSON} in {payload['runtime_s']}s")


if __name__ == "__main__":
    main()
