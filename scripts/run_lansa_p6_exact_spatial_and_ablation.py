#!/usr/bin/env python3
"""P6: Exact 4,490-Cell 3D Spatially Resolved LFP Projection, Delay Rotation vs. Dispersion,
Kinetic/Morphology/PV Ablations, Spatial Scaling (N vs. N^2), and Ephaptic Covariance.

Pre-sealed specification: docs/programme/SPEC_P6_EXACT_SPATIAL_PROJECTION_AND_DECOMPOSITION_2026-12-15.md
Outputs: results/lansa_divergence/lansa_p6_exact_spatial_and_ablation_v1.json
"""
from __future__ import annotations

import argparse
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

from jaxfne import emitters_adex as ea  # noqa: E402
from jomission.laminar import apical_cable_plausibility as acp  # noqa: E402
from jomission.laminar import emergence_adex as em  # noqa: E402
from jomission.laminar import endogenous_covariance as ec  # noqa: E402
from jomission.laminar import source_geometry_factorial as sgf  # noqa: E402
from run_lansa_herrera_phase2 import _mean_sem  # noqa: E402
from run_lansa_p1_unified_circuit_and_ephaptic import _simulate_cached_p1, _ssim_2d  # noqa: E402
from run_lansa_p4_natural_emergent_motif import _compute_macaque_counts, _score_map_with_gm50  # noqa: E402
from run_lansa_p5_full_programme import _compute_irregularity_metrics, calibrate_rate_matched_drive  # noqa: E402
from run_lansa_realizability_audit_and_spiking_transfer import CHANNELS, FREQS, PROTO  # noqa: E402

SPEC_PATH = ROOT / "docs" / "programme" / "SPEC_P6_EXACT_SPATIAL_PROJECTION_AND_DECOMPOSITION_2026-12-15.md"
OUT_JSON = ROOT / "results" / "lansa_divergence" / "lansa_p6_exact_spatial_and_ablation_v1.json"

N_TOTAL = 5000
SEEDS_3 = [1001, 1002, 1003]
SEEDS_2 = [1001, 1002]


def _sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_p6_spec(
    *,
    n_total: int = N_TOTAL,
    w_rec_scale: float = 1.00,
    sigma_xy_mm: float = 0.20,
    r_sheet_mm: float = 0.80,
    intralaminar_pv: bool = True,
    uniform_kinetics: bool = False,
    charge_matched: bool = True,
    delay_mode: str = "3d",
    seed: int = 1,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
    """Build parameterized 3D macaque-Allen V1 column returning (sp, x_pos, y_pos, z_pos)."""
    rng = np.random.default_rng(int(seed))
    rng_pos = np.random.default_rng(20261215 + int(seed))
    counts = _compute_macaque_counts(n_total, density_mode="chen2023", include_vip=True)
    ctypes = ("E", "PV", "SST", "VIP")

    labels_adex: list[str] = []
    pop_names: list[str] = []
    pop_slices: dict[str, slice] = {}
    neuron_layer: list[str] = []
    neuron_ctype: list[str] = []
    idx = 0
    for lay in em.LAYERS:
        for ct in ctypes:
            cnt = int(counts[(lay, ct)])
            pname = f"{lay}_{ct}"
            pop_names.append(pname)
            pop_slices[pname] = slice(idx, idx + cnt)
            labels_adex.extend([em._adex_label(ct)] * cnt)
            neuron_layer.extend([lay] * cnt)
            neuron_ctype.extend([ct] * cnt)
            idx += cnt
    actual_n = idx
    params = ea.make_adex_params(labels_adex)

    r_cyl = float(r_sheet_mm) * np.sqrt(rng_pos.uniform(0.0, 1.0, size=actual_n))
    phi_cyl = rng_pos.uniform(0.0, 2.0 * math.pi, size=actual_n)
    x_pos = r_cyl * np.cos(phi_cyl)
    y_pos = r_cyl * np.sin(phi_cyl)
    z_pos = np.zeros(actual_n, dtype=np.float64)
    for lay in em.LAYERS:
        z_lo, z_hi = sgf.LAYER_DEPTH_BOUNDS_MM[lay]
        mask_l = np.array([nl == lay for nl in neuron_layer])
        z_pos[mask_l] = rng_pos.uniform(z_lo, z_hi, size=int(np.sum(mask_l)))

    ws = float(w_rec_scale)
    q_ee = 2.0 * ws
    q_e_inh = 3.0 * ws
    q_vip_inh = 5.0 * ws

    if uniform_kinetics:
        receptor_tau = (2.0, 6.0, 6.0, 8.0, 2.0, 2.0, 6.0, 2.0)
        if charge_matched:
            q_pv_e_sm = 5.0 * (8.0 / 6.0) * ws
            q_pv_e_d = 5.0 * (8.0 / 6.0) * ws
            q_pv_pv_sm = 5.0 * (8.0 / 6.0) * ws
            q_pv_pv_d = 5.0 * (8.0 / 6.0) * ws
            q_sst_inh = 5.0 * (8.0 / 6.0) * ws
        else:
            # Peak-matched: hold peak synaptic weights at baseline values
            q_pv_e_sm = 5.0 * (8.0 / 4.0) * ws
            q_pv_e_d = 5.0 * (8.0 / 8.0) * ws
            q_pv_pv_sm = 5.0 * (8.0 / 4.0) * ws
            q_pv_pv_d = 5.0 * (8.0 / 8.0) * ws
            q_sst_inh = 5.0 * (8.0 / 15.0) * ws
    else:
        receptor_tau = (2.0, 4.0, 15.0, 8.0, 2.0, 2.0, 8.0, 2.0)
        q_pv_e_sm = 5.0 * (8.0 / 4.0) * ws
        q_pv_e_d = 5.0 * (8.0 / 8.0) * ws
        q_pv_pv_sm = 5.0 * (8.0 / 4.0) * ws
        q_pv_pv_d = 5.0 * (8.0 / 8.0) * ws
        q_sst_inh = 5.0 * (8.0 / 15.0) * ws
    receptor_rev = (0.0, -80.0, -80.0, -80.0, 0.0, 0.0, -80.0, 0.0)

    em_probs = em._allen_collapse_probs(include_vip=True)
    ee_mean = max(1e-6, float(np.mean([em_probs[(l, "E", l, "E")] for l in em.LAYERS])))
    scale_allen = 0.10 / ee_mean

    pre_list: list[np.ndarray] = []
    post_list: list[np.ndarray] = []
    w_list: list[np.ndarray] = []
    rec_list: list[np.ndarray] = []
    d3d_list: list[np.ndarray] = []
    intra_list: list[np.ndarray] = []
    prob_matrix = np.zeros((12, 12), dtype=np.float64)
    edge_counts: dict[str, int] = {}

    for pi, b_pre in enumerate(pop_names):
        l_pre, ct_pre = b_pre.split("_")
        s_pre = pop_slices[b_pre]
        idx_pre = np.arange(s_pre.start, s_pre.stop, dtype=np.int32)
        sigma_z = 0.15 if ct_pre == "PV" else 0.50
        for pj, b_post in enumerate(pop_names):
            l_post, ct_post = b_post.split("_")
            if intralaminar_pv and ct_pre == "PV" and l_pre != l_post:
                continue
            s_post = pop_slices[b_post]
            idx_post = np.arange(s_post.start, s_post.stop, dtype=np.int32)
            p_raw = float(em_probs.get((l_pre, ct_pre, l_post, ct_post), 0.0))
            p_local = min(0.55, max(0.0, p_raw * scale_allen))
            prob_matrix[pi, pj] = p_local
            if p_local <= 0.0:
                continue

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

            if math.isfinite(sigma_xy_mm):
                dx = x_pos[idx_pre][:, None] - x_pos[idx_post][None, :]
                dy = y_pos[idx_pre][:, None] - y_pos[idx_post][None, :]
                dz = z_pos[idx_pre][:, None] - z_pos[idx_post][None, :]
                dxy2 = dx * dx + dy * dy
                dz2 = dz * dz
                p_ij = np.minimum(0.55, p_local * np.exp(-dxy2 / (2.0 * float(sigma_xy_mm) ** 2) - dz2 / (2.0 * sigma_z ** 2)))
            else:
                dx = x_pos[idx_pre][:, None] - x_pos[idx_post][None, :]
                dy = y_pos[idx_pre][:, None] - y_pos[idx_post][None, :]
                dz = z_pos[idx_pre][:, None] - z_pos[idx_post][None, :]
                dxy2 = dx * dx + dy * dy
                dz2 = dz * dz
                p_ij = np.full((idx_pre.size, idx_post.size), p_local, dtype=np.float64)

            mat = rng.random(p_ij.shape) < p_ij
            if b_pre == b_post:
                np.fill_diagonal(mat, False)
            ii, jj = np.nonzero(mat)
            if ii.size == 0:
                continue
            pre_list.append(idx_pre[ii])
            post_list.append(idx_post[jj])
            w_list.append(np.full(ii.size, w0, dtype=np.float32))
            rec_list.append(np.full(ii.size, rec, dtype=np.int32))
            d3d_list.append(np.sqrt(dxy2[ii, jj] + dz2[ii, jj]))
            intra_list.append(np.full(ii.size, l_pre == l_post, dtype=np.bool_))
            edge_counts[f"{b_pre}->{b_post}"] = int(ii.size)

    d3d = np.concatenate(d3d_list)
    is_intra = np.concatenate(intra_list)
    if delay_mode == "3d":
        delay_ms = np.clip(1.0 + d3d / 0.15 + rng.uniform(0.0, 1.5, size=d3d.size), 1.0, 9.0)
    elif delay_mode == "det_2.0":
        delay_ms = np.full(d3d.size, 2.0, dtype=np.float64)
    elif delay_mode == "det_4.8":
        delay_ms = np.full(d3d.size, 4.8, dtype=np.float64)
    elif delay_mode == "disp_2.0":
        delay_ms = rng.uniform(1.0, 3.0, size=d3d.size)
    else:
        raise ValueError(f"Unknown delay_mode={delay_mode}")

    edge_delay_steps = np.maximum(1, np.rint(delay_ms / 0.2).astype(np.int32))
    delay_stats_ms = {
        "min_ms": float(delay_ms.min()),
        "mean_ms": float(delay_ms.mean()),
        "std_ms": float(delay_ms.std()),
        "max_ms": float(delay_ms.max()),
        "intra_mean_ms": float(delay_ms[is_intra].mean()) if np.any(is_intra) else 0.0,
        "inter_mean_ms": float(delay_ms[~is_intra].mean()) if np.any(~is_intra) else 0.0,
    }

    sp = {
        "n_total": actual_n,
        "counts": {f"{l}_{c}": int(v) for (l, c), v in counts.items()},
        "seed": seed,
        "w_rec_scale": ws,
        "pop_names": pop_names,
        "pop_slices": pop_slices,
        "neuron_layer": neuron_layer,
        "neuron_ctype": neuron_ctype,
        "params": params,
        "edge_pre": np.concatenate(pre_list),
        "edge_post": np.concatenate(post_list),
        "edge_weight_nS": np.concatenate(w_list),
        "edge_receptor": np.concatenate(rec_list),
        "edge_delay_steps": edge_delay_steps,
        "delay_stats_ms": delay_stats_ms,
        "edge_counts": edge_counts,
        "allen_prob_matrix": prob_matrix,
        "receptor_tau_ms": receptor_tau,
        "receptor_reversal_mV": receptor_rev,
        "ext_targets": np.arange(actual_n, dtype=np.int32),
        "ext_weight_nS": 2.0,
    }
    return sp, x_pos, y_pos, z_pos


def build_exact_4490_cable_kernels(
    x_pos: np.ndarray,
    y_pos: np.ndarray,
    z_pos: np.ndarray,
    sp: dict[str, Any],
    *,
    uniform_morph: bool = False,
    r0_mm: float = 0.10,
    n_tpl: int = 100,
    seed: int = 20261215,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Build exact 3D Kirchhoff-conserving Rall cable kernels [4490, 21, F, 4] for all E cells."""
    rng = np.random.default_rng(int(seed))
    if uniform_morph:
        L_means = {"S": 0.50, "M": 0.50, "D": 0.50}
        d_means = {"S": 2.4, "M": 2.4, "D": 2.4}
        soma_ums = {"S": 17.0, "M": 17.0, "D": 17.0}
    else:
        L_means = {"S": 0.35, "M": 0.12, "D": 0.85}
        d_means = {"S": 2.0, "M": 1.5, "D": 3.2}
        soma_ums = {"S": 16.0, "M": 14.0, "D": 22.0}

    x_ranges = {
        ("S", 0): (0.05, 0.20), ("S", 1): (0.70, 0.90), ("S", 2): (0.00, 0.05), ("S", 3): (0.65, 0.95),
        ("M", 0): (0.05, 0.20), ("M", 1): (0.05, 0.25), ("M", 2): (0.00, 0.05), ("M", 3): (0.65, 0.95),
        ("D", 0): (0.05, 0.20), ("D", 1): (0.70, 0.90), ("D", 2): (0.00, 0.05), ("D", 3): (0.65, 0.95),
    }

    e_idx_list = [np.arange(sp["pop_slices"][f"{l}_E"].start, sp["pop_slices"][f"{l}_E"].stop, dtype=np.int32) for l in em.LAYERS]
    all_e_idx = np.concatenate(e_idx_list)
    n_e = int(all_e_idx.size)
    z_all = np.concatenate([CHANNELS, [-0.80, -0.70]])  # 21 probe + GT + pia
    sigma_s_m = 0.30

    K_pia = np.zeros((n_e, CHANNELS.size, FREQS.size, 4), dtype=np.complex64)
    K_gt = np.zeros((n_e, CHANNELS.size, FREQS.size, 4), dtype=np.complex64)
    max_kcl = 0.0

    offset = 0
    for lay, idx_l in zip(em.LAYERS, e_idx_list):
        n_l = int(idx_l.size)
        lengths = sgf._trunc_normal(rng, L_means[lay], 0.20 * L_means[lay], 0.6 * L_means[lay], 1.4 * L_means[lay], n_tpl)
        diams = sgf._trunc_normal(rng, d_means[lay], 0.20 * d_means[lay], 1.0, 6.0, n_tpl)
        x_l = x_pos[idx_l]
        y_l = y_pos[idx_l]
        z_l = z_pos[idx_l]
        r2_xy = x_l * x_l + y_l * y_l + float(r0_mm) ** 2  # [n_l]
        tpl_idx = np.arange(n_l) % n_tpl

        for ri in range(4):
            x_syns = rng.uniform(*x_ranges[(lay, ri)], size=n_tpl)
            x_mm_tpl = np.zeros((n_tpl, 32), dtype=np.float64)
            im_tpl = np.zeros((n_tpl, 32, FREQS.size), dtype=np.complex128)
            for ti in range(n_tpl):
                len_use = min(float(lengths[ti]), 0.45) if (lay == "S" and not uniform_morph) else float(lengths[ti])
                sol = acp.solve_finite_rall_cable_return(
                    length_mm=len_use, diam_um=float(diams[ti]), rm_kohm_cm2=20.0,
                    ra_ohm_cm=150.0, cm_uf_cm2=1.0, freqs_hz=FREQS, x_syn_frac=float(x_syns[ti]),
                    soma_diam_um=float(soma_ums[lay]), n_seg=32,
                )
                max_kcl = max(max_kcl, float(sol["kirchhoff_err"]))
                x_mm_tpl[ti] = sol["x_mm"]
                im_tpl[ti] = sol["im_xf"]

            z_seg = z_l[:, None] - x_mm_tpl[tpl_idx]  # [n_l, 32]
            dz2 = (z_all[None, :, None] - z_seg[:, None, :]) ** 2  # [n_l, 23, 32]
            dist = np.sqrt(dz2 + r2_xy[:, None, None])  # [n_l, 23, 32]
            K_vc = 1.0 / (4.0 * math.pi * sigma_s_m * dist)  # [n_l, 23, 32]
            K_cf = np.einsum("ncs,nsf->ncf", K_vc, im_tpl[tpl_idx])  # [n_l, 23, F]
            K_pia[offset : offset + n_l, :, :, ri] = (K_cf[:, :-2, :] - K_cf[:, -1:, :]).astype(np.complex64)
            K_gt[offset : offset + n_l, :, :, ri] = (K_cf[:, :-2, :] - K_cf[:, -2:-1, :]).astype(np.complex64)
        offset += n_l

    if max_kcl >= 1e-12:
        raise RuntimeError(f"Kirchhoff conservation violated: max_kcl={max_kcl}")
    r_xy = np.sqrt(x_pos[all_e_idx] ** 2 + y_pos[all_e_idx] ** 2)
    return all_e_idx, K_pia, K_gt, r_xy, max_kcl


def exact_cellpair_lfp_decomposition(
    i5_all_e: np.ndarray,
    K_exact: np.ndarray,
    n_e_layers: tuple[int, int, int],
    idx_f_proto: np.ndarray,
    *,
    r_xy: np.ndarray | None = None,
    radii_eval: tuple[float, ...] = (0.20, 0.35, 0.50, 0.65, 0.80),
) -> dict[str, Any]:
    """Compute exact O(N_E) cell-pair decomposition P_exact = P_self + P_within + P_between."""
    x_cells = i5_all_e[:, :, [0, 1, 3, 4]]  # [T, 4490, 4]
    T, N_E, _ = x_cells.shape
    C, F = K_exact.shape[1], K_exact.shape[2]
    nper = 1000
    nw = 2.0 * nper / 1000.0
    tapers = dpss(nper, nw, Kmax=max(1, int(2 * nw) - 1))  # [K, 1000]
    n_win = T // nper
    n_real = float(n_win * tapers.shape[0])

    nS, nM, nD = n_e_layers
    sl_S = slice(0, nS)
    sl_M = slice(nS, nS + nM)
    sl_D = slice(nS + nM, nS + nM + nD)
    layer_slices = (sl_S, sl_M, sl_D)

    P_self = np.zeros((C, F), dtype=np.float64)
    P_layer = np.zeros((3, C, F), dtype=np.float64)
    P_exact = np.zeros((C, F), dtype=np.float64)
    S_phi_ll = np.zeros((3, 3, C, F), dtype=np.complex128)

    rad_masks = [r_xy <= r_val for r_val in radii_eval] if r_xy is not None else []
    P_rad_self = np.zeros((len(rad_masks), C, F), dtype=np.float64)
    P_rad_exact = np.zeros((len(rad_masks), C, F), dtype=np.float64)

    K_c128 = K_exact  # complex64; convert per-cell product to float64 accumulation
    for wi in range(n_win):
        seg = x_cells[wi * nper : (wi + 1) * nper]  # [1000, N_E, 4]
        seg_c = seg - seg.mean(axis=0, keepdims=True)
        for ki in range(tapers.shape[0]):
            Q = np.fft.rfft(tapers[ki, :, None, None] * seg_c, axis=0)[idx_f_proto].transpose(1, 0, 2)  # [N_E, F, 4]
            a_i = np.einsum("ncfr,nfr->ncf", K_c128, Q)  # [N_E, C, F] complex128
            P_self += np.sum((a_i.real ** 2 + a_i.imag ** 2), axis=0)
            phis = [np.sum(a_i[sl], axis=0) for sl in layer_slices]
            for li in range(3):
                P_layer[li] += phis[li].real ** 2 + phis[li].imag ** 2
                for lj in range(3):
                    S_phi_ll[li, lj] += phis[li] * phis[lj].conj()
            phi_tot = phis[0] + phis[1] + phis[2]
            P_exact += phi_tot.real ** 2 + phi_tot.imag ** 2

            for ri, rmask in enumerate(rad_masks):
                a_r = a_i[rmask]
                P_rad_self[ri] += np.sum(a_r.real ** 2 + a_r.imag ** 2, axis=0)
                phi_r = np.sum(a_r, axis=0)
                P_rad_exact[ri] += phi_r.real ** 2 + phi_r.imag ** 2

    P_self /= n_real
    P_layer /= n_real
    P_exact /= n_real
    S_phi_ll /= n_real
    P_within = np.sum(P_layer, axis=0) - P_self
    P_between = P_exact - np.sum(P_layer, axis=0)

    closure_rel_err = float(np.max(np.abs(P_exact - (P_self + P_within + P_between))) / max(float(np.max(P_exact)), 1e-30))
    if closure_rel_err >= 1e-5:
        raise RuntimeError(f"Exact decomposition closure violated: rel_err={closure_rel_err}")

    f100 = (FREQS >= 4.0) & (FREQS <= 100.0)
    f_ab = (FREQS >= 10.0) & (FREQS <= 30.0)
    f_gm = (FREQS >= 40.0) & (FREQS <= 100.0)
    Y100 = PROTO[:, f100] / np.maximum(np.max(PROTO[:, f100], axis=0, keepdims=True), 1e-30)

    def _sc(P_mat: np.ndarray) -> dict[str, float]:
        P_pos = np.maximum(P_mat, 0.0)
        R_mat = P_pos / np.maximum(np.max(P_pos, axis=0, keepdims=True), 1e-30)
        sc = _score_map_with_gm50(P_pos)
        sc["ssim_100"] = _ssim_2d(R_mat[:, f100], Y100)
        return sc

    # Cross-layer S-D coherency & phase at superficial contacts (z < -0.15 mm) and all contacts
    sup_c = CHANNELS < -0.15
    S_SD = S_phi_ll[0, 2]
    den_SD = np.sqrt(np.maximum(P_layer[0] * P_layer[2], 1e-30))
    coh_SD = np.abs(S_SD) / den_SD
    # Complex mean of S_SD across contacts/freqs for effective phase
    mean_SD_ab = np.mean(S_SD[sup_c][:, f_ab])
    mean_SD_gm = np.mean(S_SD[sup_c][:, f_gm])

    out: dict[str, Any] = {
        "closure_rel_err": closure_rel_err,
        "scores_exact": _sc(P_exact),
        "scores_self": _sc(P_self),
        "scores_self_within": _sc(P_self + P_within),
        "power_budget": {
            "P_self_ab": float(np.mean(P_self[:, f_ab])),
            "P_within_ab": float(np.mean(P_within[:, f_ab])),
            "P_between_ab": float(np.mean(P_between[:, f_ab])),
            "P_exact_ab": float(np.mean(P_exact[:, f_ab])),
            "P_self_gm": float(np.mean(P_self[:, f_gm])),
            "P_within_gm": float(np.mean(P_within[:, f_gm])),
            "P_between_gm": float(np.mean(P_between[:, f_gm])),
            "P_exact_gm": float(np.mean(P_exact[:, f_gm])),
        },
        "sd_cross_spectrum_sup": {
            "coherency_ab": float(np.mean(coh_SD[sup_c][:, f_ab])),
            "coherency_gm": float(np.mean(coh_SD[sup_c][:, f_gm])),
            "phase_ab_deg": float(np.degrees(np.angle(mean_SD_ab))),
            "phase_gm_deg": float(np.degrees(np.angle(mean_SD_gm))),
            "re_cross_ab": float(np.mean(S_SD[sup_c][:, f_ab].real)),
            "re_cross_gm": float(np.mean(S_SD[sup_c][:, f_gm].real)),
        },
    }

    if rad_masks:
        P_rad_self /= n_real
        P_rad_exact /= n_real
        rad_rows = []
        for ri, (r_val, rmask) in enumerate(zip(radii_eval, rad_masks)):
            P_rs = P_rad_self[ri]
            P_re = P_rad_exact[ri]
            P_rc = P_re - P_rs
            rad_rows.append({
                "r_mm": float(r_val),
                "n_e": int(np.sum(rmask)),
                "scores_exact": _sc(P_re),
                "P_self_ab": float(np.mean(P_rs[:, f_ab])),
                "P_coh_ab": float(np.mean(P_rc[:, f_ab])),
                "P_self_gm": float(np.mean(P_rs[:, f_gm])),
                "P_coh_gm": float(np.mean(P_rc[:, f_gm])),
            })
        out["radius_scaling"] = rad_rows
    return out


def compute_radial_current_correlation(
    i5_all_e: np.ndarray,
    x_e: np.ndarray,
    y_e: np.ndarray,
    n_e_layers: tuple[int, int, int],
    idx_f_proto: np.ndarray,
    *,
    n_sub_per_layer: int = 350,
    seed: int = 20261215,
) -> dict[str, Any]:
    """Compute empirical pairwise current correlation C_{ll'}(r, omega) in 8 radial bins over [0, 0.80] mm."""
    rng = np.random.default_rng(int(seed))
    nS, nM, nD = n_e_layers
    slices = (slice(0, nS), slice(nS, nS + nM), slice(nS + nM, nS + nM + nD))
    sub_idx = np.concatenate([
        rng.choice(np.arange(sl.start, sl.stop), size=min(n_sub_per_layer, sl.stop - sl.start), replace=False)
        for sl in slices
    ])
    lay_ids = np.concatenate([
        np.full(min(n_sub_per_layer, sl.stop - sl.start), li, dtype=np.int32)
        for li, sl in enumerate(slices)
    ])

    i_tot = np.sum(i5_all_e[:, sub_idx][:, :, [0, 1, 3, 4]], axis=-1)  # [T, N_sub]
    T, N_sub = i_tot.shape
    nper = 1000
    nw = 2.0 * nper / 1000.0
    tapers = dpss(nper, nw, Kmax=max(1, int(2 * nw) - 1))
    n_win = T // nper

    f_ab = (FREQS >= 10.0) & (FREQS <= 30.0)
    f_gm = (FREQS >= 40.0) & (FREQS <= 100.0)
    C_ab = np.zeros((N_sub, N_sub), dtype=np.float64)
    C_gm = np.zeros((N_sub, N_sub), dtype=np.float64)
    P_i = np.zeros((N_sub, idx_f_proto.size), dtype=np.float64)
    S_ab = np.zeros((N_sub, N_sub), dtype=np.float64)
    S_gm = np.zeros((N_sub, N_sub), dtype=np.float64)

    for wi in range(n_win):
        seg = i_tot[wi * nper : (wi + 1) * nper]
        seg_c = seg - seg.mean(axis=0, keepdims=True)
        for ki in range(tapers.shape[0]):
            Q = np.fft.rfft(tapers[ki, :, None] * seg_c, axis=0)[idx_f_proto]  # [F, N_sub]
            P_i += (Q.real ** 2 + Q.imag ** 2).T
            Q_ab = Q[f_ab]
            Q_gm = Q[f_gm]
            S_ab += (Q_ab.T @ Q_ab.conj()).real / float(np.sum(f_ab))
            S_gm += (Q_gm.T @ Q_gm.conj()).real / float(np.sum(f_gm))

    p_ab_diag = np.sqrt(np.maximum(np.mean(P_i[:, f_ab], axis=1), 1e-30))
    p_gm_diag = np.sqrt(np.maximum(np.mean(P_i[:, f_gm], axis=1), 1e-30))
    C_ab = S_ab / (p_ab_diag[:, None] * p_ab_diag[None, :])
    C_gm = S_gm / (p_gm_diag[:, None] * p_gm_diag[None, :])

    dx = x_e[sub_idx][:, None] - x_e[sub_idx][None, :]
    dy = y_e[sub_idx][:, None] - y_e[sub_idx][None, :]
    r_mat = np.sqrt(dx * dx + dy * dy)
    bins = np.linspace(0.0, 0.80, 9)
    triu = np.triu(np.ones((N_sub, N_sub), dtype=np.bool_), k=1)

    same_layer = (lay_ids[:, None] == lay_ids[None, :]) & triu
    diff_layer = (lay_ids[:, None] != lay_ids[None, :]) & triu

    rows = []
    for bi in range(8):
        in_bin = (r_mat >= bins[bi]) & (r_mat < bins[bi + 1])
        m_same = in_bin & same_layer
        m_diff = in_bin & diff_layer
        rows.append({
            "r_mid_mm": float(0.5 * (bins[bi] + bins[bi + 1])),
            "within_ab": float(np.mean(C_ab[m_same])) if np.any(m_same) else 0.0,
            "within_gm": float(np.mean(C_gm[m_same])) if np.any(m_same) else 0.0,
            "between_ab": float(np.mean(C_ab[m_diff])) if np.any(m_diff) else 0.0,
            "between_gm": float(np.mean(C_gm[m_diff])) if np.any(m_diff) else 0.0,
        })
    return {"radial_bins": rows}


def run_condition(
    sp: dict[str, Any],
    ext_hz: dict[str, float],
    K_pia_exact: np.ndarray,
    all_e_idx: np.ndarray,
    seeds: list[int],
    *,
    alpha_eph: float = 1.0,
    duration_ms: float = 5000.0,
    discard_ms: int = 1000,
    r_xy: np.ndarray | None = None,
    K_gt_exact: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run n seeds on GPU and aggregate exact cell-pair LFP decomposition."""
    dt_ms = 0.2
    n_steps = int(round(duration_ms / dt_ms))
    bin_steps = int(round(1.0 / dt_ms))
    disc_steps = discard_ms * bin_steps
    ext_delay_steps = int(round(2.0 / dt_ms))
    delays = np.asarray(sp["edge_delay_steps"], dtype=np.int32)
    I_ext0 = np.zeros(sp["n_total"], dtype=np.float32)
    I_stim0 = np.zeros((int(round(duration_ms)), sp["n_total"]), dtype=np.float32)
    lv = np.zeros(sp["n_total"], dtype=np.float64)
    for pn, sl in sp["pop_slices"].items():
        lv[sl] = float(ext_hz[pn]) * (dt_ms / 1000.0)

    eph = ec.build_eph1_operators_for_emergence_spec(sp, float(alpha_eph))
    em_masks = np.zeros((3, sp["n_total"]), dtype=np.float32)
    for li, lay in enumerate(em.LAYERS):
        em_masks[li, sp["pop_slices"][f"{lay}_E"]] = 1.0

    f_rws_ref = np.fft.rfftfreq(1000, d=0.001)
    idx_f_proto = np.array([int(np.argmin(np.abs(f_rws_ref - fq))) for fq in FREQS], dtype=np.int64)
    n_e_layers = (int(sp["counts"]["S_E"]), int(sp["counts"]["M_E"]), int(sp["counts"]["D_E"]))

    per_seed = []
    for s in seeds:
        sim = _simulate_cached_p1(
            sp["params"], n_steps=n_steps, dt_ms=dt_ms, edge_pre=sp["edge_pre"], edge_post=sp["edge_post"],
            edge_weight_nS=sp["edge_weight_nS"], edge_receptor=sp["edge_receptor"], edge_delay_steps=delays,
            receptor_reversal_mV=sp["receptor_reversal_mV"], receptor_tau_ms=tuple(sp["receptor_tau_ms"]),
            I_ext_pA=I_ext0, ext_targets=sp["ext_targets"], ext_lambda=lv, ext_weight_nS=float(sp["ext_weight_nS"]),
            ext_delay_steps=ext_delay_steps, key=jax.random.PRNGKey(71000 + int(s)), sample_e_idx=all_e_idx,
            R_eph=eph["R_eph"], C_eph=eph["C_eph"], e_op=eph["e_op"], alpha_eph=float(alpha_eph),
            q_replay=None, record_q=False, e_layer_masks=em_masks, I_stim_1ms_pA=I_stim0,
        )
        sp_eval = np.asarray(sim["spikes"][disc_steps:], dtype=np.float64)
        eval_s = sp_eval.shape[0] * (dt_ms / 1000.0)
        rates = {pn: float(np.sum(sp_eval[:, sl]) / ((sl.stop - sl.start) * eval_s)) for pn, sl in sp["pop_slices"].items()}
        irreg = _compute_irregularity_metrics(sp_eval, sp["pop_slices"], dt_ms)
        i5_all = np.asarray(sim["I_5comp_1ms"][discard_ms:], dtype=np.float64)
        dec = exact_cellpair_lfp_decomposition(i5_all, K_pia_exact, n_e_layers, idx_f_proto, r_xy=r_xy)
        gt_sc = exact_cellpair_lfp_decomposition(i5_all, K_gt_exact, n_e_layers, idx_f_proto)["scores_exact"] if K_gt_exact is not None else None
        per_seed.append({"seed": int(s), "rates_hz": rates, "irreg": irreg, "decomp": dec, "gt_scores": gt_sc})
        del sim, sp_eval, i5_all

    agg: dict[str, Any] = {
        "n_seeds": len(seeds),
        "delay_stats_ms": sp["delay_stats_ms"],
        "max_closure_rel_err": max(p["decomp"]["closure_rel_err"] for p in per_seed),
        "rates_hz": {k: _mean_sem([p["rates_hz"][k] for p in per_seed]) for k in per_seed[0]["rates_hz"]},
        "irregularity": {k: _mean_sem([p["irreg"][k] for p in per_seed]) for k in per_seed[0]["irreg"]},
        "scores_exact": {k: _mean_sem([p["decomp"]["scores_exact"][k] for p in per_seed]) for k in ("r_ab", "r_gm40", "r_gm50", "ssim_100")},
        "scores_self": {k: _mean_sem([p["decomp"]["scores_self"][k] for p in per_seed]) for k in ("r_ab", "r_gm40", "r_gm50", "ssim_100")},
        "scores_self_within": {k: _mean_sem([p["decomp"]["scores_self_within"][k] for p in per_seed]) for k in ("r_ab", "r_gm40", "r_gm50", "ssim_100")},
        "power_budget": {k: _mean_sem([p["decomp"]["power_budget"][k] for p in per_seed]) for k in per_seed[0]["decomp"]["power_budget"]},
        "sd_cross_spectrum_sup": {k: _mean_sem([p["decomp"]["sd_cross_spectrum_sup"][k] for p in per_seed]) for k in per_seed[0]["decomp"]["sd_cross_spectrum_sup"]},
    }
    if K_gt_exact is not None:
        agg["scores_gt_exact"] = {k: _mean_sem([p["gt_scores"][k] for p in per_seed]) for k in ("r_ab", "r_gm40", "r_gm50", "ssim_100")}
    if r_xy is not None:
        n_r = len(per_seed[0]["decomp"]["radius_scaling"])
        rad_agg = []
        for ri in range(n_r):
            r_mm = per_seed[0]["decomp"]["radius_scaling"][ri]["r_mm"]
            n_e_r = per_seed[0]["decomp"]["radius_scaling"][ri]["n_e"]
            rad_agg.append({
                "r_mm": r_mm,
                "n_e": n_e_r,
                "r_ab": _mean_sem([p["decomp"]["radius_scaling"][ri]["scores_exact"]["r_ab"] for p in per_seed])["mean"],
                "r_gm40": _mean_sem([p["decomp"]["radius_scaling"][ri]["scores_exact"]["r_gm40"] for p in per_seed])["mean"],
                "ssim_100": _mean_sem([p["decomp"]["radius_scaling"][ri]["scores_exact"]["ssim_100"] for p in per_seed])["mean"],
                "P_self_ab": _mean_sem([p["decomp"]["radius_scaling"][ri]["P_self_ab"] for p in per_seed])["mean"],
                "P_coh_ab": _mean_sem([p["decomp"]["radius_scaling"][ri]["P_coh_ab"] for p in per_seed])["mean"],
                "P_self_gm": _mean_sem([p["decomp"]["radius_scaling"][ri]["P_self_gm"] for p in per_seed])["mean"],
                "P_coh_gm": _mean_sem([p["decomp"]["radius_scaling"][ri]["P_coh_gm"] for p in per_seed])["mean"],
            })
        # Fit log(P_coh) vs log(N_E(R)) exponent beta
        ns = np.array([row["n_e"] for row in rad_rows_pos(rad_agg)], dtype=np.float64)
        if ns.size >= 3:
            pab = np.array([row["P_coh_ab"] for row in rad_rows_pos(rad_agg)], dtype=np.float64)
            pgm = np.array([row["P_coh_gm"] for row in rad_rows_pos(rad_agg)], dtype=np.float64)
            agg["scaling_beta_ab"] = float(np.polyfit(np.log(ns), np.log(pab), 1)[0]) if np.all(pab > 0) else None
            agg["scaling_beta_gm"] = float(np.polyfit(np.log(ns), np.log(pgm), 1)[0]) if np.all(pgm > 0) else None
        agg["radius_scaling"] = rad_agg
    return agg


def rad_rows_pos(rad_agg: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [r for r in rad_agg if r["n_e"] > 0]


def main() -> None:
    parser = argparse.ArgumentParser(description="P6 Exact 4,490-Cell 3D Spatial Projection & Decomposition")
    parser.add_argument("--smoke", action="store_true", help="Run fast 1-seed smoke check")
    args = parser.parse_args()

    t0 = time.time()
    sp_base, x_pos, y_pos, z_pos = build_p6_spec(w_rec_scale=1.00, sigma_xy_mm=0.20, intralaminar_pv=True, delay_mode="3d", seed=1)
    all_e_idx, K_pia_r010, K_gt_r010, r_xy, kcl_r010 = build_exact_4490_cable_kernels(x_pos, y_pos, z_pos, sp_base, r0_mm=0.10)
    _, K_pia_r005, _, _, kcl_r005 = build_exact_4490_cable_kernels(x_pos, y_pos, z_pos, sp_base, r0_mm=0.05)
    ext_base = calibrate_rate_matched_drive(sp_base, n_iters=8)

    if args.smoke:
        print("[P6 SMOKE] Running Block 1 (r0=0.10 & 0.05) + Block 2 (D00) on seed 1001...", flush=True)
        b1 = run_condition(sp_base, ext_base, K_pia_r010, all_e_idx, [1001], duration_ms=3000.0, discard_ms=1000, r_xy=r_xy, K_gt_exact=K_gt_r010)
        b1_r005 = run_condition(sp_base, ext_base, K_pia_r005, all_e_idx, [1001], duration_ms=3000.0, discard_ms=1000)
        sp_d00, _, _, _ = build_p6_spec(w_rec_scale=1.00, sigma_xy_mm=0.20, intralaminar_pv=True, delay_mode="det_2.0", seed=1)
        b2_d00 = run_condition(sp_d00, ext_base, K_pia_r010, all_e_idx, [1001], duration_ms=3000.0, discard_ms=1000)
        print(f"  kcl={max(kcl_r010, kcl_r005):.2e}, closure_err={b1['max_closure_rel_err']:.2e}", flush=True)
        print(f"  Exact r0=0.10: r_ab={b1['scores_exact']['r_ab']['mean']:+.3f}, r_gm40={b1['scores_exact']['r_gm40']['mean']:+.3f}, SSIM={b1['scores_exact']['ssim_100']['mean']:+.3f} | P_self: r_gm40={b1['scores_self']['r_gm40']['mean']:+.3f}, SSIM={b1['scores_self']['ssim_100']['mean']:+.3f}", flush=True)
        print(f"  Exact r0=0.05: r_ab={b1_r005['scores_exact']['r_ab']['mean']:+.3f}, r_gm40={b1_r005['scores_exact']['r_gm40']['mean']:+.3f}, SSIM={b1_r005['scores_exact']['ssim_100']['mean']:+.3f}", flush=True)
        print(f"  D00 (det 2ms): r_ab={b2_d00['scores_exact']['r_ab']['mean']:+.3f}, r_gm40={b2_d00['scores_exact']['r_gm40']['mean']:+.3f}, SSIM={b2_d00['scores_exact']['ssim_100']['mean']:+.3f}", flush=True)
        print(f"  Smoke wall={time.time()-t0:.1f}s", flush=True)
        return

    # =========================================================================
    # BLOCK 1: Exact 4,490-cell projection vs population factorization
    # =========================================================================
    print("[Block 1] Exact 4,490-cell projection (r0=0.10 & r0=0.05)...", flush=True)
    b1_r010 = run_condition(sp_base, ext_base, K_pia_r010, all_e_idx, SEEDS_3, r_xy=r_xy, K_gt_exact=K_gt_r010)
    b1_r005 = run_condition(sp_base, ext_base, K_pia_r005, all_e_idx, SEEDS_3)
    print(f"  r0=0.10 exact: r_ab={b1_r010['scores_exact']['r_ab']['mean']:+.3f}, r_gm40={b1_r010['scores_exact']['r_gm40']['mean']:+.3f}, SSIM={b1_r010['scores_exact']['ssim_100']['mean']:+.3f}", flush=True)
    print(f"  r0=0.05 exact: r_ab={b1_r005['scores_exact']['r_ab']['mean']:+.3f}, r_gm40={b1_r005['scores_exact']['r_gm40']['mean']:+.3f}, SSIM={b1_r005['scores_exact']['ssim_100']['mean']:+.3f}", flush=True)

    # Radial current covariance C(r, omega) on seed 1001
    f_rws_ref = np.fft.rfftfreq(1000, d=0.001)
    idx_f_proto = np.array([int(np.argmin(np.abs(f_rws_ref - fq))) for fq in FREQS], dtype=np.int64)
    eph_b = ec.build_eph1_operators_for_emergence_spec(sp_base, 1.0)
    em_masks = np.zeros((3, sp_base["n_total"]), dtype=np.float32)
    for li, lay in enumerate(em.LAYERS):
        em_masks[li, sp_base["pop_slices"][f"{lay}_E"]] = 1.0
    lv_b = np.zeros(sp_base["n_total"], dtype=np.float64)
    for pn, sl in sp_base["pop_slices"].items():
        lv_b[sl] = float(ext_base[pn]) * (0.2 / 1000.0)
    sim_rad = _simulate_cached_p1(
        sp_base["params"], n_steps=25000, dt_ms=0.2, edge_pre=sp_base["edge_pre"], edge_post=sp_base["edge_post"],
        edge_weight_nS=sp_base["edge_weight_nS"], edge_receptor=sp_base["edge_receptor"],
        edge_delay_steps=np.asarray(sp_base["edge_delay_steps"], dtype=np.int32),
        receptor_reversal_mV=sp_base["receptor_reversal_mV"], receptor_tau_ms=tuple(sp_base["receptor_tau_ms"]),
        I_ext_pA=np.zeros(sp_base["n_total"], dtype=np.float32), ext_targets=sp_base["ext_targets"],
        ext_lambda=lv_b, ext_weight_nS=float(sp_base["ext_weight_nS"]), ext_delay_steps=10,
        key=jax.random.PRNGKey(72001), sample_e_idx=all_e_idx,
        R_eph=eph_b["R_eph"], C_eph=eph_b["C_eph"], e_op=eph_b["e_op"], alpha_eph=1.0,
        q_replay=None, record_q=False, e_layer_masks=em_masks, I_stim_1ms_pA=np.zeros((5000, sp_base["n_total"]), dtype=np.float32),
    )
    n_e_layers = (int(sp_base["counts"]["S_E"]), int(sp_base["counts"]["M_E"]), int(sp_base["counts"]["D_E"]))
    radial_cov = compute_radial_current_correlation(np.asarray(sim_rad["I_5comp_1ms"][1000:], dtype=np.float64), x_pos[all_e_idx], y_pos[all_e_idx], n_e_layers, idx_f_proto)
    del sim_rad

    # =========================================================================
    # BLOCK 2: Delay Mean (Phase Rotation) vs Delay Dispersion (Decoherence)
    # =========================================================================
    print("[Block 2] Delay Rotation vs Dispersion 2x2...", flush=True)
    block2 = {"D11_3d": b1_r010}
    for dkey, dmode in (("D00_det2", "det_2.0"), ("D10_det48", "det_4.8"), ("D01_disp2", "disp_2.0")):
        sp_d, _, _, _ = build_p6_spec(w_rec_scale=1.00, sigma_xy_mm=0.20, intralaminar_pv=True, delay_mode=dmode, seed=1)
        res_d = run_condition(sp_d, ext_base, K_pia_r010, all_e_idx, SEEDS_3)
        block2[dkey] = res_d
        print(f"  [{dkey}] r_ab={res_d['scores_exact']['r_ab']['mean']:+.3f}, r_gm40={res_d['scores_exact']['r_gm40']['mean']:+.3f}, SSIM={res_d['scores_exact']['ssim_100']['mean']:+.3f} | S-D coh_gm={res_d['sd_cross_spectrum_sup']['coherency_gm']['mean']:.3f}, phase_gm={res_d['sd_cross_spectrum_sup']['phase_gm_deg']['mean']:+.1f}deg", flush=True)

    # =========================================================================
    # BLOCK 3: Charge- & Peak-Matched Kinetic x Morphology x PV Ablation
    # =========================================================================
    print("[Block 3] Kinetic x Morphology x PV Ablations...", flush=True)
    _, K_pia_mflat, _, _, kcl_mflat = build_exact_4490_cable_kernels(x_pos, y_pos, z_pos, sp_base, uniform_morph=True, r0_mm=0.10)
    block3 = {"Baseline": b1_r010}

    sp_kchg, _, _, _ = build_p6_spec(uniform_kinetics=True, charge_matched=True, seed=1)
    ext_kchg = calibrate_rate_matched_drive(sp_kchg, n_iters=8)
    block3["K_flat_charge"] = run_condition(sp_kchg, ext_kchg, K_pia_r010, all_e_idx, SEEDS_3)

    sp_kpk, _, _, _ = build_p6_spec(uniform_kinetics=True, charge_matched=False, seed=1)
    ext_kpk = calibrate_rate_matched_drive(sp_kpk, n_iters=8)
    block3["K_flat_peak"] = run_condition(sp_kpk, ext_kpk, K_pia_r010, all_e_idx, SEEDS_3)

    block3["M_flat"] = run_condition(sp_base, ext_base, K_pia_mflat, all_e_idx, SEEDS_3)
    block3["KM_flat_charge"] = run_condition(sp_kchg, ext_kchg, K_pia_mflat, all_e_idx, SEEDS_3)

    sp_pvc, _, _, _ = build_p6_spec(intralaminar_pv=False, seed=1)
    ext_pvc = calibrate_rate_matched_drive(sp_pvc, n_iters=8)
    block3["PV_cross"] = run_condition(sp_pvc, ext_pvc, K_pia_r010, all_e_idx, SEEDS_3)

    for bname, bres in block3.items():
        if bname == "Baseline":
            continue
        print(f"  [{bname}] r_ab={bres['scores_exact']['r_ab']['mean']:+.3f}, r_gm40={bres['scores_exact']['r_gm40']['mean']:+.3f}, SSIM={bres['scores_exact']['ssim_100']['mean']:+.3f}", flush=True)

    # =========================================================================
    # BLOCK 4: Spatial Correlation Length sigma_xy & Nested Radius Scaling
    # =========================================================================
    print("[Block 4] Spatial Correlation Length sigma_xy Sweep...", flush=True)
    block4_sigma = {}
    for s_lbl, s_val in (("sigma_0.10", 0.10), ("sigma_0.20", 0.20), ("sigma_0.40", 0.40), ("sigma_inf", float("inf"))):
        if s_lbl == "sigma_0.20":
            block4_sigma[s_lbl] = b1_r010
        else:
            sp_s, _, _, _ = build_p6_spec(sigma_xy_mm=s_val, intralaminar_pv=True, delay_mode="3d", seed=1)
            ext_s = calibrate_rate_matched_drive(sp_s, n_iters=8)
            block4_sigma[s_lbl] = run_condition(sp_s, ext_s, K_pia_r010, all_e_idx, SEEDS_2, r_xy=r_xy)
        rs = block4_sigma[s_lbl]
        print(f"  [{s_lbl}] r_ab={rs['scores_exact']['r_ab']['mean']:+.3f}, r_gm40={rs['scores_exact']['r_gm40']['mean']:+.3f}, SSIM={rs['scores_exact']['ssim_100']['mean']:+.3f} | beta_ab={rs.get('scaling_beta_ab')}, beta_gm={rs.get('scaling_beta_gm')}", flush=True)

    # =========================================================================
    # BLOCK 5: Ephaptic Coupling Covariance Reorganization
    # =========================================================================
    print("[Block 5] Ephaptic Coupling Sweep alpha_eph in {0.0, 1.0, 5.0}...", flush=True)
    block5 = {"alpha_1.0": b1_r010}
    for al_lbl, al_val in (("alpha_0.0", 0.0), ("alpha_5.0", 5.0)):
        res_e = run_condition(sp_base, ext_base, K_pia_r010, all_e_idx, SEEDS_3, alpha_eph=al_val)
        block5[al_lbl] = res_e
        print(f"  [{al_lbl}] r_ab={res_e['scores_exact']['r_ab']['mean']:+.3f}, r_gm40={res_e['scores_exact']['r_gm40']['mean']:+.3f}, SSIM={res_e['scores_exact']['ssim_100']['mean']:+.3f}", flush=True)

    payload = {
        "schema_version": "lansa_p6_exact_spatial_and_ablation_v1",
        "pre_sealed_spec": str(SPEC_PATH.relative_to(ROOT)),
        "pre_sealed_spec_sha256": _sha256(SPEC_PATH),
        "kirchhoff_max_err": float(max(kcl_r010, kcl_r005, kcl_mflat)),
        "n_total": N_TOTAL,
        "n_e_exact": int(all_e_idx.size),
        "block1_exact_vs_factorized": {
            "exact_r0_0.10": b1_r010,
            "exact_r0_0.05": b1_r005,
        },
        "block2_delay_rotation_vs_dispersion": block2,
        "block3_kinetic_morph_pv_ablations": block3,
        "block4_spatial_scaling_and_covariance": {
            "radial_current_correlation": radial_cov,
            "sigma_xy_sweep": block4_sigma,
        },
        "block5_ephaptic_covariance": block5,
        "runtime_s": round(time.time() - t0, 2),
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_JSON} in {payload['runtime_s']}s")


if __name__ == "__main__":
    main()
