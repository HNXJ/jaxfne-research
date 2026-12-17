#!/usr/bin/env python3
"""LANSA-P11: Endogenous Superficial Theta Emergence Across Spatial Scale,
Layer-Specific Horizontal Connectivity, and Slow Synaptic/Cellular Timescales.

Preregistered specification: docs/programme/SPEC_LANSA_P11_SUPERFICIAL_THETA.md
Guards:
  1. Zero theta-frequency (4-8 Hz) or oscillatory external input (pure stationary Poisson).
  2. Zero optimization against empirical PROTO, r_th, r_ab, r_gm40, or SSIM.
  3. Preserve negative, partial, and control-matched outcomes verbatim.

Outputs:
  - results/lansa_divergence/lansa_p11_superficial_theta_v1.json
  - results/lansa_divergence/fig_lansa_p11_superficial_theta.png
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import pathlib
import sys
import time
from typing import Any

import jax
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal.windows import dpss

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import jaxfne  # noqa: E402
from jaxfne import emitters_adex as ea  # noqa: E402
import jomission  # noqa: E402
from jomission.laminar import apical_cable_plausibility as acp  # noqa: E402
from jomission.laminar import emergence_adex as em  # noqa: E402
from jomission.laminar import endogenous_covariance as ec  # noqa: E402
from jomission.laminar import source_geometry_factorial as sgf  # noqa: E402
from run_lansa_p1_unified_circuit_and_ephaptic import _JIT_SCAN_P1_CACHE, _simulate_cached_p1  # noqa: E402
from run_lansa_p4_natural_emergent_motif import _compute_macaque_counts  # noqa: E402
from run_lansa_p5_full_programme import calibrate_rate_matched_drive  # noqa: E402
from run_lansa_p6_exact_spatial_and_ablation import build_p6_spec  # noqa: E402
from run_lansa_p7_mechanistic_dissection import compute_spectral_map_metrics  # noqa: E402
from run_lansa_p8_scientific_closure import _lsa_kernel_segment  # noqa: E402
from run_lansa_realizability_audit_and_spiking_transfer import CHANNELS, FREQS, PROTO, _pearson  # noqa: E402

SEEDS = [1001, 1002, 1003]
DURATION_MS = 5000.0
DISCARD_MS = 1000
DT_MS = 0.2
T_CRIT_DF2 = 4.30265  # t_{0.975, df=2}

OUT_JSON = ROOT / "results" / "lansa_divergence" / "lansa_p11_superficial_theta_v1.json"
OUT_FIG = ROOT / "results" / "lansa_divergence" / "fig_lansa_p11_superficial_theta.png"

CH_S = (CHANNELS >= -0.55) & (CHANNELS <= -0.15)
CH_M = (CHANNELS > -0.15) & (CHANNELS <= 0.25)
CH_D = CHANNELS > 0.25

B_TH = (FREQS >= 4.0) & (FREQS <= 8.0)
B_AB = (FREQS >= 10.0) & (FREQS <= 30.0)
B_GM40 = (FREQS >= 40.0) & (FREQS <= 100.0)
TGT_TH = PROTO[:, B_TH].mean(axis=1)

PROTO_TH_SD = float(np.mean(PROTO[CH_S][:, B_TH]) / np.mean(PROTO[CH_D][:, B_TH]))
PROTO_AB_SD = float(np.mean(PROTO[CH_S][:, B_AB]) / np.mean(PROTO[CH_D][:, B_AB]))
PROTO_GM_SD = float(np.mean(PROTO[CH_S][:, B_GM40]) / np.mean(PROTO[CH_D][:, B_GM40]))
PROTO_DELTA_TH_AB_LOG10 = float(math.log10(PROTO_TH_SD) - math.log10(PROTO_AB_SD))


def _clear_runtime_caches() -> None:
    _JIT_SCAN_P1_CACHE.clear()
    jax.clear_caches()
    gc.collect()


def _mean_sem(vals: list[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    m = float(np.mean(arr))
    s = float(np.std(arr, ddof=1) / np.sqrt(arr.size)) if arr.size > 1 else 0.0
    return m, s


def _paired_ci(a: list[float], b: list[float]) -> dict[str, Any]:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    m = float(np.mean(diff))
    if diff.size > 1:
        s = float(np.std(diff, ddof=1) / np.sqrt(diff.size))
        half = T_CRIT_DF2 * s
    else:
        s = 0.0
        half = 0.0
    return {"mean_delta": m, "sem_paired": s, "ci95": [m - half, m + half]}


def _build_p11_lsa_kernels_proto(
    x_pos: np.ndarray,
    y_pos: np.ndarray,
    z_pos: np.ndarray,
    sp: dict[str, Any],
    *,
    rho_excl_mm: float = 0.030,
    n_tpl: int = 100,
    seed: int = 20261215,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Build exact Kirchhoff finite-cable LSA kernels [N_E, 21, 150, 4] in chunks for low peak RAM."""
    rng = np.random.default_rng(int(seed))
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
    z_all = np.concatenate([CHANNELS, [-0.80, -0.70]])
    K_pia = np.zeros((n_e, CHANNELS.size, FREQS.size, 4), dtype=np.complex64)
    max_kcl = 0.0
    offset = 0
    chunk = 2500

    for lay, idx_l in zip(em.LAYERS, e_idx_list):
        n_l = int(idx_l.size)
        lengths = sgf._trunc_normal(rng, L_means[lay], 0.20 * L_means[lay], 0.6 * L_means[lay], 1.4 * L_means[lay], n_tpl)
        diams = sgf._trunc_normal(rng, d_means[lay], 0.20 * d_means[lay], 1.0, 6.0, n_tpl)
        x_l, y_l, z_l = x_pos[idx_l], y_pos[idx_l], z_pos[idx_l]
        tpl_idx = np.arange(n_l) % n_tpl
        rho_eff = np.maximum(np.sqrt(x_l ** 2 + y_l ** 2), float(rho_excl_mm))

        for ri in range(4):
            x_syns = rng.uniform(*x_ranges[(lay, ri)], size=n_tpl)
            x_mm_tpl = np.zeros((n_tpl, 32), dtype=np.float64)
            im_tpl = np.zeros((n_tpl, 32, FREQS.size), dtype=np.complex128)
            ds_tpl = np.zeros(n_tpl, dtype=np.float64)
            for ti in range(n_tpl):
                len_use = min(float(lengths[ti]), 0.45) if lay == "S" else float(lengths[ti])
                ds_tpl[ti] = len_use / 32.0
                sol = acp.solve_finite_rall_cable_return(
                    length_mm=len_use, diam_um=float(diams[ti]), rm_kohm_cm2=20.0,
                    ra_ohm_cm=150.0, cm_uf_cm2=1.0, freqs_hz=FREQS, x_syn_frac=float(x_syns[ti]),
                    soma_diam_um=float(soma_ums[lay]), n_seg=32,
                )
                max_kcl = max(max_kcl, float(sol["kirchhoff_err"]))
                x_mm_tpl[ti] = sol["x_mm"]
                im_tpl[ti] = sol["im_xf"]
            for c0 in range(0, n_l, chunk):
                c1 = min(n_l, c0 + chunk)
                t_c = tpl_idx[c0:c1]
                z_seg = z_l[c0:c1, None] - x_mm_tpl[t_c]
                K_vc = _lsa_kernel_segment(z_all, z_seg, ds_tpl[t_c], rho_eff[c0:c1], sigma_s_m=0.30)
                K_cf = np.einsum("ncs,nsf->ncf", K_vc, im_tpl[t_c])
                K_pia[offset + c0 : offset + c1, :, :, ri] = (K_cf[:, :-2, :] - K_cf[:, -1:, :]).astype(np.complex64)
        offset += n_l

    if max_kcl >= 1e-12:
        raise RuntimeError(f"Kirchhoff violated: max_kcl={max_kcl}")
    return all_e_idx, K_pia, max_kcl


def _apply_slow_nmda(sp: dict[str, Any], nmda_mode: str) -> None:
    """Split E->* rec=0 synaptic weight into fast AMPA (2 ms, rec 0) and charge-matched slow NMDA (80 ms, rec 7)."""
    if nmda_mode == "none":
        return
    taus = list(sp["receptor_tau_ms"])
    taus[7] = 80.0
    sp["receptor_tau_ms"] = tuple(taus)

    pre = sp["edge_pre"]
    post = sp["edge_post"]
    w = sp["edge_weight_nS"]
    rec = sp["edge_receptor"]
    del_s = sp["edge_delay_steps"]

    is_rec0 = rec == 0
    is_other = ~is_rec0
    if not np.any(is_rec0):
        return

    pre0 = pre[is_rec0]
    post0 = post[is_rec0]
    w0 = w[is_rec0]
    del0 = del_s[is_rec0]

    if nmda_mode == "uniform":
        f_slow = np.full(w0.size, 0.50, dtype=np.float32)
    elif nmda_mode == "superficial":
        s_start = sp["pop_slices"]["S_E"].start
        s_stop = max(sl.stop for pn, sl in sp["pop_slices"].items() if pn.startswith("S_"))
        in_sup_post = (post0 >= s_start) & (post0 < s_stop)
        f_slow = np.where(in_sup_post, 0.65, 0.15).astype(np.float32)
    else:
        raise ValueError(f"Unknown nmda_mode: {nmda_mode!r}")

    w_fast = (1.0 - f_slow) * w0
    w_slow = f_slow * w0 * (2.0 / 80.0)
    charge_before = float(np.sum(w0, dtype=np.float64) * 2.0)
    charge_after = float(np.sum(w_fast, dtype=np.float64) * 2.0 + np.sum(w_slow, dtype=np.float64) * 80.0)
    if abs(charge_after - charge_before) / max(charge_before, 1e-12) >= 1e-4:
        raise RuntimeError(f"NMDA charge conservation error: {charge_after} vs {charge_before}")

    sp["edge_pre"] = np.concatenate([pre[is_other], pre0, pre0])
    sp["edge_post"] = np.concatenate([post[is_other], post0, post0])
    sp["edge_weight_nS"] = np.concatenate([w[is_other], w_fast, w_slow]).astype(np.float32)
    sp["edge_receptor"] = np.concatenate([rec[is_other], np.zeros(w0.size, dtype=np.int32), np.full(w0.size, 7, dtype=np.int32)])
    sp["edge_delay_steps"] = np.concatenate([del_s[is_other], del0, del0])


def _apply_sup_adaptation(sp: dict[str, Any], adapt_mode: str) -> None:
    if adapt_mode == "baseline":
        return
    if adapt_mode != "sup_theta_150ms":
        raise ValueError(f"Unknown adapt_mode: {adapt_mode!r}")
    import jax.numpy as jnp

    p = sp["params"]
    tauw = np.asarray(p.tauw_ms).copy()
    b_arr = np.asarray(p.b_pA).copy()
    sl = sp["pop_slices"]["S_E"]
    tauw[sl] = 150.0
    b_arr[sl] = 100.0
    sp["params"] = p._replace(
        tauw_ms=jnp.asarray(tauw, dtype=p.tauw_ms.dtype),
        b_pA=jnp.asarray(b_arr, dtype=p.b_pA.dtype),
    )


def _build_p11_sheet_spec(
    *,
    kind: str,
    n_total: int = 5000,
    r_sheet_mm: float = 0.80,
    horiz_mode: str = "none",
    f_horiz: float = 0.0,
    sigma_horiz_mm: float = 0.80,
    v_horiz_mm_per_ms: float = 0.30,
    nmda_mode: str = "none",
    adapt_mode: str = "baseline",
    ref_edge_counts: dict[str, int] | None = None,
    seed: int = 1,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
    """Construct P11 3D cortical sheet with chunked edge builder (low RAM for N<=20k)."""
    if kind == "baseline_p6":
        return build_p6_spec(sigma_xy_mm=0.20, intralaminar_pv=True, delay_mode="3d", seed=seed)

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

    ws = 1.0
    q_ee = 2.0 * ws
    q_e_inh = 3.0 * ws
    q_vip_inh = 5.0 * ws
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
    vel_list: list[np.ndarray] = []
    edge_counts: dict[str, int] = {}

    sigma_loc = 0.20 * (float(r_sheet_mm) / 0.80) if ref_edge_counts is not None else 0.20
    chunk = 1000

    for b_pre in pop_names:
        l_pre, ct_pre = b_pre.split("_")
        s_pre = pop_slices[b_pre]
        idx_pre = np.arange(s_pre.start, s_pre.stop, dtype=np.int32)
        sigma_z = 0.15 if ct_pre == "PV" else 0.50

        for b_post in pop_names:
            l_post, ct_post = b_post.split("_")
            if ct_pre == "PV" and l_pre != l_post:
                continue
            s_post = pop_slices[b_post]
            idx_post = np.arange(s_post.start, s_post.stop, dtype=np.int32)

            p_raw = float(em_probs.get((l_pre, ct_pre, l_post, ct_post), 0.0))
            p_local = min(0.55, max(0.0, p_raw * scale_allen))
            if p_local <= 0.0:
                continue

            if ref_edge_counts is not None:
                k_target = int(ref_edge_counts.get(f"{b_pre}->{b_post}", 0))
                if k_target <= 0:
                    continue
            else:
                k_target = -1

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

            apply_horiz = (
                (horiz_mode == "uniform" and ct_pre == "E")
                or (horiz_mode == "superficial" and l_pre == "S" and ct_pre == "E" and l_post == "S")
            )
            vel_edge = float(v_horiz_mm_per_ms) if apply_horiz else 0.15

            def _kernel_chunk(pre_sl: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
                dx = x_pos[pre_sl][:, None] - x_pos[idx_post][None, :]
                dy = y_pos[pre_sl][:, None] - y_pos[idx_post][None, :]
                dz = z_pos[pre_sl][:, None] - z_pos[idx_post][None, :]
                dxy2 = dx * dx + dy * dy
                dz2 = dz * dz
                k_loc = np.exp(-dxy2 / (2.0 * sigma_loc ** 2) - dz2 / (2.0 * sigma_z ** 2))
                if apply_horiz and f_horiz > 0.0:
                    k_hor = ((sigma_loc / float(sigma_horiz_mm)) ** 2) * np.exp(
                        -dxy2 / (2.0 * float(sigma_horiz_mm) ** 2) - dz2 / (2.0 * sigma_z ** 2)
                    )
                    w_mat = (1.0 - float(f_horiz)) * k_loc + float(f_horiz) * k_hor
                else:
                    w_mat = k_loc
                return w_mat, dxy2, dz2

            if ref_edge_counts is not None:
                w_sum = 0.0
                for c0 in range(0, idx_pre.size, chunk):
                    c1 = min(idx_pre.size, c0 + chunk)
                    w_mat, _, _ = _kernel_chunk(idx_pre[c0:c1])
                    if b_pre == b_post:
                        rows_g = np.arange(c0, c1)[:, None]
                        cols_g = np.arange(idx_post.size)[None, :]
                        w_mat = np.where(rows_g == cols_g, 0.0, w_mat)
                    w_sum += float(np.sum(w_mat, dtype=np.float64))
                alpha_prob = float(k_target) / max(w_sum, 1e-12)
            else:
                alpha_prob = p_local

            pair_count = 0
            for c0 in range(0, idx_pre.size, chunk):
                c1 = min(idx_pre.size, c0 + chunk)
                pre_sl = idx_pre[c0:c1]
                w_mat, dxy2, dz2 = _kernel_chunk(pre_sl)
                cap_p = 0.85 if ref_edge_counts is not None else 0.55
                p_ij = np.minimum(cap_p, alpha_prob * w_mat)
                if b_pre == b_post:
                    rows_g = np.arange(c0, c1)[:, None]
                    cols_g = np.arange(idx_post.size)[None, :]
                    p_ij = np.where(rows_g == cols_g, 0.0, p_ij)
                mat = rng.random(p_ij.shape) < p_ij
                ii, jj = np.nonzero(mat)
                if ii.size == 0:
                    continue
                pre_list.append(pre_sl[ii])
                post_list.append(idx_post[jj])
                w_list.append(np.full(ii.size, w0, dtype=np.float32))
                rec_list.append(np.full(ii.size, rec, dtype=np.int32))
                d3d_list.append(np.sqrt(dxy2[ii, jj] + dz2[ii, jj]))
                vel_list.append(np.full(ii.size, vel_edge, dtype=np.float64))
                pair_count += int(ii.size)
            if pair_count > 0:
                edge_counts[f"{b_pre}->{b_post}"] = pair_count

    d3d = np.concatenate(d3d_list)
    vel_all = np.concatenate(vel_list)
    delay_ms = np.clip(1.0 + d3d / vel_all + rng.uniform(0.0, 1.5, size=d3d.size), 1.0, 45.0)
    edge_delay_steps = np.maximum(1, np.rint(delay_ms / DT_MS).astype(np.int32))

    sp: dict[str, Any] = {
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
        "edge_counts": edge_counts,
        "receptor_tau_ms": receptor_tau,
        "receptor_reversal_mV": receptor_rev,
        "ext_targets": np.arange(actual_n, dtype=np.int32),
        "ext_weight_nS": 2.0,
    }
    _apply_slow_nmda(sp, nmda_mode)
    _apply_sup_adaptation(sp, adapt_mode)
    return sp, x_pos, y_pos, z_pos


def _fit_theta_peak(freqs: np.ndarray, psd: np.ndarray) -> dict[str, float]:
    """Fit 1/f^chi on [12..140 Hz] anchor and quantify superficial [4..8 Hz] residual bump."""
    anchor = (freqs >= 12.0) & (freqs <= 140.0)
    log_f = np.log10(freqs[anchor])
    log_p = np.log10(np.maximum(psd[anchor], 1e-30))
    slope, intercept = np.polyfit(log_f, log_p, 1)
    aper_psd = 10.0 ** (intercept + slope * np.log10(freqs))
    resid_db = 10.0 * np.log10(np.maximum(psd, 1e-30) / np.maximum(aper_psd, 1e-30))

    th_mask = (freqs >= 4.0) & (freqs <= 8.0)
    th_freqs = freqs[th_mask]
    th_resid = resid_db[th_mask]
    pk_idx = int(np.argmax(th_resid))
    return {
        "chi_12_140": float(-slope),
        "sup_theta_peak_db": float(th_resid[pk_idx]),
        "sup_theta_peak_hz": float(th_freqs[pk_idx]),
        "sup_theta_mean_resid_db": float(np.mean(th_resid)),
    }


def _compute_p11_lfp_and_metrics(
    i5_all: np.ndarray,
    K_lsa_proto: np.ndarray,
    r_e: np.ndarray,
    idx_f_proto: np.ndarray,
    *,
    rng_shuffle: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Single chunked multitaper pass computing PROTO maps, theta S/D, components, and core/annulus breakdown."""
    x_cells = i5_all[:, :, [0, 1, 3, 4]]
    if rng_shuffle is not None:
        x_cells = x_cells.copy()
        T_len, N_E, _ = x_cells.shape
        shifts = rng_shuffle.integers(250, T_len - 250, size=N_E)
        for ni in range(N_E):
            x_cells[:, ni, :] = np.roll(x_cells[:, ni, :], int(shifts[ni]), axis=0)

    T, N_E, _ = x_cells.shape
    C, F = K_lsa_proto.shape[1], K_lsa_proto.shape[2]
    tapers = dpss(1000, 2.0, Kmax=3)
    n_win = T // 1000
    n_real = float(n_win * tapers.shape[0])
    is_core = r_e < 0.80
    has_annulus = bool(np.any(~is_core))
    chunk = 4500

    P_self = np.zeros((C, F), dtype=np.float64)
    P_exact = np.zeros((C, F), dtype=np.float64)
    P_comp = np.zeros((C, F, 4), dtype=np.float64)
    P_core = np.zeros((C, F), dtype=np.float64)
    P_ann = np.zeros((C, F), dtype=np.float64)

    for wi in range(n_win):
        seg = x_cells[wi * 1000 : (wi + 1) * 1000]
        seg_c = seg - seg.mean(axis=0, keepdims=True)
        for ki in range(tapers.shape[0]):
            Q = np.fft.rfft(tapers[ki, :, None, None] * seg_c, axis=0)[idx_f_proto].transpose(1, 0, 2)
            phi_tot = np.zeros((C, F), dtype=np.complex128)
            phi_comp = np.zeros((C, F, 4), dtype=np.complex128)
            phi_core = np.zeros((C, F), dtype=np.complex128)
            phi_ann = np.zeros((C, F), dtype=np.complex128)

            for c0 in range(0, N_E, chunk):
                c1 = min(N_E, c0 + chunk)
                K_ch = K_lsa_proto[c0:c1]
                Q_ch = Q[c0:c1]
                a_ch = np.einsum("ncfr,nfr->ncf", K_ch, Q_ch)
                P_self += np.sum(a_ch.real ** 2 + a_ch.imag ** 2, axis=0)
                phi_tot += np.sum(a_ch, axis=0)
                phi_comp += np.einsum("ncfr,nfr->cfr", K_ch, Q_ch)
                core_ch = is_core[c0:c1]
                if np.any(core_ch):
                    phi_core += np.sum(a_ch[core_ch], axis=0)
                if has_annulus and np.any(~core_ch):
                    phi_ann += np.sum(a_ch[~core_ch], axis=0)

            P_exact += phi_tot.real ** 2 + phi_tot.imag ** 2
            P_comp += phi_comp.real ** 2 + phi_comp.imag ** 2
            P_core += phi_core.real ** 2 + phi_core.imag ** 2
            P_ann += phi_ann.real ** 2 + phi_ann.imag ** 2

    P_self /= n_real
    P_exact /= n_real
    P_comp /= n_real
    P_core /= n_real
    P_ann /= n_real
    P_cross = P_exact - P_self

    th_prof = np.mean(P_exact[:, B_TH], axis=1)
    ab_prof = np.mean(P_exact[:, B_AB], axis=1)
    gm_prof = np.mean(P_exact[:, B_GM40], axis=1)

    th_sd = float(np.mean(P_exact[CH_S][:, B_TH]) / max(float(np.mean(P_exact[CH_D][:, B_TH])), 1e-30))
    ab_sd = float(np.mean(P_exact[CH_S][:, B_AB]) / max(float(np.mean(P_exact[CH_D][:, B_AB])), 1e-30))
    gm_sd = float(np.mean(P_exact[CH_S][:, B_GM40]) / max(float(np.mean(P_exact[CH_D][:, B_GM40])), 1e-30))
    delta_th_ab = float(math.log10(max(th_sd, 1e-12)) - math.log10(max(ab_sd, 1e-12)))

    z_pk_th = float(CHANNELS[int(np.argmax(th_prof))])
    z_pk_ab = float(CHANNELS[int(np.argmax(ab_prof))])
    z_pk_gm = float(CHANNELS[int(np.argmax(gm_prof))])

    if rng_shuffle is not None:
        p_sup_th = float(np.mean(P_exact[CH_S][:, B_TH]))
        p_sup_cross = float(np.mean(P_cross[CH_S][:, B_TH]))
        return {
            "circ_sup_f_cross_theta": float(p_sup_cross / max(p_sup_th, 1e-30)),
            "circ_th_sup_deep_ratio": th_sd,
            "circ_delta_th_minus_ab_log10": delta_th_ab,
        }

    sc = compute_spectral_map_metrics(P_exact)
    mu = P_exact.mean(axis=0, keepdims=True)
    sd = np.maximum(P_exact.std(axis=0, keepdims=True), 1e-12)
    R_std = (P_exact - mu) / sd
    r_th = _pearson(R_std[:, B_TH].mean(axis=1), TGT_TH)

    p_sup_curve = np.mean(P_exact[CH_S], axis=0)
    th_fit = _fit_theta_peak(FREQS, p_sup_curve)

    p_sup_th_raw = float(np.mean(P_exact[CH_S][:, B_TH]))
    p_sup_th_self = float(np.mean(P_self[CH_S][:, B_TH]))
    p_sup_th_cross = float(np.mean(P_cross[CH_S][:, B_TH]))

    comp_vals = [float(np.mean(P_comp[CH_S][:, B_TH, ri])) for ri in range(4)]
    sup_theta_components = {
        "AMPA_NMDA_local": comp_vals[0],
        "AMPA_S2D": comp_vals[1],
        "PV": comp_vals[2],
        "SST_VIP": comp_vals[3],
        "cross_component": float(p_sup_th_raw - sum(comp_vals)),
    }
    if abs(sum(sup_theta_components.values()) - p_sup_th_raw) / max(p_sup_th_raw, 1e-12) >= 1e-7:
        raise RuntimeError("Theta component conservation violated")

    c_th = float(np.mean(P_core[CH_S][:, B_TH]))
    a_th = float(np.mean(P_ann[CH_S][:, B_TH]))
    x_th = float(p_sup_th_raw - c_th - a_th)
    if abs((c_th + a_th + x_th) - p_sup_th_raw) / max(p_sup_th_raw, 1e-12) >= 1e-7:
        raise RuntimeError("Radial core/annulus theta conservation violated")

    p_sup_gm_raw = max(float(np.mean(P_exact[CH_S][:, B_GM40])), 1e-30)
    c_gm = float(np.mean(P_core[CH_S][:, B_GM40]))
    a_gm = float(np.mean(P_ann[CH_S][:, B_GM40]))
    x_gm = float(p_sup_gm_raw - c_gm - a_gm)

    R_col_max = P_exact / np.maximum(np.max(P_exact, axis=0, keepdims=True), 1e-30)
    return {
        "ssim_100": float(sc["ssim_100"]),
        "r_th": float(r_th),
        "r_ab": float(sc["r_ab"]),
        "r_gm40": float(sc["r_gm40"]),
        "z_pk_th_mm": z_pk_th,
        "z_pk_ab_mm": z_pk_ab,
        "z_pk_gm_mm": z_pk_gm,
        "z_pk_th_minus_ab_mm": float(z_pk_th - z_pk_ab),
        "th_sup_deep_ratio": th_sd,
        "ab_sup_deep_ratio": ab_sd,
        "gm_sup_deep_ratio": gm_sd,
        "delta_th_minus_ab_log10": delta_th_ab,
        "chi_12_140": th_fit["chi_12_140"],
        "sup_theta_peak_db": th_fit["sup_theta_peak_db"],
        "sup_theta_peak_hz": th_fit["sup_theta_peak_hz"],
        "sup_theta_raw": p_sup_th_raw,
        "sup_theta_self": p_sup_th_self,
        "sup_theta_cross": p_sup_th_cross,
        "sup_f_cross_theta": float(p_sup_th_cross / max(p_sup_th_raw, 1e-30)),
        "sup_theta_components": sup_theta_components,
        "sup_theta_frac_core": float(c_th / max(p_sup_th_raw, 1e-30)),
        "sup_theta_frac_annulus": float(a_th / max(p_sup_th_raw, 1e-30)),
        "sup_theta_frac_core_annulus_cross": float(x_th / max(p_sup_th_raw, 1e-30)),
        "sup_gamma_frac_core": float(c_gm / p_sup_gm_raw),
        "sup_gamma_frac_annulus": float(a_gm / p_sup_gm_raw),
        "sup_gamma_frac_core_annulus_cross": float(x_gm / p_sup_gm_raw),
        "_th_prof_norm": np.mean(R_col_max[:, B_TH], axis=1),
        "_ab_prof_norm": np.mean(R_col_max[:, B_AB], axis=1),
    }


def _compute_spatial_coherence_and_phase_lag(
    sp_eval: np.ndarray,
    pop_slices: dict[str, slice],
    x_pos: np.ndarray,
    y_pos: np.ndarray,
    dt_ms: float,
) -> dict[str, list[dict[str, float]]]:
    """Measure S_E and D_E spike coherence C(d, f) and phase lag DeltaPhi(d, f) from central patch."""
    bin_steps = int(round(1.0 / dt_ms))
    n_ms = sp_eval.shape[0] // bin_steps
    sp_1ms = sp_eval[: n_ms * bin_steps].reshape(n_ms, bin_steps, sp_eval.shape[1]).sum(axis=1)
    r_all = np.sqrt(x_pos ** 2 + y_pos ** 2)
    tapers = dpss(1000, 2.0, Kmax=3)
    n_win = n_ms // 1000
    f_w = np.fft.rfftfreq(1000, d=0.001)
    bands = {
        "theta": (f_w >= 4.0) & (f_w <= 8.0),
        "alpha_beta": (f_w >= 10.0) & (f_w <= 30.0),
        "gamma": (f_w >= 40.0) & (f_w <= 90.0),
    }
    ring_bounds = [(0.40, 0.80), (0.80, 1.60), (1.60, 3.20), (3.20, 6.40)]
    out: dict[str, list[dict[str, float]]] = {}

    for lay in ("S", "D"):
        sl = pop_slices[f"{lay}_E"]
        idx_l = np.arange(sl.start, sl.stop)
        r_l = r_all[idx_l]
        r_core_hi = 0.80 if float(np.max(r_l)) > 4.0 else 0.40
        core_mask = r_l < r_core_hi
        rows: list[dict[str, float]] = []
        if int(np.sum(core_mask)) < 15:
            out[f"{lay}_E"] = rows
            continue
        r0_mean = float(np.mean(r_l[core_mask]))
        tr0 = 1000.0 * sp_1ms[:, idx_l[core_mask]].mean(axis=1)
        tr0 -= tr0.mean()

        for r_lo, r_hi in ring_bounds:
            if r_lo < r_core_hi - 1e-6:
                continue
            rmask = (r_l >= r_lo) & (r_l < r_hi)
            if int(np.sum(rmask)) < 15:
                continue
            d_mm = float(np.mean(r_l[rmask]) - r0_mean)
            trk = 1000.0 * sp_1ms[:, idx_l[rmask]].mean(axis=1)
            trk -= trk.mean()

            s00 = np.zeros(f_w.size, dtype=np.float64)
            skk = np.zeros(f_w.size, dtype=np.float64)
            s0k = np.zeros(f_w.size, dtype=np.complex128)
            for wi in range(n_win):
                a0 = tr0[wi * 1000 : (wi + 1) * 1000]
                ak = trk[wi * 1000 : (wi + 1) * 1000]
                for ki in range(tapers.shape[0]):
                    f0 = np.fft.rfft(tapers[ki] * a0)
                    fk = np.fft.rfft(tapers[ki] * ak)
                    s00 += f0.real ** 2 + f0.imag ** 2
                    skk += fk.real ** 2 + fk.imag ** 2
                    s0k += f0 * np.conj(fk)
            coh = (s0k.real ** 2 + s0k.imag ** 2) / np.maximum(s00 * skk, 1e-30)
            entry: dict[str, float] = {"r_lo_mm": r_lo, "r_hi_mm": r_hi, "d_mm": d_mm, "n_ring": int(np.sum(rmask))}
            for bname, bm in bands.items():
                entry[f"{bname}_coh"] = float(np.mean(coh[bm]))
                entry[f"{bname}_phase_deg"] = float(abs(math.degrees(np.angle(np.mean(s0k[bm])))))
            rows.append(entry)
        out[f"{lay}_E"] = rows
    return out


def _run_sim_p11(sp: dict[str, Any], ext_hz: dict[str, float], all_e_idx: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    n_steps = int(round(DURATION_MS / DT_MS))
    bin_steps = int(round(1.0 / DT_MS))
    disc_steps = DISCARD_MS * bin_steps
    ext_delay_steps = int(round(2.0 / DT_MS))
    delays = np.asarray(sp["edge_delay_steps"], dtype=np.int32)
    lv = np.zeros(sp["n_total"], dtype=np.float64)
    for pn, sl in sp["pop_slices"].items():
        lv[sl] = float(ext_hz[pn]) * (DT_MS / 1000.0)
    eph = ec.build_eph1_operators_for_emergence_spec(sp, 1.0)
    em_masks = np.zeros((3, sp["n_total"]), dtype=np.float32)
    for li, lay in enumerate(em.LAYERS):
        em_masks[li, sp["pop_slices"][f"{lay}_E"]] = 1.0

    # Zero external theta/oscillatory drive (Guard 1)
    stim_zero = np.zeros((int(round(DURATION_MS)), sp["n_total"]), dtype=np.float32)
    sim = _simulate_cached_p1(
        sp["params"], n_steps=n_steps, dt_ms=DT_MS, edge_pre=sp["edge_pre"], edge_post=sp["edge_post"],
        edge_weight_nS=sp["edge_weight_nS"], edge_receptor=sp["edge_receptor"], edge_delay_steps=delays,
        receptor_reversal_mV=sp["receptor_reversal_mV"], receptor_tau_ms=tuple(sp["receptor_tau_ms"]),
        I_ext_pA=np.zeros(sp["n_total"], dtype=np.float32), ext_targets=sp["ext_targets"],
        ext_lambda=lv, ext_weight_nS=float(sp["ext_weight_nS"]), ext_delay_steps=ext_delay_steps,
        key=jax.random.PRNGKey(71000 + int(seed)), sample_e_idx=all_e_idx,
        R_eph=eph["R_eph"], C_eph=eph["C_eph"], e_op=eph["e_op"], alpha_eph=1.0,
        q_replay=None, record_q=False, e_layer_masks=em_masks, I_stim_1ms_pA=stim_zero,
    )
    sp_eval = np.asarray(sim["spikes"][disc_steps:], dtype=np.float64)
    eval_s = sp_eval.shape[0] * (DT_MS / 1000.0)
    rates = {pn: float(np.sum(sp_eval[:, sl]) / ((sl.stop - sl.start) * eval_s)) for pn, sl in sp["pop_slices"].items()}
    i5_all = np.asarray(sim["I_5comp_1ms"][DISCARD_MS:], dtype=np.float64)
    return i5_all, sp_eval, rates


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Run 1-seed smoke verification")
    parser.add_argument("--allow-cpu", action="store_true", help="Allow CPU backend explicitly")
    args = parser.parse_args()

    jomission_path = pathlib.Path(jomission.__file__).resolve()
    if not jomission_path.is_relative_to(ROOT):
        raise RuntimeError(f"Provenance error: jomission from {jomission_path}, expected under {ROOT}")
    import hashlib
    expected_jf = str(json.loads((ROOT / "manifests" / "current_state.json").read_text())["jaxfne_version"])
    if str(jaxfne.__version__) != expected_jf:
        raise RuntimeError(f"Expected jaxfne=={expected_jf}, got {jaxfne.__version__}")
    ref = json.loads((ROOT / "manifests" / "harness" / "jaxfne_reference.json").read_text())
    jf_root = pathlib.Path(jaxfne.__file__).resolve().parent
    h = hashlib.sha256()
    for rel, p in sorted((p.relative_to(jf_root).as_posix(), p) for p in jf_root.rglob("*.py")):
        h.update(f"{rel}\0{hashlib.sha256(p.read_bytes()).hexdigest()}\n".encode())
    if ref.get("jaxfne_version") != expected_jf or h.hexdigest() != ref.get("digest"):
        raise RuntimeError(
            f"Provenance error: imported jaxfne ({jf_root}, sha256={h.hexdigest()[:12]}) "
            f"does not match jaxfne_reference.json ({ref.get('jaxfne_version')}, {str(ref.get('digest'))[:12]})"
        )
    backend = str(jax.default_backend())
    if not args.allow_cpu and backend != "gpu":
        raise RuntimeError(f"GPU required unless --allow-cpu passed (got {backend!r})")

    t0 = time.perf_counter()
    seeds = [SEEDS[0]] if args.smoke else list(SEEDS)
    print(f"[LANSA-P11] Starting ({'SMOKE 1-seed' if args.smoke else 'FULL 3-seed'}) | backend={backend} | jaxfne={jaxfne.__version__}", flush=True)

    f_w = np.fft.rfftfreq(1000, d=0.001)
    idx_f_proto = np.array([int(np.argmin(np.abs(f_w - fq))) for fq in FREQS], dtype=np.int64)

    # First build T0 to obtain reference edge_counts for fixed-N wide sheets
    sp_t0, _, _, _ = _build_p11_sheet_spec(kind="baseline_p6", seed=1)
    ref_counts = copy.deepcopy(sp_t0["edge_counts"])
    del sp_t0
    gc.collect()

    arm_specs: list[tuple[str, dict[str, Any]]] = [
        ("T0_Baseline_R0.8_N5k", {"kind": "baseline_p6", "n_total": 5000, "r_sheet_mm": 0.80, "horiz_mode": "none", "f_horiz": 0.0, "sigma_horiz_mm": 0.20, "v_horiz_mm_per_ms": 0.15, "nmda_mode": "none", "adapt_mode": "baseline", "ref_edge_counts": None}),
        ("T1a_ConstDens_R1.13_N10k", {"kind": "custom", "n_total": 10000, "r_sheet_mm": 1.1314, "horiz_mode": "none", "f_horiz": 0.0, "sigma_horiz_mm": 0.20, "v_horiz_mm_per_ms": 0.15, "nmda_mode": "none", "adapt_mode": "baseline", "ref_edge_counts": None}),
        ("T1b_ConstDens_R1.60_N20k", {"kind": "custom", "n_total": 20000, "r_sheet_mm": 1.60, "horiz_mode": "none", "f_horiz": 0.0, "sigma_horiz_mm": 0.20, "v_horiz_mm_per_ms": 0.15, "nmda_mode": "none", "adapt_mode": "baseline", "ref_edge_counts": None}),
        ("T2a_UniformHoriz_R3.2_N5k", {"kind": "custom", "n_total": 5000, "r_sheet_mm": 3.20, "horiz_mode": "uniform", "f_horiz": 0.30, "sigma_horiz_mm": 1.60, "v_horiz_mm_per_ms": 0.30, "nmda_mode": "none", "adapt_mode": "baseline", "ref_edge_counts": ref_counts}),
        ("T2b_SupHoriz_R3.2_N5k", {"kind": "custom", "n_total": 5000, "r_sheet_mm": 3.20, "horiz_mode": "superficial", "f_horiz": 0.30, "sigma_horiz_mm": 1.60, "v_horiz_mm_per_ms": 0.30, "nmda_mode": "none", "adapt_mode": "baseline", "ref_edge_counts": ref_counts}),
        ("T2c_SupHoriz_R6.4_N5k", {"kind": "custom", "n_total": 5000, "r_sheet_mm": 6.40, "horiz_mode": "superficial", "f_horiz": 0.30, "sigma_horiz_mm": 3.20, "v_horiz_mm_per_ms": 0.50, "nmda_mode": "none", "adapt_mode": "baseline", "ref_edge_counts": ref_counts}),
        ("T3a_SlowNMDA_Uniform_R0.8", {"kind": "custom", "n_total": 5000, "r_sheet_mm": 0.80, "horiz_mode": "none", "f_horiz": 0.0, "sigma_horiz_mm": 0.20, "v_horiz_mm_per_ms": 0.15, "nmda_mode": "uniform", "adapt_mode": "baseline", "ref_edge_counts": None}),
        ("T3b_SlowNMDA_SupEnriched_R0.8", {"kind": "custom", "n_total": 5000, "r_sheet_mm": 0.80, "horiz_mode": "none", "f_horiz": 0.0, "sigma_horiz_mm": 0.20, "v_horiz_mm_per_ms": 0.15, "nmda_mode": "superficial", "adapt_mode": "baseline", "ref_edge_counts": None}),
        ("T3c_Adapt150ms_Sup_R0.8", {"kind": "custom", "n_total": 5000, "r_sheet_mm": 0.80, "horiz_mode": "none", "f_horiz": 0.0, "sigma_horiz_mm": 0.20, "v_horiz_mm_per_ms": 0.15, "nmda_mode": "none", "adapt_mode": "sup_theta_150ms", "ref_edge_counts": None}),
        ("T4_Joint_SupHoriz_R3.2_SlowNMDA", {"kind": "custom", "n_total": 5000, "r_sheet_mm": 3.20, "horiz_mode": "superficial", "f_horiz": 0.30, "sigma_horiz_mm": 1.60, "v_horiz_mm_per_ms": 0.30, "nmda_mode": "superficial", "adapt_mode": "baseline", "ref_edge_counts": ref_counts}),
        ("T5_ConstDens_SupHoriz_R1.60_N20k", {"kind": "custom", "n_total": 20000, "r_sheet_mm": 1.60, "horiz_mode": "superficial", "f_horiz": 0.30, "sigma_horiz_mm": 0.80, "v_horiz_mm_per_ms": 0.30, "nmda_mode": "superficial", "adapt_mode": "baseline", "ref_edge_counts": None}),
    ]

    agg_keys = (
        "ssim_100", "r_th", "r_ab", "r_gm40",
        "z_pk_th_mm", "z_pk_ab_mm", "z_pk_gm_mm", "z_pk_th_minus_ab_mm",
        "th_sup_deep_ratio", "ab_sup_deep_ratio", "gm_sup_deep_ratio", "delta_th_minus_ab_log10",
        "chi_12_140", "sup_theta_peak_db", "sup_theta_peak_hz",
        "sup_theta_raw", "sup_theta_self", "sup_theta_cross", "sup_f_cross_theta",
        "sup_theta_frac_core", "sup_theta_frac_annulus", "sup_theta_frac_core_annulus_cross",
        "sup_gamma_frac_core", "sup_gamma_frac_annulus", "sup_gamma_frac_core_annulus_cross",
        "circ_sup_f_cross_theta", "circ_th_sup_deep_ratio", "circ_delta_th_minus_ab_log10",
    )
    comp_names = ("AMPA_NMDA_local", "AMPA_S2D", "PV", "SST_VIP", "cross_component")

    arms_out: dict[str, Any] = {}
    profiles_for_fig: dict[str, dict[str, np.ndarray]] = {}
    max_kcl_all = 0.0

    for arm_name, cfg in arm_specs:
        _clear_runtime_caches()
        t_arm = time.perf_counter()
        print(f"[LANSA-P11] === {arm_name} (N={cfg['n_total']}, R={cfg['r_sheet_mm']}mm) ===", flush=True)
        sp_arm, x_pos, y_pos, z_pos = _build_p11_sheet_spec(seed=1, **cfg)
        ext_arm = calibrate_rate_matched_drive(sp_arm, n_iters=6)
        _clear_runtime_caches()

        all_e_idx, K_proto, kcl_arm = _build_p11_lsa_kernels_proto(x_pos, y_pos, z_pos, sp_arm, rho_excl_mm=0.030)
        max_kcl_all = max(max_kcl_all, kcl_arm)
        r_e = np.sqrt(x_pos[all_e_idx] ** 2 + y_pos[all_e_idx] ** 2)

        seed_rows = []
        th_curves = []
        ab_curves = []
        coh_runs = []

        for s in seeds:
            i5, sp_eval, rates = _run_sim_p11(sp_arm, ext_arm, all_e_idx, s)
            met = _compute_p11_lfp_and_metrics(i5, K_proto, r_e, idx_f_proto)
            circ = _compute_p11_lfp_and_metrics(i5, K_proto, r_e, idx_f_proto, rng_shuffle=np.random.default_rng(5500 + s))
            coh = _compute_spatial_coherence_and_phase_lag(sp_eval, sp_arm["pop_slices"], x_pos, y_pos, DT_MS)
            coh_runs.append(coh)

            th_curves.append(met.pop("_th_prof_norm"))
            ab_curves.append(met.pop("_ab_prof_norm"))
            row = {**met, **circ, "seed": s, "rates_hz": {k: rates[k] for k in ("S_E", "S_PV", "S_SST", "M_E", "M_PV", "D_E", "D_PV")}}
            seed_rows.append(row)
            print(
                f"  [{arm_name} s{s}] S_E={rates['S_E']:.2f} D_E={rates['D_E']:.2f} | "
                f"Delta={row['delta_th_minus_ab_log10']:+.4f} th_SD={row['th_sup_deep_ratio']:.3f} ab_SD={row['ab_sup_deep_ratio']:.3f} "
                f"r_th={row['r_th']:.3f} r_ab={row['r_ab']:.3f} r_gm={row['r_gm40']:.3f} ssim={row['ssim_100']:.3f}",
                flush=True,
            )
            del i5, sp_eval
            gc.collect()

        summary: dict[str, Any] = {
            "config": {k: v for k, v in cfg.items() if k != "ref_edge_counts"},
            "n_total": int(sp_arm["n_total"]),
            "n_edges": int(sp_arm["edge_pre"].size),
            "r_sheet_mm": float(cfg["r_sheet_mm"]),
            "kirchhoff_err": float(kcl_arm),
            "rates_mean_hz": {pn: float(np.mean([r["rates_hz"][pn] for r in seed_rows])) for pn in seed_rows[0]["rates_hz"]},
            "sup_theta_components": {
                cn: {"mean": _mean_sem([r["sup_theta_components"][cn] for r in seed_rows])[0], "sem": _mean_sem([r["sup_theta_components"][cn] for r in seed_rows])[1]}
                for cn in comp_names
            },
            "_seed_rows": seed_rows,
            "runtime_s": round(time.perf_counter() - t_arm, 2),
        }
        for k in agg_keys:
            m, s_sem = _mean_sem([r[k] for r in seed_rows])
            summary[k] = {"mean": m, "sem": s_sem}

        # Average ring coherence & phase lag over seeds
        coh_avg: dict[str, list[dict[str, float]]] = {}
        for lkey in ("S_E", "D_E"):
            n_rings = len(coh_runs[0][lkey])
            ring_list: list[dict[str, float]] = []
            for ri in range(n_rings):
                r_base = coh_runs[0][lkey][ri]
                row_avg = {"r_lo_mm": r_base["r_lo_mm"], "r_hi_mm": r_base["r_hi_mm"], "d_mm": r_base["d_mm"], "n_ring": r_base["n_ring"]}
                for mk in ("theta_coh", "theta_phase_deg", "alpha_beta_coh", "alpha_beta_phase_deg", "gamma_coh", "gamma_phase_deg"):
                    m, s_sem = _mean_sem([cr[lkey][ri][mk] for cr in coh_runs])
                    row_avg[mk] = m
                    row_avg[f"{mk}_sem"] = s_sem
                ring_list.append(row_avg)
            coh_avg[lkey] = ring_list
        summary["spatial_coherence"] = coh_avg
        profiles_for_fig[arm_name] = {
            "th": np.mean(np.stack(th_curves, axis=0), axis=0),
            "ab": np.mean(np.stack(ab_curves, axis=0), axis=0),
        }
        arms_out[arm_name] = summary

        del K_proto, sp_arm, x_pos, y_pos, z_pos
        _clear_runtime_caches()

    # Paired contrasts vs T0 and matched pairs
    contrast_keys = (
        "delta_th_minus_ab_log10", "th_sup_deep_ratio", "ab_sup_deep_ratio", "gm_sup_deep_ratio",
        "r_th", "r_ab", "r_gm40", "ssim_100", "z_pk_th_minus_ab_mm",
        "sup_theta_peak_db", "sup_theta_raw", "sup_f_cross_theta", "sup_theta_frac_annulus",
    )
    t0_rows = arms_out["T0_Baseline_R0.8_N5k"]["_seed_rows"]
    for arm_name, arm_d in arms_out.items():
        if arm_name != "T0_Baseline_R0.8_N5k":
            arm_d["contrast_vs_t0"] = {k: _paired_ci([r[k] for r in arm_d["_seed_rows"]], [r[k] for r in t0_rows]) for k in contrast_keys}

    paired_contrasts = {
        "T2b_vs_T2a_SupVsUniformHoriz": {
            k: _paired_ci(
                [r[k] for r in arms_out["T2b_SupHoriz_R3.2_N5k"]["_seed_rows"]],
                [r[k] for r in arms_out["T2a_UniformHoriz_R3.2_N5k"]["_seed_rows"]],
            )
            for k in contrast_keys
        },
        "T3b_vs_T3a_SupVsUniformNMDA": {
            k: _paired_ci(
                [r[k] for r in arms_out["T3b_SlowNMDA_SupEnriched_R0.8"]["_seed_rows"]],
                [r[k] for r in arms_out["T3a_SlowNMDA_Uniform_R0.8"]["_seed_rows"]],
            )
            for k in contrast_keys
        },
        "T5_vs_T1b_SupHorizNMDAVsLocalN20k": {
            k: _paired_ci(
                [r[k] for r in arms_out["T5_ConstDens_SupHoriz_R1.60_N20k"]["_seed_rows"]],
                [r[k] for r in arms_out["T1b_ConstDens_R1.60_N20k"]["_seed_rows"]],
            )
            for k in contrast_keys
        },
    }

    for arm_d in arms_out.values():
        arm_d.pop("_seed_rows", None)

    out = {
        "schema_version": "lansa_p11.superficial_theta.v1",
        "smoke_mode": bool(args.smoke),
        "seeds": seeds,
        "jax_backend": backend,
        "jaxfne_version": str(jaxfne.__version__),
        "jomission_path": str(jomission_path),
        "operator": "O1_LSA_excl0.030",
        "kirchhoff_err": float(max_kcl_all),
        "external_theta_drive": False,
        "proto_reference": {
            "th_sup_deep_ratio": PROTO_TH_SD,
            "ab_sup_deep_ratio": PROTO_AB_SD,
            "gm_sup_deep_ratio": PROTO_GM_SD,
            "delta_th_minus_ab_log10": PROTO_DELTA_TH_AB_LOG10,
            "z_pk_th_mm": 0.0,
            "z_pk_ab_mm": 0.30,
            "z_pk_gm_mm": -0.20,
        },
        "arms": arms_out,
        "paired_contrasts": paired_contrasts,
        "runtime_s": round(time.perf_counter() - t0, 2),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")

    # 2x2 publication figure
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 8.8), constrained_layout=True)

    # Panel A: Empirical PROTO vs Key Model Laminar Theta Profiles
    ax = axes[0, 0]
    proto_th_norm = TGT_TH / max(float(np.max(TGT_TH)), 1e-12)
    proto_ab_norm = PROTO[:, B_AB].mean(axis=1) / max(float(np.max(PROTO[:, B_AB].mean(axis=1))), 1e-12)
    ax.plot(proto_th_norm, CHANNELS, "k-", lw=2.2, label="PROTO Theta (4-8 Hz)")
    ax.plot(proto_ab_norm, CHANNELS, "k--", lw=1.4, label="PROTO Alpha/Beta")
    key_arms_a = [
        ("T0_Baseline_R0.8_N5k", "#7f7f7f", "T0 Base R=0.8"),
        ("T1b_ConstDens_R1.60_N20k", "#1f77b4", "T1b Local N=20k"),
        ("T2b_SupHoriz_R3.2_N5k", "#2ca02c", "T2b SupHoriz R=3.2"),
        ("T3b_SlowNMDA_SupEnriched_R0.8", "#ff7f0e", "T3b SupNMDA R=0.8"),
        ("T4_Joint_SupHoriz_R3.2_SlowNMDA", "#9467bd", "T4 Joint R=3.2+NMDA"),
        ("T5_ConstDens_SupHoriz_R1.60_N20k", "#d62728", "T5 N=20k SupHoriz+NMDA"),
    ]
    for ak, col, lbl in key_arms_a:
        th_c = profiles_for_fig[ak]["th"]
        ax.plot(th_c / max(float(np.max(th_c)), 1e-12), CHANNELS, color=col, lw=1.5, label=lbl)
    ax.invert_yaxis()
    ax.set_xlabel("Relative power (max-normalized across depth)")
    ax.set_ylabel("Depth relative to L4 (mm)")
    ax.set_title("A. Empirical PROTO vs. Model Theta Depth Profiles")
    ax.legend(frameon=False, fontsize=7.0)

    # Panel B: Non-monotonicity index Delta_{th-ab} across all 11 arms
    ax = axes[0, 1]
    arm_names = [a for a, _ in arm_specs]
    short_lbls = [a.split("_", 1)[0] for a in arm_names]
    xb = np.arange(len(arm_names))
    deltas = [arms_out[a]["delta_th_minus_ab_log10"]["mean"] for a in arm_names]
    sems = [arms_out[a]["delta_th_minus_ab_log10"]["sem"] for a in arm_names]
    cols_b = ["#2ca02c" if d > 0 else "#1f77b4" for d in deltas]
    ax.bar(xb, deltas, yerr=sems, color=cols_b, capsize=3)
    ax.axhline(PROTO_DELTA_TH_AB_LOG10, color="#d62728", ls="--", lw=1.3, label=f"PROTO ({PROTO_DELTA_TH_AB_LOG10:+.3f})")
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xticks(xb)
    ax.set_xticklabels(short_lbls, fontsize=8.0)
    ax.set_ylabel(r"$\Delta_{\theta-\alpha\beta} = \log_{10}(S/D_\theta) - \log_{10}(S/D_{\alpha\beta})$")
    ax.set_title("B. Superficial Theta vs. Alpha/Beta Inversion Across Arms")
    ax.margins(y=0.18)
    ax.legend(frameon=False, fontsize=7.8)

    # Panel C: Spatial coherence and phase lag vs distance in S_E (T2c_SupHoriz_R6.4_N5k)
    ax = axes[1, 0]
    rings_t2c = arms_out["T2c_SupHoriz_R6.4_N5k"]["spatial_coherence"]["S_E"]
    if rings_t2c:
        dists = [r["d_mm"] for r in rings_t2c]
        ax.plot(dists, [r["theta_coh"] for r in rings_t2c], "o-", color="#d62728", lw=1.6, label="Theta Coh (4-8 Hz)")
        ax.plot(dists, [r["alpha_beta_coh"] for r in rings_t2c], "s-", color="#1f77b4", lw=1.5, label="Alpha/Beta Coh (10-30 Hz)")
        ax.plot(dists, [r["gamma_coh"] for r in rings_t2c], "^-", color="#2ca02c", lw=1.5, label="Gamma Coh (40-90 Hz)")
        ax.margins(y=0.22)
        ax2 = ax.twinx()
        ax2.plot(dists, [r["theta_phase_deg"] for r in rings_t2c], "o--", color="#d62728", alpha=0.55, label="Theta |dphi| (deg)")
        d_grid = np.linspace(min(dists), max(dists), 50)
        ax2.plot(d_grid, np.degrees(2.0 * math.pi * 6.0 * d_grid / 500.0), ":", color="#7f7f7f", label="Theory 6Hz @ 0.5m/s")
        ax2.set_ylim(0.0, 195.0)
        ax2.set_ylabel("Phase lag magnitude (deg)")
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, frameon=False, fontsize=6.8, loc="upper right", ncol=2)
    ax.set_xlabel("Distance from central core (mm)")
    ax.set_ylabel("Spike-rate coherence C(d, f)")
    ax.set_title("C. S_E Horizontal Coherence & Phase Lag (T2c R=6.4 mm)")

    # Panel D: Mechanistic Attribution (P_self/P_cross & Radial Core vs Annulus)
    ax = axes[1, 1]
    arms_d = ["T0_Baseline_R0.8_N5k", "T1b_ConstDens_R1.60_N20k", "T2b_SupHoriz_R3.2_N5k", "T4_Joint_SupHoriz_R3.2_SlowNMDA", "T5_ConstDens_SupHoriz_R1.60_N20k"]
    xd = np.arange(len(arms_d))
    w = 0.25
    ax.bar(xd - w, [arms_out[a]["sup_f_cross_theta"]["mean"] for a in arms_d], width=w, color="#1f77b4", label="f_cross (theta)")
    ax.bar(xd, [arms_out[a]["sup_theta_frac_annulus"]["mean"] for a in arms_d], width=w, color="#ff7f0e", label="Annulus frac (r>=0.8)")
    ax.bar(xd + w, [arms_out[a]["r_th"]["mean"] for a in arms_d], width=w, color="#2ca02c", label="r_theta vs PROTO")
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xticks(xd)
    ax.set_xticklabels([a.split("_", 1)[0] for a in arms_d], fontsize=8.0)
    ax.set_ylabel("Fraction / Correlation")
    ax.set_title("D. Coherent Cross-Cell, Distant Annulus & PROTO Correlation")
    ax.margins(y=0.18)
    ax.legend(frameon=False, fontsize=7.5)

    fig.suptitle(f"LANSA-P11: Endogenous Superficial Theta Emergence Without Theta Input (n={len(seeds)})")
    fig.savefig(OUT_FIG, dpi=180)
    plt.close(fig)
    print(f"[LANSA-P11] Done in {out['runtime_s']:.2f}s -> {OUT_JSON} & {OUT_FIG}", flush=True)


if __name__ == "__main__":
    main()
