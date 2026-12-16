#!/usr/bin/env python3
"""P8 — Narrow Scientific Closure:
1. Physical Near-Field Operator Qualification (finite LSA, 8-pt Disk LSA, softened point-source)
2. Weak Broadband Circuit Susceptibility chi(omega) (rate, recurrent current, LSA LFP + null + linearity)
3. In-Degree x Synaptic-Weight Normalization Sweep (m_K in {1, 3, 9} x {w_const, w_invK, w_invSqrtK})
4. Paired-Seed Contrasts & Uncertainty Audit (mean_delta +/- sem_paired, 95% t-CI df=2, retained [21xF] maps)
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
import math
import pathlib
import subprocess
import sys
import time
from typing import Any

import jax
import numpy as np
from scipy.signal.windows import dpss

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from jomission.laminar import (
    apical_cable_plausibility as acp,
    emergence_adex as em,
    endogenous_covariance as ec,
    source_geometry_factorial as sgf,
)
from run_lansa_herrera_phase2 import _mean_sem
from run_lansa_p1_unified_circuit_and_ephaptic import _simulate_cached_p1
from run_lansa_p5_full_programme import calibrate_rate_matched_drive
from run_lansa_p6_exact_spatial_and_ablation import (
    build_exact_4490_cable_kernels,
    build_p6_spec,
)
from run_lansa_p7_mechanistic_dissection import (
    _agg_seed_dicts,
    _exact_with_map_metrics,
    _simulate_4490,
    build_delay_variant_spec,
    build_sigma_inf_kmatched_spec,
    collective_mode_decomposition,
    compute_spectral_map_metrics,
)
from run_lansa_realizability_audit_and_spiking_transfer import CHANNELS, FREQS, PROTO

SEEDS = [1001, 1002, 1003]
DURATION_MS = 5000.0
BLOCK2_DURATION_MS = 9000.0
DISCARD_MS = 1000
DT_MS = 0.2
T_CRIT_DF2 = 4.30265  # t_{0.975, df=2}
OUT_PATH = ROOT / "results/lansa_divergence/lansa_p8_scientific_closure_v1.json"


def _sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _lsa_kernel_segment(
    z_all: np.ndarray,
    z_seg_center: np.ndarray,
    ds_mm: np.ndarray,
    rho_eff: np.ndarray,
    sigma_s_m: float = 0.30,
) -> np.ndarray:
    """Exact analytical finite Line-Source Approximation (Holt & Koch 1999) kernel.

    Args:
        z_all: [C_all] probe + reference depths in mm.
        z_seg_center: [n_l, n_seg] segment center z in mm.
        ds_mm: [n_l] or [n_l, 1] segment length in mm.
        rho_eff: [n_l] radial distance in mm (with shank exclusion).
        sigma_s_m: extracellular conductivity in S/m.

    Returns:
        K_vc: [n_l, C_all, n_seg] in MOhm-equivalent (1/(4*pi*sigma*mm)).
    """
    half = 0.5 * ds_mm[:, None, None]  # [n_l, 1, 1]
    dz_c = z_seg_center[:, None, :] - z_all[None, :, None]  # [n_l, C_all, n_seg]
    h1 = dz_c - half
    h2 = dz_c + half
    rho2 = (rho_eff ** 2)[:, None, None]

    # Branch-safe log to avoid catastrophic cancellation when h1 + h2 < 0
    pos_branch = (h1 + h2) >= 0.0
    h1_b = np.where(pos_branch, h1, -h2)
    h2_b = np.where(pos_branch, h2, -h1)
    r1 = np.sqrt(h1_b * h1_b + rho2)
    r2 = np.sqrt(h2_b * h2_b + rho2)
    num = np.maximum(h2_b + r2, 1e-30)
    den = np.maximum(h1_b + r1, 1e-30)
    L = np.log(num / den)
    return L / (4.0 * math.pi * sigma_s_m * ds_mm[:, None, None])


def verify_lsa_farfield() -> dict[str, float]:
    """Verify G_LSA -> G_point at rho = 1.0 mm (rel_err < 1e-3) and KCL."""
    rho = np.array([1.0], dtype=np.float64)
    z_all = np.array([-0.6, -0.3, 0.0, 0.3, 0.6], dtype=np.float64)
    ds = np.array([0.85 / 32.0], dtype=np.float64)
    z_seg = np.linspace(-0.4, 0.4, 32, dtype=np.float64)[None, :]
    g_lsa = _lsa_kernel_segment(z_all, z_seg, ds, rho, sigma_s_m=0.30)
    dist = np.sqrt((z_seg[:, None, :] - z_all[None, :, None]) ** 2 + rho[0] ** 2)
    g_pt = 1.0 / (4.0 * math.pi * 0.30 * dist)
    rel_err = float(np.max(np.abs(g_lsa - g_pt)) / np.max(np.abs(g_pt)))
    if rel_err >= 1e-3:
        raise RuntimeError(f"LSA far-field convergence failed: rel_err={rel_err}")
    return {"lsa_farfield_rel_err_1mm": rel_err}


def build_exact_lsa_4490_kernels(
    x_pos: np.ndarray,
    y_pos: np.ndarray,
    z_pos: np.ndarray,
    sp: dict[str, Any],
    *,
    rho_excl_mm: float = 0.030,
    disk_radius_mm: float = 0.0,
    n_disk_pts: int = 8,
    uniform_morph: bool = False,
    n_tpl: int = 100,
    seed: int = 20261215,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Build exact 3D Kirchhoff-conserving Rall cable LSA (or Disk-LSA) kernels [4490, 21, F, 4]."""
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

    if disk_radius_mm > 0.0:
        thetas = np.linspace(0.0, 2.0 * math.pi, n_disk_pts, endpoint=False)
        disk_xy = [(disk_radius_mm * math.cos(th), disk_radius_mm * math.sin(th)) for th in thetas]
    else:
        disk_xy = [(0.0, 0.0)]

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
        tpl_idx = np.arange(n_l) % n_tpl

        for ri in range(4):
            x_syns = rng.uniform(*x_ranges[(lay, ri)], size=n_tpl)
            x_mm_tpl = np.zeros((n_tpl, 32), dtype=np.float64)
            im_tpl = np.zeros((n_tpl, 32, FREQS.size), dtype=np.complex128)
            ds_tpl = np.zeros(n_tpl, dtype=np.float64)
            for ti in range(n_tpl):
                len_use = min(float(lengths[ti]), 0.45) if (lay == "S" and not uniform_morph) else float(lengths[ti])
                ds_tpl[ti] = len_use / 32.0
                sol = acp.solve_finite_rall_cable_return(
                    length_mm=len_use, diam_um=float(diams[ti]), rm_kohm_cm2=20.0,
                    ra_ohm_cm=150.0, cm_uf_cm2=1.0, freqs_hz=FREQS, x_syn_frac=float(x_syns[ti]),
                    soma_diam_um=float(soma_ums[lay]), n_seg=32,
                )
                max_kcl = max(max_kcl, float(sol["kirchhoff_err"]))
                x_mm_tpl[ti] = sol["x_mm"]
                im_tpl[ti] = sol["im_xf"]

            z_seg = z_l[:, None] - x_mm_tpl[tpl_idx]  # [n_l, 32]
            ds_cells = ds_tpl[tpl_idx]  # [n_l]

            K_vc = np.zeros((n_l, z_all.size, 32), dtype=np.float64)
            for dx, dy in disk_xy:
                rho_k = np.sqrt((x_l - dx) ** 2 + (y_l - dy) ** 2)
                rho_eff = np.maximum(rho_k, float(rho_excl_mm))
                K_vc += _lsa_kernel_segment(z_all, z_seg, ds_cells, rho_eff, sigma_s_m=sigma_s_m)
            K_vc /= float(len(disk_xy))

            K_cf = np.einsum("ncs,nsf->ncf", K_vc, im_tpl[tpl_idx])  # [n_l, 23, F]
            K_pia[offset : offset + n_l, :, :, ri] = (K_cf[:, :-2, :] - K_cf[:, -1:, :]).astype(np.complex64)
            K_gt[offset : offset + n_l, :, :, ri] = (K_cf[:, :-2, :] - K_cf[:, -2:-1, :]).astype(np.complex64)
        offset += n_l

    if max_kcl >= 1e-12:
        raise RuntimeError(f"Kirchhoff conservation violated: max_kcl={max_kcl}")
    return all_e_idx, K_pia, K_gt, max_kcl


def passive_shot_noise_exact_lfp_with_map(
    sp: dict[str, Any],
    rates_hz: dict[str, float],
    K_exact: np.ndarray,
    n_e_layers: tuple[int, int, int],
) -> tuple[dict[str, Any], np.ndarray]:
    """Exact Stage L0 independent Poisson shot noise returning metrics + [21, F] P_shot map."""
    taus_12 = {
        ("S", 0): 2.0, ("S", 1): 2.0, ("S", 2): float(sp["receptor_tau_ms"][1]), ("S", 3): float(sp["receptor_tau_ms"][2]),
        ("M", 0): 2.0, ("M", 1): 2.0, ("M", 2): float(sp["receptor_tau_ms"][1]), ("M", 3): float(sp["receptor_tau_ms"][2]),
        ("D", 0): 2.0, ("D", 1): 2.0, ("D", 2): float(sp["receptor_tau_ms"][6]), ("D", 3): float(sp["receptor_tau_ms"][2]),
    }
    ws = float(sp["w_rec_scale"])
    omega = 2.0 * math.pi * (FREQS / 1000.0)
    nS, nM, nD = n_e_layers
    layer_slices = {"S": slice(0, nS), "M": slice(nS, nS + nM), "D": slice(nS + nM, nS + nM + nD)}

    P_shot = np.zeros((K_exact.shape[1], FREQS.size), dtype=np.float64)
    for lay in em.LAYERS:
        n_post = int(sp["counts"][f"{lay}_E"])
        sl = layer_slices[lay]
        K_l = K_exact[sl]
        k_l2 = np.sum(K_l.real ** 2 + K_l.imag ** 2, axis=0)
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
    }, P_shot


def eval_exact_operator_per_seed(
    i5_all: np.ndarray,
    K_exact: np.ndarray,
    n_e_layers: tuple[int, int, int],
    idx_f_proto: np.ndarray,
) -> tuple[dict[str, Any], np.ndarray]:
    """Run exact cell-pair decomposition + map metrics, returning dict and [21, F] P_exact."""
    res = _exact_with_map_metrics(i5_all, K_exact, n_e_layers, idx_f_proto)
    P_ex = res.pop("_P_exact")
    return res, P_ex


def _simulate_with_stim(
    sp: dict[str, Any],
    ext_hz: dict[str, float],
    all_e_idx: np.ndarray,
    seed: int,
    stim_1ms_pA: np.ndarray,
    *,
    alpha_eph: float = 1.0,
    duration_ms: float = DURATION_MS,
    discard_ms: int = DISCARD_MS,
) -> tuple[np.ndarray, np.ndarray]:
    """Run 4,490-cell simulation with additive 1-ms stimulus I_stim_1ms_pA [duration_ms, N]."""
    dt_ms = DT_MS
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
        I_stim_1ms_pA=stim_1ms_pA.astype(np.float32),
    )
    sp_eval = np.asarray(sim["spikes"][disc_steps:], dtype=np.float64)
    n_ms_eval = int(round(duration_ms)) - discard_ms
    sp_1ms = sp_eval.reshape(n_ms_eval, bin_steps, sp["n_total"]).sum(axis=1)  # [4000, N]
    rates_1ms = np.zeros((n_ms_eval, 3), dtype=np.float64)
    for li, lay in enumerate(em.LAYERS):
        sl = sp["pop_slices"][f"{lay}_E"]
        rates_1ms[:, li] = 1000.0 * sp_1ms[:, sl].mean(axis=1)
    i5_all = np.asarray(sim["I_5comp_1ms"][discard_ms:], dtype=np.float64)
    return i5_all, rates_1ms


def _make_bandlimited_white_noise(
    rng: np.random.Generator,
    n_ms: int,
    sigma_pA: float,
    f_lo_hz: float = 2.0,
    f_hi_hz: float = 150.0,
) -> np.ndarray:
    """Zero-mean band-limited flat-spectrum white noise with exact std=sigma_pA."""
    freqs = np.fft.rfftfreq(n_ms, d=0.001)
    mask = (freqs >= f_lo_hz) & (freqs <= f_hi_hz)
    spec = np.zeros(freqs.size, dtype=np.complex128)
    spec[mask] = np.exp(1j * rng.uniform(0.0, 2.0 * math.pi, size=int(np.sum(mask))))
    u = np.fft.irfft(spec, n=n_ms)
    u = u - u.mean()
    u = (u / max(float(u.std()), 1e-30)) * float(sigma_pA)
    return u.astype(np.float32)


def measure_broadband_susceptibility(
    sp: dict[str, Any],
    ext_hz: dict[str, float],
    K_lsa: np.ndarray,
    all_e_idx: np.ndarray,
    idx_f_proto: np.ndarray,
    seeds: list[int],
    *,
    sigma_stim_pA: float = 80.0,
    duration_ms: float = BLOCK2_DURATION_MS,
    linearity_check: bool = True,
    baseline_rates_SMD: tuple[float, float, float] | None = None,
) -> dict[str, Any]:
    """Block 2: Weak band-limited (2-150 Hz) susceptibility chi(omega) with null control & linearity check."""
    nS, nM, nD = int(sp["counts"]["S_E"]), int(sp["counts"]["M_E"]), int(sp["counts"]["D_E"])
    layer_slices = (slice(0, nS), slice(nS, nS + nM), slice(nS + nM, nS + nM + nD))
    n_ms_tot = int(round(duration_ms))
    n_ms_eval = n_ms_tot - DISCARD_MS
    tapers = dpss(1000, 2.0, Kmax=3)
    n_win = n_ms_eval // 1000
    n_real = n_win * tapers.shape[0]
    F = FREQS.size
    C = K_lsa.shape[1]

    f_low = (FREQS >= 2.0) & (FREQS <= 8.0)
    f_ab = (FREQS >= 10.0) & (FREQS <= 30.0)
    f_gm = (FREQS >= 40.0) & (FREQS <= 100.0)

    def _run_one(seed: int, l_inj: str, amp_pA: float) -> dict[str, Any]:
        rng = np.random.default_rng(91000 + 17 * int(seed) + em.LAYERS.index(l_inj))
        u_full = _make_bandlimited_white_noise(rng, n_ms_tot, amp_pA, 2.0, 150.0)
        stim = np.zeros((n_ms_tot, sp["n_total"]), dtype=np.float32)
        stim[:, sp["pop_slices"][f"{l_inj}_E"]] = u_full[:, None]
        i5_all, rates_1ms = _simulate_with_stim(sp, ext_hz, all_e_idx, seed, stim, duration_ms=duration_ms)
        u_eval = u_full[DISCARD_MS:].astype(np.float64)
        mean_rates_smd = [float(np.mean(rates_1ms[:, i])) for i in range(3)]

        # Layer mean per-cell recurrent current [T, 3]
        x_cells = i5_all[:, :, [0, 1, 3, 4]].sum(axis=2)  # [T, N_E]
        irec_1ms = np.column_stack([x_cells[:, sl].mean(axis=1) for sl in layer_slices])

        U_f = np.zeros((n_real, F), dtype=np.complex128)
        R_f = np.zeros((n_real, 3, F), dtype=np.complex128)
        I_f = np.zeros((n_real, 3, F), dtype=np.complex128)
        Phi_f = np.zeros((n_real, C, F), dtype=np.complex128)

        ri_idx = 0
        x_comp = i5_all[:, :, [0, 1, 3, 4]]
        for wi in range(n_win):
            u_seg = u_eval[wi * 1000 : (wi + 1) * 1000]
            u_seg = u_seg - u_seg.mean()
            r_seg = rates_1ms[wi * 1000 : (wi + 1) * 1000]
            r_seg = r_seg - r_seg.mean(axis=0, keepdims=True)
            i_seg = irec_1ms[wi * 1000 : (wi + 1) * 1000]
            i_seg = i_seg - i_seg.mean(axis=0, keepdims=True)
            c_seg = x_comp[wi * 1000 : (wi + 1) * 1000]
            c_seg = c_seg - c_seg.mean(axis=0, keepdims=True)
            for ki in range(tapers.shape[0]):
                tap = tapers[ki]
                U_f[ri_idx] = np.fft.rfft(tap * u_seg)[idx_f_proto]
                R_f[ri_idx] = np.fft.rfft(tap[:, None] * r_seg, axis=0)[idx_f_proto].T
                I_f[ri_idx] = np.fft.rfft(tap[:, None] * i_seg, axis=0)[idx_f_proto].T
                Q = np.fft.rfft(tap[:, None, None] * c_seg, axis=0)[idx_f_proto].transpose(1, 0, 2)
                a_i = np.einsum("ncfr,nfr->ncf", K_lsa, Q)
                Phi_f[ri_idx] = np.sum(a_i, axis=0)
                ri_idx += 1

        S_uu = np.maximum(np.sum(U_f.real ** 2 + U_f.imag ** 2, axis=0), 1e-30)  # [F]
        chi_rate = np.einsum("rmf,rf->mf", R_f, U_f.conj()) / S_uu[None, :]  # [3, F]
        chi_irec = np.einsum("rmf,rf->mf", I_f, U_f.conj()) / S_uu[None, :]  # [3, F]
        chi_lfp = np.einsum("rcf,rf->cf", Phi_f, U_f.conj()) / S_uu[None, :]  # [21, F]

        # Circular-shift null control (30 shifts >= 500 ms)
        null_rng = np.random.default_rng(12345 + int(seed))
        shifts = null_rng.integers(500, n_ms_eval - 500, size=30)
        null_rate_mags, null_irec_mags, null_lfp_mags = [], [], []
        for sh in shifts:
            u_sh = np.roll(u_eval, int(sh))
            U_sh = np.zeros((n_real, F), dtype=np.complex128)
            r0 = 0
            for wi in range(n_win):
                seg = u_sh[wi * 1000 : (wi + 1) * 1000]
                seg = seg - seg.mean()
                for ki in range(tapers.shape[0]):
                    U_sh[r0] = np.fft.rfft(tapers[ki] * seg)[idx_f_proto]
                    r0 += 1
            S_sh = np.maximum(np.sum(U_sh.real ** 2 + U_sh.imag ** 2, axis=0), 1e-30)
            null_rate_mags.append(np.abs(np.einsum("rmf,rf->mf", R_f, U_sh.conj()) / S_sh[None, :]))
            null_irec_mags.append(np.abs(np.einsum("rmf,rf->mf", I_f, U_sh.conj()) / S_sh[None, :]))
            null_lfp_mags.append(np.abs(np.einsum("rcf,rf->cf", Phi_f, U_sh.conj()) / S_sh[None, :]))

        f_sig = (FREQS >= 4.0) & (FREQS <= 100.0)
        li_idx = em.LAYERS.index(l_inj)
        snr_rate = float(np.mean(np.abs(chi_rate[:, f_sig])) / max(float(np.mean(np.abs(np.asarray(null_rate_mags))[:, :, f_sig])), 1e-30))
        snr_rate_self = float(np.mean(np.abs(chi_rate[li_idx, f_sig])) / max(float(np.mean(np.abs(np.asarray(null_rate_mags))[:, li_idx, f_sig])), 1e-30))
        snr_irec = float(np.mean(np.abs(chi_irec[:, f_sig])) / max(float(np.mean(np.abs(np.asarray(null_irec_mags))[:, :, f_sig])), 1e-30))
        snr_lfp = float(np.mean(np.abs(chi_lfp[:, f_sig])) / max(float(np.mean(np.abs(np.asarray(null_lfp_mags))[:, :, f_sig])), 1e-30))
        ch_peak = int(np.argmax(np.mean(np.abs(chi_lfp[:, f_sig]), axis=1)))
        snr_lfp_peak = float(np.mean(np.abs(chi_lfp[ch_peak, f_sig])) / max(float(np.mean(np.abs(np.asarray(null_lfp_mags))[:, ch_peak, f_sig])), 1e-30))
        print(
            f"  [chi s{seed} {l_inj} amp={amp_pA}] snr_rate={snr_rate:.2f} (self={snr_rate_self:.2f}) "
            f"snr_irec={snr_irec:.2f} snr_lfp={snr_lfp:.2f} (peak_ch{ch_peak}={snr_lfp_peak:.2f})",
            flush=True,
        )
        return {
            "chi_rate": chi_rate,
            "chi_irec": chi_irec,
            "chi_lfp": chi_lfp,
            "snr_rate": snr_rate,
            "snr_rate_self": snr_rate_self,
            "snr_irec": snr_irec,
            "snr_lfp": snr_lfp,
            "snr_lfp_peak": snr_lfp_peak,
            "mean_rates_SMD_hz": mean_rates_smd,
            "_U_f": U_f,
            "_R_f": R_f,
            "_Phi_f": Phi_f,
            "_u_eval": u_eval,
        }

    per_seed = []
    min_snr = 1e9
    first_s_res: dict[str, Any] | None = None
    pool_acc: dict[str, dict[str, list[Any]]] = {
        lay: {"U_f": [], "R_f": [], "Phi_f": [], "U_sh_list": []} for lay in em.LAYERS
    }
    for si, s in enumerate(seeds):
        chi_rate_33 = np.zeros((3, 3, F), dtype=np.complex128)
        chi_irec_33 = np.zeros((3, 3, F), dtype=np.complex128)
        chi_lfp_21x3 = np.zeros((C, 3, F), dtype=np.complex128)
        snrs_l = {}
        rates_by_inj = {}
        for li, lay in enumerate(em.LAYERS):
            r_l = _run_one(s, lay, sigma_stim_pA)
            if si == 0 and lay == "S":
                first_s_res = r_l
            chi_rate_33[:, li, :] = r_l["chi_rate"]
            chi_irec_33[:, li, :] = r_l["chi_irec"]
            chi_lfp_21x3[:, li, :] = r_l["chi_lfp"]
            snrs_l[lay] = {
                "snr_rate": r_l["snr_rate"],
                "snr_rate_self": r_l["snr_rate_self"],
                "snr_irec": r_l["snr_irec"],
                "snr_lfp": r_l["snr_lfp"],
                "snr_lfp_peak": r_l["snr_lfp_peak"],
            }
            rates_by_inj[lay] = r_l["mean_rates_SMD_hz"]
            min_snr = min(min_snr, r_l["snr_rate_self"], r_l["snr_lfp_peak"])

            # Accumulate for multi-seed pooled estimator
            pool_acc[lay]["U_f"].append(r_l.pop("_U_f"))
            pool_acc[lay]["R_f"].append(r_l.pop("_R_f"))
            pool_acc[lay]["Phi_f"].append(r_l.pop("_Phi_f"))
            u_ev = r_l.pop("_u_eval")
            null_rng = np.random.default_rng(12345 + int(s))
            shifts = null_rng.integers(500, n_ms_eval - 500, size=30)
            u_sh_seed = np.zeros((30, n_real, F), dtype=np.complex128)
            for shi, sh in enumerate(shifts):
                u_sh = np.roll(u_ev, int(sh))
                r0 = 0
                for wi in range(n_win):
                    seg = u_sh[wi * 1000 : (wi + 1) * 1000]
                    seg = seg - seg.mean()
                    for ki in range(tapers.shape[0]):
                        u_sh_seed[shi, r0] = np.fft.rfft(tapers[ki] * seg)[idx_f_proto]
                        r0 += 1
            pool_acc[lay]["U_sh_list"].append(u_sh_seed)

        P_pred = np.sum(chi_lfp_21x3.real ** 2 + chi_lfp_21x3.imag ** 2, axis=1)  # [21, F]
        pred_scores = compute_spectral_map_metrics(P_pred)

        # Diagonal/off-diagonal band resonance ratios
        mag_rate = np.abs(chi_rate_33)
        diag_ab_over_low = float(np.mean(mag_rate[[0, 1, 2], [0, 1, 2]][:, f_ab]) / max(float(np.mean(mag_rate[[0, 1, 2], [0, 1, 2]][:, f_low])), 1e-30))
        diag_gm_over_ab = float(np.mean(mag_rate[[0, 1, 2], [0, 1, 2]][:, f_gm]) / max(float(np.mean(mag_rate[[0, 1, 2], [0, 1, 2]][:, f_ab])), 1e-30))
        diag_ab_gain = [float(np.mean(mag_rate[i, i, f_ab])) for i in range(3)]
        diag_gm_gain = [float(np.mean(mag_rate[i, i, f_gm])) for i in range(3)]
        per_seed.append({
            "snr_by_layer": snrs_l,
            "mean_rates_SMD_by_inj_hz": rates_by_inj,
            "pred_lfp_scores": pred_scores,
            "diag_ab_over_low": diag_ab_over_low,
            "diag_gm_over_ab": diag_gm_over_ab,
            "diag_ab_gain_SMD": diag_ab_gain,
            "diag_gm_gain_SMD": diag_gm_gain,
            "_chi_rate_mag": mag_rate,
            "_chi_lfp_P": P_pred,
        })

    f_sig = (FREQS >= 4.0) & (FREQS <= 100.0)
    pooled_snr_by_layer: dict[str, dict[str, float]] = {}
    pooled_min_snr = 1e9
    for li, lay in enumerate(em.LAYERS):
        U_p = np.concatenate(pool_acc[lay]["U_f"], axis=0)
        R_p = np.concatenate(pool_acc[lay]["R_f"], axis=0)
        Phi_p = np.concatenate(pool_acc[lay]["Phi_f"], axis=0)
        U_sh_p = np.concatenate(pool_acc[lay]["U_sh_list"], axis=1)  # [30, n_seeds*n_real, F]
        S_uu_p = np.maximum(np.sum(U_p.real ** 2 + U_p.imag ** 2, axis=0), 1e-30)
        chi_rt_p = np.einsum("rmf,rf->mf", R_p, U_p.conj()) / S_uu_p[None, :]
        chi_lfp_p = np.einsum("rcf,rf->cf", Phi_p, U_p.conj()) / S_uu_p[None, :]
        null_rt_p, null_lfp_p = [], []
        for shi in range(30):
            U_s = U_sh_p[shi]
            S_s = np.maximum(np.sum(U_s.real ** 2 + U_s.imag ** 2, axis=0), 1e-30)
            null_rt_p.append(np.abs(np.einsum("rmf,rf->mf", R_p, U_s.conj()) / S_s[None, :]))
            null_lfp_p.append(np.abs(np.einsum("rcf,rf->cf", Phi_p, U_s.conj()) / S_s[None, :]))
        snr_rt_self_p = float(np.mean(np.abs(chi_rt_p[li, f_sig])) / max(float(np.mean(np.asarray(null_rt_p)[:, li, f_sig])), 1e-30))
        ch_pk = int(np.argmax(np.mean(np.abs(chi_lfp_p[:, f_sig]), axis=1)))
        snr_lfp_pk_p = float(np.mean(np.abs(chi_lfp_p[ch_pk, f_sig])) / max(float(np.mean(np.asarray(null_lfp_p)[:, ch_pk, f_sig])), 1e-30))
        pooled_snr_by_layer[lay] = {"snr_rate_self": snr_rt_self_p, "snr_lfp_peak": snr_lfp_pk_p}
        pooled_min_snr = min(pooled_min_snr, snr_rt_self_p, snr_lfp_pk_p)

    out: dict[str, Any] = {
        "sigma_stim_pA": float(sigma_stim_pA),
        "duration_ms": float(duration_ms),
        "stim_band_hz": [2.0, 150.0],
        "min_snr_across_all": float(min_snr),
        "pooled_min_snr": float(pooled_min_snr),
        "pooled_snr_by_layer": pooled_snr_by_layer,
        "pred_lfp_scores": _agg_seed_dicts([p["pred_lfp_scores"] for p in per_seed]),
        "diag_ab_over_low": _mean_sem([p["diag_ab_over_low"] for p in per_seed]),
        "diag_gm_over_ab": _mean_sem([p["diag_gm_over_ab"] for p in per_seed]),
        "diag_ab_gain_SMD_mean": np.mean([p["diag_ab_gain_SMD"] for p in per_seed], axis=0).tolist(),
        "diag_gm_gain_SMD_mean": np.mean([p["diag_gm_gain_SMD"] for p in per_seed], axis=0).tolist(),
        "chi_rate_mag_mean_3x3xF": np.mean([p["_chi_rate_mag"] for p in per_seed], axis=0).tolist(),
        "pred_lfp_map_21xF": np.mean([p["_chi_lfp_P"] for p in per_seed], axis=0).tolist(),
        "snr_seed0": per_seed[0]["snr_by_layer"],
        "mean_rates_SMD_by_inj_seed0_hz": per_seed[0]["mean_rates_SMD_by_inj_hz"],
    }

    if linearity_check and first_s_res is not None:
        half_res = _run_one(seeds[0], "S", 0.5 * sigma_stim_pA)
        full_res = first_s_res
        a_lfp, b_lfp = half_res["chi_lfp"].ravel(), full_res["chi_lfp"].ravel()
        cos_lfp = float(np.real(np.vdot(a_lfp, b_lfp)) / max(float(np.linalg.norm(a_lfp) * np.linalg.norm(b_lfp)), 1e-30))
        rel_l2_lfp = float(np.linalg.norm(a_lfp - b_lfp) / max(float(np.linalg.norm(b_lfp)), 1e-30))
        a_rt, b_rt = half_res["chi_rate"].ravel(), full_res["chi_rate"].ravel()
        cos_rt = float(np.real(np.vdot(a_rt, b_rt)) / max(float(np.linalg.norm(a_rt) * np.linalg.norm(b_rt)), 1e-30))
        rel_l2_rt = float(np.linalg.norm(a_rt - b_rt) / max(float(np.linalg.norm(b_rt)), 1e-30))
        lin_dict: dict[str, Any] = {
            "half_amp_pA": float(0.5 * sigma_stim_pA),
            "full_amp_pA": float(sigma_stim_pA),
            "cos_sim_rate": cos_rt,
            "rel_l2_diff_rate": rel_l2_rt,
            "cos_sim_lfp": cos_lfp,
            "rel_l2_diff_lfp": rel_l2_lfp,
            "snr_rate_self_half": half_res["snr_rate_self"],
            "snr_lfp_peak_half": half_res["snr_lfp_peak"],
            "mean_rates_SMD_hz": full_res["mean_rates_SMD_hz"],
        }
        if baseline_rates_SMD is not None:
            deltas = [abs(r - b0) / max(b0, 1e-9) for r, b0 in zip(full_res["mean_rates_SMD_hz"], baseline_rates_SMD)]
            lin_dict["max_abs_delta_rate_frac"] = float(max(deltas))
        out["linearity_check_half_vs_full_S_seed0"] = lin_dict
    return out


def build_scaled_indegree_spec(
    sp_raw: dict[str, Any],
    sp_kmatched: dict[str, Any],
    x_pos: np.ndarray,
    y_pos: np.ndarray,
    z_pos: np.ndarray,
    *,
    m_K: float,
    weight_law: str,
    seed: int = 1,
) -> dict[str, Any]:
    """Scale uniform-connectivity edge counts from m_K=1 (kmatched) up to raw clamp with weight_law."""
    rng = np.random.default_rng(20261217 + int(seed) + int(round(m_K * 100)))
    sp = copy.deepcopy(sp_kmatched)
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
            key = f"{b_pre}->{b_post}"
            k_km = int(sp_kmatched["edge_counts"].get(key, 0))
            k_raw = int(sp_raw["edge_counts"].get(key, 0))
            if k_km <= 0:
                continue
            s_post = pop_slices[b_post]
            idx_post = np.arange(s_post.start, s_post.stop, dtype=np.int32)
            n_pre, n_post = idx_pre.size, idx_post.size
            n_pairs = n_pre * n_post
            k_target = min(int(round(m_K * k_km)), k_raw)
            if b_pre == b_post:
                all_flat = np.arange(n_pairs, dtype=np.int64)
                valid_flat = all_flat[(all_flat // n_post) != (all_flat % n_post)]
                chosen = rng.choice(valid_flat, size=min(k_target, valid_flat.size), replace=False)
            else:
                chosen = rng.choice(n_pairs, size=min(k_target, n_pairs), replace=False)
            ii = chosen // n_post
            jj = chosen % n_post
            eff_m = float(ii.size) / float(k_km)

            if weight_law == "w_const":
                w_scale = 1.0
            elif weight_law == "w_invK":
                w_scale = 1.0 / max(eff_m, 1e-12)
            elif weight_law == "w_invSqrtK":
                w_scale = 1.0 / math.sqrt(max(eff_m, 1e-12))
            else:
                raise ValueError(f"Unknown weight_law: {weight_law}")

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
            w_list.append(np.full(ii.size, w0 * w_scale, dtype=np.float32))
            rec_list.append(np.full(ii.size, rec, dtype=np.int32))
            d3d_list.append(d3d)
            intra_list.append(np.full(ii.size, l_pre == l_post, dtype=np.bool_))
            edge_counts[key] = int(ii.size)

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


def paired_contrast(vals_a: list[float], vals_b: list[float]) -> dict[str, Any]:
    """Paired seed-level contrast (+1*A - 1*B) with 95% t-CI (df = n - 1)."""
    deltas = [float(a - b) for a, b in zip(vals_a, vals_b)]
    n = len(deltas)
    mean_d = float(np.mean(deltas))
    if n > 1:
        sem_p = float(np.std(deltas, ddof=1) / math.sqrt(n))
        t_crit = T_CRIT_DF2 if n == 3 else 1.96
    else:
        sem_p = 0.0
        t_crit = 0.0
    return {
        "contrast_coding": "+1*A - 1*B",
        "per_seed_deltas": deltas,
        "mean_delta": mean_d,
        "sem_paired": sem_p,
        "t_crit": float(t_crit),
        "ci95": [mean_d - t_crit * sem_p, mean_d + t_crit * sem_p],
    }


def paired_score_contrasts(rows_a: list[dict[str, Any]], rows_b: list[dict[str, Any]]) -> dict[str, Any]:
    """Paired contrasts for all principal map metrics."""
    keys = ["r_ab", "r_gm40", "ssim_100", "z_cross_mm", "l2_map_err"]
    out: dict[str, Any] = {}
    for k in keys:
        paired = [(a.get(k), b.get(k)) for a, b in zip(rows_a, rows_b) if a.get(k) is not None and b.get(k) is not None]
        if paired:
            out[k] = paired_contrast([float(x) for x, _ in paired], [float(y) for _, y in paired])
        else:
            out[k] = None
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Run 1-seed smoke verification only")
    args = parser.parse_args()

    t0 = time.perf_counter()
    seeds = [SEEDS[0]] if args.smoke else list(SEEDS)
    f_rws_ref = np.fft.rfftfreq(1000, d=0.001)
    idx_f_proto = np.array([int(np.argmin(np.abs(f_rws_ref - fq))) for fq in FREQS], dtype=np.int64)

    print(f"[P8] Starting ({'SMOKE 1-seed' if args.smoke else 'FULL 3-seed'}) | jax backend={jax.default_backend()}", flush=True)
    farfield_check = verify_lsa_farfield()
    print(f"[P8] LSA far-field check PASS: {farfield_check}", flush=True)

    # Base specs & positions
    sp_base, x_pos, y_pos, z_pos = build_p6_spec(sigma_xy_mm=0.20, intralaminar_pv=True, delay_mode="3d", seed=1)
    ext_base = calibrate_rate_matched_drive(sp_base, n_iters=8)
    n_e_layers = (int(sp_base["counts"]["S_E"]), int(sp_base["counts"]["M_E"]), int(sp_base["counts"]["D_E"]))

    sp_sinf_raw, x_inf, y_inf, z_inf = build_p6_spec(sigma_xy_mm=float("inf"), intralaminar_pv=True, delay_mode="3d", seed=1)
    ext_sinf_raw = calibrate_rate_matched_drive(sp_sinf_raw, n_iters=8)

    sp_sinf_km = build_sigma_inf_kmatched_spec(sp_base, x_pos, y_pos, z_pos, seed=1)
    ext_sinf_km = calibrate_rate_matched_drive(sp_sinf_km, n_iters=8)

    # Build Block 1 physical & point-source operators (zero tuning!)
    print("[P8] Building 4,490-cell near-field LSA & point-source operators...", flush=True)
    all_e_idx, K_lsa_030, _, kcl_030 = build_exact_lsa_4490_kernels(x_pos, y_pos, z_pos, sp_base, rho_excl_mm=0.030)
    _, K_lsa_020, _, kcl_020 = build_exact_lsa_4490_kernels(x_pos, y_pos, z_pos, sp_base, rho_excl_mm=0.020)
    _, K_lsa_050, _, kcl_050 = build_exact_lsa_4490_kernels(x_pos, y_pos, z_pos, sp_base, rho_excl_mm=0.050)
    _, K_disk_025, _, kcl_disk = build_exact_lsa_4490_kernels(
        x_pos, y_pos, z_pos, sp_base, rho_excl_mm=0.030, disk_radius_mm=0.025, n_disk_pts=8,
    )
    _, K_pt_002, _, _, kcl_pt002 = build_exact_4490_cable_kernels(x_pos, y_pos, z_pos, sp_base, r0_mm=0.02)
    _, K_pt_005, _, _, kcl_pt005 = build_exact_4490_cable_kernels(x_pos, y_pos, z_pos, sp_base, r0_mm=0.05)
    _, K_pt_010, _, _, kcl_pt010 = build_exact_4490_cable_kernels(x_pos, y_pos, z_pos, sp_base, r0_mm=0.10)
    _, K_pt_020, _, _, kcl_pt020 = build_exact_4490_cable_kernels(x_pos, y_pos, z_pos, sp_base, r0_mm=0.20)
    _, K_lsa_flat, _, kcl_flat = build_exact_lsa_4490_kernels(x_pos, y_pos, z_pos, sp_base, rho_excl_mm=0.030, uniform_morph=True)
    _, K_pt_flat, _, _, _ = build_exact_4490_cable_kernels(x_pos, y_pos, z_pos, sp_base, r0_mm=0.10, uniform_morph=True)

    max_kcl_all = max(kcl_030, kcl_020, kcl_050, kcl_disk, kcl_pt002, kcl_pt005, kcl_pt010, kcl_pt020, kcl_flat)
    print(f"[P8] Operators built | max_kirchhoff_err={max_kcl_all:.2e}", flush=True)

    op_kernels = {
        "O1_LSA_excl0.030": K_lsa_030,
        "O1_LSA_excl0.020": K_lsa_020,
        "O1_LSA_excl0.050": K_lsa_050,
        "O2_DiskLSA_a0.025": K_disk_025,
        "O3_Point_r0_0.02": K_pt_002,
        "O3_Point_r0_0.05": K_pt_005,
        "O3_Point_r0_0.10": K_pt_010,
        "O3_Point_r0_0.20": K_pt_020,
    }

    # --- BLOCK 1 + BASELINE / SIGMA_INF_RAW / ABLATIONS ---
    print("[P8] Running Block 1 (Baseline & sigma_inf_raw across all 8 operators)...", flush=True)
    seed_scores: dict[str, dict[str, list[dict[str, Any]]]] = {
        "Baseline": {op: [] for op in op_kernels},
        "sigma_inf_raw": {op: [] for op in op_kernels},
    }
    retained_maps: dict[str, np.ndarray] = {}
    baseline_rates_list = []
    sinf_rates_list = []
    l0_lsa_rows, l0_pt_rows = [], []
    l0_lsa_maps, l0_pt_maps = [], []
    mflat_lsa_rows, mflat_pt_rows = [], []

    for arm_name, sp_arm, ext_arm in [("Baseline", sp_base, ext_base), ("sigma_inf_raw", sp_sinf_raw, ext_sinf_raw)]:
        op_maps_acc: dict[str, list[np.ndarray]] = {op: [] for op in ("O1_LSA_excl0.030", "O2_DiskLSA_a0.025", "O3_Point_r0_0.10")}
        for s in seeds:
            i5, rates, irreg, eph_stats = _simulate_4490(sp_arm, ext_arm, all_e_idx, s, alpha_eph=1.0)
            if arm_name == "sigma_inf_raw":
                sinf_rates_list.append(rates)
            if arm_name == "Baseline":
                baseline_rates_list.append(rates)
                l0_lsa, p_l0_lsa = passive_shot_noise_exact_lfp_with_map(sp_arm, rates, K_lsa_030, n_e_layers)
                l0_pt, p_l0_pt = passive_shot_noise_exact_lfp_with_map(sp_arm, rates, K_pt_010, n_e_layers)
                l0_lsa_rows.append(l0_lsa["scores"])
                l0_pt_rows.append(l0_pt["scores"])
                l0_lsa_maps.append(p_l0_lsa)
                l0_pt_maps.append(p_l0_pt)

                r_mf_lsa, _ = eval_exact_operator_per_seed(i5, K_lsa_flat, n_e_layers, idx_f_proto)
                r_mf_pt, _ = eval_exact_operator_per_seed(i5, K_pt_flat, n_e_layers, idx_f_proto)
                mflat_lsa_rows.append(r_mf_lsa["scores_exact"])
                mflat_pt_rows.append(r_mf_pt["scores_exact"])

            for op_name, K_op in op_kernels.items():
                rex, P_ex = eval_exact_operator_per_seed(i5, K_op, n_e_layers, idx_f_proto)
                if rex["closure_rel_err"] >= 1e-5:
                    raise RuntimeError(f"Closure failed for {arm_name}/{op_name}/s{s}: {rex['closure_rel_err']}")
                seed_scores[arm_name][op_name].append({
                    "closure_rel_err": rex["closure_rel_err"],
                    "scores_exact": rex["scores_exact"],
                    "power_budget": rex["power_budget"],
                })
                if op_name in op_maps_acc:
                    op_maps_acc[op_name].append(P_ex)
            del i5
        for op_name, plist in op_maps_acc.items():
            retained_maps[f"{arm_name}__{op_name}"] = np.mean(plist, axis=0)

    retained_maps["L0_passive_shot__O1_LSA_excl0.030"] = np.mean(l0_lsa_maps, axis=0)
    retained_maps["L0_passive_shot__O3_Point_r0_0.10"] = np.mean(l0_pt_maps, axis=0)

    block1_out = {
        "farfield_check": farfield_check,
        "max_kirchhoff_err": float(max_kcl_all),
        "arms": {
            arm: {
                op: {
                    "max_closure_rel_err": max(r["closure_rel_err"] for r in rows),
                    "scores_exact": _agg_seed_dicts([r["scores_exact"] for r in rows]),
                    "power_budget": _agg_seed_dicts([r["power_budget"] for r in rows]),
                }
                for op, rows in op_dict.items()
            }
            for arm, op_dict in seed_scores.items()
        },
    }

    # --- BLOCK 2: BAND-LIMITED SUSCEPTIBILITY ---
    print("[P8] Running Block 2 (Band-limited 2-150 Hz susceptibility chi(omega), 80 pA)...", flush=True)
    b_rates_smd = tuple(float(np.mean([r[f"{l}_E"] for r in baseline_rates_list])) for l in em.LAYERS)
    s_rates_smd = tuple(float(np.mean([r[f"{l}_E"] for r in sinf_rates_list])) for l in em.LAYERS)
    chi_s020 = measure_broadband_susceptibility(
        sp_base, ext_base, K_lsa_030, all_e_idx, idx_f_proto, seeds,
        sigma_stim_pA=80.0, linearity_check=True, baseline_rates_SMD=b_rates_smd,
    )
    chi_sinf = measure_broadband_susceptibility(
        sp_sinf_raw, ext_sinf_raw, K_lsa_030, all_e_idx, idx_f_proto, seeds,
        sigma_stim_pA=80.0, linearity_check=True, baseline_rates_SMD=s_rates_smd,
    )
    if chi_s020["min_snr_across_all"] <= 2.0:
        raise RuntimeError(f"sigma_0.20_raw susceptibility SNR <= 2.0: {chi_s020['min_snr_across_all']}")
    print(
        f"[P8] Block 2 SNR: sigma_0.20 min={chi_s020['min_snr_across_all']:.2f} (pooled={chi_s020['pooled_min_snr']:.2f}), "
        f"sigma_inf min={chi_sinf['min_snr_across_all']:.2f} (pooled={chi_sinf['pooled_min_snr']:.2f})",
        flush=True,
    )
    retained_maps["chi_pred_LFP__sigma_0.20_raw"] = np.asarray(chi_s020.pop("pred_lfp_map_21xF"))
    retained_maps["chi_pred_LFP__sigma_inf_raw"] = np.asarray(chi_sinf.pop("pred_lfp_map_21xF"))
    block2_out = {"sigma_0.20_raw": chi_s020, "sigma_inf_raw": chi_sinf}

    # --- BLOCK 3: IN-DEGREE x WEIGHT NORMALIZATION SWEEP ---
    print("[P8] Running Block 3 (In-degree x synaptic-weight normalization sweep)...", flush=True)
    block3_arms: dict[str, Any] = {}
    mK_list = [1.0, 3.0, 9.0]
    laws = ["w_const", "w_invK", "w_invSqrtK"]

    # Helper to run one calibrated spec under O1_LSA_excl0.030 + O3_Point_r0_0.10 + SVD modes
    def _run_scaling_arm(sp_arm: dict[str, Any], ext_arm: dict[str, float], retain_maps_tag: str | None) -> dict[str, Any]:
        lsa_rows, pt_rows, mode_rows, lsa_maps, pt_maps, rate_rows = [], [], [], [], [], []
        for s in seeds:
            i5, rates, irreg, _ = _simulate_4490(sp_arm, ext_arm, all_e_idx, s, alpha_eph=1.0)
            rate_rows.append(rates)
            r_lsa, p_lsa = eval_exact_operator_per_seed(i5, K_lsa_030, n_e_layers, idx_f_proto)
            r_pt, p_pt = eval_exact_operator_per_seed(i5, K_pt_010, n_e_layers, idx_f_proto)
            md = collective_mode_decomposition(i5, K_lsa_030, n_e_layers, idx_f_proto)
            P_svd = md.pop("mode_sum_P_tot")
            mode_err = float(np.max(np.abs(P_svd - p_lsa)) / max(float(np.max(p_lsa)), 1e-30))
            if mode_err >= 1e-5:
                raise RuntimeError(f"Mode closure failed: {mode_err}")
            md["mode_closure_rel_err"] = mode_err
            lsa_rows.append(r_lsa["scores_exact"])
            pt_rows.append(r_pt["scores_exact"])
            mode_rows.append(md)
            lsa_maps.append(p_lsa)
            pt_maps.append(p_pt)
            del i5
        if retain_maps_tag:
            retained_maps[f"{retain_maps_tag}__O1_LSA_excl0.030"] = np.mean(lsa_maps, axis=0)
            retained_maps[f"{retain_maps_tag}__O3_Point_r0_0.10"] = np.mean(pt_maps, axis=0)
        return {
            "total_edges": int(sp_arm["edge_pre"].size),
            "rates_hz": _agg_seed_dicts(rate_rows),
            "O1_LSA_excl0.030": _agg_seed_dicts(lsa_rows),
            "O3_Point_r0_0.10": _agg_seed_dicts(pt_rows),
            "modes_O1_LSA": {
                "max_mode_closure_rel_err": max(m["mode_closure_rel_err"] for m in mode_rows),
                "min_psd_ratio": min(m["min_psd_ratio"] for m in mode_rows),
                "ab": _agg_seed_dicts([m["ab"] for m in mode_rows]),
                "gm": _agg_seed_dicts([m["gm"] for m in mode_rows]),
                "scores_m1": _agg_seed_dicts([m["scores_m1"] for m in mode_rows]),
                "scores_top3": _agg_seed_dicts([m["scores_top3"] for m in mode_rows]),
            },
            "_seed_rows_LSA": lsa_rows,
            "_seed_rows_Point": pt_rows,
        }

    m1_res = _run_scaling_arm(sp_sinf_km, ext_sinf_km, None)
    block3_arms["mK1_base"] = m1_res
    for m_k in mK_list:
        for law in laws:
            arm_key = f"mK{int(m_k)}_{law}"
            if m_k == 1.0:
                block3_arms[arm_key] = m1_res
            else:
                sp_sc = build_scaled_indegree_spec(sp_sinf_raw, sp_sinf_km, x_pos, y_pos, z_pos, m_K=m_k, weight_law=law, seed=1)
                ext_sc = calibrate_rate_matched_drive(sp_sc, n_iters=8)
                block3_arms[arm_key] = _run_scaling_arm(sp_sc, ext_sc, arm_key if m_k == 9.0 else None)

    # --- BLOCK 4: REMAINING ABLATIONS & PAIRED-SEED CONTRASTS ---
    print("[P8] Running Block 4 (Ablations on 3 seeds + paired-seed uncertainty audit)...", flush=True)
    ablation_specs = {
        "K_flat_charge": (build_p6_spec(sigma_xy_mm=0.20, intralaminar_pv=True, uniform_kinetics=True, charge_matched=True, delay_mode="3d", seed=1)[0], 1.0),
        "K_flat_peak": (build_p6_spec(sigma_xy_mm=0.20, intralaminar_pv=True, uniform_kinetics=True, charge_matched=False, delay_mode="3d", seed=1)[0], 1.0),
        "PV_cross": (build_p6_spec(sigma_xy_mm=0.20, intralaminar_pv=False, delay_mode="3d", seed=1)[0], 1.0),
        "Del_shuffled_strat": (build_delay_variant_spec(sp_base, mode="shuffled_strat", seed=1), 1.0),
        "Eph_alpha0": (sp_base, 0.0),
        "Eph_alpha20": (sp_base, 20.0),
    }
    ablation_seed_rows: dict[str, dict[str, list[dict[str, Any]]]] = {k: {"LSA": [], "Point": []} for k in ablation_specs}
    for ab_name, (sp_ab, a_eph) in ablation_specs.items():
        ext_ab = ext_base if (a_eph != 1.0 or ab_name == "Del_shuffled_strat") else calibrate_rate_matched_drive(sp_ab, n_iters=8)
        for s in seeds:
            i5, _, _, _ = _simulate_4490(sp_ab, ext_ab, all_e_idx, s, alpha_eph=a_eph)
            r_lsa, _ = eval_exact_operator_per_seed(i5, K_lsa_030, n_e_layers, idx_f_proto)
            r_pt, _ = eval_exact_operator_per_seed(i5, K_pt_010, n_e_layers, idx_f_proto)
            ablation_seed_rows[ab_name]["LSA"].append(r_lsa["scores_exact"])
            ablation_seed_rows[ab_name]["Point"].append(r_pt["scores_exact"])
            del i5

    base_lsa_rows = [r["scores_exact"] for r in seed_scores["Baseline"]["O1_LSA_excl0.030"]]
    base_disk_rows = [r["scores_exact"] for r in seed_scores["Baseline"]["O2_DiskLSA_a0.025"]]
    base_pt_rows = [r["scores_exact"] for r in seed_scores["Baseline"]["O3_Point_r0_0.10"]]
    sinf_lsa_rows = [r["scores_exact"] for r in seed_scores["sigma_inf_raw"]["O1_LSA_excl0.030"]]
    sinf_disk_rows = [r["scores_exact"] for r in seed_scores["sigma_inf_raw"]["O2_DiskLSA_a0.025"]]
    sinf_pt_rows = [r["scores_exact"] for r in seed_scores["sigma_inf_raw"]["O3_Point_r0_0.10"]]

    paired_contrasts = {
        "operators_Baseline": {
            "O1_LSA_minus_O3_Point_0.10": paired_score_contrasts(base_lsa_rows, base_pt_rows),
            "O2_DiskLSA_minus_O1_LSA": paired_score_contrasts(base_disk_rows, base_lsa_rows),
            "O2_DiskLSA_minus_O3_Point_0.10": paired_score_contrasts(base_disk_rows, base_pt_rows),
        },
        "operators_sigma_inf_raw": {
            "O1_LSA_minus_O3_Point_0.10": paired_score_contrasts(sinf_lsa_rows, sinf_pt_rows),
            "O2_DiskLSA_minus_O1_LSA": paired_score_contrasts(sinf_disk_rows, sinf_lsa_rows),
            "O2_DiskLSA_minus_O3_Point_0.10": paired_score_contrasts(sinf_disk_rows, sinf_pt_rows),
        },
        "mK9_minus_mK1_O1_LSA": {
            law: paired_score_contrasts(block3_arms[f"mK9_{law}"]["_seed_rows_LSA"], m1_res["_seed_rows_LSA"])
            for law in laws
        },
        "mK9_minus_mK1_O3_Point_0.10": {
            law: paired_score_contrasts(block3_arms[f"mK9_{law}"]["_seed_rows_Point"], m1_res["_seed_rows_Point"])
            for law in laws
        },
        "ablations_minus_Baseline_O1_LSA": {
            "M_flat_minus_Baseline": paired_score_contrasts(mflat_lsa_rows, base_lsa_rows),
            "K_flat_charge_minus_Baseline": paired_score_contrasts(ablation_seed_rows["K_flat_charge"]["LSA"], base_lsa_rows),
            "K_flat_peak_minus_Baseline": paired_score_contrasts(ablation_seed_rows["K_flat_peak"]["LSA"], base_lsa_rows),
            "PV_cross_minus_Baseline": paired_score_contrasts(ablation_seed_rows["PV_cross"]["LSA"], base_lsa_rows),
            "Del_shuffled_strat_minus_Baseline": paired_score_contrasts(ablation_seed_rows["Del_shuffled_strat"]["LSA"], base_lsa_rows),
            "L0_passive_shot_minus_Baseline": paired_score_contrasts(l0_lsa_rows, base_lsa_rows),
        },
        "ablations_minus_Baseline_O3_Point_0.10": {
            "M_flat_minus_Baseline": paired_score_contrasts(mflat_pt_rows, base_pt_rows),
            "K_flat_charge_minus_Baseline": paired_score_contrasts(ablation_seed_rows["K_flat_charge"]["Point"], base_pt_rows),
            "K_flat_peak_minus_Baseline": paired_score_contrasts(ablation_seed_rows["K_flat_peak"]["Point"], base_pt_rows),
            "PV_cross_minus_Baseline": paired_score_contrasts(ablation_seed_rows["PV_cross"]["Point"], base_pt_rows),
            "Del_shuffled_strat_minus_Baseline": paired_score_contrasts(ablation_seed_rows["Del_shuffled_strat"]["Point"], base_pt_rows),
            "L0_passive_shot_minus_Baseline": paired_score_contrasts(l0_pt_rows, base_pt_rows),
        },
        "ephaptic_alpha20_minus_alpha0": {
            "O1_LSA_excl0.030": paired_score_contrasts(ablation_seed_rows["Eph_alpha20"]["LSA"], ablation_seed_rows["Eph_alpha0"]["LSA"]),
            "O3_Point_r0_0.10": paired_score_contrasts(ablation_seed_rows["Eph_alpha20"]["Point"], ablation_seed_rows["Eph_alpha0"]["Point"]),
        },
    }

    # Strip private _seed_rows before serializing block3
    for arm_d in block3_arms.values():
        arm_d.pop("_seed_rows_LSA", None)
        arm_d.pop("_seed_rows_Point", None)

    head_sha = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], text=True).strip()
    payload = {
        "meta": {
            "spec": "docs/programme/SPEC_P8_NEARFIELD_SUSCEPTIBILITY_MODE_SCALING_2026-12-16.md",
            "git_sha": head_sha,
            "script_sha256": _sha256(pathlib.Path(__file__)),
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "smoke_mode": bool(args.smoke),
            "seeds": seeds,
            "duration_ms": DURATION_MS,
            "discard_ms": DISCARD_MS,
            "dt_ms": DT_MS,
            "freqs_hz": FREQS.tolist(),
            "channels_mm": CHANNELS.tolist(),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        },
        "block1_nearfield_operators": block1_out,
        "block2_broadband_susceptibility": block2_out,
        "block3_indegree_weight_sweep": block3_arms,
        "block4_paired_contrasts": paired_contrasts,
        "retained_spectral_maps_21xF": {k: v.tolist() for k, v in retained_maps.items()},
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2))
    print(f"[P8] Wrote {OUT_PATH} in {payload['meta']['elapsed_sec']} s", flush=True)


if __name__ == "__main__":
    main()
