#!/usr/bin/env python3
"""P5-LANSA: 7-Figure Programme (Rate-Matched Macaque+Allen V1, Angular Probe, 2x2x2 Sweeps + Lyapunov, Toy Model).

Pre-sealed specification: docs/programme/SPEC_P5C_3D_SPATIAL_INTRALAMINAR_PV_2026-12-15.md
Outputs: results/lansa_divergence/lansa_p5_seven_figure_programme_v1.json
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
from scipy.signal.windows import dpss

ROOT = pathlib.Path(__file__).resolve().parents[1]
JAXFNE_REPO = pathlib.Path("/mnt/d/repos/jaxfne")
for _p in (str(ROOT), str(ROOT / "scripts"), str(JAXFNE_REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from jaxfne import emitters_adex as ea  # noqa: E402
from jomission.laminar import apical_cable_plausibility as acp  # noqa: E402
from jomission.laminar import emergence_adex as em  # noqa: E402
from jomission.laminar import endogenous_covariance as ec  # noqa: E402
from jomission.laminar import source_geometry_factorial as sgf  # noqa: E402
from run_lansa_herrera_phase2 import _mean_sem  # noqa: E402
from run_lansa_p1_unified_circuit_and_ephaptic import (  # noqa: E402
    CHANNEL_ORDER_12,
    _simulate_cached_p1,
    _split_5comp_to_4comp,
    _ssim_2d,
)
from run_lansa_p4_natural_emergent_motif import (  # noqa: E402
    E2_CHANNELS,
    E2_SIGMA,
    RWS_ALPHA,
    RWS_DELAY_MS,
    _apply_offprobe_ref,
    _build_12ch_cable_operator_offprobe,
    _compute_macaque_counts,
    _gaussian_probe_kernel,
    _score_map_with_gm50,
    e2_cross_spectra,
    e2_probe_power,
    e2_score,
)
from run_lansa_realizability_audit_and_spiking_transfer import CHANNELS, FREQS, PROTO, _pearson  # noqa: E402

SPEC_PATH = ROOT / "docs" / "programme" / "SPEC_P5C_3D_SPATIAL_INTRALAMINAR_PV_2026-12-15.md"
OUT_JSON = ROOT / "results" / "lansa_divergence" / "lansa_p5_seven_figure_programme_v1.json"

N_TOTAL = 5000
SEEDS_FIG2 = [1001, 1002, 1003, 1004, 1005]
SEEDS_SWEEP = [1001, 1002, 1003]
ANGLES_DEG = [0, 15, 30, 45, 60, 75, 90]


def _sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_macaque_allen_spec(
    *,
    n_total: int = N_TOTAL,
    w_rec_scale: float = 1.00,
    sigma_xy_mm: float = 0.20,
    r_sheet_mm: float = 0.80,
    intralaminar_pv: bool = True,
    seed: int = 1,
) -> dict[str, Any]:
    """Build Chen 2023 macaque V1 column (N=5,000) with 3D spatial Allen V1 connectivity, 3D delays & intralaminar PV."""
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

    # 3D soma coordinates inside r_sheet_mm disk x layer depth bounds
    r_cyl = float(r_sheet_mm) * np.sqrt(rng_pos.uniform(0.0, 1.0, size=actual_n))
    phi_cyl = rng_pos.uniform(0.0, 2.0 * math.pi, size=actual_n)
    x_pos = r_cyl * np.cos(phi_cyl)
    y_pos = r_cyl * np.sin(phi_cyl)
    z_pos = np.zeros(actual_n, dtype=np.float64)
    for lay in em.LAYERS:
        z_lo, z_hi = sgf.LAYER_DEPTH_BOUNDS_MM[lay]
        mask_l = np.array([nl == lay for nl in neuron_layer])
        z_pos[mask_l] = rng_pos.uniform(z_lo, z_hi, size=int(np.sum(mask_l)))

    # Campagnola kinetics: fast PV in S/M (4 ms), slower PV in D (8 ms), SST=15 ms, VIP=8 ms
    receptor_tau = (2.0, 4.0, 15.0, 8.0, 2.0, 2.0, 8.0, 2.0)
    receptor_rev = (0.0, -80.0, -80.0, -80.0, 0.0, 0.0, -80.0, 0.0)

    ws = float(w_rec_scale)
    q_ee = 2.0 * ws
    q_e_inh = 3.0 * ws
    q_pv_e_sm = 5.0 * (8.0 / 4.0) * ws
    q_pv_e_d = 5.0 * (8.0 / 8.0) * ws
    q_pv_pv_sm = 5.0 * (8.0 / 4.0) * ws
    q_pv_pv_d = 5.0 * (8.0 / 8.0) * ws
    q_sst_inh = 5.0 * (8.0 / 15.0) * ws
    q_vip_inh = 5.0 * ws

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
            else:  # VIP
                rec = 3
                w0 = q_vip_inh

            dx = x_pos[idx_pre][:, None] - x_pos[idx_post][None, :]
            dy = y_pos[idx_pre][:, None] - y_pos[idx_post][None, :]
            dz = z_pos[idx_pre][:, None] - z_pos[idx_post][None, :]
            dxy2 = dx * dx + dy * dy
            dz2 = dz * dz
            p_ij = np.minimum(0.55, p_local * np.exp(-dxy2 / (2.0 * float(sigma_xy_mm) ** 2) - dz2 / (2.0 * sigma_z ** 2)))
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
    delay_ms = np.clip(1.0 + d3d / 0.15 + rng.uniform(0.0, 1.5, size=d3d.size), 1.0, 9.0)
    edge_delay_steps = np.maximum(1, np.rint(delay_ms / 0.2).astype(np.int32))
    delay_stats_ms = {
        "min_ms": float(delay_ms.min()),
        "mean_ms": float(delay_ms.mean()),
        "max_ms": float(delay_ms.max()),
        "intra_mean_ms": float(delay_ms[is_intra].mean()) if np.any(is_intra) else 0.0,
        "inter_mean_ms": float(delay_ms[~is_intra].mean()) if np.any(~is_intra) else 0.0,
    }

    return {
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


def _compute_population_csd_from_cells(
    i5_cells: np.ndarray,
    idx_f_proto: np.ndarray,
    *,
    include_ext: bool = False,
    f_tuft_ext: float = 0.80,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute unbiased single-cell [3, F, 4, 4] and cross-cell [F, 12, 12] CSD from [T, 3, M, 5] currents."""
    if include_ext:
        basal = i5_cells[:, :, :, 0] + (1.0 - float(f_tuft_ext)) * i5_cells[:, :, :, 2]
        tuft = i5_cells[:, :, :, 1] + float(f_tuft_ext) * i5_cells[:, :, :, 2]
        x_cells = np.stack([basal, tuft, i5_cells[:, :, :, 3], i5_cells[:, :, :, 4]], axis=-1)
    else:
        # True local recurrent currents only: [AMPA_rec_basal, AMPA_rec_tuft, GABA_PV, GABA_SST_VIP]
        x_cells = i5_cells[:, :, :, [0, 1, 3, 4]]

    T, _, M, _ = x_cells.shape
    nper = 1000
    nw = 2.0 * nper / 1000.0
    tapers = dpss(nper, nw, Kmax=max(1, int(2 * nw) - 1))  # [K, nper]
    n_win = T // nper

    S_single = np.zeros((3, idx_f_proto.size, 4, 4), dtype=np.complex128)
    for l in range(3):
        acc = np.zeros((idx_f_proto.size, 4, 4), dtype=np.complex128)
        for wi in range(n_win):
            seg = x_cells[wi * nper : (wi + 1) * nper, l, :, :]  # [nper, M, 4]
            seg_c = seg - seg.mean(axis=0, keepdims=True)
            Fm = np.fft.rfft(tapers[:, :, None, None] * seg_c[None, :, :, :], axis=1)[:, idx_f_proto, :, :]
            acc += np.einsum("kfmi,kfmj->fij", Fm, Fm.conj()) / float(tapers.shape[0] * M)
        S_single[l] = acc / float(n_win)

    x_mean = x_cells.mean(axis=2).reshape(T, 12)
    _, S_mean_win = e2_cross_spectra(x_mean, fs=1000.0, nper=nper)
    S_mean = S_mean_win.mean(axis=0)[idx_f_proto]  # [F, 12, 12]

    S_cross = S_mean.copy()
    for l in range(3):
        sl = slice(4 * l, 4 * (l + 1))
        S_cross[:, sl, sl] = (float(M) / float(M - 1)) * (S_mean[:, sl, sl] - S_single[l] / float(M))
    return S_single, S_cross


def _project_population_lfp(
    K_use: np.ndarray,
    S_single: np.ndarray,
    S_cross: np.ndarray,
    n_e_layers: tuple[int, int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (P_total, P_indep, P_coh) [C, F] using exact N_l P_single + N_l(N_l-1) P_cross."""
    C, F = K_use.shape[1], K_use.shape[2]
    K_bar = K_use.mean(axis=0)  # [C, F, 12]
    N_12 = np.repeat(np.asarray(n_e_layers, dtype=np.float64), 4)
    W_coh = N_12[:, None] * N_12[None, :]
    for l in range(3):
        sl = slice(4 * l, 4 * (l + 1))
        W_coh[sl, sl] = float(n_e_layers[l]) * float(max(0, n_e_layers[l] - 1))

    P_indep = np.zeros((C, F), dtype=np.float64)
    P_coh = np.zeros((C, F), dtype=np.float64)
    n_cells = float(K_use.shape[0])
    for l in range(3):
        sl = slice(4 * l, 4 * (l + 1))
        Kl = K_use[:, :, :, sl]  # [m, C, F, 4]
        P_indep += float(n_e_layers[l]) * (
            np.einsum("mcfi,fij,mcfj->cf", Kl, S_single[l], Kl.conj()).real / n_cells
        )
    for fi in range(F):
        S_eff = W_coh * S_cross[fi]
        P_coh[:, fi] = np.einsum("ci,ij,cj->c", K_bar[:, fi, :], S_eff, K_bar[:, fi, :].conj()).real

    P_indep = np.maximum(P_indep, 0.0)
    P_total = np.maximum(P_indep + P_coh, 0.0)
    return P_total, P_indep, P_coh


def _compute_irregularity_metrics(spikes: np.ndarray, pop_slices: dict[str, slice], dt_ms: float) -> dict[str, float]:
    """Compute CV_ISI, 50-ms Fano factor on E cells, and synchronous E spike fraction."""
    e_idx = np.concatenate([np.arange(pop_slices[f"{l}_E"].start, pop_slices[f"{l}_E"].stop) for l in em.LAYERS])
    sp_e = np.asarray(spikes[:, e_idx], dtype=np.bool_)
    cvs = []
    for j in range(0, sp_e.shape[1], 4):  # sample every 4th E cell for fast exact CV_ISI
        t_sp = np.nonzero(sp_e[:, j])[0] * dt_ms
        if t_sp.size >= 3:
            isis = np.diff(t_sp)
            m = float(np.mean(isis))
            if m > 0:
                cvs.append(float(np.std(isis) / m))
    cv_isi = float(np.mean(cvs)) if cvs else 0.0

    # 50-ms binned E spike counts per neuron
    bin_50 = int(round(50.0 / dt_ms))
    n_b = sp_e.shape[0] // bin_50
    cnt50 = sp_e[: n_b * bin_50].reshape(n_b, bin_50, -1).sum(axis=1)  # [n_b, N_E]
    means = np.mean(cnt50, axis=0)
    vars_ = np.var(cnt50, axis=0)
    valid = means > 0.05
    fano = float(np.mean(vars_[valid] / means[valid])) if np.any(valid) else 1.0

    # Population spike fraction per 1-ms bin
    bin_1 = int(round(1.0 / dt_ms))
    n_1 = sp_e.shape[0] // bin_1
    frac_1ms = sp_e[: n_1 * bin_1].reshape(n_1, bin_1, -1).any(axis=1).mean(axis=1)
    sync_frac_5pct = float(np.mean(frac_1ms > 0.05))
    return {"cv_isi": cv_isi, "fano": fano, "sync_frac_5pct": sync_frac_5pct}


def calibrate_rate_matched_drive(sp: dict[str, Any], *, n_iters: int = 8) -> dict[str, float]:
    """Pure homeostatic rate-matching (zero spectral objective) targeting INDEPENDENT_RATE_TARGETS_HZ."""
    dt_ms = 0.2
    dur_ms = 1500.0
    disc_ms = 500.0
    n_steps = int(round(dur_ms / dt_ms))
    disc_steps = int(round(disc_ms / dt_ms))
    ext_delay_steps = int(round(2.0 / dt_ms))
    delays = np.asarray(sp["edge_delay_steps"], dtype=np.int32)
    I_ext0 = np.zeros(sp["n_total"], dtype=np.float32)
    I_stim0 = np.zeros((int(round(dur_ms)), sp["n_total"]), dtype=np.float32)
    eph = ec.build_eph1_operators_for_emergence_spec(sp, 1.0)
    em_masks = np.zeros((3, sp["n_total"]), dtype=np.float32)
    for li, lay in enumerate(em.LAYERS):
        em_masks[li, sp["pop_slices"][f"{lay}_E"]] = 1.0
    sample_idx = np.concatenate([
        np.arange(sp["pop_slices"][f"{lay}_E"].start, sp["pop_slices"][f"{lay}_E"].start + 50, dtype=np.int32)
        for lay in em.LAYERS
    ])

    ext_hz: dict[str, float] = {}
    for pn in sp["pop_names"]:
        _, ct = pn.split("_")
        if ct == "VIP":
            ext_hz[pn] = 450.0
        elif ct == "SST":
            ext_hz[pn] = 0.0  # Keep SST undriven externally initially (PORT_SPEC)
        else:
            ext_hz[pn] = 2000.0

    for it in range(n_iters):
        lv = np.zeros(sp["n_total"], dtype=np.float64)
        for pn, sl in sp["pop_slices"].items():
            lv[sl] = ext_hz[pn] * (dt_ms / 1000.0)
        sim = _simulate_cached_p1(
            sp["params"], n_steps=n_steps, dt_ms=dt_ms, edge_pre=sp["edge_pre"], edge_post=sp["edge_post"],
            edge_weight_nS=sp["edge_weight_nS"], edge_receptor=sp["edge_receptor"], edge_delay_steps=delays,
            receptor_reversal_mV=sp["receptor_reversal_mV"], receptor_tau_ms=tuple(sp["receptor_tau_ms"]),
            I_ext_pA=I_ext0, ext_targets=sp["ext_targets"], ext_lambda=lv, ext_weight_nS=float(sp["ext_weight_nS"]),
            ext_delay_steps=ext_delay_steps, key=jax.random.PRNGKey(9000 + it), sample_e_idx=sample_idx,
            R_eph=eph["R_eph"], C_eph=eph["C_eph"], e_op=eph["e_op"], alpha_eph=1.0,
            q_replay=None, record_q=False, e_layer_masks=em_masks, I_stim_1ms_pA=I_stim0,
        )
        sp_eval = np.asarray(sim["spikes"][disc_steps:], dtype=np.float64)
        eval_s = sp_eval.shape[0] * (dt_ms / 1000.0)
        for pn, sl in sp["pop_slices"].items():
            lay, ct = pn.split("_")
            r_obs = float(np.sum(sp_eval[:, sl]) / ((sl.stop - sl.start) * eval_s))
            r_tgt = float(em.INDEPENDENT_RATE_TARGETS_HZ[(lay, ct)])
            if ct == "SST":
                # Keep SST undriven unless recurrent E leaves SST below 5.0 Hz
                if r_obs < 5.0 and ext_hz[pn] < 1200.0:
                    ext_hz[pn] = min(1200.0, ext_hz[pn] + 120.0)
                elif r_obs > r_tgt * 1.4 and ext_hz[pn] > 0.0:
                    ext_hz[pn] = max(0.0, ext_hz[pn] * 0.6)
            else:
                ratio = (r_tgt + 1.0) / (r_obs + 1.0)
                ext_hz[pn] = float(np.clip(ext_hz[pn] * (ratio ** 0.35), 0.0, 6000.0))
    return ext_hz


def _run_sim_and_metrics(
    sp: dict[str, Any],
    ext_hz_by_pop: dict[str, float],
    seeds: list[int],
    *,
    K_pop: np.ndarray,
    K_ref_gt: np.ndarray,
    K_ref_pia: np.ndarray,
    duration_ms: float = 5000.0,
    discard_ms: int = 1000,
    record_raster_seed0: bool = False,
    return_s12_mean: bool = False,
    compute_ext_diagnostics: bool = False,
) -> dict[str, Any]:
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
        lv[sl] = float(ext_hz_by_pop[pn]) * (dt_ms / 1000.0)

    eph = ec.build_eph1_operators_for_emergence_spec(sp, 1.0)
    em_masks = np.zeros((3, sp["n_total"]), dtype=np.float32)
    for li, lay in enumerate(em.LAYERS):
        em_masks[li, sp["pop_slices"][f"{lay}_E"]] = 1.0
    sample_idx = np.concatenate([
        np.arange(sp["pop_slices"][f"{lay}_E"].start, sp["pop_slices"][f"{lay}_E"].start + 50, dtype=np.int32)
        for lay in em.LAYERS
    ])

    f_rws_ref = np.fft.rfftfreq(1000, d=0.001)
    idx_f_proto = np.array([int(np.argmin(np.abs(f_rws_ref - fq))) for fq in FREQS], dtype=np.int64)
    f_sp_ref = np.fft.rfftfreq(1000, d=0.001)
    f_sp_mask = (f_sp_ref >= 4.0) & (f_sp_ref <= 150.0)
    f_sp = f_sp_ref[f_sp_mask]
    f100 = (FREQS >= 4.0) & (FREQS <= 100.0)
    Y100 = PROTO[:, f100] / np.maximum(np.max(PROTO[:, f100], axis=0, keepdims=True), 1e-30)
    K_e2 = _gaussian_probe_kernel(E2_CHANNELS, (-0.4, 0.0, 0.3), E2_SIGMA)

    per_seed = []
    r_rws_list = []
    r_pia_list = []
    p_pia_raw_list = []
    r_gt_list = []
    s_single_list = []
    s_cross_list = []
    n_e_layers = (int(sp["counts"]["S_E"]), int(sp["counts"]["M_E"]), int(sp["counts"]["D_E"]))
    psd_all_list: dict[str, list[np.ndarray]] = {pn: [] for pn in sp["pop_names"]}
    raster_seed0 = None
    rws_ts_seed0 = None

    for idx, s in enumerate(seeds):
        sim = _simulate_cached_p1(
            sp["params"], n_steps=n_steps, dt_ms=dt_ms, edge_pre=sp["edge_pre"], edge_post=sp["edge_post"],
            edge_weight_nS=sp["edge_weight_nS"], edge_receptor=sp["edge_receptor"], edge_delay_steps=delays,
            receptor_reversal_mV=sp["receptor_reversal_mV"], receptor_tau_ms=tuple(sp["receptor_tau_ms"]),
            I_ext_pA=I_ext0, ext_targets=sp["ext_targets"], ext_lambda=lv, ext_weight_nS=float(sp["ext_weight_nS"]),
            ext_delay_steps=ext_delay_steps, key=jax.random.PRNGKey(71000 + int(s)), sample_e_idx=sample_idx,
            R_eph=eph["R_eph"], C_eph=eph["C_eph"], e_op=eph["e_op"], alpha_eph=1.0,
            q_replay=None, record_q=False, e_layer_masks=em_masks, I_stim_1ms_pA=I_stim0,
        )
        sp_eval = np.asarray(sim["spikes"][disc_steps:], dtype=np.float64)
        eval_s = sp_eval.shape[0] * (dt_ms / 1000.0)
        rates = {pn: float(np.sum(sp_eval[:, sl]) / ((sl.stop - sl.start) * eval_s)) for pn, sl in sp["pop_slices"].items()}
        irreg = _compute_irregularity_metrics(sp_eval, sp["pop_slices"], dt_ms)

        # Population PSDs
        n_ms_eval = sp_eval.shape[0] // bin_steps
        sp_1ms = sp_eval[: n_ms_eval * bin_steps].reshape(n_ms_eval, bin_steps, -1).sum(axis=1)
        for pn, sl in sp["pop_slices"].items():
            r_hz = sp_1ms[:, sl].mean(axis=1) * 1000.0
            _, pxx = signal.welch(r_hz - np.mean(r_hz), fs=1000.0, nperseg=1000, noverlap=500, window="hann")
            psd_all_list[pn].append(pxx[f_sp_mask])

        # Layer 5-comp currents -> RWS & Exact Population-Sum 12-ch Physical Cable LFP
        i5_cells = np.asarray(sim["I_5comp_1ms"][discard_ms:], dtype=np.float64).reshape(-1, 3, 50, 5)
        i5 = i5_cells.mean(axis=2)
        d_lag = int(round(RWS_DELAY_MS))
        rws_ts = np.abs(i5[:, :, 0] + i5[:, :, 1] + i5[:, :, 2])[:-d_lag] - RWS_ALPHA * np.abs(i5[:, :, 3] + i5[:, :, 4])[d_lag:]
        f_rws, S_win = e2_cross_spectra(rws_ts, fs=1000.0, nper=1000)
        P_rws = e2_probe_power(S_win.mean(axis=0), K_e2)[:, idx_f_proto]
        P_rws = np.maximum(P_rws, 0.0)
        R_rws = P_rws / np.maximum(np.max(P_rws, axis=0, keepdims=True), 1e-30)
        sc_rws = _score_map_with_gm50(P_rws)
        sc_rws["ssim_100"] = _ssim_2d(R_rws[:, f100], Y100)
        sc_e2 = e2_score(f_rws, S_win, K_e2, E2_CHANNELS, ((10.0, 30.0), (50.0, 150.0)))
        sc_rws["M_slope"] = float(sc_e2["M"])
        r_rws_list.append(R_rws)

        S_single, S_cross = _compute_population_csd_from_cells(i5_cells, idx_f_proto, include_ext=False)
        s_single_list.append(S_single)
        s_cross_list.append(S_cross)

        lfp_scores = {}
        diag_seed = {}
        for rmode in ("unipolar", "guide_tube_m0.80", "pia_m0.70", "csd"):
            K_use = _apply_offprobe_ref(K_pop, rmode, K_ref_gt, K_ref_pia)
            P_c, P_ind_c, _ = _project_population_lfp(K_use, S_single, S_cross, n_e_layers)
            R_c = P_c / np.maximum(np.max(P_c, axis=0, keepdims=True), 1e-30)
            sc = _score_map_with_gm50(P_c)
            sc["ssim_100"] = _ssim_2d(R_c[:, f100], Y100)
            sc["row_max_min"] = float(np.min(np.max(R_c, axis=1)))
            lfp_scores[rmode] = sc
            if rmode == "pia_m0.70":
                r_pia_list.append(R_c)
                p_pia_raw_list.append(P_c)
                if compute_ext_diagnostics:
                    R_ind = P_ind_c / np.maximum(np.max(P_ind_c, axis=0, keepdims=True), 1e-30)
                    sc_ind = _score_map_with_gm50(P_ind_c)
                    sc_ind["ssim_100"] = _ssim_2d(R_ind[:, f100], Y100)
                    diag_seed["p_indep_only"] = sc_ind

                    S_c_within = np.zeros_like(S_cross)
                    for l_blk in range(3):
                        sl_b = slice(4 * l_blk, 4 * (l_blk + 1))
                        S_c_within[:, sl_b, sl_b] = S_cross[:, sl_b, sl_b]
                    P_w_c, _, _ = _project_population_lfp(K_use, S_single, S_c_within, n_e_layers)
                    R_w_c = P_w_c / np.maximum(np.max(P_w_c, axis=0, keepdims=True), 1e-30)
                    sc_w = _score_map_with_gm50(P_w_c)
                    sc_w["ssim_100"] = _ssim_2d(R_w_c[:, f100], Y100)
                    diag_seed["p_within_only"] = sc_w

                    S_s_e, S_c_e = _compute_population_csd_from_cells(i5_cells, idx_f_proto, include_ext=True, f_tuft_ext=0.80)
                    P_ext_c, _, _ = _project_population_lfp(K_use, S_s_e, S_c_e, n_e_layers)
                    R_ext = P_ext_c / np.maximum(np.max(P_ext_c, axis=0, keepdims=True), 1e-30)
                    sc_ext = _score_map_with_gm50(P_ext_c)
                    sc_ext["ssim_100"] = _ssim_2d(R_ext[:, f100], Y100)
                    diag_seed["with_ext_control"] = sc_ext
            elif rmode == "guide_tube_m0.80":
                r_gt_list.append(R_c)

        per_seed.append({"seed": int(s), "rates_hz": rates, "irreg": irreg, "rws": sc_rws, "lfp": lfp_scores, "diag": diag_seed})
        if idx == 0 and record_raster_seed0:
            rws_ts_seed0 = rws_ts[:2000].tolist()
            sp_2s = np.asarray(sim["spikes"][disc_steps : disc_steps + 2000 * bin_steps], dtype=np.bool_)
            sampled = {}
            for pn, sl in sp["pop_slices"].items():
                take = min(40, sl.stop - sl.start)
                ts, cs_i = np.nonzero(sp_2s[:, sl.start : sl.start + take])
                sampled[pn] = {"t_ms": (ts * dt_ms).tolist(), "cell": cs_i.tolist(), "n_sampled": int(take)}
            raster_seed0 = sampled

    rates_agg = {k: _mean_sem([p["rates_hz"][k] for p in per_seed]) for k in per_seed[0]["rates_hz"]}
    irreg_agg = {k: _mean_sem([p["irreg"][k] for p in per_seed]) for k in per_seed[0]["irreg"]}
    rws_agg = {k: _mean_sem([p["rws"][k] for p in per_seed]) for k in ("r_ab", "r_gm40", "r_gm50", "ssim_100", "M_slope")}
    lfp_agg = {
        rm: {k: _mean_sem([p["lfp"][rm][k] for p in per_seed]) for k in ("r_ab", "r_gm40", "r_gm50", "ssim_100", "row_max_min")}
        for rm in ("unipolar", "guide_tube_m0.80", "pia_m0.70", "csd")
    }
    p_pia_mean = np.mean(p_pia_raw_list, axis=0)
    r_pia_mean = p_pia_mean / np.maximum(np.max(p_pia_mean, axis=0, keepdims=True), 1e-30)
    sc_pia_mean = _score_map_with_gm50(p_pia_mean)
    sc_pia_mean["ssim_100"] = _ssim_2d(r_pia_mean[:, f100], Y100)
    out = {
        "n_seeds": len(seeds),
        "counts": sp["counts"],
        "rates_hz": rates_agg,
        "irregularity": irreg_agg,
        "rws_summary": rws_agg,
        "lfp_summary": lfp_agg,
        "lfp_pia_mean_map_scores": sc_pia_mean,
        "freqs_sp": f_sp.tolist(),
        "psds_all_mean": {pn: np.mean(v, axis=0).tolist() for pn, v in psd_all_list.items()},
        "rws_sl_map_mean": np.mean(r_rws_list, axis=0).tolist(),
        "lfp_pia_sl_map_mean": np.mean(r_pia_list, axis=0).tolist(),
        "lfp_gt_sl_map_mean": np.mean(r_gt_list, axis=0).tolist(),
    }
    if compute_ext_diagnostics:
        out["lfp_diagnostics"] = {
            dk: {k: _mean_sem([p["diag"][dk][k] for p in per_seed]) for k in ("r_ab", "r_gm40", "r_gm50", "ssim_100")}
            for dk in ("p_indep_only", "p_within_only", "with_ext_control")
        }
    if record_raster_seed0:
        out["raster_seed0"] = raster_seed0
        out["rws_ts_seed0"] = rws_ts_seed0
    if return_s12_mean:
        out["_s_single_mean"] = np.mean(s_single_list, axis=0)
        out["_s_cross_mean"] = np.mean(s_cross_list, axis=0)
    return out


def _run_twin_ftle(sp: dict[str, Any], ext_hz_by_pop: dict[str, float], seed: int = 1001) -> dict[str, Any]:
    """Paired twin-trajectory Finite-Time Lyapunov Exponent proxy (+2.0 pA on 50 M_E cells for 1 ms at t=1000 ms)."""
    dt_ms = 0.2
    dur_ms = 2500.0
    n_steps = int(round(dur_ms / dt_ms))
    ext_delay_steps = int(round(2.0 / dt_ms))
    delays = np.asarray(sp["edge_delay_steps"], dtype=np.int32)
    I_ext0 = np.zeros(sp["n_total"], dtype=np.float32)
    lv = np.zeros(sp["n_total"], dtype=np.float64)
    for pn, sl in sp["pop_slices"].items():
        lv[sl] = float(ext_hz_by_pop[pn]) * (dt_ms / 1000.0)
    eph = ec.build_eph1_operators_for_emergence_spec(sp, 1.0)
    em_masks = np.zeros((3, sp["n_total"]), dtype=np.float32)
    for li, lay in enumerate(em.LAYERS):
        em_masks[li, sp["pop_slices"][f"{lay}_E"]] = 1.0
    sample_idx = np.concatenate([
        np.arange(sp["pop_slices"][f"{lay}_E"].start, sp["pop_slices"][f"{lay}_E"].start + 50, dtype=np.int32)
        for lay in em.LAYERS
    ])

    stim0 = np.zeros((2500, sp["n_total"]), dtype=np.float32)
    stim1 = np.zeros((2500, sp["n_total"]), dtype=np.float32)
    stim1[1000, sp["pop_slices"]["M_E"].start : sp["pop_slices"]["M_E"].start + 50] = 2.0  # 2 pA for 1 ms

    def _run_one(st: np.ndarray) -> np.ndarray:
        sim = _simulate_cached_p1(
            sp["params"], n_steps=n_steps, dt_ms=dt_ms, edge_pre=sp["edge_pre"], edge_post=sp["edge_post"],
            edge_weight_nS=sp["edge_weight_nS"], edge_receptor=sp["edge_receptor"], edge_delay_steps=delays,
            receptor_reversal_mV=sp["receptor_reversal_mV"], receptor_tau_ms=tuple(sp["receptor_tau_ms"]),
            I_ext_pA=I_ext0, ext_targets=sp["ext_targets"], ext_lambda=lv, ext_weight_nS=float(sp["ext_weight_nS"]),
            ext_delay_steps=ext_delay_steps, key=jax.random.PRNGKey(81000 + int(seed)), sample_e_idx=sample_idx,
            R_eph=eph["R_eph"], C_eph=eph["C_eph"], e_op=eph["e_op"], alpha_eph=1.0,
            q_replay=None, record_q=False, e_layer_masks=em_masks, I_stim_1ms_pA=st,
        )
        i5 = np.asarray(sim["I_5comp_1ms"], dtype=np.float64).reshape(-1, 3, 50, 5).mean(axis=2)
        d_lag = int(round(RWS_DELAY_MS))
        return np.abs(i5[:, :, 0] + i5[:, :, 1] + i5[:, :, 2])[:-d_lag] - RWS_ALPHA * np.abs(i5[:, :, 3] + i5[:, :, 4])[d_lag:]

    r0 = _run_one(stim0)
    r1 = _run_one(stim1)
    # 20-ms smoothed Euclidean norm of twin divergence post-perturbation [1000..2490] ms
    diff = np.linalg.norm(r1[1000:] - r0[1000:], axis=1)
    win = 20
    n_w = diff.size // win
    d_smooth = diff[: n_w * win].reshape(n_w, win).mean(axis=1)
    t_rel_s = (np.arange(n_w, dtype=np.float64) + 0.5) * (win / 1000.0)
    # Fit exponential slope over first 300 ms [0.02..0.32 s] before saturation
    d_norm = np.maximum(d_smooth, 1e-6)
    fit_mask = (t_rel_s >= 0.02) & (t_rel_s <= 0.34)
    slope_ftle = float(np.polyfit(t_rel_s[fit_mask], np.log(d_norm[fit_mask]), 1)[0])

    # Subsample (RWS_S, RWS_D) z-scored phase portrait over [1000..2000] ms (250 pts @ 4 ms)
    s_tr = r0[1000:2000:4, 0]
    d_tr = r0[1000:2000:4, 2]
    s_z = ((s_tr - np.mean(r0[1000:, 0])) / max(float(np.std(r0[1000:, 0])), 1e-9)).tolist()
    d_z = ((d_tr - np.mean(r0[1000:, 2])) / max(float(np.std(r0[1000:, 2])), 1e-9)).tolist()
    return {
        "lambda_ftle_per_s": slope_ftle,
        "t_rel_s": t_rel_s[:60].tolist(),
        "log_d_curve": np.log(d_norm[:60]).tolist(),
        "phase_rws_S_z": s_z,
        "phase_rws_D_z": d_z,
    }


def run_angular_probe_sweep(
    s_single_mean: np.ndarray,
    s_cross_mean: np.ndarray,
    n_e_layers: tuple[int, int, int],
    *,
    n_cells: int = 100,
    r_sheet_mm: float = 0.80,
    seed: int = 20261215,
) -> dict[str, Any]:
    """Module B: Exact 3D Kirchhoff-conserving cable kernels across probe tilt theta in 0..90 deg in a wide slab."""
    rng = np.random.default_rng(int(seed))
    L_means = {"S": 0.35, "M": 0.12, "D": 0.85}
    d_means = {"S": 2.0, "M": 1.5, "D": 3.2}
    soma_ums = {"S": 16.0, "M": 14.0, "D": 22.0}
    x_ranges = {
        ("S", "AMPA_basal"): (0.05, 0.20), ("S", "AMPA_tuft"): (0.70, 0.90), ("S", "GABA_PV"): (0.00, 0.05), ("S", "GABA_SST_VIP"): (0.65, 0.95),
        ("M", "AMPA_basal"): (0.05, 0.20), ("M", "AMPA_tuft"): (0.05, 0.25), ("M", "GABA_PV"): (0.00, 0.05), ("M", "GABA_SST_VIP"): (0.65, 0.95),
        ("D", "AMPA_basal"): (0.05, 0.20), ("D", "AMPA_tuft"): (0.70, 0.90), ("D", "GABA_PV"): (0.00, 0.05), ("D", "GABA_SST_VIP"): (0.65, 0.95),
    }

    # Precompute 3D cell segments and Kirchhoff-conserving transmembrane currents im_xf [n_seg, F]
    cells_data: list[tuple[int, int, np.ndarray, np.ndarray]] = []
    max_kcl = 0.0
    for mod in ("S", "M", "D"):
        z_lo, z_hi = sgf.LAYER_DEPTH_BOUNDS_MM[mod]
        z_somas = rng.uniform(z_lo, z_hi, size=n_cells)
        r_cyl = float(r_sheet_mm) * np.sqrt(rng.uniform(0.0, 1.0, size=n_cells))
        phi_cyl = rng.uniform(0.0, 2.0 * math.pi, size=n_cells)
        x_somas = r_cyl * np.cos(phi_cyl)
        y_somas = r_cyl * np.sin(phi_cyl)
        lengths = sgf._trunc_normal(rng, L_means[mod], 0.20 * L_means[mod], 0.6 * L_means[mod], 1.4 * L_means[mod], n_cells)
        diams = sgf._trunc_normal(rng, d_means[mod], 0.20 * d_means[mod], 1.0, 6.0, n_cells)
        for ci, (c_mod, c_comp) in enumerate(CHANNEL_ORDER_12):
            if c_mod != mod:
                continue
            lo_x, hi_x = x_ranges[(c_mod, c_comp)]
            x_arr = rng.uniform(lo_x, hi_x, size=n_cells)
            for mi in range(n_cells):
                len_use = min(float(lengths[mi]), max(0.10, float(z_somas[mi]) - (-0.60))) if mod == "S" else float(lengths[mi])
                sol = acp.solve_finite_rall_cable_return(
                    length_mm=len_use, diam_um=float(diams[mi]), rm_kohm_cm2=20.0,
                    ra_ohm_cm=150.0, cm_uf_cm2=1.0, freqs_hz=FREQS, x_syn_frac=float(x_arr[mi]),
                    soma_diam_um=float(soma_ums[mod]), n_seg=32,
                )
                max_kcl = max(max_kcl, float(sol["kirchhoff_err"]))
                z_seg = float(z_somas[mi]) - sol["x_mm"]
                pos_seg = np.stack([np.full_like(z_seg, x_somas[mi]), np.full_like(z_seg, y_somas[mi]), z_seg], axis=1)
                cells_data.append((ci, mi, pos_seg, sol["im_xf"]))

    sigma_s_m = 0.30
    r0_mm = 0.10
    z_mid = -0.10  # midpoint of CHANNELS [-0.60 .. +0.40]
    s_contacts = CHANNELS - z_mid
    s_all = np.concatenate([s_contacts, [-0.70 - z_mid]])  # last index is off-probe pia along probe axis
    f100 = (FREQS >= 4.0) & (FREQS <= 100.0)
    Y100 = PROTO[:, f100] / np.maximum(np.max(PROTO[:, f100], axis=0, keepdims=True), 1e-30)

    by_angle: dict[str, Any] = {}
    for th in ANGLES_DEG:
        rad = math.radians(float(th))
        u_vec = np.array([math.sin(rad), 0.0, math.cos(rad)], dtype=np.float64)
        pos_c = np.array([0.0, 0.0, z_mid], dtype=np.float64)[None, :] + s_all[:, None] * u_vec[None, :]  # [22, 3]
        K_all = np.zeros((n_cells, s_all.size, FREQS.size, 12), dtype=np.complex128)
        for ci, mi, pos_seg, im_xf in cells_data:
            d2 = np.sum((pos_c[:, None, :] - pos_seg[None, :, :]) ** 2, axis=2)
            dist = np.sqrt(d2 + r0_mm ** 2)
            K_vc = 1.0 / (4.0 * math.pi * sigma_s_m * dist)
            K_all[mi, :, :, ci] = K_vc @ im_xf
        K_pia = K_all[:, :-1, :, :] - K_all[:, -1:, :, :]
        P_c, _, _ = _project_population_lfp(K_pia, s_single_mean, s_cross_mean, n_e_layers)
        R_c = P_c / np.maximum(np.max(P_c, axis=0, keepdims=True), 1e-30)
        sc = _score_map_with_gm50(P_c)
        sc["ssim_100"] = _ssim_2d(R_c[:, f100], Y100)
        sc["row_max_min"] = float(np.min(np.max(R_c, axis=1)))
        b_ab = (FREQS >= 10.0) & (FREQS <= 30.0)
        b_gm = (FREQS >= 50.0) & (FREQS <= 150.0)
        dlt = R_c[:, b_ab].mean(axis=1) - R_c[:, b_gm].mean(axis=1)
        yc = CHANNELS - CHANNELS.mean()
        sc["M_slope"] = float((dlt * yc).sum() / (yc ** 2).sum())
        by_angle[f"deg_{th}"] = {"angle_deg": int(th), "scores": sc, "lfp_sl_map": R_c.tolist()}

    return {"kirchhoff_max_err": float(max_kcl), "angles": by_angle}


def run_spatial_point_process_toy(
    sp: dict[str, Any],
    rates_fig2: dict[str, Any],
    K_pop: np.ndarray,
    K_ref_pia: np.ndarray,
) -> dict[str, Any]:
    """Module E: Uncoupled rate-matched 3D spatial Poisson point-process toy model (Campbell T->inf + MC)."""
    rng = np.random.default_rng(20261215)
    # Generate 3D coordinates of N=5,000 neurons for visualization
    coords_sample = {}
    for lay in em.LAYERS:
        z_lo, z_hi = sgf.LAYER_DEPTH_BOUNDS_MM[lay]
        for ct in ("E", "PV", "SST"):
            cnt = int(sp["counts"][f"{lay}_{ct}"])
            take = min(60, cnt)
            r = 0.40 * np.sqrt(rng.uniform(0.0, 1.0, size=take))
            ph = rng.uniform(0.0, 2.0 * math.pi, size=take)
            coords_sample[f"{lay}_{ct}"] = {
                "x": (r * np.cos(ph)).tolist(),
                "y": (r * np.sin(ph)).tolist(),
                "z": rng.uniform(z_lo, z_hi, size=take).tolist(),
            }

    # Synaptic parameters for Campbell PSD (matched to Fig. 02 rates and Campagnola kinetics)
    # Channel order: (S/M/D) x (AMPA_basal, AMPA_tuft, GABA_PV, GABA_SST_VIP)
    taus_12 = {
        ("S", "AMPA_basal"): 2.0, ("S", "AMPA_tuft"): 2.0, ("S", "GABA_PV"): 4.0, ("S", "GABA_SST_VIP"): 15.0,
        ("M", "AMPA_basal"): 2.0, ("M", "AMPA_tuft"): 2.0, ("M", "GABA_PV"): 4.0, ("M", "GABA_SST_VIP"): 15.0,
        ("D", "AMPA_basal"): 2.0, ("D", "AMPA_tuft"): 2.0, ("D", "GABA_PV"): 8.0, ("D", "GABA_SST_VIP"): 15.0,
    }
    K_pia = K_pop - K_ref_pia
    f100 = (FREQS >= 4.0) & (FREQS <= 100.0)
    Y100 = PROTO[:, f100] / np.maximum(np.max(PROTO[:, f100], axis=0, keepdims=True), 1e-30)

    def _campbell_s12(rho: float, *, current_units: bool = True) -> np.ndarray:
        S_12 = np.zeros((FREQS.size, 12, 12), dtype=np.complex128)
        omega = 2.0 * math.pi * (FREQS / 1000.0)  # rad/ms
        pmat = sp["allen_prob_matrix"]
        pnames = sp["pop_names"]
        ws = float(sp["w_rec_scale"])
        for ci, (lay, comp) in enumerate(CHANNEL_ORDER_12):
            n_post = int(sp["counts"][f"{lay}_E"])
            tau = taus_12[(lay, comp)]
            coh_factor = 1.0 + max(0, n_post - 1) * float(rho)
            if current_units:
                # Exact biophysical pA^2/Hz per compartment summed over Allen presynaptic in-degrees K_in
                dv = 58.0 if comp.startswith("AMPA") else 22.0
                psd_single_cell = np.zeros(FREQS.size, dtype=np.float64)
                post_idx = pnames.index(f"{lay}_E")
                for pre_idx, pname_pre in enumerate(pnames):
                    lay_pre, ct_pre = pname_pre.split("_")
                    if comp.startswith("AMPA") and ct_pre != "E":
                        continue
                    if comp == "GABA_PV" and ct_pre != "PV":
                        continue
                    if comp == "GABA_SST_VIP" and ct_pre not in ("SST", "VIP"):
                        continue
                    k_in = float(sp["edge_counts"].get(f"{pname_pre}->{lay}_E", 0)) / float(n_post)
                    if comp == "AMPA_tuft":
                        if not (lay_pre == "S" and lay == "D"):
                            continue
                        w_syn = 2.0 * ws
                    elif comp == "AMPA_basal":
                        if lay_pre == "S" and lay == "D":
                            continue
                        w_syn = 2.0 * ws
                    elif comp == "GABA_PV":
                        w_syn = 5.0 * (8.0 / tau) * ws
                    elif ct_pre == "SST":
                        w_syn = 5.0 * (8.0 / 15.0) * ws
                    else:
                        w_syn = 5.0 * ws
                    r_pre = float(rates_fig2[pname_pre]["mean"])
                    tau_pre = 8.0 if ct_pre == "VIP" else tau
                    h2 = (w_syn * dv * tau_pre) ** 2 / (1.0 + (omega * tau_pre) ** 2)
                    psd_single_cell += k_in * r_pre * h2
                S_12[:, ci, ci] = float(n_post) * coh_factor * psd_single_cell
            else:
                if comp in ("AMPA_basal", "AMPA_tuft"):
                    n_src, r_src, w_eff = int(sp["counts"][f"{lay}_E"]), float(rates_fig2[f"{lay}_E"]["mean"]), 2.0 * 0.50
                elif comp == "GABA_PV":
                    n_src, r_src, w_eff = int(sp["counts"][f"{lay}_PV"]), float(rates_fig2[f"{lay}_PV"]["mean"]), 5.0 * (8.0 / tau)
                else:
                    n_src, r_src, w_eff = int(sp["counts"][f"{lay}_SST"]), float(rates_fig2[f"{lay}_SST"]["mean"]), 5.0 * (8.0 / 15.0)
                h2 = (w_eff * tau) ** 2 / (1.0 + (omega * tau) ** 2)
                S_12[:, ci, ci] = float(n_src) * r_src * coh_factor * h2
        return S_12

    def _project_s12(S_12: np.ndarray) -> tuple[dict[str, float], np.ndarray]:
        P_c = np.zeros((CHANNELS.size, FREQS.size), dtype=np.float64)
        for fi in range(FREQS.size):
            Kf = K_pia[:, :, fi, :]
            P_c[:, fi] = np.maximum(np.einsum("mci,ij,mcj->c", Kf, S_12[fi], Kf.conj()).real / float(K_pia.shape[0]), 0.0)
        R_c = P_c / np.maximum(np.max(P_c, axis=0, keepdims=True), 1e-30)
        sc = _score_map_with_gm50(P_c)
        sc["ssim_100"] = _ssim_2d(R_c[:, f100], Y100)
        sc["row_max_min"] = float(np.min(np.max(R_c, axis=1)))
        return sc, R_c

    analytical_rho = {}
    for rho in (0.0, 0.005, 0.02, 0.05):
        sc, R_c = _project_s12(_campbell_s12(rho, current_units=True))
        analytical_rho[f"rho_{rho:g}"] = {"rho": float(rho), "scores": sc, "sl_map": R_c.tolist()}

    sc_cond, R_cond = _project_s12(_campbell_s12(0.0, current_units=False))
    conductance_ref = {"rho": 0.0, "scores": sc_cond, "sl_map": R_cond.tolist()}

    # Finite-horizon Monte Carlo Poisson point-process simulations in matching current units (T in {2, 5, 20, 60} s)
    f_rws_ref = np.fft.rfftfreq(1000, d=0.001)
    idx_f_proto = np.array([int(np.argmin(np.abs(f_rws_ref - fq))) for fq in FREQS], dtype=np.int64)
    mc_horizons = {}
    pmat = sp["allen_prob_matrix"]
    pnames = sp["pop_names"]
    ws = float(sp["w_rec_scale"])
    for T_s in (2, 5, 20, 60):
        n_ms = int(T_s * 1000)
        X = np.zeros((n_ms, 12), dtype=np.float64)
        for ci, (lay, comp) in enumerate(CHANNEL_ORDER_12):
            n_post = int(sp["counts"][f"{lay}_E"])
            post_idx = pnames.index(f"{lay}_E")
            dv = 58.0 if comp.startswith("AMPA") else 22.0
            tau = taus_12[(lay, comp)]
            lam_tot = 0.0
            w_eff_acc = 0.0
            for pre_idx, pname_pre in enumerate(pnames):
                lay_pre, ct_pre = pname_pre.split("_")
                if comp.startswith("AMPA") and ct_pre != "E":
                    continue
                if comp == "GABA_PV" and ct_pre != "PV":
                    continue
                if comp == "GABA_SST_VIP" and ct_pre not in ("SST", "VIP"):
                    continue
                k_in = float(sp["edge_counts"].get(f"{pname_pre}->{lay}_E", 0)) / float(n_post)
                if comp == "AMPA_tuft":
                    if not (lay_pre == "S" and lay == "D"):
                        continue
                    w_syn = 2.0 * ws
                elif comp == "AMPA_basal":
                    if lay_pre == "S" and lay == "D":
                        continue
                    w_syn = 2.0 * ws
                elif comp == "GABA_PV":
                    w_syn = 5.0 * (8.0 / tau) * ws
                elif ct_pre == "SST":
                    w_syn = 5.0 * (8.0 / 15.0) * ws
                else:
                    w_syn = 5.0 * ws
                lam_c = float(n_post) * k_in * float(rates_fig2[pname_pre]["mean"]) * 0.001
                lam_tot += lam_c
                w_eff_acc += lam_c * (w_syn * dv)
            w_mean = (w_eff_acc / max(lam_tot, 1e-12)) if lam_tot > 0 else 0.0
            spks = rng.poisson(lam_tot, size=n_ms).astype(np.float64)
            dec = math.exp(-1.0 / tau)
            cur = 0.0
            out_ts = np.empty(n_ms, dtype=np.float64)
            for t in range(n_ms):
                cur = cur * dec + w_mean * spks[t]
                out_ts[t] = cur
            X[:, ci] = out_ts
        _, S_mc_win = e2_cross_spectra(X, fs=1000.0, nper=1000)
        S_mc = S_mc_win.mean(axis=0)[idx_f_proto]
        sc_mc, R_mc = _project_s12(S_mc)
        mc_horizons[f"T_{T_s}s"] = {"T_s": int(T_s), "scores": sc_mc, "sl_map": R_mc.tolist() if T_s == 60 else None}

    return {"coords_sample": coords_sample, "analytical_campbell": analytical_rho, "conductance_reference": conductance_ref, "mc_convergence": mc_horizons}


def _scale_celltype_weights(sp_base: dict[str, Any], g_e: float, g_pv: float, g_sst: float) -> dict[str, Any]:
    sp = copy.deepcopy(sp_base)
    pre_c = np.array([sp["neuron_ctype"][i] for i in sp["edge_pre"]])
    w = sp["edge_weight_nS"].copy()
    w[pre_c == "E"] *= float(g_e)
    w[pre_c == "PV"] *= float(g_pv)
    w[pre_c == "SST"] *= float(g_sst)
    sp["edge_weight_nS"] = w
    return sp


def _scale_laminar_drive(ext_base: dict[str, float], d_s: float, d_m: float, d_d: float) -> dict[str, float]:
    mult = {"S": float(d_s), "M": float(d_m), "D": float(d_d)}
    return {pn: float(val * mult[pn.split("_")[0]]) for pn, val in ext_base.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="P5 7-Figure LANSA Programme")
    parser.add_argument("--smoke", action="store_true", help="Run fast smoke test")
    args = parser.parse_args()

    t0 = time.time()
    K_pop, K_ref_gt, K_ref_pia, max_kcl = _build_12ch_cable_operator_offprobe(
        rm_by_layer={"S": 20.0, "M": 20.0, "D": 20.0},
        layer_weights={"S": 1.0, "M": 1.0, "D": 1.0},
        n_cells=50,
        seed=20261215,
    )

    sp_base = build_macaque_allen_spec(n_total=N_TOTAL, w_rec_scale=1.00, seed=1)
    ext_hz = calibrate_rate_matched_drive(sp_base, n_iters=8)

    n_e_layers = (int(sp_base["counts"]["S_E"]), int(sp_base["counts"]["M_E"]), int(sp_base["counts"]["D_E"]))

    if args.smoke:
        res_a = _run_sim_and_metrics(
            sp_base, ext_hz, [1001], K_pop=K_pop, K_ref_gt=K_ref_gt, K_ref_pia=K_ref_pia,
            duration_ms=3000.0, discard_ms=1000, record_raster_seed0=True, return_s12_mean=True, compute_ext_diagnostics=True,
        )
        ftle0 = _run_twin_ftle(sp_base, ext_hz, seed=1001)
        ang = run_angular_probe_sweep(res_a["_s_single_mean"], res_a["_s_cross_mean"], n_e_layers, n_cells=40, seed=20261215)
        toy = run_spatial_point_process_toy(sp_base, res_a["rates_hz"], K_pop, K_ref_pia)
        r = res_a["rates_hz"]
        print(
            f"[SMOKE] E=({r['S_E']['mean']:.2f},{r['M_E']['mean']:.2f},{r['D_E']['mean']:.2f}) "
            f"PV=({r['S_PV']['mean']:.1f},{r['M_PV']['mean']:.1f},{r['D_PV']['mean']:.1f}) "
            f"SST=({r['S_SST']['mean']:.1f},{r['M_SST']['mean']:.1f},{r['D_SST']['mean']:.1f}) "
            f"VIP=({r['S_VIP']['mean']:.1f},{r['M_VIP']['mean']:.1f},{r['D_VIP']['mean']:.1f})",
            flush=True,
        )
        print(
            f"[SMOKE IRREG] CV_ISI={res_a['irregularity']['cv_isi']['mean']:.3f}, "
            f"Fano={res_a['irregularity']['fano']['mean']:.3f}, sync={res_a['irregularity']['sync_frac_5pct']['mean']:.4f} | "
            f"FTLE={ftle0['lambda_ftle_per_s']:.3f}/s",
            flush=True,
        )
        lp = res_a["lfp_summary"]["pia_m0.70"]
        li = res_a["lfp_diagnostics"]["p_indep_only"]
        lw = res_a["lfp_diagnostics"]["p_within_only"]
        le = res_a["lfp_diagnostics"]["with_ext_control"]
        print(
            f"[SMOKE LFP_TOTAL] pia(-0.70): r_ab={lp['r_ab']['mean']:+.3f}, r_gm40={lp['r_gm40']['mean']:+.3f}, SSIM={lp['ssim_100']['mean']:+.3f} | "
            f"0deg M={ang['angles']['deg_0']['scores']['M_slope']:+.3f} -> 90deg M={ang['angles']['deg_90']['scores']['M_slope']:+.3f}",
            flush=True,
        )
        print(
            f"[SMOKE DIAG] P_indep: r_ab={li['r_ab']['mean']:+.3f}, r_gm40={li['r_gm40']['mean']:+.3f}, SSIM={li['ssim_100']['mean']:+.3f} | "
            f"P_within: r_ab={lw['r_ab']['mean']:+.3f}, r_gm40={lw['r_gm40']['mean']:+.3f}, SSIM={lw['ssim_100']['mean']:+.3f} | "
            f"with_ext: r_ab={le['r_ab']['mean']:+.3f}, r_gm40={le['r_gm40']['mean']:+.3f}, SSIM={le['ssim_100']['mean']:+.3f}",
            flush=True,
        )
        tc = toy["analytical_campbell"]["rho_0"]["scores"]
        tcond = toy["conductance_reference"]["scores"]
        tmc = toy["mc_convergence"]["T_60s"]["scores"]
        print(
            f"[SMOKE TOY] Current-unit Campbell: r_ab={tc['r_ab']:+.3f}, r_gm40={tc['r_gm40']:+.3f}, SSIM={tc['ssim_100']:+.3f} | "
            f"T=60s MC SSIM={tmc['ssim_100']:+.3f} | Cond-unit ref: r_ab={tcond['r_ab']:+.3f}, r_gm40={tcond['r_gm40']:+.3f}, SSIM={tcond['ssim_100']:+.3f} | wall={time.time()-t0:.1f}s",
            flush=True,
        )
        return

    # --- FULL RUN ---
    print("[Module A] Rate-matched 5-seed baseline...", flush=True)
    mod_a = _run_sim_and_metrics(
        sp_base, ext_hz, SEEDS_FIG2, K_pop=K_pop, K_ref_gt=K_ref_gt, K_ref_pia=K_ref_pia,
        duration_ms=5000.0, discard_ms=1000, record_raster_seed0=True, return_s12_mean=True, compute_ext_diagnostics=True,
    )
    s_single_mean = mod_a.pop("_s_single_mean")
    s_cross_mean = mod_a.pop("_s_cross_mean")
    mod_a["ext_hz_calibrated"] = ext_hz
    mod_a["rate_targets_hz"] = {f"{l}_{c}": float(v) for (l, c), v in em.INDEPENDENT_RATE_TARGETS_HZ.items()}
    mod_a["allen_prob_matrix"] = sp_base["allen_prob_matrix"].tolist()
    mod_a["pop_names"] = sp_base["pop_names"]
    print(f"[Module A DONE] CV_ISI={mod_a['irregularity']['cv_isi']['mean']:.3f}, pia r_ab={mod_a['lfp_summary']['pia_m0.70']['r_ab']['mean']:+.3f}, r_gm40={mod_a['lfp_summary']['pia_m0.70']['r_gm40']['mean']:+.3f}, SSIM={mod_a['lfp_summary']['pia_m0.70']['ssim_100']['mean']:+.3f}", flush=True)

    print("[Module B] 3D Angular Probe 0..90 deg...", flush=True)
    mod_b = run_angular_probe_sweep(s_single_mean, s_cross_mean, n_e_layers, n_cells=60, seed=20261215)
    print(f"[Module B DONE] 0deg M={mod_b['angles']['deg_0']['scores']['M_slope']:+.3f} -> 90deg M={mod_b['angles']['deg_90']['scores']['M_slope']:+.3f}", flush=True)

    print("[Module C] 2x2x2 Cell-Type (E x PV x SST) Sweep + Twin FTLE...", flush=True)
    mod_c = {}
    for ge in (0.7, 1.3):
        for gpv in (0.7, 1.3):
            for gsst in (0.7, 1.3):
                cname = f"E{ge:.1f}_PV{gpv:.1f}_SST{gsst:.1f}"
                sp_c = _scale_celltype_weights(sp_base, ge, gpv, gsst)
                res_c = _run_sim_and_metrics(
                    sp_c, ext_hz, SEEDS_SWEEP, K_pop=K_pop, K_ref_gt=K_ref_gt, K_ref_pia=K_ref_pia,
                    duration_ms=4000.0, discard_ms=1000,
                )
                ftle_c = _run_twin_ftle(sp_c, ext_hz, seed=1001)
                mod_c[cname] = {"g_E": ge, "g_PV": gpv, "g_SST": gsst, **res_c, "lyapunov": ftle_c}
                print(f"  [C {cname}] FTLE={ftle_c['lambda_ftle_per_s']:+.2f}/s | pia SSIM={res_c['lfp_summary']['pia_m0.70']['ssim_100']['mean']:+.3f}", flush=True)

    print("[Module D] 2x2x2 Laminar Poisson Drive (S x M x D) Sweep + Twin FTLE...", flush=True)
    mod_d = {}
    for ds in (0.6, 1.4):
        for dm in (0.6, 1.4):
            for dd in (0.6, 1.4):
                dname = f"S{ds:.1f}_M{dm:.1f}_D{dd:.1f}"
                ext_d = _scale_laminar_drive(ext_hz, ds, dm, dd)
                res_d = _run_sim_and_metrics(
                    sp_base, ext_d, SEEDS_SWEEP, K_pop=K_pop, K_ref_gt=K_ref_gt, K_ref_pia=K_ref_pia,
                    duration_ms=4000.0, discard_ms=1000,
                )
                ftle_d = _run_twin_ftle(sp_base, ext_d, seed=1001)
                mod_d[dname] = {"drive_S": ds, "drive_M": dm, "drive_D": dd, **res_d, "lyapunov": ftle_d}
                print(f"  [D {dname}] FTLE={ftle_d['lambda_ftle_per_s']:+.2f}/s | pia SSIM={res_d['lfp_summary']['pia_m0.70']['ssim_100']['mean']:+.3f}", flush=True)

    print("[Module E] Vanilla Spatial Point-Process Toy Model...", flush=True)
    mod_e = run_spatial_point_process_toy(sp_base, mod_a["rates_hz"], K_pop, K_ref_pia)
    print(f"[Module E DONE] Campbell rho=0 SSIM={mod_e['analytical_campbell']['rho_0']['scores']['ssim_100']:+.3f}", flush=True)

    payload = {
        "schema_version": "lansa_p5c_3d_spatial_reconciled_v1",
        "pre_sealed_spec": str(SPEC_PATH.relative_to(ROOT)),
        "pre_sealed_spec_sha256": _sha256(SPEC_PATH),
        "kirchhoff_max_err": float(max(max_kcl, mod_b["kirchhoff_max_err"])),
        "n_total": N_TOTAL,
        "delay_stats_ms": sp_base["delay_stats_ms"],
        "biophysical_reconciliation_ablation": [
            {"stage": "Uniform P5-B (w=0.35, 2ms delay)", "r_ab": 0.810, "r_gm40": -0.671, "ssim_100": -0.024},
            {"stage": "2D Spatial + Delays (w=0.78)", "r_ab": 0.890, "r_gm40": -0.338, "ssim_100": 0.080},
            {"stage": "3D Spatial + 3D Delays (w=0.78)", "r_ab": 0.861, "r_gm40": -0.088, "ssim_100": 0.139},
            {
                "stage": "3D + Intralaminar PV (P_total, w=1.00)",
                "r_ab": float(mod_a["lfp_summary"]["pia_m0.70"]["r_ab"]["mean"]),
                "r_gm40": float(mod_a["lfp_summary"]["pia_m0.70"]["r_gm40"]["mean"]),
                "ssim_100": float(mod_a["lfp_summary"]["pia_m0.70"]["ssim_100"]["mean"]),
            },
            {
                "stage": "P_indep_only (rho=0 limit)",
                "r_ab": float(mod_a["lfp_diagnostics"]["p_indep_only"]["r_ab"]["mean"]),
                "r_gm40": float(mod_a["lfp_diagnostics"]["p_indep_only"]["r_gm40"]["mean"]),
                "ssim_100": float(mod_a["lfp_diagnostics"]["p_indep_only"]["ssim_100"]["mean"]),
            },
            {
                "stage": "Module E Campbell (rho=0)",
                "r_ab": float(mod_e["analytical_campbell"]["rho_0"]["scores"]["r_ab"]),
                "r_gm40": float(mod_e["analytical_campbell"]["rho_0"]["scores"]["r_gm40"]),
                "ssim_100": float(mod_e["analytical_campbell"]["rho_0"]["scores"]["ssim_100"]),
            },
        ],
        "freqs_hz": FREQS.tolist(),
        "channels_mm": CHANNELS.tolist(),
        "module_a_rate_matched_baseline": mod_a,
        "module_b_angular_probe": mod_b,
        "module_c_celltype_2x2x2": mod_c,
        "module_d_drive_2x2x2": mod_d,
        "module_e_spatial_toy_model": mod_e,
        "runtime_s": round(time.time() - t0, 2),
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_JSON} in {payload['runtime_s']}s")


if __name__ == "__main__":
    main()
