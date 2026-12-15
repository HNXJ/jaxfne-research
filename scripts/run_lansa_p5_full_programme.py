#!/usr/bin/env python3
"""P5-LANSA: 7-Figure Programme (Rate-Matched Macaque+Allen V1, Angular Probe, 2x2x2 Sweeps + Lyapunov, Toy Model).

Pre-sealed specification: docs/programme/SPEC_P5_RATE_MATCHED_ANGULAR_LYAPUNOV_TOY_2026-12-15.md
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

SPEC_PATH = ROOT / "docs" / "programme" / "SPEC_P5_RATE_MATCHED_ANGULAR_LYAPUNOV_TOY_2026-12-15.md"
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
    w_rec_scale: float = 0.78,
    seed: int = 1,
) -> dict[str, Any]:
    """Build Chen 2023 macaque V1 column (N=5,000) with FULL 12x12 Allen V1 connectivity & Campagnola kinetics."""
    rng = np.random.default_rng(int(seed))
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
    prob_matrix = np.zeros((12, 12), dtype=np.float64)
    edge_counts: dict[str, int] = {}

    for pi, b_pre in enumerate(pop_names):
        l_pre, ct_pre = b_pre.split("_")
        s_pre = pop_slices[b_pre]
        idx_pre = np.arange(s_pre.start, s_pre.stop, dtype=np.int32)
        for pj, b_post in enumerate(pop_names):
            l_post, ct_post = b_post.split("_")
            s_post = pop_slices[b_post]
            idx_post = np.arange(s_post.start, s_post.stop, dtype=np.int32)

            p_raw = float(em_probs.get((l_pre, ct_pre, l_post, ct_post), 0.0))
            p_eff = min(0.55, max(0.0, p_raw * scale_allen))
            prob_matrix[pi, pj] = p_eff
            if p_eff <= 0.0:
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

            mat = rng.random((idx_pre.size, idx_post.size)) < p_eff
            if b_pre == b_post:
                np.fill_diagonal(mat, False)
            ii, jj = np.nonzero(mat)
            if ii.size == 0:
                continue
            pre_list.append(idx_pre[ii])
            post_list.append(idx_post[jj])
            w_list.append(np.full(ii.size, w0, dtype=np.float32))
            rec_list.append(np.full(ii.size, rec, dtype=np.int32))
            edge_counts[f"{b_pre}->{b_post}"] = int(ii.size)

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
        "edge_counts": edge_counts,
        "allen_prob_matrix": prob_matrix,
        "receptor_tau_ms": receptor_tau,
        "receptor_reversal_mV": receptor_rev,
        "ext_targets": np.arange(actual_n, dtype=np.int32),
        "ext_weight_nS": 2.0,
    }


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
    delays = np.full(sp["edge_pre"].size, ext_delay_steps, dtype=np.int32)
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
                # Keep SST undriven unless recurrent E leaves SST below 3.5 Hz
                if r_obs < 3.5 and ext_hz[pn] < 800.0:
                    ext_hz[pn] = min(800.0, ext_hz[pn] + 120.0)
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
) -> dict[str, Any]:
    dt_ms = 0.2
    n_steps = int(round(duration_ms / dt_ms))
    bin_steps = int(round(1.0 / dt_ms))
    disc_steps = discard_ms * bin_steps
    ext_delay_steps = int(round(2.0 / dt_ms))
    delays = np.full(sp["edge_pre"].size, ext_delay_steps, dtype=np.int32)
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
    r_gt_list = []
    s12_list = []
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

        # Layer 5-comp currents -> RWS & 12-ch Physical Cable LFP
        i5 = np.asarray(sim["I_5comp_1ms"][discard_ms:], dtype=np.float64).reshape(-1, 3, 50, 5).mean(axis=2)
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

        i4 = _split_5comp_to_4comp(i5, f_tuft_ext=0.80).reshape(i5.shape[0], 12)
        _, S_12_win = e2_cross_spectra(i4, fs=1000.0, nper=1000)
        S_12 = S_12_win.mean(axis=0)[idx_f_proto]  # [150, 12, 12]
        s12_list.append(S_12)

        lfp_scores = {}
        for rmode in ("unipolar", "guide_tube_m0.80", "pia_m0.70", "csd"):
            K_use = _apply_offprobe_ref(K_pop, rmode, K_ref_gt, K_ref_pia)
            P_c = np.zeros((CHANNELS.size, FREQS.size), dtype=np.float64)
            for fi in range(FREQS.size):
                Kf = K_use[:, :, fi, :]
                P_c[:, fi] = np.maximum(np.einsum("mci,ij,mcj->c", Kf, S_12[fi], Kf.conj()).real / float(K_use.shape[0]), 0.0)
            R_c = P_c / np.maximum(np.max(P_c, axis=0, keepdims=True), 1e-30)
            sc = _score_map_with_gm50(P_c)
            sc["ssim_100"] = _ssim_2d(R_c[:, f100], Y100)
            sc["row_max_min"] = float(np.min(np.max(R_c, axis=1)))
            lfp_scores[rmode] = sc
            if rmode == "pia_m0.70":
                r_pia_list.append(R_c)
            elif rmode == "guide_tube_m0.80":
                r_gt_list.append(R_c)

        per_seed.append({"seed": int(s), "rates_hz": rates, "irreg": irreg, "rws": sc_rws, "lfp": lfp_scores})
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
    out = {
        "n_seeds": len(seeds),
        "counts": sp["counts"],
        "rates_hz": rates_agg,
        "irregularity": irreg_agg,
        "rws_summary": rws_agg,
        "lfp_summary": lfp_agg,
        "freqs_sp": f_sp.tolist(),
        "psds_all_mean": {pn: np.mean(v, axis=0).tolist() for pn, v in psd_all_list.items()},
        "rws_sl_map_mean": np.mean(r_rws_list, axis=0).tolist(),
        "lfp_pia_sl_map_mean": np.mean(r_pia_list, axis=0).tolist(),
        "lfp_gt_sl_map_mean": np.mean(r_gt_list, axis=0).tolist(),
    }
    if record_raster_seed0:
        out["raster_seed0"] = raster_seed0
        out["rws_ts_seed0"] = rws_ts_seed0
    if return_s12_mean:
        s12_m = np.mean(s12_list, axis=0)
        out["_s12_mean_complex"] = s12_m
    return out


def _run_twin_ftle(sp: dict[str, Any], ext_hz_by_pop: dict[str, float], seed: int = 1001) -> dict[str, Any]:
    """Paired twin-trajectory Finite-Time Lyapunov Exponent proxy (+2.0 pA on 50 M_E cells for 1 ms at t=1000 ms)."""
    dt_ms = 0.2
    dur_ms = 2500.0
    n_steps = int(round(dur_ms / dt_ms))
    ext_delay_steps = int(round(2.0 / dt_ms))
    delays = np.full(sp["edge_pre"].size, ext_delay_steps, dtype=np.int32)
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


def run_angular_probe_sweep(s12_mean: np.ndarray, *, n_cells: int = 100, r_sheet_mm: float = 0.80, seed: int = 20261215) -> dict[str, Any]:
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
        P_c = np.zeros((CHANNELS.size, FREQS.size), dtype=np.float64)
        for fi in range(FREQS.size):
            Kf = K_pia[:, :, fi, :]
            P_c[:, fi] = np.maximum(np.einsum("mci,ij,mcj->c", Kf, s12_mean[fi], Kf.conj()).real / float(n_cells), 0.0)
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

    def _campbell_s12(rho: float) -> np.ndarray:
        S_12 = np.zeros((FREQS.size, 12, 12), dtype=np.complex128)
        omega = 2.0 * math.pi * (FREQS / 1000.0)  # rad/ms
        for ci, (lay, comp) in enumerate(CHANNEL_ORDER_12):
            if comp in ("AMPA_basal", "AMPA_tuft"):
                n_src = int(sp["counts"][f"{lay}_E"])
                r_src = float(rates_fig2[f"{lay}_E"]["mean"])
                w_eff = 2.0 * 0.50
            elif comp == "GABA_PV":
                n_src = int(sp["counts"][f"{lay}_PV"])
                r_src = float(rates_fig2[f"{lay}_PV"]["mean"])
                w_eff = 5.0 * (8.0 / taus_12[(lay, comp)])
            else:
                n_src = int(sp["counts"][f"{lay}_SST"])
                r_src = float(rates_fig2[f"{lay}_SST"]["mean"])
                w_eff = 5.0 * (8.0 / 15.0)
            tau = taus_12[(lay, comp)]
            h2 = (w_eff * tau) ** 2 / (1.0 + (omega * tau) ** 2)
            coh_factor = 1.0 + max(0, n_src - 1) * float(rho)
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
        sc, R_c = _project_s12(_campbell_s12(rho))
        analytical_rho[f"rho_{rho:g}"] = {"rho": float(rho), "scores": sc, "sl_map": R_c.tolist()}

    # Finite-horizon Monte Carlo Poisson point-process simulations (T in {2, 5, 20, 60} s, dt = 1 ms)
    f_rws_ref = np.fft.rfftfreq(1000, d=0.001)
    idx_f_proto = np.array([int(np.argmin(np.abs(f_rws_ref - fq))) for fq in FREQS], dtype=np.int64)
    mc_horizons = {}
    for T_s in (2, 5, 20, 60):
        n_ms = int(T_s * 1000)
        X = np.zeros((n_ms, 12), dtype=np.float64)
        for ci, (lay, comp) in enumerate(CHANNEL_ORDER_12):
            if comp in ("AMPA_basal", "AMPA_tuft"):
                n_src, r_src, w_eff = int(sp["counts"][f"{lay}_E"]), float(rates_fig2[f"{lay}_E"]["mean"]), 1.0
            elif comp == "GABA_PV":
                n_src, r_src, w_eff = int(sp["counts"][f"{lay}_PV"]), float(rates_fig2[f"{lay}_PV"]["mean"]), 5.0 * (8.0 / taus_12[(lay, comp)])
            else:
                n_src, r_src, w_eff = int(sp["counts"][f"{lay}_SST"]), float(rates_fig2[f"{lay}_SST"]["mean"]), 5.0 * (8.0 / 15.0)
            lam = n_src * r_src * 0.001
            spks = rng.poisson(lam, size=n_ms).astype(np.float64)
            tau = taus_12[(lay, comp)]
            dec = math.exp(-1.0 / tau)
            cur = 0.0
            out_ts = np.empty(n_ms, dtype=np.float64)
            for t in range(n_ms):
                cur = cur * dec + w_eff * spks[t]
                out_ts[t] = cur
            X[:, ci] = out_ts
        _, S_mc_win = e2_cross_spectra(X, fs=1000.0, nper=1000)
        S_mc = S_mc_win.mean(axis=0)[idx_f_proto]
        sc_mc, R_mc = _project_s12(S_mc)
        mc_horizons[f"T_{T_s}s"] = {"T_s": int(T_s), "scores": sc_mc, "sl_map": R_mc.tolist() if T_s == 60 else None}

    return {"coords_sample": coords_sample, "analytical_campbell": analytical_rho, "mc_convergence": mc_horizons}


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

    sp_base = build_macaque_allen_spec(n_total=N_TOTAL, w_rec_scale=0.78, seed=1)
    ext_hz = calibrate_rate_matched_drive(sp_base, n_iters=8)

    if args.smoke:
        res_a = _run_sim_and_metrics(
            sp_base, ext_hz, [1001], K_pop=K_pop, K_ref_gt=K_ref_gt, K_ref_pia=K_ref_pia,
            duration_ms=3000.0, discard_ms=1000, record_raster_seed0=True, return_s12_mean=True,
        )
        ftle0 = _run_twin_ftle(sp_base, ext_hz, seed=1001)
        ang = run_angular_probe_sweep(res_a["_s12_mean_complex"], n_cells=40, seed=20261215)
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
        print(
            f"[SMOKE LFP] pia(-0.70): r_ab={res_a['lfp_summary']['pia_m0.70']['r_ab']['mean']:+.3f}, "
            f"r_gm40={res_a['lfp_summary']['pia_m0.70']['r_gm40']['mean']:+.3f}, "
            f"SSIM={res_a['lfp_summary']['pia_m0.70']['ssim_100']['mean']:+.3f} | "
            f"0deg M={ang['angles']['deg_0']['scores']['M_slope']:+.3f} -> 90deg M={ang['angles']['deg_90']['scores']['M_slope']:+.3f}",
            flush=True,
        )
        print(
            f"[SMOKE TOY] Campbell rho=0 SSIM={toy['analytical_campbell']['rho_0']['scores']['ssim_100']:+.3f}, "
            f"T=60s MC SSIM={toy['mc_convergence']['T_60s']['scores']['ssim_100']:+.3f} | wall={time.time()-t0:.1f}s",
            flush=True,
        )
        return

    # --- FULL RUN ---
    print("[Module A] Rate-matched 5-seed baseline...", flush=True)
    mod_a = _run_sim_and_metrics(
        sp_base, ext_hz, SEEDS_FIG2, K_pop=K_pop, K_ref_gt=K_ref_gt, K_ref_pia=K_ref_pia,
        duration_ms=5000.0, discard_ms=1000, record_raster_seed0=True, return_s12_mean=True,
    )
    s12_mean = mod_a.pop("_s12_mean_complex")
    mod_a["ext_hz_calibrated"] = ext_hz
    mod_a["rate_targets_hz"] = {f"{l}_{c}": float(v) for (l, c), v in em.INDEPENDENT_RATE_TARGETS_HZ.items()}
    mod_a["allen_prob_matrix"] = sp_base["allen_prob_matrix"].tolist()
    mod_a["pop_names"] = sp_base["pop_names"]
    print(f"[Module A DONE] CV_ISI={mod_a['irregularity']['cv_isi']['mean']:.3f}, pia r_ab={mod_a['lfp_summary']['pia_m0.70']['r_ab']['mean']:+.3f}, r_gm40={mod_a['lfp_summary']['pia_m0.70']['r_gm40']['mean']:+.3f}", flush=True)

    print("[Module B] 3D Angular Probe 0..90 deg...", flush=True)
    mod_b = run_angular_probe_sweep(s12_mean, n_cells=60, seed=20261215)
    print(f"[Module B DONE] 0deg SSIM={mod_b['angles']['deg_0']['scores']['ssim_100']:+.3f} -> 90deg SSIM={mod_b['angles']['deg_90']['scores']['ssim_100']:+.3f}", flush=True)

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
        "schema_version": "lansa_p5_seven_figure_programme_v1",
        "pre_sealed_spec": str(SPEC_PATH.relative_to(ROOT)),
        "pre_sealed_spec_sha256": _sha256(SPEC_PATH),
        "kirchhoff_max_err": float(max(max_kcl, mod_b["kirchhoff_max_err"])),
        "n_total": N_TOTAL,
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
