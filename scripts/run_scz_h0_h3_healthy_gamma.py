#!/usr/bin/env python3
"""SCZ-H0 to SCZ-H3: Healthy-Circuit Stimulus-Induced Narrowband Gamma Investigation
in the Qualified 5,000-Neuron LANSA Column (JaxFNE GPU + Finite LSA O1_LSA_excl0.030).

Specification: docs/programme/SPEC_LANSA_SCZ_P0_P3.md Section 5.
Guards:
  1. Never inject 30-90 Hz oscillatory drive to synthesize gamma.
  2. Zero fitting to SCZ or empirical gamma outcomes; preserve negative/null results.
  3. Never touch frozen LANSA v4/v5 manuscripts or manifests/sealed_artifacts.json.

Outputs:
  - results/lansa_scz/scz_h0_h3_healthy_gamma_v1.json
  - results/lansa_scz/fig_scz_h0_h3_healthy_gamma.png
"""
from __future__ import annotations

import argparse
import copy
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
from scipy.signal import lfilter
from scipy.signal.windows import dpss

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import jaxfne  # noqa: E402
import jomission  # noqa: E402
from jomission.laminar import emergence_adex as em  # noqa: E402
from jomission.laminar import endogenous_covariance as ec  # noqa: E402
from run_lansa_p1_unified_circuit_and_ephaptic import _simulate_cached_p1  # noqa: E402
from run_lansa_p5_full_programme import calibrate_rate_matched_drive  # noqa: E402
from run_lansa_p6_exact_spatial_and_ablation import build_p6_spec  # noqa: E402
from run_lansa_p7_mechanistic_dissection import _exact_with_map_metrics  # noqa: E402
from run_lansa_p8_scientific_closure import _lsa_kernel_segment, build_exact_lsa_4490_kernels  # noqa: E402
from run_lansa_realizability_audit_and_spiking_transfer import CHANNELS, FREQS  # noqa: E402
from jomission.laminar import apical_cable_plausibility as acp, source_geometry_factorial as sgf  # noqa: E402

SEEDS = [1001, 1002, 1003]
DURATION_MS = 5000.0
DISCARD_MS = 1000
DT_MS = 0.2
T_CRIT_DF2 = 4.30265  # t_{0.975, df=2}

OUT_JSON = ROOT / "results" / "lansa_scz" / "scz_h0_h3_healthy_gamma_v1.json"
OUT_FIG = ROOT / "results" / "lansa_scz" / "fig_scz_h0_h3_healthy_gamma.png"

FREQS_FINE = np.arange(2.0, 142.0, 2.0, dtype=np.float64)  # 2 Hz resolution (2x oversampled vs 4 Hz multitaper BW)


def _build_lsa_kernels_for_freqs(
    x_pos: np.ndarray,
    y_pos: np.ndarray,
    z_pos: np.ndarray,
    sp: dict[str, Any],
    freqs_hz: np.ndarray,
    *,
    rho_excl_mm: float = 0.030,
    n_tpl: int = 100,
    seed: int = 20261215,
) -> tuple[np.ndarray, float]:
    """Build exact frequency-dependent 3D Kirchhoff Rall cable finite LSA kernels [N_E, 21, F, 4]."""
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
    n_e = int(sum(x.size for x in e_idx_list))
    z_all = np.concatenate([CHANNELS, [-0.80, -0.70]])
    K_pia = np.zeros((n_e, CHANNELS.size, freqs_hz.size, 4), dtype=np.complex64)
    max_kcl = 0.0
    offset = 0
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
            im_tpl = np.zeros((n_tpl, 32, freqs_hz.size), dtype=np.complex128)
            ds_tpl = np.zeros(n_tpl, dtype=np.float64)
            for ti in range(n_tpl):
                len_use = min(float(lengths[ti]), 0.45) if lay == "S" else float(lengths[ti])
                ds_tpl[ti] = len_use / 32.0
                sol = acp.solve_finite_rall_cable_return(
                    length_mm=len_use, diam_um=float(diams[ti]), rm_kohm_cm2=20.0,
                    ra_ohm_cm=150.0, cm_uf_cm2=1.0, freqs_hz=freqs_hz, x_syn_frac=float(x_syns[ti]),
                    soma_diam_um=float(soma_ums[lay]), n_seg=32,
                )
                max_kcl = max(max_kcl, float(sol["kirchhoff_err"]))
                x_mm_tpl[ti] = sol["x_mm"]
                im_tpl[ti] = sol["im_xf"]
            z_seg = z_l[:, None] - x_mm_tpl[tpl_idx]
            K_vc = _lsa_kernel_segment(z_all, z_seg, ds_tpl[tpl_idx], rho_eff, sigma_s_m=0.30)
            K_cf = np.einsum("ncs,nsf->ncf", K_vc, im_tpl[tpl_idx])
            K_pia[offset : offset + n_l, :, :, ri] = (K_cf[:, :-2, :] - K_cf[:, -1:, :]).astype(np.complex64)
        offset += n_l
    if max_kcl >= 1e-12:
        raise RuntimeError(f"Kirchhoff violated: max_kcl={max_kcl}")
    return K_pia, max_kcl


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


def _fit_aperiodic_and_peak(freqs: np.ndarray, psd: np.ndarray) -> dict[str, Any]:
    """Fit 1/f^chi on anchor bands ([4..25] U [95..140] Hz) and quantify [30..90 Hz] peak."""
    anchor = ((freqs >= 4.0) & (freqs <= 25.0)) | ((freqs >= 95.0) & (freqs <= 140.0))
    log_f = np.log10(freqs[anchor])
    log_p = np.log10(np.maximum(psd[anchor], 1e-30))
    slope, intercept = np.polyfit(log_f, log_p, 1)
    aper_psd = 10.0 ** (intercept + slope * np.log10(freqs))
    resid_db = 10.0 * np.log10(np.maximum(psd, 1e-30) / np.maximum(aper_psd, 1e-30))

    gamma_mask = (freqs >= 30.0) & (freqs <= 90.0)
    g_freqs = freqs[gamma_mask]
    g_resid = resid_db[gamma_mask]
    pk_idx = int(np.argmax(g_resid))
    pk_db = float(g_resid[pk_idx])
    pk_hz = float(g_freqs[pk_idx])

    # Estimate FWHM around peak above half-maximum baseline in dB
    half_val = max(0.5 * pk_db, 0.5)
    above = g_resid >= half_val
    # Contiguous run containing pk_idx
    lo = pk_idx
    while lo > 0 and above[lo - 1]:
        lo -= 1
    hi = pk_idx
    while hi < len(g_freqs) - 1 and above[hi + 1]:
        hi += 1
    fwhm_hz = float(g_freqs[hi] - g_freqs[lo] + 2.0) if pk_db > 0.5 else float(2.0 * len(g_freqs))
    band_power_raw = float(np.mean(psd[gamma_mask]))
    band_power_resid_db = float(np.mean(g_resid))
    return {
        "chi_exponent": float(-slope),
        "offset_log10": float(intercept),
        "peak_db": pk_db,
        "peak_hz": pk_hz,
        "fwhm_hz": fwhm_hz,
        "gamma_mean_raw": band_power_raw,
        "gamma_mean_resid_db": band_power_resid_db,
        "is_narrowband_3db_fwhm25": bool(pk_db >= 3.0 and fwhm_hz <= 25.0),
        "resid_db_curve": resid_db,
    }


def _compute_fine_lfp_decomposition(
    i5_all: np.ndarray,
    K_lsa_fine: np.ndarray,
    n_e_layers: tuple[int, int, int],
    idx_f_fine: np.ndarray,
    *,
    rng_shuffle: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Compute fine [21 x 139] P_self, P_cross, P_exact (optionally circular-shifted across cells)."""
    x_cells = i5_all[:, :, [0, 1, 3, 4]]  # [T, N_E, 4]
    if rng_shuffle is not None:
        x_cells = x_cells.copy()
        T_len, N_E, _ = x_cells.shape
        shifts = rng_shuffle.integers(250, T_len - 250, size=N_E)
        for ni in range(N_E):
            x_cells[:, ni, :] = np.roll(x_cells[:, ni, :], int(shifts[ni]), axis=0)

    T, N_E, _ = x_cells.shape
    C, F = K_lsa_fine.shape[1], K_lsa_fine.shape[2]
    tapers = dpss(1000, 2.0, Kmax=3)
    n_win = T // 1000
    n_real = float(n_win * tapers.shape[0])

    P_self = np.zeros((C, F), dtype=np.float64)
    P_exact = np.zeros((C, F), dtype=np.float64)
    P_comp = np.zeros((C, F, 4), dtype=np.float64)
    for wi in range(n_win):
        seg = x_cells[wi * 1000 : (wi + 1) * 1000]
        seg_c = seg - seg.mean(axis=0, keepdims=True)
        for ki in range(tapers.shape[0]):
            Q = np.fft.rfft(tapers[ki, :, None, None] * seg_c, axis=0)[idx_f_fine].transpose(1, 0, 2)
            a_i = np.einsum("ncfr,nfr->ncf", K_lsa_fine, Q)
            P_self += np.sum(a_i.real ** 2 + a_i.imag ** 2, axis=0)
            phi_tot = np.sum(a_i, axis=0)
            P_exact += phi_tot.real ** 2 + phi_tot.imag ** 2
            phi_comp = np.einsum("ncfr,nfr->cfr", K_lsa_fine, Q)
            P_comp += phi_comp.real ** 2 + phi_comp.imag ** 2

    P_self /= n_real
    P_exact /= n_real
    P_comp /= n_real
    P_cross = P_exact - P_self

    # Layer probe slices: S channels z in [-0.6..-0.2], M [-0.1..+0.2], D [+0.3..+0.8]
    ch_s = (CHANNELS >= -0.55) & (CHANNELS <= -0.15)
    ch_m = (CHANNELS > -0.15) & (CHANNELS <= 0.25)
    ch_d = CHANNELS > 0.25
    f_gam = (FREQS_FINE >= 30.0) & (FREQS_FINE <= 90.0)
    f_ab = (FREQS_FINE >= 10.0) & (FREQS_FINE <= 30.0)

    p_sup = np.mean(P_exact[ch_s], axis=0)
    p_mid = np.mean(P_exact[ch_m], axis=0)
    p_deep = np.mean(P_exact[ch_d], axis=0)

    fit_sup = _fit_aperiodic_and_peak(FREQS_FINE, p_sup)
    fit_mid = _fit_aperiodic_and_peak(FREQS_FINE, p_mid)
    fit_deep = _fit_aperiodic_and_peak(FREQS_FINE, p_deep)

    p_sup_self = float(np.mean(P_self[ch_s][:, f_gam]))
    p_sup_cross = float(np.mean(P_cross[ch_s][:, f_gam]))
    p_sup_raw = float(np.mean(P_exact[ch_s][:, f_gam]))
    p_deep_raw = float(np.mean(P_exact[ch_d][:, f_gam]))
    p_sup_tot = max(p_sup_raw, 1e-30)

    comp_means = [float(np.mean(P_comp[ch_s][:, f_gam, ri])) for ri in range(4)]
    sup_gamma_components = {
        "AMPA_local": comp_means[0],
        "AMPA_S2D": comp_means[1],
        "PV": comp_means[2],
        "SST_VIP": comp_means[3],
        "cross_component": float(p_sup_raw - sum(comp_means)),
    }
    if abs(sum(sup_gamma_components.values()) - p_sup_raw) / max(p_sup_raw, 1e-12) >= 1e-8:
        raise RuntimeError("Superficial gamma component decomposition failed conservation check")

    return {
        "P_exact": P_exact,
        "P_self": P_self,
        "P_cross": P_cross,
        "p_sup": p_sup,
        "p_mid": p_mid,
        "p_deep": p_deep,
        "fit_sup": fit_sup,
        "fit_mid": fit_mid,
        "fit_deep": fit_deep,
        "sup_gamma_self": p_sup_self,
        "sup_gamma_cross": p_sup_cross,
        "sup_f_cross_gamma": float(p_sup_cross / p_sup_tot),
        "deep_gamma_raw": p_deep_raw,
        "sup_deep_gamma_ratio": float(p_sup_raw / max(p_deep_raw, 1e-30)),
        "sup_gamma_components": sup_gamma_components,
        "sup_ab_mean": float(np.mean(P_exact[ch_s][:, f_ab])),
        "deep_ab_mean": float(np.mean(P_exact[ch_d][:, f_ab])),
    }


def _compute_epv_lag_and_coherence(sp_eval: np.ndarray, pop_slices: dict[str, slice], dt_ms: float) -> dict[str, float]:
    """Compute E-PV gamma-band coherence and cross-correlation peak lag in S and M layers."""
    bin_steps = int(round(1.0 / dt_ms))
    n_ms = sp_eval.shape[0] // bin_steps
    sp_1ms = sp_eval[: n_ms * bin_steps].reshape(n_ms, bin_steps, sp_eval.shape[1]).sum(axis=1)

    out: dict[str, float] = {}
    freqs = np.fft.rfftfreq(n_ms, d=0.001)
    g_mask = (freqs >= 30.0) & (freqs <= 90.0)

    for lay in ("S", "M"):
        sl_e = pop_slices[f"{lay}_E"]
        sl_p = pop_slices[f"{lay}_PV"]
        r_e = 1000.0 * sp_1ms[:, sl_e].mean(axis=1)
        r_p = 1000.0 * sp_1ms[:, sl_p].mean(axis=1)
        r_ec = r_e - r_e.mean()
        r_pc = r_p - r_p.mean()
        # Cross-correlation for lags [-15..+15 ms]; positive lag means PV follows E
        lags = np.arange(-15, 16)
        norm = max(float(np.linalg.norm(r_ec) * np.linalg.norm(r_pc)), 1e-12)
        xc = np.array([np.dot(np.roll(r_ec, int(lg))[15:-15], r_pc[15:-15]) / norm for lg in lags], dtype=np.float64)
        pk = int(np.argmax(xc))
        out[f"{lay}_epv_xcorr_lag_ms"] = float(lags[pk])
        out[f"{lay}_epv_xcorr_peak"] = float(xc[pk])

        # Multitaper gamma coherence over 1000ms windows
        tapers = dpss(1000, 2.0, Kmax=3)
        n_win = n_ms // 1000
        s_ee = np.zeros(freqs.size // (n_ms // 1000) + 1)
        f_w = np.fft.rfftfreq(1000, d=0.001)
        gw = (f_w >= 30.0) & (f_w <= 90.0)
        se = np.zeros(f_w.size, dtype=np.float64)
        sp_ = np.zeros(f_w.size, dtype=np.float64)
        sep = np.zeros(f_w.size, dtype=np.complex128)
        for wi in range(n_win):
            es = r_ec[wi * 1000 : (wi + 1) * 1000]
            ps = r_pc[wi * 1000 : (wi + 1) * 1000]
            for ki in range(tapers.shape[0]):
                fe = np.fft.rfft(tapers[ki] * es)
                fp = np.fft.rfft(tapers[ki] * ps)
                se += (fe.real ** 2 + fe.imag ** 2)
                sp_ += (fp.real ** 2 + fp.imag ** 2)
                sep += fe * np.conj(fp)
        coh = (sep.real ** 2 + sep.imag ** 2) / np.maximum(se * sp_, 1e-30)
        out[f"{lay}_epv_gamma_coherence"] = float(np.mean(coh[gw]))
    return out


def _make_nonoscillatory_stim(
    sp: dict[str, Any],
    kind: str,
    seed: int,
    n_ms: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Construct visual pathway stimulus (M_E, S_E, M_PV) and audit zero gamma peak in input."""
    stim = np.zeros((n_ms, sp["n_total"]), dtype=np.float32)
    rng = np.random.default_rng(88000 + 31 * int(seed))

    # Visual current envelope u_m(t) into M_E (primary), scaled to S_E (0.55x) & M_PV (0.35x)
    u_trace = np.zeros(n_ms, dtype=np.float64)
    if kind == "H1_Poisson_Shot_Indep":
        k_decay = math.exp(-1.0 / 5.0)
        raw_m_eval: np.ndarray | None = None
        for pop_name, pop_scale in (("M_E", 1.00), ("S_E", 0.55), ("M_PV", 0.35)):
            sl = sp["pop_slices"][pop_name]
            n_pop = sl.stop - sl.start
            spikes_mat = rng.poisson(0.25, size=(n_ms, n_pop)).astype(np.float64)
            raw_mat = lfilter([1.0], [1.0, -k_decay], spikes_mat, axis=0)
            norm_scale = 65.0 / max(float(np.mean(raw_mat[DISCARD_MS:])), 1e-9)
            stim[DISCARD_MS:, sl] = (pop_scale * norm_scale * raw_mat[DISCARD_MS:]).astype(np.float32)
            if pop_name == "M_E":
                raw_m_eval = (norm_scale * raw_mat[DISCARD_MS:]).astype(np.float64)
        assert raw_m_eval is not None
        tapers = dpss(1000, 2.0, Kmax=3)
        f_w = np.fft.rfftfreq(1000, d=0.001)
        idx_f = np.array([int(np.argmin(np.abs(f_w - fq))) for fq in FREQS_FINE], dtype=np.int64)
        raw_sub = raw_m_eval[:, : min(64, raw_m_eval.shape[1])]
        pop_mean_tr = np.mean(raw_m_eval, axis=1)
        p_in_single = np.zeros(FREQS_FINE.size, dtype=np.float64)
        p_in_pop = np.zeros(FREQS_FINE.size, dtype=np.float64)
        n_win = raw_m_eval.shape[0] // 1000
        for wi in range(n_win):
            seg_s = raw_sub[wi * 1000 : (wi + 1) * 1000]
            seg_s = seg_s - seg_s.mean(axis=0, keepdims=True)
            seg_p = pop_mean_tr[wi * 1000 : (wi + 1) * 1000]
            seg_p = seg_p - seg_p.mean()
            for ki in range(tapers.shape[0]):
                sp_s = np.fft.rfft(tapers[ki, :, None] * seg_s, axis=0)[idx_f]
                p_in_single += np.mean(sp_s.real ** 2 + sp_s.imag ** 2, axis=1)
                sp_p = np.fft.rfft(tapers[ki] * seg_p)[idx_f]
                p_in_pop += sp_p.real ** 2 + sp_p.imag ** 2
        p_in_single /= float(n_win * tapers.shape[0])
        p_in_pop /= float(n_win * tapers.shape[0])
        audit = {
            "input_mean_pA": float(np.mean(raw_m_eval)),
            "input_std_pA": float(np.mean(np.std(raw_m_eval, axis=0))),
            "input_pop_mean_std_pA": float(np.std(pop_mean_tr)),
            "input_gamma_peak_db": float(_fit_aperiodic_and_peak(FREQS_FINE, p_in_single)["peak_db"]),
            "input_pop_mean_gamma_peak_db": float(_fit_aperiodic_and_peak(FREQS_FINE, p_in_pop)["peak_db"]),
        }
        return stim, audit

    if kind == "H0_Spontaneous":
        pass
    elif kind == "H1_DC_Step":
        # Pure constant tonic step during eval [1000..5000 ms] -> strictly zero energy for f > 0
        u_trace[DISCARD_MS:] = 65.0
    elif kind == "H1_Poisson_Shot":
        # Broadband shared filtered Poisson pulse train (tau=5ms exp kernel; zero periodic peak)
        spikes_u = rng.poisson(0.25, size=n_ms).astype(np.float64)
        k_decay = math.exp(-1.0 / 5.0)
        raw = lfilter([1.0], [1.0, -k_decay], spikes_u)
        raw = raw * (65.0 / max(float(np.mean(raw[DISCARD_MS:])), 1e-9))
        u_trace[DISCARD_MS:] = raw[DISCARD_MS:]
    elif kind == "H1_SlowEnv_1Hz":
        # Very slow 1 Hz smooth visual stimulus onset/offset envelope -> energy below 4 Hz
        t_eval = np.arange(n_ms - DISCARD_MS, dtype=np.float64) / 1000.0
        u_trace[DISCARD_MS:] = 65.0 * (1.0 + 0.65 * np.sin(2.0 * math.pi * 1.0 * t_eval))
    else:
        raise ValueError(f"Unknown stim kind: {kind!r}")

    if np.any(u_trace != 0.0):
        stim[:, sp["pop_slices"]["M_E"]] = (1.00 * u_trace)[:, None].astype(np.float32)
        stim[:, sp["pop_slices"]["S_E"]] = (0.55 * u_trace)[:, None].astype(np.float32)
        stim[:, sp["pop_slices"]["M_PV"]] = (0.35 * u_trace)[:, None].astype(np.float32)

    # Audit input spectrum for absence of narrowband [30..90 Hz] peak
    u_eval = u_trace[DISCARD_MS:]
    if np.std(u_eval) < 1e-9:
        audit = {"input_mean_pA": float(np.mean(u_eval)), "input_std_pA": 0.0, "input_gamma_peak_db": 0.0}
    else:
        tapers = dpss(1000, 2.0, Kmax=3)
        f_w = np.fft.rfftfreq(1000, d=0.001)
        idx_f = np.array([int(np.argmin(np.abs(f_w - fq))) for fq in FREQS_FINE], dtype=np.int64)
        p_in = np.zeros(FREQS_FINE.size, dtype=np.float64)
        n_win = u_eval.size // 1000
        for wi in range(n_win):
            seg = u_eval[wi * 1000 : (wi + 1) * 1000]
            seg = seg - seg.mean()
            for ki in range(tapers.shape[0]):
                sp_u = np.fft.rfft(tapers[ki] * seg)[idx_f]
                p_in += sp_u.real ** 2 + sp_u.imag ** 2
        p_in /= float(n_win * tapers.shape[0])
        pk_in = _fit_aperiodic_and_peak(FREQS_FINE, p_in)["peak_db"]
        audit = {
            "input_mean_pA": float(np.mean(u_eval)),
            "input_std_pA": float(np.std(u_eval)),
            "input_pop_mean_std_pA": float(np.std(u_eval)),
            "input_gamma_peak_db": float(pk_in),
        }
    return stim, audit


def _run_sim(
    sp: dict[str, Any],
    ext_hz: dict[str, float],
    all_e_idx: np.ndarray,
    seed: int,
    stim_1ms_pA: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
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

    sim = _simulate_cached_p1(
        sp["params"], n_steps=n_steps, dt_ms=DT_MS, edge_pre=sp["edge_pre"], edge_post=sp["edge_post"],
        edge_weight_nS=sp["edge_weight_nS"], edge_receptor=sp["edge_receptor"], edge_delay_steps=delays,
        receptor_reversal_mV=sp["receptor_reversal_mV"], receptor_tau_ms=tuple(sp["receptor_tau_ms"]),
        I_ext_pA=np.zeros(sp["n_total"], dtype=np.float32), ext_targets=sp["ext_targets"],
        ext_lambda=lv, ext_weight_nS=float(sp["ext_weight_nS"]), ext_delay_steps=ext_delay_steps,
        key=jax.random.PRNGKey(71000 + int(seed)), sample_e_idx=all_e_idx,
        R_eph=eph["R_eph"], C_eph=eph["C_eph"], e_op=eph["e_op"], alpha_eph=1.0,
        q_replay=None, record_q=False, e_layer_masks=em_masks,
        I_stim_1ms_pA=stim_1ms_pA.astype(np.float32),
    )
    sp_eval = np.asarray(sim["spikes"][disc_steps:], dtype=np.float64)
    eval_s = sp_eval.shape[0] * (DT_MS / 1000.0)
    rates = {pn: float(np.sum(sp_eval[:, sl]) / ((sl.stop - sl.start) * eval_s)) for pn, sl in sp["pop_slices"].items()}
    i5_all = np.asarray(sim["I_5comp_1ms"][DISCARD_MS:], dtype=np.float64)
    return i5_all, sp_eval, rates


def _perturb_spec(sp_base: dict[str, Any], variant: str) -> dict[str, Any]:
    """Create H3 healthy circuit perturbations on superficial PV/SST synapses or PV kinetics."""
    sp = copy.deepcopy(sp_base)
    base_var = variant.removesuffix("_RateMatched")
    if base_var == "H3_Healthy":
        return sp
    w = sp["edge_weight_nS"].copy()
    pre = sp["edge_pre"]
    post = sp["edge_post"]
    s_pv = sp["pop_slices"]["S_PV"]
    s_sst = sp["pop_slices"]["S_SST"]
    in_s_pv_pre = (pre >= s_pv.start) & (pre < s_pv.stop)
    in_s_pv_post = (post >= s_pv.start) & (post < s_pv.stop)
    in_s_sst_pre = (pre >= s_sst.start) & (pre < s_sst.stop)

    if base_var == "H3_Red_S_PV_50":
        w[in_s_pv_pre | in_s_pv_post] *= 0.50
    elif base_var == "H3_Red_S_SST_50":
        w[in_s_sst_pre] *= 0.50
    elif base_var == "H3_Red_S_PV_SST_50":
        w[in_s_pv_pre | in_s_pv_post | in_s_sst_pre] *= 0.50
    elif base_var == "H3_PV_Tau_8ms":
        # Slow superficial/middle PV synapse tau (rec index 1: 4.0 -> 8.0 ms)
        taus = list(sp["receptor_tau_ms"])
        taus[1] = 8.0
        sp["receptor_tau_ms"] = tuple(taus)
    else:
        raise ValueError(f"Unknown H3 variant: {variant!r}")
    sp["edge_weight_nS"] = w
    return sp


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Run 1-seed smoke verification")
    parser.add_argument("--allow-cpu", action="store_true", help="Allow CPU backend explicitly")
    args = parser.parse_args()

    jomission_path = pathlib.Path(jomission.__file__).resolve()
    if not jomission_path.is_relative_to(ROOT):
        raise RuntimeError(f"Provenance error: jomission imported from {jomission_path}, expected under {ROOT}")
    import hashlib
    expected_jf = str(json.loads((ROOT / "manifests" / "current_state.json").read_text())["jaxfne_version"])
    if str(jaxfne.__version__) != expected_jf:
        raise RuntimeError(f"Provenance error: expected jaxfne=={expected_jf}, got {jaxfne.__version__}")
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
        raise RuntimeError(f"GPU required for 3-seed SCZ run unless --allow-cpu passed (got backend={backend!r})")

    t0 = time.perf_counter()
    seeds = [SEEDS[0]] if args.smoke else list(SEEDS)
    print(
        f"[SCZ-H0-H3] Starting ({'SMOKE 1-seed' if args.smoke else 'FULL 3-seed'}) | "
        f"jax backend={backend} | jaxfne={jaxfne.__version__} | jomission={jomission_path}",
        flush=True,
    )

    print("[SCZ-H0-H3] Calibrating rate-matched drive (5,000 neurons)...", flush=True)
    sp_base, x_pos, y_pos, z_pos = build_p6_spec(sigma_xy_mm=0.20, intralaminar_pv=True, delay_mode="3d", seed=1)
    ext_base = calibrate_rate_matched_drive(sp_base, n_iters=8)
    n_e_layers = (int(sp_base["counts"]["S_E"]), int(sp_base["counts"]["M_E"]), int(sp_base["counts"]["D_E"]))
    print("[SCZ-H0-H3] Building exact frequency-dependent O1_LSA_excl0.030 kernels...", flush=True)

    # Build finite LSA O1_LSA_excl0.030 kernels on both PROTO FREQS and 2 Hz FREQS_FINE
    f_w = np.fft.rfftfreq(1000, d=0.001)
    idx_f_proto = np.array([int(np.argmin(np.abs(f_w - fq))) for fq in FREQS], dtype=np.int64)
    idx_f_fine = np.array([int(np.argmin(np.abs(f_w - fq))) for fq in FREQS_FINE], dtype=np.int64)

    all_e_idx, K_lsa_proto, _, kcl_p = build_exact_lsa_4490_kernels(x_pos, y_pos, z_pos, sp_base, rho_excl_mm=0.030)
    K_lsa_fine, kcl_fine = _build_lsa_kernels_for_freqs(x_pos, y_pos, z_pos, sp_base, FREQS_FINE, rho_excl_mm=0.030)
    print(f"[SCZ-H0-H3] K_lsa_030 built (kcl_proto={kcl_p:.2e}, kcl_fine={kcl_fine:.2e})", flush=True)

    n_ms_tot = int(round(DURATION_MS))

    def _eval_arm(
        name: str,
        sp_arm: dict[str, Any],
        ext_arm: dict[str, float],
        stim_kind: str,
        *,
        run_circ_shift: bool = False,
    ) -> dict[str, Any]:
        seed_rows = []
        p_sup_curves = []
        resid_sup_curves = []
        for si, s in enumerate(seeds):
            stim, audit_in = _make_nonoscillatory_stim(sp_arm, stim_kind, s, n_ms_tot)
            i5, sp_eval, rates = _run_sim(sp_arm, ext_arm, all_e_idx, s, stim)
            rex = _exact_with_map_metrics(i5, K_lsa_proto, n_e_layers, idx_f_proto)
            fine = _compute_fine_lfp_decomposition(i5, K_lsa_fine, n_e_layers, idx_f_fine)
            epv = _compute_epv_lag_and_coherence(sp_eval, sp_arm["pop_slices"], DT_MS)

            circ_res = None
            if run_circ_shift:
                fine_sh = _compute_fine_lfp_decomposition(
                    i5, K_lsa_fine, n_e_layers, idx_f_fine, rng_shuffle=np.random.default_rng(5500 + s)
                )
                circ_res = {
                    "sup_gamma_peak_db": fine_sh["fit_sup"]["peak_db"],
                    "sup_gamma_raw": fine_sh["fit_sup"]["gamma_mean_raw"],
                    "sup_f_cross_gamma": fine_sh["sup_f_cross_gamma"],
                }

            p_sup_curves.append(fine["p_sup"])
            resid_sup_curves.append(fine["fit_sup"]["resid_db_curve"])
            seed_rows.append({
                "seed": s,
                "input_audit": audit_in,
                "rates_hz": {k: rates[k] for k in ("S_E", "S_PV", "S_SST", "M_E", "M_PV", "D_E", "D_PV")},
                "ssim_100": float(rex["scores_exact"]["ssim_100"]),
                "r_ab": float(rex["scores_exact"]["r_ab"]),
                "r_gm40": float(rex["scores_exact"]["r_gm40"]),
                "sup_gamma_peak_db": fine["fit_sup"]["peak_db"],
                "sup_gamma_peak_hz": fine["fit_sup"]["peak_hz"],
                "sup_gamma_fwhm_hz": fine["fit_sup"]["fwhm_hz"],
                "sup_gamma_narrowband": fine["fit_sup"]["is_narrowband_3db_fwhm25"],
                "sup_gamma_raw": fine["fit_sup"]["gamma_mean_raw"],
                "sup_gamma_self": fine["sup_gamma_self"],
                "sup_gamma_cross": fine["sup_gamma_cross"],
                "sup_f_cross_gamma": fine["sup_f_cross_gamma"],
                "deep_gamma_raw": fine["deep_gamma_raw"],
                "sup_deep_gamma_ratio": fine["sup_deep_gamma_ratio"],
                "sup_gamma_components": fine["sup_gamma_components"],
                "sup_chi_aper": fine["fit_sup"]["chi_exponent"],
                "mid_gamma_peak_db": fine["fit_mid"]["peak_db"],
                "mid_gamma_peak_hz": fine["fit_mid"]["peak_hz"],
                "deep_ab_mean": fine["deep_ab_mean"],
                "S_epv_xcorr_lag_ms": epv["S_epv_xcorr_lag_ms"],
                "S_epv_gamma_coh": epv["S_epv_gamma_coherence"],
                "M_epv_xcorr_lag_ms": epv["M_epv_xcorr_lag_ms"],
                "M_epv_gamma_coh": epv["M_epv_gamma_coherence"],
                "circular_shift_control": circ_res,
            })
            print(
                f"  [{name} s{s}] S_E={rates['S_E']:.2f} M_E={rates['M_E']:.2f} S_PV={rates['S_PV']:.2f} | "
                f"sup_pk={fine['fit_sup']['peak_db']:.2f}dB@{fine['fit_sup']['peak_hz']:.0f}Hz "
                f"S/D_gm={fine['sup_deep_gamma_ratio']:.3f} r_gm40={rex['scores_exact']['r_gm40']:.3f} "
                f"f_cross={fine['sup_f_cross_gamma']:.3f} ssim={rex['scores_exact']['ssim_100']:.3f}",
                flush=True,
            )

        agg_keys = (
            "ssim_100", "r_ab", "r_gm40", "sup_gamma_peak_db", "sup_gamma_peak_hz", "sup_gamma_fwhm_hz",
            "sup_gamma_raw", "sup_gamma_self", "sup_gamma_cross", "sup_f_cross_gamma",
            "deep_gamma_raw", "sup_deep_gamma_ratio", "sup_chi_aper",
            "mid_gamma_peak_db", "deep_ab_mean", "S_epv_xcorr_lag_ms", "S_epv_gamma_coh", "M_epv_gamma_coh",
        )
        summary: dict[str, Any] = {k: {"mean": _mean_sem([r[k] for r in seed_rows])[0], "sem": _mean_sem([r[k] for r in seed_rows])[1]} for k in agg_keys}
        comp_names = ("AMPA_local", "AMPA_S2D", "PV", "SST_VIP", "cross_component")
        summary["sup_gamma_components"] = {
            cn: {
                "mean": _mean_sem([r["sup_gamma_components"][cn] for r in seed_rows])[0],
                "sem": _mean_sem([r["sup_gamma_components"][cn] for r in seed_rows])[1],
            }
            for cn in comp_names
        }
        summary["rates_mean_hz"] = {pn: float(np.mean([r["rates_hz"][pn] for r in seed_rows])) for pn in seed_rows[0]["rates_hz"]}
        summary["input_audit"] = seed_rows[0]["input_audit"]
        summary["narrowband_count"] = sum(1 for r in seed_rows if r["sup_gamma_narrowband"])
        summary["_seed_rows"] = seed_rows
        summary["_p_sup_mean"] = np.mean(np.stack(p_sup_curves, axis=0), axis=0).tolist()
        summary["_resid_db_mean"] = np.mean(np.stack(resid_sup_curves, axis=0), axis=0).tolist()
        if run_circ_shift:
            summary["circular_shift_mean"] = {
                "sup_gamma_peak_db": float(np.mean([r["circular_shift_control"]["sup_gamma_peak_db"] for r in seed_rows])),
                "sup_gamma_raw": float(np.mean([r["circular_shift_control"]["sup_gamma_raw"] for r in seed_rows])),
                "sup_f_cross_gamma": float(np.mean([r["circular_shift_control"]["sup_f_cross_gamma"] for r in seed_rows])),
            }
        return summary

    # Stage H0 + H1 + H2
    print("[SCZ-H0..H2] Running spontaneous & nonoscillatory drives...", flush=True)
    h0 = _eval_arm("H0_Spontaneous", sp_base, ext_base, "H0_Spontaneous", run_circ_shift=True)
    h1_dc = _eval_arm("H1_DC_Step", sp_base, ext_base, "H1_DC_Step", run_circ_shift=True)
    h1_pois = _eval_arm("H1_Poisson_Shot", sp_base, ext_base, "H1_Poisson_Shot", run_circ_shift=True)
    h1_pois_indep = _eval_arm("H1_Poisson_Shot_Indep", sp_base, ext_base, "H1_Poisson_Shot_Indep", run_circ_shift=True)
    h1_slow = _eval_arm("H1_SlowEnv_1Hz", sp_base, ext_base, "H1_SlowEnv_1Hz", run_circ_shift=False)

    # Matched-rate Poisson background control matching mean E rate boost of H1_DC_Step
    # Increase uniform ext_hz proportionally across S_E, M_E, M_PV to match DC rate without M/S step
    ext_matched = copy.deepcopy(ext_base)
    ratio_s = max(h1_dc["rates_mean_hz"]["S_E"] / max(h0["rates_mean_hz"]["S_E"], 0.1), 1.0)
    ratio_m = max(h1_dc["rates_mean_hz"]["M_E"] / max(h0["rates_mean_hz"]["M_E"], 0.1), 1.0)
    ext_matched["M_E"] *= (1.0 + 0.35 * (ratio_m - 1.0))
    ext_matched["S_E"] *= (1.0 + 0.35 * (ratio_s - 1.0))
    ext_matched["M_PV"] *= (1.0 + 0.25 * (ratio_m - 1.0))
    h1_matched = _eval_arm("H1_MatchedRate_Bg", sp_base, ext_matched, "H0_Spontaneous", run_circ_shift=True)

    contrast_metrics = (
        "sup_gamma_raw", "sup_gamma_peak_db", "sup_gamma_self", "sup_gamma_cross",
        "sup_f_cross_gamma", "sup_deep_gamma_ratio", "r_gm40", "S_epv_gamma_coh", "ssim_100",
    )
    stim_arms = {
        "H0_Spontaneous": h0,
        "H1_DC_Step": h1_dc,
        "H1_Poisson_Shot": h1_pois,
        "H1_Poisson_Shot_Indep": h1_pois_indep,
        "H1_SlowEnv_1Hz": h1_slow,
        "H1_MatchedRate_Bg": h1_matched,
    }
    for aname, ares in stim_arms.items():
        if aname == "H0_Spontaneous":
            continue
        ares["contrast_vs_h0"] = {
            k: _paired_ci([r[k] for r in ares["_seed_rows"]], [r[k] for r in h0["_seed_rows"]])
            for k in contrast_metrics
        }

    contrast_shared_vs_indep = {
        k: _paired_ci([r[k] for r in h1_pois["_seed_rows"]], [r[k] for r in h1_pois_indep["_seed_rows"]])
        for k in contrast_metrics
    }
    h1_pois_indep["contrast_vs_shared"] = contrast_shared_vs_indep

    # Stage H3: Circuit perturbations (spontaneous & H1_DC_Step); reuse h0/h1_dc as H3_Healthy
    print("[SCZ-H3] Running superficial PV/SST, RateMatched, & tau perturbations...", flush=True)
    h3_variants = [
        "H3_Healthy",
        "H3_Red_S_PV_50",
        "H3_Red_S_PV_50_RateMatched",
        "H3_Red_S_SST_50",
        "H3_Red_S_SST_50_RateMatched",
        "H3_Red_S_PV_SST_50",
        "H3_PV_Tau_8ms",
    ]
    h3_res: dict[str, Any] = {}
    for vname in h3_variants:
        if vname == "H3_Healthy":
            h3_res[vname] = {"spontaneous": copy.deepcopy(h0), "stim_dc": copy.deepcopy(h1_dc)}
            continue
        sp_v = _perturb_spec(sp_base, vname)
        if vname.endswith("_RateMatched"):
            print(f"  [SCZ-H3] Calibrating rate-matched drive for {vname} (n_iters=6)...", flush=True)
            ext_v = calibrate_rate_matched_drive(sp_v, n_iters=6)
        else:
            ext_v = ext_base
        r_spont = _eval_arm(f"{vname}_Spont", sp_v, ext_v, "H0_Spontaneous", run_circ_shift=False)
        r_stim = _eval_arm(f"{vname}_StimDC", sp_v, ext_v, "H1_DC_Step", run_circ_shift=False)
        h3_res[vname] = {"spontaneous": r_spont, "stim_dc": r_stim}
        if vname.endswith("_RateMatched"):
            h3_res[vname]["ext_drive_hz"] = {k: float(ext_v[k]) for k in ("S_E", "S_PV", "S_SST", "M_E", "M_PV", "D_E", "D_PV")}

    h3_ref_spont = h3_res["H3_Healthy"]["spontaneous"]["_seed_rows"]
    h3_ref_stim = h3_res["H3_Healthy"]["stim_dc"]["_seed_rows"]
    for vname in h3_variants:
        if vname == "H3_Healthy":
            continue
        for state_key, ref_rows in (("spontaneous", h3_ref_spont), ("stim_dc", h3_ref_stim)):
            cur_rows = h3_res[vname][state_key]["_seed_rows"]
            h3_res[vname][state_key]["contrast_vs_healthy"] = {
                k: _paired_ci([r[k] for r in cur_rows], [r[k] for r in ref_rows])
                for k in contrast_metrics
            }
        # Dissociation: stimulus-induced gamma shift Delta_stim = (Stim - Spont) perturbed minus healthy
        h3_res[vname]["stimulus_evoked_delta_vs_healthy"] = {
            "delta_gamma_raw_ratio": float(
                h3_res[vname]["stim_dc"]["sup_gamma_raw"]["mean"] / max(h3_res[vname]["spontaneous"]["sup_gamma_raw"]["mean"], 1e-30)
            ),
            "healthy_gamma_raw_ratio": float(
                h3_res["H3_Healthy"]["stim_dc"]["sup_gamma_raw"]["mean"] / max(h3_res["H3_Healthy"]["spontaneous"]["sup_gamma_raw"]["mean"], 1e-30)
            ),
            "delta_peak_db_diff": float(
                (h3_res[vname]["stim_dc"]["sup_gamma_peak_db"]["mean"] - h3_res[vname]["spontaneous"]["sup_gamma_peak_db"]["mean"])
                - (h3_res["H3_Healthy"]["stim_dc"]["sup_gamma_peak_db"]["mean"] - h3_res["H3_Healthy"]["spontaneous"]["sup_gamma_peak_db"]["mean"])
            ),
        }

    contrast_rm_vs_unmatched: dict[str, Any] = {}
    for rm_name, un_name in (
        ("H3_Red_S_PV_50_RateMatched", "H3_Red_S_PV_50"),
        ("H3_Red_S_SST_50_RateMatched", "H3_Red_S_SST_50"),
    ):
        pair_dict: dict[str, Any] = {}
        for state_key in ("spontaneous", "stim_dc"):
            rm_rows = h3_res[rm_name][state_key]["_seed_rows"]
            un_rows = h3_res[un_name][state_key]["_seed_rows"]
            c_dict = {
                k: _paired_ci([r[k] for r in rm_rows], [r[k] for r in un_rows])
                for k in contrast_metrics
            }
            h3_res[rm_name][state_key]["contrast_rate_matched_vs_unmatched"] = c_dict
            pair_dict[state_key] = c_dict
        contrast_rm_vs_unmatched[f"{rm_name}_vs_{un_name}"] = pair_dict

    # Strip private curves before JSON dump
    curves_for_fig: dict[str, Any] = {
        k: {"p_sup": v.pop("_p_sup_mean"), "resid_db": v.pop("_resid_db_mean")} for k, v in stim_arms.items()
    }
    for v in stim_arms.values():
        v.pop("_seed_rows", None)
    for vname, vd in h3_res.items():
        vd["spontaneous"].pop("_p_sup_mean", None)
        vd["stim_dc"].pop("_p_sup_mean", None)
        vd["spontaneous"].pop("_resid_db_mean", None)
        vd["stim_dc"].pop("_resid_db_mean", None)
        vd["spontaneous"].pop("_seed_rows", None)
        vd["stim_dc"].pop("_seed_rows", None)

    out = {
        "schema_version": "lansa_scz.h0_h3_healthy_gamma.v1",
        "smoke_mode": bool(args.smoke),
        "seeds": seeds,
        "jax_backend": backend,
        "jaxfne_version": str(jaxfne.__version__),
        "jomission_path": str(jomission_path),
        "operator": "O1_LSA_excl0.030",
        "kirchhoff_err": float(kcl_p),
        "stages_h0_h2": stim_arms,
        "contrast_shared_vs_indep": contrast_shared_vs_indep,
        "stage_h3_perturbations": h3_res,
        "contrast_rate_matched_vs_unmatched": contrast_rm_vs_unmatched,
        "freqs_fine_hz": FREQS_FINE.tolist(),
        "runtime_s": round(time.perf_counter() - t0, 2),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")

    # 2x2 scientific figure
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2), constrained_layout=True)

    # Panel A: Superficial 1/f-subtracted spectra under H0 vs H1 nonoscillatory drives
    ax = axes[0, 0]
    cols_h = {
        "H0_Spontaneous": ("black", "H0 Spont", "-"),
        "H1_DC_Step": ("#1f77b4", "H1 DC Step", "-"),
        "H1_Poisson_Shot": ("#2ca02c", "H1 Pois Shared", "-"),
        "H1_Poisson_Shot_Indep": ("#17becf", "H1 Pois Indep", "--"),
        "H1_SlowEnv_1Hz": ("#ff7f0e", "H1 Slow 1Hz", "-"),
        "H1_MatchedRate_Bg": ("#9467bd", "H1 MatchedRate", "-"),
    }
    for k, (col, lbl, ls) in cols_h.items():
        ax.plot(FREQS_FINE, curves_for_fig[k]["resid_db"], color=col, lw=1.4, ls=ls, label=lbl)
    ax.axvspan(30.0, 90.0, color="#d62728", alpha=0.07)
    ax.axhline(3.0, color="#d62728", ls="--", lw=1.0, label="3 dB Ref")
    ax.set_xlim(4.0, 120.0)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Aperiodic-subtracted LFP power (dB)")
    ax.set_title("A. H0-H2 Superficial Residual Spectrum")
    ax.legend(frameon=False, fontsize=7.2, ncol=2)

    # Panel B: Self vs Cross Gamma Power & Circular-Shift Control
    ax = axes[0, 1]
    arms_b = ["H0_Spontaneous", "H1_DC_Step", "H1_Poisson_Shot", "H1_Poisson_Shot_Indep", "H1_MatchedRate_Bg"]
    lbls_b = ["H0 Spont", "H1 DC", "H1 Pois\nShared", "H1 Pois\nIndep", "H1 Match\nRate"]
    xb = np.arange(len(arms_b))
    w = 0.25
    ax.bar(
        xb - w,
        [stim_arms[a]["sup_gamma_self"]["mean"] for a in arms_b],
        yerr=[stim_arms[a]["sup_gamma_self"]["sem"] for a in arms_b],
        width=w, color="#1f77b4", capsize=2.5, label="P_self",
    )
    ax.bar(
        xb,
        [stim_arms[a]["sup_gamma_cross"]["mean"] for a in arms_b],
        yerr=[stim_arms[a]["sup_gamma_cross"]["sem"] for a in arms_b],
        width=w, color="#d62728", capsize=2.5, label="P_cross",
    )
    ax.bar(
        xb + w,
        [stim_arms[a]["circular_shift_mean"]["sup_gamma_raw"] for a in arms_b],
        width=w, color="#7f7f7f", label="CircShift (null)",
    )
    ax.set_xticks(xb)
    ax.set_xticklabels(lbls_b, fontsize=7.8)
    ax.set_ylabel("Superficial [30-90 Hz] mean power")
    ax.set_title("B. Self vs. Cross Covariance & Shared-Input Control")
    ax.margins(y=0.12)
    ax.legend(frameon=False, fontsize=7.5)

    # Panel C: H3 PV/SST perturbations (including RateMatched)
    ax = axes[1, 0]
    xh = np.arange(len(h3_variants))
    lbls_h = ["Healthy", "-50% PV", "-50% PV\n(RateM)", "-50% SST", "-50% SST\n(RateM)", "-50% Both", "PV tau 8ms"]
    ax.bar(
        xh - 0.18,
        [h3_res[v]["spontaneous"]["sup_gamma_raw"]["mean"] for v in h3_variants],
        yerr=[h3_res[v]["spontaneous"]["sup_gamma_raw"]["sem"] for v in h3_variants],
        width=0.36, color="#7f7f7f", capsize=2.5, label="Spontaneous",
    )
    ax.bar(
        xh + 0.18,
        [h3_res[v]["stim_dc"]["sup_gamma_raw"]["mean"] for v in h3_variants],
        yerr=[h3_res[v]["stim_dc"]["sup_gamma_raw"]["sem"] for v in h3_variants],
        width=0.36, color="#1f77b4", capsize=2.5, label="H1 DC Stim",
    )
    ax.set_xticks(xh)
    ax.set_xticklabels(lbls_h, rotation=18, ha="right", fontsize=7.6)
    ax.set_ylabel("Superficial [30-90 Hz] LFP power")
    ax.set_title("C. H3 PV / SST & Rate-Matched Perturbations")
    ax.margins(y=0.12)
    ax.legend(frameon=False, fontsize=7.5)

    # Panel D: Superficial gamma synaptic current component decomposition
    ax = axes[1, 1]
    arms_d = [
        ("H0 Spont", h3_res["H3_Healthy"]["spontaneous"]),
        ("H1 DC", h3_res["H3_Healthy"]["stim_dc"]),
        ("-50% PV\nStim", h3_res["H3_Red_S_PV_50"]["stim_dc"]),
        ("-50% PV\nRM Stim", h3_res["H3_Red_S_PV_50_RateMatched"]["stim_dc"]),
        ("-50% SST\nRM Stim", h3_res["H3_Red_S_SST_50_RateMatched"]["stim_dc"]),
    ]
    xd = np.arange(len(arms_d))
    comp_specs = [
        ("AMPA_local", "#1f77b4", "AMPA local"),
        ("AMPA_S2D", "#17becf", "AMPA S->D"),
        ("PV", "#d62728", "PV"),
        ("SST_VIP", "#2ca02c", "SST+VIP"),
        ("cross_component", "#9467bd", "Cross-comp"),
    ]
    wd = 0.15
    for ci, (cname, ccol, clbl) in enumerate(comp_specs):
        offs = (ci - 2.0) * wd
        vals_c = [arm_d["sup_gamma_components"][cname]["mean"] for _, arm_d in arms_d]
        ax.bar(xd + offs, vals_c, width=wd, color=ccol, label=clbl)
    ax.axhline(0.0, color="black", lw=0.8)
    for xi, (_, arm_d) in enumerate(arms_d):
        ym = max(arm_d["sup_gamma_components"][c]["mean"] for c, _, _ in comp_specs)
        ax.text(
            xi,
            ym * 1.04,
            f"S/D={arm_d['sup_deep_gamma_ratio']['mean']:.2f}\nr_gm={arm_d['r_gm40']['mean']:.2f}",
            ha="center", va="bottom", fontsize=6.8,
        )
    ax.set_xticks(xd)
    ax.set_xticklabels([lbl for lbl, _ in arms_d], fontsize=7.6)
    ax.set_ylabel("Component [30-90 Hz] LFP power")
    ax.set_title("D. Current Component Attribution & S/D Ratio")
    ax.margins(y=0.22)
    ax.legend(frameon=False, fontsize=7.0, ncol=2, loc="lower left")

    fig.suptitle(f"SCZ-H0-H3: Healthy 5,000-Neuron LANSA Column Under Nonoscillatory Visual Drive (n={len(seeds)})")
    fig.savefig(OUT_FIG, dpi=180)
    plt.close(fig)
    print(f"[SCZ-H0-H3] Done in {out['runtime_s']:.2f}s -> {OUT_JSON} & {OUT_FIG}", flush=True)


if __name__ == "__main__":
    main()
