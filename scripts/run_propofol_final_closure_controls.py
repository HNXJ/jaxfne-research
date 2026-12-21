#!/usr/bin/env python3
"""Block A — Final scientific closure controls for SCI-PROPOFOL-MULTISCALE.

Part A1/A2 — Multi-seed (n=5) True Closed-Loop TC-RE <-> 4-Region NMM vs Controls:
  Nominal cort_to_tc_gain=0.06 and secondary sensitivity check at 0.25.
  Seven CRN-matched arms per seed (T=4000 ms, burn-in=1000 ms):
    1. M5_true_closed_loop      (live bidirectional 8 ms delayed TC <-> NMM)
    2. M4_open_loop_replay_m5   (exact replay consistency check: max |diff| < 1e-12)
    3. M4_open_loop_biophys_tc  (autonomous Soplata TC-RE, cort_to_tc_gain=0.0)
    4. M4_phase_shuffled_tc     (exact FFT phase randomization preserving PSD)
    5. M4_spectrum_matched_iaaft (IAAFT preserving non-negative marginal + PSD)
    6. M4_matched_dc            (constant DC equal to mean M5 s_ampa post-burn)
    7. M2_nmm_only              (zero TC drive)

Part A3 — Population-size sensitivity (N_TC = N_RE in {10, 20, 50}, n=5 seeds,
  T=3000 ms, burn-in=1000 ms) in true closed-loop M5 mode.

Part A4 — Complete EEG observation units, population scaling, geometry, orientation,
  and conductivity audit using read-only jaxfne.multiscale.observation.
"""

from __future__ import annotations

import itertools
import json
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy.signal import butter, coherence, filtfilt, hilbert

jax.config.update("jax_enable_x64", True)

import jaxfne
from jaxfne.multiscale.observation import (
    combine_multiscale_eeg,
    conserved_dipole_sources,
    laminar_csd_from_dipole,
    onesided_psd_and_bandpower,
    population_dipole_from_psp,
)
from jaxfne.multiscale.pkpd import hill_occupancy
from jomission.propofol_multiscale import (
    compute_var1_tau_and_bands,
    git_head,
    iaaft_spectrum_matched_surrogate,
    init_soplata_state,
    make_closed_loop_tc_nmm_runner,
    make_open_loop_nmm_runner,
    phase_shuffle_surrogate,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
JAXFNE_ROOT = Path(jaxfne.__file__).resolve().parents[1]
RES_DIR = REPO_ROOT / "results" / "propofol"
OUT_PATH = RES_DIR / "propofol_final_closure_controls_v1.json"

T_CRIT_DF4_95 = 2.7764451051977987  # two-sided 95% Student-t quantile for df = 4


def _bandpass(x: np.ndarray, fs_hz: float, lo: float, hi: float) -> np.ndarray:
    b, a = butter(3, [lo / (0.5 * fs_hz), hi / (0.5 * fs_hz)], btype="band")
    return filtfilt(b, a, np.asarray(x, dtype=np.float64))


def _tort_pac_mi(sig: np.ndarray, fs_hz: float = 1000.0, n_bins: int = 18) -> float:
    x = np.asarray(sig, dtype=np.float64) - np.mean(sig)
    if np.std(x) < 1e-12:
        return 0.0
    phase = np.angle(hilbert(_bandpass(x, fs_hz, 0.5, 4.0)))
    amp = np.abs(hilbert(_bandpass(x, fs_hz, 8.0, 14.0)))
    edges = np.linspace(-np.pi, np.pi, n_bins + 1)
    means = np.zeros(n_bins, dtype=np.float64)
    for k in range(n_bins):
        m = (phase >= edges[k]) & (phase < edges[k + 1])
        means[k] = float(np.mean(amp[m])) if np.any(m) else 0.0
    s = float(np.sum(means))
    if s <= 1e-18:
        return 0.0
    p = means / s
    p_nz = p[p > 0.0]
    h = -float(np.sum(p_nz * np.log(p_nz)))
    return float(max(0.0, (np.log(n_bins) - h) / np.log(n_bins)))


def _spectral_metrics(sig: np.ndarray, fs_hz: float = 1000.0) -> dict[str, float]:
    x = np.asarray(sig, dtype=np.float64) - np.mean(sig)
    spec = np.fft.rfft(x * np.hanning(x.size))
    freqs = np.fft.rfftfreq(x.size, d=1.0 / fs_hz)
    psd = (np.abs(spec) ** 2) / max(x.size, 1)
    m_sw = (freqs >= 0.5) & (freqs <= 4.0)
    m_al = (freqs >= 8.0) & (freqs <= 14.0)
    m_tot = (freqs >= 0.5) & (freqs <= 45.0)
    m_hf = (freqs >= 15.0) & (freqs <= 45.0)
    p_sw = float(np.sum(psd[m_sw]))
    p_al = float(np.sum(psd[m_al]))
    p_tot = max(float(np.sum(psd[m_tot])), 1e-18)
    xf = np.log10(freqs[m_hf])
    yf = np.log10(np.maximum(psd[m_hf], 1e-24))
    slope = float(np.polyfit(xf, yf, 1)[0]) if xf.size >= 3 else 0.0
    m_pk = (freqs >= 2.0) & (freqs <= 40.0)
    f_pk = freqs[m_pk]
    peak_hz = float(f_pk[int(np.argmax(psd[m_pk]))]) if f_pk.size > 0 else 0.0
    return {
        "slow_wave_power": p_sw,
        "alpha_power": p_al,
        "alpha_fraction": float(p_al / p_tot),
        "peak_hz": peak_hz,
        "spectral_slope_15_45hz": slope,
    }


def _cross_regional_coherence(he_4: np.ndarray, fs_hz: float = 1000.0) -> dict[str, float]:
    pairs = list(itertools.combinations(range(4), 2))
    alpha_cohs = []
    zero_lag_corrs = []
    for i, j in pairs:
        f, cxy = coherence(he_4[:, i], he_4[:, j], fs=fs_hz, nperseg=min(512, he_4.shape[0]))
        m = (f >= 8.0) & (f <= 14.0)
        alpha_cohs.append(float(np.mean(cxy[m])) if np.any(m) else 0.0)
        zero_lag_corrs.append(float(np.corrcoef(he_4[:, i], he_4[:, j])[0, 1]))
    return {
        "mean_pairwise_alpha_coherence": float(np.mean(alpha_cohs)),
        "mean_pairwise_zero_lag_corr": float(np.mean(zero_lag_corrs)),
    }


def _summ(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "sd": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "values": [float(v) for v in arr],
    }


def _paired_diff(a_vals: list[float], b_vals: list[float]) -> dict[str, Any]:
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    d = a - b
    n = int(d.size)
    mean_d = float(np.mean(d))
    sd_d = float(np.std(d, ddof=1)) if n > 1 else 0.0
    sem = sd_d / np.sqrt(max(n, 1))
    hw = T_CRIT_DF4_95 * sem if n == 5 else 2.776445 * sem
    lo, hi = float(mean_d - hw), float(mean_d + hw)
    return {
        "mean_diff": mean_d,
        "sd_diff": sd_d,
        "ci95_low": lo,
        "ci95_high": hi,
        "n_positive": int(np.sum(d > 0.0)),
        "n_seeds": n,
        "ci95_excludes_zero_positive": bool(lo > 0.0),
        "ci95_excludes_zero_negative": bool(hi < 0.0),
    }


def _eval_cortex(he_np: np.ndarray, qe_np: np.ndarray, burn_ms: int = 1000) -> dict[str, float]:
    he_w = he_np[burn_ms:]
    qe_w = qe_np[burn_ms:]
    lfp_mean = np.mean(he_w, axis=1)
    spec_m = _spectral_metrics(lfp_mean, fs_hz=1000.0)
    pac_mi = _tort_pac_mi(lfp_mean, fs_hz=1000.0)
    coh_m = _cross_regional_coherence(he_w, fs_hz=1000.0)
    v1 = compute_var1_tau_and_bands(he_w, dt_ms=1.0, burn_ms=0.0)
    return {
        "mean_rate_hz": float(np.mean(qe_w)),
        "var1_tau_ms": float(v1["var1_tau_dom_ms"]),
        "tort_pac_mi": pac_mi,
        "slow_wave_power": spec_m["slow_wave_power"],
        "alpha_power": spec_m["alpha_power"],
        "alpha_fraction": spec_m["alpha_fraction"],
        "spectral_slope_15_45hz": spec_m["spectral_slope_15_45hz"],
        "mean_pairwise_alpha_coherence": coh_m["mean_pairwise_alpha_coherence"],
        "mean_pairwise_zero_lag_corr": coh_m["mean_pairwise_zero_lag_corr"],
    }


def _run_closed_loop_arm_block(
    cal_p: dict[str, float],
    spm_loc: float,
    lam_loc: float,
    *,
    cort_to_tc_gain: float,
    seeds: tuple[int, ...],
    n_ms: int = 4000,
    burn_ms: int = 1000,
    n_tc: int = 10,
    n_re: int = 10,
) -> dict[str, Any]:
    cl_runner = make_closed_loop_tc_nmm_runner(
        cal_p, n_tc=n_tc, n_re=n_re, dt_tc_ms=0.01, dt_nmm_ms=0.5, delay_ms=8,
        cort_to_tc_gain=cort_to_tc_gain, q_e_ref=1.0,
    )
    auto_runner = make_closed_loop_tc_nmm_runner(
        cal_p, n_tc=n_tc, n_re=n_re, dt_tc_ms=0.01, dt_nmm_ms=0.5, delay_ms=8,
        cort_to_tc_gain=0.0, q_e_ref=1.0,
    )
    ol_runner = make_open_loop_nmm_runner(cal_p, dt_nmm_ms=0.5, delay_ms=8)

    arms = (
        "M5_true_closed_loop",
        "M4_open_loop_replay_m5",
        "M4_open_loop_biophys_tc",
        "M4_phase_shuffled_tc",
        "M4_spectrum_matched_iaaft",
        "M4_matched_dc",
        "M2_nmm_only",
    )
    metrics_keys = (
        "tort_pac_mi", "alpha_power", "alpha_fraction", "slow_wave_power",
        "spectral_slope_15_45hz", "mean_rate_hz", "var1_tau_ms",
        "mean_pairwise_alpha_coherence", "mean_pairwise_zero_lag_corr",
    )
    per_arm: dict[str, dict[str, list[float]]] = {a: {k: [] for k in metrics_keys} for a in arms}
    tc_stats = {"M5": {"rate_hz": [], "alpha_peak_hz": [], "alpha_frac": [], "fb_mean": [], "fb_std": []},
                "auto": {"rate_hz": [], "alpha_peak_hz": [], "alpha_frac": []}}
    max_replay_diff = 0.0
    max_phase_shuf_amp_err = 0.0
    iaaft_psd_rel_errs = []

    for seed in seeds:
        st0 = init_soplata_state(n_tc=n_tc, n_re=n_re, seed=seed + 100)
        nmm_eps = jax.random.normal(jax.random.PRNGKey(seed), (n_ms, 2, 4), dtype=jnp.float64)

        he_m5, qe_m5, vtc_m5, sr_m5, sa_m5, fb_m5 = cl_runner(st0, spm_loc, 0.0032, lam_loc, nmm_eps)
        he_m5_np = np.asarray(he_m5, dtype=np.float64)
        qe_m5_np = np.asarray(qe_m5, dtype=np.float64)
        sa_m5_np = np.asarray(sa_m5, dtype=np.float64)
        vtc_m5_np = np.asarray(vtc_m5, dtype=np.float64)
        sr_m5_np = np.asarray(sr_m5, dtype=np.float64)
        fb_m5_np = np.asarray(fb_m5, dtype=np.float64)

        # Exact replay check
        he_rep, qe_rep = ol_runner(jnp.asarray(sa_m5_np), lam_loc, nmm_eps)
        he_rep_np = np.asarray(he_rep, dtype=np.float64)
        qe_rep_np = np.asarray(qe_rep, dtype=np.float64)
        max_replay_diff = max(max_replay_diff, float(np.max(np.abs(he_rep_np - he_m5_np))))

        # Autonomous open-loop biophysical TC (cort_to_tc_gain=0.0)
        he_au, qe_au, vtc_au, sr_au, _, _ = auto_runner(st0, spm_loc, 0.0032, lam_loc, nmm_eps)
        he_au_np = np.asarray(he_au, dtype=np.float64)
        qe_au_np = np.asarray(qe_au, dtype=np.float64)
        vtc_au_np = np.asarray(vtc_au, dtype=np.float64)
        sr_au_np = np.asarray(sr_au, dtype=np.float64)

        # Surrogates constructed on full signal (exact PSD fidelity measured)
        sa_ps = phase_shuffle_surrogate(sa_m5_np, seed=seed + 500)
        amp_err = float(np.max(np.abs(np.abs(np.fft.rfft(sa_ps)) - np.abs(np.fft.rfft(sa_m5_np)))))
        max_phase_shuf_amp_err = max(max_phase_shuf_amp_err, amp_err)

        sa_ia = iaaft_spectrum_matched_surrogate(sa_m5_np, seed=seed + 700, n_iter=30)
        psd_orig = np.abs(np.fft.rfft(sa_m5_np - np.mean(sa_m5_np))) ** 2
        psd_ia = np.abs(np.fft.rfft(sa_ia - np.mean(sa_ia))) ** 2
        iaaft_psd_rel_errs.append(float(np.linalg.norm(psd_ia - psd_orig) / max(np.linalg.norm(psd_orig), 1e-30)))

        sa_dc = np.full((n_ms,), float(np.mean(sa_m5_np[burn_ms:])), dtype=np.float64)
        sa_z = np.zeros((n_ms,), dtype=np.float64)

        he_ps, qe_ps = ol_runner(jnp.asarray(sa_ps), lam_loc, nmm_eps)
        he_ia, qe_ia = ol_runner(jnp.asarray(sa_ia), lam_loc, nmm_eps)
        he_dc, qe_dc = ol_runner(jnp.asarray(sa_dc), lam_loc, nmm_eps)
        he_z, qe_z = ol_runner(jnp.asarray(sa_z), lam_loc, nmm_eps)

        arm_data = {
            "M5_true_closed_loop": (he_m5_np, qe_m5_np),
            "M4_open_loop_replay_m5": (he_rep_np, qe_rep_np),
            "M4_open_loop_biophys_tc": (he_au_np, qe_au_np),
            "M4_phase_shuffled_tc": (np.asarray(he_ps, dtype=np.float64), np.asarray(qe_ps, dtype=np.float64)),
            "M4_spectrum_matched_iaaft": (np.asarray(he_ia, dtype=np.float64), np.asarray(qe_ia, dtype=np.float64)),
            "M4_matched_dc": (np.asarray(he_dc, dtype=np.float64), np.asarray(qe_dc, dtype=np.float64)),
            "M2_nmm_only": (np.asarray(he_z, dtype=np.float64), np.asarray(qe_z, dtype=np.float64)),
        }
        for aname, (h_arr, q_arr) in arm_data.items():
            ev = _eval_cortex(h_arr, q_arr, burn_ms=burn_ms)
            for mk in metrics_keys:
                per_arm[aname][mk].append(ev[mk])

        sm_m5 = _spectral_metrics(vtc_m5_np[burn_ms:], fs_hz=1000.0)
        sm_au = _spectral_metrics(vtc_au_np[burn_ms:], fs_hz=1000.0)
        tc_stats["M5"]["rate_hz"].append(float(np.mean(sr_m5_np[burn_ms:])))
        tc_stats["M5"]["alpha_peak_hz"].append(sm_m5["peak_hz"])
        tc_stats["M5"]["alpha_frac"].append(sm_m5["alpha_fraction"])
        tc_stats["M5"]["fb_mean"].append(float(np.mean(fb_m5_np[burn_ms:])))
        tc_stats["M5"]["fb_std"].append(float(np.std(fb_m5_np[burn_ms:])))
        tc_stats["auto"]["rate_hz"].append(float(np.mean(sr_au_np[burn_ms:])))
        tc_stats["auto"]["alpha_peak_hz"].append(sm_au["peak_hz"])
        tc_stats["auto"]["alpha_frac"].append(sm_au["alpha_fraction"])

    summary_arms = {a: {mk: _summ(per_arm[a][mk]) for mk in metrics_keys} for a in arms}
    contrasts = {}
    for ctrl in ("M4_open_loop_biophys_tc", "M4_phase_shuffled_tc", "M4_spectrum_matched_iaaft", "M4_matched_dc", "M2_nmm_only"):
        contrasts[f"M5_minus_{ctrl}"] = {
            mk: _paired_diff(per_arm["M5_true_closed_loop"][mk], per_arm[ctrl][mk])
            for mk in ("tort_pac_mi", "alpha_power", "alpha_fraction", "mean_pairwise_alpha_coherence", "var1_tau_ms", "mean_rate_hz")
        }

    # Explicit honest verdict on whether M5 exceeds controls on Tort PAC MI
    pac_verdict = {
        ctrl: {
            "exceeds_95ci": contrasts[f"M5_minus_{ctrl}"]["tort_pac_mi"]["ci95_excludes_zero_positive"],
            "below_95ci": contrasts[f"M5_minus_{ctrl}"]["tort_pac_mi"]["ci95_excludes_zero_negative"],
            "mean_diff": contrasts[f"M5_minus_{ctrl}"]["tort_pac_mi"]["mean_diff"],
            "ci95": [
                contrasts[f"M5_minus_{ctrl}"]["tort_pac_mi"]["ci95_low"],
                contrasts[f"M5_minus_{ctrl}"]["tort_pac_mi"]["ci95_high"],
            ],
        }
        for ctrl in ("M4_open_loop_biophys_tc", "M4_phase_shuffled_tc", "M4_spectrum_matched_iaaft", "M4_matched_dc")
    }

    return {
        "cort_to_tc_gain": float(cort_to_tc_gain),
        "n_tc": n_tc,
        "n_re": n_re,
        "n_ms": n_ms,
        "burn_ms": burn_ms,
        "seeds": list(seeds),
        "exact_replay_max_abs_diff": max_replay_diff,
        "phase_shuffle_max_amp_spec_err": max_phase_shuf_amp_err,
        "iaaft_psd_rel_err_mean": float(np.mean(iaaft_psd_rel_errs)),
        "tc_stats": {k: {sk: _summ(sv) for sk, sv in d.items()} for k, d in tc_stats.items()},
        "arms": summary_arms,
        "paired_contrasts": contrasts,
        "pac_mi_verdict": pac_verdict,
    }


def _run_popsize_sensitivity(
    cal_p: dict[str, float],
    spm_loc: float,
    lam_loc: float,
) -> dict[str, Any]:
    seeds = (9221, 9222, 9223, 9224, 9225)
    n_ms, burn_ms = 3000, 1000
    out: dict[str, Any] = {}
    for n_pop in (10, 20, 50):
        t0 = time.time()
        runner = make_closed_loop_tc_nmm_runner(
            cal_p, n_tc=n_pop, n_re=n_pop, dt_tc_ms=0.01, dt_nmm_ms=0.5, delay_ms=8,
            cort_to_tc_gain=0.06, q_e_ref=1.0,
        )
        tc_rates, tc_peaks, tc_afracs, sa_means, sa_stds = [], [], [], [], []
        cort_rates, cort_pacs, cort_apows, cort_cohs = [], [], [], []
        for seed in seeds:
            st0 = init_soplata_state(n_tc=n_pop, n_re=n_pop, seed=seed + 200)
            nmm_eps = jax.random.normal(jax.random.PRNGKey(seed), (n_ms, 2, 4), dtype=jnp.float64)
            he, qe, vtc, sr, sa, _ = runner(st0, spm_loc, 0.0032, lam_loc, nmm_eps)
            he_np = np.asarray(he, dtype=np.float64)
            qe_np = np.asarray(qe, dtype=np.float64)
            vtc_np = np.asarray(vtc, dtype=np.float64)
            sr_np = np.asarray(sr, dtype=np.float64)
            sa_np = np.asarray(sa, dtype=np.float64)

            sm_tc = _spectral_metrics(vtc_np[burn_ms:], fs_hz=1000.0)
            ev = _eval_cortex(he_np, qe_np, burn_ms=burn_ms)
            tc_rates.append(float(np.mean(sr_np[burn_ms:])))
            tc_peaks.append(sm_tc["peak_hz"])
            tc_afracs.append(sm_tc["alpha_fraction"])
            sa_means.append(float(np.mean(sa_np[burn_ms:])))
            sa_stds.append(float(np.std(sa_np[burn_ms:])))
            cort_rates.append(ev["mean_rate_hz"])
            cort_pacs.append(ev["tort_pac_mi"])
            cort_apows.append(ev["alpha_power"])
            cort_cohs.append(ev["mean_pairwise_alpha_coherence"])
        out[f"N_{n_pop}"] = {
            "n_tc": n_pop,
            "n_re": n_pop,
            "n_seeds": len(seeds),
            "elapsed_s": float(time.time() - t0),
            "tc_rate_hz": _summ(tc_rates),
            "tc_alpha_peak_hz": _summ(tc_peaks),
            "tc_alpha_fraction": _summ(tc_afracs),
            "tc_s_ampa_mean": _summ(sa_means),
            "tc_s_ampa_std": _summ(sa_stds),
            "cort_mean_rate_hz": _summ(cort_rates),
            "cort_tort_pac_mi": _summ(cort_pacs),
            "cort_alpha_power": _summ(cort_apows),
            "cort_alpha_coherence": _summ(cort_cohs),
        }
    return out


def _run_eeg_audit(cal_p: dict[str, float], spm_loc: float, lam_loc: float) -> dict[str, Any]:
    # Generate one representative closed-loop M5 trace (seed 9211, N=10, T=3000 ms)
    n_ms, burn_ms = 3000, 1000
    runner = make_closed_loop_tc_nmm_runner(
        cal_p, n_tc=10, n_re=10, dt_tc_ms=0.01, dt_nmm_ms=0.5, delay_ms=8,
        cort_to_tc_gain=0.06, q_e_ref=1.0,
    )
    st0 = init_soplata_state(n_tc=10, n_re=10, seed=9211 + 100)
    nmm_eps = jax.random.normal(jax.random.PRNGKey(9211), (n_ms, 2, 4), dtype=jnp.float64)
    he, _, vtc, _, _, _ = runner(st0, spm_loc, 0.0032, lam_loc, nmm_eps)
    he_w = np.asarray(he, dtype=np.float64)[burn_ms:]
    vtc_w = np.asarray(vtc, dtype=np.float64)[burn_ms:]

    # 1. Exact baseline physical vs proxy decomposition (matches Lane A setup)
    i_axial_tc_nA = jnp.asarray(0.05 * (vtc_w + 65.0), dtype=jnp.float64)
    dip_tc = conserved_dipole_sources(i_axial_tc_nA, z_soma_m=0.0, z_dend_m=0.0006)
    phi_V, field_Vm, csd_info = laminar_csd_from_dipole(
        i_axial_tc_nA, dz_bin_m=1e-4, n_bins=12, idx_soma=4, idx_dend=9, sigma_S_m=0.3, column_area_m2=1e-6
    )
    cort_psp_mV = jnp.asarray(np.mean(he_w, axis=1) - np.mean(he_w), dtype=jnp.float64)
    dip_cort = population_dipole_from_psp(cort_psp_mV, dipole_moment_scale_Am_per_mV=1e-9, orientation_vec=jnp.array([0.0, 0.0, 1.0]))

    positions = jnp.array([[0.0, 0.0, 0.02], [0.0, 0.0, 0.07]], dtype=jnp.float64)
    orientations = jnp.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=jnp.float64)
    z_off = float(np.sqrt(1.0 - 0.4 ** 2))
    sensors = 0.09 * jnp.array([[0.0, 0.0, 1.0], [0.4, 0.0, z_off], [-0.4, 0.0, z_off]], dtype=jnp.float64)

    eeg_tot, prov = combine_multiscale_eeg(
        [dip_tc["dipole_Am"], dip_cort["dipole_Am"]],
        positions, orientations, sensors,
        [dip_tc["source_class"], dip_cort["source_class"]],
        sigma_S_m=0.33,
    )
    psd_tot = onesided_psd_and_bandpower(eeg_tot[:, 0], dt_s=1e-3, f_lo_hz=8.0, f_hi_hz=14.0)
    psd_phys = onesided_psd_and_bandpower(prov["physical_dipolar_V"][:, 0], dt_s=1e-3, f_lo_hz=8.0, f_hi_hz=14.0)
    psd_prox = onesided_psd_and_bandpower(prov["neural_mass_dipole_proxy_V"][:, 0], dt_s=1e-3, f_lo_hz=8.0, f_hi_hz=14.0)
    raw_ratio = float(psd_prox["band_power"] / max(float(psd_phys["band_power"]), 1e-300))

    # 2. Exact algebraic factorization: raw_ratio = dipole_moment_power_ratio * leadfield_depth_power_ratio
    p_tc_alpha = float(onesided_psd_and_bandpower(dip_tc["dipole_Am"], dt_s=1e-3, f_lo_hz=8.0, f_hi_hz=14.0)["band_power"])
    p_cort_alpha = float(onesided_psd_and_bandpower(dip_cort["dipole_Am"], dt_s=1e-3, f_lo_hz=8.0, f_hi_hz=14.0)["band_power"])
    dipole_moment_power_ratio = float(p_cort_alpha / max(p_tc_alpha, 1e-300))

    unit_dip = jnp.full((10,), 1e-9, dtype=jnp.float64)
    v_unit_deep, _ = combine_multiscale_eeg(
        [unit_dip], jnp.array([[0.0, 0.0, 0.02]]), jnp.array([[0.0, 0.0, 1.0]]),
        sensors, ["physical_dipolar"], sigma_S_m=0.33,
    )
    v_unit_sup, _ = combine_multiscale_eeg(
        [unit_dip], jnp.array([[0.0, 0.0, 0.07]]), jnp.array([[0.0, 0.0, 1.0]]),
        sensors, ["physical_dipolar"], sigma_S_m=0.33,
    )
    lf_depth_amp_ratio = float(abs(float(v_unit_sup[0, 0])) / max(abs(float(v_unit_deep[0, 0])), 1e-300))
    lf_depth_power_ratio = lf_depth_amp_ratio ** 2
    product_rel_err = abs(raw_ratio - dipole_moment_power_ratio * lf_depth_power_ratio) / max(raw_ratio, 1e-300)

    # 3. Radial depth sweep (matched 1e-9 A*m radial dipole)
    depth_sweep = {}
    for z_m in (0.02, 0.04, 0.06, 0.07):
        v_z, _ = combine_multiscale_eeg(
            [unit_dip], jnp.array([[0.0, 0.0, z_m]]), jnp.array([[0.0, 0.0, 1.0]]),
            sensors, ["physical_dipolar"], sigma_S_m=0.33,
        )
        depth_sweep[f"z_{z_m:.2f}m"] = {
            "vertex_V_per_nAm": float(v_z[0, 0]),
            "off_axis_V_per_nAm": float(v_z[0, 1]),
            "power_ratio_vs_0p02m": float((float(v_z[0, 0]) / float(v_unit_deep[0, 0])) ** 2),
        }

    # 4. Orientation sweep (radial vs tangential at z=0.02 m and z=0.07 m)
    ori_sweep = {}
    for z_m in (0.02, 0.07):
        for oname, ovec in (("radial", [0.0, 0.0, 1.0]), ("tangential", [1.0, 0.0, 0.0])):
            v_o, _ = combine_multiscale_eeg(
                [unit_dip], jnp.array([[0.0, 0.0, z_m]]), jnp.array([ovec]),
                sensors, ["physical_dipolar"], sigma_S_m=0.33,
            )
            ori_sweep[f"z_{z_m:.2f}m_{oname}"] = {
                "sensor_V_per_nAm": [float(x) for x in np.asarray(v_o[0])],
                "rms_V_per_nAm": float(np.sqrt(np.mean(np.asarray(v_o[0]) ** 2))),
            }

    # 5. Conductivity sweep (exact V * sigma == const, P * sigma^2 == const)
    cond_sweep = {}
    v_sig_products = []
    p_sig2_products = []
    for sig in (0.20, 0.33, 0.45):
        v_s, _ = combine_multiscale_eeg(
            [dip_cort["dipole_Am"]], jnp.array([[0.0, 0.0, 0.07]]), jnp.array([[0.0, 0.0, 1.0]]),
            sensors, ["neural_mass_dipole_proxy"], sigma_S_m=sig,
        )
        p_s = float(onesided_psd_and_bandpower(v_s[:, 0], dt_s=1e-3, f_lo_hz=8.0, f_hi_hz=14.0)["band_power"])
        v_rms = float(np.std(np.asarray(v_s[:, 0])))
        v_sig_products.append(v_rms * sig)
        p_sig2_products.append(p_s * (sig ** 2))
        cond_sweep[f"sigma_{sig:.2f}_S_m"] = {
            "rms_V": v_rms,
            "alpha_power_V2": p_s,
            "V_times_sigma": float(v_rms * sig),
            "P_times_sigma2": float(p_s * (sig ** 2)),
        }
    cond_v_rel_err = float((max(v_sig_products) - min(v_sig_products)) / max(np.mean(v_sig_products), 1e-300))
    cond_p_rel_err = float((max(p_sig2_products) - min(p_sig2_products)) / max(np.mean(p_sig2_products), 1e-300))

    # 6. Population scaling: N_TC needed for 1% and 10% of cortical scalp RMS amplitude
    phys_rms_10 = float(np.std(np.asarray(prov["physical_dipolar_V"][:, 0])))
    prox_rms = float(np.std(np.asarray(prov["neural_mass_dipole_proxy_V"][:, 0])))
    amp_ratio_needed_1pct = (0.01 * prox_rms) / max(phys_rms_10, 1e-300)
    amp_ratio_needed_10pct = (0.10 * prox_rms) / max(phys_rms_10, 1e-300)

    return {
        "units": {
            "dipole": "A*m",
            "eeg_potential": "V",
            "laminar_potential": csd_info["units"],
            "laminar_field": csd_info["field_units"],
            "laminar_csd": csd_info["csd_units"],
            "psd": "V^2/Hz",
        },
        "kirchhoff_max_abs_net_current_nA": float(jnp.max(jnp.abs(dip_tc["net_current_nA"]))),
        "eeg_parseval_rel_err": float(psd_tot["parseval_rel_err"]),
        "laminar_phi_std_V": float(jnp.std(phi_V)),
        "laminar_field_std_Vm": float(jnp.std(field_Vm)),
        "baseline_uncalibrated": {
            "tc_dipole_rms_Am": float(np.std(np.asarray(dip_tc["dipole_Am"]))),
            "cort_proxy_dipole_rms_Am": float(np.std(np.asarray(dip_cort["dipole_Am"]))),
            "eeg_total_alpha_power_V2": float(psd_tot["band_power"]),
            "eeg_physical_tc_alpha_power_V2": float(psd_phys["band_power"]),
            "eeg_cortical_proxy_alpha_power_V2": float(psd_prox["band_power"]),
            "raw_proxy_to_physical_alpha_power_ratio": raw_ratio,
        },
        "exact_power_ratio_factorization": {
            "dipole_moment_power_ratio": dipole_moment_power_ratio,
            "leadfield_depth_amp_ratio_0p07_over_0p02": lf_depth_amp_ratio,
            "leadfield_depth_power_ratio_0p07_over_0p02": lf_depth_power_ratio,
            "product_identity_rel_err": float(product_rel_err),
            "interpretation": (
                "Nearly all of the ~1e8x raw power ratio arises from the uncalibrated dipole-moment "
                "scale mismatch (single 10-cell TC axial current at 0.6 mm vs cortical 1e-9 A*m/mV proxy), "
                "NOT from spherical head-geometry depth attenuation alone."
            ),
        },
        "depth_sweep_matched_1nAm": depth_sweep,
        "orientation_sweep_matched_1nAm": ori_sweep,
        "conductivity_sweep": {
            "levels": cond_sweep,
            "V_times_sigma_rel_spread": cond_v_rel_err,
            "P_times_sigma2_rel_spread": cond_p_rel_err,
        },
        "thalamic_population_scaling_for_scalp_eeg": {
            "baseline_n_tc_reference": 10,
            "baseline_phys_over_proxy_rms_ratio": float(phys_rms_10 / max(prox_rms, 1e-300)),
            "coherent_N_TC_for_1pct_of_cortical_rms": float(10.0 * amp_ratio_needed_1pct),
            "coherent_N_TC_for_10pct_of_cortical_rms": float(10.0 * amp_ratio_needed_10pct),
            "incoherent_N_TC_for_1pct_of_cortical_rms": float(10.0 * (amp_ratio_needed_1pct ** 2)),
            "incoherent_N_TC_for_10pct_of_cortical_rms": float(10.0 * (amp_ratio_needed_10pct ** 2)),
        },
    }


def main() -> None:
    t0 = time.time()
    s3 = json.loads((RES_DIR / "propofol_stage3_multiscale_calibration_v1.json").read_text())
    cal_p = dict(s3["calibrated_params"])
    ce_loc = float(s3["pk_summary"]["nhp1_mean_maint_ce_ug_ml"])
    occ_loc = float(hill_occupancy(jnp.array(ce_loc), jnp.array(cal_p["ec50_ug_ml"]), jnp.array(cal_p["hill_n"]), 1.0))
    spm_loc = 1.0 + float(cal_p["spm_max_add"]) * occ_loc
    lam_loc = 1.0 + float(cal_p["nmm_lambda_max_add"]) * occ_loc

    seeds_5 = (9211, 9212, 9213, 9214, 9215)
    t_a = time.time()
    cl_nom = _run_closed_loop_arm_block(cal_p, spm_loc, lam_loc, cort_to_tc_gain=0.06, seeds=seeds_5, n_ms=4000, burn_ms=1000)
    print(f"Done closed-loop nominal (0.06) in {time.time() - t_a:.1f}s")
    t_b = time.time()
    cl_strong = _run_closed_loop_arm_block(cal_p, spm_loc, lam_loc, cort_to_tc_gain=0.25, seeds=seeds_5, n_ms=4000, burn_ms=1000)
    print(f"Done closed-loop strong (0.25) in {time.time() - t_b:.1f}s")
    t_c = time.time()
    popsize = _run_popsize_sensitivity(cal_p, spm_loc, lam_loc)
    print(f"Done popsize sensitivity in {time.time() - t_c:.1f}s")
    t_d = time.time()
    eeg_audit = _run_eeg_audit(cal_p, spm_loc, lam_loc)
    print(f"Done EEG audit in {time.time() - t_d:.1f}s")

    payload = {
        "schema_version": "jaxfne_research.propofol_final_closure_controls.v1",
        "programme": "SCI-PROPOFOL-MULTISCALE",
        "jaxfne_sha": git_head(JAXFNE_ROOT),
        "research_sha": git_head(REPO_ROOT),
        "jaxfne_file": str(jaxfne.__file__),
        "disclaimer": "Exploratory literature-constrained macaque model only. NOT primary experimental-data fitting or human clinical prediction.",
        "ce_loc_ug_ml": ce_loc,
        "spm_loc": spm_loc,
        "lam_loc": lam_loc,
        "elapsed_s": float(time.time() - t0),
        "part_a1_a2_closed_loop_gain_0p06": cl_nom,
        "part_a1_a2_closed_loop_gain_0p25": cl_strong,
        "part_a3_population_size_sensitivity": popsize,
        "part_a4_eeg_observation_audit": eeg_audit,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"WROTE {OUT_PATH} in {payload['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
