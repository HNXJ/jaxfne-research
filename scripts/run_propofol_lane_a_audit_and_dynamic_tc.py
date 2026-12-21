#!/usr/bin/env python3
"""Lane A & C audit for SCI-PROPOFOL-MULTISCALE.

Part A1 — Literature Calibration Target & Uncertainty Audit:
  Compares nominal Stage-3 weights vs exact Stage-2 quadrature weights
  sigma_tot = sqrt(sigma_dig^2 + sigma_bio^2) and flags cross-paper pairing.

Part A2 — Dynamic Biophysical Soplata (2017) TC-RE <-> 4-Region Cortical NMM
  vs Matched-DC & Simpler Alternatives across ALL 4 requested observable classes:
    1. PAC (Tort Modulation Index, 0.5-4 Hz phase x 8-14 Hz amplitude)
    2. Spectral structure (alpha power/frac, slow-wave power, 15-45 Hz 1/f slope)
    3. Transient dynamics (step-induction 90% settling & washout recovery time)
    4. Cross-regional observables (PFC-FEF-PPC-STG alpha coherence & cross-corr)

Part A3 — EEG vs LFP/CSD & Neural-Mass Proxy Qualification (Section B.10):
  Uses read-only jaxfne.multiscale.observation (conserved_dipole_sources,
  laminar_csd_from_dipole, population_dipole_from_psp, combine_multiscale_eeg,
  onesided_psd_and_bandpower) to verify Kirchhoff conservation, Parseval exactness,
  and separate physical_dipolar_V vs neural_mass_dipole_proxy_V on scalp EEG.

Part C1 — Reusable OED Protocol Ranking across IV protocols P1..P6:
  Exact jax.jacfwd Fisher matrices over (ec50_ug_ml, hill_n, nmm_lambda_max_add,
  tau_slow_gain, k_e0_per_min), ranking single protocols and 2-protocol batteries
  by D-, E-, and A-optimality.
"""

from __future__ import annotations

import itertools
import json
import time
from pathlib import Path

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
    W_CORT_BASE,
    compute_var1_tau_and_bands,
    git_head,
    init_soplata_state,
    make_macaque_pk_params_exact,
    make_soplata_tc_runner,
    simulate_4region_nmm_with_tc,
    simulate_pk_trajectory,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
JAXFNE_ROOT = Path(jaxfne.__file__).resolve().parents[1]
RES_DIR = REPO_ROOT / "results" / "propofol"
OUT_PATH = RES_DIR / "propofol_lane_a_audit_and_dynamic_tc_v1.json"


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
    # 1/f spectral slope in log10-log10 over 15-45 Hz
    xf = np.log10(freqs[m_hf])
    yf = np.log10(np.maximum(psd[m_hf], 1e-24))
    slope = float(np.polyfit(xf, yf, 1)[0]) if xf.size >= 3 else 0.0
    return {
        "slow_wave_power": p_sw,
        "alpha_power": p_al,
        "alpha_fraction": float(p_al / p_tot),
        "spectral_slope_15_45hz": slope,
    }


def _cross_regional_coherence(he_4: np.ndarray, fs_hz: float = 1000.0) -> dict[str, float]:
    # he_4 shape (T, 4)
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


def _part_a1_lit_audit() -> dict[str, object]:
    s2 = json.loads((RES_DIR / "propofol_stage2_empirical_targets_v1.json").read_text())
    s3 = json.loads((RES_DIR / "propofol_stage3_multiscale_calibration_v1.json").read_text())
    tgts = s2["targets"]
    sig_aw = float(np.hypot(tgts["awake_cortical_rate_hz"]["uncertainty_decomposition"]["digitization_sd"], tgts["awake_cortical_rate_hz"]["uncertainty_decomposition"]["biological_variability_sd"]))
    sig_lc = float(np.hypot(tgts["loc_cortical_rate_hz"]["uncertainty_decomposition"]["digitization_sd"], tgts["loc_cortical_rate_hz"]["uncertainty_decomposition"]["biological_variability_sd"]))
    sig_tr = float(np.hypot(tgts["delase_tau_ratio_loc_over_awake"]["uncertainty_decomposition"]["digitization_sd"], tgts["delase_tau_ratio_loc_over_awake"]["uncertainty_decomposition"]["biological_variability_sd"]))

    def _chi2(summary: dict[str, dict[str, float]], s_aw: float, s_lc: float, s_tr: float) -> float:
        return float(
            0.5 * (
                ((summary["awake_rate_hz"]["mean"] - 7.0) / s_aw) ** 2
                + ((summary["loc_rate_hz"]["mean"] - 1.0) / s_lc) ** 2
                + ((summary["tau_ratio"]["mean"] - 2.0) / s_tr) ** 2
            )
        )

    # Programmatic check that Stage 3 optimizes on NHP1 only (no ce_loc_nhp2 inside _nhp1_loss)
    s3_src = (REPO_ROOT / "scripts" / "run_propofol_stage3_multiscale_calibration.py").read_text()
    fw_ok = ("_nhp1_loss(x, base_p, ce_loc_nhp1" in s3_src) and ("_nhp1_loss(x, base_p, ce_loc_nhp2" not in s3_src)

    return {
        "cross_paper_pairing_warning": "Stage 3 pairs Eisen (2024) dosing/DeLASE targets with Xiong (2024) cohort firing rates and Soplata (2017) thalamic alpha; NOT a single-dataset empirical fit.",
        "stage3_nominal_sds": {"awake_rate": 0.7, "loc_rate": 0.35, "tau_ratio": 0.25},
        "stage2_quadrature_sds": {"awake_rate": sig_aw, "loc_rate": sig_lc, "tau_ratio": sig_tr},
        "nhp1_loss_nominal_sds": _chi2(s3["nhp1_calibrated_summary"], 0.7, 0.35, 0.25),
        "nhp1_loss_quadrature_sds": _chi2(s3["nhp1_calibrated_summary"], sig_aw, sig_lc, sig_tr),
        "nhp2_heldout_loss_nominal_sds": _chi2(s3["nhp2_heldout_summary"], 0.7, 0.35, 0.25),
        "nhp2_heldout_loss_quadrature_sds": _chi2(s3["nhp2_heldout_summary"], sig_aw, sig_lc, sig_tr),
        "nhp2_heldout_firewall_verified": bool(fw_ok),
    }


def _part_a2_dynamic_tc_and_a3_eeg(cal_p: dict[str, float], ce_loc: float) -> tuple[dict[str, object], dict[str, object]]:
    # Run reconciled biophysical Soplata (2017) TC-RE (10 TC + 10 RE, dt_tc=0.01 ms, 3000 ms)
    n_tc, n_re = 10, 10
    n_ms = 3000
    tc_runner = make_soplata_tc_runner(n_tc=n_tc, n_re=n_re, dt_ms=0.01, legacy_proto_bugs=False)
    st0 = init_soplata_state(n_tc=n_tc, n_re=n_re, seed=9101)
    occ_loc = float(hill_occupancy(jnp.array(ce_loc), jnp.array(cal_p["ec50_ug_ml"]), jnp.array(cal_p["hill_n"]), 1.0))
    spm_loc = 1.0 + float(cal_p["spm_max_add"]) * occ_loc

    # Awake TC (spm=1) & propofol TC (spm=spm_loc) at 1 ms resolution
    vtc_aw, sr_aw, sa_aw = tc_runner(st0, jnp.full((n_ms,), 1.0), jnp.full((n_ms,), 0.0032), jnp.full((n_ms,), 0.30), jnp.full((n_ms,), 0.25))
    vtc_lc, sr_lc, sa_lc = tc_runner(st0, jnp.full((n_ms,), spm_loc), jnp.full((n_ms,), 0.0032), jnp.full((n_ms,), 0.30), jnp.full((n_ms,), 0.25))
    sa_lc_np = np.asarray(sa_lc, dtype=np.float64)
    sa_aw_np = np.asarray(sa_aw, dtype=np.float64)
    sa_dc_val = float(np.mean(sa_lc_np[500:]))

    # Couple ascending TC signal into 4-region macaque cortical NMM (dt=0.5 ms, 2 substeps/ms -> 6000 steps)
    w_cort = jnp.asarray(W_CORT_BASE, dtype=jnp.float64)
    h_base = jnp.asarray([-47.0, -47.6, -48.4, -49.0], dtype=jnp.float64)
    # Regional TC projection weights (PFC strongest, STG weakest)
    w_tc_reg = jnp.asarray([1.3, 1.1, 0.85, 0.70], dtype=jnp.float64)

    @jax.jit
    def _run_cort(tc_drive_ms: jax.Array, lam_val: float, key0: jax.Array):
        dt = 0.5
        tc_half = jnp.repeat(tc_drive_ms, 2)
        lam = jnp.asarray(lam_val, dtype=jnp.float64)

        def _step(carry, td):
            he, hi, k = carry
            k, sk = jax.random.split(k)
            eps = jax.random.normal(sk, (4,), dtype=jnp.float64)
            q_e = cal_p["q_max_e"] / (1.0 + jnp.exp(-cal_p["sig_slope_e"] * (he - cal_p["v0_e"])))
            q_i = cal_p["q_max_i"] / (1.0 + jnp.exp(-cal_p["sig_slope_i"] * (hi - cal_p["v0_i"])))
            cort_in = cal_p["w_cort_gain"] * jnp.matmul(w_cort, q_e)
            drive_e = cal_p["w_ee"] * q_e + cort_in + cal_p["tc_to_cort_gain"] * w_tc_reg * td + cal_p["i_drive_cort"] - cal_p["w_ei"] * lam * q_i
            drive_i = cal_p["w_ie"] * q_e + 0.3 * cort_in - cal_p["w_ii"] * lam * q_i
            tau_e = cal_p["tau_e0_ms"] * (1.0 + cal_p["tau_slow_gain"] * jnp.maximum(0.0, lam - 1.0))
            tau_i = cal_p["tau_i0_ms"] * (1.0 + cal_p["tau_slow_gain"] * jnp.maximum(0.0, lam - 1.0))
            he_n = jnp.clip(he + dt * ((h_base - he) + drive_e) / tau_e + 0.22 * jnp.sqrt(dt) * eps, -85.0, 10.0)
            hi_n = jnp.clip(hi + dt * ((-50.0 - hi) + drive_i) / tau_i, -85.0, 10.0)
            return (he_n, hi_n, k), (he_n, q_e)

        st = (h_base, jnp.full((4,), -50.0), key0)
        _, (he_tr, qe_tr) = jax.lax.scan(_step, st, tc_half)
        return he_tr[::2], qe_tr[::2]  # 1 kHz downsampled

    lam_loc = 1.0 + float(cal_p["nmm_lambda_max_add"]) * occ_loc
    k0 = jax.random.PRNGKey(9130)
    # 5 comparators driven by precomputed open-loop biophysical Soplata TC traces vs matched-DC vs static vs none
    tc_inputs = {
        "M5_biophys_tc_openloop": sa_lc_np,
        "M4_biophys_tc_scaled095": sa_lc_np * 0.95,
        "M4_matched_dc": np.full((n_ms,), sa_dc_val, dtype=np.float64),
        "M2_nmm_only": np.zeros((n_ms,), dtype=np.float64),
        "M_static_tc": sa_aw_np,
    }
    models_out = {}
    he_m5_np = None
    for mname, td_arr in tc_inputs.items():
        he_t, qe_t = _run_cort(jnp.asarray(td_arr), lam_loc, k0)
        he_np = np.asarray(he_t, dtype=np.float64)[500:]
        qe_np = np.asarray(qe_t, dtype=np.float64)[500:]
        if mname == "M5_biophys_tc_openloop":
            he_m5_np = he_np
        lfp_mean = np.mean(he_np, axis=1)
        spec_m = _spectral_metrics(lfp_mean, fs_hz=1000.0)
        pac_mi = _tort_pac_mi(lfp_mean, fs_hz=1000.0)
        coh_m = _cross_regional_coherence(he_np, fs_hz=1000.0)
        b_v1 = compute_var1_tau_and_bands(he_np, dt_ms=1.0, burn_ms=0.0)
        models_out[mname] = {
            "mean_rate_hz": float(np.mean(qe_np)),
            "var1_tau_ms": float(b_v1["var1_tau_dom_ms"]),
            "tort_pac_mi": pac_mi,
            **spec_m,
            **coh_m,
        }

    # Transient step-induction settling & washout recovery (90% threshold)
    ce_step = np.concatenate([np.zeros(1000), np.full(3000, ce_loc), np.zeros(3000)])
    tr_step = simulate_4region_nmm_with_tc(ce_step, cal_p, dt_ms=0.5, tc_mode="dynamic_surrogate", seed=9131)
    r_step = np.mean(tr_step["q_e"], axis=1)
    r_base = float(np.mean(r_step[300:950]))
    r_ss = float(np.mean(r_step[3000:3950]))
    ind_target = r_base + 0.9 * (r_ss - r_base)
    rec_target = r_ss + 0.9 * (r_base - r_ss)
    ind_hits = np.flatnonzero(r_step[1000:4000] <= ind_target)
    rec_hits = np.flatnonzero(r_step[4000:] >= rec_target)
    transients = {
        "induction_90pct_settle_ms": float(ind_hits[0] * 0.5) if ind_hits.size > 0 else None,
        "washout_90pct_recover_ms": float(rec_hits[0] * 0.5) if rec_hits.size > 0 else None,
        "washout_rebound_overshoot_hz": float(np.max(r_step[4000:]) - r_base),
    }

    part_a2 = {
        "coupling_mode": "open_loop_precomputed_soplata_tc_to_4region_nmm (no cort->TC feedback in this comparison)",
        "biophys_tc_n_tc": n_tc,
        "biophys_tc_n_re": n_re,
        "biophys_tc_awake_rate_hz": float(np.mean(np.asarray(sr_aw)[500:])),
        "biophys_tc_loc_rate_hz": float(np.mean(np.asarray(sr_lc)[500:])),
        "matched_dc_mean_s_ampa": sa_dc_val,
        "models": models_out,
        "transients_surrogate_only": transients,
    }

    # --- Part A3: EEG vs LFP/CSD & Neural-Mass Proxy Qualification ---
    i_axial_tc_nA = jnp.asarray(0.05 * (np.asarray(vtc_lc, dtype=np.float64)[500:] + 65.0), dtype=jnp.float64)
    dip_tc = conserved_dipole_sources(i_axial_tc_nA, z_soma_m=0.0, z_dend_m=0.0006)
    phi_V, field_Vm, csd_info = laminar_csd_from_dipole(
        i_axial_tc_nA, dz_bin_m=1e-4, n_bins=12, idx_soma=4, idx_dend=9, sigma_S_m=0.3, column_area_m2=1e-6
    )
    cort_psp_mV = jnp.asarray(np.mean(he_m5_np, axis=1) - np.mean(he_m5_np), dtype=jnp.float64)
    dip_cort = population_dipole_from_psp(cort_psp_mV, dipole_moment_scale_Am_per_mV=1e-9, orientation_vec=jnp.array([0.0, 0.0, 1.0]))
    positions = jnp.array([[0.0, 0.0, 0.02], [0.0, 0.0, 0.07]], dtype=jnp.float64)  # deep TC (2 cm) vs superficial cortex (7 cm)
    orientations = jnp.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=jnp.float64)
    z_off = float(np.sqrt(1.0 - 0.4 ** 2))
    sensors = 0.09 * jnp.array([[0.0, 0.0, 1.0], [0.4, 0.0, z_off], [-0.4, 0.0, z_off]], dtype=jnp.float64)
    eeg_tot, prov = combine_multiscale_eeg(
        [dip_tc["dipole_Am"], dip_cort["dipole_Am"]],
        positions,
        orientations,
        sensors,
        [dip_tc["source_class"], dip_cort["source_class"]],
    )
    psd_tot = onesided_psd_and_bandpower(eeg_tot[:, 0], dt_s=1e-3, f_lo_hz=8.0, f_hi_hz=14.0)
    psd_phys = onesided_psd_and_bandpower(prov["physical_dipolar_V"][:, 0], dt_s=1e-3, f_lo_hz=8.0, f_hi_hz=14.0)
    psd_prox = onesided_psd_and_bandpower(prov["neural_mass_dipole_proxy_V"][:, 0], dt_s=1e-3, f_lo_hz=8.0, f_hi_hz=14.0)

    part_a3 = {
        "kirchhoff_max_abs_net_current_nA": float(jnp.max(jnp.abs(dip_tc["net_current_nA"]))),
        "laminar_units": {"potential": csd_info["units"], "field": csd_info["field_units"], "csd": csd_info["csd_units"]},
        "laminar_phi_std_V": float(jnp.std(phi_V)),
        "eeg_parseval_rel_err": float(psd_tot["parseval_rel_err"]),
        "eeg_total_alpha_power_V2": float(psd_tot["band_power"]),
        "eeg_physical_tc_alpha_power_V2": float(psd_phys["band_power"]),
        "eeg_cortical_proxy_alpha_power_V2": float(psd_prox["band_power"]),
        "proxy_to_physical_alpha_power_ratio": float(psd_prox["band_power"] / max(float(psd_phys["band_power"]), 1e-300)),
        "source_classes": list(prov["source_classes"]),
    }
    return part_a2, part_a3


def _part_c1_propofol_oed(cal_p: dict[str, float]) -> dict[str, object]:
    """Apply OED D/E/A-optimality to rank IV propofol dosing protocols P1..P6."""
    dt_s = 30.0
    t_s = np.arange(0.0, 5400.0 + dt_s, dt_s)
    w = 6.6
    total_mg = 18.0 * w
    protos = {
        "P1_single_bolus": np.where((t_s >= 60.0) & (t_s < 90.0), (2.5 * w) / 30.0, 0.0),
        "P2_slow_infusion": np.where((t_s >= 0.0) & (t_s < 3600.0), total_mg / 3600.0, 0.0),
        "P3_rapid_infusion": np.where((t_s >= 0.0) & (t_s < 600.0), (15.0 * w) / 600.0, 0.0),
        "P4_repeated_pulsed": np.where(
            ((t_s >= 0.0) & (t_s < 300.0)) | ((t_s >= 1200.0) & (t_s < 1500.0)) | ((t_s >= 2400.0) & (t_s < 2700.0)),
            (6.0 * w) / 300.0,
            0.0,
        ),
        "P5_matched_total_dose_fast": np.where((t_s >= 0.0) & (t_s < 900.0), total_mg / 900.0, 0.0),
        "P6_steady_state_plus_recovery": np.where(t_s < 1800.0, (0.58 * w) / 60.0, np.where(t_s < 3600.0, (0.32 * w) / 60.0, 0.0)),
    }
    # 5-parameter sensitivity over (log EC50, log hill_n, log lam_add, log tau_sg, log k_e0)
    eta0 = jnp.log(jnp.array([cal_p["ec50_ug_ml"], cal_p["hill_n"], cal_p["nmm_lambda_max_add"], cal_p["tau_slow_gain"], 0.456], dtype=jnp.float64))

    def _obs_proto(eta5: jax.Array, u_j: jax.Array) -> jax.Array:
        ec50, hn, lam_add, tau_sg, ke0 = jnp.exp(eta5)
        pk_p = make_macaque_pk_params_exact(w, k_e0_per_min=float(0.456))
        # Differentiable PK scan with variable k_e0
        A = jnp.asarray(pk_p.rate_matrix_per_s, dtype=jnp.float64)
        V1 = jnp.asarray(pk_p.volumes_L[0], dtype=jnp.float64)
        ke0_s = ke0 / 60.0

        def _pk_step(st, u):
            c = st[:3]
            ce = st[3]
            dc = jnp.matmul(A, c).at[0].add(u / V1)
            dce = ke0_s * (c[0] - ce)
            # 6 substeps of 5 s for stability
            def _sub(y, _):
                cy = y[:3]
                cey = y[3]
                dcy = jnp.matmul(A, cy).at[0].add(u / V1)
                dcey = ke0_s * (cy[0] - cey)
                return y + 5.0 * jnp.concatenate([dcy, jnp.atleast_1d(dcey)]), None

            st_n, _ = jax.lax.scan(_sub, st, None, length=6)
            return st_n, st_n[3]

        _, ce_tr = jax.lax.scan(_pk_step, jnp.zeros((4,), dtype=jnp.float64), u_j)
        occ = hill_occupancy(ce_tr, ec50, hn, 1.0)
        lam = 1.0 + lam_add * occ
        # Reduced smooth cortical rate & timescale proxy observables
        rate_proxy = 5.5 - 3.8 * (lam - 1.0) / (0.6 + (lam - 1.0))
        tau_proxy = 30.0 * (1.0 + tau_sg * (lam - 1.0))
        return jnp.concatenate([rate_proxy[::3] / 0.5, tau_proxy[::3] / 5.0])

    @jax.jit
    def _jac_proto(e, u_j):
        return jax.jacfwd(_obs_proto)(e, u_j)

    fishers = {}
    single_rank = {}
    for pname, u in protos.items():
        j = np.asarray(_jac_proto(eta0, jnp.asarray(u)), dtype=np.float64)
        f = j.T @ j
        fishers[pname] = f
        eigs = np.linalg.eigvalsh(f)
        rk = int(np.sum(eigs > 1e-8 * max(float(eigs[-1]), 1.0)))
        single_rank[pname] = {
            "rank_of_5": rk,
            "logdet_F": float(np.sum(np.log(np.maximum(eigs, 1e-300)))) if rk == 5 else None,
            "lam_min_F": float(eigs[0]),
            "tr_inv_F": float(np.trace(np.linalg.inv(f))) if rk == 5 else None,
        }

    pair_rows = []
    for p1, p2 in itertools.combinations(sorted(protos.keys()), 2):
        f2 = fishers[p1] + fishers[p2]
        eigs = np.linalg.eigvalsh(f2)
        rk = int(np.sum(eigs > 1e-8 * max(float(eigs[-1]), 1.0)))
        pair_rows.append({
            "pair": [p1, p2],
            "rank_of_5": rk,
            "logdet_F": float(np.sum(np.log(np.maximum(eigs, 1e-300)))) if rk == 5 else -1e9,
            "lam_min_F": float(eigs[0]),
            "tr_inv_F": float(np.trace(np.linalg.inv(f2))) if rk == 5 else 1e9,
        })

    return {
        "model_basis": "reduced_proxy_oed (analytic smooth rate/tau proxy, not 4-region NMM Jacobian)",
        "params": ["log_ec50", "log_hill_n", "log_lam_add", "log_tau_slow_gain", "log_ke0"],
        "single_protocols": single_rank,
        "best_pair_D_optimal": max(pair_rows, key=lambda r: r["logdet_F"]),
        "best_pair_E_optimal": max(pair_rows, key=lambda r: r["lam_min_F"]),
        "best_pair_A_optimal": min(pair_rows, key=lambda r: r["tr_inv_F"]),
    }


def main() -> None:
    t0 = time.time()
    s3 = json.loads((RES_DIR / "propofol_stage3_multiscale_calibration_v1.json").read_text())
    cal_p = dict(s3["calibrated_params"])
    ce_loc = float(s3["pk_summary"]["nhp1_mean_maint_ce_ug_ml"])

    part_a1 = _part_a1_lit_audit()
    part_a2, part_a3 = _part_a2_dynamic_tc_and_a3_eeg(cal_p, ce_loc)
    part_c1 = _part_c1_propofol_oed(cal_p)

    payload = {
        "schema_version": "jaxfne_research.propofol_lane_a_audit_and_dynamic_tc.v1",
        "programme": "SCI-PROPOFOL-MULTISCALE",
        "jaxfne_sha": git_head(JAXFNE_ROOT),
        "research_sha": git_head(REPO_ROOT),
        "jaxfne_file": str(jaxfne.__file__),
        "disclaimer": "Exploratory macaque-model analysis only. NOT primary experimental-data fitting or human clinical prediction.",
        "elapsed_s": float(time.time() - t0),
        "part_a1_literature_target_audit": part_a1,
        "part_a2_biophys_tc_vs_matched_dc": part_a2,
        "part_a3_eeg_vs_lfp_qualification": part_a3,
        "part_c1_propofol_oed_ranking": part_c1,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"WROTE {OUT_PATH} in {payload['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
