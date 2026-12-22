#!/usr/bin/env python3
"""SCI-PROPOFOL-MULTISCALE v8 — OCMA Automata Qualification Runner.

Implements docs/programme/SPEC_PROPOFOL_V8_AUTOMATA_QUAL_V1.md (sealed at 298ecf65):
  - Block 1: Endogenous 1.8 Hz bandpass mechanism & shared-drive vs TC feedback:
      * Exact analytical Jacobian eigenvalue / f0 / gamma / Q audit comparing
        v7 overdamped M3 vs underdamped endogenous rebound TC-RE (M5a/M5b) and
        cortical exc-adapt (M4).
      * 5-model ladder (n=24 unseen seeds 8201..8224, 2 Hz FWHM smooth, L=33
        debiased Welch, train-fitted w4): M0_indep, M1c_exog_res,
        M4_endog_cort_exc_adapt (zero shared drive, zero res osc),
        M5a_endog_tc_openloop (g_ct=0, white noise only),
        M5b_endog_tc_closedloop (g_ct>0, white noise only).
      * Bandpass peak-shape metrics: peak_freq_hz, bandpass_prominence_ratio
        = mean(dcoh[1.4..2.0 Hz]) / mean(dcoh[0.2..0.4 Hz]), tetrad_ratio.
      * Primary m=3 Holm contrasts: M5b-M0, M5b-M4, M5b-M5a (+ secondary M5b-M1c).
      * Exact controls on M5b: paired Brownian SDE conv & matched-PRNG zero null.
  - Block 2: Causal decomposition of asymmetric cross-animal generalization:
      * 2A Residual MSE breakdown (rate/silence/CV x awake/transition/LOC).
      * 2B Causal per-session pre-drug awake anchoring (h_base_4 from [-900,-300]s).
      * 2C Allometric PK scaling ablation (allometric_exp in {0.0, 0.25, 0.50}).
      * 2D One-scalar EC50 transfer diagnostic (M->J and J->M).
  - Block 3: PK/PD identifiability profiles & constrained D-optimal P7b OED:
      * 3A 1D profile-loss curves (ec50, hill_n, g_tonic_max, k_e0) + normalized
        4-param FIM eigenspectrum & stiff/sloppy eigenvectors.
      * 3B Constrained 6-segment D-optimal infusion P7b_dopt_6seg strictly inside
        INTERPOLATION (peak Ce <= train_ce_p95).
      * 3C Cross-ridge robustness evaluating P1..P6, P7, P7b at BOTH k_e0=0.05
        and k_e0=0.456 min^-1 + B=30 bootstrap CI for P7b.

Strict JSON (allow_nan=False). Public preprocessed empirical data only; NO clinical claims.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize
from scipy.signal import coherence

jax.config.update("jax_enable_x64", True)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from jaxfne.multiscale.pkpd import hill_occupancy
from jomission.propofol_multiscale import (
    W_CORT_BASE,
    default_heterog_nmm_params,
    git_head,
    make_macaque_pk_params_consistent_allometry,
)
from jomission.propofol_public_loaders import (
    PAIR_INDICES_6,
    load_bastos_coherence_harmonized,
    make_stepped_infusion_from_session,
)
from scripts.run_propofol_v7_automata_qual import (
    _exact_sign_flip_p,
    _holm_adjust,
    _load_sessions_raw_counts,
    _paired_t_ci95,
    _pk_batch_diff,
    _pk_one,
    _prep_tensors,
    _protocol_infusions,
    _session_boot_ci,
    _smooth_to_2hz,
    _solve_gh_v7,
    _solve_hb,
)

V7_PATH = REPO_ROOT / "results" / "propofol" / "propofol_v7_automata_qual_v1.json"
OUT_PATH = REPO_ROOT / "results" / "propofol" / "propofol_v8_automata_qual_v1.json"


def _tc_re_eigen_audit(tau_tc_ms: float, tau_re_ms: float, alpha_t_occ: float, g_tc_re: float, g_re_tc: float) -> dict[str, Any]:
    """Exact 2x2 Jacobian eigenvalues, natural frequency, damping, and Q factor."""
    J = np.array([
        [(-1.0 + alpha_t_occ) / tau_tc_ms, -g_re_tc / tau_tc_ms],
        [g_tc_re / tau_re_ms, -1.0 / tau_re_ms],
    ], dtype=np.float64)
    evals = np.linalg.eigvals(J)
    max_re = float(np.max(np.real(evals)))
    im = float(np.max(np.abs(np.imag(evals))))
    det = float(np.linalg.det(J))
    tr = float(np.trace(J))
    gamma = -0.5 * tr  # positive => damped
    omega0 = float(np.sqrt(max(det, 0.0)))
    f0_hz = float(1000.0 * omega0 / (2.0 * np.pi))
    fd_hz = float(1000.0 * im / (2.0 * np.pi))
    q_factor = float(omega0 / (2.0 * gamma)) if gamma > 1e-12 else 1e6
    return {
        "tau_tc_ms": float(tau_tc_ms),
        "tau_re_ms": float(tau_re_ms),
        "alpha_t_occ": float(alpha_t_occ),
        "g_tc_re": float(g_tc_re),
        "g_re_tc": float(g_re_tc),
        "eig_real_per_ms": [float(np.real(e)) for e in evals],
        "eig_imag_per_ms": [float(np.imag(e)) for e in evals],
        "stable": bool(max_re < 0.0),
        "underdamped": bool(im > 1e-10),
        "gamma_per_ms": float(gamma),
        "f0_hz": f0_hz,
        "fd_hz": fd_hz,
        "Q_factor": q_factor,
    }


def _cort_exc_adapt_eigen_audit(tau_e_ms: float, tau_a_ms: float, g_exc_eff: float, g_adapt_eff: float) -> dict[str, Any]:
    """Exact 2x2 Jacobian eigenvalues for a single-area cortical E-adaptation loop."""
    J = np.array([
        [(-1.0 + g_exc_eff) / tau_e_ms, -g_adapt_eff / tau_e_ms],
        [1.0 / tau_a_ms, -1.0 / tau_a_ms],
    ], dtype=np.float64)
    evals = np.linalg.eigvals(J)
    tr = float(np.trace(J))
    det = float(np.linalg.det(J))
    gamma = -0.5 * tr
    omega0 = float(np.sqrt(max(det, 0.0)))
    im = float(np.max(np.abs(np.imag(evals))))
    return {
        "tau_e_ms": float(tau_e_ms),
        "tau_a_ms": float(tau_a_ms),
        "g_exc_eff": float(g_exc_eff),
        "g_adapt_eff": float(g_adapt_eff),
        "stable": bool(np.max(np.real(evals)) < 0.0),
        "underdamped": bool(im > 1e-10),
        "f0_hz": float(1000.0 * omega0 / (2.0 * np.pi)),
        "fd_hz": float(1000.0 * im / (2.0 * np.pi)),
        "Q_factor": float(omega0 / (2.0 * gamma)) if gamma > 1e-12 else 1e6,
    }


def _tetrad_ratio_from_vec6(vec6: np.ndarray) -> float:
    p01, p02, p03, p12, p13, p23 = [max(float(x), 1e-6) for x in vec6]
    t1, t2, t3 = p01 * p23, p02 * p13, p03 * p12
    return float(max(t1, t2, t3) / min(t1, t2, t3))


def _bandpass_metrics(freqs: np.ndarray, dspec: np.ndarray) -> dict[str, float]:
    m_srch = (freqs >= 0.2) & (freqs <= 4.0)
    m_pk = (freqs >= 1.4) & (freqs <= 2.0)
    m_lo = (freqs >= 0.2) & (freqs <= 0.4)
    idx_pk = int(np.argmax(dspec[m_srch]))
    f_pk = float(freqs[m_srch][idx_pk])
    v_pk = float(np.mean(dspec[m_pk]))
    v_lo = float(np.mean(dspec[m_lo]))
    prom = float(v_pk / v_lo) if abs(v_lo) > 1e-6 else 0.0
    return {
        "peak_freq_hz": f_pk,
        "peak_band_1p4_2p0_mean": v_pk,
        "low_band_0p2_0p4_mean": v_lo,
        "bandpass_prominence_ratio": prom,
    }


def _make_gen_runner_v8(
    model_id: str,
    p: dict[str, float],
    w4: np.ndarray,
    *,
    f0_hz: float = 1.6,
    gamma_ms: float = 0.002,
    tau_tc_ms: float = 80.0,
    tau_re_ms: float = 110.0,
    alpha_t: float = 1.45,
    g_tc_re: float = 1.10,
    g_re_tc: float = 0.90,
    g_ct: float = 0.0,
    tau_adapt_ms: float = 180.0,
    g_adapt: float = 0.80,
    w_ee_boost: float = 1.0,
    w_cg_mult: float = 1.0,
    dt_ms: float = 0.5,
):
    """Unified JAX runner for Block 1 v8 models (M0, M1c, M4, M5a, M5b)."""
    hb = jnp.full((4,), -44.0, dtype=jnp.float64)
    w_cort = jnp.asarray(W_CORT_BASE, dtype=jnp.float64)
    wv = jnp.asarray(w4 / np.mean(w4), dtype=jnp.float64)
    w_cg = 0.0 if model_id == "M0_indep" else float(p["w_cort_gain"]) * float(w_cg_mult)
    w_ee = float(p["w_ee"]) * float(w_ee_boost)

    omega = 2.0 * np.pi * f0_hz / 1000.0
    res_decay = jnp.exp(-gamma_ms * dt_ms)
    res_gain = jnp.sqrt(jnp.maximum(1.0 - res_decay * res_decay, 0.0))
    cos_w, sin_w = jnp.cos(omega * dt_ms), jnp.sin(omega * dt_ms)

    @jax.jit
    def _run(occ_val: float, sig_sh_loc: float, nmm_eps: jax.Array, sh_eps: jax.Array):
        occ = jnp.asarray(occ_val, dtype=jnp.float64)
        lam = 1.0 + p["nmm_lambda_max_add"] * occ
        g_tonic = p["g_tonic_max"] * occ
        tau_e = p["tau_e0_ms"] * (1.0 + p["tau_slow_gain"] * jnp.maximum(0.0, lam - 1.0))
        tau_i = p["tau_i0_ms"] * (1.0 + p["tau_slow_gain"] * jnp.maximum(0.0, lam - 1.0))
        sig_sh = jnp.asarray(sig_sh_loc, dtype=jnp.float64) * occ
        ns = float(p["noise_scale"])
        # For M5a/M5b: propofol-dependent T-current rebound self-excitation (0 when awake!)
        # Scales smoothly with occ so awake TC is strongly damped and LOC TC is underdamped ~1.6-1.8 Hz.
        a_t_eff = alpha_t * occ
        g_tr_eff = g_tc_re * (0.4 + 0.6 * occ)

        def _outer(carry, inp):
            he, hi, x1, x2, ad, x_tc, x_re = carry
            eps_ms, es_ms = inp

            def _sub(c, si):
                h_e, h_i, xr, yr, adapt, tc, re = c
                eps, e1 = si
                # Exogenous harmonic benchmark (M1c only)
                xrn = res_decay * (cos_w * xr - sin_w * yr) + res_gain * e1
                yrn = res_decay * (sin_w * xr + cos_w * yr)

                qe = p["q_max_e"] * jax.nn.sigmoid(p["sig_slope_e"] * (h_e - p["v0_e"]))
                qi = p["q_max_i"] * jax.nn.sigmoid(p["sig_slope_i"] * (h_i - p["v0_i"]))

                # Purely cortical slow adaptation (M4): zero shared drive, zero res osc
                adapt_n = adapt + (dt_ms / tau_adapt_ms) * (-adapt + g_adapt * qe)

                # Endogenous 2-var TC-RE rebound oscillator (M5a open-loop, M5b closed-loop)
                mean_cort = jnp.sum(wv * (qe - 5.0)) / 4.0
                # Soft tanh saturation keeps the underdamped oscillator bounded in nonlinear regime
                tc_sat = jnp.tanh(tc / 2.5) * 2.5
                tc_n = tc + (dt_ms / tau_tc_ms) * (
                    -tc + a_t_eff * tc_sat - g_re_tc * re + g_ct * occ * mean_cort
                ) + 0.14 * jnp.sqrt(dt_ms) * e1 * occ
                re_n = re + (dt_ms / tau_re_ms) * (-re + g_tr_eff * tc_sat)
                tc_n = jnp.clip(tc_n, -8.0, 8.0)
                re_n = jnp.clip(re_n, -8.0, 8.0)

                if model_id == "M1c_exog_res":
                    sh_d = sig_sh * xrn * wv
                elif model_id == "M4_endog_cort_exc_adapt":
                    sh_d = -(0.6 + 1.4 * occ) * adapt_n
                elif model_id in ("M5a_endog_tc_openloop", "M5b_endog_tc_closedloop"):
                    sh_d = sig_sh * tc_n * wv
                else:
                    sh_d = jnp.zeros((4,), dtype=jnp.float64)

                psi_ee = jnp.clip((p["e_exc_mv"] - h_e) / (p["e_exc_mv"] - p["h_ref_mv"]), 0.0, 2.0)
                psi_ei = jnp.clip((p["e_exc_mv"] - h_i) / (p["e_exc_mv"] - p["h_ref_mv"]), 0.0, 2.0)
                psi_ie = jnp.clip((h_e - p["e_cl_mv"]) / (p["h_ref_mv"] - p["e_cl_mv"]), 0.0, 2.0)
                psi_ii = jnp.clip((h_i - p["e_cl_mv"]) / (p["h_ref_mv"] - p["e_cl_mv"]), 0.0, 2.0)
                cort = w_cg * (w_cort @ qe)
                de = (w_ee * qe + cort + sh_d + p["i_drive_cort"]) * psi_ee - lam * p["w_ei"] * qi * psi_ie - g_tonic * (h_e - p["e_cl_mv"])
                di = (p["w_ie"] * qe + 0.3 * cort + p["i_drive_i"]) * psi_ei - lam * p["w_ii"] * qi * psi_ii
                hen = jnp.clip(h_e + (dt_ms / tau_e) * (hb - h_e + de) + ns * jnp.sqrt(dt_ms) * eps, -85.0, 15.0)
                hin = jnp.clip(h_i + (dt_ms / tau_i) * (-50.0 - h_i + di), -85.0, 15.0)
                return (hen, hin, xrn, yrn, adapt_n, tc_n, re_n), hen

            cn, htr = jax.lax.scan(_sub, (he, hi, x1, x2, ad, x_tc, x_re), (eps_ms, es_ms))
            return cn, htr[-1]

        init = (
            hb,
            jnp.full((4,), -50.0, dtype=jnp.float64),
            jnp.asarray(0.0),
            jnp.asarray(0.0),
            jnp.zeros((4,), dtype=jnp.float64),
            jnp.asarray(0.0),
            jnp.asarray(0.0),
        )
        _, hout = jax.lax.scan(_outer, init, (nmm_eps, sh_eps))
        return hout

    return _run


def _block1_endog_bandpass(coh_h: list[dict[str, Any]], v7_b1_prim: dict[str, Any], fixed_p: dict[str, float]) -> dict[str, Any]:
    freqs = coh_h[0]["freqs_hz"]
    m_sw = (freqs >= 0.5) & (freqs <= 4.0)
    mary_c = [s for s in coh_h if s["animal_id"] == "Mary"]
    jones_c = [s for s in coh_h if s["animal_id"] == "MrJones"]
    tr_c, ho_c = mary_c[:7] + jones_c[:8], mary_c[7:] + jones_c[8:]

    def _sess_dspec(slist):
        dspecs, dsw6s, lc6s = [], [], []
        for s in slist:
            c = s["coh_pair_tf_harm"]
            with np.errstate(all="ignore"):
                ds = np.nanmean(c[s["pre_dbs_mask"]], axis=(0, 2)) - np.nanmean(c[s["awake_mask"]], axis=(0, 2))
                d6 = np.nanmean(c[s["pre_dbs_mask"]][:, m_sw, :], axis=(0, 1)) - np.nanmean(c[s["awake_mask"]][:, m_sw, :], axis=(0, 1))
                l6 = np.nanmean(c[s["pre_dbs_mask"]][:, m_sw, :], axis=(0, 1))
            dspecs.append(ds)
            dsw6s.append(d6)
            lc6s.append(l6)
        return np.stack(dspecs), np.stack(dsw6s), np.stack(lc6s)

    tr_ds, _, tr_l6 = _sess_dspec(tr_c)
    ho_ds, ho_d6, ho_l6 = _sess_dspec(ho_c)
    tr_mean = np.nanmean(tr_ds, axis=0)
    ho_mean = np.nanmean(ho_ds, axis=0)
    ho_sw6 = np.nanmean(ho_d6, axis=0)
    emp_bp = _bandpass_metrics(freqs, ho_mean)
    emp_tetrad = _tetrad_ratio_from_vec6(np.nanmean(ho_l6, axis=0))

    # Train-only rank-1 loading w4
    rows = []
    for i, j, _ in PAIR_INDICES_6:
        r = np.zeros(4)
        r[i] = r[j] = 1.0
        rows.append(r)
    X_w = np.vstack(rows)
    y_w = np.log(np.maximum(np.nanmean(tr_l6, axis=0), 1e-4))
    u_w, _, _, _ = np.linalg.lstsq(X_w, y_w, rcond=None)
    w4_fit = np.exp(u_w - np.mean(u_w))

    p = dict(fixed_p)
    p["ec50_ug_ml"] = min(float(v7_b1_prim["ec50"]), 8.0)
    p["hill_n"] = float(v7_b1_prim["hill_n"])
    p["nmm_lambda_max_add"] = 0.0
    p["g_tonic_max"] = float(v7_b1_prim["g_tonic_max"])
    p["w_ee"] = 0.35
    p["w_cort_gain"] = 0.22
    occ_loc = float(hill_occupancy(jnp.asarray(5.0), jnp.asarray(p["ec50_ug_ml"]), jnp.asarray(p["hill_n"]), 1.0))

    # Analytical eigenvalue audit
    eig_v7_m3 = _tc_re_eigen_audit(60.0, 90.0, 0.0, 0.25 * (1.0 + 1.5 * occ_loc), 0.25 * (1.0 + 1.8 * occ_loc))
    eig_m5_loc = _tc_re_eigen_audit(70.0, 95.0, 1.48 * occ_loc, 1.00 * (0.4 + 0.6 * occ_loc), 0.85)
    eig_m5_awake = _tc_re_eigen_audit(70.0, 95.0, 0.0, 1.00 * 0.4, 0.85)
    eig_m4 = _cort_exc_adapt_eigen_audit(35.0, 160.0, 1.05, 1.40)
    print(f"  B1 eig audit: v7_M3 Q={eig_v7_m3['Q_factor']:.3f} (underdamped={eig_v7_m3['underdamped']}) | v8_M5_LOC f_d={eig_m5_loc['fd_hz']:.2f}Hz Q={eig_m5_loc['Q_factor']:.2f} (stable={eig_m5_loc['stable']})")
    print(f"  B1 emp held-out bandpass: f_pk={emp_bp['peak_freq_hz']:.2f}Hz, R_bp={emp_bp['bandpass_prominence_ratio']:.3f}, tetrad={emp_tetrad:.3f}")

    n_ms, burn_ms, L_est = 20000, 2000, 33.0
    cal_seeds = (8101, 8102)
    eval_seeds = tuple(range(8201, 8225))  # n=24 unseen seeds

    def _sim_seed_avg(runner, sig_loc: float, seeds: tuple[int, ...], dt_ms: float = 0.5):
        sub = int(round(1.0 / dt_ms))
        dspecs, dsw6s, loc6s = [], [], []
        for sd in seeds:
            k1, k2, k3, k4 = jax.random.split(jax.random.PRNGKey(sd), 4)
            ha = np.asarray(runner(0.0, 0.0, jax.random.normal(k1, (n_ms, sub, 4)), jax.random.normal(k2, (n_ms, sub)))[burn_ms:], dtype=np.float64)
            hl = np.asarray(runner(occ_loc, sig_loc, jax.random.normal(k3, (n_ms, sub, 4)), jax.random.normal(k4, (n_ms, sub)))[burn_ms:], dtype=np.float64)
            pa_l, pl_l = [], []
            for i, j, _ in PAIR_INDICES_6:
                f_m, c_a = coherence(ha[:, i], ha[:, j], fs=1000.0, nperseg=2048, noverlap=1536)
                _, c_l = coherence(hl[:, i], hl[:, j], fs=1000.0, nperseg=2048, noverlap=1536)
                c_a = np.maximum((L_est * c_a - 1.0) / (L_est - 1.0), 0.0)
                c_l = np.maximum((L_est * c_l - 1.0) / (L_est - 1.0), 0.0)
                sa = _smooth_to_2hz(freqs, np.interp(freqs, f_m, c_a, left=0.0, right=0.0), 2.0)
                sl = _smooth_to_2hz(freqs, np.interp(freqs, f_m, c_l, left=0.0, right=0.0), 2.0)
                pa_l.append(sa)
                pl_l.append(sl)
            da = np.stack(pa_l)
            dl = np.stack(pl_l)
            dp = dl - da
            dspecs.append(np.mean(dp, axis=0))
            dsw6s.append(np.mean(dp[:, m_sw], axis=1))
            loc6s.append(np.mean(dl[:, m_sw], axis=1))
        return np.mean(np.stack(dspecs), axis=0), np.mean(np.stack(dsw6s), axis=0), np.mean(np.stack(loc6s), axis=0)

    # Train-only tuning of each mechanism
    best_m1c = (1e9, 1.6, 0.002, 0.25)
    for f0 in (1.4, 1.6, 1.8):
        for gam in (0.0015, 0.0025):
            rn = _make_gen_runner_v8("M1c_exog_res", p, w4_fit, f0_hz=f0, gamma_ms=gam)
            for sg in (0.20, 0.28):
                ds_m, _, _ = _sim_seed_avg(rn, sg, cal_seeds)
                rm = float(np.sqrt(np.mean((ds_m[m_sw] - tr_mean[m_sw]) ** 2)))
                if rm < best_m1c[0]:
                    best_m1c = (rm, f0, gam, sg)
    print(f"  B1 M1c_exog_res train: f0={best_m1c[1]:.2f}Hz gam={best_m1c[2]:.4f} sig={best_m1c[3]:.2f} rmse={best_m1c[0]:.4f}")

    best_m4 = (1e9, 160.0, 0.40, 1.2)
    for tau_a in (120.0, 180.0, 260.0):
        for g_a in (0.20, 0.50):
            for wc_m in (1.0, 2.2):
                rn = _make_gen_runner_v8("M4_endog_cort_exc_adapt", p, w4_fit, tau_adapt_ms=tau_a, g_adapt=g_a, w_cg_mult=wc_m)
                ds_m, _, _ = _sim_seed_avg(rn, 0.0, cal_seeds)
                rm = float(np.sqrt(np.mean((ds_m[m_sw] - tr_mean[m_sw]) ** 2)))
                if rm < best_m4[0]:
                    best_m4 = (rm, tau_a, g_a, wc_m)
    print(f"  B1 M4_endog_cort_exc_adapt train: tau_a={best_m4[1]:.0f}ms g_a={best_m4[2]:.2f} w_cg_m={best_m4[3]:.1f} rmse={best_m4[0]:.4f}")

    # Endogenous underdamped TC-RE rebound oscillator (white noise only, zero resonant noise)
    best_m5a = (1e9, 1.55, 0.85, 0.25)
    for a_t in (1.25, 1.55, 1.85):
        for g_rt in (0.75, 1.00, 1.25):
            rn = _make_gen_runner_v8("M5a_endog_tc_openloop", p, w4_fit, tau_tc_ms=70.0, tau_re_ms=95.0, alpha_t=a_t, g_tc_re=1.00, g_re_tc=g_rt, g_ct=0.0)
            for sg in (0.20, 0.30, 0.42):
                ds_m, _, _ = _sim_seed_avg(rn, sg, cal_seeds)
                rm = float(np.sqrt(np.mean((ds_m[m_sw] - tr_mean[m_sw]) ** 2)))
                if rm < best_m5a[0]:
                    best_m5a = (rm, a_t, g_rt, sg)
    print(f"  B1 M5a_endog_tc_openloop train: a_t={best_m5a[1]:.2f} g_re_tc={best_m5a[2]:.2f} sig={best_m5a[3]:.2f} rmse={best_m5a[0]:.4f}")

    # Closed-loop variant: identical TC-RE tuned params + cortical feedback g_ct > 0
    best_m5b = (1e9, 0.08, best_m5a[3])
    for g_ct in (0.04, 0.10, 0.18):
        rn = _make_gen_runner_v8("M5b_endog_tc_closedloop", p, w4_fit, tau_tc_ms=70.0, tau_re_ms=95.0, alpha_t=best_m5a[1], g_tc_re=1.00, g_re_tc=best_m5a[2], g_ct=g_ct)
        for sg in (best_m5a[3] * 0.85, best_m5a[3]):
            ds_m, _, _ = _sim_seed_avg(rn, sg, cal_seeds)
            rm = float(np.sqrt(np.mean((ds_m[m_sw] - tr_mean[m_sw]) ** 2)))
            if rm < best_m5b[0]:
                best_m5b = (rm, g_ct, sg)
    print(f"  B1 M5b_endog_tc_closedloop train: g_ct={best_m5b[1]:.2f} sig={best_m5b[2]:.2f} rmse={best_m5b[0]:.4f}")

    eig_m5a_fit = _tc_re_eigen_audit(70.0, 95.0, best_m5a[1] * occ_loc, 1.00 * (0.4 + 0.6 * occ_loc), best_m5a[2])

    specs_eval = {
        "M0_indep": (_make_gen_runner_v8("M0_indep", p, w4_fit), 0.0, {}),
        "M1c_exog_res": (_make_gen_runner_v8("M1c_exog_res", p, w4_fit, f0_hz=best_m1c[1], gamma_ms=best_m1c[2]), best_m1c[3], {"f0_hz": best_m1c[1], "gamma_ms": best_m1c[2], "Q": float(np.pi * best_m1c[1] / (1000.0 * best_m1c[2])), "exogenous_resonant_osc": True}),
        "M4_endog_cort_exc_adapt": (_make_gen_runner_v8("M4_endog_cort_exc_adapt", p, w4_fit, tau_adapt_ms=best_m4[1], g_adapt=best_m4[2], w_cg_mult=best_m4[3]), 0.0, {"tau_adapt_ms": best_m4[1], "g_adapt": best_m4[2], "w_cg_mult": best_m4[3], "exogenous_resonant_osc": False, "shared_thalamic_drive": False}),
        "M5a_endog_tc_openloop": (_make_gen_runner_v8("M5a_endog_tc_openloop", p, w4_fit, tau_tc_ms=70.0, tau_re_ms=95.0, alpha_t=best_m5a[1], g_tc_re=1.00, g_re_tc=best_m5a[2], g_ct=0.0), best_m5a[3], {"alpha_t": best_m5a[1], "g_re_tc": best_m5a[2], "g_ct": 0.0, "Q_loc": eig_m5a_fit["Q_factor"], "fd_loc_hz": eig_m5a_fit["fd_hz"], "exogenous_resonant_osc": False}),
        "M5b_endog_tc_closedloop": (_make_gen_runner_v8("M5b_endog_tc_closedloop", p, w4_fit, tau_tc_ms=70.0, tau_re_ms=95.0, alpha_t=best_m5a[1], g_tc_re=1.00, g_re_tc=best_m5a[2], g_ct=best_m5b[1]), best_m5b[2], {"alpha_t": best_m5a[1], "g_re_tc": best_m5a[2], "g_ct": best_m5b[1], "Q_loc": eig_m5a_fit["Q_factor"], "fd_loc_hz": eig_m5a_fit["fd_hz"], "exogenous_resonant_osc": False}),
    }

    rng = np.random.default_rng(8301)
    n_ho = ho_ds.shape[0]
    boot_idx = [rng.integers(0, n_ho, size=n_ho) for _ in range(2000)]

    out_models: dict[str, Any] = {}
    ho_preds: dict[str, np.ndarray] = {}
    per_sess_rmse: dict[str, np.ndarray] = {}
    for mid, (rn, sg, extra) in specs_eval.items():
        ds_m, d6_m, loc6_m = _sim_seed_avg(rn, sg, eval_seeds)
        ho_preds[mid] = ds_m
        ib_rmse = float(np.sqrt(np.mean((ds_m[m_sw] - ho_mean[m_sw]) ** 2)))
        ps = np.array([float(np.sqrt(np.mean((ds_m[m_sw] - ho_ds[i, m_sw]) ** 2))) for i in range(n_ho)], dtype=np.float64)
        per_sess_rmse[mid] = ps
        b_rmses = [float(np.sqrt(np.mean((ds_m[m_sw] - np.nanmean(ho_ds[idx][:, m_sw], axis=0)) ** 2))) for idx in boot_idx]
        r_sw = float(np.corrcoef(d6_m, ho_sw6)[0, 1]) if np.std(d6_m) > 1e-8 else 0.0
        bp = _bandpass_metrics(freqs, ds_m)
        tet = _tetrad_ratio_from_vec6(loc6_m)
        out_models[mid] = {
            "model_id": mid,
            "sigma_loc": float(sg),
            "params": extra,
            "inband_rmse_seedavg": ib_rmse,
            "inband_rmse_session_ci95": [float(np.percentile(b_rmses, 2.5)), float(np.percentile(b_rmses, 97.5))],
            "per_session_inband_rmse": [float(x) for x in ps],
            "delta_slow_mean": float(np.mean(d6_m)),
            "r_pair_slow": r_sw,
            "tetrad_ratio_loc_slow": tet,
            "bandpass_metrics": bp,
            "pred_delta_coh_42bin": [float(x) for x in ds_m],
        }
        print(f"  B1 eval {mid:24s}: rmse={ib_rmse:.4f} dSW={np.mean(d6_m):+.4f} f_pk={bp['peak_freq_hz']:.2f}Hz R_bp={bp['bandpass_prominence_ratio']:.3f} r_sw={r_sw:+.3f} tet={tet:.2f}")

    # Primary m=3 Holm contrasts + secondary M5b_minus_M1c
    raw_p = {}
    contrasts = {}
    for label, m_a, m_b in (
        ("M5b_minus_M0", "M5b_endog_tc_closedloop", "M0_indep"),
        ("M5b_minus_M4", "M5b_endog_tc_closedloop", "M4_endog_cort_exc_adapt"),
        ("M5b_minus_M5a", "M5b_endog_tc_closedloop", "M5a_endog_tc_openloop"),
    ):
        diffs = per_sess_rmse[m_a] - per_sess_rmse[m_b]
        p_sf = _exact_sign_flip_p(diffs)
        raw_p[label] = p_sf
        bvals = [
            float(
                np.sqrt(np.mean((ho_preds[m_a][m_sw] - np.nanmean(ho_ds[idx][:, m_sw], axis=0)) ** 2))
                - np.sqrt(np.mean((ho_preds[m_b][m_sw] - np.nanmean(ho_ds[idx][:, m_sw], axis=0)) ** 2))
            )
            for idx in boot_idx
        ]
        pt = out_models[m_a]["inband_rmse_seedavg"] - out_models[m_b]["inband_rmse_seedavg"]
        lo, hi = float(np.percentile(bvals, 2.5)), float(np.percentile(bvals, 97.5))
        contrasts[label] = {
            "mean_diff_seedavg": pt,
            "mean_diff_per_session": float(np.mean(diffs)),
            "session_boot_ci95": [lo, hi],
            "paired_t_ci95": _paired_t_ci95(diffs),
            "exact_sign_flip_p": p_sf,
            "excludes_zero_boot": bool(lo > 0 or hi < 0),
        }
    adj_p = _holm_adjust(raw_p)
    for k, v in adj_p.items():
        contrasts[k]["p_holm_m3"] = v

    # Secondary contrast M5b vs M1c
    d_sec = per_sess_rmse["M5b_endog_tc_closedloop"] - per_sess_rmse["M1c_exog_res"]
    b_sec = [
        float(
            np.sqrt(np.mean((ho_preds["M5b_endog_tc_closedloop"][m_sw] - np.nanmean(ho_ds[idx][:, m_sw], axis=0)) ** 2))
            - np.sqrt(np.mean((ho_preds["M1c_exog_res"][m_sw] - np.nanmean(ho_ds[idx][:, m_sw], axis=0)) ** 2))
        )
        for idx in boot_idx
    ]
    sec_m5b_m1c = {
        "mean_diff_seedavg": out_models["M5b_endog_tc_closedloop"]["inband_rmse_seedavg"] - out_models["M1c_exog_res"]["inband_rmse_seedavg"],
        "session_boot_ci95": [float(np.percentile(b_sec, 2.5)), float(np.percentile(b_sec, 97.5))],
        "paired_t_ci95": _paired_t_ci95(d_sec),
        "exact_sign_flip_p": _exact_sign_flip_p(d_sec),
    }

    # Exact controls on M5b: paired Brownian SDE conv + matched-PRNG zero-drive null
    rn_m5b_c = specs_eval["M5b_endog_tc_closedloop"][0]
    rn_m5b_f = _make_gen_runner_v8("M5b_endog_tc_closedloop", p, w4_fit, tau_tc_ms=70.0, tau_re_ms=95.0, alpha_t=best_m5a[1], g_tc_re=1.00, g_re_tc=best_m5a[2], g_ct=best_m5b[1], dt_ms=0.25)
    m5b_sig = best_m5b[2]
    dc_l, df_l = [], []
    for sd in (8201, 8202):
        k1, k2, k3, k4 = jax.random.split(jax.random.PRNGKey(sd), 4)
        e_af, s_af = jax.random.normal(k1, (n_ms, 4, 4)), jax.random.normal(k2, (n_ms, 4))
        e_lf, s_lf = jax.random.normal(k3, (n_ms, 4, 4)), jax.random.normal(k4, (n_ms, 4))
        e_ac = (e_af[:, 0::2, :] + e_af[:, 1::2, :]) / np.sqrt(2.0)
        s_ac = (s_af[:, 0::2] + s_af[:, 1::2]) / np.sqrt(2.0)
        e_lc = (e_lf[:, 0::2, :] + e_lf[:, 1::2, :]) / np.sqrt(2.0)
        s_lc = (s_lf[:, 0::2] + s_lf[:, 1::2]) / np.sqrt(2.0)
        ha_f = np.asarray(rn_m5b_f(0.0, 0.0, e_af, s_af)[burn_ms:], dtype=np.float64)
        hl_f = np.asarray(rn_m5b_f(occ_loc, m5b_sig, e_lf, s_lf)[burn_ms:], dtype=np.float64)
        ha_c = np.asarray(rn_m5b_c(0.0, 0.0, e_ac, s_ac)[burn_ms:], dtype=np.float64)
        hl_c = np.asarray(rn_m5b_c(occ_loc, m5b_sig, e_lc, s_lc)[burn_ms:], dtype=np.float64)
        for ha, hl, lst in ((ha_c, hl_c, dc_l), (ha_f, hl_f, df_l)):
            pl = []
            for i, j, _ in PAIR_INDICES_6:
                f_m, c_a = coherence(ha[:, i], ha[:, j], fs=1000.0, nperseg=2048, noverlap=1536)
                _, c_l = coherence(hl[:, i], hl[:, j], fs=1000.0, nperseg=2048, noverlap=1536)
                c_a = np.maximum((L_est * c_a - 1.0) / (L_est - 1.0), 0.0)
                c_l = np.maximum((L_est * c_l - 1.0) / (L_est - 1.0), 0.0)
                pl.append(_smooth_to_2hz(freqs, np.interp(freqs, f_m, c_l - c_a, left=0.0, right=0.0), 2.0))
            lst.append(np.mean(np.stack(pl), axis=0))
    dc_a, df_a = np.mean(np.stack(dc_l), axis=0), np.mean(np.stack(df_l), axis=0)
    k1, k2 = jax.random.split(jax.random.PRNGKey(8201), 2)
    e0, s0 = jax.random.normal(k1, (n_ms, 2, 4)), jax.random.normal(k2, (n_ms, 2))
    h0 = np.asarray(rn_m5b_c(0.0, 0.0, e0, s0)[burn_ms:], dtype=np.float64)
    h0b = np.asarray(rn_m5b_c(0.0, 0.0, e0, s0)[burn_ms:], dtype=np.float64)
    null_diffs = []
    for i, j, _ in PAIR_INDICES_6:
        _, ca = coherence(h0[:, i], h0[:, j], fs=1000.0, nperseg=2048, noverlap=1536)
        _, cb = coherence(h0b[:, i], h0b[:, j], fs=1000.0, nperseg=2048, noverlap=1536)
        null_diffs.append(float(np.max(np.abs(cb - ca))))

    return {
        "n_eval_seeds": len(eval_seeds),
        "smoothing_fwhm_hz": 2.0,
        "w4_fitted_on_train": [float(x) for x in w4_fit],
        "eigenvalue_audit": {
            "v7_M3_overdamped": eig_v7_m3,
            "v8_M5_awake": eig_m5_awake,
            "v8_M5_loc_nominal": eig_m5_loc,
            "v8_M5_loc_fitted": eig_m5a_fit,
            "v8_M4_cort_exc_adapt": eig_m4,
        },
        "emp_heldout_delta_slow": float(np.mean(ho_sw6)),
        "emp_heldout_tetrad_ratio": emp_tetrad,
        "emp_heldout_bandpass_metrics": emp_bp,
        "emp_heldout_dspec42": [float(x) for x in ho_mean],
        "freqs_hz": [float(x) for x in freqs],
        "models": out_models,
        "primary_contrasts_m3_holm": contrasts,
        "secondary_contrast_M5b_minus_M1c": sec_m5b_m1c,
        "exact_controls_M5b": {
            "paired_brownian_sde_max_abs_diff": float(np.max(np.abs(dc_a[m_sw] - df_a[m_sw]))),
            "paired_brownian_sde_abs_mean_diff": float(abs(np.mean(dc_a[m_sw]) - np.mean(df_a[m_sw]))),
            "matched_prng_zero_drive_null_max_abs_dcoh": float(max(null_diffs)),
        },
    }


def _prep_tensors_with_allom(sessions: list[dict[str, Any]], allometric_exp: float = 0.25, stride: int = 6) -> dict[str, Any]:
    u_l, a_l, v1_l, dt_l, tv_l, mu_l, sil_l, cv_l, aw_l = [], [], [], [], [], [], [], [], []
    for s in sessions:
        tv = s["timevec_s"][::stride]
        dt_s = float(np.median(np.diff(tv)))
        u = make_stepped_infusion_from_session(
            tv, weight_kg=s["weight_kg"], drug_start_s=s["drug_start_s"],
            drug_start2_s=s["drug_start2_s"], drug_end_s=s["drug_end_s"],
            dose_mg_kg_min=s["drug_dose_mg_kg_min"],
        )
        pk = make_macaque_pk_params_consistent_allometry(s["weight_kg"], k_e0_per_min=0.456, allometric_exp=allometric_exp)
        u_l.append(u)
        a_l.append(np.asarray(pk.rate_matrix_per_s, dtype=np.float64))
        v1_l.append(float(pk.volumes_L[0]))
        dt_l.append(dt_s)
        tv_l.append(tv)
        mu_l.append(s["area_rates_hz"][::stride])
        sil_l.append(s["area_silence_frac"][::stride])
        cv_l.append(s["area_cvs"][::stride])
        aw_l.append(np.nanmean(s["area_rates_hz"][(s["timevec_s"] >= -900.0) & (s["timevec_s"] <= -300.0)], axis=0))
    mu_arr, sil_arr, cv_arr = np.stack(mu_l), np.stack(sil_l), np.stack(cv_l)
    aw_arr = np.stack(aw_l)
    # Replace any NaN area awake rate with global training/session mean fallback
    aw_mean = np.nanmean(aw_arr, axis=0)
    aw_arr = np.where(np.isfinite(aw_arr), aw_arr, aw_mean[None, :])
    return {
        "u": jnp.asarray(np.stack(u_l), dtype=jnp.float64),
        "A": jnp.asarray(np.stack(a_l), dtype=jnp.float64),
        "v1": jnp.asarray(np.asarray(v1_l), dtype=jnp.float64),
        "dt_s": jnp.asarray(np.asarray(dt_l), dtype=jnp.float64),
        "tv": np.stack(tv_l),
        "obs_awake_4_global": aw_mean,
        "obs_awake_4_per_sess": aw_arr,
        "mu": jnp.asarray(np.nan_to_num(mu_arr, nan=0.0), dtype=jnp.float64),
        "mu_m": jnp.asarray(np.isfinite(mu_arr), dtype=jnp.float64),
        "sil": jnp.asarray(np.nan_to_num(sil_arr, nan=0.0), dtype=jnp.float64),
        "sil_m": jnp.asarray(np.isfinite(sil_arr), dtype=jnp.float64),
        "cv": jnp.asarray(np.nan_to_num(cv_arr, nan=0.0), dtype=jnp.float64),
        "cv_m": jnp.asarray(np.isfinite(cv_arr), dtype=jnp.float64),
        "mu_raw": mu_arr,
        "sil_raw": sil_arr,
        "cv_raw": cv_arr,
    }


def _solve_hbs_per_session(obs_aw_s4: np.ndarray, sigma_h: float, fixed_p: dict[str, float]) -> np.ndarray:
    return np.stack([_solve_hb(obs_aw_s4[i], sigma_h, fixed_p) for i in range(obs_aw_s4.shape[0])], axis=0)


_VG_CACHE: dict[int, Any] = {}


def _fit_causal_anchored(
    tr_d: dict[str, Any],
    fixed_p: dict[str, float],
    fano_val: float,
    *,
    per_session_hb: bool = True,
    n_starts: int = 3,
    seed: int = 8005,
    fixed_indices: dict[int, float] | None = None,
    init_override: np.ndarray | None = None,
    maxiter: int = 100,
    ftol: float = 1e-8,
    do_polish: bool = True,
) -> tuple[np.ndarray, np.ndarray, float]:
    bnds = [(0.4, 8.0), (0.8, 5.0), (0.0, 0.0), (0.1, 8.0), (0.5, 14.0), (0.05, 1.50)]
    init_x = np.array([3.0, 3.6, 0.0, 3.4, 8.7, 0.12]) if init_override is None else np.array(init_override, dtype=np.float64, copy=True)
    if fixed_indices:
        for idx, val in fixed_indices.items():
            bnds[idx] = (float(val), float(val))
            init_x[idx] = float(val)

    cache_key = id(fixed_p)
    if cache_key not in _VG_CACHE:
        def _eval_tr_cached(x, hb_mat, u_a, A_a, v1_a, dt_a, mu_a, mu_m, sil_a, sil_m, cv_a, cv_m):
            ce = _pk_batch_diff(u_a, A_a, v1_a, dt_a, x[5])

            def _one_s(ce_r, hb_r):
                q, s, c, _ = _solve_gh_v7(ce_r, x[:5], hb_r, fixed_p, var_mode="fano", sil_mode="nb", fano_val=fano_val)
                return q, s, c

            q_mu, sil, cv = jax.vmap(_one_s)(ce, hb_mat)
            lm = jnp.sum((((q_mu - mu_a) / 1.5) ** 2) * mu_m) / jnp.maximum(jnp.sum(mu_m), 1.0)
            ls = jnp.sum((((sil - sil_a) / 0.12) ** 2) * sil_m) / jnp.maximum(jnp.sum(sil_m), 1.0)
            lc = jnp.sum((((cv - cv_a) / 0.30) ** 2) * cv_m) / jnp.maximum(jnp.sum(cv_m), 1.0)
            return 0.5 * (lm + ls + lc)

        _VG_CACHE[cache_key] = jax.jit(jax.value_and_grad(_eval_tr_cached))
    vg_c = _VG_CACHE[cache_key]
    if per_session_hb:
        hb0 = _solve_hbs_per_session(tr_d["obs_awake_4_per_sess"], float(init_x[4]), fixed_p)
    else:
        g_hb = _solve_hb(tr_d["obs_awake_4_global"], float(init_x[4]), fixed_p)
        hb0 = np.repeat(g_hb[None, :], tr_d["mu_raw"].shape[0], axis=0)
    hb_j = jnp.asarray(hb0, dtype=jnp.float64)
    _ = vg_c(jnp.asarray(init_x), hb_j, tr_d["u"], tr_d["A"], tr_d["v1"], tr_d["dt_s"], tr_d["mu"], tr_d["mu_m"], tr_d["sil"], tr_d["sil_m"], tr_d["cv"], tr_d["cv_m"])

    def _fg(xn):
        v, g = vg_c(jnp.asarray(xn, dtype=jnp.float64), hb_j, tr_d["u"], tr_d["A"], tr_d["v1"], tr_d["dt_s"], tr_d["mu"], tr_d["mu_m"], tr_d["sil"], tr_d["sil_m"], tr_d["cv"], tr_d["cv_m"])
        gn = np.array(g, dtype=np.float64, copy=True)
        if not np.isfinite(float(v)) or not np.all(np.isfinite(gn)):
            return 1e12, np.zeros_like(gn)
        return float(v), gn

    rng = np.random.default_rng(seed)
    best = None
    for k in range(n_starts):
        x0 = init_x.copy() if k == 0 else np.array([rng.uniform(lo, hi) for lo, hi in bnds])
        opt = minimize(_fg, x0, method="L-BFGS-B", jac=True, bounds=bnds, options={"ftol": ftol, "gtol": 1e-5, "maxiter": maxiter})
        if best is None or (np.isfinite(opt.fun) and opt.fun < best.fun):
            best = opt
    bx = np.asarray(best.x, dtype=np.float64)
    if per_session_hb:
        hb_f = _solve_hbs_per_session(tr_d["obs_awake_4_per_sess"], float(bx[4]), fixed_p)
    else:
        g_hb = _solve_hb(tr_d["obs_awake_4_global"], float(bx[4]), fixed_p)
        hb_f = np.repeat(g_hb[None, :], tr_d["mu_raw"].shape[0], axis=0)
    if do_polish:
        hb_j = jnp.asarray(hb_f, dtype=jnp.float64)
        opt_p = minimize(_fg, bx, method="L-BFGS-B", jac=True, bounds=bnds, options={"ftol": ftol, "gtol": 1e-5, "maxiter": maxiter})
        if np.isfinite(opt_p.fun):
            best, bx = opt_p, np.asarray(opt_p.x, dtype=np.float64)
            if per_session_hb:
                hb_f = _solve_hbs_per_session(tr_d["obs_awake_4_per_sess"], float(bx[4]), fixed_p)
            else:
                g_hb = _solve_hb(tr_d["obs_awake_4_global"], float(bx[4]), fixed_p)
                hb_f = np.repeat(g_hb[None, :], tr_d["mu_raw"].shape[0], axis=0)
    return bx, hb_f, float(best.fun)


def _eval_breakdown(
    ho_d: dict[str, Any],
    bx: np.ndarray,
    hb_mat: np.ndarray,
    fixed_p: dict[str, float],
    fano_val: float,
) -> dict[str, Any]:
    ce_ho = _pk_batch_diff(ho_d["u"], ho_d["A"], ho_d["v1"], ho_d["dt_s"], jnp.asarray(bx[5]))
    sc = ce_ho.shape[0]
    sess_losses = []
    comp_rate, comp_sil, comp_cv = [], [], []
    ep_losses = {"awake": [], "transition": [], "loc": []}
    for si in range(sc):
        q, s, c, _ = _solve_gh_v7(ce_ho[si], jnp.asarray(bx[:5]), jnp.asarray(hb_mat[si]), fixed_p, var_mode="fano", sil_mode="nb", fano_val=fano_val)
        qn, sn, cn = np.asarray(q), np.asarray(s), np.asarray(c)
        fm, fs, fc = np.isfinite(ho_d["mu_raw"][si]), np.isfinite(ho_d["sil_raw"][si]), np.isfinite(ho_d["cv_raw"][si])
        em = ((qn - np.nan_to_num(ho_d["mu_raw"][si])) / 1.5) ** 2
        es = ((sn - np.nan_to_num(ho_d["sil_raw"][si])) / 0.12) ** 2
        ec = ((cn - np.nan_to_num(ho_d["cv_raw"][si])) / 0.30) ** 2
        lm = float(np.mean(em[fm]))
        ls = float(np.mean(es[fs]))
        lc = float(np.mean(ec[fc]))
        comp_rate.append(lm)
        comp_sil.append(ls)
        comp_cv.append(lc)
        sess_losses.append(0.5 * (lm + ls + lc))
        tv = ho_d["tv"][si]
        for ep_name, mask in (
            ("awake", (tv >= -900.0) & (tv <= -300.0)),
            ("transition", (tv > -300.0) & (tv < 120.0)),
            ("loc", (tv >= 120.0) & (tv <= 900.0)),
        ):
            m1 = fm & mask[:, None]
            m2 = fs & mask[:, None]
            m3 = fc & mask[:, None]
            if np.any(m1) and np.any(m2) and np.any(m3):
                ep_losses[ep_name].append(0.5 * (float(np.mean(em[m1])) + float(np.mean(es[m2])) + float(np.mean(ec[m3]))))
    sl = np.asarray(sess_losses, dtype=np.float64)
    return {
        "oos_loss_mean": float(np.mean(sl)),
        "oos_loss_per_session": [float(x) for x in sl],
        "oos_loss_ci95_boot": _session_boot_ci(sl, seed=8401),
        "by_observable": {
            "rate_mse_norm": float(np.mean(comp_rate)),
            "silence_mse_norm": float(np.mean(comp_sil)),
            "cv_mse_norm": float(np.mean(comp_cv)),
        },
        "by_epoch": {k: float(np.mean(v)) if v else 0.0 for k, v in ep_losses.items()},
    }


def _block2_cross_animal(sessions: list[dict[str, Any]], fano_loc_tr: float, fixed_p: dict[str, float]) -> tuple[dict[str, Any], dict[str, Any]]:
    mary = [s for s in sessions if s["animal_id"] == "Mary"]
    jones = [s for s in sessions if s["animal_id"] == "MrJones"]
    tr_sess, ho_sess = mary[:7] + jones[:8], mary[7:] + jones[8:]

    # 2A: v7 baseline (global h_base_4, allom=0.25)
    tr_d = _prep_tensors_with_allom(tr_sess, 0.25)
    ho_d = _prep_tensors_with_allom(ho_sess, 0.25)
    m_tr, m_ho = _prep_tensors_with_allom(mary[:7], 0.25), _prep_tensors_with_allom(mary[7:], 0.25)
    j_tr, j_ho = _prep_tensors_with_allom(jones[:8], 0.25), _prep_tensors_with_allom(jones[8:], 0.25)

    bx_glob, hb_glob, _ = _fit_causal_anchored(tr_d, fixed_p, fano_loc_tr, per_session_hb=False, n_starts=2)
    hb_ho_glob = np.repeat(hb_glob[0:1, :], len(ho_sess), axis=0)
    ev_glob = _eval_breakdown(ho_d, bx_glob, hb_ho_glob, fixed_p, fano_loc_tr)

    bx_mg, hb_mg, _ = _fit_causal_anchored(m_tr, fixed_p, fano_loc_tr, per_session_hb=False, n_starts=2)
    bx_jg, hb_jg, _ = _fit_causal_anchored(j_tr, fixed_p, fano_loc_tr, per_session_hb=False, n_starts=2)
    ev_m2j_g = _eval_breakdown(j_ho, bx_mg, np.repeat(hb_mg[0:1, :], len(jones[8:]), axis=0), fixed_p, fano_loc_tr)
    ev_j2m_g = _eval_breakdown(m_ho, bx_jg, np.repeat(hb_jg[0:1, :], len(mary[7:]), axis=0), fixed_p, fano_loc_tr)
    print(f"  B2A v7 global hb: pooled={ev_glob['oos_loss_mean']:.3f} | M->J={ev_m2j_g['oos_loss_mean']:.3f} | J->M={ev_j2m_g['oos_loss_mean']:.3f} (J->M rate/sil/cv={ev_j2m_g['by_observable']['rate_mse_norm']:.2f}/{ev_j2m_g['by_observable']['silence_mse_norm']:.2f}/{ev_j2m_g['by_observable']['cv_mse_norm']:.2f})")

    # 2B & 2C: Causal per-session pre-drug awake anchoring across allometric_exp in {0.0, 0.25, 0.50}
    allom_results = {}
    primary_causal_state = {}
    for exp_a in (0.0, 0.25, 0.50):
        tr_a = _prep_tensors_with_allom(tr_sess, exp_a)
        ho_a = _prep_tensors_with_allom(ho_sess, exp_a)
        ma_tr, ma_ho = _prep_tensors_with_allom(mary[:7], exp_a), _prep_tensors_with_allom(mary[7:], exp_a)
        ja_tr, ja_ho = _prep_tensors_with_allom(jones[:8], exp_a), _prep_tensors_with_allom(jones[8:], exp_a)

        bx_p, _, _ = _fit_causal_anchored(tr_a, fixed_p, fano_loc_tr, per_session_hb=True, n_starts=3)
        hb_ho_p = _solve_hbs_per_session(ho_a["obs_awake_4_per_sess"], float(bx_p[4]), fixed_p)
        ev_p = _eval_breakdown(ho_a, bx_p, hb_ho_p, fixed_p, fano_loc_tr)

        bx_m, _, _ = _fit_causal_anchored(ma_tr, fixed_p, fano_loc_tr, per_session_hb=True, n_starts=2)
        bx_j, _, _ = _fit_causal_anchored(ja_tr, fixed_p, fano_loc_tr, per_session_hb=True, n_starts=2)
        hb_jh = _solve_hbs_per_session(ja_ho["obs_awake_4_per_sess"], float(bx_m[4]), fixed_p)
        hb_mh = _solve_hbs_per_session(ma_ho["obs_awake_4_per_sess"], float(bx_j[4]), fixed_p)
        ev_m2j = _eval_breakdown(ja_ho, bx_m, hb_jh, fixed_p, fano_loc_tr)
        ev_j2m = _eval_breakdown(ma_ho, bx_j, hb_mh, fixed_p, fano_loc_tr)

        allom_results[f"exp_{exp_a:.2f}"] = {
            "allometric_exp": exp_a,
            "pooled_params": [float(x) for x in bx_p],
            "pooled_oos": ev_p,
            "mary_to_mrjones": ev_m2j,
            "mrjones_to_mary": ev_j2m,
            "ec50_mary": float(bx_m[0]),
            "ec50_mrjones": float(bx_j[0]),
            "ec50_ratio_m_over_j": float(bx_m[0] / max(bx_j[0], 1e-6)),
        }
        print(f"  B2C allom={exp_a:.2f}: pooled={ev_p['oos_loss_mean']:.3f} | M->J={ev_m2j['oos_loss_mean']:.3f} | J->M={ev_j2m['oos_loss_mean']:.3f} | ec50_M/J={bx_m[0]:.2f}/{bx_j[0]:.2f}")
        if exp_a == 0.25:
            ce_tr = np.asarray(_pk_batch_diff(tr_a["u"], tr_a["A"], tr_a["v1"], tr_a["dt_s"], jnp.asarray(bx_p[5])))
            primary_causal_state = {
                "bx": bx_p,
                "hb_tr": _solve_hbs_per_session(tr_a["obs_awake_4_per_sess"], float(bx_p[4]), fixed_p),
                "hb_ho": hb_ho_p,
                "tr_d": tr_a,
                "tr_sess": tr_sess,
                "fano_val": fano_loc_tr,
                "train_ce_p95": float(np.percentile(np.max(ce_tr, axis=1), 95)),
                "bx_m": bx_m,
                "bx_j": bx_j,
            }

    # Exact n=6 paired sign-flip: causal-anchored (allom=0.25) minus v7 global hb
    d_anch = np.asarray(allom_results["exp_0.25"]["pooled_oos"]["oos_loss_per_session"]) - np.asarray(ev_glob["oos_loss_per_session"])
    anch_contrast = {
        "mean_diff": float(np.mean(d_anch)),
        "paired_t_ci95": _paired_t_ci95(d_anch),
        "session_boot_ci95": _session_boot_ci(d_anch, seed=8402),
        "exact_sign_flip_p": _exact_sign_flip_p(d_anch),
        "n_sessions": int(d_anch.size),
    }

    # 2D: One-scalar EC50 transfer diagnostic (source params frozen except target EC50)
    bx_m25 = primary_causal_state["bx_m"]
    bx_j25 = primary_causal_state["bx_j"]
    # Adapt ONLY EC50 (idx=0) from Mary->MrJones (fit EC50 on MrJones train, eval on MrJones heldout)
    bx_m2j_1s, _, _ = _fit_causal_anchored(j_tr, fixed_p, fano_loc_tr, per_session_hb=True, n_starts=2, fixed_indices={1: bx_m25[1], 3: bx_m25[3], 4: bx_m25[4], 5: bx_m25[5]})
    ev_m2j_1s = _eval_breakdown(j_ho, bx_m2j_1s, _solve_hbs_per_session(j_ho["obs_awake_4_per_sess"], float(bx_m2j_1s[4]), fixed_p), fixed_p, fano_loc_tr)
    bx_j2m_1s, _, _ = _fit_causal_anchored(m_tr, fixed_p, fano_loc_tr, per_session_hb=True, n_starts=2, fixed_indices={1: bx_j25[1], 3: bx_j25[3], 4: bx_j25[4], 5: bx_j25[5]})
    ev_j2m_1s = _eval_breakdown(m_ho, bx_j2m_1s, _solve_hbs_per_session(m_ho["obs_awake_4_per_sess"], float(bx_j2m_1s[4]), fixed_p), fixed_p, fano_loc_tr)
    print(f"  B2D +1-scalar EC50 transfer: M->J={ev_m2j_1s['oos_loss_mean']:.3f} (ec50={bx_m2j_1s[0]:.2f}) | J->M={ev_j2m_1s['oos_loss_mean']:.3f} (ec50={bx_j2m_1s[0]:.2f})")

    out = {
        "v7_global_hb_baseline": {
            "pooled_oos": ev_glob,
            "mary_to_mrjones": ev_m2j_g,
            "mrjones_to_mary": ev_j2m_g,
        },
        "causal_awake_anchoring_vs_global_contrast": anch_contrast,
        "allometric_ablation_causal_anchored": allom_results,
        "one_scalar_ec50_transfer": {
            "mary_to_mrjones_ec50_only": {"ec50_target": float(bx_m2j_1s[0]), "oos": ev_m2j_1s},
            "mrjones_to_mary_ec50_only": {"ec50_target": float(bx_j2m_1s[0]), "oos": ev_j2m_1s},
        },
    }
    return out, primary_causal_state


def _block3_identifiability_and_dopt(state: dict[str, Any], fixed_p: dict[str, float]) -> dict[str, Any]:
    tr_d = state["tr_d"]
    tr_sess = state["tr_sess"]
    bx = state["bx"]
    hb_tr = state["hb_tr"]
    fano_val = float(state["fano_val"])
    train_ce_p95 = float(state["train_ce_p95"])

    # 3A: Exact 1D profile-loss curves (fixing one parameter, optimizing the remaining free parameters)
    profiles: dict[str, Any] = {}
    grids = {
        "ec50": (0, [1.5, 2.2, 3.0, 4.0, 5.0, 6.5, 8.0]),
        "hill_n": (1, [1.2, 2.0, 2.8, 3.6, 4.3, 5.0]),
        "g_tonic_max": (3, [0.8, 1.5, 2.5, 3.5, 5.0, 6.5]),
        "k_e0_per_min": (5, [0.05, 0.10, 0.20, 0.456, 0.80]),
    }
    for pname, (idx, vals) in grids.items():
        losses = []
        for v in vals:
            _, _, lval = _fit_causal_anchored(
                tr_d, fixed_p, fano_val, per_session_hb=True, n_starts=1,
                fixed_indices={idx: v}, init_override=bx, maxiter=45, ftol=1e-6, do_polish=False,
            )
            losses.append(lval)
        l_min = float(min(losses))
        profiles[pname] = {
            "grid": [float(v) for v in vals],
            "train_loss": [float(l) for l in losses],
            "delta_loss_from_min": [float(l - l_min) for l in losses],
        }
        print(f"  B3A profile {pname:13s}: min_loss={l_min:.3f} range_delta=[{min(losses)-l_min:.3f}, {max(losses)-l_min:.3f}]")

    # FIM helper on any infusion u_np at a given theta = [ec50, hill_n, g_tonic_max, k_e0]
    t_s = np.arange(0.0, 5400.0 + 30.0, 30.0)
    pk_ref = make_macaque_pk_params_consistent_allometry(6.6, k_e0_per_min=float(bx[5]))
    A3_j = jnp.asarray(pk_ref.rate_matrix_per_s, dtype=jnp.float64)
    v1_j = jnp.asarray(pk_ref.volumes_L[0], dtype=jnp.float64)
    hb_ref = jnp.asarray(np.mean(hb_tr, axis=0), dtype=jnp.float64)
    sigma_h_fix = float(bx[4])

    def _fim_stats(u_np: np.ndarray, th_np: np.ndarray) -> dict[str, Any]:
        u_j = jnp.asarray(u_np, dtype=jnp.float64)
        th_j = jnp.asarray(th_np, dtype=jnp.float64)

        def _obs(th: jax.Array) -> jax.Array:
            ec50, hill_n, g_t, ke0 = th[0], th[1], th[2], th[3]
            ce = _pk_batch_diff(u_j[None, :], A3_j[None, :, :], v1_j[None], jnp.asarray([30.0]), ke0)[0]
            p5 = jnp.array([ec50, hill_n, 0.0, g_t, sigma_h_fix], dtype=jnp.float64)
            q_mu, _, _, _ = _solve_gh_v7(ce[::2], p5, hb_ref, fixed_p, var_mode="fano", sil_mode="nb", fano_val=fano_val)
            return jnp.mean(q_mu, axis=1)

        r_ref = np.asarray(_obs(th_j), dtype=np.float64)
        J = np.asarray(jax.jacfwd(_obs)(th_j), dtype=np.float64)
        Jn = J * th_np[None, :]
        F = Jn.T @ Jn
        evals, evecs = np.linalg.eigh(F)
        sign, logdet = np.linalg.slogdet(F + 1e-12 * np.eye(4))
        ce_ref = _pk_one(u_np, np.asarray(pk_ref.rate_matrix_per_s), float(pk_ref.volumes_L[0]), 30.0, float(th_np[3]))
        peak_ce = float(np.max(ce_ref))
        sup_db = float(10.0 * np.log10(max(np.min(r_ref), 1e-6) / max(r_ref[0], 1e-6)))
        return {
            "peak_ce_ug_ml": peak_ce,
            "domain_regime": "INTERPOLATION" if peak_ce <= train_ce_p95 else "EXTRAPOLATION",
            "suppression_dB_point": sup_db,
            "fim_logdet_norm": float(logdet if sign > 0 else -1e9),
            "fim_cond_norm": float(np.max(evals) / max(float(np.min(evals)), 1e-12)),
            "fim_lam_min_norm": float(np.min(evals)),
            "fim_evals": [float(e) for e in evals],
            "stiff_eigvec": [float(x) for x in evecs[:, -1]],
            "sloppy_eigvec": [float(x) for x in evecs[:, 0]],
        }

    # 3B: Constrained D-optimal 6-segment protocol synthesis (P7b_dopt_6seg)
    wt = 6.6

    def _u_from_seg6(seg6: np.ndarray) -> np.ndarray:
        u = np.zeros_like(t_s)
        for k in range(6):
            u[(t_s >= k * 600.0) & (t_s < (k + 1) * 600.0)] = float(seg6[k]) * wt / 60.0
        return u

    th_005 = np.array([bx[0], bx[1], bx[3], 0.05], dtype=np.float64)
    th_456 = np.array([bx[0], bx[1], bx[3], 0.456], dtype=np.float64)

    def _obj_dopt(seg6: np.ndarray) -> float:
        if np.any(seg6 < 0.0) or np.any(seg6 > 0.60):
            return 1e6
        u = _u_from_seg6(seg6)
        st_lo = _fim_stats(u, th_005)
        st_hi = _fim_stats(u, th_456)
        # Strictly enforce INTERPOLATION at both k_e0 values
        pen = 0.0
        if st_lo["peak_ce_ug_ml"] > train_ce_p95:
            pen += 100.0 * (st_lo["peak_ce_ug_ml"] - train_ce_p95) ** 2
        if st_hi["peak_ce_ug_ml"] > train_ce_p95:
            pen += 100.0 * (st_hi["peak_ce_ug_ml"] - train_ce_p95) ** 2
        # Maximize mean logdet across both k_e0 ridges (robust D-optimality!)
        return -0.5 * (st_lo["fim_logdet_norm"] + st_hi["fim_logdet_norm"]) + pen

    # Multi-start Powell over 6 x 10-min segments
    rng = np.random.default_rng(8501)
    best_seg = np.array([0.55, 0.05, 0.25, 0.05, 0.40, 0.10], dtype=np.float64)
    best_val = _obj_dopt(best_seg)
    starts = [
        best_seg,
        np.array([0.25, 0.25, 0.25, 0.25, 0.25, 0.25], dtype=np.float64),
        np.array([0.50, 0.00, 0.30, 0.00, 0.45, 0.00], dtype=np.float64),
        rng.uniform(0.0, 0.45, size=6),
    ]
    for s0 in starts:
        res = minimize(_obj_dopt, s0, method="Powell", options={"maxiter": 18, "xtol": 2e-2, "ftol": 2e-2})
        cand = np.clip(np.asarray(res.x, dtype=np.float64), 0.0, 0.60)
        val = _obj_dopt(cand)
        if val < best_val:
            best_val, best_seg = val, cand
    print(f"  B3B P7b_dopt_6seg (mg/kg/min): {[round(float(x), 3) for x in best_seg]}")

    # 3C: Evaluate P1..P6, v7 P7, and P7b at BOTH k_e0=0.05 and k_e0=0.456
    prots = _protocol_infusions(t_s, wt_kg=wt)
    prots["P7b_dopt_6seg"] = _u_from_seg6(best_seg)
    eval_table = {}
    for pn, u_np in prots.items():
        s05 = _fim_stats(u_np, th_005)
        s45 = _fim_stats(u_np, th_456)
        eval_table[pn] = {
            "at_ke0_0p05": s05,
            "at_ke0_0p456": s45,
            "mean_logdet_both_ridges": 0.5 * (s05["fim_logdet_norm"] + s45["fim_logdet_norm"]),
        }
        print(f"  B3C {pn:24s}: logdet@0.05={s05['fim_logdet_norm']:6.2f} ({s05['domain_regime'][:5]}) | logdet@0.456={s45['fim_logdet_norm']:6.2f} ({s45['domain_regime'][:5]}) | mean={eval_table[pn]['mean_logdet_both_ridges']:6.2f}")

    # B=30 bootstrap CI for P7b suppression at k_e0=0.05 ridge
    rng_b = np.random.default_rng(8601)
    n_tr = len(tr_sess)
    p7b_sup_b = []
    u_p7b = prots["P7b_dopt_6seg"]
    for b in range(30):
        idx = rng_b.integers(0, n_tr, size=n_tr)
        bd = _prep_tensors_with_allom([tr_sess[i] for i in idx], 0.25)
        b_bx, b_hb, _ = _fit_causal_anchored(
            bd, fixed_p, fano_val, per_session_hb=True, n_starts=1, seed=8700 + b,
            init_override=bx, maxiter=45, ftol=1e-6, do_polish=False,
        )
        ce_b = _pk_one(u_p7b, np.asarray(pk_ref.rate_matrix_per_s), float(pk_ref.volumes_L[0]), 30.0, float(b_bx[5]))
        q_b, _, _, _ = _solve_gh_v7(jnp.asarray(ce_b[::2]), jnp.asarray(b_bx[:5]), jnp.asarray(np.mean(b_hb, axis=0)), fixed_p, var_mode="fano", sil_mode="nb", fano_val=fano_val)
        rb = np.mean(np.asarray(q_b), axis=1)
        p7b_sup_b.append(float(10.0 * np.log10(max(np.min(rb), 1e-6) / max(rb[0], 1e-6))))

    return {
        "train_ce_p95_ug_ml": train_ce_p95,
        "param_order": ["ec50", "hill_n", "g_tonic_max", "k_e0_per_min"],
        "profiles_1d": profiles,
        "p7b_segments_mg_kg_min": [float(x) for x in best_seg],
        "p7b_suppression_dB_boot_ci95_b30": [float(np.percentile(p7b_sup_b, 2.5)), float(np.percentile(p7b_sup_b, 97.5))],
        "protocols_cross_ridge": eval_table,
    }


def main() -> None:
    t0 = time.time()
    v7 = json.loads(V7_PATH.read_text(encoding="utf-8"))
    v7_b1_prim = v7["block1_leakage_free_obs_and_audit"]["cells_5"]["fano_local_train__nb"]
    fano_loc_tr = float(v7["block1_leakage_free_obs_and_audit"]["train_dispersion_and_nonstat"]["fano_local_combined_median"])
    fixed_p = default_heterog_nmm_params()

    print("Block 1 — Endogenous 1.8 Hz bandpass mechanism & shared-drive vs TC feedback...")
    coh_h = load_bastos_coherence_harmonized()
    b1 = _block1_endog_bandpass(coh_h, v7_b1_prim, fixed_p)

    print("Block 2 — Causal decomposition of asymmetric cross-animal generalization...")
    sessions = _load_sessions_raw_counts()
    b2, primary_causal_state = _block2_cross_animal(sessions, fano_loc_tr, fixed_p)

    print("Block 3 — 1D identifiability profiles & robust D-optimal P7b OED...")
    b3 = _block3_identifiability_and_dopt(primary_causal_state, fixed_p)

    payload = {
        "schema_version": "jaxfne_research.propofol_v8_automata_qual.v1",
        "programme": "SCI-PROPOFOL-MULTISCALE",
        "research_sha": git_head(REPO_ROOT),
        "data_source_class": "public_preprocessed_empirical",
        "dosing_schedule_provenance": "session_metadata_schedule",
        "disclaimer": "Non-clinical macaque modeling only; NO human clinical claims. Disjoint SUA and coherence sessions.",
        "elapsed_s": float(time.time() - t0),
        "block1_endog_bandpass": b1,
        "block2_cross_animal_decomp": b2,
        "block3_identifiability_and_p7b_oed": b3,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    print(f"WROTE {OUT_PATH} in {payload['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
