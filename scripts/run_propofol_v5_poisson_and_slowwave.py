#!/usr/bin/env python3
"""SCI-PROPOFOL-MULTISCALE v5 — Poisson-Binned Observation Model & Calibrated Slow-Wave Generators.

Directly tests the three sharpest open scientific questions exposed by v4 (dev@bddb5068):
  - Part A (Exact 5 s Poisson counting-noise observation model, 0 extra free params):
      Replaces deterministic rate CV and hard-threshold silence with exact finite-bin
      Poisson observation physics (dt = 5.0 s from FiringRate_calc_Figure1_LOC.m:47):
        E[r_obs] = E[r_true]
        Var[r_obs] = Var_true[r] + E[r_true] / dt
        P(r_obs < 0.1 Hz) = E[exp(-r_true * dt)]   (since 1/5 s = 0.2 Hz > 0.1 Hz)
      Sweeps sigma_h_mv in [0.5..14.0] mV (det vs Poisson) and compares:
        S1_det_free_ke0, S1_poisson_free_ke0, S1_poisson_lit_ke0 (0.456 min^-1),
        S1_poisson_lit_ke0_phys_nH (n_H in [1.0, 3.5])
      plus P1_single_bolus LOC outcome under each variant (resolving the v4 k_e0=0.05 artifact).
  - Part B (Calibrated slow-wave generators vs M0_indep on harmonized 42-bin target):
      Strictly fits generator amplitude on training coherence sessions (Mary[:7]+MrJones[:8])
      and evaluates on the 6 held-out sessions (Mary[7:]+MrJones[8:]) across 12 unseen seeds:
        M0_indep, M1_rank1_ou_cal, M1b_rank2_ou_cal, M1c_resonant_1p8hz_cal
      Testing: (1) amplitude calibration vs v4's 5.5x overshoot, (2) narrowband 1.80 Hz
      resonance vs broadband OU, and (3) rank-2 vs rank-1 tetrad structure (emp 1.992x).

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
from scipy.stats import t as student_t

jax.config.update("jax_enable_x64", True)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from jaxfne.multiscale.pkpd import hill_occupancy
from jomission.propofol_multiscale import (
    W_CORT_BASE,
    _GH_P_15,
    _GH_Z_15,
    default_heterog_nmm_params,
    git_head,
    make_macaque_pk_params_consistent_allometry,
    solve_heterogeneous_cortical_batch,
)
from jomission.propofol_public_loaders import (
    PAIR_INDICES_6,
    load_bastos_coherence_harmonized,
    load_bastos_sua_unit_level,
    make_stepped_infusion_from_session,
)

OUT_PATH = REPO_ROOT / "results" / "propofol" / "propofol_v5_poisson_obs_and_slowwave_v1.json"
BIN_DT_S = 5.0  # FiringRate_calc_Figure1_LOC.m:47 integration_window = 5 s
FIT_KEYS = ("ec50_ug_ml", "hill_n", "nmm_lambda_max_add", "g_tonic_max", "sigma_h_mv", "k_e0_per_min")


def _tetrad_stats(vec6: np.ndarray) -> dict[str, float]:
    p01, p02, p03, p12, p13, p23 = [max(float(x), 1e-6) for x in vec6]
    t1, t2, t3 = p01 * p23, p02 * p13, p03 * p12
    ratio = float(max(t1, t2, t3) / min(t1, t2, t3))
    rows = []
    for i, j, _ in PAIR_INDICES_6:
        r = np.zeros(4, dtype=np.float64)
        r[i] = r[j] = 1.0
        rows.append(r)
    X = np.vstack(rows)
    y = np.log(np.maximum(np.asarray(vec6, dtype=np.float64), 1e-6))
    u, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    c_hat = np.exp(X @ u)
    r_ceil = float(np.corrcoef(c_hat, vec6)[0, 1]) if np.std(c_hat) > 1e-12 else 0.0
    return {"tetrad_ratio": ratio, "rank1_ceiling_r": r_ceil}


def _solve_heterog_obs_batch(
    ce_arr: jax.Array,
    p5: jax.Array,
    h_base_4: jax.Array,
    fixed_p: dict[str, float],
    *,
    poisson_obs: bool,
    bin_dt_s: float = BIN_DT_S,
    n_iter: int = 20,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Same K=15 Gauss-Hermite cortical NMM as v4, optionally with exact Poisson 5 s bin obs."""
    ec50, hill_n, lam_add, g_tonic_max, sigma_h = p5[0], p5[1], p5[2], p5[3], p5[4]
    wc = jnp.asarray(W_CORT_BASE, dtype=jnp.float64)
    w_ee = float(fixed_p.get("w_ee", 0.35))
    w_ei = float(fixed_p.get("w_ei", 1.80))
    w_ie = float(fixed_p.get("w_ie", 1.20))
    w_ii = float(fixed_p.get("w_ii", 0.40))
    w_cg = float(fixed_p.get("w_cg", 0.22))
    q_max_e = float(fixed_p.get("q_max_e", 30.0))
    q_max_i = float(fixed_p.get("q_max_i", 30.0))
    sig_e = float(fixed_p.get("sig_slope_e", 0.20))
    sig_i = float(fixed_p.get("sig_slope_i", 0.20))
    v0_e = float(fixed_p.get("v0_e", -34.0))
    v0_i = float(fixed_p.get("v0_i", -42.0))
    i_dc = float(fixed_p.get("i_drive_cort", 0.0))
    i_dc_i = float(fixed_p.get("i_drive_i", 4.0))
    e_exc = float(fixed_p.get("e_exc_mv", 0.0))
    e_cl = float(fixed_p.get("e_cl_mv", -75.0))
    h_ref = float(fixed_p.get("h_ref_mv", -50.0))
    sil_th = 0.1
    sil_sm = 0.05

    def _one(ce):
        occ = hill_occupancy(ce, ec50, hill_n, 1.0)
        lam = 1.0 + lam_add * occ
        g_t = g_tonic_max * occ
        q_init = q_max_e * jax.nn.sigmoid(sig_e * (h_base_4 - v0_e)) * (1.0 - 0.65 * occ)
        hi_init = jnp.full((4,), -50.0, dtype=jnp.float64) - 5.0 * occ

        def _fp_step(_, carry):
            q_bar, hi = carry
            cort_in = w_cg * (wc @ q_bar)
            q_i = q_max_i * jax.nn.sigmoid(sig_i * (hi - v0_i))
            psi_ei = jnp.clip((e_exc - hi) / (e_exc - h_ref), 0.0, 2.0)
            psi_ii = jnp.clip((hi - e_cl) / (h_ref - e_cl), 0.0, 2.0)
            hi_tgt = -50.0 + (w_ie * q_bar + 0.3 * cort_in + i_dc_i) * psi_ei - lam * w_ii * q_i * psi_ii - 0.5 * g_t * (hi - e_cl)
            hi_n = 0.5 * hi + 0.5 * jnp.clip(hi_tgt, -85.0, 15.0)
            exc = w_ee * q_bar + cort_in + i_dc
            inh = lam * w_ei * q_i
            g_tot = 1.0 + exc / (e_exc - h_ref) + inh / (h_ref - e_cl) + g_t
            num_base = h_base_4 + exc * (e_exc / (e_exc - h_ref)) + (inh / (h_ref - e_cl) + g_t) * e_cl
            he_k = jnp.clip((num_base[:, None] + sigma_h * _GH_Z_15[None, :]) / g_tot[:, None], -85.0, 15.0)
            q_k = q_max_e * jax.nn.sigmoid(sig_e * (he_k - v0_e))
            return (0.5 * q_bar + 0.5 * (q_k @ _GH_P_15), hi_n)

        q_bar, hi_f = jax.lax.fori_loop(0, n_iter, _fp_step, (q_init, hi_init))
        cort_in = w_cg * (wc @ q_bar)
        q_i = q_max_i * jax.nn.sigmoid(sig_i * (hi_f - v0_i))
        exc = w_ee * q_bar + cort_in + i_dc
        inh = lam * w_ei * q_i
        g_tot = 1.0 + exc / (e_exc - h_ref) + inh / (h_ref - e_cl) + g_t
        num_base = h_base_4 + exc * (e_exc / (e_exc - h_ref)) + (inh / (h_ref - e_cl) + g_t) * e_cl
        he_k = jnp.clip((num_base[:, None] + sigma_h * _GH_Z_15[None, :]) / g_tot[:, None], -85.0, 15.0)
        q_k = q_max_e * jax.nn.sigmoid(sig_e * (he_k - v0_e))
        q_mu = q_k @ _GH_P_15
        q_var_true = jnp.maximum(((q_k - q_mu[:, None]) ** 2) @ _GH_P_15, 0.0)
        if poisson_obs:
            # Exact Poisson spike-counting noise in integration_window = bin_dt_s (5.0 s):
            # Var(r_obs) = Var_true(r) + E[r]/dt;  r_obs < 0.1 Hz <=> N=0 spikes <=> exp(-r*dt)
            q_var_obs = q_var_true + q_mu / bin_dt_s
            q_cv = jnp.sqrt(q_var_obs + 1e-12) / jnp.maximum(q_mu, 1e-6)
            sil_frac = jnp.exp(-jnp.maximum(q_k, 0.0) * bin_dt_s) @ _GH_P_15
        else:
            q_cv = jnp.sqrt(q_var_true + 1e-12) / jnp.maximum(q_mu, 1e-6)
            sil_frac = jax.nn.sigmoid((sil_th - q_k) / sil_sm) @ _GH_P_15
        return q_mu, sil_frac, q_cv

    return jax.vmap(_one)(ce_arr)


def _prep_dist_tensors(sessions: list[dict[str, Any]], stride: int = 6) -> dict[str, Any]:
    u_l, a_l, v1_l, dt_l, tv_l, mu_l, sil_l, cv_l = [], [], [], [], [], [], [], []
    for s in sessions:
        tv = s["timevec_s"][::stride]
        dt_s = float(np.median(np.diff(tv)))
        u = make_stepped_infusion_from_session(
            tv,
            weight_kg=s["weight_kg"],
            drug_start_s=s["drug_start_s"],
            drug_start2_s=s["drug_start2_s"],
            drug_end_s=s["drug_end_s"],
            dose_mg_kg_min=s["drug_dose_mg_kg_min"],
        )
        pk = make_macaque_pk_params_consistent_allometry(s["weight_kg"], k_e0_per_min=0.456, allometric_exp=0.25)
        u_l.append(u)
        a_l.append(np.asarray(pk.rate_matrix_per_s, dtype=np.float64))
        v1_l.append(float(pk.volumes_L[0]))
        dt_l.append(dt_s)
        tv_l.append(tv)
        mu_l.append(s["area_rates_hz"][::stride])
        sil_l.append(s["area_silence_frac"][::stride])
        cv_l.append(s["area_cvs"][::stride])
    mu_arr, sil_arr, cv_arr = np.stack(mu_l), np.stack(sil_l), np.stack(cv_l)
    aw_rows = [np.nanmean(s["area_rates_hz"][(s["timevec_s"] >= -900.0) & (s["timevec_s"] <= -300.0)], axis=0) for s in sessions]
    return {
        "u": jnp.asarray(np.stack(u_l), dtype=jnp.float64),
        "A": jnp.asarray(np.stack(a_l), dtype=jnp.float64),
        "v1": jnp.asarray(np.asarray(v1_l), dtype=jnp.float64),
        "dt_s": jnp.asarray(np.asarray(dt_l), dtype=jnp.float64),
        "tv": np.stack(tv_l),
        "obs_awake_4": np.nanmean(np.stack(aw_rows, axis=0), axis=0),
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


def _pk_batch_diff(u_b: jax.Array, a_b: jax.Array, v1_b: jax.Array, dt_b: jax.Array, k_e0_per_min: jax.Array) -> jax.Array:
    k_e0 = k_e0_per_min / 60.0

    def _one(u_arr, A3, v1, dt_s):
        A4 = jnp.zeros((4, 4), dtype=jnp.float64).at[:3, :3].set(A3).at[3, 0].set(k_e0).at[3, 3].set(-k_e0)
        M = jnp.zeros((5, 5), dtype=jnp.float64).at[:4, :4].set(A4 * dt_s).at[0, 4].set((1.0 / v1) * dt_s)
        E = jax.scipy.linalg.expm(M)
        Ad, Bd = E[:4, :4], E[:4, 4]

        def _step(st, u):
            nxt = Ad @ st + Bd * u
            return nxt, nxt[3]

        _, ce = jax.lax.scan(_step, jnp.zeros((4,), dtype=jnp.float64), u_arr)
        return ce

    return jax.vmap(_one)(u_b, a_b, v1_b, dt_b)


def _solve_hb(obs_aw4: np.ndarray, sigma_h: float, fixed_p: dict[str, float]) -> np.ndarray:
    hb = np.full(4, -44.0, dtype=np.float64)
    p5 = jnp.array([2.5, 2.5, 0.0, 0.0, float(sigma_h)], dtype=jnp.float64)
    ce0 = jnp.array([0.0], dtype=jnp.float64)
    for _ in range(18):
        q_mu, _, _ = solve_heterogeneous_cortical_batch(ce0, p5, jnp.asarray(hb), fixed_p, n_iter=20)
        hb = np.clip(hb - 0.8 * (np.asarray(q_mu[0]) - obs_aw4), -65.0, -25.0)
    return hb


def _fit_variant(
    tr_d: dict[str, Any],
    ho_d: dict[str, Any],
    fixed_p: dict[str, float],
    bounds: list[tuple[float, float]],
    init_x: np.ndarray,
    *,
    poisson_obs: bool,
    n_starts: int = 5,
    seed: int = 5001,
) -> dict[str, Any]:
    def _loss(x: jax.Array, hb_arg: jax.Array) -> jax.Array:
        ce = _pk_batch_diff(tr_d["u"], tr_d["A"], tr_d["v1"], tr_d["dt_s"], x[5])
        sc, tc = ce.shape
        q_mu, sil, cv = _solve_heterog_obs_batch(ce.reshape(-1), x[:5], hb_arg, fixed_p, poisson_obs=poisson_obs)
        q_mu, sil, cv = q_mu.reshape(sc, tc, 4), sil.reshape(sc, tc, 4), cv.reshape(sc, tc, 4)
        l_mu = jnp.sum((((q_mu - tr_d["mu"]) / 1.5) ** 2) * tr_d["mu_m"]) / jnp.maximum(jnp.sum(tr_d["mu_m"]), 1.0)
        l_sil = jnp.sum((((sil - tr_d["sil"]) / 0.12) ** 2) * tr_d["sil_m"]) / jnp.maximum(jnp.sum(tr_d["sil_m"]), 1.0)
        l_cv = jnp.sum((((cv - tr_d["cv"]) / 0.30) ** 2) * tr_d["cv_m"]) / jnp.maximum(jnp.sum(tr_d["cv_m"]), 1.0)
        return 0.5 * (l_mu + l_sil + l_cv)

    vg = jax.jit(jax.value_and_grad(_loss))
    hb_tr = _solve_hb(tr_d["obs_awake_4"], float(init_x[4]), fixed_p)
    hb_j = jnp.asarray(hb_tr, dtype=jnp.float64)
    _ = vg(jnp.asarray(init_x, dtype=jnp.float64), hb_j)

    def _fg(xn: np.ndarray):
        v, g = vg(jnp.asarray(xn, dtype=jnp.float64), hb_j)
        gn = np.array(g, dtype=np.float64, copy=True)
        if not np.isfinite(float(v)) or not np.all(np.isfinite(gn)):
            return 1e12, np.zeros_like(gn)
        return float(v), gn

    rng = np.random.default_rng(seed)
    best_opt = None
    for k in range(n_starts):
        x0 = init_x.copy() if k == 0 else np.array([rng.uniform(lo, hi) for lo, hi in bounds], dtype=np.float64)
        opt = minimize(_fg, x0, method="L-BFGS-B", jac=True, bounds=bounds, options={"ftol": 1e-10, "gtol": 1e-6, "maxiter": 180})
        if best_opt is None or (np.isfinite(float(opt.fun)) and float(opt.fun) < float(best_opt.fun)):
            best_opt = opt

    bx = np.asarray(best_opt.x, dtype=np.float64)
    prev_sigma = float(init_x[4])
    hb_f = _solve_hb(tr_d["obs_awake_4"], float(bx[4]), fixed_p)
    for _ in range(2):
        if abs(float(bx[4]) - prev_sigma) <= 1e-3:
            break
        prev_sigma = float(bx[4])
        hb_j = jnp.asarray(hb_f, dtype=jnp.float64)
        opt_p = minimize(_fg, bx, method="L-BFGS-B", jac=True, bounds=bounds, options={"ftol": 1e-10, "gtol": 1e-6, "maxiter": 180})
        if np.isfinite(float(opt_p.fun)) and np.all(np.isfinite(opt_p.x)):
            best_opt = opt_p
            bx = np.asarray(best_opt.x, dtype=np.float64)
        hb_f = _solve_hb(tr_d["obs_awake_4"], float(bx[4]), fixed_p)
    hb_ho = _solve_hb(ho_d["obs_awake_4"], float(bx[4]), fixed_p)

    def _eval(d: dict[str, Any], hb: np.ndarray) -> dict[str, float]:
        ce = _pk_batch_diff(d["u"], d["A"], d["v1"], d["dt_s"], jnp.asarray(bx[5], dtype=jnp.float64))
        sc, tc = ce.shape
        q_mu, sil, cv = _solve_heterog_obs_batch(ce.reshape(-1), jnp.asarray(bx[:5]), jnp.asarray(hb), fixed_p, poisson_obs=poisson_obs)
        qn, sn, cn = np.asarray(q_mu).reshape(sc, tc, 4), np.asarray(sil).reshape(sc, tc, 4), np.asarray(cv).reshape(sc, tc, 4)
        fm, fs, fc = np.isfinite(d["mu_raw"]), np.isfinite(d["sil_raw"]), np.isfinite(d["cv_raw"])
        em, es, ec = qn[fm] - d["mu_raw"][fm], sn[fs] - d["sil_raw"][fs], cn[fc] - d["cv_raw"][fc]
        r2 = float(1.0 - np.sum(em ** 2) / max(np.sum((d["mu_raw"][fm] - np.mean(d["mu_raw"][fm])) ** 2), 1e-12))
        tv = d["tv"]
        m_aw, m_lc = (tv >= -900.0) & (tv <= -300.0), (tv >= 120.0) & (tv <= 900.0)
        sup_db = float(10.0 * np.log10(max(np.mean(qn[m_lc]), 1e-6) / max(np.mean(qn[m_aw]), 1e-6)))
        return {
            "mean_rmse_hz": float(np.sqrt(np.mean(em ** 2))),
            "mean_r2": r2,
            "silence_rmse": float(np.sqrt(np.mean(es ** 2))),
            "cv_rmse": float(np.sqrt(np.mean(ec ** 2))),
            "pred_sup_dB": sup_db,
            "joint_norm_loss": float(0.5 * (np.mean((em / 1.5) ** 2) + np.mean((es / 0.12) ** 2) + np.mean((ec / 0.30) ** 2))),
        }

    # P1 single bolus check (6.6 kg macaque reference, non-clinical)
    dt_s = 30.0
    t_s = np.arange(0.0, 5400.0 + dt_s, dt_s)
    w = 6.6
    u_p1 = np.where((t_s >= 60.0) & (t_s < 90.0), (2.5 * w) / 30.0, 0.0)
    pk_p1 = make_macaque_pk_params_consistent_allometry(w, k_e0_per_min=float(bx[5]))
    ce_p1 = np.asarray(
        _pk_batch_diff(
            jnp.asarray(u_p1[None, :]),
            jnp.asarray(np.asarray(pk_p1.rate_matrix_per_s)[None, :, :]),
            jnp.asarray([float(pk_p1.volumes_L[0])]),
            jnp.asarray([dt_s]),
            jnp.asarray(float(bx[5])),
        )[0]
    )
    q_p1, _, _ = _solve_heterog_obs_batch(jnp.asarray(ce_p1), jnp.asarray(bx[:5]), jnp.asarray(hb_f), fixed_p, poisson_obs=poisson_obs)
    r_p1 = np.mean(np.asarray(q_p1), axis=1)
    p1_sup = float(10.0 * np.log10(max(np.min(r_p1), 1e-6) / max(r_p1[0], 1e-6)))
    p1_loc = bool(np.min(r_p1) <= 0.55 * r_p1[0])

    return {
        "poisson_obs": bool(poisson_obs),
        "converged": bool(best_opt.success),
        "best_train_loss": float(best_opt.fun),
        "fitted_params": dict(zip(FIT_KEYS, [float(v) for v in bx])),
        "heldout_strict_oos": _eval(ho_d, hb_f),
        "heldout_baseline_calibrated": _eval(ho_d, hb_ho),
        "p1_single_bolus": {
            "peak_ce_ug_ml": float(np.max(ce_p1)),
            "peak_suppression_dB": p1_sup,
            "reaches_loc_55pct": p1_loc,
        },
    }


def _part_a_poisson_and_ke0(sua_u: list[dict[str, Any]], fixed_p: dict[str, float]) -> dict[str, Any]:
    mary = [s for s in sua_u if s["animal_id"] == "Mary"]
    jones = [s for s in sua_u if s["animal_id"] == "MrJones"]
    tr_d = _prep_dist_tensors(mary[:7] + jones[:8])
    ho_d = _prep_dist_tensors(mary[7:] + jones[8:])

    specs = {
        "S1_det_free_ke0": (False, [(0.4, 8.0), (0.8, 5.0), (0.0, 0.0), (0.1, 8.0), (0.5, 14.0), (0.05, 1.50)], np.array([2.5, 3.5, 0.0, 3.0, 6.0, 0.12])),
        "S1_poisson_free_ke0": (True, [(0.4, 8.0), (0.8, 5.0), (0.0, 0.0), (0.1, 8.0), (0.5, 14.0), (0.05, 1.50)], np.array([2.5, 3.5, 0.0, 3.0, 6.0, 0.12])),
        "S1_poisson_lit_ke0": (True, [(0.4, 8.0), (0.8, 5.0), (0.0, 0.0), (0.1, 8.0), (0.5, 14.0), (0.456, 0.456)], np.array([2.5, 3.5, 0.0, 3.0, 6.0, 0.456])),
        "S1_poisson_lit_ke0_phys_nH": (True, [(0.4, 8.0), (1.0, 3.5), (0.0, 0.0), (0.1, 8.0), (0.5, 14.0), (0.456, 0.456)], np.array([2.5, 2.5, 0.0, 3.0, 6.0, 0.456])),
    }
    variants = {}
    for name, (pois, bnds, x0) in specs.items():
        res = _fit_variant(tr_d, ho_d, fixed_p, bnds, x0, poisson_obs=pois, n_starts=5, seed=5010)
        variants[name] = res
        fp, oos, p1 = res["fitted_params"], res["heldout_strict_oos"], res["p1_single_bolus"]
        print(
            f"  {name:28s}: oos={oos['joint_norm_loss']:.3f} R2={oos['mean_r2']:.3f} "
            f"sil={oos['silence_rmse']:.3f} cv={oos['cv_rmse']:.3f} sup={oos['pred_sup_dB']:.2f}dB "
            f"sig_h={fp['sigma_h_mv']:.2f} nH={fp['hill_n']:.2f} ke0={fp['k_e0_per_min']:.3f} "
            f"P1(Ce={p1['peak_ce_ug_ml']:.2f}, {p1['peak_suppression_dB']:.2f}dB, LOC={p1['reaches_loc_55pct']})"
        )

    # 1D sigma_h sweep (det vs Poisson) at physiological fixed ke0=0.456
    sigma_grid = [0.5, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0]
    sweep_det, sweep_pois = [], []
    for sh in sigma_grid:
        b = [(0.4, 8.0), (1.0, 5.0), (0.0, 0.0), (0.1, 8.0), (sh, sh), (0.456, 0.456)]
        x0 = np.array([2.5, 3.0, 0.0, 3.0, sh, 0.456])
        rd = _fit_variant(tr_d, ho_d, fixed_p, b, x0, poisson_obs=False, n_starts=2, seed=5020)
        rp = _fit_variant(tr_d, ho_d, fixed_p, b, x0, poisson_obs=True, n_starts=2, seed=5020)
        sweep_det.append({"sigma_h_mv": sh, "strict_oos_loss": rd["heldout_strict_oos"]["joint_norm_loss"], "cv_rmse": rd["heldout_strict_oos"]["cv_rmse"], "sil_rmse": rd["heldout_strict_oos"]["silence_rmse"]})
        sweep_pois.append({"sigma_h_mv": sh, "strict_oos_loss": rp["heldout_strict_oos"]["joint_norm_loss"], "cv_rmse": rp["heldout_strict_oos"]["cv_rmse"], "sil_rmse": rp["heldout_strict_oos"]["silence_rmse"]})
        print(f"  sigma_h={sh:4.1f} mV: det_oos={sweep_det[-1]['strict_oos_loss']:.3f} (cv={sweep_det[-1]['cv_rmse']:.3f}) | pois_oos={sweep_pois[-1]['strict_oos_loss']:.3f} (cv={sweep_pois[-1]['cv_rmse']:.3f})")

    return {
        "bin_dt_s": BIN_DT_S,
        "variants": variants,
        "sigma_h_sweep_ke0_0p456": {"det": sweep_det, "poisson": sweep_pois},
    }


def _make_fast_cort_runner(model_id: str, p: dict[str, float], h_base_4: np.ndarray, *, dt_ms: float = 0.5):
    """Fast JIT-compiled cortical NMM (no TC scan) for M0, M1_rank1_ou, M1b_rank2_ou, M1c_resonant_1p8hz."""
    hb = jnp.asarray(h_base_4, dtype=jnp.float64)
    w_cort = jnp.asarray(W_CORT_BASE, dtype=jnp.float64)
    w1 = jnp.asarray(np.array([1.15, 1.30, 0.78, 0.77]), dtype=jnp.float64)
    w2a = jnp.asarray(np.array([1.25, 1.15, 0.35, 0.25]), dtype=jnp.float64)
    w2b = jnp.asarray(np.array([0.25, 0.35, 1.15, 1.25]), dtype=jnp.float64)
    w_cg = 0.0 if model_id == "M0_indep" else float(p["w_cort_gain"])
    tau_sh = float(p.get("tau_shared_ms", 280.0))
    f0 = 1.80  # empirical narrowband peak Hz (v3)
    omega = 2.0 * np.pi * f0 / 1000.0  # rad/ms
    gamma = 1.0 / 600.0  # ~0.26 Hz bandwidth around 1.80 Hz
    ou_decay = jnp.exp(-dt_ms / tau_sh)
    ou_std = jnp.sqrt(jnp.maximum(1.0 - ou_decay * ou_decay, 0.0))
    res_decay = jnp.exp(-gamma * dt_ms)
    res_gain = jnp.sqrt(jnp.maximum(1.0 - res_decay * res_decay, 0.0))
    cos_w = jnp.cos(omega * dt_ms)
    sin_w = jnp.sin(omega * dt_ms)

    @jax.jit
    def _run(occ_val: float, sig_sh_loc: float, nmm_eps: jax.Array, sh_eps1: jax.Array, sh_eps2: jax.Array):
        occ = jnp.asarray(occ_val, dtype=jnp.float64)
        lam = 1.0 + p["nmm_lambda_max_add"] * occ
        g_tonic = p["g_tonic_max"] * occ
        tau_e = p["tau_e0_ms"] * (1.0 + p["tau_slow_gain"] * jnp.maximum(0.0, lam - 1.0))
        tau_i = p["tau_i0_ms"] * (1.0 + p["tau_slow_gain"] * jnp.maximum(0.0, lam - 1.0))
        sig_sh = jnp.asarray(sig_sh_loc, dtype=jnp.float64) * occ
        ns = float(p["noise_scale"])

        def _outer(carry, inp):
            he, hi, z1, z2, r1, r2 = carry
            eps_ms, e1_ms, e2_ms = inp

            def _sub(c, sub_i):
                h_e, h_i, za, zb, x1, x2 = c
                eps, e1, e2 = sub_i
                za_n = ou_decay * za + ou_std * e1
                zb_n = ou_decay * zb + ou_std * e2
                # Damped stochastic oscillator at f0 = 1.80 Hz
                xr = res_decay * (cos_w * x1 - sin_w * x2) + res_gain * e1
                yr = res_decay * (sin_w * x1 + cos_w * x2) + res_gain * e2
                if model_id == "M1_rank1_ou":
                    sh_drive = sig_sh * za_n * w1
                elif model_id == "M1b_rank2_ou":
                    sh_drive = (sig_sh / jnp.sqrt(2.0)) * (za_n * w2a + zb_n * w2b)
                elif model_id == "M1c_resonant_1p8hz":
                    sh_drive = sig_sh * xr * w1
                else:
                    sh_drive = jnp.zeros((4,), dtype=jnp.float64)

                q_e = p["q_max_e"] * jax.nn.sigmoid(p["sig_slope_e"] * (h_e - p["v0_e"]))
                q_i = p["q_max_i"] * jax.nn.sigmoid(p["sig_slope_i"] * (h_i - p["v0_i"]))
                psi_ee = jnp.clip((p["e_exc_mv"] - h_e) / (p["e_exc_mv"] - p["h_ref_mv"]), 0.0, 2.0)
                psi_ei = jnp.clip((p["e_exc_mv"] - h_i) / (p["e_exc_mv"] - p["h_ref_mv"]), 0.0, 2.0)
                psi_ie = jnp.clip((h_e - p["e_cl_mv"]) / (p["h_ref_mv"] - p["e_cl_mv"]), 0.0, 2.0)
                psi_ii = jnp.clip((h_i - p["e_cl_mv"]) / (p["h_ref_mv"] - p["e_cl_mv"]), 0.0, 2.0)
                cort_in = w_cg * (w_cort @ q_e)
                drive_e = (p["w_ee"] * q_e + cort_in + sh_drive + p["i_drive_cort"]) * psi_ee - lam * p["w_ei"] * q_i * psi_ie - g_tonic * (h_e - p["e_cl_mv"])
                drive_i = (p["w_ie"] * q_e + 0.3 * cort_in + p["i_drive_i"]) * psi_ei - lam * p["w_ii"] * q_i * psi_ii
                h_en = jnp.clip(h_e + (dt_ms / tau_e) * (hb - h_e + drive_e) + ns * jnp.sqrt(dt_ms) * eps, -85.0, 15.0)
                h_in = jnp.clip(h_i + (dt_ms / tau_i) * (-50.0 - h_i + drive_i), -85.0, 15.0)
                return (h_en, h_in, za_n, zb_n, xr, yr), h_en

            (he_n, hi_n, z1_n, z2_n, r1_n, r2_n), he_tr = jax.lax.scan(_sub, (he, hi, z1, z2, r1, r2), (eps_ms, e1_ms, e2_ms))
            return (he_n, hi_n, z1_n, z2_n, r1_n, r2_n), he_tr[-1]

        init = (hb, jnp.full((4,), -50.0, dtype=jnp.float64), jnp.asarray(0.0), jnp.asarray(0.0), jnp.asarray(0.0), jnp.asarray(0.0))
        _, he_out = jax.lax.scan(_outer, init, (nmm_eps, sh_eps1, sh_eps2))
        return he_out

    return _run


def _part_b_slowwave_generators(coh_h: list[dict[str, Any]], s1_fit: dict[str, Any], fixed_p: dict[str, float]) -> dict[str, Any]:
    freqs_emp = coh_h[0]["freqs_hz"]
    m_sw = (freqs_emp >= 0.5) & (freqs_emp <= 4.0)
    m_al = (freqs_emp >= 8.0) & (freqs_emp <= 14.0)
    mary_c = [s for s in coh_h if s["animal_id"] == "Mary"]
    jones_c = [s for s in coh_h if s["animal_id"] == "MrJones"]
    tr_c, ho_c = mary_c[:7] + jones_c[:8], mary_c[7:] + jones_c[8:]

    def _agg(slist):
        dspec, sw6, al6, sw_lc6 = [], [], [], []
        for s in slist:
            c = s["coh_pair_tf_harm"]
            with np.errstate(all="ignore"):
                dspec.append(np.nanmean(c[s["pre_dbs_mask"]], axis=(0, 2)) - np.nanmean(c[s["awake_mask"]], axis=(0, 2)))
                sw6.append(np.nanmean(c[s["pre_dbs_mask"]][:, m_sw, :], axis=(0, 1)) - np.nanmean(c[s["awake_mask"]][:, m_sw, :], axis=(0, 1)))
                al6.append(np.nanmean(c[s["pre_dbs_mask"]][:, m_al, :], axis=(0, 1)) - np.nanmean(c[s["awake_mask"]][:, m_al, :], axis=(0, 1)))
                sw_lc6.append(np.nanmean(c[s["pre_dbs_mask"]][:, m_sw, :], axis=(0, 1)))
        return {
            "dspec42": np.nanmean(np.stack(dspec), axis=0),
            "dsw6": np.nanmean(np.stack(sw6), axis=0),
            "dal6": np.nanmean(np.stack(al6), axis=0),
            "sw_lc6": np.nanmean(np.stack(sw_lc6), axis=0),
        }

    tr_t, ho_t = _agg(tr_c), _agg(ho_c)
    p = dict(fixed_p)
    p["ec50_ug_ml"] = s1_fit["fitted_params"]["ec50_ug_ml"]
    p["hill_n"] = s1_fit["fitted_params"]["hill_n"]
    p["nmm_lambda_max_add"] = 0.0
    p["g_tonic_max"] = s1_fit["fitted_params"]["g_tonic_max"]
    p["tau_shared_ms"] = 280.0
    p["w_ee"] = 0.35
    p["w_cort_gain"] = 0.22
    hb = np.full(4, -44.0, dtype=np.float64)
    occ_loc = float(hill_occupancy(jnp.asarray(5.0), jnp.asarray(p["ec50_ug_ml"]), jnp.asarray(p["hill_n"]), 1.0))

    n_ms, burn_ms, L_est = 20000, 2000, 33.0
    cal_seeds = (9931, 9932, 9933)
    eval_seeds = tuple(range(9961, 9973))  # 12 unseen seeds
    sig_grid = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40)

    def _eval_seeds(runner, sig_loc: float, seeds: tuple[int, ...], target: dict[str, np.ndarray]):
        rmses, dsws, dals, rsws, rals, tets, dspecs = [], [], [], [], [], [], []
        for sd in seeds:
            k1, k2, k3, k4, k5, k6 = jax.random.split(jax.random.PRNGKey(sd), 6)
            ha = np.asarray(runner(0.0, 0.0, jax.random.normal(k1, (n_ms, 2, 4)), jax.random.normal(k2, (n_ms, 2)), jax.random.normal(k3, (n_ms, 2)))[burn_ms:], dtype=np.float64)
            hl = np.asarray(runner(occ_loc, sig_loc, jax.random.normal(k4, (n_ms, 2, 4)), jax.random.normal(k5, (n_ms, 2)), jax.random.normal(k6, (n_ms, 2)))[burn_ms:], dtype=np.float64)
            pa_l, pl_l = [], []
            for i, j, _ in PAIR_INDICES_6:
                f_m, c_a = coherence(ha[:, i], ha[:, j], fs=1000.0, nperseg=2048, noverlap=1536)
                _, c_l = coherence(hl[:, i], hl[:, j], fs=1000.0, nperseg=2048, noverlap=1536)
                c_a = np.maximum((L_est * c_a - 1.0) / (L_est - 1.0), 0.0)
                c_l = np.maximum((L_est * c_l - 1.0) / (L_est - 1.0), 0.0)
                pa_l.append(np.interp(freqs_emp, f_m, c_a, left=0.0, right=0.0))
                pl_l.append(np.interp(freqs_emp, f_m, c_l, left=0.0, right=0.0))
            dp_m = np.stack(pl_l) - np.stack(pa_l)
            ds = np.mean(dp_m, axis=0)
            dsw6 = np.mean(dp_m[:, m_sw], axis=1)
            dal6 = np.mean(dp_m[:, m_al], axis=1)
            rmses.append(float(np.sqrt(np.mean((ds - target["dspec42"]) ** 2))))
            dsws.append(float(np.mean(dsw6)))
            dals.append(float(np.mean(dal6)))
            rsws.append(float(np.corrcoef(dsw6, target["dsw6"])[0, 1]) if np.std(dsw6) > 1e-8 else 0.0)
            rals.append(float(np.corrcoef(dal6, target["dal6"])[0, 1]) if np.std(dal6) > 1e-8 else 0.0)
            tets.append(_tetrad_stats(np.mean(np.stack(pl_l)[:, m_sw], axis=1))["tetrad_ratio"])
            dspecs.append(ds)
        return rmses, dsws, dals, rsws, rals, tets, np.mean(np.stack(dspecs), axis=0)

    out_models = {}
    seed_rmses = {}
    for mid in ("M0_indep", "M1_rank1_ou", "M1b_rank2_ou", "M1c_resonant_1p8hz"):
        runner = _make_fast_cort_runner(mid, p, hb)
        if mid == "M0_indep":
            best_sig, tr_rmse = 0.0, float(np.mean(_eval_seeds(runner, 0.0, cal_seeds, tr_t)[0]))
        else:
            best_sig, tr_rmse = None, 1e9
            for sg in sig_grid:
                r_m = float(np.mean(_eval_seeds(runner, sg, cal_seeds, tr_t)[0]))
                if r_m < tr_rmse:
                    best_sig, tr_rmse = sg, r_m
        rmses, dsws, dals, rsws, rals, tets, dspec_m = _eval_seeds(runner, float(best_sig), eval_seeds, ho_t)
        seed_rmses[mid] = rmses
        out_models[mid] = {
            "model_id": mid,
            "calibrated_sigma_shared_loc": float(best_sig),
            "train_spec42_rmse_3seed": tr_rmse,
            "heldout_spec42_rmse_mean": float(np.mean(rmses)),
            "heldout_spec42_rmse_sd": float(np.std(rmses, ddof=1)),
            "heldout_delta_slow_mean": float(np.mean(dsws)),
            "heldout_delta_slow_sd": float(np.std(dsws, ddof=1)),
            "heldout_delta_alpha_mean": float(np.mean(dals)),
            "heldout_r_pair_slow_mean": float(np.mean(rsws)),
            "heldout_r_pair_alpha_mean": float(np.mean(rals)),
            "tetrad_ratio_loc_mean": float(np.mean(tets)),
            "pred_delta_coh_42bin": [float(x) for x in dspec_m],
            "seed_spec42_rmse": rmses,
        }
        print(
            f"  {mid:20s}: sig={best_sig:.2f} ho_rmse={np.mean(rmses):.4f}±{np.std(rmses, ddof=1):.4f} "
            f"dSW={np.mean(dsws):+.4f} r_sw={np.mean(rsws):+.3f} tetrad={np.mean(tets):.2f}"
        )

    def _p_ci(a: list[float], b: list[float]) -> dict[str, Any]:
        d = np.asarray(a) - np.asarray(b)
        mu, sd = float(np.mean(d)), float(np.std(d, ddof=1))
        tc = float(student_t.ppf(0.975, df=d.size - 1))
        half = tc * sd / np.sqrt(d.size)
        return {"mean_diff": mu, "ci95": [mu - half, mu + half], "excludes_zero": bool((mu - half > 0) or (mu + half < 0))}

    contrasts = {
        f"{m}_minus_M0_indep": _p_ci(seed_rmses[m], seed_rmses["M0_indep"])
        for m in ("M1_rank1_ou", "M1b_rank2_ou", "M1c_resonant_1p8hz")
    }
    contrasts["M1b_rank2_minus_M1_rank1"] = _p_ci(seed_rmses["M1b_rank2_ou"], seed_rmses["M1_rank1_ou"])
    contrasts["M1c_resonant_minus_M1_rank1"] = _p_ci(seed_rmses["M1c_resonant_1p8hz"], seed_rmses["M1_rank1_ou"])
    return {
        "n_eval_seeds": len(eval_seeds),
        "eval_seeds": list(eval_seeds),
        "emp_heldout_delta_slow_mean": float(np.mean(ho_t["dsw6"])),
        "emp_heldout_tetrad_loc": _tetrad_stats(ho_t["sw_lc6"]),
        "emp_heldout_dspec42": [float(x) for x in ho_t["dspec42"]],
        "freqs_hz": [float(x) for x in freqs_emp],
        "models": out_models,
        "paired_12seed_contrasts": contrasts,
    }


def main() -> None:
    t0 = time.time()
    sua_u = load_bastos_sua_unit_level(silence_thresh_hz=0.1)
    coh_h = load_bastos_coherence_harmonized()
    fixed_p = default_heterog_nmm_params()

    print("Part A — Exact 5 s Poisson observation model & physiological k_e0 / n_H...")
    pa = _part_a_poisson_and_ke0(sua_u, fixed_p)

    print("Part B — Calibrated slow-wave generators (12 unseen seeds, harmonized 42-bin target)...")
    pb = _part_b_slowwave_generators(coh_h, pa["variants"]["S1_poisson_free_ke0"], fixed_p)

    payload = {
        "schema_version": "jaxfne_research.propofol_v5_poisson_obs_and_slowwave.v1",
        "programme": "SCI-PROPOFOL-MULTISCALE",
        "research_sha": git_head(REPO_ROOT),
        "data_source_class": "public_preprocessed_empirical",
        "dosing_schedule_provenance": "session_metadata_schedule",
        "disclaimer": "Non-clinical macaque modeling only; NO human clinical claims.",
        "elapsed_s": float(time.time() - t0),
        "part_a_poisson_obs_and_ke0": pa,
        "part_b_calibrated_slowwave_generators": pb,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    print(f"WROTE {OUT_PATH} in {payload['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
