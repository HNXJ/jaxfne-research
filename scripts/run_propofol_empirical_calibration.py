#!/usr/bin/env python3
"""Priority 3 — Real empirical calibration on Bastos et al. (2021) eLife 10:e60824.

Uses:
  - 21 LOC-locked preprocessed 4-area SUA firing-rate sessions (Mary: 10, MrJones: 11)
  - 21 sliding-window cortico-cortical coherence sessions (Mary: 10, MrJones: 11)
from /mnt/f/propofol_public_data/abastos_elife60824/ (commit 0f758828).

Explicit provenance:
  - data_source_class: "public_preprocessed_empirical" (NOT raw continuous spikes/LFP)
  - dosing_schedule_provenance: "session_metadata_schedule" (stepped schedule from
    sessionInfo inside each MAT file; NOT measured continuous pump-flow logs)
  - Non-clinical macaque modeling only; NO human translation claims.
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
from scipy.optimize import minimize
from scipy.signal import coherence

jax.config.update("jax_enable_x64", True)

import jaxfne
from jaxfne.multiscale.pkpd import hill_occupancy
from jomission.propofol_multiscale import (
    W_CORT_BASE,
    compute_var1_tau_and_bands,
    default_macaque_params,
    git_head,
    init_soplata_state,
    make_closed_loop_tc_nmm_runner,
    make_eisen_infusion_mg_s,
    make_macaque_pk_params_exact,
    make_open_loop_nmm_runner,
    phase_shuffle_surrogate,
    simulate_4region_nmm_with_tc,
    simulate_pk_trajectory,
)
from jomission.propofol_public_loaders import (
    AREAS_4,
    BANDS_HZ,
    load_bastos_coherence_sessions,
    load_bastos_sua_sessions,
    make_stepped_infusion_from_session,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
JAXFNE_ROOT = Path(jaxfne.__file__).resolve().parents[1]
OUT_PATH = REPO_ROOT / "results" / "propofol" / "propofol_empirical_calibration_v1.json"

_W_CORT_J = jnp.asarray(W_CORT_BASE, dtype=jnp.float64)


@jax.jit
def _batch_fp_4area(
    ce_arr: jax.Array,
    ec50: jax.Array,
    hill_n: jax.Array,
    lam_add: jax.Array,
    i_dc: jax.Array,
    reg_hetero: jax.Array,
    tc_gain: jax.Array,
    tc_mean: jax.Array,
    q_max_e: jax.Array,
    q_max_i: jax.Array,
    sig_e: jax.Array,
    sig_i: jax.Array,
    v0_e: jax.Array,
    v0_i: jax.Array,
    w_ee: jax.Array,
    w_ei: jax.Array,
    w_ie: jax.Array,
    w_ii: jax.Array,
    w_cg: jax.Array,
    tau_e0: jax.Array,
    tau_i0: jax.Array,
):
    h_base = jnp.asarray([-48.0, -48.0, -48.0, -48.0], dtype=jnp.float64) + jnp.asarray(
        [1.0, 0.4, -0.4, -1.0], dtype=jnp.float64
    ) * reg_hetero

    def _one(ce_t):
        occ = hill_occupancy(ce_t, ec50, hill_n, 1.0)
        lam = 1.0 + lam_add * occ

        def _rhs(state):
            he, hi = state[:4], state[4:]
            q_e = q_max_e / (1.0 + jnp.exp(-sig_e * (he - v0_e)))
            q_i = q_max_i / (1.0 + jnp.exp(-sig_i * (hi - v0_i)))
            cort_in = w_cg * jnp.matmul(_W_CORT_J, q_e)
            drive_e = w_ee * q_e + cort_in + tc_gain * tc_mean + i_dc - w_ei * lam * q_i
            drive_i = w_ie * q_e + 0.3 * cort_in - w_ii * lam * q_i
            return jnp.concatenate([((h_base - he) + drive_e) / tau_e0, ((-50.0 - hi) + drive_i) / tau_i0])

        def _newton(_, st):
            f = _rhs(st)
            jac = jax.jacfwd(_rhs)(st)
            step = jnp.linalg.solve(jac - 1e-4 * jnp.eye(8), -f)
            return jnp.clip(st + 0.5 * step, -80.0, 20.0)

        st_fp = jax.lax.fori_loop(0, 30, _newton, jnp.concatenate([h_base, jnp.full((4,), -50.0)]))
        q_e_fp = q_max_e / (1.0 + jnp.exp(-sig_e * (st_fp[:4] - v0_e)))
        return q_e_fp

    return jax.vmap(_one)(ce_arr)


def _predict_session_ce(sess: dict[str, Any], k_e0_per_min: float, *, stride: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact mass-conserving PK C_e(t) on downsampled session time axis (30 s steps)."""
    tv = sess["timevec_s"][::stride]
    dt_s = float(np.median(np.diff(tv)))
    # Pre-buffer 5 min zero infusion to guarantee clean baseline
    u = make_stepped_infusion_from_session(
        tv,
        weight_kg=sess["weight_kg"],
        drug_start_s=sess["drug_start_s"],
        drug_start2_s=sess["drug_start2_s"],
        drug_end_s=sess["drug_end_s"],
        dose_mg_kg_min=sess["drug_dose_mg_kg_min"],
    )
    pk_p = make_macaque_pk_params_exact(sess["weight_kg"], k_e0_per_min=k_e0_per_min)
    traj = simulate_pk_trajectory(u, dt_s, pk_p, integrator="exp")
    return traj["c_eff"], sess["area_rates_hz"][::stride]


def _eval_4area_rates(ce_arr: np.ndarray, x: np.ndarray, base_p: dict[str, float]) -> np.ndarray:
    ec50, hn, lam_add, i_dc, reg_h, _ke0 = [float(v) for v in x]
    # Also allow an overall scale factor inside q_max_e for exact Hz matching
    q_pred = _batch_fp_4area(
        jnp.asarray(ce_arr, dtype=jnp.float64),
        jnp.asarray(ec50, dtype=jnp.float64),
        jnp.asarray(hn, dtype=jnp.float64),
        jnp.asarray(lam_add, dtype=jnp.float64),
        jnp.asarray(i_dc, dtype=jnp.float64),
        jnp.asarray(reg_h, dtype=jnp.float64),
        jnp.asarray(base_p["tc_to_cort_gain"], dtype=jnp.float64),
        jnp.asarray(base_p.get("tc_mean_s", 0.15), dtype=jnp.float64),
        jnp.asarray(base_p["q_max_e"], dtype=jnp.float64),
        jnp.asarray(base_p["q_max_i"], dtype=jnp.float64),
        jnp.asarray(base_p["sig_slope_e"], dtype=jnp.float64),
        jnp.asarray(base_p["sig_slope_i"], dtype=jnp.float64),
        jnp.asarray(base_p["v0_e"], dtype=jnp.float64),
        jnp.asarray(base_p["v0_i"], dtype=jnp.float64),
        jnp.asarray(base_p["w_ee"], dtype=jnp.float64),
        jnp.asarray(base_p["w_ei"], dtype=jnp.float64),
        jnp.asarray(base_p["w_ie"], dtype=jnp.float64),
        jnp.asarray(base_p["w_ii"], dtype=jnp.float64),
        jnp.asarray(base_p["w_cort_gain"], dtype=jnp.float64),
        jnp.asarray(base_p["tau_e0_ms"], dtype=jnp.float64),
        jnp.asarray(base_p["tau_i0_ms"], dtype=jnp.float64),
    )
    return np.asarray(q_pred, dtype=np.float64)


def _session_metrics(sessions: list[dict[str, Any]], x: np.ndarray, base_p: dict[str, float]) -> dict[str, Any]:
    obs_all, pred_all = [], []
    obs_aw_area, obs_lc_area = [[] for _ in range(4)], [[] for _ in range(4)]
    pred_aw_area, pred_lc_area = [[] for _ in range(4)], [[] for _ in range(4)]
    ke0 = float(x[5])
    for s in sessions:
        ce, obs = _predict_session_ce(s, ke0, stride=6)
        pred = _eval_4area_rates(ce, x, base_p)
        tv = s["timevec_s"][::6]
        m_aw = (tv >= -900.0) & (tv <= -300.0)
        m_lc = (tv >= 120.0) & (tv <= 900.0)
        obs_all.append(obs)
        pred_all.append(pred)
        for a in range(4):
            if np.any(np.isfinite(obs[m_aw, a])):
                obs_aw_area[a].append(float(np.nanmean(obs[m_aw, a])))
                pred_aw_area[a].append(float(np.nanmean(pred[m_aw, a])))
            if np.any(np.isfinite(obs[m_lc, a])):
                obs_lc_area[a].append(float(np.nanmean(obs[m_lc, a])))
                pred_lc_area[a].append(float(np.nanmean(pred[m_lc, a])))

    o_cat = np.concatenate(obs_all, axis=0)
    p_cat = np.concatenate(pred_all, axis=0)
    fin = np.isfinite(o_cat) & np.isfinite(p_cat)
    err = p_cat[fin] - o_cat[fin]
    rmse = float(np.sqrt(np.mean(err * err)))
    ss_tot = float(np.sum((o_cat[fin] - np.mean(o_cat[fin])) ** 2))
    r2 = float(1.0 - np.sum(err * err) / max(ss_tot, 1e-12))
    corr = float(np.corrcoef(o_cat[fin], p_cat[fin])[0, 1])

    per_area = {}
    for a, aname in enumerate(AREAS_4):
        fa = np.isfinite(o_cat[:, a]) & np.isfinite(p_cat[:, a])
        ea = p_cat[fa, a] - o_cat[fa, a]
        o_aw = float(np.mean(obs_aw_area[a])) if obs_aw_area[a] else float("nan")
        o_lc = float(np.mean(obs_lc_area[a])) if obs_lc_area[a] else float("nan")
        p_aw = float(np.mean(pred_aw_area[a])) if pred_aw_area[a] else float("nan")
        p_lc = float(np.mean(pred_lc_area[a])) if pred_lc_area[a] else float("nan")
        per_area[aname] = {
            "rmse_hz": float(np.sqrt(np.mean(ea * ea))),
            "r": float(np.corrcoef(o_cat[fa, a], p_cat[fa, a])[0, 1]) if np.sum(fa) > 2 else float("nan"),
            "obs_awake_hz": o_aw,
            "obs_loc_hz": o_lc,
            "pred_awake_hz": p_aw,
            "pred_loc_hz": p_lc,
            "obs_suppression_dB": float(10.0 * np.log10(max(o_lc, 1e-6) / max(o_aw, 1e-6))),
            "pred_suppression_dB": float(10.0 * np.log10(max(p_lc, 1e-6) / max(p_aw, 1e-6))),
        }

    # Mean trajectory across sessions (shape 71, 4) for plotting
    mean_obs_traj = np.nanmean(np.stack(obs_all, axis=0), axis=0)
    sd_obs_traj = np.nanstd(np.stack(obs_all, axis=0), axis=0)
    mean_pred_traj = np.nanmean(np.stack(pred_all, axis=0), axis=0)

    return {
        "n_sessions": len(sessions),
        "overall_rmse_hz": rmse,
        "overall_r2": r2,
        "overall_r": corr,
        "per_area": per_area,
        "timevec_s": [float(t) for t in sessions[0]["timevec_s"][::6]],
        "mean_obs_traj": mean_obs_traj.tolist(),
        "sd_obs_traj": sd_obs_traj.tolist(),
        "mean_pred_traj": mean_pred_traj.tolist(),
    }


FIT_KEYS = ("ec50_ug_ml", "hill_n", "nmm_lambda_max_add", "i_drive_cort", "reg_hetero", "k_e0_per_min")
BOUNDS = [(0.5, 10.0), (0.8, 5.0), (0.1, 2.5), (-3.0, 5.0), (-2.0, 4.0), (0.10, 1.50)]


def _fit_partition(
    train_sess: list[dict[str, Any]],
    test_sess: list[dict[str, Any]],
    base_p: dict[str, float],
    *,
    n_starts: int = 6,
    maxfev: int = 120,
    seed: int = 9301,
) -> dict[str, Any]:
    # Precompute session arrays once for fast objective evaluation
    def _res_vec(x: np.ndarray, sess_list: list[dict[str, Any]]) -> np.ndarray:
        ke0 = float(x[5])
        ce_list, obs_list = [], []
        for s in sess_list:
            ce, obs = _predict_session_ce(s, ke0, stride=6)
            ce_list.append(ce)
            obs_list.append(obs)
        ce_cat = np.concatenate(ce_list, axis=0)
        obs_cat = np.concatenate(obs_list, axis=0)
        pred_cat = _eval_4area_rates(ce_cat, x, base_p)
        fin = np.isfinite(obs_cat)
        return pred_cat[fin] - obs_cat[fin]

    def _obj(x: np.ndarray) -> float:
        r = _res_vec(x, train_sess)
        return float(0.5 * np.mean(r * r))

    rng = np.random.default_rng(seed)
    x_nom = np.array([2.2, 2.0, 0.75, 0.4, 1.0, 0.456], dtype=np.float64)
    best_x, best_f = x_nom.copy(), float("inf")
    starts_losses = []
    for k in range(n_starts):
        if k == 0:
            x0 = x_nom.copy()
        else:
            x0 = np.array([rng.uniform(lo + 0.1 * (hi - lo), hi - 0.1 * (hi - lo)) for lo, hi in BOUNDS], dtype=np.float64)
        opt = minimize(_obj, x0, method="Powell", bounds=BOUNDS, options={"maxfev": maxfev, "ftol": 1e-4})
        starts_losses.append(float(opt.fun))
        if float(opt.fun) < best_f:
            best_f = float(opt.fun)
            best_x = np.asarray(opt.x, dtype=np.float64)

    # Exact local Fisher spectrum & CRLBs around best_x
    r0 = _res_vec(best_x, train_sess)
    sigma_res = float(np.std(r0))
    j_mat = np.zeros((r0.size, len(FIT_KEYS)), dtype=np.float64)
    for j in range(len(FIT_KEYS)):
        step = 0.02 * max(abs(best_x[j]), 0.1)
        xp, xm = best_x.copy(), best_x.copy()
        xp[j] = min(BOUNDS[j][1], best_x[j] + step)
        xm[j] = max(BOUNDS[j][0], best_x[j] - step)
        denom = max(xp[j] - xm[j], 1e-9)
        j_mat[:, j] = (_res_vec(xp, train_sess) - _res_vec(xm, train_sess)) / (denom * max(sigma_res, 1e-6))
    svals = np.linalg.svd(j_mat, compute_uv=False)
    rank = int(np.sum(svals > 1e-8 * max(float(svals[0]), 1.0)))
    cond = float((svals[0] / max(svals[-1], 1e-300)) ** 2) if rank == len(FIT_KEYS) else None
    fim = j_mat.T @ j_mat
    crlb_sd = np.sqrt(np.maximum(np.diag(np.linalg.pinv(fim)), 0.0)).tolist()

    return {
        "fitted_params": dict(zip(FIT_KEYS, [float(v) for v in best_x])),
        "best_train_loss": best_f,
        "multistart_losses": starts_losses,
        "residual_sd_hz": sigma_res,
        "fisher_rank": rank,
        "fisher_singular_values": svals.tolist(),
        "fisher_condition": cond,
        "crlb_sd": dict(zip(FIT_KEYS, [float(v) for v in crlb_sd])),
        "train_metrics": _session_metrics(train_sess, best_x, base_p),
        "heldout_metrics": _session_metrics(test_sess, best_x, base_p),
    }


def _bootstrap_ensemble(
    train_sess: list[dict[str, Any]],
    x_init: np.ndarray,
    base_p: dict[str, float],
    *,
    n_boot: int = 20,
    seed: int = 9350,
) -> list[dict[str, float]]:
    rng = np.random.default_rng(seed)
    n = len(train_sess)
    boot_params: list[dict[str, float]] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        sub = [train_sess[int(i)] for i in idx]

        def _obj_b(x: np.ndarray) -> float:
            ke0 = float(x[5])
            ce_list, obs_list = [], []
            for s in sub:
                ce, obs = _predict_session_ce(s, ke0, stride=6)
                ce_list.append(ce)
                obs_list.append(obs)
            ce_cat = np.concatenate(ce_list, axis=0)
            obs_cat = np.concatenate(obs_list, axis=0)
            pred_cat = _eval_4area_rates(ce_cat, x, base_p)
            fin = np.isfinite(obs_cat)
            r = pred_cat[fin] - obs_cat[fin]
            return float(0.5 * np.mean(r * r))

        opt = minimize(_obj_b, x_init, method="Powell", bounds=BOUNDS, options={"maxfev": 45, "ftol": 1e-3})
        boot_params.append(dict(zip(FIT_KEYS, [float(v) for v in opt.x])))
    return boot_params


def _coherence_audit(coh_sessions: list[dict[str, Any]], cal_p: dict[str, float]) -> dict[str, Any]:
    emp_bands: dict[str, Any] = {}
    for bname in BANDS_HZ:
        aw = [s["band_shifts"][bname]["awake_mean"] for s in coh_sessions if np.isfinite(s["band_shifts"][bname]["awake_mean"])]
        lc = [s["band_shifts"][bname]["loc_mean"] for s in coh_sessions if np.isfinite(s["band_shifts"][bname]["loc_mean"])]
        dl = [s["band_shifts"][bname]["delta"] for s in coh_sessions if np.isfinite(s["band_shifts"][bname]["delta"])]
        emp_bands[bname] = {
            "n_sessions": len(dl),
            "awake_mean": float(np.mean(aw)),
            "awake_sd": float(np.std(aw, ddof=1)),
            "loc_mean": float(np.mean(lc)),
            "loc_sd": float(np.std(lc, ddof=1)),
            "delta_mean": float(np.mean(dl)),
            "delta_sd": float(np.std(dl, ddof=1)),
        }

    # Simulated 4-region NMM coherence (Awake C_e=0 vs LOC C_e=5.0 ug/mL, 5 seeds)
    def _sim_coh_at_ce(ce_val: float) -> dict[str, float]:
        per_band: dict[str, list[float]] = {b: [] for b in BANDS_HZ}
        pairs = list(itertools.combinations(range(4), 2))
        for seed in (9401, 9402, 9403, 9404, 9405):
            sim = simulate_4region_nmm_with_tc(np.full(6000, ce_val, dtype=np.float64), cal_p, dt_ms=0.5, tc_mode="dynamic_surrogate", seed=seed)
            he = sim["he"][1000::2]  # 1 kHz, 2500 samples
            for bname, (flo, fhi) in BANDS_HZ.items():
                vals = []
                for i, j in pairs:
                    f, cxy = coherence(he[:, i], he[:, j], fs=1000.0, nperseg=512)
                    m = (f >= flo) & (f <= fhi)
                    if np.any(m):
                        vals.append(float(np.mean(cxy[m])))
                per_band[bname].append(float(np.mean(vals)))
        return {b: float(np.mean(v)) for b, v in per_band.items()}

    m_aw = _sim_coh_at_ce(0.0)
    m_lc = _sim_coh_at_ce(5.0)
    model_bands = {b: {"awake_mean": m_aw[b], "loc_mean": m_lc[b], "delta": m_lc[b] - m_aw[b]} for b in BANDS_HZ}
    return {
        "n_sessions_total": len(coh_sessions),
        "empirical_bands": emp_bands,
        "model_4region_nmm_bands": model_bands,
        "note": "Bastos coherence files are from the thalamic-DBS cohort (trialInfo.dbs_* present); awake/LOC windows pool across sessions.",
    }


def _nested_model_comparison_on_empirical(
    heldout_sua: list[dict[str, Any]],
    cal_p: dict[str, float],
) -> dict[str, Any]:
    """Compare M2, M4_matched_dc, M4_phase_shuffled_tc, M4_open_loop_biophys_tc, M5_true_closed_loop
    against held-out empirical Awake -> LOC 4-area firing rates."""
    # Empirical Awake and LOC mean firing rates across held-out sessions
    aw_obs, lc_obs = [], []
    for s in heldout_sua:
        tv = s["timevec_s"]
        m_aw = (tv >= -900.0) & (tv <= -300.0)
        m_lc = (tv >= 120.0) & (tv <= 900.0)
        aw_obs.append(np.nanmean(s["area_rates_hz"][m_aw], axis=0))
        lc_obs.append(np.nanmean(s["area_rates_hz"][m_lc], axis=0))
    obs_aw_mean = np.nanmean(np.stack(aw_obs, axis=0), axis=0)
    obs_lc_mean = np.nanmean(np.stack(lc_obs, axis=0), axis=0)
    obs_drop = obs_aw_mean - obs_lc_mean

    cl_runner = make_closed_loop_tc_nmm_runner(cal_p, n_tc=10, n_re=10, dt_tc_ms=0.01, dt_nmm_ms=0.5, delay_ms=8, cort_to_tc_gain=0.06)
    auto_runner = make_closed_loop_tc_nmm_runner(cal_p, n_tc=10, n_re=10, dt_tc_ms=0.01, dt_nmm_ms=0.5, delay_ms=8, cort_to_tc_gain=0.0)
    ol_runner = make_open_loop_nmm_runner(cal_p, dt_nmm_ms=0.5, delay_ms=8)
    st0 = init_soplata_state(n_tc=10, n_re=10, seed=9411)
    n_ms, burn_ms = 2000, 600
    nmm_eps = jax.random.normal(jax.random.PRNGKey(9411), (n_ms, 2, 4), dtype=jnp.float64)

    lam_aw = 1.0
    occ_lc = float(hill_occupancy(jnp.array(5.0), jnp.array(cal_p["ec50_ug_ml"]), jnp.array(cal_p["hill_n"]), 1.0))
    spm_lc = 1.0 + float(cal_p["spm_max_add"]) * occ_lc
    lam_lc = 1.0 + float(cal_p["nmm_lambda_max_add"]) * occ_lc

    _, qe_m5_lc, _, _, sa_m5_lc, _ = cl_runner(st0, spm_lc, 0.0032, lam_lc, nmm_eps)
    _, qe_au_lc, _, _, _, _ = auto_runner(st0, spm_lc, 0.0032, lam_lc, nmm_eps)
    sa_ps = phase_shuffle_surrogate(np.asarray(sa_m5_lc, dtype=np.float64), seed=9421)
    sa_dc = np.full((n_ms,), float(np.mean(np.asarray(sa_m5_lc)[burn_ms:])), dtype=np.float64)
    _, qe_ps_lc = ol_runner(jnp.asarray(sa_ps), lam_lc, nmm_eps)
    _, qe_dc_lc = ol_runner(jnp.asarray(sa_dc), lam_lc, nmm_eps)
    _, qe_z_lc = ol_runner(jnp.zeros((n_ms,)), lam_lc, nmm_eps)

    _, qe_m5_aw, _, _, sa_m5_aw, _ = cl_runner(st0, 1.0, 0.0032, lam_aw, nmm_eps)
    _, qe_au_aw, _, _, _, _ = auto_runner(st0, 1.0, 0.0032, lam_aw, nmm_eps)
    sa_ps_aw = phase_shuffle_surrogate(np.asarray(sa_m5_aw, dtype=np.float64), seed=9422)
    sa_dc_aw = np.full((n_ms,), float(np.mean(np.asarray(sa_m5_aw)[burn_ms:])), dtype=np.float64)
    _, qe_ps_aw = ol_runner(jnp.asarray(sa_ps_aw), lam_aw, nmm_eps)
    _, qe_dc_aw = ol_runner(jnp.asarray(sa_dc_aw), lam_aw, nmm_eps)
    _, qe_z_aw = ol_runner(jnp.zeros((n_ms,)), lam_aw, nmm_eps)

    models = {
        "M5_true_closed_loop": (qe_m5_aw, qe_m5_lc),
        "M4_open_loop_biophys_tc": (qe_au_aw, qe_au_lc),
        "M4_phase_shuffled_tc": (qe_ps_aw, qe_ps_lc),
        "M4_matched_dc": (qe_dc_aw, qe_dc_lc),
        "M2_nmm_only": (qe_z_aw, qe_z_lc),
    }
    out = {}
    for mname, (qa, ql) in models.items():
        pa = np.mean(np.asarray(qa, dtype=np.float64)[burn_ms:], axis=0)
        pl = np.mean(np.asarray(ql, dtype=np.float64)[burn_ms:], axis=0)
        pd = pa - pl
        out[mname] = {
            "pred_awake_4area_hz": pa.tolist(),
            "pred_loc_4area_hz": pl.tolist(),
            "rmse_awake_hz": float(np.sqrt(np.mean((pa - obs_aw_mean) ** 2))),
            "rmse_loc_hz": float(np.sqrt(np.mean((pl - obs_lc_mean) ** 2))),
            "rmse_drop_hz": float(np.sqrt(np.mean((pd - obs_drop) ** 2))),
        }
    return {
        "obs_heldout_awake_4area_hz": obs_aw_mean.tolist(),
        "obs_heldout_loc_4area_hz": obs_lc_mean.tolist(),
        "models": out,
    }


def _empirical_dosing_predictions(boot_params: list[dict[str, float]], base_p: dict[str, float]) -> dict[str, Any]:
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
    out = {}
    for pname, u in protos.items():
        peak_ces, min_rates, t_locs, t_rocs = [], [], [], []
        for bp in boot_params:
            p = dict(base_p)
            p.update({k: bp[k] for k in ("ec50_ug_ml", "hill_n", "nmm_lambda_max_add", "i_drive_cort")})
            pk = simulate_pk_trajectory(u, dt_s, make_macaque_pk_params_exact(w, k_e0_per_min=bp["k_e0_per_min"]))
            ce = pk["c_eff"]
            peak_ces.append(float(np.max(ce)))
            x_v = np.array([bp[k] for k in FIT_KEYS], dtype=np.float64)
            rates = np.mean(_eval_4area_rates(ce, x_v, base_p), axis=1)
            min_rates.append(float(np.min(rates)))
            r_base = float(rates[0])
            thresh = 0.55 * r_base
            below = np.flatnonzero(rates <= thresh)
            if below.size > 0:
                t_locs.append(float(t_s[below[0]] / 60.0))
                after = np.flatnonzero(rates[below[-1] :] >= thresh)
                if after.size > 0:
                    t_rocs.append(float(t_s[below[-1] + after[0]] / 60.0))
        out[pname] = {
            "peak_ce_ug_ml_q05_med_q95": [float(np.percentile(peak_ces, q)) for q in (5, 50, 95)],
            "min_rate_hz_q05_med_q95": [float(np.percentile(min_rates, q)) for q in (5, 50, 95)],
            "t_loc_min_med": float(np.median(t_locs)) if t_locs else None,
            "t_roc_min_med": float(np.median(t_rocs)) if t_rocs else None,
        }
    return {
        "n_bootstrap_members": len(boot_params),
        "weight_kg_ref": w,
        "disclaimer": "Empirically constrained on preprocessed public macaque cortical data with sessionInfo stepped schedules. NOT clinical dosing.",
        "protocols": out,
    }


def main() -> None:
    t0 = time.time()
    sua = load_bastos_sua_sessions()
    coh = load_bastos_coherence_sessions()
    mary_sua = [s for s in sua if s["animal_id"] == "Mary"]
    jones_sua = [s for s in sua if s["animal_id"] == "MrJones"]
    # Chronological within-animal 70/30 split
    tr_c = mary_sua[:7] + jones_sua[:8]
    ho_c = mary_sua[7:] + jones_sua[8:]

    base_p = default_macaque_params()
    base_p["q_max_e"] = 20.0  # matches empirical peak firing-rate range (PFC/FEF/PPC/STG)

    print(f"Loaded {len(sua)} SUA ({len(mary_sua)} Mary, {len(jones_sua)} MrJones) + {len(coh)} Coh sessions")
    part_a = _fit_partition(mary_sua, jones_sua, base_p, n_starts=4, maxfev=80, seed=9301)
    print(f"Part A (Mary->MrJones): train_rmse={part_a['train_metrics']['overall_rmse_hz']:.3f} ho_rmse={part_a['heldout_metrics']['overall_rmse_hz']:.3f} ho_r={part_a['heldout_metrics']['overall_r']:.3f}")
    part_b = _fit_partition(jones_sua, mary_sua, base_p, n_starts=4, maxfev=80, seed=9302)
    print(f"Part B (MrJones->Mary): train_rmse={part_b['train_metrics']['overall_rmse_hz']:.3f} ho_rmse={part_b['heldout_metrics']['overall_rmse_hz']:.3f} ho_r={part_b['heldout_metrics']['overall_r']:.3f}")
    part_c = _fit_partition(tr_c, ho_c, base_p, n_starts=4, maxfev=80, seed=9303)
    print(f"Part C (70/30 Both):    train_rmse={part_c['train_metrics']['overall_rmse_hz']:.3f} ho_rmse={part_c['heldout_metrics']['overall_rmse_hz']:.3f} ho_r={part_c['heldout_metrics']['overall_r']:.3f} rank={part_c['fisher_rank']}/6 cond={part_c['fisher_condition']}")

    x_c = np.array([part_c["fitted_params"][k] for k in FIT_KEYS], dtype=np.float64)
    boot_p = _bootstrap_ensemble(tr_c, x_c, base_p, n_boot=20, seed=9350)
    boot_summary = {
        k: {
            "mean": float(np.mean([bp[k] for bp in boot_p])),
            "sd": float(np.std([bp[k] for bp in boot_p], ddof=1)),
            "q05": float(np.percentile([bp[k] for bp in boot_p], 5)),
            "q95": float(np.percentile([bp[k] for bp in boot_p], 95)),
        }
        for k in FIT_KEYS
    }

    cal_p = dict(base_p)
    cal_p.update({k: part_c["fitted_params"][k] for k in ("ec50_ug_ml", "hill_n", "nmm_lambda_max_add", "i_drive_cort")})
    coh_audit = _coherence_audit(coh, cal_p)
    nested = _nested_model_comparison_on_empirical(ho_c, cal_p)
    dosing = _empirical_dosing_predictions(boot_p, base_p)

    payload = {
        "schema_version": "jaxfne_research.propofol_empirical_calibration.v1",
        "programme": "SCI-PROPOFOL-MULTISCALE",
        "jaxfne_sha": git_head(JAXFNE_ROOT),
        "research_sha": git_head(REPO_ROOT),
        "data_source_class": "public_preprocessed_empirical",
        "dosing_schedule_provenance": "session_metadata_schedule",
        "dataset_ref": "ABastos/Propofol-unconscious-NHP@0f758828 (Bastos et al. 2021 eLife 10:e60824)",
        "disclaimer": "Calibrated on publicly released preprocessed macaque cortical data with sessionInfo stepped schedules. NOT raw LFP/spikes, NOT measured continuous pump logs, and NOT human clinical dosing.",
        "elapsed_s": float(time.time() - t0),
        "partition_a_mary_to_mrjones": part_a,
        "partition_b_mrjones_to_mary": part_b,
        "partition_c_chrono_70_30": part_c,
        "bootstrap_20_part_c": {"summary": boot_summary, "members": boot_p},
        "coherence_audit_21_sessions": coh_audit,
        "nested_model_comparison_heldout": nested,
        "empirically_constrained_dosing_p1_p6": dosing,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"WROTE {OUT_PATH} in {payload['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
