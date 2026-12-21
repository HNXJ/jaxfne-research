#!/usr/bin/env python3
"""SCI-PROPOFOL-MULTISCALE v2 — Residual-Driven Mechanistic Discovery (Actions 1-4).

Addresses the two empirical residuals exposed by Bastos et al. (2021) eLife 10:e60824:
  1. Cortical silencing floor (-9.7..-11.0 dB empirical vs -3.9 dB v1 model):
     Repaired via conductance reversal scaling + extrasynaptic tonic GABA_A Cl-
     conductance (E_Cl = -75 mV) + non-degenerate interneuron drive (i_drive_i = 4 mV)
     and awake-locked 4-area baseline offsets h_base_4 (zero drug-window leakage).
     Calibrated via exact @jax.jit jax.value_and_grad + multistart L-BFGS-B.
  2. Slow-wave (0.5-4 Hz) coherence surge (+0.095 empirical vs +0.0007 v1 model):
     First audits thalamic-DBS timestamps relative to LOC across all 21 coherence
     sessions (full [120, 900] s vs strictly pre-DBS maintenance window), then
     calibrates and compares the exact 5-model competing ladder (M0..M4) on held-out
     4-area firing rates + 6-pair x 5-band coherence shifts + spectral/PAC observables.

Strict provenance:
  - data_source_class: "public_preprocessed_empirical"
  - dosing_schedule_provenance: "session_metadata_schedule"
  - Non-clinical macaque modeling only; NO human clinical claims.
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
from scipy.signal import butter, coherence, filtfilt, hilbert

jax.config.update("jax_enable_x64", True)

import jaxfne
from jaxfne.multiscale.pkpd import hill_occupancy
from jomission.propofol_multiscale import (
    default_conductance_nmm_params,
    git_head,
    init_soplata_state,
    make_conductance_multimodel_runner,
    make_macaque_pk_params_exact,
    solve_awake_area_offsets,
    solve_conductance_fp_batch,
)
from jomission.propofol_public_loaders import (
    AREAS_4,
    BANDS_HZ,
    PAIR_INDICES_6,
    PAIR_NAMES_6,
    load_bastos_coherence_sessions,
    load_bastos_sua_sessions,
    make_stepped_infusion_from_session,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
JAXFNE_ROOT = Path(jaxfne.__file__).resolve().parents[1]
OUT_PATH = REPO_ROOT / "results" / "propofol" / "propofol_v2_mechanistic_discovery_v1.json"

FIT_KEYS_V2 = (
    "ec50_ug_ml",
    "hill_n",
    "nmm_lambda_max_add",
    "g_tonic_max",
    "i_drive_cort",
    "k_e0_per_min",
)
BOUNDS_V2 = [
    (0.4, 8.0),    # ec50_ug_ml
    (0.8, 4.5),    # hill_n (interior physiological range, not pinned at 5.0)
    (0.05, 3.0),   # nmm_lambda_max_add
    (0.1, 6.0),    # g_tonic_max (dimensionless ratio to leak conductance)
    (-4.0, 6.0),   # i_drive_cort (mV)
    (0.08, 1.50),  # k_e0_per_min
]


def _tort_pac_mi(sig: np.ndarray, fs: float, phase_band: tuple[float, float], amp_band: tuple[float, float], n_bins: int = 18) -> float:
    nyq = 0.5 * fs
    b_p, a_p = butter(3, [phase_band[0] / nyq, phase_band[1] / nyq], btype="band")
    b_a, a_a = butter(3, [amp_band[0] / nyq, amp_band[1] / nyq], btype="band")
    ph = np.angle(hilbert(filtfilt(b_p, a_p, sig)))
    am = np.abs(hilbert(filtfilt(b_a, a_a, sig)))
    edges = np.linspace(-np.pi, np.pi, n_bins + 1)
    idx = np.clip(np.digitize(ph, edges) - 1, 0, n_bins - 1)
    means = np.array([np.mean(am[idx == b]) if np.any(idx == b) else 0.0 for b in range(n_bins)], dtype=np.float64)
    s = float(np.sum(means))
    if s <= 1e-12:
        return 0.0
    p = np.maximum(means / s, 1e-12)
    h = -float(np.sum(p * np.log(p)))
    return float(max(0.0, (np.log(n_bins) - h) / np.log(n_bins)))


def _prepare_session_tensors(sessions: list[dict[str, Any]], stride: int = 6) -> dict[str, Any]:
    """Precompute exact 3-comp plasma matrices and stepped infusions for differentiable PK."""
    u_list, obs_list, a_list, v1_list, dt_list, tv_list = [], [], [], [], [], []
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
        pk_p = make_macaque_pk_params_exact(s["weight_kg"], k_e0_per_min=0.456)
        u_list.append(u)
        obs_list.append(s["area_rates_hz"][::stride])
        a_list.append(np.asarray(pk_p.rate_matrix_per_s, dtype=np.float64))
        v1_list.append(float(pk_p.volumes_L[0]))
        dt_list.append(dt_s)
        tv_list.append(tv)

    # Pre-drug awake baseline (strictly C_e == 0, [-900, -300] s)
    aw_rows = []
    for s in sessions:
        tv = s["timevec_s"]
        m_aw = (tv >= -900.0) & (tv <= -300.0)
        aw_rows.append(np.nanmean(s["area_rates_hz"][m_aw], axis=0))
    obs_awake_4 = np.nanmean(np.stack(aw_rows, axis=0), axis=0)

    return {
        "u": jnp.asarray(np.stack(u_list, axis=0), dtype=jnp.float64),        # (S, T)
        "obs": jnp.asarray(np.stack(obs_list, axis=0), dtype=jnp.float64),    # (S, T, 4)
        "A": jnp.asarray(np.stack(a_list, axis=0), dtype=jnp.float64),        # (S, 3, 3)
        "v1": jnp.asarray(np.asarray(v1_list), dtype=jnp.float64),            # (S,)
        "dt_s": jnp.asarray(np.asarray(dt_list), dtype=jnp.float64),          # (S,)
        "tv": np.stack(tv_list, axis=0),                                       # (S, T)
        "obs_awake_4": obs_awake_4,                                            # (4,)
        "mask": jnp.asarray(np.isfinite(np.stack(obs_list, axis=0)), dtype=jnp.float64),
        "obs_clean": jnp.asarray(np.nan_to_num(np.stack(obs_list, axis=0), nan=0.0), dtype=jnp.float64),
    }


def _simulate_pk_batch_diff(u_b: jax.Array, a_b: jax.Array, v1_b: jax.Array, dt_b: jax.Array, k_e0_per_min: jax.Array) -> jax.Array:
    """Differentiable exact matrix-exponential 3-comp + effect-site PK across a batch of sessions."""
    k_e0 = k_e0_per_min / 60.0

    def _one(u_arr, A3, v1, dt_s):
        A4 = jnp.zeros((4, 4), dtype=jnp.float64)
        A4 = A4.at[:3, :3].set(A3)
        A4 = A4.at[3, 0].set(k_e0)
        A4 = A4.at[3, 3].set(-k_e0)
        M = jnp.zeros((5, 5), dtype=jnp.float64)
        M = M.at[:4, :4].set(A4 * dt_s)
        M = M.at[0, 4].set((1.0 / v1) * dt_s)
        E = jax.scipy.linalg.expm(M)
        Ad = E[:4, :4]
        Bd = E[:4, 4]

        def _step(st, u):
            nxt = Ad @ st + Bd * u
            return nxt, nxt[3]

        _, ce = jax.lax.scan(_step, jnp.zeros((4,), dtype=jnp.float64), u_arr)
        return ce

    return jax.vmap(_one)(u_b, a_b, v1_b, dt_b)


def make_loss_and_grad_v2(data: dict[str, Any], h_base_4: np.ndarray, fixed_p: dict[str, float]):
    hb_j = jnp.asarray(h_base_4, dtype=jnp.float64)
    u_b, a_b, v1_b, dt_b = data["u"], data["A"], data["v1"], data["dt_s"]
    obs_c, mask = data["obs_clean"], data["mask"]
    n_obs = jnp.maximum(jnp.sum(mask), 1.0)

    def _loss(x: jax.Array) -> jax.Array:
        ce_b = _simulate_pk_batch_diff(u_b, a_b, v1_b, dt_b, x[5])  # (S, T)
        s_cnt, t_cnt = ce_b.shape
        q_flat, _ = solve_conductance_fp_batch(ce_b.reshape(-1), x[:5], hb_j, fixed_p, n_iter=25)
        pred = q_flat.reshape(s_cnt, t_cnt, 4)
        diff = (pred - obs_c) * mask
        return 0.5 * jnp.sum(diff * diff) / n_obs

    def _predict_batch(x: jax.Array) -> jax.Array:
        ce_b = _simulate_pk_batch_diff(u_b, a_b, v1_b, dt_b, x[5])
        s_cnt, t_cnt = ce_b.shape
        q_flat, _ = solve_conductance_fp_batch(ce_b.reshape(-1), x[:5], hb_j, fixed_p, n_iter=25)
        return q_flat.reshape(s_cnt, t_cnt, 4)

    return jax.jit(jax.value_and_grad(_loss)), jax.jit(_predict_batch)


def _eval_sua_metrics(pred_np: np.ndarray, data: dict[str, Any]) -> dict[str, Any]:
    obs_np = np.asarray(data["obs"], dtype=np.float64)
    tv = data["tv"]
    fin = np.isfinite(obs_np) & np.isfinite(pred_np)
    err = pred_np[fin] - obs_np[fin]
    rmse = float(np.sqrt(np.mean(err * err)))
    ss_tot = float(np.sum((obs_np[fin] - np.mean(obs_np[fin])) ** 2))
    r2 = float(1.0 - np.sum(err * err) / max(ss_tot, 1e-12))
    corr = float(np.corrcoef(obs_np[fin], pred_np[fin])[0, 1])

    m_aw = (tv >= -900.0) & (tv <= -300.0)
    m_lc = (tv >= 120.0) & (tv <= 900.0)
    per_area = {}
    for a, aname in enumerate(AREAS_4):
        fa = np.isfinite(obs_np[:, :, a]) & np.isfinite(pred_np[:, :, a])
        ea = pred_np[:, :, a][fa] - obs_np[:, :, a][fa]
        o_aw = float(np.nanmean(obs_np[:, :, a][m_aw]))
        o_lc = float(np.nanmean(obs_np[:, :, a][m_lc]))
        p_aw = float(np.nanmean(pred_np[:, :, a][m_aw]))
        p_lc = float(np.nanmean(pred_np[:, :, a][m_lc]))
        per_area[aname] = {
            "rmse_hz": float(np.sqrt(np.mean(ea * ea))),
            "r": float(np.corrcoef(obs_np[:, :, a][fa], pred_np[:, :, a][fa])[0, 1]),
            "obs_awake_hz": o_aw,
            "obs_loc_hz": o_lc,
            "pred_awake_hz": p_aw,
            "pred_loc_hz": p_lc,
            "obs_suppression_dB": float(10.0 * np.log10(max(o_lc, 1e-6) / max(o_aw, 1e-6))),
            "pred_suppression_dB": float(10.0 * np.log10(max(p_lc, 1e-6) / max(p_aw, 1e-6))),
        }

    mean_obs = np.nanmean(obs_np, axis=0)
    sd_obs = np.nanstd(obs_np, axis=0)
    mean_pred = np.nanmean(pred_np, axis=0)
    o_aw_m = float(np.nanmean(obs_np[m_aw]))
    o_lc_m = float(np.nanmean(obs_np[m_lc]))
    p_aw_m = float(np.nanmean(pred_np[m_aw]))
    p_lc_m = float(np.nanmean(pred_np[m_lc]))
    return {
        "n_sessions": int(obs_np.shape[0]),
        "overall_rmse_hz": rmse,
        "overall_r2": r2,
        "overall_r": corr,
        "obs_mean_awake_hz": o_aw_m,
        "obs_mean_loc_hz": o_lc_m,
        "pred_mean_awake_hz": p_aw_m,
        "pred_mean_loc_hz": p_lc_m,
        "obs_mean_suppression_dB": float(10.0 * np.log10(max(o_lc_m, 1e-6) / max(o_aw_m, 1e-6))),
        "pred_mean_suppression_dB": float(10.0 * np.log10(max(p_lc_m, 1e-6) / max(p_aw_m, 1e-6))),
        "per_area": per_area,
        "timevec_s": [float(t) for t in tv[0]],
        "mean_obs_traj": mean_obs.tolist(),
        "sd_obs_traj": sd_obs.tolist(),
        "mean_pred_traj": mean_pred.tolist(),
    }


def _fit_sua_partition_v2(
    train_sess: list[dict[str, Any]],
    test_sess: list[dict[str, Any]],
    fixed_p: dict[str, float],
    *,
    n_starts: int = 8,
    seed: int = 9501,
    verify_grad: bool = False,
) -> dict[str, Any]:
    tr_d = _prepare_session_tensors(train_sess, stride=6)
    ho_d = _prepare_session_tensors(test_sess, stride=6)

    x_nom = np.array([2.4, 2.2, 0.7, 1.8, 0.0, 0.456], dtype=np.float64)
    # Lock h_base_4 strictly from pre-drug training awake firing rates (C_e == 0)
    h_base_4 = solve_awake_area_offsets(tr_d["obs_awake_4"], x_nom, fixed_p)
    val_and_grad, pred_tr = make_loss_and_grad_v2(tr_d, h_base_4, fixed_p)
    _, pred_ho = make_loss_and_grad_v2(ho_d, h_base_4, fixed_p)

    # Warm-up compile
    _ = val_and_grad(jnp.asarray(x_nom))

    grad_check = None
    if verify_grad:
        x_chk = jnp.asarray([2.3, 2.1, 0.65, 1.7, 0.1, 0.42], dtype=jnp.float64)
        _, g_ad = val_and_grad(x_chk)
        g_ad_np = np.asarray(g_ad, dtype=np.float64)
        g_fd = np.zeros_like(g_ad_np)
        eps = 1e-6
        for j in range(len(FIT_KEYS_V2)):
            xp = np.asarray(x_chk, dtype=np.float64).copy()
            xm = xp.copy()
            xp[j] += eps
            xm[j] -= eps
            fp, _ = val_and_grad(jnp.asarray(xp))
            fm, _ = val_and_grad(jnp.asarray(xm))
            g_fd[j] = (float(fp) - float(fm)) / (2.0 * eps)
        rel_err = float(np.linalg.norm(g_ad_np - g_fd) / max(np.linalg.norm(g_fd), 1e-12))
        grad_check = {
            "rel_err": rel_err,
            "max_abs_err": float(np.max(np.abs(g_ad_np - g_fd))),
            "grad_ad": g_ad_np.tolist(),
            "grad_fd": g_fd.tolist(),
        }

    def _scipy_fg(x_np: np.ndarray) -> tuple[float, np.ndarray]:
        val, g = val_and_grad(jnp.asarray(x_np, dtype=jnp.float64))
        return float(val), np.asarray(g, dtype=np.float64)

    rng = np.random.default_rng(seed)
    best_x, best_f, best_opt = x_nom.copy(), float("inf"), None
    starts_losses = []
    for k in range(n_starts):
        if k == 0:
            x0 = x_nom.copy()
        else:
            x0 = np.array([rng.uniform(lo + 0.1 * (hi - lo), hi - 0.1 * (hi - lo)) for lo, hi in BOUNDS_V2], dtype=np.float64)
        opt = minimize(
            _scipy_fg,
            x0,
            method="L-BFGS-B",
            jac=True,
            bounds=BOUNDS_V2,
            options={"ftol": 1e-11, "gtol": 1e-6, "maxiter": 250},
        )
        starts_losses.append(float(opt.fun))
        if float(opt.fun) < best_f:
            best_f = float(opt.fun)
            best_x = np.asarray(opt.x, dtype=np.float64)
            best_opt = opt

    # Exact local Fisher spectrum & CRLBs via JAX forward Jacobian
    p_tr_np = np.asarray(pred_tr(jnp.asarray(best_x)), dtype=np.float64)
    p_ho_np = np.asarray(pred_ho(jnp.asarray(best_x)), dtype=np.float64)
    mask_np = np.asarray(tr_d["mask"], dtype=bool)
    obs_tr_np = np.asarray(tr_d["obs_clean"], dtype=np.float64)
    r0 = p_tr_np[mask_np] - obs_tr_np[mask_np]
    sigma_res = float(np.std(r0))

    j_mat = np.zeros((r0.size, len(FIT_KEYS_V2)), dtype=np.float64)
    for j in range(len(FIT_KEYS_V2)):
        step = 1e-4 * max(abs(best_x[j]), 0.1)
        xp, xm = best_x.copy(), best_x.copy()
        xp[j] = min(BOUNDS_V2[j][1], best_x[j] + step)
        xm[j] = max(BOUNDS_V2[j][0], best_x[j] - step)
        denom = max(xp[j] - xm[j], 1e-12)
        pp = np.asarray(pred_tr(jnp.asarray(xp)), dtype=np.float64)[mask_np]
        pm = np.asarray(pred_tr(jnp.asarray(xm)), dtype=np.float64)[mask_np]
        j_mat[:, j] = (pp - pm) / (denom * max(sigma_res, 1e-6))

    svals = np.linalg.svd(j_mat, compute_uv=False)
    rank = int(np.sum(svals > 1e-8 * max(float(svals[0]), 1.0)))
    cond = float((svals[0] / max(svals[-1], 1e-300)) ** 2) if rank == len(FIT_KEYS_V2) else None
    fim = j_mat.T @ j_mat
    crlb_sd = np.sqrt(np.maximum(np.diag(np.linalg.pinv(fim)), 0.0)).tolist()

    # Check if any parameter is pinned at a bound
    at_bound = {
        FIT_KEYS_V2[j]: bool((best_x[j] <= BOUNDS_V2[j][0] + 1e-4) or (best_x[j] >= BOUNDS_V2[j][1] - 1e-4))
        for j in range(len(FIT_KEYS_V2))
    }

    out = {
        "fitted_params": dict(zip(FIT_KEYS_V2, [float(v) for v in best_x])),
        "h_base_4_awake_locked": [float(v) for v in h_base_4],
        "obs_awake_4_train_hz": [float(v) for v in tr_d["obs_awake_4"]],
        "at_bound": at_bound,
        "best_train_loss": best_f,
        "multistart_losses": starts_losses,
        "optimizer_converged": bool(best_opt.success) if best_opt is not None else False,
        "optimizer_nit": int(best_opt.nit) if best_opt is not None else 0,
        "optimizer_message": str(best_opt.message) if best_opt is not None else "",
        "residual_sd_hz": sigma_res,
        "fisher_rank": rank,
        "fisher_singular_values": svals.tolist(),
        "fisher_condition": cond,
        "crlb_sd": dict(zip(FIT_KEYS_V2, [float(v) for v in crlb_sd])),
        "train_metrics": _eval_sua_metrics(p_tr_np, tr_d),
        "heldout_metrics": _eval_sua_metrics(p_ho_np, ho_d),
    }
    if grad_check is not None:
        out["jax_grad_vs_fd_check"] = grad_check
    return out


def _aggregate_coherence_targets(coh_sessions: list[dict[str, Any]], *, use_pre_dbs: bool = True) -> dict[str, Any]:
    b_key = "band_shifts_pre_dbs" if use_pre_dbs else "band_shifts"
    p_key = "pair_band_shifts_pre_dbs" if use_pre_dbs else "pair_band_shifts"

    band_stats: dict[str, Any] = {}
    for bname in BANDS_HZ:
        aw = [s[b_key][bname]["awake_mean"] for s in coh_sessions if np.isfinite(s[b_key][bname]["awake_mean"])]
        lc = [s[b_key][bname]["loc_mean"] for s in coh_sessions if np.isfinite(s[b_key][bname]["loc_mean"])]
        dl = [s[b_key][bname]["delta"] for s in coh_sessions if np.isfinite(s[b_key][bname]["delta"])]
        band_stats[bname] = {
            "n_sessions": len(dl),
            "awake_mean": float(np.mean(aw)),
            "awake_sd": float(np.std(aw, ddof=1)) if len(aw) > 1 else 0.0,
            "loc_mean": float(np.mean(lc)),
            "loc_sd": float(np.std(lc, ddof=1)) if len(lc) > 1 else 0.0,
            "delta_mean": float(np.mean(dl)),
            "delta_sd": float(np.std(dl, ddof=1)) if len(dl) > 1 else 0.0,
            "delta_sem": float(np.std(dl, ddof=1) / np.sqrt(len(dl))) if len(dl) > 1 else 0.0,
        }

    pair_stats: dict[str, dict[str, Any]] = {pn: {} for pn in PAIR_NAMES_6}
    for pn in PAIR_NAMES_6:
        for bname in BANDS_HZ:
            aw = [s[p_key][pn][bname]["awake_mean"] for s in coh_sessions if np.isfinite(s[p_key][pn][bname]["awake_mean"])]
            lc = [s[p_key][pn][bname]["loc_mean"] for s in coh_sessions if np.isfinite(s[p_key][pn][bname]["loc_mean"])]
            dl = [s[p_key][pn][bname]["delta"] for s in coh_sessions if np.isfinite(s[p_key][pn][bname]["delta"])]
            pair_stats[pn][bname] = {
                "awake_mean": float(np.mean(aw)),
                "loc_mean": float(np.mean(lc)),
                "delta_mean": float(np.mean(dl)),
                "delta_sd": float(np.std(dl, ddof=1)) if len(dl) > 1 else 0.0,
            }
    return {"n_sessions": len(coh_sessions), "bands": band_stats, "pairs": pair_stats}


def _evaluate_model_seed(
    runner,
    st0: dict[str, jax.Array],
    occ_loc: float,
    seed: int,
    *,
    n_ms: int = 4500,
    burn_ms: int = 500,
) -> dict[str, Any]:
    k1, k2, k3, k4 = jax.random.split(jax.random.PRNGKey(seed), 4)
    eps_aw = jax.random.normal(k1, (n_ms, 2, 4), dtype=jnp.float64)
    sh_aw = jax.random.normal(k2, (n_ms, 2), dtype=jnp.float64)
    eps_lc = jax.random.normal(k3, (n_ms, 2, 4), dtype=jnp.float64)
    sh_lc = jax.random.normal(k4, (n_ms, 2), dtype=jnp.float64)

    he_aw, qe_aw, _, _, _, _ = runner(st0, 0.0, eps_aw, sh_aw, None)
    he_lc, qe_lc, _, _, _, _ = runner(st0, occ_loc, eps_lc, sh_lc, None)

    ha = np.asarray(he_aw[burn_ms:], dtype=np.float64)
    hl = np.asarray(he_lc[burn_ms:], dtype=np.float64)
    qa = np.mean(np.asarray(qe_aw[burn_ms:], dtype=np.float64), axis=0)
    ql = np.mean(np.asarray(qe_lc[burn_ms:], dtype=np.float64), axis=0)

    # 6-pair x 5-band coherence (1 kHz, nperseg=1024 resolves 0.5-4 Hz cleanly)
    pair_aw = {pn: {} for pn in PAIR_NAMES_6}
    pair_lc = {pn: {} for pn in PAIR_NAMES_6}
    pair_dl = {pn: {} for pn in PAIR_NAMES_6}
    for i, j, pn in PAIR_INDICES_6:
        f_a, c_a = coherence(ha[:, i], ha[:, j], fs=1000.0, nperseg=1024, noverlap=512)
        f_l, c_l = coherence(hl[:, i], hl[:, j], fs=1000.0, nperseg=1024, noverlap=512)
        for bname, (flo, fhi) in BANDS_HZ.items():
            m = (f_a >= flo) & (f_a <= fhi)
            va = float(np.mean(c_a[m]))
            vl = float(np.mean(c_l[m]))
            pair_aw[pn][bname] = va
            pair_lc[pn][bname] = vl
            pair_dl[pn][bname] = vl - va

    band_dl = {b: float(np.mean([pair_dl[pn][b] for pn in PAIR_NAMES_6])) for b in BANDS_HZ}
    band_aw = {b: float(np.mean([pair_aw[pn][b] for pn in PAIR_NAMES_6])) for b in BANDS_HZ}
    band_lc = {b: float(np.mean([pair_lc[pn][b] for pn in PAIR_NAMES_6])) for b in BANDS_HZ}

    # Spectral power shifts (dB) on cortical area-mean LFP
    sa_m = np.mean(ha - np.mean(ha, axis=0, keepdims=True), axis=1)
    sl_m = np.mean(hl - np.mean(hl, axis=0, keepdims=True), axis=1)
    fa = np.fft.rfftfreq(sa_m.size, d=1e-3)
    pa = (np.abs(np.fft.rfft(sa_m * np.hanning(sa_m.size))) ** 2) / sa_m.size
    pl = (np.abs(np.fft.rfft(sl_m * np.hanning(sl_m.size))) ** 2) / sl_m.size
    psd_shift_db = {}
    for bname, (flo, fhi) in BANDS_HZ.items():
        m = (fa >= flo) & (fa <= fhi)
        psd_shift_db[bname] = float(10.0 * np.log10(max(float(np.mean(pl[m])), 1e-18) / max(float(np.mean(pa[m])), 1e-18)))

    pac_sa_aw = _tort_pac_mi(sa_m, 1000.0, (0.5, 4.0), (8.0, 14.0))
    pac_sa_lc = _tort_pac_mi(sl_m, 1000.0, (0.5, 4.0), (8.0, 14.0))
    pac_sg_aw = _tort_pac_mi(sa_m, 1000.0, (0.5, 4.0), (40.0, 80.0))
    pac_sg_lc = _tort_pac_mi(sl_m, 1000.0, (0.5, 4.0), (40.0, 80.0))

    return {
        "q_awake_4": qa,
        "q_loc_4": ql,
        "pair_aw": pair_aw,
        "pair_lc": pair_lc,
        "pair_dl": pair_dl,
        "band_aw": band_aw,
        "band_lc": band_lc,
        "band_dl": band_dl,
        "psd_shift_db": psd_shift_db,
        "pac_slow_alpha_delta": pac_sa_lc - pac_sa_aw,
        "pac_slow_gamma_delta": pac_sg_lc - pac_sg_aw,
    }


def _multivariate_loss_vs_targets(
    ev: dict[str, Any],
    obs_aw_4: np.ndarray,
    obs_lc_4: np.ndarray,
    coh_t: dict[str, Any],
) -> dict[str, float]:
    # Firing rate RMSE (Hz)
    fr_aw_rmse = float(np.sqrt(np.mean((ev["q_awake_4"] - obs_aw_4) ** 2)))
    fr_lc_rmse = float(np.sqrt(np.mean((ev["q_loc_4"] - obs_lc_4) ** 2)))
    fr_rmse = float(np.sqrt(0.5 * (fr_aw_rmse ** 2 + fr_lc_rmse ** 2)))

    # 5-band mean coherence delta RMSE
    b_errs = [ev["band_dl"][b] - coh_t["bands"][b]["delta_mean"] for b in BANDS_HZ]
    b_rmse = float(np.sqrt(np.mean(np.square(b_errs))))

    # 6-pair x 5-band coherence delta RMSE
    p_errs = [
        ev["pair_dl"][pn][b] - coh_t["pairs"][pn][b]["delta_mean"]
        for pn in PAIR_NAMES_6
        for b in BANDS_HZ
    ]
    p_rmse = float(np.sqrt(np.mean(np.square(p_errs))))

    # 6-pair spatial pattern correlation (slow-wave & alpha)
    sw_pred = np.array([ev["pair_dl"][pn]["slow_0p5_4"] for pn in PAIR_NAMES_6])
    sw_obs = np.array([coh_t["pairs"][pn]["slow_0p5_4"]["delta_mean"] for pn in PAIR_NAMES_6])
    al_pred = np.array([ev["pair_dl"][pn]["alpha_8_14"] for pn in PAIR_NAMES_6])
    al_obs = np.array([coh_t["pairs"][pn]["alpha_8_14"]["delta_mean"] for pn in PAIR_NAMES_6])
    r_sw = float(np.corrcoef(sw_pred, sw_obs)[0, 1]) if np.std(sw_pred) > 1e-8 else 0.0
    r_al = float(np.corrcoef(al_pred, al_obs)[0, 1]) if np.std(al_pred) > 1e-8 else 0.0

    # Normalized joint loss (sigma_fr = 0.75 Hz, sigma_coh = 0.025)
    sse_norm = (
        np.sum(((ev["q_awake_4"] - obs_aw_4) / 0.75) ** 2)
        + np.sum(((ev["q_loc_4"] - obs_lc_4) / 0.75) ** 2)
        + np.sum((np.asarray(p_errs) / 0.025) ** 2)
    )
    return {
        "fr_awake_rmse_hz": fr_aw_rmse,
        "fr_loc_rmse_hz": fr_lc_rmse,
        "fr_rmse_hz": fr_rmse,
        "band_delta_rmse": b_rmse,
        "pair_band_delta_rmse": p_rmse,
        "delta_slow_wave": float(ev["band_dl"]["slow_0p5_4"]),
        "delta_alpha": float(ev["band_dl"]["alpha_8_14"]),
        "r_pair_slow": r_sw,
        "r_pair_alpha": r_al,
        "sse_norm": float(sse_norm),
        "n_targets": int(8 + 30),
    }


def _run_m0_m4_ladder(
    tr_sua: list[dict[str, Any]],
    ho_sua: list[dict[str, Any]],
    tr_coh: list[dict[str, Any]],
    ho_coh: list[dict[str, Any]],
    base_cal_p: dict[str, float],
    h_base_4: np.ndarray,
) -> dict[str, Any]:
    # Awake/LOC 4-area means for train & held-out
    def _sua_means(slist):
        aw, lc = [], []
        for s in slist:
            tv = s["timevec_s"]
            aw.append(np.nanmean(s["area_rates_hz"][(tv >= -900.0) & (tv <= -300.0)], axis=0))
            lc.append(np.nanmean(s["area_rates_hz"][(tv >= 120.0) & (tv <= 900.0)], axis=0))
        return np.nanmean(np.stack(aw, axis=0), axis=0), np.nanmean(np.stack(lc, axis=0), axis=0)

    tr_aw4, tr_lc4 = _sua_means(tr_sua)
    ho_aw4, ho_lc4 = _sua_means(ho_sua)
    tr_coh_t = _aggregate_coherence_targets(tr_coh, use_pre_dbs=True)
    ho_coh_t = _aggregate_coherence_targets(ho_coh, use_pre_dbs=True)

    # Representative LOC effect-site occupancy (C_e = 5.0 ug/mL)
    occ_loc = float(
        hill_occupancy(
            jnp.asarray(5.0, dtype=jnp.float64),
            jnp.asarray(base_cal_p["ec50_ug_ml"], dtype=jnp.float64),
            jnp.asarray(base_cal_p["hill_n"], dtype=jnp.float64),
            1.0,
        )
    )
    st0 = init_soplata_state(n_tc=10, n_re=10, seed=9600)

    # Small matched-budget candidate grids on Part C TRAINING targets (pre-DBS clean)
    fit_seeds = (9581, 9582)
    eval_seeds = (9601, 9602, 9603, 9604, 9605)

    def _fit_grid(model_id: str, candidates: list[dict[str, float]], k_dyn: int) -> tuple[dict[str, float], float, list[dict[str, Any]]]:
        best_score = float("inf")
        best_cfg: dict[str, float] = candidates[0]
        tried = []
        for cfg in candidates:
            p = dict(base_cal_p)
            p.update(cfg)
            runner = make_conductance_multimodel_runner(model_id, p, h_base_4, n_tc=10, n_re=10, dt_tc_ms=0.01, dt_nmm_ms=0.5, delay_ms=8)
            scores = []
            sws = []
            for sd in fit_seeds:
                ev = _evaluate_model_seed(runner, st0, occ_loc, sd, n_ms=3000, burn_ms=500)
                mv = _multivariate_loss_vs_targets(ev, tr_aw4, tr_lc4, tr_coh_t)
                scores.append(mv["sse_norm"])
                sws.append(mv["delta_slow_wave"])
            sc = float(np.mean(scores))
            tried.append({"cfg": cfg, "train_sse_norm": sc, "train_delta_sw": float(np.mean(sws))})
            if sc < best_score:
                best_score = sc
                best_cfg = cfg
        return best_cfg, best_score, tried

    grids: dict[str, tuple[list[dict[str, float]], int]] = {
        "M0": ([{}], 0),
        "M1": (
            [
                {"sigma_shared_aw": sa, "sigma_shared_loc": sl, "tau_shared_ms": 280.0}
                for sa in (0.15, 0.35)
                for sl in (0.50, 0.75, 1.05)
            ],
            2,
        ),
        "M2": (
            [
                {"w_cort_gain": wc, "w_cort_loc_mult": wm, "g_adapt": 0.06}
                for wc in (0.20, 0.35)
                for wm in (1.0, 2.5, 4.0)
            ],
            2,
        ),
        "M3": (
            [
                {"tc_to_cort_gain": tg, "tc_slow_gain": ts, "tau_tc_slow_ms": 200.0, "w_cort_gain": 0.14}
                for tg in (1.4, 2.8)
                for ts in (0.0, 4.0, 8.0)
            ],
            2,
        ),
        "M4": (
            [
                {"tc_to_cort_gain": tg, "tc_slow_gain": ts, "cort_to_tc_gain": fg, "tau_tc_slow_ms": 200.0, "w_cort_gain": 0.14}
                for tg in (1.4, 2.8)
                for ts in (4.0, 8.0)
                for fg in (0.06, 0.16)
            ][:6],
            3,
        ),
    }

    models_out: dict[str, Any] = {}
    seed_losses: dict[str, list[float]] = {}
    seed_sw: dict[str, list[float]] = {}
    seed_pair_rmse: dict[str, list[float]] = {}
    seed_fr_rmse: dict[str, list[float]] = {}

    for mid in ("M0", "M1", "M2", "M3", "M4"):
        t_m0 = time.time()
        cands, k_dyn = grids[mid]
        best_cfg, train_sse, tried = _fit_grid(mid, cands, k_dyn)
        p = dict(base_cal_p)
        p.update(best_cfg)
        runner = make_conductance_multimodel_runner(mid, p, h_base_4, n_tc=10, n_re=10, dt_tc_ms=0.01, dt_nmm_ms=0.5, delay_ms=8)

        evs = [_evaluate_model_seed(runner, st0, occ_loc, sd, n_ms=4500, burn_ms=500) for sd in eval_seeds]
        mvs = [_multivariate_loss_vs_targets(ev, ho_aw4, ho_lc4, ho_coh_t) for ev in evs]

        # Replay parity check on M4 vs M3 (only once)
        replay_err = None
        if mid == "M4":
            k1, k2 = jax.random.split(jax.random.PRNGKey(9601), 2)
            eps_t = jax.random.normal(k1, (200, 2, 4), dtype=jnp.float64)
            sh_t = jax.random.normal(k2, (200, 2), dtype=jnp.float64)
            he_m4, _, _, _, sa_m4, _ = runner(st0, occ_loc, eps_t, sh_t, None)
            m3_rep = make_conductance_multimodel_runner("M3", p, h_base_4, n_tc=10, n_re=10, dt_tc_ms=0.01, dt_nmm_ms=0.5, delay_ms=8)
            he_rep, _, _, _, _, _ = m3_rep(st0, occ_loc, eps_t, sh_t, sa_m4)
            replay_err = float(jnp.max(jnp.abs(he_rep - he_m4)))

        k_total = 6 + k_dyn
        n_tgt = 38
        mean_sse = float(np.mean([m["sse_norm"] for m in mvs]))
        # Gaussian AIC / BIC (normalized residual variance already scaled by sigma_fr, sigma_coh)
        aic = float(mean_sse + 2.0 * k_total)
        bic = float(mean_sse + k_total * np.log(n_tgt))

        seed_losses[mid] = [float(m["sse_norm"]) for m in mvs]
        seed_sw[mid] = [float(m["delta_slow_wave"]) for m in mvs]
        seed_pair_rmse[mid] = [float(m["pair_band_delta_rmse"]) for m in mvs]
        seed_fr_rmse[mid] = [float(m["fr_rmse_hz"]) for m in mvs]

        q_aw_m = np.mean([ev["q_awake_4"] for ev in evs], axis=0)
        q_lc_m = np.mean([ev["q_loc_4"] for ev in evs], axis=0)
        sup_db = float(10.0 * np.log10(max(float(np.mean(q_lc_m)), 1e-6) / max(float(np.mean(q_aw_m)), 1e-6)))
        band_dl_m = {b: float(np.mean([ev["band_dl"][b] for ev in evs])) for b in BANDS_HZ}
        pair_sw_m = {pn: float(np.mean([ev["pair_dl"][pn]["slow_0p5_4"] for ev in evs])) for pn in PAIR_NAMES_6}
        psd_m = {b: float(np.mean([ev["psd_shift_db"][b] for ev in evs])) for b in BANDS_HZ}

        models_out[mid] = {
            "model_id": mid,
            "k_dyn": k_dyn,
            "k_total": k_total,
            "selected_cfg": best_cfg,
            "grid_trials": tried,
            "elapsed_s": float(time.time() - t_m0),
            "heldout_sse_norm_mean": mean_sse,
            "heldout_sse_norm_sd": float(np.std(seed_losses[mid], ddof=1)),
            "heldout_aic_norm": aic,
            "heldout_bic_norm": bic,
            "heldout_fr_rmse_hz_mean": float(np.mean(seed_fr_rmse[mid])),
            "heldout_fr_awake_rmse_hz": float(np.mean([m["fr_awake_rmse_hz"] for m in mvs])),
            "heldout_fr_loc_rmse_hz": float(np.mean([m["fr_loc_rmse_hz"] for m in mvs])),
            "heldout_suppression_dB": sup_db,
            "heldout_band_delta_rmse": float(np.mean([m["band_delta_rmse"] for m in mvs])),
            "heldout_pair_band_delta_rmse_mean": float(np.mean(seed_pair_rmse[mid])),
            "heldout_pair_band_delta_rmse_sd": float(np.std(seed_pair_rmse[mid], ddof=1)),
            "heldout_delta_slow_wave_mean": float(np.mean(seed_sw[mid])),
            "heldout_delta_slow_wave_sd": float(np.std(seed_sw[mid], ddof=1)),
            "heldout_delta_alpha_mean": float(np.mean([m["delta_alpha"] for m in mvs])),
            "heldout_r_pair_slow_mean": float(np.mean([m["r_pair_slow"] for m in mvs])),
            "heldout_r_pair_alpha_mean": float(np.mean([m["r_pair_alpha"] for m in mvs])),
            "pred_awake_4area_hz": [float(v) for v in q_aw_m],
            "pred_loc_4area_hz": [float(v) for v in q_lc_m],
            "pred_band_delta": band_dl_m,
            "pred_pair_slow_delta": pair_sw_m,
            "pred_psd_shift_db": psd_m,
            "pred_pac_slow_alpha_delta": float(np.mean([ev["pac_slow_alpha_delta"] for ev in evs])),
            "pred_pac_slow_gamma_delta": float(np.mean([ev["pac_slow_gamma_delta"] for ev in evs])),
            "seed_sse_norm": seed_losses[mid],
            "seed_delta_slow_wave": seed_sw[mid],
            "seed_pair_band_delta_rmse": seed_pair_rmse[mid],
            "seed_fr_rmse_hz": seed_fr_rmse[mid],
        }
        if replay_err is not None:
            models_out[mid]["closed_loop_vs_open_loop_replay_max_abs_err"] = replay_err
        print(
            f"  {mid}: sse_norm={mean_sse:.2f} fr_rmse={models_out[mid]['heldout_fr_rmse_hz_mean']:.3f}Hz "
            f"sup={sup_db:.2f}dB dSW={models_out[mid]['heldout_delta_slow_wave_mean']:+.4f} "
            f"pair_rmse={models_out[mid]['heldout_pair_band_delta_rmse_mean']:.4f} "
            f"r_sw={models_out[mid]['heldout_r_pair_slow_mean']:+.3f} ({models_out[mid]['elapsed_s']:.1f}s)"
        )

    # Paired 5-seed contrasts (95% t-CI, df=4 -> t=2.7764)
    def _paired_ci(a: list[float], b: list[float]) -> dict[str, Any]:
        d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
        mu = float(np.mean(d))
        sem = float(np.std(d, ddof=1) / np.sqrt(d.size)) if d.size > 1 else 0.0
        half = 2.7764 * sem
        return {"mean_diff": mu, "ci95": [mu - half, mu + half], "excludes_zero": bool((mu - half > 0.0) or (mu + half < 0.0))}

    contrasts = {
        "M1_minus_M0_sse": _paired_ci(seed_losses["M1"], seed_losses["M0"]),
        "M2_minus_M0_sse": _paired_ci(seed_losses["M2"], seed_losses["M0"]),
        "M3_minus_M0_sse": _paired_ci(seed_losses["M3"], seed_losses["M0"]),
        "M4_minus_M0_sse": _paired_ci(seed_losses["M4"], seed_losses["M0"]),
        "M3_minus_M1_sse": _paired_ci(seed_losses["M3"], seed_losses["M1"]),
        "M3_minus_M2_sse": _paired_ci(seed_losses["M3"], seed_losses["M2"]),
        "M4_minus_M3_sse": _paired_ci(seed_losses["M4"], seed_losses["M3"]),
        "M4_minus_M1_sse": _paired_ci(seed_losses["M4"], seed_losses["M1"]),
    }
    best_by_sse = min(models_out.keys(), key=lambda m: models_out[m]["heldout_sse_norm_mean"])
    best_by_aic = min(models_out.keys(), key=lambda m: models_out[m]["heldout_aic_norm"])
    best_by_bic = min(models_out.keys(), key=lambda m: models_out[m]["heldout_bic_norm"])
    best_by_pair_rmse = min(models_out.keys(), key=lambda m: models_out[m]["heldout_pair_band_delta_rmse_mean"])

    return {
        "eval_seeds": list(eval_seeds),
        "fit_seeds": list(fit_seeds),
        "occ_loc_eval_ce5": occ_loc,
        "train_targets": {"obs_awake_4_hz": tr_aw4.tolist(), "obs_loc_4_hz": tr_lc4.tolist(), "coherence_pre_dbs": tr_coh_t},
        "heldout_targets": {"obs_awake_4_hz": ho_aw4.tolist(), "obs_loc_4_hz": ho_lc4.tolist(), "coherence_pre_dbs": ho_coh_t},
        "models": models_out,
        "paired_5seed_contrasts": contrasts,
        "best_model_by_heldout_sse": best_by_sse,
        "best_model_by_aic": best_by_aic,
        "best_model_by_bic": best_by_bic,
        "best_model_by_pair_band_rmse": best_by_pair_rmse,
    }


def main() -> None:
    import sys

    ladder_only = "--ladder-only" in sys.argv[1:]
    t0 = time.time()
    sua = load_bastos_sua_sessions()
    coh = load_bastos_coherence_sessions()
    mary_sua = [s for s in sua if s["animal_id"] == "Mary"]
    jones_sua = [s for s in sua if s["animal_id"] == "MrJones"]
    mary_coh = [s for s in coh if s["animal_id"] == "Mary"]
    jones_coh = [s for s in coh if s["animal_id"] == "MrJones"]

    tr_sua = mary_sua[:7] + jones_sua[:8]
    ho_sua = mary_sua[7:] + jones_sua[8:]
    tr_coh = mary_coh[:7] + jones_coh[:8]
    ho_coh = mary_coh[7:] + jones_coh[8:]

    fixed_p = default_conductance_nmm_params()
    if ladder_only and OUT_PATH.exists():
        existing = json.loads(OUT_PATH.read_text())
        dbs_summary = existing["dbs_coherence_audit_21_sessions"]
        part_a = existing["action1_silencing_repair"]["partition_a_mary_to_mrjones"]
        part_b = existing["action1_silencing_repair"]["partition_b_mrjones_to_mary"]
        part_c = existing["action1_silencing_repair"]["partition_c_chrono_70_30"]
        prev_action1_elapsed = float(existing.get("elapsed_s", 0.0))
        print("--ladder-only: preserved DBS audit and Action 1 verbatim from existing receipt.")
    else:
        prev_action1_elapsed = 0.0
        # 1. DBS audit across all 21 coherence sessions
        dbs_summary = {
            "n_sessions": len(coh),
            "n_sessions_dbs_in_awake": int(sum(s["dbs_audit"]["n_dbs_in_awake_window"] > 0 for s in coh)),
            "n_sessions_dbs_in_loc_120_900": int(sum(s["dbs_audit"]["n_dbs_in_loc_window_120_900"] > 0 for s in coh)),
            "min_first_post_loc_dbs_s": float(
                min(s["dbs_audit"]["first_post_loc_dbs_rel_loc_s"] for s in coh if s["dbs_audit"]["first_post_loc_dbs_rel_loc_s"] is not None)
            ),
            "median_first_post_loc_dbs_s": float(
                np.median([s["dbs_audit"]["first_post_loc_dbs_rel_loc_s"] for s in coh if s["dbs_audit"]["first_post_loc_dbs_rel_loc_s"] is not None])
            ),
            "full_loc_120_900_targets": _aggregate_coherence_targets(coh, use_pre_dbs=False),
            "pre_dbs_loc_targets": _aggregate_coherence_targets(coh, use_pre_dbs=True),
            "per_session": [{"session_id": s["session_id"], **s["dbs_audit"]} for s in coh],
        }
        print(
            f"DBS Audit: awake_overlap={dbs_summary['n_sessions_dbs_in_awake']}/21, "
            f"loc_120_900_overlap={dbs_summary['n_sessions_dbs_in_loc_120_900']}/21, "
            f"min_first_post_loc_dbs={dbs_summary['min_first_post_loc_dbs_s']:.1f}s, "
            f"median={dbs_summary['median_first_post_loc_dbs_s']:.1f}s"
        )
        print(
            f"  Slow-wave delta: full={dbs_summary['full_loc_120_900_targets']['bands']['slow_0p5_4']['delta_mean']:+.4f} "
            f"vs pre_DBS={dbs_summary['pre_dbs_loc_targets']['bands']['slow_0p5_4']['delta_mean']:+.4f}"
        )

        # 2. Action 1: Conductance + tonic GABA_A exact-gradient firing-rate calibration
        print("Action 1 — Exact-gradient L-BFGS-B conductance + tonic GABA_A calibration:")
        part_a = _fit_sua_partition_v2(mary_sua, jones_sua, fixed_p, n_starts=8, seed=9501)
        print(
            f"  Part A (Mary->MrJones): ho_rmse={part_a['heldout_metrics']['overall_rmse_hz']:.3f}Hz "
            f"R2={part_a['heldout_metrics']['overall_r2']:.3f} r={part_a['heldout_metrics']['overall_r']:.3f} "
            f"sup={part_a['heldout_metrics']['pred_mean_suppression_dB']:.2f}dB "
            f"(obs {part_a['heldout_metrics']['obs_mean_suppression_dB']:.2f}dB) "
            f"hill_n={part_a['fitted_params']['hill_n']:.2f} g_tonic={part_a['fitted_params']['g_tonic_max']:.2f}"
        )
        part_b = _fit_sua_partition_v2(jones_sua, mary_sua, fixed_p, n_starts=8, seed=9502)
        print(
            f"  Part B (MrJones->Mary): ho_rmse={part_b['heldout_metrics']['overall_rmse_hz']:.3f}Hz "
            f"R2={part_b['heldout_metrics']['overall_r2']:.3f} r={part_b['heldout_metrics']['overall_r']:.3f} "
            f"sup={part_b['heldout_metrics']['pred_mean_suppression_dB']:.2f}dB "
            f"(obs {part_b['heldout_metrics']['obs_mean_suppression_dB']:.2f}dB) "
            f"hill_n={part_b['fitted_params']['hill_n']:.2f} g_tonic={part_b['fitted_params']['g_tonic_max']:.2f}"
        )
        part_c = _fit_sua_partition_v2(tr_sua, ho_sua, fixed_p, n_starts=8, seed=9503, verify_grad=True)
        print(
            f"  Part C (70/30 Both):    ho_rmse={part_c['heldout_metrics']['overall_rmse_hz']:.3f}Hz "
            f"R2={part_c['heldout_metrics']['overall_r2']:.3f} r={part_c['heldout_metrics']['overall_r']:.3f} "
            f"sup={part_c['heldout_metrics']['pred_mean_suppression_dB']:.2f}dB "
            f"(obs {part_c['heldout_metrics']['obs_mean_suppression_dB']:.2f}dB) "
            f"hill_n={part_c['fitted_params']['hill_n']:.2f} g_tonic={part_c['fitted_params']['g_tonic_max']:.2f} "
            f"grad_err={part_c['jax_grad_vs_fd_check']['rel_err']:.2e}"
        )

    # 3. Actions 2-4: Joint multivariate M0..M4 competing ladder
    base_cal_p = dict(fixed_p)
    base_cal_p.update(part_c["fitted_params"])
    h_base_4 = np.asarray(part_c["h_base_4_awake_locked"], dtype=np.float64)
    print("Actions 2-4 — Competing 5-model ladder (M0..M4):")
    ladder = _run_m0_m4_ladder(tr_sua, ho_sua, tr_coh, ho_coh, base_cal_p, h_base_4)
    print(
        f"  Winners: SSE={ladder['best_model_by_heldout_sse']}, "
        f"AIC={ladder['best_model_by_aic']}, BIC={ladder['best_model_by_bic']}, "
        f"pair_band_RMSE={ladder['best_model_by_pair_band_rmse']}"
    )

    payload = {
        "schema_version": "jaxfne_research.propofol_v2_mechanistic_discovery.v1",
        "programme": "SCI-PROPOFOL-MULTISCALE",
        "jaxfne_sha": git_head(JAXFNE_ROOT),
        "research_sha": git_head(REPO_ROOT),
        "data_source_class": "public_preprocessed_empirical",
        "dosing_schedule_provenance": "session_metadata_schedule",
        "dataset_ref": "ABastos/Propofol-unconscious-NHP@0f758828 (Bastos et al. 2021 eLife 10:e60824)",
        "disclaimer": (
            "Calibrated on publicly released preprocessed macaque cortical data with sessionInfo "
            "stepped schedules. NOT raw LFP/spikes, NOT measured continuous pump logs, and NOT human clinical dosing."
        ),
        "elapsed_s": float((prev_action1_elapsed if ladder_only else 0.0) + (time.time() - t0)),
        "fixed_biophysical_params": fixed_p,
        "dbs_coherence_audit_21_sessions": dbs_summary,
        "action1_silencing_repair": {
            "partition_a_mary_to_mrjones": part_a,
            "partition_b_mrjones_to_mary": part_b,
            "partition_c_chrono_70_30": part_c,
        },
        "actions2_4_m0_m4_ladder": ladder,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"WROTE {OUT_PATH} in {payload['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
