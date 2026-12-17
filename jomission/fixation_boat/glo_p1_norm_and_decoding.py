"""Fixation-GLO P1: RF normalization (raw/global/local) x held-out trial population decoding."""
from __future__ import annotations

import math
import time
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy import stats

from jomission.fixation_boat.glo_dt_invariant_qualification import (
    DEV_SEEDS_4,
    phi_step_avg,
)
from jomission.fixation_boat.glo_hierarchy_audit import build_lgn_drive_dt, guard_seed
from jomission.paradigm.glo_protocols import assert_omission_free, generate_glo_block_sequences

NORM_MODES = ("raw", "global", "local")
STIM_SLOT_IDX = (1, 3, 5, 7)  # p1, p2, p3, p4 in 9-slot [d0, p1, d1, p2, d2, p3, d3, p4, d4]


def _stats_with_ci(vals: list[float]) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    n = int(arr.size)
    mu = float(np.mean(arr))
    sem = float(np.std(arr, ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    t_crit = float(stats.t.ppf(0.975, df=max(n - 1, 1)))
    return {
        "mean": mu,
        "sem": sem,
        "n": n,
        "ci95_low": mu - t_crit * sem,
        "ci95_high": mu + t_crit * sem,
        "per_seed": [float(x) for x in arr],
    }


def _paired_diff_ci(a: list[float], b: list[float]) -> dict[str, Any]:
    return _stats_with_ci([float(x) - float(y) for x, y in zip(a, b)])


def _mean_sum_h(sigma_h: float) -> float:
    theta_12 = np.linspace(0.20, 0.88, 12, dtype=np.float64)
    z_grid = np.linspace(0.20, 0.88, 1001, dtype=np.float64)
    h_grid = np.exp(-0.5 * ((z_grid[:, None] - theta_12[None, :]) / float(sigma_h)) ** 2)
    return float(np.mean(np.sum(h_grid, axis=1)))


def _ridge_decode(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    n_classes: int,
    *,
    lam: float = 1.0,
) -> dict[str, Any]:
    """Pure-NumPy ridge linear classifier; z-score standardized on train fold only."""
    mu = np.mean(X_tr, axis=0, keepdims=True)
    sd = np.std(X_tr, axis=0, keepdims=True)
    sd = np.where(sd < 1e-6, 1.0, sd)
    Z_tr = (X_tr - mu) / sd
    Z_te = (X_te - mu) / sd

    Z_tr_b = np.concatenate([Z_tr, np.ones((Z_tr.shape[0], 1), dtype=np.float64)], axis=1)
    Z_te_b = np.concatenate([Z_te, np.ones((Z_te.shape[0], 1), dtype=np.float64)], axis=1)

    Y_tr = np.zeros((Z_tr.shape[0], n_classes), dtype=np.float64)
    Y_tr[np.arange(Z_tr.shape[0]), y_tr] = 1.0

    reg = lam * np.eye(Z_tr_b.shape[1], dtype=np.float64)
    reg[-1, -1] = 0.0  # unpenalized intercept
    W = np.linalg.solve(Z_tr_b.T @ Z_tr_b + reg, Z_tr_b.T @ Y_tr)
    pred = np.argmax(Z_te_b @ W, axis=1)
    acc = float(np.mean(pred == y_te))

    out: dict[str, Any] = {"acc": acc}
    if n_classes == 4:
        # p3 (class 2) <-> p4 (class 3) confusion rate
        m_p3 = y_te == 2
        m_p4 = y_te == 3
        c34 = float(np.mean(pred[m_p3] == 3)) if np.any(m_p3) else 0.0
        c43 = float(np.mean(pred[m_p4] == 2)) if np.any(m_p4) else 0.0
        out["p3_p4_confusion"] = 0.5 * (c34 + c43)
    return out


def _eval_trial_blocked_decoding(
    X_trials: np.ndarray,
    seqs_main: list[str],
    *,
    lam: float = 1.0,
) -> dict[str, float]:
    """2-fold chronological trial-blocked decoding on M2 main trials (shape [n_main, 9, D])."""
    n_main = X_trials.shape[0]
    half = n_main // 2
    folds = ((slice(0, half), slice(half, n_main)), (slice(half, n_main), slice(0, half)))

    # 1. 4-way position decoding (p1=0, p2=1, p3=2, p4=3) across all M2 trials
    acc4_folds, conf34_folds = [], []
    for f_tr, f_te in folds:
        X_tr = X_trials[f_tr][:, STIM_SLOT_IDX, :].reshape(-1, X_trials.shape[-1])
        y_tr = np.tile(np.arange(4, dtype=np.int32), X_trials[f_tr].shape[0])
        X_te = X_trials[f_te][:, STIM_SLOT_IDX, :].reshape(-1, X_trials.shape[-1])
        y_te = np.tile(np.arange(4, dtype=np.int32), X_trials[f_te].shape[0])
        res = _ridge_decode(X_tr, y_tr, X_te, y_te, 4, lam=lam)
        acc4_folds.append(res["acc"])
        conf34_folds.append(res["p3_p4_confusion"])

    # 2. Pure stimulus-matched binary p3 vs p4 on M2 AAAA trials only
    is_aaaa = np.array([q == "AAAA" for q in seqs_main], dtype=bool)
    acc_p3p4_folds = []
    for f_tr, f_te in folds:
        m_tr = is_aaaa[f_tr]
        m_te = is_aaaa[f_te]
        if np.sum(m_tr) >= 2 and np.sum(m_te) >= 2:
            Xa_tr = X_trials[f_tr][m_tr][:, (5, 7), :].reshape(-1, X_trials.shape[-1])
            ya_tr = np.tile(np.array([0, 1], dtype=np.int32), int(np.sum(m_tr)))
            Xa_te = X_trials[f_te][m_te][:, (5, 7), :].reshape(-1, X_trials.shape[-1])
            ya_te = np.tile(np.array([0, 1], dtype=np.int32), int(np.sum(m_te)))
            acc_p3p4_folds.append(_ridge_decode(Xa_tr, ya_tr, Xa_te, ya_te, 2, lam=lam)["acc"])

    return {
        "pos4_acc_2fold": float(np.mean(acc4_folds)),
        "pos4_acc_fwd": float(acc4_folds[0]),
        "p3_p4_confusion_2fold": float(np.mean(conf34_folds)),
        "aaaa_p3_vs_p4_acc_2fold": float(np.mean(acc_p3p4_folds)) if acc_p3p4_folds else float("nan"),
        "aaaa_p3_vs_p4_acc_fwd": float(acc_p3p4_folds[0]) if acc_p3p4_folds else float("nan"),
    }


def _eval_cross_jitter_decoding(
    X_0ms: np.ndarray,
    seqs_0ms: list[str],
    X_80ms: np.ndarray,
    seqs_80ms: list[str],
    *,
    lam: float = 1.0,
) -> dict[str, float]:
    """Train on jitter=0ms trials [0:half], test on held-out jitter=80ms trials [half:n_main]."""
    half = X_0ms.shape[0] // 2
    X_tr = X_0ms[:half][:, STIM_SLOT_IDX, :].reshape(-1, X_0ms.shape[-1])
    y_tr = np.tile(np.arange(4, dtype=np.int32), half)
    X_te = X_80ms[half:][:, STIM_SLOT_IDX, :].reshape(-1, X_80ms.shape[-1])
    y_te = np.tile(np.arange(4, dtype=np.int32), X_80ms.shape[0] - half)
    res4 = _ridge_decode(X_tr, y_tr, X_te, y_te, 4, lam=lam)

    m_tr = np.array([q == "AAAA" for q in seqs_0ms[:half]], dtype=bool)
    m_te = np.array([q == "AAAA" for q in seqs_80ms[half:]], dtype=bool)
    Xa_tr = X_0ms[:half][m_tr][:, (5, 7), :].reshape(-1, X_0ms.shape[-1])
    ya_tr = np.tile(np.array([0, 1], dtype=np.int32), int(np.sum(m_tr)))
    Xa_te = X_80ms[half:][m_te][:, (5, 7), :].reshape(-1, X_80ms.shape[-1])
    ya_te = np.tile(np.array([0, 1], dtype=np.int32), int(np.sum(m_te)))
    res2 = _ridge_decode(Xa_tr, ya_tr, Xa_te, ya_te, 2, lam=lam)
    return {
        "cross_jitter_pos4_acc": float(res4["acc"]),
        "cross_jitter_p3_p4_confusion": float(res4["p3_p4_confusion"]),
        "cross_jitter_aaaa_p3_vs_p4_acc": float(res2["acc"]),
    }


def eval_p1_normalization_and_decoding(
    seeds: list[int] | None = None,
    *,
    sigma_list: tuple[float, ...] = (0.015, 0.025, 0.040, 0.080),
    jitter_ms_list: tuple[float, ...] = (0.0, 80.0),
    dt_ms: float = 1.0,
    n_hab: int = 40,
    n_main: int = 60,
    r_base_hz: float = 1.0,
    r_scale_hz: float = 5.0,
) -> dict[str, Any]:
    """Run P1: raw/global/local RF normalization x sigma_h x jitter with held-out trial decoding."""
    t0 = time.perf_counter()
    seeds = list(DEV_SEEDS_4) if seeds is None else list(seeds)
    for s in seeds:
        guard_seed(s)

    S = len(seeds)
    n_l, n_pv, n_sst, n_trace = 24, 12, 12, 24
    n_e = 3 * n_l
    n_tot = n_e + n_pv + n_sst
    half_l = n_l // 2
    max_jitter_steps = int(round(max(jitter_ms_list) / dt_ms))
    drives = build_lgn_drive_dt("westerberg_xiong_500ms", dt_ms)
    t_p, t_d = drives["A"].shape[0], drives["D"].shape[0]
    t_max = max(t_p, t_d) + max_jitter_steps
    loc_steps = int(round(2.0 / dt_ms))
    ff_steps = int(round(16.0 / dt_ms))
    fb_steps = int(round(40.0 / dt_ms))

    dt_ms_j = jnp.float32(dt_ms)
    dt_s = jnp.float32(dt_ms * 1e-3)
    tau_m = jnp.float32(20.0)
    tau_ampa_f, tau_pv_f, tau_sst_f, tau_nmda_f = 5.0, 5.0, 12.0, 100.0
    dec_ampa = jnp.float32(math.exp(-dt_ms / tau_ampa_f))
    dec_pv = jnp.float32(math.exp(-dt_ms / tau_pv_f))
    dec_sst = jnp.float32(math.exp(-dt_ms / tau_sst_f))
    dec_nmda = jnp.float32(math.exp(-dt_ms / tau_nmda_f))
    phi_ampa = jnp.float32(phi_step_avg(dt_ms, tau_ampa_f))
    phi_pv = jnp.float32(phi_step_avg(dt_ms, tau_pv_f))
    phi_sst = jnp.float32(phi_step_avg(dt_ms, tau_sst_f))
    phi_nmda = jnp.float32(phi_step_avg(dt_ms, tau_nmda_f))

    inv_1m_ampa = 1.0 / (1.0 - math.exp(-1.0 / tau_ampa_f))
    inv_1m_nmda = 1.0 / (1.0 - math.exp(-1.0 / tau_nmda_f))
    u_v1_m_gain = jnp.float32(0.060 * inv_1m_ampa)
    u_v4_m_gain = jnp.float32(0.022 * inv_1m_ampa)
    u_err_gain = jnp.float32(1.0 * inv_1m_ampa)
    u_nmda_gain = jnp.float32(0.15 * inv_1m_nmda)

    p_bg_sub = jnp.float32((dt_ms * 0.06) / 3.0)
    ref_steps = int(round(2.0 / dt_ms))
    tau_read_ms = 40.0
    dec_read = jnp.float32(math.exp(-dt_ms / tau_read_ms))
    one_m_dec_read = jnp.float32(1.0 - math.exp(-dt_ms / tau_read_ms))
    inst_hz_scale = jnp.float32(1000.0 / (dt_ms * float(half_l)))
    r_base = jnp.float32(r_base_hz)
    r_scale = jnp.float32(r_scale_hz)

    tau_slow_np = np.tile(np.linspace(2.2, 2.8, n_trace // 2), 2)
    tau_slow = jnp.asarray(tau_slow_np, dtype=jnp.float32)
    dec_slow = jnp.exp(-dt_s / tau_slow)
    theta_h = jnp.asarray(np.tile(np.linspace(0.20, 0.88, n_trace // 2), 2)[None, :], dtype=jnp.float32)
    iti_decay_std = jnp.float32(math.exp(-2.000 / 0.65))
    iti_decay_z = jnp.asarray(np.exp(-2.000 / tau_slow_np)[None, :], dtype=jnp.float32)

    w_ee_all, w_epv_all, w_esst_all, w_pve_all, w_sste_all = [[] for _ in range(3)], [[] for _ in range(3)], [[] for _ in range(3)], [[] for _ in range(3)], [[] for _ in range(3)]
    w_ff14, w_ff4p, w_nmda_pfc, w_err_pfc, w_fbp4, w_fb41, w_tr = [], [], [], [], [], [], []
    for s in seeds:
        rng = np.random.default_rng(s + 41000)
        for ai in range(3):
            wee = (rng.random((n_e, n_e)) < 0.14) * rng.uniform(0.014, 0.028, size=(n_e, n_e))
            wee[:n_l, n_l : 2 * n_l] *= 1.5
            wee[n_l : 2 * n_l, 2 * n_l :] *= 1.4
            w_ee_all[ai].append(wee.astype(np.float32))
            w_epv_all[ai].append(((rng.random((n_e, n_pv)) < 0.25) * rng.uniform(0.05, 0.10, size=(n_e, n_pv))).astype(np.float32))
            w_esst_all[ai].append(((rng.random((n_e, n_sst)) < 0.20) * rng.uniform(0.04, 0.08, size=(n_e, n_sst))).astype(np.float32))
            w_pve_all[ai].append(((rng.random((n_pv, n_e)) < 0.30) * rng.uniform(0.10, 0.20, size=(n_pv, n_e))).astype(np.float32))
            w_sste_all[ai].append(((rng.random((n_sst, n_e)) < 0.25) * rng.uniform(0.05, 0.10, size=(n_sst, n_e))).astype(np.float32))
        w_ff14.append(((rng.random((n_l, n_l)) < 0.35) * rng.uniform(0.030, 0.055, size=(n_l, n_l))).astype(np.float32))
        w_ff4p.append(((rng.random((n_l, n_l)) < 0.35) * rng.uniform(0.030, 0.055, size=(n_l, n_l))).astype(np.float32))
        w_nmda_pfc.append(rng.uniform(0.005, 0.010, size=(2, 2 * n_l)).astype(np.float32))
        mm = (rng.random(2 * n_l) < 0.30).astype(np.float32)
        w_err_pfc.append((mm[None, :] * rng.uniform(0.09, 0.15, size=(2, 2 * n_l))).astype(np.float32))
        w_fbp4.append(((rng.random((n_l, 2 * n_l)) < 0.30) * rng.uniform(0.07, 0.12, size=(n_l, 2 * n_l))).astype(np.float32))
        w_fb41.append(((rng.random((n_l, 2 * n_l)) < 0.30) * rng.uniform(0.07, 0.12, size=(n_l, 2 * n_l))).astype(np.float32))
        wt = np.zeros((2, n_trace), dtype=np.float32)
        wt[0, :12] = rng.uniform(0.85, 1.15, size=12)
        wt[1, 12:] = rng.uniform(0.85, 1.15, size=12)
        w_tr.append(wt)

    conn_3 = tuple(jnp.stack([jnp.asarray(np.stack(arr[ai])) for ai in range(3)], axis=0) for arr in (w_ee_all, w_epv_all, w_esst_all, w_pve_all, w_sste_all))
    conn_x = tuple(jnp.asarray(np.stack(x)) for x in (w_ff14, w_ff4p, w_nmda_pfc, w_err_pfc, w_fbp4, w_fb41, w_tr))

    def _init_area():
        return (
            jnp.full((S, n_tot), -68.0, dtype=jnp.float32),
            jnp.zeros((S, n_tot), dtype=jnp.int32),
            jnp.zeros((S, n_tot), dtype=jnp.float32),
            jnp.zeros((S, n_e), dtype=jnp.float32),
            jnp.zeros((S, n_e), dtype=jnp.float32),
            jnp.zeros((S, n_tot), dtype=jnp.float32),
            jnp.zeros((S, loc_steps, n_tot), dtype=jnp.float32),
        )

    init_state = (
        *_init_area(), *_init_area(), *_init_area(),
        jnp.ones((S, 2), dtype=jnp.float32), jnp.zeros((S, n_trace), dtype=jnp.float32),
        jnp.zeros((S, ff_steps, n_l), dtype=jnp.float32), jnp.zeros((S, ff_steps, n_l), dtype=jnp.float32),
        jnp.zeros((S, fb_steps, n_l), dtype=jnp.float32), jnp.zeros((S, fb_steps, n_l), dtype=jnp.float32),
        jnp.zeros((S, 2), dtype=jnp.float32), jnp.zeros((S, ff_steps, n_l), dtype=jnp.float32),
    )

    def _pad_edge(arr: np.ndarray) -> np.ndarray:
        if arr.shape[0] >= t_max:
            return arr[:t_max]
        return np.pad(arr, ((0, t_max - arr.shape[0]), (0, 0)), mode="edge")

    drv_lut = jnp.stack([jnp.asarray(_pad_edge(drives["A"])), jnp.asarray(_pad_edge(drives["B"]))], axis=0)
    drv_d = jnp.asarray(_pad_edge(drives["D"]))

    c_local_val = _mean_sum_h(0.040)

    @jax.jit
    def _run_p1_block(state_in, W_pred_init, seq_arr, slot_len_arr, sigma_h_j, norm_mode_i, c_global_j, c_local_j, drv_l, drv_d_arr, conn3, connx, key_base):
        W_ee_all, W_epv_all, W_esst_all, W_pve_all, W_sste_all = conn3
        W_ff_v1_v4, W_ff_v4_pfc, W_v1_pfc_nmda, W_err_pfc, W_fb_pfc_v4, W_fb_v4_v1, W_v1_trace = connx

        def _area_step(v, ref, ga, gpv, gsst, gn, loc_buf, u_m_cont, u_sd_cont, u_nmda_cont, imp_m_sp, imp_sd_sp, W_ee, W_epv, W_esst, W_pve, W_sste, k_bg):
            bg = jnp.sum((jax.random.uniform(k_bg, shape=(3, S, n_tot)) < p_bg_sub).astype(jnp.float32), axis=0)
            sp_loc = loc_buf[:, 0, :]
            sp_loc_e, sp_loc_pv, sp_loc_sst = sp_loc[:, :n_e], sp_loc[:, n_e : n_e + n_pv], sp_loc[:, n_e + n_pv :]
            ga_start = ga + 0.22 * bg
            ga_start = ga_start.at[:, :n_l].add(imp_m_sp).at[:, n_l:n_e].add(imp_sd_sp)
            ga_start = ga_start.at[:, :n_e].add(jnp.einsum("si,sij->sj", sp_loc_e, W_ee))
            ga_start = ga_start.at[:, n_e : n_e + n_pv].add(jnp.einsum("si,sij->sj", sp_loc_e, W_epv))
            ga_start = ga_start.at[:, n_e + n_pv :].add(jnp.einsum("si,sij->sj", sp_loc_e, W_esst))
            gpv_start = gpv + jnp.einsum("si,sij->sj", sp_loc_pv, W_pve)
            gsst_start = gsst + jnp.einsum("si,sij->sj", sp_loc_sst, W_sste)
            u_ampa = jnp.zeros_like(ga_start).at[:, :n_l].set(u_m_cont).at[:, n_l:n_e].set(u_sd_cont)
            u_nmda = jnp.zeros_like(gn).at[:, n_l:n_e].set(u_nmda_cont)
            ga_bar = ga_start * phi_ampa + u_ampa * (1.0 - phi_ampa)
            gn_bar = gn * phi_nmda + u_nmda * (1.0 - phi_nmda)
            gpv_bar = gpv_start * phi_pv
            gsst_bar = gsst_start * phi_sst
            act = ref == 0
            g_inh = jnp.zeros_like(v).at[:, :n_e].set(gpv_bar + gsst_bar)
            g_tot = 1.0 + ga_bar + gn_bar + g_inh
            v_inf = (-70.0 + 10.0 + g_inh * (-80.0)) / g_tot
            v_next = v_inf + (v - v_inf) * jnp.exp(-g_tot * dt_ms_j / tau_m)
            v = jnp.where(act, v_next, -65.0)
            sp = act & (v >= -50.0)
            v = jnp.where(sp, -65.0, v)
            ref = jnp.where(sp, ref_steps, jnp.maximum(0, ref - 1))
            sp_all = sp.astype(jnp.float32)
            loc_buf_next = jnp.concatenate([loc_buf[:, 1:, :], sp_all[:, None, :]], axis=1)
            return v, ref, ga_start * dec_ampa + u_ampa * (1.0 - dec_ampa), gpv_start * dec_pv, gsst_start * dec_sst, gn * dec_nmda + u_nmda * (1.0 - dec_nmda), loc_buf_next, sp_all[:, :n_e], sp_all[:, n_e : n_e + n_pv], sp_all[:, n_e + n_pv :]

        def _run_slot(st_in, u_ab_slot, pred_ab, is_stim_f, s_len_s, key_slot):
            def _step(carry, xs):
                (v1, r1, ga1, gpv1, gsst1, gn1, lb1, v4, r4, ga4, gpv4, gsst4, gn4, lb4, vp, rp, gap, gpvp, gsstp, gnp, lbp, x_std, z_slow, ff14_buf, ff4p_buf, fbp4_buf, fb41_buf, r_v4_hz, ff4p_m_buf) = carry
                u_ab, t_idx = xs
                active = (t_idx < s_len_s)[:, None]
                k1, k4, kp = jax.random.split(jax.random.fold_in(key_slot, t_idx), 3)
                a_std = (1.0 / 0.65) + 1.225 * u_ab
                x_inf = (1.0 / 0.65) / a_std
                x_std = jnp.clip(x_inf + (x_std - x_inf) * jnp.exp(-a_std * dt_s), 0.20, 1.0)
                eff_ab = u_ab * x_std
                u_v1_m = jnp.concatenate([jnp.broadcast_to(u_v1_m_gain * eff_ab[:, 0:1], (S, half_l)), jnp.broadcast_to(u_v1_m_gain * eff_ab[:, 1:2], (S, half_l))], axis=1)
                fb_v4_v1 = jnp.einsum("si,sij->sj", fb41_buf[:, 0, :], W_fb_v4_v1)
                z_zero_sd, z_zero_m = jnp.zeros((S, 2 * n_l), dtype=jnp.float32), jnp.zeros((S, n_l), dtype=jnp.float32)
                v1, r1, ga1, gpv1, gsst1, gn1, lb1, sp1_e, sp1_pv, sp1_sst = _area_step(v1, r1, ga1, gpv1, gsst1, gn1, lb1, u_v1_m, z_zero_sd, z_zero_sd, z_zero_m, fb_v4_v1, W_ee_all[0], W_epv_all[0], W_esst_all[0], W_pve_all[0], W_sste_all[0], k1)
                ff_14 = jnp.einsum("si,sij->sj", ff14_buf[:, 0, :], W_ff_v1_v4)
                u_v4_m = jnp.concatenate([jnp.broadcast_to(u_v4_m_gain * eff_ab[:, 0:1], (S, half_l)), jnp.broadcast_to(u_v4_m_gain * eff_ab[:, 1:2], (S, half_l))], axis=1)
                fb_pfc_v4 = jnp.einsum("si,sij->sj", fbp4_buf[:, 0, :], W_fb_pfc_v4)
                v4, r4, ga4, gpv4, gsst4, gn4, lb4, sp4_e, sp4_pv, sp4_sst = _area_step(v4, r4, ga4, gpv4, gsst4, gn4, lb4, u_v4_m, z_zero_sd, z_zero_sd, ff_14, fb_pfc_v4, W_ee_all[1], W_epv_all[1], W_esst_all[1], W_pve_all[1], W_sste_all[1], k4)
                v4_s_delayed, v4_m_delayed = ff4p_buf[:, 0, :], ff4p_m_buf[:, 0, :]
                v4_m_inst_hz = jnp.stack([v4_m_delayed[:, :half_l].sum(axis=1), v4_m_delayed[:, half_l:].sum(axis=1)], axis=1) * inst_hz_scale
                r_v4_hz = dec_read * r_v4_hz + one_m_dec_read * v4_m_inst_hz
                r_v4_norm = jnp.clip(jnp.maximum(0.0, r_v4_hz - r_base) / r_scale, 0.0, 2.0)
                pfc_signal = r_v4_norm
                z_slow = dec_slow * z_slow + (1.0 - dec_slow) * jnp.einsum("si,sij->sj", pfc_signal, W_v1_trace) * 2.2
                err_ab = is_stim_f * jnp.maximum(0.0, pfc_signal - pred_ab)
                ff_4p = jnp.einsum("si,sij->sj", v4_s_delayed, W_ff_v4_pfc)
                u_err_pfc = u_err_gain * jnp.einsum("si,sij->sj", err_ab, W_err_pfc)
                u_nmda_pfc = u_nmda_gain * jnp.einsum("si,sij->sj", pfc_signal, W_v1_pfc_nmda)
                vp, rp, gap, gpvp, gsstp, gnp, lbp, spp_e, spp_pv, spp_sst = _area_step(vp, rp, gap, gpvp, gsstp, gnp, lbp, z_zero_m, u_err_pfc, u_nmda_pfc, ff_4p, z_zero_sd, W_ee_all[2], W_epv_all[2], W_esst_all[2], W_pve_all[2], W_sste_all[2], kp)
                ff14_buf = jnp.concatenate([ff14_buf[:, 1:, :], sp1_e[:, None, n_l : 2 * n_l]], axis=1)
                ff4p_buf = jnp.concatenate([ff4p_buf[:, 1:, :], sp4_e[:, None, n_l : 2 * n_l]], axis=1)
                ff4p_m_buf = jnp.concatenate([ff4p_m_buf[:, 1:, :], sp4_e[:, None, :n_l]], axis=1)
                fbp4_buf = jnp.concatenate([fbp4_buf[:, 1:, :], spp_e[:, None, 2 * n_l : 3 * n_l]], axis=1)
                fb41_buf = jnp.concatenate([fb41_buf[:, 1:, :], sp4_e[:, None, 2 * n_l : 3 * n_l]], axis=1)
                new_carry = (v1, r1, ga1, gpv1, gsst1, gn1, lb1, v4, r4, ga4, gpv4, gsst4, gn4, lb4, vp, rp, gap, gpvp, gsstp, gnp, lbp, x_std, z_slow, ff14_buf, ff4p_buf, fbp4_buf, fb41_buf, r_v4_hz, ff4p_m_buf)

                def _sel(nw, old):
                    mask = active if nw.ndim == 2 else active[:, None]
                    return jnp.where(mask, nw, old)

                out_carry = jax.tree_util.tree_map(_sel, new_carry, carry)
                return out_carry, (
                    jnp.where(active, sp1_e.mean(axis=-1, keepdims=True), 0.0)[:, 0],
                    jnp.where(active, sp4_e.mean(axis=-1, keepdims=True), 0.0)[:, 0],
                    jnp.where(active, spp_e, 0.0),
                    jnp.where(active, pfc_signal, jnp.float32(0.0)),
                )

            return jax.lax.scan(_step, st_in, (u_ab_slot, jnp.arange(t_max, dtype=jnp.int32)))

        drv_d_b = jnp.broadcast_to(drv_d_arr[:, None, :], (t_max, S, 2))
        slot_is_stim = jnp.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0], dtype=jnp.float32)
        slot_stim_pos = jnp.array([0, 0, 0, 1, 0, 2, 0, 3, 0], dtype=jnp.int32)
        t_arange = jnp.arange(t_max, dtype=jnp.int32)[:, None]

        def _normalize_h(h_raw):
            h_g = c_global_j * h_raw
            h_a, h_b = h_raw[:, :12], h_raw[:, 12:]
            sa = jnp.sum(h_a, axis=-1, keepdims=True)
            sb = jnp.sum(h_b, axis=-1, keepdims=True)
            h_a_loc = jnp.where(sa > 1e-6, c_local_j * h_a / jnp.maximum(sa, 1e-6), 0.0)
            h_b_loc = jnp.where(sb > 1e-6, c_local_j * h_b / jnp.maximum(sb, 1e-6), 0.0)
            h_loc = jnp.concatenate([h_a_loc, h_b_loc], axis=-1)
            return jnp.where(norm_mode_i == 0, h_raw, jnp.where(norm_mode_i == 1, h_g, h_loc))

        def _trial_step(trial_carry, xs):
            st_init, W_p_init = trial_carry
            seq_s, s_lens_s, ti = xs
            ks = jax.random.split(jax.random.fold_in(key_base, ti), 9)

            def _slot_step(slot_carry, s_xs):
                st, W_p = slot_carry
                is_stim_f, s_len_s, stim_pos, slot_k = s_xs
                u_stim = drv_l[seq_s[:, stim_pos]].transpose(1, 0, 2)
                u_slot = jnp.where(is_stim_f > 0.5, u_stim, drv_d_b)
                z_sl = st[22]
                h_raw = jnp.exp(-0.5 * ((z_sl - theta_h) / sigma_h_j) ** 2) * (z_sl > 0.15)
                h_pre = _normalize_h(h_raw)
                pred_raw = is_stim_f * jnp.einsum("scr,sr->sc", W_p, h_pre)
                pred_ab = jnp.clip(pred_raw, 0.0, 1.5)
                st_out, (sp1_m, sp4_m, spp_e, pfc_sig_hist) = _run_slot(st, u_slot, pred_ab, is_stim_f, s_len_s, slot_k)
                mask = (t_arange < s_len_s[None, :]).astype(jnp.float32)
                dur = jnp.maximum(s_len_s.astype(jnp.float32), 1.0)
                r_slot = jnp.sum(pfc_sig_hist * mask[:, :, None], axis=0) / dur[:, None]
                dw = 0.30 * jnp.einsum("sc,sr->scr", r_slot - pred_ab, h_pre) - 0.01 * (W_p * h_pre[:, None, :])
                W_p_new = jnp.where(is_stim_f > 0.5, jnp.clip(W_p + dw, 0.0, 2.5), W_p)

                v1_hz = jnp.sum(sp1_m * mask, axis=0) * (1000.0 / (dur * jnp.float32(dt_ms)))
                v4_hz = jnp.sum(sp4_m * mask, axis=0) * (1000.0 / (dur * jnp.float32(dt_ms)))
                pfc_e_neurons_hz = jnp.sum(spp_e * mask[:, :, None], axis=0) * (1000.0 / (dur[:, None] * jnp.float32(dt_ms)))
                sum_h = jnp.sum(h_pre, axis=-1)
                l2_h = jnp.sum(h_pre ** 2, axis=-1)
                wp_mean = jnp.mean(jnp.abs(W_p), axis=(1, 2))
                return (st_out, W_p_new), (v1_hz, v4_hz, pfc_e_neurons_hz, h_pre, pred_raw, pred_ab, sum_h, l2_h, wp_mean)

            (st, W_p), slot_outs = jax.lax.scan(_slot_step, (st_init, W_p_init), (slot_is_stim, s_lens_s.T, slot_stim_pos, ks))
            x_new = jnp.float32(1.0) - (jnp.float32(1.0) - st[21]) * iti_decay_std
            z_new = st[22] * iti_decay_z
            st = (
                *st[:21], x_new, z_new,
                jnp.zeros_like(st[23]), jnp.zeros_like(st[24]),
                jnp.zeros_like(st[25]), jnp.zeros_like(st[26]),
                jnp.zeros_like(st[27]), jnp.zeros_like(st[28]),
            )
            return (st, W_p), slot_outs

        _, outs = jax.lax.scan(_trial_step, (state_in, W_pred_init), (seq_arr, slot_len_arr, jnp.arange(seq_arr.shape[0])))
        return tuple(jnp.moveaxis(a, 2, 0) for a in outs)  # [S, n_trials, 9, ...]

    m1_st = [
        generate_glo_block_sequences("habituation", n_hab, seed=s + 100, std_seq=("A", "A", "A", "B"), odd_seq=("A", "A", "A", "A"))
        + generate_glo_block_sequences("main", n_main, seed=s + 200, std_seq=("A", "A", "A", "B"), odd_seq=("A", "A", "A", "A"), lo_prob=0.80)
        for s in seeds
    ]
    m2_st = [
        generate_glo_block_sequences("habituation", n_hab, seed=s + 100, std_seq=("A", "A", "A", "A"), odd_seq=("A", "A", "A", "B"))
        + generate_glo_block_sequences("main", n_main, seed=s + 200, std_seq=("A", "A", "A", "A"), odd_seq=("A", "A", "A", "B"), lo_prob=0.80)
        for s in seeds
    ]
    for seqs in m1_st + m2_st:
        assert_omission_free(seqs)

    n_trials = n_hab + n_main

    def _encode_seqs(st_list: list[list[tuple[str, str, str, str]]]) -> np.ndarray:
        arr = np.zeros((n_trials, S, 4), dtype=np.int32)
        for si in range(S):
            for ti in range(n_trials):
                for pi in range(4):
                    arr[ti, si, pi] = 0 if st_list[si][ti][pi] == "A" else 1
        return arr

    seq_m1 = jnp.asarray(_encode_seqs(m1_st))
    seq_m2 = jnp.asarray(_encode_seqs(m2_st))

    def _build_slot_lens(jit_ms: float, seed_off: int) -> jnp.ndarray:
        base = np.tile(np.array([t_d, t_p, t_d, t_p, t_d, t_p, t_d, t_p, t_d], dtype=np.int32), (n_trials, S, 1))
        if jit_ms <= 0.0:
            return jnp.asarray(base)
        j_steps = int(round(jit_ms / dt_ms))
        rng = np.random.default_rng(77000 + seed_off)
        delta = rng.integers(-j_steps, j_steps + 1, size=(n_trials, S, 9), dtype=np.int32)
        delta[:, :, 0] = 0
        delta[:, :, 8] = 0
        return jnp.asarray(np.clip(base + delta, 100, t_max))

    grid: dict[str, Any] = {}
    paired_jitter_deltas: dict[str, Any] = {}
    cross_jitter_decoding: dict[str, Any] = {}

    for mode_idx, norm_name in enumerate(NORM_MODES):
        grid[norm_name] = {}
        paired_jitter_deltas[norm_name] = {}
        cross_jitter_decoding[norm_name] = {}
        for sigma_h in sigma_list:
            sigma_k = f"sigma_{sigma_h:.3f}"
            grid[norm_name][sigma_k] = {}
            c_global_val = c_local_val / _mean_sum_h(sigma_h)
            m2_cache_for_cross: dict[str, dict[str, np.ndarray]] = {}

            for jit_ms in jitter_ms_list:
                jit_k = f"jitter_{int(round(jit_ms))}ms"
                lens_m1 = _build_slot_lens(jit_ms, 100)
                lens_m2 = _build_slot_lens(jit_ms, 200)
                o1 = _run_p1_block(
                    init_state, jnp.full((S, 2, n_trace), 0.02, dtype=jnp.float32), seq_m1, lens_m1,
                    jnp.float32(sigma_h), jnp.int32(mode_idx), jnp.float32(c_global_val), jnp.float32(c_local_val),
                    drv_lut, drv_d, conn_3, conn_x, jax.random.PRNGKey(94000 + 10000),
                )
                o2 = _run_p1_block(
                    init_state, jnp.full((S, 2, n_trace), 0.02, dtype=jnp.float32), seq_m2, lens_m2,
                    jnp.float32(sigma_h), jnp.int32(mode_idx), jnp.float32(c_global_val), jnp.float32(c_local_val),
                    drv_lut, drv_d, conn_3, conn_x, jax.random.PRNGKey(94000 + 20000),
                )
                v1_1, v4_1, pfc_n1, h1, praw1, pab1, sh1, l2h1, wp1 = [np.asarray(x, dtype=np.float32) for x in o1]
                v1_2, v4_2, pfc_n2, h2, praw2, pab2, sh2, l2h2, wp2 = [np.asarray(x, dtype=np.float32) for x in o2]
                pfc_1 = np.mean(pfc_n1, axis=-1)
                pfc_2 = np.mean(pfc_n2, axis=-1)
                m2_cache_for_cross[jit_k] = {"h": h2[:, n_hab:], "pfc_n": pfc_n2[:, n_hab:]}

                p3_interf_pred_a, p3_aaaa_pfc, p4_aaaa_pfc, go_aaaa_pfc = [], [], [], []
                p4_aaab_pfc, go_aaab_pfc = [], []
                p4_aaaa_v4, go_aaaa_v4, p4_aaab_v4, go_aaab_v4 = [], [], [], []
                p4_aaaa_v1, go_aaaa_v1, p4_aaab_v1, go_aaab_v1 = [], [], [], []
                mean_v1, mean_v4, mean_pfc = [], [], []
                p4_sum_h, p4_l2_h, p4_praw_a, p4_praw_b, p4_pab_a, p4_pab_b, p4_wp = [], [], [], [], [], [], []

                dec_h_pos4, dec_h_conf34, dec_h_p3p4 = [], [], []
                dec_p_pos4, dec_p_conf34, dec_p_p3p4 = [], [], []

                for si in range(S):
                    q1 = ["".join(sq) for sq in m1_st[si][n_hab:]]
                    q2 = ["".join(sq) for sq in m2_st[si][n_hab:]]
                    m1_a = np.array([q == "AAAA" for q in q1])
                    m2_a = np.array([q == "AAAA" for q in q2])
                    m1_b = np.array([q == "AAAB" for q in q1])
                    m2_b = np.array([q == "AAAB" for q in q2])

                    p3_interf_pred_a.append(float(np.mean(pab1[si, n_hab:, 5, 0][m1_a]) - np.mean(pab2[si, n_hab:, 5, 0][m2_a])))
                    p3_aaaa_pfc.append(float(np.mean(pfc_1[si, n_hab:, 5][m1_a]) - np.mean(pfc_2[si, n_hab:, 5][m2_a])))
                    p4_aaaa_pfc.append(float(np.mean(pfc_1[si, n_hab:, 7][m1_a]) - np.mean(pfc_2[si, n_hab:, 7][m2_a])))
                    go_aaaa_pfc.append(float(np.mean(pfc_1[si, n_hab:, 7][m1_a] - pfc_1[si, n_hab:, 5][m1_a]) - np.mean(pfc_2[si, n_hab:, 7][m2_a] - pfc_2[si, n_hab:, 5][m2_a])))
                    p4_aaab_pfc.append(float(np.mean(pfc_2[si, n_hab:, 7][m2_b]) - np.mean(pfc_1[si, n_hab:, 7][m1_b])))
                    go_aaab_pfc.append(float(np.mean(pfc_2[si, n_hab:, 7][m2_b] - pfc_2[si, n_hab:, 5][m2_b]) - np.mean(pfc_1[si, n_hab:, 7][m1_b] - pfc_1[si, n_hab:, 5][m1_b])))

                    p4_aaaa_v4.append(float(np.mean(v4_1[si, n_hab:, 7][m1_a]) - np.mean(v4_2[si, n_hab:, 7][m2_a])))
                    go_aaaa_v4.append(float(np.mean(v4_1[si, n_hab:, 7][m1_a] - v4_1[si, n_hab:, 5][m1_a]) - np.mean(v4_2[si, n_hab:, 7][m2_a] - v4_2[si, n_hab:, 5][m2_a])))
                    p4_aaab_v4.append(float(np.mean(v4_2[si, n_hab:, 7][m2_b]) - np.mean(v4_1[si, n_hab:, 7][m1_b])))
                    go_aaab_v4.append(float(np.mean(v4_2[si, n_hab:, 7][m2_b] - v4_2[si, n_hab:, 5][m2_b]) - np.mean(v4_1[si, n_hab:, 7][m1_b] - v4_1[si, n_hab:, 5][m1_b])))

                    p4_aaaa_v1.append(float(np.mean(v1_1[si, n_hab:, 7][m1_a]) - np.mean(v1_2[si, n_hab:, 7][m2_a])))
                    go_aaaa_v1.append(float(np.mean(v1_1[si, n_hab:, 7][m1_a] - v1_1[si, n_hab:, 5][m1_a]) - np.mean(v1_2[si, n_hab:, 7][m2_a] - v1_2[si, n_hab:, 5][m2_a])))
                    p4_aaab_v1.append(float(np.mean(v1_2[si, n_hab:, 7][m2_b]) - np.mean(v1_1[si, n_hab:, 7][m1_b])))
                    go_aaab_v1.append(float(np.mean(v1_2[si, n_hab:, 7][m2_b] - v1_2[si, n_hab:, 5][m2_b]) - np.mean(v1_1[si, n_hab:, 7][m1_b] - v1_1[si, n_hab:, 5][m1_b])))

                    mean_v1.append(float(np.mean(v1_1[si, n_hab:, 7])))
                    mean_v4.append(float(np.mean(v4_1[si, n_hab:, 7])))
                    mean_pfc.append(float(np.mean(pfc_1[si, n_hab:, 7])))

                    p4_sum_h.append(float(np.mean(sh1[si, n_hab:, 7])))
                    p4_l2_h.append(float(np.mean(l2h1[si, n_hab:, 7])))
                    p4_praw_a.append(float(np.mean(praw1[si, n_hab:, 7, 0])))
                    p4_praw_b.append(float(np.mean(praw1[si, n_hab:, 7, 1])))
                    p4_pab_a.append(float(np.mean(pab1[si, n_hab:, 7, 0])))
                    p4_pab_b.append(float(np.mean(pab1[si, n_hab:, 7, 1])))
                    p4_wp.append(float(np.mean(wp1[si, n_hab:, 7])))

                    dh = _eval_trial_blocked_decoding(h2[si, n_hab:], q2)
                    dp = _eval_trial_blocked_decoding(pfc_n2[si, n_hab:], q2)
                    dec_h_pos4.append(dh["pos4_acc_2fold"])
                    dec_h_conf34.append(dh["p3_p4_confusion_2fold"])
                    dec_h_p3p4.append(dh["aaaa_p3_vs_p4_acc_2fold"])
                    dec_p_pos4.append(dp["pos4_acc_2fold"])
                    dec_p_conf34.append(dp["p3_p4_confusion_2fold"])
                    dec_p_p3p4.append(dp["aaaa_p3_vs_p4_acc_2fold"])

                cell = {
                    "norm_mode": norm_name,
                    "sigma_h": float(sigma_h),
                    "jitter_ms": float(jit_ms),
                    "c_global": float(c_global_val if norm_name == "global" else 1.0),
                    "c_local": float(c_local_val),
                    "drive_audit_p4": {
                        "sum_h_pre": float(np.mean(p4_sum_h)),
                        "l2_h_pre": float(np.mean(p4_l2_h)),
                        "pred_raw_chA": float(np.mean(p4_praw_a)),
                        "pred_raw_chB": float(np.mean(p4_praw_b)),
                        "pred_clipped_chA": float(np.mean(p4_pab_a)),
                        "pred_clipped_chB": float(np.mean(p4_pab_b)),
                        "W_p_mean_abs": float(np.mean(p4_wp)),
                    },
                    "physiological_p4_rates_hz": {
                        "V1_E": float(np.mean(mean_v1)),
                        "V4_E": float(np.mean(mean_v4)),
                        "PFC_E": float(np.mean(mean_pfc)),
                    },
                    "p3_pred_chA_interference_M1_minus_M2": _stats_with_ci(p3_interf_pred_a),
                    "p3_PFC_E_AAAA_M1_minus_M2_hz": _stats_with_ci(p3_aaaa_pfc),
                    "PFC": {
                        "AAAA_p4_only_hz": _stats_with_ci(p4_aaaa_pfc),
                        "AAAA_p4_minus_p3_GO_hz": _stats_with_ci(go_aaaa_pfc),
                        "AAAB_p4_only_hz": _stats_with_ci(p4_aaab_pfc),
                        "AAAB_p4_minus_p3_GO_hz": _stats_with_ci(go_aaab_pfc),
                    },
                    "V4": {
                        "AAAA_p4_only_hz": _stats_with_ci(p4_aaaa_v4),
                        "AAAA_p4_minus_p3_GO_hz": _stats_with_ci(go_aaaa_v4),
                        "AAAB_p4_only_hz": _stats_with_ci(p4_aaab_v4),
                        "AAAB_p4_minus_p3_GO_hz": _stats_with_ci(go_aaab_v4),
                    },
                    "V1": {
                        "AAAA_p4_only_hz": _stats_with_ci(p4_aaaa_v1),
                        "AAAA_p4_minus_p3_GO_hz": _stats_with_ci(go_aaaa_v1),
                        "AAAB_p4_only_hz": _stats_with_ci(p4_aaab_v1),
                        "AAAB_p4_minus_p3_GO_hz": _stats_with_ci(go_aaab_v1),
                    },
                    "heldout_trial_decoding": {
                        "h_pre_24": {
                            "pos4_acc_2fold": _stats_with_ci(dec_h_pos4),
                            "p3_p4_confusion_2fold": _stats_with_ci(dec_h_conf34),
                            "aaaa_p3_vs_p4_acc_2fold": _stats_with_ci(dec_h_p3p4),
                        },
                        "PFC_E_72": {
                            "pos4_acc_2fold": _stats_with_ci(dec_p_pos4),
                            "p3_p4_confusion_2fold": _stats_with_ci(dec_p_conf34),
                            "aaaa_p3_vs_p4_acc_2fold": _stats_with_ci(dec_p_p3p4),
                        },
                    },
                }
                grid[norm_name][sigma_k][jit_k] = cell
                print(
                    f"  [P1 {norm_name:6s} {sigma_k} {jit_k:10s}] sum_h={cell['drive_audit_p4']['sum_h_pre']:.2f} "
                    f"PFC_rate={cell['physiological_p4_rates_hz']['PFC_E']:.1f} p3={cell['p3_PFC_E_AAAA_M1_minus_M2_hz']['mean']:+.2f} "
                    f"AAAA_GO={cell['PFC']['AAAA_p4_minus_p3_GO_hz']['mean']:+.2f} AAAB_GO={cell['PFC']['AAAB_p4_minus_p3_GO_hz']['mean']:+.2f} | "
                    f"dec(h/PFC p3v4)=({cell['heldout_trial_decoding']['h_pre_24']['aaaa_p3_vs_p4_acc_2fold']['mean']:.2f}/"
                    f"{cell['heldout_trial_decoding']['PFC_E_72']['aaaa_p3_vs_p4_acc_2fold']['mean']:.2f})",
                    flush=True,
                )

            # Paired 80ms - 0ms jitter deltas
            c0 = grid[norm_name][sigma_k]["jitter_0ms"]
            c80 = grid[norm_name][sigma_k]["jitter_80ms"]
            paired_jitter_deltas[norm_name][sigma_k] = {
                "p3_PFC_E_delta_80_minus_0": _paired_diff_ci(
                    c80["p3_PFC_E_AAAA_M1_minus_M2_hz"]["per_seed"],
                    c0["p3_PFC_E_AAAA_M1_minus_M2_hz"]["per_seed"],
                ),
                "PFC": {
                    mk: _paired_diff_ci(c80["PFC"][mk]["per_seed"], c0["PFC"][mk]["per_seed"])
                    for mk in ("AAAA_p4_only_hz", "AAAA_p4_minus_p3_GO_hz", "AAAB_p4_only_hz", "AAAB_p4_minus_p3_GO_hz")
                },
            }

            # Cross-jitter held-out decoding: train 0ms [0:30], test 80ms [30:60]
            ch_pos4, ch_conf34, ch_p3p4 = [], [], []
            cp_pos4, cp_conf34, cp_p3p4 = [], [], []
            for si in range(S):
                q2 = ["".join(sq) for sq in m2_st[si][n_hab:]]
                rh = _eval_cross_jitter_decoding(
                    m2_cache_for_cross["jitter_0ms"]["h"][si], q2,
                    m2_cache_for_cross["jitter_80ms"]["h"][si], q2,
                )
                rp = _eval_cross_jitter_decoding(
                    m2_cache_for_cross["jitter_0ms"]["pfc_n"][si], q2,
                    m2_cache_for_cross["jitter_80ms"]["pfc_n"][si], q2,
                )
                ch_pos4.append(rh["cross_jitter_pos4_acc"])
                ch_conf34.append(rh["cross_jitter_p3_p4_confusion"])
                ch_p3p4.append(rh["cross_jitter_aaaa_p3_vs_p4_acc"])
                cp_pos4.append(rp["cross_jitter_pos4_acc"])
                cp_conf34.append(rp["cross_jitter_p3_p4_confusion"])
                cp_p3p4.append(rp["cross_jitter_aaaa_p3_vs_p4_acc"])
            cross_jitter_decoding[norm_name][sigma_k] = {
                "h_pre_24": {
                    "pos4_acc": _stats_with_ci(ch_pos4),
                    "p3_p4_confusion": _stats_with_ci(ch_conf34),
                    "aaaa_p3_vs_p4_acc": _stats_with_ci(ch_p3p4),
                },
                "PFC_E_72": {
                    "pos4_acc": _stats_with_ci(cp_pos4),
                    "p3_p4_confusion": _stats_with_ci(cp_conf34),
                    "aaaa_p3_vs_p4_acc": _stats_with_ci(cp_p3p4),
                },
            }

    return {
        "schema_version": "fixation_glo_p1_norm_and_decoding_v1",
        "seeds": seeds,
        "dt_ms": float(dt_ms),
        "n_hab": n_hab,
        "n_main": n_main,
        "seed_2026_executed": False,
        "held_out_seed_2026_untouched": True,
        "oglo_omission_firewall_intact": True,
        "zero_omissions_verified": True,
        "k_v_neural_arms": 0.0,
        "zero_u_ab_oracle_in_pfc": True,
        "zero_per_dt_retuning": True,
        "p2_multiscale_executed": False,
        "sigma_list": list(sigma_list),
        "jitter_ms_list": list(jitter_ms_list),
        "norm_modes": list(NORM_MODES),
        "runtime_s": float(time.perf_counter() - t0),
        "grid": grid,
        "paired_jitter_deltas_80_minus_0": paired_jitter_deltas,
        "cross_jitter_heldout_decoding_0ms_to_80ms": cross_jitter_decoding,
    }
