"""Tier 3 Large (7-area V1->V2->V4->TEO->LIP->FEF->PFC, N=315) Rung 4: Continuous Non-Reset Local-Global Oddball.

Additive module preserving Lite R1-R8, Mid R1-R8, and Large R1-R3 verbatim. Reuses frozen GLO/sSTD
parameters inside ``LiteR4Params`` on top of ``Large R3 v6``'s qualified delayed-loop damping
(``r1.motor_gain=0.30``), tier-safe ``run_adexeph_glo_trial`` (with additive ``run_large_glo_trial``
supporting ``v2`` single readout-alignment delta ``LARGE_R4_V2_E_LAG_STEPS = 3``, i.e. ``60 ms =
LARGE_R3_AREA_LAG_STEPS["PFC"]`` over the unchanged 8-step / ``160 ms`` window with zero model
parameter changes), and exact ``R4-G1..R4-G6`` gates under ``LR4-G1..LR4-G6`` with ``jaxfne==0.5.20``
persistent XLA caching in main and spawn workers, balanced per-(seed, arm) spawn dispatch, explicit
authorization guard, receipt-before-plot persistence, ``passed``-before-``V3`` rendering, and 7-area
V0-V3 Okabe-Ito figures.

Author: HN
"""
from __future__ import annotations

import concurrent.futures
import json
import math
import multiprocessing
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from jomission.fixation_boat.env import FixationBoatConfig, FixationBoatEnv, TrialState
from jomission.harness.compile_cache import enable_xla_cache
from jomission.omission_techtree.adexeph_tfne import (
    N_CHANNELS,
    AdexEphNetwork,
    build_adexeph_network,
    validate_techtree_seeds,
    verify_alpha0_bitwise_parity,
)
from jomission.omission_techtree.large_r2_flash import LARGE_AREA_COLORS
from jomission.omission_techtree.lite_r1_fixation import (
    OI_BLUE,
    OI_GREEN,
    OI_ORANGE,
    OI_SKY,
    OI_VERMILION,
    LiteR1Params,
    _exact_sign_flip_p,
    _mean_pairwise_corr,
    _start_pos_from_seed,
    _summary_stats,
    run_spontaneous_1s,
)
from jomission.omission_techtree.lite_r3_lthab import LiteR3Params
from jomission.omission_techtree.lite_r4_glo import (
    GLO_COND_NAMES,
    GLO_CONDITIONS,
    LiteR4Params,
    _get_cached_stepper,
    _metric_go_mean,
    _metric_lo_mean,
    _paired_diff_vec,
    _rel_fig_path,
    _summarize_glo_arm,
    build_glo_schedule,
)
from jomission.omission_techtree.mid_r3_lthab import verify_mid_sstd_wscale1_parity

LARGE_R4_DEV_SEEDS_10: list[int] = list(range(16151, 16161))
LARGE_R4_V2_DEV_SEEDS_10: list[int] = list(range(16361, 16371))
LARGE_R4_PARAMS: LiteR4Params = LiteR4Params(r3=LiteR3Params(r1=LiteR1Params(motor_gain=0.30)))
LARGE_R4_V2_E_LAG_STEPS: int = 3

_ARM_KEYS: tuple[str, ...] = ("full", "c0_no_ctx", "no_std", "no_fb", "full_alpha000")


def run_large_glo_trial(
    net: AdexEphNetwork,
    *,
    seed: int,
    hab_pattern: str = "AAAA",
    probe_pattern: str = "AAAA",
    alpha: float = 0.02,
    stim_pA: float = 220.0,
    u_dep: float = 1.20,
    g_ctx_pA: float = 640.0,
    g_fb: float = 0.25,
    params: LiteR4Params = LiteR4Params(),
    dt_ms_override: float | None = None,
    record_trace: bool = False,
    e_lag_steps: int = 0,
) -> dict[str, Any]:
    """Exact bitwise replica of ``run_adexeph_glo_trial`` with optional ``e_p4_mean`` lag alignment.

    ``e_lag_steps = 0`` reproduces ``run_adexeph_glo_trial`` exactly. Setting ``e_lag_steps = 3``
    shifts only the 8-step (``160 ms``) ``e_p4_mean`` readout window to ``[60, 220) ms`` while
    also recording ``e_p4_mean_unshifted`` (``[0, 160) ms``) for transparency.
    """
    import jax.numpy as jnp

    e_lag = int(e_lag_steps)
    p4 = params.probe_p4_step
    n_active = params.n_active_steps
    ev_end = p4 + params.evoked_window_steps
    e_start = p4 + e_lag
    e_end = e_start + params.evoked_window_steps
    if e_lag < 0 or e_end > n_active:
        raise ValueError(
            f"Invalid e_lag_steps={e_lag}: requires 0 <= lag and p4+lag+window={e_end} <= n_active={n_active}."
        )

    r1 = params.r3.r1
    r3 = params.r3
    dt_ctrl = r1.dt_ctrl_s
    dt_ms = float(dt_ms_override if dt_ms_override is not None else r1.dt_ms)
    substeps = int(round((dt_ctrl * 1000.0) / dt_ms))
    ext_lam = (r1.bg_rate_hz * 1e-3) * dt_ms
    alpha_filt = math.exp(-dt_ctrl / r1.tau_readout_s)
    alpha_fast = math.exp(-dt_ctrl / r3.tau_fast_s)
    alpha_rec = math.exp(-dt_ctrl / r3.tau_rec_s)
    a_rctx = math.exp(-dt_ctrl / params.tau_r_ctx_s)
    a_rep = math.exp(-dt_ctrl / params.tau_rep_s)
    a_T = math.exp(-dt_ctrl / params.tau_T_s)

    cfg = FixationBoatConfig(
        dt_s=dt_ctrl,
        beta=0.5,
        bound=10.0,
        acq_radius=1.0,
        iti_ms=r1.iti_ms,
        active_duration_s=params.active_duration_s,
        case="case2",
        start_iti=True,
    )
    env = FixationBoatEnv(cfg)
    obs = env.reset(_start_pos_from_seed(int(seed), r1.start_radius))
    prev_obs = np.zeros(4, dtype=np.float64)
    prev_state = env.state

    init_fn, step_fn = _get_cached_stepper(
        net, n_steps=substeps, dt_ms=dt_ms, alpha=alpha, ext_lambda=ext_lam, ext_weight_nS=r1.bg_weight_nS
    )
    state = init_fn(int(seed))

    v1_m_masks = [net.pool_mask("V1", "M", exc=True, channel=ch) for ch in range(N_CHANNELS)]
    v1_m_a = v1_m_masks[0] | v1_m_masks[1]
    v1_m_b = v1_m_masks[2] | v1_m_masks[3]
    pfc_d_masks = [net.pool_mask("PFC", "D", exc=True, channel=ch) for ch in range(N_CHANNELS)]
    pfc_m_a = net.pool_mask("PFC", "M", exc=True, channel=0) | net.pool_mask("PFC", "M", exc=True, channel=1)
    pfc_m_b = net.pool_mask("PFC", "M", exc=True, channel=2) | net.pool_mask("PFC", "M", exc=True, channel=3)
    pfc_s_a = net.pool_mask("PFC", "S", exc=True, channel=0) | net.pool_mask("PFC", "S", exc=True, channel=1)
    pfc_s_b = net.pool_mask("PFC", "S", exc=True, channel=2) | net.pool_mask("PFC", "S", exc=True, channel=3)
    v4_s_a = net.pool_mask("V4", "S", exc=True, channel=0) | net.pool_mask("V4", "S", exc=True, channel=1)
    v4_s_b = net.pool_mask("V4", "S", exc=True, channel=2) | net.pool_mask("V4", "S", exc=True, channel=3)

    exc_mask = net.is_exc
    area_e_masks = [net.pool_mask(a, exc=True) for a in net.areas]
    area_pv_masks = [net.pool_mask(a, exc=False) for a in net.areas]
    n_e_per_area = [int(np.sum(m)) for m in area_e_masks]
    n_pv_per_area = [int(np.sum(m)) for m in area_pv_masks]

    edge_pre = net.edge_pre
    ee_edge_mask = exc_mask[edge_pre] & exc_mask[net.edge_post]
    ones_w = np.ones(int(edge_pre.size), dtype=np.float32)
    base_i_ext = np.where(exc_mask, r1.i_bg_e_pA, r1.i_bg_pv_pA).astype(np.float32)

    r_filt = np.zeros(N_CHANNELS, dtype=np.float64)
    r_fast = np.zeros(net.n_neurons, dtype=np.float64)
    x_syn = np.ones(net.n_neurons, dtype=np.float64)
    r_pfc_f = np.zeros(2, dtype=np.float64)
    y_env = np.zeros(2, dtype=np.float64)
    c_rep = np.zeros(2, dtype=np.float64)
    onset_buf = [np.zeros(2, dtype=np.float64) for _ in range(params.onset_lag_steps)]
    T_mat = np.zeros((2, 2), dtype=np.float64)
    e_prev = np.zeros(2, dtype=np.float64)

    sched = build_glo_schedule(params, hab_pattern, probe_pattern) if stim_pA != 0.0 else {}
    max_ctrl_steps = int(round(params.max_total_s / dt_ctrl))

    active_rates_e = np.full((n_active, len(net.areas)), np.nan, dtype=np.float64)
    active_rates_pv = np.full((n_active, len(net.areas)), np.nan, dtype=np.float64)
    active_seen = np.zeros(n_active, dtype=bool)
    yhat_trace = np.full((n_active, 2), np.nan, dtype=np.float64)
    e_trace = np.full((n_active, 2), np.nan, dtype=np.float64)
    phi_trace = np.full((n_active, 2), np.nan, dtype=np.float64)

    total_spikes = np.zeros(net.n_neurons, dtype=np.float64)
    v_samples: list[np.ndarray] = []
    spike_chunks_10ms: list[np.ndarray] = []
    traj_r: list[float] = []
    traj_yhat: list[list[float]] = []
    traj_t_mat: list[list[float]] = []
    active_r: list[float] = []
    x_min_seen = 1.0
    x_max_seen = 1.0
    yhat_min_seen = 0.0
    yhat_max_seen = 0.0
    all_finite = True
    completed = False
    n_steps_run = 0

    for _ in range(max_ctrl_steps):
        n_steps_run += 1
        cur_state = env.state
        cur_active = int(env.active_counter) if cur_state == TrialState.ACTIVE else -1

        obs_ch = np.array([obs[0], obs[2], obs[1], obs[3]], dtype=np.float64)
        ex = float(obs_ch[0] - obs_ch[1])
        ey = float(obs_ch[2] - obs_ch[3])
        prev_ex = float(prev_obs[0] - prev_obs[1])
        prev_ey = float(prev_obs[2] - prev_obs[3])
        if cur_state == TrialState.ITI or prev_state == TrialState.ITI:
            dex = 0.0
            dey = 0.0
        else:
            dex = float(np.clip((ex - prev_ex) / dt_ctrl, -r1.d_obs_clip, r1.d_obs_clip))
            dey = float(np.clip((ey - prev_ey) / dt_ctrl, -r1.d_obs_clip, r1.d_obs_clip))
        prev_obs = obs_ch.copy()
        prev_state = cur_state

        i_ext = base_i_ext.copy()
        if cur_state != TrialState.ITI:
            u_x = r1.kp_sens_pA * ex + r1.kd_sens_pA * dex
            u_y = r1.kp_sens_pA * ey + r1.kd_sens_pA * dey
            drives = (
                float(np.clip(max(0.0, u_x), 0.0, r1.max_sens_pA)),
                float(np.clip(max(0.0, -u_x), 0.0, r1.max_sens_pA)),
                float(np.clip(max(0.0, u_y), 0.0, r1.max_sens_pA)),
                float(np.clip(max(0.0, -u_y), 0.0, r1.max_sens_pA)),
            )
            for ch in range(N_CHANNELS):
                i_ext[v1_m_masks[ch]] += drives[ch]

        if cur_state == TrialState.ACTIVE and cur_active in sched and stim_pA != 0.0:
            mask = v1_m_a if sched[cur_active] == "A" else v1_m_b
            if u_dep != 0.0:
                i_ext[mask] += x_syn[mask].astype(np.float32) * np.float32(stim_pA)
            else:
                i_ext[mask] += np.float32(stim_pA)

        w_scale = np.where(ee_edge_mask, 0.5 + 0.5 * x_syn[edge_pre], 1.0).astype(np.float32) if u_dep != 0.0 else ones_w

        phi = np.clip((c_rep - params.th_rep) / params.th_width, 0.0, 1.0)
        p_sw_0 = float(T_mat[0, 1])
        p_st_0 = float(T_mat[0, 0]) * (1.0 - p_sw_0)
        p_sw_1 = float(T_mat[1, 0])
        p_st_1 = float(T_mat[1, 1]) * (1.0 - p_sw_1)
        y_hat = np.clip(
            np.array([phi[0] * p_st_0 + phi[1] * p_sw_1, phi[1] * p_st_1 + phi[0] * p_sw_0], dtype=np.float64),
            0.0,
            1.0,
        )
        yhat_min_seen = min(yhat_min_seen, float(np.min(y_hat)))
        yhat_max_seen = max(yhat_max_seen, float(np.max(y_hat)))

        if g_ctx_pA != 0.0:
            if e_prev[0] > 0.0:
                i_ext[pfc_s_a] += np.float32(g_ctx_pA * e_prev[0])
                if g_fb != 0.0:
                    i_ext[v4_s_a] += np.float32(g_fb * g_ctx_pA * e_prev[0])
            if e_prev[1] > 0.0:
                i_ext[pfc_s_b] += np.float32(g_ctx_pA * e_prev[1])
                if g_fb != 0.0:
                    i_ext[v4_s_b] += np.float32(g_fb * g_ctx_pA * e_prev[1])

        if cur_state == TrialState.ACTIVE and 0 <= cur_active < n_active:
            yhat_trace[cur_active] = y_hat
            e_trace[cur_active] = e_prev
            phi_trace[cur_active] = phi

        state, sp_j = step_fn(state, jnp.asarray(i_ext, dtype=jnp.float32), jnp.asarray(w_scale, dtype=jnp.float32))
        sp = np.asarray(sp_j, dtype=np.float64)
        v_end = np.asarray(state["V_mV"], dtype=np.float64)
        if not (np.all(np.isfinite(sp)) and np.all(np.isfinite(v_end)) and np.all(np.isfinite(x_syn)) and np.all(np.isfinite(T_mat))):
            all_finite = False
        sp_counts = np.sum(sp, axis=0)
        total_spikes += sp_counts
        v_samples.append(v_end)

        r_inst = sp_counts / dt_ctrl
        r_fast = alpha_fast * r_fast + (1.0 - alpha_fast) * r_inst
        if u_dep != 0.0:
            x_syn = np.clip(
                1.0 - (1.0 - x_syn) * alpha_rec - float(u_dep) * x_syn * dt_ctrl * np.maximum(0.0, r_fast - r3.r_set_hz),
                r3.x_min,
                1.0,
            )
            x_min_seen = min(x_min_seen, float(np.min(x_syn[exc_mask])))
            x_max_seen = max(x_max_seen, float(np.max(x_syn[exc_mask])))

        r_pfc_inst = np.array([
            float(np.sum(sp_counts[pfc_m_a])) / (6.0 * dt_ctrl),
            float(np.sum(sp_counts[pfc_m_b])) / (6.0 * dt_ctrl),
        ])
        r_pfc_f = a_rctx * r_pfc_f + (1.0 - a_rctx) * r_pfc_inst
        y_obs = np.maximum(0.0, r_pfc_f - params.r_ctx_base_hz)
        y_tgt = np.clip(y_obs / params.y_norm_hz, 0.0, 1.0)
        e_prev = np.maximum(0.0, y_tgt - y_hat)
        if g_ctx_pA != 0.0:
            T_mat = np.clip(a_T * T_mat + params.eta_T * dt_ctrl * np.outer(phi, y_tgt), 0.0, 1.0)
        onset = params.onset_gain * np.maximum(0.0, y_tgt - y_env)
        onset_delayed = onset_buf.pop(0)
        onset_buf.append(onset)
        c_rep = a_rep * c_rep + onset_delayed
        y_env = np.maximum(params.env_decay * y_env, y_tgt)

        if cur_state == TrialState.ACTIVE and 0 <= cur_active < n_active:
            active_seen[cur_active] = True
            for ai in range(len(net.areas)):
                active_rates_e[cur_active, ai] = float(np.sum(sp_counts[area_e_masks[ai]])) / (n_e_per_area[ai] * dt_ctrl)
                active_rates_pv[cur_active, ai] = float(np.sum(sp_counts[area_pv_masks[ai]])) / (n_pv_per_area[ai] * dt_ctrl)

        if record_trace:
            sp_10 = np.sum(sp.reshape(2, substeps // 2, net.n_neurons), axis=1)
            spike_chunks_10ms.append(sp_10)
            traj_yhat.append([float(y_hat[0]), float(y_hat[1])])
            traj_t_mat.append([float(T_mat[0, 0]), float(T_mat[0, 1]), float(T_mat[1, 0]), float(T_mat[1, 1])])

        r_pfc = np.array([float(np.sum(sp[:, pfc_d_masks[ch]])) / (3.0 * dt_ctrl) for ch in range(N_CHANNELS)])
        r_filt = alpha_filt * r_filt + (1.0 - alpha_filt) * r_pfc
        act = np.zeros(2, dtype=np.float64) if cur_state == TrialState.ITI else -r1.motor_gain * np.array([r_filt[0] - r_filt[1], r_filt[2] - r_filt[3]], dtype=np.float64)
        obs, info = env.step(act)
        if record_trace:
            traj_r.append(float(info["r"]))
        if info["state"] == TrialState.ACTIVE:
            active_r.append(float(info["r"]))
        if info["event"] == "COMPLETED":
            completed = True
            break

    dur_s = n_steps_run * dt_ctrl
    cell_rates = total_spikes / max(1e-9, dur_s)
    area_rates = {
        area: {
            "E": float(np.mean(cell_rates[net.pool_mask(area, exc=True)])),
            "PV": float(np.mean(cell_rates[net.pool_mask(area, exc=False)])),
        }
        for area in net.areas
    }
    v_mat = np.stack(v_samples, axis=0)
    mean_active_err = float(np.mean(active_r)) if active_r else float(math.hypot(float(env.p[0]), float(env.p[1])))
    pre_start = p4 - params.pre_p4_steps

    res: dict[str, Any] = {
        "seed": int(seed),
        "hab_pattern": hab_pattern,
        "probe_pattern": probe_pattern,
        "alpha": float(alpha),
        "stim_pA": float(stim_pA),
        "u_dep": float(u_dep),
        "g_ctx_pA": float(g_ctx_pA),
        "g_fb": float(g_fb),
        "dt_ms": dt_ms,
        "e_lag_steps": e_lag,
        "completed": bool(completed),
        "n_aborted": int(env.n_aborted),
        "psth_complete": bool(np.all(active_seen)),
        "n_ctrl_steps": int(n_steps_run),
        "duration_s": float(dur_s),
        "mean_active_error": mean_active_err,
        "final_radius": float(math.hypot(float(env.p[0]), float(env.p[1]))),
        "area_rates_hz": area_rates,
        "max_cell_rate_hz": float(np.max(cell_rates)),
        "mean_e_rate_hz": float(np.mean(cell_rates[exc_mask])),
        "mean_pv_rate_hz": float(np.mean(cell_rates[~exc_mask])),
        "v_pairwise_corr": _mean_pairwise_corr(v_mat),
        "min_x_syn": float(x_min_seen),
        "max_x_syn": float(x_max_seen),
        "min_yhat": float(yhat_min_seen),
        "max_yhat": float(yhat_max_seen),
        "all_finite": bool(all_finite),
        "ev_p4_hz": {a: float(np.mean(active_rates_e[p4:ev_end, ai])) for ai, a in enumerate(net.areas)},
        "pre_p4_hz": {a: float(np.mean(active_rates_e[pre_start:p4, ai])) for ai, a in enumerate(net.areas)},
        "yhat_p4": [float(yhat_trace[p4, 0]), float(yhat_trace[p4, 1])],
        "phi_p4": [float(phi_trace[p4, 0]), float(phi_trace[p4, 1])],
        "e_p4_mean": [float(np.mean(e_trace[e_start:e_end, 0])), float(np.mean(e_trace[e_start:e_end, 1]))],
        "e_p4_mean_unshifted": [float(np.mean(e_trace[p4:ev_end, 0])), float(np.mean(e_trace[p4:ev_end, 1]))],
        "T_final": [[float(T_mat[0, 0]), float(T_mat[0, 1])], [float(T_mat[1, 0]), float(T_mat[1, 1])]],
    }
    if stim_pA == 0.0:
        e_slice = active_rates_e[params.early_base_start_step:params.early_base_end_step]
        l_slice = active_rates_e[params.late_base_start_step:params.late_base_end_step]
        pv_e = active_rates_pv[params.early_base_start_step:params.early_base_end_step]
        pv_l = active_rates_pv[params.late_base_start_step:params.late_base_end_step]
        res["stationarity_drift_e_hz"] = {a: float(np.mean(l_slice[:, ai]) - np.mean(e_slice[:, ai])) for ai, a in enumerate(net.areas)}
        res["stationarity_drift_pv_hz"] = {a: float(np.mean(pv_l[:, ai]) - np.mean(pv_e[:, ai])) for ai, a in enumerate(net.areas)}
    if record_trace:
        res["active_rates_e"] = active_rates_e
        res["trace"] = {
            "spikes_10ms": np.concatenate(spike_chunks_10ms, axis=0),
            "r": np.asarray(traj_r, dtype=np.float64),
            "yhat": np.asarray(traj_yhat, dtype=np.float64),
            "t_mat": np.asarray(traj_t_mat, dtype=np.float64),
        }
    return res


def _run_large_r4_task(task: tuple[str, int, str, LiteR4Params, int]) -> tuple[str, int, str, dict[str, Any]]:
    """Balanced spawn worker running one (seed, arm) bundle, one no_stim_full, or one dt=0.05 seed."""
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    enable_xla_cache()

    kind, seed, arm_name, params, e_lag_steps = task
    net = build_adexeph_network("large")
    if kind == "nostim":
        res = run_large_glo_trial(
            net,
            seed=seed,
            hab_pattern="AAAA",
            probe_pattern="AAAA",
            alpha=0.02,
            stim_pA=0.0,
            u_dep=params.r3.u_dep,
            g_ctx_pA=params.g_ctx_pA,
            g_fb=params.g_fb,
            params=params,
            e_lag_steps=e_lag_steps,
        )
        return kind, int(seed), arm_name, res

    if kind == "dt005":
        res_dt: dict[str, Any] = {}
        for cond_name, hab, prb in GLO_CONDITIONS:
            res_dt[cond_name] = run_large_glo_trial(
                net,
                seed=seed,
                hab_pattern=hab,
                probe_pattern=prb,
                alpha=0.02,
                stim_pA=params.stim_pA,
                u_dep=params.r3.u_dep,
                g_ctx_pA=params.g_ctx_pA,
                g_fb=params.g_fb,
                params=params,
                dt_ms_override=0.05,
                e_lag_steps=e_lag_steps,
            )
        return kind, int(seed), arm_name, res_dt

    spec_map = {
        "full": (0.02, params.r3.u_dep, params.g_ctx_pA, params.g_fb),
        "c0_no_ctx": (0.02, params.r3.u_dep, 0.0, 0.0),
        "no_std": (0.02, 0.0, params.g_ctx_pA, params.g_fb),
        "no_fb": (0.02, params.r3.u_dep, params.g_ctx_pA, 0.0),
        "full_alpha000": (0.0, params.r3.u_dep, params.g_ctx_pA, params.g_fb),
    }
    alpha, u_dep, g_ctx_pA, g_fb = spec_map[arm_name]
    out: dict[str, Any] = {}
    for cond_name, hab, prb in GLO_CONDITIONS:
        out[cond_name] = run_large_glo_trial(
            net,
            seed=seed,
            hab_pattern=hab,
            probe_pattern=prb,
            alpha=alpha,
            stim_pA=params.stim_pA,
            u_dep=u_dep,
            g_ctx_pA=g_ctx_pA,
            g_fb=g_fb,
            params=params,
            e_lag_steps=e_lag_steps,
        )
    return kind, int(seed), arm_name, out


def generate_large_r4_v0_to_v3_figures(
    net: AdexEphNetwork,
    params: LiteR4Params,
    fig_dir: Path,
    receipt: dict[str, Any],
    spont: dict[str, Any],
    trace_aaaa_std: dict[str, Any],
    trace_aaab_std: dict[str, Any],
    *,
    fig_prefix: str = "large_r4",
) -> dict[str, str]:
    """Generate 7-area Large R4 V0-V3 Okabe-Ito figures."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}
    areas = list(net.areas)
    n_areas = len(areas)
    boundaries = [45 * i for i in range(1, n_areas)]
    yticks = [45 * i + 22 for i in range(n_areas)]
    rep_seed = int(receipt["seeds"][0])
    mg_val = float(params.r3.r1.motor_gain)

    # V0: 7-area architecture schematic + ephaptic kernel isolation
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(14.4, 4.6), gridspec_kw={"width_ratios": [1.75, 1.0]})
    area_x = [0.40 + i * 1.24 for i in range(n_areas)]
    ax0.set_xlim(-0.62, area_x[-1] + 0.62)
    ax0.set_ylim(-0.65, 3.65)
    ax0.axis("off")
    ax0.set_title(f"V0: Large R4 AdexEph + sSTD + Hebbian T[m,n] (N = {net.n_neurons}, {n_areas} areas)", fontsize=10.5, fontweight="bold")
    layer_y = {"D": 0.45, "M": 1.45, "S": 2.45}
    for ai, aname in enumerate(areas):
        ax0.text(area_x[ai], 3.05, aname, ha="center", va="center", fontsize=9.8, fontweight="bold", color=LARGE_AREA_COLORS[aname])
        for lname, ly in layer_y.items():
            fc = "#e8f1f8" if lname != "S" else "#f4f7fb"
            rect = plt.Rectangle((area_x[ai] - 0.38, ly - 0.27), 0.76, 0.54, facecolor=fc, edgecolor=LARGE_AREA_COLORS[aname], lw=1.15)
            ax0.add_patch(rect)
            ax0.text(area_x[ai], ly, f"{lname}\n12E / 3PV", ha="center", va="center", fontsize=6.4)
        ax0.annotate("", xy=(area_x[ai], layer_y["S"] - 0.27), xytext=(area_x[ai], layer_y["M"] + 0.27),
                     arrowprops=dict(arrowstyle="->", color=OI_BLUE, lw=1.05))
        ax0.annotate("", xy=(area_x[ai] + 0.14, layer_y["D"] + 0.27), xytext=(area_x[ai] + 0.14, layer_y["S"] - 0.27),
                     arrowprops=dict(arrowstyle="->", color=OI_BLUE, lw=1.05))
    for ai in range(n_areas - 1):
        ax0.annotate("", xy=(area_x[ai + 1] - 0.38, layer_y["M"]), xytext=(area_x[ai] + 0.38, layer_y["S"]),
                     arrowprops=dict(arrowstyle="->", color=OI_GREEN, lw=1.3))
        ax0.annotate("", xy=(area_x[ai] + 0.38, layer_y["D"]), xytext=(area_x[ai + 1] - 0.38, layer_y["D"]),
                     arrowprops=dict(arrowstyle="->", color=OI_ORANGE, lw=1.05, ls="--"))
    ax0.annotate("A:(0,1)/B:(2,3)\n+220 pA", xy=(area_x[0] - 0.38, layer_y["M"]), xytext=(-0.60, layer_y["S"] + 0.15),
                 fontsize=6.4, color=OI_VERMILION, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=OI_VERMILION, lw=1.1))
    # Contextual surprise feedback PFC(S) [index 6] -> V4(S) [index 2]
    ax0.annotate(
        f"e_prev (g_fb={params.g_fb:.2f})",
        xy=(area_x[2], layer_y["S"] + 0.27),
        xytext=(area_x[6], layer_y["S"] + 0.36),
        ha="center",
        va="bottom",
        fontsize=6.8,
        color=OI_VERMILION,
        arrowprops=dict(arrowstyle="->", color=OI_VERMILION, lw=1.2, ls=":", connectionstyle="arc3,rad=0.22"),
    )
    e_lag_v = int(receipt.get("params", {}).get("e_lag_steps", 0))
    e_lag_cap = f", e_lag={e_lag_v * 20} ms" if e_lag_v > 0 else ""
    ax0.text(
        0.5 * (area_x[0] + area_x[-1]),
        -0.25,
        f"sSTD E->E (u_dep={params.r3.u_dep:.2f}, x_min={params.r3.x_min:.2f}, mg={mg_val:.2f}{e_lag_cap}) + PFC(M) Hebbian T[m,n] (g_ctx={params.g_ctx_pA:.0f} pA, g_fb={params.g_fb:.2f}, 0 oracle flags)",
        ha="center",
        va="center",
        fontsize=6.8,
        color="#333333",
    )

    k = net.eph_kernel
    exc_dst = net.is_exc[k["dst"]]
    ax1.scatter(k["src"][exc_dst], k["dst"][exc_dst], s=4, color=OI_BLUE, alpha=0.55, label=f"E targets ({int(np.sum(net.is_exc))})")
    ax1.scatter(k["src"][~exc_dst], k["dst"][~exc_dst], s=4, color=OI_VERMILION, alpha=0.55, label=f"PV targets ({int(np.sum(~net.is_exc))})")
    ax1.set_title(f"Ephaptic Kernel (0 cross-area / {k['src'].size} pairs)", fontsize=10, fontweight="bold")
    ax1.set_xlabel("Source neuron index")
    ax1.set_ylabel("Target neuron index")
    ax1.set_xlim(0, net.n_neurons)
    ax1.set_ylim(0, net.n_neurons)
    for b in boundaries:
        ax1.axvline(b, color="#999999", ls=":", lw=0.75)
        ax1.axhline(b, color="#999999", ls=":", lw=0.75)
    ax1.legend(loc="upper left", fontsize=7.8, frameon=True)
    fig.tight_layout()
    p0 = fig_dir / f"{fig_prefix}_v0_schematic.png"
    fig.savefig(p0, dpi=180, bbox_inches="tight")
    plt.close(fig)
    paths["V0"] = _rel_fig_path(p0)

    # V1: 1.0 s spontaneous raster (7 areas)
    fig, ax = plt.subplots(figsize=(10.2, 4.8))
    sp_arr = np.asarray(spont["spikes"], dtype=np.float64)
    t_idx, n_idx = np.where(sp_arr > 0)
    t_ms = t_idx * params.r3.r1.dt_ms
    exc_pts = net.is_exc[n_idx]
    ax.scatter(t_ms[exc_pts], n_idx[exc_pts], s=2.0, color=OI_BLUE, alpha=0.75, label=f"E ({int(np.sum(net.is_exc))})")
    ax.scatter(t_ms[~exc_pts], n_idx[~exc_pts], s=3.0, color=OI_VERMILION, alpha=0.85, label=f"PV ({int(np.sum(~net.is_exc))})")
    for b in boundaries:
        ax.axhline(b, color="#777777", ls="--", lw=0.75)
    ax.set_yticks(yticks)
    ax.set_yticklabels(areas, fontweight="bold")
    ax.set_xlabel("Time (ms, dt = 0.1 ms)")
    ax.set_ylabel("Area (neuron index)")
    ax.set_title(
        f"V1: Large R4 Spontaneous 1.0 s Raster (alpha = 0.02, seed = {rep_seed}, max = {spont['max_cell_rate_hz']:.1f} Hz, v_corr = {spont['V_mV_corr']:.4f})",
        fontsize=9.6,
        fontweight="bold",
    )
    ax.legend(loc="upper right", fontsize=8, frameon=True)
    fig.tight_layout()
    p1 = fig_dir / f"{fig_prefix}_v1_spont_raster.png"
    fig.savefig(p1, dpi=180, bbox_inches="tight")
    plt.close(fig)
    paths["V1"] = _rel_fig_path(p1)

    # V2: Continuous 16.6 s closed-loop trace (AAAA_std vs AAAB_std)
    fig, (ax_r, ax_y, ax_t) = plt.subplots(3, 1, figsize=(10.8, 7.0), sharex=True)
    dt_c = params.r3.r1.dt_ctrl_s
    t_a = np.arange(len(trace_aaaa_std["trace"]["r"])) * dt_c
    t_b = np.arange(len(trace_aaab_std["trace"]["r"])) * dt_c
    n_ab_v2 = int(trace_aaaa_std.get("n_aborted", 0)) + int(trace_aaab_std.get("n_aborted", 0))
    ax_r.plot(t_a, trace_aaaa_std["trace"]["r"], color=OI_BLUE, lw=1.1, label="AAAA_std")
    ax_r.plot(t_b, trace_aaab_std["trace"]["r"], color=OI_VERMILION, lw=1.0, alpha=0.85, label="AAAB_std")
    ax_r.axhline(1.0, color="#444444", ls="--", lw=0.9, label="Hold radius = 1.0")
    ax_r.set_ylabel("Radius |p|")
    ax_r.set_title(
        f"V2: Large R4 Continuous Non-Reset Closed-Loop GLO (seed = {rep_seed}, mg = {mg_val:.2f}, aborts = {n_ab_v2})",
        fontsize=10.3,
        fontweight="bold",
    )
    ax_r.legend(loc="upper right", fontsize=8, ncol=3, frameon=True)

    ty_a = trace_aaaa_std["trace"]["yhat"]
    ty_b = trace_aaab_std["trace"]["yhat"]
    ax_y.plot(t_a, ty_a[:, 0], color=OI_BLUE, lw=1.1, label="AAAA y_hat[A]")
    ax_y.plot(t_a, ty_a[:, 1], color=OI_SKY, lw=1.0, ls="--", label="AAAA y_hat[B]")
    ax_y.plot(t_b, ty_b[:, 0], color=OI_ORANGE, lw=1.0, ls=":", label="AAAB y_hat[A]")
    ax_y.plot(t_b, ty_b[:, 1], color=OI_VERMILION, lw=1.1, label="AAAB y_hat[B]")
    ax_y.set_ylabel("Prediction y_hat")
    ax_y.set_ylim(-0.05, 1.15)
    ax_y.legend(loc="upper left", fontsize=7.5, ncol=4, frameon=True)

    tm_a = trace_aaaa_std["trace"]["t_mat"]
    tm_b = trace_aaab_std["trace"]["t_mat"]
    ax_t.plot(t_a, tm_a[:, 0], color=OI_BLUE, lw=1.1, label="AAAA T[A->A]")
    ax_t.plot(t_a, tm_a[:, 1], color=OI_SKY, lw=1.0, ls="--", label="AAAA T[A->B]")
    ax_t.plot(t_b, tm_b[:, 0], color=OI_ORANGE, lw=1.0, ls=":", label="AAAB T[A->A]")
    ax_t.plot(t_b, tm_b[:, 1], color=OI_VERMILION, lw=1.1, label="AAAB T[A->B]")
    ax_t.set_ylabel("Memory T[m,n]")
    ax_t.set_xlabel("Trial time (s, incl. ITI + ACQUISITION)")
    ax_t.set_ylim(-0.05, 1.15)
    ax_t.legend(loc="upper left", fontsize=7.5, ncol=4, frameon=True)

    fig.tight_layout()
    p2 = fig_dir / f"{fig_prefix}_v2_closed_loop.png"
    fig.savefig(p2, dpi=180, bbox_inches="tight")
    plt.close(fig)
    paths["V2"] = _rel_fig_path(p2)

    # V3: 10-seed 7-area GLO summary atlas
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.5))
    f_arm = receipt["arms"]["full"]
    f_conds = f_arm["conditions"]
    n_s = len(receipt["seeds"])

    # Panel A: y_hat dissociation at exact probe P4 onset
    ax = axes[0]
    xp = np.arange(2)
    w = 0.34
    vals_aaaa = [f_conds["AAAA_std"]["yhat_p4"]["A"]["mean"], f_conds["AAAA_std"]["yhat_p4"]["B"]["mean"]]
    errs_aaaa = [f_conds["AAAA_std"]["yhat_p4"]["A"]["se"], f_conds["AAAA_std"]["yhat_p4"]["B"]["se"]]
    vals_aaab = [f_conds["AAAB_std"]["yhat_p4"]["A"]["mean"], f_conds["AAAB_std"]["yhat_p4"]["B"]["mean"]]
    errs_aaab = [f_conds["AAAB_std"]["yhat_p4"]["A"]["se"], f_conds["AAAB_std"]["yhat_p4"]["B"]["se"]]
    ax.bar(xp - w / 2, vals_aaaa, w, yerr=errs_aaaa, capsize=3, color=OI_BLUE, label="AAAA_std")
    ax.bar(xp + w / 2, vals_aaab, w, yerr=errs_aaab, capsize=3, color=OI_VERMILION, label="AAAB_std")
    ax.set_xticks(xp)
    ax.set_xticklabels(["y_hat[A]", "y_hat[B]"])
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("Pre-onset prediction (mean ± SE)")
    ax.set_title("A. Context Prediction at P4", fontsize=10, fontweight="bold")
    ax.legend(loc="upper center", fontsize=8, ncol=2, frameon=True)

    # Panel B: LO vs GO across all 7 areas
    ax = axes[1]
    xa = np.arange(n_areas)
    wb = 0.36
    lo_m = [f_arm["contrasts"][a]["LO_mean"]["mean"] for a in areas]
    lo_e = [f_arm["contrasts"][a]["LO_mean"]["se"] for a in areas]
    go_m = [f_arm["contrasts"][a]["GO_mean"]["mean"] for a in areas]
    go_e = [f_arm["contrasts"][a]["GO_mean"]["se"] for a in areas]
    ax.axhline(0.0, color="#555555", lw=0.8)
    ax.bar(xa - wb / 2, lo_m, wb, yerr=lo_e, capsize=2.2, color=OI_SKY, label="LO_mean")
    ax.bar(xa + wb / 2, go_m, wb, yerr=go_e, capsize=2.2, color=OI_VERMILION, label="GO_mean")
    ax.set_xticks(xa)
    ax.set_xticklabels(areas, fontsize=8.0, fontweight="bold")
    b_top = max(max(m + e for m, e in zip(lo_m, lo_e)), max(m + e for m, e in zip(go_m, go_e)), 1.0)
    ax.set_ylim(top=max(3.8, 1.25 * b_top))
    ax.set_ylabel("Evoked contrast Δrate (Hz, mean ± SE)")
    ax.set_title(f"B. Hierarchy: LO vs GO (n = {n_s})", fontsize=10, fontweight="bold")
    ax.legend(loc="upper left", fontsize=8, frameon=True)

    # Panel C: Factorial ablations (V1 LO & PFC GO) with dynamic headroom
    ax = axes[2]
    arms_p = ["full", "no_std", "c0_no_ctx", "no_fb"]
    arm_lbls = ["Full", "NoSTD", "NoCtx", "NoFB"]
    xc = np.arange(len(arms_p))
    v1_lo = [receipt["arms"][k]["contrasts"]["V1"]["LO_mean"]["mean"] for k in arms_p]
    v1_lo_e = [receipt["arms"][k]["contrasts"]["V1"]["LO_mean"]["se"] for k in arms_p]
    pfc_go = [receipt["arms"][k]["contrasts"]["PFC"]["GO_mean"]["mean"] for k in arms_p]
    pfc_go_e = [receipt["arms"][k]["contrasts"]["PFC"]["GO_mean"]["se"] for k in arms_p]
    ax.axhline(0.0, color="#555555", lw=0.8)
    ax.bar(xc - wb / 2, v1_lo, wb, yerr=v1_lo_e, capsize=2.5, color=OI_SKY, label="V1 LO_mean")
    ax.bar(xc + wb / 2, pfc_go, wb, yerr=pfc_go_e, capsize=2.5, color=OI_VERMILION, label="PFC GO_mean")
    ax.set_xticks(xc)
    ax.set_xticklabels(arm_lbls)
    ax.set_ylabel("Evoked contrast Δrate (Hz, mean ± SE)")
    ax.set_title("C. Causal Ablations (LO vs GO)", fontsize=10, fontweight="bold")
    max_val_plus_se = max(
        max(m + e for m, e in zip(v1_lo, v1_lo_e)),
        max(m + e for m, e in zip(pfc_go, pfc_go_e)),
    )
    ax.set_ylim(top=max(4.35, 1.28 * max_val_plus_se))
    ax.legend(loc="upper left", fontsize=8, ncol=2, frameon=True)

    fig.suptitle(
        f"V3: Large R4 7-Area GLO Atlas (passed = {receipt['passed']}, mg = {mg_val:.2f}{e_lag_cap}, seeds = {receipt['seeds'][0]}..{receipt['seeds'][-1]})",
        fontsize=10.8,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p3 = fig_dir / f"{fig_prefix}_v3_atlas.png"
    fig.savefig(p3, dpi=180, bbox_inches="tight")
    plt.close(fig)
    paths["V3"] = _rel_fig_path(p3)
    return paths


def run_large_r4_qualification(
    *,
    seeds: list[int] | None = None,
    params: LiteR4Params = LARGE_R4_PARAMS,
    fig_dir: Path | None = None,
    out_json: Path | None = None,
    owner_authorized_large_r4: bool = False,
    max_workers: int = 8,
    fig_prefix: str = "large_r4",
    parent_commit: str = "bcc35f93",
    e_lag_steps: int = 0,
    schema_version: str = "v1",
) -> dict[str, Any]:
    """Execute the 10-seed Tier 3 Large R4 continuous non-reset GLO qualification."""
    if not owner_authorized_large_r4:
        raise PermissionError("Large R4 qualification requires owner_authorized_large_r4=True.")

    import jax
    import jaxfne

    cache_info = enable_xla_cache()
    t_start = time.perf_counter()
    use_seeds = validate_techtree_seeds(seeds if seeds is not None else LARGE_R4_DEV_SEEDS_10, tier="large")
    if len(use_seeds) < 10:
        raise ValueError(f"Large R4 qualification requires >=10 seeds, got {len(use_seeds)}.")

    net = build_adexeph_network("large")
    parity_alpha0 = verify_alpha0_bitwise_parity(net, seed=use_seeds[0], dt_ms=params.r3.r1.dt_ms, n_steps=200)
    parity_wscale1 = verify_mid_sstd_wscale1_parity(net, seed=use_seeds[0], dt_ms=params.r3.r1.dt_ms, n_steps=200)

    # Balanced per-(seed, arm) spawn dispatch (10*5 + 10 + 2 = 62 tasks)
    e_lag = int(e_lag_steps)
    dt005_seeds = use_seeds[:2]
    tasks: list[tuple[str, int, str, LiteR4Params, int]] = []
    for s in use_seeds:
        for arm_name in _ARM_KEYS:
            tasks.append(("arm", int(s), arm_name, params, e_lag))
        tasks.append(("nostim", int(s), "no_stim_full", params, e_lag))
    for s in dt005_seeds:
        tasks.append(("dt005", int(s), "dt005", params, e_lag))

    bundle_map: dict[int, dict[str, Any]] = {int(s): {"seed": int(s)} for s in use_seeds}
    dt005_map: dict[int, dict[str, Any]] = {}
    if max_workers > 1:
        ctx = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(max_workers=int(max_workers), mp_context=ctx) as ex:
            for kind, seed, arm_name, payload in ex.map(_run_large_r4_task, tasks):
                if kind == "dt005":
                    dt005_map[seed] = payload
                else:
                    bundle_map[seed][arm_name] = payload
    else:
        for task in tasks:
            kind, seed, arm_name, payload = _run_large_r4_task(task)
            if kind == "dt005":
                dt005_map[seed] = payload
            else:
                bundle_map[seed][arm_name] = payload

    bundles = [bundle_map[int(s)] for s in use_seeds]
    dt005_raw = [dt005_map[int(s)] for s in dt005_seeds]

    arms_summary = {k: _summarize_glo_arm(bundles, k, net.areas) for k in _ARM_KEYS}

    ns_recs = [b["no_stim_full"] for b in bundles]
    ns_drift_e = {a: _summary_stats([r["stationarity_drift_e_hz"][a] for r in ns_recs]) for a in net.areas}
    ns_drift_pv = {a: _summary_stats([r["stationarity_drift_pv_hz"][a] for r in ns_recs]) for a in net.areas}
    no_stim_summary = {
        "n_completed": int(sum(r["completed"] for r in ns_recs)),
        "success_rate": float(sum(r["completed"] for r in ns_recs) / len(ns_recs)),
        "n_psth_complete": int(sum(r["psth_complete"] for r in ns_recs)),
        "total_aborts": int(sum(r["n_aborted"] for r in ns_recs)),
        "active_err": _summary_stats([r["mean_active_error"] for r in ns_recs]),
        "max_cell_rate_hz": float(max(r["max_cell_rate_hz"] for r in ns_recs)),
        "min_x_syn": float(min(r["min_x_syn"] for r in ns_recs)),
        "max_x_syn": float(max(r["max_x_syn"] for r in ns_recs)),
        "min_yhat": float(min(r["min_yhat"] for r in ns_recs)),
        "max_yhat": float(max(r["max_yhat"] for r in ns_recs)),
        "all_finite": bool(all(r["all_finite"] for r in ns_recs)),
        "yhat_p4": {
            "A": _summary_stats([r["yhat_p4"][0] for r in ns_recs]),
            "B": _summary_stats([r["yhat_p4"][1] for r in ns_recs]),
        },
        "stationarity_drift_e_hz": ns_drift_e,
        "stationarity_drift_pv_hz": ns_drift_pv,
        "area_rates_hz": {
            a: {
                "E": _summary_stats([r["area_rates_hz"][a]["E"] for r in ns_recs]),
                "PV": _summary_stats([r["area_rates_hz"][a]["PV"] for r in ns_recs]),
            }
            for a in net.areas
        },
    }

    factorial = {
        "lo_v1_full_minus_nostd": _paired_diff_vec(bundles, "full", "no_std", _metric_lo_mean("V1")),
        "go_pfc_full_minus_c0": _paired_diff_vec(bundles, "full", "c0_no_ctx", _metric_go_mean("PFC")),
        "go_v4_full_minus_nofb": _paired_diff_vec(bundles, "full", "no_fb", _metric_go_mean("V4")),
        "go_pfc_full_minus_nofb": _paired_diff_vec(bundles, "full", "no_fb", _metric_go_mean("PFC")),
    }
    ephaptic_ablation = {
        "areas": {
            a: {
                "GO_mean_diff_hz": _paired_diff_vec(bundles, "full", "full_alpha000", _metric_go_mean(a)),
                "LO_mean_diff_hz": _paired_diff_vec(bundles, "full", "full_alpha000", _metric_lo_mean(a)),
            }
            for a in net.areas
        },
        "active_err_aaaa_dev": _paired_diff_vec(
            bundles, "full", "full_alpha000", lambda b, arm: b[arm]["AAAA_dev"]["mean_active_error"]
        ),
    }

    dt_lo_v1 = [
        0.5 * (
            (d["AAAB_std"]["ev_p4_hz"]["V1"] - d["AAAA_std"]["ev_p4_hz"]["V1"])
            + (d["AAAA_dev"]["ev_p4_hz"]["V1"] - d["AAAB_dev"]["ev_p4_hz"]["V1"])
        )
        for d in dt005_raw
    ]
    dt_go_pfc = [
        0.5 * (
            (d["AAAB_dev"]["ev_p4_hz"]["PFC"] - d["AAAA_std"]["ev_p4_hz"]["PFC"])
            + (d["AAAA_dev"]["ev_p4_hz"]["PFC"] - d["AAAB_std"]["ev_p4_hz"]["PFC"])
        )
        for d in dt005_raw
    ]
    dt_all_done = all(d[c]["completed"] for d in dt005_raw for c in GLO_COND_NAMES)
    dt_all_ab0 = sum(d[c]["n_aborted"] for d in dt005_raw for c in GLO_COND_NAMES) == 0
    dt_all_fin = all(d[c]["all_finite"] for d in dt005_raw for c in GLO_COND_NAMES)
    dt_max_r = max(d[c]["max_cell_rate_hz"] for d in dt005_raw for c in GLO_COND_NAMES)
    dt005_summary = {
        "seeds": dt005_seeds,
        "all_completed": bool(dt_all_done),
        "all_zero_aborts": bool(dt_all_ab0),
        "all_finite": bool(dt_all_fin),
        "max_cell_rate_hz": float(dt_max_r),
        "lo_mean_v1_hz": float(np.mean(dt_lo_v1)),
        "go_mean_pfc_hz": float(np.mean(dt_go_pfc)),
        "per_seed": dt005_raw,
    }

    rep_ref = bundles[0]["full"]["AAAA_dev"]
    rep_run = run_large_glo_trial(
        net,
        seed=use_seeds[0],
        hab_pattern="AAAA",
        probe_pattern="AAAB",
        alpha=0.02,
        stim_pA=params.stim_pA,
        u_dep=params.r3.u_dep,
        g_ctx_pA=params.g_ctx_pA,
        g_fb=params.g_fb,
        params=params,
        e_lag_steps=e_lag,
    )
    rel_diffs = {}
    for key in ("mean_active_error", "mean_e_rate_hz", "mean_pv_rate_hz", "v_pairwise_corr", "min_x_syn"):
        denom = max(1e-12, abs(float(rep_ref[key])))
        rel_diffs[key] = float(abs(float(rep_run[key]) - float(rep_ref[key])) / denom)
    max_rel = float(max(rel_diffs.values()))
    repeat_check = {
        "seed": int(use_seeds[0]),
        "arm": "full/AAAA_dev",
        "rel_diff": rel_diffs,
        "max_rel_diff": max_rel,
        "passed": bool(max_rel <= 0.01),
    }

    full_area_rates: dict[str, Any] = {}
    for a in net.areas:
        full_area_rates[a] = {
            "E": _summary_stats([
                np.mean([b["full"][c]["area_rates_hz"][a]["E"] for c in GLO_COND_NAMES]) for b in bundles
            ]),
            "PV": _summary_stats([
                np.mean([b["full"][c]["area_rates_hz"][a]["PV"] for c in GLO_COND_NAMES]) for b in bundles
            ]),
        }

    # Exact 10 gate keys LR4-G1..LR4-G6 (strictly unchanged thresholds from MR4-G1..MR4-G6)
    per_arm_aborts = {
        k: int(sum(arms_summary[k]["conditions"][c]["total_aborts"] for c in GLO_COND_NAMES))
        for k in _ARM_KEYS
    }
    per_arm_aborts["no_stim_full"] = int(no_stim_summary["total_aborts"])
    total_aborts = int(sum(per_arm_aborts.values()))
    all_psth_ok = (
        all(arms_summary[k]["conditions"][c]["n_psth_complete"] == len(use_seeds) for k in _ARM_KEYS for c in GLO_COND_NAMES)
        and no_stim_summary["n_psth_complete"] == len(use_seeds)
    )
    max_pre_p4_leak = max(
        max(arms_summary[k]["pre_p4_leak_aaaa_max_hz"], arms_summary[k]["pre_p4_leak_aaab_max_hz"])
        for k in _ARM_KEYS
    )
    g1 = bool(
        parity_alpha0["passed"]
        and parity_wscale1["passed"]
        and net.eph_cross_area_edges == 0
        and all_psth_ok
        and total_aborts == 0
        and max_pre_p4_leak == 0.0
    )

    all_fin = (
        all(arms_summary[k]["conditions"][c]["all_finite"] for k in _ARM_KEYS for c in GLO_COND_NAMES)
        and no_stim_summary["all_finite"]
    )
    max_cell_all = max(
        max(arms_summary[k]["conditions"][c]["max_cell_rate_hz"] for k in _ARM_KEYS for c in GLO_COND_NAMES),
        no_stim_summary["max_cell_rate_hz"],
    )
    x_ok = (
        all(
            arms_summary[k]["conditions"][c]["min_x_syn"] >= 0.45 and arms_summary[k]["conditions"][c]["max_x_syn"] <= 1.0
            for k in _ARM_KEYS
            for c in GLO_COND_NAMES
        )
        and no_stim_summary["min_x_syn"] >= 0.45
        and no_stim_summary["max_x_syn"] <= 1.0
    )
    yh_ok = (
        all(
            arms_summary[k]["conditions"][c]["min_yhat"] >= 0.0 and arms_summary[k]["conditions"][c]["max_yhat"] <= 1.0
            for k in _ARM_KEYS
            for c in GLO_COND_NAMES
        )
        and no_stim_summary["min_yhat"] >= 0.0
        and no_stim_summary["max_yhat"] <= 1.0
    )
    rates_ok = all(
        1.0 <= full_area_rates[a]["E"]["mean"] <= 25.0 and 2.0 <= full_area_rates[a]["PV"]["mean"] <= 50.0
        for a in net.areas
    )
    ns_stat_ok = all(abs(ns_drift_e[a]["mean"]) < 1.5 for a in net.areas)
    ns_yh_ok = max(no_stim_summary["yhat_p4"]["A"]["mean"], no_stim_summary["yhat_p4"]["B"]["mean"]) < 0.05
    g2 = bool(all_fin and max_cell_all < 80.0 and x_ok and yh_ok and rates_ok and ns_stat_ok and ns_yh_ok)

    g3 = bool(
        all(
            arms_summary["full"]["conditions"][c]["n_completed"] >= 9
            and arms_summary["full"]["conditions"][c]["active_err"]["mean"] < 0.50
            for c in GLO_COND_NAMES
        )
        and no_stim_summary["n_completed"] >= 9
        and no_stim_summary["active_err"]["mean"] < 0.50
    )

    f_arm = arms_summary["full"]
    g4a = bool(
        f_arm["yhat_A_aaaa_minus_aaab"]["mean"] > 0.30
        and f_arm["yhat_A_n_pos"] >= 8
        and f_arm["yhat_A_p_sf"] < 0.05
        and f_arm["yhat_B_aaab_minus_aaaa"]["mean"] > 0.30
        and f_arm["yhat_B_n_pos"] >= 8
        and f_arm["yhat_B_p_sf"] < 0.05
    )
    g4b = bool(
        f_arm["contrasts"]["V1"]["LO_mean"]["mean"] > 1.0
        and f_arm["contrasts"]["V1"]["LO_mean_p_sf"] < 0.05
        and factorial["lo_v1_full_minus_nostd"]["diff"]["mean"] > 0.5
        and factorial["lo_v1_full_minus_nostd"]["p_sf"] < 0.05
    )
    g4c = bool(
        f_arm["contrasts"]["PFC"]["GO_mean"]["mean"] > 1.0
        and f_arm["contrasts"]["PFC"]["GO_mean_p_sf"] < 0.05
        and f_arm["contrasts"]["PFC"]["GO_on_B"]["mean"] > 1.0
        and f_arm["contrasts"]["PFC"]["GO_on_B_p_sf"] < 0.05
        and factorial["go_pfc_full_minus_c0"]["diff"]["mean"] > 0.8
        and factorial["go_pfc_full_minus_c0"]["p_sf"] < 0.05
    )
    g4d = bool(
        f_arm["e_B_dev_minus_std"]["mean"] > 0.15
        and f_arm["e_B_p_sf"] < 0.05
        and f_arm["e_A_dev_minus_std"]["mean"] > 0.05
        and f_arm["e_A_p_sf"] < 0.05
    )
    g4 = bool(g4a and g4b and g4c and g4d)

    g5 = bool(
        dt_all_done
        and dt_all_ab0
        and dt_all_fin
        and dt_max_r < 80.0
        and dt005_summary["lo_mean_v1_hz"] > 0.0
        and dt005_summary["go_mean_pfc_hz"] > 0.0
        and repeat_check["passed"]
    )

    eb_un = np.array([b["full"]["AAAA_dev"]["e_p4_mean_unshifted"][1] - b["full"]["AAAB_std"]["e_p4_mean_unshifted"][1] for b in bundles])
    ea_un = np.array([b["full"]["AAAB_dev"]["e_p4_mean_unshifted"][0] - b["full"]["AAAA_std"]["e_p4_mean_unshifted"][0] for b in bundles])
    unshifted_e_p4_full = {
        "e_B_dev_minus_std": _summary_stats(eb_un.tolist()),
        "e_B_n_pos": int(np.sum(eb_un > 0.0)),
        "e_B_p_sf": float(_exact_sign_flip_p(eb_un)),
        "e_A_dev_minus_std": _summary_stats(ea_un.tolist()),
        "e_A_n_pos": int(np.sum(ea_un > 0.0)),
        "e_A_p_sf": float(_exact_sign_flip_p(ea_un)),
    }

    receipt: dict[str, Any] = {
        "schema": f"techtree_large_r4_glo_{schema_version}",
        "tier": "large",
        "rung": "R4_fixation_glo",
        "author": "HN",
        "mechanism": "frozen_lite_r4_sSTD_plus_hebbian_transition_memory_T_mg030" + (f"_elag{e_lag}" if e_lag > 0 else ""),
        "parent_commit": parent_commit,
        "areas": list(net.areas),
        "n_neurons": int(net.n_neurons),
        "eph_kernel_pairs": int(net.eph_kernel["src"].size),
        "eph_cross_area_edges": int(net.eph_cross_area_edges),
        "jaxfne_version": str(jaxfne.__version__),
        "jax_version": str(jax.__version__),
        "platform": str(jax.default_backend()),
        "xla_cache_enabled": bool(cache_info.get("enabled", False)),
        "empirical_omission_data_accessed": False,
        "seeds": [int(s) for s in use_seeds],
        "params": {
            "r1_motor_gain": float(params.r3.r1.motor_gain),
            "e_lag_steps": e_lag,
            "n_hab_seqs": params.n_hab_seqs,
            "seq_start_step": params.seq_start_step,
            "soa_steps": params.soa_steps,
            "stim_dur_steps": params.stim_dur_steps,
            "seq_period_steps": params.seq_period_steps,
            "probe_p4_step": params.probe_p4_step,
            "evoked_window_steps": params.evoked_window_steps,
            "active_duration_s": params.active_duration_s,
            "max_total_s": params.max_total_s,
            "stim_pA": params.stim_pA,
            "tau_r_ctx_s": params.tau_r_ctx_s,
            "r_ctx_base_hz": params.r_ctx_base_hz,
            "y_norm_hz": params.y_norm_hz,
            "env_decay": params.env_decay,
            "onset_gain": params.onset_gain,
            "onset_lag_steps": params.onset_lag_steps,
            "tau_rep_s": params.tau_rep_s,
            "th_rep": params.th_rep,
            "th_width": params.th_width,
            "eta_T": params.eta_T,
            "tau_T_s": params.tau_T_s,
            "g_ctx_pA": params.g_ctx_pA,
            "g_fb": params.g_fb,
            "u_dep": params.r3.u_dep,
            "x_min": params.r3.x_min,
        },
        "parity_g1": {"alpha0": parity_alpha0, "sstd_wscale1": parity_wscale1},
        "per_arm_aborts": per_arm_aborts,
        "total_aborts": int(total_aborts),
        "all_psth_complete": bool(all_psth_ok),
        "max_pre_p4_leak_hz": float(max_pre_p4_leak),
        "arms": arms_summary,
        "unshifted_e_p4_full": unshifted_e_p4_full,
        "no_stim_full": no_stim_summary,
        "full_area_rates_hz": full_area_rates,
        "factorial": factorial,
        "ephaptic_ablation_g5": ephaptic_ablation,
        "dt_005_check": dt005_summary,
        "repeat_run_check": repeat_check,
        "all_finite": bool(all_fin),
        "gates": {
            "LR4-G1_parity_psth_aborts_and_zero_leak": g1,
            "LR4-G2_admissibility_bounds_and_stationarity": g2,
            "LR4-G3_continuous_16s_fixation": g3,
            "LR4-G4_glo_dissociation_and_necessity": g4,
            "LR4-G4a_context_yhat_dissociation": g4a,
            "LR4-G4b_local_oddball_and_sstd": g4b,
            "LR4-G4c_global_oddball_and_ctx": g4c,
            "LR4-G4d_surprise_current_dissociation": g4d,
            "LR4-G5_ephaptic_dt_and_determinism": g5,
            "LR4-G6_visualizations_generated": False,
        },
        "visualization": {},
        "passed": False,
        "elapsed_s": float(time.perf_counter() - t_start),
    }

    # Receipt-before-plot persistence
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    if fig_dir is not None:
        spont = run_spontaneous_1s(net, seed=use_seeds[0], alpha=0.02, params=params.r3.r1)
        tr_as = run_large_glo_trial(
            net,
            seed=use_seeds[0],
            hab_pattern="AAAA",
            probe_pattern="AAAA",
            stim_pA=params.stim_pA,
            u_dep=params.r3.u_dep,
            g_ctx_pA=params.g_ctx_pA,
            g_fb=params.g_fb,
            params=params,
            record_trace=True,
            e_lag_steps=e_lag,
        )
        tr_bs = run_large_glo_trial(
            net,
            seed=use_seeds[0],
            hab_pattern="AAAB",
            probe_pattern="AAAB",
            stim_pA=params.stim_pA,
            u_dep=params.r3.u_dep,
            g_ctx_pA=params.g_ctx_pA,
            g_fb=params.g_fb,
            params=params,
            record_trace=True,
            e_lag_steps=e_lag,
        )
        # Set LR4-G6 and passed BEFORE rendering V3 so suptitle matches sealed verdict
        receipt["gates"]["LR4-G6_visualizations_generated"] = True
        receipt["passed"] = bool(all(receipt["gates"].values()))
        vpaths = generate_large_r4_v0_to_v3_figures(
            net, params, fig_dir, receipt, spont, tr_as, tr_bs, fig_prefix=fig_prefix
        )
        receipt["visualization"] = vpaths
        if len(vpaths) != 4:
            receipt["gates"]["LR4-G6_visualizations_generated"] = False

    receipt["passed"] = bool(all(receipt["gates"].values()))
    receipt["elapsed_s"] = float(time.perf_counter() - t_start)
    if out_json is not None:
        out_json.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt
