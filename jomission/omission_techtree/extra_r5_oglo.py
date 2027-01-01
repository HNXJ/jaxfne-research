"""Tier 4 Extra (10-area V1->V2->V4->MT->TEO->TE->LIP->7A->FEF->PFC, N=450) Rung 5: Continuous Non-Reset Omission GLO.

Additive module preserving Lite R1-R8, Mid R1-R8, Large R1-R8, and Extra R1-R4 verbatim.
Inherits ``EXTRA_R4_V4_PARAMS`` (``kp_sens_pA=320.0``, ``motor_gain=0.20``, ``acq_margin_s=14.0``,
``max_total_s=30.6 s``) and provides ``run_extra_oglo_trial`` as an exact bitwise replica of
``lite_r5_oglo.run_adexeph_oglo_trial`` except that ``max_total_s`` honors
``p4.max_total_s - p4.active_duration_s`` (avoiding the hardcoded ``+ 7.0 s`` timeout in
``lite_r5_oglo.py:192``) and records an optional non-gating R2-lag-aligned ``ev_r4_lag_hz``
companion diagnostic.

Cross-path parity (``ER5-G1``) checks ``run_extra_oglo_trial(..., g_om_pA=0.0)`` against
``large_r4_glo.run_large_glo_trial(..., e_lag_steps=0)`` so both honor ``p4.max_total_s=30.6 s``.
All ``ER5-G1..ER5-G6`` thresholds match ``Lite/Mid/Large R5`` verbatim with zero relaxation.

Author: HN
"""
from __future__ import annotations

import concurrent.futures
import json
import math
import multiprocessing
import os
import re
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
)
from jomission.omission_techtree.extra_r3_lthab import (
    EXTRA_R3_AREA_COLORS,
    EXTRA_R3_AREA_LAG_STEPS,
)
from jomission.omission_techtree.extra_r4_glo import EXTRA_R4_V4_PARAMS
from jomission.omission_techtree.large_r4_glo import run_large_glo_trial
from jomission.omission_techtree.lite_r1_fixation import (
    OI_BLUE,
    OI_GREEN,
    OI_ORANGE,
    OI_SKY,
    OI_VERMILION,
    _mean_pairwise_corr,
    _start_pos_from_seed,
    _summary_stats,
    run_spontaneous_1s,
)
from jomission.omission_techtree.lite_r4_glo import _get_cached_stepper, _rel_fig_path
from jomission.omission_techtree.lite_r5_oglo import (
    DT005_COND_NAMES,
    OGLO_COND_NAMES,
    OGLO_CONDITIONS,
    LiteR5Params,
    _paired_contrast,
    build_oglo_schedule,
)

# Frozen Extra R5 v1 configuration (selected from [17135..17138] diagnostics; zero new equations, zero relaxed gates).
EXTRA_R5_DEV_SEEDS_20: list[int] = list(range(17391, 17411))
EXTRA_R5_OM_WIN_OFFSET_STEPS: int = int(EXTRA_R3_AREA_LAG_STEPS["PFC"])  # 4 -> [809, 817) = [+80, +240) ms
EXTRA_R5_OM_LAG_STEPS: int = 2  # 40 ms conduction scaling (Mid 0 -> Large 1 -> Extra 2)
EXTRA_R5_KAPPA_OSC: float = 0.85
EXTRA_R5_PARAMS: LiteR5Params = LiteR5Params(
    r4=EXTRA_R4_V4_PARAMS,
    om_win_offset_steps=EXTRA_R5_OM_WIN_OFFSET_STEPS,
    om_lag_steps=EXTRA_R5_OM_LAG_STEPS,
    kappa_osc=EXTRA_R5_KAPPA_OSC,
)
# Extra R5 v2 single-delta successor (additive; v1 preserved verbatim above).
EXTRA_R5_V2_DEV_SEEDS_20: list[int] = list(range(17411, 17431))
EXTRA_R5_V2_W_CONC_THR: float = 0.10
EXTRA_R5_V2_PARAMS: LiteR5Params = LiteR5Params(
    r4=EXTRA_R4_V4_PARAMS,
    om_win_offset_steps=EXTRA_R5_OM_WIN_OFFSET_STEPS,
    om_lag_steps=EXTRA_R5_OM_LAG_STEPS,
    kappa_osc=EXTRA_R5_KAPPA_OSC,
    w_conc_thr=EXTRA_R5_V2_W_CONC_THR,
)
_AREA_BOUNDARIES: tuple[int, ...] = tuple(45 * i for i in range(1, 10))
_AREA_YTICKS: list[int] = [45 * i + 22 for i in range(10)]


def run_extra_oglo_trial(
    net: AdexEphNetwork,
    *,
    seed: int,
    hab_pattern: str = "AAAA",
    probe_pattern: str = "AAA_",
    jitter: bool = False,
    alpha: float = 0.02,
    stim_pA: float = 220.0,
    u_dep: float = 1.20,
    g_ctx_pA: float = 640.0,
    g_fb: float = 0.25,
    g_om_pA: float = 400.0,
    params: LiteR5Params = EXTRA_R5_PARAMS,
    dt_ms_override: float | None = None,
    record_trace: bool = False,
    active_duration_override_s: float | None = None,
    ev_area_lag_steps: dict[str, int] | None = None,
    om_area_lag_steps: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Exact bitwise replica of ``run_adexeph_oglo_trial`` honoring ``p4.max_total_s``.

    When ``params.r4`` is ``LiteR4Params()``, ``p4.max_total_s - p4.active_duration_s == 7.0``
    and results match ``run_adexeph_oglo_trial`` bit-for-bit. When ``params.r4`` is
    ``EXTRA_R4_V4_PARAMS``, ``max_total_s`` becomes ``30.6 s`` (``+14.0 s`` acquisition margin).
    ``ev_area_lag_steps`` records a non-gating lag-aligned ``ev_r4_lag_hz`` companion dict
    without altering ``ev_r4_hz`` or any simulation state. ``om_area_lag_steps`` reads
    ``om_hz[area]`` at ``[p4_step + lag, p4_step + lag + om_win_len_steps)`` while preserving
    ``om_hz_uniform_807_815`` and ``p_temp_uniform_807_815`` for transparency.
    """
    import jax.numpy as jnp

    p4 = params.r4
    r3 = p4.r3
    r1 = r3.r1
    dt_ctrl = r1.dt_ctrl_s
    dt_ms = float(dt_ms_override if dt_ms_override is not None else r1.dt_ms)
    substeps = int(round((dt_ctrl * 1000.0) / dt_ms))
    ext_lam = (r1.bg_rate_hz * 1e-3) * dt_ms
    alpha_filt = math.exp(-dt_ctrl / r1.tau_readout_s)
    alpha_fast = math.exp(-dt_ctrl / r3.tau_fast_s)
    alpha_rec = math.exp(-dt_ctrl / r3.tau_rec_s)
    a_rctx = math.exp(-dt_ctrl / p4.tau_r_ctx_s)
    a_rep = math.exp(-dt_ctrl / p4.tau_rep_s)
    a_T = math.exp(-dt_ctrl / p4.tau_T_s)

    t_osc = np.asarray(params.osc_periods_s, dtype=np.float64)
    n_osc = int(t_osc.size)
    gamma_osc = 1.0 / (params.damping_cycles * t_osc)
    rot_osc = np.exp((-gamma_osc + 1j * (2.0 * math.pi / t_osc)) * dt_ctrl)

    active_dur_s = float(active_duration_override_s if active_duration_override_s is not None else p4.active_duration_s)
    n_active = int(round(active_dur_s / dt_ctrl))
    acq_margin_s = float(p4.max_total_s - p4.active_duration_s)
    max_total_s = active_dur_s + acq_margin_s

    cfg = FixationBoatConfig(
        dt_s=dt_ctrl,
        beta=0.5,
        bound=10.0,
        acq_radius=1.0,
        iti_ms=r1.iti_ms,
        active_duration_s=active_dur_s,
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
    onset_buf = [np.zeros(2, dtype=np.float64) for _ in range(p4.onset_lag_steps)]
    T_mat = np.zeros((2, 2), dtype=np.float64)
    e_prev = np.zeros(2, dtype=np.float64)

    z_osc = np.zeros(n_osc, dtype=np.complex128)
    w_osc = np.full(n_osc, 1.0 / n_osc, dtype=np.float64)
    ptemp_buf = [0.0 for _ in range(int(params.om_lag_steps))]
    y_tgt_prev = np.zeros(2, dtype=np.float64)
    y_any_prev = 0.0

    sched = build_oglo_schedule(params, hab_pattern, probe_pattern, jitter=jitter) if stim_pA != 0.0 else {}
    max_ctrl_steps = int(round(max_total_s / dt_ctrl))

    active_rates_e = np.full((n_active, len(net.areas)), np.nan, dtype=np.float64)
    active_rates_pv = np.full((n_active, len(net.areas)), np.nan, dtype=np.float64)
    pfcs_a_tr = np.full(n_active, np.nan, dtype=np.float64)
    pfcs_b_tr = np.full(n_active, np.nan, dtype=np.float64)
    active_seen = np.zeros(n_active, dtype=bool)
    yhat_trace = np.full((n_active, 2), np.nan, dtype=np.float64)
    e_trace = np.full((n_active, 2), np.nan, dtype=np.float64)
    ptemp_trace = np.full(n_active, np.nan, dtype=np.float64)
    eom_trace = np.full((n_active, 2), np.nan, dtype=np.float64)
    eom_drv_trace = np.full((n_active, 2), np.nan, dtype=np.float64)

    total_spikes = np.zeros(net.n_neurons, dtype=np.float64)
    v_samples: list[np.ndarray] = []
    traj_r: list[float] = []
    traj_ptemp: list[float] = []
    traj_eom: list[list[float]] = []
    traj_yhat: list[list[float]] = []
    active_r: list[float] = []
    x_min_seen = 1.0
    x_max_seen = 1.0
    yhat_min_seen = 0.0
    yhat_max_seen = 0.0
    ptemp_min_seen = 0.0
    ptemp_max_seen = 0.0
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

        phi = np.clip((c_rep - p4.th_rep) / p4.th_width, 0.0, 1.0)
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

        r_temp = float(np.sum(w_osc * np.maximum(0.0, np.real(z_osc))))
        if params.w_conc_thr > 0.0:
            w_conc = float(np.max(w_osc)) - (1.0 / n_osc)
            c_ent = float(np.clip((w_conc - params.w_conc_thr) / params.w_conc_width, 0.0, 1.0))
        else:
            c_ent = 1.0
        p_temp = c_ent * float(np.clip((r_temp - params.th_temp) / params.th_temp_width, 0.0, 1.0))
        ptemp_min_seen = min(ptemp_min_seen, p_temp)
        ptemp_max_seen = max(ptemp_max_seen, p_temp)
        if params.om_lag_steps > 0:
            p_temp_om = float(ptemp_buf.pop(0))
            ptemp_buf.append(p_temp)
        else:
            p_temp_om = p_temp
        if params.veto_gain > 0.0:
            s_veto = float(np.clip(1.0 - params.veto_gain * max(y_any_prev, float(y_env[0] + y_env[1])), 0.0, 1.0))
        else:
            s_veto = 1.0 - y_any_prev
        e_om = p_temp_om * s_veto * np.maximum(0.0, y_hat - y_tgt_prev)
        if params.e_om_thr > 0.0:
            e_om_drive = np.clip((e_om - params.e_om_thr) / (1.0 - params.e_om_thr), 0.0, 1.0)
        else:
            e_om_drive = e_om

        if g_om_pA != 0.0:
            if e_om_drive[0] > 0.0:
                i_ext[pfc_s_a] += np.float32(g_om_pA * e_om_drive[0])
            if e_om_drive[1] > 0.0:
                i_ext[pfc_s_b] += np.float32(g_om_pA * e_om_drive[1])

        if cur_state == TrialState.ACTIVE and 0 <= cur_active < n_active:
            yhat_trace[cur_active] = y_hat
            e_trace[cur_active] = e_prev
            ptemp_trace[cur_active] = p_temp
            eom_trace[cur_active] = e_om
            eom_drv_trace[cur_active] = e_om_drive

        state, sp_j = step_fn(state, jnp.asarray(i_ext, dtype=jnp.float32), jnp.asarray(w_scale, dtype=jnp.float32))
        sp = np.asarray(sp_j, dtype=np.float64)
        v_end = np.asarray(state["V_mV"], dtype=np.float64)
        if not (
            np.all(np.isfinite(sp))
            and np.all(np.isfinite(v_end))
            and np.all(np.isfinite(x_syn))
            and np.all(np.isfinite(T_mat))
            and np.all(np.isfinite(z_osc))
            and np.all(np.isfinite(w_osc))
        ):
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
        y_obs = np.maximum(0.0, r_pfc_f - p4.r_ctx_base_hz)
        y_tgt = np.clip(y_obs / p4.y_norm_hz, 0.0, 1.0)
        y_any = float(np.clip(y_tgt[0] + y_tgt[1], 0.0, 1.0))
        e_prev = np.maximum(0.0, y_tgt - y_hat)
        if g_ctx_pA != 0.0:
            T_mat = np.clip(a_T * T_mat + p4.eta_T * dt_ctrl * np.outer(phi, y_tgt), 0.0, 1.0)
        onset = p4.onset_gain * np.maximum(0.0, y_tgt - y_env)
        onset_sum = float(onset[0] + onset[1])
        onset_delayed = onset_buf.pop(0)
        onset_buf.append(onset)
        c_rep = a_rep * c_rep + onset_delayed
        y_env = np.maximum(p4.env_decay * y_env, y_tgt)

        re_pos = np.maximum(0.0, np.real(z_osc))
        if onset_sum > 0.0:
            w_osc = w_osc + params.eta_osc * dt_ctrl * onset_sum * re_pos
            s_w = float(np.sum(w_osc))
            if s_w > 1e-12:
                w_osc = w_osc / s_w
        z_osc = rot_osc * z_osc + params.kappa_osc * onset_sum

        y_tgt_prev = y_tgt.copy()
        y_any_prev = y_any

        if cur_state == TrialState.ACTIVE and 0 <= cur_active < n_active:
            active_seen[cur_active] = True
            for ai in range(len(net.areas)):
                active_rates_e[cur_active, ai] = float(np.sum(sp_counts[area_e_masks[ai]])) / (n_e_per_area[ai] * dt_ctrl)
                active_rates_pv[cur_active, ai] = float(np.sum(sp_counts[area_pv_masks[ai]])) / (n_pv_per_area[ai] * dt_ctrl)
            pfcs_a_tr[cur_active] = float(np.sum(sp_counts[pfc_s_a])) / (6.0 * dt_ctrl)
            pfcs_b_tr[cur_active] = float(np.sum(sp_counts[pfc_s_b])) / (6.0 * dt_ctrl)

        if record_trace:
            traj_ptemp.append(float(p_temp))
            traj_eom.append([float(e_om[0]), float(e_om[1])])
            traj_yhat.append([float(y_hat[0]), float(y_hat[1])])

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
    p4_step = p4.probe_p4_step
    r4_end = p4_step + p4.evoked_window_steps
    om_s = params.om_win_start
    om_e = params.om_win_end
    pre_start = p4_step - p4.pre_p4_steps

    def _safe_mean(arr: np.ndarray) -> float:
        return float(np.mean(arr)) if arr.size > 0 and np.all(np.isfinite(arr)) else float("nan")

    def _safe_max(arr: np.ndarray) -> float:
        return float(np.max(arr)) if arr.size > 0 and np.all(np.isfinite(arr)) else float("nan")

    e_om_slice = eom_trace[om_s:om_e]
    e_om_drv_slice = eom_drv_trace[om_s:om_e]
    pfcs_a_om = _safe_mean(pfcs_a_tr[om_s:om_e])
    pfcs_b_om = _safe_mean(pfcs_b_tr[om_s:om_e])

    ev_r4_hz = {a: _safe_mean(active_rates_e[p4_step:r4_end, ai]) for ai, a in enumerate(net.areas)}
    if ev_area_lag_steps is not None:
        ev_r4_lag_hz: dict[str, float] = {}
        for ai, a in enumerate(net.areas):
            lag = int(ev_area_lag_steps.get(a, 0))
            if lag < 0 or p4_step + lag + p4.evoked_window_steps > n_active:
                raise ValueError(
                    f"Invalid ev_area_lag_steps[{a!r}]={lag}: "
                    f"requires 0 <= lag and {p4_step + lag + p4.evoked_window_steps} <= {n_active}."
                )
            ev_r4_lag_hz[a] = _safe_mean(active_rates_e[p4_step + lag : r4_end + lag, ai])
    else:
        ev_r4_lag_hz = dict(ev_r4_hz)

    unsh_s = p4_step + 2
    unsh_e = unsh_s + params.om_win_len_steps
    om_hz_uniform_807_815 = {a: _safe_mean(active_rates_e[unsh_s:unsh_e, ai]) for ai, a in enumerate(net.areas)}
    if om_area_lag_steps is not None:
        om_hz: dict[str, float] = {}
        for ai, a in enumerate(net.areas):
            lag = int(om_area_lag_steps.get(a, 0))
            if lag < 0 or p4_step + lag + params.om_win_len_steps > n_active:
                raise ValueError(
                    f"Invalid om_area_lag_steps[{a!r}]={lag}: "
                    f"requires 0 <= lag and {p4_step + lag + params.om_win_len_steps} <= {n_active}."
                )
            om_hz[a] = _safe_mean(active_rates_e[p4_step + lag : p4_step + lag + params.om_win_len_steps, ai])
    else:
        om_hz = {a: _safe_mean(active_rates_e[om_s:om_e, ai]) for ai, a in enumerate(net.areas)}

    res: dict[str, Any] = {
        "seed": int(seed),
        "hab_pattern": hab_pattern,
        "probe_pattern": probe_pattern,
        "jitter": bool(jitter),
        "alpha": float(alpha),
        "stim_pA": float(stim_pA),
        "u_dep": float(u_dep),
        "g_ctx_pA": float(g_ctx_pA),
        "g_fb": float(g_fb),
        "g_om_pA": float(g_om_pA),
        "dt_ms": dt_ms,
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
        "min_ptemp": float(ptemp_min_seen),
        "max_ptemp": float(ptemp_max_seen),
        "all_finite": bool(all_finite),
        "om_hz": om_hz,
        "om_hz_uniform_807_815": om_hz_uniform_807_815,
        "ev_r4_hz": ev_r4_hz,
        "ev_r4_lag_hz": ev_r4_lag_hz,
        "pre_p4_hz": {a: _safe_mean(active_rates_e[pre_start:p4_step, ai]) for ai, a in enumerate(net.areas)},
        "pfcs_a_om_hz": pfcs_a_om,
        "pfcs_b_om_hz": pfcs_b_om,
        "id_bias_om_hz": float(pfcs_a_om - pfcs_b_om),
        "p_temp_om_mean": _safe_mean(ptemp_trace[om_s:om_e]),
        "p_temp_uniform_807_815": _safe_mean(ptemp_trace[unsh_s:unsh_e]),
        "e_om_mean": [_safe_mean(e_om_slice[:, 0]), _safe_mean(e_om_slice[:, 1])],
        "e_om_peak": [_safe_max(e_om_slice[:, 0]), _safe_max(e_om_slice[:, 1])],
        "i_om_realized_mean_pA": [float(g_om_pA * _safe_mean(e_om_drv_slice[:, 0])), float(g_om_pA * _safe_mean(e_om_drv_slice[:, 1]))],
        "i_om_realized_peak_pA": [float(g_om_pA * _safe_max(e_om_drv_slice[:, 0])), float(g_om_pA * _safe_max(e_om_drv_slice[:, 1]))],
        "w_osc_final": [float(x) for x in w_osc],
        "T_final": [[float(T_mat[0, 0]), float(T_mat[0, 1])], [float(T_mat[1, 0]), float(T_mat[1, 1])]],
        "yhat_p4": [
            float(yhat_trace[p4_step, 0]) if p4_step < n_active else float("nan"),
            float(yhat_trace[p4_step, 1]) if p4_step < n_active else float("nan"),
        ],
        "e_p4_mean": [_safe_mean(e_trace[p4_step:r4_end, 0]), _safe_mean(e_trace[p4_step:r4_end, 1])],
    }
    if stim_pA == 0.0 and n_active >= p4.late_base_end_step:
        e_slice = active_rates_e[p4.early_base_start_step:p4.early_base_end_step]
        l_slice = active_rates_e[p4.late_base_start_step:p4.late_base_end_step]
        pv_e = active_rates_pv[p4.early_base_start_step:p4.early_base_end_step]
        pv_l = active_rates_pv[p4.late_base_start_step:p4.late_base_end_step]
        res["stationarity_drift_e_hz"] = {a: _safe_mean(l_slice[:, ai]) - _safe_mean(e_slice[:, ai]) for ai, a in enumerate(net.areas)}
        res["stationarity_drift_pv_hz"] = {a: _safe_mean(pv_l[:, ai]) - _safe_mean(pv_e[:, ai]) for ai, a in enumerate(net.areas)}
    if record_trace:
        res["trace"] = {
            "r": np.asarray(traj_r, dtype=np.float64),
            "p_temp": np.asarray(traj_ptemp, dtype=np.float64),
            "e_om": np.asarray(traj_eom, dtype=np.float64),
            "yhat": np.asarray(traj_yhat, dtype=np.float64),
        }
    return res


def _verify_extra_r4_cross_path_parity(net: AdexEphNetwork, seed: int, params: LiteR5Params) -> dict[str, Any]:
    """Cross-path parity: run_extra_oglo_trial(g_om_pA=0.0) == run_large_glo_trial(e_lag_steps=0)."""
    p4 = params.r4
    r4_ref = run_large_glo_trial(
        net,
        seed=seed,
        hab_pattern="AAAA",
        probe_pattern="AAAA",
        alpha=0.02,
        stim_pA=0.0,
        u_dep=p4.r3.u_dep,
        g_ctx_pA=p4.g_ctx_pA,
        g_fb=p4.g_fb,
        params=p4,
        e_lag_steps=0,
    )
    r5_zero = run_extra_oglo_trial(
        net,
        seed=seed,
        hab_pattern="AAAA",
        probe_pattern="AAAA",
        jitter=False,
        alpha=0.02,
        stim_pA=0.0,
        u_dep=p4.r3.u_dep,
        g_ctx_pA=p4.g_ctx_pA,
        g_fb=p4.g_fb,
        g_om_pA=0.0,
        params=params,
    )
    r4_st = run_large_glo_trial(
        net,
        seed=seed,
        hab_pattern="AAAA",
        probe_pattern="AAAA",
        alpha=0.02,
        stim_pA=p4.stim_pA,
        u_dep=p4.r3.u_dep,
        g_ctx_pA=p4.g_ctx_pA,
        g_fb=p4.g_fb,
        params=p4,
        e_lag_steps=0,
    )
    r5_st = run_extra_oglo_trial(
        net,
        seed=seed,
        hab_pattern="AAAA",
        probe_pattern="AAAA",
        jitter=False,
        alpha=0.02,
        stim_pA=p4.stim_pA,
        u_dep=p4.r3.u_dep,
        g_ctx_pA=p4.g_ctx_pA,
        g_fb=p4.g_fb,
        g_om_pA=0.0,
        params=params,
    )
    max_rate_diff = max(
        abs(r4_ref["mean_e_rate_hz"] - r5_zero["mean_e_rate_hz"]),
        abs(r4_st["mean_e_rate_hz"] - r5_st["mean_e_rate_hz"]),
        abs(r4_st["mean_pv_rate_hz"] - r5_st["mean_pv_rate_hz"]),
    )
    max_v_corr_diff = max(
        abs(r4_ref["v_pairwise_corr"] - r5_zero["v_pairwise_corr"]),
        abs(r4_st["v_pairwise_corr"] - r5_st["v_pairwise_corr"]),
    )
    max_yhat_diff = float(np.max(np.abs(np.asarray(r4_st["yhat_p4"]) - np.asarray(r5_st["yhat_p4"]))))
    max_t_diff = float(np.max(np.abs(np.asarray(r4_st["T_final"]) - np.asarray(r5_st["T_final"]))))
    max_e_diff = float(np.max(np.abs(np.asarray(r4_st["e_p4_mean"]) - np.asarray(r5_st["e_p4_mean"]))))
    passed = bool(
        max_rate_diff == 0.0
        and max_v_corr_diff == 0.0
        and max_yhat_diff == 0.0
        and max_t_diff == 0.0
        and max_e_diff == 0.0
    )
    return {
        "seed": int(seed),
        "max_rate_diff_hz": float(max_rate_diff),
        "max_v_corr_diff": float(max_v_corr_diff),
        "max_yhat_diff": max_yhat_diff,
        "max_t_mat_diff": max_t_diff,
        "max_e_prev_diff": max_e_diff,
        "passed": passed,
    }


def _run_extra_r5_task(
    task: tuple[str, int, tuple[str, ...], LiteR5Params],
) -> tuple[str, int, dict[str, Any]]:
    """Balanced spawn worker executing a chunk of conditions for one seed at dt=0.1 or dt=0.05 ms."""
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    enable_xla_cache()

    kind, seed, cnames, params = task
    net = build_adexeph_network("extra")
    cond_map = {c[0]: c for c in OGLO_CONDITIONS}
    dt_override = 0.05 if kind == "dt005" else None

    out: dict[str, Any] = {}
    for cname in cnames:
        _, hab, prb, jit, stim_on, alpha, g_ctx, g_fb, _g_om = cond_map[cname]
        out[cname] = run_extra_oglo_trial(
            net,
            seed=seed,
            hab_pattern=hab,
            probe_pattern=prb,
            jitter=jit,
            alpha=alpha,
            stim_pA=params.r4.stim_pA if stim_on else 0.0,
            u_dep=params.r4.r3.u_dep,
            g_ctx_pA=g_ctx,
            g_fb=g_fb,
            g_om_pA=params.g_om_pA,
            params=params,
            dt_ms_override=dt_override,
            ev_area_lag_steps=EXTRA_R3_AREA_LAG_STEPS,
            om_area_lag_steps=EXTRA_R3_AREA_LAG_STEPS,
        )
    return kind, int(seed), out


def generate_extra_r5_v0_to_v3_figures(
    net: AdexEphNetwork,
    params: LiteR5Params,
    fig_dir: Path,
    receipt: dict[str, Any],
    spont: dict[str, Any],
    tr_ao: dict[str, Any],
    tr_bo: dict[str, Any],
    tr_jit: dict[str, Any],
    tr_ns: dict[str, Any],
    *,
    fig_prefix: str = "extra_r5",
) -> dict[str, str]:
    """Generate 10-area Extra R5 V0-V3 Okabe-Ito/Tol figures (Tol wine #882255 for TE)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}
    areas = list(net.areas)
    n_areas = len(areas)
    rep_seed = int(receipt["seeds"][0])
    n_seeds = len(receipt["seeds"])
    r1 = params.r4.r3.r1
    m_ver = re.search(r"_(v\d+)$", fig_prefix)
    ver_tag = f" {m_ver.group(1)}" if m_ver else ""

    # V0: 10-area architecture & damped resonator bank schematic + ephaptic kernel
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(17.2, 4.9), gridspec_kw={"width_ratios": [2.10, 1.0]})
    area_x = [0.40 + i * 1.12 for i in range(n_areas)]
    x_right = area_x[-1] + 1.55
    ax0.set_xlim(-0.92, x_right)
    ax0.set_ylim(-0.68, 3.85)
    ax0.axis("off")
    ax0.set_title(
        f"V0: Extra R5{ver_tag} AdexEph + sSTD + Hebbian T + Resonator Bank (N = {net.n_neurons}, {n_areas} areas)",
        fontsize=10.3,
        fontweight="bold",
    )
    layer_y = {"D": 0.45, "M": 1.45, "S": 2.45}
    for ai, aname in enumerate(areas):
        col = EXTRA_R3_AREA_COLORS[aname]
        ax0.text(area_x[ai], 3.05, aname, ha="center", va="center", fontsize=8.8, fontweight="bold", color=col)
        for lname, ly in layer_y.items():
            fc = "#e8f1f8" if lname != "S" else "#f4f7fb"
            rect = plt.Rectangle((area_x[ai] - 0.35, ly - 0.27), 0.70, 0.54, facecolor=fc, edgecolor=col, lw=1.15)
            ax0.add_patch(rect)
            ax0.text(area_x[ai], ly, f"{lname}\n12E / 3PV", ha="center", va="center", fontsize=5.7)
        ax0.annotate("", xy=(area_x[ai], layer_y["S"] - 0.27), xytext=(area_x[ai], layer_y["M"] + 0.27),
                     arrowprops=dict(arrowstyle="->", color=OI_BLUE, lw=1.0))
        ax0.annotate("", xy=(area_x[ai] + 0.14, layer_y["D"] + 0.27), xytext=(area_x[ai] + 0.14, layer_y["S"] - 0.27),
                     arrowprops=dict(arrowstyle="->", color=OI_BLUE, lw=1.0))
    for ai in range(n_areas - 1):
        ax0.annotate("", xy=(area_x[ai + 1] - 0.35, layer_y["M"]), xytext=(area_x[ai] + 0.35, layer_y["S"]),
                     arrowprops=dict(arrowstyle="->", color=OI_GREEN, lw=1.2))
        ax0.annotate("", xy=(area_x[ai] + 0.35, layer_y["D"]), xytext=(area_x[ai + 1] - 0.35, layer_y["D"]),
                     arrowprops=dict(arrowstyle="->", color=OI_ORANGE, lw=0.95, ls="--"))
    ax0.annotate(
        f"A:(0,1)/B:(2,3)\n+{params.r4.stim_pA:.0f} pA",
        xy=(area_x[0] - 0.35, layer_y["M"]),
        xytext=(-0.86, layer_y["S"] + 0.12),
        fontsize=6.1,
        color=OI_VERMILION,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=OI_VERMILION, lw=1.1),
    )
    pfc_idx = areas.index("PFC")
    ax0.annotate(
        f"e_om\n(g_om={params.g_om_pA:.0f} pA,\nlag={params.om_lag_steps})",
        xy=(area_x[pfc_idx] + 0.35, layer_y["S"]),
        xytext=(area_x[pfc_idx] + 0.50, layer_y["S"] + 0.30),
        ha="left",
        va="bottom",
        fontsize=6.2,
        color=OI_VERMILION,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=OI_VERMILION, lw=1.1),
    )
    ax0.text(
        0.5 * (area_x[0] + area_x[-1]),
        -0.25,
        f"kp={r1.kp_sens_pA:.0f} · mg={r1.motor_gain:.2f} · K=5 resonators (0.32–0.80 s) · "
        f"kappa_osc={params.kappa_osc:.2f} · om_lag={params.om_lag_steps} ({params.om_lag_steps * int(round(r1.dt_ctrl_s * 1000))} ms) · "
        f"om_win=R2-lag(off={params.om_win_offset_steps}) · c_ent({params.w_conc_thr:.2f},{params.w_conc_width:.2f}) · "
        f"s_veto({params.veto_gain:.1f}) · e_om_thr={params.e_om_thr:.2f} · max_t={params.r4.max_total_s:.1f} s · 0 oracle flags",
        ha="center",
        va="center",
        fontsize=6.3,
        color="#333333",
    )

    k = net.eph_kernel
    exc_dst = net.is_exc[k["dst"]]
    ax1.scatter(k["src"][exc_dst], k["dst"][exc_dst], s=3, color=OI_BLUE, alpha=0.55, label=f"E targets ({int(np.sum(net.is_exc))})")
    ax1.scatter(k["src"][~exc_dst], k["dst"][~exc_dst], s=3, color=OI_VERMILION, alpha=0.55, label=f"PV targets ({int(np.sum(~net.is_exc))})")
    ax1.set_title(f"Ephaptic Kernel (0 cross-area / {k['src'].size} pairs)", fontsize=10, fontweight="bold", pad=22)
    ax1.set_xlabel("Source neuron index")
    ax1.set_ylabel("Target neuron index")
    ax1.set_xlim(0, net.n_neurons)
    ax1.set_ylim(0, net.n_neurons)
    for b in _AREA_BOUNDARIES:
        ax1.axvline(b, color="#999999", ls=":", lw=0.65)
        ax1.axhline(b, color="#999999", ls=":", lw=0.65)
    ax1.legend(loc="lower right", bbox_to_anchor=(1.0, 1.01), ncol=2, fontsize=7.6, frameon=True)
    fig.tight_layout()
    p0 = fig_dir / f"{fig_prefix}_v0_schematic.png"
    fig.savefig(p0, dpi=180, bbox_inches="tight")
    plt.close(fig)
    paths["V0"] = _rel_fig_path(p0)

    # V1: 1.0 s spontaneous raster (10 areas)
    fig, ax = plt.subplots(figsize=(10.6, 5.4))
    sp_arr = np.asarray(spont["spikes"], dtype=np.float64)
    t_idx, n_idx = np.where(sp_arr > 0)
    t_ms = t_idx * r1.dt_ms
    exc_pts = net.is_exc[n_idx]
    ax.scatter(t_ms[exc_pts], n_idx[exc_pts], s=1.6, color=OI_BLUE, alpha=0.75, label=f"E ({int(np.sum(net.is_exc))})")
    ax.scatter(t_ms[~exc_pts], n_idx[~exc_pts], s=2.4, color=OI_VERMILION, alpha=0.85, label=f"PV ({int(np.sum(~net.is_exc))})")
    for b in _AREA_BOUNDARIES:
        ax.axhline(b, color="#777777", ls="--", lw=0.65)
    ax.set_yticks(_AREA_YTICKS)
    ax.set_yticklabels(areas, fontsize=8.4, fontweight="bold")
    ax.set_xlabel("Time (ms, dt = 0.1 ms)")
    ax.set_ylabel("Area (neuron index)")
    ax.set_title(
        f"V1: Extra R5{ver_tag} Spontaneous 1.0 s Raster (alpha = 0.02, mg = {r1.motor_gain:.2f}, seed = {rep_seed}, "
        f"max = {spont['max_cell_rate_hz']:.1f} Hz, v_corr = {spont['V_mV_corr']:.4f})",
        fontsize=9.5,
        fontweight="bold",
        pad=24,
    )
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.01), ncol=2, fontsize=8, frameon=True)
    fig.tight_layout()
    p1 = fig_dir / f"{fig_prefix}_v1_spont_raster.png"
    fig.savefig(p1, dpi=180, bbox_inches="tight")
    plt.close(fig)
    paths["V1"] = _rel_fig_path(p1)

    # V2: Continuous 16.6 s closed-loop OGLO trace (dynamic abort count, pad=28)
    dt_c = r1.dt_ctrl_s
    t_ao = np.arange(len(tr_ao["trace"]["r"])) * dt_c
    t_bo = np.arange(len(tr_bo["trace"]["r"])) * dt_c
    t_jt = np.arange(len(tr_jit["trace"]["r"])) * dt_c
    t_ns = np.arange(len(tr_ns["trace"]["r"])) * dt_c
    v2_aborts = sum(int(tr["n_aborted"]) for tr in (tr_ao, tr_bo, tr_jit, tr_ns))

    fig, (ax_r, ax_p, ax_e) = plt.subplots(3, 1, figsize=(11.0, 7.6), sharex=False)
    ax_r.plot(t_ao, tr_ao["trace"]["r"], color=OI_BLUE, lw=1.1, label="AAAA_omit")
    ax_r.plot(t_bo, tr_bo["trace"]["r"], color=OI_VERMILION, lw=1.0, alpha=0.85, label="AAAB_omit")
    ax_r.plot(t_jt, tr_jit["trace"]["r"], color=OI_ORANGE, lw=0.9, ls="--", alpha=0.8, label="Jitter_omit")
    ax_r.plot(t_ns, tr_ns["trace"]["r"], color=OI_GREEN, lw=0.9, ls=":", alpha=0.85, label="NoStim")
    ax_r.axhline(1.0, color="#444444", ls="--", lw=0.8)
    ax_r.set_ylabel("Radius |p|")
    ax_r.set_title(
        f"V2: Extra R5{ver_tag} Continuous Non-Reset Closed-Loop OGLO (seed = {rep_seed}, kp = {r1.kp_sens_pA:.0f}, mg = {r1.motor_gain:.2f}, aborts = {v2_aborts})",
        fontsize=10.2,
        fontweight="bold",
        pad=28,
    )
    ax_r.legend(loc="lower right", bbox_to_anchor=(1.0, 1.01), fontsize=7.6, ncol=4, frameon=True)

    ax_p.plot(t_ao, tr_ao["trace"]["p_temp"], color=OI_BLUE, lw=1.1, label="AAAA_omit p_temp")
    ax_p.plot(t_bo, tr_bo["trace"]["p_temp"], color=OI_VERMILION, lw=1.0, alpha=0.8, label="AAAB_omit p_temp")
    ax_p.plot(t_jt, tr_jit["trace"]["p_temp"], color=OI_ORANGE, lw=1.0, ls="--", label="Jitter_omit p_temp")
    ax_p.plot(t_ns, tr_ns["trace"]["p_temp"], color=OI_GREEN, lw=0.9, ls=":", label="NoStim p_temp")
    ax_p.set_ylabel("Tempo p_temp")
    ax_p.set_ylim(-0.05, 1.18)
    ax_p.legend(loc="lower right", bbox_to_anchor=(1.0, 1.01), fontsize=7.5, ncol=4, frameon=True)

    eo_ao = tr_ao["trace"]["e_om"]
    eo_bo = tr_bo["trace"]["e_om"]
    ax_e.plot(t_ao, eo_ao[:, 0], color=OI_BLUE, lw=1.1, label="AAAA_omit e_om[A]")
    ax_e.plot(t_ao, eo_ao[:, 1], color=OI_SKY, lw=0.9, ls="--", label="AAAA_omit e_om[B]")
    ax_e.plot(t_bo, eo_bo[:, 0], color=OI_ORANGE, lw=0.9, ls=":", label="AAAB_omit e_om[A]")
    ax_e.plot(t_bo, eo_bo[:, 1], color=OI_VERMILION, lw=1.1, label="AAAB_omit e_om[B]")
    ax_e.set_ylabel("Omission PE e_om")
    ax_e.set_xlabel("Trial time (s, incl. ITI + ACQUISITION)")
    ax_e.set_ylim(-0.05, 1.15)
    ax_e.legend(loc="lower right", bbox_to_anchor=(1.0, 1.01), fontsize=7.5, ncol=4, frameon=True)

    fig.subplots_adjust(hspace=0.34)
    p2 = fig_dir / f"{fig_prefix}_v2_closed_loop.png"
    fig.savefig(p2, dpi=180, bbox_inches="tight")
    plt.close(fig)
    paths["V2"] = _rel_fig_path(p2)

    # V3: Multi-seed 10-area OGLO summary atlas (3 panels)
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.7))
    cond_s = receipt["conditions"]

    ax = axes[0]
    p_keys = ["AAAA_std", "AAAA_omit", "AAAB_omit", "AAA__std", "AAAA_jitter_omit", "AAAA_coomit", "NoStim"]
    p_lbls = ["AAAA\nstd", "AAAA\nomit", "AAAB\nomit", "AAA_\nstd*", "Jitter\nomit", "Co-\nomit", "No\nStim"]
    xp = np.arange(len(p_keys))
    p_cols = [OI_SKY, OI_BLUE, OI_VERMILION, OI_ORANGE, "#888888", "#bbbbbb", OI_GREEN]
    ax.bar(xp, [cond_s[k]["p_temp_om_mean"]["mean"] for k in p_keys], 0.68,
           yerr=[cond_s[k]["p_temp_om_mean"]["se"] for k in p_keys], capsize=3, color=p_cols)
    ax.set_xticks(xp)
    ax.set_xticklabels(p_lbls, fontsize=7.3)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel(f"Mean p_temp ([{params.om_win_offset_steps * 20}, {(params.om_win_offset_steps + params.om_win_len_steps) * 20}) ms)")
    ax.set_title(f"A. Tempo Entrainment (n = {n_seeds})", fontsize=10, fontweight="bold")

    ax = axes[1]
    r_keys = ["AAAA_omit", "AAAB_omit", "AAA__std", "AAAA_jitter_omit", "AAAA_coomit", "NoStim", "C0_AAAA_omit", "AAAA_dev"]
    r_lbls = ["AAAA\nomit", "AAAB\nomit", "AAA_\nstd*", "Jitter", "Co-\nomit", "No\nStim", "C0\nomit", "AAAA\ndev"]
    xr = np.arange(len(r_keys))
    pfc_vals = [cond_s[k]["om_hz"]["PFC"]["mean"] for k in r_keys]
    pfc_errs = [cond_s[k]["om_hz"]["PFC"]["se"] for k in r_keys]
    v1_vals = [cond_s[k]["om_hz"]["V1"]["mean"] for k in r_keys]
    v1_errs = [cond_s[k]["om_hz"]["V1"]["se"] for k in r_keys]
    _finite_b = [v + e for v, e in zip(pfc_vals + v1_vals, pfc_errs + v1_errs) if math.isfinite(v + e)]
    ymax_b = max(_finite_b) if _finite_b else 1.0
    ax.bar(xr - 0.19, pfc_vals, 0.38, yerr=pfc_errs, capsize=2.5, color=OI_BLUE, label="PFC E")
    ax.bar(xr + 0.19, v1_vals, 0.38, yerr=v1_errs, capsize=2.5, color=OI_GREEN, label="V1 E")
    ax.set_xticks(xr)
    ax.set_xticklabels(r_lbls, fontsize=7.0)
    ax.set_ylim(0, ymax_b * 1.25 + 0.5)
    ax.set_ylabel("Mean E rate (Hz, R2-lag 160 ms)")
    ax.set_title("B. Omission & Control Rates", fontsize=10, fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.5, ncol=2, frameon=True)

    ax = axes[2]
    b_keys = ["AAAA_omit", "AAAB_omit", "C0_AAAA_omit", "C0_AAAB_omit", "Alpha0_AAAA_omit", "AAA__std", "AAAA_dev"]
    b_lbls = ["AAAA\nomit", "AAAB\nomit", "C0\nAAAA", "C0\nAAAB", "α=0\nAAAA", "AAA_\nstd*", "AAAA\ndev"]
    xb = np.arange(len(b_keys))
    b_vals = [cond_s[k]["id_bias_om_hz"]["mean"] for k in b_keys]
    b_errs = [cond_s[k]["id_bias_om_hz"]["se"] for k in b_keys]
    b_cols = [OI_BLUE if v >= 0 else OI_VERMILION for v in b_vals]
    ax.bar(xb, b_vals, 0.65, yerr=b_errs, capsize=3, color=b_cols)
    ax.axhline(0.0, color="#444444", lw=0.8)
    ax.set_xticks(xb)
    ax.set_xticklabels(b_lbls, fontsize=7.2)
    ax.set_ylabel("PFC(S) bias A − B (Hz)")
    ax.set_title("C. Identity-Selective Omission", fontsize=10, fontweight="bold")

    fig.suptitle(
        f"V3: Extra R5{ver_tag} 10-Area OGLO Atlas (passed = {receipt['passed']}, kp = {r1.kp_sens_pA:.0f}, "
        f"mg = {r1.motor_gain:.2f}, kappa = {params.kappa_osc:.2f}, om_lag = {params.om_lag_steps}, off = {params.om_win_offset_steps}, seeds = {receipt['seeds'][0]}..{receipt['seeds'][-1]}, n = {n_seeds})",
        fontsize=9.8,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    p3 = fig_dir / f"{fig_prefix}_v3_atlas.png"
    fig.savefig(p3, dpi=180, bbox_inches="tight")
    plt.close(fig)
    paths["V3"] = _rel_fig_path(p3)
    return paths


def run_extra_r5_qualification(
    *,
    seeds: list[int] | None = None,
    params: LiteR5Params = EXTRA_R5_PARAMS,
    fig_dir: Path | None = None,
    out_json: Path | None = None,
    owner_authorized_extra_r5: bool = False,
    max_workers: int = 8,
    n_dt005_seeds: int = 6,
    fig_prefix: str = "extra_r5",
    parent_commit: str = "a13905f8",
    schema_name: str = "techtree_extra_r5_oglo_v1",
    parent_negative_receipt: str | None = None,
) -> dict[str, Any]:
    """Execute Tier 4 Extra R5 continuous non-reset OGLO qualification and evaluate ER5-G1..ER5-G6."""
    if not owner_authorized_extra_r5:
        raise PermissionError("Extra R5 qualification requires owner_authorized_extra_r5=True.")

    cache_info = enable_xla_cache()
    xla_cache_enabled = bool(cache_info.get("enabled", False))
    import jax
    import jaxfne

    t_start = time.perf_counter()
    use_seeds = validate_techtree_seeds(seeds if seeds is not None else EXTRA_R5_DEV_SEEDS_20, tier="extra")
    if len(use_seeds) < 10:
        raise ValueError(f"Extra R5 qualification requires >=10 seeds, got {len(use_seeds)}.")
    if len(use_seeds) > 20:
        raise ValueError(f"Exact sign-flip test requires <=20 seeds, got {len(use_seeds)}.")

    net = build_adexeph_network("extra")
    parity = _verify_extra_r4_cross_path_parity(net, seed=use_seeds[0], params=params)

    dt005_seeds = use_seeds[: int(n_dt005_seeds)]
    cond_chunks = [tuple(OGLO_COND_NAMES[i : i + 3]) for i in range(0, len(OGLO_COND_NAMES), 3)]
    tasks: list[tuple[str, int, tuple[str, ...], LiteR5Params]] = [
        ("dt005", s, (cname,), params) for s in dt005_seeds for cname in DT005_COND_NAMES
    ] + [
        ("main", s, chunk, params) for s in use_seeds for chunk in cond_chunks
    ]

    bundle_map: dict[int, dict[str, Any]] = {s: {"seed": int(s)} for s in use_seeds}
    dt005_map: dict[int, dict[str, Any]] = {s: {} for s in dt005_seeds}
    if max_workers > 1:
        ctx = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(max_workers=int(max_workers), mp_context=ctx) as ex:
            for kind, seed, payload in ex.map(_run_extra_r5_task, tasks):
                if kind == "main":
                    bundle_map[seed].update(payload)
                else:
                    dt005_map[seed].update(payload)
    else:
        for task in tasks:
            kind, seed, payload = _run_extra_r5_task(task)
            if kind == "main":
                bundle_map[seed].update(payload)
            else:
                dt005_map[seed].update(payload)

    bundles = [bundle_map[s] for s in use_seeds]
    dt005_raw = [dt005_map[s] for s in dt005_seeds]

    cond_stats: dict[str, Any] = {}
    for cname in OGLO_COND_NAMES:
        recs = [b[cname] for b in bundles]
        cond_stats[cname] = {
            "n_completed": int(sum(r["completed"] for r in recs)),
            "success_rate": float(sum(r["completed"] for r in recs) / len(recs)),
            "n_psth_complete": int(sum(r["psth_complete"] for r in recs)),
            "total_aborts": int(sum(r["n_aborted"] for r in recs)),
            "active_err": _summary_stats([r["mean_active_error"] for r in recs]),
            "final_radius": _summary_stats([r["final_radius"] for r in recs]),
            "max_cell_rate_hz": float(max(r["max_cell_rate_hz"] for r in recs)),
            "min_x_syn": float(min(r["min_x_syn"] for r in recs)),
            "max_x_syn": float(max(r["max_x_syn"] for r in recs)),
            "min_yhat": float(min(r["min_yhat"] for r in recs)),
            "max_yhat": float(max(r["max_yhat"] for r in recs)),
            "min_ptemp": float(min(r["min_ptemp"] for r in recs)),
            "max_ptemp": float(max(r["max_ptemp"] for r in recs)),
            "all_finite": bool(all(r["all_finite"] for r in recs)),
            "area_rates_hz": {
                a: {
                    "E": _summary_stats([r["area_rates_hz"][a]["E"] for r in recs]),
                    "PV": _summary_stats([r["area_rates_hz"][a]["PV"] for r in recs]),
                }
                for a in net.areas
            },
            "om_hz": {a: _summary_stats([r["om_hz"][a] for r in recs]) for a in net.areas},
            "ev_r4_hz": {a: _summary_stats([r["ev_r4_hz"][a] for r in recs]) for a in net.areas},
            "ev_r4_lag_hz": {a: _summary_stats([r["ev_r4_lag_hz"][a] for r in recs]) for a in net.areas},
            "pfcs_a_om_hz": _summary_stats([r["pfcs_a_om_hz"] for r in recs]),
            "pfcs_b_om_hz": _summary_stats([r["pfcs_b_om_hz"] for r in recs]),
            "id_bias_om_hz": _summary_stats([r["id_bias_om_hz"] for r in recs]),
            "p_temp_om_mean": _summary_stats([r["p_temp_om_mean"] for r in recs]),
            "e_om_mean": {
                "A": _summary_stats([r["e_om_mean"][0] for r in recs]),
                "B": _summary_stats([r["e_om_mean"][1] for r in recs]),
            },
            "e_om_peak": {
                "A": _summary_stats([r["e_om_peak"][0] for r in recs]),
                "B": _summary_stats([r["e_om_peak"][1] for r in recs]),
            },
            "i_om_realized_mean_pA": {
                "A": _summary_stats([r["i_om_realized_mean_pA"][0] for r in recs]),
                "B": _summary_stats([r["i_om_realized_mean_pA"][1] for r in recs]),
            },
            "i_om_realized_peak_pA": {
                "A": _summary_stats([r["i_om_realized_peak_pA"][0] for r in recs]),
                "B": _summary_stats([r["i_om_realized_peak_pA"][1] for r in recs]),
            },
        }

    ns_recs = [b["NoStim"] for b in bundles]
    ns_drift_e = {a: _summary_stats([r["stationarity_drift_e_hz"][a] for r in ns_recs]) for a in net.areas}

    leak_omit = max(
        abs(b["AAAA_omit"]["pre_p4_hz"][a] - b["AAAA_std"]["pre_p4_hz"][a])
        for b in bundles
        for a in net.areas
    )
    leak_dev = max(
        abs(b["AAAA_dev"]["pre_p4_hz"][a] - b["AAAA_std"]["pre_p4_hz"][a])
        for b in bundles
        for a in net.areas
    )

    def _col(cname: str, fn) -> list[float]:
        return [float(fn(b[cname])) for b in bundles]

    contrasts = {
        "ptemp_aaaa_omit_minus_jitter": _paired_contrast(_col("AAAA_omit", lambda r: r["p_temp_om_mean"]), _col("AAAA_jitter_omit", lambda r: r["p_temp_om_mean"])),
        "ptemp_aaaa_omit_minus_coomit": _paired_contrast(_col("AAAA_omit", lambda r: r["p_temp_om_mean"]), _col("AAAA_coomit", lambda r: r["p_temp_om_mean"])),
        "pfc_aaaa_omit_minus_nostim": _paired_contrast(_col("AAAA_omit", lambda r: r["om_hz"]["PFC"]), _col("NoStim", lambda r: r["om_hz"]["PFC"])),
        "pfc_aaab_omit_minus_nostim": _paired_contrast(_col("AAAB_omit", lambda r: r["om_hz"]["PFC"]), _col("NoStim", lambda r: r["om_hz"]["PFC"])),
        "pfc_aaaa_omit_minus_jitter": _paired_contrast(_col("AAAA_omit", lambda r: r["om_hz"]["PFC"]), _col("AAAA_jitter_omit", lambda r: r["om_hz"]["PFC"])),
        "pfc_aaaa_omit_minus_coomit": _paired_contrast(_col("AAAA_omit", lambda r: r["om_hz"]["PFC"]), _col("AAAA_coomit", lambda r: r["om_hz"]["PFC"])),
        "pfc_aaaa_omit_minus_aaa__std": _paired_contrast(_col("AAAA_omit", lambda r: r["om_hz"]["PFC"]), _col("AAA__std", lambda r: r["om_hz"]["PFC"])),
        "v1_aaaa_dev_minus_aaaa_omit": _paired_contrast(_col("AAAA_dev", lambda r: r["om_hz"]["V1"]), _col("AAAA_omit", lambda r: r["om_hz"]["V1"])),
        "v1_aaaa_std_minus_aaaa_omit": _paired_contrast(_col("AAAA_std", lambda r: r["om_hz"]["V1"]), _col("AAAA_omit", lambda r: r["om_hz"]["V1"])),
        "id_flip_aaaa_minus_aaab": _paired_contrast(_col("AAAA_omit", lambda r: r["id_bias_om_hz"]), _col("AAAB_omit", lambda r: r["id_bias_om_hz"])),
        "pfc_aaaa_omit_minus_c0": _paired_contrast(_col("AAAA_omit", lambda r: r["om_hz"]["PFC"]), _col("C0_AAAA_omit", lambda r: r["om_hz"]["PFC"])),
        "pfc_aaab_omit_minus_c0": _paired_contrast(_col("AAAB_omit", lambda r: r["om_hz"]["PFC"]), _col("C0_AAAB_omit", lambda r: r["om_hz"]["PFC"])),
        "id_flip_full_minus_c0": _paired_contrast(
            [b["AAAA_omit"]["id_bias_om_hz"] - b["AAAB_omit"]["id_bias_om_hz"] for b in bundles],
            [b["C0_AAAA_omit"]["id_bias_om_hz"] - b["C0_AAAB_omit"]["id_bias_om_hz"] for b in bundles],
        ),
        "r4_compat_v1_dev_minus_std": _paired_contrast(_col("AAAA_dev", lambda r: r["ev_r4_hz"]["V1"]), _col("AAAA_std", lambda r: r["ev_r4_hz"]["V1"])),
        "r4_compat_pfc_dev_minus_std": _paired_contrast(_col("AAAA_dev", lambda r: r["ev_r4_hz"]["PFC"]), _col("AAAA_std", lambda r: r["ev_r4_hz"]["PFC"])),
        "r4_compat_pfc_dev_minus_std_lag_aligned": _paired_contrast(_col("AAAA_dev", lambda r: r["ev_r4_lag_hz"]["PFC"]), _col("AAAA_std", lambda r: r["ev_r4_lag_hz"]["PFC"])),
        "ephaptic_pfc_aaaa_omit_diff": _paired_contrast(_col("AAAA_omit", lambda r: r["om_hz"]["PFC"]), _col("Alpha0_AAAA_omit", lambda r: r["om_hz"]["PFC"])),
        "ephaptic_pfc_aaa__std_diff": _paired_contrast(_col("AAA__std", lambda r: r["om_hz"]["PFC"]), _col("Alpha0_AAA__std", lambda r: r["om_hz"]["PFC"])),
    }

    unshifted_807_815_summary = {
        "ptemp_aaaa_omit": _summary_stats(_col("AAAA_omit", lambda r: r["p_temp_uniform_807_815"])),
        "ptemp_aaab_omit": _summary_stats(_col("AAAB_omit", lambda r: r["p_temp_uniform_807_815"])),
        "pfc_aaaa_omit_minus_nostim": _paired_contrast(_col("AAAA_omit", lambda r: r["om_hz_uniform_807_815"]["PFC"]), _col("NoStim", lambda r: r["om_hz_uniform_807_815"]["PFC"])),
        "pfc_aaab_omit_minus_nostim": _paired_contrast(_col("AAAB_omit", lambda r: r["om_hz_uniform_807_815"]["PFC"]), _col("NoStim", lambda r: r["om_hz_uniform_807_815"]["PFC"])),
        "v1_aaaa_dev_minus_aaaa_omit": _paired_contrast(_col("AAAA_dev", lambda r: r["om_hz_uniform_807_815"]["V1"]), _col("AAAA_omit", lambda r: r["om_hz_uniform_807_815"]["V1"])),
        "v1_aaaa_std_minus_aaaa_omit": _paired_contrast(_col("AAAA_std", lambda r: r["om_hz_uniform_807_815"]["V1"]), _col("AAAA_omit", lambda r: r["om_hz_uniform_807_815"]["V1"])),
    }

    dt_pfc_diff = [d["AAAA_omit"]["om_hz"]["PFC"] - d["NoStim"]["om_hz"]["PFC"] for d in dt005_raw]
    dt_id_flip = [d["AAAA_omit"]["id_bias_om_hz"] - d["AAAB_omit"]["id_bias_om_hz"] for d in dt005_raw]
    dt_all_done = all(d[c]["completed"] for d in dt005_raw for c in DT005_COND_NAMES)
    dt_all_ab0 = sum(d[c]["n_aborted"] for d in dt005_raw for c in DT005_COND_NAMES) == 0
    dt_all_fin = all(d[c]["all_finite"] for d in dt005_raw for c in DT005_COND_NAMES)
    dt_max_r = max(d[c]["max_cell_rate_hz"] for d in dt005_raw for c in DT005_COND_NAMES)
    dt005_summary = {
        "seeds": dt005_seeds,
        "conditions": list(DT005_COND_NAMES),
        "all_completed": bool(dt_all_done),
        "all_zero_aborts": bool(dt_all_ab0),
        "all_finite": bool(dt_all_fin),
        "max_cell_rate_hz": float(dt_max_r),
        "pfc_aaaa_omit_minus_nostim_hz": float(np.mean(dt_pfc_diff)),
        "id_flip_aaaa_minus_aaab_hz": float(np.mean(dt_id_flip)),
        "per_seed": dt005_raw,
    }

    rep_ref = bundles[0]["AAAA_omit"]
    rep_run = run_extra_oglo_trial(
        net,
        seed=use_seeds[0],
        hab_pattern="AAAA",
        probe_pattern="AAA_",
        jitter=False,
        alpha=0.02,
        stim_pA=params.r4.stim_pA,
        u_dep=params.r4.r3.u_dep,
        g_ctx_pA=params.r4.g_ctx_pA,
        g_fb=params.r4.g_fb,
        g_om_pA=params.g_om_pA,
        params=params,
        ev_area_lag_steps=EXTRA_R3_AREA_LAG_STEPS,
        om_area_lag_steps=EXTRA_R3_AREA_LAG_STEPS,
    )
    rel_diffs: dict[str, float] = {}
    for key in ("mean_active_error", "mean_e_rate_hz", "mean_pv_rate_hz", "v_pairwise_corr", "p_temp_om_mean"):
        denom = max(1e-12, abs(float(rep_ref[key])))
        rel_diffs[key] = float(abs(float(rep_run[key]) - float(rep_ref[key])) / denom)
    max_rel = float(max(rel_diffs.values()))
    repeat_check = {
        "seed": int(use_seeds[0]),
        "condition": "AAAA_omit",
        "rel_diff": rel_diffs,
        "max_rel_diff": max_rel,
        "passed": bool(max_rel <= 0.01),
    }

    # Exact frozen Lite/Mid/Large R5 gates under ER5-G1..ER5-G6 (zero threshold relaxation)
    per_cond_aborts = {c: int(cond_stats[c]["total_aborts"]) for c in OGLO_COND_NAMES}
    total_aborts = sum(per_cond_aborts.values())
    all_psth_ok = all(cond_stats[c]["n_psth_complete"] == len(use_seeds) for c in OGLO_COND_NAMES)
    max_pre_p4_leak = max(float(leak_omit), float(leak_dev))
    g1 = bool(parity["passed"] and net.eph_cross_area_edges == 0 and all_psth_ok and total_aborts == 0 and max_pre_p4_leak == 0.0)

    all_fin = all(cond_stats[c]["all_finite"] for c in OGLO_COND_NAMES)
    max_cell_all = max(cond_stats[c]["max_cell_rate_hz"] for c in OGLO_COND_NAMES)
    x_ok = all(cond_stats[c]["min_x_syn"] >= 0.45 and cond_stats[c]["max_x_syn"] <= 1.0 for c in OGLO_COND_NAMES)
    yh_ok = all(cond_stats[c]["min_yhat"] >= 0.0 and cond_stats[c]["max_yhat"] <= 1.0 for c in OGLO_COND_NAMES)
    pt_ok = all(cond_stats[c]["min_ptemp"] >= 0.0 and cond_stats[c]["max_ptemp"] <= 1.0 for c in OGLO_COND_NAMES)
    rates_ok = all(
        1.0 <= cond_stats["AAAA_omit"]["area_rates_hz"][a]["E"]["mean"] <= 25.0
        and 2.0 <= cond_stats["AAAA_omit"]["area_rates_hz"][a]["PV"]["mean"] <= 50.0
        for a in net.areas
    )
    ns_stat_ok = all(abs(ns_drift_e[a]["mean"]) < 1.5 for a in net.areas)
    ns_pt_ok = cond_stats["NoStim"]["p_temp_om_mean"]["mean"] < 0.05
    ns_eom_ok = max(cond_stats["NoStim"]["e_om_mean"]["A"]["mean"], cond_stats["NoStim"]["e_om_mean"]["B"]["mean"]) < 0.05
    g2 = bool(all_fin and max_cell_all < 80.0 and x_ok and yh_ok and pt_ok and rates_ok and ns_stat_ok and ns_pt_ok and ns_eom_ok)

    min_complete = int(math.ceil(0.9 * len(use_seeds)))
    min_id_pos = int(math.ceil(0.8 * len(use_seeds)))
    g3 = bool(all(cond_stats[c]["n_completed"] >= min_complete and cond_stats[c]["active_err"]["mean"] < 0.50 for c in OGLO_COND_NAMES))

    g4a = bool(
        cond_stats["AAAA_omit"]["p_temp_om_mean"]["mean"] > 0.30
        and cond_stats["AAAB_omit"]["p_temp_om_mean"]["mean"] > 0.30
        and contrasts["ptemp_aaaa_omit_minus_jitter"]["diff"]["mean"] > 0.20
        and contrasts["ptemp_aaaa_omit_minus_jitter"]["p_sf"] < 0.05
        and contrasts["ptemp_aaaa_omit_minus_coomit"]["diff"]["mean"] > 0.25
        and contrasts["ptemp_aaaa_omit_minus_coomit"]["p_sf"] < 0.05
        and cond_stats["NoStim"]["p_temp_om_mean"]["mean"] < 0.05
    )
    g4b = bool(
        contrasts["pfc_aaaa_omit_minus_nostim"]["diff"]["mean"] > 1.0
        and contrasts["pfc_aaaa_omit_minus_nostim"]["p_sf"] < 0.05
        and contrasts["pfc_aaab_omit_minus_nostim"]["diff"]["mean"] > 1.0
        and contrasts["pfc_aaab_omit_minus_nostim"]["p_sf"] < 0.05
        and contrasts["pfc_aaaa_omit_minus_jitter"]["diff"]["mean"] > 1.0
        and contrasts["pfc_aaaa_omit_minus_jitter"]["p_sf"] < 0.05
        and contrasts["pfc_aaaa_omit_minus_coomit"]["diff"]["mean"] > 1.0
        and contrasts["pfc_aaaa_omit_minus_coomit"]["p_sf"] < 0.05
        and contrasts["v1_aaaa_dev_minus_aaaa_omit"]["diff"]["mean"] > 1.0
        and contrasts["v1_aaaa_dev_minus_aaaa_omit"]["p_sf"] < 0.05
        and contrasts["v1_aaaa_std_minus_aaaa_omit"]["diff"]["mean"] > 0.5
        and contrasts["v1_aaaa_std_minus_aaaa_omit"]["p_sf"] < 0.05
    )
    g4c = bool(
        contrasts["id_flip_aaaa_minus_aaab"]["diff"]["mean"] > 4.0
        and contrasts["id_flip_aaaa_minus_aaab"]["n_pos"] >= min_id_pos
        and contrasts["id_flip_aaaa_minus_aaab"]["p_sf"] < 0.05
        and cond_stats["AAAA_omit"]["id_bias_om_hz"]["mean"] > 0.0
        and cond_stats["AAAB_omit"]["id_bias_om_hz"]["mean"] < 0.0
        and contrasts["pfc_aaaa_omit_minus_c0"]["diff"]["mean"] > 1.0
        and contrasts["pfc_aaaa_omit_minus_c0"]["p_sf"] < 0.05
        and contrasts["pfc_aaab_omit_minus_c0"]["diff"]["mean"] > 1.0
        and contrasts["pfc_aaab_omit_minus_c0"]["p_sf"] < 0.05
        and contrasts["id_flip_full_minus_c0"]["diff"]["mean"] > 3.0
        and contrasts["id_flip_full_minus_c0"]["p_sf"] < 0.05
    )
    g4d = bool(
        contrasts["r4_compat_v1_dev_minus_std"]["diff"]["mean"] > 0.5
        and contrasts["r4_compat_v1_dev_minus_std"]["p_sf"] < 0.05
        and contrasts["r4_compat_pfc_dev_minus_std"]["diff"]["mean"] > 1.0
        and contrasts["r4_compat_pfc_dev_minus_std"]["p_sf"] < 0.05
    )
    g4 = bool(g4a and g4b and g4c and g4d)

    g5 = bool(
        dt_all_done
        and dt_all_ab0
        and dt_all_fin
        and dt_max_r < 80.0
        and dt005_summary["pfc_aaaa_omit_minus_nostim_hz"] > 0.0
        and dt005_summary["id_flip_aaaa_minus_aaab_hz"] > 0.0
        and repeat_check["passed"]
    )

    p4 = params.r4
    r1 = p4.r3.r1
    receipt: dict[str, Any] = {
        "schema": schema_name,
        "tier": "extra",
        "rung": "R5_fixation_oglo",
        "mechanism": (
            f"extra_r4_kp320_mg020_maxt306_plus_r5_resonator_cent_sveto_"
            f"kappa{str(params.kappa_osc).replace('.', '')}_omlag{params.om_lag_steps}_"
            f"off{params.om_win_offset_steps}_r2lag_omwin"
            + (f"_wconc{str(params.w_conc_thr).replace('.', '')}" if params.w_conc_thr != 0.05 else "")
        ),
        "parent_commit": parent_commit,
        **({"parent_negative_receipt": parent_negative_receipt} if parent_negative_receipt else {}),
        "areas": list(net.areas),
        "n_neurons": int(net.n_neurons),
        "eph_kernel_pairs": int(net.eph_kernel["src"].size),
        "eph_cross_area_edges": int(net.eph_cross_area_edges),
        "jaxfne_version": str(jaxfne.__version__),
        "jax_version": str(jax.__version__),
        "platform": str(jax.default_backend()),
        "xla_cache_enabled": xla_cache_enabled,
        "empirical_omission_data_accessed": False,
        "seeds": [int(s) for s in use_seeds],
        "params": {
            "r1_kp_sens_pA": r1.kp_sens_pA,
            "r1_motor_gain": r1.motor_gain,
            "stim_pA": p4.stim_pA,
            "g_ctx_pA": p4.g_ctx_pA,
            "g_fb": p4.g_fb,
            "g_om_pA": params.g_om_pA,
            "e_om_thr": params.e_om_thr,
            "veto_gain": params.veto_gain,
            "om_lag_steps": params.om_lag_steps,
            "osc_periods_s": list(params.osc_periods_s),
            "damping_cycles": params.damping_cycles,
            "kappa_osc": params.kappa_osc,
            "eta_osc": params.eta_osc,
            "th_temp": params.th_temp,
            "th_temp_width": params.th_temp_width,
            "w_conc_thr": params.w_conc_thr,
            "w_conc_width": params.w_conc_width,
            "om_win_offset_steps": params.om_win_offset_steps,
            "om_win_len_steps": params.om_win_len_steps,
            "om_win_steps": [params.om_win_start, params.om_win_end],
            "om_area_lag_steps": dict(EXTRA_R3_AREA_LAG_STEPS),
            "r4_win_steps": [p4.probe_p4_step, p4.probe_p4_step + p4.evoked_window_steps],
            "ev_area_lag_steps": dict(EXTRA_R3_AREA_LAG_STEPS),
            "pre_p4_win_steps": [p4.probe_p4_step - p4.pre_p4_steps, p4.probe_p4_step],
            "active_duration_s": p4.active_duration_s,
            "max_total_s": p4.max_total_s,
            "u_dep": p4.r3.u_dep,
            "x_min": p4.r3.x_min,
        },
        "current_proportionality": {
            "stim_pA": p4.stim_pA,
            "g_ctx_pA": p4.g_ctx_pA,
            "g_om_pA": params.g_om_pA,
            "AAAA_omit_I_om_A_mean_pA": cond_stats["AAAA_omit"]["i_om_realized_mean_pA"]["A"]["mean"],
            "AAAA_omit_I_om_A_peak_pA": cond_stats["AAAA_omit"]["i_om_realized_peak_pA"]["A"]["mean"],
            "AAAB_omit_I_om_B_mean_pA": cond_stats["AAAB_omit"]["i_om_realized_mean_pA"]["B"]["mean"],
            "AAAB_omit_I_om_B_peak_pA": cond_stats["AAAB_omit"]["i_om_realized_peak_pA"]["B"]["mean"],
        },
        "parity_g1": parity,
        "total_aborts": int(total_aborts),
        "per_cond_aborts": per_cond_aborts,
        "all_psth_complete": bool(all_psth_ok),
        "max_pre_p4_leak_hz": float(max_pre_p4_leak),
        "pre_p4_leak_omit_minus_std_hz": float(leak_omit),
        "pre_p4_leak_dev_minus_std_hz": float(leak_dev),
        "conditions": cond_stats,
        "no_stim_stationarity_drift_e_hz": ns_drift_e,
        "contrasts": contrasts,
        "unshifted_807_815_summary": unshifted_807_815_summary,
        "dt_005_check": dt005_summary,
        "repeat_run_check": repeat_check,
        "all_finite": bool(all_fin),
        "gates": {
            "ER5-G1_parity_psth_aborts_and_zero_leak": g1,
            "ER5-G2_admissibility_bounds_and_stationarity": g2,
            "ER5-G3_continuous_16s_fixation": g3,
            "ER5-G4_oglo_dissociation_and_compat": g4,
            "ER5-G4a_tempo_entrainment_specificity": g4a,
            "ER5-G4b_omission_vs_controls_and_v1_silence": g4b,
            "ER5-G4c_identity_flip_and_c0_collapse": g4c,
            "ER5-G4d_r4_glo_backward_compat": g4d,
            "ER5-G5_dt005_and_determinism": g5,
            "ER5-G6_visualizations_generated": False,
        },
        "visualization": {},
        "passed": False,
    }

    strict_json = bool(all_fin and dt_all_fin)
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(receipt, indent=2, allow_nan=not strict_json) + "\n", encoding="utf-8")

    if fig_dir is not None:
        spont = run_spontaneous_1s(net, seed=use_seeds[0], alpha=0.02, params=r1)
        tr_ao = run_extra_oglo_trial(net, seed=use_seeds[0], hab_pattern="AAAA", probe_pattern="AAA_", jitter=False, alpha=0.02, stim_pA=p4.stim_pA, u_dep=p4.r3.u_dep, g_ctx_pA=p4.g_ctx_pA, g_fb=p4.g_fb, g_om_pA=params.g_om_pA, params=params, record_trace=True, ev_area_lag_steps=EXTRA_R3_AREA_LAG_STEPS, om_area_lag_steps=EXTRA_R3_AREA_LAG_STEPS)
        tr_bo = run_extra_oglo_trial(net, seed=use_seeds[0], hab_pattern="AAAB", probe_pattern="AAA_", jitter=False, alpha=0.02, stim_pA=p4.stim_pA, u_dep=p4.r3.u_dep, g_ctx_pA=p4.g_ctx_pA, g_fb=p4.g_fb, g_om_pA=params.g_om_pA, params=params, record_trace=True, ev_area_lag_steps=EXTRA_R3_AREA_LAG_STEPS, om_area_lag_steps=EXTRA_R3_AREA_LAG_STEPS)
        tr_jit = run_extra_oglo_trial(net, seed=use_seeds[0], hab_pattern="AAAA", probe_pattern="AAA_", jitter=True, alpha=0.02, stim_pA=p4.stim_pA, u_dep=p4.r3.u_dep, g_ctx_pA=p4.g_ctx_pA, g_fb=p4.g_fb, g_om_pA=params.g_om_pA, params=params, record_trace=True, ev_area_lag_steps=EXTRA_R3_AREA_LAG_STEPS, om_area_lag_steps=EXTRA_R3_AREA_LAG_STEPS)
        tr_ns = run_extra_oglo_trial(net, seed=use_seeds[0], hab_pattern="____", probe_pattern="____", jitter=False, alpha=0.02, stim_pA=0.0, u_dep=p4.r3.u_dep, g_ctx_pA=p4.g_ctx_pA, g_fb=p4.g_fb, g_om_pA=params.g_om_pA, params=params, record_trace=True, ev_area_lag_steps=EXTRA_R3_AREA_LAG_STEPS, om_area_lag_steps=EXTRA_R3_AREA_LAG_STEPS)
        receipt["passed"] = bool(all(k == "ER5-G6_visualizations_generated" or v for k, v in receipt["gates"].items()))
        vpaths = generate_extra_r5_v0_to_v3_figures(
            net, params, fig_dir, receipt, spont, tr_ao, tr_bo, tr_jit, tr_ns, fig_prefix=fig_prefix
        )
        receipt["visualization"] = vpaths
        receipt["gates"]["ER5-G6_visualizations_generated"] = bool(len(vpaths) == 4)

    receipt["passed"] = bool(all(receipt["gates"].values()))
    receipt["elapsed_s"] = float(time.perf_counter() - t_start)

    if out_json is not None:
        out_json.write_text(json.dumps(receipt, indent=2, allow_nan=not strict_json) + "\n", encoding="utf-8")
    return receipt
