"""Tier 1 Lite Rung 6 — Endogenous Event-Gated Memory (EGM) Context Mechanism.

Replaces the single leaky ``c_rep`` accumulator of ``lite_r6_fourglo.py`` with a
strictly causal, zero-oracle three-timescale endogenous memory:
  1. Fast sensory activity + unitary refractory onset event (``y_tgt``, ``y_env``, ``u_evt``,
     delayed by ``onset_lag_steps = 12`` = 240 ms so an arriving pulse never self-predicts
     or prematurely resets ``phi`` during the evoked comparison window).
  2. Within-sequence endogenous activity gate (``g_seq``, ``g_hold``) + event-gated
     repetition state (``c_rep``) with slow hold (``tau_hold_s = 4.0 s``) during active
     sequences, rapid clear (``tau_gap_s = 0.08 s``) during silent inter-sequence gaps,
     and delayed channel-symmetric lateral switch reset (``k_sw = 2.0``).
  3. Persistent Hebbian transition memory (``T_mat``, ``tau_T_s = 25.0 s``, ``eta_T = 2.5``).

Retains ``V1(M)`` as the current development afferent (``tau_r_ctx_s = 0.08 s``,
``g_ctx_pA = 240.0 pA``). Does NOT modify ``adexeph_tfne.py``, ``lite_r1..r5``,
``lite_r6_fourglo.py``, or ``lite_r6_fundaid.py``.
Forbids omissions (``g_om_pA = 0.0``, ``'X'``/``'_'`` raise ``RuntimeError``) and
rejects reserved qualification seeds ``[14401..14420]``.

Author: HN
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from jomission.fixation_boat.env import FixationBoatConfig, FixationBoatEnv, TrialState
from jomission.omission_techtree.adexeph_tfne import (
    N_CHANNELS,
    AdexEphNetwork,
    validate_techtree_seeds,
)
from jomission.omission_techtree.lite_r1_fixation import _start_pos_from_seed
from jomission.omission_techtree.lite_r4_glo import _get_cached_stepper
from jomission.omission_techtree.lite_r6_fourglo import (
    AAAB_HAB,
    TOK_IDX,
    LiteR6Params,
)

RESERVED_QUAL_RANGE: tuple[int, int] = (14401, 14420)
EGM_DEV_SEEDS_8: list[int] = list(range(14393, 14401))
EGM_GENCTRL_SEEDS_4: list[int] = [14135, 14136, 14137, 14138]


def validate_egm_dev_seeds(seeds: list[int]) -> list[int]:
    """Fail-closed seed guard protecting locked confirmatory and reserved R6 qualification seeds."""
    checked = validate_techtree_seeds(seeds, "lite")
    rlo, rhi = RESERVED_QUAL_RANGE
    for sv in checked:
        if rlo <= sv <= rhi:
            raise RuntimeError(f"Seed {sv} overlaps reserved R6 qualification range [{rlo}..{rhi}]")
    return checked


@dataclass(frozen=True)
class EGMParams:
    tau_r_ctx_s: float = 0.08
    r_ctx_base_hz: float = 8.0
    y_norm_hz: float = 8.0
    wta_margin: float = 0.20
    env_decay: float = 0.85
    # Unitary refractory endogenous onset detector
    evt_thr: float = 0.32
    ref_steps: int = 10          # 200 ms refractory window
    onset_lag_steps: int = 12    # 240 ms lag (clears P3 lingering r_f tail)
    # Within-sequence endogenous gate & event-gated repetition state
    tau_seq_s: float = 0.50
    g_thr: float = 0.20
    g_width: float = 0.08
    tau_hold_s: float = 4.0
    tau_gap_s: float = 0.08
    k_sw: float = 2.0
    c_rep_max: float = 4.0
    # Plateau readiness readout (separates c2 ≈ 1.88 from c3 ≈ 2.66)
    th_rep: float = 2.20
    th_width: float = 0.25
    # Persistent Hebbian transition matrix (unchanged from v3)
    eta_T: float = 2.5
    tau_T_s: float = 25.0
    yhat_wta_gain: float = 3.0
    p_pred_thr: float = 0.08
    p_pred_width: float = 0.25
    s_ch_contrast_thr: float = 1.5
    s_ch_contrast_width: float = 3.0
    s_ch_rate_thr_hz: float = 5.5
    s_ch_rate_width_hz: float = 2.5
    # Frozen electrical parameters (no g_ctx tuning)
    x_static_nostd: float = 0.65
    g_ctx_pA: float = 240.0
    g_fb: float = 0.0
    g_om_pA: float = 0.0


@dataclass
class EGMState:
    r_ctx_f: np.ndarray
    y_env: np.ndarray
    c_rep: np.ndarray
    ref_ctr: np.ndarray
    g_seq: float
    onset_buf: list[np.ndarray]
    T_mat: np.ndarray
    e_prev: np.ndarray

    @classmethod
    def zeros(cls, params: EGMParams = EGMParams()) -> "EGMState":
        return cls(
            r_ctx_f=np.zeros(4, dtype=np.float64),
            y_env=np.zeros(4, dtype=np.float64),
            c_rep=np.zeros(4, dtype=np.float64),
            ref_ctr=np.zeros(4, dtype=np.int32),
            g_seq=0.0,
            onset_buf=[np.zeros(4, dtype=np.float64) for _ in range(params.onset_lag_steps)],
            T_mat=np.zeros((4, 4), dtype=np.float64),
            e_prev=np.zeros(4, dtype=np.float64),
        )


def egm_predict(state: EGMState, params: EGMParams = EGMParams()) -> tuple[np.ndarray, np.ndarray]:
    """Pre-chunk strictly causal prediction readout ``(phi, y_hat)``."""
    phi = np.clip((state.c_rep - params.th_rep) / params.th_width, 0.0, 1.0)
    T_eff = state.T_mat.copy()
    for m in range(4):
        off = [state.T_mat[m, n] for n in range(4) if n != m]
        T_eff[m, m] = state.T_mat[m, m] * max(0.0, 1.0 - max(off))
    y_raw = np.clip(phi @ T_eff, 0.0, 1.0)
    y_sec = float(np.partition(y_raw, -2)[-2])
    y_hat = np.clip(params.yhat_wta_gain * np.maximum(0.0, y_raw - y_sec), 0.0, 1.0)
    return phi, y_hat


def egm_step(
    state: EGMState,
    r_inst: np.ndarray,
    *,
    dt_ctrl_s: float = 0.02,
    params: EGMParams = EGMParams(),
    update_T: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Advance EGM strictly causally by one ``dt_ctrl_s`` chunk (zero schedule/slot oracle).

    Returns ``(phi, y_hat, e_pos, e_neg)`` and mutates ``state`` in place.
    """
    phi, y_hat = egm_predict(state, params)
    a_rctx = math.exp(-dt_ctrl_s / params.tau_r_ctx_s)
    a_seq = math.exp(-dt_ctrl_s / params.tau_seq_s)
    a_T = math.exp(-dt_ctrl_s / params.tau_T_s)

    state.r_ctx_f = a_rctx * state.r_ctx_f + (1.0 - a_rctx) * np.asarray(r_inst, dtype=np.float64)
    r_f = state.r_ctx_f
    y_abs = np.clip(np.maximum(0.0, r_f - params.r_ctx_base_hz) / params.y_norm_hz, 0.0, 1.0)
    second_max = float(np.partition(y_abs, -2)[-2])
    y_tgt = np.clip(np.maximum(0.0, y_abs - second_max - params.wta_margin), 0.0, 1.0)
    p_pred = float(np.clip((float(np.max(y_hat)) - params.p_pred_thr) / params.p_pred_width, 0.0, 1.0))

    r_sec_other = np.array([max(r_f[k] for k in range(4) if k != n) for n in range(4)])
    s_ch = (
        np.clip((r_f - r_sec_other - params.s_ch_contrast_thr) / params.s_ch_contrast_width, 0.0, 1.0)
        * np.clip((r_f - params.s_ch_rate_thr_hz) / params.s_ch_rate_width_hz, 0.0, 1.0)
    )
    s_other = float(np.sum(s_ch)) - s_ch
    yh_max = float(np.max(y_hat))
    y_hat_dir = (y_hat / yh_max) if yh_max > 1e-6 else np.zeros(4, dtype=np.float64)
    e_pos = p_pred * np.maximum(0.0, y_tgt - y_hat)
    e_neg = p_pred * s_other * y_hat_dir
    state.e_prev = np.clip(e_pos + e_neg, 0.0, 1.0)

    if update_T:
        state.T_mat = np.clip(
            a_T * state.T_mat + params.eta_T * dt_ctrl_s * np.outer(phi, y_tgt),
            0.0,
            1.0,
        )

    # Unitary refractory endogenous onset event
    dy = y_tgt - state.y_env
    u_evt = np.zeros(4, dtype=np.float64)
    for m in range(4):
        if state.ref_ctr[m] > 0:
            state.ref_ctr[m] -= 1
        elif dy[m] >= params.evt_thr:
            u_evt[m] = 1.0
            state.ref_ctr[m] = params.ref_steps
    u_del = state.onset_buf.pop(0)
    state.onset_buf.append(u_evt)
    state.y_env = np.maximum(params.env_decay * state.y_env, y_tgt)

    # Event-gated within-sequence retention vs gap clear + delayed switch reset
    state.g_seq = max(a_seq * state.g_seq, min(1.0, float(np.sum(u_evt))))
    g_hold = float(np.clip((state.g_seq - params.g_thr) / params.g_width, 0.0, 1.0))
    rate_decay = g_hold / params.tau_hold_s + (1.0 - g_hold) / params.tau_gap_s
    a_rep_eff = math.exp(-dt_ctrl_s * rate_decay)
    u_other_del = float(np.sum(u_del)) - u_del
    switch_keep = np.maximum(0.0, 1.0 - params.k_sw * u_other_del)
    state.c_rep = np.clip(a_rep_eff * switch_keep * state.c_rep + u_del, 0.0, params.c_rep_max)
    return phi, y_hat, e_pos, e_neg


def build_variable_schedule(
    seqs: tuple[str, ...] | list[str],
    *,
    seq_start_step: int = 150,
    soa_steps: int = 25,
    stim_dur_steps: int = 5,
    gap_steps_list: list[int] | None = None,
    gap_const_steps: int = 65,
    tail_steps: int = 25,
) -> tuple[dict[int, str], list[list[int]], int]:
    """Build omission-free schedule supporting variable SOA and inter-sequence gap jitter."""
    sched: dict[int, str] = {}
    onsets: list[list[int]] = []
    t = int(seq_start_step)
    for s_i, pat in enumerate(seqs):
        seq_onsets: list[int] = []
        for p_i, ch in enumerate(pat):
            if ch not in TOK_IDX:
                raise RuntimeError(f"Omission/invalid token forbidden in FourGLO EGM: {ch!r}")
            seq_onsets.append(t)
            for k in range(stim_dur_steps):
                sched[t + k] = ch
            t += int(soa_steps) if p_i < len(pat) - 1 else int(stim_dur_steps)
        onsets.append(seq_onsets)
        if s_i < len(seqs) - 1:
            t += int(gap_steps_list[s_i % len(gap_steps_list)]) if gap_steps_list else int(gap_const_steps)
    return sched, onsets, t + int(tail_steps)


def run_adexeph_fourglo_egm_trial(
    net: AdexEphNetwork,
    *,
    seed: int,
    hab_seqs: tuple[str, ...] = AAAB_HAB,
    probe_seq: str = "AAAB",
    alpha: float = 0.02,
    stim_pA: float = 220.0,
    u_dep: float = 1.20,
    g_ctx_pA: float = 240.0,
    soa_steps: int = 25,
    gap_steps_list: list[int] | None = None,
    egm_params: EGMParams = EGMParams(),
    base_params: LiteR6Params = LiteR6Params(),
) -> dict[str, Any]:
    """Run one continuous non-reset AdexEph FourGLO trial using EGM with V1(M) afferent."""
    import jax.numpy as jnp

    if egm_params.g_om_pA != 0.0:
        raise RuntimeError(f"FourGLO EGM forbids omission current (g_om_pA={egm_params.g_om_pA})")

    all_seqs = list(hab_seqs) + [probe_seq]
    sched, onsets, n_active = build_variable_schedule(
        all_seqs,
        seq_start_step=base_params.r4.seq_start_step,
        soa_steps=soa_steps,
        stim_dur_steps=base_params.r4.stim_dur_steps,
        gap_steps_list=gap_steps_list,
    )
    if stim_pA == 0.0:
        sched = {}

    r4 = base_params.r4
    r3 = r4.r3
    r1 = r3.r1
    dt_ctrl = r1.dt_ctrl_s
    dt_ms = r1.dt_ms
    substeps = int(round((dt_ctrl * 1000.0) / dt_ms))
    ext_lam = (r1.bg_rate_hz * 1e-3) * dt_ms
    alpha_filt = math.exp(-dt_ctrl / r1.tau_readout_s)
    alpha_fast = math.exp(-dt_ctrl / r3.tau_fast_s)
    alpha_rec = math.exp(-dt_ctrl / r3.tau_rec_s)
    active_dur_s = float(n_active) * dt_ctrl
    max_ctrl_steps = int(round((active_dur_s + 7.0) / dt_ctrl))

    cfg = FixationBoatConfig(
        dt_s=dt_ctrl, beta=0.5, bound=10.0, acq_radius=1.0,
        iti_ms=r1.iti_ms, active_duration_s=active_dur_s, case="case2", start_iti=True,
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
    v1_e_ch = [net.pool_mask("V1", exc=True, channel=ch) for ch in range(N_CHANNELS)]
    pfc_d_masks = [net.pool_mask("PFC", "D", exc=True, channel=ch) for ch in range(N_CHANNELS)]
    pfc_s_x = net.pool_mask("PFC", "S", exc=True, channel=0) | net.pool_mask("PFC", "S", exc=True, channel=1)
    pfc_s_y = net.pool_mask("PFC", "S", exc=True, channel=2) | net.pool_mask("PFC", "S", exc=True, channel=3)
    exc_mask = net.is_exc
    area_e_masks = [net.pool_mask(a, exc=True) for a in net.areas]
    n_e_per_area = [int(np.sum(m)) for m in area_e_masks]
    n_v1_ch = [int(np.sum(m)) for m in v1_e_ch]
    edge_pre = net.edge_pre
    ee_edge_mask = exc_mask[edge_pre] & exc_mask[net.edge_post]
    base_i_ext = np.where(exc_mask, r1.i_bg_e_pA, r1.i_bg_pv_pA).astype(np.float32)
    w_static = np.float32(0.5 + 0.5 * egm_params.x_static_nostd)

    r_filt = np.zeros(N_CHANNELS, dtype=np.float64)
    r_fast = np.zeros(net.n_neurons, dtype=np.float64)
    x_syn = np.ones(net.n_neurons, dtype=np.float64)
    egm = EGMState.zeros(egm_params)

    active_rates_e = np.full((n_active, len(net.areas)), np.nan, dtype=np.float64)
    active_v1_ch = np.full((n_active, 4), np.nan, dtype=np.float64)
    yhat_trace = np.full((n_active, 4), np.nan, dtype=np.float64)
    eprev_trace = np.full((n_active, 4), np.nan, dtype=np.float64)
    eneg_trace = np.full(n_active, np.nan, dtype=np.float64)
    total_spikes = np.zeros(net.n_neurons, dtype=np.float64)
    active_r: list[float] = []
    completed = False
    all_finite = True

    for _ in range(max_ctrl_steps):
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
            mask = v1_m_masks[TOK_IDX[sched[cur_active]]]
            if u_dep != 0.0:
                i_ext[mask] += x_syn[mask].astype(np.float32) * np.float32(stim_pA)
            else:
                i_ext[mask] += np.float32(egm_params.x_static_nostd * stim_pA)

        w_scale = (
            np.where(ee_edge_mask, 0.5 + 0.5 * x_syn[edge_pre], 1.0).astype(np.float32)
            if u_dep != 0.0
            else np.where(ee_edge_mask, w_static, 1.0).astype(np.float32)
        )

        if g_ctx_pA != 0.0:
            ex_drv = min(1.0, float(egm.e_prev[0] + egm.e_prev[1]))
            ey_drv = min(1.0, float(egm.e_prev[2] + egm.e_prev[3]))
            if ex_drv > 0.0:
                i_ext[pfc_s_x] += np.float32(g_ctx_pA * ex_drv)
            if ey_drv > 0.0:
                i_ext[pfc_s_y] += np.float32(g_ctx_pA * ey_drv)

        _, y_hat_pre = egm_predict(egm, egm_params)
        if cur_state == TrialState.ACTIVE and 0 <= cur_active < n_active:
            yhat_trace[cur_active] = y_hat_pre
            eprev_trace[cur_active] = egm.e_prev

        state, sp_j = step_fn(state, jnp.asarray(i_ext, dtype=jnp.float32), jnp.asarray(w_scale, dtype=jnp.float32))
        sp = np.asarray(sp_j, dtype=np.float64)
        v_end = np.asarray(state["V_mV"], dtype=np.float64)
        if not (np.all(np.isfinite(sp)) and np.all(np.isfinite(v_end)) and np.all(np.isfinite(egm.T_mat))):
            all_finite = False
        sp_counts = np.sum(sp, axis=0)
        total_spikes += sp_counts
        r_inst = sp_counts / dt_ctrl
        r_fast = alpha_fast * r_fast + (1.0 - alpha_fast) * r_inst
        if u_dep != 0.0:
            x_syn = np.clip(
                1.0 - (1.0 - x_syn) * alpha_rec - float(u_dep) * x_syn * dt_ctrl * np.maximum(0.0, r_fast - r3.r_set_hz),
                r3.x_min,
                1.0,
            )

        # V1(M) afferent into strictly causal EGM tracker (zero oracle)
        r_v1m = np.array([float(np.sum(sp_counts[v1_m_masks[m]])) / (3.0 * dt_ctrl) for m in range(4)])
        _, _, _, e_neg = egm_step(egm, r_v1m, dt_ctrl_s=dt_ctrl, params=egm_params, update_T=(g_ctx_pA != 0.0))

        if cur_state == TrialState.ACTIVE and 0 <= cur_active < n_active:
            eneg_trace[cur_active] = float(np.sum(e_neg))
            for ai in range(len(net.areas)):
                active_rates_e[cur_active, ai] = float(np.sum(sp_counts[area_e_masks[ai]])) / (n_e_per_area[ai] * dt_ctrl)
            for ch in range(4):
                active_v1_ch[cur_active, ch] = float(np.sum(sp_counts[v1_e_ch[ch]])) / (n_v1_ch[ch] * dt_ctrl)

        r_pfc = np.array([float(np.sum(sp[:, pfc_d_masks[ch]])) / (3.0 * dt_ctrl) for ch in range(N_CHANNELS)])
        r_filt = alpha_filt * r_filt + (1.0 - alpha_filt) * r_pfc
        act = (
            np.zeros(2, dtype=np.float64)
            if cur_state == TrialState.ITI
            else -r1.motor_gain * np.array([r_filt[0] - r_filt[1], r_filt[2] - r_filt[3]], dtype=np.float64)
        )
        obs, info = env.step(act)
        if info["state"] == TrialState.ACTIVE:
            active_r.append(float(info["r"]))
        if info["event"] == "COMPLETED":
            completed = True
            break

    s0 = onsets[-1][3]
    s1 = s0 + base_params.evoked_window_steps
    p4_ch = TOK_IDX[probe_seq[3]]
    total_dur_s = max(dt_ctrl, float(len(active_r)) * dt_ctrl + r1.iti_ms * 1e-3)
    max_p3_eneg = float(
        max(np.nanmax(eneg_trace[onsets[s_i][2] : onsets[s_i][2] + 12]) for s_i in range(1, len(onsets)))
    ) if completed else float("nan")
    return {
        "completed": completed,
        "aborts": int(env.n_aborted),
        "all_finite": all_finite,
        "err": float(np.mean(active_r)) if active_r else float("nan"),
        "max_r_50": float(max(active_r[50:])) if len(active_r) > 50 else float("nan"),
        "max_cell_rate_hz": float(np.max(total_spikes) / total_dur_s),
        "ev": {a: float(np.mean(active_rates_e[s0:s1, ai])) if completed else float("nan") for ai, a in enumerate(net.areas)},
        "v1_ch": float(np.mean(active_v1_ch[s0:s1, p4_ch])) if completed else float("nan"),
        "T_mat": egm.T_mat.tolist(),
        "yhat_max_ev": float(np.mean(np.max(yhat_trace[s0:s1], axis=1))) if completed else float("nan"),
        "eprev_sum_ev": float(np.mean(np.sum(eprev_trace[s0:s1], axis=1))) if completed else float("nan"),
        "pre_p4_yhat": float(np.max(yhat_trace[s0 - 1])) if completed else float("nan"),
        "max_p3_eneg": max_p3_eneg,
    }
