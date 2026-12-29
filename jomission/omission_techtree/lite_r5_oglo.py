"""Tier 1 Lite (3-area V1->V4->PFC) Rung 5: Continuous Non-Reset Omission GLO (AdexEph TFNE + sSTD + Hebbian T + Damped Resonator Bank).

Reuses the exact frozen Lite R1/R2/R3/R4 v2 network, ``LiteR4Params``, and
``build_jitted_adexeph_sstd_stepper`` with ONE principal delta:
a strictly causal, PFC(M)-local endogenous damped resonator bank (K = 5 log-spaced
periods 0.32..0.80 s) with online Hebbian tempo weights producing temporal expectation
``p_temp in [0, 1]`` and identity-specific omission negative prediction error:

    e_om[m] = p_temp * (1.0 - y_any_prev) * max(0.0, y_hat[m] - y_tgt_prev[m])

evaluated pre-chunk from current pre-chunk ``p_temp``/``y_hat`` and strictly causal
``t - 1`` ``PFC(M)`` activity ``y_tgt_prev``.

``w_scale`` remains 100% identical to frozen Lite R3/R4 so the foveal gaze relay is
never attenuated. Setting ``g_om_pA = 0.0`` leaves ``i_ext``, ``w_scale``, ``T_mat``,
``e_prev``, spikes, and ``V_mV`` bit-for-bit identical to frozen Lite R4 v2.

Author: HN
"""
from __future__ import annotations

import concurrent.futures
import json
import math
import multiprocessing
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from jomission.fixation_boat.env import FixationBoatConfig, FixationBoatEnv, TrialState
from jomission.omission_techtree.adexeph_tfne import (
    N_CHANNELS,
    AdexEphNetwork,
    build_adexeph_network,
    validate_techtree_seeds,
)
from jomission.omission_techtree.lite_r1_fixation import (
    OI_BLUE,
    OI_GREEN,
    OI_ORANGE,
    OI_SKY,
    OI_VERMILION,
    _exact_sign_flip_p,
    _mean_pairwise_corr,
    _start_pos_from_seed,
    _summary_stats,
    run_spontaneous_1s,
)
from jomission.omission_techtree.lite_r4_glo import (
    LiteR4Params,
    _get_cached_stepper,
    _rel_fig_path,
)

LITE_R5_DEV_SEEDS_10: list[int] = list(range(14171, 14181))
LITE_R5_V2_DEV_SEEDS_10: list[int] = list(range(14181, 14191))
LITE_R5_V3_DEV_SEEDS_10: list[int] = list(range(14191, 14201))
LITE_R5_V4_DEV_SEEDS_20: list[int] = list(range(14201, 14221))
LITE_R5_V5_DEV_SEEDS_20: list[int] = list(range(14221, 14241))
LITE_R5_V6_DEV_SEEDS_20: list[int] = list(range(14241, 14261))
LITE_R5_V7_DEV_SEEDS_20: list[int] = list(range(14261, 14281))
LITE_R5_V8_DEV_SEEDS_20: list[int] = list(range(14281, 14301))
LITE_R5_V9_DEV_SEEDS_20: list[int] = list(range(14301, 14321))

JITTER_OFFSETS: dict[int, tuple[int, int, int, int]] = {
    0: (0, 33, 52, 86),
    1: (0, 17, 51, 70),
    2: (0, 35, 53, 84),
    3: (0, 18, 49, 82),
    4: (0, 18, 52, 75),
}

# (name, hab_pattern, probe_pattern, jitter, stim_active, alpha, g_ctx_pA, g_fb, g_om_pA)
OGLO_CONDITIONS: tuple[tuple[str, str, str, bool, bool, float, float, float, float], ...] = (
    ("AAAA_omit", "AAAA", "AAA_", False, True, 0.02, 640.0, 0.25, 400.0),
    ("AAAB_omit", "AAAB", "AAA_", False, True, 0.02, 640.0, 0.25, 400.0),
    ("AAA__std", "AAA_", "AAA_", False, True, 0.02, 640.0, 0.25, 400.0),
    ("AAAA_std", "AAAA", "AAAA", False, True, 0.02, 640.0, 0.25, 400.0),
    ("AAAA_dev", "AAAA", "AAAB", False, True, 0.02, 640.0, 0.25, 400.0),
    ("AAAA_jitter_omit", "AAAA", "AAA_", True, True, 0.02, 640.0, 0.25, 400.0),
    ("AAAA_coomit", "AAA_", "____", False, True, 0.02, 640.0, 0.25, 400.0),
    ("NoStim", "____", "____", False, False, 0.02, 640.0, 0.25, 400.0),
    ("C0_AAAA_omit", "AAAA", "AAA_", False, True, 0.02, 0.0, 0.0, 400.0),
    ("C0_AAAB_omit", "AAAB", "AAA_", False, True, 0.02, 0.0, 0.0, 400.0),
    ("Alpha0_AAAA_omit", "AAAA", "AAA_", False, True, 0.0, 640.0, 0.25, 400.0),
    ("Alpha0_AAA__std", "AAA_", "AAA_", False, True, 0.0, 640.0, 0.25, 400.0),
)
OGLO_COND_NAMES: tuple[str, ...] = tuple(c[0] for c in OGLO_CONDITIONS)
DT005_COND_NAMES: tuple[str, ...] = ("AAAA_omit", "AAAB_omit", "AAAA_jitter_omit", "AAAA_coomit", "NoStim")


@dataclass(frozen=True)
class LiteR5Params:
    r4: LiteR4Params = LiteR4Params()
    # Omission readout window: [40, 200) ms post-probe P4 onset -> [807..815)
    om_win_offset_steps: int = 2
    om_win_len_steps: int = 8
    # Endogenous damped resonator bank (K = 5, 1.25..3.125 Hz) — proven v1 resonator params
    osc_periods_s: tuple[float, ...] = (0.32, 0.40, 0.50, 0.64, 0.80)
    damping_cycles: float = 1.6
    kappa_osc: float = 0.55
    eta_osc: float = 10.0
    th_temp: float = 0.12
    th_temp_width: float = 0.25
    # Entrainment-confidence readout gate on Hebbian tempo weights w_osc (v6: zero at <=0.25, full 1.0 at >=0.30)
    w_conc_thr: float = 0.05
    w_conc_width: float = 0.05
    # Optional causal lag on p_temp before e_om comparator (0 = exact v1 timing)
    om_lag_steps: int = 0
    # Supralinear dendritic coincidence threshold on e_om (v7: 0.05 paired with causal s_veto)
    e_om_thr: float = 0.05
    # Causal sensory-presence veto gain on max(y_any_prev, sum(y_env)) (v7: 4.0 eliminates present-tone leak)
    veto_gain: float = 4.0
    # Symmetric omission negative prediction-error current on PFC(S, m) (pA) — v8 paired with s_veto
    g_om_pA: float = 600.0

    @property
    def om_win_start(self) -> int:
        return self.r4.probe_p4_step + self.om_win_offset_steps

    @property
    def om_win_end(self) -> int:
        return self.om_win_start + self.om_win_len_steps


def build_oglo_schedule(
    params: LiteR5Params,
    hab_pattern: str,
    probe_pattern: str,
    *,
    jitter: bool = False,
) -> dict[int, str]:
    """Map active_step -> stimulus identity ('A' or 'B') for 4 hab + 1 probe sequence."""
    p4 = params.r4
    sched: dict[int, str] = {}
    for s_idx in range(p4.n_hab_seqs + 1):
        pat = hab_pattern if s_idx < p4.n_hab_seqs else probe_pattern
        base = p4.seq_start_step + s_idx * p4.seq_period_steps
        offs = JITTER_OFFSETS[s_idx] if jitter else tuple(i * p4.soa_steps for i in range(4))
        for p_idx, ch in enumerate(pat):
            if ch in ("A", "B"):
                start = base + offs[p_idx]
                for d in range(p4.stim_dur_steps):
                    sched[start + d] = ch
    return sched


def run_adexeph_oglo_trial(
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
    params: LiteR5Params = LiteR5Params(),
    dt_ms_override: float | None = None,
    record_trace: bool = False,
    active_duration_override_s: float | None = None,
) -> dict[str, Any]:
    """Run one continuous non-reset 16.6 s ACTIVE AdexEph OGLO trial."""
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
    max_total_s = active_dur_s + 7.0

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

    # R5 endogenous damped resonator bank + conduction-matched p_temp FIFO + causal t-1 PFC(M) activity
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

        # Pre-chunk frozen R4 Hebbian transition memory readout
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

        # Pre-chunk R5 endogenous temporal expectation & conduction-matched negative prediction error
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

        # Post-chunk causal sSTD update (identical to frozen Lite R3/R4)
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

        # Post-chunk causal PFC(M) onset-plateau + Hebbian T[m, n] update (frozen R4)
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

        # Post-chunk R5 endogenous damped resonator bank + Hebbian tempo weights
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
        "om_hz": {a: _safe_mean(active_rates_e[om_s:om_e, ai]) for ai, a in enumerate(net.areas)},
        "ev_r4_hz": {a: _safe_mean(active_rates_e[p4_step:r4_end, ai]) for ai, a in enumerate(net.areas)},
        "pre_p4_hz": {a: _safe_mean(active_rates_e[pre_start:p4_step, ai]) for ai, a in enumerate(net.areas)},
        "pfcs_a_om_hz": pfcs_a_om,
        "pfcs_b_om_hz": pfcs_b_om,
        "id_bias_om_hz": float(pfcs_a_om - pfcs_b_om),
        "p_temp_om_mean": _safe_mean(ptemp_trace[om_s:om_e]),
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


def _run_seed_bundle(args: tuple[int, LiteR5Params]) -> dict[str, Any]:
    """Worker executing all 12 paired CRN conditions for one seed on CPU."""
    import os
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    seed, params = args
    net = build_adexeph_network("lite")
    out: dict[str, Any] = {"seed": int(seed)}
    for cname, hab, prb, jit, stim_on, alpha, g_ctx, g_fb, _g_om in OGLO_CONDITIONS:
        out[cname] = run_adexeph_oglo_trial(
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
        )
    return out


def _run_dt005_seed(args: tuple[int, LiteR5Params]) -> dict[str, Any]:
    import os
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    seed, params = args
    net = build_adexeph_network("lite")
    cond_map = {c[0]: c for c in OGLO_CONDITIONS}
    res: dict[str, Any] = {}
    for cname in DT005_COND_NAMES:
        _, hab, prb, jit, stim_on, alpha, g_ctx, g_fb, _g_om = cond_map[cname]
        res[cname] = run_adexeph_oglo_trial(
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
            dt_ms_override=0.05,
        )
    return res


def _exact_sign_flip_p_fast(values: np.ndarray) -> float:
    """Vectorized exact two-sided paired sign-flip p-value (matches _exact_sign_flip_p bit-for-bit)."""
    d = np.asarray(values, dtype=np.float64)
    if d.size == 0 or not np.all(np.isfinite(d)):
        return float("nan")
    n = int(d.size)
    obs = abs(float(np.mean(d)))
    if obs == 0.0:
        return 1.0
    total = 1 << n
    thr = obs - 1e-12
    if n <= 12:
        idx = np.arange(total, dtype=np.uint32)[:, None]
        bits = (idx >> np.arange(n, dtype=np.uint32)) & 1
        signs = np.where(bits == 1, 1.0, -1.0)
        stats = np.abs((signs @ d) / n)
        return float(np.sum(stats >= thr) / total)
    # Chunked exact enumeration for 12 < n <= 20 (16384 signs per chunk)
    chunk = 16384
    shifts = np.arange(n, dtype=np.uint32)
    ge = 0
    for start in range(0, total, chunk):
        end = min(total, start + chunk)
        idx = np.arange(start, end, dtype=np.uint32)[:, None]
        bits = (idx >> shifts) & 1
        signs = np.where(bits == 1, 1.0, -1.0)
        stats = np.abs((signs @ d) / n)
        ge += int(np.sum(stats >= thr))
    return float(ge / total)


def _paired_contrast(vals_a: list[float], vals_b: list[float]) -> dict[str, Any]:
    d = np.asarray(vals_a, dtype=np.float64) - np.asarray(vals_b, dtype=np.float64)
    p_sf = _exact_sign_flip_p_fast(d)
    return {
        "diff": _summary_stats(d.tolist()),
        "n_pos": int(np.sum(d > 0.0)),
        "p_sf": p_sf,
    }


def _verify_r4_cross_path_parity(net: AdexEphNetwork, seed: int, params: LiteR5Params) -> dict[str, Any]:
    """True cross-path parity check: run_adexeph_oglo_trial(g_om_pA=0.0) == run_adexeph_glo_trial()."""
    from jomission.omission_techtree.lite_r4_glo import run_adexeph_glo_trial

    # Short 1.0 s timeline to keep check fast and exact
    p4 = params.r4
    r4_ref = run_adexeph_glo_trial(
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
    )
    r5_zero = run_adexeph_oglo_trial(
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
    # Compare stimulated AAAA_std as well (full 16.6 s) to verify exact T_mat, y_hat, e_prev, rates
    r4_st = run_adexeph_glo_trial(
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
    )
    r5_st = run_adexeph_oglo_trial(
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


def generate_r5_v0_to_v3_figures(
    net: AdexEphNetwork,
    params: LiteR5Params,
    fig_dir: Path,
    receipt: dict[str, Any],
    spont: dict[str, Any],
    tr_ao: dict[str, Any],
    tr_bo: dict[str, Any],
    tr_jit: dict[str, Any],
    tr_ns: dict[str, Any],
) -> dict[str, str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}
    rep_seed = int(receipt["seeds"][0])

    # V0: Architecture & Damped Resonator Bank schematic + ephaptic kernel
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11.8, 4.5), gridspec_kw={"width_ratios": [1.4, 1.0]})
    ax0.set_xlim(-0.5, 4.15)
    ax0.set_ylim(-0.65, 3.55)
    ax0.axis("off")
    ax0.set_title("V0: Lite R5 AdexEph + sSTD + Hebbian T + Resonator Bank (N = 135)", fontsize=10.2, fontweight="bold")
    area_x = [0.4, 1.7, 3.0]
    layer_y = {"D": 0.45, "M": 1.45, "S": 2.45}
    for ai, aname in enumerate(net.areas):
        ax0.text(area_x[ai], 3.05, aname, ha="center", va="center", fontsize=11, fontweight="bold")
        for lname, ly in layer_y.items():
            fc = "#e8f1f8" if lname != "S" else "#f4f7fb"
            rect = plt.Rectangle((area_x[ai] - 0.38, ly - 0.28), 0.76, 0.56, facecolor=fc, edgecolor=OI_BLUE, lw=1.2)
            ax0.add_patch(rect)
            ax0.text(area_x[ai], ly, f"{lname}\n12E / 3PV", ha="center", va="center", fontsize=7.5)
        ax0.annotate("", xy=(area_x[ai], layer_y["S"] - 0.28), xytext=(area_x[ai], layer_y["M"] + 0.28),
                     arrowprops=dict(arrowstyle="->", color=OI_BLUE, lw=1.3))
        ax0.annotate("", xy=(area_x[ai] + 0.14, layer_y["D"] + 0.28), xytext=(area_x[ai] + 0.14, layer_y["S"] - 0.28),
                     arrowprops=dict(arrowstyle="->", color=OI_BLUE, lw=1.3))
    for ai in range(2):
        ax0.annotate("", xy=(area_x[ai + 1] - 0.38, layer_y["M"]), xytext=(area_x[ai] + 0.38, layer_y["S"]),
                     arrowprops=dict(arrowstyle="->", color=OI_GREEN, lw=1.5))
        ax0.annotate("", xy=(area_x[ai] + 0.38, layer_y["D"]), xytext=(area_x[ai + 1] - 0.38, layer_y["D"]),
                     arrowprops=dict(arrowstyle="->", color=OI_ORANGE, lw=1.2, ls="--"))
    ax0.annotate("A:(0,1) / B:(2,3)\n+220 pA", xy=(area_x[0] - 0.38, layer_y["M"]), xytext=(-0.45, layer_y["M"] + 0.65),
                 fontsize=7.3, color=OI_VERMILION, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=OI_VERMILION, lw=1.3))
    ax0.annotate(f"e_om\n(g_om={params.g_om_pA:.0f} pA)", xy=(area_x[2] + 0.38, layer_y["S"]),
                 xytext=(area_x[2] + 0.56, layer_y["S"] + 0.38), ha="left", va="bottom",
                 fontsize=7.1, color=OI_VERMILION, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=OI_VERMILION, lw=1.4))
    ax0.text(1.6, -0.22,
             "K=5 damped resonators (0.32–0.80 s, τ=1.6 cyc) · e_om = p_temp·(1−y_any_prev)·max(0, y_hat−y_tgt_prev) · 0 oracle flags",
             ha="center", va="center", fontsize=7.2, color="#333333")

    k = net.eph_kernel
    exc_dst = net.is_exc[k["dst"]]
    ax1.scatter(k["src"][exc_dst], k["dst"][exc_dst], s=6, color=OI_BLUE, alpha=0.55, label="E targets (108)")
    ax1.scatter(k["src"][~exc_dst], k["dst"][~exc_dst], s=6, color=OI_VERMILION, alpha=0.55, label="PV targets (27)")
    ax1.set_title(f"Ephaptic Kernel (0 cross-area / {k['src'].size} pairs)", fontsize=10, fontweight="bold")
    ax1.set_xlabel("Source neuron index")
    ax1.set_ylabel("Target neuron index")
    ax1.set_xlim(0, net.n_neurons)
    ax1.set_ylim(0, net.n_neurons)
    for b in (45, 90):
        ax1.axvline(b, color="#999999", ls=":", lw=0.8)
        ax1.axhline(b, color="#999999", ls=":", lw=0.8)
    ax1.legend(loc="upper left", fontsize=8, frameon=True)
    fig.tight_layout()
    p0 = fig_dir / "lite_r5_v0_schematic.png"
    fig.savefig(p0, dpi=180, bbox_inches="tight")
    plt.close(fig)
    paths["V0"] = _rel_fig_path(p0)

    # V1: 1.0 s spontaneous raster (uses spont["spikes"] and spont["V_mV_corr"])
    fig, ax = plt.subplots(figsize=(9.5, 4.0))
    sp_arr = np.asarray(spont["spikes"], dtype=np.float64)
    t_idx, n_idx = np.where(sp_arr > 0)
    t_ms = t_idx * params.r4.r3.r1.dt_ms
    exc_pts = net.is_exc[n_idx]
    ax.scatter(t_ms[exc_pts], n_idx[exc_pts], s=3, color=OI_BLUE, alpha=0.75, label="E (108)")
    ax.scatter(t_ms[~exc_pts], n_idx[~exc_pts], s=4, color=OI_VERMILION, alpha=0.85, label="PV (27)")
    for b in (45, 90):
        ax.axhline(b, color="#777777", ls="--", lw=0.8)
    ax.set_yticks([22, 67, 112])
    ax.set_yticklabels(["V1", "V4", "PFC"])
    ax.set_xlabel("Time (ms, dt = 0.1 ms)")
    ax.set_ylabel("Area (neuron index)")
    ax.set_title(
        f"V1: Spontaneous 1.0 s Raster (α = 0.02, seed = {rep_seed}, max = {spont['max_cell_rate_hz']:.1f} Hz, v_corr = {spont['V_mV_corr']:.4f})",
        fontsize=10, fontweight="bold",
    )
    ax.legend(loc="upper right", fontsize=8, frameon=True)
    fig.tight_layout()
    p1 = fig_dir / "lite_r5_v1_spont_raster.png"
    fig.savefig(p1, dpi=180, bbox_inches="tight")
    plt.close(fig)
    paths["V1"] = _rel_fig_path(p1)

    # V2: Continuous 16.6 s closed-loop trace with SEPARATE per-arm time axes
    dt_c = params.r4.r3.r1.dt_ctrl_s
    t_ao = np.arange(len(tr_ao["trace"]["r"])) * dt_c
    t_bo = np.arange(len(tr_bo["trace"]["r"])) * dt_c
    t_jt = np.arange(len(tr_jit["trace"]["r"])) * dt_c
    t_ns = np.arange(len(tr_ns["trace"]["r"])) * dt_c

    fig, (ax_r, ax_p, ax_e) = plt.subplots(3, 1, figsize=(10.8, 7.0), sharex=False)
    ax_r.plot(t_ao, tr_ao["trace"]["r"], color=OI_BLUE, lw=1.1, label="AAAA_omit")
    ax_r.plot(t_bo, tr_bo["trace"]["r"], color=OI_VERMILION, lw=1.0, alpha=0.85, label="AAAB_omit")
    ax_r.plot(t_jt, tr_jit["trace"]["r"], color=OI_ORANGE, lw=0.9, ls="--", alpha=0.8, label="Jitter_omit")
    ax_r.plot(t_ns, tr_ns["trace"]["r"], color=OI_GREEN, lw=0.9, ls=":", alpha=0.85, label="NoStim")
    ax_r.axhline(1.0, color="#444444", ls="--", lw=0.8)
    ax_r.set_ylabel("Radius |p|")
    ax_r.set_title(f"V2: Continuous Non-Reset Closed-Loop OGLO (seed = {rep_seed}, 0 aborts)", fontsize=10.5, fontweight="bold")
    ax_r.legend(loc="upper right", fontsize=7.5, ncol=4, frameon=True)

    ax_p.plot(t_ao, tr_ao["trace"]["p_temp"], color=OI_BLUE, lw=1.1, label="AAAA_omit p_temp")
    ax_p.plot(t_bo, tr_bo["trace"]["p_temp"], color=OI_VERMILION, lw=1.0, alpha=0.8, label="AAAB_omit p_temp")
    ax_p.plot(t_jt, tr_jit["trace"]["p_temp"], color=OI_ORANGE, lw=1.0, ls="--", label="Jitter_omit p_temp")
    ax_p.plot(t_ns, tr_ns["trace"]["p_temp"], color=OI_GREEN, lw=0.9, ls=":", label="NoStim p_temp")
    ax_p.set_ylabel("Tempo p_temp")
    ax_p.set_ylim(-0.05, 1.10)
    ax_p.legend(loc="upper left", fontsize=7.5, ncol=4, frameon=True)

    eo_ao = tr_ao["trace"]["e_om"]
    eo_bo = tr_bo["trace"]["e_om"]
    ax_e.plot(t_ao, eo_ao[:, 0], color=OI_BLUE, lw=1.1, label="AAAA_omit e_om[A]")
    ax_e.plot(t_ao, eo_ao[:, 1], color=OI_SKY, lw=0.9, ls="--", label="AAAA_omit e_om[B]")
    ax_e.plot(t_bo, eo_bo[:, 0], color=OI_ORANGE, lw=0.9, ls=":", label="AAAB_omit e_om[A]")
    ax_e.plot(t_bo, eo_bo[:, 1], color=OI_VERMILION, lw=1.1, label="AAAB_omit e_om[B]")
    ax_e.set_ylabel("Omission PE e_om")
    ax_e.set_xlabel("Trial time (s, incl. ITI + ACQUISITION)")
    ax_e.set_ylim(-0.05, 1.05)
    ax_e.legend(loc="upper left", fontsize=7.5, ncol=4, frameon=True)

    fig.tight_layout()
    p2 = fig_dir / "lite_r5_v2_closed_loop.png"
    fig.savefig(p2, dpi=180, bbox_inches="tight")
    plt.close(fig)
    paths["V2"] = _rel_fig_path(p2)

    # V3: Multi-seed OGLO Summary Atlas (3 panels)
    n_seeds = len(receipt["seeds"])
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4))
    cond_s = receipt["conditions"]

    # Panel A: Temporal expectation p_temp across conditions
    ax = axes[0]
    p_keys = ["AAAA_std", "AAAA_omit", "AAAB_omit", "AAA__std", "AAAA_jitter_omit", "AAAA_coomit", "NoStim"]
    p_lbls = ["AAAA\nstd", "AAAA\nomit", "AAAB\nomit", "AAA_\nstd*", "Jitter\nomit", "Co-\nomit", "No\nStim"]
    xp = np.arange(len(p_keys))
    p_cols = [OI_SKY, OI_BLUE, OI_VERMILION, OI_ORANGE, "#888888", "#bbbbbb", OI_GREEN]
    ax.bar(xp, [cond_s[k]["p_temp_om_mean"]["mean"] for k in p_keys], 0.68,
           yerr=[cond_s[k]["p_temp_om_mean"]["se"] for k in p_keys], capsize=3, color=p_cols)
    ax.set_xticks(xp)
    ax.set_xticklabels(p_lbls, fontsize=7.4)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Mean p_temp ([40, 200) ms)")
    ax.set_title(f"A. Tempo Entrainment (n = {n_seeds})", fontsize=10, fontweight="bold")

    # Panel B: PFC & V1 rates across omission vs controls
    ax = axes[1]
    r_keys = ["AAAA_omit", "AAAB_omit", "AAA__std", "AAAA_jitter_omit", "AAAA_coomit", "NoStim", "C0_AAAA_omit", "AAAA_dev"]
    r_lbls = ["AAAA\nomit", "AAAB\nomit", "AAA_\nstd*", "Jitter", "Co-\nomit", "No\nStim", "C0\nomit", "AAAA\ndev"]
    xr = np.arange(len(r_keys))
    ax.bar(xr - 0.19, [cond_s[k]["om_hz"]["PFC"]["mean"] for k in r_keys], 0.38,
           yerr=[cond_s[k]["om_hz"]["PFC"]["se"] for k in r_keys], capsize=2.5, color=OI_BLUE, label="PFC E")
    ax.bar(xr + 0.19, [cond_s[k]["om_hz"]["V1"]["mean"] for k in r_keys], 0.38,
           yerr=[cond_s[k]["om_hz"]["V1"]["se"] for k in r_keys], capsize=2.5, color=OI_GREEN, label="V1 E")
    ax.set_xticks(xr)
    ax.set_xticklabels(r_lbls, fontsize=7.0)
    ax.set_ylabel("Mean E rate (Hz, [40, 200) ms)")
    ax.set_title("B. Omission & Control Rates", fontsize=10, fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.5, frameon=True)

    # Panel C: Identity-selective PFC(S) bias (A - B)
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

    fig.suptitle(f"V3: Tier 1 Lite Rung 5 (fixation oglo) — {n_seeds}-Seed Summary Atlas (*AAA__std un-gated boundary)",
                 fontsize=10.6, fontweight="bold", y=1.02)
    fig.tight_layout()
    p3 = fig_dir / "lite_r5_v3_atlas.png"
    fig.savefig(p3, dpi=180, bbox_inches="tight")
    plt.close(fig)
    paths["V3"] = _rel_fig_path(p3)
    return paths


def run_lite_r5_qualification(
    *,
    seeds: list[int] | None = None,
    fig_dir: Path | None = None,
    receipt_path: Path | None = None,
    params: LiteR5Params = LiteR5Params(),
    max_workers: int = 6,
    n_dt005_seeds: int = 6,
) -> dict[str, Any]:
    """Execute full 10-seed Tier 1 Lite Rung 5 qualification and evaluate gates R5-G1..R5-G6."""
    import jax
    import jaxfne

    t_start = time.perf_counter()
    use_seeds = validate_techtree_seeds(seeds if seeds is not None else LITE_R5_DEV_SEEDS_10, tier="lite")
    net = build_adexeph_network("lite")

    # R5-G1: True cross-path bitwise parity vs frozen Lite R4 at g_om_pA == 0.0
    parity = _verify_r4_cross_path_parity(net, seed=use_seeds[0], params=params)

    # Parallel 10-seed execution across spawned CPU workers
    if max_workers > 1 and len(use_seeds) > 1:
        ctx = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(max_workers=int(max_workers), mp_context=ctx) as ex:
            bundles = list(ex.map(_run_seed_bundle, [(s, params) for s in use_seeds]))
    else:
        bundles = [_run_seed_bundle((s, params)) for s in use_seeds]

    dt005_seeds = use_seeds[: int(n_dt005_seeds)]
    if max_workers > 1 and len(dt005_seeds) > 1:
        ctx = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(max_workers=min(int(max_workers), len(dt005_seeds)), mp_context=ctx) as ex:
            dt005_raw = list(ex.map(_run_dt005_seed, [(s, params) for s in dt005_seeds]))
    else:
        dt005_raw = [_run_dt005_seed((s, params)) for s in dt005_seeds]

    # Summarize all 12 conditions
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

    # NoStim stationarity
    ns_recs = [b["NoStim"] for b in bundles]
    ns_drift_e = {a: _summary_stats([r["stationarity_drift_e_hz"][a] for r in ns_recs]) for a in net.areas}

    # Pre-P4 future-stimulus leakage check
    leak_omit = max(
        abs(b["AAAA_omit"]["pre_p4_hz"][a] - b["AAAA_std"]["pre_p4_hz"][a])
        for b in bundles for a in net.areas
    )
    leak_dev = max(
        abs(b["AAAA_dev"]["pre_p4_hz"][a] - b["AAAA_std"]["pre_p4_hz"][a])
        for b in bundles for a in net.areas
    )

    # Helper to extract per-seed lists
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
        "ephaptic_pfc_aaaa_omit_diff": _paired_contrast(_col("AAAA_omit", lambda r: r["om_hz"]["PFC"]), _col("Alpha0_AAAA_omit", lambda r: r["om_hz"]["PFC"])),
        "ephaptic_pfc_aaa__std_diff": _paired_contrast(_col("AAA__std", lambda r: r["om_hz"]["PFC"]), _col("Alpha0_AAA__std", lambda r: r["om_hz"]["PFC"])),
    }

    # dt = 0.05 ms summary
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

    # Repeat-run determinism check (AAAA_omit, use_seeds[0])
    rep_ref = bundles[0]["AAAA_omit"]
    rep_run = run_adexeph_oglo_trial(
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

    # Gates R5-G1..R5-G6 (exact frozen pre-exec rules from SPEC_LITE_R5_OGLO.md)
    total_aborts = sum(cond_stats[c]["total_aborts"] for c in OGLO_COND_NAMES)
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
    receipt: dict[str, Any] = {
        "schema": "techtree_lite_r5_oglo_v9",
        "tier": "lite",
        "rung": "R5_fixation_oglo",
        "mechanism": "sSTD_plus_hebbian_T_plus_damped_resonator_bank_cent_sveto",
        "parent_commit": "4d8767b0",
        "parent_negative_receipts": [
            "works/fixation-oglo/data/techtree_lite_r5_oglo_v1.json",
            "works/fixation-oglo/data/techtree_lite_r5_oglo_v2.json",
            "works/fixation-oglo/data/techtree_lite_r5_oglo_v3.json",
            "works/fixation-oglo/data/techtree_lite_r5_oglo_v4.json",
            "works/fixation-oglo/data/techtree_lite_r5_oglo_v5.json",
            "works/fixation-oglo/data/techtree_lite_r5_oglo_v6.json",
            "works/fixation-oglo/data/techtree_lite_r5_oglo_v7.json",
            "works/fixation-oglo/data/techtree_lite_r5_oglo_v8.json",
        ],
        "areas": list(net.areas),
        "n_neurons": int(net.n_neurons),
        "eph_kernel_pairs": int(net.eph_kernel["src"].size),
        "eph_cross_area_edges": int(net.eph_cross_area_edges),
        "jaxfne_version": str(jaxfne.__version__),
        "jax_version": str(jax.__version__),
        "platform": str(jax.default_backend()),
        "empirical_omission_data_accessed": False,
        "seeds": [int(s) for s in use_seeds],
        "params": {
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
            "om_win_steps": [params.om_win_start, params.om_win_end],
            "r4_win_steps": [p4.probe_p4_step, p4.probe_p4_step + p4.evoked_window_steps],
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
        "all_psth_complete": bool(all_psth_ok),
        "max_pre_p4_leak_hz": float(max_pre_p4_leak),
        "pre_p4_leak_omit_minus_std_hz": float(leak_omit),
        "pre_p4_leak_dev_minus_std_hz": float(leak_dev),
        "conditions": cond_stats,
        "no_stim_stationarity_drift_e_hz": ns_drift_e,
        "contrasts": contrasts,
        "dt_005_check": dt005_summary,
        "repeat_run_check": repeat_check,
        "all_finite": bool(all_fin),
        "gates": {
            "R5-G1_parity_psth_aborts_and_zero_leak": g1,
            "R5-G2_admissibility_bounds_and_stationarity": g2,
            "R5-G3_continuous_16s_fixation": g3,
            "R5-G4_oglo_dissociation_and_compat": g4,
            "R5-G4a_tempo_entrainment_specificity": g4a,
            "R5-G4b_omission_vs_controls_and_v1_silence": g4b,
            "R5-G4c_identity_flip_and_c0_collapse": g4c,
            "R5-G4d_r4_glo_backward_compat": g4d,
            "R5-G5_dt005_and_determinism": g5,
            "R5-G6_visualizations_generated": False,
        },
        "visualization": {},
        "passed": False,
    }

    # Save receipt BEFORE plotting so a plotting error never loses compute results
    if receipt_path is not None:
        receipt_path.parent.mkdir(parents=True, exist_ok=True)
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    if fig_dir is not None:
        r1 = p4.r3.r1
        spont = run_spontaneous_1s(net, seed=use_seeds[0], alpha=0.02, params=r1)
        tr_ao = run_adexeph_oglo_trial(net, seed=use_seeds[0], hab_pattern="AAAA", probe_pattern="AAA_", jitter=False, alpha=0.02, stim_pA=p4.stim_pA, u_dep=p4.r3.u_dep, g_ctx_pA=p4.g_ctx_pA, g_fb=p4.g_fb, g_om_pA=params.g_om_pA, params=params, record_trace=True)
        tr_bo = run_adexeph_oglo_trial(net, seed=use_seeds[0], hab_pattern="AAAB", probe_pattern="AAA_", jitter=False, alpha=0.02, stim_pA=p4.stim_pA, u_dep=p4.r3.u_dep, g_ctx_pA=p4.g_ctx_pA, g_fb=p4.g_fb, g_om_pA=params.g_om_pA, params=params, record_trace=True)
        tr_jit = run_adexeph_oglo_trial(net, seed=use_seeds[0], hab_pattern="AAAA", probe_pattern="AAA_", jitter=True, alpha=0.02, stim_pA=p4.stim_pA, u_dep=p4.r3.u_dep, g_ctx_pA=p4.g_ctx_pA, g_fb=p4.g_fb, g_om_pA=params.g_om_pA, params=params, record_trace=True)
        tr_ns = run_adexeph_oglo_trial(net, seed=use_seeds[0], hab_pattern="____", probe_pattern="____", jitter=False, alpha=0.02, stim_pA=0.0, u_dep=p4.r3.u_dep, g_ctx_pA=p4.g_ctx_pA, g_fb=p4.g_fb, g_om_pA=params.g_om_pA, params=params, record_trace=True)
        vpaths = generate_r5_v0_to_v3_figures(net, params, fig_dir, receipt, spont, tr_ao, tr_bo, tr_jit, tr_ns)
        receipt["visualization"] = vpaths
        receipt["gates"]["R5-G6_visualizations_generated"] = bool(len(vpaths) == 4)

    receipt["passed"] = bool(all(receipt["gates"].values()))
    receipt["elapsed_s"] = float(time.perf_counter() - t_start)

    if receipt_path is not None:
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    return receipt
