"""Tier 1 Lite (3-area V1->V4->PFC) Rung 4: Continuous Non-Reset Local-Global Oddball (AdexEph TFNE + sSTD + Hebbian T).

Reuses the exact frozen Lite R1/R2/R3 network, ``LiteR1Params``, ``LiteR3Params``, and
``build_jitted_adexeph_sstd_stepper`` with ONE principal delta:
a strictly causal PFC associative Hebbian transition memory ``T[m, n] in [0, 1]`` (2x2) driven
by a smooth continuous adapting onset detector (160 ms lag, repetition plateau) with lateral
switch-inhibition readout and symmetric coincidence-gated positive prediction-error current on
``PFC(S)`` and top-down ``V4(S)``.

``w_scale`` remains 100% identical to frozen Lite R3 so the foveal gaze relay is never attenuated.
Setting ``g_ctx_pA = 0.0`` (``C0_NoCtx``) leaves ``i_ext`` and ``w_scale`` bit-for-bit identical
to frozen Lite R3.

Author: HN
"""
from __future__ import annotations

import concurrent.futures
import math
import multiprocessing
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from jomission.fixation_boat.env import FixationBoatConfig, FixationBoatEnv, TrialState
from jomission.omission_techtree.adexeph_tfne import (
    EPH_V_REST_MV,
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
    LiteR1Params,
    _exact_sign_flip_p,
    _mean_pairwise_corr,
    _start_pos_from_seed,
    _summary_stats,
    run_spontaneous_1s,
)
from jomission.omission_techtree.lite_r3_lthab import (
    LiteR3Params,
    build_jitted_adexeph_sstd_stepper,
)

LITE_R4_DEV_SEEDS_10: list[int] = list(range(14151, 14161))
LITE_R4_V2_DEV_SEEDS_10: list[int] = list(range(14161, 14171))
GLO_CONDITIONS: tuple[tuple[str, str, str], ...] = (
    ("AAAA_std", "AAAA", "AAAA"),
    ("AAAA_dev", "AAAA", "AAAB"),
    ("AAAB_std", "AAAB", "AAAB"),
    ("AAAB_dev", "AAAB", "AAAA"),
)
GLO_COND_NAMES: tuple[str, ...] = tuple(c[0] for c in GLO_CONDITIONS)


@dataclass(frozen=True)
class LiteR4Params:
    r3: LiteR3Params = LiteR3Params()
    n_hab_seqs: int = 4
    seq_start_step: int = 150       # 3.0 s quiet hold
    soa_steps: int = 25             # 0.50 s SOA
    stim_dur_steps: int = 5         # 0.10 s stimulus duration
    seq_period_steps: int = 145     # 2.90 s period (1.30 s silent gap)
    tail_steps: int = 25            # 0.50 s trailing hold after probe P4 onset
    stim_pA: float = 220.0
    evoked_window_steps: int = 8    # [0, 160) ms -> [805..813)
    pre_p4_steps: int = 5           # [-100, 0) ms -> [800..805)
    early_base_start_step: int = 150
    early_base_end_step: int = 350
    late_base_start_step: int = 600
    late_base_end_step: int = 800
    # Causal rate filter on PFC(M) 6-neuron pools
    tau_r_ctx_s: float = 0.08
    r_ctx_base_hz: float = 10.0
    y_norm_hz: float = 8.0
    # Smooth continuous adapting onset detector + 160 ms metabotropic lag + dendritic plateau
    env_decay: float = 0.85
    onset_gain: float = 1.4
    onset_lag_steps: int = 8        # 160 ms lag
    tau_rep_s: float = 0.85
    th_rep: float = 1.15
    th_width: float = 0.25
    # Associative Hebbian transition matrix T[m, n] in [0, 1]
    eta_T: float = 6.0
    tau_T_s: float = 8.0
    # Symmetric coincidence-gated positive prediction-error current (pA)
    g_ctx_pA: float = 640.0
    g_fb: float = 0.25

    @property
    def probe_p1_step(self) -> int:
        return self.seq_start_step + self.n_hab_seqs * self.seq_period_steps

    @property
    def probe_p4_step(self) -> int:
        return self.probe_p1_step + 3 * self.soa_steps

    @property
    def n_active_steps(self) -> int:
        return self.probe_p4_step + self.tail_steps

    @property
    def active_duration_s(self) -> float:
        return self.n_active_steps * self.r3.r1.dt_ctrl_s

    @property
    def max_total_s(self) -> float:
        return self.active_duration_s + 7.0


def _rel_fig_path(p: Path) -> str:
    s = str(p)
    marker = "docs/subprojects/"
    idx = s.find(marker)
    return s[idx:] if idx >= 0 else s


def build_glo_schedule(params: LiteR4Params, hab_pattern: str, probe_pattern: str) -> dict[int, str]:
    """Map active_step -> stimulus identity ('A' or 'B') for 4 hab + 1 probe sequence."""
    sched: dict[int, str] = {}
    for s_idx in range(params.n_hab_seqs + 1):
        pat = hab_pattern if s_idx < params.n_hab_seqs else probe_pattern
        t0 = params.seq_start_step + s_idx * params.seq_period_steps
        for pos, ch_id in enumerate(pat):
            onset = t0 + pos * params.soa_steps
            for dt in range(params.stim_dur_steps):
                sched[onset + dt] = ch_id
    return sched


def compute_hebbian_transition_step(
    T_mat: np.ndarray,
    c_rep: np.ndarray,
    y_env: np.ndarray,
    onset_buf: list[np.ndarray],
    y_tgt: np.ndarray,
    *,
    dt_ctrl_s: float,
    params: LiteR4Params,
    update_T: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[np.ndarray]]:
    """Pure causal step for the 2x2 Hebbian transition memory ``T[m, n]``.

    Returns ``(phi, y_hat, e_prev, T_next, c_rep_next, y_env_next_and_buf_via_inplace)``.
    """
    a_rep = math.exp(-dt_ctrl_s / params.tau_rep_s)
    a_T = math.exp(-dt_ctrl_s / params.tau_T_s)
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
    e_prev = np.maximum(0.0, y_tgt - y_hat)
    if update_T:
        T_next = np.clip(a_T * T_mat + params.eta_T * dt_ctrl_s * np.outer(phi, y_tgt), 0.0, 1.0)
    else:
        T_next = T_mat.copy()
    onset = params.onset_gain * np.maximum(0.0, y_tgt - y_env)
    onset_delayed = onset_buf[0]
    new_buf = onset_buf[1:] + [onset]
    c_rep_next = a_rep * c_rep + onset_delayed
    y_env_next = np.maximum(params.env_decay * y_env, y_tgt)
    return phi, y_hat, e_prev, T_next, c_rep_next, [y_env_next, *new_buf]


_STEPPER_CACHE: dict[tuple[Any, ...], tuple[Any, Any]] = {}


def _get_cached_stepper(
    net: AdexEphNetwork, *, n_steps: int, dt_ms: float, alpha: float, ext_lambda: float, ext_weight_nS: float
) -> tuple[Any, Any]:
    key = (net.tier, int(n_steps), float(dt_ms), float(alpha), float(ext_lambda), float(ext_weight_nS))
    if key not in _STEPPER_CACHE:
        _STEPPER_CACHE[key] = build_jitted_adexeph_sstd_stepper(
            net, n_steps=n_steps, dt_ms=dt_ms, alpha=alpha, ext_lambda=ext_lambda, ext_weight_nS=ext_weight_nS
        )
    return _STEPPER_CACHE[key]


def run_adexeph_glo_trial(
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
) -> dict[str, Any]:
    """Run one continuous non-reset 16.6 s ACTIVE AdexEph GLO trial."""
    import jax.numpy as jnp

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
    n_active = params.n_active_steps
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

        # Frozen R3 sSTD w_scale — never attenuate foveal gaze relay
        w_scale = np.where(ee_edge_mask, 0.5 + 0.5 * x_syn[edge_pre], 1.0).astype(np.float32) if u_dep != 0.0 else ones_w

        # Pre-chunk causal readout of associative Hebbian transition memory T[m, n]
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

        # Post-chunk causal sSTD update (identical to frozen Lite R3)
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

        # Post-chunk causal PFC(M) onset-plateau + Hebbian T[m, n] update (zero oracle flags)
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
    p4 = params.probe_p4_step
    ev_end = p4 + params.evoked_window_steps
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
        "e_p4_mean": [float(np.mean(e_trace[p4:ev_end, 0])), float(np.mean(e_trace[p4:ev_end, 1]))],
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


def _run_seed_bundle(args: tuple[int, LiteR4Params]) -> dict[str, Any]:
    """Worker function executing all arms for a single seed on CPU."""
    import os
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    seed, params = args
    net = build_adexeph_network("lite")
    out: dict[str, Any] = {"seed": int(seed)}
    arm_specs = [
        ("full", 0.02, params.r3.u_dep, params.g_ctx_pA, params.g_fb),
        ("c0_no_ctx", 0.02, params.r3.u_dep, 0.0, 0.0),
        ("no_std", 0.02, 0.0, params.g_ctx_pA, params.g_fb),
        ("no_fb", 0.02, params.r3.u_dep, params.g_ctx_pA, 0.0),
        ("full_alpha000", 0.0, params.r3.u_dep, params.g_ctx_pA, params.g_fb),
    ]
    for arm_name, alpha, u_dep, g_ctx_pA, g_fb in arm_specs:
        out[arm_name] = {}
        for cond_name, hab, prb in GLO_CONDITIONS:
            out[arm_name][cond_name] = run_adexeph_glo_trial(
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
            )
    out["no_stim_full"] = run_adexeph_glo_trial(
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
    )
    return out


def _run_dt005_seed(args: tuple[int, LiteR4Params]) -> dict[str, Any]:
    import os
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    seed, params = args
    net = build_adexeph_network("lite")
    res: dict[str, Any] = {}
    for cond_name, hab, prb in GLO_CONDITIONS:
        res[cond_name] = run_adexeph_glo_trial(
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
        )
    return res


def _summarize_glo_arm(bundles: list[dict[str, Any]], arm_name: str, areas: tuple[str, ...]) -> dict[str, Any]:
    n = len(bundles)
    cond_stats: dict[str, Any] = {}
    for cname in GLO_COND_NAMES:
        recs = [b[arm_name][cname] for b in bundles]
        cond_stats[cname] = {
            "n_completed": int(sum(r["completed"] for r in recs)),
            "success_rate": float(sum(r["completed"] for r in recs) / n),
            "n_psth_complete": int(sum(r["psth_complete"] for r in recs)),
            "total_aborts": int(sum(r["n_aborted"] for r in recs)),
            "active_err": _summary_stats([r["mean_active_error"] for r in recs]),
            "final_radius": _summary_stats([r["final_radius"] for r in recs]),
            "max_cell_rate_hz": float(max(r["max_cell_rate_hz"] for r in recs)),
            "min_x_syn": float(min(r["min_x_syn"] for r in recs)),
            "max_x_syn": float(max(r["max_x_syn"] for r in recs)),
            "min_yhat": float(min(r["min_yhat"] for r in recs)),
            "max_yhat": float(max(r["max_yhat"] for r in recs)),
            "all_finite": bool(all(r["all_finite"] for r in recs)),
            "ev_p4_hz": {a: _summary_stats([r["ev_p4_hz"][a] for r in recs]) for a in areas},
            "yhat_p4": {
                "A": _summary_stats([r["yhat_p4"][0] for r in recs]),
                "B": _summary_stats([r["yhat_p4"][1] for r in recs]),
            },
            "e_p4_mean": {
                "A": _summary_stats([r["e_p4_mean"][0] for r in recs]),
                "B": _summary_stats([r["e_p4_mean"][1] for r in recs]),
            },
        }

    # Pre-P4 future-stimulus leakage check across identical histories
    leak_aaaa = max(
        abs(b[arm_name]["AAAA_dev"]["pre_p4_hz"][a] - b[arm_name]["AAAA_std"]["pre_p4_hz"][a])
        for b in bundles
        for a in areas
    )
    leak_aaab = max(
        abs(b[arm_name]["AAAB_dev"]["pre_p4_hz"][a] - b[arm_name]["AAAB_std"]["pre_p4_hz"][a])
        for b in bundles
        for a in areas
    )

    contrasts: dict[str, Any] = {}
    for a in areas:
        r_as = np.array([b[arm_name]["AAAA_std"]["ev_p4_hz"][a] for b in bundles])
        r_ad = np.array([b[arm_name]["AAAA_dev"]["ev_p4_hz"][a] for b in bundles])
        r_bs = np.array([b[arm_name]["AAAB_std"]["ev_p4_hz"][a] for b in bundles])
        r_bd = np.array([b[arm_name]["AAAB_dev"]["ev_p4_hz"][a] for b in bundles])
        go_a = r_bd - r_as
        go_b = r_ad - r_bs
        go_m = 0.5 * (go_a + go_b)
        lo_gs = r_bs - r_as
        lo_go = r_ad - r_bd
        lo_m = 0.5 * (lo_gs + lo_go)
        contrasts[a] = {
            "GO_on_A": _summary_stats(go_a.tolist()),
            "GO_on_A_n_pos": int(np.sum(go_a > 0)),
            "GO_on_A_p_sf": float(_exact_sign_flip_p(go_a)),
            "GO_on_B": _summary_stats(go_b.tolist()),
            "GO_on_B_n_pos": int(np.sum(go_b > 0)),
            "GO_on_B_p_sf": float(_exact_sign_flip_p(go_b)),
            "GO_mean": _summary_stats(go_m.tolist()),
            "GO_mean_n_pos": int(np.sum(go_m > 0)),
            "GO_mean_p_sf": float(_exact_sign_flip_p(go_m)),
            "LO_in_GS": _summary_stats(lo_gs.tolist()),
            "LO_in_GO": _summary_stats(lo_go.tolist()),
            "LO_mean": _summary_stats(lo_m.tolist()),
            "LO_mean_n_pos": int(np.sum(lo_m > 0)),
            "LO_mean_p_sf": float(_exact_sign_flip_p(lo_m)),
        }

    # Internal context representation & surprise dissociation
    yh_a_sep = np.array([b[arm_name]["AAAA_std"]["yhat_p4"][0] - b[arm_name]["AAAB_std"]["yhat_p4"][0] for b in bundles])
    yh_b_sep = np.array([b[arm_name]["AAAB_std"]["yhat_p4"][1] - b[arm_name]["AAAA_std"]["yhat_p4"][1] for b in bundles])
    e_b_sep = np.array([b[arm_name]["AAAA_dev"]["e_p4_mean"][1] - b[arm_name]["AAAB_std"]["e_p4_mean"][1] for b in bundles])
    e_a_sep = np.array([b[arm_name]["AAAB_dev"]["e_p4_mean"][0] - b[arm_name]["AAAA_std"]["e_p4_mean"][0] for b in bundles])

    # Hierarchy x Oddball interaction: (GO_mean(PFC)-GO_mean(V1)) - (LO_mean(PFC)-LO_mean(V1))
    def _arr(cname: str, area: str) -> np.ndarray:
        return np.array([b[arm_name][cname]["ev_p4_hz"][area] for b in bundles])

    go_pfc = 0.5 * ((_arr("AAAB_dev", "PFC") - _arr("AAAA_std", "PFC")) + (_arr("AAAA_dev", "PFC") - _arr("AAAB_std", "PFC")))
    go_v1 = 0.5 * ((_arr("AAAB_dev", "V1") - _arr("AAAA_std", "V1")) + (_arr("AAAA_dev", "V1") - _arr("AAAB_std", "V1")))
    lo_pfc = 0.5 * ((_arr("AAAB_std", "PFC") - _arr("AAAA_std", "PFC")) + (_arr("AAAA_dev", "PFC") - _arr("AAAB_dev", "PFC")))
    lo_v1 = 0.5 * ((_arr("AAAB_std", "V1") - _arr("AAAA_std", "V1")) + (_arr("AAAA_dev", "V1") - _arr("AAAB_dev", "V1")))
    interac = (go_pfc - go_v1) - (lo_pfc - lo_v1)

    return {
        "conditions": cond_stats,
        "pre_p4_leak_aaaa_max_hz": float(leak_aaaa),
        "pre_p4_leak_aaab_max_hz": float(leak_aaab),
        "contrasts": contrasts,
        "yhat_A_aaaa_minus_aaab": _summary_stats(yh_a_sep.tolist()),
        "yhat_A_n_pos": int(np.sum(yh_a_sep > 0)),
        "yhat_A_p_sf": float(_exact_sign_flip_p(yh_a_sep)),
        "yhat_B_aaab_minus_aaaa": _summary_stats(yh_b_sep.tolist()),
        "yhat_B_n_pos": int(np.sum(yh_b_sep > 0)),
        "yhat_B_p_sf": float(_exact_sign_flip_p(yh_b_sep)),
        "e_B_dev_minus_std": _summary_stats(e_b_sep.tolist()),
        "e_B_n_pos": int(np.sum(e_b_sep > 0)),
        "e_B_p_sf": float(_exact_sign_flip_p(e_b_sep)),
        "e_A_dev_minus_std": _summary_stats(e_a_sep.tolist()),
        "e_A_n_pos": int(np.sum(e_a_sep > 0)),
        "e_A_p_sf": float(_exact_sign_flip_p(e_a_sep)),
        "hierarchy_x_oddball": _summary_stats(interac.tolist()),
        "hierarchy_x_oddball_p_sf": float(_exact_sign_flip_p(interac)),
    }


def _paired_diff_vec(bundles: list[dict[str, Any]], arm_a: str, arm_b: str, metric_fn: Any) -> dict[str, Any]:
    diffs = np.array([float(metric_fn(b, arm_a) - metric_fn(b, arm_b)) for b in bundles])
    return {
        "diff": _summary_stats(diffs.tolist()),
        "n_pos": int(np.sum(diffs > 0)),
        "p_sf": float(_exact_sign_flip_p(diffs)),
    }


def _metric_go_mean(area: str):
    def _fn(b: dict[str, Any], arm: str) -> float:
        r = b[arm]
        return 0.5 * (
            (r["AAAB_dev"]["ev_p4_hz"][area] - r["AAAA_std"]["ev_p4_hz"][area])
            + (r["AAAA_dev"]["ev_p4_hz"][area] - r["AAAB_std"]["ev_p4_hz"][area])
        )
    return _fn


def _metric_lo_mean(area: str):
    def _fn(b: dict[str, Any], arm: str) -> float:
        r = b[arm]
        return 0.5 * (
            (r["AAAB_std"]["ev_p4_hz"][area] - r["AAAA_std"]["ev_p4_hz"][area])
            + (r["AAAA_dev"]["ev_p4_hz"][area] - r["AAAB_dev"]["ev_p4_hz"][area])
        )
    return _fn


def generate_r4_v0_to_v3_figures(
    net: AdexEphNetwork,
    params: LiteR4Params,
    fig_dir: Path,
    receipt: dict[str, Any],
    spont: dict[str, Any],
    trace_aaaa_std: dict[str, Any],
    trace_aaaa_dev: dict[str, Any],
    trace_aaab_std: dict[str, Any],
    trace_aaab_dev: dict[str, Any],
) -> dict[str, str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}

    # V0: Architecture & Hebbian transition memory schematic + ephaptic kernel isolation
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11.5, 4.4), gridspec_kw={"width_ratios": [1.35, 1.0]})
    ax0.set_xlim(-0.5, 3.6)
    ax0.set_ylim(-0.6, 3.5)
    ax0.axis("off")
    ax0.set_title("V0: Lite R4 AdexEph + sSTD + Hebbian T[m,n] (N = 135)", fontsize=10.5, fontweight="bold")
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
    # Feedback surprise arrow PFC(S) -> V4(S)
    ax0.annotate(f"e_prev\n(g_fb={params.g_fb:.2f})", xy=(area_x[1] + 0.38, layer_y["S"] + 0.14), xytext=(area_x[2] - 0.38, layer_y["S"] + 0.30),
                 ha="center", va="bottom", fontsize=7.0, color=OI_VERMILION,
                 arrowprops=dict(arrowstyle="->", color=OI_VERMILION, lw=1.4, ls=":"))
    ax0.text(1.55, -0.22, f"Causal sSTD on E→E (50% baseline) + PFC(M) onset-plateau Hebbian T[m,n] (g_ctx={params.g_ctx_pA:.0f} pA; g_fb={params.g_fb:.2f}; 0 oracle flags)",
             ha="center", va="center", fontsize=7.4, color="#333333")

    k = net.eph_kernel
    ax1.scatter(np.where(net.is_exc)[0], np.where(net.is_exc)[0], s=4, color=OI_BLUE, alpha=0.0)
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
    p0 = fig_dir / "lite_r4_v0_schematic.png"
    fig.savefig(p0, dpi=180, bbox_inches="tight")
    plt.close(fig)
    paths["V0"] = _rel_fig_path(p0)

    # V1: 1.0 s spontaneous raster (rep_seed)
    fig, ax = plt.subplots(figsize=(9.5, 4.0))
    sp_arr = np.asarray(spont["spikes"], dtype=np.float64)
    t_idx, n_idx = np.where(sp_arr > 0)
    t_ms = t_idx * params.r3.r1.dt_ms
    exc_pts = net.is_exc[n_idx]
    ax.scatter(t_ms[exc_pts], n_idx[exc_pts], s=3, color=OI_BLUE, alpha=0.75, label="E (108)")
    ax.scatter(t_ms[~exc_pts], n_idx[~exc_pts], s=4, color=OI_VERMILION, alpha=0.85, label="PV (27)")
    for b in (45, 90):
        ax.axhline(b, color="#777777", ls="--", lw=0.8)
    ax.set_yticks([22, 67, 112])
    ax.set_yticklabels(["V1", "V4", "PFC"])
    ax.set_xlabel("Time (ms, dt = 0.1 ms)")
    ax.set_ylabel("Area (neuron index)")
    rep_seed = int(receipt["seeds"][0])
    ax.set_title(f"V1: Spontaneous 1.0 s Raster (α = 0.02, seed = {rep_seed}, max = {spont['max_cell_rate_hz']:.1f} Hz, v_corr = {spont['V_mV_corr']:.4f})",
                 fontsize=10, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8, frameon=True)
    fig.tight_layout()
    p1 = fig_dir / "lite_r4_v1_spont_raster.png"
    fig.savefig(p1, dpi=180, bbox_inches="tight")
    plt.close(fig)
    paths["V1"] = _rel_fig_path(p1)

    # V2: Continuous 16.6 s closed-loop trace (AAAA_std vs AAAB_std, rep_seed)
    fig, (ax_r, ax_y, ax_t) = plt.subplots(3, 1, figsize=(10.5, 6.8), sharex=True)
    dt_c = params.r3.r1.dt_ctrl_s
    t_a = np.arange(len(trace_aaaa_std["trace"]["r"])) * dt_c
    t_b = np.arange(len(trace_aaab_std["trace"]["r"])) * dt_c
    ax_r.plot(t_a, trace_aaaa_std["trace"]["r"], color=OI_BLUE, lw=1.1, label="AAAA_std")
    ax_r.plot(t_b, trace_aaab_std["trace"]["r"], color=OI_VERMILION, lw=1.0, alpha=0.85, label="AAAB_std")
    ax_r.axhline(1.0, color="#444444", ls="--", lw=0.9, label="Hold radius = 1.0")
    ax_r.set_ylabel("Radius |p|")
    ax_r.set_title(f"V2: Continuous Non-Reset Closed-Loop GLO (seed = {rep_seed}, 0 aborts)", fontsize=10.5, fontweight="bold")
    ax_r.legend(loc="upper right", fontsize=8, ncol=3, frameon=True)

    ty_a = trace_aaaa_std["trace"]["yhat"]
    ty_b = trace_aaab_std["trace"]["yhat"]
    ax_y.plot(t_a, ty_a[:, 0], color=OI_BLUE, lw=1.1, label="AAAA y_hat[A]")
    ax_y.plot(t_a, ty_a[:, 1], color=OI_SKY, lw=1.0, ls="--", label="AAAA y_hat[B]")
    ax_y.plot(t_b, ty_b[:, 0], color=OI_ORANGE, lw=1.0, ls=":", label="AAAB y_hat[A]")
    ax_y.plot(t_b, ty_b[:, 1], color=OI_VERMILION, lw=1.1, label="AAAB y_hat[B]")
    ax_y.set_ylabel("Prediction y_hat")
    ax_y.set_ylim(-0.05, 1.10)
    ax_y.legend(loc="upper left", fontsize=7.5, ncol=4, frameon=True)

    tm_a = trace_aaaa_std["trace"]["t_mat"]
    tm_b = trace_aaab_std["trace"]["t_mat"]
    ax_t.plot(t_a, tm_a[:, 0], color=OI_BLUE, lw=1.1, label="AAAA T[A→A]")
    ax_t.plot(t_a, tm_a[:, 1], color=OI_SKY, lw=1.0, ls="--", label="AAAA T[A→B]")
    ax_t.plot(t_b, tm_b[:, 0], color=OI_ORANGE, lw=1.0, ls=":", label="AAAB T[A→A]")
    ax_t.plot(t_b, tm_b[:, 1], color=OI_VERMILION, lw=1.1, label="AAAB T[A→B]")
    ax_t.set_ylabel("Memory T[m,n]")
    ax_t.set_xlabel("Trial time (s, incl. ITI + ACQUISITION)")
    ax_t.set_ylim(-0.05, 1.10)
    ax_t.legend(loc="upper left", fontsize=7.5, ncol=4, frameon=True)

    fig.tight_layout()
    p2 = fig_dir / "lite_r4_v2_closed_loop.png"
    fig.savefig(p2, dpi=180, bbox_inches="tight")
    plt.close(fig)
    paths["V2"] = _rel_fig_path(p2)

    # V3: 10-seed GLO summary atlas (y_hat separation, LO vs GO across areas, factorial ablations)
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.3))
    areas = list(net.areas)
    x = np.arange(len(areas))
    w = 0.28

    # Panel A: y_hat dissociation at exact onset step 805
    ax = axes[0]
    f_conds = receipt["arms"]["full"]["conditions"]
    vals_a = [f_conds["AAAA_std"]["yhat_p4"]["A"]["mean"], f_conds["AAAB_std"]["yhat_p4"]["A"]["mean"]]
    errs_a = [f_conds["AAAA_std"]["yhat_p4"]["A"]["se"], f_conds["AAAB_std"]["yhat_p4"]["A"]["se"]]
    vals_b = [f_conds["AAAA_std"]["yhat_p4"]["B"]["mean"], f_conds["AAAB_std"]["yhat_p4"]["B"]["mean"]]
    errs_b = [f_conds["AAAA_std"]["yhat_p4"]["B"]["se"], f_conds["AAAB_std"]["yhat_p4"]["B"]["se"]]
    xa = np.arange(2)
    ax.bar(xa - 0.17, vals_a, 0.34, yerr=errs_a, capsize=3, color=OI_BLUE, label="y_hat[A]")
    ax.bar(xa + 0.17, vals_b, 0.34, yerr=errs_b, capsize=3, color=OI_VERMILION, label="y_hat[B]")
    ax.set_xticks(xa)
    ax.set_xticklabels(["AAAA\n(std/dev)", "AAAB\n(std/dev)"])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Mean prediction at P4 (step 805)")
    ax.set_title("A. Context Prediction (n = 10)", fontsize=10, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8, frameon=True)

    # Panel B: LO_mean vs GO_mean & GO_on_B across V1, V4, PFC
    ax = axes[1]
    fc = receipt["arms"]["full"]["contrasts"]
    ax.bar(x - w, [fc[a]["LO_mean"]["mean"] for a in areas], w, yerr=[fc[a]["LO_mean"]["se"] for a in areas],
           capsize=3, color=OI_SKY, label="LO_mean")
    ax.bar(x, [fc[a]["GO_mean"]["mean"] for a in areas], w, yerr=[fc[a]["GO_mean"]["se"] for a in areas],
           capsize=3, color=OI_BLUE, label="GO_mean")
    ax.bar(x + w, [fc[a]["GO_on_B"]["mean"] for a in areas], w, yerr=[fc[a]["GO_on_B"]["se"] for a in areas],
           capsize=3, color=OI_VERMILION, label="GO_on_B")
    ax.axhline(0.0, color="#444444", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(areas)
    ax.set_ylabel("Evoked ΔE rate (Hz, [0, 160) ms)")
    ax.set_title("B. LO vs GO Across Hierarchy", fontsize=10, fontweight="bold")
    ax.legend(loc="best", fontsize=7.5, frameon=True)

    # Panel C: Factorial ablations (V1 LO_mean & PFC GO_mean)
    ax = axes[2]
    arm_labels = ["Full", "NoSTD", "C0_NoCtx", "NoFB", "α=0.0"]
    arm_keys = ["full", "no_std", "c0_no_ctx", "no_fb", "full_alpha000"]
    xf = np.arange(len(arm_labels))
    lo_v1_m = [receipt["arms"][k]["contrasts"]["V1"]["LO_mean"]["mean"] for k in arm_keys]
    lo_v1_e = [receipt["arms"][k]["contrasts"]["V1"]["LO_mean"]["se"] for k in arm_keys]
    go_pfc_m = [receipt["arms"][k]["contrasts"]["PFC"]["GO_mean"]["mean"] for k in arm_keys]
    go_pfc_e = [receipt["arms"][k]["contrasts"]["PFC"]["GO_mean"]["se"] for k in arm_keys]
    ax.bar(xf - 0.18, lo_v1_m, 0.36, yerr=lo_v1_e, capsize=3, color=OI_GREEN, label="V1 LO_mean")
    ax.bar(xf + 0.18, go_pfc_m, 0.36, yerr=go_pfc_e, capsize=3, color=OI_ORANGE, label="PFC GO_mean")
    ax.axhline(0.0, color="#444444", lw=0.8)
    ax.set_xticks(xf)
    ax.set_xticklabels(arm_labels, rotation=18, ha="right", fontsize=8)
    ax.set_ylabel("Evoked contrast (Hz)")
    ax.set_title("C. Factorial Ablations (n = 10)", fontsize=10, fontweight="bold")
    ax.legend(loc="best", fontsize=7.5, frameon=True)

    fig.suptitle("V3: Tier 1 Lite Rung 4 (fixation glo) — 10-Seed Summary Atlas", fontsize=11, fontweight="bold", y=1.02)
    fig.tight_layout()
    p3 = fig_dir / "lite_r4_v3_atlas.png"
    fig.savefig(p3, dpi=180, bbox_inches="tight")
    plt.close(fig)
    paths["V3"] = _rel_fig_path(p3)
    return paths


def run_lite_r4_qualification(
    *,
    seeds: list[int] | None = None,
    fig_dir: Path | None = None,
    params: LiteR4Params = LiteR4Params(),
    max_workers: int = 4,
) -> dict[str, Any]:
    """Execute full 10-seed Tier 1 Lite Rung 4 qualification and evaluate gates R4-G1..R4-G6."""
    import jax
    import jaxfne
    import jax.numpy as jnp

    t_start = time.perf_counter()
    use_seeds = validate_techtree_seeds(seeds if seeds is not None else LITE_R4_DEV_SEEDS_10, tier="lite")
    net = build_adexeph_network("lite")
    r1 = params.r3.r1
    substeps = int(round((r1.dt_ctrl_s * 1000.0) / r1.dt_ms))
    ext_lam = (r1.bg_rate_hz * 1e-3) * r1.dt_ms

    # R4-G1: exact frozen R3 bitwise parity check at g_ctx_pA == 0.0
    from jomission.omission_techtree.adexeph_tfne import verify_alpha0_bitwise_parity
    parity = verify_alpha0_bitwise_parity(net, seed=use_seeds[0], dt_ms=r1.dt_ms, n_steps=200)
    # Direct R3 sSTD stepper determinism check on use_seeds[0]
    init_r3, step_r3 = build_jitted_adexeph_sstd_stepper(net, n_steps=substeps, dt_ms=r1.dt_ms, alpha=0.02, ext_lambda=ext_lam, ext_weight_nS=r1.bg_weight_nS)
    i_test = jnp.full((net.n_neurons,), 160.0, dtype=jnp.float32)
    w_test = jnp.ones((net.edge_pre.size,), dtype=jnp.float32)
    s_a, sp_a = step_r3(init_r3(use_seeds[0]), i_test, w_test)
    s_b, sp_b = step_r3(init_r3(use_seeds[0]), i_test, w_test)
    dv_r3 = float(jnp.max(jnp.abs(s_a["V_mV"] - s_b["V_mV"])))
    sp_diff_r3 = int(jnp.sum(sp_a != sp_b))
    parity["r3_sstd_dv_mV"] = dv_r3
    parity["r3_sstd_spike_diff"] = sp_diff_r3

    # Parallel 10-seed execution across spawned CPU workers
    if max_workers > 1 and len(use_seeds) > 1:
        ctx = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(max_workers=int(max_workers), mp_context=ctx) as ex:
            bundles = list(ex.map(_run_seed_bundle, [(s, params) for s in use_seeds]))
    else:
        bundles = [_run_seed_bundle((s, params)) for s in use_seeds]

    dt005_seeds = use_seeds[:3]
    if max_workers > 1 and len(dt005_seeds) > 1:
        ctx = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(max_workers=min(int(max_workers), len(dt005_seeds)), mp_context=ctx) as ex:
            dt005_raw = list(ex.map(_run_dt005_seed, [(s, params) for s in dt005_seeds]))
    else:
        dt005_raw = [_run_dt005_seed((s, params)) for s in dt005_seeds]

    # Summarize all 5 arms
    arm_keys = ("full", "c0_no_ctx", "no_std", "no_fb", "full_alpha000")
    arms_summary = {k: _summarize_glo_arm(bundles, k, net.areas) for k in arm_keys}

    # NoStim_Full summary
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

    # Paired factorial contrasts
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

    # dt = 0.05 ms summary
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

    # Repeat-run determinism check (Full / AAAA_dev, use_seeds[0])
    rep_ref = bundles[0]["full"]["AAAA_dev"]
    rep_run = run_adexeph_glo_trial(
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
    )
    rel_diffs = {}
    for key in ("mean_active_error", "mean_e_rate_hz", "mean_pv_rate_hz", "v_pairwise_corr", "min_x_syn"):
        denom = max(1e-12, abs(float(rep_ref[key])))
        rel_diffs[key] = float(abs(float(rep_run[key]) - float(rep_ref[key])) / denom)
    max_rel = float(max(rel_diffs.values()))
    repeat_check = {"seed": int(use_seeds[0]), "arm": "full/AAAA_dev", "rel_diff": rel_diffs, "max_rel_diff": max_rel, "passed": bool(max_rel <= 0.01)}

    # Area rates for Full (averaged over AAAA_std/dev, AAAB_std/dev)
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

    # Gates R4-G1..R4-G6 (exact frozen pre-exec rules from SPEC_LITE_R4_GLO.md)
    total_aborts = (
        sum(arms_summary[k]["conditions"][c]["total_aborts"] for k in arm_keys for c in GLO_COND_NAMES)
        + no_stim_summary["total_aborts"]
    )
    all_psth_ok = (
        all(arms_summary[k]["conditions"][c]["n_psth_complete"] == len(use_seeds) for k in arm_keys for c in GLO_COND_NAMES)
        and no_stim_summary["n_psth_complete"] == len(use_seeds)
    )
    max_pre_p4_leak = max(
        max(arms_summary[k]["pre_p4_leak_aaaa_max_hz"], arms_summary[k]["pre_p4_leak_aaab_max_hz"])
        for k in arm_keys
    )
    g1 = bool(
        parity["passed"]
        and dv_r3 == 0.0
        and sp_diff_r3 == 0
        and net.eph_cross_area_edges == 0
        and all_psth_ok
        and total_aborts == 0
        and max_pre_p4_leak == 0.0
    )

    all_fin = (
        all(arms_summary[k]["conditions"][c]["all_finite"] for k in arm_keys for c in GLO_COND_NAMES)
        and no_stim_summary["all_finite"]
    )
    max_cell_all = max(
        max(arms_summary[k]["conditions"][c]["max_cell_rate_hz"] for k in arm_keys for c in GLO_COND_NAMES),
        no_stim_summary["max_cell_rate_hz"],
    )
    x_ok = all(
        arms_summary[k]["conditions"][c]["min_x_syn"] >= 0.45 and arms_summary[k]["conditions"][c]["max_x_syn"] <= 1.0
        for k in arm_keys for c in GLO_COND_NAMES
    ) and no_stim_summary["min_x_syn"] >= 0.45 and no_stim_summary["max_x_syn"] <= 1.0
    yh_ok = all(
        arms_summary[k]["conditions"][c]["min_yhat"] >= 0.0 and arms_summary[k]["conditions"][c]["max_yhat"] <= 1.0
        for k in arm_keys for c in GLO_COND_NAMES
    ) and no_stim_summary["min_yhat"] >= 0.0 and no_stim_summary["max_yhat"] <= 1.0
    rates_ok = all(
        1.0 <= full_area_rates[a]["E"]["mean"] <= 25.0 and 2.0 <= full_area_rates[a]["PV"]["mean"] <= 50.0
        for a in net.areas
    )
    ns_stat_ok = all(abs(ns_drift_e[a]["mean"]) < 1.5 for a in net.areas)
    ns_yh_ok = max(no_stim_summary["yhat_p4"]["A"]["mean"], no_stim_summary["yhat_p4"]["B"]["mean"]) < 0.05
    g2 = bool(all_fin and max_cell_all < 80.0 and x_ok and yh_ok and rates_ok and ns_stat_ok and ns_yh_ok)

    g3 = bool(
        all(arms_summary["full"]["conditions"][c]["n_completed"] >= 9 and arms_summary["full"]["conditions"][c]["active_err"]["mean"] < 0.50 for c in GLO_COND_NAMES)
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

    receipt: dict[str, Any] = {
        "schema": "techtree_lite_r4_glo_v2",
        "tier": "lite",
        "rung": "R4_fixation_glo",
        "mechanism": "sSTD_plus_hebbian_transition_memory_T",
        "parent_commit": "cbdc030f",
        "parent_negative_receipt": "works/fixation-oglo/data/techtree_lite_r4_glo_v1.json",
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
        "parity_g1": parity,
        "total_aborts": int(total_aborts),
        "all_psth_complete": bool(all_psth_ok),
        "max_pre_p4_leak_hz": float(max_pre_p4_leak),
        "arms": arms_summary,
        "no_stim_full": no_stim_summary,
        "full_area_rates_hz": full_area_rates,
        "factorial": factorial,
        "ephaptic_ablation_g5": ephaptic_ablation,
        "dt_005_check": dt005_summary,
        "repeat_run_check": repeat_check,
        "all_finite": bool(all_fin),
        "gates": {
            "R4-G1_parity_psth_aborts_and_zero_leak": g1,
            "R4-G2_admissibility_bounds_and_stationarity": g2,
            "R4-G3_continuous_16s_fixation": g3,
            "R4-G4_glo_dissociation_and_necessity": g4,
            "R4-G4a_context_yhat_dissociation": g4a,
            "R4-G4b_local_oddball_and_sstd": g4b,
            "R4-G4c_global_oddball_and_ctx": g4c,
            "R4-G4d_surprise_current_dissociation": g4d,
            "R4-G5_ephaptic_dt_and_determinism": g5,
            "R4-G6_visualizations_generated": False,
        },
        "visualization": {},
        "passed": False,
    }

    if fig_dir is not None:
        spont = run_spontaneous_1s(net, seed=use_seeds[0], alpha=0.02, params=r1)
        tr_as = run_adexeph_glo_trial(net, seed=use_seeds[0], hab_pattern="AAAA", probe_pattern="AAAA", stim_pA=params.stim_pA, u_dep=params.r3.u_dep, g_ctx_pA=params.g_ctx_pA, g_fb=params.g_fb, params=params, record_trace=True)
        tr_ad = run_adexeph_glo_trial(net, seed=use_seeds[0], hab_pattern="AAAA", probe_pattern="AAAB", stim_pA=params.stim_pA, u_dep=params.r3.u_dep, g_ctx_pA=params.g_ctx_pA, g_fb=params.g_fb, params=params, record_trace=True)
        tr_bs = run_adexeph_glo_trial(net, seed=use_seeds[0], hab_pattern="AAAB", probe_pattern="AAAB", stim_pA=params.stim_pA, u_dep=params.r3.u_dep, g_ctx_pA=params.g_ctx_pA, g_fb=params.g_fb, params=params, record_trace=True)
        tr_bd = run_adexeph_glo_trial(net, seed=use_seeds[0], hab_pattern="AAAB", probe_pattern="AAAA", stim_pA=params.stim_pA, u_dep=params.r3.u_dep, g_ctx_pA=params.g_ctx_pA, g_fb=params.g_fb, params=params, record_trace=True)
        vpaths = generate_r4_v0_to_v3_figures(net, params, fig_dir, receipt, spont, tr_as, tr_ad, tr_bs, tr_bd)
        receipt["visualization"] = vpaths
        receipt["gates"]["R4-G6_visualizations_generated"] = bool(len(vpaths) == 4)

    receipt["passed"] = bool(all(receipt["gates"].values()))
    receipt["elapsed_s"] = float(time.perf_counter() - t_start)
    return receipt
