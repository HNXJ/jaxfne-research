"""Tier 1 Lite Rung 6 (fixation fourglo) Fundaid (Hybrid-to-Zero) Diagnostic Module.

Parameterizes four strictly zero-oracle, causal scaffolding platforms
``FundaidConfig(l_gaze, l_mem, l_mod, l_std)`` around the exact frozen
Lite R6 v3 AdexEph substrate:

- F1 Gaze-Clamp (l_gaze): fixation-hold damping of novelty-evoked motor bleed.
- F2 Hierarchical Buffer (l_mem): causal tau=0.16 s readout over V1(S)+V4(M)+PFC(M)
  (9 E neurons/channel, purely feedforward, no PFC(S) feedback loop).
- F3 Phasic Surprise Precision (l_mod): phasic gain boost gated strictly by p_pred > 0
  plus linear e_neg precision scaling.
- F4 Matched Basal Tone (l_std): channel-agnostic interpolation of NoSTD x_static
  between 0.65 (v3) and 0.77 (empirical area-wide mean x_syn_mean_active).

At FundaidConfig(0, 0, 0, 0), every step matches frozen ``run_adexeph_fourglo_trial``
bit-for-bit. All lambda > 0 runs are strictly tagged HYBRID_DIAGNOSTIC.

Author: HN
"""
from __future__ import annotations

import concurrent.futures
import json
import math
import multiprocessing
import time
from dataclasses import asdict, dataclass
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
from jomission.omission_techtree.lite_r1_fixation import _exact_sign_flip_p, _start_pos_from_seed
from jomission.omission_techtree.lite_r4_glo import _get_cached_stepper
from jomission.omission_techtree.lite_r6_fourglo import (
    AAAB_HAB,
    FOURGLO_COND_NAMES,
    FOURGLO_CONDITIONS,
    TOK_IDX,
    LiteR6Params,
    build_fourglo_schedule,
)

FUNDAID_DIAG_SEEDS_8: list[int] = list(range(14381, 14389))


@dataclass(frozen=True)
class FundaidConfig:
    l_gaze: float = 0.0
    l_mem: float = 0.0
    l_mod: float = 0.0
    l_std: float = 0.0
    # Fixed platform scales
    gaze_clamp_frac: float = 0.85
    mem_tau_s: float = 0.16
    mod_gain_scale: float = 2.5
    mod_eneg_scale: float = 1.0
    std_tone_matched: float = 0.77
    mem_source: str = "hier"  # "hier" (v1 exact) | "v1m" (zero-oracle V1(M) readout)
    mem_base_hz: float = 8.0
    mem_norm_hz: float = 8.0

    @property
    def label(self) -> str:
        return f"g{self.l_gaze:.2f}_m{self.l_mem:.2f}_p{self.l_mod:.2f}_s{self.l_std:.2f}"

    @property
    def is_base(self) -> bool:
        return self.l_gaze == 0.0 and self.l_mem == 0.0 and self.l_mod == 0.0 and self.l_std == 0.0


def run_adexeph_fourglo_fundaid_trial(
    net: AdexEphNetwork,
    *,
    seed: int,
    fundaid: FundaidConfig = FundaidConfig(),
    hab_seqs: tuple[str, ...] = AAAB_HAB,
    probe_seq: str = "AAAB",
    alpha: float = 0.02,
    stim_pA: float = 220.0,
    u_dep: float = 1.20,
    g_ctx_pA: float = 360.0,
    params: LiteR6Params = LiteR6Params(),
    dt_ms_override: float | None = None,
) -> dict[str, Any]:
    """Run one continuous non-reset 16.6 s ACTIVE AdexEph FourGLO trial with Fundaid dials."""
    import jax.numpy as jnp

    if params.g_om_pA != 0.0:
        raise RuntimeError(f"FourGLO forbids omission current (g_om_pA={params.g_om_pA})")

    r4 = params.r4
    r3 = r4.r3
    r1 = r3.r1
    dt_ctrl = r1.dt_ctrl_s
    dt_ms = float(dt_ms_override if dt_ms_override is not None else r1.dt_ms)
    substeps = int(round((dt_ctrl * 1000.0) / dt_ms))
    ext_lam = (r1.bg_rate_hz * 1e-3) * dt_ms
    alpha_filt = math.exp(-dt_ctrl / r1.tau_readout_s)
    alpha_fast = math.exp(-dt_ctrl / r3.tau_fast_s)
    alpha_rec = math.exp(-dt_ctrl / r3.tau_rec_s)
    a_rctx = math.exp(-dt_ctrl / params.tau_r_ctx_s)
    a_buf = math.exp(-dt_ctrl / fundaid.mem_tau_s)
    a_rep = math.exp(-dt_ctrl / params.tau_rep_s)
    a_T = math.exp(-dt_ctrl / params.tau_T_s)

    n_active = params.n_active_steps
    cfg = FixationBoatConfig(
        dt_s=dt_ctrl,
        beta=0.5,
        bound=10.0,
        acq_radius=1.0,
        iti_ms=r1.iti_ms,
        active_duration_s=r4.active_duration_s,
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
    v1_e_ch = [net.pool_mask("V1", exc=True, channel=ch) for ch in range(N_CHANNELS)]
    pfc_d_masks = [net.pool_mask("PFC", "D", exc=True, channel=ch) for ch in range(N_CHANNELS)]
    pfc_m_masks = [net.pool_mask("PFC", "M", exc=True, channel=ch) for ch in range(N_CHANNELS)]
    # F2 feedforward readout pool
    if fundaid.mem_source == "v1m":
        hier_buf_masks = [net.pool_mask("V1", "M", exc=True, channel=ch) for ch in range(N_CHANNELS)]
    else:
        hier_buf_masks = [
            net.pool_mask("V1", "S", exc=True, channel=ch)
            | net.pool_mask("V4", "M", exc=True, channel=ch)
            | pfc_m_masks[ch]
            for ch in range(N_CHANNELS)
        ]
    n_hier_buf = [float(np.sum(m)) for m in hier_buf_masks]
    pfc_s_x = net.pool_mask("PFC", "S", exc=True, channel=0) | net.pool_mask("PFC", "S", exc=True, channel=1)
    pfc_s_y = net.pool_mask("PFC", "S", exc=True, channel=2) | net.pool_mask("PFC", "S", exc=True, channel=3)
    pfc_s_all = pfc_s_x | pfc_s_y

    exc_mask = net.is_exc
    area_e_masks = [net.pool_mask(a, exc=True) for a in net.areas]
    n_e_per_area = [int(np.sum(m)) for m in area_e_masks]
    n_v1_ch = [int(np.sum(m)) for m in v1_e_ch]
    edge_pre = net.edge_pre
    ee_edge_mask = exc_mask[edge_pre] & exc_mask[net.edge_post]
    base_i_ext = np.where(exc_mask, r1.i_bg_e_pA, r1.i_bg_pv_pA).astype(np.float32)

    # F4 channel-agnostic static tone interpolation
    x_static_eff = (1.0 - fundaid.l_std) * params.x_static_nostd + fundaid.l_std * fundaid.std_tone_matched
    w_static = np.float32(0.5 + 0.5 * x_static_eff)

    r_filt = np.zeros(N_CHANNELS, dtype=np.float64)
    r_fast = np.zeros(net.n_neurons, dtype=np.float64)
    x_syn = np.ones(net.n_neurons, dtype=np.float64)
    r_pfc_f = np.zeros(4, dtype=np.float64)
    r_buf_f = np.zeros(4, dtype=np.float64)
    y_env = np.zeros(4, dtype=np.float64)
    c_rep = np.zeros(4, dtype=np.float64)
    onset_buf = [np.zeros(4, dtype=np.float64) for _ in range(params.onset_lag_steps)]
    T_mat = np.zeros((4, 4), dtype=np.float64)
    e_prev = np.zeros(4, dtype=np.float64)
    p_pred_prev = 0.0

    sched = build_fourglo_schedule(hab_seqs, probe_seq, params) if stim_pA != 0.0 else {}
    max_ctrl_steps = int(round(r4.max_total_s / dt_ctrl))

    active_rates_e = np.full((n_active, len(net.areas)), np.nan, dtype=np.float64)
    active_v1_ch = np.full((n_active, 4), np.nan, dtype=np.float64)
    active_pfc_s = np.full(n_active, np.nan, dtype=np.float64)
    yhat_trace = np.full((n_active, 4), np.nan, dtype=np.float64)
    eprev_trace = np.full((n_active, 4), np.nan, dtype=np.float64)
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
                i_ext[mask] += np.float32(x_static_eff * stim_pA)

        w_scale = (
            np.where(ee_edge_mask, 0.5 + 0.5 * x_syn[edge_pre], 1.0).astype(np.float32)
            if u_dep != 0.0
            else np.where(ee_edge_mask, w_static, 1.0).astype(np.float32)
        )

        # Pre-chunk causal context readout
        phi = np.clip((c_rep - params.th_rep) / params.th_width, 0.0, 1.0)
        T_eff = T_mat.copy()
        for m in range(4):
            off = [T_mat[m, n] for n in range(4) if n != m]
            T_eff[m, m] = T_mat[m, m] * max(0.0, 1.0 - max(off))
        y_raw = np.clip(phi @ T_eff, 0.0, 1.0)
        y_sec = float(np.partition(y_raw, -2)[-2])
        y_hat = np.clip(params.yhat_wta_gain * np.maximum(0.0, y_raw - y_sec), 0.0, 1.0)

        if g_ctx_pA != 0.0:
            # F3 phasic surprise precision gain (exact 1.0 when l_mod == 0)
            m_gain = 1.0 + fundaid.l_mod * fundaid.mod_gain_scale * p_pred_prev
            ex_drv = min(1.0, float(e_prev[0] + e_prev[1]))
            ey_drv = min(1.0, float(e_prev[2] + e_prev[3]))
            if ex_drv > 0.0:
                i_ext[pfc_s_x] += np.float32(g_ctx_pA * m_gain * ex_drv)
            if ey_drv > 0.0:
                i_ext[pfc_s_y] += np.float32(g_ctx_pA * m_gain * ey_drv)

        if cur_state == TrialState.ACTIVE and 0 <= cur_active < n_active:
            yhat_trace[cur_active] = y_hat
            eprev_trace[cur_active] = e_prev

        state, sp_j = step_fn(state, jnp.asarray(i_ext, dtype=jnp.float32), jnp.asarray(w_scale, dtype=jnp.float32))
        sp = np.asarray(sp_j, dtype=np.float64)
        v_end = np.asarray(state["V_mV"], dtype=np.float64)
        if not (np.all(np.isfinite(sp)) and np.all(np.isfinite(v_end)) and np.all(np.isfinite(T_mat))):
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

        # Post-chunk causal context readout (F2 interpolates 3-neuron PFC(M) with 9-neuron V1(S)+V4(M)+PFC(M))
        r_pfc_inst = np.array([float(np.sum(sp_counts[pfc_m_masks[m]])) / (3.0 * dt_ctrl) for m in range(4)])
        r_pfc_f = a_rctx * r_pfc_f + (1.0 - a_rctx) * r_pfc_inst
        if fundaid.l_mem > 0.0:
            r_buf_inst = np.array([float(np.sum(sp_counts[hier_buf_masks[m]])) / (n_hier_buf[m] * dt_ctrl) for m in range(4)])
            r_buf_f = a_buf * r_buf_f + (1.0 - a_buf) * r_buf_inst
            r_ctx_eff = (1.0 - fundaid.l_mem) * r_pfc_f + fundaid.l_mem * r_buf_f
        else:
            r_ctx_eff = r_pfc_f

        base_eff = (1.0 - fundaid.l_mem) * params.r_ctx_base_hz + fundaid.l_mem * fundaid.mem_base_hz
        norm_eff = (1.0 - fundaid.l_mem) * params.y_norm_hz + fundaid.l_mem * fundaid.mem_norm_hz
        y_abs = np.clip(np.maximum(0.0, r_ctx_eff - base_eff) / norm_eff, 0.0, 1.0)
        second_max = float(np.partition(y_abs, -2)[-2])
        y_tgt = np.clip(np.maximum(0.0, y_abs - second_max - params.wta_margin), 0.0, 1.0)
        p_pred = float(np.clip((float(np.max(y_hat)) - params.p_pred_thr) / params.p_pred_width, 0.0, 1.0))
        r_sec_other = np.array([max(r_ctx_eff[k] for k in range(4) if k != n) for n in range(4)])
        s_ch = (
            np.clip((r_ctx_eff - r_sec_other - params.s_ch_contrast_thr) / params.s_ch_contrast_width, 0.0, 1.0)
            * np.clip((r_ctx_eff - params.s_ch_rate_thr_hz) / params.s_ch_rate_width_hz, 0.0, 1.0)
        )
        s_other = float(np.sum(s_ch)) - s_ch
        yh_max = float(np.max(y_hat))
        y_hat_dir = (y_hat / yh_max) if yh_max > 1e-6 else np.zeros(4, dtype=np.float64)
        e_pos = p_pred * np.maximum(0.0, y_tgt - y_hat)
        e_neg = p_pred * (1.0 + fundaid.l_mod * fundaid.mod_eneg_scale) * s_other * y_hat_dir
        e_prev = np.clip(e_pos + e_neg, 0.0, 1.0)
        p_pred_prev = p_pred
        if g_ctx_pA != 0.0:
            T_mat = np.clip(a_T * T_mat + params.eta_T * dt_ctrl * np.outer(phi, y_tgt), 0.0, 1.0)
        onset = params.onset_gain * np.maximum(0.0, y_tgt - y_env)
        onset_delayed = onset_buf.pop(0)
        onset_buf.append(onset)
        c_rep = a_rep * c_rep + onset_delayed
        y_env = np.maximum(params.env_decay * y_env, y_tgt)

        if cur_state == TrialState.ACTIVE and 0 <= cur_active < n_active:
            for ai in range(len(net.areas)):
                active_rates_e[cur_active, ai] = float(np.sum(sp_counts[area_e_masks[ai]])) / (n_e_per_area[ai] * dt_ctrl)
            for ch in range(4):
                active_v1_ch[cur_active, ch] = float(np.sum(sp_counts[v1_e_ch[ch]])) / (n_v1_ch[ch] * dt_ctrl)
            active_pfc_s[cur_active] = float(np.sum(sp_counts[pfc_s_all])) / (12.0 * dt_ctrl)

        r_pfc = np.array([float(np.sum(sp[:, pfc_d_masks[ch]])) / (3.0 * dt_ctrl) for ch in range(N_CHANNELS)])
        r_filt = alpha_filt * r_filt + (1.0 - alpha_filt) * r_pfc
        if cur_state == TrialState.ITI:
            act = np.zeros(2, dtype=np.float64)
        else:
            # F1 fixation-hold clamp attenuates novelty-evoked motor bleed only when e_prev > 0
            g_hold = (
                1.0 - fundaid.l_gaze * min(1.0, 2.0 * float(np.sum(e_prev))) * fundaid.gaze_clamp_frac
                if fundaid.l_gaze > 0.0
                else 1.0
            )
            act = -g_hold * r1.motor_gain * np.array([r_filt[0] - r_filt[1], r_filt[2] - r_filt[3]], dtype=np.float64)
        obs, info = env.step(act)
        if info["state"] == TrialState.ACTIVE:
            active_r.append(float(info["r"]))
        if info["event"] == "COMPLETED":
            completed = True
            break

    s0 = params.probe_p4_step
    s1 = s0 + params.evoked_window_steps
    p4_ch = TOK_IDX[probe_seq[3]]
    total_dur_s = max(dt_ctrl, float(len(active_r)) * dt_ctrl + r1.iti_ms * 1e-3)
    return {
        "completed": completed,
        "aborts": int(env.n_aborted),
        "all_finite": all_finite,
        "err": float(np.mean(active_r)) if active_r else float("nan"),
        "max_r_50": float(max(active_r[50:])) if len(active_r) > 50 else float("nan"),
        "max_cell_rate_hz": float(np.max(total_spikes) / total_dur_s),
        "ev": {a: float(np.mean(active_rates_e[s0:s1, ai])) if completed else float("nan") for ai, a in enumerate(net.areas)},
        "v1_ch": float(np.mean(active_v1_ch[s0:s1, p4_ch])) if completed else float("nan"),
        "pfc_s": float(np.mean(active_pfc_s[s0:s1])) if completed else float("nan"),
        "T_mat": T_mat.tolist(),
        "yhat_ev_mean": np.mean(yhat_trace[s0:s1], axis=0).tolist() if completed else [float("nan")] * 4,
        "yhat_max_ev": float(np.mean(np.max(yhat_trace[s0:s1], axis=1))) if completed else float("nan"),
        "eprev_sum_ev": float(np.mean(np.sum(eprev_trace[s0:s1], axis=1))) if completed else float("nan"),
    }


def _bundle_worker(args: tuple[str, dict[str, Any], int, float]) -> tuple[str, int, dict[str, dict[str, Any]]]:
    tag, f_dict, seed, g_ctx_override = args
    net = build_adexeph_network("lite")
    params = LiteR6Params()
    fundaid = FundaidConfig(**f_dict)
    out: dict[str, dict[str, Any]] = {}
    for cname, hab, probe, alpha, stim_on, u_dep, g_ctx_on in FOURGLO_CONDITIONS:
        out[cname] = run_adexeph_fourglo_fundaid_trial(
            net,
            seed=seed,
            fundaid=fundaid,
            hab_seqs=hab,
            probe_seq=probe,
            alpha=alpha,
            stim_pA=params.r4.stim_pA if stim_on else 0.0,
            u_dep=u_dep,
            g_ctx_pA=g_ctx_override if g_ctx_on else 0.0,
            params=params,
        )
    return tag, seed, out


def _pair_summary(vals_a: list[float], vals_b: list[float]) -> dict[str, Any]:
    diffs = np.asarray(vals_a, dtype=np.float64) - np.asarray(vals_b, dtype=np.float64)
    if not np.all(np.isfinite(diffs)):
        return {"mean": float("nan"), "p_sf": float("nan"), "n_pos": int(np.sum(diffs > 0.0)), "n": int(diffs.size)}
    return {
        "mean": float(np.mean(diffs)),
        "p_sf": float(_exact_sign_flip_p(diffs.tolist())),
        "n_pos": int(np.sum(diffs > 0.0)),
        "n": int(diffs.size),
    }


def summarize_point(tag: str, fundaid: FundaidConfig, seeds: list[int], by_seed: dict[int, dict[str, dict[str, Any]]]) -> dict[str, Any]:
    def col(c: str, k: str, sub: str | None = None) -> list[float]:
        return [float(by_seed[s][c][k][sub]) if sub is not None else float(by_seed[s][c][k]) for s in seeds]

    aborts_by_cond = {
        c: int(sum(int(by_seed[s][c]["aborts"]) for s in seeds))
        for c in FOURGLO_COND_NAMES
        if any(int(by_seed[s][c]["aborts"]) > 0 for s in seeds)
    }
    n_done = sum(1 for s in seeds for c in FOURGLO_COND_NAMES if by_seed[s][c]["completed"])
    n_total = len(seeds) * len(FOURGLO_CONDITIONS)
    t_ab = [float(by_seed[s]["AAAB_std"]["T_mat"][0][1]) for s in seeds]
    t_off = [float(np.mean([by_seed[s]["AAAB_std"]["T_mat"][0][k] for k in (0, 2, 3)])) for s in seeds]
    t_ns = [float(by_seed[s]["NoStim"]["T_mat"][0][1]) for s in seeds]
    return {
        "tag": tag,
        "fundaid": asdict(fundaid),
        "n_done": n_done,
        "n_total": n_total,
        "total_aborts": sum(aborts_by_cond.values()),
        "aborts_by_cond": aborts_by_cond,
        "max_r50": float(max(by_seed[s][c]["max_r_50"] for s in seeds for c in FOURGLO_COND_NAMES if np.isfinite(by_seed[s][c]["max_r_50"]))),
        "nostim_yh_max_ev": float(np.mean(col("NoStim", "yhat_max_ev"))),
        "nostim_e_sum_ev": float(np.mean(col("NoStim", "eprev_sum_ev"))),
        "aaab_e_sum_ev": float(np.mean(col("AAAB_std", "eprev_sum_ev"))),
        "aaaa_e_sum_ev": float(np.mean(col("AAAA_rep_go", "eprev_sum_ev"))),
        "aaac_e_sum_ev": float(np.mean(col("AAAC_nov_go", "eprev_sum_ev"))),
        "contrasts": {
            "expch_lo_v1_ch": _pair_summary(col("AAAB_std", "v1_ch"), col("AAAA_rep_go", "v1_ch")),
            "expch_lo_sstd_abl": _pair_summary(
                [a - b for a, b in zip(col("AAAB_std", "v1_ch"), col("AAAA_rep_go", "v1_ch"))],
                [a - b for a, b in zip(col("NoSTD_AAAB_std", "v1_ch"), col("NoSTD_AAAA_rep_go", "v1_ch"))],
            ),
            "pure_ssa_v1_ch": _pair_summary(col("DCBA_ms", "v1_ch"), col("AAAA_rep_go", "v1_ch")),
            "t_selectivity": _pair_summary(t_ab, t_off),
            "t_vs_nostim": _pair_summary(t_ab, t_ns),
            "rep_go_pfc": _pair_summary(col("AAAA_rep_go", "ev", "PFC"), col("AAAB_std", "ev", "PFC")),
            "rep_go_ctx_abl": _pair_summary(
                [a - b for a, b in zip(col("AAAA_rep_go", "ev", "PFC"), col("AAAB_std", "ev", "PFC"))],
                [a - b for a, b in zip(col("NoCtx_AAAA_rep_go", "ev", "PFC"), col("NoCtx_AAAB_std", "ev", "PFC"))],
            ),
            "nov_go_pfc": _pair_summary(col("AAAC_nov_go", "ev", "PFC"), col("AAAB_std", "ev", "PFC")),
            "nov_go_ctx_abl": _pair_summary(
                [a - b for a, b in zip(col("AAAC_nov_go", "ev", "PFC"), col("AAAB_std", "ev", "PFC"))],
                [a - b for a, b in zip(col("NoCtx_AAAC_nov_go", "ev", "PFC"), col("NoCtx_AAAB_std", "ev", "PFC"))],
            ),
        },
    }


def run_fundaid_ladder(
    points: list[tuple[str, FundaidConfig]],
    *,
    seeds: list[int] | None = None,
    receipt_path: Path | None = None,
    max_workers: int = 8,
    g_ctx_pA: float | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    use_seeds = list(FUNDAID_DIAG_SEEDS_8 if seeds is None else seeds)
    validate_techtree_seeds(use_seeds, "lite")
    g_ctx_val = float(LiteR6Params().g_ctx_pA if g_ctx_pA is None else g_ctx_pA)
    tasks = [(tag, asdict(cfg), s, g_ctx_val) for tag, cfg in points for s in use_seeds]
    collected: dict[str, dict[int, dict[str, dict[str, Any]]]] = {tag: {} for tag, _ in points}
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers, mp_context=ctx) as ex:
        for tag, s, out in ex.map(_bundle_worker, tasks):
            collected[tag][s] = out

    summaries = [summarize_point(tag, cfg, use_seeds, collected[tag]) for tag, cfg in points]
    receipt: dict[str, Any] = {
        "schema_version": "lite_r6_fundaid_ladder_v1",
        "tag": "HYBRID_DIAGNOSTIC",
        "author": "HN",
        "engine": "jaxfne==0.5.19",
        "zero_omissions_verified": True,
        "empirical_omission_data_accessed": False,
        "seeds": use_seeds,
        "elapsed_s": float(time.perf_counter() - t0),
        "points": summaries,
    }
    if receipt_path is not None:
        receipt_path = Path(receipt_path)
        receipt_path.parent.mkdir(parents=True, exist_ok=True)
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt
