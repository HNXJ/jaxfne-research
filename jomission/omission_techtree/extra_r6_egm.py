"""Tier 4 Extra (10-area V1->V2->V4->MT->TEO->TE->LIP->7A->FEF->PFC, N=450) Rung 6: Omission-Free FourGLO EGM.

Additive module preserving Lite R1-R8, Mid R1-R8, Large R1-R8, and Extra R1-R5 verbatim.
Reuses frozen ``EGMParams()`` (``V1(M)`` afferent, ``g_ctx_pA=240.0``, ``g_fb=0.0``, ``g_om_pA=0.0``)
with the 10-area controller selected on unused diagnostic seeds ``[17135..17138]``:
``kp_sens_pA=320.0``, ``motor_gain=0.24``, ``kd_sens_pA=70.0``, ``acq_margin_s=14.0``
(``max_total_s=30.6 s``).

``run_extra_fourglo_egm_trial`` is an exact bitwise replica of
``lite_r6_egm.run_adexeph_fourglo_egm_trial`` except that it honors
``r4.max_total_s - r4.active_duration_s`` (avoiding the hardcoded ``+ 7.0 s`` timeout in
``lite_r6_egm.py:299``) and records an optional non-gating R2-lag-aligned ``ev_lag`` companion
dict. Exact ``ER6-G1..ER6-G6`` gates match ``LR6-G1..LR6-G6`` with zero relaxation.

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
from dataclasses import asdict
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
from jomission.omission_techtree.extra_r4_glo import ExtraR4Params
from jomission.omission_techtree.lite_r1_fixation import (
    OI_BLUE,
    OI_GREEN,
    OI_ORANGE,
    OI_SKY,
    OI_VERMILION,
    LiteR1Params,
    _start_pos_from_seed,
    _summary_stats,
    run_spontaneous_1s,
)
from jomission.omission_techtree.lite_r3_lthab import LiteR3Params
from jomission.omission_techtree.lite_r4_glo import _get_cached_stepper, _rel_fig_path
from jomission.omission_techtree.lite_r6_egm import (
    EGMParams,
    EGMState,
    build_variable_schedule,
    egm_predict,
    egm_step,
)
from jomission.omission_techtree.lite_r6_fourglo import (
    AAAB_HAB,
    DT005_COND_NAMES,
    FOURGLO_COND_NAMES,
    FOURGLO_CONDITIONS,
    TOK_IDX,
    LiteR6Params,
    _pair_contrast,
    holm_bonferroni,
)

EXTRA_R6_DEV_SEEDS_20: list[int] = list(range(17431, 17451))
EXTRA_R6_DT005_SEEDS_6: list[int] = list(range(17431, 17437))
EXTRA_R6_V2_DEV_SEEDS_60: list[int] = list(range(17451, 17511))
EXTRA_R6_V2_DT005_SEEDS_6: list[int] = list(range(17451, 17457))
EXTRA_R6_MC_SIGN_FLIP_B: int = 100_000
EXTRA_R6_MC_SIGN_FLIP_SEED: int = 20270101
EXTRA_R6_KP_SENS_PA: float = 320.0
EXTRA_R6_MOTOR_GAIN: float = 0.24
EXTRA_R6_KD_SENS_PA: float = 70.0
EXTRA_R6_ACQ_MARGIN_S: float = 14.0
EXTRA_R6_EGM_PARAMS: EGMParams = EGMParams()
EXTRA_R6_BASE_PARAMS: LiteR6Params = LiteR6Params(
    r4=ExtraR4Params(
        r3=LiteR3Params(
            r1=LiteR1Params(
                kp_sens_pA=EXTRA_R6_KP_SENS_PA,
                motor_gain=EXTRA_R6_MOTOR_GAIN,
                kd_sens_pA=EXTRA_R6_KD_SENS_PA,
            )
        ),
        acq_margin_s=EXTRA_R6_ACQ_MARGIN_S,
    )
)
_AREA_BOUNDARIES: tuple[int, ...] = tuple(45 * i for i in range(1, 10))
_AREA_YTICKS: list[int] = [45 * i + 22 for i in range(10)]


def _extra_r6_pair_contrast(vals_a: list[float], vals_b: list[float]) -> dict[str, Any]:
    """Paired contrast using exact 2^n sign-flip for n<=20 and seeded Phipson-Smyth MC for n>20."""
    if len(vals_a) <= 20:
        return _pair_contrast(vals_a, vals_b)
    diffs = np.asarray(vals_a, dtype=np.float64) - np.asarray(vals_b, dtype=np.float64)
    st = _summary_stats(diffs.tolist())
    if not np.all(np.isfinite(diffs)):
        p_sf = float("nan")
    else:
        n = int(diffs.size)
        obs = abs(float(np.mean(diffs)))
        if obs == 0.0:
            p_sf = 1.0
        else:
            rng = np.random.default_rng(EXTRA_R6_MC_SIGN_FLIP_SEED)
            ge = 0
            remaining = int(EXTRA_R6_MC_SIGN_FLIP_B)
            while remaining > 0:
                chunk = min(25_000, remaining)
                signs = rng.integers(0, 2, size=(chunk, n), dtype=np.int8) * 2.0 - 1.0
                ge += int(np.sum(np.abs((signs @ diffs) / n) >= obs - 1e-12))
                remaining -= chunk
            p_sf = float((ge + 1) / (EXTRA_R6_MC_SIGN_FLIP_B + 1))
    st["p_sf_two_sided"] = p_sf
    st["n_pos"] = int(np.sum(diffs > 0.0))
    st["n"] = int(diffs.size)
    st["p_sf_method"] = f"mc_sign_flip_{EXTRA_R6_MC_SIGN_FLIP_B}_seed{EXTRA_R6_MC_SIGN_FLIP_SEED}"
    return st


def run_extra_fourglo_egm_trial(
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
    egm_params: EGMParams = EXTRA_R6_EGM_PARAMS,
    base_params: LiteR6Params = EXTRA_R6_BASE_PARAMS,
    dt_ms_override: float | None = None,
    record_trace: bool = False,
    ev_area_lag_steps: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Exact bitwise replica of ``run_adexeph_fourglo_egm_trial`` honoring ``r4.max_total_s``.

    When ``base_params`` is ``LiteR6Params()``, ``r4.max_total_s - r4.active_duration_s == 7.0``
    and outputs match ``run_adexeph_fourglo_egm_trial`` bit-for-bit. When ``base_params.r4`` is
    ``ExtraR4Params(..., acq_margin_s=14.0)``, acquisition margin becomes ``14.0 s`` (``30.6 s``
    total timeout on 16.6 s active trials). ``ev_area_lag_steps`` records a non-gating
    lag-aligned ``ev_lag`` companion dict without altering ``ev`` or any simulation state.
    """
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
    dt_ms = float(dt_ms_override if dt_ms_override is not None else r1.dt_ms)
    substeps = int(round((dt_ctrl * 1000.0) / dt_ms))
    ext_lam = (r1.bg_rate_hz * 1e-3) * dt_ms
    alpha_filt = math.exp(-dt_ctrl / r1.tau_readout_s)
    alpha_fast = math.exp(-dt_ctrl / r3.tau_fast_s)
    alpha_rec = math.exp(-dt_ctrl / r3.tau_rec_s)
    active_dur_s = float(n_active) * dt_ctrl
    acq_margin_s = float(r4.max_total_s - r4.active_duration_s)
    max_ctrl_steps = int(round((active_dur_s + acq_margin_s) / dt_ctrl))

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
    pfc_s_all = pfc_s_x | pfc_s_y
    v1_m_all = v1_m_masks[0] | v1_m_masks[1] | v1_m_masks[2] | v1_m_masks[3]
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
    active_pfc_s = np.full(n_active, np.nan, dtype=np.float64)
    active_xsyn_v1m_mean = np.full(n_active, np.nan, dtype=np.float64)
    yhat_trace = np.full((n_active, 4), np.nan, dtype=np.float64)
    eprev_trace = np.full((n_active, 4), np.nan, dtype=np.float64)
    eneg_trace = np.full(n_active, np.nan, dtype=np.float64)
    total_spikes = np.zeros(net.n_neurons, dtype=np.float64)
    spike_chunks_20ms: list[np.ndarray] = []
    traj_r: list[float] = []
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

        r_v1m = np.array([float(np.sum(sp_counts[v1_m_masks[m]])) / (3.0 * dt_ctrl) for m in range(4)])
        _, _, _, e_neg = egm_step(egm, r_v1m, dt_ctrl_s=dt_ctrl, params=egm_params, update_T=(g_ctx_pA != 0.0))

        if cur_state == TrialState.ACTIVE and 0 <= cur_active < n_active:
            eneg_trace[cur_active] = float(np.sum(e_neg))
            for ai in range(len(net.areas)):
                active_rates_e[cur_active, ai] = float(np.sum(sp_counts[area_e_masks[ai]])) / (n_e_per_area[ai] * dt_ctrl)
            for ch in range(4):
                active_v1_ch[cur_active, ch] = float(np.sum(sp_counts[v1_e_ch[ch]])) / (n_v1_ch[ch] * dt_ctrl)
            active_pfc_s[cur_active] = float(np.sum(sp_counts[pfc_s_all])) / (12.0 * dt_ctrl)
            active_xsyn_v1m_mean[cur_active] = float(np.mean(x_syn[v1_m_all]))
            if record_trace:
                spike_chunks_20ms.append(sp_counts.astype(np.float32))

        r_pfc = np.array([float(np.sum(sp[:, pfc_d_masks[ch]])) / (3.0 * dt_ctrl) for ch in range(N_CHANNELS)])
        r_filt = alpha_filt * r_filt + (1.0 - alpha_filt) * r_pfc
        act = (
            np.zeros(2, dtype=np.float64)
            if cur_state == TrialState.ITI
            else -r1.motor_gain * np.array([r_filt[0] - r_filt[1], r_filt[2] - r_filt[3]], dtype=np.float64)
        )
        obs, info = env.step(act)
        if info["state"] == TrialState.ACTIVE:
            rv = float(info["r"])
            active_r.append(rv)
            if record_trace:
                traj_r.append(rv)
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

    ev = {a: float(np.mean(active_rates_e[s0:s1, ai])) if completed else float("nan") for ai, a in enumerate(net.areas)}
    if ev_area_lag_steps is not None:
        ev_lag: dict[str, float] = {}
        for ai, a in enumerate(net.areas):
            lag = int(ev_area_lag_steps.get(a, 0))
            if lag < 0 or s1 + lag > n_active:
                raise ValueError(
                    f"Invalid ev_area_lag_steps[{a!r}]={lag}: requires 0 <= lag and {s1 + lag} <= {n_active}."
                )
            ev_lag[a] = float(np.mean(active_rates_e[s0 + lag : s1 + lag, ai])) if completed else float("nan")
    else:
        ev_lag = dict(ev)

    res: dict[str, Any] = {
        "completed": completed,
        "aborts": int(env.n_aborted),
        "all_finite": all_finite,
        "err": float(np.mean(active_r)) if active_r else float("nan"),
        "max_r_50": float(max(active_r[50:])) if len(active_r) > 50 else float("nan"),
        "max_cell_rate_hz": float(np.max(total_spikes) / total_dur_s),
        "ev": ev,
        "ev_lag": ev_lag,
        "v1_ch": float(np.mean(active_v1_ch[s0:s1, p4_ch])) if completed else float("nan"),
        "pfc_s": float(np.mean(active_pfc_s[s0:s1])) if completed else float("nan"),
        "x_syn_mean_active": float(np.nanmean(active_xsyn_v1m_mean)) if completed else float("nan"),
        "T_mat": egm.T_mat.tolist(),
        "yhat_ev_mean": np.mean(yhat_trace[s0:s1], axis=0).tolist() if completed else [float("nan")] * 4,
        "yhat_max_ev": float(np.mean(np.max(yhat_trace[s0:s1], axis=1))) if completed else float("nan"),
        "eprev_sum_ev": float(np.mean(np.sum(eprev_trace[s0:s1], axis=1))) if completed else float("nan"),
        "pre_p4_yhat": float(np.max(yhat_trace[s0 - 1])) if completed else float("nan"),
        "max_p3_eneg": max_p3_eneg,
    }
    if record_trace:
        res["trace"] = {
            "spike_chunks_20ms": np.asarray(spike_chunks_20ms, dtype=np.float32),
            "traj_r": np.asarray(traj_r, dtype=np.float64),
            "yhat_trace": yhat_trace,
            "eprev_trace": eprev_trace,
        }
    return res


def _extra_r6_task(
    task: tuple[str, int, tuple[str, ...], dict[str, Any], float, float, float, float],
) -> tuple[str, int, dict[str, dict[str, Any]]]:
    """Balanced spawn worker executing a chunk of FourGLO conditions at dt=0.1 or dt=0.05 ms."""
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    enable_xla_cache()

    kind, seed, cnames, egm_dict, kp_sens_pA, motor_gain, kd_sens_pA, acq_margin_s = task
    net = build_adexeph_network("extra")
    egm_p = EGMParams(**egm_dict)
    base_p = LiteR6Params(
        r4=ExtraR4Params(
            r3=LiteR3Params(
                r1=LiteR1Params(
                    kp_sens_pA=float(kp_sens_pA),
                    motor_gain=float(motor_gain),
                    kd_sens_pA=float(kd_sens_pA),
                )
            ),
            acq_margin_s=float(acq_margin_s),
        )
    )
    cmap = {c[0]: c for c in FOURGLO_CONDITIONS}
    dt_override = 0.05 if kind == "dt005" else None

    out: dict[str, dict[str, Any]] = {}
    for cname in cnames:
        _, hab, probe, alpha, stim_on, u_dep, g_ctx_on = cmap[cname]
        out[cname] = run_extra_fourglo_egm_trial(
            net,
            seed=seed,
            hab_seqs=hab,
            probe_seq=probe,
            alpha=alpha,
            stim_pA=base_p.r4.stim_pA if stim_on else 0.0,
            u_dep=u_dep,
            g_ctx_pA=egm_p.g_ctx_pA if g_ctx_on else 0.0,
            egm_params=egm_p,
            base_params=base_p,
            dt_ms_override=dt_override,
            ev_area_lag_steps=EXTRA_R3_AREA_LAG_STEPS,
        )
    return kind, int(seed), out


def _plot_extra_r6_v0_schematic(net: AdexEphNetwork, out_path: Path, title: str, footer: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path.parent.mkdir(parents=True, exist_ok=True)
    areas = list(net.areas)
    n_areas = len(areas)
    area_x = [0.40 + i * 1.12 for i in range(n_areas)]
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(17.0, 4.9), gridspec_kw={"width_ratios": [2.05, 1.0]})
    ax0.set_xlim(-0.85, area_x[-1] + 0.85)
    ax0.set_ylim(-0.65, 3.65)
    ax0.axis("off")
    ax0.set_title(title, fontsize=10.3, fontweight="bold")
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
    ax0.text(0.5 * (area_x[0] + area_x[-1]), -0.25, footer, ha="center", va="center", fontsize=6.5, color="#333333")

    k = net.eph_kernel
    exc_dst = net.is_exc[k["dst"]]
    ax1.scatter(k["src"][exc_dst], k["dst"][exc_dst], s=3, color=OI_BLUE, alpha=0.55, label=f"E ({int(np.sum(net.is_exc))})")
    ax1.scatter(k["src"][~exc_dst], k["dst"][~exc_dst], s=3, color=OI_VERMILION, alpha=0.55, label=f"PV ({int(np.sum(~net.is_exc))})")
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
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_extra_r6_v1_spont(net: AdexEphNetwork, spont: dict[str, Any], out_path: Path, ver_tag: str, seed: int, mg: float) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sp_arr = np.asarray(spont["spikes"], dtype=np.float64)
    t_idx, n_idx = np.where(sp_arr > 0)
    t_ms = t_idx * 0.1
    exc_pts = net.is_exc[n_idx]
    fig, ax = plt.subplots(figsize=(10.6, 5.4))
    ax.scatter(t_ms[exc_pts], n_idx[exc_pts], s=1.6, color=OI_BLUE, alpha=0.75, label=f"E ({int(np.sum(net.is_exc))})")
    ax.scatter(t_ms[~exc_pts], n_idx[~exc_pts], s=2.4, color=OI_VERMILION, alpha=0.85, label=f"PV ({int(np.sum(~net.is_exc))})")
    for b in _AREA_BOUNDARIES:
        ax.axhline(b, color="#777777", ls="--", lw=0.65)
    ax.set_yticks(_AREA_YTICKS)
    ax.set_yticklabels(list(net.areas), fontsize=8.4, fontweight="bold")
    ax.set_xlabel("Time (ms, dt = 0.1 ms)")
    ax.set_ylabel("Area (neuron index)")
    ax.set_title(
        f"V1: Extra R6{ver_tag} Spontaneous 1.0 s Raster (alpha = 0.02, mg = {mg:.2f}, seed = {seed}, "
        f"max = {spont['max_cell_rate_hz']:.1f} Hz, v_corr = {spont['V_mV_corr']:.4f})",
        fontsize=9.5,
        fontweight="bold",
        pad=24,
    )
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.01), ncol=2, fontsize=8, frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_extra_r6_v2(demo: dict[str, Any], out_path: Path, ver_tag: str, seed: int, n_neurons: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tr = demo["trace"]
    sp = tr["spike_chunks_20ms"]
    t_s = np.arange(sp.shape[0]) * 0.02
    demo_aborts = int(demo["aborts"])
    fig, axes = plt.subplots(3, 1, figsize=(11.0, 7.6), sharex=True)
    ts, ns = np.nonzero(sp > 0)
    axes[0].scatter(t_s[ts], ns, s=0.6, c=OI_BLUE, alpha=0.6)
    for b in _AREA_BOUNDARIES:
        axes[0].axhline(b, color="0.5", ls="--", lw=0.6)
    axes[0].axvline(16.1, color=OI_VERMILION, ls=":", lw=1.0)
    axes[0].set_ylabel(f"Neuron (0-{n_neurons - 1})")
    axes[0].set_title(
        f"V2: Extra R6{ver_tag} (EGM) Closed-Loop AAAC_nov_go Trial (seed = {int(seed)}, aborts = {demo_aborts})",
        fontsize=10.2,
        fontweight="bold",
        pad=28,
    )

    axes[1].plot(t_s[: tr["traj_r"].size], tr["traj_r"], color=OI_GREEN, lw=1.1, label="Gaze error r")
    axes[1].axhline(1.0, color=OI_VERMILION, ls="--", lw=0.8, label="Bound (1.0)")
    axes[1].axvline(16.1, color=OI_VERMILION, ls=":", lw=1.0)
    axes[1].set_ylabel("Error r")
    axes[1].legend(loc="lower right", bbox_to_anchor=(1.0, 1.01), fontsize=8, ncol=2, frameon=True)

    yh = tr["yhat_trace"]
    ep = tr["eprev_trace"]
    ep_sum = np.sum(ep, axis=1)
    t_p = np.arange(yh.shape[0]) * 0.02
    finite_vals = np.concatenate([yh[:, 1][np.isfinite(yh[:, 1])], ep_sum[np.isfinite(ep_sum)]])
    ymax_ctx = float(max(1.20, float(np.max(finite_vals)) * 1.15)) if finite_vals.size > 0 else 1.25
    axes[2].plot(t_p, yh[:, 1], color=OI_BLUE, lw=1.1, label="y_hat[B]")
    axes[2].plot(t_p, ep_sum, color=OI_ORANGE, lw=1.0, label="sum(e_prev)")
    axes[2].axvline(16.1, color=OI_VERMILION, ls=":", lw=1.0)
    axes[2].set_ylabel("Context")
    axes[2].set_xlabel("ACTIVE Time (s)")
    axes[2].set_ylim(-0.05, ymax_ctx)
    axes[2].legend(loc="lower right", bbox_to_anchor=(1.0, 1.01), fontsize=8, ncol=2, frameon=True)

    fig.subplots_adjust(hspace=0.34)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_extra_r6_v3(receipt: dict[str, Any], out_path: Path, ver_tag: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path.parent.mkdir(parents=True, exist_ok=True)
    c = receipt["contrasts"]
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.4))

    labels = ["ExpCh LO\nV1_ch(AB-AA)", "Pure SSA\nV1_ch(DCBA-AA)", "LO matched\nV1(AB-DCAB)"]
    vals = [c["expch_lo_v1_ch"]["mean"], c["pure_ssa_v1_ch"]["mean"], c["expch_lo_v1_matched"]["mean"]]
    axes[0].bar(labels, vals, color=[OI_BLUE, OI_SKY, OI_GREEN])
    axes[0].axhline(0.0, color="0.3", lw=0.8)
    axes[0].set_ylabel("Delta Rate (Hz)")
    axes[0].set_title(f"A. Local / SSA Contrasts (n={len(receipt['seeds'])})", fontsize=10, fontweight="bold")

    labels2 = ["Rep GO\nPFC(AA-AB)", "Rep GO\nNoCtx", "Nov GO\nPFC(AC-AB)", "Nov GO\nNoCtx"]
    vals2 = [
        c["rep_go_pfc"]["mean"],
        c["rep_go_pfc_noctx"]["mean"],
        c["nov_go_pfc"]["mean"],
        c["nov_go_pfc_noctx"]["mean"],
    ]
    axes[1].bar(labels2, vals2, color=[OI_VERMILION, "0.65", OI_ORANGE, "0.65"])
    axes[1].axhline(0.0, color="0.3", lw=0.8)
    axes[1].set_title("B. Global Oddball Dissociation", fontsize=10, fontweight="bold")

    t_row = np.asarray(receipt["summaries"]["AAAB_std"]["T_row0_mean"], dtype=np.float64)
    t_ns = np.asarray(receipt["summaries"]["NoStim"]["T_row0_mean"], dtype=np.float64)
    x = np.arange(4)
    axes[2].bar(x - 0.18, t_row, width=0.35, color=OI_BLUE, label="AAAB_std")
    axes[2].bar(x + 0.18, t_ns, width=0.35, color="0.65", label="NoStim")
    axes[2].set_xticks(x, ["A", "B", "C", "D"])
    axes[2].set_ylabel("T[A, n] (t=830)")
    axes[2].set_title("C. Transition Memory Row A", fontsize=10, fontweight="bold")
    axes[2].legend(fontsize=8)

    fig.suptitle(
        f"V3: Extra R6{ver_tag} (EGM) 10-Area FourGLO Atlas (passed = {receipt['passed']}, kp = {receipt['r1_kp_sens_pA']:.0f}, "
        f"mg = {receipt['r1_motor_gain']:.2f}, kd = {receipt['r1_kd_sens_pA']:.0f}, seeds = {receipt['seeds'][0]}..{receipt['seeds'][-1]})",
        fontsize=10.2,
        weight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def generate_extra_r6_v0_to_v3_figures(
    net: AdexEphNetwork,
    base_params: LiteR6Params,
    fig_dir: Path,
    receipt: dict[str, Any],
    spont: dict[str, Any],
    demo: dict[str, Any],
    *,
    fig_prefix: str = "extra_r6",
) -> dict[str, str]:
    """Generate 10-area Extra R6 V0-V3 Okabe-Ito/Tol figures (Tol wine #882255 for TE)."""
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    m_ver = re.search(r"_(v\d+)$", fig_prefix)
    ver_tag = f" {m_ver.group(1)}" if m_ver else ""
    r1 = base_params.r4.r3.r1
    kp = float(r1.kp_sens_pA)
    mg = float(r1.motor_gain)
    kd = float(r1.kd_sens_pA)
    v0 = fig_dir / f"{fig_prefix}_v0_schematic.png"
    v1 = fig_dir / f"{fig_prefix}_v1_spont_raster.png"
    v2 = fig_dir / f"{fig_prefix}_v2_closed_loop.png"
    v3 = fig_dir / f"{fig_prefix}_v3_atlas.png"
    _plot_extra_r6_v0_schematic(
        net,
        v0,
        f"V0: Extra R6{ver_tag} AdexEph + sSTD + EGM (N = {net.n_neurons}, {len(net.areas)} areas)",
        f"Frozen EGMParams: kp={kp:.0f} · mg={mg:.2f} · kd={kd:.0f} pA · max_t={base_params.r4.max_total_s:.1f} s · V1(M) afferent · zero omissions (g_om=0) · g_ctx=240 pA · g_fb=0",
    )
    _plot_extra_r6_v1_spont(net, spont, v1, ver_tag, int(receipt["seeds"][0]), mg)
    _plot_extra_r6_v2(demo, v2, ver_tag, int(receipt["seeds"][0]), net.n_neurons)
    _plot_extra_r6_v3(receipt, v3, ver_tag)
    return {k: _rel_fig_path(p) for k, p in (("V0", v0), ("V1", v1), ("V2", v2), ("V3", v3))}


def run_extra_r6_qualification(
    *,
    seeds: list[int] | None = None,
    fig_dir: Path | None = None,
    out_json: Path | None = None,
    egm_params: EGMParams = EXTRA_R6_EGM_PARAMS,
    base_params: LiteR6Params = EXTRA_R6_BASE_PARAMS,
    max_workers: int = 8,
    owner_authorized_extra_r6: bool = False,
    parent_commit: str = "7871d6fd",
    fig_prefix: str = "extra_r6",
    schema_version: str = "extra_r6_fourglo_v1",
    parent_negative_receipt: str | None = None,
) -> dict[str, Any]:
    """Execute frozen Tier 4 Extra R6 (FourGLO EGM) qualification against exact ER6-G1..ER6-G6."""
    if not owner_authorized_extra_r6:
        raise PermissionError("Extra R6 qualification requires owner_authorized_extra_r6=True.")
    if egm_params.g_om_pA != 0.0:
        raise RuntimeError(f"Extra R6 forbids omission current (g_om_pA={egm_params.g_om_pA}).")

    cache_info = enable_xla_cache()
    xla_cache_enabled = bool(cache_info.get("enabled", False))
    import jax
    import jaxfne

    t0 = time.perf_counter()
    use_seeds = validate_techtree_seeds(list(EXTRA_R6_DEV_SEEDS_20 if seeds is None else seeds), tier="extra")
    if len(use_seeds) < 20:
        raise ValueError(f"Extra R6 qualification requires >=20 seeds, got {len(use_seeds)}.")

    net = build_adexeph_network("extra")
    egm_dict = asdict(egm_params)
    r4 = base_params.r4
    r1 = r4.r3.r1
    kp_sens_pA = float(r1.kp_sens_pA)
    motor_gain = float(r1.motor_gain)
    kd_sens_pA = float(r1.kd_sens_pA)
    acq_margin_s = float(r4.max_total_s - r4.active_duration_s)

    rep_a = run_extra_fourglo_egm_trial(
        net, seed=use_seeds[0], hab_seqs=AAAB_HAB, probe_seq="AAAB",
        g_ctx_pA=egm_params.g_ctx_pA, egm_params=egm_params, base_params=base_params,
        ev_area_lag_steps=EXTRA_R3_AREA_LAG_STEPS,
    )
    rep_b = run_extra_fourglo_egm_trial(
        net, seed=use_seeds[0], hab_seqs=AAAB_HAB, probe_seq="AAAB",
        g_ctx_pA=egm_params.g_ctx_pA, egm_params=egm_params, base_params=base_params,
        ev_area_lag_steps=EXTRA_R3_AREA_LAG_STEPS,
    )
    repeat_diff = max(
        float(np.max(np.abs(np.asarray(rep_a["T_mat"]) - np.asarray(rep_b["T_mat"])))),
        float(np.max(np.abs(np.asarray(rep_a["yhat_ev_mean"]) - np.asarray(rep_b["yhat_ev_mean"])))),
        max(abs(rep_a["ev"][a] - rep_b["ev"][a]) for a in net.areas),
        abs(rep_a["err"] - rep_b["err"]),
    )

    dt005_seeds = use_seeds[:6]
    cond_chunks = [tuple(FOURGLO_COND_NAMES[i : i + 3]) for i in range(0, len(FOURGLO_COND_NAMES), 3)]
    tasks: list[tuple[str, int, tuple[str, ...], dict[str, Any], float, float, float, float]] = [
        ("dt005", s, (cname,), egm_dict, kp_sens_pA, motor_gain, kd_sens_pA, acq_margin_s)
        for s in dt005_seeds for cname in DT005_COND_NAMES
    ] + [
        ("main", s, chunk, egm_dict, kp_sens_pA, motor_gain, kd_sens_pA, acq_margin_s)
        for s in use_seeds for chunk in cond_chunks
    ]

    by_seed_01: dict[int, dict[str, dict[str, Any]]] = {s: {} for s in use_seeds}
    by_seed_005: dict[int, dict[str, dict[str, Any]]] = {s: {} for s in dt005_seeds}
    if max_workers > 1:
        ctx = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(max_workers=int(max_workers), mp_context=ctx) as ex:
            for kind, s, payload in ex.map(_extra_r6_task, tasks):
                if kind == "main":
                    by_seed_01[s].update(payload)
                else:
                    by_seed_005[s].update(payload)
    else:
        for task in tasks:
            kind, s, payload = _extra_r6_task(task)
            if kind == "main":
                by_seed_01[s].update(payload)
            else:
                by_seed_005[s].update(payload)

    def col(cond: str, key: str, sub: str | None = None) -> list[float]:
        return [
            float(by_seed_01[s][cond][key][sub]) if sub is not None else float(by_seed_01[s][cond][key])
            for s in use_seeds
        ]

    def t_ab(cond: str) -> list[float]:
        return [float(by_seed_01[s][cond]["T_mat"][0][1]) for s in use_seeds]

    def t_off(cond: str) -> list[float]:
        return [float(np.mean([by_seed_01[s][cond]["T_mat"][0][k] for k in (0, 2, 3)])) for s in use_seeds]

    per_cond_aborts = {c: int(sum(int(by_seed_01[s][c]["aborts"]) for s in use_seeds)) for c in FOURGLO_COND_NAMES}
    incomplete_by_cond = {
        c: [int(s) for s in use_seeds if not by_seed_01[s][c]["completed"]]
        for c in FOURGLO_COND_NAMES
        if any(not by_seed_01[s][c]["completed"] for s in use_seeds)
    }
    n_01_total = len(use_seeds) * len(FOURGLO_CONDITIONS)
    n_01_done = sum(1 for s in use_seeds for c in FOURGLO_COND_NAMES if by_seed_01[s][c]["completed"])
    total_aborts_01 = sum(per_cond_aborts.values())
    all_finite_01 = all(bool(by_seed_01[s][c]["all_finite"]) for s in use_seeds for c in FOURGLO_COND_NAMES)
    max_r50_01 = max(float(by_seed_01[s][c]["max_r_50"]) for s in use_seeds for c in FOURGLO_COND_NAMES if np.isfinite(by_seed_01[s][c]["max_r_50"]))
    max_rate_01 = max(float(by_seed_01[s][c]["max_cell_rate_hz"]) for s in use_seeds for c in FOURGLO_COND_NAMES)

    expch_lo_v1_ch = _extra_r6_pair_contrast(col("AAAB_std", "v1_ch"), col("AAAA_rep_go", "v1_ch"))
    expch_lo_v1_ch_nostd = _extra_r6_pair_contrast(col("NoSTD_AAAB_std", "v1_ch"), col("NoSTD_AAAA_rep_go", "v1_ch"))
    expch_lo_sstd_ablation = _extra_r6_pair_contrast(
        [a - b for a, b in zip(col("AAAB_std", "v1_ch"), col("AAAA_rep_go", "v1_ch"))],
        [a - b for a, b in zip(col("NoSTD_AAAB_std", "v1_ch"), col("NoSTD_AAAA_rep_go", "v1_ch"))],
    )
    pure_ssa_v1_ch = _extra_r6_pair_contrast(col("DCBA_ms", "v1_ch"), col("AAAA_rep_go", "v1_ch"))
    pure_ssa_v1_ch_nostd = _extra_r6_pair_contrast(col("NoSTD_DCBA_ms", "v1_ch"), col("NoSTD_AAAA_rep_go", "v1_ch"))
    pure_ssa_sstd_ablation = _extra_r6_pair_contrast(
        [a - b for a, b in zip(col("DCBA_ms", "v1_ch"), col("AAAA_rep_go", "v1_ch"))],
        [a - b for a, b in zip(col("NoSTD_DCBA_ms", "v1_ch"), col("NoSTD_AAAA_rep_go", "v1_ch"))],
    )
    expch_lo_v1_matched = _extra_r6_pair_contrast(col("AAAB_std", "ev", "V1"), col("DCAB_ms", "ev", "V1"))

    t_selectivity = _extra_r6_pair_contrast(t_ab("AAAB_std"), t_off("AAAB_std"))
    t_vs_nostim = _extra_r6_pair_contrast(t_ab("AAAB_std"), t_ab("NoStim"))

    rep_go_pfc = _extra_r6_pair_contrast(col("AAAA_rep_go", "ev", "PFC"), col("AAAB_std", "ev", "PFC"))
    rep_go_pfc_lag4 = _extra_r6_pair_contrast(col("AAAA_rep_go", "ev_lag", "PFC"), col("AAAB_std", "ev_lag", "PFC"))
    rep_go_pfc_noctx = _extra_r6_pair_contrast(col("NoCtx_AAAA_rep_go", "ev", "PFC"), col("NoCtx_AAAB_std", "ev", "PFC"))
    rep_go_ctx_ablation = _extra_r6_pair_contrast(
        [a - b for a, b in zip(col("AAAA_rep_go", "ev", "PFC"), col("AAAB_std", "ev", "PFC"))],
        [a - b for a, b in zip(col("NoCtx_AAAA_rep_go", "ev", "PFC"), col("NoCtx_AAAB_std", "ev", "PFC"))],
    )
    nov_go_pfc = _extra_r6_pair_contrast(col("AAAC_nov_go", "ev", "PFC"), col("AAAB_std", "ev", "PFC"))
    nov_go_pfc_lag4 = _extra_r6_pair_contrast(col("AAAC_nov_go", "ev_lag", "PFC"), col("AAAB_std", "ev_lag", "PFC"))
    nov_go_pfc_noctx = _extra_r6_pair_contrast(col("NoCtx_AAAC_nov_go", "ev", "PFC"), col("NoCtx_AAAB_std", "ev", "PFC"))
    nov_go_ctx_ablation = _extra_r6_pair_contrast(
        [a - b for a, b in zip(col("AAAC_nov_go", "ev", "PFC"), col("AAAB_std", "ev", "PFC"))],
        [a - b for a, b in zip(col("NoCtx_AAAC_nov_go", "ev", "PFC"), col("NoCtx_AAAB_std", "ev", "PFC"))],
    )
    nov_go_vs_dbac = _extra_r6_pair_contrast(col("AAAC_nov_go", "ev", "PFC"), col("DBAC_ms", "ev", "PFC"))
    rep_go_pfc_s = _extra_r6_pair_contrast(col("AAAA_rep_go", "pfc_s"), col("AAAB_std", "pfc_s"))
    nov_go_pfc_s = _extra_r6_pair_contrast(col("AAAC_nov_go", "pfc_s"), col("AAAB_std", "pfc_s"))
    ephaptic_aaab = _extra_r6_pair_contrast(col("AAAB_std", "ev", "PFC"), col("Alpha0_AAAB_std", "ev", "PFC"))
    ephaptic_aaac = _extra_r6_pair_contrast(col("AAAC_nov_go", "ev", "PFC"), col("Alpha0_AAAC_nov_go", "ev", "PFC"))

    holm_m4 = holm_bonferroni(
        {
            "pure_ssa_V1_ch_DCBA_minus_AAAA": pure_ssa_v1_ch["p_sf_two_sided"],
            "expected_change_LO_V1_AAAB_minus_DCAB": expch_lo_v1_matched["p_sf_two_sided"],
            "global_repeat_GO_PFC_AAAA_minus_AAAB": rep_go_pfc["p_sf_two_sided"],
            "novel_identity_GO_PFC_AAAC_minus_AAAB": nov_go_pfc["p_sf_two_sided"],
        }
    )

    nostim_yh_max = float(np.mean(col("NoStim", "yhat_max_ev")))
    nostim_e_sum = float(np.mean(col("NoStim", "eprev_sum_ev")))
    aaab_pre_p4 = float(np.mean(col("AAAB_std", "pre_p4_yhat")))
    aaab_max_p3_eneg = float(np.mean(col("AAAB_std", "max_p3_eneg")))

    s005_list = sorted(by_seed_005.keys())
    n_005_total = len(s005_list) * len(DT005_COND_NAMES)
    n_005_done = sum(1 for s in s005_list for c in DT005_COND_NAMES if by_seed_005[s][c]["completed"])
    total_aborts_005 = sum(int(by_seed_005[s][c]["aborts"]) for s in s005_list for c in DT005_COND_NAMES)
    all_finite_005 = all(bool(by_seed_005[s][c]["all_finite"]) for s in s005_list for c in DT005_COND_NAMES)
    max_rate_005 = max(float(by_seed_005[s][c]["max_cell_rate_hz"]) for s in s005_list for c in DT005_COND_NAMES)
    dt005_t_sel = float(
        np.mean([
            by_seed_005[s]["AAAB_std"]["T_mat"][0][1]
            - float(np.mean([by_seed_005[s]["AAAB_std"]["T_mat"][0][k] for k in (0, 2, 3)]))
            for s in s005_list
        ])
    )
    dt005_nostim_yh = float(np.mean([by_seed_005[s]["NoStim"]["yhat_max_ev"] for s in s005_list]))

    summaries: dict[str, Any] = {}
    for c in FOURGLO_COND_NAMES:
        summaries[c] = {
            "ev_mean": {a: float(np.mean(col(c, "ev", a))) for a in net.areas},
            "ev_lag_mean": {a: float(np.mean(col(c, "ev_lag", a))) for a in net.areas},
            "v1_ch_mean": float(np.mean(col(c, "v1_ch"))),
            "pfc_s_mean": float(np.mean(col(c, "pfc_s"))),
            "err_mean": float(np.mean(col(c, "err"))),
            "yhat_max_ev_mean": float(np.mean(col(c, "yhat_max_ev"))),
            "eprev_sum_ev_mean": float(np.mean(col(c, "eprev_sum_ev"))),
            "x_syn_mean_active": float(np.mean(col(c, "x_syn_mean_active"))),
            "T_row0_mean": np.mean([by_seed_01[s][c]["T_mat"][0] for s in use_seeds], axis=0).tolist(),
        }

    # Exact unchanged Lite R6 v4 / Mid R6 / Large R6 gates under ER6-G1..ER6-G6 (zero relaxation)
    gates = {
        "ER6-G1_closure_determinism_firewall": bool(
            n_01_done == n_01_total
            and total_aborts_01 == 0
            and all_finite_01
            and max_r50_01 < 1.0
            and max_rate_01 < 40.0
            and repeat_diff == 0.0
            and egm_params.g_om_pA == 0.0
            and net.eph_cross_area_edges == 0
        ),
        "ER6-G2_adaptation_lo_sstd": bool(
            expch_lo_v1_ch["mean"] > 0.0
            and expch_lo_v1_ch["p_sf_two_sided"] < 0.05
            and expch_lo_sstd_ablation["mean"] > 0.0
            and expch_lo_sstd_ablation["p_sf_two_sided"] < 0.05
        ),
        "ER6-G3_context_selectivity_nostim": bool(
            t_selectivity["mean"] > 0.0
            and t_selectivity["p_sf_two_sided"] < 0.05
            and t_vs_nostim["mean"] > 0.0
            and t_vs_nostim["p_sf_two_sided"] < 0.05
            and nostim_yh_max < 0.05
            and nostim_e_sum < 0.05
        ),
        "ER6-G4_go_dissociation_noctx": bool(
            rep_go_pfc["mean"] > 0.0
            and rep_go_pfc["p_sf_two_sided"] < 0.05
            and rep_go_ctx_ablation["mean"] > 0.0
            and rep_go_ctx_ablation["p_sf_two_sided"] < 0.05
            and nov_go_pfc["mean"] > 0.0
            and nov_go_pfc["p_sf_two_sided"] < 0.05
            and nov_go_ctx_ablation["mean"] > 0.0
            and nov_go_ctx_ablation["p_sf_two_sided"] < 0.05
        ),
        "ER6-G5_dt005_robustness": bool(
            n_005_done == n_005_total
            and total_aborts_005 == 0
            and all_finite_005
            and max_rate_005 < 40.0
            and dt005_t_sel > 0.0
            and dt005_nostim_yh < 0.05
        ),
        "ER6-G6_ephaptic_audit_and_viz": False,
    }

    receipt: dict[str, Any] = {
        "schema_version": schema_version,
        "tier": "extra",
        "rung": "R6_fixation_fourglo",
        "parent_commit": parent_commit,
        **({"parent_negative_receipt": parent_negative_receipt} if parent_negative_receipt else {}),
        "author": "HN",
        "jaxfne_version": str(jaxfne.__version__),
        "jax_version": str(jax.__version__),
        "platform": str(jax.default_backend()),
        "xla_cache_enabled": xla_cache_enabled,
        "r1_kp_sens_pA": kp_sens_pA,
        "r1_motor_gain": motor_gain,
        "r1_kd_sens_pA": kd_sens_pA,
        "r4_acq_margin_s": acq_margin_s,
        "r4_max_total_s": float(r4.max_total_s),
        "areas": list(net.areas),
        "n_neurons": int(net.n_neurons),
        "eph_kernel_pairs": int(net.eph_kernel["src"].size),
        "eph_cross_area_edges": int(net.eph_cross_area_edges),
        "zero_omissions_verified": True,
        "empirical_omission_data_accessed": False,
        "ctx_source": "v1_m",
        "seeds": use_seeds,
        "dt005_seeds": s005_list,
        "elapsed_s": float(time.perf_counter() - t0),
        "passed": False,
        "gates": gates,
        "params": egm_dict,
        "ev_area_lag_steps": dict(EXTRA_R3_AREA_LAG_STEPS),
        "closure": {
            "n_01_done": n_01_done,
            "n_01_total": n_01_total,
            "total_aborts_01": total_aborts_01,
            "per_cond_aborts": per_cond_aborts,
            "incomplete_by_cond": incomplete_by_cond,
            "all_finite_01": all_finite_01,
            "max_r50_01": max_r50_01,
            "max_rate_01_hz": max_rate_01,
            "repeat_diff": repeat_diff,
            "nostim_yh_max_ev": nostim_yh_max,
            "nostim_e_sum_ev": nostim_e_sum,
            "aaab_pre_p4_yhat": aaab_pre_p4,
            "aaab_max_p3_eneg": aaab_max_p3_eneg,
            "n_005_done": n_005_done,
            "n_005_total": n_005_total,
            "total_aborts_005": total_aborts_005,
            "all_finite_005": all_finite_005,
            "max_rate_005_hz": max_rate_005,
            "dt005_t_selectivity": dt005_t_sel,
            "dt005_nostim_yh_max_ev": dt005_nostim_yh,
        },
        "contrasts": {
            "expch_lo_v1_ch": expch_lo_v1_ch,
            "expch_lo_v1_ch_nostd": expch_lo_v1_ch_nostd,
            "expch_lo_sstd_ablation": expch_lo_sstd_ablation,
            "pure_ssa_v1_ch": pure_ssa_v1_ch,
            "pure_ssa_v1_ch_nostd": pure_ssa_v1_ch_nostd,
            "pure_ssa_sstd_ablation": pure_ssa_sstd_ablation,
            "expch_lo_v1_matched": expch_lo_v1_matched,
            "t_selectivity_aaab": t_selectivity,
            "t_ab_vs_nostim": t_vs_nostim,
            "rep_go_pfc": rep_go_pfc,
            "rep_go_pfc_lag4": rep_go_pfc_lag4,
            "rep_go_pfc_noctx": rep_go_pfc_noctx,
            "rep_go_ctx_ablation": rep_go_ctx_ablation,
            "nov_go_pfc": nov_go_pfc,
            "nov_go_pfc_lag4": nov_go_pfc_lag4,
            "nov_go_pfc_noctx": nov_go_pfc_noctx,
            "nov_go_ctx_ablation": nov_go_ctx_ablation,
            "nov_go_vs_dbac": nov_go_vs_dbac,
            "rep_go_pfc_s": rep_go_pfc_s,
            "nov_go_pfc_s": nov_go_pfc_s,
            "ephaptic_aaab": ephaptic_aaab,
            "ephaptic_aaac": ephaptic_aaac,
        },
        "holm_bonferroni_m4": holm_m4,
        "summaries": summaries,
        "visualization": {},
    }

    strict_json = bool(all_finite_01 and all_finite_005 and n_01_done == n_01_total and n_005_done == n_005_total)
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(receipt, indent=2, allow_nan=not strict_json) + "\n", encoding="utf-8")

    if fig_dir is not None:
        fig_dir = Path(fig_dir)
        spont = run_spontaneous_1s(net, seed=use_seeds[0], alpha=0.02, params=r1)
        demo = run_extra_fourglo_egm_trial(
            net, seed=use_seeds[0], hab_seqs=AAAB_HAB, probe_seq="AAAC",
            g_ctx_pA=egm_params.g_ctx_pA, egm_params=egm_params, base_params=base_params, record_trace=True,
            ev_area_lag_steps=EXTRA_R3_AREA_LAG_STEPS,
        )
        receipt["passed"] = bool(
            all(k == "ER6-G6_ephaptic_audit_and_viz" or v for k, v in receipt["gates"].items())
        )
        vpaths = generate_extra_r6_v0_to_v3_figures(
            net, base_params, fig_dir, receipt, spont, demo, fig_prefix=fig_prefix
        )
        all_exist = all(
            (fig_dir / Path(rel).name).is_file() and (fig_dir / Path(rel).name).stat().st_size > 0
            for rel in vpaths.values()
        )
        receipt["visualization"] = vpaths
        receipt["gates"]["ER6-G6_ephaptic_audit_and_viz"] = bool(len(vpaths) == 4 and all_exist)

    receipt["passed"] = bool(all(receipt["gates"].values()))
    receipt["elapsed_s"] = float(time.perf_counter() - t0)
    if out_json is not None:
        out_json.write_text(json.dumps(receipt, indent=2, allow_nan=not strict_json) + "\n", encoding="utf-8")
    return receipt
