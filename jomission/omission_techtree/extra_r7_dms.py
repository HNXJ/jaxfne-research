"""Tier 4 Extra (10-area V1->V2->V4->MT->TEO->TE->LIP->7A->FEF->PFC, N=450) Rung 7: DMS.

Additive module preserving Lite R1-R8, Mid R1-R8, Large R1-R8, and Extra R1-R6 verbatim.
Zero-shot carryover of ``EXTRA_R6_BASE_PARAMS`` (``kp=320, mg=0.24, kd=70, acq_margin=14.0``)
and unmodified frozen ``DMS_V3_PARAMS`` (``g_wm_pA=45.0, g_choice_pA=160.0, onset_mode="schmitt",
dwell_steps=2, g_om_pA=0.0``), selected on unused diagnostic seeds ``[17135..17138]``.

``run_extra_dms_trial`` is an exact bitwise replica of ``lite_r7_dms.run_adexeph_dms_trial``
except that it honors ``r4.max_total_s - r4.active_duration_s`` (avoiding the hardcoded
``+ 7.0 s`` timeout in ``lite_r7_dms.py:407``). Exact ``ER7-G1..ER7-G6`` gates match
``LR7-G1..LR7-G6`` with zero relaxation. Paired within-seed discrimination (``accuracy``) is
reported alongside a non-gating fixed-threshold single-trial balanced-accuracy diagnostic
(``single_trial_fixed_threshold``: ``delta_px > 0.0`` and ``pfc_s_choice > 0.0``).

Author: HN
"""
from __future__ import annotations

import concurrent.futures
import json
import math
import multiprocessing
import os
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
from jomission.omission_techtree.extra_r4_glo import ExtraR4Params
from jomission.omission_techtree.extra_r6_egm import (
    EXTRA_R6_BASE_PARAMS,
    _AREA_BOUNDARIES,
    _AREA_YTICKS,
    _plot_extra_r6_v0_schematic,
)
from jomission.omission_techtree.large_r7_dms import _plot_large_r7_v3_atlas
from jomission.omission_techtree.lite_r1_fixation import (
    OI_BLUE,
    OI_GREEN,
    OI_ORANGE,
    OI_VERMILION,
    LiteR1Params,
    _start_pos_from_seed,
    run_spontaneous_1s,
)
from jomission.omission_techtree.lite_r3_lthab import LiteR3Params
from jomission.omission_techtree.lite_r4_glo import _get_cached_stepper, _rel_fig_path
from jomission.omission_techtree.lite_r6_fourglo import TOK_IDX, LiteR6Params, _pair_contrast
from jomission.omission_techtree.lite_r7_dms import (
    DMS_QUAL_COND_NAMES,
    DMS_QUAL_CONDITIONS,
    DMS_QUAL_DT005_COND_NAMES,
    DMS_V3_PARAMS,
    DMSParams,
    DMSState,
    build_dms_schedule,
    dms_step,
)

EXTRA_R7_DEV_SEEDS_20: list[int] = list(range(17511, 17531))
EXTRA_R7_DT005_SEEDS_6: list[int] = list(range(17511, 17517))
EXTRA_R7_PARAMS: DMSParams = DMS_V3_PARAMS
EXTRA_R7_BASE_PARAMS: LiteR6Params = EXTRA_R6_BASE_PARAMS


def _single_trial_bacc(
    by_seed: dict[int, dict[str, dict[str, Any]]],
    seeds: list[int],
    match_conds: list[str],
    nm_conds: list[str],
    *,
    metric: str = "delta_px",
    threshold: float = 0.0,
) -> dict[str, Any]:
    """Non-gating single-trial fixed-threshold classification metrics (NM > thr, M <= thr)."""
    m_vals = [float(by_seed[s][c][metric]) for s in seeds for c in match_conds]
    nm_vals = [float(by_seed[s][c][metric]) for s in seeds for c in nm_conds]
    tn = sum(1 for v in m_vals if math.isfinite(v) and v <= threshold)
    tp = sum(1 for v in nm_vals if math.isfinite(v) and v > threshold)
    n_m = len(m_vals)
    n_nm = len(nm_vals)
    tnr = float(tn) / max(1, n_m)
    tpr = float(tp) / max(1, n_nm)
    return {
        "metric": metric,
        "threshold": float(threshold),
        "n_match": n_m,
        "n_nonmatch": n_nm,
        "tnr": tnr,
        "tpr": tpr,
        "balanced_acc": 0.5 * (tpr + tnr),
    }


def run_extra_dms_trial(
    net: AdexEphNetwork,
    *,
    seed: int,
    sample_tok: str = "A",
    test_tok: str = "A",
    delay_steps: int = 50,
    distractor_tok: str | None = None,
    distractor_offset_steps: int = 30,
    alpha: float = 0.02,
    stim_on: bool = True,
    wm_enabled: bool = True,
    comp_enabled: bool = True,
    dms_params: DMSParams = EXTRA_R7_PARAMS,
    base_params: LiteR6Params = EXTRA_R7_BASE_PARAMS,
    dt_ms_override: float | None = None,
    record_trace: bool = False,
) -> dict[str, Any]:
    """Exact bitwise replica of ``run_adexeph_dms_trial`` honoring ``r4.max_total_s``."""
    import jax.numpy as jnp

    if dms_params.g_om_pA != 0.0:
        raise RuntimeError(f"Extra R7 DMS forbids omission current (g_om_pA={dms_params.g_om_pA})")

    sched, meta = build_dms_schedule(
        sample_tok,
        test_tok,
        delay_steps=delay_steps,
        distractor_tok=distractor_tok,
        distractor_offset_steps=distractor_offset_steps,
        params=dms_params,
    )
    if not stim_on:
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
    n_active = meta["n_active"]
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
    pfc_m_masks = [net.pool_mask("PFC", "M", exc=True, channel=ch) for ch in range(N_CHANNELS)]
    pfc_s_masks = [net.pool_mask("PFC", "S", exc=True, channel=ch) for ch in range(N_CHANNELS)]
    pfc_d_masks = [net.pool_mask("PFC", "D", exc=True, channel=ch) for ch in range(N_CHANNELS)]
    exc_mask = net.is_exc
    edge_pre = net.edge_pre
    ee_edge_mask = exc_mask[edge_pre] & exc_mask[net.edge_post]
    base_i_ext = np.where(exc_mask, r1.i_bg_e_pA, r1.i_bg_pv_pA).astype(np.float32)

    r_filt = np.zeros(N_CHANNELS, dtype=np.float64)
    r_fast = np.zeros(net.n_neurons, dtype=np.float64)
    x_syn = np.ones(net.n_neurons, dtype=np.float64)
    dms = DMSState.zeros(dms_params)

    m_wm_trace = np.full((n_active, 4), np.nan, dtype=np.float64)
    dm_trace = np.full(n_active, np.nan, dtype=np.float64)
    dn_trace = np.full(n_active, np.nan, dtype=np.float64)
    u_evt_trace = np.full((n_active, 4), np.nan, dtype=np.float64)
    pfc_m_trace = np.full((n_active, 4), np.nan, dtype=np.float64)
    pfc_s_trace = np.full((n_active, 2), np.nan, dtype=np.float64)
    pos_trace = np.full((n_active, 2), np.nan, dtype=np.float64)
    total_spikes = np.zeros(net.n_neurons, dtype=np.float64)
    spike_chunks_20ms: list[np.ndarray] = []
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

        if cur_state == TrialState.ITI and dms_params.onset_mode != "diff":
            dms = DMSState.zeros(dms_params)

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

        if cur_state == TrialState.ACTIVE and cur_active in sched and dms_params.stim_pA != 0.0:
            mask = v1_m_masks[TOK_IDX[sched[cur_active]]]
            i_ext[mask] += x_syn[mask].astype(np.float32) * np.float32(dms_params.stim_pA)

        if wm_enabled and dms_params.g_wm_pA != 0.0:
            for ch in range(N_CHANNELS):
                if dms.m_wm[ch] > 0.0:
                    i_ext[pfc_m_masks[ch]] += np.float32(dms_params.g_wm_pA * dms.m_wm[ch])
        if comp_enabled and dms_params.g_choice_pA != 0.0:
            if dms.d_match > 0.0:
                i_ext[pfc_s_masks[0]] += np.float32(dms_params.g_choice_pA * dms.d_match)
            if dms.d_nonmatch > 0.0:
                i_ext[pfc_s_masks[1]] += np.float32(dms_params.g_choice_pA * dms.d_nonmatch)

        w_scale = np.where(ee_edge_mask, 0.5 + 0.5 * x_syn[edge_pre], 1.0).astype(np.float32)
        state, sp_j = step_fn(state, jnp.asarray(i_ext, dtype=jnp.float32), jnp.asarray(w_scale, dtype=jnp.float32))
        sp = np.asarray(sp_j, dtype=np.float64)
        v_end = np.asarray(state["V_mV"], dtype=np.float64)
        if not (np.all(np.isfinite(sp)) and np.all(np.isfinite(v_end))):
            all_finite = False
        sp_counts = np.sum(sp, axis=0)
        total_spikes += sp_counts
        r_inst = sp_counts / dt_ctrl
        r_fast = alpha_fast * r_fast + (1.0 - alpha_fast) * r_inst
        x_syn = np.clip(
            1.0 - (1.0 - x_syn) * alpha_rec - float(dms_params.u_dep) * x_syn * dt_ctrl * np.maximum(0.0, r_fast - r3.r_set_hz),
            r3.x_min,
            1.0,
        )

        if cur_state == TrialState.ACTIVE and 0 <= cur_active < n_active:
            r_v1m = np.array([float(np.sum(sp_counts[v1_m_masks[m]])) / (3.0 * dt_ctrl) for m in range(4)])
            m_wm_now, dm_now, dn_now, u_evt_now = dms_step(
                dms, r_v1m, dt_ctrl_s=dt_ctrl, params=dms_params, wm_enabled=wm_enabled, comp_enabled=comp_enabled
            )
            if not (np.all(np.isfinite(dms.m_wm)) and math.isfinite(dm_now) and math.isfinite(dn_now)):
                all_finite = False
            m_wm_trace[cur_active] = m_wm_now
            dm_trace[cur_active] = dm_now
            dn_trace[cur_active] = dn_now
            u_evt_trace[cur_active] = u_evt_now
            for ch in range(4):
                pfc_m_trace[cur_active, ch] = float(np.sum(sp_counts[pfc_m_masks[ch]])) / (3.0 * dt_ctrl)
            pfc_s_trace[cur_active, 0] = float(np.sum(sp_counts[pfc_s_masks[0]])) / (3.0 * dt_ctrl)
            pfc_s_trace[cur_active, 1] = float(np.sum(sp_counts[pfc_s_masks[1]])) / (3.0 * dt_ctrl)
            pos_trace[cur_active, 0] = ex
            pos_trace[cur_active, 1] = ey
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
            active_r.append(float(info["r"]))
        if info["event"] == "COMPLETED":
            completed = True
            break

    s_ch = TOK_IDX[sample_tok]
    other_chs = [c for c in range(4) if c != s_ch]
    s_on = meta["sample_on"]
    t_on = meta["test_on"]
    ev_len = dms_params.evoked_window_steps
    ch_len = dms_params.choice_window_steps
    total_dur_s = max(dt_ctrl, float(len(active_r)) * dt_ctrl + r1.iti_ms * 1e-3)

    if completed:
        m_pre_test = m_wm_trace[t_on - 1]
        delay_m_wm_s = float(m_pre_test[s_ch])
        delay_m_wm_other_max = float(np.max(m_pre_test[other_chs]))
        delay_m_wm_sel = delay_m_wm_s - float(np.mean(m_pre_test[other_chs]))
        d_start = meta["sample_off"] + 15
        d_end = max(d_start + 1, t_on)
        delay_pfc_m_s = float(np.nanmean(pfc_m_trace[d_start:d_end, s_ch]))
        delay_pfc_m_other = float(np.nanmean(pfc_m_trace[d_start:d_end, other_chs]))
        delay_pfc_m_sel = delay_pfc_m_s - delay_pfc_m_other
        sample_d_max = float(max(
            np.nanmax(dm_trace[s_on : s_on + ev_len]),
            np.nanmax(dn_trace[s_on : s_on + ev_len]),
        ))
        test_d_match = float(np.nanmax(dm_trace[t_on : t_on + ev_len]))
        test_d_nonmatch = float(np.nanmax(dn_trace[t_on : t_on + ev_len]))
        test_pfc_s_m = float(np.nanmean(pfc_s_trace[t_on : t_on + ch_len, 0]))
        test_pfc_s_nm = float(np.nanmean(pfc_s_trace[t_on : t_on + ch_len, 1]))
        test_pfc_s_choice = test_pfc_s_nm - test_pfc_s_m
        pre_test_px = float(pos_trace[t_on - 1, 0])
        test_px = float(np.nanmean(pos_trace[t_on + 2 : t_on + ch_len, 0]))
        delta_px = test_px - pre_test_px
        nostim_u_tot = float(np.nansum(u_evt_trace)) if not stim_on else float(np.nansum(u_evt_trace[:s_on]))
        max_m_wm_all = float(np.nanmax(m_wm_trace))
        max_d_all = float(max(np.nanmax(dm_trace), np.nanmax(dn_trace)))
    else:
        delay_m_wm_s = delay_m_wm_other_max = delay_m_wm_sel = float("nan")
        delay_pfc_m_s = delay_pfc_m_other = delay_pfc_m_sel = float("nan")
        sample_d_max = test_d_match = test_d_nonmatch = float("nan")
        test_pfc_s_m = test_pfc_s_nm = test_pfc_s_choice = float("nan")
        pre_test_px = test_px = delta_px = float("nan")
        nostim_u_tot = max_m_wm_all = max_d_all = float("nan")

    res: dict[str, Any] = {
        "completed": completed,
        "aborts": int(env.n_aborted),
        "all_finite": all_finite,
        "err": float(np.mean(active_r)) if active_r else float("nan"),
        "max_r_50": float(max(active_r[50:])) if len(active_r) > 50 else float("nan"),
        "max_cell_rate_hz": float(np.max(total_spikes) / total_dur_s),
        "delay_m_wm_s": delay_m_wm_s,
        "delay_m_wm_other_max": delay_m_wm_other_max,
        "delay_m_wm_sel": delay_m_wm_sel,
        "delay_pfc_m_s": delay_pfc_m_s,
        "delay_pfc_m_other": delay_pfc_m_other,
        "delay_pfc_m_sel": delay_pfc_m_sel,
        "sample_d_max": sample_d_max,
        "test_d_match": test_d_match,
        "test_d_nonmatch": test_d_nonmatch,
        "test_pfc_s_m": test_pfc_s_m,
        "test_pfc_s_nm": test_pfc_s_nm,
        "test_pfc_s_choice": test_pfc_s_choice,
        "pre_test_px": pre_test_px,
        "test_px": test_px,
        "delta_px": delta_px,
        "pre_sample_u_tot": nostim_u_tot,
        "max_m_wm_all": max_m_wm_all,
        "max_d_all": max_d_all,
    }
    if record_trace:
        res["trace"] = {
            "spike_chunks_20ms": np.asarray(spike_chunks_20ms, dtype=np.float32),
            "m_wm_trace": m_wm_trace,
            "dm_trace": dm_trace,
            "dn_trace": dn_trace,
            "u_evt_trace": u_evt_trace,
            "pfc_m_trace": pfc_m_trace,
            "pfc_s_trace": pfc_s_trace,
            "pos_trace": pos_trace,
            "meta": meta,
        }
    return res


def _extra_r7_task(
    task: tuple[str, int, tuple[str, ...], dict[str, Any], float, float, float, float],
) -> tuple[str, int, dict[str, dict[str, Any]]]:
    """Balanced spawn worker executing a chunk of 10-area DMS conditions."""
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    enable_xla_cache()

    kind, seed, cnames, p_dict, kp_sens_pA, motor_gain, kd_sens_pA, acq_margin_s = task
    net = build_adexeph_network("extra")
    dms_p = DMSParams(**p_dict)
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
    cmap = {c[0]: c for c in DMS_QUAL_CONDITIONS}
    dt_override = 0.05 if kind == "dt005" else None

    out: dict[str, dict[str, Any]] = {}
    for cname in cnames:
        _, s_tok, t_tok, d_steps, dist_tok, dist_off, alpha, stim_on, wm_on, comp_on = cmap[cname]
        out[cname] = run_extra_dms_trial(
            net,
            seed=seed,
            sample_tok=s_tok,
            test_tok=t_tok,
            delay_steps=d_steps,
            distractor_tok=dist_tok,
            distractor_offset_steps=dist_off,
            alpha=alpha,
            stim_on=stim_on,
            wm_enabled=wm_on,
            comp_enabled=comp_on,
            dms_params=dms_p,
            base_params=base_p,
            dt_ms_override=dt_override,
        )
    return kind, int(seed), out


def _plot_extra_r7_v1_spont(
    net: AdexEphNetwork,
    spont: dict[str, Any],
    out_path: Path,
    *,
    label_prefix: str,
    seed: int,
    motor_gain: float,
) -> None:
    """10-area 1.0 s spontaneous raster with Extra R7 title and above-axes legend."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sp_arr = np.asarray(spont["spikes"], dtype=np.float64)
    t_idx, n_idx = np.where(sp_arr > 0)
    t_ms = t_idx * 0.1
    exc_pts = net.is_exc[n_idx]
    fig, ax = plt.subplots(figsize=(10.2, 5.4))
    ax.scatter(t_ms[exc_pts], n_idx[exc_pts], s=2.2, color=OI_BLUE, alpha=0.75, label=f"E ({int(np.sum(net.is_exc))})")
    ax.scatter(t_ms[~exc_pts], n_idx[~exc_pts], s=3.2, color=OI_VERMILION, alpha=0.85, label=f"PV ({int(np.sum(~net.is_exc))})")
    for b in _AREA_BOUNDARIES:
        ax.axhline(b, color="#777777", ls="--", lw=0.75)
    ax.set_yticks(_AREA_YTICKS)
    ax.set_yticklabels(list(net.areas))
    ax.set_xlabel("Time (ms, dt = 0.1 ms)")
    ax.set_ylabel("Area (neuron index)")
    ax.set_title(
        f"V1: {label_prefix} Spontaneous 1.0 s Raster (alpha = 0.02, mg = {motor_gain:.2f}, "
        f"seed = {int(seed)}, max = {spont['max_cell_rate_hz']:.1f} Hz, v_corr = {spont['V_mV_corr']:.4f})",
        fontsize=9.4,
        fontweight="bold",
        pad=28,
    )
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.01), ncol=2, fontsize=8, frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_extra_r7_v2(
    demo_m: dict[str, Any],
    demo_nm: dict[str, Any],
    out_path: Path,
    seed: int,
    *,
    n_neurons: int = 450,
    label_prefix: str = "Extra R7 v1 (EGM-WM, g_wm=45 pA)",
) -> None:
    """10-area closed-loop DMS raster, WM/comparator, and gaze p_x with above-axes legend."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tr_nm = demo_nm["trace"]
    tr_m = demo_m["trace"]
    sp = tr_nm["spike_chunks_20ms"]
    t_s = np.arange(sp.shape[0]) * 0.02
    meta = tr_nm["meta"]
    t_samp = meta["sample_on"] * 0.02
    t_test = meta["test_on"] * 0.02

    fig, axes = plt.subplots(3, 1, figsize=(10.2, 7.0), sharex=True)
    ts, ns = np.nonzero(sp > 0)
    axes[0].scatter(t_s[ts], ns, s=0.8, c=OI_BLUE, alpha=0.6)
    for b in _AREA_BOUNDARIES:
        axes[0].axhline(b, color="0.5", ls="--", lw=0.65)
    axes[0].axvline(t_samp, color=OI_GREEN, ls=":", lw=1.0, label="Sample (C)")
    axes[0].axvline(t_test, color=OI_VERMILION, ls=":", lw=1.0, label="Test (D)")
    axes[0].set_ylabel(f"Neuron (0-{n_neurons - 1})")
    axes[0].set_title(
        f"{label_prefix} V2: Closed-Loop CD_D100 vs CC_D100 (seed {int(seed)}, aborts CD={int(demo_nm['aborts'])}, CC={int(demo_m['aborts'])})",
        fontsize=9.8,
        fontweight="bold",
        pad=24,
    )
    axes[0].legend(loc="lower right", bbox_to_anchor=(1.0, 1.01), ncol=2, fontsize=8, frameon=True)

    axes[1].plot(t_s, tr_nm["m_wm_trace"][:, 2], color=OI_BLUE, lw=1.2, label="m_wm[C] (CD)")
    axes[1].plot(t_s, tr_nm["dm_trace"], color=OI_GREEN, lw=1.0, label="d_match (CD)")
    axes[1].plot(t_s, tr_nm["dn_trace"], color=OI_VERMILION, lw=1.0, label="d_nonmatch (CD)")
    axes[1].axvline(t_samp, color=OI_GREEN, ls=":", lw=0.9)
    axes[1].axvline(t_test, color=OI_VERMILION, ls=":", lw=0.9)
    axes[1].set_ylabel("WM / Comp")
    axes[1].legend(loc="upper right", fontsize=8)

    axes[2].plot(t_s, tr_m["pos_trace"][:, 0], color=OI_BLUE, lw=1.1, label="p_x (CC Match)")
    axes[2].plot(t_s, tr_nm["pos_trace"][:, 0], color=OI_ORANGE, lw=1.1, label="p_x (CD Nonmatch)")
    axes[2].axhline(0.0, color="0.5", ls="--", lw=0.7)
    axes[2].axvline(t_samp, color=OI_GREEN, ls=":", lw=0.9)
    axes[2].axvline(t_test, color=OI_VERMILION, ls=":", lw=0.9)
    axes[2].set_ylabel("Gaze p_x")
    axes[2].set_xlabel("ACTIVE Time (s)")
    axes[2].legend(loc="lower right", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def generate_extra_r7_v0_to_v3_figures(
    net: AdexEphNetwork,
    base_params: LiteR6Params,
    fig_dir: Path,
    receipt: dict[str, Any],
    spont: dict[str, Any],
    demo_m: dict[str, Any],
    demo_nm: dict[str, Any],
    *,
    fig_prefix: str = "extra_r7_v1",
    label_prefix: str = "Extra R7 v1 (EGM-WM, g_wm=45 pA)",
) -> dict[str, str]:
    """Generate 10-area Extra R7 V0-V3 Okabe-Ito/Tol figures (Tol wine #882255 for TE)."""
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    r4 = base_params.r4
    r1 = r4.r3.r1
    kp = float(r1.kp_sens_pA)
    mg = float(r1.motor_gain)
    kd = float(r1.kd_sens_pA)
    acq_m = float(r4.max_total_s - r4.active_duration_s)
    g_wm = float(receipt["params"]["g_wm_pA"])
    g_ch = float(receipt["params"]["g_choice_pA"])
    v0 = fig_dir / f"{fig_prefix}_v0_schematic.png"
    v1 = fig_dir / f"{fig_prefix}_v1_spont_raster.png"
    v2 = fig_dir / f"{fig_prefix}_v2_closed_loop.png"
    v3 = fig_dir / f"{fig_prefix}_v3_atlas.png"
    _plot_extra_r6_v0_schematic(
        net,
        v0,
        f"V0: {label_prefix} (N = {net.n_neurons}, {len(net.areas)} areas)",
        f"kp={kp:.0f} · mg={mg:.2f} · kd={kd:.0f} pA · acq_m={acq_m:.0f} s · g_wm={g_wm:.0f} pA · g_choice={g_ch:.0f} pA · dwell-Schmitt · g_om=0",
    )
    _plot_extra_r7_v1_spont(
        net, spont, v1, label_prefix=label_prefix, seed=int(receipt["seeds"][0]), motor_gain=mg
    )
    _plot_extra_r7_v2(demo_m, demo_nm, v2, int(receipt["seeds"][0]), n_neurons=net.n_neurons, label_prefix=label_prefix)
    _plot_large_r7_v3_atlas(receipt, v3, label_prefix=label_prefix)
    return {k: _rel_fig_path(p) for k, p in (("V0", v0), ("V1", v1), ("V2", v2), ("V3", v3))}


def run_extra_r7_qualification(
    *,
    seeds: list[int] | None = None,
    fig_dir: Path | None = None,
    out_json: Path | None = None,
    dms_params: DMSParams = EXTRA_R7_PARAMS,
    base_params: LiteR6Params = EXTRA_R7_BASE_PARAMS,
    max_workers: int = 8,
    owner_authorized_extra_r7: bool = False,
    parent_commit: str = "680e7c92",
    fig_prefix: str = "extra_r7_v1",
    schema_version: str = "extra_r7_dms_v1",
    label_prefix: str = "Extra R7 v1 (EGM-WM, g_wm=45 pA)",
) -> dict[str, Any]:
    """Execute frozen Tier 4 Extra R7 DMS 20-seed qualification against exact ER7-G1..ER7-G6."""
    if not owner_authorized_extra_r7:
        raise PermissionError("Extra R7 qualification requires owner_authorized_extra_r7=True.")
    if dms_params.g_om_pA != 0.0:
        raise RuntimeError(f"Extra R7 forbids omission current (g_om_pA={dms_params.g_om_pA}).")

    cache_info = enable_xla_cache()
    xla_cache_enabled = bool(cache_info.get("enabled", False))
    import jax
    import jaxfne

    t0 = time.perf_counter()
    use_seeds = validate_techtree_seeds(list(EXTRA_R7_DEV_SEEDS_20 if seeds is None else seeds), tier="extra")
    if len(use_seeds) < 20:
        raise ValueError(f"Extra R7 qualification requires >=20 seeds, got {len(use_seeds)}.")

    net = build_adexeph_network("extra")
    p_dict = asdict(dms_params)
    r4 = base_params.r4
    r1 = r4.r3.r1
    kp_sens_pA = float(r1.kp_sens_pA)
    motor_gain = float(r1.motor_gain)
    kd_sens_pA = float(r1.kd_sens_pA)
    acq_margin_s = float(r4.max_total_s - r4.active_duration_s)

    rep_a = run_extra_dms_trial(
        net, seed=use_seeds[0], sample_tok="C", test_tok="C", delay_steps=50,
        dms_params=dms_params, base_params=base_params,
    )
    rep_b = run_extra_dms_trial(
        net, seed=use_seeds[0], sample_tok="C", test_tok="C", delay_steps=50,
        dms_params=dms_params, base_params=base_params,
    )
    repeat_diff = max(
        abs(rep_a["delay_m_wm_sel"] - rep_b["delay_m_wm_sel"]),
        abs(rep_a["test_d_match"] - rep_b["test_d_match"]),
        abs(rep_a["delta_px"] - rep_b["delta_px"]),
        abs(rep_a["err"] - rep_b["err"]),
    )

    dt005_seeds = use_seeds[:6]
    cond_chunks = [tuple(DMS_QUAL_COND_NAMES[i : i + 3]) for i in range(0, len(DMS_QUAL_COND_NAMES), 3)]
    tasks: list[tuple[str, int, tuple[str, ...], dict[str, Any], float, float, float, float]] = [
        ("dt005", s, (cname,), p_dict, kp_sens_pA, motor_gain, kd_sens_pA, acq_margin_s)
        for s in dt005_seeds for cname in DMS_QUAL_DT005_COND_NAMES
    ] + [
        ("main", s, chunk, p_dict, kp_sens_pA, motor_gain, kd_sens_pA, acq_margin_s)
        for s in use_seeds for chunk in cond_chunks
    ]

    by_seed_01: dict[int, dict[str, dict[str, Any]]] = {s: {} for s in use_seeds}
    by_seed_005: dict[int, dict[str, dict[str, Any]]] = {s: {} for s in dt005_seeds}
    if max_workers > 1:
        ctx = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(max_workers=int(max_workers), mp_context=ctx) as ex:
            for kind, s, payload in ex.map(_extra_r7_task, tasks):
                if kind == "main":
                    by_seed_01[s].update(payload)
                else:
                    by_seed_005[s].update(payload)
    else:
        for task in tasks:
            kind, s, payload = _extra_r7_task(task)
            if kind == "main":
                by_seed_01[s].update(payload)
            else:
                by_seed_005[s].update(payload)

    def col(cname: str, key: str) -> list[float]:
        return [float(by_seed_01[s][cname][key]) for s in use_seeds]

    def mean_col(cnames: list[str], key: str) -> list[float]:
        return [float(np.mean([by_seed_01[s][c][key] for c in cnames])) for s in use_seeds]

    match_d100 = ["AA_D100", "BB_D100", "CC_D100", "DD_D100"]
    nm_d100 = ["AB_D100", "BA_D100", "CD_D100", "DC_D100"]
    all_d100 = match_d100 + nm_d100
    all_dist = ["ACA_dist", "ACB_dist", "CAC_dist", "CAD_dist"]
    match_y_d100 = ["CC_D100", "DD_D100"]
    nm_y_d100 = ["CD_D100", "DC_D100"]
    match_y_nowm = ["NoWM_CC", "NoWM_DD"]
    nm_y_nowm = ["NoWM_CD", "NoWM_DC"]
    match_y_nocomp = ["NoComp_CC", "NoComp_DD"]
    nm_y_nocomp = ["NoComp_CD", "NoComp_DC"]
    all_y_nocomp = match_y_nocomp + nm_y_nocomp
    match_y_alpha0 = ["Alpha0_CC", "Alpha0_DD"]
    nm_y_alpha0 = ["Alpha0_CD", "Alpha0_DC"]

    per_cond_aborts = {c: int(sum(int(by_seed_01[s][c]["aborts"]) for s in use_seeds)) for c in DMS_QUAL_COND_NAMES}
    incomplete_by_cond = {
        c: [int(s) for s in use_seeds if not by_seed_01[s][c]["completed"]]
        for c in DMS_QUAL_COND_NAMES
        if any(not by_seed_01[s][c]["completed"] for s in use_seeds)
    }
    n_01_total = len(use_seeds) * len(DMS_QUAL_CONDITIONS)
    n_01_done = sum(1 for s in use_seeds for c in DMS_QUAL_COND_NAMES if by_seed_01[s][c]["completed"])
    total_aborts_01 = sum(per_cond_aborts.values())
    all_finite_01 = all(bool(by_seed_01[s][c]["all_finite"]) for s in use_seeds for c in DMS_QUAL_COND_NAMES)
    max_r50_01 = max(
        (float(by_seed_01[s][c]["max_r_50"]) for s in use_seeds for c in DMS_QUAL_COND_NAMES if np.isfinite(by_seed_01[s][c]["max_r_50"])),
        default=float("nan"),
    )
    max_rate_01 = float(np.max([float(by_seed_01[s][c]["max_cell_rate_hz"]) for s in use_seeds for c in DMS_QUAL_COND_NAMES]))

    nostim_max_m_wm = float(np.max(col("NoStim", "max_m_wm_all")))
    nostim_max_d = float(np.max(col("NoStim", "max_d_all")))
    d100_max_sample_d = float(np.max([by_seed_01[s][c]["sample_d_max"] for s in use_seeds for c in all_d100]))
    dist_max_m_wm_other = float(np.max([by_seed_01[s][c]["delay_m_wm_other_max"] for s in use_seeds for c in all_dist]))
    nowm_max_d = float(np.max([by_seed_01[s][c]["max_d_all"] for s in use_seeds for c in match_y_nowm + nm_y_nowm]))
    nocomp_max_d = float(np.max([by_seed_01[s][c]["max_d_all"] for s in use_seeds for c in all_y_nocomp]))

    dpx_y_full = [a - b for a, b in zip(mean_col(nm_y_d100, "delta_px"), mean_col(match_y_d100, "delta_px"))]
    dpx_y_nowm = [a - b for a, b in zip(mean_col(nm_y_nowm, "delta_px"), mean_col(match_y_nowm, "delta_px"))]
    dpx_y_nocomp = [a - b for a, b in zip(mean_col(nm_y_nocomp, "delta_px"), mean_col(match_y_nocomp, "delta_px"))]

    contrasts = {
        "delay_m_wm_sel_d100": _pair_contrast(mean_col(all_d100, "delay_m_wm_sel"), [0.0] * len(use_seeds)),
        "delay_pfc_m_sel_d100": _pair_contrast(mean_col(all_d100, "delay_pfc_m_s"), mean_col(all_d100, "delay_pfc_m_other")),
        "delay_m_wm_sel_dist": _pair_contrast(mean_col(all_dist, "delay_m_wm_sel"), [0.0] * len(use_seeds)),
        "delay_m_wm_sel_y_nocomp": _pair_contrast(mean_col(all_y_nocomp, "delay_m_wm_sel"), [0.0] * len(use_seeds)),
        "comp_match_d100": _pair_contrast(mean_col(match_d100, "test_d_match"), mean_col(match_d100, "test_d_nonmatch")),
        "comp_nonmatch_d100": _pair_contrast(mean_col(nm_d100, "test_d_nonmatch"), mean_col(nm_d100, "test_d_match")),
        "pfc_s_choice_nm_minus_m_d100": _pair_contrast(mean_col(nm_d100, "test_pfc_s_choice"), mean_col(match_d100, "test_pfc_s_choice")),
        "delta_px_nm_minus_m_d100": _pair_contrast(mean_col(nm_d100, "delta_px"), mean_col(match_d100, "delta_px")),
        "delta_px_nm_minus_m_y_d100": _pair_contrast(mean_col(nm_y_d100, "delta_px"), mean_col(match_y_d100, "delta_px")),
        "delta_px_nm_minus_m_y_nowm": _pair_contrast(mean_col(nm_y_nowm, "delta_px"), mean_col(match_y_nowm, "delta_px")),
        "delta_px_nm_minus_m_y_nocomp": _pair_contrast(mean_col(nm_y_nocomp, "delta_px"), mean_col(match_y_nocomp, "delta_px")),
        "delta_px_nm_minus_m_y_alpha0": _pair_contrast(mean_col(nm_y_alpha0, "delta_px"), mean_col(match_y_alpha0, "delta_px")),
        "ablation_y_nowm": _pair_contrast(dpx_y_full, dpx_y_nowm),
        "ablation_y_nocomp": _pair_contrast(dpx_y_full, dpx_y_nocomp),
        "delta_px_nm_minus_m_y_d060": _pair_contrast(mean_col(["CD_D060", "DC_D060"], "delta_px"), mean_col(["CC_D060", "DD_D060"], "delta_px")),
        "delta_px_nm_minus_m_y_d180": _pair_contrast(mean_col(["CD_D180", "DC_D180"], "delta_px"), mean_col(["CC_D180", "DD_D180"], "delta_px")),
        "delta_px_nm_minus_m_y_dist": _pair_contrast(col("CAD_dist", "delta_px"), col("CAC_dist", "delta_px")),
    }

    def pair_acc(m_list: list[str], n_list: list[str]) -> float:
        hits = sum(
            1
            for s in use_seeds
            for cm, cn in zip(m_list, n_list)
            if by_seed_01[s][cn]["delta_px"] > by_seed_01[s][cm]["delta_px"]
        )
        return float(hits) / max(1, len(use_seeds) * len(m_list))

    # Paired within-seed discrimination (gating convention inherited from Lite/Mid/Large R7)
    accuracy = {
        "y_ortho_acc": pair_acc(match_y_d100, nm_y_d100),
        "d100_all_pairs": pair_acc(match_d100, nm_d100),
        "y_d060_acc": pair_acc(["CC_D060", "DD_D060"], ["CD_D060", "DC_D060"]),
        "y_d180_acc": pair_acc(["CC_D180", "DD_D180"], ["CD_D180", "DC_D180"]),
        "y_dist_acc": pair_acc(["CAC_dist"], ["CAD_dist"]),
        "y_nowm_acc": pair_acc(match_y_nowm, nm_y_nowm),
        "y_nocomp_acc": pair_acc(match_y_nocomp, nm_y_nocomp),
        "y_alpha0_acc": pair_acc(match_y_alpha0, nm_y_alpha0),
    }

    # Non-gating single-trial fixed-threshold balanced-accuracy diagnostics (TECH_TREE.md §6)
    single_trial_fixed_threshold = {
        "y_d100_delta_px": _single_trial_bacc(by_seed_01, use_seeds, match_y_d100, nm_y_d100, metric="delta_px", threshold=0.0),
        "y_d060_delta_px": _single_trial_bacc(by_seed_01, use_seeds, ["CC_D060", "DD_D060"], ["CD_D060", "DC_D060"], metric="delta_px", threshold=0.0),
        "y_d180_delta_px": _single_trial_bacc(by_seed_01, use_seeds, ["CC_D180", "DD_D180"], ["CD_D180", "DC_D180"], metric="delta_px", threshold=0.0),
        "y_dist_delta_px": _single_trial_bacc(by_seed_01, use_seeds, ["CAC_dist"], ["CAD_dist"], metric="delta_px", threshold=0.0),
        "y_nowm_delta_px": _single_trial_bacc(by_seed_01, use_seeds, match_y_nowm, nm_y_nowm, metric="delta_px", threshold=0.0),
        "y_nocomp_delta_px": _single_trial_bacc(by_seed_01, use_seeds, match_y_nocomp, nm_y_nocomp, metric="delta_px", threshold=0.0),
        "y_alpha0_delta_px": _single_trial_bacc(by_seed_01, use_seeds, match_y_alpha0, nm_y_alpha0, metric="delta_px", threshold=0.0),
        "y_d100_pfc_s_choice": _single_trial_bacc(by_seed_01, use_seeds, match_y_d100, nm_y_d100, metric="test_pfc_s_choice", threshold=0.0),
        "y_dist_pfc_s_choice": _single_trial_bacc(by_seed_01, use_seeds, ["CAC_dist"], ["CAD_dist"], metric="test_pfc_s_choice", threshold=0.0),
    }

    s005_list = sorted(by_seed_005.keys())
    n_005_total = len(s005_list) * len(DMS_QUAL_DT005_COND_NAMES)
    n_005_done = sum(1 for s in s005_list for c in DMS_QUAL_DT005_COND_NAMES if by_seed_005[s][c]["completed"])
    total_aborts_005 = sum(int(by_seed_005[s][c]["aborts"]) for s in s005_list for c in DMS_QUAL_DT005_COND_NAMES)
    all_finite_005 = all(bool(by_seed_005[s][c]["all_finite"]) for s in s005_list for c in DMS_QUAL_DT005_COND_NAMES)
    max_rate_005 = float(np.max([float(by_seed_005[s][c]["max_cell_rate_hz"]) for s in s005_list for c in DMS_QUAL_DT005_COND_NAMES]))
    dt005_nostim_m = float(np.max([by_seed_005[s]["NoStim"]["max_m_wm_all"] for s in s005_list]))
    dt005_d100_sel = float(
        np.mean([
            0.5 * (by_seed_005[s]["CC_D100"]["delay_m_wm_sel"] + by_seed_005[s]["CD_D100"]["delay_m_wm_sel"])
            for s in s005_list
        ])
    )

    summaries: dict[str, Any] = {}
    for c in DMS_QUAL_COND_NAMES:
        summaries[c] = {
            "aborts": int(sum(int(by_seed_01[s][c]["aborts"]) for s in use_seeds)),
            "max_r_50": float(max(by_seed_01[s][c]["max_r_50"] for s in use_seeds)),
            "max_cell_rate_hz": float(max(by_seed_01[s][c]["max_cell_rate_hz"] for s in use_seeds)),
            "delay_m_wm_s_mean": float(np.mean(col(c, "delay_m_wm_s"))),
            "delay_m_wm_other_max": float(max(col(c, "delay_m_wm_other_max"))),
            "delay_pfc_m_sel_mean": float(np.mean(col(c, "delay_pfc_m_sel"))),
            "sample_d_max": float(max(col(c, "sample_d_max"))),
            "test_d_match_mean": float(np.mean(col(c, "test_d_match"))),
            "test_d_nonmatch_mean": float(np.mean(col(c, "test_d_nonmatch"))),
            "test_pfc_s_choice_mean": float(np.mean(col(c, "test_pfc_s_choice"))),
            "delta_px_mean": float(np.mean(col(c, "delta_px"))),
        }

    # Exact unchanged Lite R7 v3 / Mid R7 v2 / Large R7 v1 thresholds under ER7-G1..ER7-G6
    gates = {
        "ER7-G1_closure_determinism_firewall": bool(
            n_01_done == n_01_total
            and total_aborts_01 == 0
            and all_finite_01
            and max_r50_01 < 1.0
            and max_rate_01 < 40.0
            and repeat_diff == 0.0
            and dms_params.g_om_pA == 0.0
            and net.eph_cross_area_edges == 0
        ),
        "ER7-G2_nostim_silence_no_premature_comp": bool(
            nostim_max_m_wm < 0.05 and nostim_max_d < 0.05 and d100_max_sample_d < 0.05
        ),
        "ER7-G3_delay_retention_distractor_immunity": bool(
            contrasts["delay_m_wm_sel_d100"]["mean"] > 0.70
            and contrasts["delay_m_wm_sel_d100"]["p_sf_two_sided"] < 0.05
            and contrasts["delay_m_wm_sel_dist"]["mean"] > 0.70
            and contrasts["delay_m_wm_sel_dist"]["p_sf_two_sided"] < 0.05
            and dist_max_m_wm_other < 0.05
        ),
        "ER7-G4_neural_match_nonmatch_comparison": bool(
            contrasts["comp_match_d100"]["mean"] > 0.40
            and contrasts["comp_match_d100"]["p_sf_two_sided"] < 0.05
            and contrasts["comp_nonmatch_d100"]["mean"] > 0.40
            and contrasts["comp_nonmatch_d100"]["p_sf_two_sided"] < 0.05
            and contrasts["pfc_s_choice_nm_minus_m_d100"]["mean"] > 0.0
            and contrasts["pfc_s_choice_nm_minus_m_d100"]["p_sf_two_sided"] < 0.05
        ),
        "ER7-G5_unconfounded_behavior_and_ablations": bool(
            contrasts["delta_px_nm_minus_m_y_d100"]["mean"] > 0.0
            and contrasts["delta_px_nm_minus_m_y_d100"]["p_sf_two_sided"] < 0.05
            and accuracy["y_ortho_acc"] > 0.75
            and nowm_max_d == 0.0
            and contrasts["ablation_y_nowm"]["mean"] > 0.0
            and contrasts["ablation_y_nowm"]["p_sf_two_sided"] < 0.05
            and abs(contrasts["delta_px_nm_minus_m_y_nowm"]["mean"]) < abs(contrasts["delta_px_nm_minus_m_y_d100"]["mean"]) / 2.0
            and contrasts["delay_m_wm_sel_y_nocomp"]["mean"] > 0.70
            and nocomp_max_d == 0.0
            and contrasts["ablation_y_nocomp"]["mean"] > 0.0
            and contrasts["ablation_y_nocomp"]["p_sf_two_sided"] < 0.05
            and abs(contrasts["delta_px_nm_minus_m_y_nocomp"]["mean"]) < abs(contrasts["delta_px_nm_minus_m_y_d100"]["mean"]) / 2.0
        ),
        "ER7-G6_dt005_robustness": bool(
            n_005_done == n_005_total
            and total_aborts_005 == 0
            and all_finite_005
            and max_rate_005 < 40.0
            and dt005_nostim_m < 0.05
            and dt005_d100_sel > 0.70
        ),
    }

    receipt: dict[str, Any] = {
        "schema_version": schema_version,
        "tier": "extra",
        "rung": "R7_fixation_dms",
        "parent_commit": parent_commit,
        "author": "HN",
        "jaxfne_version": str(jaxfne.__version__),
        "jax_version": str(jax.__version__),
        "platform": str(jax.default_backend()),
        "xla_cache_enabled": xla_cache_enabled,
        "r1_kp_sens_pA": kp_sens_pA,
        "r1_motor_gain": motor_gain,
        "r1_kd_sens_pA": kd_sens_pA,
        "r4_acq_margin_s": acq_margin_s,
        "areas": list(net.areas),
        "n_neurons": int(net.n_neurons),
        "eph_kernel_pairs": int(net.eph_kernel["src"].size),
        "eph_cross_area_edges": int(net.eph_cross_area_edges),
        "zero_omissions_verified": True,
        "empirical_omission_data_accessed": False,
        "g_om_pA": float(dms_params.g_om_pA),
        "seeds": use_seeds,
        "dt005_seeds": s005_list,
        "params": p_dict,
        "elapsed_s": float(time.perf_counter() - t0),
        "n_done": n_01_done,
        "n_total": n_01_total,
        "total_aborts": total_aborts_01,
        "per_cond_aborts": per_cond_aborts,
        "incomplete_by_cond": incomplete_by_cond,
        "all_finite": all_finite_01,
        "max_r_50": max_r50_01,
        "max_cell_rate_hz": max_rate_01,
        "repeat_diff": repeat_diff,
        "nostim_max_m_wm": nostim_max_m_wm,
        "nostim_max_d": nostim_max_d,
        "d100_max_sample_d": d100_max_sample_d,
        "dist_max_m_wm_other": dist_max_m_wm_other,
        "nowm_max_d": nowm_max_d,
        "nocomp_max_d": nocomp_max_d,
        "dt005": {
            "n_done": n_005_done,
            "n_total": n_005_total,
            "total_aborts": total_aborts_005,
            "all_finite": all_finite_005,
            "max_cell_rate_hz": max_rate_005,
            "nostim_max_m_wm": dt005_nostim_m,
            "d100_delay_m_wm_sel": dt005_d100_sel,
        },
        "accuracy_note": "accuracy reports paired within-seed discrimination; single_trial_fixed_threshold is non-gating.",
        "accuracy": accuracy,
        "single_trial_fixed_threshold": single_trial_fixed_threshold,
        "contrasts": contrasts,
        "summaries": summaries,
        "gates": gates,
        "passed": False,
        "visualization": {},
    }

    strict_json = bool(all_finite_01 and all_finite_005 and n_01_done == n_01_total and n_005_done == n_005_total)
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(receipt, indent=2, allow_nan=not strict_json) + "\n", encoding="utf-8")

    receipt["passed"] = bool(all(receipt["gates"].values()))
    if fig_dir is not None:
        fig_dir = Path(fig_dir)
        spont = run_spontaneous_1s(net, seed=use_seeds[0], alpha=0.02, params=r1)
        demo_m = run_extra_dms_trial(
            net, seed=use_seeds[0], sample_tok="C", test_tok="C", delay_steps=50,
            dms_params=dms_params, base_params=base_params, record_trace=True,
        )
        demo_nm = run_extra_dms_trial(
            net, seed=use_seeds[0], sample_tok="C", test_tok="D", delay_steps=50,
            dms_params=dms_params, base_params=base_params, record_trace=True,
        )
        vpaths = generate_extra_r7_v0_to_v3_figures(
            net, base_params, fig_dir, receipt, spont, demo_m, demo_nm,
            fig_prefix=fig_prefix, label_prefix=label_prefix,
        )
        all_exist = all(
            (fig_dir / Path(rel).name).is_file() and (fig_dir / Path(rel).name).stat().st_size > 0
            for rel in vpaths.values()
        )
        if not (len(vpaths) == 4 and all_exist):
            raise RuntimeError(f"Extra R7 visualization contract failed: {vpaths}")
        receipt["visualization"] = vpaths

    receipt["elapsed_s"] = float(time.perf_counter() - t0)
    if out_json is not None:
        out_json.write_text(json.dumps(receipt, indent=2, allow_nan=not strict_json) + "\n", encoding="utf-8")
    return receipt
