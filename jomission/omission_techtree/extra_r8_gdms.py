"""Tier 4 Extra (10-area V1->V2->V4->MT->TEO->TE->LIP->7A->FEF->PFC, N=450) Rung 8: GDMS.

Additive module preserving Lite R1-R8, Mid R1-R8, Large R1-R8, and Extra R1-R7 verbatim.
Pure zero-shot carryover of ``EXTRA_R6_BASE_PARAMS`` (``== EXTRA_R7_BASE_PARAMS``: ``kp=320,
mg=0.24, kd=70, acq_margin=14.0``) and unmodified frozen ``GDMSParams()`` (``g_wm_pA=45.0,
g_choice_pA=160.0, g_om_pA=0.0``), selected on unused diagnostic seeds ``[17135..17138]``.

``run_extra_gdms_trial`` is an exact bitwise replica of ``lite_r8_gdms.run_adexeph_gdms_trial``
except honoring ``r4.max_total_s - r4.active_duration_s`` (avoiding hardcoded ``+ 7.0 s`` in
``lite_r8_gdms.py:405``). Exact ``ER8-G1..ER8-G6`` gates match ``LR8-G1..LR8-G6`` with zero
relaxation. Paired within-seed discrimination (``accuracy``) is reported alongside non-gating
single-trial fixed-threshold balanced accuracy (``single_trial_fixed_threshold``).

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
    _plot_extra_r6_v0_schematic,
)
from jomission.omission_techtree.extra_r7_dms import _plot_extra_r7_v1_spont, _single_trial_bacc
from jomission.omission_techtree.large_r8_gdms import _plot_large_r8_v3_atlas
from jomission.omission_techtree.lite_r1_fixation import (
    OI_BLUE,
    OI_GREEN,
    OI_ORANGE,
    OI_SKY,
    OI_VERMILION,
    LiteR1Params,
    _start_pos_from_seed,
    run_spontaneous_1s,
)
from jomission.omission_techtree.lite_r3_lthab import LiteR3Params
from jomission.omission_techtree.lite_r4_glo import _get_cached_stepper, _rel_fig_path
from jomission.omission_techtree.lite_r6_fourglo import TOK_IDX, LiteR6Params, _pair_contrast
from jomission.omission_techtree.lite_r8_gdms import (
    GDMS_QUAL_COND_NAMES,
    GDMS_QUAL_CONDITIONS,
    GDMS_QUAL_DT005_COND_NAMES,
    GDMSParams,
    GDMSState,
    _mix_cd,
    _spearman_rank,
    build_gdms_schedule,
    cosine_retention,
    gdms_step,
    mix_to_vec,
)

EXTRA_R8_DEV_SEEDS_20: list[int] = list(range(17531, 17551))
EXTRA_R8_DT005_SEEDS_6: list[int] = list(range(17531, 17537))
EXTRA_R8_PARAMS: GDMSParams = GDMSParams()
EXTRA_R8_BASE_PARAMS: LiteR6Params = EXTRA_R6_BASE_PARAMS


def run_extra_gdms_trial(
    net: AdexEphNetwork,
    *,
    seed: int,
    sample_mix: dict[str, float] | None = None,
    test_mix: dict[str, float] | None = None,
    delay_steps: int = 50,
    distractor_mix: dict[str, float] | None = None,
    distractor_offset_steps: int = 30,
    alpha: float = 0.02,
    stim_on: bool = True,
    wm_enabled: bool = True,
    comp_enabled: bool = True,
    gdms_params: GDMSParams = EXTRA_R8_PARAMS,
    base_params: LiteR6Params = EXTRA_R8_BASE_PARAMS,
    dt_ms_override: float | None = None,
    record_trace: bool = False,
) -> dict[str, Any]:
    """Exact bitwise replica of ``run_adexeph_gdms_trial`` honoring ``r4.max_total_s``."""
    import jax.numpy as jnp

    if gdms_params.g_om_pA != 0.0:
        raise RuntimeError(f"Extra R8 GDMS forbids omission current (g_om_pA={gdms_params.g_om_pA})")

    s_mix = {"C": 1.0} if sample_mix is None else sample_mix
    t_mix = {"C": 1.0} if test_mix is None else test_mix
    sched, meta = build_gdms_schedule(
        s_mix,
        t_mix,
        delay_steps=delay_steps,
        distractor_mix=distractor_mix,
        distractor_offset_steps=distractor_offset_steps,
        params=gdms_params,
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
    ee_edge_mask = exc_mask[net.edge_pre] & exc_mask[net.edge_post]
    base_i_ext = np.where(exc_mask, r1.i_bg_e_pA, r1.i_bg_pv_pA).astype(np.float32)

    r_filt = np.zeros(N_CHANNELS, dtype=np.float64)
    r_fast = np.zeros(net.n_neurons, dtype=np.float64)
    x_syn = np.ones(net.n_neurons, dtype=np.float64)
    gdms = GDMSState.zeros(gdms_params)

    m_wm_trace = np.full((n_active, 4), np.nan, dtype=np.float64)
    dm_trace = np.full(n_active, np.nan, dtype=np.float64)
    dn_trace = np.full(n_active, np.nan, dtype=np.float64)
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
            dex = dey = 0.0
        else:
            dex = float(np.clip((ex - prev_ex) / dt_ctrl, -r1.d_obs_clip, r1.d_obs_clip))
            dey = float(np.clip((ey - prev_ey) / dt_ctrl, -r1.d_obs_clip, r1.d_obs_clip))
        prev_obs = obs_ch.copy()
        prev_state = cur_state

        if cur_state == TrialState.ITI:
            gdms = GDMSState.zeros(gdms_params)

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

        if cur_state == TrialState.ACTIVE and cur_active in sched and gdms_params.stim_pA != 0.0:
            for tok, w in sched[cur_active].items():
                mask = v1_m_masks[TOK_IDX[tok]]
                i_ext[mask] += x_syn[mask].astype(np.float32) * np.float32(gdms_params.stim_pA * w)

        if wm_enabled and gdms_params.g_wm_pA != 0.0:
            for ch in range(N_CHANNELS):
                if gdms.m_wm[ch] > 0.0:
                    i_ext[pfc_m_masks[ch]] += np.float32(gdms_params.g_wm_pA * gdms.m_wm[ch])
        if comp_enabled and gdms_params.g_choice_pA != 0.0:
            if gdms.d_match > 0.0:
                i_ext[pfc_s_masks[0]] += np.float32(gdms_params.g_choice_pA * gdms.d_match)
            if gdms.d_nonmatch > 0.0:
                i_ext[pfc_s_masks[1]] += np.float32(gdms_params.g_choice_pA * gdms.d_nonmatch)

        w_scale = np.where(ee_edge_mask, 0.5 + 0.5 * x_syn[net.edge_pre], 1.0).astype(np.float32)
        state, sp_j = step_fn(state, jnp.asarray(i_ext, dtype=jnp.float32), jnp.asarray(w_scale, dtype=jnp.float32))
        sp = np.asarray(sp_j, dtype=np.float64)
        v_end = np.asarray(state["V_mV"], dtype=np.float64)
        if not (np.all(np.isfinite(sp)) and np.all(np.isfinite(v_end))):
            all_finite = False
        sp_counts = np.sum(sp, axis=0)
        total_spikes += sp_counts
        r_fast = alpha_fast * r_fast + (1.0 - alpha_fast) * (sp_counts / dt_ctrl)
        x_syn = np.clip(
            1.0 - (1.0 - x_syn) * alpha_rec - float(gdms_params.u_dep) * x_syn * dt_ctrl * np.maximum(0.0, r_fast - r3.r_set_hz),
            r3.x_min,
            1.0,
        )

        if cur_state == TrialState.ACTIVE and 0 <= cur_active < n_active:
            r_v1m = np.array([float(np.sum(sp_counts[v1_m_masks[m]])) / (3.0 * dt_ctrl) for m in range(4)])
            m_wm_now, dm_now, dn_now, _ = gdms_step(
                gdms, r_v1m, dt_ctrl_s=dt_ctrl, params=gdms_params, wm_enabled=wm_enabled, comp_enabled=comp_enabled
            )
            if not (np.all(np.isfinite(gdms.m_wm)) and math.isfinite(dm_now) and math.isfinite(dn_now)):
                all_finite = False
            m_wm_trace[cur_active] = m_wm_now
            dm_trace[cur_active] = dm_now
            dn_trace[cur_active] = dn_now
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

    s_on = meta["sample_on"]
    t_on = meta["test_on"]
    ev_len = gdms_params.evoked_window_steps
    ch_len = gdms_params.choice_window_steps
    total_dur_s = max(dt_ctrl, float(len(active_r)) * dt_ctrl + r1.iti_ms * 1e-3)
    s_vec = mix_to_vec(s_mix)
    other_idx = [i for i in range(4) if s_vec[i] == 0.0]

    if completed:
        m_pre = m_wm_trace[t_on - 1]
        delay_m_l2 = float(np.linalg.norm(m_pre))
        delay_cos_ret = cosine_retention(m_pre, s_mix)
        delay_m_other_max = float(np.max(m_pre[other_idx])) if other_idx else 0.0
        sample_d_max = float(max(
            np.nanmax(dm_trace[s_on : s_on + ev_len]),
            np.nanmax(dn_trace[s_on : s_on + ev_len]),
        ))
        test_d_match = float(np.nanmax(dm_trace[t_on : t_on + ev_len]))
        test_d_nonmatch = float(np.nanmax(dn_trace[t_on : t_on + ev_len]))
        test_pfc_s_choice = float(np.nanmean(pfc_s_trace[t_on : t_on + ch_len, 1]) - np.nanmean(pfc_s_trace[t_on : t_on + ch_len, 0]))
        delta_px = float(np.nanmean(pos_trace[t_on + 2 : t_on + ch_len, 0]) - pos_trace[t_on - 1, 0])
        max_m_l2_all = float(np.nanmax(np.linalg.norm(m_wm_trace, axis=1)))
        max_d_all = float(max(np.nanmax(dm_trace), np.nanmax(dn_trace)))
    else:
        delay_m_l2 = delay_cos_ret = delay_m_other_max = float("nan")
        sample_d_max = test_d_match = test_d_nonmatch = float("nan")
        test_pfc_s_choice = delta_px = max_m_l2_all = max_d_all = float("nan")

    res: dict[str, Any] = {
        "completed": completed,
        "aborts": int(env.n_aborted),
        "all_finite": all_finite,
        "err": float(np.mean(active_r)) if active_r else float("nan"),
        "max_r_50": float(max(active_r[50:])) if len(active_r) > 50 else float("nan"),
        "max_cell_rate_hz": float(np.max(total_spikes) / total_dur_s),
        "delay_m_l2": delay_m_l2,
        "delay_cos_ret": delay_cos_ret,
        "delay_m_other_max": delay_m_other_max,
        "sample_d_max": sample_d_max,
        "test_d_match": test_d_match,
        "test_d_nonmatch": test_d_nonmatch,
        "test_d_diff": test_d_nonmatch - test_d_match,
        "test_pfc_s_choice": test_pfc_s_choice,
        "delta_px": delta_px,
        "max_m_l2_all": max_m_l2_all,
        "max_d_all": max_d_all,
    }
    if record_trace:
        res["trace"] = {
            "spike_chunks_20ms": np.asarray(spike_chunks_20ms, dtype=np.float32),
            "m_wm_trace": m_wm_trace,
            "dm_trace": dm_trace,
            "dn_trace": dn_trace,
            "pos_trace": pos_trace,
            "meta": meta,
        }
    return res


def _extra_r8_task(
    task: tuple[str, int, tuple[str, ...], dict[str, Any], float, float, float, float],
) -> tuple[str, int, dict[str, dict[str, Any]]]:
    """Balanced spawn worker executing a chunk of 10-area GDMS conditions."""
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    enable_xla_cache()

    kind, seed, cnames, p_dict, kp_sens_pA, motor_gain, kd_sens_pA, acq_margin_s = task
    net = build_adexeph_network("extra")
    gdms_p = GDMSParams(**p_dict)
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
    cmap = {c[0]: c for c in GDMS_QUAL_CONDITIONS}
    dt_override = 0.05 if kind == "dt005" else None

    out: dict[str, dict[str, Any]] = {}
    for cname in cnames:
        _, s_mix, t_mix, d_steps, dist_mix, dist_off, alpha, stim_on, wm_on, comp_on = cmap[cname]
        out[cname] = run_extra_gdms_trial(
            net,
            seed=seed,
            sample_mix=s_mix,
            test_mix=t_mix,
            delay_steps=d_steps,
            distractor_mix=dist_mix,
            distractor_offset_steps=dist_off,
            alpha=alpha,
            stim_on=stim_on,
            wm_enabled=wm_on,
            comp_enabled=comp_on,
            gdms_params=gdms_p,
            base_params=base_p,
            dt_ms_override=dt_override,
        )
    return kind, int(seed), out


def _plot_extra_r8_v2(
    demo_000: dict[str, Any],
    demo_050: dict[str, Any],
    demo_100: dict[str, Any],
    out_path: Path,
    seed: int,
    *,
    n_neurons: int = 450,
    label_prefix: str = "Extra R8 v1 (EGM-GWM, g_wm=45 pA)",
) -> None:
    """10-area V2 closed-loop GDMS raster with non-overlapping legends on all 3 panels."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tr1 = demo_100["trace"]
    sp = tr1["spike_chunks_20ms"]
    t_s = np.arange(sp.shape[0]) * 0.02
    meta = tr1["meta"]
    t_samp = meta["sample_on"] * 0.02
    t_test = meta["test_on"] * 0.02

    fig, axes = plt.subplots(3, 1, figsize=(10.2, 7.2), sharex=True)
    ts, ns = np.nonzero(sp > 0)
    axes[0].scatter(t_s[ts], ns, s=0.8, c=OI_BLUE, alpha=0.6)
    for b in _AREA_BOUNDARIES:
        axes[0].axhline(b, color="0.5", ls="--", lw=0.65)
    axes[0].axvline(t_samp, color=OI_GREEN, ls=":", lw=1.0, label="Sample (C)")
    axes[0].axvline(t_test, color=OI_VERMILION, ls=":", lw=1.0, label="Test (mix)")
    axes[0].set_ylabel(f"Neuron (0-{n_neurons - 1})")
    axes[0].set_title(
        f"{label_prefix} V2: Graded C vs (1-lam)C+lamD "
        f"(seed {int(seed)}, aborts={int(demo_000['aborts'])}/{int(demo_050['aborts'])}/{int(demo_100['aborts'])})",
        fontsize=9.6,
        fontweight="bold",
        pad=24,
    )
    axes[0].legend(loc="lower right", bbox_to_anchor=(1.0, 1.01), ncol=2, fontsize=8, frameon=True)

    axes[1].plot(t_s, tr1["m_wm_trace"][:, 2], color=OI_BLUE, lw=1.2, label="m_wm[C]")
    axes[1].plot(t_s, demo_000["trace"]["dm_trace"] - demo_000["trace"]["dn_trace"], color=OI_GREEN, lw=0.9, label="d_M-d_NM (lam=0)")
    axes[1].plot(t_s, tr1["dn_trace"] - tr1["dm_trace"], color=OI_VERMILION, lw=0.9, label="d_NM-d_M (lam=1)")
    axes[1].axvline(t_samp, color=OI_GREEN, ls=":", lw=0.9)
    axes[1].axvline(t_test, color=OI_VERMILION, ls=":", lw=0.9)
    axes[1].set_ylabel("WM / Comp")
    axes[1].legend(loc="lower left", fontsize=8, ncol=3, frameon=True)

    axes[2].plot(t_s, demo_000["trace"]["pos_trace"][:, 0], color=OI_GREEN, lw=1.1, label="p_x (lam=0.00 Match)")
    axes[2].plot(t_s, demo_050["trace"]["pos_trace"][:, 0], color=OI_SKY, lw=1.1, label="p_x (lam=0.50 Blend)")
    axes[2].plot(t_s, tr1["pos_trace"][:, 0], color=OI_ORANGE, lw=1.1, label="p_x (lam=1.00 Nonmatch)")
    axes[2].axhline(0.0, color="0.5", ls="--", lw=0.7)
    axes[2].axvline(t_samp, color=OI_GREEN, ls=":", lw=0.9)
    axes[2].axvline(t_test, color=OI_VERMILION, ls=":", lw=0.9)
    axes[2].set_ylabel("Gaze p_x")
    axes[2].set_xlabel("ACTIVE Time (s)")
    axes[2].legend(loc="lower right", bbox_to_anchor=(1.0, 1.01), ncol=3, fontsize=8, frameon=True)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def generate_extra_r8_v0_to_v3_figures(
    net: AdexEphNetwork,
    base_params: LiteR6Params,
    fig_dir: Path,
    receipt: dict[str, Any],
    spont: dict[str, Any],
    demo_000: dict[str, Any],
    demo_050: dict[str, Any],
    demo_100: dict[str, Any],
    *,
    fig_prefix: str = "extra_r8_v1",
    label_prefix: str = "Extra R8 v1 (EGM-GWM, g_wm=45 pA)",
) -> dict[str, str]:
    """Generate 10-area Extra R8 V0-V3 Okabe-Ito/Tol figures (Tol wine #882255 for TE)."""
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
        f"kp={kp:.0f} · mg={mg:.2f} · kd={kd:.0f} pA · acq_m={acq_m:.0f} s · g_wm={g_wm:.0f} pA · g_choice={g_ch:.0f} pA · cos/sin comp · g_om=0",
    )
    _plot_extra_r7_v1_spont(
        net, spont, v1, label_prefix=label_prefix, seed=int(receipt["seeds"][0]), motor_gain=mg
    )
    _plot_extra_r8_v2(
        demo_000, demo_050, demo_100, v2, int(receipt["seeds"][0]),
        n_neurons=net.n_neurons, label_prefix=label_prefix,
    )
    _plot_large_r8_v3_atlas(receipt, v3, label_prefix=label_prefix)
    return {k: _rel_fig_path(p) for k, p in (("V0", v0), ("V1", v1), ("V2", v2), ("V3", v3))}


def run_extra_r8_qualification(
    *,
    seeds: list[int] | None = None,
    fig_dir: Path | None = None,
    out_json: Path | None = None,
    gdms_params: GDMSParams = EXTRA_R8_PARAMS,
    base_params: LiteR6Params = EXTRA_R8_BASE_PARAMS,
    max_workers: int = 8,
    owner_authorized_extra_r8: bool = False,
    parent_commit: str = "96b84d94",
    fig_prefix: str = "extra_r8_v1",
    schema_version: str = "extra_r8_gdms_v1",
    label_prefix: str = "Extra R8 v1 (EGM-GWM, g_wm=45 pA)",
) -> dict[str, Any]:
    """Execute frozen Tier 4 Extra R8 GDMS 20-seed qualification against exact ER8-G1..ER8-G6."""
    if not owner_authorized_extra_r8:
        raise PermissionError("Extra R8 qualification requires owner_authorized_extra_r8=True.")
    if gdms_params.g_om_pA != 0.0:
        raise RuntimeError(f"Extra R8 forbids omission current (g_om_pA={gdms_params.g_om_pA}).")

    cache_info = enable_xla_cache()
    xla_cache_enabled = bool(cache_info.get("enabled", False))
    import jax
    import jaxfne

    t0 = time.perf_counter()
    use_seeds = validate_techtree_seeds(list(EXTRA_R8_DEV_SEEDS_20 if seeds is None else seeds), tier="extra")
    if len(use_seeds) < 20:
        raise ValueError(f"Extra R8 qualification requires >=20 seeds, got {len(use_seeds)}.")

    net = build_adexeph_network("extra")
    p_dict = asdict(gdms_params)
    r4 = base_params.r4
    r1 = r4.r3.r1
    kp_sens_pA = float(r1.kp_sens_pA)
    motor_gain = float(r1.motor_gain)
    kd_sens_pA = float(r1.kd_sens_pA)
    acq_margin_s = float(r4.max_total_s - r4.active_duration_s)

    rep_a = run_extra_gdms_trial(
        net, seed=use_seeds[0], sample_mix={"C": 1.0}, test_mix=_mix_cd(0.5), delay_steps=50,
        gdms_params=gdms_params, base_params=base_params,
    )
    rep_b = run_extra_gdms_trial(
        net, seed=use_seeds[0], sample_mix={"C": 1.0}, test_mix=_mix_cd(0.5), delay_steps=50,
        gdms_params=gdms_params, base_params=base_params,
    )
    repeat_diff = max(
        abs(rep_a["delay_cos_ret"] - rep_b["delay_cos_ret"]),
        abs(rep_a["test_d_diff"] - rep_b["test_d_diff"]),
        abs(rep_a["delta_px"] - rep_b["delta_px"]),
        abs(rep_a["err"] - rep_b["err"]),
    )

    dt005_seeds = use_seeds[:6]
    cond_chunks = [tuple(GDMS_QUAL_COND_NAMES[i : i + 3]) for i in range(0, len(GDMS_QUAL_COND_NAMES), 3)]
    tasks: list[tuple[str, int, tuple[str, ...], dict[str, Any], float, float, float, float]] = [
        ("dt005", s, (cname,), p_dict, kp_sens_pA, motor_gain, kd_sens_pA, acq_margin_s)
        for s in dt005_seeds for cname in GDMS_QUAL_DT005_COND_NAMES
    ] + [
        ("main", s, chunk, p_dict, kp_sens_pA, motor_gain, kd_sens_pA, acq_margin_s)
        for s in use_seeds for chunk in cond_chunks
    ]

    by_seed_01: dict[int, dict[str, dict[str, Any]]] = {s: {} for s in use_seeds}
    by_seed_005: dict[int, dict[str, dict[str, Any]]] = {s: {} for s in dt005_seeds}
    if max_workers > 1:
        ctx = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(max_workers=int(max_workers), mp_context=ctx) as ex:
            for kind, s, payload in ex.map(_extra_r8_task, tasks):
                if kind == "main":
                    by_seed_01[s].update(payload)
                else:
                    by_seed_005[s].update(payload)
    else:
        for task in tasks:
            kind, s, payload = _extra_r8_task(task)
            if kind == "main":
                by_seed_01[s].update(payload)
            else:
                by_seed_005[s].update(payload)

    def col(cname: str, key: str) -> list[float]:
        return [float(by_seed_01[s][cname][key]) for s in use_seeds]

    def mcol(cnames: list[str], key: str) -> list[float]:
        return [float(np.mean([by_seed_01[s][c][key] for c in cnames])) for s in use_seeds]

    lams = [0.00, 0.25, 0.50, 0.75, 1.00]
    lam_tags = ("000", "025", "050", "075", "100")
    psych_d_diff = [
        float(np.mean([0.5 * (by_seed_01[s][f"C_CD{t}"]["test_d_diff"] + by_seed_01[s][f"D_DC{t}"]["test_d_diff"]) for s in use_seeds]))
        for t in lam_tags
    ]
    psych_dpx = [
        float(np.mean([0.5 * (by_seed_01[s][f"C_CD{t}"]["delta_px"] + by_seed_01[s][f"D_DC{t}"]["delta_px"]) for s in use_seeds]))
        for t in lam_tags
    ]
    rho_d_diff = _spearman_rank(lams, psych_d_diff)
    rho_dpx = _spearman_rank(lams, psych_dpx)

    match_y = ["C_CD000", "D_DC000"]
    nm_y = ["C_CD100", "D_DC100"]
    nowm_m = ["NoWM_CC", "NoWM_DD"]
    nowm_n = ["NoWM_CD", "NoWM_DC"]
    nocomp_m = ["NoComp_CC", "NoComp_DD"]
    nocomp_n = ["NoComp_CD", "NoComp_DC"]
    all_dist = ["CAC_dist", "CAD_dist"]

    dpx_y_full = [a - b for a, b in zip(mcol(nm_y, "delta_px"), mcol(match_y, "delta_px"))]
    dpx_y_nowm = [a - b for a, b in zip(mcol(nowm_n, "delta_px"), mcol(nowm_m, "delta_px"))]
    dpx_y_nocomp = [a - b for a, b in zip(mcol(nocomp_n, "delta_px"), mcol(nocomp_m, "delta_px"))]

    contrasts = {
        "cos_ret_y_d100": _pair_contrast(mcol(match_y + nm_y, "delay_cos_ret"), [0.0] * len(use_seeds)),
        "cos_ret_dist": _pair_contrast(mcol(all_dist, "delay_cos_ret"), [0.0] * len(use_seeds)),
        "cos_ret_y_nocomp": _pair_contrast(mcol(nocomp_m + nocomp_n, "delay_cos_ret"), [0.0] * len(use_seeds)),
        "comp_nm_minus_m_y_d100": _pair_contrast(mcol(nm_y, "test_d_diff"), mcol(match_y, "test_d_diff")),
        "comp_ac_bd_minus_ac_ac": _pair_contrast(col("AC_BD", "test_d_diff"), col("AC_AC", "test_d_diff")),
        "pfc_s_choice_nm_minus_m_y_d100": _pair_contrast(mcol(nm_y, "test_pfc_s_choice"), mcol(match_y, "test_pfc_s_choice")),
        "delta_px_nm_minus_m_y_d100": _pair_contrast(mcol(nm_y, "delta_px"), mcol(match_y, "delta_px")),
        "delta_px_nm_minus_m_y_nowm": _pair_contrast(mcol(nowm_n, "delta_px"), mcol(nowm_m, "delta_px")),
        "delta_px_nm_minus_m_y_nocomp": _pair_contrast(mcol(nocomp_n, "delta_px"), mcol(nocomp_m, "delta_px")),
        "delta_px_nm_minus_m_y_alpha0": _pair_contrast(col("Alpha0_CD", "delta_px"), col("Alpha0_CC", "delta_px")),
        "ablation_y_nowm": _pair_contrast(dpx_y_full, dpx_y_nowm),
        "ablation_y_nocomp": _pair_contrast(dpx_y_full, dpx_y_nocomp),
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

    # Paired within-seed discrimination (gating convention inherited from Lite/Mid/Large R8)
    accuracy = {
        "y_ortho_acc": pair_acc(match_y, nm_y),
        "y_d060_acc": pair_acc(["CC_D060"], ["CD_D060"]),
        "y_d180_acc": pair_acc(["CC_D180"], ["CD_D180"]),
        "y_dist_acc": pair_acc(["CAC_dist"], ["CAD_dist"]),
        "y_nowm_acc": pair_acc(nowm_m, nowm_n),
        "y_nocomp_acc": pair_acc(nocomp_m, nocomp_n),
        "y_alpha0_acc": pair_acc(["Alpha0_CC"], ["Alpha0_CD"]),
    }

    # Non-gating single-trial fixed-threshold balanced-accuracy diagnostics (TECH_TREE.md §6)
    single_trial_fixed_threshold = {
        "y_d100_delta_px": _single_trial_bacc(by_seed_01, use_seeds, match_y, nm_y, metric="delta_px", threshold=0.0),
        "y_d060_delta_px": _single_trial_bacc(by_seed_01, use_seeds, ["CC_D060"], ["CD_D060"], metric="delta_px", threshold=0.0),
        "y_d180_delta_px": _single_trial_bacc(by_seed_01, use_seeds, ["CC_D180"], ["CD_D180"], metric="delta_px", threshold=0.0),
        "y_dist_delta_px": _single_trial_bacc(by_seed_01, use_seeds, ["CAC_dist"], ["CAD_dist"], metric="delta_px", threshold=0.0),
        "y_nowm_delta_px": _single_trial_bacc(by_seed_01, use_seeds, nowm_m, nowm_n, metric="delta_px", threshold=0.0),
        "y_nocomp_delta_px": _single_trial_bacc(by_seed_01, use_seeds, nocomp_m, nocomp_n, metric="delta_px", threshold=0.0),
        "y_alpha0_delta_px": _single_trial_bacc(by_seed_01, use_seeds, ["Alpha0_CC"], ["Alpha0_CD"], metric="delta_px", threshold=0.0),
        "y_d100_pfc_s_choice": _single_trial_bacc(by_seed_01, use_seeds, match_y, nm_y, metric="test_pfc_s_choice", threshold=0.0),
        "y_dist_pfc_s_choice": _single_trial_bacc(by_seed_01, use_seeds, ["CAC_dist"], ["CAD_dist"], metric="test_pfc_s_choice", threshold=0.0),
    }

    per_cond_aborts = {c: int(sum(int(by_seed_01[s][c]["aborts"]) for s in use_seeds)) for c in GDMS_QUAL_COND_NAMES}
    incomplete_by_cond = {
        c: [int(s) for s in use_seeds if not by_seed_01[s][c]["completed"]]
        for c in GDMS_QUAL_COND_NAMES
        if any(not by_seed_01[s][c]["completed"] for s in use_seeds)
    }
    n_01_total = len(use_seeds) * len(GDMS_QUAL_CONDITIONS)
    n_01_done = sum(1 for s in use_seeds for c in GDMS_QUAL_COND_NAMES if by_seed_01[s][c]["completed"])
    total_aborts_01 = sum(per_cond_aborts.values())
    all_finite_01 = all(bool(by_seed_01[s][c]["all_finite"]) for s in use_seeds for c in GDMS_QUAL_COND_NAMES)
    max_r50_01 = max(
        (float(by_seed_01[s][c]["max_r_50"]) for s in use_seeds for c in GDMS_QUAL_COND_NAMES if np.isfinite(by_seed_01[s][c]["max_r_50"])),
        default=float("nan"),
    )
    max_rate_01 = float(np.max([float(by_seed_01[s][c]["max_cell_rate_hz"]) for s in use_seeds for c in GDMS_QUAL_COND_NAMES]))

    nostim_max_m_l2 = float(np.max(col("NoStim", "max_m_l2_all")))
    nostim_max_d = float(np.max(col("NoStim", "max_d_all")))
    d100_max_sample_d = float(np.max([by_seed_01[s][c]["sample_d_max"] for s in use_seeds for c in match_y + nm_y]))
    dist_max_m_other = float(np.max([by_seed_01[s][c]["delay_m_other_max"] for s in use_seeds for c in all_dist]))
    nowm_max_d = float(np.max([by_seed_01[s][c]["max_d_all"] for s in use_seeds for c in nowm_m + nowm_n]))
    nocomp_max_d = float(np.max([by_seed_01[s][c]["max_d_all"] for s in use_seeds for c in nocomp_m + nocomp_n]))

    s005_list = sorted(by_seed_005.keys())
    n_005_total = len(s005_list) * len(GDMS_QUAL_DT005_COND_NAMES)
    n_005_done = sum(1 for s in s005_list for c in GDMS_QUAL_DT005_COND_NAMES if by_seed_005[s][c]["completed"])
    total_aborts_005 = sum(int(by_seed_005[s][c]["aborts"]) for s in s005_list for c in GDMS_QUAL_DT005_COND_NAMES)
    all_finite_005 = all(bool(by_seed_005[s][c]["all_finite"]) for s in s005_list for c in GDMS_QUAL_DT005_COND_NAMES)
    max_rate_005 = float(np.max([float(by_seed_005[s][c]["max_cell_rate_hz"]) for s in s005_list for c in GDMS_QUAL_DT005_COND_NAMES]))
    dt005_nostim_m = float(np.max([by_seed_005[s]["NoStim"]["max_m_l2_all"] for s in s005_list]))
    dt005_cos_d100 = float(
        np.mean([
            float(np.mean([by_seed_005[s][c]["delay_cos_ret"] for c in ("C_CD000", "C_CD050", "C_CD100")]))
            for s in s005_list
        ])
    )

    def _finite_max_r50(vals: list[float]) -> float:
        return max((v for v in vals if np.isfinite(v)), default=float("nan"))

    summaries = {
        c: {
            "aborts": int(sum(int(by_seed_01[s][c]["aborts"]) for s in use_seeds)),
            "max_r_50": _finite_max_r50(col(c, "max_r_50")),
            "max_cell_rate_hz": float(np.max(col(c, "max_cell_rate_hz"))),
            "delay_m_l2_mean": float(np.mean(col(c, "delay_m_l2"))),
            "delay_cos_ret_mean": float(np.mean(col(c, "delay_cos_ret"))),
            "delay_m_other_max": float(np.max(col(c, "delay_m_other_max"))),
            "sample_d_max": float(np.max(col(c, "sample_d_max"))),
            "test_d_match_mean": float(np.mean(col(c, "test_d_match"))),
            "test_d_nonmatch_mean": float(np.mean(col(c, "test_d_nonmatch"))),
            "test_d_diff_mean": float(np.mean(col(c, "test_d_diff"))),
            "delta_px_mean": float(np.mean(col(c, "delta_px"))),
        }
        for c in GDMS_QUAL_COND_NAMES
    }

    # Exact unchanged Lite R8 / Mid R8 / Large R8 thresholds under ER8-G1..ER8-G6
    gates = {
        "ER8-G1_closure_determinism_firewall": bool(
            n_01_done == n_01_total
            and total_aborts_01 == 0
            and all_finite_01
            and max_r50_01 < 1.0
            and max_rate_01 < 40.0
            and repeat_diff == 0.0
            and gdms_params.g_om_pA == 0.0
            and net.eph_cross_area_edges == 0
        ),
        "ER8-G2_nostim_silence_no_premature_comp": bool(
            nostim_max_m_l2 < 0.05 and nostim_max_d < 0.05 and d100_max_sample_d < 0.05
        ),
        "ER8-G3_vector_retention_distractor_immunity": bool(
            contrasts["cos_ret_y_d100"]["mean"] >= 0.90
            and contrasts["cos_ret_y_d100"]["p_sf_two_sided"] < 0.05
            and contrasts["cos_ret_dist"]["mean"] >= 0.90
            and contrasts["cos_ret_dist"]["p_sf_two_sided"] < 0.05
            and dist_max_m_other < 0.05
            and summaries["AC_AC"]["delay_cos_ret_mean"] >= 0.90
        ),
        "ER8-G4_graded_psychometric_and_diagonal": bool(
            rho_d_diff >= 0.90
            and contrasts["comp_nm_minus_m_y_d100"]["mean"] > 0.0
            and contrasts["comp_nm_minus_m_y_d100"]["p_sf_two_sided"] < 0.05
            and contrasts["comp_ac_bd_minus_ac_ac"]["mean"] > 0.0
            and contrasts["comp_ac_bd_minus_ac_ac"]["p_sf_two_sided"] < 0.05
            and contrasts["pfc_s_choice_nm_minus_m_y_d100"]["mean"] > 0.0
            and contrasts["pfc_s_choice_nm_minus_m_y_d100"]["p_sf_two_sided"] < 0.05
        ),
        "ER8-G5_unconfounded_behavior_and_ablations": bool(
            rho_dpx >= 0.80
            and contrasts["delta_px_nm_minus_m_y_d100"]["mean"] > 0.0
            and contrasts["delta_px_nm_minus_m_y_d100"]["p_sf_two_sided"] < 0.05
            and accuracy["y_ortho_acc"] > 0.75
            and nowm_max_d == 0.0
            and contrasts["ablation_y_nowm"]["mean"] > 0.0
            and contrasts["ablation_y_nowm"]["p_sf_two_sided"] < 0.05
            and abs(contrasts["delta_px_nm_minus_m_y_nowm"]["mean"])
            < abs(contrasts["delta_px_nm_minus_m_y_d100"]["mean"]) / 2.0
            and contrasts["cos_ret_y_nocomp"]["mean"] >= 0.90
            and nocomp_max_d == 0.0
            and contrasts["ablation_y_nocomp"]["mean"] > 0.0
            and contrasts["ablation_y_nocomp"]["p_sf_two_sided"] < 0.05
            and abs(contrasts["delta_px_nm_minus_m_y_nocomp"]["mean"])
            < abs(contrasts["delta_px_nm_minus_m_y_d100"]["mean"]) / 2.0
        ),
        "ER8-G6_dt005_robustness": bool(
            n_005_done == n_005_total
            and total_aborts_005 == 0
            and all_finite_005
            and max_rate_005 < 40.0
            and dt005_nostim_m < 0.05
            and dt005_cos_d100 >= 0.90
        ),
    }

    receipt: dict[str, Any] = {
        "schema_version": schema_version,
        "tier": "extra",
        "rung": "R8_fixation_gdms",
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
        "g_om_pA": float(gdms_params.g_om_pA),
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
        "nostim_max_m_l2": nostim_max_m_l2,
        "nostim_max_d": nostim_max_d,
        "d100_max_sample_d": d100_max_sample_d,
        "dist_max_m_other": dist_max_m_other,
        "nowm_max_d": nowm_max_d,
        "nocomp_max_d": nocomp_max_d,
        "psychometric_lams": lams,
        "psychometric_d_diff": psych_d_diff,
        "psychometric_dpx": psych_dpx,
        "spearman_d_diff": rho_d_diff,
        "spearman_dpx": rho_dpx,
        "dt005": {
            "n_done": n_005_done,
            "n_total": n_005_total,
            "total_aborts": total_aborts_005,
            "all_finite": all_finite_005,
            "max_cell_rate_hz": max_rate_005,
            "nostim_max_m_l2": dt005_nostim_m,
            "d100_cos_ret": dt005_cos_d100,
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
        demo_000 = run_extra_gdms_trial(
            net, seed=use_seeds[0], sample_mix={"C": 1.0}, test_mix=_mix_cd(0.0), delay_steps=50,
            gdms_params=gdms_params, base_params=base_params, record_trace=True,
        )
        demo_050 = run_extra_gdms_trial(
            net, seed=use_seeds[0], sample_mix={"C": 1.0}, test_mix=_mix_cd(0.5), delay_steps=50,
            gdms_params=gdms_params, base_params=base_params, record_trace=True,
        )
        demo_100 = run_extra_gdms_trial(
            net, seed=use_seeds[0], sample_mix={"C": 1.0}, test_mix=_mix_cd(1.0), delay_steps=50,
            gdms_params=gdms_params, base_params=base_params, record_trace=True,
        )
        vpaths = generate_extra_r8_v0_to_v3_figures(
            net, base_params, fig_dir, receipt, spont, demo_000, demo_050, demo_100,
            fig_prefix=fig_prefix, label_prefix=label_prefix,
        )
        all_exist = all(
            (fig_dir / Path(rel).name).is_file() and (fig_dir / Path(rel).name).stat().st_size > 0
            for rel in vpaths.values()
        )
        if not (len(vpaths) == 4 and all_exist):
            raise RuntimeError(f"Extra R8 visualization contract failed: {vpaths}")
        receipt["visualization"] = vpaths

    receipt["elapsed_s"] = float(time.perf_counter() - t0)
    if out_json is not None:
        out_json.write_text(json.dumps(receipt, indent=2, allow_nan=not strict_json) + "\n", encoding="utf-8")
    return receipt
