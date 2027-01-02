"""Fail-closed single-shot prospective confirmation runner for Tier 4 Extra Unified theta*_Extra.

DO NOT EXECUTE WITHOUT EXPLICIT OWNER SINGLE-SHOT AUTHORIZATION.
Spec: docs/subprojects/omission-techtree/SPEC_EXTRA_UNIFIED_PROSPECTIVE_CONFIRM_V1.md
Baseline: HNXJ/jaxfne-research@dev@01cce506995789f81483ffc64d3804e42032d365
Locked confirmation cohort: EXTRA_CONF_SEEDS_8 = [17127..17134] (permanently retired upon run).

Strict invariants:
- Does NOT modify adexeph_tfne.py::validate_techtree_seeds or any immutable extra_r1..r8 module.
- Refuses execution without owner_authorized_single_shot=True (PermissionError).
- Refuses overwrite if out_json already exists (FileExistsError).
- Refuses altered extra_unified_theta.py SHA-256 (RuntimeError) or seed substitution (ValueError).
- Uses independent network realization (seed, n=8) as primary inferential unit with exact
  two-sided sign-flip over all 2^8 = 256 permutations (p_sf_min = 2/256 = 0.0078125).

Author: HN
"""
from __future__ import annotations

import argparse
import concurrent.futures
import itertools
import json
import math
import multiprocessing
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from jomission.harness.compile_cache import enable_xla_cache
from jomission.omission_techtree.adexeph_tfne import (
    N_CHANNELS,
    build_adexeph_network,
    verify_alpha0_bitwise_parity,
)
from jomission.omission_techtree.extra_r3_lthab import EXTRA_R3_AREA_LAG_STEPS
from jomission.omission_techtree.extra_r4_glo import EXTRA_R4_E_LAG_STEPS, _apply_ev_area_lag
from jomission.omission_techtree.extra_r5_oglo import run_extra_oglo_trial
from jomission.omission_techtree.extra_r6_egm import run_extra_fourglo_egm_trial
from jomission.omission_techtree.extra_r7_dms import EXTRA_R7_PARAMS
from jomission.omission_techtree.extra_r8_gdms import EXTRA_R8_PARAMS, run_extra_gdms_trial
from jomission.omission_techtree.extra_unified_theta import (
    EXTRA_UNIFIED_R1_PARAMS,
    EXTRA_UNIFIED_R2_PARAMS,
    EXTRA_UNIFIED_R3_PARAMS,
    EXTRA_UNIFIED_R4_PARAMS,
    EXTRA_UNIFIED_R5_PARAMS,
    EXTRA_UNIFIED_R6_BASE_PARAMS,
    QUIET_CLEAR_STEPS_DEFAULT,
    TWO_TRIAL_GAP_STEPS_DEFAULT,
    _finite_tree,
    _nan_max,
    _run_2trial_gdms,
    _run_dms_no_iti_trial,
    _run_gdms_no_iti_trial,
    _safe_bacc,
    _safe_mean,
    _sha256_file,
    assert_unified_param_identity,
)
from jomission.omission_techtree.large_r4_glo import run_large_glo_trial
from jomission.omission_techtree.lite_r1_fixation import (
    OI_BLUE,
    OI_GREEN,
    OI_ORANGE,
    OI_SKY,
    OI_VERMILION,
    run_adexeph_closed_loop_trial,
)
from jomission.omission_techtree.lite_r2_flash import compute_t20_latency_ms, run_adexeph_flash_trial
from jomission.omission_techtree.lite_r3_lthab import FLASH_START_STEPS, run_adexeph_lthab_trial
from jomission.omission_techtree.lite_r4_glo import _get_cached_stepper
from jomission.omission_techtree.lite_r6_fourglo import AAAB_HAB, MS_HAB, TOK_IDX
from jomission.omission_techtree.lite_r7_dms import DMSState, build_dms_schedule, dms_step
from jomission.omission_techtree.lite_r8_gdms import _mix_cd, _spearman_rank

EXTRA_CONF_SEEDS_8: list[int] = [17127, 17128, 17129, 17130, 17131, 17132, 17133, 17134]
FROZEN_UNIFIED_MODULE_SHA256: str = "760ba38529afc88b51042e653c3c157f7183539c7143aea336239d47d31c80f8"
DEFAULT_CONFIRM_OUT_JSON: Path = Path("works/fixation-oglo/data/techtree_extra_unified_prospective_confirm_v1.json")
DEFAULT_CONFIRM_FIG_DIR: Path = Path("docs/subprojects/omission-techtree/figures")
T975_BY_DF: dict[int, float] = {7: 2.3646242510102993}
EXTRA_AREAS: tuple[str, ...] = ("V1", "V2", "V4", "MT", "TEO", "TE", "LIP", "7A", "FEF", "PFC")


def exact_sign_flip_n8(values: list[float] | np.ndarray) -> dict[str, Any]:
    """Exact two-sided sign-flip permutation test + Student t CI + Cohen's d_z (fails closed on NaN)."""
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.size)
    if n < 2 or n > 12 or not np.all(np.isfinite(arr)):
        return {
            "n": n,
            "mean": float("nan"),
            "sd": float("nan"),
            "se": float("nan"),
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
            "dz": float("nan"),
            "n_pos": 0,
            "p_sf_two_sided": float("nan"),
        }
    mean_v = float(np.mean(arr))
    sd_v = float(np.std(arr, ddof=1))
    se_v = sd_v / math.sqrt(n)
    if (n - 1) in T975_BY_DF:
        t_crit = T975_BY_DF[n - 1]
    else:
        from scipy.stats import t as student_t
        t_crit = float(student_t.ppf(0.975, df=n - 1))
    dz_v = (mean_v / sd_v) if sd_v > 0.0 else (0.0 if mean_v == 0.0 else float("inf") * math.copysign(1.0, mean_v))
    signs = np.asarray(list(itertools.product((-1.0, 1.0), repeat=n)), dtype=np.float64)
    perm_abs = np.abs(signs @ arr) / float(n)
    obs_abs = abs(mean_v)
    p_sf = float(np.mean(perm_abs >= obs_abs - 1e-15))
    return {
        "n": n,
        "mean": mean_v,
        "sd": sd_v,
        "se": se_v,
        "ci95_low": mean_v - t_crit * se_v,
        "ci95_high": mean_v + t_crit * se_v,
        "dz": dz_v,
        "n_pos": int(np.sum(arr > 0.0)),
        "p_sf_two_sided": p_sf,
    }


def _paired_stat(a: list[float], b: list[float]) -> dict[str, Any]:
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    if aa.shape != bb.shape:
        raise ValueError(f"Paired shape mismatch: {aa.shape} vs {bb.shape}")
    return exact_sign_flip_n8(aa - bb)


def _verify_frozen_module_sha() -> tuple[str, bool]:
    mod_path = Path(__file__).with_name("extra_unified_theta.py")
    actual = _sha256_file(mod_path)
    return actual, actual == FROZEN_UNIFIED_MODULE_SHA256


def _run_dms_no_iti_dist_trial(
    net: Any,
    seed: int,
    sample_tok: str,
    test_tok: str,
    *,
    delay_steps: int = 70,
    distractor_tok: str = "A",
    distractor_offset_steps: int = 30,
    base_params: Any = EXTRA_UNIFIED_R6_BASE_PARAMS,
    dms_params: Any = EXTRA_R7_PARAMS,
) -> dict[str, Any]:
    """Run single-trial 10-area DMS with distractor and ZERO TrialState.ITI reset (max-other wm_sel)."""
    import jax.numpy as jnp
    from jomission.fixation_boat.env import FixationBoatConfig, FixationBoatEnv, TrialState
    from jomission.omission_techtree.lite_r1_fixation import _start_pos_from_seed

    sched, meta = build_dms_schedule(
        sample_tok, test_tok, delay_steps=delay_steps,
        distractor_tok=distractor_tok, distractor_offset_steps=distractor_offset_steps, params=dms_params,
    )
    r4 = base_params.r4
    r3 = r4.r3
    r1 = r3.r1
    dt_ctrl = r1.dt_ctrl_s
    dt_ms = float(r1.dt_ms)
    substeps = int(round((dt_ctrl * 1000.0) / dt_ms))
    ext_lam = (r1.bg_rate_hz * 1e-3) * dt_ms
    alpha_filt = math.exp(-dt_ctrl / r1.tau_readout_s)
    alpha_fast = math.exp(-dt_ctrl / r3.tau_fast_s)
    alpha_rec = math.exp(-dt_ctrl / r3.tau_rec_s)
    n_active = meta["n_active"]
    active_dur_s = float(n_active) * dt_ctrl
    acq_margin_s = float(r4.max_total_s - r4.active_duration_s)
    max_ctrl_steps = int(round((active_dur_s + acq_margin_s) / dt_ctrl))

    env = FixationBoatEnv(FixationBoatConfig(
        dt_s=dt_ctrl, beta=0.5, bound=10.0, acq_radius=1.0,
        iti_ms=r1.iti_ms, active_duration_s=active_dur_s, case="case2", start_iti=True,
    ))
    obs = env.reset(_start_pos_from_seed(int(seed), r1.start_radius))
    prev_obs = np.zeros(4, dtype=np.float64)
    prev_state = env.state
    init_fn, step_fn = _get_cached_stepper(net, n_steps=substeps, dt_ms=dt_ms, alpha=0.02, ext_lambda=ext_lam, ext_weight_nS=r1.bg_weight_nS)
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
    dms = DMSState.zeros(dms_params)
    s_idx = TOK_IDX[sample_tok]

    m_tr = np.full((n_active, 4), np.nan, dtype=np.float64)
    dm_tr = np.full(n_active, np.nan, dtype=np.float64)
    dn_tr = np.full(n_active, np.nan, dtype=np.float64)
    pos_tr = np.full((n_active, 2), np.nan, dtype=np.float64)
    completed = False
    all_finite = True

    for _ in range(max_ctrl_steps):
        cur_state = env.state
        cur_active = int(env.active_counter) if cur_state == TrialState.ACTIVE else -1
        obs_ch = np.array([obs[0], obs[2], obs[1], obs[3]], dtype=np.float64)
        ex, ey = float(obs_ch[0] - obs_ch[1]), float(obs_ch[2] - obs_ch[3])
        prev_ex, prev_ey = float(prev_obs[0] - prev_obs[1]), float(prev_obs[2] - prev_obs[3])
        if cur_state == TrialState.ITI or prev_state == TrialState.ITI:
            dex = dey = 0.0
        else:
            dex = float(np.clip((ex - prev_ex) / dt_ctrl, -r1.d_obs_clip, r1.d_obs_clip))
            dey = float(np.clip((ey - prev_ey) / dt_ctrl, -r1.d_obs_clip, r1.d_obs_clip))
        prev_obs, prev_state = obs_ch.copy(), cur_state

        i_ext = base_i_ext.copy()
        if cur_state != TrialState.ITI:
            u_x = r1.kp_sens_pA * ex + r1.kd_sens_pA * dex
            u_y = r1.kp_sens_pA * ey + r1.kd_sens_pA * dey
            for ch, drv in enumerate((
                float(np.clip(max(0.0, u_x), 0.0, r1.max_sens_pA)),
                float(np.clip(max(0.0, -u_x), 0.0, r1.max_sens_pA)),
                float(np.clip(max(0.0, u_y), 0.0, r1.max_sens_pA)),
                float(np.clip(max(0.0, -u_y), 0.0, r1.max_sens_pA)),
            )):
                i_ext[v1_m_masks[ch]] += drv
        if cur_state == TrialState.ACTIVE and cur_active in sched:
            mask = v1_m_masks[TOK_IDX[sched[cur_active]]]
            i_ext[mask] += x_syn[mask].astype(np.float32) * np.float32(dms_params.stim_pA)
        if dms_params.g_wm_pA != 0.0:
            for ch in range(N_CHANNELS):
                if dms.m_wm[ch] > 0.0:
                    i_ext[pfc_m_masks[ch]] += np.float32(dms_params.g_wm_pA * dms.m_wm[ch])
        if dms_params.g_choice_pA != 0.0:
            if dms.d_match > 0.0:
                i_ext[pfc_s_masks[0]] += np.float32(dms_params.g_choice_pA * dms.d_match)
            if dms.d_nonmatch > 0.0:
                i_ext[pfc_s_masks[1]] += np.float32(dms_params.g_choice_pA * dms.d_nonmatch)

        w_scale = np.where(ee_edge_mask, 0.5 + 0.5 * x_syn[net.edge_pre], 1.0).astype(np.float32)
        state, sp_j = step_fn(state, jnp.asarray(i_ext, dtype=jnp.float32), jnp.asarray(w_scale, dtype=jnp.float32))
        sp = np.asarray(sp_j, dtype=np.float64)
        v_end = np.asarray(state["V_mV"], dtype=np.float64)
        if not (np.all(np.isfinite(sp)) and np.all(np.isfinite(v_end))):
            all_finite = False
        sp_counts = np.sum(sp, axis=0)
        r_fast = alpha_fast * r_fast + (1.0 - alpha_fast) * (sp_counts / dt_ctrl)
        x_syn = np.clip(1.0 - (1.0 - x_syn) * alpha_rec - float(dms_params.u_dep) * x_syn * dt_ctrl * np.maximum(0.0, r_fast - r3.r_set_hz), r3.x_min, 1.0)
        if cur_state == TrialState.ACTIVE and 0 <= cur_active < n_active:
            r_v1m = np.array([float(np.sum(sp_counts[v1_m_masks[m]])) / (3.0 * dt_ctrl) for m in range(4)])
            m_now, dm_now, dn_now, _ = dms_step(dms, r_v1m, dt_ctrl_s=dt_ctrl, params=dms_params)
            if not (np.all(np.isfinite(m_now)) and math.isfinite(dm_now) and math.isfinite(dn_now)):
                all_finite = False
            m_tr[cur_active] = m_now
            dm_tr[cur_active] = dm_now
            dn_tr[cur_active] = dn_now
            pos_tr[cur_active, 0] = ex
            pos_tr[cur_active, 1] = ey
        r_pfc = np.array([float(np.sum(sp[:, pfc_d_masks[ch]])) / (3.0 * dt_ctrl) for ch in range(N_CHANNELS)])
        r_filt = alpha_filt * r_filt + (1.0 - alpha_filt) * r_pfc
        act = np.zeros(2, dtype=np.float64) if cur_state == TrialState.ITI else -r1.motor_gain * np.array([r_filt[0] - r_filt[1], r_filt[2] - r_filt[3]], dtype=np.float64)
        obs, info = env.step(act)
        if info["event"] == "COMPLETED":
            completed = True
            break

    ton = meta["test_on"]
    ch_len = dms_params.choice_window_steps
    other_idx = [i for i in range(4) if i != s_idx]
    if completed:
        m_pre = m_tr[ton - 1]
        wm_sel = float(m_pre[s_idx] - np.max(m_pre[other_idx]))
        delta_px = float(np.nanmean(pos_tr[ton + 2 : ton + ch_len, 0]) - pos_tr[ton - 1, 0])
    else:
        wm_sel = delta_px = float("nan")
    return {
        "completed": completed,
        "aborts": int(env.n_aborted),
        "all_finite": all_finite,
        "delay_m_wm_sel": wm_sel,
        "delta_px": delta_px,
    }


def _confirm_seed_worker(seed: int) -> dict[str, Any]:
    """Execute the full C-R1..C-R8 + C-G8 confirmatory trial bundle for one locked seed."""
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
    enable_xla_cache()

    net = build_adexeph_network("extra")
    areas = list(net.areas)
    r1_p = EXTRA_UNIFIED_R1_PARAMS
    r2_p = EXTRA_UNIFIED_R2_PARAMS
    r3_p = EXTRA_UNIFIED_R3_PARAMS
    r4_p = EXTRA_UNIFIED_R4_PARAMS
    r5_p = EXTRA_UNIFIED_R5_PARAMS
    r6_p = EXTRA_UNIFIED_R6_BASE_PARAMS
    dms_p = EXTRA_R7_PARAMS
    gdms_p = EXTRA_R8_PARAMS

    row: dict[str, Any] = {"seed": int(seed)}

    # C-R1: Fixation (triple exact alpha=0 bitwise parity + repeat on seed 0)
    r1_a = run_adexeph_closed_loop_trial(net, seed=seed, alpha=0.02, params=r1_p)
    r1_rep = run_adexeph_closed_loop_trial(net, seed=seed, alpha=0.02, params=r1_p) if int(seed) == EXTRA_CONF_SEEDS_8[0] else None
    r1_par = verify_alpha0_bitwise_parity(net, seed=seed) if int(seed) == EXTRA_CONF_SEEDS_8[0] else None
    row["r1"] = {
        "completed": bool(r1_a["completed"]),
        "n_incomplete": int(not bool(r1_a["completed"])),
        "all_finite": bool(r1_a.get("all_finite", True)),
        "mean_active_error": float(r1_a["mean_active_error"]),
        "mean_e_rate_hz": float(r1_a["mean_e_rate_hz"]),
        "alpha0_parity_passed": bool(r1_par["passed"]) if r1_par is not None else True,
        "alpha0_max_dv_mv": float(r1_par["max_abs_delta_V_mV"]) if r1_par is not None else 0.0,
        "alpha0_spike_diff": int(r1_par["spike_diff_count"]) if r1_par is not None else 0,
        "repeat_err_diff": float(abs(r1_a["mean_active_error"] - r1_rep["mean_active_error"])) if r1_rep is not None else 0.0,
    }

    # C-R2: Flash latency propagation
    r2_f = run_adexeph_flash_trial(net, seed=seed, alpha=0.02, flash_pA=r2_p.high_flash_pA, params=r2_p)
    r2_b = run_adexeph_flash_trial(net, seed=seed, alpha=0.02, flash_pA=0.0, params=r2_p)
    pre_ms = int(r2_p.psth_pre_steps) * 20
    ev_ms = int(r2_p.evoked_window_ms)
    t20: dict[str, float] = {}
    ev_e: dict[str, float] = {}
    if r2_f["psth_complete"] and r2_b["psth_complete"]:
        diff = np.asarray(r2_f["_psth_1ms"], dtype=np.float64) - np.asarray(r2_b["_psth_1ms"], dtype=np.float64)
        for a in areas:
            m = net.pool_mask(a, exc=True)
            sp_1ms = np.sum(diff[pre_ms:, m], axis=1)
            t20[a] = float(compute_t20_latency_ms(sp_1ms, window_ms=ev_ms))
            ev_e[a] = float(np.sum(sp_1ms[:ev_ms]) / (int(np.sum(m)) * (ev_ms * 1e-3)))
    else:
        for a in areas:
            t20[a] = ev_e[a] = float("nan")
    r2_done = bool(r2_f["completed"]) and bool(r2_b["completed"]) and bool(r2_f["psth_complete"]) and bool(r2_b["psth_complete"])
    row["r2"] = {
        "completed": r2_done,
        "n_incomplete": int(not r2_done),
        "t20_ms": t20,
        "evoked_e_hz": ev_e,
    }

    # C-R3: Long-term habituation (sSTD vs NoSTD)
    r3_f = run_adexeph_lthab_trial(net, seed=seed, alpha=0.02, flash_pA=r3_p.flash_pA, u_dep=r3_p.u_dep, params=r3_p)
    r3_b = run_adexeph_lthab_trial(net, seed=seed, alpha=0.02, flash_pA=0.0, u_dep=r3_p.u_dep, params=r3_p)
    r3_c0 = run_adexeph_lthab_trial(net, seed=seed, alpha=0.02, flash_pA=r3_p.flash_pA, u_dep=0.0, params=r3_p)
    r3_c0b = run_adexeph_lthab_trial(net, seed=seed, alpha=0.02, flash_pA=0.0, u_dep=0.0, params=r3_p)
    hd_sstd: dict[str, float] = {}
    hd_c0: dict[str, float] = {}
    rec_sstd: dict[str, float] = {}
    if all(x["completed"] for x in (r3_f, r3_b, r3_c0, r3_c0b)):
        for ai, a in enumerate(areas):
            lag = EXTRA_R3_AREA_LAG_STEPS[a]
            w = r3_p.evoked_window_steps
            dr = r3_f["_active_rates_e"][:, ai] - r3_b["_active_rates_e"][:, ai]
            dr0 = r3_c0["_active_rates_e"][:, ai] - r3_c0b["_active_rates_e"][:, ai]
            f1 = float(np.mean(dr[FLASH_START_STEPS[0] + lag : FLASH_START_STEPS[0] + lag + w]))
            f56 = 0.5 * (
                float(np.mean(dr[FLASH_START_STEPS[4] + lag : FLASH_START_STEPS[4] + lag + w]))
                + float(np.mean(dr[FLASH_START_STEPS[5] + lag : FLASH_START_STEPS[5] + lag + w]))
            )
            fr = float(np.mean(dr[FLASH_START_STEPS[6] + lag : FLASH_START_STEPS[6] + lag + w]))
            hd_sstd[a] = f1 - f56
            rec_sstd[a] = fr - f56
            f1_0 = float(np.mean(dr0[FLASH_START_STEPS[0] + lag : FLASH_START_STEPS[0] + lag + w]))
            f56_0 = 0.5 * (
                float(np.mean(dr0[FLASH_START_STEPS[4] + lag : FLASH_START_STEPS[4] + lag + w]))
                + float(np.mean(dr0[FLASH_START_STEPS[5] + lag : FLASH_START_STEPS[5] + lag + w]))
            )
            hd_c0[a] = f1_0 - f56_0
    else:
        for a in areas:
            hd_sstd[a] = hd_c0[a] = rec_sstd[a] = float("nan")
    row["r3"] = {
        "completed": all(bool(x["completed"]) for x in (r3_f, r3_b, r3_c0, r3_c0b)),
        "aborts": sum(int(x["n_aborted"]) for x in (r3_f, r3_b, r3_c0, r3_c0b)),
        "h_drop_sstd": hd_sstd,
        "h_drop_nostd": hd_c0,
        "rec_sstd": rec_sstd,
    }

    # C-R4: GLO (Full, NoSTD, C0)
    def _glo(hab: str, prb: str, u_dep: float, g_ctx: float, g_fb: float) -> dict[str, Any]:
        rc = run_large_glo_trial(
            net, seed=seed, hab_pattern=hab, probe_pattern=prb, alpha=0.02,
            stim_pA=r4_p.stim_pA, u_dep=u_dep, g_ctx_pA=g_ctx, g_fb=g_fb,
            params=r4_p, record_trace=True, e_lag_steps=EXTRA_R4_E_LAG_STEPS,
        )
        return _apply_ev_area_lag(rc, areas, r4_p, EXTRA_R3_AREA_LAG_STEPS)

    def _glo_arm(u_dep: float, g_ctx: float, g_fb: float) -> dict[str, Any]:
        as_ = _glo("AAAA", "AAAA", u_dep, g_ctx, g_fb)
        ad_ = _glo("AAAA", "AAAB", u_dep, g_ctx, g_fb)
        bs_ = _glo("AAAB", "AAAB", u_dep, g_ctx, g_fb)
        bd_ = _glo("AAAB", "AAAA", u_dep, g_ctx, g_fb)
        v1_lo = 0.5 * ((bs_["ev_p4_hz"]["V1"] - as_["ev_p4_hz"]["V1"]) + (ad_["ev_p4_hz"]["V1"] - bd_["ev_p4_hz"]["V1"]))
        pfc_lo = 0.5 * ((bs_["ev_p4_hz"]["PFC"] - as_["ev_p4_hz"]["PFC"]) + (ad_["ev_p4_hz"]["PFC"] - bd_["ev_p4_hz"]["PFC"]))
        v1_go = 0.5 * ((ad_["ev_p4_hz"]["V1"] - bs_["ev_p4_hz"]["V1"]) + (bd_["ev_p4_hz"]["V1"] - as_["ev_p4_hz"]["V1"]))
        pfc_go = 0.5 * ((ad_["ev_p4_hz"]["PFC"] - bs_["ev_p4_hz"]["PFC"]) + (bd_["ev_p4_hz"]["PFC"] - as_["ev_p4_hz"]["PFC"]))
        return {
            "completed": all(bool(x["completed"]) for x in (as_, ad_, bs_, bd_)),
            "aborts": sum(int(x["n_aborted"]) for x in (as_, ad_, bs_, bd_)),
            "v1_lo": float(v1_lo),
            "pfc_lo": float(pfc_lo),
            "v1_go": float(v1_go),
            "pfc_go": float(pfc_go),
            "hxo": float((pfc_go - v1_go) - (pfc_lo - v1_lo)),
            "e_b_sep": float(ad_["e_p4_mean"][1] - bs_["e_p4_mean"][1]),
            "e_a_sep": float(bd_["e_p4_mean"][0] - as_["e_p4_mean"][0]),
        }

    row["r4"] = {
        "full": _glo_arm(r4_p.r3.u_dep, r4_p.g_ctx_pA, r4_p.g_fb),
        "no_std": _glo_arm(0.0, r4_p.g_ctx_pA, r4_p.g_fb),
        "c0": _glo_arm(r4_p.r3.u_dep, 0.0, 0.0),
    }

    # C-R5: OGLO
    def _oglo(hab: str, prb: str, *, jit: bool = False, stim_on: bool = True, g_ctx: float | None = None, g_fb: float | None = None) -> dict[str, Any]:
        gc = r5_p.r4.g_ctx_pA if g_ctx is None else g_ctx
        gf = r5_p.r4.g_fb if g_fb is None else g_fb
        return run_extra_oglo_trial(
            net, seed=seed, hab_pattern=hab, probe_pattern=prb, jitter=jit,
            alpha=0.02, stim_pA=r5_p.r4.stim_pA if stim_on else 0.0,
            u_dep=r5_p.r4.r3.u_dep, g_ctx_pA=gc, g_fb=gf, g_om_pA=r5_p.g_om_pA,
            params=r5_p, ev_area_lag_steps=EXTRA_R3_AREA_LAG_STEPS, om_area_lag_steps=EXTRA_R3_AREA_LAG_STEPS,
        )

    o_ns = _oglo("____", "____", stim_on=False)
    o_ao = _oglo("AAAA", "AAA_")
    o_bo = _oglo("AAAB", "AAA_")
    o_jt = _oglo("AAAA", "AAA_", jit=True)
    o_co = _oglo("AAA_", "AAA_", stim_on=True)  # standard expected silence AAA__std
    o_c0_ao = _oglo("AAAA", "AAA_", g_ctx=0.0, g_fb=0.0)
    o_c0_bo = _oglo("AAAB", "AAA_", g_ctx=0.0, g_fb=0.0)
    o_coomit = _oglo("AAA_", "____", stim_on=True)  # canonical AAAA_coomit (lite_r5_oglo.py:85)
    row["r5"] = {
        "completed": all(bool(x["completed"]) for x in (o_ns, o_ao, o_bo, o_jt, o_co, o_c0_ao, o_c0_bo, o_coomit)),
        "aborts": sum(int(x["n_aborted"]) for x in (o_ns, o_ao, o_bo, o_jt, o_co, o_c0_ao, o_c0_bo, o_coomit)),
        "nostim_ptemp": float(o_ns["p_temp_om_mean"]),
        "ao_ptemp": float(o_ao["p_temp_om_mean"]),
        "aaa_std_ptemp": float(o_co["p_temp_om_mean"]),
        "ao_pfc": float(o_ao["om_hz"]["PFC"]),
        "bo_pfc": float(o_bo["om_hz"]["PFC"]),
        "ns_pfc": float(o_ns["om_hz"]["PFC"]),
        "jit_pfc": float(o_jt["om_hz"]["PFC"]),
        "coomit_pfc": float(o_coomit["om_hz"]["PFC"]),
        "aaa_std_pfc": float(o_co["om_hz"]["PFC"]),
        "id_flip_full": float(o_ao["id_bias_om_hz"] - o_bo["id_bias_om_hz"]),
        "id_flip_c0": float(o_c0_ao["id_bias_om_hz"] - o_c0_bo["id_bias_om_hz"]),
    }

    # C-R6: FourGLO EGM
    f_ab = run_extra_fourglo_egm_trial(net, seed=seed, hab_seqs=AAAB_HAB, probe_seq="AAAB", base_params=r6_p)
    f_aa = run_extra_fourglo_egm_trial(net, seed=seed, hab_seqs=AAAB_HAB, probe_seq="AAAA", base_params=r6_p)
    f_ac = run_extra_fourglo_egm_trial(net, seed=seed, hab_seqs=AAAB_HAB, probe_seq="AAAC", base_params=r6_p)
    f_nab = run_extra_fourglo_egm_trial(net, seed=seed, hab_seqs=AAAB_HAB, probe_seq="AAAB", u_dep=0.0, base_params=r6_p)
    f_naa = run_extra_fourglo_egm_trial(net, seed=seed, hab_seqs=AAAB_HAB, probe_seq="AAAA", u_dep=0.0, base_params=r6_p)
    f_cab = run_extra_fourglo_egm_trial(net, seed=seed, hab_seqs=AAAB_HAB, probe_seq="AAAB", g_ctx_pA=0.0, base_params=r6_p)
    f_caa = run_extra_fourglo_egm_trial(net, seed=seed, hab_seqs=AAAB_HAB, probe_seq="AAAA", g_ctx_pA=0.0, base_params=r6_p)
    f_cac = run_extra_fourglo_egm_trial(net, seed=seed, hab_seqs=AAAB_HAB, probe_seq="AAAC", g_ctx_pA=0.0, base_params=r6_p)
    f_ns = run_extra_fourglo_egm_trial(net, seed=seed, hab_seqs=MS_HAB, probe_seq="DCBA", stim_pA=0.0, base_params=r6_p)
    t_mat = np.asarray(f_ab["T_mat"], dtype=np.float64)
    row["r6"] = {
        "completed": all(bool(x["completed"]) for x in (f_ab, f_aa, f_ac, f_nab, f_naa, f_cab, f_caa, f_cac, f_ns)),
        "aborts": sum(int(x["aborts"]) for x in (f_ab, f_aa, f_ac, f_nab, f_naa, f_cab, f_caa, f_cac, f_ns)),
        "max_r_50": float(max(x["max_r_50"] for x in (f_ab, f_aa, f_ac, f_nab, f_naa, f_cab, f_caa, f_cac, f_ns))),
        "t_sel": float(t_mat[0, 1] - np.mean([t_mat[0, 0], t_mat[0, 2], t_mat[0, 3]])),
        "yhat_max_ev": float(f_ns["yhat_max_ev"]),
        "expch_lo_v1_ch": float(f_ab["v1_ch"] - f_aa["v1_ch"]),
        "expch_lo_nostd": float(f_nab["v1_ch"] - f_naa["v1_ch"]),
        "rep_go_pfc": float(f_aa["ev"]["PFC"] - f_ab["ev"]["PFC"]),
        "nov_go_pfc": float(f_ac["ev"]["PFC"] - f_ab["ev"]["PFC"]),
        "rep_go_noctx": float(f_caa["ev"]["PFC"] - f_cab["ev"]["PFC"]),
        "nov_go_noctx": float(f_cac["ev"]["PFC"] - f_cab["ev"]["PFC"]),
    }

    # C-R7: DMS (no_iti_reset=True on ALL conditions including distractors; consistent max-other wm_sel)
    d_cc = _run_dms_no_iti_trial(net, seed, "C", "C", base_params=r6_p, dms_params=dms_p)
    d_cd = _run_dms_no_iti_trial(net, seed, "C", "D", base_params=r6_p, dms_params=dms_p)
    d_nw_cc = _run_dms_no_iti_trial(net, seed, "C", "C", wm_enabled=False, base_params=r6_p, dms_params=dms_p)
    d_nw_cd = _run_dms_no_iti_trial(net, seed, "C", "D", wm_enabled=False, base_params=r6_p, dms_params=dms_p)
    d_cac = _run_dms_no_iti_dist_trial(net, seed, "C", "C", delay_steps=70, distractor_tok="A", distractor_offset_steps=30, base_params=r6_p, dms_params=dms_p)
    d_cad = _run_dms_no_iti_dist_trial(net, seed, "C", "D", delay_steps=70, distractor_tok="A", distractor_offset_steps=30, base_params=r6_p, dms_params=dms_p)
    row["r7"] = {
        "completed": all(bool(x["completed"]) for x in (d_cc, d_cd, d_nw_cc, d_nw_cd, d_cac, d_cad)),
        "aborts": sum(int(x["aborts"]) for x in (d_cc, d_cd, d_nw_cc, d_nw_cd, d_cac, d_cad)),
        "wm_d100": float(0.5 * (d_cc["delay_m_wm_sel"] + d_cd["delay_m_wm_sel"])),
        "wm_dist": float(0.5 * (d_cac["delay_m_wm_sel"] + d_cad["delay_m_wm_sel"])),
        "cc_d_diff": float(d_cc["test_d_diff"]),
        "cd_d_diff": float(d_cd["test_d_diff"]),
        "cc_dpx": float(d_cc["delta_px"]),
        "cd_dpx": float(d_cd["delta_px"]),
        "cac_dpx": float(d_cac["delta_px"]),
        "cad_dpx": float(d_cad["delta_px"]),
        "nw_cc_dpx": float(d_nw_cc["delta_px"]),
        "nw_cd_dpx": float(d_nw_cd["delta_px"]),
    }

    # C-R8: GDMS (no_iti_reset=True)
    gd_res = {}
    for nm, sm, tm, wm_on, cp_on in [
        ("C000", {"C": 1.0}, _mix_cd(0.00), True, True),
        ("C025", {"C": 1.0}, _mix_cd(0.25), True, True),
        ("C050", {"C": 1.0}, _mix_cd(0.50), True, True),
        ("C075", {"C": 1.0}, _mix_cd(0.75), True, True),
        ("C100", {"C": 1.0}, _mix_cd(1.00), True, True),
        ("AC_AC", {"A": 0.5, "C": 0.5}, {"A": 0.5, "C": 0.5}, True, True),
        ("AC_BD", {"A": 0.5, "C": 0.5}, {"B": 0.5, "D": 0.5}, True, True),
        ("NoWM_CC", {"C": 1.0}, _mix_cd(0.00), False, True),
        ("NoWM_CD", {"C": 1.0}, _mix_cd(1.00), False, True),
        ("NoComp_CC", {"C": 1.0}, _mix_cd(0.00), True, False),
        ("NoComp_CD", {"C": 1.0}, _mix_cd(1.00), True, False),
    ]:
        gd_res[nm] = _run_gdms_no_iti_trial(net, seed, sm, tm, wm_enabled=wm_on, comp_enabled=cp_on, obs_clear=False, base_params=r6_p, gdms_params=gdms_p)
    row["r8"] = gd_res

    # C-G8: 2-trial back-to-back active-fixation GDMS + non-interference parity
    row["g8"] = {
        "armA_AA": _run_2trial_gdms(net, seed, {"A": 1.0}, obs_clear=False, base_params=r6_p, gdms_params=gdms_p),
        "armA_AB": _run_2trial_gdms(net, seed, {"B": 1.0}, obs_clear=False, base_params=r6_p, gdms_params=gdms_p),
        "armB_AA": _run_2trial_gdms(net, seed, {"A": 1.0}, obs_clear=True, base_params=r6_p, gdms_params=gdms_p),
        "armB_AB": _run_2trial_gdms(net, seed, {"B": 1.0}, obs_clear=True, base_params=r6_p, gdms_params=gdms_p),
        "non_interf": {},
    }
    for nm, sm, tm, dl, dm in [
        ("D180_CC", {"C": 1.0}, {"C": 1.0}, 180, None),
        ("D180_CD", {"C": 1.0}, {"D": 1.0}, 180, None),
        ("CAC_dist", {"C": 1.0}, {"C": 1.0}, 70, {"A": 1.0}),
        ("CAD_dist", {"C": 1.0}, {"D": 1.0}, 70, {"A": 1.0}),
    ]:
        ref = run_extra_gdms_trial(net, seed=seed, sample_mix=sm, test_mix=tm, delay_steps=dl, distractor_mix=dm, gdms_params=gdms_p, base_params=r6_p)
        chk = _run_gdms_no_iti_trial(net, seed, sm, tm, delay_steps=dl, distractor_mix=dm, obs_clear=True, base_params=r6_p, gdms_params=gdms_p)
        chk["parity_d_diff"] = float(abs(chk["test_d_diff"] - ref["test_d_diff"]))
        chk["parity_delta_px"] = float(abs(chk["delta_px"] - ref["delta_px"]))
        chk["parity_cos_ret"] = float(abs(chk["delay_cos_ret"] - ref["delay_cos_ret"]))
        row["g8"]["non_interf"][nm] = chk

    return row


def evaluate_confirm_bundle(seed_rows: list[dict[str, Any]], expected_seeds: list[int] | None = None) -> dict[str, Any]:
    """Pure, NaN-safe evaluator of all pre-registered C-R1..C-R8 + C-G8 confirmatory endpoints."""
    use_seeds = list(EXTRA_CONF_SEEDS_8 if expected_seeds is None else expected_seeds)
    by_seed = {int(r["seed"]): r for r in seed_rows}
    ordered = [by_seed[s] for s in use_seeds if s in by_seed]
    complete_n = len(ordered) == len(use_seeds)
    all_fin = _finite_tree(ordered)

    # C-R1
    r1_inc = sum(int(r["r1"]["n_incomplete"]) for r in ordered)
    r1_err = _safe_mean([r["r1"]["mean_active_error"] for r in ordered])
    r1_rate = _safe_mean([r["r1"]["mean_e_rate_hz"] for r in ordered])
    r1_par_ok = all(bool(r["r1"]["alpha0_parity_passed"]) for r in ordered)
    r1_a0_dv = _nan_max([float(r["r1"]["alpha0_max_dv_mv"]) for r in ordered])
    r1_a0_sp = _nan_max([float(r["r1"]["alpha0_spike_diff"]) for r in ordered])
    r1_rep = _nan_max([float(r["r1"]["repeat_err_diff"]) for r in ordered])
    cr1_ok = bool(
        complete_n and all_fin and r1_inc == 0
        and all(bool(r["r1"]["completed"]) and bool(r["r1"]["all_finite"]) for r in ordered)
        and r1_err < 0.50 and 2.0 <= r1_rate <= 20.0
        and r1_par_ok and r1_a0_dv == 0.0 and r1_a0_sp == 0.0 and r1_rep == 0.0
    )

    # C-R2
    r2_inc = sum(int(r["r2"]["n_incomplete"]) for r in ordered)
    r2_ev = {a: exact_sign_flip_n8([r["r2"]["evoked_e_hz"][a] for r in ordered]) for a in EXTRA_AREAS}
    r2_t20 = {a: _safe_mean([r["r2"]["t20_ms"][a] for r in ordered]) for a in EXTRA_AREAS}
    r2_per_hop = {
        f"{EXTRA_AREAS[i]}->{EXTRA_AREAS[i + 1]}": _paired_stat(
            [r["r2"]["t20_ms"][EXTRA_AREAS[i + 1]] for r in ordered],
            [r["r2"]["t20_ms"][EXTRA_AREAS[i]] for r in ordered],
        )
        for i in range(len(EXTRA_AREAS) - 1)
    }
    t20_vec = [r2_t20[a] for a in EXTRA_AREAS]
    r2_rho = float(_spearman_rank(list(range(len(EXTRA_AREAS))), t20_vec)) if all(math.isfinite(v) for v in t20_vec) else float("nan")
    r2_hops_ok = all(t20_vec[i + 1] > t20_vec[i] for i in range(len(EXTRA_AREAS) - 1)) if all(math.isfinite(v) for v in t20_vec) else False
    r2_pfc_v1 = _paired_stat([r["r2"]["t20_ms"]["PFC"] for r in ordered], [r["r2"]["t20_ms"]["V1"] for r in ordered])
    cr2_ok = bool(
        complete_n and all_fin and r2_inc == 0
        and all(bool(r["r2"]["completed"]) for r in ordered)
        and all(r2_ev[a]["mean"] > 0.0 and r2_ev[a]["p_sf_two_sided"] < 0.05 for a in EXTRA_AREAS)
        and r2_hops_ok and r2_rho == 1.0
        and r2_pfc_v1["mean"] > 0.0 and r2_pfc_v1["p_sf_two_sided"] <= (2.0 / 256.0 + 1e-12)
    )

    # C-R3
    r3_ab = sum(int(r["r3"]["aborts"]) for r in ordered)
    r3_hd = {a: exact_sign_flip_n8([r["r3"]["h_drop_sstd"][a] for r in ordered]) for a in EXTRA_AREAS}
    r3_abl = {a: _paired_stat([r["r3"]["h_drop_sstd"][a] for r in ordered], [r["r3"]["h_drop_nostd"][a] for r in ordered]) for a in EXTRA_AREAS}
    r3_rec = {a: exact_sign_flip_n8([r["r3"]["rec_sstd"][a] for r in ordered]) for a in EXTRA_AREAS}
    cr3_ok = bool(
        complete_n and all_fin and r3_ab == 0
        and all(bool(r["r3"]["completed"]) for r in ordered)
        and all(r3_hd[a]["mean"] > 2.0 and r3_hd[a]["p_sf_two_sided"] < 0.05 for a in EXTRA_AREAS)
        and all(r3_abl[a]["mean"] > 1.5 and r3_abl[a]["p_sf_two_sided"] < 0.05 for a in EXTRA_AREAS)
        and all(r3_rec[a]["mean"] > 1.0 and r3_rec[a]["p_sf_two_sided"] < 0.05 for a in EXTRA_AREAS)
    )
    r3_min_npos = min(r3_hd[a]["n_pos"] for a in EXTRA_AREAS)

    # C-R4
    r4_ab = sum(int(r["r4"][arm]["aborts"]) for r in ordered for arm in ("full", "no_std", "c0"))
    r4_v1_lo = exact_sign_flip_n8([r["r4"]["full"]["v1_lo"] for r in ordered])
    r4_v1_lo_abl = _paired_stat([r["r4"]["full"]["v1_lo"] for r in ordered], [r["r4"]["no_std"]["v1_lo"] for r in ordered])
    r4_pfc_go = exact_sign_flip_n8([r["r4"]["full"]["pfc_go"] for r in ordered])
    r4_pfc_go_abl = _paired_stat([r["r4"]["full"]["pfc_go"] for r in ordered], [r["r4"]["c0"]["pfc_go"] for r in ordered])
    r4_hxo = exact_sign_flip_n8([r["r4"]["full"]["hxo"] for r in ordered])
    r4_eb = exact_sign_flip_n8([r["r4"]["full"]["e_b_sep"] for r in ordered])
    r4_ea = exact_sign_flip_n8([r["r4"]["full"]["e_a_sep"] for r in ordered])
    r4_eb_ea = _paired_stat([r["r4"]["full"]["e_b_sep"] for r in ordered], [r["r4"]["full"]["e_a_sep"] for r in ordered])
    cr4_ok = bool(
        complete_n and all_fin and r4_ab == 0
        and all(bool(r["r4"][arm]["completed"]) for r in ordered for arm in ("full", "no_std", "c0"))
        and r4_v1_lo["mean"] > 0.0 and r4_v1_lo["p_sf_two_sided"] < 0.05
        and r4_v1_lo_abl["mean"] > 0.0 and r4_v1_lo_abl["p_sf_two_sided"] < 0.05
        and r4_pfc_go["mean"] > 0.0 and r4_pfc_go["p_sf_two_sided"] < 0.05
        and r4_pfc_go_abl["mean"] > 0.0 and r4_pfc_go_abl["p_sf_two_sided"] < 0.05
        and r4_hxo["mean"] > 0.0 and r4_hxo["p_sf_two_sided"] < 0.05
        and r4_eb["mean"] > 0.0 and r4_eb["p_sf_two_sided"] < 0.05
        and r4_ea["mean"] > 0.0 and r4_ea["p_sf_two_sided"] < 0.05
    )

    # C-R5
    r5_ab = sum(int(r["r5"]["aborts"]) for r in ordered)
    r5_ns_pt = _safe_mean([r["r5"]["nostim_ptemp"] for r in ordered])
    r5_ao_ns = _paired_stat([r["r5"]["ao_pfc"] for r in ordered], [r["r5"]["ns_pfc"] for r in ordered])
    r5_bo_ns = _paired_stat([r["r5"]["bo_pfc"] for r in ordered], [r["r5"]["ns_pfc"] for r in ordered])
    r5_ao_jt = _paired_stat([r["r5"]["ao_pfc"] for r in ordered], [r["r5"]["jit_pfc"] for r in ordered])
    r5_ao_co = _paired_stat([r["r5"]["ao_pfc"] for r in ordered], [r["r5"]["coomit_pfc"] for r in ordered])
    r5_id = exact_sign_flip_n8([r["r5"]["id_flip_full"] for r in ordered])
    r5_id_c0 = _paired_stat([r["r5"]["id_flip_full"] for r in ordered], [r["r5"]["id_flip_c0"] for r in ordered])
    r5_aaa = _paired_stat([r["r5"]["ao_pfc"] for r in ordered], [r["r5"]["aaa_std_pfc"] for r in ordered])
    r5_ao_pt = exact_sign_flip_n8([r["r5"]["ao_ptemp"] for r in ordered])
    r5_aaa_pt = exact_sign_flip_n8([r["r5"]["aaa_std_ptemp"] for r in ordered])
    r5_pt_diff = _paired_stat([r["r5"]["ao_ptemp"] for r in ordered], [r["r5"]["aaa_std_ptemp"] for r in ordered])
    cr5_ok = bool(
        complete_n and all_fin and r5_ab == 0
        and all(bool(r["r5"]["completed"]) for r in ordered)
        and r5_ns_pt < 0.05
        and all(x["mean"] > 0.0 and x["p_sf_two_sided"] < 0.05 for x in (r5_ao_ns, r5_bo_ns, r5_ao_jt, r5_ao_co, r5_id, r5_id_c0))
    )

    # C-R6
    r6_ab = sum(int(r["r6"]["aborts"]) for r in ordered)
    r6_r50 = _nan_max([float(r["r6"]["max_r_50"]) for r in ordered])
    r6_tsel = exact_sign_flip_n8([r["r6"]["t_sel"] for r in ordered])
    r6_ns = _nan_max([float(r["r6"]["yhat_max_ev"]) for r in ordered])
    r6_lo = exact_sign_flip_n8([r["r6"]["expch_lo_v1_ch"] for r in ordered])
    r6_sstd_abl = _paired_stat([r["r6"]["expch_lo_v1_ch"] for r in ordered], [r["r6"]["expch_lo_nostd"] for r in ordered])
    r6_rep = exact_sign_flip_n8([r["r6"]["rep_go_pfc"] for r in ordered])
    r6_nov = exact_sign_flip_n8([r["r6"]["nov_go_pfc"] for r in ordered])
    r6_rep_abl = _paired_stat([r["r6"]["rep_go_pfc"] for r in ordered], [r["r6"]["rep_go_noctx"] for r in ordered])
    r6_nov_abl = _paired_stat([r["r6"]["nov_go_pfc"] for r in ordered], [r["r6"]["nov_go_noctx"] for r in ordered])
    cr6_ok = bool(
        complete_n and all_fin and r6_ab == 0 and r6_r50 < 1.0
        and all(bool(r["r6"]["completed"]) for r in ordered)
        and r6_tsel["mean"] > 0.30 and r6_tsel["p_sf_two_sided"] < 0.05
        and r6_ns == 0.0
        and all(x["mean"] > 0.0 and x["p_sf_two_sided"] < 0.05 for x in (r6_lo, r6_rep, r6_nov, r6_rep_abl, r6_nov_abl))
    )

    # C-R7
    r7_ab = sum(int(r["r7"]["aborts"]) for r in ordered)
    r7_wm100 = _safe_mean([r["r7"]["wm_d100"] for r in ordered])
    r7_wmdist = _safe_mean([r["r7"]["wm_dist"] for r in ordered])
    r7_yacc = _safe_mean([float(r["r7"]["cd_dpx"] > r["r7"]["cc_dpx"]) for r in ordered])
    r7_dacc = _safe_mean([float(r["r7"]["cad_dpx"] > r["r7"]["cac_dpx"]) for r in ordered])
    r7_dd = _paired_stat([r["r7"]["cd_d_diff"] for r in ordered], [r["r7"]["cc_d_diff"] for r in ordered])
    r7_dx = _paired_stat([r["r7"]["cd_dpx"] for r in ordered], [r["r7"]["cc_dpx"] for r in ordered])
    r7_bacc = _safe_bacc([r["r7"]["cc_dpx"] for r in ordered], [r["r7"]["cd_dpx"] for r in ordered])
    r7_nw = _safe_bacc([r["r7"]["nw_cc_dpx"] for r in ordered], [r["r7"]["nw_cd_dpx"] for r in ordered])
    cr7_ok = bool(
        complete_n and all_fin and r7_ab == 0
        and all(bool(r["r7"]["completed"]) for r in ordered)
        and r7_wm100 > 0.70 and r7_wmdist > 0.60
        and r7_yacc >= 0.875 and r7_dacc >= 0.875
        and r7_dd["mean"] > 0.0 and r7_dd["p_sf_two_sided"] < 0.05
        and r7_dx["mean"] > 0.0 and r7_dx["p_sf_two_sided"] < 0.05
        and r7_bacc["balanced_acc"] >= 0.70 and r7_nw["balanced_acc"] <= 0.625
    )

    # C-R8
    r8_ab = sum(int(v["aborts"]) for r in ordered for v in r["r8"].values())
    r8_cos_y = _safe_mean([0.5 * (r["r8"]["C000"]["delay_cos_ret"] + r["r8"]["C100"]["delay_cos_ret"]) for r in ordered])
    r8_cos_ac = _safe_mean([r["r8"]["AC_AC"]["delay_cos_ret"] for r in ordered])
    lams = [0.0, 0.25, 0.50, 0.75, 1.0]
    ckeys = ("C000", "C025", "C050", "C075", "C100")
    dc = [_safe_mean([r["r8"][k]["test_d_diff"] for r in ordered]) for k in ckeys]
    xc = [_safe_mean([r["r8"][k]["delta_px"] for r in ordered]) for k in ckeys]
    r8_rd = float(_spearman_rank(lams, dc)) if all(math.isfinite(v) for v in dc) else float("nan")
    r8_rx = float(_spearman_rank(lams, xc)) if all(math.isfinite(v) for v in xc) else float("nan")
    r8_diag = _paired_stat([r["r8"]["AC_BD"]["test_d_diff"] for r in ordered], [r["r8"]["AC_AC"]["test_d_diff"] for r in ordered])
    r8_bacc = _safe_bacc([r["r8"]["C000"]["delta_px"] for r in ordered], [r["r8"]["C100"]["delta_px"] for r in ordered])
    r8_nw = _safe_bacc([r["r8"]["NoWM_CC"]["delta_px"] for r in ordered], [r["r8"]["NoWM_CD"]["delta_px"] for r in ordered])
    r8_nc = _safe_bacc([r["r8"]["NoComp_CC"]["delta_px"] for r in ordered], [r["r8"]["NoComp_CD"]["delta_px"] for r in ordered])
    cr8_ok = bool(
        complete_n and all_fin and r8_ab == 0
        and all(bool(v["completed"]) for r in ordered for v in r["r8"].values())
        and r8_cos_y >= 0.95 and r8_cos_ac >= 0.90
        and r8_rd >= 0.90 and r8_rx >= 0.90
        and r8_diag["mean"] > 0.0 and r8_diag["p_sf_two_sided"] <= (2.0 / 256.0 + 1e-12)
        and r8_bacc["balanced_acc"] >= 0.70 and r8_nw["balanced_acc"] <= 0.625 and r8_nc["balanced_acc"] <= 0.625
    )

    # C-G8
    g8_ab = sum(int(r["g8"][k]["aborts"]) for r in ordered for k in ("armA_AA", "armA_AB", "armB_AA", "armB_AB")) + sum(
        int(v["aborts"]) for r in ordered for v in r["g8"]["non_interf"].values()
    )
    armA_clr = sum(int(r["g8"]["armA_AA"]["clear_events"] + r["g8"]["armA_AB"]["clear_events"]) for r in ordered)
    armB_aa_in = sum(
        1 for r in ordered
        if len(r["g8"]["armB_AA"]["clear_steps"]) == 1
        and r["g8"]["armB_AA"]["t1_end"] <= r["g8"]["armB_AA"]["clear_steps"][0] < r["g8"]["armB_AA"]["s2_on"]
    )
    armB_ab_in = sum(
        1 for r in ordered
        if len(r["g8"]["armB_AB"]["clear_steps"]) == 1
        and r["g8"]["armB_AB"]["t1_end"] <= r["g8"]["armB_AB"]["clear_steps"][0] < r["g8"]["armB_AB"]["s2_on"]
    )
    ni_clr = {
        nm: sum(1 for r in ordered if int(r["g8"]["non_interf"][nm]["clear_events"]) > 0)
        for nm in ("D180_CC", "D180_CD", "CAC_dist", "CAD_dist")
    }
    ni_par = {
        nm: _nan_max([
            _nan_max([
                float(r["g8"]["non_interf"][nm]["parity_d_diff"]),
                float(r["g8"]["non_interf"][nm]["parity_delta_px"]),
                float(r["g8"]["non_interf"][nm]["parity_cos_ret"]),
            ])
            for r in ordered
        ])
        for nm in ("D180_CC", "D180_CD", "CAC_dist", "CAD_dist")
    }
    g8_b_cosA = _safe_mean([r["g8"]["armB_AA"]["t2_cos_A"] for r in ordered])
    g8_b_d = _paired_stat([r["g8"]["armB_AB"]["t2_d_diff"] for r in ordered], [r["g8"]["armB_AA"]["t2_d_diff"] for r in ordered])
    g8_b_dx = _paired_stat([r["g8"]["armB_AB"]["t2_delta_px"] for r in ordered], [r["g8"]["armB_AA"]["t2_delta_px"] for r in ordered])
    g8_b_bacc = _safe_bacc([r["g8"]["armB_AA"]["t2_delta_px"] for r in ordered], [r["g8"]["armB_AB"]["t2_delta_px"] for r in ordered])
    g8_res_cos = _paired_stat([r["g8"]["armB_AA"]["t2_cos_A"] for r in ordered], [r["g8"]["armA_AA"]["t2_cos_A"] for r in ordered])
    g8_res_d = _paired_stat(
        [r["g8"]["armB_AB"]["t2_d_diff"] - r["g8"]["armB_AA"]["t2_d_diff"] for r in ordered],
        [r["g8"]["armA_AB"]["t2_d_diff"] - r["g8"]["armA_AA"]["t2_d_diff"] for r in ordered],
    )
    cg8_ok = bool(
        complete_n and all_fin and g8_ab == 0
        and armA_clr == 0 and armB_aa_in >= 7 and armB_ab_in >= 7
        and all(v == 0 for v in ni_clr.values())
        and all(math.isfinite(v) and v == 0.0 for v in ni_par.values())
        and g8_b_cosA >= 0.90
        and g8_b_d["mean"] > 0.0 and g8_b_d["p_sf_two_sided"] <= (2.0 / 256.0 + 1e-12)
        and g8_b_dx["mean"] > 0.0 and g8_b_dx["p_sf_two_sided"] < 0.05
        and g8_b_bacc["balanced_acc"] >= 0.70
        and g8_res_cos["mean"] > 0.0 and g8_res_cos["p_sf_two_sided"] <= (2.0 / 256.0 + 1e-12)
        and g8_res_d["mean"] > 0.0 and g8_res_d["p_sf_two_sided"] <= (2.0 / 256.0 + 1e-12)
    )

    gates = {
        "C-R1_fixation": cr1_ok,
        "C-R2_flash": cr2_ok,
        "C-R3_habituation": cr3_ok,
        "C-R4_glo": cr4_ok,
        "C-R5_oglo": cr5_ok,
        "C-R6_fourglo": cr6_ok,
        "C-R7_dms_no_iti": cr7_ok,
        "C-R8_gdms_no_iti": cr8_ok,
        "C-G8_multitrial_continuity": cg8_ok,
    }
    return {
        "n_seeds": len(ordered),
        "all_finite": all_fin,
        "gates": gates,
        "passed": bool(all(gates.values())),
        "endpoints": {
            "C-R1": {"n_incomplete": r1_inc, "mean_active_error": r1_err, "mean_e_rate_hz": r1_rate, "alpha0_parity_passed": r1_par_ok, "alpha0_max_dv_mv": r1_a0_dv, "alpha0_spike_diff": r1_a0_sp, "repeat_err_diff": r1_rep},
            "C-R2": {"n_incomplete": r2_inc, "t20_ms": r2_t20, "spearman_rho": r2_rho, "per_hop_t20": r2_per_hop, "pfc_minus_v1_t20": r2_pfc_v1, "evoked_e_hz": r2_ev},
            "C-R3": {"aborts": r3_ab, "h_drop": r3_hd, "sstd_minus_nostd": r3_abl, "recovery": r3_rec, "non_gating_pfc_n_pos": r3_hd["PFC"]["n_pos"], "non_gating_min_area_n_pos": r3_min_npos},
            "C-R4": {"aborts": r4_ab, "v1_lo": r4_v1_lo, "v1_lo_abl": r4_v1_lo_abl, "pfc_go": r4_pfc_go, "pfc_go_abl": r4_pfc_go_abl, "hxo": r4_hxo, "e_b_sep": r4_eb, "e_a_sep": r4_ea, "e_b_minus_e_a": r4_eb_ea},
            "C-R5": {"aborts": r5_ab, "nostim_ptemp": r5_ns_pt, "ao_minus_ns": r5_ao_ns, "bo_minus_ns": r5_bo_ns, "ao_minus_jitter": r5_ao_jt, "ao_minus_coomit": r5_ao_co, "id_flip_full": r5_id, "id_flip_full_minus_c0": r5_id_c0, "non_gating_ao_minus_aaa_std": r5_aaa, "non_gating_ao_ptemp": r5_ao_pt, "non_gating_aaa_std_ptemp": r5_aaa_pt, "non_gating_ao_minus_aaa_std_ptemp": r5_pt_diff},
            "C-R6": {"aborts": r6_ab, "max_r_50": r6_r50, "t_sel": r6_tsel, "yhat_max_ev_nostim": r6_ns, "expch_lo_v1_ch": r6_lo, "non_gating_expch_lo_sstd_abl": r6_sstd_abl, "rep_go_pfc": r6_rep, "nov_go_pfc": r6_nov, "rep_go_abl": r6_rep_abl, "nov_go_abl": r6_nov_abl},
            "C-R7": {"aborts": r7_ab, "wm_d100": r7_wm100, "wm_dist": r7_wmdist, "y_ortho_acc": r7_yacc, "y_dist_acc": r7_dacc, "d_diff": r7_dd, "delta_px": r7_dx, "st_bacc": r7_bacc, "nowm_bacc": r7_nw},
            "C-R8": {"aborts": r8_ab, "cos_y": r8_cos_y, "cos_ac": r8_cos_ac, "rho_d": r8_rd, "rho_dpx": r8_rx, "psych_d_diff": dc, "psych_delta_px": xc, "diag_ac_bd_minus_ac_ac": r8_diag, "st_bacc": r8_bacc, "nowm_bacc": r8_nw, "nocomp_bacc": r8_nc},
            "C-G8": {"aborts": g8_ab, "armA_clr": armA_clr, "armB_aa_gap_clr_n": armB_aa_in, "armB_ab_gap_clr_n": armB_ab_in, "non_interf_false_clr": ni_clr, "non_interf_max_parity": ni_par, "armB_t2_cos_A": g8_b_cosA, "armB_d_diff": g8_b_d, "armB_delta_px": g8_b_dx, "armB_st_bacc": g8_b_bacc, "rescue_cos_A": g8_res_cos, "rescue_d_sep": g8_res_d},
        },
    }


def _plot_confirm_atlas(receipt: dict[str, Any], out_path: Path) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8.2, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.6))
    gates = receipt["gates"]
    fig.suptitle(
        f"Extra Unified Prospective Confirmation (n=8, [17127..17134]) — {sum(gates.values())}/{len(gates)} Gates",
        fontsize=11.0, fontweight="bold", y=0.98,
    )
    ep = receipt["endpoints"]

    ax = axes[0]
    t20 = ep["C-R2"]["t20_ms"]
    ks = list(t20.keys())
    ax.plot(range(len(ks)), [t20[k] for k in ks], marker="o", color=OI_BLUE, lw=1.8)
    ax.set_xticks(range(len(ks)))
    ax.set_xticklabels(ks, rotation=45, fontsize=7.0)
    ax.set_ylabel("t20 latency (ms)")
    ax.set_title("A. C-R2 Ascending Propagation", fontweight="bold")

    ax = axes[1]
    vals = [ep["C-R4"]["hxo"]["mean"], ep["C-R5"]["ao_minus_ns"]["mean"], ep["C-R5"]["non_gating_ao_minus_aaa_std"]["mean"], ep["C-R6"]["rep_go_pfc"]["mean"], ep["C-R6"]["nov_go_pfc"]["mean"]]
    ax.bar(["R4\nHxO", "R5\nAO-NS", "R5\nAO-AAA*", "R6\nRepGO", "R6\nNovGO"], vals, color=[OI_BLUE, OI_SKY, OI_ORANGE, OI_GREEN, OI_VERMILION], width=0.6)
    ax.axhline(0.0, color="k", lw=0.7)
    ax.set_ylabel("Delta rate (Hz)")
    ax.set_title("B. Oddball & Omission Effects", fontweight="bold")

    ax = axes[2]
    bvals = [ep["C-R7"]["st_bacc"]["balanced_acc"], ep["C-R8"]["st_bacc"]["balanced_acc"], ep["C-G8"]["armB_st_bacc"]["balanced_acc"], ep["C-R7"]["nowm_bacc"]["balanced_acc"]]
    ax.bar(["R7\nnoITI", "R8\nnoITI", "C-G8\nArmB", "R7\nNoWM"], bvals, color=[OI_BLUE, OI_SKY, OI_GREEN, "#999999"], width=0.58)
    ax.axhline(0.70, color=OI_GREEN, ls="--", lw=1.0, label="gate >=0.70")
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("Balanced accuracy (thr=0.0)")
    ax.set_title("C. Oracle-Free WM Accuracy", fontweight="bold")
    ax.legend(fontsize=7.0, frameon=False, loc="upper right")

    fig.tight_layout(rect=[0.0, 0.01, 1.0, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return str(out_path)


def run_extra_unified_prospective_confirm(
    *,
    stage_dir: Path,
    seeds: list[int] | None = None,
    out_json: Path = DEFAULT_CONFIRM_OUT_JSON,
    fig_dir: Path = DEFAULT_CONFIRM_FIG_DIR,
    owner_authorized_single_shot: bool = False,
    max_workers: int = 8,
) -> dict[str, Any]:
    """Fail-closed single-shot prospective confirmation runner for EXTRA_CONF_SEEDS_8."""
    if not owner_authorized_single_shot:
        raise PermissionError(
            "Prospective confirmation on EXTRA_CONF_SEEDS_8=[17127..17134] requires explicit "
            "owner_authorized_single_shot=True."
        )
    out_json = Path(out_json)
    if out_json.exists():
        raise FileExistsError(
            f"Single-shot confirmation receipt already exists at {out_json}; EXTRA_CONF_SEEDS_8 are retired."
        )
    use_seeds = list(EXTRA_CONF_SEEDS_8 if seeds is None else seeds)
    if use_seeds != EXTRA_CONF_SEEDS_8:
        raise ValueError(f"Confirmation seeds must equal exact EXTRA_CONF_SEEDS_8={EXTRA_CONF_SEEDS_8}; got {use_seeds}")
    assert_unified_param_identity()
    actual_sha, sha_ok = _verify_frozen_module_sha()
    if not sha_ok:
        raise RuntimeError(
            f"extra_unified_theta.py SHA-256 mismatch: expected {FROZEN_UNIFIED_MODULE_SHA256}, got {actual_sha}"
        )

    enable_xla_cache()
    t0 = time.perf_counter()
    stage_dir = Path(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)
    rows_jsonl = stage_dir / "confirm_rows.jsonl"
    rows: list[dict[str, Any]] = []
    done_seeds: set[int] = set()
    if rows_jsonl.exists():
        for ln in rows_jsonl.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            obj = json.loads(ln)
            if obj.get("frozen_unified_module_sha256") != actual_sha:
                raise RuntimeError("Cached confirm_rows.jsonl row missing/mismatched frozen_unified_module_sha256")
            sv = int(obj["seed"])
            if sv not in use_seeds:
                raise RuntimeError(f"Cached confirm_rows.jsonl contains unexpected seed {sv}")
            if sv not in done_seeds:
                done_seeds.add(sv)
                rows.append(obj)
    pending = [s for s in use_seeds if s not in done_seeds]
    if pending:
        ctx = multiprocessing.get_context("spawn")
        with rows_jsonl.open("a", encoding="utf-8") as fout:
            with concurrent.futures.ProcessPoolExecutor(max_workers=int(max_workers), mp_context=ctx) as ex:
                fut_map = {ex.submit(_confirm_seed_worker, s): s for s in pending}
                for fut in concurrent.futures.as_completed(fut_map):
                    r = fut.result()
                    r["frozen_unified_module_sha256"] = actual_sha
                    rows.append(r)
                    fout.write(json.dumps(r) + "\n")
                    fout.flush()

    ev = evaluate_confirm_bundle(rows, use_seeds)
    import jax
    import jaxfne

    receipt: dict[str, Any] = {
        "schema_version": "techtree_extra_unified_prospective_confirm_v1",
        "author": "HN",
        "baseline_commit": "01cce506995789f81483ffc64d3804e42032d365",
        "frozen_unified_module_sha256": actual_sha,
        "jaxfne_version": str(jaxfne.__version__),
        "jax_version": str(jax.__version__),
        "platform": "cpu",
        "empirical_omission_data_accessed": False,
        "seeds_retired_upon_execution": list(use_seeds),
        "quiet_clear_steps": QUIET_CLEAR_STEPS_DEFAULT,
        "two_trial_gap_steps": TWO_TRIAL_GAP_STEPS_DEFAULT,
        "elapsed_s": float(time.perf_counter() - t0),
        **ev,
    }
    atlas = _plot_confirm_atlas(receipt, Path(fig_dir) / "extra_unified_confirm_v1_atlas.png")
    receipt["visualization"] = {"atlas": atlas}
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(receipt, indent=2, allow_nan=not receipt["all_finite"]) + "\n", encoding="utf-8")
    return receipt


def main() -> int:
    ap = argparse.ArgumentParser(description="Single-shot prospective confirmation on EXTRA_CONF_SEEDS_8.")
    ap.add_argument("--stage-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_CONFIRM_OUT_JSON)
    ap.add_argument("--fig-dir", type=Path, default=DEFAULT_CONFIRM_FIG_DIR)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--owner-authorized-single-shot", action="store_true")
    args = ap.parse_args()
    receipt = run_extra_unified_prospective_confirm(
        stage_dir=args.stage_dir,
        out_json=args.out_json,
        fig_dir=args.fig_dir,
        owner_authorized_single_shot=bool(args.owner_authorized_single_shot),
        max_workers=int(args.workers),
    )
    return 0 if receipt["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
