"""Tier 2 Mid (5-area V1->V4->TEO->FEF->PFC, N=225) Rung 3: Continuous Non-Reset Long-Term Habituation.

Additive module preserving Lite R1-R8, Mid R1, and Mid R2 verbatim. Reuses frozen ``LiteR3Params``
with ``evoked_window_steps = 8`` ([0, 160) ms) to span the 5-area propagation delay, a tier/size-safe
sSTD stepper cache, explicit authorization guard, receipt-before-plot persistence, single-pool spawn
parallel execution, and 5-area V0-V3 Okabe-Ito figures.
"""
from __future__ import annotations

import concurrent.futures
import json
import math
import multiprocessing
import time
from pathlib import Path
from typing import Any

import numpy as np

from jomission.fixation_boat.env import FixationBoatConfig, FixationBoatEnv, TrialState
from jomission.omission_techtree.adexeph_tfne import (
    N_CHANNELS,
    AdexEphNetwork,
    build_adexeph_network,
    build_jitted_adexeph_stepper,
    validate_techtree_seeds,
    verify_alpha0_bitwise_parity,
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
from jomission.omission_techtree.lite_r3_lthab import (
    FLASH_LABELS,
    FLASH_START_STEPS,
    LiteR3Params,
    _rel_fig_path,
    build_jitted_adexeph_sstd_stepper,
)
from jomission.omission_techtree.mid_r2_flash import MID_AREA_COLORS

MID_R3_DEV_SEEDS_10: list[int] = list(range(15141, 15151))
MID_R3_V2_DEV_SEEDS_10: list[int] = list(range(15161, 15171))
MID_R3_V3_DEV_SEEDS_10: list[int] = list(range(15171, 15181))
MID_R3_PARAMS: LiteR3Params = LiteR3Params(evoked_window_steps=8)
MID_R3_V2_PARAMS: LiteR3Params = LiteR3Params(evoked_window_steps=8, u_dep=2.40)
MID_R3_V3_PARAMS: LiteR3Params = LiteR3Params()  # exact frozen u_dep=1.20, 120 ms window
MID_R3_AREA_LAG_STEPS: dict[str, int] = {"V1": 0, "V4": 0, "TEO": 1, "FEF": 1, "PFC": 2}

_MID_SSTD_STEPPER_CACHE: dict[tuple[Any, ...], tuple[Any, Any]] = {}


def _get_mid_sstd_stepper(
    net: AdexEphNetwork,
    *,
    n_steps: int,
    dt_ms: float,
    alpha: float,
    ext_lambda: float,
    ext_weight_nS: float,
) -> tuple[Any, Any]:
    key = (
        str(net.tier),
        int(net.n_neurons),
        id(net),
        int(n_steps),
        float(dt_ms),
        float(alpha),
        float(ext_lambda),
        float(ext_weight_nS),
    )
    pair = _MID_SSTD_STEPPER_CACHE.get(key)
    if pair is None:
        pair = build_jitted_adexeph_sstd_stepper(
            net,
            n_steps=n_steps,
            dt_ms=dt_ms,
            alpha=alpha,
            ext_lambda=ext_lambda,
            ext_weight_nS=ext_weight_nS,
        )
        _MID_SSTD_STEPPER_CACHE[key] = pair
    return pair


def verify_mid_sstd_wscale1_parity(
    net: AdexEphNetwork,
    *,
    seed: int = 15141,
    dt_ms: float = 0.1,
    n_steps: int = 200,
    alpha: float = 0.02,
    ext_lambda: float = 0.008,
) -> dict[str, Any]:
    """Verify w_scale=ones in sSTD stepper reduces bitwise identically to build_jitted_adexeph_stepper."""
    import jax.numpy as jnp

    i_ext = np.where(net.is_exc, 160.0, 88.0).astype(np.float32)
    i_ext_j = jnp.asarray(i_ext, dtype=jnp.float32)
    ones_j = jnp.ones((int(net.edge_pre.size),), dtype=jnp.float32)

    init_ref, step_ref = build_jitted_adexeph_stepper(
        net, n_steps=n_steps, dt_ms=dt_ms, alpha=alpha, ext_lambda=ext_lambda, ext_weight_nS=0.85
    )
    init_s, step_s = build_jitted_adexeph_sstd_stepper(
        net, n_steps=n_steps, dt_ms=dt_ms, alpha=alpha, ext_lambda=ext_lambda, ext_weight_nS=0.85
    )
    st_ref, sp_ref = step_ref(init_ref(seed), i_ext_j)
    st_s, sp_s = step_s(init_s(seed), i_ext_j, ones_j)

    max_dv = float(np.max(np.abs(np.asarray(st_ref["V_mV"]) - np.asarray(st_s["V_mV"]))))
    sp_diff = int(np.sum(np.asarray(sp_ref) != np.asarray(sp_s)))
    return {
        "seed": int(seed),
        "n_steps": int(n_steps),
        "max_abs_delta_V_mV": max_dv,
        "spike_diff_count": sp_diff,
        "passed": bool(max_dv == 0.0 and sp_diff == 0),
    }


def run_mid_lthab_trial(
    net: AdexEphNetwork,
    *,
    seed: int,
    alpha: float,
    flash_pA: float,
    u_dep: float,
    params: LiteR3Params = MID_R3_PARAMS,
    dt_ms_override: float | None = None,
    record_trace: bool = False,
) -> dict[str, Any]:
    """Run one continuous non-reset 16.0 s ACTIVE 5-area Mid AdexEph trial with causal E->E sSTD."""
    import jax.numpy as jnp

    r1 = params.r1
    dt_ms = float(dt_ms_override if dt_ms_override is not None else r1.dt_ms)
    substeps = int(round((r1.dt_ctrl_s * 1000.0) / dt_ms))
    ext_lam = (r1.bg_rate_hz * 1e-3) * dt_ms
    alpha_filt = math.exp(-r1.dt_ctrl_s / r1.tau_readout_s)
    alpha_fast = math.exp(-r1.dt_ctrl_s / params.tau_fast_s)
    alpha_rec = math.exp(-r1.dt_ctrl_s / params.tau_rec_s)

    cfg = FixationBoatConfig(
        dt_s=r1.dt_ctrl_s,
        beta=0.5,
        bound=10.0,
        acq_radius=1.0,
        iti_ms=r1.iti_ms,
        active_duration_s=params.active_duration_s,
        case="case2",
        start_iti=True,
    )
    env = FixationBoatEnv(cfg)
    obs = env.reset(_start_pos_from_seed(seed, r1.start_radius))
    prev_obs = np.zeros(4, dtype=np.float64)
    prev_state = env.state

    v1_m_masks = [net.pool_mask("V1", "M", exc=True, channel=ch) for ch in range(N_CHANNELS)]
    v1_m_e_all = net.pool_mask("V1", "M", exc=True)
    pfc_d_masks = [net.pool_mask("PFC", "D", exc=True, channel=ch) for ch in range(N_CHANNELS)]
    exc_mask = net.is_exc
    ee_edge_mask = exc_mask[net.edge_pre] & exc_mask[net.edge_post]
    edge_pre = net.edge_pre
    ones_w = np.ones(int(edge_pre.size), dtype=np.float32)
    base_i_ext = np.where(exc_mask, r1.i_bg_e_pA, r1.i_bg_pv_pA).astype(np.float32)

    init_fn, step_fn = _get_mid_sstd_stepper(
        net, n_steps=substeps, dt_ms=dt_ms, alpha=alpha, ext_lambda=ext_lam, ext_weight_nS=r1.bg_weight_nS
    )
    state = init_fn(seed)
    r_filt = np.zeros(N_CHANNELS, dtype=np.float64)
    r_fast = np.zeros(net.n_neurons, dtype=np.float64)
    x_syn = np.ones(net.n_neurons, dtype=np.float64)
    x_min_seen = 1.0
    x_max_seen = 1.0

    max_ctrl_steps = int(round(params.max_total_s / r1.dt_ctrl_s))
    n_active_steps = int(round(params.active_duration_s / r1.dt_ctrl_s))
    area_e_masks = [net.pool_mask(a, exc=True) for a in net.areas]
    area_pv_masks = [net.pool_mask(a, exc=False) for a in net.areas]
    n_e_per_area = np.array([float(np.sum(m)) for m in area_e_masks], dtype=np.float64)
    n_pv_per_area = np.array([float(np.sum(m)) for m in area_pv_masks], dtype=np.float64)
    active_rates_e = np.full((n_active_steps, len(net.areas)), np.nan, dtype=np.float64)
    active_rates_pv = np.full((n_active_steps, len(net.areas)), np.nan, dtype=np.float64)
    active_seen = np.zeros(n_active_steps, dtype=bool)

    flash_windows = [(fs, fs + params.flash_duration_steps) for fs in FLASH_START_STEPS]
    total_spikes = np.zeros(net.n_neurons, dtype=np.float64)
    v_samples: list[np.ndarray] = []
    spike_chunks_10ms: list[np.ndarray] = []
    traj_r: list[float] = []
    traj_x_area: list[list[float]] = []
    flash_on_ms: list[int] = []
    active_r: list[float] = []
    all_finite = True
    completed = False
    n_steps_run = 0

    for step_idx in range(max_ctrl_steps):
        n_steps_run += 1
        cur_state = env.state
        cur_active_step = int(env.active_counter) if cur_state == TrialState.ACTIVE else -1

        obs_ch = np.array([obs[0], obs[2], obs[1], obs[3]], dtype=np.float64)
        ex = float(obs_ch[0] - obs_ch[1])
        ey = float(obs_ch[2] - obs_ch[3])
        prev_ex = float(prev_obs[0] - prev_obs[1])
        prev_ey = float(prev_obs[2] - prev_obs[3])
        if cur_state == TrialState.ITI or prev_state == TrialState.ITI:
            dex = 0.0
            dey = 0.0
        else:
            dex = float(np.clip((ex - prev_ex) / r1.dt_ctrl_s, -r1.d_obs_clip, r1.d_obs_clip))
            dey = float(np.clip((ey - prev_ey) / r1.dt_ctrl_s, -r1.d_obs_clip, r1.d_obs_clip))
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

        is_flash = False
        if cur_state == TrialState.ACTIVE:
            for fs, fe in flash_windows:
                if fs <= cur_active_step < fe:
                    is_flash = True
                    if cur_active_step == fs:
                        flash_on_ms.append(step_idx * 20)
                    break
        if is_flash and flash_pA != 0.0:
            if u_dep != 0.0:
                i_ext[v1_m_e_all] += x_syn[v1_m_e_all].astype(np.float32) * np.float32(flash_pA)
            else:
                i_ext[v1_m_e_all] += np.float32(flash_pA)

        if u_dep != 0.0:
            w_scale = np.where(ee_edge_mask, 0.5 + 0.5 * x_syn[edge_pre], 1.0).astype(np.float32)
        else:
            w_scale = ones_w

        state, sp_j = step_fn(state, jnp.asarray(i_ext, dtype=jnp.float32), jnp.asarray(w_scale, dtype=jnp.float32))
        sp = np.asarray(sp_j, dtype=np.float64)
        v_end = np.asarray(state["V_mV"], dtype=np.float64)
        if not (np.all(np.isfinite(sp)) and np.all(np.isfinite(v_end)) and np.all(np.isfinite(x_syn))):
            all_finite = False
        sp_counts = np.sum(sp, axis=0)
        total_spikes += sp_counts
        v_samples.append(v_end)

        r_inst = sp_counts / r1.dt_ctrl_s
        r_fast = alpha_fast * r_fast + (1.0 - alpha_fast) * r_inst
        if u_dep != 0.0:
            x_syn = np.clip(
                1.0 - (1.0 - x_syn) * alpha_rec - float(u_dep) * x_syn * r1.dt_ctrl_s * np.maximum(0.0, r_fast - params.r_set_hz),
                params.x_min,
                1.0,
            )
            x_min_seen = min(x_min_seen, float(np.min(x_syn[exc_mask])))
            x_max_seen = max(x_max_seen, float(np.max(x_syn[exc_mask])))

        if cur_state == TrialState.ACTIVE and 0 <= cur_active_step < n_active_steps:
            active_seen[cur_active_step] = True
            for ai in range(len(net.areas)):
                active_rates_e[cur_active_step, ai] = float(np.sum(sp_counts[area_e_masks[ai]])) / (n_e_per_area[ai] * r1.dt_ctrl_s)
                active_rates_pv[cur_active_step, ai] = float(np.sum(sp_counts[area_pv_masks[ai]])) / (n_pv_per_area[ai] * r1.dt_ctrl_s)

        if record_trace:
            sp_10 = np.sum(sp.reshape(2, substeps // 2, net.n_neurons), axis=1)
            spike_chunks_10ms.append(sp_10)
            traj_x_area.append([float(np.mean(x_syn[m])) for m in area_e_masks])

        r_pfc = np.array([float(np.sum(sp[:, pfc_d_masks[ch]])) / (3.0 * r1.dt_ctrl_s) for ch in range(N_CHANNELS)])
        r_filt = alpha_filt * r_filt + (1.0 - alpha_filt) * r_pfc
        if cur_state == TrialState.ITI:
            act = np.zeros(2, dtype=np.float64)
        else:
            act = -r1.motor_gain * np.array([r_filt[0] - r_filt[1], r_filt[2] - r_filt[3]], dtype=np.float64)

        obs, info = env.step(act)
        if record_trace:
            traj_r.append(float(info["r"]))
        if info["state"] == TrialState.ACTIVE:
            active_r.append(float(info["r"]))
        if info["event"] == "COMPLETED":
            completed = True
            break

    dur_s = n_steps_run * r1.dt_ctrl_s
    cell_rates = total_spikes / max(1e-9, dur_s)
    area_rates: dict[str, dict[str, float]] = {
        a: {
            "E": float(np.mean(cell_rates[net.pool_mask(a, exc=True)])),
            "PV": float(np.mean(cell_rates[net.pool_mask(a, exc=False)])),
        }
        for a in net.areas
    }
    v_mat = np.stack(v_samples, axis=0)
    mean_active_err = float(np.mean(active_r)) if active_r else float(math.hypot(float(env.p[0]), float(env.p[1])))
    res: dict[str, Any] = {
        "seed": int(seed),
        "alpha": float(alpha),
        "flash_pA": float(flash_pA),
        "u_dep": float(u_dep),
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
        "all_finite": bool(all_finite),
        "_active_rates_e": active_rates_e,
        "_active_rates_pv": active_rates_pv,
    }
    if record_trace:
        res["_trace"] = {
            "spikes_10ms": np.concatenate(spike_chunks_10ms, axis=0),
            "traj_r": np.asarray(traj_r, dtype=np.float64),
            "traj_x_area": np.asarray(traj_x_area, dtype=np.float64),
            "flash_on_ms": flash_on_ms,
        }
    return res


def _paired_mid_hab_metrics(
    net: AdexEphNetwork,
    flash_rows: list[dict[str, Any]],
    base_rows: list[dict[str, Any]],
    params: LiteR3Params,
    *,
    area_lag_steps: dict[str, int] | None = None,
) -> dict[str, Any]:
    areas = list(net.areas)
    out_areas: dict[str, Any] = {}
    hdrop_arrs: dict[str, np.ndarray] = {}
    rec_arrs: dict[str, np.ndarray] = {}
    f1_arrs: dict[str, np.ndarray] = {}

    for ai, a in enumerate(areas):
        lag = int(area_lag_steps.get(a, 0)) if area_lag_steps is not None else 0
        pre_vals = []
        fk_vals: dict[str, list[float]] = {lbl: [] for lbl in FLASH_LABELS}
        for rf, rb in zip(flash_rows, base_rows):
            dr = rf["_active_rates_e"][:, ai] - rb["_active_rates_e"][:, ai]
            pre_vals.append(float(np.mean(dr[FLASH_START_STEPS[0] - params.pre_f1_steps : FLASH_START_STEPS[0]])))
            for lbl, fs in zip(FLASH_LABELS, FLASH_START_STEPS):
                fk_vals[lbl].append(float(np.mean(dr[fs + lag : fs + lag + params.evoked_window_steps])))
        fk_arrs = {lbl: np.asarray(fk_vals[lbl], dtype=np.float64) for lbl in FLASH_LABELS}
        f56 = 0.5 * (fk_arrs["F5"] + fk_arrs["F6"])
        h_drop = fk_arrs["F1"] - f56
        rec = fk_arrs["F_rec"] - f56
        hdrop_arrs[a] = h_drop
        rec_arrs[a] = rec
        f1_arrs[a] = fk_arrs["F1"]
        mean_hd = float(np.mean(h_drop))
        mean_rec = float(np.mean(rec))
        out_areas[a] = {
            "pref1_max_abs_hz": float(np.max(np.abs(pre_vals))),
            "flashes_evoked_e_hz": {lbl: _summary_stats(fk_arrs[lbl]) for lbl in FLASH_LABELS},
            "h_drop_hz": _summary_stats(h_drop),
            "h_drop_n_pos": int(np.sum(h_drop > 0.0)),
            "h_drop_p_sf": _exact_sign_flip_p(h_drop),
            "f1_n_pos": int(np.sum(fk_arrs["F1"] > 0.0)),
            "f1_p_sf": _exact_sign_flip_p(fk_arrs["F1"]),
            "rec_hz": _summary_stats(rec),
            "rec_n_pos": int(np.sum(rec > 0.0)),
            "rec_p_sf": _exact_sign_flip_p(rec),
            "recovery_fraction": float(mean_rec / mean_hd) if abs(mean_hd) > 1e-9 else None,
        }

    return {"areas": out_areas, "_h_drop": hdrop_arrs, "_rec": rec_arrs, "_f1": f1_arrs}


def _worker_run_seed_bundle(args: tuple[str, int, LiteR3Params]) -> dict[str, Any]:
    kind, seed, params = args
    net = build_adexeph_network("mid")
    r1 = params.r1
    if kind == "main":
        return {
            "kind": "main",
            "seed": seed,
            "hab": run_mid_lthab_trial(net, seed=seed, alpha=r1.alpha_eph, flash_pA=params.flash_pA, u_dep=params.u_dep, params=params),
            "nf_hab": run_mid_lthab_trial(net, seed=seed, alpha=r1.alpha_eph, flash_pA=0.0, u_dep=params.u_dep, params=params),
            "c0": run_mid_lthab_trial(net, seed=seed, alpha=r1.alpha_eph, flash_pA=params.flash_pA, u_dep=0.0, params=params),
            "nf_c0": run_mid_lthab_trial(net, seed=seed, alpha=r1.alpha_eph, flash_pA=0.0, u_dep=0.0, params=params),
            "hab0": run_mid_lthab_trial(net, seed=seed, alpha=0.0, flash_pA=params.flash_pA, u_dep=params.u_dep, params=params),
            "nf0": run_mid_lthab_trial(net, seed=seed, alpha=0.0, flash_pA=0.0, u_dep=params.u_dep, params=params),
        }
    return {
        "kind": "dt005",
        "seed": seed,
        "hab": run_mid_lthab_trial(net, seed=seed, alpha=r1.alpha_eph, flash_pA=params.flash_pA, u_dep=params.u_dep, params=params, dt_ms_override=0.05),
        "nf_hab": run_mid_lthab_trial(net, seed=seed, alpha=r1.alpha_eph, flash_pA=0.0, u_dep=params.u_dep, params=params, dt_ms_override=0.05),
    }


def generate_mid_r3_v0_to_v3_figures(
    net: AdexEphNetwork,
    spont_v1: dict[str, Any],
    trial_v2: dict[str, Any],
    hab_m: dict[str, Any],
    c0_m: dict[str, Any],
    receipt: dict[str, Any],
    fig_dir: Path,
    *,
    fig_prefix: str = "mid_r3",
    u_dep_label: float = 1.20,
    evoked_ylabel: str = "Evoked Δr [0,160) ms (Hz, n=10)",
) -> dict[str, str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}
    areas = list(net.areas)
    n_areas = len(areas)
    boundaries = [45 * i for i in range(1, n_areas)]
    yticks = [45 * i + 22 for i in range(n_areas)]
    seed0 = int(receipt["seeds"][0])
    a_cols = {a: MID_AREA_COLORS.get(a, OI_BLUE) for a in areas}

    # V0: 5-area schematic + sSTD annotation + ephaptic kernel
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.0), dpi=250)
    plt.subplots_adjust(wspace=0.26, left=0.05, right=0.97, top=0.83, bottom=0.18)
    ax = axes[0]
    area_x = [1.45 * i for i in range(n_areas)]
    layer_y = {"S": 2.0, "M": 1.0, "D": 0.0}
    for xi, area in zip(area_x, areas):
        for lname, ly in layer_y.items():
            ec = OI_ORANGE if (area == "V1" and lname == "M") else OI_BLUE
            fc = "#FFF4E0" if (area == "V1" and lname == "M") else "#E8F1F8"
            ax.add_patch(plt.Rectangle((xi - 0.39, ly - 0.28), 0.78, 0.56, facecolor=fc, edgecolor=ec, lw=1.3 if ec == OI_ORANGE else 1.1))
            lbl = f"{area}({lname})\n12E+3PV" + ("\n+flash" if (area == "V1" and lname == "M") else "")
            ax.text(xi, ly, lbl, ha="center", va="center", fontsize=6.2, fontweight="bold")
        ax.annotate("", xy=(xi, 1.72), xytext=(xi, 1.28), arrowprops={"arrowstyle": "->", "color": OI_GREEN, "lw": 1.3})
        ax.annotate("", xy=(xi + 0.39, 0.0), xytext=(xi + 0.39, 2.0), arrowprops={"arrowstyle": "->", "color": OI_SKY, "lw": 0.9, "connectionstyle": "arc3,rad=-0.32"})
    for xi in area_x[:-1]:
        ax.annotate("", xy=(xi + 1.06, 1.0), xytext=(xi + 0.39, 2.0), arrowprops={"arrowstyle": "->", "color": OI_BLUE, "lw": 1.5})
        ax.annotate("", xy=(xi + 0.39, 0.0), xytext=(xi + 1.06, 0.0), arrowprops={"arrowstyle": "->", "color": OI_VERMILION, "lw": 1.3, "ls": "--"})
    ax.text(0.5 * area_x[-1], -0.54, f"Causal sSTD (flash + 50% E→E): τ_fast=0.10 s, τ_rec=4.5 s, u_dep={u_dep_label:.2f}/(Hz·s), r_set=14 Hz, x_min=0.45", ha="center", va="center", fontsize=6.5, color="#333333")
    ax.set_xlim(-0.6, area_x[-1] + 0.6)
    ax.set_ylim(-0.72, 2.55)
    ax.axis("off")
    ax.set_title(f"A. Mid R3 frozen 5-area AdexEph + E→E sSTD (N={net.n_neurons})", fontsize=9.8, fontweight="bold")

    ax = axes[1]
    pos = net.positions_um
    ax.scatter(pos[net.is_exc, 0] / 1000.0, pos[net.is_exc, 2], color=OI_BLUE, s=22, alpha=0.85, label=f"E ({int(np.sum(net.is_exc))})")
    ax.scatter(pos[~net.is_exc, 0] / 1000.0, pos[~net.is_exc, 2], color=OI_VERMILION, s=22, alpha=0.85, label=f"PV ({int(np.sum(~net.is_exc))})")
    ax.invert_yaxis()
    ax.set_xlabel("Cortical axis x (mm, 5 mm inter-area spacing)", fontsize=9)
    ax.set_ylabel("Laminar depth z (µm)", fontsize=9)
    ax.set_title(f"B. Ephaptic kernel (0 cross-area / {len(net.eph_kernel['src'])} pairs)", fontsize=9.8, fontweight="bold")
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    p0 = fig_dir / f"{fig_prefix}_v0_schematic.png"
    fig.savefig(p0, dpi=250)
    plt.close(fig)
    paths["V0"] = _rel_fig_path(p0)

    # V1: 1 s spontaneous raster
    fig, ax = plt.subplots(figsize=(9.8, 4.4), dpi=250)
    t_idx, n_idx = np.nonzero(spont_v1["spikes"])
    ax.scatter(t_idx * 0.1, n_idx, s=1.4, c=np.where(net.is_exc[n_idx], OI_BLUE, OI_VERMILION), alpha=0.75, linewidths=0)
    for b in boundaries:
        ax.axhline(b - 0.5, color="#333333", lw=0.75, ls="--")
    ax.set_yticks(yticks)
    ax.set_yticklabels(areas, fontsize=9, fontweight="bold")
    ax.set_xlabel("Time (ms, dt=0.1 ms)", fontsize=9)
    ax.set_ylabel("Neuron index (blue=E, vermilion=PV)", fontsize=9)
    ax.set_title(f"Mid R3 V1. Spontaneous 1.0 s AdexEph TFNE raster (α=0.02, seed={seed0})", fontsize=10.5, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    p1 = fig_dir / f"{fig_prefix}_v1_spont_raster.png"
    fig.savefig(p1, dpi=250, bbox_inches="tight")
    plt.close(fig)
    paths["V1"] = _rel_fig_path(p1)

    # V2: Continuous 16 s HabFull raster + sSTD trajectory + unbroken fixation hold
    tr = trial_v2["_trace"]
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.2), dpi=250)
    plt.subplots_adjust(wspace=0.29, left=0.05, right=0.98, top=0.79, bottom=0.18)
    fon_s = [t / 1000.0 for t in tr["flash_on_ms"]]

    ax = axes[0]
    for fs in fon_s:
        ax.axvspan(fs, fs + 0.1, color=OI_ORANGE, alpha=0.28)
    tb, n_id = np.nonzero(tr["spikes_10ms"])
    ax.scatter(tb * 0.01, n_id, s=0.8, c=np.where(net.is_exc[n_id], OI_BLUE, OI_VERMILION), alpha=0.65, linewidths=0)
    for b in boundaries:
        ax.axhline(b - 0.5, color="#333333", lw=0.7, ls="--")
    ax.set_yticks(yticks)
    ax.set_yticklabels(areas, fontsize=8.5, fontweight="bold")
    ax.set_xlabel("Trial time (s)", fontsize=9)
    ax.set_title(f"A. Mid R3 16 s HabFull raster (seed={seed0})", fontsize=9.8, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax = axes[1]
    tt = np.arange(len(tr["traj_r"])) * 0.02
    x_mat = tr["traj_x_area"]
    for fs in fon_s:
        ax.axvspan(fs, fs + 0.1, color=OI_ORANGE, alpha=0.20)
    for ai, a in enumerate(areas):
        ax.plot(tt, x_mat[:, ai], color=a_cols[a], lw=1.5, label=a)
    ax.set_ylim(0.40, 1.05)
    ax.set_xlabel("Trial time (s)", fontsize=9)
    ax.set_ylabel("Mean E→E vesicle resource x", fontsize=9)
    ax.set_title("B. Presynaptic sSTD depletion & recovery", fontsize=9.8, fontweight="bold", pad=22)
    ax.legend(frameon=False, fontsize=7.0, loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax = axes[2]
    for fs in fon_s:
        ax.axvspan(fs, fs + 0.1, color=OI_ORANGE, alpha=0.20)
    ax.plot(tt, tr["traj_r"], color=OI_BLUE, lw=1.6, label="Radius |p|")
    ax.axhline(1.0, color=OI_GREEN, lw=1.1, ls="--", label="Acq r=1")
    ax.set_xlabel("Trial time (s)", fontsize=9)
    ax.set_ylabel("Distance from origin |p|", fontsize=9)
    ax.set_title("C. Unbroken 16 s fixation hold", fontsize=9.8, fontweight="bold")
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    p2 = fig_dir / f"{fig_prefix}_v2_closed_loop.png"
    fig.savefig(p2, dpi=250)
    plt.close(fig)
    paths["V2"] = _rel_fig_path(p2)

    # V3: 10-seed habituation train + falsifier separation + spontaneous recovery
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.4), dpi=250)
    plt.subplots_adjust(wspace=0.30, left=0.06, right=0.98, top=0.71, bottom=0.17)
    x_f = np.arange(len(FLASH_LABELS))
    xa = np.arange(n_areas)

    ax = axes[0]
    for a in areas:
        ym = [hab_m["areas"][a]["flashes_evoked_e_hz"][lbl]["mean"] for lbl in FLASH_LABELS]
        yc = [c0_m["areas"][a]["flashes_evoked_e_hz"][lbl]["mean"] for lbl in FLASH_LABELS]
        ax.plot(x_f, ym, marker="o", ms=4.0, color=a_cols[a], lw=1.6, label=f"{a} Hab")
        ax.plot(x_f, yc, marker="s", ms=2.8, color=a_cols[a], lw=1.0, ls="--", alpha=0.55)
    ax.axvline(5.5, color="#666666", lw=0.8, ls=":")
    ax.set_xticks(x_f)
    ax.set_xticklabels(FLASH_LABELS, fontsize=8)
    ax.set_ylabel(evoked_ylabel, fontsize=8.5)
    ax.set_title("A. Train habituation & recovery (dashed=C0)", fontsize=9.6, fontweight="bold", pad=26)
    ax.legend(frameon=False, fontsize=6.8, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax = axes[1]
    hm = [hab_m["areas"][a]["h_drop_hz"]["mean"] for a in areas]
    hlo = [hm[i] - hab_m["areas"][a]["h_drop_hz"]["ci95_low"] for i, a in enumerate(areas)]
    hhi = [hab_m["areas"][a]["h_drop_hz"]["ci95_high"] - hm[i] for i, a in enumerate(areas)]
    cm = [c0_m["areas"][a]["h_drop_hz"]["mean"] for a in areas]
    clo = [cm[i] - c0_m["areas"][a]["h_drop_hz"]["ci95_low"] for i, a in enumerate(areas)]
    chi = [c0_m["areas"][a]["h_drop_hz"]["ci95_high"] - cm[i] for i, a in enumerate(areas)]
    ax.bar(xa - 0.18, hm, width=0.34, yerr=[hlo, hhi], capsize=2.3, color=OI_BLUE, label="HabFull")
    ax.bar(xa + 0.18, cm, width=0.34, yerr=[clo, chi], capsize=2.3, color=OI_SKY, label="C0_FastOnly")
    ax.axhline(2.0, color="#333333", lw=0.9, ls="--", label="Gate (>2.0 Hz)")
    ax.set_xticks(xa)
    ax.set_xticklabels(areas, fontsize=8.5, fontweight="bold")
    ax.set_ylabel("H_drop = F1 - ½(F5+F6) (Hz, 95% t₉ CI)", fontsize=8.5)
    ax.set_title("B. Falsifier separation (n=10)", fontsize=9.6, fontweight="bold", pad=26)
    ax.legend(frameon=False, fontsize=7.0, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax = axes[2]
    rm = [hab_m["areas"][a]["rec_hz"]["mean"] for a in areas]
    rlo = [rm[i] - hab_m["areas"][a]["rec_hz"]["ci95_low"] for i, a in enumerate(areas)]
    rhi = [hab_m["areas"][a]["rec_hz"]["ci95_high"] - rm[i] for i, a in enumerate(areas)]
    ax.bar(xa, rm, width=0.52, yerr=[rlo, rhi], capsize=2.5, color=[a_cols[a] for a in areas])
    ax.axhline(1.0, color="#333333", lw=0.9, ls="--", label="Gate (>1.0 Hz)")
    ax.set_xticks(xa)
    ax.set_xticklabels(areas, fontsize=8.5, fontweight="bold")
    ax.set_ylabel("Rec = F_rec - ½(F5+F6) (Hz, 95% t₉ CI)", fontsize=8.5)
    ax.set_title("C. Spontaneous recovery (5.3 s)", fontsize=9.6, fontweight="bold", pad=26)
    ax.legend(frameon=False, fontsize=7.2, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    p3 = fig_dir / f"{fig_prefix}_v3_atlas.png"
    fig.savefig(p3, dpi=250)
    plt.close(fig)
    paths["V3"] = _rel_fig_path(p3)

    return paths


def run_mid_r3_qualification(
    *,
    seeds: list[int] | None = None,
    params: LiteR3Params = MID_R3_PARAMS,
    fig_dir: Path | None = None,
    out_json: Path | None = None,
    owner_authorized_mid_r3: bool = False,
    max_workers: int = 2,
    fig_prefix: str = "mid_r3",
    schema_version: str = "v1",
    parent_commit: str = "82d52c02",
    area_lag_steps: dict[str, int] | None = None,
) -> dict[str, Any]:
    import jax
    import jaxfne

    if not owner_authorized_mid_r3:
        raise PermissionError("Mid R3 qualification requires owner_authorized_mid_r3=True")

    t0 = time.perf_counter()
    valid_seeds = validate_techtree_seeds(
        list(seeds) if seeds is not None else list(MID_R3_DEV_SEEDS_10), tier="mid"
    )
    net = build_adexeph_network("mid")
    r1 = params.r1
    areas = list(net.areas)

    g1_parity = verify_alpha0_bitwise_parity(net, seed=valid_seeds[0], dt_ms=r1.dt_ms, n_steps=200)
    g1_w1 = verify_mid_sstd_wscale1_parity(net, seed=valid_seeds[0], dt_ms=r1.dt_ms, n_steps=200)
    spont_v1 = run_spontaneous_1s(net, seed=valid_seeds[0], alpha=r1.alpha_eph, params=r1)

    dt005_seeds = valid_seeds[:3]
    tasks = [("main", sv, params) for sv in valid_seeds] + [("dt005", sv, params) for sv in dt005_seeds]
    if max_workers > 1:
        ctx = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(max_workers=int(max_workers), mp_context=ctx) as ex:
            results = list(ex.map(_worker_run_seed_bundle, tasks))
    else:
        results = [_worker_run_seed_bundle(t) for t in tasks]

    main_res = [r for r in results if r["kind"] == "main"]
    dt005_res = [r for r in results if r["kind"] == "dt005"]

    rows_hab = [r["hab"] for r in main_res]
    rows_nf_hab = [r["nf_hab"] for r in main_res]
    rows_c0 = [r["c0"] for r in main_res]
    rows_nf_c0 = [r["nf_c0"] for r in main_res]
    rows_hab0 = [r["hab0"] for r in main_res]
    rows_nf0 = [r["nf0"] for r in main_res]
    dt005_hab_list = [r["hab"] for r in dt005_res]
    dt005_nf_list = [r["nf_hab"] for r in dt005_res]

    def _pack_arm(rows: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "n_completed": int(sum(1 for r in rows if r["completed"])),
            "success_rate": float(sum(1 for r in rows if r["completed"]) / len(rows)),
            "n_psth_complete": int(sum(1 for r in rows if r["psth_complete"])),
            "active_err": _summary_stats([r["mean_active_error"] for r in rows]),
            "final_radius": _summary_stats([r["final_radius"] for r in rows]),
            "min_x_syn": float(min(r["min_x_syn"] for r in rows)),
            "max_x_syn": float(max(r["max_x_syn"] for r in rows)),
            "all_finite": bool(all(r["all_finite"] for r in rows)),
        }

    def _strip(r: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in r.items() if not k.startswith("_")}

    def _clean_m(m: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in m.items() if not k.startswith("_")}

    hab_m = _paired_mid_hab_metrics(net, rows_hab, rows_nf_hab, params, area_lag_steps=area_lag_steps)
    c0_m = _paired_mid_hab_metrics(net, rows_c0, rows_nf_c0, params, area_lag_steps=area_lag_steps)
    a000_m = _paired_mid_hab_metrics(net, rows_hab0, rows_nf0, params, area_lag_steps=area_lag_steps)

    all_groups = (rows_hab, rows_nf_hab, rows_c0, rows_nf_c0, rows_hab0, rows_nf0)
    all_psth_ok = all(r["psth_complete"] for grp in all_groups for r in grp)
    total_aborts = int(sum(r["n_aborted"] for grp in all_groups for r in grp))
    pre_hab = max(hab_m["areas"][a]["pref1_max_abs_hz"] for a in areas)
    pre_c0 = max(c0_m["areas"][a]["pref1_max_abs_hz"] for a in areas)
    pre_a0 = max(a000_m["areas"][a]["pref1_max_abs_hz"] for a in areas)
    g1_ok = bool(
        g1_parity["passed"]
        and g1_w1["passed"]
        and all_psth_ok
        and total_aborts == 0
        and pre_hab == 0.0
        and pre_c0 == 0.0
        and pre_a0 == 0.0
    )

    area_rates_hab = {
        a: {
            "E": _summary_stats([r["area_rates_hz"][a]["E"] for r in rows_hab]),
            "PV": _summary_stats([r["area_rates_hz"][a]["PV"] for r in rows_hab]),
        }
        for a in areas
    }
    max_cell_hab = float(max(r["max_cell_rate_hz"] for r in rows_hab))
    x_bounds_ok = all(params.x_min <= r["min_x_syn"] and r["max_x_syn"] <= 1.0 for grp in all_groups for r in grp)
    all_finite_all = bool(spont_v1["all_finite"] and all(r["all_finite"] for grp in all_groups for r in grp))
    stationarity_e: dict[str, Any] = {}
    stationarity_pv: dict[str, Any] = {}
    for ai, a in enumerate(areas):
        de = [
            float(np.mean(r["_active_rates_e"][params.late_base_start_step : params.late_base_end_step, ai])
                  - np.mean(r["_active_rates_e"][params.early_base_start_step : params.early_base_end_step, ai]))
            for r in rows_nf_hab
        ]
        dpv = [
            float(np.mean(r["_active_rates_pv"][params.late_base_start_step : params.late_base_end_step, ai])
                  - np.mean(r["_active_rates_pv"][params.early_base_start_step : params.early_base_end_step, ai]))
            for r in rows_nf_hab
        ]
        stationarity_e[a] = _summary_stats(de)
        stationarity_pv[a] = _summary_stats(dpv)
    stat_ok = all(abs(stationarity_e[a]["mean"]) < 1.5 for a in areas)
    g2_ok = bool(
        all_finite_all
        and x_bounds_ok
        and max_cell_hab < 80.0
        and all(1.0 <= area_rates_hab[a]["E"]["mean"] <= 25.0 for a in areas)
        and all(2.0 <= area_rates_hab[a]["PV"]["mean"] <= 50.0 for a in areas)
        and stat_ok
    )

    err_hab = np.array([r["mean_active_error"] for r in rows_hab], dtype=np.float64)
    err_nf_hab = np.array([r["mean_active_error"] for r in rows_nf_hab], dtype=np.float64)
    succ_hab = float(sum(1 for r in rows_hab if r["completed"]) / len(rows_hab))
    g3_ok = bool(succ_hab >= 0.90 and float(np.mean(err_hab)) < 0.50)

    g4a_ok = all(
        hab_m["areas"][a]["flashes_evoked_e_hz"]["F1"]["mean"] > 5.0
        and hab_m["areas"][a]["h_drop_hz"]["mean"] > 2.0
        and hab_m["areas"][a]["h_drop_n_pos"] >= 9
        and hab_m["areas"][a]["h_drop_p_sf"] < 0.05
        for a in areas
    )
    falsifier: dict[str, Any] = {}
    for a in areas:
        d = hab_m["_h_drop"][a] - c0_m["_h_drop"][a]
        falsifier[a] = {"diff_hz": _summary_stats(d), "n_pos": int(np.sum(d > 0.0)), "p_sf": _exact_sign_flip_p(d)}
    g4b_ok = all(falsifier[a]["diff_hz"]["mean"] > 1.5 and falsifier[a]["p_sf"] < 0.05 for a in areas)
    g4c_ok = all(hab_m["areas"][a]["rec_hz"]["mean"] > 1.0 and hab_m["areas"][a]["rec_p_sf"] < 0.05 for a in areas)
    g4_ok = bool(g4a_ok and g4b_ok and g4c_ok)

    eph_ablation: dict[str, Any] = {"areas": {}, "active_err": {}}
    for a in areas:
        d_hd = hab_m["_h_drop"][a] - a000_m["_h_drop"][a]
        d_rec = hab_m["_rec"][a] - a000_m["_rec"][a]
        d_f1 = hab_m["_f1"][a] - a000_m["_f1"][a]
        eph_ablation["areas"][a] = {
            "h_drop_diff_hz": _summary_stats(d_hd),
            "h_drop_p_sf": _exact_sign_flip_p(d_hd),
            "rec_diff_hz": _summary_stats(d_rec),
            "rec_p_sf": _exact_sign_flip_p(d_rec),
            "f1_diff_hz": _summary_stats(d_f1),
            "f1_p_sf": _exact_sign_flip_p(d_f1),
        }
    err_hab0 = np.array([r["mean_active_error"] for r in rows_hab0], dtype=np.float64)
    eph_ablation["active_err"] = {"diff": _summary_stats(err_hab - err_hab0), "p_sf": _exact_sign_flip_p(err_hab - err_hab0)}

    dt005_m = _paired_mid_hab_metrics(net, dt005_hab_list, dt005_nf_list, params, area_lag_steps=area_lag_steps)
    dt005_hd = {a: float(dt005_m["areas"][a]["h_drop_hz"]["mean"]) for a in areas}
    dt005_rec = {a: float(dt005_m["areas"][a]["rec_hz"]["mean"]) for a in areas}

    rep2 = run_mid_lthab_trial(
        net, seed=valid_seeds[0], alpha=r1.alpha_eph, flash_pA=params.flash_pA, u_dep=params.u_dep, params=params,
    )
    rep1 = rows_hab[0]
    rel_diffs = {
        k: float(abs(rep1[k] - rep2[k]) / max(abs(rep1[k]), abs(rep2[k]), 1e-12))
        for k in ("mean_active_error", "mean_e_rate_hz", "mean_pv_rate_hz", "v_pairwise_corr", "min_x_syn")
    }
    max_rel_diff = max(rel_diffs.values())
    g5_ok = bool(
        all(r["all_finite"] and r["completed"] and r["max_cell_rate_hz"] < 80.0 for r in dt005_hab_list)
        and all(r["all_finite"] and r["completed"] for r in dt005_nf_list)
        and all(math.isfinite(dt005_hd[a]) and dt005_hd[a] > 0.0 and math.isfinite(dt005_rec[a]) and dt005_rec[a] > 0.0 for a in areas)
        and max_rel_diff <= 0.01
    )

    receipt: dict[str, Any] = {
        "schema": f"techtree_mid_r3_lthab_{schema_version}",
        "tier": "mid",
        "rung": "R3_longterm_habituation",
        "mechanism": "presynaptic_EE_sSTD",
        "parent_commit": parent_commit,
        "areas": areas,
        "n_neurons": int(net.n_neurons),
        "eph_kernel_pairs": int(len(net.eph_kernel["src"])),
        "eph_cross_area_edges": int(net.eph_cross_area_edges),
        "jaxfne_version": str(getattr(jaxfne, "__version__", "unknown")),
        "jax_version": str(getattr(jax, "__version__", "unknown")),
        "platform": str(jax.default_backend()),
        "empirical_omission_data_accessed": False,
        "seeds": valid_seeds,
        "params": {
            "r1": r1.__dict__,
            "active_duration_s": params.active_duration_s,
            "max_total_s": params.max_total_s,
            "flash_pA": params.flash_pA,
            "flash_duration_steps": params.flash_duration_steps,
            "evoked_window_steps": params.evoked_window_steps,
            "area_lag_steps": dict(area_lag_steps) if area_lag_steps is not None else {a: 0 for a in areas},
            "flash_start_steps": list(FLASH_START_STEPS),
            "tau_fast_s": params.tau_fast_s,
            "tau_rec_s": params.tau_rec_s,
            "u_dep": params.u_dep,
            "r_set_hz": params.r_set_hz,
            "x_min": params.x_min,
        },
        "alpha0_parity_g1": g1_parity,
        "wscale1_parity_g1": g1_w1,
        "pref1_leakage_g1": {
            "all_psth_complete": bool(all_psth_ok),
            "total_aborts": total_aborts,
            "hab_minus_no_max_abs_hz": float(pre_hab),
            "c0_minus_no_max_abs_hz": float(pre_c0),
            "alpha0_minus_no_max_abs_hz": float(pre_a0),
        },
        "spontaneous_1s_seed0": {
            "seed": int(valid_seeds[0]),
            "area_rates_hz": spont_v1["area_rates_hz"],
            "max_cell_rate_hz": spont_v1["max_cell_rate_hz"],
            "v_pairwise_corr": spont_v1["V_mV_corr"],
            "all_finite": spont_v1["all_finite"],
        },
        "arms": {
            "hab_full": _pack_arm(rows_hab),
            "no_flash_hab": _pack_arm(rows_nf_hab),
            "c0_fast_only": _pack_arm(rows_c0),
            "no_flash_c0": _pack_arm(rows_nf_c0),
            "hab_full_alpha000": _pack_arm(rows_hab0),
            "no_flash_alpha000": _pack_arm(rows_nf0),
        },
        "fixation_delta_hab_minus_no": {
            "diff": _summary_stats(err_hab - err_nf_hab),
            "p_sf": _exact_sign_flip_p(err_hab - err_nf_hab),
        },
        "area_rates_hab_full": area_rates_hab,
        "max_cell_rate_hz_hab_full": max_cell_hab,
        "stationarity_no_flash_hab": {"E": stationarity_e, "PV": stationarity_pv},
        "hab_full_metrics": _clean_m(hab_m),
        "c0_fast_only_metrics": _clean_m(c0_m),
        "hab_full_alpha000_metrics": _clean_m(a000_m),
        "falsifier_hab_minus_c0_hdrop": falsifier,
        "ephaptic_ablation_g5": eph_ablation,
        "dt_005_check": {
            "seeds": dt005_seeds,
            "hab_full": [_strip(r) for r in dt005_hab_list],
            "no_flash_hab": [_strip(r) for r in dt005_nf_list],
            "h_drop_hz": dt005_hd,
            "rec_hz": dt005_rec,
        },
        "repeat_run_check": {
            "seed": int(valid_seeds[0]),
            "rel_diff": rel_diffs,
            "max_rel_diff": float(max_rel_diff),
            "passed": bool(max_rel_diff <= 0.01),
        },
        "per_seed_hab_full": [_strip(r) for r in rows_hab],
        "all_finite": all_finite_all,
        "gates": {
            "MR3-G1_frozen_parity_and_pref1_zero": g1_ok,
            "MR3-G2_admissibility_x_bounds_and_stationarity": g2_ok,
            "MR3-G3_continuous_16s_fixation": g3_ok,
            "MR3-G4_habituation_falsifier_recovery": g4_ok,
            "MR3-G4a_habituation_depth": bool(g4a_ok),
            "MR3-G4b_falsifier_separation": bool(g4b_ok),
            "MR3-G4c_spontaneous_recovery": bool(g4c_ok),
            "MR3-G5_ephaptic_dt_and_determinism": g5_ok,
            "MR3-G6_visualizations_generated": False,
        },
        "passed": False,
        "elapsed_s": float(time.perf_counter() - t0),
    }

    # Persist receipt before plotting so a plotting error can never discard computed data.
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    if fig_dir is not None:
        trial_v2 = run_mid_lthab_trial(
            net, seed=valid_seeds[0], alpha=r1.alpha_eph, flash_pA=params.flash_pA, u_dep=params.u_dep,
            params=params, record_trace=True,
        )
        ev_ms = int(params.evoked_window_steps * 20)
        ev_lbl = f"Evoked Δr ({ev_ms} ms, lag-aligned, n=10)" if (area_lag_steps and any(area_lag_steps.values())) else f"Evoked Δr [0,{ev_ms}) ms (Hz, n=10)"
        fig_paths = generate_mid_r3_v0_to_v3_figures(
            net, spont_v1, trial_v2, hab_m, c0_m, receipt, fig_dir,
            fig_prefix=fig_prefix,
            u_dep_label=float(params.u_dep),
            evoked_ylabel=ev_lbl,
        )
        receipt["visualization"] = fig_paths
        receipt["gates"]["MR3-G6_visualizations_generated"] = True

    receipt["passed"] = bool(all(receipt["gates"].values()))
    receipt["elapsed_s"] = float(time.perf_counter() - t0)
    if out_json is not None:
        out_json.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt
