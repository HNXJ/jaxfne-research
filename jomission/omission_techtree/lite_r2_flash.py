"""Tier 1 Lite (3-area V1->V4->PFC) Rung 2: Fixation + Laminar Flash Propagation (AdexEph TFNE, dt=0.1 ms).

Reuses the exact frozen Lite R1 network and ``LiteR1Params`` without retuning.
Injects a brief, spatially symmetric luminance flash (+I_flash_pA to all 12 V1(M, E) neurons,
outside the max_sens_pA clamp) for 100 ms during ACTIVE fixation hold (active_step_idx 15..19),
measures strictly causal 5 ms trailing boxcar PSTHs, evoked amplitudes, per-seed cumulative
t_20 latencies, contrast monotonicity (NoFlash / LowFlash / HighFlash), post-flash recovery,
and paired CRN ephaptic ablation (alpha=0.02 vs 0.0).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from jomission.fixation_boat.env import FixationBoatConfig, FixationBoatEnv, TrialState
from jomission.omission_techtree.adexeph_tfne import (
    LAYERS,
    N_CHANNELS,
    AdexEphNetwork,
    build_adexeph_network,
    validate_techtree_seeds,
    verify_alpha0_bitwise_parity,
)
from jomission.omission_techtree.lite_r1_fixation import (
    OI_BLUE,
    OI_GREEN,
    OI_ORANGE,
    OI_SKY,
    OI_VERMILION,
    LiteR1Params,
    _exact_sign_flip_p,
    _get_cached_stepper,
    _mean_pairwise_corr,
    _start_pos_from_seed,
    _summary_stats,
    run_spontaneous_1s,
)

LITE_R2_DEV_SEEDS_10: list[int] = list(range(14111, 14121))


@dataclass(frozen=True)
class LiteR2Params:
    r1: LiteR1Params = LiteR1Params()
    flash_start_active_step: int = 15   # t_rel = 300 ms into ACTIVE
    flash_duration_steps: int = 5       # 100 ms (active steps 15..19)
    low_flash_pA: float = 80.0
    high_flash_pA: float = 180.0
    psth_pre_steps: int = 5             # [-100, 0) ms
    psth_post_steps: int = 25           # [0, +500) ms
    evoked_window_ms: int = 120         # [0, 120) ms
    tail_start_ms: int = 200            # [+200, +500) ms


def causal_trailing_boxcar(arr: np.ndarray, width: int = 5) -> np.ndarray:
    """Strictly causal trailing boxcar average along axis 0 (zero backward smearing)."""
    x = np.asarray(arr, dtype=np.float64)
    w = max(1, int(width))
    out = np.empty_like(x, dtype=np.float64)
    for t in range(x.shape[0]):
        lo = max(0, t - w + 1)
        out[t] = np.mean(x[lo : t + 1], axis=0)
    return out


def compute_t20_latency_ms(excess_spikes_1ms: np.ndarray, window_ms: int = 120) -> float:
    """First 1 ms bin in [0, window_ms) where cumulative excess spikes reach 20% of total."""
    ds = np.asarray(excess_spikes_1ms[:window_ms], dtype=np.float64)
    total = float(np.sum(ds))
    if not np.isfinite(total) or total <= 0.0:
        return float("nan")
    target = 0.20 * total
    csum = np.cumsum(ds)
    hits = np.flatnonzero(csum >= target)
    return float(hits[0]) if hits.size > 0 else float("nan")


def compute_psth_onset_peak_ms(causal_rate_hz: np.ndarray, window_ms: int = 120) -> tuple[float, float]:
    """Grand-average causal PSTH onset (first bin >= 20% peak) and peak latency in [0, window_ms)."""
    y = np.asarray(causal_rate_hz[:window_ms], dtype=np.float64)
    if y.size == 0 or not np.any(np.isfinite(y)):
        return float("nan"), float("nan")
    peak_idx = int(np.argmax(y))
    peak_val = float(y[peak_idx])
    if peak_val <= 0.0:
        return float("nan"), float("nan")
    hits = np.flatnonzero(y >= 0.20 * peak_val)
    onset = float(hits[0]) if hits.size > 0 else float("nan")
    return onset, float(peak_idx)


def _finite_float_or_none(x: float) -> float | None:
    return float(x) if math.isfinite(x) else None


def run_adexeph_flash_trial(
    net: AdexEphNetwork,
    *,
    seed: int,
    alpha: float,
    flash_pA: float,
    params: LiteR2Params = LiteR2Params(),
    dt_ms_override: float | None = None,
    record_trace: bool = False,
) -> dict[str, Any]:
    """Run one continuous non-reset AdexEph closed-loop FixationBoat trial with a V1(M,E) flash."""
    r1 = params.r1
    dt_ms = float(dt_ms_override if dt_ms_override is not None else r1.dt_ms)
    substeps = int(round((r1.dt_ctrl_s * 1000.0) / dt_ms))
    ext_lam = (r1.bg_rate_hz * 1e-3) * dt_ms
    alpha_filt = math.exp(-r1.dt_ctrl_s / r1.tau_readout_s)

    cfg = FixationBoatConfig(
        dt_s=r1.dt_ctrl_s,
        beta=0.5,
        bound=10.0,
        acq_radius=1.0,
        iti_ms=r1.iti_ms,
        active_duration_s=r1.active_duration_s,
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
    base_i_ext = np.where(net.is_exc, r1.i_bg_e_pA, r1.i_bg_pv_pA).astype(np.float32)

    init_fn, step_fn = _get_cached_stepper(
        net, n_steps=substeps, dt_ms=dt_ms, alpha=alpha, ext_lambda=ext_lam, ext_weight_nS=r1.bg_weight_nS
    )
    state = init_fn(seed)
    r_filt = np.zeros(N_CHANNELS, dtype=np.float64)
    max_ctrl_steps = int(round(r1.max_total_s / r1.dt_ctrl_s))

    win_start_as = params.flash_start_active_step - params.psth_pre_steps
    win_end_as = params.flash_start_active_step + params.psth_post_steps  # exclusive
    n_psth_steps = win_end_as - win_start_as  # 30 control steps = 600 ms
    flash_end_as = params.flash_start_active_step + params.flash_duration_steps

    psth_chunks: dict[int, np.ndarray] = {}
    total_spikes = np.zeros(net.n_neurons, dtype=np.float64)
    v_samples: list[np.ndarray] = []
    spike_chunks: list[np.ndarray] = []
    traj_p: list[list[float]] = []
    traj_r: list[float] = []
    traj_act: list[list[float]] = []
    traj_state: list[str] = []
    traj_flash_on: list[bool] = []
    active_r: list[float] = []
    all_finite = True
    completed = False
    n_steps_run = 0
    flash_onset_ms: int | None = None
    flash_offset_ms: int | None = None

    import jax.numpy as jnp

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

        is_flash = bool(
            cur_state == TrialState.ACTIVE
            and params.flash_start_active_step <= cur_active_step < flash_end_as
        )
        if is_flash and flash_pA != 0.0:
            # Additive spatially symmetric flash outside the max_sens_pA clamp
            i_ext[v1_m_e_all] += np.float32(flash_pA)
        if is_flash and flash_onset_ms is None:
            flash_onset_ms = step_idx * 20
        if is_flash:
            flash_offset_ms = (step_idx + 1) * 20

        state, sp_j = step_fn(state, jnp.asarray(i_ext, dtype=jnp.float32))
        sp = np.asarray(sp_j, dtype=np.float64)
        v_end = np.asarray(state["V_mV"], dtype=np.float64)
        if not (np.all(np.isfinite(sp)) and np.all(np.isfinite(v_end))):
            all_finite = False
        total_spikes += np.sum(sp, axis=0)
        v_samples.append(v_end)

        sp_1ms = np.sum(sp.reshape(20, substeps // 20, net.n_neurons), axis=1)
        if cur_state == TrialState.ACTIVE and win_start_as <= cur_active_step < win_end_as:
            psth_chunks[cur_active_step] = sp_1ms
        if record_trace:
            spike_chunks.append(sp_1ms)

        r_pfc = np.array([float(np.sum(sp[:, pfc_d_masks[ch]])) / (3.0 * r1.dt_ctrl_s) for ch in range(N_CHANNELS)])
        r_filt = alpha_filt * r_filt + (1.0 - alpha_filt) * r_pfc
        if cur_state == TrialState.ITI:
            act = np.zeros(2, dtype=np.float64)
        else:
            act = -r1.motor_gain * np.array([r_filt[0] - r_filt[1], r_filt[2] - r_filt[3]], dtype=np.float64)

        obs, info = env.step(act)
        if record_trace:
            traj_p.append([float(info["p"][0]), float(info["p"][1])])
            traj_r.append(float(info["r"]))
            traj_act.append([float(act[0]), float(act[1])])
            traj_state.append(info["state"].value)
            traj_flash_on.append(is_flash)
        if info["state"] == TrialState.ACTIVE:
            active_r.append(float(info["r"]))
        if info["event"] == "COMPLETED":
            completed = True
            break

    dur_s = n_steps_run * r1.dt_ctrl_s
    cell_rates = total_spikes / max(1e-9, dur_s)
    area_rates: dict[str, dict[str, float]] = {}
    for area in net.areas:
        area_rates[area] = {
            "E": float(np.mean(cell_rates[net.pool_mask(area, exc=True)])),
            "PV": float(np.mean(cell_rates[net.pool_mask(area, exc=False)])),
        }
    psth_complete = len(psth_chunks) == n_psth_steps
    psth_1ms: np.ndarray | None = None
    if psth_complete:
        psth_1ms = np.concatenate([psth_chunks[k] for k in range(win_start_as, win_end_as)], axis=0)

    v_mat = np.stack(v_samples, axis=0)
    mean_active_err = float(np.mean(active_r)) if active_r else float(math.hypot(float(env.p[0]), float(env.p[1])))
    res: dict[str, Any] = {
        "seed": int(seed),
        "alpha": float(alpha),
        "flash_pA": float(flash_pA),
        "dt_ms": dt_ms,
        "completed": bool(completed),
        "psth_complete": bool(psth_complete),
        "n_ctrl_steps": int(n_steps_run),
        "duration_s": float(dur_s),
        "mean_active_error": mean_active_err,
        "final_radius": float(math.hypot(float(env.p[0]), float(env.p[1]))),
        "area_rates_hz": area_rates,
        "max_cell_rate_hz": float(np.max(cell_rates)),
        "mean_e_rate_hz": float(np.mean(cell_rates[net.is_exc])),
        "mean_pv_rate_hz": float(np.mean(cell_rates[~net.is_exc])),
        "v_pairwise_corr": _mean_pairwise_corr(v_mat),
        "flash_onset_ms": flash_onset_ms,
        "flash_offset_ms": flash_offset_ms,
        "all_finite": bool(all_finite),
        "_psth_1ms": psth_1ms,
    }
    if record_trace:
        res["_trace"] = {
            "spikes_1ms": np.concatenate(spike_chunks, axis=0),
            "traj_p": np.asarray(traj_p, dtype=np.float64),
            "traj_r": np.asarray(traj_r, dtype=np.float64),
            "traj_act": np.asarray(traj_act, dtype=np.float64),
            "traj_state": traj_state,
            "traj_flash_on": traj_flash_on,
            "flash_onset_ms": flash_onset_ms,
            "flash_offset_ms": flash_offset_ms,
        }
    return res


def _paired_flash_metrics(
    net: AdexEphNetwork,
    flash_rows: list[dict[str, Any]],
    base_rows: list[dict[str, Any]],
    params: LiteR2Params,
) -> dict[str, Any]:
    """Compute paired (flash - base) causal PSTH, evoked, tail, layer, PV, and latency metrics."""
    pre_bins = params.psth_pre_steps * 20  # 100 ms
    ev_end = pre_bins + params.evoked_window_ms
    tail_start = pre_bins + params.tail_start_ms
    n_bins = (params.psth_pre_steps + params.psth_post_steps) * 20  # 600 ms

    areas = list(net.areas)
    area_e_masks = {a: net.pool_mask(a, exc=True) for a in areas}
    area_pv_masks = {a: net.pool_mask(a, exc=False) for a in areas}
    layer_e_masks = {(a, l): net.pool_mask(a, l, exc=True) for a in areas for l in LAYERS}

    per_area_pre: dict[str, list[float]] = {a: [] for a in areas}
    per_area_ev: dict[str, list[float]] = {a: [] for a in areas}
    per_area_tail: dict[str, list[float]] = {a: [] for a in areas}
    per_area_pv_ev: dict[str, list[float]] = {a: [] for a in areas}
    per_area_t20: dict[str, list[float]] = {a: [] for a in areas}
    per_layer_ev: dict[str, list[float]] = {f"{a}_{l}": [] for a in areas for l in LAYERS}
    raw_excess_rate_hz: dict[str, list[np.ndarray]] = {a: [] for a in areas}

    for rf, rb in zip(flash_rows, base_rows):
        sf = rf["_psth_1ms"]
        sb = rb["_psth_1ms"]
        if sf is None or sb is None:
            continue
        ds = sf - sb  # (600, N) spikes per 1 ms bin
        for a in areas:
            m = area_e_masks[a]
            n_e = float(np.sum(m))
            ds_a = np.sum(ds[:, m], axis=1)  # excess spikes / 1 ms bin
            dr_a = ds_a * (1000.0 / n_e)     # Hz
            raw_excess_rate_hz[a].append(dr_a)
            per_area_pre[a].append(float(np.mean(dr_a[:pre_bins])))
            per_area_ev[a].append(float(np.mean(dr_a[pre_bins:ev_end])))
            per_area_tail[a].append(float(np.mean(dr_a[tail_start:n_bins])))
            per_area_t20[a].append(compute_t20_latency_ms(ds_a[pre_bins:], window_ms=params.evoked_window_ms))

            mpv = area_pv_masks[a]
            dr_pv = np.sum(ds[:, mpv], axis=1) * (1000.0 / float(np.sum(mpv)))
            per_area_pv_ev[a].append(float(np.mean(dr_pv[pre_bins:ev_end])))

            for l in LAYERS:
                ml = layer_e_masks[(a, l)]
                dr_l = np.sum(ds[:, ml], axis=1) * (1000.0 / float(np.sum(ml)))
                per_layer_ev[f"{a}_{l}"].append(float(np.mean(dr_l[pre_bins:ev_end])))

    grand_causal: dict[str, np.ndarray] = {}
    out_areas: dict[str, Any] = {}
    for a in areas:
        mean_raw = np.mean(np.stack(raw_excess_rate_hz[a], axis=0), axis=0)
        causal_hz = causal_trailing_boxcar(mean_raw, width=5)
        grand_causal[a] = causal_hz
        onset_ms, peak_ms = compute_psth_onset_peak_ms(causal_hz[pre_bins:], window_ms=params.evoked_window_ms)
        t20_arr = np.asarray(per_area_t20[a], dtype=np.float64)
        all_t20_finite = bool(t20_arr.size > 0 and np.all(np.isfinite(t20_arr)))
        ev_arr = np.asarray(per_area_ev[a], dtype=np.float64)
        pre_arr = np.asarray(per_area_pre[a], dtype=np.float64)
        out_areas[a] = {
            "preflash_max_abs_hz": float(np.max(np.abs(pre_arr))),
            "evoked_e_hz": _summary_stats(ev_arr),
            "evoked_e_n_pos": int(np.sum(ev_arr > 0.0)),
            "evoked_e_p_sf": _exact_sign_flip_p(ev_arr),
            "evoked_pv_hz": _summary_stats(per_area_pv_ev[a]),
            "tail_e_hz": _summary_stats(per_area_tail[a]),
            "t20_all_finite": all_t20_finite,
            "t20_ms_per_seed": [_finite_float_or_none(v) for v in t20_arr],
            "t20_ms": _summary_stats(t20_arr) if all_t20_finite else None,
            "grand_causal_t_onset_ms": _finite_float_or_none(onset_ms),
            "grand_causal_t_peak_ms": _finite_float_or_none(peak_ms),
            "grand_causal_peak_hz": float(np.max(causal_hz[pre_bins:ev_end])),
        }

    # Paired seed-level ascending latency tests
    lat_tests: dict[str, Any] = {}
    for a1, a2 in (("V1", "V4"), ("V4", "PFC")):
        t1 = np.asarray(per_area_t20[a1], dtype=np.float64)
        t2 = np.asarray(per_area_t20[a2], dtype=np.float64)
        if np.all(np.isfinite(t1)) and np.all(np.isfinite(t2)):
            diff = t2 - t1
            lat_tests[f"{a2}_minus_{a1}"] = {
                "all_finite": True,
                "diff_ms": _summary_stats(diff),
                "n_pos": int(np.sum(diff > 0.0)),
                "p_sf": _exact_sign_flip_p(diff),
            }
        else:
            lat_tests[f"{a2}_minus_{a1}"] = {"all_finite": False, "diff_ms": None, "n_pos": 0, "p_sf": 1.0}

    return {
        "areas": out_areas,
        "layers_evoked_e_hz": {k: _summary_stats(v) for k, v in per_layer_ev.items()},
        "paired_latency_tests": lat_tests,
        "_per_area_ev_arr": {a: np.asarray(per_area_ev[a], dtype=np.float64) for a in areas},
        "_grand_causal_hz": grand_causal,
    }


def generate_r2_v0_to_v3_figures(
    net: AdexEphNetwork,
    spont_v1: dict[str, Any],
    trial_v2: dict[str, Any],
    high_metrics: dict[str, Any],
    low_metrics: dict[str, Any],
    receipt: dict[str, Any],
    fig_dir: Path,
) -> dict[str, str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}

    # V0: Schematic + ephaptic kernel isolation with consistent Okabe-Ito E/PV colors & legend
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8), dpi=250)
    plt.subplots_adjust(wspace=0.28, left=0.07, right=0.97, top=0.83, bottom=0.17)
    ax = axes[0]
    area_x = [0, 1.5, 3.0]
    layer_y = {"S": 2.0, "M": 1.0, "D": 0.0}
    for xi, area in zip(area_x, net.areas):
        for lname, ly in layer_y.items():
            ec = OI_ORANGE if (area == "V1" and lname == "M") else OI_BLUE
            fc = "#FFF4E0" if (area == "V1" and lname == "M") else "#E8F1F8"
            rect = plt.Rectangle((xi - 0.38, ly - 0.28), 0.76, 0.56, facecolor=fc, edgecolor=ec, lw=1.4 if ec == OI_ORANGE else 1.2)
            ax.add_patch(rect)
            lbl = f"{area}({lname})\n12E+3PV" + ("\n+flash" if (area == "V1" and lname == "M") else "")
            ax.text(xi, ly, lbl, ha="center", va="center", fontsize=7.0, fontweight="bold")
        ax.annotate("", xy=(xi, 1.72), xytext=(xi, 1.28), arrowprops={"arrowstyle": "->", "color": OI_GREEN, "lw": 1.4})
        ax.annotate("", xy=(xi + 0.38, 0.0), xytext=(xi + 0.38, 2.0), arrowprops={"arrowstyle": "->", "color": OI_SKY, "lw": 1.0, "connectionstyle": "arc3,rad=-0.35"})
    for xi in area_x[:-1]:
        ax.annotate("", xy=(xi + 1.12, 1.0), xytext=(xi + 0.38, 2.0), arrowprops={"arrowstyle": "->", "color": OI_BLUE, "lw": 1.6})
        ax.annotate("", xy=(xi + 0.38, 0.0), xytext=(xi + 1.12, 0.0), arrowprops={"arrowstyle": "->", "color": OI_VERMILION, "lw": 1.4, "ls": "--"})
    ax.set_xlim(-0.6, 3.65)
    ax.set_ylim(-0.55, 2.55)
    ax.axis("off")
    ax.set_title("A. Frozen Lite AdexEph + V1(M,E) flash (N=135)", fontsize=9.8, fontweight="bold")

    ax = axes[1]
    pos = net.positions_um
    ax.scatter(pos[net.is_exc, 0] / 1000.0, pos[net.is_exc, 2], color=OI_BLUE, s=28, alpha=0.85, label="E (108)")
    ax.scatter(pos[~net.is_exc, 0] / 1000.0, pos[~net.is_exc, 2], color=OI_VERMILION, s=28, alpha=0.85, label="PV (27)")
    ax.invert_yaxis()
    ax.set_xlabel("Cortical axis x (mm, 5 mm inter-area spacing)", fontsize=9)
    ax.set_ylabel("Laminar depth z (µm)", fontsize=9)
    ax.set_title(f"B. Ephaptic kernel (0 cross-area / {len(net.eph_kernel['src'])} pairs)", fontsize=9.8, fontweight="bold")
    ax.legend(frameon=False, fontsize=8, loc="center right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    p0 = fig_dir / "lite_r2_v0_schematic.png"
    fig.savefig(p0, dpi=250)
    plt.close(fig)
    # Store repo-relative paths when inside repo for cross-host/CI portability
    def _rel(p: Path) -> str:
        s = str(p)
        marker = "docs/subprojects/"
        idx = s.find(marker)
        return s[idx:] if idx >= 0 else s
    paths["V0"] = _rel(p0)

    # V1: 1.0 s spontaneous raster (consistent blue=E, vermilion=PV)
    fig, ax = plt.subplots(figsize=(9.5, 4.0), dpi=250)
    sp = spont_v1["spikes"]
    t_idx, n_idx = np.nonzero(sp)
    colors = np.where(net.is_exc[n_idx], OI_BLUE, OI_VERMILION)
    ax.scatter(t_idx * 0.1, n_idx, s=1.8, c=colors, alpha=0.75, linewidths=0)
    for boundary in (45, 90):
        ax.axhline(boundary - 0.5, color="#333333", lw=0.8, ls="--")
    ax.set_yticks([22, 67, 112])
    ax.set_yticklabels(["V1", "V4", "PFC"], fontsize=9, fontweight="bold")
    ax.set_xlabel("Time (ms, dt=0.1 ms)", fontsize=9)
    ax.set_ylabel("Neuron index (blue=E, vermilion=PV)", fontsize=9)
    ax.set_title("V1. Spontaneous 1.0 s AdexEph raster (alpha=0.02, seed=14111)", fontsize=10.5, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    p1 = fig_dir / "lite_r2_v1_spont_raster.png"
    fig.savefig(p1, dpi=250, bbox_inches="tight")
    plt.close(fig)
    paths["V1"] = _rel(p1)

    # V2: Closed-loop HighFlash trial raster + 2D trajectory + Radius |p| & PFC(D) |action|
    tr = trial_v2["_trace"]
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.0), dpi=250)
    plt.subplots_adjust(wspace=0.33, left=0.06, right=0.94, top=0.84, bottom=0.17)
    fon = tr["flash_onset_ms"]
    foff = tr["flash_offset_ms"]

    ax = axes[0]
    if fon is not None and foff is not None:
        ax.axvspan(fon, foff, color=OI_ORANGE, alpha=0.22, label="Flash 100 ms")
    t_ms, n_id = np.nonzero(tr["spikes_1ms"])
    ax.scatter(t_ms, n_id, s=1.6, c=np.where(net.is_exc[n_id], OI_BLUE, OI_VERMILION), alpha=0.75, linewidths=0)
    ax.axhline(44.5, color="#333333", lw=0.7, ls="--")
    ax.axhline(89.5, color="#333333", lw=0.7, ls="--")
    ax.set_yticks([22, 67, 112])
    ax.set_yticklabels(["V1", "V4", "PFC"], fontsize=8.5, fontweight="bold")
    ax.set_xlabel("Trial time (ms)", fontsize=9)
    ax.set_title("A. HighFlash raster (1 ms bins)", fontsize=9.8, fontweight="bold")
    if fon is not None:
        ax.legend(frameon=False, fontsize=7, loc="upper left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax = axes[1]
    tp = tr["traj_p"]
    circ = plt.Circle((0, 0), 1.0, fill=False, edgecolor=OI_GREEN, lw=1.4, ls="--", label="Target r=1")
    ax.add_patch(circ)
    ax.plot(tp[:, 0], tp[:, 1], color=OI_BLUE, lw=1.8, label="AdexEph")
    ax.scatter([tp[0, 0]], [tp[0, 1]], color=OI_ORANGE, s=45, zorder=5, label="Start")
    ax.scatter([tp[-1, 0]], [tp[-1, 1]], color=OI_GREEN, s=45, zorder=5, label="End")
    ax.set_xlim(-4.5, 4.5)
    ax.set_ylim(-4.5, 4.5)
    ax.set_aspect("equal")
    ax.set_xlabel("x", fontsize=9)
    ax.set_ylabel("y", fontsize=9)
    ax.set_title("B. 2D trajectory during HighFlash", fontsize=9.8, fontweight="bold")
    ax.legend(frameon=False, fontsize=7, loc="upper right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax = axes[2]
    tt = np.arange(len(tr["traj_r"])) * 20.0
    act_mag = np.linalg.norm(tr["traj_act"], axis=1)
    if fon is not None and foff is not None:
        ax.axvspan(fon, foff, color=OI_ORANGE, alpha=0.22, label="Flash 100 ms")
    l1, = ax.plot(tt, tr["traj_r"], color=OI_BLUE, lw=1.8, label="Radius |p|")
    ax.axhline(1.0, color=OI_GREEN, lw=1.1, ls="--", label="Acq r=1")
    ax2 = ax.twinx()
    l2, = ax2.plot(tt, act_mag, color=OI_VERMILION, lw=1.2, alpha=0.85, label="PFC |action|")
    ax.set_xlabel("Trial time (ms)", fontsize=9)
    ax.set_ylabel("Distance from origin |p|", fontsize=8.5, color=OI_BLUE)
    ax2.set_ylabel("PFC(D) readout |action|", fontsize=8.5, color=OI_VERMILION)
    ax.set_title("C. Convergence & PFC(D) readout", fontsize=9.8, fontweight="bold")
    ax.legend(handles=[l1, l2], frameon=False, fontsize=7, loc="upper right")
    ax.spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)
    p2 = fig_dir / "lite_r2_v2_closed_loop.png"
    fig.savefig(p2, dpi=250)
    plt.close(fig)
    paths["V2"] = _rel(p2)

    # V3: 10-seed Flash PSTH + Contrast Monotonicity + Ascending Latency
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.9), dpi=250)
    plt.subplots_adjust(wspace=0.30, left=0.06, right=0.98, top=0.83, bottom=0.19)
    t_psth = np.arange(-100, 500, dtype=np.float64)
    area_cols = {"V1": OI_BLUE, "V4": OI_ORANGE, "PFC": OI_GREEN}

    ax = axes[0]
    ax.axvspan(0, 100, color=OI_SKY, alpha=0.20, label="Flash [0, 100) ms")
    ax.axhline(0.0, color="#555555", lw=0.7, ls="--")
    for a in net.areas:
        y = high_metrics["_grand_causal_hz"][a]
        ton = high_metrics["areas"][a]["grand_causal_t_onset_ms"]
        lbl = f"{a} (onset={ton:.0f} ms)" if ton is not None else f"{a}"
        ax.plot(t_psth, y, color=area_cols[a], lw=1.7, label=lbl)
    ax.set_xlim(-60, 320)
    ax.set_xlabel("Time from flash onset (ms)", fontsize=9)
    ax.set_ylabel("Excess E rate Δr (Hz, 5 ms causal)", fontsize=8.5)
    ax.set_title("A. Grand-avg HighFlash PSTH (n=10)", fontsize=9.8, fontweight="bold")
    ax.legend(frameon=False, fontsize=7.0, loc="upper right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax = axes[1]
    areas = list(net.areas)
    x = np.arange(len(areas))
    lm = [low_metrics["areas"][a]["evoked_e_hz"]["mean"] for a in areas]
    llo = [lm[i] - low_metrics["areas"][a]["evoked_e_hz"]["ci95_low"] for i, a in enumerate(areas)]
    lhi = [low_metrics["areas"][a]["evoked_e_hz"]["ci95_high"] - lm[i] for i, a in enumerate(areas)]
    hm = [high_metrics["areas"][a]["evoked_e_hz"]["mean"] for a in areas]
    hlo = [hm[i] - high_metrics["areas"][a]["evoked_e_hz"]["ci95_low"] for i, a in enumerate(areas)]
    hhi = [high_metrics["areas"][a]["evoked_e_hz"]["ci95_high"] - hm[i] for i, a in enumerate(areas)]
    ax.bar(x - 0.18, lm, width=0.34, yerr=[llo, lhi], capsize=2.5, color=OI_SKY, label="Low (80 pA)")
    ax.bar(x + 0.18, hm, width=0.34, yerr=[hlo, hhi], capsize=2.5, color=OI_BLUE, label="High (180 pA)")
    ax.axhline(2.0, color="#333333", lw=0.9, ls="--", label="Gate (>2.0 Hz)")
    ax.set_xticks(x)
    ax.set_xticklabels(areas, fontsize=9, fontweight="bold")
    ax.set_ylabel("Evoked Δr [0,120) ms (Hz, 95% t₉ CI)", fontsize=8.5)
    ax.set_title("B. Contrast monotonicity (n=10)", fontsize=9.8, fontweight="bold")
    ax.legend(frameon=False, fontsize=7.0, loc="upper right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax = axes[2]
    lat_m = [high_metrics["areas"][a]["t20_ms"]["mean"] if high_metrics["areas"][a]["t20_ms"] else 0.0 for a in areas]
    lat_lo = [lat_m[i] - high_metrics["areas"][a]["t20_ms"]["ci95_low"] if high_metrics["areas"][a]["t20_ms"] else 0.0 for i, a in enumerate(areas)]
    lat_hi = [high_metrics["areas"][a]["t20_ms"]["ci95_high"] - lat_m[i] if high_metrics["areas"][a]["t20_ms"] else 0.0 for i, a in enumerate(areas)]
    ax.bar(x, lat_m, width=0.46, yerr=[lat_lo, lat_hi], capsize=2.5, color=[OI_BLUE, OI_ORANGE, OI_GREEN])
    ax.set_xticks(x)
    ax.set_xticklabels(areas, fontsize=9, fontweight="bold")
    ax.set_ylabel("Per-seed t₂₀ latency (ms, 95% t₉ CI)", fontsize=8.5)
    ax.set_title("C. Ascending latency V1→V4→PFC", fontsize=9.8, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    p3 = fig_dir / "lite_r2_v3_atlas.png"
    fig.savefig(p3, dpi=250)
    plt.close(fig)
    paths["V3"] = _rel(p3)

    return paths


def run_lite_r2_qualification(
    *,
    seeds: list[int] | None = None,
    params: LiteR2Params = LiteR2Params(),
    fig_dir: Path | None = None,
) -> dict[str, Any]:
    import jax
    import jaxfne

    t0 = time.perf_counter()
    valid_seeds = validate_techtree_seeds(
        list(seeds) if seeds is not None else list(LITE_R2_DEV_SEEDS_10), tier="lite"
    )
    net = build_adexeph_network("lite")
    r1 = params.r1

    # R2-G1 parity on frozen R1 substrate
    g1_parity = verify_alpha0_bitwise_parity(net, seed=valid_seeds[0], dt_ms=r1.dt_ms, n_steps=200)
    spont_v1 = run_spontaneous_1s(net, seed=valid_seeds[0], alpha=r1.alpha_eph, params=r1)

    rows_nf: list[dict[str, Any]] = []
    rows_lf: list[dict[str, Any]] = []
    rows_hf: list[dict[str, Any]] = []
    rows_hf0: list[dict[str, Any]] = []
    rows_nf0: list[dict[str, Any]] = []
    trial_v2: dict[str, Any] | None = None

    for i, sv in enumerate(valid_seeds):
        rows_nf.append(run_adexeph_flash_trial(net, seed=sv, alpha=r1.alpha_eph, flash_pA=0.0, params=params))
        rows_lf.append(run_adexeph_flash_trial(net, seed=sv, alpha=r1.alpha_eph, flash_pA=params.low_flash_pA, params=params))
        hf = run_adexeph_flash_trial(
            net, seed=sv, alpha=r1.alpha_eph, flash_pA=params.high_flash_pA, params=params, record_trace=(i == 0)
        )
        if i == 0:
            trial_v2 = hf
        rows_hf.append(hf)
        rows_nf0.append(run_adexeph_flash_trial(net, seed=sv, alpha=0.0, flash_pA=0.0, params=params))
        rows_hf0.append(run_adexeph_flash_trial(net, seed=sv, alpha=0.0, flash_pA=params.high_flash_pA, params=params))

    def _pack_arm(rows: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "n_completed": int(sum(1 for r in rows if r["completed"])),
            "success_rate": float(sum(1 for r in rows if r["completed"]) / len(rows)),
            "n_psth_complete": int(sum(1 for r in rows if r["psth_complete"])),
            "active_err": _summary_stats([r["mean_active_error"] for r in rows]),
            "final_radius": _summary_stats([r["final_radius"] for r in rows]),
            "all_finite": bool(all(r["all_finite"] for r in rows)),
        }

    def _strip(r: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in r.items() if not k.startswith("_")}

    high_m = _paired_flash_metrics(net, rows_hf, rows_nf, params)
    low_m = _paired_flash_metrics(net, rows_lf, rows_nf, params)
    a000_m = _paired_flash_metrics(net, rows_hf0, rows_nf0, params)

    # R2-G1
    all_psth_ok = all(
        r["psth_complete"] for grp in (rows_nf, rows_lf, rows_hf, rows_nf0, rows_hf0) for r in grp
    )
    max_pre_hf = max(high_m["areas"][a]["preflash_max_abs_hz"] for a in net.areas)
    max_pre_lf = max(low_m["areas"][a]["preflash_max_abs_hz"] for a in net.areas)
    g1_ok = bool(g1_parity["passed"] and all_psth_ok and max_pre_hf == 0.0 and max_pre_lf == 0.0)

    # R2-G2
    area_rates_hf = {
        a: {
            "E": _summary_stats([r["area_rates_hz"][a]["E"] for r in rows_hf]),
            "PV": _summary_stats([r["area_rates_hz"][a]["PV"] for r in rows_hf]),
        }
        for a in net.areas
    }
    max_cell_hf = float(max(r["max_cell_rate_hz"] for r in rows_hf))
    all_finite_all = bool(
        spont_v1["all_finite"]
        and all(r["all_finite"] for grp in (rows_nf, rows_lf, rows_hf, rows_nf0, rows_hf0) for r in grp)
    )
    tail_ok = all(abs(high_m["areas"][a]["tail_e_hz"]["mean"]) < 5.0 for a in net.areas)
    g2_ok = bool(
        all_finite_all
        and max_cell_hf < 80.0
        and all(1.0 <= area_rates_hf[a]["E"]["mean"] <= 25.0 for a in net.areas)
        and all(2.0 <= area_rates_hf[a]["PV"]["mean"] <= 50.0 for a in net.areas)
        and tail_ok
    )

    # R2-G3
    err_hf = np.array([r["mean_active_error"] for r in rows_hf], dtype=np.float64)
    err_nf = np.array([r["mean_active_error"] for r in rows_nf], dtype=np.float64)
    succ_hf = float(sum(1 for r in rows_hf if r["completed"]) / len(rows_hf))
    g3_ok = bool(succ_hf >= 0.90 and float(np.mean(err_hf)) < 0.55)

    # R2-G4
    n_seeds = len(valid_seeds)
    g4a_ok = all(
        high_m["areas"][a]["evoked_e_hz"]["mean"] > 2.0
        and high_m["areas"][a]["evoked_e_n_pos"] == n_seeds
        for a in net.areas
    )
    t20_all_ok = all(high_m["areas"][a]["t20_all_finite"] for a in net.areas)
    if t20_all_ok:
        tv1 = high_m["areas"]["V1"]["t20_ms"]["mean"]
        tv4 = high_m["areas"]["V4"]["t20_ms"]["mean"]
        tpfc = high_m["areas"]["PFC"]["t20_ms"]["mean"]
        l1 = high_m["paired_latency_tests"]["V4_minus_V1"]
        l2 = high_m["paired_latency_tests"]["PFC_minus_V4"]
        g4b_ok = bool(
            tv1 < tv4 < tpfc
            and l1["diff_ms"]["mean"] > 0.0 and l1["p_sf"] < 0.05
            and l2["diff_ms"]["mean"] > 0.0 and l2["p_sf"] < 0.05
        )
    else:
        g4b_ok = False
    g4c_ok = all(
        0.0 < low_m["areas"][a]["evoked_e_hz"]["mean"] < high_m["areas"][a]["evoked_e_hz"]["mean"]
        for a in net.areas
    )
    g4_ok = bool(g4a_ok and g4b_ok and g4c_ok)

    # R2-G5: paired CRN ephaptic ablation on evoked Δr + dt=0.05 ms + repeat-run determinism
    eph_ev_diff: dict[str, Any] = {}
    for a in net.areas:
        d = high_m["_per_area_ev_arr"][a] - a000_m["_per_area_ev_arr"][a]
        eph_ev_diff[a] = {
            "diff_hz": _summary_stats(d),
            "p_sf": _exact_sign_flip_p(d),
        }
    dt005_hf = run_adexeph_flash_trial(
        net, seed=valid_seeds[0], alpha=r1.alpha_eph, flash_pA=params.high_flash_pA, params=params, dt_ms_override=0.05
    )
    dt005_nf = run_adexeph_flash_trial(
        net, seed=valid_seeds[0], alpha=r1.alpha_eph, flash_pA=0.0, params=params, dt_ms_override=0.05
    )
    dt005_m = _paired_flash_metrics(net, [dt005_hf], [dt005_nf], params)
    dt005_ev = {a: float(dt005_m["areas"][a]["evoked_e_hz"]["mean"]) for a in net.areas}

    rep2 = run_adexeph_flash_trial(net, seed=valid_seeds[0], alpha=r1.alpha_eph, flash_pA=params.high_flash_pA, params=params)
    rep1 = rows_hf[0]
    rel_diffs = {
        k: float(abs(rep1[k] - rep2[k]) / max(abs(rep1[k]), abs(rep2[k]), 1e-12))
        for k in ("mean_active_error", "mean_e_rate_hz", "mean_pv_rate_hz", "v_pairwise_corr")
    }
    max_rel_diff = max(rel_diffs.values())
    g5_ok = bool(
        dt005_hf["all_finite"]
        and dt005_nf["all_finite"]
        and dt005_hf["completed"]
        and dt005_hf["max_cell_rate_hz"] < 80.0
        and all(dt005_ev[a] > 0.0 for a in net.areas)
        and max_rel_diff <= 0.01
    )

    def _clean_metrics(m: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in m.items() if not k.startswith("_")}

    receipt: dict[str, Any] = {
        "schema": "techtree_lite_r2_flash_v1",
        "tier": "lite",
        "rung": "R2_flash",
        "parent_commit": "a3ef1408",
        "areas": list(net.areas),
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
            "flash_start_active_step": params.flash_start_active_step,
            "flash_duration_steps": params.flash_duration_steps,
            "low_flash_pA": params.low_flash_pA,
            "high_flash_pA": params.high_flash_pA,
            "psth_pre_steps": params.psth_pre_steps,
            "psth_post_steps": params.psth_post_steps,
            "evoked_window_ms": params.evoked_window_ms,
            "tail_start_ms": params.tail_start_ms,
        },
        "alpha0_parity_g1": g1_parity,
        "preflash_leakage_g1": {
            "all_psth_complete": bool(all_psth_ok),
            "high_minus_no_max_abs_hz": float(max_pre_hf),
            "low_minus_no_max_abs_hz": float(max_pre_lf),
        },
        "spontaneous_1s_seed14111": {
            "area_rates_hz": spont_v1["area_rates_hz"],
            "max_cell_rate_hz": spont_v1["max_cell_rate_hz"],
            "v_pairwise_corr": spont_v1["V_mV_corr"],
            "all_finite": spont_v1["all_finite"],
        },
        "arms": {
            "no_flash": _pack_arm(rows_nf),
            "low_flash": _pack_arm(rows_lf),
            "high_flash": _pack_arm(rows_hf),
            "high_flash_alpha000": _pack_arm(rows_hf0),
            "no_flash_alpha000": _pack_arm(rows_nf0),
        },
        "fixation_delta_high_minus_no": {
            "diff": _summary_stats(err_hf - err_nf),
            "p_sf": _exact_sign_flip_p(err_hf - err_nf),
        },
        "area_rates_high_flash": area_rates_hf,
        "max_cell_rate_hz_high_flash": max_cell_hf,
        "high_flash_metrics": _clean_metrics(high_m),
        "low_flash_metrics": _clean_metrics(low_m),
        "high_flash_alpha000_metrics": _clean_metrics(a000_m),
        "ephaptic_ablation_evoked_g5": eph_ev_diff,
        "dt_005_check": {
            "high_flash": _strip(dt005_hf),
            "no_flash": _strip(dt005_nf),
            "evoked_e_hz": dt005_ev,
        },
        "repeat_run_check": {
            "seed": int(valid_seeds[0]),
            "rel_diff": rel_diffs,
            "max_rel_diff": float(max_rel_diff),
            "passed": bool(max_rel_diff <= 0.01),
        },
        "per_seed_high_flash": [_strip(r) for r in rows_hf],
        "all_finite": all_finite_all,
        "gates": {
            "R2-G1_frozen_parity_and_preflash_zero": g1_ok,
            "R2-G2_physiological_admissibility_and_recovery": g2_ok,
            "R2-G3_fixation_preservation": g3_ok,
            "R2-G4_propagation_latency_monotonicity": g4_ok,
            "R2-G4a_evoked_propagation": bool(g4a_ok),
            "R2-G4b_ascending_latency": bool(g4b_ok),
            "R2-G4c_contrast_monotonicity": bool(g4c_ok),
            "R2-G5_ephaptic_dt_and_determinism": g5_ok,
            "R2-G6_visualizations_generated": False,
        },
    }

    if fig_dir is not None and trial_v2 is not None:
        fig_paths = generate_r2_v0_to_v3_figures(net, spont_v1, trial_v2, high_m, low_m, receipt, fig_dir)
        receipt["visualization"] = fig_paths
        receipt["gates"]["R2-G6_visualizations_generated"] = True

    receipt["passed"] = bool(all(receipt["gates"].values()))
    receipt["elapsed_s"] = float(time.perf_counter() - t0)
    return receipt
