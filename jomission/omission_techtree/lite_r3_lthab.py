"""Tier 1 Lite (3-area V1->V4->PFC) Rung 3: Continuous Non-Reset Long-Term Habituation (AdexEph TFNE + sSTD).

Reuses the exact frozen Lite R1/R2 network and ``LiteR1Params`` with ONE principal delta:
a strictly causal, spike-driven presynaptic E->E slow synaptic depression (``sSTD``) vesicle
resource ``x_i(t) in [0.45, 1.0]`` updated at each ``dt_ctrl = 0.02 s`` step after ``step_fn``
(zero ``is_flash`` or oracle flags). ``E->PV`` edges remain unscaled to prevent disinhibition.
Setting ``u_dep = 0.0`` (``C0_FastOnly``) keeps ``x == 1.0`` everywhere and reduces bitwise
identically to the frozen R2 circuit.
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
    EPH_V_REST_MV,
    N_CHANNELS,
    RECEPTOR_REV_MV,
    RECEPTOR_TAU_MS,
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
    _mean_pairwise_corr,
    _start_pos_from_seed,
    _summary_stats,
    run_spontaneous_1s,
)

LITE_R3_DEV_SEEDS_10: list[int] = list(range(14141, 14151))
FLASH_LABELS: tuple[str, ...] = ("F1", "F2", "F3", "F4", "F5", "F6", "F_rec")
FLASH_START_STEPS: tuple[int, ...] = (230, 280, 330, 380, 430, 480, 750)


@dataclass(frozen=True)
class LiteR3Params:
    r1: LiteR1Params = LiteR1Params()
    active_duration_s: float = 16.0     # 800 control steps
    max_total_s: float = 23.0           # 1150 control steps max
    flash_pA: float = 180.0
    flash_duration_steps: int = 5       # 100 ms
    evoked_window_steps: int = 6        # 120 ms [0, 120) ms
    pre_f1_steps: int = 5               # 100 ms [-100, 0) ms before F1
    early_base_start_step: int = 230    # 4.6 s
    early_base_end_step: int = 380      # 7.6 s (exclusive)
    late_base_start_step: int = 600     # 12.0 s
    late_base_end_step: int = 750       # 15.0 s (exclusive)
    tau_fast_s: float = 0.10
    tau_rec_s: float = 4.5
    u_dep: float = 1.20                 # 1 / (Hz * s)
    r_set_hz: float = 14.0
    x_min: float = 0.45


def _rel_fig_path(p: Path) -> str:
    s = str(p)
    marker = "docs/subprojects/"
    idx = s.find(marker)
    return s[idx:] if idx >= 0 else s


def build_jitted_adexeph_sstd_stepper(
    net: AdexEphNetwork,
    *,
    n_steps: int,
    dt_ms: float,
    alpha: float,
    ext_lambda: float,
    ext_weight_nS: float = 0.85,
) -> tuple[Any, Any]:
    """Mirror ``build_jitted_adexeph_stepper`` with a traced per-edge ``w_scale`` multiplier."""
    import jax
    import jax.numpy as jnp
    from jaxfne.emitters_adex import adex_step
    from jaxfne.hdp_rules_ephaptic import ephaptic_field

    dtype = jnp.float32
    N = int(net.n_neurons)
    R = len(RECEPTOR_REV_MV)
    lag = net.delay_steps(dt_ms)
    L = int(max(int(np.max(lag)) if lag.size else 1, 1) + 1)

    pre_j = jnp.asarray(net.edge_pre, jnp.int32)
    post_j = jnp.asarray(net.edge_post, jnp.int32)
    rec_j = jnp.asarray(net.edge_receptor, jnp.int32)
    lag_j = jnp.asarray(lag, jnp.int32)
    seg_j = post_j * R + rec_j
    w_j = jnp.asarray(net.edge_weight_nS, dtype)

    tau = np.asarray(RECEPTOR_TAU_MS, dtype=np.float64)
    decay_j = jnp.asarray(np.exp(-float(dt_ms) / tau), dtype)
    rev_j = jnp.asarray(RECEPTOR_REV_MV, dtype)

    targets_j = jnp.arange(N, dtype=jnp.int32)
    w_ext_j = jnp.float32(ext_weight_nS)
    lam_f = float(ext_lambda)

    src_j = jnp.asarray(net.eph_kernel["src"], jnp.int32)
    dst_j = jnp.asarray(net.eph_kernel["dst"], jnp.int32)
    ew_j = jnp.asarray(net.eph_kernel["weight"], dtype)
    alpha_f = float(alpha)
    c_pf = net.params.C_pF.astype(dtype)

    def _init_state(seed: int) -> dict[str, jax.Array]:
        return {
            "V_mV": jnp.asarray(net.params.EL_mV, dtype),
            "w_pA": jnp.zeros((N,), dtype),
            "ref_steps": jnp.zeros((N,), jnp.int32),
            "g_nS": jnp.zeros((N, R), dtype),
            "delay_ring": jnp.zeros((L, N), bool),
            "ext_ring": jnp.zeros((L, N), jnp.int32),
            "step": jnp.int32(0),
            "ext_key": jax.random.PRNGKey(int(seed)),
            "bias": jnp.zeros((N,), dtype),
        }

    def _run_chunk(state: dict[str, jax.Array], i_ext_pA: jax.Array, w_scale: jax.Array):
        w_eff = w_j * w_scale
        carry0 = (
            state["V_mV"],
            state["w_pA"],
            state["ref_steps"],
            state["g_nS"],
            state["delay_ring"],
            state["ext_ring"],
            state["step"],
            state["ext_key"],
            state["bias"],
        )

        def _body(carry, _):
            V, w, ref, g, ring, ering, t, rkey, bias = carry
            rkey, ks = jax.random.split(rkey)
            arrived = ring[(t - lag_j) % L, pre_j].astype(dtype)
            added = jax.ops.segment_sum(w_eff * arrived, seg_j, num_segments=N * R).reshape(N, R)
            g = g * decay_j[None, :] + added
            earr = ering[(t - 1) % L]
            g = g.at[targets_j, 0].add(w_ext_j * earr.astype(dtype))
            I_tot = jnp.sum(g * (rev_j[None, :] - V[:, None]), axis=1) + i_ext_pA + c_pf * bias
            (V, w, ref), spk = adex_step((V, w, ref), I_tot, net.params, float(dt_ms), "default")
            phi = ephaptic_field(V, src=src_j, dst=dst_j, weight=ew_j, alpha=alpha_f, v_rest=EPH_V_REST_MV)
            ring = ring.at[t % L].set(spk)
            extc = jax.random.poisson(ks, lam_f, shape=(N,)).astype(jnp.int32)
            ering = ering.at[t % L].set(extc)
            return (V, w, ref, g, ring, ering, t + 1, rkey, phi), spk

        (Vf, wf, reff, gf, ringf, eringf, tf, rkeyf, bf), spikes = jax.lax.scan(
            _body, carry0, None, length=int(n_steps)
        )
        new_state = {
            "V_mV": Vf,
            "w_pA": wf,
            "ref_steps": reff,
            "g_nS": gf,
            "delay_ring": ringf,
            "ext_ring": eringf,
            "step": tf,
            "ext_key": rkeyf,
            "bias": bf,
        }
        return new_state, spikes

    return _init_state, jax.jit(_run_chunk)


_SSTD_STEPPER_CACHE: dict[tuple[Any, ...], tuple[Any, Any]] = {}


def _get_cached_sstd_stepper(
    net: AdexEphNetwork,
    *,
    n_steps: int,
    dt_ms: float,
    alpha: float,
    ext_lambda: float,
    ext_weight_nS: float,
) -> tuple[Any, Any]:
    key = (id(net), int(n_steps), float(dt_ms), float(alpha), float(ext_lambda), float(ext_weight_nS))
    pair = _SSTD_STEPPER_CACHE.get(key)
    if pair is None:
        pair = build_jitted_adexeph_sstd_stepper(
            net,
            n_steps=n_steps,
            dt_ms=dt_ms,
            alpha=alpha,
            ext_lambda=ext_lambda,
            ext_weight_nS=ext_weight_nS,
        )
        _SSTD_STEPPER_CACHE[key] = pair
    return pair


def run_adexeph_lthab_trial(
    net: AdexEphNetwork,
    *,
    seed: int,
    alpha: float,
    flash_pA: float,
    u_dep: float,
    params: LiteR3Params = LiteR3Params(),
    dt_ms_override: float | None = None,
    record_trace: bool = False,
) -> dict[str, Any]:
    """Run one continuous non-reset 16.0 s ACTIVE AdexEph trial with causal E->E sSTD."""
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
    n_edges = int(edge_pre.size)
    base_i_ext = np.where(exc_mask, r1.i_bg_e_pA, r1.i_bg_pv_pA).astype(np.float32)

    init_fn, step_fn = _get_cached_sstd_stepper(
        net, n_steps=substeps, dt_ms=dt_ms, alpha=alpha, ext_lambda=ext_lam, ext_weight_nS=r1.bg_weight_nS
    )
    state = init_fn(seed)
    r_filt = np.zeros(N_CHANNELS, dtype=np.float64)
    r_fast = np.zeros(net.n_neurons, dtype=np.float64)
    x_syn = np.ones(net.n_neurons, dtype=np.float64)
    x_min_seen = 1.0
    x_max_seen = 1.0
    ones_w = np.ones(n_edges, dtype=np.float32)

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
            # Non-habituating foveal gaze-stabilization current (identical to R1/R2)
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
            # 50% non-depressing baseline fraction preserves unbroken gaze hold (w_eff >= 0.725 * w)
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

        # Strictly causal presynaptic E->E sSTD update AFTER step_fn (zero oracle flags)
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
    area_rates: dict[str, dict[str, float]] = {}
    for area in net.areas:
        area_rates[area] = {
            "E": float(np.mean(cell_rates[net.pool_mask(area, exc=True)])),
            "PV": float(np.mean(cell_rates[net.pool_mask(area, exc=False)])),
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


def _paired_hab_metrics(
    net: AdexEphNetwork,
    flash_rows: list[dict[str, Any]],
    base_rows: list[dict[str, Any]],
    params: LiteR3Params,
) -> dict[str, Any]:
    areas = list(net.areas)
    out_areas: dict[str, Any] = {}
    hdrop_arrs: dict[str, np.ndarray] = {}
    rec_arrs: dict[str, np.ndarray] = {}
    f1_arrs: dict[str, np.ndarray] = {}

    for ai, a in enumerate(areas):
        pre_vals = []
        fk_vals: dict[str, list[float]] = {lbl: [] for lbl in FLASH_LABELS}
        for rf, rb in zip(flash_rows, base_rows):
            dr = rf["_active_rates_e"][:, ai] - rb["_active_rates_e"][:, ai]
            pre_vals.append(float(np.mean(dr[FLASH_START_STEPS[0] - params.pre_f1_steps : FLASH_START_STEPS[0]])))
            for lbl, fs in zip(FLASH_LABELS, FLASH_START_STEPS):
                fk_vals[lbl].append(float(np.mean(dr[fs : fs + params.evoked_window_steps])))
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


def generate_r3_v0_to_v3_figures(
    net: AdexEphNetwork,
    spont_v1: dict[str, Any],
    trial_v2: dict[str, Any],
    hab_m: dict[str, Any],
    c0_m: dict[str, Any],
    fig_dir: Path,
) -> dict[str, str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}

    # V0
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.9), dpi=250)
    plt.subplots_adjust(wspace=0.28, left=0.06, right=0.97, top=0.83, bottom=0.17)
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
            ax.text(xi, ly, lbl, ha="center", va="center", fontsize=6.9, fontweight="bold")
        ax.annotate("", xy=(xi, 1.72), xytext=(xi, 1.28), arrowprops={"arrowstyle": "->", "color": OI_GREEN, "lw": 1.4})
        ax.annotate("", xy=(xi + 0.38, 0.0), xytext=(xi + 0.38, 2.0), arrowprops={"arrowstyle": "->", "color": OI_SKY, "lw": 1.0, "connectionstyle": "arc3,rad=-0.35"})
    for xi in area_x[:-1]:
        ax.annotate("", xy=(xi + 1.12, 1.0), xytext=(xi + 0.38, 2.0), arrowprops={"arrowstyle": "->", "color": OI_BLUE, "lw": 1.6})
        ax.annotate("", xy=(xi + 0.38, 0.0), xytext=(xi + 1.12, 0.0), arrowprops={"arrowstyle": "->", "color": OI_VERMILION, "lw": 1.4, "ls": "--"})
    ax.text(1.5, -0.52, "Causal sSTD (flash + 50% E→E): τ_fast=0.10 s, τ_rec=4.5 s, u_dep=1.20/(Hz·s), r_set=14 Hz, x_min=0.45", ha="center", va="center", fontsize=6.4, color="#333333")
    ax.set_xlim(-0.6, 3.65)
    ax.set_ylim(-0.70, 2.55)
    ax.axis("off")
    ax.set_title("A. Frozen Lite AdexEph + E→E sSTD (N=135)", fontsize=9.8, fontweight="bold")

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
    p0 = fig_dir / "lite_r3_v0_schematic.png"
    fig.savefig(p0, dpi=250)
    plt.close(fig)
    paths["V0"] = _rel_fig_path(p0)

    # V1
    fig, ax = plt.subplots(figsize=(9.5, 4.0), dpi=250)
    sp = spont_v1["spikes"]
    t_idx, n_idx = np.nonzero(sp)
    ax.scatter(t_idx * 0.1, n_idx, s=1.8, c=np.where(net.is_exc[n_idx], OI_BLUE, OI_VERMILION), alpha=0.75, linewidths=0)
    for boundary in (45, 90):
        ax.axhline(boundary - 0.5, color="#333333", lw=0.8, ls="--")
    ax.set_yticks([22, 67, 112])
    ax.set_yticklabels(["V1", "V4", "PFC"], fontsize=9, fontweight="bold")
    ax.set_xlabel("Time (ms, dt=0.1 ms)", fontsize=9)
    ax.set_ylabel("Neuron index (blue=E, vermilion=PV)", fontsize=9)
    ax.set_title("V1. Spontaneous 1.0 s AdexEph raster (alpha=0.02, seed=14141)", fontsize=10.5, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    p1 = fig_dir / "lite_r3_v1_spont_raster.png"
    fig.savefig(p1, dpi=250, bbox_inches="tight")
    plt.close(fig)
    paths["V1"] = _rel_fig_path(p1)

    # V2
    tr = trial_v2["_trace"]
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.1), dpi=250)
    plt.subplots_adjust(wspace=0.29, left=0.05, right=0.98, top=0.79, bottom=0.18)
    fon_s = [t / 1000.0 for t in tr["flash_on_ms"]]

    ax = axes[0]
    for fs in fon_s:
        ax.axvspan(fs, fs + 0.1, color=OI_ORANGE, alpha=0.28)
    tb, n_id = np.nonzero(tr["spikes_10ms"])
    ax.scatter(tb * 0.01, n_id, s=0.9, c=np.where(net.is_exc[n_id], OI_BLUE, OI_VERMILION), alpha=0.65, linewidths=0)
    ax.axhline(44.5, color="#333333", lw=0.7, ls="--")
    ax.axhline(89.5, color="#333333", lw=0.7, ls="--")
    ax.set_yticks([22, 67, 112])
    ax.set_yticklabels(["V1", "V4", "PFC"], fontsize=8.5, fontweight="bold")
    ax.set_xlabel("Trial time (s)", fontsize=9)
    ax.set_title("A. Continuous 16 s HabFull raster", fontsize=9.8, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax = axes[1]
    tt = np.arange(len(tr["traj_r"])) * 0.02
    x_mat = tr["traj_x_area"]
    for fs in fon_s:
        ax.axvspan(fs, fs + 0.1, color=OI_ORANGE, alpha=0.20)
    for ai, (a, col) in enumerate(zip(net.areas, (OI_BLUE, OI_ORANGE, OI_GREEN))):
        ax.plot(tt, x_mat[:, ai], color=col, lw=1.6, label=a)
    ax.set_ylim(0.40, 1.05)
    ax.set_xlabel("Trial time (s)", fontsize=9)
    ax.set_ylabel("Mean E→E vesicle resource x", fontsize=9)
    ax.set_title("B. Presynaptic sSTD depletion & recovery", fontsize=9.8, fontweight="bold", pad=22)
    ax.legend(frameon=False, fontsize=7.5, loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=3)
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
    p2 = fig_dir / "lite_r3_v2_closed_loop.png"
    fig.savefig(p2, dpi=250)
    plt.close(fig)
    paths["V2"] = _rel_fig_path(p2)

    # V3
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.3), dpi=250)
    plt.subplots_adjust(wspace=0.30, left=0.06, right=0.98, top=0.72, bottom=0.17)
    areas = list(net.areas)
    x_f = np.arange(len(FLASH_LABELS))
    a_cols = {"V1": OI_BLUE, "V4": OI_ORANGE, "PFC": OI_GREEN}

    ax = axes[0]
    for a in areas:
        ym = [hab_m["areas"][a]["flashes_evoked_e_hz"][lbl]["mean"] for lbl in FLASH_LABELS]
        yc = [c0_m["areas"][a]["flashes_evoked_e_hz"][lbl]["mean"] for lbl in FLASH_LABELS]
        ax.plot(x_f, ym, marker="o", ms=4.5, color=a_cols[a], lw=1.7, label=f"{a} Hab")
        ax.plot(x_f, yc, marker="s", ms=3.5, color=a_cols[a], lw=1.1, ls="--", alpha=0.65, label=f"{a} C0")
    ax.axvline(5.5, color="#666666", lw=0.8, ls=":")
    ax.set_xticks(x_f)
    ax.set_xticklabels(FLASH_LABELS, fontsize=8)
    ax.set_ylabel("Evoked Δr [0,120) ms (Hz, n=10)", fontsize=8.5)
    ax.set_title("A. Train habituation & recovery", fontsize=9.8, fontweight="bold", pad=28)
    ax.legend(frameon=False, fontsize=6.6, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax = axes[1]
    xa = np.arange(len(areas))
    hm = [hab_m["areas"][a]["h_drop_hz"]["mean"] for a in areas]
    hlo = [hm[i] - hab_m["areas"][a]["h_drop_hz"]["ci95_low"] for i, a in enumerate(areas)]
    hhi = [hab_m["areas"][a]["h_drop_hz"]["ci95_high"] - hm[i] for i, a in enumerate(areas)]
    cm = [c0_m["areas"][a]["h_drop_hz"]["mean"] for a in areas]
    clo = [cm[i] - c0_m["areas"][a]["h_drop_hz"]["ci95_low"] for i, a in enumerate(areas)]
    chi = [c0_m["areas"][a]["h_drop_hz"]["ci95_high"] - cm[i] for i, a in enumerate(areas)]
    ax.bar(xa - 0.18, hm, width=0.34, yerr=[hlo, hhi], capsize=2.5, color=OI_BLUE, label="HabFull")
    ax.bar(xa + 0.18, cm, width=0.34, yerr=[clo, chi], capsize=2.5, color=OI_SKY, label="C0_FastOnly")
    ax.axhline(2.0, color="#333333", lw=0.9, ls="--", label="Gate (>2.0 Hz)")
    ax.set_xticks(xa)
    ax.set_xticklabels(areas, fontsize=9, fontweight="bold")
    ax.set_ylabel("H_drop = F1 - ½(F5+F6) (Hz, 95% t₉ CI)", fontsize=8.5)
    ax.set_title("B. Falsifier separation (n=10)", fontsize=9.8, fontweight="bold", pad=28)
    ax.legend(frameon=False, fontsize=7.0, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax = axes[2]
    rm = [hab_m["areas"][a]["rec_hz"]["mean"] for a in areas]
    rlo = [rm[i] - hab_m["areas"][a]["rec_hz"]["ci95_low"] for i, a in enumerate(areas)]
    rhi = [hab_m["areas"][a]["rec_hz"]["ci95_high"] - rm[i] for i, a in enumerate(areas)]
    ax.bar(xa, rm, width=0.46, yerr=[rlo, rhi], capsize=2.5, color=[OI_BLUE, OI_ORANGE, OI_GREEN])
    ax.axhline(1.0, color="#333333", lw=0.9, ls="--", label="Gate (>1.0 Hz)")
    ax.set_xticks(xa)
    ax.set_xticklabels(areas, fontsize=9, fontweight="bold")
    ax.set_ylabel("Rec = F_rec - ½(F5+F6) (Hz, 95% t₉ CI)", fontsize=8.5)
    ax.set_title("C. Spontaneous recovery (5.3 s)", fontsize=9.8, fontweight="bold", pad=28)
    ax.legend(frameon=False, fontsize=7.2, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    p3 = fig_dir / "lite_r3_v3_atlas.png"
    fig.savefig(p3, dpi=250)
    plt.close(fig)
    paths["V3"] = _rel_fig_path(p3)

    return paths


def run_lite_r3_qualification(
    *,
    seeds: list[int] | None = None,
    params: LiteR3Params = LiteR3Params(),
    fig_dir: Path | None = None,
) -> dict[str, Any]:
    import jax
    import jaxfne

    t0 = time.perf_counter()
    valid_seeds = validate_techtree_seeds(
        list(seeds) if seeds is not None else list(LITE_R3_DEV_SEEDS_10), tier="lite"
    )
    net = build_adexeph_network("lite")
    r1 = params.r1

    g1_parity = verify_alpha0_bitwise_parity(net, seed=valid_seeds[0], dt_ms=r1.dt_ms, n_steps=200)
    spont_v1 = run_spontaneous_1s(net, seed=valid_seeds[0], alpha=r1.alpha_eph, params=r1)

    rows_hab: list[dict[str, Any]] = []
    rows_nf_hab: list[dict[str, Any]] = []
    rows_c0: list[dict[str, Any]] = []
    rows_nf_c0: list[dict[str, Any]] = []
    rows_hab0: list[dict[str, Any]] = []
    rows_nf0: list[dict[str, Any]] = []
    trial_v2: dict[str, Any] | None = None

    for i, sv in enumerate(valid_seeds):
        rh = run_adexeph_lthab_trial(
            net, seed=sv, alpha=r1.alpha_eph, flash_pA=params.flash_pA, u_dep=params.u_dep,
            params=params, record_trace=(i == 0),
        )
        if i == 0:
            trial_v2 = rh
        rows_hab.append(rh)
        rows_nf_hab.append(run_adexeph_lthab_trial(
            net, seed=sv, alpha=r1.alpha_eph, flash_pA=0.0, u_dep=params.u_dep, params=params,
        ))
        rows_c0.append(run_adexeph_lthab_trial(
            net, seed=sv, alpha=r1.alpha_eph, flash_pA=params.flash_pA, u_dep=0.0, params=params,
        ))
        rows_nf_c0.append(run_adexeph_lthab_trial(
            net, seed=sv, alpha=r1.alpha_eph, flash_pA=0.0, u_dep=0.0, params=params,
        ))
        rows_hab0.append(run_adexeph_lthab_trial(
            net, seed=sv, alpha=0.0, flash_pA=params.flash_pA, u_dep=params.u_dep, params=params,
        ))
        rows_nf0.append(run_adexeph_lthab_trial(
            net, seed=sv, alpha=0.0, flash_pA=0.0, u_dep=params.u_dep, params=params,
        ))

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

    hab_m = _paired_hab_metrics(net, rows_hab, rows_nf_hab, params)
    c0_m = _paired_hab_metrics(net, rows_c0, rows_nf_c0, params)
    a000_m = _paired_hab_metrics(net, rows_hab0, rows_nf0, params)

    all_groups = (rows_hab, rows_nf_hab, rows_c0, rows_nf_c0, rows_hab0, rows_nf0)
    all_psth_ok = all(r["psth_complete"] for grp in all_groups for r in grp)
    total_aborts = int(sum(r["n_aborted"] for grp in all_groups for r in grp))
    pre_hab = max(hab_m["areas"][a]["pref1_max_abs_hz"] for a in net.areas)
    pre_c0 = max(c0_m["areas"][a]["pref1_max_abs_hz"] for a in net.areas)
    pre_a0 = max(a000_m["areas"][a]["pref1_max_abs_hz"] for a in net.areas)
    g1_ok = bool(g1_parity["passed"] and all_psth_ok and total_aborts == 0 and pre_hab == 0.0 and pre_c0 == 0.0 and pre_a0 == 0.0)

    area_rates_hab = {
        a: {
            "E": _summary_stats([r["area_rates_hz"][a]["E"] for r in rows_hab]),
            "PV": _summary_stats([r["area_rates_hz"][a]["PV"] for r in rows_hab]),
        }
        for a in net.areas
    }
    max_cell_hab = float(max(r["max_cell_rate_hz"] for r in rows_hab))
    x_bounds_ok = all(params.x_min <= r["min_x_syn"] and r["max_x_syn"] <= 1.0 for grp in all_groups for r in grp)
    all_finite_all = bool(spont_v1["all_finite"] and all(r["all_finite"] for grp in all_groups for r in grp))
    stationarity_e: dict[str, Any] = {}
    stationarity_pv: dict[str, Any] = {}
    for ai, a in enumerate(net.areas):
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
    stat_ok = all(abs(stationarity_e[a]["mean"]) < 1.5 for a in net.areas)
    g2_ok = bool(
        all_finite_all
        and x_bounds_ok
        and max_cell_hab < 80.0
        and all(1.0 <= area_rates_hab[a]["E"]["mean"] <= 25.0 for a in net.areas)
        and all(2.0 <= area_rates_hab[a]["PV"]["mean"] <= 50.0 for a in net.areas)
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
        for a in net.areas
    )
    falsifier: dict[str, Any] = {}
    for a in net.areas:
        d = hab_m["_h_drop"][a] - c0_m["_h_drop"][a]
        falsifier[a] = {"diff_hz": _summary_stats(d), "n_pos": int(np.sum(d > 0.0)), "p_sf": _exact_sign_flip_p(d)}
    g4b_ok = all(falsifier[a]["diff_hz"]["mean"] > 1.5 and falsifier[a]["p_sf"] < 0.05 for a in net.areas)
    g4c_ok = all(hab_m["areas"][a]["rec_hz"]["mean"] > 1.0 and hab_m["areas"][a]["rec_p_sf"] < 0.05 for a in net.areas)
    g4_ok = bool(g4a_ok and g4b_ok and g4c_ok)

    eph_ablation: dict[str, Any] = {"areas": {}, "active_err": {}}
    for a in net.areas:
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

    dt005_seeds = valid_seeds[:3]
    dt005_hab_list = [
        run_adexeph_lthab_trial(
            net, seed=sv, alpha=r1.alpha_eph, flash_pA=params.flash_pA, u_dep=params.u_dep,
            params=params, dt_ms_override=0.05,
        )
        for sv in dt005_seeds
    ]
    dt005_nf_list = [
        run_adexeph_lthab_trial(
            net, seed=sv, alpha=r1.alpha_eph, flash_pA=0.0, u_dep=params.u_dep,
            params=params, dt_ms_override=0.05,
        )
        for sv in dt005_seeds
    ]
    dt005_m = _paired_hab_metrics(net, dt005_hab_list, dt005_nf_list, params)
    dt005_hd = {a: float(dt005_m["areas"][a]["h_drop_hz"]["mean"]) for a in net.areas}
    dt005_rec = {a: float(dt005_m["areas"][a]["rec_hz"]["mean"]) for a in net.areas}

    rep2 = run_adexeph_lthab_trial(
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
        and all(math.isfinite(dt005_hd[a]) and dt005_hd[a] > 0.0 and math.isfinite(dt005_rec[a]) and dt005_rec[a] > 0.0 for a in net.areas)
        and max_rel_diff <= 0.01
    )

    def _clean_m(m: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in m.items() if not k.startswith("_")}

    receipt: dict[str, Any] = {
        "schema": "techtree_lite_r3_lthab_v1",
        "tier": "lite",
        "rung": "R3_longterm_habituation",
        "mechanism": "presynaptic_EE_sSTD",
        "parent_commit": "a10c9538",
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
            "active_duration_s": params.active_duration_s,
            "max_total_s": params.max_total_s,
            "flash_pA": params.flash_pA,
            "flash_duration_steps": params.flash_duration_steps,
            "flash_start_steps": list(FLASH_START_STEPS),
            "tau_fast_s": params.tau_fast_s,
            "tau_rec_s": params.tau_rec_s,
            "u_dep": params.u_dep,
            "r_set_hz": params.r_set_hz,
            "x_min": params.x_min,
        },
        "alpha0_parity_g1": g1_parity,
        "pref1_leakage_g1": {
            "all_psth_complete": bool(all_psth_ok),
            "total_aborts": total_aborts,
            "hab_minus_no_max_abs_hz": float(pre_hab),
            "c0_minus_no_max_abs_hz": float(pre_c0),
            "alpha0_minus_no_max_abs_hz": float(pre_a0),
        },
        "spontaneous_1s_seed14141": {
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
            "R3-G1_frozen_parity_and_pref1_zero": g1_ok,
            "R3-G2_admissibility_x_bounds_and_stationarity": g2_ok,
            "R3-G3_continuous_16s_fixation": g3_ok,
            "R3-G4_habituation_falsifier_recovery": g4_ok,
            "R3-G4a_habituation_depth": bool(g4a_ok),
            "R3-G4b_falsifier_separation": bool(g4b_ok),
            "R3-G4c_spontaneous_recovery": bool(g4c_ok),
            "R3-G5_ephaptic_dt_and_determinism": g5_ok,
            "R3-G6_visualizations_generated": False,
        },
    }

    if fig_dir is not None and trial_v2 is not None:
        fig_paths = generate_r3_v0_to_v3_figures(net, spont_v1, trial_v2, hab_m, c0_m, fig_dir)
        receipt["visualization"] = fig_paths
        receipt["gates"]["R3-G6_visualizations_generated"] = True

    receipt["passed"] = bool(all(receipt["gates"].values()))
    receipt["elapsed_s"] = float(time.perf_counter() - t0)
    return receipt
