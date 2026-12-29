"""WP-1: Paired CRN 1x3 ablation comparing unipolar vs. zero-DC diffusive ephaptic coupling.

Evaluates the frozen Lite R1 autonomous closed-loop fixation task across 3 matched arms
on disjoint dev seeds [14151..14160]:
  - Arm A: ``alpha_0``       (alpha = 0.0, ablation baseline)
  - Arm B: ``unipolar_002``  (alpha = 0.02, Phi_i = alpha * sum_j M_ij * (v_j - v_rest))
  - Arm C: ``diffusive_002`` (alpha = 0.02, Phi_i = alpha * sum_j M_ij * (v_j - v_i))

Zero changes to frozen R1/R2/R3 modules; zero empirical omission data accessed.
"""
from __future__ import annotations

import math
import time
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from jaxfne.emitters_adex import adex_step
from jaxfne.hdp_rules_ephaptic import ephaptic_field
from jomission.fixation_boat.env import FixationBoatConfig, FixationBoatEnv, TrialState
from jomission.omission_techtree.adexeph_tfne import (
    CHANNEL_NAMES,
    EPH_V_REST_MV,
    LAYERS,
    N_CHANNELS,
    RECEPTOR_REV_MV,
    RECEPTOR_TAU_MS,
    AdexEphNetwork,
    build_adexeph_network,
)
from jomission.omission_techtree.lite_r1_fixation import (
    LiteR1Params,
    _exact_sign_flip_p,
    _start_pos_from_seed,
    _summary_stats,
)

WP1_DEV_SEEDS_10: list[int] = list(range(14151, 14161))


def build_variant_stepper(
    net: AdexEphNetwork,
    *,
    n_steps: int,
    dt_ms: float,
    alpha: float,
    mode: str,  # "unipolar" | "diffusive"
    ext_lambda: float,
    ext_weight_nS: float = 0.85,
) -> tuple[Any, Any]:
    if mode not in ("unipolar", "diffusive"):
        raise ValueError(f"Unknown ephaptic mode: {mode!r}")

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

    def _run_chunk(state: dict[str, jax.Array], i_ext_pA: jax.Array):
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
            added = jax.ops.segment_sum(w_j * arrived, seg_j, num_segments=N * R).reshape(N, R)
            g = g * decay_j[None, :] + added
            earr = ering[(t - 1) % L]
            g = g.at[targets_j, 0].add(w_ext_j * earr.astype(dtype))
            I_tot = jnp.sum(g * (rev_j[None, :] - V[:, None]), axis=1) + i_ext_pA + c_pf * bias
            (V, w, ref), spk = adex_step((V, w, ref), I_tot, net.params, float(dt_ms), "default")
            if mode == "unipolar":
                phi = ephaptic_field(V, src=src_j, dst=dst_j, weight=ew_j, alpha=alpha_f, v_rest=EPH_V_REST_MV)
            else:
                diff_v = V[src_j] - V[dst_j]
                phi = alpha_f * jax.ops.segment_sum(ew_j * diff_v, dst_j, num_segments=N)
            ring = ring.at[t % L].set(spk)
            extc = jax.random.poisson(ks, lam_f, shape=(N,)).astype(jnp.int32)
            ering = ering.at[t % L].set(extc)
            return (
                V.astype(dtype),
                w.astype(dtype),
                ref,
                g.astype(dtype),
                ring,
                ering,
                t + 1,
                rkey,
                phi.astype(dtype),
            ), (spk, phi.astype(dtype))

        (Vf, wf, reff, gf, ringf, eringf, tf, rkeyf, bf), (spikes, phis) = jax.lax.scan(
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
        return new_state, spikes, jnp.mean(phis)

    return _init_state, jax.jit(_run_chunk)


def _run_one_episode(
    net: AdexEphNetwork,
    init_fn,
    step_fn,
    params: LiteR1Params,
    seed: int,
) -> dict[str, Any]:
    cfg = FixationBoatConfig(
        dt_s=params.dt_ctrl_s,
        beta=0.5,
        bound=10.0,
        acq_radius=1.0,
        iti_ms=params.iti_ms,
        active_duration_s=params.active_duration_s,
        case="case2",
        start_iti=True,
    )
    env = FixationBoatEnv(cfg)
    obs = env.reset(_start_pos_from_seed(seed, params.start_radius))
    prev_obs = np.zeros(4, dtype=np.float64)
    prev_state = env.state

    v1_m_masks = [net.pool_mask("V1", "M", exc=True, channel=ch) for ch in range(N_CHANNELS)]
    pfc_d_masks = [net.pool_mask("PFC", "D", exc=True, channel=ch) for ch in range(N_CHANNELS)]
    base_i_ext = np.where(net.is_exc, params.i_bg_e_pA, params.i_bg_pv_pA).astype(np.float32)

    state = init_fn(int(seed))
    r_filt = np.zeros(N_CHANNELS, dtype=np.float64)
    alpha_filt = math.exp(-params.dt_ctrl_s / params.tau_readout_s)
    max_ctrl_steps = int(round(params.max_total_s / params.dt_ctrl_s))

    total_spikes = np.zeros(net.n_neurons, dtype=np.float64)
    active_r: list[float] = []
    mean_phis: list[float] = []
    completed = False
    n_steps_run = 0

    for _ in range(max_ctrl_steps):
        n_steps_run += 1
        obs_ch = np.array([obs[0], obs[2], obs[1], obs[3]], dtype=np.float64)
        ex = float(obs_ch[0] - obs_ch[1])
        ey = float(obs_ch[2] - obs_ch[3])
        prev_ex = float(prev_obs[0] - prev_obs[1])
        prev_ey = float(prev_obs[2] - prev_obs[3])
        if env.state == TrialState.ITI or prev_state == TrialState.ITI:
            dex = 0.0
            dey = 0.0
        else:
            dex = float(np.clip((ex - prev_ex) / params.dt_ctrl_s, -params.d_obs_clip, params.d_obs_clip))
            dey = float(np.clip((ey - prev_ey) / params.dt_ctrl_s, -params.d_obs_clip, params.d_obs_clip))
        prev_obs = obs_ch.copy()
        prev_state = env.state

        i_ext = base_i_ext.copy()
        if env.state != TrialState.ITI:
            u_x = params.kp_sens_pA * ex + params.kd_sens_pA * dex
            u_y = params.kp_sens_pA * ey + params.kd_sens_pA * dey
            drives = (
                float(np.clip(max(0.0, u_x), 0.0, params.max_sens_pA)),
                float(np.clip(max(0.0, -u_x), 0.0, params.max_sens_pA)),
                float(np.clip(max(0.0, u_y), 0.0, params.max_sens_pA)),
                float(np.clip(max(0.0, -u_y), 0.0, params.max_sens_pA)),
            )
            for ch in range(N_CHANNELS):
                i_ext[v1_m_masks[ch]] += drives[ch]

        state, sp_j, phi_mean_j = step_fn(state, jnp.asarray(i_ext, dtype=jnp.float32))
        sp = np.asarray(sp_j, dtype=np.float64)
        total_spikes += np.sum(sp, axis=0)
        mean_phis.append(float(phi_mean_j))

        r_pfc = np.array([float(np.sum(sp[:, pfc_d_masks[ch]])) / (3.0 * params.dt_ctrl_s) for ch in range(N_CHANNELS)])
        r_filt = alpha_filt * r_filt + (1.0 - alpha_filt) * r_pfc
        if env.state == TrialState.ITI:
            act = np.zeros(2, dtype=np.float64)
        else:
            act = -params.motor_gain * np.array([r_filt[0] - r_filt[1], r_filt[2] - r_filt[3]], dtype=np.float64)

        obs, info = env.step(act)
        if info["state"] == TrialState.ACTIVE:
            active_r.append(float(info["r"]))
        if info["event"] == "COMPLETED":
            completed = True
            break

    dur_s = n_steps_run * params.dt_ctrl_s
    cell_rates = total_spikes / max(1e-9, dur_s)
    mean_active_err = float(np.mean(active_r)) if active_r else float(math.hypot(float(env.p[0]), float(env.p[1])))
    return {
        "seed": int(seed),
        "completed": bool(completed),
        "mean_active_error": mean_active_err,
        "final_radius": float(math.hypot(float(env.p[0]), float(env.p[1]))),
        "mean_exc_rate_hz": float(np.mean(cell_rates[net.is_exc])),
        "mean_phi_mV_per_ms": float(np.mean(mean_phis)) if mean_phis else 0.0,
    }


def _paired_contrast(a: list[float], b: list[float]) -> dict[str, Any]:
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    st = _summary_stats(d)
    st["p_sign_flip_exact"] = _exact_sign_flip_p(d)
    st["n_a_lt_b"] = int(np.sum(d < 0.0))
    st["n_a_gt_b"] = int(np.sum(d > 0.0))
    return st


def run_wp1_ablation(seeds: list[int] | None = None) -> dict[str, Any]:
    t0 = time.perf_counter()
    use_seeds = list(WP1_DEV_SEEDS_10 if seeds is None else seeds)
    params = LiteR1Params()
    net = build_adexeph_network("lite")
    n_steps = int(round((params.dt_ctrl_s * 1000.0) / params.dt_ms))
    ext_lambda = params.bg_rate_hz * params.dt_ms * 1e-3

    arms_cfg = [
        ("alpha_0", 0.0, "unipolar"),
        ("unipolar_002", 0.02, "unipolar"),
        ("diffusive_002", 0.02, "diffusive"),
    ]
    arm_results: dict[str, Any] = {}
    steppers: dict[str, tuple[Any, Any]] = {}
    for name, alpha, mode in arms_cfg:
        init_fn, step_fn = build_variant_stepper(
            net, n_steps=n_steps, dt_ms=params.dt_ms, alpha=alpha, mode=mode,
            ext_lambda=ext_lambda, ext_weight_nS=params.bg_weight_nS,
        )
        steppers[name] = (init_fn, step_fn)
        rows = [_run_one_episode(net, init_fn, step_fn, params, sd) for sd in use_seeds]
        arm_results[name] = {
            "alpha": alpha,
            "mode": mode,
            "completed_count": int(sum(r["completed"] for r in rows)),
            "n_seeds": len(rows),
            "mean_active_error": _summary_stats([r["mean_active_error"] for r in rows]),
            "mean_exc_rate_hz": _summary_stats([r["mean_exc_rate_hz"] for r in rows]),
            "mean_phi_mV_per_ms": _summary_stats([r["mean_phi_mV_per_ms"] for r in rows]),
            "per_seed": rows,
        }

    # Determinism repeat check on first seed for diffusive_002
    rep = _run_one_episode(net, *steppers["diffusive_002"], params, use_seeds[0])
    rep_diff = abs(rep["mean_active_error"] - arm_results["diffusive_002"]["per_seed"][0]["mean_active_error"])

    err = {k: [r["mean_active_error"] for r in arm_results[k]["per_seed"]] for k in arm_results}
    rate = {k: [r["mean_exc_rate_hz"] for r in arm_results[k]["per_seed"]] for k in arm_results}

    return {
        "schema_version": "jaxfne_research.wp1_ephaptic_ablation.v1",
        "roadmap_id": "WP-1",
        "tier": "lite",
        "n_neurons": int(net.n_neurons),
        "eph_cross_area_edges": int(net.eph_cross_area_edges),
        "seeds": use_seeds,
        "empirical_omission_data_accessed": False,
        "repeat_check_diffusive_max_abs_diff": float(rep_diff),
        "elapsed_s": float(time.perf_counter() - t0),
        "arms": arm_results,
        "paired_contrasts_active_error": {
            "unipolar_minus_alpha0": _paired_contrast(err["unipolar_002"], err["alpha_0"]),
            "diffusive_minus_alpha0": _paired_contrast(err["diffusive_002"], err["alpha_0"]),
            "diffusive_minus_unipolar": _paired_contrast(err["diffusive_002"], err["unipolar_002"]),
        },
        "paired_contrasts_exc_rate_hz": {
            "unipolar_minus_alpha0": _paired_contrast(rate["unipolar_002"], rate["alpha_0"]),
            "diffusive_minus_alpha0": _paired_contrast(rate["diffusive_002"], rate["alpha_0"]),
            "diffusive_minus_unipolar": _paired_contrast(rate["diffusive_002"], rate["unipolar_002"]),
        },
    }
