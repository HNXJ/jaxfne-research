"""Stage 3 — Rung 3 Embodied Shifting-Physics Closed-Loop Game.

Unstable-open-loop 2D balancing & target-tracking plant:
    q = [p, v, theta, omega],   u = [f_cart, tau_bal] in [-6, 6]^2

Controlled by a 100% frozen 3-layer MLP policy ``P0`` (trained on nominal
physics) augmented by ``jdna-learn`` with zero backprop through ``P0`` and zero
oracle knowledge of ``g_act`` or ``wind``:

- Phase 1 (``0..80``):   Nominal physics (``g_act = +1.0, wind = 0``)
- Phase 2 (``80..160``): Wind gust + ``2.5x`` actuator gain shift
- Phase 3 (``160..240``): Actuator polarity flip (``g_act = -1.0``) + steady
                         target runs interleaved with rare target-jump bursts
- Phase 4 (``240..320``): Return to nominal physics (revisit recovery)
"""

from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from .coupling import compute_series_spectral_radius
from .hdp_cascade import CorticalRunConfig, init_cortical_state, run_cortical_step
from .rung1_benchmark import DEV_SEEDS_8, _exact_sign_flip_p, _summary_stats

D_OBS = 8
D_ACT = 2
DT_PLANT = 0.05


def _init_policy_p0(seed: int) -> dict[str, jnp.ndarray]:
    """Initialize 3-layer MLP policy P0 (8 -> 32 -> 32 -> 2)."""
    rng = np.random.default_rng(seed)
    return {
        "w1": jnp.asarray(rng.normal(0.0, 0.35 / math.sqrt(D_OBS), (32, D_OBS)), dtype=jnp.float32),
        "b1": jnp.zeros((32,), dtype=jnp.float32),
        "w2": jnp.asarray(rng.normal(0.0, 0.35 / math.sqrt(32), (32, 32)), dtype=jnp.float32),
        "b2": jnp.zeros((32,), dtype=jnp.float32),
        "w3": jnp.asarray(rng.normal(0.0, 0.35 / math.sqrt(32), (D_ACT, 32)), dtype=jnp.float32),
        "b3": jnp.zeros((D_ACT,), dtype=jnp.float32),
    }


def _policy_forward(
    params: dict[str, jnp.ndarray],
    obs: jnp.ndarray,
    *,
    delta_u: jnp.ndarray | None = None,
    alpha: float = 1.0,
) -> jnp.ndarray:
    h1 = jnp.tanh(params["w1"] @ obs + params["b1"])
    h2 = jnp.tanh(params["w2"] @ h1 + params["b2"])
    u = params["w3"] @ h2 + params["b3"]
    if delta_u is not None:
        u = u + alpha * delta_u
    return jnp.clip(u, -6.0, 6.0)


def _nominal_lqr_teacher(obs: jnp.ndarray) -> jnp.ndarray:
    """Stable PD/LQR teacher used ONLY during Phase-0 pretraining of frozen P0."""
    err_p, v, th, om = obs[0], obs[1], obs[2], obs[3]
    u0 = -2.2 * err_p - 1.7 * v
    u1 = -4.2 * th - 1.8 * om
    return jnp.clip(jnp.stack([u0, u1]), -6.0, 6.0)


def pretrain_policy_p0(seed: int, n_steps: int = 160) -> dict[str, jnp.ndarray]:
    """Train nominal policy P0 on clean physics; 100% frozen thereafter."""
    params = _init_policy_p0(seed + 303)
    rng = np.random.default_rng(seed + 404)
    obs_batch = jnp.asarray(rng.normal(0.0, 0.85, (n_steps, 64, D_OBS)), dtype=jnp.float32)

    def loss_fn(p, b_obs):
        u_pred = jax.vmap(lambda o: _policy_forward(p, o))(b_obs)
        u_tgt = jax.vmap(_nominal_lqr_teacher)(b_obs)
        return jnp.mean((u_pred - u_tgt) ** 2)

    grad_fn = jax.jit(jax.value_and_grad(loss_fn))
    lr = 0.08
    for s in range(n_steps):
        _, g = grad_fn(params, obs_batch[s])
        params = jax.tree_util.tree_map(lambda w, dw: w - lr * jnp.clip(dw, -2.0, 2.0), params, g)
    return params


def verify_policy_zero_harm(params: dict[str, jnp.ndarray], obs: jnp.ndarray) -> dict[str, float]:
    u0 = _policy_forward(params, obs)
    u_a0 = _policy_forward(params, obs, delta_u=jnp.array([2.5, -1.7], dtype=jnp.float32), alpha=0.0)
    diff = float(jnp.max(jnp.abs(u0 - u_a0)))
    return {"max_abs_diff": diff, "exact_identity": float(diff == 0.0)}


def _plant_step(
    q: jnp.ndarray,
    u: jnp.ndarray,
    g_act: jnp.ndarray,
    wind: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Advance unstable 2D balancing + tracking plant; soft-reset on crash."""
    p, v, th, om = q[0], q[1], q[2], q[3]
    u_eff = jnp.clip(g_act * u, -8.0, 8.0)
    acc_p = u_eff[0] + wind - 0.15 * v
    acc_th = 2.6 * jnp.sin(th) + u_eff[1] - 0.12 * om + 0.35 * wind

    v_n = v + DT_PLANT * acc_p
    p_n = p + DT_PLANT * v_n
    om_n = om + DT_PLANT * acc_th
    th_n = th + DT_PLANT * om_n
    q_raw = jnp.stack([p_n, v_n, th_n, om_n])

    crashed = (jnp.abs(p_n) > 4.0) | (jnp.abs(th_n) > 1.2)
    q_next = jnp.where(crashed, jnp.zeros((4,), dtype=jnp.float32), q_raw)
    return q_next, crashed.astype(jnp.float32)


def _generate_episode_schedule(seed: int, t_total: int = 320) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed + 505)
    g_act = np.ones((t_total,), dtype=np.float32)
    wind = np.zeros((t_total,), dtype=np.float32)
    target_p = np.zeros((t_total,), dtype=np.float32)
    phases = np.zeros((t_total,), dtype=np.int32)
    is_jump = np.zeros((t_total,), dtype=np.float32)

    for t in range(t_total):
        if t < 80:
            phases[t] = 0
            g_act[t] = 1.0
            wind[t] = 0.0
            target_p[t] = 0.35 * math.sin(2.0 * math.pi * t / 40.0)
        elif t < 160:
            phases[t] = 1
            g_act[t] = 2.5
            wind[t] = 1.65
            target_p[t] = 0.55 * math.sin(2.0 * math.pi * t / 32.0)
        elif t < 240:
            phases[t] = 2
            g_act[t] = -1.0
            wind[t] = 0.35
            if (t % 20) in (0, 1):
                target_p[t] = float(rng.choice([-1.1, 1.1]))
                is_jump[t] = 1.0
            else:
                target_p[t] = 0.25
        else:
            phases[t] = 3
            g_act[t] = 1.0
            wind[t] = 0.0
            target_p[t] = 0.35 * math.sin(2.0 * math.pi * t / 40.0)

    return {
        "g_act": g_act,
        "wind": wind,
        "target_p": target_p,
        "phases": phases,
        "is_jump": is_jump,
    }


def _make_obs(q: jnp.ndarray, tgt_p: jnp.ndarray, u_prev: jnp.ndarray) -> jnp.ndarray:
    return jnp.array(
        [q[0] - tgt_p, q[1], q[2], q[3], tgt_p, u_prev[0] / 6.0, u_prev[1] / 6.0, 1.0],
        dtype=jnp.float32,
    )


def _efference_copy_error(
    q_prev: jnp.ndarray,
    q_curr: jnp.ndarray,
    u_prev: jnp.ndarray,
    tgt_p: jnp.ndarray,
    crashed: jnp.ndarray,
) -> jnp.ndarray:
    """Strictly causal self-supervised residual (zero oracle of g_act/wind!).

    Combines desired stabilizing action direction with observed outcome error so
    a polarity flip (g_act = -1) immediately reverses the efference-copy error.
    """
    obs_prev = _make_obs(q_prev, tgt_p, u_prev)
    u_des = _nominal_lqr_teacher(obs_prev)
    dv = (q_curr[1] - q_prev[1]) / DT_PLANT
    dom = (q_curr[3] - q_prev[3]) / DT_PLANT
    # Expected nominal accelerations vs observed (divided by safe |u_prev| floor)
    sign_p = jnp.tanh(dv * u_prev[0] * 0.45)
    sign_th = jnp.tanh((dom - 2.6 * jnp.sin(q_prev[2])) * u_prev[1] * 0.45)
    inferred_sign = jnp.where(
        jnp.abs(u_prev) > 0.25,
        jnp.sign(jnp.stack([sign_p, sign_th]) + 1e-4),
        jnp.ones((2,), dtype=jnp.float32),
    )
    # Zero residual when crashed (soft reset discontinuous jump)
    err = jnp.where(crashed > 0.5, jnp.zeros((2,), dtype=jnp.float32), inferred_sign * u_des - u_prev)
    return jnp.clip(err, -6.0, 6.0)


def _run_game_arm(
    p0: dict[str, jnp.ndarray],
    sched: dict[str, np.ndarray],
    arm: str,
    seed: int,
    *,
    b2_eta: float = 0.75,
    b2_lam: float = 0.96,
    static_dw: jnp.ndarray | None = None,
) -> dict[str, Any]:
    g_arr = jnp.asarray(sched["g_act"])
    w_arr = jnp.asarray(sched["wind"])
    tp_arr = jnp.asarray(sched["target_p"])

    use_cortex = arm not in ("B0_frozen_P0", "B1_static_adapter", "B2_deltanet")
    base_kw = dict(
        n_substeps=20,
        n_pops=D_OBS,
        n_in=D_OBS,
        n_out=D_ACT,
        lr_fast=0.95,
        lr_consol=0.06,
        fast_homeo_alpha=0.55,
        pr_silence_thresh=0.18,
        pr_silence_slope=12.0,
        enable_reinstatement=True,
        lambda_fast=0.95,
    )
    if arm == "B3_rate_PR":
        cfg = CorticalRunConfig(mode="rate", **base_kw)
    elif arm == "N_ctx_ctc":
        cfg = CorticalRunConfig(mode="spiking_ctc", **base_kw)
    elif arm == "N_ctx_ctc_no_osc":
        cfg = CorticalRunConfig(mode="spiking_ctc_scrambled", **base_kw)
    elif arm == "N_ctx_no_H":
        cfg = CorticalRunConfig(mode="spiking_ctc", enable_homeostasis=False, **base_kw)
    elif arm == "N_ctx_no_cascade":
        cfg = CorticalRunConfig(mode="spiking_ctc", enable_cascade=False, **base_kw)
    elif arm == "N_ctx_no_PR":
        cfg = CorticalRunConfig(mode="spiking_ctc", enable_pr_feedback=False, **base_kw)
    else:
        cfg = CorticalRunConfig(mode="rate", **base_kw)

    st0 = init_cortical_state(cfg, seed=seed)
    w_b2_0 = jnp.zeros((D_ACT, D_OBS), dtype=jnp.float32)
    q0 = jnp.array([0.1, 0.0, 0.05, 0.0], dtype=jnp.float32)
    u0 = jnp.zeros((D_ACT,), dtype=jnp.float32)
    init_carry = (q0, u0, w_b2_0, st0)

    def step_fn(carry, item):
        q, u_prev, w_b2, st = carry
        g_t, wind_t, tp_t = item
        obs = _make_obs(q, tp_t, u_prev)

        if arm == "B0_frozen_P0":
            du = jnp.zeros((D_ACT,), dtype=jnp.float32)
            wr = jnp.asarray(0.0, dtype=jnp.float32)
        elif arm == "B1_static_adapter":
            du = (static_dw @ obs) if static_dw is not None else jnp.zeros((D_ACT,), dtype=jnp.float32)
            wr = jnp.asarray(0.0, dtype=jnp.float32)
        elif arm == "B2_deltanet":
            du = w_b2 @ obs
            wr = jnp.asarray(1.0, dtype=jnp.float32)
        else:
            h_scale = jnp.maximum(st.h_norm, 0.35) if cfg.enable_homeostasis else 1.0
            x_eff = (obs / h_scale) * (0.65 + 0.35 * st.stp_x)
            eff_slow = (
                st.g_slow * st.z_slow
                if (cfg.enable_cascade and cfg.enable_reinstatement)
                else (st.z_slow if cfg.enable_cascade else 0.0)
            )
            du = (st.w_fast + eff_slow) @ x_eff
            wr = jnp.asarray(0.0, dtype=jnp.float32)

        u = _policy_forward(p0, obs, delta_u=du, alpha=1.0)
        q_next, crashed = _plant_step(q, u, g_t, wind_t)
        track_err = jnp.sqrt((q_next[0] - tp_t) ** 2 + q_next[2] ** 2)
        ripple = jnp.mean(jnp.abs(u - u_prev))

        # Strictly causal efference-copy residual (observed AFTER plant step)
        ec_err = _efference_copy_error(q, q_next, u, tp_t, crashed)

        if arm == "B2_deltanet":
            denom = jnp.sum(obs * obs) + 0.5
            w_b2_n = b2_lam * (w_b2 + (b2_eta / denom) * jnp.outer(ec_err, obs))
            w_b2_n = jnp.clip(w_b2_n, -4.5, 4.5)
            st_n = st
            sp_in = jnp.asarray(0.0, dtype=jnp.float32)
            coinc = jnp.asarray(0.0, dtype=jnp.float32)
        elif use_cortex:
            st_n, diag = run_cortical_step(st, obs, ec_err / 6.0, cfg)
            w_b2_n = w_b2
            wr = diag["active_write"]
            sp_in = diag["mean_sp_in"]
            coinc = diag["stdp_coinc"]
        else:
            w_b2_n = w_b2
            st_n = st
            sp_in = jnp.asarray(0.0, dtype=jnp.float32)
            coinc = jnp.asarray(0.0, dtype=jnp.float32)

        return (q_next, u, w_b2_n, st_n), (track_err, crashed, ripple, wr, sp_in, coinc)

    _, out = jax.lax.scan(step_fn, init_carry, (g_arr, w_arr, tp_arr))
    terr, crash, rip, wr, sp_in, coinc = [np.asarray(v) for v in out]
    return {
        "track_err": terr,
        "crashed": crash,
        "ripple": rip,
        "wr": wr,
        "mean_sp_in": float(np.mean(sp_in)),
        "mean_stdp_coinc": float(np.mean(coinc)),
    }


def _game_metrics(res: dict[str, Any], phases: np.ndarray, is_jump: np.ndarray) -> dict[str, float]:
    terr = res["track_err"]
    crash = res["crashed"]
    p3 = phases == 2
    p3_steady = p3 & (is_jump < 0.5)
    return {
        "survival_rate": float(1.0 - np.mean(crash)),
        "crashes_total": float(np.sum(crash)),
        "survival_p1_nominal": float(1.0 - np.mean(crash[phases == 0])),
        "rmse_overall": float(np.sqrt(np.mean(terr ** 2))),
        "rmse_p1_nominal": float(np.sqrt(np.mean(terr[phases == 0] ** 2))),
        "rmse_p2_wind_gain25": float(np.sqrt(np.mean(terr[phases == 1] ** 2))),
        "rmse_p3_flip": float(np.sqrt(np.mean(terr[p3] ** 2))),
        "rmse_p4_revisit_first20": float(np.sqrt(np.mean(terr[240:260] ** 2))),
        "control_ripple": float(np.mean(res["ripple"])),
        "write_rate_p3_steady": float(np.mean(res["wr"][p3_steady])),
    }


def run_rung3_game_suite(seeds: tuple[int, ...] = DEV_SEEDS_8) -> dict[str, Any]:
    """Run complete Rung 3 embodied shifting-physics game suite across dev seeds."""
    arms = (
        "B0_frozen_P0",
        "B1_static_adapter",
        "B2_deltanet",
        "B3_rate_PR",
        "N_ctx_ctc",
        "N_ctx_ctc_no_osc",
        "N_ctx_no_H",
        "N_ctx_no_cascade",
        "N_ctx_no_PR",
    )
    per_arm_rows: dict[str, list[dict[str, float]]] = {a: [] for a in arms}
    per_arm_bio: dict[str, list[dict[str, float]]] = {
        a: [] for a in ("B3_rate_PR", "N_ctx_ctc", "N_ctx_ctc_no_osc", "N_ctx_no_H", "N_ctx_no_cascade", "N_ctx_no_PR")
    }

    p0 = pretrain_policy_p0(seeds[0], n_steps=160)
    sched0 = _generate_episode_schedule(seeds[0])

    # Transparent non-strawman grid-tune for B2 DeltaNet on seed[0].
    best_b2 = (0.75, 0.96)
    best_rmse = float("inf")
    for eta, lam in ((0.40, 0.95), (0.75, 0.96), (1.20, 0.95), (1.80, 0.92)):
        r = _run_game_arm(p0, sched0, "B2_deltanet", seeds[0], b2_eta=eta, b2_lam=lam)
        val = float(np.sqrt(np.mean(r["track_err"] ** 2)))
        if val < best_rmse:
            best_rmse = val
            best_b2 = (eta, lam)

    static_dw = jnp.zeros((D_ACT, D_OBS), dtype=jnp.float32)

    for seed in seeds:
        sched = _generate_episode_schedule(seed)
        phases = sched["phases"]
        jumps = sched["is_jump"]
        for arm in arms:
            res = _run_game_arm(
                p0,
                sched,
                arm,
                seed,
                b2_eta=best_b2[0],
                b2_lam=best_b2[1],
                static_dw=static_dw,
            )
            per_arm_rows[arm].append(_game_metrics(res, phases, jumps))
            if arm in per_arm_bio:
                per_arm_bio[arm].append({"mean_sp_in": res["mean_sp_in"], "mean_stdp_coinc": res["mean_stdp_coinc"]})

    metric_keys = list(per_arm_rows["B0_frozen_P0"][0].keys())
    summary: dict[str, Any] = {}
    for arm in arms:
        summary[arm] = {mk: _summary_stats([row[mk] for row in per_arm_rows[arm]]) for mk in metric_keys}
        if arm in per_arm_bio:
            for bk in ("mean_sp_in", "mean_stdp_coinc"):
                summary[arm][bk] = _summary_stats([b[bk] for b in per_arm_bio[arm]])

    def _contrast(a: str, b: str, metric: str) -> dict[str, float]:
        d = np.array([r[metric] for r in per_arm_rows[a]]) - np.array([r[metric] for r in per_arm_rows[b]])
        return {**_summary_stats(d.tolist()), "p_sign_flip": _exact_sign_flip_p(d)}

    def _bio_contrast(a: str, b: str, key: str) -> dict[str, float]:
        d = np.array([x[key] for x in per_arm_bio[a]]) - np.array([x[key] for x in per_arm_bio[b]])
        return {**_summary_stats(d.tolist()), "p_sign_flip": _exact_sign_flip_p(d)}

    contrasts = {
        "N_ctx_ctc_minus_B0_rmse": _contrast("N_ctx_ctc", "B0_frozen_P0", "rmse_overall"),
        "N_ctx_ctc_minus_B0_crashes": _contrast("N_ctx_ctc", "B0_frozen_P0", "crashes_total"),
        "N_ctx_ctc_minus_B2_rmse": _contrast("N_ctx_ctc", "B2_deltanet", "rmse_overall"),
        "N_ctx_ctc_minus_no_osc_rmse": _contrast("N_ctx_ctc", "N_ctx_ctc_no_osc", "rmse_overall"),
        "N_ctx_ctc_minus_no_osc_stdp_coinc": _bio_contrast("N_ctx_ctc", "N_ctx_ctc_no_osc", "mean_stdp_coinc"),
        "N_ctx_ctc_minus_no_PR_write_rate_p3_steady": _contrast("N_ctx_ctc", "N_ctx_no_PR", "write_rate_p3_steady"),
        "N_ctx_ctc_minus_no_osc_mean_sp_in": _bio_contrast("N_ctx_ctc", "N_ctx_ctc_no_osc", "mean_sp_in"),
    }

    th1_zero = verify_policy_zero_harm(p0, jnp.ones((D_OBS,), dtype=jnp.float32) * 0.3)
    th1_ser = compute_series_spectral_radius(p0, (0.12, 0.12, 0.12), 0.35, l_phi=0.25)

    return {
        "schema": "jomission.jdna_learn.stage3_rung3_game.v1",
        "dev_seeds": list(seeds),
        "n_seeds": len(seeds),
        "b2_deltanet_tuned": {"eta": best_b2[0], "lam": best_b2[1], "tuning_seed": int(seeds[0])},
        "theorem1_checks": {"zero_harm_identity": th1_zero, "series_spectral_radius": th1_ser},
        "summary": summary,
        "paired_contrasts": contrasts,
    }
