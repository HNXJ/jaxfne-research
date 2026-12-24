"""Fixation experimental readiness: trace vs. behavioral optimum, delay-eligibility phase, engaged homeostasis, and FHB/UUB/GAS."""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from jomission.fixation_boat.env import (
    FixationBoatConfig,
    FixationBoatEnv,
    dev_starts_2025,
)
from jomission.fixation_boat.plasticity_learning import _evaluate_learned_policy
from jomission.fixation_boat.theory import critical_loop_delay_s


def _guard_seed(seed: int) -> None:
    if int(seed) == 2026:
        raise ValueError("Held-out seed 2026 is locked and must never be used.")
    if int(seed) == 1377:
        raise ValueError(
            "Held-out seed 1377 is locked (docs/AUTHORITY_RULING_2026-12-22_FIXATION_HELDOUT_SEED.md)."
        )


def critical_delay_pure_proportional_s(kp: float, beta: float = 0.5) -> float:
    """Exact critical delay tau_max (s) for s^2 + beta*s + kp*exp(-s*tau) = 0."""
    if kp <= 0.0:
        return float("inf")
    w2 = 0.5 * (-beta * beta + math.sqrt(beta**4 + 4.0 * kp * kp))
    if w2 <= 0.0:
        return float("inf")
    w = math.sqrt(w2)
    return float(math.atan2(beta, w) / w)


def _classify_learning_outcome(kp_eff: float, acq: float, occ: float) -> str:
    if kp_eff <= 0.05:
        return "NO_GAIN"
    if acq < 0.50:
        return "GAIN_POSITIVE_LOW_ACQ"
    if occ < 0.25:
        return "ACQUISITION_WITHOUT_DWELL"
    return "SUSTAINED_FIXATION"


def _run_case2_rate_learner_cross_iti(
    *,
    eta: float,
    tau_e_s: float,
    delay_steps: int,
    n_episodes: int,
    use_homeostasis: bool,
    w_row_cap: float | None,
    seed: int = 2025,
) -> dict[str, Any]:
    """Train 4x4 opponent-decoded Case 2 rate circuit with cross-episode ITI eligibility bleed-through."""
    _guard_seed(seed)
    rng = np.random.default_rng(seed)
    W = np.full((4, 4), 0.05, dtype=np.float64)
    cfg = FixationBoatConfig(
        dt_s=0.02,
        beta=0.5,
        restoring_k=0.0,
        iti_ms=2000.0,
        active_duration_s=1.0,
        case="case2",
        start_iti=False,
    )
    starts = dev_starts_2025(n_starts=20, radius=5.0)
    dt = cfg.dt_s
    t_iti_s = cfg.iti_ms / 1000.0
    alpha_e = dt / max(tau_e_s, dt)
    iti_bleed_factor = math.exp(-t_iti_s / max(tau_e_s, 1e-6))

    elig = np.zeros_like(W)
    r_bar = 0.0
    total_updates = 0
    capped_updates = 0
    max_row_norm_seen = float(np.max(np.linalg.norm(W, axis=1)))

    for ep in range(n_episodes):
        p0 = starts[ep % len(starts)]
        env = FixationBoatEnv(cfg)
        obs = env.reset(p0)
        obs_hist = [obs.copy()] * (delay_steps + 1)
        prev_r = float(math.hypot(float(p0[0]), float(p0[1])))

        for _ in range(150):
            obs_del = obs_hist[0]
            xi = rng.normal(0.0, 0.8, size=4)
            rates = np.maximum(0.0, W @ obs_del + xi)
            act = np.clip(np.array([rates[0] - rates[2], rates[1] - rates[3]], dtype=np.float64), -6.0, 6.0)
            obs, info = env.step(act)
            obs_hist.pop(0)
            obs_hist.append(obs.copy())

            r_now = float(info["r"])
            post_exp = rates - np.maximum(0.0, W @ obs_del)
            elig = (1.0 - alpha_e) * elig + alpha_e * np.outer(post_exp, obs_del)

            if eta > 0.0:
                raw_rew = (prev_r - r_now) / dt
                r_bar = 0.95 * r_bar + 0.05 * raw_rew
                mod = raw_rew - r_bar
                W = np.clip(W + eta * dt * mod * elig, 0.0, 5.0)
                total_updates += 1
                if use_homeostasis and w_row_cap is not None:
                    row_norms = np.linalg.norm(W, axis=1, keepdims=True)
                    if bool(np.any(row_norms > w_row_cap)):
                        capped_updates += 1
                    scale = np.minimum(1.0, w_row_cap / np.maximum(row_norms, 1e-12))
                    W = W * scale
                max_row_norm_seen = max(max_row_norm_seen, float(np.max(np.linalg.norm(W, axis=1))))
            prev_r = r_now

        # Carry eligibility across episode boundary with exact ITI exponential decay
        elig *= iti_bleed_factor

    ev = _evaluate_learned_policy(W, case="case2", starts=starts, cfg=cfg)
    tau_max_learned = critical_delay_pure_proportional_s(max(ev["kp_eff_restoring"], 0.0), beta=cfg.beta)
    return {
        **ev,
        "tau_max_at_learned_kp_s": None if math.isinf(tau_max_learned) else float(tau_max_learned),
        "cap_engagement_fraction": float(capped_updates / max(1, total_updates)),
        "max_row_norm_seen": float(max_row_norm_seen),
        "final_max_row_norm": float(np.max(np.linalg.norm(W, axis=1))),
    }


def analyze_eligibility_trace_vs_behavior(seed: int = 2025) -> dict[str, Any]:
    """Derive exact analytical trace optimum tau_e** and compare against behavioral sweep."""
    _guard_seed(seed)
    tau_loop = 0.06
    t_iti = 2.0
    x = t_iti / tau_loop
    log_term = math.log(1.0 + x)
    tau_star_star = t_iti / log_term
    u_star = 1.0 / tau_star_star

    j_opt = math.exp(-tau_loop * u_star) * (1.0 - math.exp(-t_iti * u_star))
    j_prime_u = (-tau_loop + (tau_loop + t_iti) * math.exp(-t_iti * u_star)) * math.exp(-tau_loop * u_star)
    j_double_prime_u = -tau_loop * t_iti * math.exp(-tau_loop * u_star)

    # Closed-form sensitivities
    d_tau_d_loop = (t_iti * t_iti) / (tau_loop * (tau_loop + t_iti) * log_term * log_term)
    d_tau_d_iti = (log_term - t_iti / (tau_loop + t_iti)) / (log_term * log_term)

    eps = 1e-6
    fd_loop = (
        (t_iti / math.log(1.0 + t_iti / (tau_loop + eps))) - (t_iti / math.log(1.0 + t_iti / (tau_loop - eps)))
    ) / (2.0 * eps)
    fd_iti = (
        ((t_iti + eps) / math.log(1.0 + (t_iti + eps) / tau_loop))
        - ((t_iti - eps) / math.log(1.0 + (t_iti - eps) / tau_loop))
    ) / (2.0 * eps)

    tau_grid = [0.01, 0.02, 0.04, 0.08, 0.15, 0.25, 0.40, 0.5656, 0.80, 1.20, 2.00, 3.00]
    sweep = []
    for te in tau_grid:
        res = _run_case2_rate_learner_cross_iti(
            eta=0.25,
            tau_e_s=te,
            delay_steps=3,
            n_episodes=160,
            use_homeostasis=False,
            w_row_cap=None,
            seed=seed,
        )
        phase = _classify_learning_outcome(res["kp_eff_restoring"], res["acquisition_rate"], res["mean_occupancy"])
        sweep.append({
            "tau_e_s": te,
            "kp_eff_restoring": res["kp_eff_restoring"],
            "acquisition_rate": res["acquisition_rate"],
            "mean_occupancy": res["mean_occupancy"],
            "mean_final_r": res["mean_final_r"],
            "tau_max_at_learned_kp_s": res["tau_max_at_learned_kp_s"],
            "outcome_class": phase,
        })

    gain_opt = max(sweep, key=lambda r: r["kp_eff_restoring"])
    acq_opt = max(sweep, key=lambda r: (r["acquisition_rate"], r["mean_occupancy"]))
    occ_opt = max(sweep, key=lambda r: (r["mean_occupancy"], r["acquisition_rate"]))

    return {
        "seed_used": seed,
        "held_out_seed_2026_touched": False,
        "analytical_trace_optimum": {
            "tau_loop_s": tau_loop,
            "t_iti_s": t_iti,
            "tau_e_double_star_s": float(tau_star_star),
            "j_clean_at_opt": float(j_opt),
            "first_order_residual_j_prime_u": float(j_prime_u),
            "second_order_j_double_prime_u": float(j_double_prime_u),
            "d_tau_e_d_tau_loop": float(d_tau_d_loop),
            "d_tau_e_d_tau_loop_fd_err": float(abs(d_tau_d_loop - fd_loop)),
            "d_tau_e_d_t_iti": float(d_tau_d_iti),
            "d_tau_e_d_t_iti_fd_err": float(abs(d_tau_d_iti - fd_iti)),
        },
        "behavioral_sweep": sweep,
        "optima_comparison": {
            "tau_e_trace_opt_s": float(tau_star_star),
            "tau_e_gain_opt_s": float(gain_opt["tau_e_s"]),
            "tau_e_acq_opt_s": float(acq_opt["tau_e_s"]),
            "tau_e_occ_opt_s": float(occ_opt["tau_e_s"]),
            "gain_vs_trace_ratio": float(gain_opt["tau_e_s"] / tau_star_star),
            "occ_vs_trace_ratio": float(occ_opt["tau_e_s"] / tau_star_star),
        },
    }


def predict_delay_eligibility_phase(seed: int = 2025) -> dict[str, Any]:
    """2D prospective phase diagram over (tau_loop, tau_e) linking delay stability and fixation success."""
    _guard_seed(seed)
    tau_loops = [0.02, 0.06, 0.12, 0.24, 0.40]
    tau_es = [0.02, 0.08, 0.20, 0.40, 0.80, 2.00]
    t_iti = 2.0

    cells = []
    for tl in tau_loops:
        delay_steps = int(round(tl / 0.02))
        trace_opt = t_iti / math.log(1.0 + t_iti / tl)
        for te in tau_es:
            res = _run_case2_rate_learner_cross_iti(
                eta=0.25,
                tau_e_s=te,
                delay_steps=delay_steps,
                n_episodes=140,
                use_homeostasis=False,
                w_row_cap=None,
                seed=seed,
            )
            tmax = res["tau_max_at_learned_kp_s"]
            delay_stable = True if tmax is None else bool(tl < tmax)
            cells.append({
                "tau_loop_s": tl,
                "delay_steps": delay_steps,
                "tau_e_s": te,
                "trace_opt_tau_e_s": float(trace_opt),
                "kp_eff_restoring": res["kp_eff_restoring"],
                "acquisition_rate": res["acquisition_rate"],
                "mean_occupancy": res["mean_occupancy"],
                "tau_max_at_learned_kp_s": tmax,
                "delay_stable": delay_stable,
                "phase_label": _classify_learning_outcome(
                    res["kp_eff_restoring"], res["acquisition_rate"], res["mean_occupancy"]
                ),
            })

    return {
        "seed_used": seed,
        "held_out_seed_2026_touched": False,
        "tau_loops_s": tau_loops,
        "tau_es_s": tau_es,
        "cells": cells,
        "prospective_falsifiers": [
            "F-FIX-PHASE-1: At fast tau_e=0.02s, behavioral acquisition and occupancy remain degraded (acq < 0.50, occ < 0.25) and fail to track the shifting tau_e**(tau_loop) ridge even when delayed RPE correlations transiently inflate raw kp_eff.",
            "F-FIX-PHASE-2: Positive learned gain (kp_eff > 0.05) can occur without sustained fixation dwell (occ < 0.25) when kp_eff is uncoordinated off-diagonally or when tau_loop approaches or exceeds tau_max(kp_eff, 0, beta) (pure-P limit; cortical kd > 0 shifts tau_max).",
            "F-FIX-PHASE-3: Behavioral acquisition and occupancy peak inside the joint lag-bridging and delay-stable window, collapsing at large tau_e >= 2.0s due to cross-episode ITI bleed-through.",
        ],
    }


def qualify_engaged_homeostasis(seed: int = 2025) -> dict[str, Any]:
    """Qualify homeostasis under high learning rate where the row-norm constraint actually engages."""
    _guard_seed(seed)
    specs = [
        ("H0_unconstrained_high_eta", False, None),
        ("H1_unengaged_control_cap", True, 10.0),
        ("H2_engaged_stabilizing_cap", True, 0.60),
        ("H3_overtight_cap_failure", True, 0.15),
    ]
    out: dict[str, Any] = {}
    for name, use_h, cap in specs:
        out[name] = {
            "use_homeostasis": use_h,
            "w_row_cap": cap,
            **_run_case2_rate_learner_cross_iti(
                eta=0.80,
                tau_e_s=0.40,
                delay_steps=3,
                n_episodes=160,
                use_homeostasis=use_h,
                w_row_cap=cap,
                seed=seed,
            ),
        }
    return {
        "seed_used": seed,
        "held_out_seed_2026_touched": False,
        "eta": 0.80,
        "tau_e_s": 0.40,
        "n_episodes": 160,
        "conditions": out,
    }


def _simulate_unboxed_regime(
    *,
    kp: float,
    kd: float,
    beta: float,
    tau_s: float,
    u_max: float | None,
    a0: float,
    p0: tuple[float, float],
    horizons_s: list[float],
    dt: float = 0.02,
) -> dict[str, Any]:
    max_t = max(horizons_s)
    n_steps = int(round(max_t / dt))
    delay_steps = int(round(tau_s / dt))
    p = np.array(p0, dtype=np.float64)
    v = np.zeros(2, dtype=np.float64)
    p_hist = [p.copy()] * (delay_steps + 1)
    v_hist = [v.copy()] * (delay_steps + 1)

    checkpoints = {int(round(h / dt)): h for h in horizons_s}
    max_r_so_far = float(np.linalg.norm(p))
    out_horizons: dict[str, Any] = {}

    for step in range(1, n_steps + 1):
        p_del = p_hist[0]
        v_del = v_hist[0]
        u = -kp * p_del - kd * v_del + np.array([a0, 0.0], dtype=np.float64)
        if u_max is not None:
            u = np.clip(u, -u_max, u_max)
        v_next = v + dt * (-beta * v + u)
        p_next = p + 0.5 * dt * (v + v_next)
        p, v = p_next, v_next
        p_hist.pop(0)
        p_hist.append(p.copy())
        v_hist.pop(0)
        v_hist.append(v.copy())
        r_now = float(np.linalg.norm(p))
        if r_now > max_r_so_far:
            max_r_so_far = r_now
        if step in checkpoints:
            h = checkpoints[step]
            out_horizons[f"T_{int(h)}s"] = {
                "horizon_s": h,
                "max_r": float(max_r_so_far),
                "final_r": r_now,
                "final_speed": float(np.linalg.norm(v)),
            }
    return out_horizons


def distinguish_fhb_uub_gas() -> dict[str, Any]:
    """Separate Global Asymptotic Stability (GAS), Uniform Ultimate Boundedness (UUB), and Finite-Horizon Boundedness (FHB)."""
    horizons = [10.0, 50.0, 200.0]
    tau_max_pd = critical_loop_delay_s(1.5, 1.2, 0.5)
    regimes = {
        "GAS_damped_pd": {
            "classification": "GAS",
            "description": "Linearly & globally asymptotically stable delayed PD (tau=0.04s < tau_max=0.8048s).",
            "horizons": _simulate_unboxed_regime(
                kp=1.5, kd=1.2, beta=0.5, tau_s=0.04, u_max=None, a0=0.0, p0=(5.0, 0.0), horizons_s=horizons
            ),
        },
        "UUB_saturated_limit_cycle": {
            "classification": "UUB_NOT_GAS",
            "description": "Delayed unstable linear loop (tau=1.05s > tau_max) with actuator saturation |u|<=6.0, unboxed: finite T-independent ceiling.",
            "horizons": _simulate_unboxed_regime(
                kp=1.5, kd=1.2, beta=0.5, tau_s=1.05, u_max=6.0, a0=0.0, p0=(5.0, 0.0), horizons_s=horizons
            ),
        },
        "FHB_only_slow_bias_drift": {
            "classification": "FHB_ONLY_UNBOUNDED",
            "description": "Open-loop slow bias drift (a0=0.08, kp=0, unboxed): inside r<10 at T=10s, grows linearly unbounded at 50s and 200s.",
            "horizons": _simulate_unboxed_regime(
                kp=0.0, kd=0.0, beta=0.5, tau_s=0.0, u_max=None, a0=0.08, p0=(0.0, 0.0), horizons_s=horizons
            ),
        },
        "FHB_only_weak_exp_instability": {
            "classification": "FHB_ONLY_UNBOUNDED",
            "description": "Weakly unstable delayed PD (tau=0.83s > tau_max=0.8048s, unsaturated, unboxed): r<1 at T=10s, diverges exponentially by 200s.",
            "horizons": _simulate_unboxed_regime(
                kp=1.5, kd=1.2, beta=0.5, tau_s=0.83, u_max=None, a0=0.0, p0=(0.1, 0.0), horizons_s=horizons
            ),
        },
    }
    return {
        "tau_max_nominal_pd_s": float(tau_max_pd),
        "horizons_s": horizons,
        "regimes": regimes,
    }
