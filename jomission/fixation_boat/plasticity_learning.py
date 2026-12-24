"""Three-factor eligibility plasticity theory, two-sided tau_e window, and zero-sim rate learner."""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from jomission.fixation_boat.env import (
    FixationBoatConfig,
    FixationBoatEnv,
    TrialState,
    dev_starts_2025,
)


def eligibility_two_sided_window(
    tau_loop_s: float = 0.06,
    iti_ms: float = 2000.0,
) -> dict[str, Any]:
    """Exact two-sided eligibility window balancing loop-lag survival vs. ITI bleed-through."""
    t_iti_s = float(iti_ms) / 1000.0
    # J_clean(tau_e) = exp(-tau_loop / tau_e) * (1 - exp(-T_ITI / tau_e))
    # Setting d/d(1/tau_e) J_clean = 0 yields exact analytical optimum:
    tau_opt_exact = t_iti_s / math.log(1.0 + t_iti_s / float(tau_loop_s))

    taus = np.logspace(math.log10(0.005), math.log10(5.0), 80)
    curve = []
    admissible = []
    for te in taus:
        t_val = float(te)
        s_lag = math.exp(-tau_loop_s / t_val)
        b_iti = math.exp(-t_iti_s / t_val)
        j_clean = s_lag * (1.0 - b_iti)
        if s_lag >= 0.70 and b_iti <= 0.10:
            admissible.append(t_val)
        curve.append(
            {
                "tau_e_s": t_val,
                "lag_survival": s_lag,
                "iti_bleed": b_iti,
                "net_clean_efficiency": j_clean,
            }
        )

    return {
        "tau_loop_s": tau_loop_s,
        "t_iti_s": t_iti_s,
        "tau_e_double_star_exact_s": float(tau_opt_exact),
        "j_clean_at_exact_opt": float(
            math.exp(-tau_loop_s / tau_opt_exact) * (1.0 - math.exp(-t_iti_s / tau_opt_exact))
        ),
        "admissible_window_s": [min(admissible), max(admissible)] if admissible else None,
        "curve": curve,
    }


def _evaluate_learned_policy(
    W: np.ndarray,
    *,
    case: str,
    starts: list[np.ndarray],
    cfg: FixationBoatConfig,
    n_steps: int = 300,
) -> dict[str, float]:
    """Evaluate deterministic learned sensorimotor matrix W [4, dim] on dev_starts_2025."""
    occ_list = []
    acq = 0
    final_r = []
    for p0 in starts:
        env = FixationBoatEnv(cfg)
        obs = env.reset(p0)
        in_fix = 0
        for _ in range(n_steps):
            if env.state == TrialState.ITI:
                act = np.zeros(2, dtype=np.float64)
            else:
                rates = np.maximum(0.0, W @ obs)
                act = np.array([rates[0] - rates[2], rates[1] - rates[3]], dtype=np.float64)
                act = np.clip(act, -6.0, 6.0)
            obs, info = env.step(act)
            if info["r"] <= cfg.acq_radius and env.state != TrialState.ITI:
                in_fix += 1
        if env.n_acquired > 0:
            acq += 1
        occ_list.append(in_fix / float(max(1, n_steps - cfg.iti_steps)))
        final_r.append(float(info["r"]))

    if case == "case2":
        # Antisymmetric restoring gain K_p^eff along x and y:
        # u_x = (W[0,0]-W[2,0])*x_+ + (W[0,2]-W[2,2])*x_- -> restoring means W[2,0]-W[0,0] > 0 and W[0,2]-W[2,2] > 0
        kp_eff = 0.25 * (
            (W[2, 0] - W[0, 0]) + (W[0, 2] - W[2, 2]) + (W[3, 1] - W[1, 1]) + (W[1, 3] - W[3, 3])
        )
    else:
        kp_eff = 0.0
    return {
        "mean_occupancy": float(np.mean(occ_list)),
        "acquisition_rate": float(acq / len(starts)),
        "mean_final_r": float(np.mean(final_r)),
        "kp_eff_restoring": float(kp_eff),
        "weight_norm_fro": float(np.linalg.norm(W)),
    }


def _train_three_factor_condition(
    *,
    name: str,
    case: str,
    eta: float,
    tau_e_s: float,
    use_rpe: bool,
    use_homeostasis: bool,
    n_episodes: int = 120,
    seed: int = 2025,
) -> dict[str, Any]:
    """Train 4xD opponent-decoded rate circuit with three-factor eligibility plasticity."""
    rng = np.random.default_rng(seed)
    dim = {"case2": 4, "case1": 2, "case3": 1}[case]
    W = np.full((4, dim), 0.05, dtype=np.float64)
    w_norm_target = float(np.linalg.norm(W)) * 8.0

    cfg = FixationBoatConfig(dt_s=0.02, beta=0.5, restoring_k=0.0, iti_ms=2000.0, active_duration_s=1.0, case=case, start_iti=False)
    starts = dev_starts_2025(n_starts=20, radius=5.0)
    dt = cfg.dt_s
    alpha_e = dt / max(tau_e_s, dt)
    delay_steps = 3  # 60 ms visuomotor loop lag
    r_bar = 0.0
    history_curve = []

    for ep in range(n_episodes):
        p0 = starts[ep % len(starts)]
        env = FixationBoatEnv(cfg)
        obs = env.reset(p0)
        elig = np.zeros_like(W)
        obs_hist = [obs.copy()] * (delay_steps + 1)
        prev_r = float(math.hypot(float(p0[0]), float(p0[1])))

        for step in range(150):
            obs_del = obs_hist[0]
            xi = rng.normal(0.0, 0.8, size=4)
            rates = np.maximum(0.0, W @ obs_del + xi)
            act = np.clip(np.array([rates[0] - rates[2], rates[1] - rates[3]], dtype=np.float64), -6.0, 6.0)
            obs, info = env.step(act)
            obs_hist.pop(0)
            obs_hist.append(obs.copy())

            r_now = float(info["r"])
            # Update eligibility with pre = obs_del, post = exploration perturbation (rates - W@obs_del)
            post_exp = rates - np.maximum(0.0, W @ obs_del)
            elig = (1.0 - alpha_e) * elig + alpha_e * np.outer(post_exp, obs_del)

            if eta > 0.0:
                if use_rpe:
                    raw_rew = (prev_r - r_now) / dt  # radial approach velocity
                    r_bar = 0.95 * r_bar + 0.05 * raw_rew
                    mod = raw_rew - r_bar
                else:
                    # Uncentered positive-only Hebbian reward (P-LEARN-1)
                    mod = max(0.0, 1.0 - 0.1 * r_now)
                W = np.clip(W + eta * dt * mod * elig, 0.0, 5.0)
                if use_homeostasis:
                    row_norms = np.linalg.norm(W, axis=1, keepdims=True)
                    scale = np.minimum(1.0, w_norm_target / np.maximum(row_norms, 1e-12))
                    W = W * scale
            prev_r = r_now

        if (ep + 1) % 30 == 0 or ep == 0:
            ev = _evaluate_learned_policy(W, case=case, starts=starts, cfg=cfg)
            history_curve.append({"episode": ep + 1, "mean_occupancy": ev["mean_occupancy"], "kp_eff": ev["kp_eff_restoring"]})

    final_eval = _evaluate_learned_policy(W, case=case, starts=starts, cfg=cfg)
    return {
        "condition": name,
        "case": case,
        "eta": eta,
        "tau_e_s": tau_e_s,
        "use_rpe": use_rpe,
        "use_homeostasis": use_homeostasis,
        "final": final_eval,
        "learning_curve": history_curve,
    }


def simulate_three_factor_learning_mechanisms(seed: int = 2025) -> dict[str, Any]:
    """Run S1-S7 reduced rate-plasticity suite on dev_starts_2025 (zero spiking sims, seed 2025 ONLY)."""
    if int(seed) == 2026:
        raise ValueError("Held-out seed 2026 must never be used.")
    if int(seed) == 1377:
        raise ValueError(
            "Held-out seed 1377 is locked (docs/AUTHORITY_RULING_2026-12-22_FIXATION_HELDOUT_SEED.md)."
        )

    specs = [
        ("S1_static", "case2", 0.0, 0.40, False, False),
        ("S2_uncentered_hebbian", "case2", 0.15, 0.40, False, False),
        ("S3_rpe_centered", "case2", 0.15, 0.40, True, False),
        ("S4_rpe_homeostatic", "case2", 0.15, 0.40, True, True),
        ("S5_fast_stdp_20ms", "case2", 0.15, 0.02, True, True),
        ("S6_case1_unsigned", "case1", 0.15, 0.40, True, True),
        ("S7_case3_scalar", "case3", 0.15, 0.40, True, True),
    ]
    conditions = {}
    for name, case, eta, te, rpe, hom in specs:
        conditions[name] = _train_three_factor_condition(
            name=name, case=case, eta=eta, tau_e_s=te, use_rpe=rpe, use_homeostasis=hom, n_episodes=120, seed=seed
        )

    return {
        "seed_used": seed,
        "held_out_seed_2026_touched": False,
        "zero_spiking_simulations": True,
        "conditions": conditions,
        "pre_execution_falsifiers": [
            "F-FIX-LEARN-1: Uncentered positive reward (S2) induces common-mode drift without directional restoring gain.",
            "F-FIX-LEARN-2: RPE-centered + homeostatic eligibility (S4, tau_e=0.40s) learns positive Case 2 restoring gain > 0 and outperforms S1/S2.",
            "F-FIX-LEARN-3: Fast STDP window (S5, tau_e=0.02s) degrades learning relative to lag-matched tau_e=0.40s (S4).",
            "F-FIX-LEARN-4: Memoryless Case 1 (S6) and Case 3 (S7) produce zero directional restoring gain under identical S4 plasticity.",
        ],
    }
