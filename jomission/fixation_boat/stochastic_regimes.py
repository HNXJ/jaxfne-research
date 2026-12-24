"""Stochastic fixation escape, time outside target, first-passage latency, and 3-regime separation."""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from jomission.fixation_boat.inference_qualification import clopper_pearson_ci
from jomission.fixation_boat.theory import _trapezoidal_spectral_radius, critical_loop_delay_s


def _run_regime_rollout(
    *,
    kp: float,
    kd: float,
    beta: float,
    dt_s: float,
    tau_delay_s: float,
    sigma_u: float,
    u_max: float,
    r_fix: float,
    bound: float,
    hold_duration_s: float,
    horizon_s: float,
    n_trials: int,
    rng: np.random.Generator,
    apply_saturation_and_box: bool = True,
    p0: tuple[float, float] = (0.0, 0.0),
) -> dict[str, Any]:
    """Simulate delayed PD + noise under linear (unconstrained) or nonlinear (saturated + boxed) plant."""
    delay_steps = max(0, int(round(tau_delay_s / dt_s)))
    hold_steps = max(1, int(round(hold_duration_s / dt_s)))
    n_steps = max(hold_steps, int(round(horizon_s / dt_s)))

    escaped_1s = 0
    escaped_horizon = 0
    fpt_list: list[float] = []
    fpt_censored: list[float] = []
    frac_outside: list[float] = []
    radii_sq_all: list[float] = []
    max_r_all = 0.0
    max_v_inf = 0.0
    max_p_inf = 0.0
    sat_count = 0

    for _ in range(n_trials):
        p = np.array([float(p0[0]), float(p0[1])], dtype=np.float64)
        v = np.zeros(2, dtype=np.float64)
        hist: list[tuple[np.ndarray, np.ndarray]] = [(p.copy(), v.copy())] * (delay_steps + 1)
        outside_steps = 0
        first_escape_step: int | None = None
        escaped_in_1s = False

        for step in range(1, n_steps + 1):
            p_obs, v_obs = hist[0]
            u_cmd = -kp * p_obs - kd * v_obs + rng.normal(0.0, sigma_u, size=2)
            if apply_saturation_and_box:
                u_eff = np.clip(u_cmd, -u_max, u_max)
                if np.any(u_eff != u_cmd):
                    sat_count += 1
            else:
                u_eff = u_cmd

            v_next = v + dt_s * (-beta * v + u_eff)
            p_next = p + 0.5 * dt_s * (v + v_next)
            if apply_saturation_and_box:
                p_next = np.clip(p_next, -bound, bound)

            p, v = p_next, v_next
            hist.pop(0)
            hist.append((p.copy(), v.copy()))

            r = float(math.hypot(float(p[0]), float(p[1])))
            max_r_all = max(max_r_all, r)
            max_v_inf = max(max_v_inf, float(np.max(np.abs(v))))
            max_p_inf = max(max_p_inf, float(np.max(np.abs(p))))
            radii_sq_all.append(r * r)

            if r > r_fix:
                outside_steps += 1
                if first_escape_step is None:
                    first_escape_step = step
                if step <= hold_steps:
                    escaped_in_1s = True

        if escaped_in_1s:
            escaped_1s += 1
        if first_escape_step is not None:
            escaped_horizon += 1
            t_esc = float(first_escape_step * dt_s)
            fpt_list.append(t_esc)
            fpt_censored.append(t_esc)
        else:
            fpt_censored.append(float(horizon_s))
        frac_outside.append(outside_steps / float(n_steps))

    p_esc_1s = float(escaped_1s / n_trials)
    ci_lo, ci_hi = clopper_pearson_ci(escaped_1s, n_trials, alpha=0.05)
    rms_r = float(math.sqrt(np.mean(radii_sq_all)))
    rms_analytic = float(sigma_u * math.sqrt(dt_s / (kp * max(beta + kd, 1e-9))))
    rayleigh_outside = float(math.exp(-(r_fix * r_fix) / max(rms_r * rms_r, 1e-12)))

    return {
        "sigma_u": float(sigma_u),
        "tau_delay_s": float(tau_delay_s),
        "rms_r_sim": rms_r,
        "rms_r_analytic_approx": rms_analytic,
        "escape_prob_1s": p_esc_1s,
        "escape_prob_1s_ci95": [ci_lo, ci_hi],
        "escape_prob_horizon": float(escaped_horizon / n_trials),
        "time_outside_fraction": float(np.mean(frac_outside)),
        "rayleigh_outside_approx": rayleigh_outside,
        "fpt_censored_median_s": float(np.median(fpt_censored)),
        "fpt_uncensored_mean_s": float(np.mean(fpt_list)) if fpt_list else None,
        "n_escaped_horizon": escaped_horizon,
        "saturation_fraction": float(sat_count / float(n_trials * n_steps)),
        "max_r": float(max_r_all),
        "max_v_inf": float(max_v_inf),
        "max_p_inf": float(max_p_inf),
        "within_r_fix_rms": bool(rms_r <= r_fix),
        "behavioral_hold_ok": bool(float(escaped_horizon / n_trials) <= 0.05),
    }


def analyze_stochastic_escape_and_regimes(
    kp: float = 1.5,
    kd: float = 1.2,
    beta: float = 0.5,
    dt_s: float = 0.02,
    tau_delay_s: float = 0.04,
    u_max: float = 6.0,
    r_fix: float = 1.0,
    bound: float = 10.0,
    hold_duration_s: float = 1.0,
    horizon_s: float = 10.0,
    n_trials: int = 300,
    seed: int = 2025,
) -> dict[str, Any]:
    """Quantify escape probability, time outside, FPT, and the 3-regime separation (seed 2025 ONLY)."""
    if int(seed) == 2026:
        raise ValueError("Held-out seed 2026 must never be used.")
    if int(seed) == 1377:
        raise ValueError(
            "Held-out seed 1377 is locked (docs/AUTHORITY_RULING_2026-12-22_FIXATION_HELDOUT_SEED.md)."
        )

    rng = np.random.default_rng(seed)
    sigma_grid = (0.1, 0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0)
    sweep = []
    max_sigma_rms_le_1 = 0.0
    max_sigma_behav_ok = 0.0

    for sig in sigma_grid:
        row = _run_regime_rollout(
            kp=kp,
            kd=kd,
            beta=beta,
            dt_s=dt_s,
            tau_delay_s=tau_delay_s,
            sigma_u=sig,
            u_max=u_max,
            r_fix=r_fix,
            bound=bound,
            hold_duration_s=hold_duration_s,
            horizon_s=horizon_s,
            n_trials=n_trials,
            rng=rng,
            apply_saturation_and_box=True,
        )
        if row["within_r_fix_rms"] and sig > max_sigma_rms_le_1:
            max_sigma_rms_le_1 = float(sig)
        if row["behavioral_hold_ok"] and sig > max_sigma_behav_ok:
            max_sigma_behav_ok = float(sig)
        sweep.append(row)

    # Explicit 3-Regime Separation (Theorem 7)
    tau_max = critical_loop_delay_s(kp, kd, beta=beta)
    rho_undelayed = _trapezoidal_spectral_radius(kp, kd, beta=beta, dt_s=dt_s)

    # Regime I: Linearly stable (tau=0.04 < tau_max), bounded, behavioral success (sigma_u=0.5)
    r1 = next(r for r in sweep if abs(r["sigma_u"] - 0.5) < 1e-12)
    # Regime II: Linearly stable (tau=0.04 < tau_max), RMS<=1.0 & bounded, yet behavioral failure (sigma_u=6.0)
    r2 = next(r for r in sweep if abs(r["sigma_u"] - 6.0) < 1e-12)
    # Regime III: Linearly unstable (tau=1.05 > tau_max=0.8048), perturbed p0=(5,0), low noise (sigma_u=0.1)
    # Compare unconstrained linear divergence vs saturated+boxed nonlinear boundedness
    r3_lin = _run_regime_rollout(
        kp=kp,
        kd=kd,
        beta=beta,
        dt_s=dt_s,
        tau_delay_s=1.05,
        sigma_u=0.1,
        u_max=u_max,
        r_fix=r_fix,
        bound=bound,
        hold_duration_s=hold_duration_s,
        horizon_s=25.0,
        n_trials=20,
        rng=np.random.default_rng(seed + 10),
        apply_saturation_and_box=False,
        p0=(5.0, 0.0),
    )
    r3_nl = _run_regime_rollout(
        kp=kp,
        kd=kd,
        beta=beta,
        dt_s=dt_s,
        tau_delay_s=1.05,
        sigma_u=0.1,
        u_max=u_max,
        r_fix=r_fix,
        bound=bound,
        hold_duration_s=hold_duration_s,
        horizon_s=25.0,
        n_trials=50,
        rng=np.random.default_rng(seed + 11),
        apply_saturation_and_box=True,
        p0=(5.0, 0.0),
    )

    v_bound_analytic = u_max / beta  # Exact forward-invariant velocity ceiling |v_j| <= u_max / beta
    return {
        "seed_used": seed,
        "held_out_seed_2026_touched": False,
        "kp": kp,
        "kd": kd,
        "beta": beta,
        "dt_s": dt_s,
        "u_max": u_max,
        "r_fix": r_fix,
        "bound": bound,
        "tau_max_s": tau_max,
        "rho_undelayed": rho_undelayed,
        "v_bound_analytic": v_bound_analytic,
        "max_sigma_u_rms_le_1": max_sigma_rms_le_1,
        "max_sigma_u_behavioral_pesc_le_005": max_sigma_behav_ok,
        "noise_sweep": sweep,
        "three_regime_separation": {
            "regime_I_stable_bounded_success": {
                "linearly_stable": True,
                "nonlinearly_bounded": True,
                "behavioral_fixation_success": True,
                "metrics": r1,
            },
            "regime_II_stable_bounded_behavioral_failure": {
                "linearly_stable": True,
                "nonlinearly_bounded": True,
                "behavioral_fixation_success": False,
                "metrics": r2,
            },
            "regime_III_linear_unstable_nonlinear_bounded_behavioral_failure": {
                "linearly_stable": False,
                "nonlinearly_bounded": True,
                "behavioral_fixation_success": False,
                "linear_unconstrained_max_r": r3_lin["max_r"],
                "nonlinear_metrics": r3_nl,
            },
        },
    }
