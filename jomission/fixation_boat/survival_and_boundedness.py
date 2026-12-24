"""Kaplan-Meier survival/RMST analysis and intrinsic vs. constraint-enforced boundedness."""
from __future__ import annotations

import math
from typing import Any

import numpy as np



def kaplan_meier_rmst(
    times: np.ndarray,
    events: np.ndarray,
    horizon_s: float = 10.0,
) -> dict[str, Any]:
    """Exact right-censored Kaplan-Meier survival curve, RMST(horizon_s), and Greenwood SE."""
    t = np.asarray(times, dtype=np.float64)
    e = np.asarray(events, dtype=bool)
    n_total = int(t.size)
    if n_total == 0:
        raise ValueError("Empty survival sample")

    # Sort unique event times <= horizon_s
    event_times = np.sort(np.unique(t[e & (t <= horizon_s)]))
    curve_t = [0.0]
    curve_s = [1.0]
    s_cur = 1.0
    greenwood_sum = 0.0

    # Integrate S(t) step function and accumulate Greenwood variance for RMST
    rmst = 0.0
    prev_t = 0.0
    # Precompute RMST variance using standard integral of survival tail after each event
    surv_records: list[tuple[float, float, float]] = []  # (t_j, d_j, n_j)
    for tj in event_times:
        tj_f = float(tj)
        rmst += s_cur * (tj_f - prev_t)
        n_risk = int(np.sum(t >= tj_f - 1e-12))
        d_ev = int(np.sum(e & (np.abs(t - tj_f) <= 1e-12)))
        if n_risk > 0 and d_ev > 0:
            s_cur *= 1.0 - float(d_ev) / float(n_risk)
            if n_risk > d_ev:
                greenwood_sum += float(d_ev) / float(n_risk * (n_risk - d_ev))
            surv_records.append((tj_f, float(d_ev), float(n_risk)))
        curve_t.append(tj_f)
        curve_s.append(float(s_cur))
        prev_t = tj_f

    rmst += s_cur * max(0.0, float(horizon_s) - prev_t)
    if prev_t < float(horizon_s):
        curve_t.append(float(horizon_s))
        curve_s.append(float(s_cur))

    # Exact RMST variance: sum_j [ (integral_{t_j}^T S(u) du)^2 * d_j / (n_j (n_j - d_j)) ]
    rmst_var = 0.0
    for tj_f, dj, nj in surv_records:
        if nj > dj:
            # Tail area integral_{t_j}^T S(u) du
            tail_area = 0.0
            for idx in range(len(curve_t) - 1):
                a, b = curve_t[idx], curve_t[idx + 1]
                if b <= tj_f:
                    continue
                lo = max(a, tj_f)
                tail_area += curve_s[idx] * (b - lo)
            rmst_var += (tail_area * tail_area) * dj / (nj * (nj - dj))

    rmst_se = math.sqrt(max(0.0, rmst_var))

    def _s_at(target_t: float) -> float:
        idx = max(i for i, ct in enumerate(curve_t) if ct <= target_t + 1e-12)
        return float(curve_s[idx])

    return {
        "n_total": n_total,
        "n_events": int(np.sum(e & (t <= horizon_s))),
        "horizon_s": float(horizon_s),
        "S_1s": _s_at(1.0),
        "S_5s": _s_at(5.0),
        "S_horizon": _s_at(horizon_s),
        "rmst_s": float(rmst),
        "rmst_se_s": float(rmst_se),
        "rmst_ci95": [float(rmst - 1.96 * rmst_se), float(min(horizon_s, rmst + 1.96 * rmst_se))],
        "curve_t_s": curve_t,
        "curve_S": curve_s,
    }


def _simulate_fpt_survival(
    *,
    kp: float,
    kd: float,
    beta: float,
    dt_s: float,
    tau_delay_s: float,
    sigma_u: float,
    u_max: float,
    r_fix: float,
    bound: float | None,
    saturate: bool,
    horizon_s: float,
    n_trials: int,
    rng: np.random.Generator,
    p0: tuple[float, float] = (0.0, 0.0),
    a0_bias: float = 0.0,
) -> dict[str, Any]:
    """Simulate trajectories and compute Kaplan-Meier RMST + boundedness invariants."""
    delay_steps = max(0, int(round(tau_delay_s / dt_s)))
    n_steps = int(round(horizon_s / dt_s))
    times = np.full(n_trials, horizon_s, dtype=np.float64)
    events = np.zeros(n_trials, dtype=bool)
    max_r = 0.0
    max_v_inf = 0.0
    max_p_inf = 0.0
    final_r_list = []

    for tr in range(n_trials):
        p = np.array([float(p0[0]), float(p0[1])], dtype=np.float64)
        v = np.zeros(2, dtype=np.float64)
        hist: list[tuple[np.ndarray, np.ndarray]] = [(p.copy(), v.copy())] * (delay_steps + 1)
        for step in range(1, n_steps + 1):
            p_obs, v_obs = hist[0]
            u_cmd = -kp * p_obs - kd * v_obs + np.array([a0_bias, 0.0]) + rng.normal(0.0, sigma_u, size=2)
            u_eff = np.clip(u_cmd, -u_max, u_max) if saturate else u_cmd
            v_next = v + dt_s * (-beta * v + u_eff)
            p_next = p + 0.5 * dt_s * (v + v_next)
            if bound is not None:
                p_next = np.clip(p_next, -bound, bound)
            p, v = p_next, v_next
            hist.pop(0)
            hist.append((p.copy(), v.copy()))

            r = math.hypot(float(p[0]), float(p[1]))
            max_r = max(max_r, r)
            max_v_inf = max(max_v_inf, float(np.max(np.abs(v))))
            max_p_inf = max(max_p_inf, float(np.max(np.abs(p))))
            if not events[tr] and r > r_fix:
                events[tr] = True
                times[tr] = float(step * dt_s)
        final_r_list.append(math.hypot(float(p[0]), float(p[1])))

    km = kaplan_meier_rmst(times, events, horizon_s=horizon_s)
    return {
        "km": km,
        "max_r": float(max_r),
        "max_v_inf": float(max_v_inf),
        "max_p_inf": float(max_p_inf),
        "mean_final_r": float(np.mean(final_r_list)),
    }


def analyze_survival_and_intrinsic_boundedness(
    n_trials: int = 300,
    horizon_s: float = 10.0,
    seed: int = 2025,
) -> dict[str, Any]:
    """Compute KM survival/RMST across noise and separate intrinsic vs. constraint-enforced boundedness."""
    if int(seed) == 2026:
        raise ValueError("Held-out seed 2026 must never be used.")
    if int(seed) == 1377:
        raise ValueError(
            "Held-out seed 1377 is locked (docs/AUTHORITY_RULING_2026-12-22_FIXATION_HELDOUT_SEED.md)."
        )
    rng = np.random.default_rng(seed)

    sigma_grid = (0.5, 2.0, 4.0, 6.0, 8.0, 12.0, 16.0)
    km_sweep = []
    for sig in sigma_grid:
        sim = _simulate_fpt_survival(
            kp=1.5, kd=1.2, beta=0.5, dt_s=0.02, tau_delay_s=0.04,
            sigma_u=sig, u_max=6.0, r_fix=1.0, bound=10.0, saturate=True,
            horizon_s=horizon_s, n_trials=n_trials, rng=rng,
        )
        km_sweep.append({"sigma_u": float(sig), **sim["km"]})

    # Four-way boundedness separation (T = 25 s, p0 = (5, 0), k = 0)
    c1 = _simulate_fpt_survival(
        kp=1.5, kd=1.2, beta=0.5, dt_s=0.02, tau_delay_s=0.04,
        sigma_u=0.0, u_max=6.0, r_fix=1.0, bound=None, saturate=False,
        horizon_s=25.0, n_trials=1, rng=np.random.default_rng(seed + 1), p0=(5.0, 0.0),
    )
    c2_unboxed = _simulate_fpt_survival(
        kp=1.5, kd=1.2, beta=0.5, dt_s=0.02, tau_delay_s=1.05,
        sigma_u=0.0, u_max=6.0, r_fix=1.0, bound=None, saturate=True,
        horizon_s=25.0, n_trials=1, rng=np.random.default_rng(seed + 2), p0=(5.0, 0.0),
    )
    c3_unboxed = _simulate_fpt_survival(
        kp=0.0, kd=0.0, beta=0.5, dt_s=0.02, tau_delay_s=0.0,
        sigma_u=0.0, u_max=6.0, r_fix=1.0, bound=None, saturate=True,
        horizon_s=25.0, n_trials=1, rng=np.random.default_rng(seed + 3), p0=(0.0, 0.0), a0_bias=0.25,
    )
    c3_boxed = _simulate_fpt_survival(
        kp=0.0, kd=0.0, beta=0.5, dt_s=0.02, tau_delay_s=0.0,
        sigma_u=0.0, u_max=6.0, r_fix=1.0, bound=10.0, saturate=True,
        horizon_s=25.0, n_trials=1, rng=np.random.default_rng(seed + 4), p0=(0.0, 0.0), a0_bias=0.25,
    )

    return {
        "seed_used": seed,
        "held_out_seed_2026_touched": False,
        "km_noise_sweep": km_sweep,
        "boundedness_separation": {
            "intrinsic_linear_stable_no_box": {
                "max_r": c1["max_r"],
                "mean_final_r": c1["mean_final_r"],
                "mechanism": "Asymptotically stable equilibrium without saturation or box.",
            },
            "intrinsic_nonlinear_limit_cycle_no_box": {
                "max_r": c2_unboxed["max_r"],
                "max_v_inf": c2_unboxed["max_v_inf"],
                "max_p_inf": c2_unboxed["max_p_inf"],
                "mechanism": "Delayed feedback (tau=1.05s > tau_max) + actuator saturation (u_max=6.0) + damping (beta=0.5) yields finite limit cycle without box clipping.",
            },
            "constraint_enforced_bias_drift_unboxed": {
                "max_r": c3_unboxed["max_r"],
                "mean_final_r": c3_unboxed["mean_final_r"],
                "mechanism": "Open-loop bias drift (a0=0.25, kp=0) grows linearly unbounded without box clipping.",
            },
            "constraint_enforced_bias_drift_boxed": {
                "max_r": c3_boxed["max_r"],
                "max_p_inf": c3_boxed["max_p_inf"],
                "mechanism": "Artificially bounded solely by [-10, 10]^2 box constraint.",
            },
        },
    }
