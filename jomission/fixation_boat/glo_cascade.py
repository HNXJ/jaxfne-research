"""Exact closed-form 2-stage continuous-time trace cascade (Block 5 Cause A).

Implements the linear two-stage cascade ODE driven purely by normalized V4_S spikes:
    dz1/dt = -z1 / tau1 + alpha * drv
    dz2/dt = -z2 / tau2 + beta * z1

with tau1 in [1.2, 1.8] s (tiled for A/B channels), tau2 = 1.2 * tau1,
alpha = 0.85, beta = 0.65, theta in [0.05, 0.85], sigma = 0.045, gate z2 > 0.04.

No slot clocks, no trial resets, strictly bounded in [0, 1], and invariant to
timestep subdivision (using `expm1` to prevent catastrophic cancellation).
"""
from __future__ import annotations

import numpy as np

from jomission.fixation_boat.glo_full288 import N_TRACE

C3_TAU1_HALF_NP = np.linspace(1.2, 1.8, N_TRACE // 2, dtype=np.float64)
C3_TAU1_NP = np.tile(C3_TAU1_HALF_NP, 2)  # (24,)
C3_TAU2_NP = 1.2 * C3_TAU1_NP              # (24,)
C3_THETA_HALF_NP = np.linspace(0.05, 0.85, N_TRACE // 2, dtype=np.float64)
C3_THETA_NP = np.tile(C3_THETA_HALF_NP, 2) # (24,)
C3_ALPHA = 0.85
C3_BETA = 0.65
C3_SIGMA = 0.045
C3_GATE = 0.04


def cascade_impulse_peak_time_s(tau1_s: np.ndarray | float, tau2_s: np.ndarray | float) -> np.ndarray:
    """Exact impulse-response peak time for the 2-stage linear cascade.

    Returns `tau1` smoothly in the equal-time-constant limit `tau2 -> tau1`,
    and `ln(tau2 / tau1) / (1/tau1 - 1/tau2)` otherwise.
    """
    t1 = np.asarray(tau1_s, dtype=np.float64)
    t2 = np.asarray(tau2_s, dtype=np.float64)
    eq = np.abs(t2 - t1) < 1e-9
    safe_t2 = np.where(eq, t1 * 1.2, t2)
    t_gen = np.log(safe_t2 / t1) / ((1.0 / t1) - (1.0 / safe_t2))
    return np.where(eq, t1, t_gen)


def exact_cascade_trace_step_np(
    z1: np.ndarray,
    z2: np.ndarray,
    drive: np.ndarray,
    dt_s: float,
    *,
    tau1_s: np.ndarray = C3_TAU1_NP,
    tau2_s: np.ndarray = C3_TAU2_NP,
    alpha: float = C3_ALPHA,
    beta: float = C3_BETA,
    clip_bounds: tuple[float, float] | None = (0.0, 1.0),
) -> tuple[np.ndarray, np.ndarray]:
    """Exact closed-form step of the 2-stage linear cascade over interval `dt_s`.

    Uses the smooth exact limit `phi(delta) = (1 - exp(-delta)) / delta` with
    `delta = (a2 - a1) * dt` and Taylor expansion near `delta = 0`, so the formula
    is continuous and exact for ALL `tau1, tau2 > 0`, including `tau2 == tau1`.

    Set `clip_bounds=None` when verifying exact algebraic timestep-subdivision
    invariance in the unclipped linear regime.
    """
    z1a = np.asarray(z1, dtype=np.float64)
    z2a = np.asarray(z2, dtype=np.float64)
    drv = np.maximum(0.0, np.asarray(drive, dtype=np.float64))
    t1 = np.asarray(tau1_s, dtype=np.float64)
    t2 = np.asarray(tau2_s, dtype=np.float64)
    a1 = 1.0 / t1
    a2 = 1.0 / t2
    dt = float(dt_s)
    e1 = np.exp(-a1 * dt)
    e2 = np.exp(-a2 * dt)

    delta = (a2 - a1) * dt
    small = np.abs(delta) < 1e-6
    safe_delta = np.where(small, 1.0, delta)
    phi = np.where(
        small,
        1.0 - 0.5 * delta + (delta ** 2) / 6.0,
        -np.expm1(-safe_delta) / safe_delta,
    )

    z1_inf = float(alpha) * drv * t1
    z2_inf = float(beta) * t2 * z1_inf
    z1_new = z1_inf + (z1a - z1_inf) * e1
    z2_new = z2_inf + (z2a - z2_inf) * e2 + float(beta) * dt * e1 * phi * (z1a - z1_inf)

    if clip_bounds is not None:
        lo, hi = float(clip_bounds[0]), float(clip_bounds[1])
        z1_new = np.clip(z1_new, lo, hi)
        z2_new = np.clip(z2_new, lo, hi)
    return z1_new, z2_new


def cascade_rbf_features_np(
    z2: np.ndarray,
    *,
    theta: np.ndarray = C3_THETA_NP,
    sigma: float = C3_SIGMA,
    gate: float = C3_GATE,
) -> np.ndarray:
    """Compute gated Gaussian RBF features h_pre from stage-2 trace `z2`."""
    z2a = np.asarray(z2, dtype=np.float64)
    th = np.asarray(theta, dtype=np.float64)
    return np.exp(-0.5 * ((z2a - th) / float(sigma)) ** 2) * (z2a > float(gate))
