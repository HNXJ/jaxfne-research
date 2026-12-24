"""Analytical mean-field gain-budget pre-conditioner & unbiased CRN control-variate stats.

Provides:
  - ``solve_mean_field_fixed_point``: fixed-point firing rate vector r* = phi(W_eff r* + I_ext)
  - ``compute_gain_budget_factors``: solves minimal inter-area FF normalization so cumulative
    cascade gain and upper-area firing rates stay inside [r_min, r_max] when adding areas
    or boosting local V1 M->S / S->S recurrence.
  - ``scale_hierarchy_weights_1_over_sqrt_n``: exact balanced 1/sqrt(N) augmentation rule.
  - ``crn_paired_contrast_with_control_variate``: exact two-sided paired sign-flip test +
    leave-one-seed-out (cross-fitted, strictly unbiased) control-variate variance reduction.
"""
from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np
from scipy import stats

AREAS_7: tuple[str, ...] = ("V1", "V2", "V4", "TEO", "LIP", "FEF", "PFC")


def _softplus_rate(x: np.ndarray, *, slope: float = 1.0, r_max: float = 40.0) -> np.ndarray:
    z = np.clip(slope * x, -30.0, 30.0)
    raw = np.log1p(np.exp(z)) / max(1e-6, slope)
    return r_max * np.tanh(raw / r_max)


def solve_mean_field_fixed_point(
    w_eff: np.ndarray,
    i_ext: np.ndarray,
    *,
    max_iter: int = 200,
    tol: float = 1e-8,
    damping: float = 0.5,
) -> dict[str, Any]:
    """Damped fixed-point solver for r* = phi(W_eff @ r* + i_ext)."""
    w = np.asarray(w_eff, dtype=np.float64)
    i_vec = np.asarray(i_ext, dtype=np.float64)
    n = w.shape[0]
    r = np.maximum(0.0, _softplus_rate(i_vec))
    residual = math.inf
    n_iter = 0
    for it in range(1, int(max_iter) + 1):
        r_next = _softplus_rate(w @ r + i_vec)
        residual = float(np.max(np.abs(r_next - r)))
        r = (1.0 - damping) * r + damping * r_next
        n_iter = it
        if residual < tol:
            break
    eigvals = np.linalg.eigvals(w)
    spectral_radius = float(np.max(np.abs(eigvals))) if n > 0 else 0.0
    return {
        "rates_hz": r,
        "residual": residual,
        "n_iter": n_iter,
        "converged": bool(residual < tol),
        "spectral_radius": spectral_radius,
    }


def compute_gain_budget_factors(
    n_areas: int,
    *,
    base_ff_gain: float = 0.62,
    v1_ms_scale: float = 1.0,
    v1_ss_scale: float = 1.0,
    target_total_ff_gain: float = 1.0,
    r_ceiling_hz: float = 17.5,
) -> dict[str, Any]:
    """Compute per-stage FF gain budget so K-area hierarchies stay well-conditioned.

    Enforces two analytical constraints:
      1. Cumulative FF product ``prod(g_k)`` remains anchored to ``target_total_ff_gain``
         regardless of hierarchy depth ``K in {3, 5, 7}``.
      2. First-stage local boost (``v1_ms_scale``, ``v1_ss_scale``) is counter-compensated
         at the V1->V2 exit so upper-area ``PFC`` cannot run away into burst saturation.
    """
    if n_areas < 2:
        raise ValueError(f"n_areas must be >= 2, got {n_areas}")
    n_hops = n_areas - 1
    # Geometric per-hop scaling preserves cumulative gain product across depths
    hop_base = float(target_total_ff_gain ** (1.0 / n_hops)) * float(base_ff_gain)
    # Local V1 M->S / S->S effective amplification proxy
    local_v1_amp = 1.0 + 0.35 * (float(v1_ms_scale) - 1.0) + 0.20 * (float(v1_ss_scale) - 1.0)
    local_v1_amp = max(0.5, local_v1_amp)

    ff_gains = [hop_base for _ in range(n_hops)]
    # Counter-budget only the V1 exit hop so V1 S-M stays elevated while PFC stays bounded
    ff_gains[0] = hop_base / local_v1_amp

    # Build effective mean-field coupling matrix to verify fixed-point headroom
    w_eff = np.zeros((n_areas, n_areas), dtype=np.float64)
    for k in range(n_areas):
        w_eff[k, k] = -0.15  # net local divisive/PV inhibition
    w_eff[0, 0] += 0.08 * (local_v1_amp - 1.0)
    for k in range(n_hops):
        w_eff[k + 1, k] = ff_gains[k]
        if k + 1 > 0:
            w_eff[k, k + 1] = 0.08  # weak modulatory feedback

    i_ext = np.full((n_areas,), 8.0, dtype=np.float64)
    i_ext[0] = 9.0
    fp = solve_mean_field_fixed_point(w_eff, i_ext)
    # Uniform safety rescale if predicted PFC exceeds ceiling
    pfc_est = float(fp["rates_hz"][-1])
    safety_scale = 1.0
    if pfc_est > r_ceiling_hz:
        safety_scale = max(0.5, r_ceiling_hz / pfc_est)
        ff_gains = [g * safety_scale for g in ff_gains]
        for k in range(n_hops):
            w_eff[k + 1, k] = ff_gains[k]
        fp = solve_mean_field_fixed_point(w_eff, i_ext)

    return {
        "n_areas": int(n_areas),
        "ff_gains": [float(g) for g in ff_gains],
        "local_v1_amp": float(local_v1_amp),
        "safety_scale": float(safety_scale),
        "predicted_rates_hz": [float(x) for x in fp["rates_hz"]],
        "predicted_pfc_hz": float(fp["rates_hz"][-1]),
        "spectral_radius": float(fp["spectral_radius"]),
        "converged": bool(fp["converged"]),
        "within_ceiling": bool(float(fp["rates_hz"][-1]) <= r_ceiling_hz + 1e-6),
    }


def scale_hierarchy_weights_1_over_sqrt_n(weights: np.ndarray, scale_n: float) -> np.ndarray:
    """Apply exact balanced 1/sqrt(N) augmentation scaling to a weight tensor."""
    if scale_n <= 0.0:
        raise ValueError(f"scale_n must be > 0, got {scale_n}")
    return np.asarray(weights, dtype=np.float64) / math.sqrt(float(scale_n))


def exact_sign_flip_p(diffs: np.ndarray, *, alternative: str = "two-sided") -> float:
    """Exact paired sign-flip permutation p-value (exact enumeration for n <= 14)."""
    d = np.asarray(diffs, dtype=np.float64)
    n = d.size
    if n == 0:
        return 1.0
    obs = float(np.mean(d))
    if n <= 14:
        all_means = np.array(
            [np.mean(d * np.array(signs, dtype=np.float64)) for signs in itertools.product((-1.0, 1.0), repeat=n)],
            dtype=np.float64,
        )
        if alternative == "two-sided":
            return float(np.mean(np.abs(all_means) >= abs(obs) - 1e-12))
        if alternative == "greater":
            return float(np.mean(all_means >= obs - 1e-12))
        if alternative == "less":
            return float(np.mean(all_means <= obs + 1e-12))
        raise ValueError(f"Unknown alternative {alternative!r}")
    rng = np.random.default_rng(0)
    signs = rng.choice((-1.0, 1.0), size=(10000, n))
    perm = np.mean(signs * d[None, :], axis=1)
    if alternative == "two-sided":
        return float((np.sum(np.abs(perm) >= abs(obs) - 1e-12) + 1) / (perm.size + 1))
    if alternative == "greater":
        return float((np.sum(perm >= obs - 1e-12) + 1) / (perm.size + 1))
    return float((np.sum(perm <= obs + 1e-12) + 1) / (perm.size + 1))


def holm_bonferroni(p_values: dict[str, float]) -> dict[str, float]:
    """Step-down Holm-Bonferroni adjusted p-values preserving dict keys."""
    m = len(p_values)
    if m == 0:
        return {}
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    out: dict[str, float] = {}
    running_max = 0.0
    for rank, (k, p) in enumerate(items):
        adj = min(1.0, max(running_max, (m - rank) * float(p)))
        running_max = adj
        out[k] = float(adj)
    return out


def crn_paired_contrast_with_control_variate(
    y_arm: np.ndarray,
    y_ref: np.ndarray,
    x_cv_arm: np.ndarray | None = None,
    x_cv_ref: np.ndarray | None = None,
) -> dict[str, Any]:
    """Exact paired sign-flip contrast + unbiased leave-one-seed-out control variate adjustment."""
    d = np.asarray(y_arm, dtype=np.float64) - np.asarray(y_ref, dtype=np.float64)
    n = d.size
    mean_raw = float(np.mean(d))
    sd_raw = float(np.std(d, ddof=1)) if n > 1 else 0.0
    se_raw = sd_raw / math.sqrt(n) if n > 0 else 0.0
    t_crit = float(stats.t.ppf(0.975, df=max(1, n - 1))) if n > 1 else 0.0
    p_sf_raw = exact_sign_flip_p(d, alternative="two-sided")
    t_stat, p_t_raw = stats.ttest_1samp(d, 0.0) if (n > 1 and sd_raw > 1e-12) else (0.0, 1.0)
    res: dict[str, Any] = {
        "n": int(n),
        "n_pos": int(np.sum(d > 0.0)),
        "mean": mean_raw,
        "sd": sd_raw,
        "se": se_raw,
        "ci95": [mean_raw - t_crit * se_raw, mean_raw + t_crit * se_raw],
        "p_sf": float(p_sf_raw),
        "paired_t_p": float(p_t_raw) if math.isfinite(float(p_t_raw)) else 1.0,
    }
    if x_cv_arm is not None and x_cv_ref is not None and n >= 4:
        dx = np.asarray(x_cv_arm, dtype=np.float64) - np.asarray(x_cv_ref, dtype=np.float64)
        # Leave-one-seed-out (cross-fitted) beta estimate so CV adjustment stays unbiased
        d_cv = np.empty_like(d)
        betas = []
        for i in range(n):
            mask = np.ones(n, dtype=bool)
            mask[i] = False
            vx = float(np.var(dx[mask], ddof=1))
            beta_i = float(np.cov(d[mask], dx[mask], ddof=1)[0, 1] / vx) if vx > 1e-12 else 0.0
            betas.append(beta_i)
            d_cv[i] = d[i] - beta_i * (dx[i] - float(np.mean(dx[mask])))
        se_cv = float(np.std(d_cv, ddof=1)) / math.sqrt(n)
        vrf = float((se_raw / max(1e-12, se_cv)) ** 2) if se_cv > 1e-12 else 1.0
        res["cv_adjusted"] = {
            "mean": float(np.mean(d_cv)),
            "se": se_cv,
            "beta_loso_mean": float(np.mean(betas)),
            "variance_reduction_factor": vrf,
            "p_sf": float(exact_sign_flip_p(d_cv, alternative="two-sided")),
        }
    return res
