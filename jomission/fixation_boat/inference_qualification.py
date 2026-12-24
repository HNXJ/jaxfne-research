"""Sign-flip inference assumption qualification and exact Clopper-Pearson FWER uncertainty."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import stats as sp_stats

from jomission.fixation_boat.stats import holm_step_down


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided Clopper-Pearson binomial confidence interval."""
    if n <= 0:
        raise ValueError("n must be positive")
    if k < 0 or k > n:
        raise ValueError(f"k={k} out of bounds for n={n}")
    lo = 0.0 if k == 0 else float(sp_stats.beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(sp_stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return lo, hi


def _vectorized_sign_flip_holm_reject(
    d_mat: np.ndarray,
    *,
    rng: np.random.Generator,
    n_resamples: int,
    alpha: float,
) -> np.ndarray:
    """Vectorized paired sign-flip + Holm across [n_mc, m_contrasts, n_starts] -> bool[n_mc]."""
    n_mc, m_contrasts, n_starts = d_mat.shape
    p_raw = np.empty((n_mc, m_contrasts), dtype=np.float64)
    for j in range(m_contrasts):
        dj = d_mat[:, j, :]  # [n_mc, n_starts]
        obs = np.abs(np.mean(dj, axis=1))  # [n_mc]
        # Draw signs [n_resamples, n_starts] per contrast stream (fresh_per_contrast semantics)
        signs = rng.choice((-1.0, 1.0), size=(n_resamples, n_starts))
        perm_abs = np.abs((dj @ signs.T) / float(n_starts))  # [n_mc, n_resamples]
        ge = np.sum(perm_abs >= (obs[:, None] - 1e-15), axis=1)
        p_raw[:, j] = (1.0 + ge) / float(1 + n_resamples)

    rejects = np.zeros(n_mc, dtype=bool)
    for i in range(n_mc):
        hp = holm_step_down(p_raw[i].tolist(), tie_order="stable")
        if any(p < alpha for p in hp):
            rejects[i] = True
    return rejects


def _vectorized_bootstrap_holm_reject(
    d_mat: np.ndarray,
    *,
    rng: np.random.Generator,
    n_resamples: int,
    alpha: float,
) -> np.ndarray:
    """Vectorized paired percentile bootstrap + Holm across [n_mc, m_contrasts, n_starts] -> bool[n_mc]."""
    n_mc, m_contrasts, n_starts = d_mat.shape
    p_raw = np.empty((n_mc, m_contrasts), dtype=np.float64)
    for j in range(m_contrasts):
        dj = d_mat[:, j, :]  # [n_mc, n_starts]
        idx = rng.integers(0, n_starts, size=(n_resamples, n_starts))
        boot_means = dj[:, idx].mean(axis=2)  # [n_mc, n_resamples]
        p_le = np.mean(boot_means <= 0.0, axis=1)
        p_ge = np.mean(boot_means >= 0.0, axis=1)
        p_raw[:, j] = np.minimum(1.0, 2.0 * np.minimum(p_le, p_ge))

    rejects = np.zeros(n_mc, dtype=bool)
    for i in range(n_mc):
        hp = holm_step_down(p_raw[i].tolist(), tie_order="stable")
        if any(p < alpha for p in hp):
            rejects[i] = True
    return rejects


def _vectorized_paired_t_holm_reject(d_mat: np.ndarray, *, alpha: float) -> np.ndarray:
    """Parametric two-sided paired Student-t + Holm across [n_mc, m_contrasts, n_starts]."""
    n_mc, m_contrasts, n_starts = d_mat.shape
    _, p_raw = sp_stats.ttest_1samp(d_mat, popmean=0.0, axis=2, alternative="two-sided")
    p_raw = np.where(np.isnan(p_raw), 1.0, p_raw)
    rejects = np.zeros(n_mc, dtype=bool)
    for i in range(n_mc):
        hp = holm_step_down(p_raw[i].tolist(), tie_order="stable")
        if any(p < alpha for p in hp):
            rejects[i] = True
    return rejects


def qualify_sign_flip_assumptions(
    n_starts: int = 20,
    m_contrasts: int = 7,
    sigma_d: float = 0.20,
    n_mc: int = 2000,
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 2025,
) -> dict[str, Any]:
    """Qualify sign-flip, bootstrap, and paired-t FWER across 4 null regimes (seed 2025 ONLY)."""
    if int(seed) == 2026:
        raise ValueError("Held-out seed 2026 must never be used for statistical qualification.")
    if int(seed) == 1377:
        raise ValueError(
            "Held-out seed 1377 is locked (docs/AUTHORITY_RULING_2026-12-22_FIXATION_HELDOUT_SEED.md)."
        )

    rng = np.random.default_rng(seed)

    # 1. Symmetric Gaussian N(0, sigma_d^2)
    d_gauss = rng.normal(0.0, sigma_d, size=(n_mc, m_contrasts, n_starts))

    # 2. Symmetric heavy-tail Student-t(df=3) scaled to unit variance * sigma_d
    d_t3 = (sigma_d / math.sqrt(3.0)) * rng.standard_t(3.0, size=(n_mc, m_contrasts, n_starts))

    # 3. Exchangeable bounded occupancy X_S, X_ref ~ Beta(2, 2) quantized to 1/120 steps
    k_steps = 120.0
    xs_b = np.round(rng.beta(2.0, 2.0, size=(n_mc, m_contrasts, n_starts)) * k_steps) / k_steps
    xr_b = np.round(rng.beta(2.0, 2.0, size=(n_mc, m_contrasts, n_starts)) * k_steps) / k_steps
    d_exch = xs_b - xr_b

    # 4. Negative control / assumption violation: zero-mean skewed Exp(1) - 1 (skewness +2)
    d_asym = sigma_d * (rng.exponential(1.0, size=(n_mc, m_contrasts, n_starts)) - 1.0)

    regimes = [
        ("symmetric_gaussian", "Assumptions satisfied (symmetric Gaussian)", d_gauss),
        ("symmetric_heavy_tail_t3", "Assumptions satisfied (symmetric heavy-tail t_3)", d_t3),
        ("exchangeable_bounded_occupancy", "Assumptions satisfied (exchangeable quantized Beta(2,2))", d_exch),
        ("asymmetric_weak_null_violation", "Negative control (zero-mean skewed Exp(1)-1, violates symmetry)", d_asym),
    ]

    results: dict[str, Any] = {}
    for key, desc, d_mat in regimes:
        sf_rej = _vectorized_sign_flip_holm_reject(d_mat, rng=np.random.default_rng(seed + 1), n_resamples=n_resamples, alpha=alpha)
        bt_rej = _vectorized_bootstrap_holm_reject(d_mat, rng=np.random.default_rng(seed + 2), n_resamples=n_resamples, alpha=alpha)
        tt_rej = _vectorized_paired_t_holm_reject(d_mat, alpha=alpha)

        methods = {}
        for mname, rej in (("sign_flip_holm", sf_rej), ("bootstrap_holm", bt_rej), ("paired_t_holm", tt_rej)):
            k = int(np.sum(rej))
            fwer = float(k / n_mc)
            ci_lo, ci_hi = clopper_pearson_ci(k, n_mc, alpha=0.05)
            methods[mname] = {
                "k_rejects": k,
                "n_mc": n_mc,
                "fwer": fwer,
                "ci95_clopper_pearson": [ci_lo, ci_hi],
                "controls_alpha_within_ci": bool(ci_lo <= alpha),
            }
        results[key] = {
            "description": desc,
            "assumption_sign_symmetry_holds": key != "asymmetric_weak_null_violation",
            "methods": methods,
        }

    # Exact Phipson-Smyth +1 Holm granularity floor: min_p_holm = m / (B + 1) < alpha => B >= floor(m / alpha)
    min_b_for_alpha = int(math.floor(m_contrasts / alpha))
    return {
        "seed_used": seed,
        "held_out_seed_2026_touched": False,
        "n_starts": n_starts,
        "m_contrasts": m_contrasts,
        "sigma_d": sigma_d,
        "n_mc": n_mc,
        "n_resamples": n_resamples,
        "alpha": alpha,
        "granularity_floor": {
            "min_p_holm_at_n_resamples": float(m_contrasts / (n_resamples + 1)),
            "min_p_holm_at_B_10000": float(m_contrasts / 10001),
            "min_B_required_for_holm_alpha_005": min_b_for_alpha,
        },
        "regimes": results,
    }
