"""Design-based exchangeability and asymmetric-null alternative inference qualification."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import stats as sp_stats

from jomission.fixation_boat.inference_qualification import (
    _vectorized_paired_t_holm_reject,
    _vectorized_sign_flip_holm_reject,
    clopper_pearson_ci,
)
from jomission.fixation_boat.stats import holm_step_down


def _vectorized_studentized_boot_t_holm_reject(
    d_mat: np.ndarray,
    *,
    rng: np.random.Generator,
    n_resamples: int,
    alpha: float,
) -> np.ndarray:
    """Vectorized symmetric studentized bootstrap-t + Holm across [n_mc, m_contrasts, n_starts]."""
    n_mc, m_contrasts, n_starts = d_mat.shape
    p_raw = np.empty((n_mc, m_contrasts), dtype=np.float64)
    sqrt_n = math.sqrt(float(n_starts))
    for j in range(m_contrasts):
        dj = d_mat[:, j, :]  # [n_mc, n_starts]
        obs_mean = np.mean(dj, axis=1)
        obs_se = np.std(dj, axis=1, ddof=1) / sqrt_n
        t_obs = np.where(obs_se > 1e-12, np.abs(obs_mean) / obs_se, 0.0)

        idx = rng.integers(0, n_starts, size=(n_resamples, n_starts))
        boot = dj[:, idx]  # [n_mc, n_resamples, n_starts]
        b_mean = np.mean(boot, axis=2) - obs_mean[:, None]
        b_se = np.std(boot, axis=2, ddof=1) / sqrt_n
        t_boot = np.where(b_se > 1e-12, np.abs(b_mean) / b_se, 0.0)
        ge = np.sum(t_boot >= (t_obs[:, None] - 1e-12), axis=1)
        p_raw[:, j] = np.where(obs_se > 1e-12, (1.0 + ge) / float(1 + n_resamples), 1.0)

    rejects = np.zeros(n_mc, dtype=bool)
    for i in range(n_mc):
        hp = holm_step_down(p_raw[i].tolist(), tie_order="stable")
        if any(p < alpha for p in hp):
            rejects[i] = True
    return rejects


def _vectorized_wilcoxon_holm_reject(d_mat: np.ndarray, *, alpha: float) -> np.ndarray:
    """Paired Wilcoxon signed-rank + Holm across [n_mc, m_contrasts, n_starts]."""
    n_mc, m_contrasts, _ = d_mat.shape
    rejects = np.zeros(n_mc, dtype=bool)
    for i in range(n_mc):
        p_raw = []
        for j in range(m_contrasts):
            dj = d_mat[i, j]
            if np.any(dj != 0.0):
                p_raw.append(float(sp_stats.wilcoxon(dj, zero_method="wilcox", alternative="two-sided").pvalue))
            else:
                p_raw.append(1.0)
        hp = holm_step_down(p_raw, tie_order="stable")
        if any(p < alpha for p in hp):
            rejects[i] = True
    return rejects


def qualify_asymmetric_alternatives(
    n_starts: int = 20,
    m_contrasts: int = 7,
    sigma_d: float = 0.20,
    n_mc: int = 1200,
    n_resamples: int = 600,
    alpha: float = 0.05,
    seed: int = 2025,
) -> dict[str, Any]:
    """Compare sign-flip, studentized bootstrap-t, Wilcoxon, and paired-t under design-exchangeable & asymmetric nulls."""
    if int(seed) == 2026:
        raise ValueError("Held-out seed 2026 must never be used.")
    if int(seed) == 1377:
        raise ValueError(
            "Held-out seed 1377 is locked (docs/AUTHORITY_RULING_2026-12-22_FIXATION_HELDOUT_SEED.md)."
        )

    rng = np.random.default_rng(seed)

    # 1. Design-based exchangeability: strongly skewed marginals Beta(0.5, 2.0) quantized 1/120,
    #    yet X_S and X_ref are i.i.d. per seed -> d_i = X_S - X_ref is strictly symmetric by design.
    k_steps = 120.0
    xs_skew = np.round(rng.beta(0.5, 2.0, size=(n_mc, m_contrasts, n_starts)) * k_steps) / k_steps
    xr_skew = np.round(rng.beta(0.5, 2.0, size=(n_mc, m_contrasts, n_starts)) * k_steps) / k_steps
    d_design = xs_skew - xr_skew

    # 2. Asymmetric weak null (skewness +2, mean 0) at n=20
    d_asym_20 = sigma_d * (rng.exponential(1.0, size=(n_mc, m_contrasts, n_starts)) - 1.0)

    # 3. Asymmetric weak null (skewness +2, mean 0) at n=40 (tests Edgeworth convergence of bootstrap-t)
    d_asym_40 = sigma_d * (rng.exponential(1.0, size=(n_mc, m_contrasts, 2 * n_starts)) - 1.0)

    regimes = [
        ("design_exchangeable_skewed", "Skewed marginals Beta(0.5,2.0), exchangeable by design (n=20)", d_design),
        ("asymmetric_weak_null_n20", "Non-exchangeable zero-mean Exp(1)-1 (skew=+2, n=20)", d_asym_20),
        ("asymmetric_weak_null_n40", "Non-exchangeable zero-mean Exp(1)-1 (skew=+2, n=40)", d_asym_40),
    ]

    out: dict[str, Any] = {}
    for key, desc, d_mat in regimes:
        sf = _vectorized_sign_flip_holm_reject(d_mat, rng=np.random.default_rng(seed + 11), n_resamples=n_resamples, alpha=alpha)
        st = _vectorized_studentized_boot_t_holm_reject(d_mat, rng=np.random.default_rng(seed + 12), n_resamples=n_resamples, alpha=alpha)
        wx = _vectorized_wilcoxon_holm_reject(d_mat, alpha=alpha)
        tt = _vectorized_paired_t_holm_reject(d_mat, alpha=alpha)

        methods = {}
        for mname, rej in (
            ("sign_flip_holm", sf),
            ("studentized_boot_t_holm", st),
            ("wilcoxon_holm", wx),
            ("paired_t_holm", tt),
        ):
            k = int(np.sum(rej))
            fwer = float(k / n_mc)
            ci_lo, ci_hi = clopper_pearson_ci(k, n_mc, alpha=0.05)
            methods[mname] = {
                "k_rejects": k,
                "n_mc": n_mc,
                "fwer": fwer,
                "ci95_clopper_pearson": [ci_lo, ci_hi],
                "ci_compatible_with_alpha": bool(ci_lo <= alpha <= ci_hi),
                "ci_not_exceeding_alpha": bool(ci_lo <= alpha),
            }
        out[key] = {"description": desc, "n": int(d_mat.shape[2]), "methods": methods}

    return {
        "seed_used": seed,
        "held_out_seed_2026_touched": False,
        "ci_compatibility_not_proof": True,
        "m_contrasts": m_contrasts,
        "n_mc": n_mc,
        "n_resamples": n_resamples,
        "alpha": alpha,
        "regimes": out,
    }
