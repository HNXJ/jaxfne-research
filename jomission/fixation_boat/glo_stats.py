"""Canonical seed-level statistical inference and metric utilities for Fixation-GLO.

Enforces explicit metric-specific nulls (e.g., 0.5 for ROC-AUC and binary accuracy,
0.0 for signed contrasts/correlations/d-prime), guards zero-variance arrays cleanly,
and separates descriptive non-negative summaries from hypothesis tests on paired
contrasts.
"""
from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np
from scipy import stats


def seed_inference(
    values: list[float] | np.ndarray,
    *,
    null_value: float = 0.0,
    metric_kind: str = "contrast",
) -> dict[str, Any]:
    """Summarize seed-level observations and (when applicable) test against ``null_value``.

    Parameters
    ----------
    values:
        One scalar value per seed.
    null_value:
        Reference value under the null hypothesis (e.g. ``0.5`` for ROC-AUC /
        binary accuracy, ``0.0`` for paired contrasts, correlations, and d').
    metric_kind:
        One of ``"contrast"``, ``"paired_contrast"``, ``"roc_auc"``,
        ``"binary_accuracy"``, ``"proportion_vs_half"``, ``"correlation"``,
        ``"dprime"``, ``"autocorr"``, or ``"descriptive"``. When
        ``"descriptive"``, no one-sample hypothesis test is run.
    """
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("values must be a non-empty 1D sequence")
    if not np.all(np.isfinite(arr)):
        raise ValueError("values must be finite")

    n = int(arr.size)
    mu = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    sem = float(sd / math.sqrt(max(n, 1)))
    t_crit = float(stats.t.ppf(0.975, df=max(n - 1, 1))) if n > 1 else 0.0

    base: dict[str, Any] = {
        "n_seeds": n,
        "metric_kind": str(metric_kind),
        "per_seed": [float(x) for x in arr],
        "mean": mu,
        "sd": sd,
        "sem": sem,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "ci95": [float(mu - t_crit * sem), float(mu + t_crit * sem)],
    }

    if metric_kind == "descriptive":
        base["null_value"] = None
        base["hypothesis_test_applicable"] = False
        base["cohens_dz"] = None
        base["paired_t_stat"] = None
        base["paired_t_p"] = None
        base["exact_sign_flip_p_two_sided"] = None
        base["n_seeds_above_null"] = None
        base["n_seeds_below_null"] = None
        return base

    null_f = float(null_value)
    shifted = arr - null_f
    abs_obs = abs(mu - null_f)

    # Exact two-sided sign-flip test over {-1, +1}^n for n <= 16.
    if n <= 16:
        n_ext = 0
        for signs in itertools.product((-1.0, 1.0), repeat=n):
            if abs(float(np.mean(shifted * np.asarray(signs, dtype=np.float64)))) >= abs_obs - 1e-15:
                n_ext += 1
        p_flip = float(n_ext / (2 ** n))
    else:
        p_flip = None

    zero_var = sd <= 1e-12
    zero_var_non_null = False
    if zero_var:
        if abs_obs <= 1e-12:
            dz: float | None = 0.0
            t_stat_out: float | None = 0.0
            t_p_out: float | None = 1.0
            p_flip = 1.0 if p_flip is not None else None
        else:
            # Constant non-null shift across all seeds: Cohen's d and t diverge;
            # report None rather than a bogus 1e11 sentinel.
            zero_var_non_null = True
            dz = None
            t_stat_out = None
            t_p_out = 0.0
            if p_flip is not None:
                p_flip = float(2.0 / (2 ** n)) if n >= 1 else 1.0
    else:
        dz = float((mu - null_f) / sd)
        if n > 1:
            t_res = stats.ttest_1samp(arr, popmean=null_f)
            t_stat_val = float(t_res.statistic)
            t_p_val = float(t_res.pvalue)
            t_stat_out = t_stat_val if math.isfinite(t_stat_val) else None
            t_p_out = t_p_val if math.isfinite(t_p_val) else None
        else:
            t_stat_out = 0.0
            t_p_out = 1.0

    base.update(
        {
            "null_value": null_f,
            "hypothesis_test_applicable": True,
            "zero_variance": bool(zero_var),
            "zero_variance_non_null": bool(zero_var_non_null),
            "cohens_dz": dz,
            "paired_t_stat": t_stat_out,
            "paired_t_p": t_p_out,
            "exact_sign_flip_p_two_sided": p_flip,
            "n_seeds_above_null": int(np.sum(shifted > 1e-15)),
            "n_seeds_below_null": int(np.sum(shifted < -1e-15)),
            "n_seeds_equal_null": int(np.sum(np.abs(shifted) <= 1e-15)),
        }
    )
    return base


def paired_contrast(
    a: list[float] | np.ndarray,
    b: list[float] | np.ndarray,
    *,
    label: str = "",
) -> dict[str, Any]:
    """Paired seed-level contrast ``a - b`` tested against null ``0.0``."""
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    if arr_a.shape != arr_b.shape:
        raise ValueError(f"paired_contrast shape mismatch: {arr_a.shape} vs {arr_b.shape}")
    out = seed_inference(arr_a - arr_b, null_value=0.0, metric_kind="paired_contrast")
    if label:
        out["label"] = str(label)
    return out


def roc_auc(pos_vals: np.ndarray | list[float], neg_vals: np.ndarray | list[float]) -> float:
    """Exact Mann-Whitney ROC-AUC with tie weight 0.5."""
    p = np.asarray(pos_vals, dtype=np.float64)
    n = np.asarray(neg_vals, dtype=np.float64)
    if p.size == 0 or n.size == 0:
        return 0.5
    diff = p[:, None] - n[None, :]
    return float(np.mean((diff > 0.0) + 0.5 * (diff == 0.0)))


def binary_entropy(p: float) -> float:
    """Shannon entropy (bits) of a Bernoulli(p) random variable."""
    p_c = float(np.clip(p, 0.0, 1.0))
    if p_c <= 0.0 or p_c >= 1.0:
        return 0.0
    return float(-(p_c * math.log2(p_c) + (1.0 - p_c) * math.log2(1.0 - p_c)))
