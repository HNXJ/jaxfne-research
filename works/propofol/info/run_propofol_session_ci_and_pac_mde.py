#!/usr/bin/env python3
"""PROPOFOL-SESSION-CI: Session/block-level EC50 profile CIs & closed-loop PAC MDE + n=15 expansion.

Computes:
  Part 1 — Replacing correlated-bin (n_obs = 4,260) EC50 profile intervals:
    1a. Exact residual autocorrelation and Bartlett effective sample size N_eff across the
        15 public Bastos et al. (2021) training sessions (7 Mary, 8 MrJones; stride=6, 30 s bins).
    1b. Session-scaled quasi-profile likelihood (n_eff = 15 vs legacy n_obs = 4,260) across
        all 6 v2 free parameters from propofol_v2_bootstrap_and_dosing_v1.json (read-only).
    1c. 25-point EC50 profile grid [2.0, 8.0] ug/mL with per-session (15 x 25) and per-block
        (150 s contiguous blocks) SSE decomposition, driving:
          - Session-cluster bootstrap (B = 2,000): percentile CI + LR-calibrated profile CI
          - Animal-stratified session-cluster bootstrap (B = 2,000): 7 Mary + 8 MrJones
          - Within-session temporal block bootstrap (B = 2,000, 150 s blocks)
          - Exact Leave-One-Session-Out (LOSO) jackknife (n = 15)

  Part 2 — Closed-loop TC-RE <-> NMM PAC surrogate null:
    2a. Exact finite-sample noncentral-t 80%/90%-power MDE, required n, TOST 90% equivalence
        bound, and exact sign-flip p-values across all 10 published n=5 contrasts (gain 0.06 & 0.25).
    2b. Independent n=15 closed-loop PAC expansion at gain=0.06 (original [9211..9215] +
        fresh disjoint [9221..9230]) on jaxfne>=0.5.19 CPU, reporting fresh n=10 and pooled
        n=15 separately with exact 2^15=32,768 sign-flip p-values and Holm-Bonferroni correction.

Legacy receipts under results/propofol/ are strictly read-only.
"""
from __future__ import annotations

import itertools
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy import optimize, stats

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "scripts"
for _p in (str(ROOT), str(SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import jaxfne  # noqa: E402
from jaxfne.multiscale.pkpd import hill_occupancy  # noqa: E402
from jomission.propofol_multiscale import default_conductance_nmm_params  # noqa: E402
from jomission.propofol_public_loaders import load_bastos_sua_sessions  # noqa: E402
from run_propofol_final_closure_controls import _run_closed_loop_arm_block  # noqa: E402
from run_propofol_v2_mechanistic_discovery import (  # noqa: E402
    BOUNDS_V2,
    FIT_KEYS_V2,
    _prepare_session_tensors,
    make_loss_and_grad_v2,
)

RES_DIR = ROOT / "results" / "propofol"
OUT_PATH = ROOT / "works" / "propofol" / "data" / "propofol_session_ci_and_pac_mde_v1.json"

DELTA_NLL_THRESH_95 = 1.920729410347062  # chi2_1(0.95) / 2
PAC_COMPARATOR_KEYS: tuple[tuple[str, str], ...] = (
    ("M5_minus_M4_open_loop_biophys_tc", "M4_open_loop_biophys_tc"),
    ("M5_minus_M4_phase_shuffled_tc", "M4_phase_shuffled_tc"),
    ("M5_minus_M4_spectrum_matched_iaaft", "M4_spectrum_matched_iaaft"),
    ("M5_minus_M4_matched_dc", "M4_matched_dc"),
    ("M5_minus_M2_nmm_only", "M2_nmm_only"),
)


def _interp_profile_ci(grid: np.ndarray, dnll: np.ndarray, thresh: float = DELTA_NLL_THRESH_95) -> list[float]:
    """Piecewise-linear interpolated 95% profile-likelihood interval around the minimum."""
    g = np.asarray(grid, dtype=np.float64)
    y = np.asarray(dnll, dtype=np.float64)
    i_min = int(np.argmin(y))
    if y[i_min] > thresh:
        return [float(g[i_min]), float(g[i_min])]

    # Left crossing
    ci_lo = float(g[0])
    for i in range(i_min, 0, -1):
        if y[i - 1] > thresh >= y[i]:
            frac = (thresh - y[i]) / max(y[i - 1] - y[i], 1e-18)
            ci_lo = float(g[i] - frac * (g[i] - g[i - 1]))
            break

    # Right crossing
    ci_hi = float(g[-1])
    for i in range(i_min, y.size - 1):
        if y[i] <= thresh < y[i + 1]:
            frac = (thresh - y[i]) / max(y[i + 1] - y[i], 1e-18)
            ci_hi = float(g[i] + frac * (g[i + 1] - g[i]))
            break

    return [ci_lo, ci_hi]


def _arg_min_quad(grid: np.ndarray, curve: np.ndarray) -> float:
    """Quadratic interpolation of the minimum around the discrete grid argmin."""
    idx = int(np.argmin(curve))
    if idx == 0 or idx == curve.size - 1:
        return float(grid[idx])
    x0, x1, x2 = float(grid[idx - 1]), float(grid[idx]), float(grid[idx + 1])
    y0, y1, y2 = float(curve[idx - 1]), float(curve[idx]), float(curve[idx + 1])
    denom = (x1 - x0) * (y1 - y2) - (x1 - x2) * (y1 - y0)
    if abs(denom) < 1e-18:
        return x1
    num = ((x1 - x0) ** 2) * (y1 - y2) - ((x1 - x2) ** 2) * (y1 - y0)
    x_star = x1 - 0.5 * num / denom
    return float(np.clip(x_star, x0, x2))


def _bartlett_neff(resid_np: np.ndarray, mask_np: np.ndarray, dt_s: float = 30.0, max_lag: int = 15) -> dict[str, Any]:
    """Compute pooled within-(session, area) residual ACF and Bartlett effective sample size."""
    s_cnt, t_cnt, a_cnt = resid_np.shape
    n_obs = int(np.sum(mask_np > 0.5))
    acf = np.zeros(max_lag, dtype=np.float64)
    # Global variance of valid residuals
    valid = resid_np[mask_np > 0.5]
    r_mean = float(np.mean(valid))
    r_var = float(np.mean((valid - r_mean) ** 2))
    denom_pairs = np.zeros(max_lag, dtype=np.int64)
    for k in range(1, max_lag + 1):
        num = 0.0
        cnt = 0
        for s in range(s_cnt):
            for a in range(a_cnt):
                m1 = mask_np[s, :-k, a] > 0.5
                m2 = mask_np[s, k:, a] > 0.5
                both = m1 & m2
                if np.any(both):
                    x1 = resid_np[s, :-k, a][both] - r_mean
                    x2 = resid_np[s, k:, a][both] - r_mean
                    num += float(np.sum(x1 * x2))
                    cnt += int(np.sum(both))
        denom_pairs[k - 1] = cnt
        acf[k - 1] = (num / max(cnt, 1)) / max(r_var, 1e-18)

    weights = np.array([1.0 - k / (max_lag + 1.0) for k in range(1, max_lag + 1)], dtype=np.float64)
    ifac = float(max(1.0, 1.0 + 2.0 * np.sum(weights * np.maximum(acf, 0.0))))
    n_eff = float(n_obs / ifac)
    # Implied AR(1) correlation timescale from lag-1 autocorrelation
    rho1 = float(np.clip(acf[0], 1e-6, 0.999999))
    tau_corr_s = float(-dt_s / math.log(rho1))
    return {
        "n_obs": n_obs,
        "dt_bin_s": dt_s,
        "max_lag": max_lag,
        "residual_mean": r_mean,
        "residual_sd": float(math.sqrt(max(r_var, 0.0))),
        "acf_lags_1_to_k": [float(x) for x in acf],
        "pair_counts_lags_1_to_k": [int(c) for c in denom_pairs],
        "integrated_autocorr_time_bins": ifac,
        "bartlett_n_eff": n_eff,
        "inflation_factor_n_obs_over_neff": ifac,
        "implied_ar1_tau_corr_s": tau_corr_s,
    }


def _exact_sign_flip_p(diffs: np.ndarray) -> float:
    """Exact two-sided paired sign-flip permutation p-value over all 2^n flips (n <= 18)."""
    d = np.asarray(diffs, dtype=np.float64)
    n = int(d.size)
    if n > 18:
        raise ValueError(f"Exact enumeration infeasible for n={n}")
    obs_abs = abs(float(np.mean(d)))
    # Vectorized enumeration using bitmasks in chunks
    total = 1 << n
    signs_bits = (np.arange(total, dtype=np.int32)[:, None] >> np.arange(n, dtype=np.int32)[None, :]) & 1
    signs = np.where(signs_bits == 1, 1.0, -1.0)
    means_abs = np.abs(signs @ d) / float(n)
    # Account for floating-point ties cleanly
    ge_count = int(np.sum(means_abs >= obs_abs - 1e-15))
    return float(ge_count / total)


def _holm_adjust(pvals: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni step-down adjusted p-values."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: dict[str, float] = {}
    running_max = 0.0
    for idx, (k, p) in enumerate(items):
        val = min(1.0, float(p) * float(m - idx))
        running_max = max(running_max, val)
        adj[k] = running_max
    return adj


def _two_sided_nct_power(t_crit: float, df: int, nc: float) -> float:
    p_upper = float(stats.nct.sf(t_crit, df=df, nc=nc))
    p_lower = float(stats.nct.cdf(-t_crit, df=df, nc=nc))
    if not math.isfinite(p_lower):
        p_lower = 0.0
    if not math.isfinite(p_upper):
        p_upper = 1.0 if nc > t_crit else 0.0
    return p_upper + p_lower


def _solve_ncp_for_power(df: int, target_power: float = 0.80, alpha: float = 0.05) -> float:
    """Exact noncentrality parameter delta for two-sided t-test at (alpha, df, power)."""
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=df))

    def _power_minus_target(delta: float) -> float:
        return _two_sided_nct_power(t_crit, df, delta) - target_power

    hi = 6.0
    while _power_minus_target(hi) < 0.0 and hi < 20.0:
        hi += 2.0
    return float(optimize.brentq(_power_minus_target, 0.0, hi, xtol=1e-10))


def _min_n_for_power(dz: float, target_power: float = 0.80, alpha: float = 0.05, n_max: int = 5000) -> int | None:
    """Smallest integer n >= 2 achieving >= target_power in two-sided paired t-test."""
    dz_abs = abs(float(dz))
    if dz_abs < 1e-12:
        return None
    for n in range(2, n_max + 1):
        df = n - 1
        t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=df))
        nc = dz_abs * math.sqrt(n)
        pwr = _two_sided_nct_power(t_crit, df, nc)
        if pwr >= target_power:
            return n
    return None


def _audit_pac_contrast(m5_vals: np.ndarray, ctrl_vals: np.ndarray, *, alpha: float = 0.05) -> dict[str, Any]:
    """Compute paired t, exact sign-flip, exact nct MDE_80/MDE_90, required n, and TOST 90% bound."""
    a = np.asarray(m5_vals, dtype=np.float64)
    b = np.asarray(ctrl_vals, dtype=np.float64)
    diffs = a - b
    n = int(diffs.size)
    df = n - 1
    mean_d = float(np.mean(diffs))
    sd_d = float(np.std(diffs, ddof=1))
    se_d = sd_d / math.sqrt(n)
    t_crit_95 = float(stats.t.ppf(1.0 - 0.05 / 2.0, df=df))
    t_crit_90 = float(stats.t.ppf(1.0 - 0.05, df=df))  # one-sided 5% for 90% TOST CI
    t_stat = mean_d / max(se_d, 1e-18)
    p_t = float(2.0 * stats.t.sf(abs(t_stat), df=df))
    p_sf = _exact_sign_flip_p(diffs)
    dz = mean_d / max(sd_d, 1e-18)

    delta_80 = _solve_ncp_for_power(df, target_power=0.80, alpha=alpha)
    delta_90 = _solve_ncp_for_power(df, target_power=0.90, alpha=alpha)
    mde_80 = float(delta_80 * se_d)
    mde_90 = float(delta_90 * se_d)
    ctrl_mean = float(np.mean(b))
    tost_lo = mean_d - t_crit_90 * se_d
    tost_hi = mean_d + t_crit_90 * se_d
    tost_bound = float(max(abs(tost_lo), abs(tost_hi)))

    return {
        "n": n,
        "df": df,
        "mean_diff": mean_d,
        "sd_diff": sd_d,
        "se_diff": se_d,
        "ci95_low": float(mean_d - t_crit_95 * se_d),
        "ci95_high": float(mean_d + t_crit_95 * se_d),
        "n_positive": int(np.sum(diffs > 0.0)),
        "t_stat": float(t_stat),
        "p_t_two_sided": p_t,
        "p_sign_flip_exact": p_sf,
        "cohens_dz": float(dz),
        "ncp_80": delta_80,
        "ncp_90": delta_90,
        "mde_80_mi": mde_80,
        "mde_90_mi": mde_90,
        "mde_80_pct_of_ctrl": float(100.0 * mde_80 / max(abs(ctrl_mean), 1e-18)),
        "mde_80_over_obs_ratio": float(mde_80 / max(abs(mean_d), 1e-18)),
        "n_required_80_at_obs_dz": _min_n_for_power(dz, 0.80, alpha),
        "n_required_80_at_dmi_0p002": _min_n_for_power(0.002 / max(sd_d, 1e-18), 0.80, alpha),
        "n_required_80_at_dmi_0p005": _min_n_for_power(0.005 / max(sd_d, 1e-18), 0.80, alpha),
        "tost_90_ci_low": float(tost_lo),
        "tost_90_ci_high": float(tost_hi),
        "tost_90_min_equiv_bound_mi": tost_bound,
    }


def _run_part1_session_ci() -> dict[str, Any]:
    t0 = time.perf_counter()
    v2_disc = json.loads((RES_DIR / "propofol_v2_mechanistic_discovery_v1.json").read_text(encoding="utf-8"))
    v2_boot = json.loads((RES_DIR / "propofol_v2_bootstrap_and_dosing_v1.json").read_text(encoding="utf-8"))
    v4_qual = json.loads((RES_DIR / "propofol_v4_joint_empirical_qual_v1.json").read_text(encoding="utf-8"))

    pc = v2_disc["action1_silencing_repair"]["partition_c_chrono_70_30"]
    fixed_p = default_conductance_nmm_params()
    h_base_4 = np.asarray(pc["h_base_4_awake_locked"], dtype=np.float64)
    x_mle = np.array([pc["fitted_params"][k] for k in FIT_KEYS_V2], dtype=np.float64)

    sua = load_bastos_sua_sessions()
    mary_sua = [s for s in sua if s["animal_id"] == "Mary"]
    jones_sua = [s for s in sua if s["animal_id"] == "MrJones"]
    tr_sua = mary_sua[:7] + jones_sua[:8]
    n_sess = len(tr_sua)
    mary_idx = np.array([i for i, s in enumerate(tr_sua) if s["animal_id"] == "Mary"], dtype=np.int64)
    jones_idx = np.array([i for i, s in enumerate(tr_sua) if s["animal_id"] == "MrJones"], dtype=np.int64)
    tr_d = _prepare_session_tensors(tr_sua, stride=6)

    val_and_grad, pred_fn = make_loss_and_grad_v2(tr_d, h_base_4, fixed_p)
    f_mle, _ = val_and_grad(jnp.asarray(x_mle, dtype=jnp.float64))
    f_mle_val = float(f_mle)
    pred_np = np.asarray(pred_fn(jnp.asarray(x_mle, dtype=jnp.float64)), dtype=np.float64)
    obs_np = np.asarray(tr_d["obs_clean"], dtype=np.float64)
    mask_np = np.asarray(tr_d["mask"], dtype=np.float64)
    resid_np = (pred_np - obs_np) * mask_np
    dt_bin_s = float(np.median(np.diff(tr_d["tv"][0])))

    # 1a. Bartlett N_eff
    bartlett = _bartlett_neff(resid_np, mask_np, dt_s=dt_bin_s, max_lag=15)

    # 1b. Exact session-scaled quasi-profile likelihood (n_eff = 15 vs legacy n_obs = 4,260) on all 6 params
    legacy_prof = v2_boot["profile_likelihood_1d"]
    n_obs_legacy = int(legacy_prof["n_obs"])
    scale_n15 = float(n_sess) / float(n_obs_legacy)
    session_scaled_6params: dict[str, Any] = {}
    for k, pd in legacy_prof["parameters"].items():
        g = np.asarray(pd["grid"], dtype=np.float64)
        dn_4260 = np.asarray(pd["delta_nll"], dtype=np.float64)
        dn_15 = dn_4260 * scale_n15
        ci_4260 = _interp_profile_ci(g, dn_4260, DELTA_NLL_THRESH_95)
        ci_15 = _interp_profile_ci(g, dn_15, DELTA_NLL_THRESH_95)
        session_scaled_6params[k] = {
            "mle": float(pd["mle"]),
            "grid": [float(v) for v in g],
            "delta_nll_4260": [float(v) for v in dn_4260],
            "delta_nll_n15": [float(v) for v in dn_15],
            "ci95_legacy_4260_interp": ci_4260,
            "ci95_session_n15_interp": ci_15,
            "width_ratio_n15_over_4260": float(
                (ci_15[1] - ci_15[0]) / max(ci_4260[1] - ci_4260[0], 1e-18)
            ),
            "hit_left_n15": bool(dn_15[0] <= DELTA_NLL_THRESH_95),
            "hit_right_n15": bool(dn_15[-1] <= DELTA_NLL_THRESH_95),
        }

    # 1c. 25-point EC50 profile with per-session & per-block (5 stride-6 bins = 150 s) SSE decomposition
    grid_ec50 = np.linspace(2.0, 8.0, 25)
    block_len = 5  # 5 * 30 s = 150 s contiguous blocks
    t_len = int(obs_np.shape[1])
    n_blocks = t_len // block_len
    n_trimmed = t_len - n_blocks * block_len

    sess_sse = np.zeros((n_sess, grid_ec50.size), dtype=np.float64)
    block_sse = np.zeros((n_sess, n_blocks, grid_ec50.size), dtype=np.float64)
    sess_n = np.sum(mask_np, axis=(1, 2))
    block_n = np.sum(mask_np[:, : n_blocks * block_len, :].reshape(n_sess, n_blocks, block_len, 4), axis=(2, 3))
    prof_loss_total = np.zeros(grid_ec50.size, dtype=np.float64)
    prof_params: list[list[float]] = []

    sub_bounds = list(BOUNDS_V2)
    x_warm = x_mle.copy()
    for gi, ec_val in enumerate(grid_ec50):
        sub_bounds[0] = (float(ec_val), float(ec_val))
        x0 = x_warm.copy()
        x0[0] = float(ec_val)

        def _fg(x_np: np.ndarray) -> tuple[float, np.ndarray]:
            v, grad = val_and_grad(jnp.asarray(x_np, dtype=jnp.float64))
            gn = np.array(grad, dtype=np.float64, copy=True)
            gn[0] = 0.0
            return float(v), gn

        opt = optimize.minimize(
            _fg,
            x0,
            method="L-BFGS-B",
            jac=True,
            bounds=sub_bounds,
            options={"ftol": 1e-10, "gtol": 1e-6, "maxiter": 120},
        )
        x_opt = np.asarray(opt.x, dtype=np.float64)
        x_warm = x_opt.copy()
        prof_params.append([float(v) for v in x_opt])
        prof_loss_total[gi] = float(opt.fun)

        pred_g = np.asarray(pred_fn(jnp.asarray(x_opt, dtype=jnp.float64)), dtype=np.float64)
        sq = ((pred_g - obs_np) * mask_np) ** 2
        sess_sse[:, gi] = np.sum(sq, axis=(1, 2))
        block_sse[:, :, gi] = np.sum(
            sq[:, : n_blocks * block_len, :].reshape(n_sess, n_blocks, block_len, 4), axis=(2, 3)
        )

    # Total SSE profile & MLE reference index
    total_sse = np.sum(sess_sse, axis=0)
    total_n = float(np.sum(sess_n))
    ec50_mle = float(x_mle[0])
    i_mle_grid = int(np.argmin(np.abs(grid_ec50 - ec50_mle)))
    dnll_grid_4260 = 0.5 * total_n * np.log(np.maximum(total_sse, 1e-18) / max(float(np.min(total_sse)), 1e-18))
    dnll_grid_n15 = dnll_grid_4260 * scale_n15
    dnll_grid_bartlett = dnll_grid_4260 * (bartlett["bartlett_n_eff"] / max(total_n, 1.0))

    # Deterministic vectorized bootstraps (B = 2,000, seed = 20261226)
    rng = np.random.default_rng(20261226)
    n_boot = 2000

    def _summarize_boot_curves(curves_sse: np.ndarray, curves_n: np.ndarray) -> dict[str, Any]:
        # Each row b is a resampled total SSE curve over the 25 EC50 grid points
        ec_stars = np.array([_arg_min_quad(grid_ec50, curves_sse[b]) for b in range(curves_sse.shape[0])], dtype=np.float64)
        sse_min = np.min(curves_sse, axis=1)
        sse_at_mle = curves_sse[:, i_mle_grid]
        lr_stats = 0.5 * curves_n * np.log(np.maximum(sse_at_mle, 1e-18) / np.maximum(sse_min, 1e-18))
        c95 = float(np.quantile(lr_stats, 0.95))
        cal_ci = _interp_profile_ci(grid_ec50, dnll_grid_4260, thresh=c95)
        return {
            "n_boot": int(curves_sse.shape[0]),
            "ec50_mean": float(np.mean(ec_stars)),
            "ec50_median": float(np.median(ec_stars)),
            "ec50_sd": float(np.std(ec_stars, ddof=1)),
            "ec50_ci95_percentile": [float(np.quantile(ec_stars, 0.025)), float(np.quantile(ec_stars, 0.975))],
            "ec50_q05_q95": [float(np.quantile(ec_stars, 0.05)), float(np.quantile(ec_stars, 0.95))],
            "calibrated_lr_crit_95": c95,
            "lr_crit_inflation_over_chi2": float(c95 / DELTA_NLL_THRESH_95),
            "calibrated_profile_ci95": cal_ci,
            "calibrated_profile_width": float(cal_ci[1] - cal_ci[0]),
        }

    # (i) Session-cluster bootstrap
    idx_sess = rng.integers(0, n_sess, size=(n_boot, n_sess))
    curves_sess = np.sum(sess_sse[idx_sess], axis=1)  # (B, 25)
    n_sess_boot = np.sum(sess_n[idx_sess], axis=1)
    boot_session = _summarize_boot_curves(curves_sess, n_sess_boot)

    # (ii) Animal-stratified session-cluster bootstrap (7 Mary + 8 MrJones)
    idx_m = mary_idx[rng.integers(0, mary_idx.size, size=(n_boot, mary_idx.size))]
    idx_j = jones_idx[rng.integers(0, jones_idx.size, size=(n_boot, jones_idx.size))]
    idx_strat = np.concatenate([idx_m, idx_j], axis=1)
    curves_strat = np.sum(sess_sse[idx_strat], axis=1)
    n_strat_boot = np.sum(sess_n[idx_strat], axis=1)
    boot_strat = _summarize_boot_curves(curves_strat, n_strat_boot)

    # (iii) Within-session temporal block bootstrap (150 s contiguous blocks)
    curves_blk = np.zeros((n_boot, grid_ec50.size), dtype=np.float64)
    n_blk_boot = np.zeros(n_boot, dtype=np.float64)
    for b in range(n_boot):
        b_idx = rng.integers(0, n_blocks, size=(n_sess, n_blocks))
        rows_s = np.arange(n_sess)[:, None]
        curves_blk[b] = np.sum(block_sse[rows_s, b_idx, :], axis=(0, 1))
        n_blk_boot[b] = float(np.sum(block_n[rows_s, b_idx]))
    boot_block = _summarize_boot_curves(curves_blk, n_blk_boot)

    # (iv) Exact Leave-One-Session-Out (LOSO) Jackknife (n = 15)
    loso_ec50 = np.zeros(n_sess, dtype=np.float64)
    for s in range(n_sess):
        curve_minus_s = total_sse - sess_sse[s]
        loso_ec50[s] = _arg_min_quad(grid_ec50, curve_minus_s)
    jk_mean = float(np.mean(loso_ec50))
    jk_se = float(math.sqrt(((n_sess - 1.0) / float(n_sess)) * np.sum((loso_ec50 - jk_mean) ** 2)))
    t14_crit = float(stats.t.ppf(1.0 - 0.025, df=n_sess - 1))
    jk_rows = [
        {
            "session_idx": int(s),
            "session_id": tr_sua[s]["session_id"],
            "animal_id": tr_sua[s]["animal_id"],
            "ec50_minus_s": float(loso_ec50[s]),
            "delta_from_mean": float(loso_ec50[s] - jk_mean),
        }
        for s in range(n_sess)
    ]
    jk_rows_sorted = sorted(jk_rows, key=lambda r: abs(r["delta_from_mean"]), reverse=True)

    # Side-by-side comparison with existing v2 B=50 and v4 B=40 full 6D L-BFGS-B session bootstraps
    v2_ec = v2_boot["bootstrap_b50_lbfgsb"]["summary"]["ec50_ug_ml"]
    v4_ec = v4_qual["block_d_identifiability_and_4way_dosing"]["bootstrap_b40_session_resampled"]["summary"]["ec50_ug_ml"]

    return {
        "elapsed_s": float(time.perf_counter() - t0),
        "n_train_sessions": n_sess,
        "n_mary": int(mary_idx.size),
        "n_mrjones": int(jones_idx.size),
        "n_obs_total": int(total_n),
        "f_mle_v2": f_mle_val,
        "ec50_mle_v2": ec50_mle,
        "block_len_bins": block_len,
        "block_dur_s": float(block_len * dt_bin_s),
        "n_blocks_per_session": n_blocks,
        "n_trailing_bins_trimmed_per_session": n_trimmed,
        "bartlett_autocorrelation_audit": bartlett,
        "session_scaled_6params_from_v2": session_scaled_6params,
        "ec50_profile_25pt": {
            "grid": [float(v) for v in grid_ec50],
            "total_sse": [float(v) for v in total_sse],
            "delta_nll_4260": [float(v) for v in dnll_grid_4260],
            "delta_nll_bartlett_neff": [float(v) for v in dnll_grid_bartlett],
            "delta_nll_session_n15": [float(v) for v in dnll_grid_n15],
            "ci95_4260_naive": _interp_profile_ci(grid_ec50, dnll_grid_4260),
            "ci95_bartlett_neff": _interp_profile_ci(grid_ec50, dnll_grid_bartlett),
            "ci95_session_n15": _interp_profile_ci(grid_ec50, dnll_grid_n15),
        },
        "bootstrap_session_cluster_b2000": boot_session,
        "bootstrap_animal_stratified_b2000": boot_strat,
        "bootstrap_temporal_block_150s_b2000": boot_block,
        "loso_jackknife_n15": {
            "ec50_mean": jk_mean,
            "ec50_se": jk_se,
            "ci95_t14": [float(jk_mean - t14_crit * jk_se), float(jk_mean + t14_crit * jk_se)],
            "min": float(np.min(loso_ec50)),
            "max": float(np.max(loso_ec50)),
            "top_3_influential_sessions": jk_rows_sorted[:3],
            "per_session": jk_rows,
        },
        "existing_full_6d_bootstraps_reference": {
            "v2_b50_lbfgsb_ec50": {
                "model": "v2_uniform_suppression",
                "q50": float(v2_ec["q50"]),
                "sd": float(v2_ec["sd"]),
                "ci95_q025_q975": [float(v2_ec["q025"]), float(v2_ec["q975"])],
                "q05_q95": [float(v2_ec["q05"]), float(v2_ec["q95"])],
            },
            "v4_b40_lbfgsb_ec50": {
                "model": "v4_heterog_suppression_s1",
                "q50": float(v4_ec["q50"]),
                "sd": float(v4_ec["sd"]),
                "q05_q95": [float(v4_ec["q05"]), float(v4_ec["q95"])],
                "note": "Different structural model (S1 heterogeneous suppression) and baseline resampling.",
            },
        },
    }


def _run_part2_pac_mde_and_expansion() -> dict[str, Any]:
    t0 = time.perf_counter()
    closure = json.loads((RES_DIR / "propofol_final_closure_controls_v1.json").read_text(encoding="utf-8"))
    s3 = json.loads((RES_DIR / "propofol_stage3_multiscale_calibration_v1.json").read_text(encoding="utf-8"))

    # 2a. Exact finite-sample noncentral-t MDE audit on published n=5 receipt (both gains)
    audit_n5: dict[str, Any] = {}
    for gain_key in ("part_a1_a2_closed_loop_gain_0p06", "part_a1_a2_closed_loop_gain_0p25"):
        block = closure[gain_key]
        m5_vals = np.asarray(block["arms"]["M5_true_closed_loop"]["tort_pac_mi"]["values"], dtype=np.float64)
        contrasts_out: dict[str, Any] = {}
        for cname, ctrl_arm in PAC_COMPARATOR_KEYS:
            c_vals = np.asarray(block["arms"][ctrl_arm]["tort_pac_mi"]["values"], dtype=np.float64)
            contrasts_out[cname] = _audit_pac_contrast(m5_vals, c_vals)
        holm_t = _holm_adjust({k: v["p_t_two_sided"] for k, v in contrasts_out.items()})
        holm_sf = _holm_adjust({k: v["p_sign_flip_exact"] for k, v in contrasts_out.items()})
        for k in contrasts_out:
            contrasts_out[k]["p_t_holm_m5"] = float(holm_t[k])
            contrasts_out[k]["p_sf_holm_m5"] = float(holm_sf[k])
        audit_n5[gain_key] = {
            "cort_to_tc_gain": float(block["cort_to_tc_gain"]),
            "seeds": list(block["seeds"]),
            "n_seeds": int(len(block["seeds"])),
            "exact_sign_flip_floor": float(2.0 / (2 ** len(block["seeds"]))),
            "contrasts": contrasts_out,
        }

    # 2b. Independent n=15 closed-loop PAC expansion at gain=0.06 on jaxfne==0.5.19 CPU
    cal_p = dict(s3["calibrated_params"])
    ce_loc = float(s3["pk_summary"]["nhp1_mean_maint_ce_ug_ml"])
    occ_loc = float(
        hill_occupancy(jnp.array(ce_loc), jnp.array(cal_p["ec50_ug_ml"]), jnp.array(cal_p["hill_n"]), 1.0)
    )
    spm_loc = 1.0 + float(cal_p["spm_max_add"]) * occ_loc
    lam_loc = 1.0 + float(cal_p["nmm_lambda_max_add"]) * occ_loc

    orig_seeds = (9211, 9212, 9213, 9214, 9215)
    fresh_seeds = (9221, 9222, 9223, 9224, 9225, 9226, 9227, 9228, 9229, 9230)
    all_seeds_15 = orig_seeds + fresh_seeds

    t_sim = time.perf_counter()
    exp15 = _run_closed_loop_arm_block(
        cal_p, spm_loc, lam_loc, cort_to_tc_gain=0.06, seeds=all_seeds_15, n_ms=4000, burn_ms=1000
    )
    sim_elapsed_s = float(time.perf_counter() - t_sim)

    def _slice_contrast_block(indices: slice | list[int], label: str) -> dict[str, Any]:
        m5_all = np.asarray(exp15["arms"]["M5_true_closed_loop"]["tort_pac_mi"]["values"], dtype=np.float64)
        m5_sub = m5_all[indices]
        c_out: dict[str, Any] = {}
        for cname, ctrl_arm in PAC_COMPARATOR_KEYS:
            c_all = np.asarray(exp15["arms"][ctrl_arm]["tort_pac_mi"]["values"], dtype=np.float64)
            c_out[cname] = _audit_pac_contrast(m5_sub, c_all[indices])
        holm_t = _holm_adjust({k: v["p_t_two_sided"] for k, v in c_out.items()})
        holm_sf = _holm_adjust({k: v["p_sign_flip_exact"] for k, v in c_out.items()})
        for k in c_out:
            c_out[k]["p_t_holm_m5"] = float(holm_t[k])
            c_out[k]["p_sf_holm_m5"] = float(holm_sf[k])
        n_s = int(m5_sub.size)
        return {
            "label": label,
            "n_seeds": n_s,
            "exact_sign_flip_floor": float(2.0 / (2 ** n_s)),
            "any_ci95_excludes_zero_pos": bool(any(v["ci95_low"] > 0.0 for v in c_out.values())),
            "any_p_sf_holm_lt_0p05": bool(any(v["p_sf_holm_m5"] < 0.05 for v in c_out.values())),
            "contrasts": c_out,
        }

    return {
        "elapsed_s": float(time.perf_counter() - t0),
        "sim_elapsed_s": sim_elapsed_s,
        "published_n5_mde_audit": audit_n5,
        "expansion_gain_0p06_0519": {
            "seeds_all_15": list(all_seeds_15),
            "seeds_orig_5": list(orig_seeds),
            "seeds_fresh_10": list(fresh_seeds),
            "exact_replay_max_abs_diff": float(exp15["exact_replay_max_abs_diff"]),
            "phase_shuffle_max_amp_spec_err": float(exp15["phase_shuffle_max_amp_spec_err"]),
            "iaaft_psd_rel_err_mean": float(exp15["iaaft_psd_rel_err_mean"]),
            "orig_5_repro": _slice_contrast_block(slice(0, 5), "original_n5_0519"),
            "fresh_10_only": _slice_contrast_block(slice(5, 15), "fresh_n10_9221_9230"),
            "pooled_15": _slice_contrast_block(slice(0, 15), "pooled_n15"),
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    jaxfne_ver = str(getattr(jaxfne, "__version__", "0.0.0"))
    parts = tuple(int(t) for t in jaxfne_ver.split(".")[:3] if t.isdigit())
    if parts < (0, 5, 19):
        raise RuntimeError(f"Expected jaxfne>=0.5.19; got {jaxfne_ver}")

    print("Part 1: Session/block-level EC50 profile & bootstrap intervals...", flush=True)
    p1 = _run_part1_session_ci()
    print(
        f"  Bartlett N_eff={p1['bartlett_autocorrelation_audit']['bartlett_n_eff']:.1f} "
        f"(vs {p1['n_obs_total']} bins), "
        f"EC50 CI95: naive4260={p1['ec50_profile_25pt']['ci95_4260_naive']}, "
        f"n15={p1['ec50_profile_25pt']['ci95_session_n15']}, "
        f"sess_cal={p1['bootstrap_session_cluster_b2000']['calibrated_profile_ci95']}, "
        f"LOSO_JK={p1['loso_jackknife_n15']['ci95_t14']}",
        flush=True,
    )

    print("Part 2: Exact n=5 MDE audit & n=15 closed-loop PAC expansion...", flush=True)
    p2 = _run_part2_pac_mde_and_expansion()
    exp = p2["expansion_gain_0p06_0519"]
    print(
        f"  exact_replay={exp['exact_replay_max_abs_diff']:.2e}, "
        f"fresh10_any_pos={exp['fresh_10_only']['any_ci95_excludes_zero_pos']}, "
        f"pooled15_any_pos={exp['pooled_15']['any_ci95_excludes_zero_pos']}, "
        f"pooled15_any_holm={exp['pooled_15']['any_p_sf_holm_lt_0p05']}",
        flush=True,
    )

    all_finite = bool(
        math.isfinite(p1["bartlett_autocorrelation_audit"]["bartlett_n_eff"])
        and all(math.isfinite(v) for v in p1["ec50_profile_25pt"]["delta_nll_4260"])
        and math.isfinite(exp["exact_replay_max_abs_diff"])
        and exp["exact_replay_max_abs_diff"] < 1e-12
    )
    payload = {
        "schema": "propofol_session_ci_and_pac_mde_v1",
        "work": "propofol",
        "roadmap_id": "PROPOFOL-SESSION-CI",
        "jaxfne_version": jaxfne_ver,
        "jax_version": str(jax.__version__),
        "platform": str(jax.default_backend()),
        "jax_platforms_env": os.environ.get("JAX_PLATFORMS", ""),
        "data_source_class": "public_preprocessed_empirical",
        "dosing_schedule_provenance": "session_metadata_schedule",
        "elapsed_s": float(time.perf_counter() - t0),
        "all_finite": all_finite,
        "part1_ec50_session_ci": p1,
        "part2_pac_mde_and_expansion": p2,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"PROPOFOL_SESSION_CI_DONE all_finite={all_finite} elapsed={payload['elapsed_s']:.2f}s out={OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
