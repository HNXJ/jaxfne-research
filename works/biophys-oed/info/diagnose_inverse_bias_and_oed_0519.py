#!/usr/bin/env python3
"""Mechanistic Diagnosis & Repair of Motor/Cognitive Inverse Failure (jaxfne>=0.5.19 CPU).

Runs a 2x2 CRN factorial {Passive, OED} x {Raw, LinearUnbiased} without modifying
``jomission/integrated/inverse_meg_eeg_spiking.py``:

  1. Arm 1: Noiseless identifiability control (SNR = inf, neutral start theta=(1,1,1,1))
     for Passive & OED under both Raw and LinearUnbiased features across all 3 domains.
  2. Feature-bias decomposition at 10 dB (n=10): mean/SD of (obs_feat_10dB - gt_feat_noiseless)
     split by meg_wins (rectified |meg|), meg_psd, eeg_wins (linear), eeg_psd, alongside
     LinearUnbiased (signed meg_contrast & eeg_contrast, 20 temporal windows each).
  3. 2x2 CRN factorial at 10 dB (n=10, sensory/motor/cognitive):
     {Passive_Raw, OED_Raw, Passive_LinearUnbiased, OED_LinearUnbiased}
     with theta_hat, g_sst>=2.49 hit fraction, lm_e_r2 (95% t_9 CI), Pearson r_e,
     offset, scale ratio, lm_pv_r2, lm_sst_r2, mac_lfp_scaled_r2, Kirchhoff error,
     exact 2^10=1,024 paired sign-flip p_sf + Holm-Bonferroni across 3 domains,
     and jax.jacfwd FIM comparison.
  4. SNR sweep ({inf, 20, 10, 5} dB, motor & cognitive, seed=1001).
  5. Repeat-run check (seed=1001, motor, OED_LinearUnbiased, max_rel_diff <= 0.01).

Fail-closed seed guard blocks all locked, retired, dev, and sibling subproject seeds.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import jaxfne  # noqa: E402

from jomission.integrated.contest3_pharm_laminar import _FORBIDDEN_C3_RANGES  # noqa: E402
from jomission.integrated.inverse_meg_eeg_spiking import (  # noqa: E402
    DOMAINS,
    MACRO_PATCH_COLUMNS,
    PARAM_NAMES,
    _THETA_MAX,
    _THETA_MIN,
    _THETA_PRIOR,
    _add_snr_noise,
    _build_head_ops,
    _corr_r2_rmse,
    _extract_feature_vector,
    _fim_stats_from_jacobian,
    _macaque_invasive_observables,
    _simulate_smooth_laminar,
    build_domain_drive_schedule,
    build_perturbation_oed_protocol,
    build_species_biophysics,
    validate_inverse_meg_seeds,
)

DEFAULT_OUT = (
    ROOT / "works" / "biophys-oed" / "data" / "biophys_oed_inverse_bias_diagnosis_v1.json"
)

_T_CRIT_95: dict[int, float] = {
    1: 12.706204736432095,
    2: 4.302652729696142,
    3: 3.182446305284263,
    4: 2.7764451051977987,
    5: 2.5705818366147395,
    6: 2.4469118487916806,
    7: 2.3646242510102993,
    8: 2.3060041350333704,
    9: 2.2621571627409915,
    10: 2.2281388519649385,
}

N_LINEAR_WINS = 20
N_LM_ITER = 35
PRIOR_WEIGHT = 1e-3
BOUND_EPS = 2.49
SIGMA_FIM = 0.05


def _parse_version(v: str) -> tuple[int, ...]:
    parts: list[int] = []
    for tok in v.split("."):
        digits = "".join(ch for ch in tok if ch.isdigit())
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts)


def validate_diagnostic_seeds(seeds: list[int]) -> None:
    """Fail-closed seed guard blocking inverse, C3, and reserved subproject seed ranges."""
    if len(seeds) < 10:
        raise ValueError(f"Expected at least 10 seeds; got {len(seeds)}")
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"Duplicate seeds detected: {seeds}")
    validate_inverse_meg_seeds(seeds)
    for s in seeds:
        sv = int(s)
        for lo, hi in _FORBIDDEN_C3_RANGES:
            if lo <= sv <= hi:
                raise RuntimeError(f"Seed {sv} overlaps _FORBIDDEN_C3_RANGES [{lo}..{hi}]")
        if 12127 <= sv <= 12534:
            raise RuntimeError(f"Seed {sv} overlaps reserved subproject range [12127..12534]")


def extract_unbiased_linear_features(
    meg_t: jax.Array,
    eeg_t: jax.Array,
    *,
    n_win: int = N_LINEAR_WINS,
) -> tuple[jax.Array, jax.Array]:
    """Strictly linear, zero-bias signed-contrast temporal window summary for MEG & EEG.

    Avoids the folded-normal positive bias of ``|meg|`` and the quadratic noise-floor bias
    of un-debiased ``log1p(sum(|rfft|^2))`` PSD bins present in ``_extract_feature_vector``.
    """
    meg_s = (jnp.mean(meg_t[:, :8], axis=1) - jnp.mean(meg_t[:, 8:], axis=1)) * 1.0e12
    eeg_s = (jnp.mean(eeg_t[:, :8], axis=1) - jnp.mean(eeg_t[:, 8:], axis=1)) * 1.0e6

    def _window(sig: jax.Array) -> jax.Array:
        n_t = sig.shape[0]
        w_len = n_t // n_win
        return jnp.mean(sig[: n_win * w_len].reshape(n_win, w_len), axis=1)

    return _window(meg_s), _window(eeg_s)


def verify_linear_feature_operator(dt_ms: float = 2.0, seed: int = 1001) -> dict[str, Any]:
    """Numerically verify exact linearity f(a*x + b*y) == a*f(x) + b*f(y) for the linear operator."""
    rng = np.random.default_rng(int(seed))
    n_t = int(round(1000.0 / dt_ms))
    meg_x = rng.normal(0.0, 1.0e-12, size=(n_t, 16)).astype(np.float32)
    meg_y = rng.normal(0.0, 1.0e-12, size=(n_t, 16)).astype(np.float32)
    eeg_x = rng.normal(0.0, 1.0e-6, size=(n_t, 16)).astype(np.float32)
    eeg_y = rng.normal(0.0, 1.0e-6, size=(n_t, 16)).astype(np.float32)
    a, b = np.float32(1.73), np.float32(-0.61)

    fx_m, fx_e = extract_unbiased_linear_features(jnp.asarray(meg_x), jnp.asarray(eeg_x))
    fy_m, fy_e = extract_unbiased_linear_features(jnp.asarray(meg_y), jnp.asarray(eeg_y))
    fxy_m, fxy_e = extract_unbiased_linear_features(
        jnp.asarray(a * meg_x + b * meg_y), jnp.asarray(a * eeg_x + b * eeg_y)
    )
    err_meg = float(jnp.max(jnp.abs(fxy_m - (a * fx_m + b * fy_m))))
    err_eeg = float(jnp.max(jnp.abs(fxy_e - (a * fx_e + b * fy_e))))
    max_err = max(err_meg, err_eeg)
    return {
        "a": float(a),
        "b": float(b),
        "n_win": N_LINEAR_WINS,
        "feature_dim_per_condition": 2 * N_LINEAR_WINS,
        "max_abs_err_meg": err_meg,
        "max_abs_err_eeg": err_eeg,
        "max_abs_err": max_err,
        "linear_verified": bool(max_err < 1e-5),
    }


def _forward_sensors_and_feats(
    theta: jax.Array,
    drive_j: jax.Array,
    head_ops: dict[str, Any],
    bio: Any,
    *,
    dt_ms: float = 2.0,
    pharm: Any = None,
    feature_mode: str = "raw",
) -> dict[str, jax.Array]:
    sim = _simulate_smooth_laminar(theta, drive_j, bio, dt_ms=dt_ms, pharm=pharm)
    i_ax = sim["i_ax_nA"]
    col_weights = jnp.array([1.00, 0.85, 0.70, 0.55, 0.45, 0.60, 0.75, 0.90], dtype=jnp.float32)
    col_dips = (
        i_ax[:, None] * 1.0e-9 * jnp.float32(bio.dz_m) * jnp.float32(MACRO_PATCH_COLUMNS)
    ) * col_weights[None, :]
    meg_t = head_ops["fwd_meg"].apply(col_dips)
    eeg_t = head_ops["fwd_eeg"].apply(col_dips)
    if feature_mode == "raw":
        feat_meg, feat_eeg = _extract_feature_vector(meg_t, eeg_t, dt_ms=dt_ms)
    elif feature_mode == "linear_unbiased":
        feat_meg, feat_eeg = extract_unbiased_linear_features(meg_t, eeg_t)
    else:
        raise ValueError(f"Unknown feature_mode: {feature_mode!r}")
    return {
        **sim,
        "meg_t": meg_t,
        "eeg_t": eeg_t,
        "feat_meg": feat_meg,
        "feat_eeg": feat_eeg,
        "feat_joint": jnp.concatenate([feat_meg, feat_eeg], axis=0),
    }


def _invert_lm(
    obs_feat: np.ndarray,
    drive_t: np.ndarray,
    head_ops: dict[str, Any],
    bio: Any,
    *,
    protocol: list[Any] | None,
    feature_mode: str,
    dt_ms: float = 2.0,
    n_iter: int = N_LM_ITER,
    prior_weight: float = PRIOR_WEIGHT,
) -> dict[str, Any]:
    y_obs = jnp.asarray(obs_feat, dtype=jnp.float32)
    drive_j = jnp.asarray(drive_t, dtype=jnp.float32)
    conds: list[Any] = list(protocol) if protocol is not None else [None]

    def _residual(th: jax.Array) -> jax.Array:
        preds = [
            _forward_sensors_and_feats(
                th, drive_j, head_ops, bio, dt_ms=dt_ms, pharm=p, feature_mode=feature_mode
            )["feat_joint"]
            for p in conds
        ]
        data_res = jnp.concatenate(preds, axis=0) - y_obs
        prior_res = jnp.float32(np.sqrt(prior_weight)) * (th - _THETA_PRIOR)
        return jnp.concatenate([data_res, prior_res], axis=0)

    res_and_jac = jax.jit(lambda th: (_residual(th), jax.jacfwd(_residual)(th)))
    th = _THETA_PRIOR
    lam = 1e-2
    r_vec, j_mat = res_and_jac(th)
    loss = float(jnp.sum(r_vec**2))
    for _ in range(int(n_iter)):
        jtj = j_mat.T @ j_mat
        jtr = j_mat.T @ r_vec
        step = -jnp.linalg.solve(jtj + lam * jnp.eye(4, dtype=jnp.float32), jtr)
        th_cand = jnp.clip(th + step, _THETA_MIN, _THETA_MAX)
        r_cand, j_cand = res_and_jac(th_cand)
        loss_cand = float(jnp.sum(r_cand**2))
        if loss_cand < loss:
            th, r_vec, j_mat, loss = th_cand, r_cand, j_cand, loss_cand
            lam = max(1e-5, lam * 0.5)
        else:
            lam = min(1e4, lam * 5.0)
    pred_base = _forward_sensors_and_feats(
        th, drive_j, head_ops, bio, dt_ms=dt_ms, pharm=None, feature_mode=feature_mode
    )
    return {
        "theta_hat": np.asarray(th, dtype=np.float64),
        "final_loss": float(loss),
        "r_e_hat": np.asarray(pred_base["r_e"], dtype=np.float64),
        "r_pv_hat": np.asarray(pred_base["r_pv"], dtype=np.float64),
        "r_sst_hat": np.asarray(pred_base["r_sst"], dtype=np.float64),
    }


def _summary_stats(values: np.ndarray) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.size)
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0
    t_crit = _T_CRIT_95.get(n - 1, 1.96)
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "se": se,
        "ci95_low": float(mean - t_crit * se),
        "ci95_high": float(mean + t_crit * se),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def _exact_sign_flip_p(diffs: np.ndarray) -> float:
    """Exact two-sided paired sign-flip p-value over all 2^n sign configurations."""
    d = np.asarray(diffs, dtype=np.float64).ravel()
    n = int(d.size)
    if n > 16:
        raise ValueError(f"Exact enumeration limited to n<=16; got {n}")
    obs = abs(float(np.mean(d)))
    if obs == 0.0:
        return 1.0
    total = 1 << n
    ge = 0
    for signs in itertools.product((-1.0, 1.0), repeat=n):
        m = abs(float(np.dot(signs, d)) / n)
        if m >= obs - 1e-12:
            ge += 1
    return float(ge / total)


def _holm_bonferroni(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: dict[str, float] = {}
    running_max = 0.0
    for idx, (k, p) in enumerate(items):
        val = min(1.0, (m - idx) * float(p))
        running_max = max(running_max, val)
        adj[k] = running_max
    return adj


def _rate_diagnostics(pred: np.ndarray, true: np.ndarray) -> dict[str, float]:
    m = _corr_r2_rmse(pred, true)
    std_t = float(np.std(true))
    scale_ratio = float(np.std(pred) / std_t) if std_t > 1e-12 else 0.0
    offset = float(np.mean(pred - true))
    return {
        "r2": float(m["r2"]),
        "pearson_r": float(m["pearson_r"]),
        "rmse": float(m["rmse"]),
        "offset": offset,
        "scale_ratio": scale_ratio,
    }


def _extract_feat_np(
    meg_n: np.ndarray, eeg_n: np.ndarray, feature_mode: str, dt_ms: float
) -> np.ndarray:
    mj = jnp.asarray(meg_n, dtype=jnp.float32)
    ej = jnp.asarray(eeg_n, dtype=jnp.float32)
    if feature_mode == "raw":
        fm, fe = _extract_feature_vector(mj, ej, dt_ms=dt_ms)
    elif feature_mode == "linear_unbiased":
        fm, fe = extract_unbiased_linear_features(mj, ej)
    else:
        raise ValueError(f"Unknown feature_mode: {feature_mode!r}")
    return np.concatenate([np.asarray(fm, dtype=np.float64), np.asarray(fe, dtype=np.float64)], axis=0)


def _compute_cell_fim(
    theta_star: np.ndarray,
    drive_t: np.ndarray,
    head_ops: dict[str, Any],
    bio: Any,
    *,
    protocol: list[Any] | None,
    feature_mode: str,
    dt_ms: float,
) -> dict[str, Any]:
    th_j = jnp.asarray(theta_star, dtype=jnp.float32)
    drv_j = jnp.asarray(drive_t, dtype=jnp.float32)
    conds: list[Any] = list(protocol) if protocol is not None else [None]

    def _f(th: jax.Array) -> jax.Array:
        feats = [
            _forward_sensors_and_feats(
                th, drv_j, head_ops, bio, dt_ms=dt_ms, pharm=p, feature_mode=feature_mode
            )["feat_joint"]
            for p in conds
        ]
        return jnp.concatenate(feats, axis=0)

    j_np = np.asarray(jax.jacfwd(_f)(th_j), dtype=np.float64)
    return _fim_stats_from_jacobian(j_np, sigma=SIGMA_FIM)


def _eval_single_run(
    obs_feat: np.ndarray,
    drive_t: np.ndarray,
    gt_e: np.ndarray,
    gt_pv: np.ndarray,
    gt_sst: np.ndarray,
    gt_mac: dict[str, Any],
    th_true: np.ndarray,
    hum_head: dict[str, Any],
    hum_bio: Any,
    mac_bio: Any,
    *,
    protocol: list[Any] | None,
    feature_mode: str,
    dt_ms: float,
) -> dict[str, Any]:
    inv = _invert_lm(
        obs_feat,
        drive_t,
        hum_head,
        hum_bio,
        protocol=protocol,
        feature_mode=feature_mode,
        dt_ms=dt_ms,
    )
    e_diag = _rate_diagnostics(inv["r_e_hat"], gt_e)
    pv_diag = _rate_diagnostics(inv["r_pv_hat"], gt_pv)
    sst_diag = _rate_diagnostics(inv["r_sst_hat"], gt_sst)
    pred_mac = _macaque_invasive_observables(inv["theta_hat"], drive_t, mac_bio, dt_ms=dt_ms)
    th_hat = inv["theta_hat"]
    th_rel_err = float(np.mean(np.abs(th_hat - th_true) / th_true))
    return {
        "theta_hat": th_hat.tolist(),
        "theta_hat_l2": float(np.linalg.norm(th_hat)),
        "theta_mean_rel_err": th_rel_err,
        "g_sst_at_bound": bool(th_hat[2] >= BOUND_EPS),
        "final_loss": float(inv["final_loss"]),
        "lm_e_r2": e_diag["r2"],
        "pearson_r_e": e_diag["pearson_r"],
        "offset_e": e_diag["offset"],
        "scale_ratio_e": e_diag["scale_ratio"],
        "lm_pv_r2": pv_diag["r2"],
        "lm_sst_r2": sst_diag["r2"],
        "mac_lfp_scaled_r2": float(_corr_r2_rmse(pred_mac["lfp_V"], gt_mac["lfp_V"])["r2"]),
        "kirchhoff_max_abs_net_nA": float(pred_mac["kirchhoff_max_abs_net_nA"]),
    }


def _summarize_cell(per_seed: list[dict[str, Any]], th_true: np.ndarray) -> dict[str, Any]:
    th_arr = np.array([r["theta_hat"] for r in per_seed], dtype=np.float64)
    return {
        "theta_true": [float(x) for x in th_true],
        "theta_hat_mean": [float(x) for x in np.mean(th_arr, axis=0)],
        "theta_hat_sd": [float(x) for x in np.std(th_arr, axis=0, ddof=1)],
        "theta_mean_rel_err": _summary_stats(
            np.array([r["theta_mean_rel_err"] for r in per_seed], dtype=np.float64)
        ),
        "g_sst_at_bound_count": int(sum(1 for r in per_seed if r["g_sst_at_bound"])),
        "g_sst_at_bound_frac": float(
            sum(1 for r in per_seed if r["g_sst_at_bound"]) / max(1, len(per_seed))
        ),
        "final_loss": _summary_stats(
            np.array([r["final_loss"] for r in per_seed], dtype=np.float64)
        ),
        "lm_e_r2": _summary_stats(np.array([r["lm_e_r2"] for r in per_seed], dtype=np.float64)),
        "pearson_r_e": _summary_stats(
            np.array([r["pearson_r_e"] for r in per_seed], dtype=np.float64)
        ),
        "offset_e": _summary_stats(np.array([r["offset_e"] for r in per_seed], dtype=np.float64)),
        "scale_ratio_e": _summary_stats(
            np.array([r["scale_ratio_e"] for r in per_seed], dtype=np.float64)
        ),
        "lm_pv_r2": _summary_stats(np.array([r["lm_pv_r2"] for r in per_seed], dtype=np.float64)),
        "lm_sst_r2": _summary_stats(np.array([r["lm_sst_r2"] for r in per_seed], dtype=np.float64)),
        "mac_lfp_scaled_r2": _summary_stats(
            np.array([r["mac_lfp_scaled_r2"] for r in per_seed], dtype=np.float64)
        ),
        "kirchhoff_max_abs_net_nA": float(
            max(r["kirchhoff_max_abs_net_nA"] for r in per_seed)
        ),
    }


def _check_all_finite(obj: Any) -> bool:
    if isinstance(obj, bool):
        return True
    if isinstance(obj, (int, float)):
        return math.isfinite(float(obj))
    if isinstance(obj, list):
        return all(_check_all_finite(x) for x in obj)
    if isinstance(obj, dict):
        return all(_check_all_finite(v) for v in obj.values())
    return True


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="2x2 CRN diagnostic factorial for biophys-oed motor/cognitive inverse failure."
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default="1001,1002,1003,1004,1005,1006,1007,1008,1009,1010",
    )
    parser.add_argument("--snr-db", type=float, default=10.0)
    parser.add_argument("--dt-ms", type=float, default=2.0)
    parser.add_argument("--tol-pct", type=float, default=1.0)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)

    jaxfne_ver = str(getattr(jaxfne, "__version__", "0.0.0"))
    if _parse_version(jaxfne_ver) < (0, 5, 19):
        raise RuntimeError(f"Expected jaxfne>=0.5.19; got {jaxfne_ver}")

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    validate_diagnostic_seeds(seeds)
    snr_db = float(args.snr_db)
    dt_ms = float(args.dt_ms)
    tol_frac = float(args.tol_pct) / 100.0

    t0 = time.perf_counter()
    hum_bio = build_species_biophysics("human", conductivity_s_per_m=0.33)
    mac_bio = build_species_biophysics("macaque", conductivity_s_per_m=0.33)
    hum_head = _build_head_ops(hum_bio)
    protocol = build_perturbation_oed_protocol()

    cells: list[tuple[str, list[Any] | None, str]] = [
        ("Passive_Raw", None, "raw"),
        ("OED_Raw", protocol, "raw"),
        ("Passive_LinearUnbiased", None, "linear_unbiased"),
        ("OED_LinearUnbiased", protocol, "linear_unbiased"),
    ]

    linearity_check = verify_linear_feature_operator(dt_ms=dt_ms, seed=seeds[0])

    # Precompute ground truth per domain & condition
    gt_cache: dict[str, dict[str, Any]] = {}
    for dom in DOMAINS:
        sched = build_domain_drive_schedule(dom, dt_ms=dt_ms)
        th_true = sched["theta_true"]
        drive_t = sched["drive_t"]
        th_j = jnp.asarray(th_true, dtype=jnp.float32)
        drv_j = jnp.asarray(drive_t, dtype=jnp.float32)
        conds_raw = [
            _forward_sensors_and_feats(
                th_j, drv_j, hum_head, hum_bio, dt_ms=dt_ms, pharm=p, feature_mode="raw"
            )
            for p in protocol
        ]
        conds_lin = [
            _forward_sensors_and_feats(
                th_j, drv_j, hum_head, hum_bio, dt_ms=dt_ms, pharm=p, feature_mode="linear_unbiased"
            )
            for p in protocol
        ]
        gt_mac = _macaque_invasive_observables(th_true, drive_t, mac_bio, dt_ms=dt_ms)
        gt_cache[dom] = {
            "theta_true": th_true,
            "drive_t": drive_t,
            "gt_e": np.asarray(conds_raw[0]["r_e"], dtype=np.float64),
            "gt_pv": np.asarray(conds_raw[0]["r_pv"], dtype=np.float64),
            "gt_sst": np.asarray(conds_raw[0]["r_sst"], dtype=np.float64),
            "gt_mac": gt_mac,
            "conds_meg": [np.asarray(c["meg_t"], dtype=np.float64) for c in conds_raw],
            "conds_eeg": [np.asarray(c["eeg_t"], dtype=np.float64) for c in conds_raw],
            "gt_feat_raw": [np.asarray(c["feat_joint"], dtype=np.float64) for c in conds_raw],
            "gt_feat_lin": [np.asarray(c["feat_joint"], dtype=np.float64) for c in conds_lin],
        }

    # Arm 1: Noiseless identifiability control (SNR = inf)
    noiseless_control: dict[str, Any] = {}
    for dom in DOMAINS:
        gc = gt_cache[dom]
        dom_nl: dict[str, Any] = {}
        for cell_name, proto_arg, fmode in cells:
            gt_list = gc["gt_feat_raw"] if fmode == "raw" else gc["gt_feat_lin"]
            obs_nl = gt_list[0] if proto_arg is None else np.concatenate(gt_list, axis=0)
            dom_nl[cell_name] = _eval_single_run(
                obs_nl,
                gc["drive_t"],
                gc["gt_e"],
                gc["gt_pv"],
                gc["gt_sst"],
                gc["gt_mac"],
                gc["theta_true"],
                hum_head,
                hum_bio,
                mac_bio,
                protocol=proto_arg,
                feature_mode=fmode,
                dt_ms=dt_ms,
            )
        noiseless_control[dom] = dom_nl

    # FIM comparison across all 4 cells & 3 domains
    fim_comparison: dict[str, Any] = {}
    for dom in DOMAINS:
        gc = gt_cache[dom]
        fim_comparison[dom] = {
            cell_name: _compute_cell_fim(
                gc["theta_true"],
                gc["drive_t"],
                hum_head,
                hum_bio,
                protocol=proto_arg,
                feature_mode=fmode,
                dt_ms=dt_ms,
            )
            for cell_name, proto_arg, fmode in cells
        }

    # Arm 2 & 3: Feature-bias decomposition & 2x2 CRN factorial at snr_db (n=10)
    feature_bias_10db: dict[str, Any] = {}
    factorial_10db: dict[str, Any] = {}
    paired_contrasts: dict[str, dict[str, Any]] = {
        "LinearUnbiased_minus_Raw_Passive": {},
        "LinearUnbiased_minus_Raw_OED": {},
        "OED_minus_Passive_Raw": {},
        "OED_minus_Passive_LinearUnbiased": {},
        "Interaction_OEDxLinearUnbiased": {},
    }

    for dom_idx, dom in enumerate(DOMAINS):
        gc = gt_cache[dom]
        bias_raw_list: list[np.ndarray] = []
        bias_lin_list: list[np.ndarray] = []
        cell_runs: dict[str, list[dict[str, Any]]] = {name: [] for name, _, _ in cells}

        for s in seeds:
            rng = np.random.default_rng(int(s) + 31 * dom_idx)
            noisy_raw_feats: list[np.ndarray] = []
            noisy_lin_feats: list[np.ndarray] = []
            for ci in range(len(protocol)):
                meg_n = _add_snr_noise(gc["conds_meg"][ci], snr_db, rng)
                eeg_n = _add_snr_noise(gc["conds_eeg"][ci], snr_db, rng)
                noisy_raw_feats.append(_extract_feat_np(meg_n, eeg_n, "raw", dt_ms))
                noisy_lin_feats.append(_extract_feat_np(meg_n, eeg_n, "linear_unbiased", dt_ms))

            # Feature bias on baseline condition
            bias_raw_list.append(noisy_raw_feats[0] - gc["gt_feat_raw"][0])
            bias_lin_list.append(noisy_lin_feats[0] - gc["gt_feat_lin"][0])

            for cell_name, proto_arg, fmode in cells:
                flist = noisy_raw_feats if fmode == "raw" else noisy_lin_feats
                obs = flist[0] if proto_arg is None else np.concatenate(flist, axis=0)
                row = _eval_single_run(
                    obs,
                    gc["drive_t"],
                    gc["gt_e"],
                    gc["gt_pv"],
                    gc["gt_sst"],
                    gc["gt_mac"],
                    gc["theta_true"],
                    hum_head,
                    hum_bio,
                    mac_bio,
                    protocol=proto_arg,
                    feature_mode=fmode,
                    dt_ms=dt_ms,
                )
                row["seed"] = int(s)
                cell_runs[cell_name].append(row)

        br = np.stack(bias_raw_list, axis=0)  # (n, 30)
        bl = np.stack(bias_lin_list, axis=0)  # (n, 40)
        gt_r = gc["gt_feat_raw"][0]
        gt_l = gc["gt_feat_lin"][0]

        def _blk_bias(mat: np.ndarray, gt_vec: np.ndarray, sl: slice) -> dict[str, float]:
            sub = mat[:, sl]
            gt_sub = gt_vec[sl]
            return {
                "mean_bias": float(np.mean(sub)),
                "sd_bias": float(np.std(sub, ddof=1)),
                "max_abs_mean_elem_bias": float(np.max(np.abs(np.mean(sub, axis=0)))),
                "mean_gt_abs": float(np.mean(np.abs(gt_sub))),
                "rel_bias_pct": float(
                    100.0 * np.mean(sub) / max(1e-12, float(np.mean(np.abs(gt_sub))))
                ),
            }

        feature_bias_10db[dom] = {
            "raw": {
                "meg_wins": _blk_bias(br, gt_r, slice(0, 10)),
                "meg_psd": _blk_bias(br, gt_r, slice(10, 15)),
                "eeg_wins": _blk_bias(br, gt_r, slice(15, 25)),
                "eeg_psd": _blk_bias(br, gt_r, slice(25, 30)),
            },
            "linear_unbiased": {
                "meg_contrast_wins": _blk_bias(bl, gt_l, slice(0, N_LINEAR_WINS)),
                "eeg_contrast_wins": _blk_bias(bl, gt_l, slice(N_LINEAR_WINS, 2 * N_LINEAR_WINS)),
            },
        }

        factorial_10db[dom] = {
            cell_name: {
                "summary": _summarize_cell(cell_runs[cell_name], gc["theta_true"]),
                "per_seed": cell_runs[cell_name],
            }
            for cell_name, _, _ in cells
        }

        # Paired CRN contrasts on lm_e_r2
        p_raw = np.array([r["lm_e_r2"] for r in cell_runs["Passive_Raw"]], dtype=np.float64)
        o_raw = np.array([r["lm_e_r2"] for r in cell_runs["OED_Raw"]], dtype=np.float64)
        p_lin = np.array(
            [r["lm_e_r2"] for r in cell_runs["Passive_LinearUnbiased"]], dtype=np.float64
        )
        o_lin = np.array([r["lm_e_r2"] for r in cell_runs["OED_LinearUnbiased"]], dtype=np.float64)

        contrast_vecs = {
            "LinearUnbiased_minus_Raw_Passive": p_lin - p_raw,
            "LinearUnbiased_minus_Raw_OED": o_lin - o_raw,
            "OED_minus_Passive_Raw": o_raw - p_raw,
            "OED_minus_Passive_LinearUnbiased": o_lin - p_lin,
            "Interaction_OEDxLinearUnbiased": (o_lin - p_lin) - (o_raw - p_raw),
        }
        for cname, diff in contrast_vecs.items():
            st = _summary_stats(diff)
            st["p_sf_exact_two_sided"] = _exact_sign_flip_p(diff)
            st["n_positive"] = int(np.sum(diff > 0.0))
            paired_contrasts[cname][dom] = st

    # Holm-Bonferroni across the 3 domains per contrast
    for cname in paired_contrasts:
        p_map = {dom: paired_contrasts[cname][dom]["p_sf_exact_two_sided"] for dom in DOMAINS}
        p_adj = _holm_bonferroni(p_map)
        for dom in DOMAINS:
            paired_contrasts[cname][dom]["p_sf_holm_3dom"] = float(p_adj[dom])

    # Arm 4: SNR sweep ({inf, 20, 10, 5} dB, motor & cognitive, seed=1001)
    snr_sweep: dict[str, Any] = {}
    sweep_seed = int(seeds[0])
    for dom in ("motor", "cognitive"):
        gc = gt_cache[dom]
        dom_sw: dict[str, Any] = {}
        for snr_label, snr_val in (("inf", None), ("20", 20.0), ("10", 10.0), ("5", 5.0)):
            if snr_val is None:
                feats_raw = gc["gt_feat_raw"]
                feats_lin = gc["gt_feat_lin"]
            else:
                rng = np.random.default_rng(sweep_seed + 999 + 31 * DOMAINS.index(dom))
                feats_raw = []
                feats_lin = []
                for ci in range(len(protocol)):
                    meg_n = _add_snr_noise(gc["conds_meg"][ci], snr_val, rng)
                    eeg_n = _add_snr_noise(gc["conds_eeg"][ci], snr_val, rng)
                    feats_raw.append(_extract_feat_np(meg_n, eeg_n, "raw", dt_ms))
                    feats_lin.append(_extract_feat_np(meg_n, eeg_n, "linear_unbiased", dt_ms))
            step_res: dict[str, Any] = {}
            for cell_name, proto_arg, fmode in cells:
                flist = feats_raw if fmode == "raw" else feats_lin
                obs = flist[0] if proto_arg is None else np.concatenate(flist, axis=0)
                step_res[cell_name] = _eval_single_run(
                    obs,
                    gc["drive_t"],
                    gc["gt_e"],
                    gc["gt_pv"],
                    gc["gt_sst"],
                    gc["gt_mac"],
                    gc["theta_true"],
                    hum_head,
                    hum_bio,
                    mac_bio,
                    protocol=proto_arg,
                    feature_mode=fmode,
                    dt_ms=dt_ms,
                )
            dom_sw[f"snr_{snr_label}dB"] = step_res
        snr_sweep[dom] = dom_sw

    # Arm 5: Repeat-run check (seed=1001, motor, OED_LinearUnbiased)
    t_rep = time.perf_counter()
    gc_m = gt_cache["motor"]
    rng_r1 = np.random.default_rng(sweep_seed + 31 * DOMAINS.index("motor"))
    feats_r1 = [
        _extract_feat_np(
            _add_snr_noise(gc_m["conds_meg"][ci], snr_db, rng_r1),
            _add_snr_noise(gc_m["conds_eeg"][ci], snr_db, rng_r1),
            "linear_unbiased",
            dt_ms,
        )
        for ci in range(len(protocol))
    ]
    rep1 = _eval_single_run(
        np.concatenate(feats_r1, axis=0),
        gc_m["drive_t"],
        gc_m["gt_e"],
        gc_m["gt_pv"],
        gc_m["gt_sst"],
        gc_m["gt_mac"],
        gc_m["theta_true"],
        hum_head,
        hum_bio,
        mac_bio,
        protocol=protocol,
        feature_mode="linear_unbiased",
        dt_ms=dt_ms,
    )
    rng_r2 = np.random.default_rng(sweep_seed + 31 * DOMAINS.index("motor"))
    feats_r2 = [
        _extract_feat_np(
            _add_snr_noise(gc_m["conds_meg"][ci], snr_db, rng_r2),
            _add_snr_noise(gc_m["conds_eeg"][ci], snr_db, rng_r2),
            "linear_unbiased",
            dt_ms,
        )
        for ci in range(len(protocol))
    ]
    rep2 = _eval_single_run(
        np.concatenate(feats_r2, axis=0),
        gc_m["drive_t"],
        gc_m["gt_e"],
        gc_m["gt_pv"],
        gc_m["gt_sst"],
        gc_m["gt_mac"],
        gc_m["theta_true"],
        hum_head,
        hum_bio,
        mac_bio,
        protocol=protocol,
        feature_mode="linear_unbiased",
        dt_ms=dt_ms,
    )
    repeat_elapsed_s = float(time.perf_counter() - t_rep)
    rep_metrics = ("final_loss", "theta_hat_l2", "lm_e_r2", "lm_pv_r2", "lm_sst_r2", "mac_lfp_scaled_r2")
    rel_diffs = {
        k: float(abs(rep1[k] - rep2[k]) / max(abs(rep1[k]), abs(rep2[k]), 1e-12))
        for k in rep_metrics
    }
    max_rel_diff = max(rel_diffs.values())

    elapsed_s = float(time.perf_counter() - t0)
    payload: dict[str, Any] = {
        "schema": "biophys_oed_inverse_bias_diagnosis_v1",
        "work": "biophys-oed",
        "jaxfne_version": jaxfne_ver,
        "jax_version": str(jax.__version__),
        "platform": str(jax.default_backend()),
        "jax_platforms_env": os.environ.get("JAX_PLATFORMS", ""),
        "empirical_omission_data_accessed": False,
        "empirical_human_or_macaque_data_accessed": False,
        "seeds": seeds,
        "snr_db": snr_db,
        "dt_ms": dt_ms,
        "n_lm_iter": N_LM_ITER,
        "prior_weight": PRIOR_WEIGHT,
        "n_linear_wins": N_LINEAR_WINS,
        "protocol_labels": [p.label for p in protocol],
        "param_names": list(PARAM_NAMES),
        "linearity_check": linearity_check,
        "noiseless_control": noiseless_control,
        "fim_comparison": fim_comparison,
        "feature_bias_10db": feature_bias_10db,
        "factorial_10db": factorial_10db,
        "paired_contrasts_lm_e_r2": paired_contrasts,
        "snr_sweep_seed1001": snr_sweep,
        "repeat_run_check": {
            "seed": sweep_seed,
            "domain": "motor",
            "cell": "OED_LinearUnbiased",
            "tolerance_pct": float(args.tol_pct),
            "tolerance_frac": tol_frac,
            "elapsed_s": repeat_elapsed_s,
            "run_1": {k: float(rep1[k]) for k in rep_metrics},
            "run_2": {k: float(rep2[k]) for k in rep_metrics},
            "rel_diff": rel_diffs,
            "max_rel_diff": float(max_rel_diff),
            "passed": bool(max_rel_diff <= tol_frac),
        },
        "elapsed_s": elapsed_s,
    }
    all_finite = _check_all_finite(payload)
    passed = bool(
        all_finite and linearity_check["linear_verified"] and max_rel_diff <= tol_frac
    )
    payload["all_finite"] = all_finite
    payload["passed"] = passed

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(
        f"BIOPHYS_OED_DIAG_DONE passed={passed} all_finite={all_finite} "
        f"linear_err={linearity_check['max_abs_err']:.2e} "
        f"max_rel_diff={max_rel_diff:.6f} elapsed={elapsed_s:.2f}s out={args.out}"
    )
    for dom in DOMAINS:
        s_pr = factorial_10db[dom]["Passive_Raw"]["summary"]
        s_or = factorial_10db[dom]["OED_Raw"]["summary"]
        s_pl = factorial_10db[dom]["Passive_LinearUnbiased"]["summary"]
        s_ol = factorial_10db[dom]["OED_LinearUnbiased"]["summary"]
        print(
            f"  {dom:9s} lm_e_r2: "
            f"Pass_Raw={s_pr['lm_e_r2']['mean']:+.4f} (gsst@b={s_pr['g_sst_at_bound_count']}/10) | "
            f"OED_Raw={s_or['lm_e_r2']['mean']:+.4f} (gsst@b={s_or['g_sst_at_bound_count']}/10) | "
            f"Pass_Lin={s_pl['lm_e_r2']['mean']:+.4f} (gsst@b={s_pl['g_sst_at_bound_count']}/10) | "
            f"OED_Lin={s_ol['lm_e_r2']['mean']:+.4f} (gsst@b={s_ol['g_sst_at_bound_count']}/10)"
        )


if __name__ == "__main__":
    main()
