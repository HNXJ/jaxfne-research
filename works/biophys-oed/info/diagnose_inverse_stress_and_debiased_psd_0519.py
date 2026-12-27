#!/usr/bin/env python3
"""Biophys-OED v2: Debiased-PSD Benchmark & Non-Inverse-Crime Mismatch Stress (jaxfne>=0.5.19 CPU).

Extends ``diagnose_inverse_bias_and_oed_0519.py`` without modifying
``jomission/integrated/inverse_meg_eeg_spiking.py``:

  - Experiment A (10 dB, n=10 CRN, all 3 domains, Passive & OED):
      Compares ``Raw``, ``LinearUnbiased``, ``DebiasedPSD_Oracle``, and
      ``DebiasedPSD_EstVar`` (high-freq >=150 Hz periodogram noise-floor estimate).
      Includes exact 2^10 = 1,024 paired sign-flip tests + Holm across 3 domains.
  - Experiment B (Non-inverse-crime structural mismatch stress, all 3 domains, SNR=inf & 10 dB n=10):
      B1: 2x skull conductivity misspecification (true 0.33 S/m, solver assumes 0.66 S/m).
      B2: 1.4x synaptic tau_scale_nmda_sst mismatch (true 1.4, solver assumes 1.0).
      Compares Passive_Raw, OED_Raw, Passive_LinearUnbiased, OED_LinearUnbiased, OED_DebiasedPSD_EstVar.
  - Experiment C (Repeat-run determinism):
      seed=1001, motor, OED_DebiasedPSD_EstVar, max_rel_diff <= 0.01.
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
    _build_head_ops,
    _corr_r2_rmse,
    _extract_feature_vector,
    _macaque_invasive_observables,
    _simulate_smooth_laminar,
    build_domain_drive_schedule,
    build_perturbation_oed_protocol,
    build_species_biophysics,
    validate_inverse_meg_seeds,
)

DEFAULT_OUT = (
    ROOT / "works" / "biophys-oed" / "data" / "biophys_oed_inverse_stress_debiased_psd_v2.json"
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

_BANDS: tuple[tuple[float, float], ...] = (
    (1.0, 4.0),
    (4.0, 8.0),
    (8.0, 13.0),
    (13.0, 30.0),
    (30.0, 80.0),
)
N_LINEAR_WINS = 20
N_PSD_WINS = 10
N_LM_ITER = 35
PRIOR_WEIGHT = 1e-3
BOUND_EPS = 2.49


def _parse_version(v: str) -> tuple[int, ...]:
    parts: list[int] = []
    for tok in v.split("."):
        digits = "".join(ch for ch in tok if ch.isdigit())
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts)


def validate_diagnostic_seeds(seeds: list[int]) -> None:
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
    meg_s = (jnp.mean(meg_t[:, :8], axis=1) - jnp.mean(meg_t[:, 8:], axis=1)) * 1.0e12
    eeg_s = (jnp.mean(eeg_t[:, :8], axis=1) - jnp.mean(eeg_t[:, 8:], axis=1)) * 1.0e6

    def _window(sig: jax.Array) -> jax.Array:
        n_t = sig.shape[0]
        w_len = n_t // n_win
        return jnp.mean(sig[: n_win * w_len].reshape(n_win, w_len), axis=1)

    return _window(meg_s), _window(eeg_s)


def extract_debiased_psd_features(
    meg_t: jax.Array,
    eeg_t: jax.Array,
    *,
    noise_var_meg_s: float = 0.0,
    noise_var_eeg_s: float = 0.0,
    dt_ms: float = 2.0,
    n_win: int = N_PSD_WINS,
) -> tuple[jax.Array, jax.Array]:
    """Linear signed contrasts (10 windows) + noise-floor-subtracted log1p PSD (5 bands)."""
    meg_s = (jnp.mean(meg_t[:, :8], axis=1) - jnp.mean(meg_t[:, 8:], axis=1)) * 1.0e12
    eeg_s = (jnp.mean(eeg_t[:, :8], axis=1) - jnp.mean(eeg_t[:, 8:], axis=1)) * 1.0e6

    def _summarize(sig: jax.Array, nvar: float) -> jax.Array:
        n_t = sig.shape[0]
        w_len = n_t // n_win
        wins = jnp.mean(sig[: n_win * w_len].reshape(n_win, w_len), axis=1)
        sig_c = sig - jnp.mean(sig)
        spec = jnp.abs(jnp.fft.rfft(sig_c)) ** 2 / float(max(1, n_t))
        spec_deb = jnp.maximum(0.0, spec - jnp.float32(nvar))
        freqs = np.fft.rfftfreq(n_t, d=dt_ms * 1e-3)
        bp = []
        for flo, fhi in _BANDS:
            mask = jnp.asarray((freqs >= flo) & (freqs < fhi), dtype=jnp.float32)
            bp.append(jnp.log1p(jnp.maximum(0.0, jnp.sum(spec_deb * mask))))
        return jnp.concatenate([wins, jnp.stack(bp)], axis=0)

    return _summarize(meg_s, noise_var_meg_s), _summarize(eeg_s, noise_var_eeg_s)


def estimate_highfreq_noise_var(
    sig_t: np.ndarray, *, scale: float, dt_ms: float = 2.0, fmin_hz: float = 150.0
) -> float:
    """Estimate white-noise variance sigma_s^2 from high-freq (>=150 Hz) periodogram mean."""
    sig_s = (np.mean(sig_t[:, :8], axis=1) - np.mean(sig_t[:, 8:], axis=1)) * float(scale)
    sig_c = sig_s - np.mean(sig_s)
    n_t = sig_c.shape[0]
    spec = (np.abs(np.fft.rfft(sig_c)) ** 2) / float(max(1, n_t))
    freqs = np.fft.rfftfreq(n_t, d=dt_ms * 1e-3)
    hf = freqs >= float(fmin_hz)
    return float(max(0.0, np.mean(spec[hf]))) if np.any(hf) else 0.0


def verify_white_noise_periodogram_estimator(seed: int = 1001) -> dict[str, Any]:
    """Verify unbiasedness of E[spec] = sigma_s^2 and high-freq tail estimator."""
    rng = np.random.default_rng(int(seed))
    n_trials = 200
    n_t = 500
    noise_sd = 2.0e-6
    scale = 1.0e6
    true_var_s = 0.25 * ((noise_sd * scale) ** 2)
    ests = []
    for _ in range(n_trials):
        w = rng.normal(0.0, noise_sd, size=(n_t, 16))
        ests.append(estimate_highfreq_noise_var(w, scale=scale, dt_ms=2.0, fmin_hz=150.0))
    est_arr = np.asarray(ests, dtype=np.float64)
    mean_est = float(np.mean(est_arr))
    rel_bias = float((mean_est - true_var_s) / true_var_s)
    return {
        "n_trials": n_trials,
        "true_var_s": float(true_var_s),
        "mean_est_var_s": mean_est,
        "sd_est_var_s": float(np.std(est_arr, ddof=1)),
        "rel_bias": rel_bias,
        "unbiased_verified": bool(abs(rel_bias) < 0.05),
    }


def _add_snr_noise_with_sd(
    sig: np.ndarray, snr_db: float, rng: np.random.Generator
) -> tuple[np.ndarray, float]:
    rms = float(np.sqrt(np.mean(sig**2)))
    noise_sd = max(1e-30, rms / (10.0 ** (float(snr_db) / 20.0)))
    return sig + rng.normal(0.0, noise_sd, size=sig.shape), noise_sd


def _forward_sensors_and_feats(
    theta: jax.Array,
    drive_j: jax.Array,
    head_ops: dict[str, Any],
    bio: Any,
    *,
    dt_ms: float = 2.0,
    pharm: Any = None,
    feature_mode: str = "raw",
    tau_scale_nmda_sst: float = 1.0,
) -> dict[str, jax.Array]:
    sim = _simulate_smooth_laminar(
        theta, drive_j, bio, dt_ms=dt_ms, pharm=pharm, tau_scale_nmda_sst=tau_scale_nmda_sst
    )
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
    elif feature_mode == "debiased_psd":
        feat_meg, feat_eeg = extract_debiased_psd_features(
            meg_t, eeg_t, noise_var_meg_s=0.0, noise_var_eeg_s=0.0, dt_ms=dt_ms
        )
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


def _extract_obs_feat(
    meg_n: np.ndarray,
    eeg_n: np.ndarray,
    feature_mode: str,
    dt_ms: float,
    *,
    noise_var_meg_s: float = 0.0,
    noise_var_eeg_s: float = 0.0,
) -> np.ndarray:
    mj = jnp.asarray(meg_n, dtype=jnp.float32)
    ej = jnp.asarray(eeg_n, dtype=jnp.float32)
    if feature_mode == "raw":
        fm, fe = _extract_feature_vector(mj, ej, dt_ms=dt_ms)
    elif feature_mode == "linear_unbiased":
        fm, fe = extract_unbiased_linear_features(mj, ej)
    elif feature_mode == "debiased_psd":
        fm, fe = extract_debiased_psd_features(
            mj,
            ej,
            noise_var_meg_s=noise_var_meg_s,
            noise_var_eeg_s=noise_var_eeg_s,
            dt_ms=dt_ms,
        )
    else:
        raise ValueError(f"Unknown feature_mode: {feature_mode!r}")
    return np.concatenate([np.asarray(fm, dtype=np.float64), np.asarray(fe, dtype=np.float64)], axis=0)


_JIT_CACHE: dict[tuple[Any, ...], Any] = {}


def _get_res_and_jac(
    drive_j: jax.Array,
    head_ops: dict[str, Any],
    bio: Any,
    conds: list[Any],
    *,
    feature_mode: str,
    dt_ms: float,
    prior_weight: float,
) -> Any:
    """Cache JIT-compiled (residual, jacfwd) per solver configuration to avoid re-tracing."""
    key = (
        id(head_ops),
        bio.species,
        float(bio.conductivity_s_per_m),
        tuple(p.label if p is not None else "none" for p in conds),
        feature_mode,
        float(dt_ms),
        float(prior_weight),
        int(drive_j.shape[0]),
    )
    fn = _JIT_CACHE.get(key)
    if fn is not None:
        return fn

    def _res_and_jac(th: jax.Array, y_obs: jax.Array, drv: jax.Array) -> tuple[jax.Array, jax.Array]:
        def _residual(th_in: jax.Array) -> jax.Array:
            preds = [
                _forward_sensors_and_feats(
                    th_in, drv, head_ops, bio, dt_ms=dt_ms, pharm=p, feature_mode=feature_mode
                )["feat_joint"]
                for p in conds
            ]
            data_res = jnp.concatenate(preds, axis=0) - y_obs
            prior_res = jnp.float32(np.sqrt(prior_weight)) * (th_in - _THETA_PRIOR)
            return jnp.concatenate([data_res, prior_res], axis=0)

        return _residual(th), jax.jacfwd(_residual)(th)

    fn = jax.jit(_res_and_jac)
    _JIT_CACHE[key] = fn
    return fn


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

    res_and_jac = _get_res_and_jac(
        drive_j,
        head_ops,
        bio,
        conds,
        feature_mode=feature_mode,
        dt_ms=dt_ms,
        prior_weight=prior_weight,
    )
    th = _THETA_PRIOR
    lam = 1e-2
    r_vec, j_mat = res_and_jac(th, y_obs, drive_j)
    loss = float(jnp.sum(r_vec**2))
    for _ in range(int(n_iter)):
        jtj = j_mat.T @ j_mat
        jtr = j_mat.T @ r_vec
        step = -jnp.linalg.solve(jtj + lam * jnp.eye(4, dtype=jnp.float32), jtr)
        th_cand = jnp.clip(th + step, _THETA_MIN, _THETA_MAX)
        r_cand, j_cand = res_and_jac(th_cand, y_obs, drive_j)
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
    d = np.asarray(diffs, dtype=np.float64).ravel()
    n = int(d.size)
    obs = abs(float(np.mean(d)))
    if obs == 0.0:
        return 1.0
    total = 1 << n
    ge = 0
    for signs in itertools.product((-1.0, 1.0), repeat=n):
        if abs(float(np.dot(signs, d)) / n) >= obs - 1e-12:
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


def _eval_run(
    obs_feat: np.ndarray,
    drive_t: np.ndarray,
    gt_e: np.ndarray,
    gt_pv: np.ndarray,
    gt_sst: np.ndarray,
    gt_mac: dict[str, Any],
    th_true: np.ndarray,
    solver_head: dict[str, Any],
    solver_bio: Any,
    mac_bio: Any,
    *,
    protocol: list[Any] | None,
    feature_mode: str,
    dt_ms: float,
) -> dict[str, Any]:
    inv = _invert_lm(
        obs_feat,
        drive_t,
        solver_head,
        solver_bio,
        protocol=protocol,
        feature_mode=feature_mode,
        dt_ms=dt_ms,
    )
    th_hat = inv["theta_hat"]
    pred_mac = _macaque_invasive_observables(th_hat, drive_t, mac_bio, dt_ms=dt_ms)
    return {
        "theta_hat": th_hat.tolist(),
        "theta_hat_l2": float(np.linalg.norm(th_hat)),
        "theta_mean_rel_err": float(np.mean(np.abs(th_hat - th_true) / th_true)),
        "g_sst_at_bound": bool(th_hat[2] >= BOUND_EPS),
        "final_loss": float(inv["final_loss"]),
        "lm_e_r2": float(_corr_r2_rmse(inv["r_e_hat"], gt_e)["r2"]),
        "lm_pv_r2": float(_corr_r2_rmse(inv["r_pv_hat"], gt_pv)["r2"]),
        "lm_sst_r2": float(_corr_r2_rmse(inv["r_sst_hat"], gt_sst)["r2"]),
        "mac_lfp_scaled_r2": float(_corr_r2_rmse(pred_mac["lfp_V"], gt_mac["lfp_V"])["r2"]),
        "kirchhoff_max_abs_net_nA": float(pred_mac["kirchhoff_max_abs_net_nA"]),
    }


def _summarize_rows(rows: list[dict[str, Any]], th_true: np.ndarray) -> dict[str, Any]:
    th_arr = np.array([r["theta_hat"] for r in rows], dtype=np.float64)
    return {
        "theta_true": [float(x) for x in th_true],
        "theta_hat_mean": [float(x) for x in np.mean(th_arr, axis=0)],
        "theta_mean_rel_err": _summary_stats(
            np.array([r["theta_mean_rel_err"] for r in rows], dtype=np.float64)
        ),
        "g_sst_at_bound_count": int(sum(1 for r in rows if r["g_sst_at_bound"])),
        "final_loss": _summary_stats(np.array([r["final_loss"] for r in rows], dtype=np.float64)),
        "lm_e_r2": _summary_stats(np.array([r["lm_e_r2"] for r in rows], dtype=np.float64)),
        "lm_pv_r2": _summary_stats(np.array([r["lm_pv_r2"] for r in rows], dtype=np.float64)),
        "lm_sst_r2": _summary_stats(np.array([r["lm_sst_r2"] for r in rows], dtype=np.float64)),
        "mac_lfp_scaled_r2": _summary_stats(
            np.array([r["mac_lfp_scaled_r2"] for r in rows], dtype=np.float64)
        ),
        "kirchhoff_max_abs_net_nA": float(max(r["kirchhoff_max_abs_net_nA"] for r in rows)),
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
        description="Biophys-OED v2: Debiased-PSD benchmark & non-inverse-crime mismatch stress."
    )
    parser.add_argument("--seeds", type=str, default="1001,1002,1003,1004,1005,1006,1007,1008,1009,1010")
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
    skull_bio = build_species_biophysics("human", conductivity_s_per_m=0.66)
    skull_head = _build_head_ops(skull_bio)
    protocol = build_perturbation_oed_protocol()

    periodogram_check = verify_white_noise_periodogram_estimator(seed=seeds[0])

    # Precompute matched (tau=1.0) and mismatched (tau=1.4) ground truths
    def _build_gt(tau_scale: float) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for dom in DOMAINS:
            sched = build_domain_drive_schedule(dom, dt_ms=dt_ms)
            th_true = sched["theta_true"]
            drive_t = sched["drive_t"]
            th_j = jnp.asarray(th_true, dtype=jnp.float32)
            drv_j = jnp.asarray(drive_t, dtype=jnp.float32)
            conds = [
                _forward_sensors_and_feats(
                    th_j, drv_j, hum_head, hum_bio, dt_ms=dt_ms, pharm=p,
                    feature_mode="raw", tau_scale_nmda_sst=tau_scale,
                )
                for p in protocol
            ]
            gt_mac = _macaque_invasive_observables(th_true, drive_t, mac_bio, dt_ms=dt_ms)
            out[dom] = {
                "theta_true": th_true,
                "drive_t": drive_t,
                "gt_e": np.asarray(conds[0]["r_e"], dtype=np.float64),
                "gt_pv": np.asarray(conds[0]["r_pv"], dtype=np.float64),
                "gt_sst": np.asarray(conds[0]["r_sst"], dtype=np.float64),
                "gt_mac": gt_mac,
                "conds_meg": [np.asarray(c["meg_t"], dtype=np.float64) for c in conds],
                "conds_eeg": [np.asarray(c["eeg_t"], dtype=np.float64) for c in conds],
            }
        return out

    gt_matched = _build_gt(1.0)
    gt_tau14 = _build_gt(1.4)

    # Experiment A: Debiased PSD vs LinearUnbiased vs Raw at 10 dB (n=10 CRN)
    exp_a_arms: list[tuple[str, list[Any] | None, str, str]] = [
        ("Passive_Raw", None, "raw", "raw"),
        ("OED_Raw", protocol, "raw", "raw"),
        ("Passive_LinearUnbiased", None, "linear_unbiased", "lin"),
        ("OED_LinearUnbiased", protocol, "linear_unbiased", "lin"),
        ("Passive_DebiasedPSD_Oracle", None, "debiased_psd", "deb_oracle"),
        ("OED_DebiasedPSD_Oracle", protocol, "debiased_psd", "deb_oracle"),
        ("Passive_DebiasedPSD_EstVar", None, "debiased_psd", "deb_est"),
        ("OED_DebiasedPSD_EstVar", protocol, "debiased_psd", "deb_est"),
    ]
    exp_a: dict[str, Any] = {}
    exp_a_contrasts: dict[str, dict[str, Any]] = {
        "OED_DebiasedEstVar_minus_OED_LinearUnbiased": {},
        "OED_DebiasedOracle_minus_OED_LinearUnbiased": {},
        "OED_DebiasedEstVar_minus_OED_Raw": {},
        "Passive_DebiasedEstVar_minus_Passive_Raw": {},
    }

    for dom_idx, dom in enumerate(DOMAINS):
        gc = gt_matched[dom]
        runs: dict[str, list[dict[str, Any]]] = {name: [] for name, _, _, _ in exp_a_arms}
        for s in seeds:
            rng = np.random.default_rng(int(s) + 31 * dom_idx)
            feat_bank: dict[str, list[np.ndarray]] = {"raw": [], "lin": [], "deb_oracle": [], "deb_est": []}
            for ci in range(len(protocol)):
                meg_n, sd_meg = _add_snr_noise_with_sd(gc["conds_meg"][ci], snr_db, rng)
                eeg_n, sd_eeg = _add_snr_noise_with_sd(gc["conds_eeg"][ci], snr_db, rng)
                nvar_m_or = 0.25 * ((sd_meg * 1.0e12) ** 2)
                nvar_e_or = 0.25 * ((sd_eeg * 1.0e6) ** 2)
                nvar_m_est = estimate_highfreq_noise_var(meg_n, scale=1.0e12, dt_ms=dt_ms)
                nvar_e_est = estimate_highfreq_noise_var(eeg_n, scale=1.0e6, dt_ms=dt_ms)
                feat_bank["raw"].append(_extract_obs_feat(meg_n, eeg_n, "raw", dt_ms))
                feat_bank["lin"].append(_extract_obs_feat(meg_n, eeg_n, "linear_unbiased", dt_ms))
                feat_bank["deb_oracle"].append(
                    _extract_obs_feat(meg_n, eeg_n, "debiased_psd", dt_ms,
                                      noise_var_meg_s=nvar_m_or, noise_var_eeg_s=nvar_e_or)
                )
                feat_bank["deb_est"].append(
                    _extract_obs_feat(meg_n, eeg_n, "debiased_psd", dt_ms,
                                      noise_var_meg_s=nvar_m_est, noise_var_eeg_s=nvar_e_est)
                )
            for name, proto_arg, fmode, bkey in exp_a_arms:
                flist = feat_bank[bkey]
                obs = flist[0] if proto_arg is None else np.concatenate(flist, axis=0)
                row = _eval_run(
                    obs, gc["drive_t"], gc["gt_e"], gc["gt_pv"], gc["gt_sst"], gc["gt_mac"],
                    gc["theta_true"], hum_head, hum_bio, mac_bio,
                    protocol=proto_arg, feature_mode=fmode, dt_ms=dt_ms,
                )
                row["seed"] = int(s)
                runs[name].append(row)

        exp_a[dom] = {
            name: {"summary": _summarize_rows(runs[name], gc["theta_true"]), "per_seed": runs[name]}
            for name, _, _, _ in exp_a_arms
        }
        v = lambda k: np.array([r["lm_e_r2"] for r in runs[k]], dtype=np.float64)
        c_map = {
            "OED_DebiasedEstVar_minus_OED_LinearUnbiased": v("OED_DebiasedPSD_EstVar") - v("OED_LinearUnbiased"),
            "OED_DebiasedOracle_minus_OED_LinearUnbiased": v("OED_DebiasedPSD_Oracle") - v("OED_LinearUnbiased"),
            "OED_DebiasedEstVar_minus_OED_Raw": v("OED_DebiasedPSD_EstVar") - v("OED_Raw"),
            "Passive_DebiasedEstVar_minus_Passive_Raw": v("Passive_DebiasedPSD_EstVar") - v("Passive_Raw"),
        }
        for cname, diff in c_map.items():
            st = _summary_stats(diff)
            st["p_sf_exact_two_sided"] = _exact_sign_flip_p(diff)
            st["n_positive"] = int(np.sum(diff > 0.0))
            exp_a_contrasts[cname][dom] = st

    for cname in exp_a_contrasts:
        padj = _holm_bonferroni({dom: exp_a_contrasts[cname][dom]["p_sf_exact_two_sided"] for dom in DOMAINS})
        for dom in DOMAINS:
            exp_a_contrasts[cname][dom]["p_sf_holm_3dom"] = float(padj[dom])

    # Experiment B: Non-inverse-crime structural mismatch stress
    stress_arms: list[tuple[str, list[Any] | None, str, str]] = [
        ("Passive_Raw", None, "raw", "raw"),
        ("OED_Raw", protocol, "raw", "raw"),
        ("Passive_LinearUnbiased", None, "linear_unbiased", "lin"),
        ("OED_LinearUnbiased", protocol, "linear_unbiased", "lin"),
        ("OED_DebiasedPSD_EstVar", protocol, "debiased_psd", "deb_est"),
    ]

    def _run_stress_regime(
        gt_src: dict[str, dict[str, Any]], solver_head: dict[str, Any], solver_bio: Any, label: str
    ) -> dict[str, Any]:
        res_dom: dict[str, Any] = {}
        for dom_idx, dom in enumerate(DOMAINS):
            gc = gt_src[dom]
            # Noiseless SNR=inf
            nl_bank: dict[str, list[np.ndarray]] = {"raw": [], "lin": [], "deb_est": []}
            for ci in range(len(protocol)):
                meg_c, eeg_c = gc["conds_meg"][ci], gc["conds_eeg"][ci]
                nl_bank["raw"].append(_extract_obs_feat(meg_c, eeg_c, "raw", dt_ms))
                nl_bank["lin"].append(_extract_obs_feat(meg_c, eeg_c, "linear_unbiased", dt_ms))
                nl_bank["deb_est"].append(
                    _extract_obs_feat(meg_c, eeg_c, "debiased_psd", dt_ms,
                                      noise_var_meg_s=0.0, noise_var_eeg_s=0.0)
                )
            noiseless_out = {}
            for name, proto_arg, fmode, bkey in stress_arms:
                flist = nl_bank[bkey]
                obs = flist[0] if proto_arg is None else np.concatenate(flist, axis=0)
                noiseless_out[name] = _eval_run(
                    obs, gc["drive_t"], gc["gt_e"], gc["gt_pv"], gc["gt_sst"], gc["gt_mac"],
                    gc["theta_true"], solver_head, solver_bio, mac_bio,
                    protocol=proto_arg, feature_mode=fmode, dt_ms=dt_ms,
                )

            # 10 dB n=10 CRN
            runs: dict[str, list[dict[str, Any]]] = {name: [] for name, _, _, _ in stress_arms}
            for s in seeds:
                rng = np.random.default_rng(int(s) + 31 * dom_idx)
                fb: dict[str, list[np.ndarray]] = {"raw": [], "lin": [], "deb_est": []}
                for ci in range(len(protocol)):
                    meg_n, _ = _add_snr_noise_with_sd(gc["conds_meg"][ci], snr_db, rng)
                    eeg_n, _ = _add_snr_noise_with_sd(gc["conds_eeg"][ci], snr_db, rng)
                    nm = estimate_highfreq_noise_var(meg_n, scale=1.0e12, dt_ms=dt_ms)
                    ne = estimate_highfreq_noise_var(eeg_n, scale=1.0e6, dt_ms=dt_ms)
                    fb["raw"].append(_extract_obs_feat(meg_n, eeg_n, "raw", dt_ms))
                    fb["lin"].append(_extract_obs_feat(meg_n, eeg_n, "linear_unbiased", dt_ms))
                    fb["deb_est"].append(
                        _extract_obs_feat(meg_n, eeg_n, "debiased_psd", dt_ms,
                                          noise_var_meg_s=nm, noise_var_eeg_s=ne)
                    )
                for name, proto_arg, fmode, bkey in stress_arms:
                    flist = fb[bkey]
                    obs = flist[0] if proto_arg is None else np.concatenate(flist, axis=0)
                    row = _eval_run(
                        obs, gc["drive_t"], gc["gt_e"], gc["gt_pv"], gc["gt_sst"], gc["gt_mac"],
                        gc["theta_true"], solver_head, solver_bio, mac_bio,
                        protocol=proto_arg, feature_mode=fmode, dt_ms=dt_ms,
                    )
                    row["seed"] = int(s)
                    runs[name].append(row)

            res_dom[dom] = {
                "noiseless_inf": noiseless_out,
                "snr_10db": {
                    name: {"summary": _summarize_rows(runs[name], gc["theta_true"])}
                    for name, _, _, _ in stress_arms
                },
            }
        print(f"  [stress:{label}] done")
        return res_dom

    exp_b_skull = _run_stress_regime(gt_matched, skull_head, skull_bio, "skull_2x")
    exp_b_tau = _run_stress_regime(gt_tau14, hum_head, hum_bio, "tau_1p4x")

    # Experiment C: Repeat-run determinism (seed=1001, motor, OED_DebiasedPSD_EstVar)
    rep_seed = int(seeds[0])
    gc_m = gt_matched["motor"]

    def _run_rep() -> dict[str, Any]:
        rng = np.random.default_rng(rep_seed + 31 * DOMAINS.index("motor"))
        flist = []
        for ci in range(len(protocol)):
            meg_n, _ = _add_snr_noise_with_sd(gc_m["conds_meg"][ci], snr_db, rng)
            eeg_n, _ = _add_snr_noise_with_sd(gc_m["conds_eeg"][ci], snr_db, rng)
            nm = estimate_highfreq_noise_var(meg_n, scale=1.0e12, dt_ms=dt_ms)
            ne = estimate_highfreq_noise_var(eeg_n, scale=1.0e6, dt_ms=dt_ms)
            flist.append(
                _extract_obs_feat(meg_n, eeg_n, "debiased_psd", dt_ms,
                                  noise_var_meg_s=nm, noise_var_eeg_s=ne)
            )
        return _eval_run(
            np.concatenate(flist, axis=0),
            gc_m["drive_t"], gc_m["gt_e"], gc_m["gt_pv"], gc_m["gt_sst"], gc_m["gt_mac"],
            gc_m["theta_true"], hum_head, hum_bio, mac_bio,
            protocol=protocol, feature_mode="debiased_psd", dt_ms=dt_ms,
        )

    t_rep = time.perf_counter()
    r1 = _run_rep()
    r2 = _run_rep()
    rep_elapsed = float(time.perf_counter() - t_rep)
    rep_metrics = ("final_loss", "theta_hat_l2", "lm_e_r2", "lm_pv_r2", "lm_sst_r2", "mac_lfp_scaled_r2")
    rel_diffs = {k: float(abs(r1[k] - r2[k]) / max(abs(r1[k]), abs(r2[k]), 1e-12)) for k in rep_metrics}
    max_rel_diff = max(rel_diffs.values())

    elapsed_s = float(time.perf_counter() - t0)
    payload: dict[str, Any] = {
        "schema": "biophys_oed_inverse_stress_debiased_psd_v2",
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
        "protocol_labels": [p.label for p in protocol],
        "param_names": list(PARAM_NAMES),
        "periodogram_estimator_check": periodogram_check,
        "exp_a_debiased_psd_10db": exp_a,
        "exp_a_paired_contrasts_lm_e_r2": exp_a_contrasts,
        "exp_b_skull_2x_mismatch": exp_b_skull,
        "exp_b_tau_1p4x_mismatch": exp_b_tau,
        "repeat_run_check": {
            "seed": rep_seed,
            "domain": "motor",
            "cell": "OED_DebiasedPSD_EstVar",
            "tolerance_pct": float(args.tol_pct),
            "tolerance_frac": tol_frac,
            "elapsed_s": rep_elapsed,
            "run_1": {k: float(r1[k]) for k in rep_metrics},
            "run_2": {k: float(r2[k]) for k in rep_metrics},
            "rel_diff": rel_diffs,
            "max_rel_diff": float(max_rel_diff),
            "passed": bool(max_rel_diff <= tol_frac),
        },
        "elapsed_s": elapsed_s,
    }
    all_finite = _check_all_finite(payload)
    passed = bool(
        all_finite and periodogram_check["unbiased_verified"] and max_rel_diff <= tol_frac
    )
    payload["all_finite"] = all_finite
    payload["passed"] = passed

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(
        f"BIOPHYS_OED_V2_DONE passed={passed} all_finite={all_finite} "
        f"pg_rel_bias={periodogram_check['rel_bias']:+.4f} "
        f"max_rel_diff={max_rel_diff:.6f} elapsed={elapsed_s:.2f}s out={args.out}"
    )
    for dom in DOMAINS:
        a = exp_a[dom]
        print(
            f"  A[{dom:9s}] OED lm_e_r2: "
            f"Raw={a['OED_Raw']['summary']['lm_e_r2']['mean']:+.4f} | "
            f"Lin={a['OED_LinearUnbiased']['summary']['lm_e_r2']['mean']:+.4f} | "
            f"DebOr={a['OED_DebiasedPSD_Oracle']['summary']['lm_e_r2']['mean']:+.4f} | "
            f"DebEst={a['OED_DebiasedPSD_EstVar']['summary']['lm_e_r2']['mean']:+.4f}"
        )


if __name__ == "__main__":
    main()
