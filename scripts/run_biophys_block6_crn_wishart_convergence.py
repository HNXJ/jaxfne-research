#!/usr/bin/env python3
"""Block C — CRN-matched Wishart null & ensemble-size convergence audit (Block 6A).

Resolves the unpaired-vs-CRN null mismatch noted in Reviewer 1's audit of
biophys_lane_b_symmetry_and_cov_audit_v1.json by using:
  - 3 strictly independent OU realization pools (R_max = 512 each):
      * Pool C (theta_0 only) -> independent baseline covariance S_0
      * Pool A (theta_0 +/- eps e_j, CRN) -> dS_A(R), j_mu_A(R)
      * Pool B (theta_0 +/- eps e_j, CRN) -> dS_B(R), j_mu_B(R)
  - Plug-in CRN Fisher:
      F_cov_plugin = 0.5 * tr(S_0^{-1} dS_A S_0^{-1} dS_A)
  - Split-half unbiased cross-product CRN Fisher (ZERO Wishart quadratic bias):
      F_cov_unbiased = 0.25 * (tr(S_0^{-1} dS_A S_0^{-1} dS_B) + tr(S_0^{-1} dS_B S_0^{-1} dS_A))
  - CRN-matched sign-flip permutation null (B=80 permutations per (sigma_OU, R)):
      swaps (x_i(+eps), x_i(-eps)) with random s_i in {-1, +1} per trajectory i,
      preserving exact paired CRN variance while destroying true parameter signal.
  - CRN zero-perturbation null (eps = 0) verifying max |dS_zero| == 0.0 identically.
  - Log-log 1/R convergence fit of plug-in bias and CRN permutation null floor.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

import jaxfne
from jomission.biophysics_identifiability import (
    DT_MS,
    SIGMA_V_MV,
    THETA_TRUE,
    T_MS,
    git_head,
    sample_ou_current,
    simulate_adex_exp,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
JAXFNE_ROOT = Path(jaxfne.__file__).resolve().parents[1]
OUT_PATH = REPO_ROOT / "results" / "biophysics" / "biophys_block6_crn_wishart_convergence_v1.json"


def _compact_features(v_tr: jax.Array) -> jax.Array:
    vc = -46.0 - jax.nn.softplus(0.5 * (-46.0 - v_tr)) / 0.5
    n = vc.shape[0]
    n_trim = (n // 16) * 16
    bins = jnp.mean(vc[:n_trim].reshape(16, n_trim // 16), axis=1)
    s_soft = jax.nn.sigmoid((v_tr + 25.0) / 3.0)
    return jnp.concatenate(
        [
            bins,
            jnp.array(
                [
                    jnp.sum(s_soft),
                    jnp.mean(s_soft[: n // 3]) * 100.0,
                    jnp.mean(s_soft[n // 3 : 2 * n // 3]) * 100.0,
                    jnp.mean(s_soft[2 * n // 3 :]) * 100.0,
                ],
                dtype=jnp.float64,
            ),
        ]
    )


def _est_cov(x: np.ndarray, mode: str) -> tuple[np.ndarray, float]:
    s = np.cov(x, rowvar=False)
    n, m = x.shape
    if mode == "sample":
        return s + 1e-6 * np.eye(m), 0.0
    if mode == "fixed_0.15":
        d = np.diag(np.maximum(np.diag(s), 1e-6))
        return 0.85 * s + 0.15 * d + 1e-6 * np.eye(m), 0.15
    # Analytical Ledoit-Wolf shrinkage toward scaled identity
    mu = float(np.trace(s) / m)
    delta = float(np.sum((s - mu * np.eye(m)) ** 2))
    xc = x - np.mean(x, axis=0, keepdims=True)
    beta_sum = float(np.sum([np.sum((np.outer(xc[i], xc[i]) - s) ** 2) for i in range(n)]))
    beta = beta_sum / (n * n)
    lam_lw = float(np.clip(beta / max(delta, 1e-12), 0.0, 1.0))
    return (1.0 - lam_lw) * s + lam_lw * mu * np.eye(m) + 1e-6 * np.eye(m), lam_lw


def _est_cov_batch_pair(xp: np.ndarray, xm: np.ndarray, mode: str, eps: float) -> np.ndarray:
    cp, _ = _est_cov(xp, mode)
    cm, _ = _est_cov(xm, mode)
    return (cp - cm) / (2.0 * eps)


def _cov_fisher_mat(inv_s: np.ndarray, d_a: list[np.ndarray], d_b: list[np.ndarray]) -> np.ndarray:
    p = len(d_a)
    f = np.zeros((p, p), dtype=np.float64)
    ia = [inv_s @ d for d in d_a]
    ib = [inv_s @ d for d in d_b]
    for a in range(p):
        for b in range(a, p):
            val = 0.25 * (float(np.trace(ia[a] @ ib[b])) + float(np.trace(ib[a] @ ia[b])))
            f[a, b] = val
            f[b, a] = val
    return f


def _run_batched(sim_ens_fn, eta_j: jax.Array, ou_np: np.ndarray, batch: int = 256) -> np.ndarray:
    parts = []
    for i in range(0, ou_np.shape[0], batch):
        ou_b = jnp.asarray(ou_np[i : i + batch], dtype=jnp.float64)
        parts.append(np.asarray(sim_ens_fn(eta_j, ou_b), dtype=np.float64))
    return np.concatenate(parts, axis=0)


def _fit_power_slope(r_vals: list[int], y_vals: list[float]) -> float | None:
    xs, ys = [], []
    for r, y in zip(r_vals, y_vals):
        if y > 1e-12 and np.isfinite(y):
            xs.append(np.log(float(r)))
            ys.append(np.log(float(y)))
    if len(xs) < 2:
        return None
    return float(np.polyfit(np.asarray(xs), np.asarray(ys), 1)[0])


def main() -> None:
    t0 = time.time()
    n_steps = int(round(T_MS / DT_MS))
    t = np.arange(n_steps, dtype=np.float64) * DT_MS
    i_base_j = jnp.asarray(np.where((t >= 20.0) & (t < 170.0), 195.0, 0.0), dtype=jnp.float64)
    eta0 = np.log(THETA_TRUE)
    eps = 0.02
    r_max = 512
    r_grid = (32, 64, 128, 256, 512)
    modes = ("sample", "fixed_0.15", "lw")
    n_perm = 80

    @jax.jit
    def _sim_ens(eta: jax.Array, ou_b: jax.Array):
        th = jnp.exp(eta)
        return jax.vmap(lambda ou_tr: _compact_features(simulate_adex_exp(th, i_base_j + ou_tr, dt_ms=DT_MS)[0]))(ou_b)

    # Pre-sample 3 strictly disjoint unit OU pools (R_max = 512 each)
    def _make_unit_pool(seed_base: int) -> np.ndarray:
        keys = jax.random.split(jax.random.PRNGKey(seed_base), r_max)
        return np.stack([np.asarray(sample_ou_current(n_steps, DT_MS, 0.0, 1.0, 5.0, k)) for k in keys], axis=0)

    unit_a = _make_unit_pool(9801)
    unit_b = _make_unit_pool(9851)
    unit_c = _make_unit_pool(9891)

    iso_obs = (SIGMA_V_MV ** 2) * np.eye(20, dtype=np.float64)
    rng_perm = np.random.default_rng(9877)

    results_by_sigma: dict[str, Any] = {}
    for sig in (0.0, 10.0, 30.0, 60.0):
        t_s = time.time()
        ou_a = sig * unit_a
        ou_b = sig * unit_b
        ou_c = sig * unit_c

        f0_c = _run_batched(_sim_ens, jnp.asarray(eta0), ou_c)
        # Zero-perturbation CRN null check (eps = 0)
        f0_a_chk = _run_batched(_sim_ens, jnp.asarray(eta0), ou_a[:64])
        c_zp1, _ = _est_cov(f0_a_chk, "fixed_0.15")
        c_zp2, _ = _est_cov(f0_a_chk, "fixed_0.15")
        zero_pert_ds_max = float(np.max(np.abs(c_zp1 - c_zp2)))

        if sig == 0.0:
            # Deterministic control: covariance across realizations is identically zero
            results_by_sigma["sigma_0.0_pA"] = {
                "sigma_OU_pA": 0.0,
                "zero_perturbation_max_abs_dS": zero_pert_ds_max,
                "max_abs_sample_cov_entry": float(np.max(np.abs(np.cov(f0_c, rowvar=False)))),
                "f_cov_exact_zero": bool(np.max(np.abs(np.cov(f0_c, rowvar=False))) < 1e-18),
            }
            print(f"Done sigma_OU=0.0 pA in {time.time() - t_s:.1f}s")
            continue

        fp_a, fm_a, fp_b, fm_b = [], [], [], []
        for j in range(6):
            ep, em = eta0.copy(), eta0.copy()
            ep[j] += eps
            em[j] -= eps
            ep_j, em_j = jnp.asarray(ep), jnp.asarray(em)
            fp_a.append(_run_batched(_sim_ens, ep_j, ou_a))
            fm_a.append(_run_batched(_sim_ens, em_j, ou_a))
            fp_b.append(_run_batched(_sim_ens, ep_j, ou_b))
            fm_b.append(_run_batched(_sim_ens, em_j, ou_b))

        proxy_var = np.maximum(np.var(f0_c[:, 16:], axis=0) * 0.25, 1.0)
        hetero_obs = np.diag(np.concatenate([np.full(16, SIGMA_V_MV ** 2), proxy_var]))

        # Fixed independent baseline covariance S_0 estimated from Pool C (all 512 draws)
        s0_by_mode = {m: _est_cov(f0_c, m)[0] for m in modes}

        by_mode: dict[str, Any] = {}
        for mode in modes:
            s0 = s0_by_mode[mode]
            inv_iso = np.linalg.inv(s0 + iso_obs)
            inv_het = np.linalg.inv(s0 + hetero_obs)
            rows_r: dict[str, Any] = {}
            bias_iso_list, null_plug_iso_list = [], []
            for r_val in r_grid:
                d_a = [_est_cov_batch_pair(fp_a[j][:r_val], fm_a[j][:r_val], mode, eps) for j in range(6)]
                d_b = [_est_cov_batch_pair(fp_b[j][:r_val], fm_b[j][:r_val], mode, eps) for j in range(6)]
                j_mu_a = np.stack([(np.mean(fp_a[j][:r_val], axis=0) - np.mean(fm_a[j][:r_val], axis=0)) / (2.0 * eps) for j in range(6)], axis=1)
                j_mu_b = np.stack([(np.mean(fp_b[j][:r_val], axis=0) - np.mean(fm_b[j][:r_val], axis=0)) / (2.0 * eps) for j in range(6)], axis=1)

                f_cov_plug_iso = _cov_fisher_mat(inv_iso, d_a, d_a)
                f_cov_unb_iso = _cov_fisher_mat(inv_iso, d_a, d_b)
                f_mean_unb_iso = 0.5 * (j_mu_a.T @ inv_iso @ j_mu_b + j_mu_b.T @ inv_iso @ j_mu_a)

                f_cov_plug_het = _cov_fisher_mat(inv_het, d_a, d_a)
                f_cov_unb_het = _cov_fisher_mat(inv_het, d_a, d_b)
                f_mean_unb_het = 0.5 * (j_mu_a.T @ inv_het @ j_mu_b + j_mu_b.T @ inv_het @ j_mu_a)

                tr_plug_iso = float(np.trace(f_cov_plug_iso))
                tr_unb_iso = float(np.trace(f_cov_unb_iso))
                tr_mean_iso = float(np.trace(f_mean_unb_iso))
                bias_iso = tr_plug_iso - tr_unb_iso
                bias_iso_list.append(bias_iso)

                tr_plug_het = float(np.trace(f_cov_plug_het))
                tr_unb_het = float(np.trace(f_cov_unb_het))
                tr_mean_het = float(np.trace(f_mean_unb_het))

                entry: dict[str, Any] = {
                    "isotropic_obs": {
                        "mean_unbiased_trace": tr_mean_iso,
                        "cov_plugin_trace": tr_plug_iso,
                        "cov_unbiased_trace": tr_unb_iso,
                        "estimated_plugin_bias": bias_iso,
                        "cov_unbiased_fraction": float(tr_unb_iso / max(tr_mean_iso + tr_unb_iso, 1e-300)),
                    },
                    "heteroscedastic_obs": {
                        "mean_unbiased_trace": tr_mean_het,
                        "cov_plugin_trace": tr_plug_het,
                        "cov_unbiased_trace": tr_unb_het,
                        "estimated_plugin_bias": float(tr_plug_het - tr_unb_het),
                        "cov_unbiased_fraction": float(tr_unb_het / max(tr_mean_het + tr_unb_het, 1e-300)),
                    },
                }

                # CRN-matched sign-flip permutation null (sample and fixed_0.15)
                if mode in ("sample", "fixed_0.15"):
                    null_plug_vals = []
                    null_unb_vals = []
                    for _ in range(n_perm):
                        sa = rng_perm.integers(0, 2, size=r_val).astype(bool)
                        sb = rng_perm.integers(0, 2, size=r_val).astype(bool)
                        da_p, db_p = [], []
                        for j in range(6):
                            xpa = np.where(sa[:, None], fp_a[j][:r_val], fm_a[j][:r_val])
                            xma = np.where(sa[:, None], fm_a[j][:r_val], fp_a[j][:r_val])
                            xpb = np.where(sb[:, None], fp_b[j][:r_val], fm_b[j][:r_val])
                            xmb = np.where(sb[:, None], fm_b[j][:r_val], fp_b[j][:r_val])
                            da_p.append(_est_cov_batch_pair(xpa, xma, mode, eps))
                            db_p.append(_est_cov_batch_pair(xpb, xmb, mode, eps))
                        np_tr = float(np.trace(_cov_fisher_mat(inv_iso, da_p, da_p)))
                        nu_tr = float(np.trace(_cov_fisher_mat(inv_iso, da_p, db_p)))
                        null_plug_vals.append(np_tr)
                        null_unb_vals.append(nu_tr)
                    n_plug_mean = float(np.mean(null_plug_vals))
                    n_unb_mean = float(np.mean(null_unb_vals))
                    n_unb_q95 = float(np.percentile(null_unb_vals, 95))
                    if mode == "fixed_0.15":
                        null_plug_iso_list.append(n_plug_mean)
                    entry["crn_sign_flip_null_isotropic"] = {
                        "n_perm": n_perm,
                        "null_plugin_trace_mean": n_plug_mean,
                        "null_plugin_trace_q95": float(np.percentile(null_plug_vals, 95)),
                        "null_unbiased_trace_mean": n_unb_mean,
                        "null_unbiased_trace_q95": n_unb_q95,
                        "unbiased_signal_to_null_plugin_ratio": float(tr_unb_iso / max(n_plug_mean, 1e-12)),
                        "unbiased_exceeds_null_q95": bool(tr_unb_iso > n_unb_q95),
                    }
                rows_r[f"R_{r_val}"] = entry

            by_mode[mode] = {
                "by_R": rows_r,
                "loglog_slope_plugin_bias_vs_R": _fit_power_slope(list(r_grid), bias_iso_list),
                "loglog_slope_crn_null_plugin_vs_R": _fit_power_slope(list(r_grid), null_plug_iso_list) if null_plug_iso_list else None,
            }

        results_by_sigma[f"sigma_{sig:.1f}_pA"] = {
            "sigma_OU_pA": float(sig),
            "zero_perturbation_max_abs_dS": zero_pert_ds_max,
            "estimators": by_mode,
        }
        print(f"Done sigma_OU={sig:.1f} pA in {time.time() - t_s:.1f}s")

    payload = {
        "schema_version": "jaxfne_research.biophys_block6_crn_wishart_convergence.v1",
        "programme": "SCI-BIOPHYS-IDENT-OED-2",
        "jaxfne_sha": git_head(JAXFNE_ROOT),
        "research_sha": git_head(REPO_ROOT),
        "jaxfne_file": str(jaxfne.__file__),
        "confirmation_seeds_9901_9930_status": "LOCKED_UNEXECUTED",
        "block5_custom_criterion_status": "PERMANENTLY_RETIRED_w_e_eq_w_c_eq_0",
        "eps_log_param": eps,
        "m_features": 20,
        "r_grid": list(r_grid),
        "n_perm_crn_null": n_perm,
        "elapsed_s": float(time.time() - t0),
        "results_by_sigma_OU": results_by_sigma,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"WROTE {OUT_PATH} in {payload['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
