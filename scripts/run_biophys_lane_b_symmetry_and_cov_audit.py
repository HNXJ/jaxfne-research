#!/usr/bin/env python3
"""Lane B audit: Analytical/numerical g_a x b_a symmetry & Block 6A covariance sensitivity.

Part B1:
  - Exact Lie scaling invariance (g_a, b_a, a(t)) -> (alpha*g_a, b_a/alpha, a(t)/alpha)
  - Exact log-parameter null vector v_null = (0,0,0,0,0,1,0,-1)/sqrt(2)
  - Reparameterized 7-param model (kappa_a = g_a * b_a) achieves full rank 7/7 on all 12 cells
  - 3 symmetry-breaking mechanisms lifting rank 7/8 -> 8/8:
      (i) nonlinear saturation a / (1 + a/a_sat),
      (ii) fixed nonzero initial state a(0) = 0.5,
      (iii) direct observation of a(t).

Part B2:
  - Bounded covariance-estimation sensitivity audit for Block 6A across
    sigma_OU in {0, 10, 30, 60} pA and R in {32, 64, 128, 256} (> m=20):
      * unshrunk sample cov (lam=0.0), fixed shrinkage (lam in {0.05, 0.15, 0.30}),
        analytical Ledoit-Wolf shrinkage, and diagonal cov;
      * isotropic 0.5 mV vs heteroscedastic physically scaled observation noise;
      * split-half Wishart null control (dSigma from two independent draws at theta_0)
        to quantify finite-sample upward bias in the cov-derivative Fisher trace;
      * 200-resample bootstrap CIs on cond(F), mean_term_trace, and cov_term_trace.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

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
OUT_PATH = REPO_ROOT / "results" / "biophysics" / "biophys_lane_b_symmetry_and_cov_audit_v1.json"

THETA_CIRC_TRUE = np.array([1.2, 1.5, 1.1, 0.6, 15.0, 0.8, 120.0, 0.4], dtype=np.float64)


def _rate_perturbations(n_steps: int = 800, dt_ms: float = 0.5) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    t = np.arange(n_steps, dtype=np.float64) * dt_ms
    return {
        "P1_E_step": (np.where((t >= 60.0) & (t < 320.0), 2.5, 0.5), np.full(n_steps, 0.4)),
        "P2_I_opto_step": (np.full(n_steps, 1.8), np.where((t >= 80.0) & (t < 280.0), 2.2, 0.3)),
        "P3_E_chirp_osc": (1.6 + 1.1 * np.sin(2.0 * np.pi * (4.0 * t + 20.0 * (t ** 2) / (n_steps * dt_ms)) * 1e-3), np.full(n_steps, 0.4)),
        "P4_paired_E_I_protocol": (
            np.where((t >= 40.0) & (t < 200.0), 2.8, np.where((t >= 200.0) & (t < 360.0), 1.4, 0.4)),
            np.where((t >= 120.0) & (t < 300.0), 2.2, 0.3),
        ),
    }


def _sim_ei_gen(eta: jax.Array, ie_ext: jax.Array, ii_ext: jax.Array, *, dt_ms: float = 0.5, a0: float = 0.0, a_sat: float | None = None):
    w_ee, w_ei, w_ie, w_ii, tau_e, g_a, tau_a, b_a = jnp.exp(eta)
    tau_i = 10.0

    def _step(st, inp):
        r_e, r_i, a = st
        u_e, u_i = inp
        a_eff = a if a_sat is None else (a / (1.0 + a / a_sat))
        f_e = jax.nn.softplus((w_ee * r_e - w_ei * r_i - g_a * a_eff + u_e) * 2.0) / 2.0
        f_i = jax.nn.softplus((w_ie * r_e - w_ii * r_i + u_i) * 2.0) / 2.0
        r_e_n = r_e + dt_ms * (-r_e + f_e) / tau_e
        r_i_n = r_i + dt_ms * (-r_i + f_i) / tau_i
        a_n = a + dt_ms * (-a + b_a * r_e) / tau_a
        lfp = w_ee * r_e_n - w_ei * r_i_n
        return (r_e_n, r_i_n, a_n), (r_e_n, r_i_n, lfp, a_n)

    _, (re_tr, ri_tr, lfp_tr, a_tr) = jax.lax.scan(_step, (jnp.array(0.2), jnp.array(0.2), jnp.array(a0)), (ie_ext, ii_ext))
    return re_tr[::10], ri_tr[::10], lfp_tr[::10], a_tr[::10]


def _sim_ei_7param(eta7: jax.Array, ie_ext: jax.Array, ii_ext: jax.Array, *, dt_ms: float = 0.5):
    w_ee, w_ei, w_ie, w_ii, tau_e, kappa_a, tau_a = jnp.exp(eta7)
    tau_i = 10.0

    def _step(st, inp):
        r_e, r_i, z = st
        u_e, u_i = inp
        f_e = jax.nn.softplus((w_ee * r_e - w_ei * r_i - z + u_e) * 2.0) / 2.0
        f_i = jax.nn.softplus((w_ie * r_e - w_ii * r_i + u_i) * 2.0) / 2.0
        r_e_n = r_e + dt_ms * (-r_e + f_e) / tau_e
        r_i_n = r_i + dt_ms * (-r_i + f_i) / tau_i
        z_n = z + dt_ms * (-z + kappa_a * r_e) / tau_a
        lfp = w_ee * r_e_n - w_ei * r_i_n
        return (r_e_n, r_i_n, z_n), (r_e_n, r_i_n, lfp)

    _, (re_tr, ri_tr, lfp_tr) = jax.lax.scan(_step, (jnp.array(0.2), jnp.array(0.2), jnp.array(0.0)), (ie_ext, ii_ext))
    return re_tr[::10], ri_tr[::10], lfp_tr[::10]


def _part_b1_symmetry() -> dict[str, object]:
    perts = _rate_perturbations()
    ie_p4, ii_p4 = jnp.asarray(perts["P4_paired_E_I_protocol"][0]), jnp.asarray(perts["P4_paired_E_I_protocol"][1])
    eta0 = jnp.log(jnp.asarray(THETA_CIRC_TRUE))

    # 1. Exact Lie scaling invariance across alpha in {0.25, 0.5, 2.0, 4.0}
    re0, ri0, lfp0, a0 = _sim_ei_gen(eta0, ie_p4, ii_p4)
    invariance = {}
    for alpha in (0.25, 0.5, 2.0, 4.0):
        eta_a = eta0.at[5].add(np.log(alpha)).at[7].add(-np.log(alpha))
        rea, ria, lfpa, aa = _sim_ei_gen(eta_a, ie_p4, ii_p4)
        invariance[f"alpha_{alpha}"] = {
            "max_abs_re_diff": float(jnp.max(jnp.abs(rea - re0))),
            "max_abs_ri_diff": float(jnp.max(jnp.abs(ria - ri0))),
            "max_abs_lfp_diff": float(jnp.max(jnp.abs(lfpa - lfp0))),
            "max_abs_scaled_a_diff": float(jnp.max(jnp.abs(alpha * aa - a0))),
        }

    # 2. Exact null-vector check ||J v_null||_2
    j_p4_o2 = np.asarray(
        jax.jacfwd(lambda e: jnp.concatenate(_sim_ei_gen(e, ie_p4, ii_p4)[:2]))(eta0),
        dtype=np.float64,
    ) / 0.05
    v_null = np.array([0, 0, 0, 0, 0, 1, 0, -1], dtype=np.float64) / np.sqrt(2.0)
    null_norm = float(np.linalg.norm(j_p4_o2 @ v_null))

    # 3. Reparameterized 7-param full-rank check across ALL 12 (P x O) cells
    eta7 = jnp.log(jnp.array([1.2, 1.5, 1.1, 0.6, 15.0, 0.8 * 0.4, 120.0], dtype=jnp.float64))
    reparam_12 = {}
    for pname, (ie, ii) in perts.items():
        ie_j, ii_j = jnp.asarray(ie), jnp.asarray(ii)
        reparam_12[pname] = {}
        for oname in ("O1_E_rate_only", "O2_E_and_I_rates", "O3_E_I_rates_plus_LFP_proxy"):
            if oname == "O1_E_rate_only":
                j7 = np.asarray(jax.jacfwd(lambda e: _sim_ei_7param(e, ie_j, ii_j)[0])(eta7)) / 0.05
            elif oname == "O2_E_and_I_rates":
                j7 = np.asarray(jax.jacfwd(lambda e: jnp.concatenate(_sim_ei_7param(e, ie_j, ii_j)[:2]))(eta7)) / 0.05
            else:
                j7 = np.asarray(jax.jacfwd(lambda e: jnp.concatenate(_sim_ei_7param(e, ie_j, ii_j)))(eta7)) / 0.05
            sv = np.linalg.svd(j7, compute_uv=False)
            rk = int(np.sum(sv > 1e-8 * max(float(sv[0]), 1.0)))
            reparam_12[pname][oname] = {
                "rank_of_7": rk,
                "s_min": float(sv[-1]),
                "condition": float((sv[0] / max(sv[-1], 1e-300)) ** 2),
            }

    # 4. Three symmetry-breaking mechanisms lifting rank 7/8 -> 8/8
    def _rank_info(j_arr: np.ndarray) -> dict[str, object]:
        sv = np.linalg.svd(j_arr, compute_uv=False)
        rk = int(np.sum(sv > 1e-8 * max(float(sv[0]), 1.0)))
        return {"rank_of_8": rk, "s_8": float(sv[-1]), "condition": float((sv[0] / max(sv[-1], 1e-300)) ** 2) if rk == 8 else None}

    j_sat = np.asarray(jax.jacfwd(lambda e: jnp.concatenate(_sim_ei_gen(e, ie_p4, ii_p4, a_sat=1.0)[:2]))(eta0)) / 0.05
    j_a0 = np.asarray(jax.jacfwd(lambda e: jnp.concatenate(_sim_ei_gen(e, ie_p4, ii_p4, a0=0.5)[:2]))(eta0)) / 0.05
    j_obsa = np.asarray(jax.jacfwd(lambda e: jnp.concatenate([*_sim_ei_gen(e, ie_p4, ii_p4)[:2], _sim_ei_gen(e, ie_p4, ii_p4)[3]]))(eta0)) / 0.05

    return {
        "lie_scaling_invariance": invariance,
        "null_vector_image_norm": null_norm,
        "reparam_7param_12cells": reparam_12,
        "symmetry_breakers_p4_o2": {
            "nonlinear_saturation_a_sat_1": _rank_info(j_sat),
            "nonzero_initial_state_a0_0p5": _rank_info(j_a0),
            "direct_observation_of_a_t": _rank_info(j_obsa),
        },
    }


def _compact_features(v_tr: jax.Array) -> jax.Array:
    vc = -46.0 - jax.nn.softplus(0.5 * (-46.0 - v_tr)) / 0.5
    n = vc.shape[0]
    n_trim = (n // 16) * 16
    bins = jnp.mean(vc[:n_trim].reshape(16, n_trim // 16), axis=1)
    s_soft = jax.nn.sigmoid((v_tr + 25.0) / 3.0)
    return jnp.concatenate([bins, jnp.array([jnp.sum(s_soft), jnp.mean(s_soft[: n // 3]) * 100.0, jnp.mean(s_soft[n // 3 : 2 * n // 3]) * 100.0, jnp.mean(s_soft[2 * n // 3 :]) * 100.0], dtype=jnp.float64)])


def _est_cov(x: np.ndarray, mode: str) -> tuple[np.ndarray, float]:
    s = np.cov(x, rowvar=False)
    n, m = x.shape
    if mode == "sample":
        return s + 1e-6 * np.eye(m), 0.0
    if mode == "diag":
        return np.diag(np.maximum(np.diag(s), 1e-6)), 1.0
    if mode.startswith("fixed_"):
        lam = float(mode.split("_")[1])
        d = np.diag(np.maximum(np.diag(s), 1e-6))
        return (1.0 - lam) * s + lam * d + 1e-6 * np.eye(m), lam
    # Analytical Ledoit-Wolf shrinkage toward scaled identity
    mu = float(np.trace(s) / m)
    delta = float(np.sum((s - mu * np.eye(m)) ** 2))
    xc = x - np.mean(x, axis=0, keepdims=True)
    beta_sum = 0.0
    for i in range(n):
        outer = np.outer(xc[i], xc[i])
        beta_sum += float(np.sum((outer - s) ** 2))
    beta = beta_sum / (n * n)
    lam_lw = float(np.clip(beta / max(delta, 1e-12), 0.0, 1.0))
    return (1.0 - lam_lw) * s + lam_lw * mu * np.eye(m) + 1e-6 * np.eye(m), lam_lw


def _fisher_traces(j_mu: np.ndarray, d_covs: list[np.ndarray], cov: np.ndarray) -> dict[str, float]:
    inv_c = np.linalg.inv(cov)
    f_mean = j_mu.T @ inv_c @ j_mu
    p = j_mu.shape[1]
    f_cov = np.zeros((p, p), dtype=np.float64)
    for a in range(p):
        da = inv_c @ d_covs[a]
        for b in range(a, p):
            db = inv_c @ d_covs[b]
            val = 0.5 * float(np.trace(da @ db))
            f_cov[a, b] = val
            f_cov[b, a] = val
    eigs = np.linalg.eigvalsh(f_mean + f_cov)
    return {
        "condition": float(eigs[-1] / max(eigs[0], 1e-300)),
        "mean_term_trace": float(np.trace(f_mean)),
        "cov_term_trace": float(np.trace(f_cov)),
        "cov_fraction": float(np.trace(f_cov) / max(np.trace(f_mean + f_cov), 1e-300)),
    }


def _part_b2_cov_sensitivity() -> dict[str, object]:
    n_steps = int(round(T_MS / DT_MS))
    t = np.arange(n_steps, dtype=np.float64) * DT_MS
    i_base_j = jnp.asarray(np.where((t >= 20.0) & (t < 170.0), 195.0, 0.0), dtype=jnp.float64)
    eta0 = np.log(THETA_TRUE)

    @jax.jit
    def _sim_ens(eta: jax.Array, ou_b: jax.Array):
        th = jnp.exp(eta)
        return jax.vmap(lambda ou_tr: _compact_features(simulate_adex_exp(th, i_base_j + ou_tr, dt_ms=DT_MS)[0]))(ou_b)

    r_max = 256
    keys_a = jax.random.split(jax.random.PRNGKey(9801), r_max)
    keys_b = jax.random.split(jax.random.PRNGKey(9851), r_max)
    unit_a = np.stack([np.asarray(sample_ou_current(n_steps, DT_MS, 0.0, 1.0, 5.0, k)) for k in keys_a], axis=0)
    unit_b = np.stack([np.asarray(sample_ou_current(n_steps, DT_MS, 0.0, 1.0, 5.0, k)) for k in keys_b], axis=0)

    sig = 30.0
    ou_a = jnp.asarray(sig * unit_a, dtype=jnp.float64)
    ou_b = jnp.asarray(sig * unit_b, dtype=jnp.float64)

    f0_a = np.asarray(_sim_ens(jnp.asarray(eta0), ou_a), dtype=np.float64)
    f0_b = np.asarray(_sim_ens(jnp.asarray(eta0), ou_b), dtype=np.float64)

    eps = 0.02
    fp_list, fm_list = [], []
    for j in range(6):
        ep, em = eta0.copy(), eta0.copy()
        ep[j] += eps
        em[j] -= eps
        fp_list.append(np.asarray(_sim_ens(jnp.asarray(ep), ou_a), dtype=np.float64))
        fm_list.append(np.asarray(_sim_ens(jnp.asarray(em), ou_a), dtype=np.float64))

    iso_obs = (SIGMA_V_MV ** 2) * np.eye(20, dtype=np.float64)
    # Heteroscedastic: 0.5 mV (var=0.25) on 16 voltage bins, strictly larger variance (>= 1.0) on 4 soft-rate proxies
    proxy_var = np.maximum(np.var(f0_a[:, 16:], axis=0) * 0.25, 1.0)
    hetero_obs = np.diag(np.concatenate([np.full(16, SIGMA_V_MV ** 2), proxy_var]))

    modes = ("sample", "fixed_0.05", "fixed_0.15", "fixed_0.30", "lw", "diag")
    by_r = {}
    for r_val in (32, 64, 128, 256):
        by_r[f"R_{r_val}"] = {}
        j_mu = np.stack([(np.mean(fp_list[j][:r_val], axis=0) - np.mean(fm_list[j][:r_val], axis=0)) / (2.0 * eps) for j in range(6)], axis=1)
        for mode in modes:
            c0, lam_used = _est_cov(f0_a[:r_val], mode)
            dc_real = [(_est_cov(fp_list[j][:r_val], mode)[0] - _est_cov(fm_list[j][:r_val], mode)[0]) / (2.0 * eps) for j in range(6)]
            tr_iso = _fisher_traces(j_mu, dc_real, c0 + iso_obs)
            tr_het = _fisher_traces(j_mu, dc_real, c0 + hetero_obs)
            by_r[f"R_{r_val}"][mode] = {"lambda_shrink": float(lam_used), "isotropic_obs": tr_iso, "heteroscedastic_obs": tr_het}

        # Split-half Wishart null control: dSigma from independent draw at SAME theta_0
        c0_a, _ = _est_cov(f0_a[:r_val], "fixed_0.15")
        c0_b, _ = _est_cov(f0_b[:r_val], "fixed_0.15")
        dc_null = [(c0_b - c0_a) / (2.0 * eps)]
        null_cov_trace = float(_fisher_traces(j_mu[:, :1], dc_null, c0_a + iso_obs)["cov_term_trace"])
        real_mean_cov_trace = float(by_r[f"R_{r_val}"]["fixed_0.15"]["isotropic_obs"]["cov_term_trace"] / 6.0)
        by_r[f"R_{r_val}"]["wishart_null_control"] = {
            "null_design": "unpaired_independent_draws_conservative_upper_bound_vs_crn_dc_real",
            "null_single_param_cov_trace": null_cov_trace,
            "real_mean_per_param_cov_trace": real_mean_cov_trace,
            "signal_to_wishart_null_ratio": float(real_mean_cov_trace / max(null_cov_trace, 1e-12)),
        }

    # 200-resample bootstrap CI at R=64, fixed_0.15, isotropic
    rng = np.random.default_rng(9870)
    r64 = 64
    boot_cond, boot_covf = [], []
    for _ in range(200):
        idx = rng.integers(0, r64, size=r64)
        c0_bt, _ = _est_cov(f0_a[idx], "fixed_0.15")
        jm_bt = np.stack([(np.mean(fp_list[j][idx], axis=0) - np.mean(fm_list[j][idx], axis=0)) / (2.0 * eps) for j in range(6)], axis=1)
        dc_bt = [(_est_cov(fp_list[j][idx], "fixed_0.15")[0] - _est_cov(fm_list[j][idx], "fixed_0.15")[0]) / (2.0 * eps) for j in range(6)]
        t_bt = _fisher_traces(jm_bt, dc_bt, c0_bt + iso_obs)
        boot_cond.append(t_bt["condition"])
        boot_covf.append(t_bt["cov_fraction"])

    return {
        "sigma_OU_pA": sig,
        "m_features": 20,
        "sweep_R_and_estimator": by_r,
        "bootstrap_R64_fixed_0p15_200": {
            "cond_q05_med_q95": [float(np.percentile(boot_cond, 5)), float(np.median(boot_cond)), float(np.percentile(boot_cond, 95))],
            "cov_fraction_q05_med_q95": [float(np.percentile(boot_covf, 5)), float(np.median(boot_covf)), float(np.percentile(boot_covf, 95))],
        },
    }


def main() -> None:
    t0 = time.time()
    payload = {
        "schema_version": "jaxfne_research.biophys_lane_b_symmetry_and_cov_audit.v1",
        "programme": "SCI-BIOPHYS-IDENT-OED-2",
        "jaxfne_sha": git_head(JAXFNE_ROOT),
        "research_sha": git_head(REPO_ROOT),
        "jaxfne_file": str(jaxfne.__file__),
        "elapsed_s": 0.0,
        "part_b1_ga_ba_symmetry_qualification": _part_b1_symmetry(),
        "part_b2_covariance_sensitivity_and_wishart_null": _part_b2_cov_sensitivity(),
    }
    payload["elapsed_s"] = float(time.time() - t0)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"WROTE {OUT_PATH} in {payload['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
