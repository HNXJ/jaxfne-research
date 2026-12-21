#!/usr/bin/env python3
"""SCI-BIOPHYS-IDENT-OED-2 Block 6: Stochastic & Heterogeneous Systems.

6A: 3-way stochastic distinction with R=64 realizations > m=20 observable features
    (exact ou_step, sigma_OU in {0, 10, 30, 60} pA, tau_OU = 5 ms), checking both
    Ledoit-Wolf-style shrunk covariance and diagonal covariance:
      (1) Known injected OU excitation (deterministic conditional likelihood);
      (2) Unobserved OU process noise (Gaussian empirical-cov Fisher: J_mu^T S^-1 J_mu
          + 0.5 tr(S^-1 dS S^-1 dS));
      (3) Numerical CRN inside inference vs independent evaluation noise.
    Plus actual 8-seed parameter recovery (dev seeds 9865..9872) testing whether
    noise-enhanced conditioning improves actual recovery.

6B: Population heterogeneity (N=32 cells, CV in {0.0, 0.05, 0.15, 0.25} on gL, C, b):
    Compares (i) homogeneous mean model, (ii) 2nd-order Taylor correction, and
    (iii) K=8 QMC/Gauss-Hermite distributional model under Obs_Mean_Only vs
    Obs_Mean_Plus_Var, plus 7-param (theta_mean, log_CV) Fisher/profile identifiability.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

jax.config.update("jax_enable_x64", True)

import jaxfne
from jomission.biophysics_identifiability import (
    BOUNDS_ADEX_6,
    DT_MS,
    PARAM_NAMES,
    SIGMA_V_MV,
    THETA_TRUE,
    T_MS,
    git_head,
    sample_ou_current,
    simulate_adex_exp,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
JAXFNE_ROOT = Path(jaxfne.__file__).resolve().parents[1]
OUT_PATH = REPO_ROOT / "results" / "biophysics" / "biophys_block6_stochastic_heterogeneous_v1.json"


def _np_clip_v(v: jax.Array) -> jax.Array:
    return -46.0 - jax.nn.softplus(0.5 * (-46.0 - v)) / 0.5


def _compact_features_single(v_tr: jax.Array, spk_tr: jax.Array, d_tr: jax.Array) -> jax.Array:
    """Compact m=20 feature vector: 16 binned clipped-voltage means + count + first-3 smoothed spike proxies."""
    vc = _np_clip_v(v_tr)
    n = vc.shape[0]
    n_trim = (vc.shape[0] // 16) * 16
    bins = jnp.mean(vc[:n_trim].reshape(16, n_trim // 16), axis=1)
    # Soft spike count and 3 temporal band activities (differentiable, well-conditioned)
    s_soft = jax.nn.sigmoid((v_tr + 25.0) / 3.0)
    t_early = jnp.mean(s_soft[: n // 3]) * 100.0
    t_mid = jnp.mean(s_soft[n // 3 : 2 * n // 3]) * 100.0
    t_late = jnp.mean(s_soft[2 * n // 3 :]) * 100.0
    tot_soft = jnp.sum(s_soft)
    return jnp.concatenate([bins, jnp.array([tot_soft, t_early, t_mid, t_late], dtype=jnp.float64)])


def _shrink_cov(samples: np.ndarray, lam: float = 0.15) -> np.ndarray:
    """Linear shrinkage toward scaled diagonal for numerical stability (R=64 > m=20)."""
    s = np.cov(samples, rowvar=False)
    d = np.diag(np.maximum(np.diag(s), 1e-4))
    return (1.0 - lam) * s + lam * d + 1e-3 * np.eye(s.shape[0])


def _fisher_from_stats(j_mu: np.ndarray, d_covs: list[np.ndarray], cov: np.ndarray) -> dict[str, object]:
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
    f_tot = f_mean + f_cov
    eigs = np.linalg.eigvalsh(f_tot)
    eigs_pos = np.maximum(eigs, 1e-300)
    rank = int(np.sum(eigs > 1e-8 * max(float(eigs[-1]), 1.0)))
    cond = float(eigs[-1] / eigs_pos[0]) if rank == p else None
    return {
        "rank": rank,
        "condition": cond,
        "logdet": float(np.sum(np.log(eigs_pos))) if rank == p else None,
        "lam_min": float(eigs[0]),
        "mean_term_trace": float(np.trace(f_mean)),
        "cov_term_trace": float(np.trace(f_cov)),
    }


def main() -> None:
    t0 = time.time()
    n_steps = int(round(T_MS / DT_MS))
    t = np.arange(n_steps, dtype=np.float64) * DT_MS
    i_base = np.where((t >= 20.0) & (t < 170.0), 195.0, 0.0)
    i_base_j = jnp.asarray(i_base, dtype=jnp.float64)
    eta0 = np.log(THETA_TRUE)

    # Hoisted JIT kernels for ensemble simulation (R=64 realizations)
    @jax.jit
    def _sim_ou_ensemble(eta: jax.Array, ou_batch: jax.Array):
        th = jnp.exp(eta)

        def _one(ou_tr):
            v, _, spk, d = simulate_adex_exp(th, i_base_j + ou_tr, dt_ms=DT_MS)
            return _compact_features_single(v, spk, d)

        return jax.vmap(_one)(ou_batch)

    @jax.jit
    def _sim_known_jac(eta: jax.Array, ou_tr: jax.Array):
        def _f(e):
            v, _, spk, d = simulate_adex_exp(jnp.exp(e), i_base_j + ou_tr, dt_ms=DT_MS)
            return _compact_features_single(v, spk, d)

        return jax.jacfwd(_f)(eta)

    r_ens = 64
    base_keys = jax.random.split(jax.random.PRNGKey(9800), r_ens)
    unit_ou = np.stack([np.asarray(sample_ou_current(n_steps, DT_MS, 0.0, 1.0, 5.0, k)) for k in base_keys], axis=0)
    eval_keys = jax.random.split(jax.random.PRNGKey(9850), r_ens)
    unit_ou_eval = np.stack([np.asarray(sample_ou_current(n_steps, DT_MS, 0.0, 1.0, 5.0, k)) for k in eval_keys], axis=0)

    # --- 6A: 3-way stochastic distinction + 8-seed recovery ---
    sigmas = [0.0, 10.0, 30.0, 60.0]
    obs_noise_cov = (SIGMA_V_MV ** 2) * np.eye(20, dtype=np.float64)
    part_6a = {}
    rec_seeds = list(range(9865, 9873))  # 8 seeds

    for sig in sigmas:
        ou_b = jnp.asarray(sig * unit_ou, dtype=jnp.float64)
        ou_e = jnp.asarray(sig * unit_ou_eval, dtype=jnp.float64)

        # (1) Known injected OU excitation (average conditional Fisher across 8 realizations)
        f_known_list = []
        for ri in range(8):
            jk = np.asarray(_sim_known_jac(jnp.asarray(eta0), ou_b[ri]), dtype=np.float64)
            inv_obs = np.linalg.inv(obs_noise_cov)
            f_known_list.append(jk.T @ inv_obs @ jk)
        f_known = np.mean(np.stack(f_known_list, axis=0), axis=0)
        ek = np.linalg.eigvalsh(f_known)
        known_info = {
            "rank": int(np.sum(ek > 1e-8 * max(float(ek[-1]), 1.0))),
            "condition": float(ek[-1] / max(ek[0], 1e-300)),
            "logdet": float(np.sum(np.log(np.maximum(ek, 1e-300)))),
            "lam_min": float(ek[0]),
        }

        # (2) Unobserved OU process noise (R=64 > m=20, finite-diff J_mu and dCov)
        f0 = np.asarray(_sim_ou_ensemble(jnp.asarray(eta0), ou_b), dtype=np.float64)
        cov_shrunk = _shrink_cov(f0, lam=0.15) + obs_noise_cov
        cov_diag = np.diag(np.diag(np.cov(f0, rowvar=False))) + obs_noise_cov
        j_mu = np.zeros((20, 6), dtype=np.float64)
        d_covs_s, d_covs_d = [], []
        eps = 0.02
        for j in range(6):
            ep, em = eta0.copy(), eta0.copy()
            ep[j] += eps
            em[j] -= eps
            fp = np.asarray(_sim_ou_ensemble(jnp.asarray(ep), ou_b), dtype=np.float64)
            fm = np.asarray(_sim_ou_ensemble(jnp.asarray(em), ou_b), dtype=np.float64)
            j_mu[:, j] = (np.mean(fp, axis=0) - np.mean(fm, axis=0)) / (2.0 * eps)
            d_covs_s.append((_shrink_cov(fp, 0.15) - _shrink_cov(fm, 0.15)) / (2.0 * eps))
            d_covs_d.append((np.diag(np.diag(np.cov(fp, rowvar=False))) - np.diag(np.diag(np.cov(fm, rowvar=False)))) / (2.0 * eps))

        unobs_shrunk = _fisher_from_stats(j_mu, d_covs_s, cov_shrunk)
        unobs_diag = _fisher_from_stats(j_mu, d_covs_d, cov_diag)

        # (3) Actual 8-seed recovery: known-excitation vs unobserved-process-noise (CRN vs indep eval)
        errs_known, errs_unobs_crn, errs_unobs_indep = [], [], []
        inv_s = np.linalg.inv(cov_shrunk)
        mu_true_eval = np.mean(np.asarray(_sim_ou_ensemble(jnp.asarray(eta0), ou_e), dtype=np.float64), axis=0)

        for sd in rec_seeds:
            rng = np.random.default_rng(sd)
            init_eta = eta0 + rng.uniform(-0.20, 0.20, size=6)
            # Target from independent noise draw
            if sig == 0.0:
                y_tgt = np.mean(f0, axis=0) + rng.normal(0.0, SIGMA_V_MV, size=20)
            else:
                y_tgt = np.asarray(_sim_ou_ensemble(jnp.asarray(eta0), ou_e[:16]), dtype=np.float64).mean(axis=0) + rng.normal(0.0, SIGMA_V_MV / 4.0, size=20)

            # Known single-realization recovery (uses ou_b[0])
            y_k = np.asarray(_sim_ou_ensemble(jnp.asarray(eta0), ou_b[:1]), dtype=np.float64)[0] + rng.normal(0.0, SIGMA_V_MV, size=20)
            res_k = minimize(
                lambda e: float(np.sum((np.asarray(_sim_ou_ensemble(jnp.asarray(e), ou_b[:1]))[0] - y_k) ** 2)),
                init_eta,
                method="Powell",
                bounds=BOUNDS_ADEX_6,
                options={"maxfev": 140, "ftol": 1e-4},
            )
            errs_known.append(float(np.mean(np.abs(np.exp(res_k.x) - THETA_TRUE) / THETA_TRUE * 100.0)))

            # Unobserved process noise using CRN (ou_b[:16])
            def _obj_crn(e):
                m = np.mean(np.asarray(_sim_ou_ensemble(jnp.asarray(e), ou_b[:16])), axis=0)
                diff = m - y_tgt
                return float(diff @ inv_s @ diff)

            res_u = minimize(_obj_crn, init_eta, method="Powell", bounds=BOUNDS_ADEX_6, options={"maxfev": 120, "ftol": 1e-4})
            errs_unobs_crn.append(float(np.mean(np.abs(np.exp(res_u.x) - THETA_TRUE) / THETA_TRUE * 100.0)))
            # Independent-noise generalization residual at estimated optimum
            m_ev = np.mean(np.asarray(_sim_ou_ensemble(jnp.asarray(res_u.x), ou_e)), axis=0)
            errs_unobs_indep.append(float(np.sqrt(np.mean((m_ev - mu_true_eval) ** 2))))

        part_6a[f"sigma_{int(sig)}pA"] = {
            "R_realizations": r_ens,
            "m_features": 20,
            "known_injected_ou_fisher": known_info,
            "unobserved_ou_shrunk_cov_fisher": unobs_shrunk,
            "unobserved_ou_diag_cov_fisher": unobs_diag,
            "recovery_8seed": {
                "known_mean_rel_err_pct": float(np.mean(errs_known)),
                "unobs_crn_mean_rel_err_pct": float(np.mean(errs_unobs_crn)),
                "unobs_indep_feature_rmse": float(np.mean(errs_unobs_indep)),
            },
        }

    # --- 6B: Population heterogeneity (N=32 cells, CV on gL, C, b) ---
    het_idx = np.array([0, 1, 3], dtype=np.int32)
    rng_pop = np.random.default_rng(9875)
    z_pop = rng_pop.standard_normal((32, 3))
    # Minimal K=8 quasi-Monte-Carlo/symmetric antithetic stencil
    qmc_z = np.array([
        [1, 1, 1], [1, 1, -1], [1, -1, 1], [1, -1, -1],
        [-1, 1, 1], [-1, 1, -1], [-1, -1, 1], [-1, -1, -1],
    ], dtype=np.float64) * 1.0  # unit variance along each axis

    @jax.jit
    def _sim_pop_feats(eta_mat: jax.Array):
        def _one(e):
            v, _, spk, d = simulate_adex_exp(jnp.exp(e), i_base_j, dt_ms=DT_MS)
            return _compact_features_single(v, spk, d)

        return jax.vmap(_one)(eta_mat)

    def _build_eta_mat(eta_m: np.ndarray, cv: float, z_arr: np.ndarray) -> np.ndarray:
        em = np.repeat(eta_m[None, :], z_arr.shape[0], axis=0)
        sig_log = float(np.sqrt(np.log1p(cv * cv)))
        em[:, het_idx] += sig_log * z_arr
        return em

    def _taylor_mean_pred(eta_m: np.ndarray, cv: float) -> np.ndarray:
        base = np.asarray(_sim_pop_feats(jnp.asarray(eta_m[None, :])))[0]
        if cv <= 0.0:
            return base
        sig_log = float(np.sqrt(np.log1p(cv * cv)))
        eps = 0.02
        corr = np.zeros_like(base)
        for j in het_idx:
            ep, em = eta_m.copy(), eta_m.copy()
            ep[j] += eps
            em[j] -= eps
            fp = np.asarray(_sim_pop_feats(jnp.asarray(ep[None, :])))[0]
            fm = np.asarray(_sim_pop_feats(jnp.asarray(em[None, :])))[0]
            d2 = (fp - 2.0 * base + fm) / (eps * eps)
            corr += 0.5 * (sig_log ** 2) * d2
        return base + corr

    part_6b = {}
    for cv in (0.0, 0.05, 0.15, 0.25):
        pop_f = np.asarray(_sim_pop_feats(jnp.asarray(_build_eta_mat(eta0, cv, z_pop))), dtype=np.float64)
        mu_pop = np.mean(pop_f, axis=0)
        var_pop = np.var(pop_f, axis=0)

        mu_hom = np.asarray(_sim_pop_feats(jnp.asarray(eta0[None, :])))[0]
        mu_tay = _taylor_mean_pred(eta0, cv)
        qmc_f = np.asarray(_sim_pop_feats(jnp.asarray(_build_eta_mat(eta0, cv, qmc_z))), dtype=np.float64)
        mu_qmc = np.mean(qmc_f, axis=0)
        var_qmc = np.var(qmc_f, axis=0)

        # 7-parameter (eta0, cv) Jacobian check under Mean_Only vs Mean_Plus_Var
        j7_mean = np.zeros((20, 7), dtype=np.float64)
        j7_var = np.zeros((20, 7), dtype=np.float64)
        eps_e = 0.02
        cv_eff = max(cv, 0.02)
        for j in range(6):
            ep, em = eta0.copy(), eta0.copy()
            ep[j] += eps_e
            em[j] -= eps_e
            fp = np.asarray(_sim_pop_feats(jnp.asarray(_build_eta_mat(ep, cv_eff, qmc_z))))
            fm = np.asarray(_sim_pop_feats(jnp.asarray(_build_eta_mat(em, cv_eff, qmc_z))))
            j7_mean[:, j] = (np.mean(fp, axis=0) - np.mean(fm, axis=0)) / (2.0 * eps_e)
            j7_var[:, j] = (np.var(fp, axis=0) - np.var(fm, axis=0)) / (2.0 * eps_e)
        dcv = 0.01
        fp_c = np.asarray(_sim_pop_feats(jnp.asarray(_build_eta_mat(eta0, cv_eff + dcv, qmc_z))))
        fm_c = np.asarray(_sim_pop_feats(jnp.asarray(_build_eta_mat(eta0, max(0.0, cv_eff - dcv), qmc_z))))
        denom_c = (cv_eff + dcv) - max(0.0, cv_eff - dcv)
        j7_mean[:, 6] = (np.mean(fp_c, axis=0) - np.mean(fm_c, axis=0)) / denom_c
        j7_var[:, 6] = (np.var(fp_c, axis=0) - np.var(fm_c, axis=0)) / denom_c

        sv_mean = np.linalg.svd(j7_mean, compute_uv=False)
        sv_both = np.linalg.svd(np.concatenate([j7_mean, j7_var / np.maximum(np.std(var_pop), 1.0)], axis=0), compute_uv=False)

        part_6b[f"CV_{cv:.2f}"] = {
            "homogeneous_mean_rmse": float(np.sqrt(np.mean((mu_hom - mu_pop) ** 2))),
            "taylor2_mean_rmse": float(np.sqrt(np.mean((mu_tay - mu_pop) ** 2))),
            "qmc8_mean_rmse": float(np.sqrt(np.mean((mu_qmc - mu_pop) ** 2))),
            "qmc8_var_rmse": float(np.sqrt(np.mean((var_qmc - var_pop) ** 2))),
            "obs_mean_only_7param_rank": int(np.sum(sv_mean > 1e-6 * max(float(sv_mean[0]), 1.0))),
            "obs_mean_only_cv_sval": float(sv_mean[-1]),
            "obs_mean_plus_var_7param_rank": int(np.sum(sv_both > 1e-6 * max(float(sv_both[0]), 1.0))),
            "obs_mean_plus_var_cv_sval": float(sv_both[-1]),
        }

    payload = {
        "schema_version": "jaxfne_research.biophys_block6_stochastic_heterogeneous.v1",
        "programme": "SCI-BIOPHYS-IDENT-OED-2",
        "jaxfne_sha": git_head(JAXFNE_ROOT),
        "research_sha": git_head(REPO_ROOT),
        "jaxfne_file": str(jaxfne.__file__),
        "recovery_seeds": rec_seeds,
        "elapsed_s": float(time.time() - t0),
        "part_6a_three_way_stochastic": part_6a,
        "part_6b_heterogeneity_identifiability": part_6b,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"WROTE {OUT_PATH} in {payload['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
