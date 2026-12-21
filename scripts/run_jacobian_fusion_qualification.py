#!/usr/bin/env python3
"""Block C: Qualification suite for Jacobian-Fusion Gauss-Newton (downstream only).

Controls:
  - F1: Exact J_ad on noise-free quadratic -> verifies K -> 0 and matches Surrogate-GN.
  - F2: Planted surrogate bias J_ad = J_true + E + noise -> verifies shrinkage curve MSE.
  - F3: Randomly rotated ill-conditioned nonlinear least squares (kappa=10^3) ->
        JF-GN vs Surrogate-GN vs DF-GN vs AdamW vs L-BFGS vs sep-CMA-ES.
  - F-AL: Boundary-active nonlinear constraint h(theta*)=0, grad L(theta*)!=0 ->
          Rockafellar AL vs legacy ASPB hinge vs Projected-AdamW vs AdamW.
  - Real AdEx Equal-Total-Cost Benchmark (dev seeds [9101..9104], eval seeds [9201..9208]):
        JF-GN vs Surrogate-GN vs DF-GN vs AdamW-on-S vs L-BFGS-on-S vs CMA-ES.

Never touches held seeds [8301..8312].
Outputs: results/agsdr/jacobian_fusion_qualification_v1.json
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax
from scipy.optimize import minimize

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from jomission.jacobian_fusion_gn import (
    compute_fusion_gain,
    rockafellar_al_value_and_grad,
    solve_lm_trust_region_step,
)
from scripts import run_agsdr_f0_adex_gradient_audit as f0

OUT_JSON = REPO_ROOT / "results" / "agsdr" / "jacobian_fusion_qualification_v1.json"


def _simple_cma_es_step(
    eval_fn,
    x0: np.ndarray,
    *,
    sigma0: float,
    max_evals: int,
    seed: int,
) -> tuple[np.ndarray, float, int]:
    """Minimal pure-NumPy diagonal (sep-)CMA-ES / elitist ES baseline with matched eval budget."""
    rng = np.random.default_rng(seed)
    d = x0.size
    lam = max(8, 4 + int(3 * math.log(d + 1)))
    mu = lam // 2
    mean = x0.astype(np.float64).copy()
    sigma = float(sigma0)
    diag_c = np.ones(d, dtype=np.float64)
    w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    w /= np.sum(w)
    best_x = mean.copy()
    best_f = float(eval_fn(best_x))
    n_evals = 1
    while n_evals + lam <= max_evals:
        z = rng.normal(size=(lam, d))
        xs = mean[None, :] + sigma * (z * np.sqrt(diag_c)[None, :])
        fs = np.array([float(eval_fn(x)) for x in xs], dtype=np.float64)
        n_evals += lam
        order = np.argsort(fs)
        if fs[order[0]] < best_f:
            best_f = float(fs[order[0]])
            best_x = xs[order[0]].copy()
        sel_z = z[order[:mu]]
        sel_x = xs[order[:mu]]
        new_mean = w @ sel_x
        # Simple step-size & diagonal variance adaptation
        step_norm = np.linalg.norm((new_mean - mean) / np.maximum(np.sqrt(diag_c), 1e-12)) / max(sigma, 1e-12)
        diag_c = 0.8 * diag_c + 0.2 * np.sum(w[:, None] * ((sel_x - mean[None, :]) / max(sigma, 1e-12)) ** 2, axis=0)
        diag_c = np.clip(diag_c, 1e-4, 1e4)
        sigma = float(np.clip(sigma * math.exp(0.15 * (step_norm / math.sqrt(d) - 0.8)), 1e-4, 2.0))
        mean = new_mean
    return best_x, best_f, n_evals


def _run_f1_exact_ad() -> dict[str, Any]:
    """F1: Noise-free linear residual with exact J_ad -> K must vanish and match Surrogate-GN."""
    rng = np.random.default_rng(9101)
    m, d = 6, 6
    A = rng.normal(size=(m, d))
    b = rng.normal(size=(m,))
    th0 = np.ones(d) * 1.5
    th_jf, th_gn = th0.copy(), th0.copy()
    k_hist = []
    for _ in range(5):
        r = A @ th_jf - b
        J_ad = A
        J_zo = A
        var_eta = np.zeros_like(A)
        K, J_hat = compute_fusion_gain(J_zo, var_eta, J_ad, mode="adaptive")
        k_hist.append(float(np.mean(K)))
        d_jf, _ = solve_lm_trust_region_step(J_hat, r, mu_lm=1e-6, max_step_norm=10.0)
        d_gn, _ = solve_lm_trust_region_step(A, A @ th_gn - b, mu_lm=1e-6, max_step_norm=10.0)
        th_jf = th_jf + d_jf
        th_gn = th_gn + d_gn
    diff = float(np.max(np.abs(th_jf - th_gn)))
    final_loss = float(0.5 * np.sum((A @ th_jf - b) ** 2))
    return {
        "max_K": float(max(k_hist)),
        "max_iterate_diff_vs_surrogate_gn": diff,
        "final_loss": final_loss,
        "pass": bool(max(k_hist) < 1e-8 and diff < 1e-10 and final_loss < 1e-12),
    }


def _run_f2_shrinkage_curve() -> dict[str, Any]:
    """F2: Planted surrogate bias J_ad = J_true + E + noise -> adaptive fusion beats both extremes."""
    rng = np.random.default_rng(9102)
    m, d = 8, 6
    J_true = rng.normal(size=(m, d))
    rows = []
    for bias_std in (0.0, 0.05, 0.2, 1.0):
        mse_ad, mse_zo, mse_jf, mean_k = [], [], [], []
        noise_std = 0.20
        for _ in range(100):
            E = rng.normal(0.0, bias_std, size=(m, d))
            J_ad = J_true + E
            eta = rng.normal(0.0, noise_std, size=(m, d))
            J_zo = J_true + eta
            var_eta = np.full((m, d), noise_std ** 2)
            K, J_hat = compute_fusion_gain(J_zo, var_eta, J_ad, mode="adaptive", row_wise=True)
            mse_ad.append(float(np.mean((J_ad - J_true) ** 2)))
            mse_zo.append(float(np.mean((J_zo - J_true) ** 2)))
            mse_jf.append(float(np.mean((J_hat - J_true) ** 2)))
            mean_k.append(float(np.mean(K)))
        rows.append({
            "bias_std": bias_std,
            "noise_std": noise_std,
            "mean_K": float(np.mean(mean_k)),
            "mse_ad_only": float(np.mean(mse_ad)),
            "mse_zo_only": float(np.mean(mse_zo)),
            "mse_jf_adaptive": float(np.mean(mse_jf)),
        })
    return {"curve": rows}


def _run_f3_rotated_ill_conditioned() -> dict[str, Any]:
    """F3: Randomly rotated ill-conditioned least squares (kappa=10^3) with biased surrogate."""
    d = 8
    results: dict[str, list[float]] = {k: [] for k in ("JF-GN", "Surrogate-GN", "DF-GN", "AdamW", "L-BFGS", "sep-CMA-ES")}
    for seed in range(9101, 9109):
        rng = np.random.default_rng(seed)
        Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
        eigs = np.geomspace(1.0, math.sqrt(1000.0), d)  # J^T J has kappa = 10^3
        A = Q @ np.diag(eigs) @ Q.T
        th_star = rng.uniform(-0.5, 0.5, size=d)
        th0 = th_star + rng.normal(0.0, 0.8, size=d)
        # Mildly biased surrogate Jacobian (e.g., 30% structural mismatch)
        bias_mat = rng.normal(0.0, 0.30, size=(d, d)) * np.mean(eigs)
        noise_std = 0.05

        def _loss_clean(th):
            r = A @ (th - th_star)
            return float(0.5 * np.sum(r * r))

        # 1. GN variants (20 steps, M=4 CRN seeds)
        for mode, label in (("adaptive", "JF-GN"), ("surrogate_only", "Surrogate-GN"), ("df_only", "DF-GN")):
            th = th0.copy()
            mu_lm = 1e-2
            max_step = 1.0
            for t in range(20):
                r0 = A @ (th - th_star)
                J_ad = A + bias_mat
                # 4 CRN noise draws on FD Jacobian
                eta = rng.normal(0.0, noise_std, size=(4, d, d))
                J_all = A[None, :, :] + eta
                J_zo_m = np.mean(J_all, axis=0)
                J_zo_v = np.var(J_all, axis=0, ddof=1) / 4.0
                _, J_hat = compute_fusion_gain(J_zo_m, J_zo_v, J_ad, mode=mode)
                delta, pred = solve_lm_trust_region_step(J_hat, r0, mu_lm=mu_lm, max_step_norm=max_step)
                l_cur = 0.5 * float(np.sum(r0 * r0))
                l_new = _loss_clean(th + delta)
                if l_new < l_cur:
                    th = th + delta
                    mu_lm = max(1e-6, mu_lm * 0.4)
                else:
                    mu_lm = min(1e4, mu_lm * 4.0)
            results[label].append(_loss_clean(th))

        # 2. AdamW on biased surrogate (200 steps)
        opt = optax.adamw(0.05, weight_decay=0.0)
        th_j = jnp.asarray(th0, dtype=jnp.float64)
        st = opt.init(th_j)
        A_j = jnp.asarray(A, dtype=jnp.float64)
        J_ad_j = jnp.asarray(A + bias_mat, dtype=jnp.float64)
        ts_j = jnp.asarray(th_star, dtype=jnp.float64)
        for _ in range(200):
            g = J_ad_j.T @ (A_j @ (th_j - ts_j))
            u, st = opt.update(g, st, th_j)
            th_j = optax.apply_updates(th_j, u)
        results["AdamW"].append(_loss_clean(np.asarray(th_j)))

        # 3. L-BFGS on biased surrogate (maxiter=200)
        res_lb = minimize(
            lambda x: _loss_clean(x),
            th0,
            jac=lambda x: (A + bias_mat).T @ (A @ (x - th_star)),
            method="L-BFGS-B",
            options={"maxiter": 200},
        )
        results["L-BFGS"].append(_loss_clean(res_lb.x))

        # 4. sep-CMA-ES (budget = 20 * 2 * d * 4 = 1280 evals)
        best_x, _, _ = _simple_cma_es_step(
            lambda x: _loss_clean(x) + float(rng.normal(0.0, noise_std * 0.1)),
            th0, sigma0=0.5, max_evals=1280, seed=seed + 500,
        )
        results["sep-CMA-ES"].append(_loss_clean(best_x))

    return {k: {"mean_loss": float(np.mean(v)), "median_loss": float(np.median(v))} for k, v in results.items()}


def _run_f_al_boundary_active() -> dict[str, Any]:
    """F-AL: Boundary-active optimum h(x) = x[0]^2 + 0.5*x[1]^2 - 1 <= 0, grad L != 0."""
    target = np.array([2.5, 1.5], dtype=np.float64)
    lam = 10.0
    lr = 0.004
    out = {}
    for name in ("Rockafellar-AL", "Legacy-ASPB-Hinge", "Projected-AdamW", "AdamW-Unconstrained"):
        th = np.array([2.0, 1.2], dtype=np.float64)
        mu = np.array([0.0], dtype=np.float64)
        opt = optax.adamw(0.05) if "AdamW" in name else None
        st = opt.init(jnp.asarray(th)) if opt is not None else None
        xs = []
        for _ in range(800):
            g_sup = th - target
            h = np.array([th[0] ** 2 + 0.5 * th[1] ** 2 - 1.0])
            J_h = np.array([[2.0 * th[0], th[1]]])
            if name == "Rockafellar-AL":
                _, g_al, _ = rockafellar_al_value_and_grad(h, J_h, mu, lam)
                th = th - lr * (g_sup + g_al)
                mu = np.maximum(0.0, mu + lam * h)
            elif name == "Legacy-ASPB-Hinge":
                pos = np.maximum(0.0, h)
                g_h = J_h.T @ (lam * pos + mu * (h > 0.0).astype(float))
                th = th - lr * (g_sup + g_h)
                mu = np.maximum(0.0, mu + 1.0 * h)
            elif name == "Projected-AdamW":
                u, st = opt.update(jnp.asarray(g_sup), st, jnp.asarray(th))
                th = np.clip(np.asarray(optax.apply_updates(jnp.asarray(th), u)), -1.0, 1.0)
            else:
                u, st = opt.update(jnp.asarray(g_sup), st, jnp.asarray(th))
                th = np.asarray(optax.apply_updates(jnp.asarray(th), u))
            xs.append(th.copy())
        tail = np.asarray(xs[-150:])
        h_fin = float(th[0] ** 2 + 0.5 * th[1] ** 2 - 1.0)
        # True KKT residual: g_sup + mu * J_h = 0, h <= 0
        g_kkt = th - target + float(mu[0]) * np.array([2.0 * th[0], th[1]])
        out[name] = {
            "final_viol": max(0.0, h_fin),
            "final_loss": float(0.5 * np.sum((th - target) ** 2)),
            "tail_ptp_chatter": float(np.max(np.ptp(tail, axis=0))),
            "final_kkt_norm": float(np.linalg.norm(g_kkt)) if "AL" in name or "Hinge" in name else None,
        }
    return out


def _run_adex_equal_cost_benchmark() -> dict[str, Any]:
    """Equal-total-wall-clock benchmark on real recurrent E-I AdEx network (jaxfne==0.5.17)."""
    net = f0._build_base_connectivity(f0.TRUTH_SEED)
    d = len(f0.PARAM_NAMES)
    theta_star = jnp.array([0.35, -0.30, 0.25, -0.25, 0.18, -0.15], dtype=jnp.float32)
    truth_noises = jnp.stack([f0._make_noise_array(f0.TRUTH_SEED + 100 + k) for k in range(8)], axis=0)
    scales = jnp.asarray(f0.OBS_SCALES, dtype=jnp.float32)

    @jax.jit
    def _obs_hard(th, ns):
        s, v = f0._simulate_ei_adex(th, ns, net, surrogate_beta=None)
        return f0._observables_from_trace(s, v, soft_rate=False)

    obs_target = jnp.mean(jax.vmap(lambda ns: _obs_hard(theta_star, ns))(truth_noises), axis=0)

    def _res_hard(th, ns):
        return (_obs_hard(th, ns) - obs_target) / scales

    def _loss_hard(th, ns):
        r = _res_hard(th, ns)
        return 0.5 * jnp.sum(r * r)

    def _res_ste(th, ns):
        s, v = f0._simulate_ei_adex(th, ns, net, surrogate_beta=0.5)
        return (f0._observables_from_trace(s, v, soft_rate=False) - obs_target) / scales

    def _loss_ste(th, ns):
        r = _res_ste(th, ns)
        return 0.5 * jnp.sum(r * r)

    vg_ste = jax.jit(jax.value_and_grad(_loss_ste))
    jf_ste = jax.jit(jax.jacfwd(_res_ste))
    eval_noises = jnp.stack([f0._make_noise_array(s) for s in f0.EVAL_SEEDS], axis=0)
    eval_loss_jit = jax.jit(lambda th: jnp.mean(jax.vmap(lambda ns: _loss_hard(th, ns))(eval_noises)))
    eye_d = jnp.eye(d, dtype=jnp.float32)

    @jax.jit
    def _crn_batch(th, noises, sigma=0.03):
        def _one(ns):
            r0 = _res_hard(th, ns)
            l0 = 0.5 * jnp.sum(r0 * r0)
            def _pair(ei):
                rp = _res_hard(th + sigma * ei, ns)
                rm = _res_hard(th - sigma * ei, ns)
                return (rp - rm) / (2.0 * sigma)
            J_cols = jax.vmap(_pair)(eye_d)  # (d, m)
            return J_cols.T, r0, l0
        return jax.vmap(_one)(noises)

    @jax.jit
    def _crn_loss_mean(th, noises):
        return jnp.mean(jax.vmap(lambda ns: _loss_hard(th, ns))(noises))

    # Warmup all JITs before timing
    th_w = jnp.zeros((d,), dtype=jnp.float32)
    ns_w = jnp.stack([f0._make_noise_array(9101 * 100 + k) for k in range(4)], axis=0)
    _crn_batch(th_w, ns_w)[0].block_until_ready()
    _crn_loss_mean(th_w, ns_w).block_until_ready()
    vg_ste(th_w, ns_w[0])[1].block_until_ready()
    jf_ste(th_w, ns_w[0]).block_until_ready()
    eval_loss_jit(th_w).block_until_ready()

    # Equal total wall-clock budget: 2.5 seconds per seed per arm (hard wall-clock cap after JIT warmup)
    BUDGET_S = 2.5
    arms = ("JF-GN", "DF-GN", "Surrogate-GN", "AdamW-STE", "L-BFGS-STE", "sep-CMA-ES")
    per_arm: dict[str, list[dict[str, Any]]] = {a: [] for a in arms}
    init_losses = []

    for seed in f0.DEV_SEEDS:
        rng = np.random.default_rng(seed + 700)
        # Start away from theta* so optimization has genuine distance to travel
        th0_np = np.array([-0.35, 0.30, -0.25, 0.25, -0.18, 0.15], dtype=np.float32) + rng.normal(0.0, 0.05, size=d).astype(np.float32)
        th0 = jnp.asarray(th0_np, dtype=jnp.float32)
        l_init = float(eval_loss_jit(th0))
        init_losses.append(l_init)
        crn_noises = jnp.stack([f0._make_noise_array(seed * 100 + k) for k in range(4)], axis=0)
        print(f"[AdEx] Seed {seed} init_eval_loss={l_init:.4f}", flush=True)

        # 1. GN variants: JF-GN, DF-GN, Surrogate-GN
        for mode, label in (("adaptive", "JF-GN"), ("df_only", "DF-GN"), ("surrogate_only", "Surrogate-GN")):
            t0 = time.perf_counter()
            th = th0_np.astype(np.float64).copy()
            mu_lm = 0.05
            max_step = 0.25
            acc = rej = steps = 0
            k_vals = []
            while (time.perf_counter() - t0) < BUDGET_S and steps < 20:
                th_j = jnp.asarray(th, dtype=jnp.float32)
                J_all, r0_all, l0_all = _crn_batch(th_j, crn_noises, 0.03)
                J_all_np = np.asarray(J_all, dtype=np.float64)
                r0_mean = np.mean(np.asarray(r0_all, dtype=np.float64), axis=0)
                l_cur = float(np.mean(np.asarray(l0_all, dtype=np.float64)))
                J_zo_m = np.mean(J_all_np, axis=0)
                J_zo_v = np.var(J_all_np, axis=0, ddof=1) / 4.0
                if mode == "df_only":
                    K = np.ones_like(J_zo_m)
                    J_hat = J_zo_m
                else:
                    J_ad = np.asarray(jf_ste(th_j, crn_noises[0]), dtype=np.float64)
                    K, J_hat = compute_fusion_gain(J_zo_m, J_zo_v, J_ad, mode=mode)
                k_vals.append(float(np.mean(K)))
                delta, _ = solve_lm_trust_region_step(J_hat, r0_mean, mu_lm=mu_lm, max_step_norm=max_step)
                th_cand = np.clip(th + delta, -1.2, 1.2)
                l_new = float(_crn_loss_mean(jnp.asarray(th_cand, dtype=jnp.float32), crn_noises))
                if math.isfinite(l_new) and l_new < l_cur:
                    th = th_cand
                    mu_lm = max(1e-4, mu_lm * 0.5)
                    max_step = min(0.4, max_step * 1.2)
                    acc += 1
                else:
                    mu_lm = min(1e3, mu_lm * 3.0)
                    max_step = max(0.03, max_step * 0.5)
                    rej += 1
                steps += 1
            ev_loss = float(eval_loss_jit(jnp.asarray(th, dtype=jnp.float32)))
            per_arm[label].append({
                "seed": seed, "eval_loss": ev_loss, "steps": steps, "acc": acc, "rej": rej,
                "mean_K": float(np.mean(k_vals)) if k_vals else None,
                "elapsed_s": float(time.perf_counter() - t0),
            })

        # 2. AdamW on S-STE
        t0 = time.perf_counter()
        opt = optax.adamw(learning_rate=0.04, weight_decay=0.0)
        th_j = th0
        st = opt.init(th_j)
        best_th = th_j
        best_crn = float(_crn_loss_mean(th_j, crn_noises))
        steps = 0
        while (time.perf_counter() - t0) < BUDGET_S:
            _, g = vg_ste(th_j, crn_noises[0])
            u, st = opt.update(g, st, th_j)
            th_j = jnp.clip(optax.apply_updates(th_j, u), -1.2, 1.2)
            lc = float(_crn_loss_mean(th_j, crn_noises))
            if math.isfinite(lc) and lc < best_crn:
                best_crn = lc
                best_th = th_j
            steps += 1
        per_arm["AdamW-STE"].append({
            "seed": seed, "eval_loss": float(eval_loss_jit(best_th)),
            "final_eval_loss": float(eval_loss_jit(th_j)),
            "steps": steps, "elapsed_s": float(time.perf_counter() - t0),
        })

        # 3. L-BFGS on S-STE (bounded by wall clock)
        t0 = time.perf_counter()
        best_th_lb = th0_np.copy()
        best_crn_lb = float(_crn_loss_mean(th0, crn_noises))
        lb_evals = [0]
        def _lb_obj(x):
            if (time.perf_counter() - t0) >= BUDGET_S:
                raise StopIteration
            lb_evals[0] += 1
            xj = jnp.asarray(np.clip(x, -1.2, 1.2), dtype=jnp.float32)
            l_s, g_s = vg_ste(xj, crn_noises[0])
            lc = float(_crn_loss_mean(xj, crn_noises))
            nonlocal best_crn_lb, best_th_lb
            if math.isfinite(lc) and lc < best_crn_lb:
                best_crn_lb = lc
                best_th_lb = np.asarray(xj).copy()
            return float(l_s), np.asarray(g_s, dtype=np.float64)
        try:
            minimize(_lb_obj, th0_np.astype(np.float64), jac=True, method="L-BFGS-B", bounds=[(-1.2, 1.2)] * d, options={"maxiter": 50})
        except StopIteration:
            pass
        per_arm["L-BFGS-STE"].append({
            "seed": seed, "eval_loss": float(eval_loss_jit(jnp.asarray(best_th_lb, dtype=jnp.float32))),
            "steps": lb_evals[0], "elapsed_s": float(time.perf_counter() - t0),
        })

        # 4. sep-CMA-ES on CRN loss (bounded by wall clock)
        t0 = time.perf_counter()
        cma_evals = [0]
        def _cma_fn(x):
            if (time.perf_counter() - t0) >= BUDGET_S:
                raise StopIteration
            cma_evals[0] += 1
            return float(_crn_loss_mean(jnp.asarray(np.clip(x, -1.2, 1.2), dtype=jnp.float32), crn_noises))
        best_cma = th0_np.astype(np.float64).copy()
        try:
            best_cma, _, _ = _simple_cma_es_step(_cma_fn, best_cma, sigma0=0.25, max_evals=500, seed=seed + 900)
        except StopIteration:
            pass
        per_arm["sep-CMA-ES"].append({
            "seed": seed, "eval_loss": float(eval_loss_jit(jnp.asarray(np.clip(best_cma, -1.2, 1.2), dtype=jnp.float32))),
            "steps": cma_evals[0], "elapsed_s": float(time.perf_counter() - t0),
        })

    agg = {}
    for a, rows in per_arm.items():
        vals = [r["eval_loss"] for r in rows]
        agg[a] = {
            "mean_eval_loss": float(np.mean(vals)),
            "sd_eval_loss": float(np.std(vals, ddof=1)),
            "per_seed_eval_loss": vals,
            "mean_steps": float(np.mean([r["steps"] for r in rows])),
            "mean_K": float(np.mean([r["mean_K"] for r in rows if r.get("mean_K") is not None])) if a in ("JF-GN", "DF-GN", "Surrogate-GN") else None,
        }
    return {
        "budget_s_per_seed": BUDGET_S,
        "init_eval_loss_mean": float(np.mean(init_losses)),
        "arms": agg,
        "raw_per_arm": per_arm,
    }


def main() -> None:
    t0 = time.perf_counter()
    report = {
        "schema_version": "jacobian_fusion_qualification_v1",
        "held_seeds_untouched": True,
        "F1_exact_ad": _run_f1_exact_ad(),
        "F2_shrinkage_curve": _run_f2_shrinkage_curve(),
        "F3_rotated_ill_conditioned": _run_f3_rotated_ill_conditioned(),
        "F_AL_boundary_active": _run_f_al_boundary_active(),
        "AdEx_equal_cost_benchmark": _run_adex_equal_cost_benchmark(),
        "elapsed_s": float(time.perf_counter() - t0),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "out": str(OUT_JSON),
        "F1": report["F1_exact_ad"],
        "F2": report["F2_shrinkage_curve"]["curve"],
        "F3": report["F3_rotated_ill_conditioned"],
        "F_AL": report["F_AL_boundary_active"],
        "AdEx_init": report["AdEx_equal_cost_benchmark"]["init_eval_loss_mean"],
        "AdEx_arms": {k: {"mean": v["mean_eval_loss"], "sd": v["sd_eval_loss"], "steps": v["mean_steps"], "K": v["mean_K"]} for k, v in report["AdEx_equal_cost_benchmark"]["arms"].items()},
        "elapsed_s": report["elapsed_s"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
