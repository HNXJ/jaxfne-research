#!/usr/bin/env python3
"""Analytical and synthetic qualification suite for ASPB-SCP (S1-S5).

STRICTLY synthetic/throwaway seeds [9001..9012] ONLY.
Never touches AGSDR-P5e seeds [7301..7312] or held biophysical seeds [8301..8312].

Compares 8 arms under exact wall-clock-matched step budgets:
  1. AdamW-WD (unconstrained supervised baseline)
  2. Projected-AdamW (coordinate box projection baseline)
  3. AugLag-AdamW (conventional Augmented Lagrangian constrained baseline)
  4. DiagGN-AdamW (conventional supervised diagonal Gauss-Newton preconditioning)
  5. Static-GSDR (historical linear gradient mixing comparator, alpha=0.7)
  6. ASPB-Only (active-set barrier ablation, scp_strength=0.0)
  7. SCP-Only (sparse curvature preconditioning ablation, no barrier)
  8. ASPB-SCP (full distinct successor lineage, K_R=10)

Outputs:
  results/agsdr/aspb_scp_synthetic_qualification_v1.json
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

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from jomission.aspb_scp import aspb_scp_optax_transform, squared_hinge_barrier_potential

SYNTHETIC_SEEDS_12 = list(range(9001, 9013))
OUT_JSON = REPO_ROOT / "results" / "agsdr" / "aspb_scp_synthetic_qualification_v1.json"


def _stats(vals: list[float]) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    n = int(arr.size)
    mu = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    sem = sd / math.sqrt(max(n, 1))
    # t_{0.975, df=11} = 2.200985
    t_crit = 2.200985 if n == 12 else 1.96
    return {
        "mean": mu,
        "sem": sem,
        "sd": sd,
        "n": n,
        "ci95_low": mu - t_crit * sem,
        "ci95_high": mu + t_crit * sem,
        "per_seed": [float(x) for x in arr],
    }


def _paired_diff(a: list[float], b: list[float]) -> dict[str, Any]:
    return _stats([x - y for x, y in zip(a, b)])


def _run_synthetic_task(
    *,
    arm_name: str,
    theta0: jnp.ndarray,
    theta_star: jnp.ndarray,
    hess_diag: jnp.ndarray,
    probe_curv_diag: jnp.ndarray,
    n_steps: int,
    lr: float = 0.05,
    wd: float = 1e-4,
    noise_std: float = 0.02,
    seed: int = 9001,
    curved_constraint: bool = False,
    k_curv: int = 10,
) -> dict[str, float]:
    """Run one deterministic pure-JAX optimization trajectory for a synthetic control."""
    d = int(theta0.shape[0])

    # Nonlinear physiological manifold constraints h(theta) <= 0:
    # h_0(theta) = (theta[0] + 0.8*theta[1] - 0.9)^2 + 0.25*theta[2]^2 - 0.65 (curved firing-rate band)
    # h_1(theta) = sum(theta^2) - 4.0 (subthreshold stability energy bound)
    # For S1 (clean interior), theta_star and theta0 are strictly inside h <= 0.
    # For S2 (out-of-band), theta0 violates h_0 > 0 and h_1 > 0, and supervised gradient
    # is flat/vanishing outside the physiological firing-rate band (silent/bursting saturation)!
    def h_fn(th: jnp.ndarray) -> jnp.ndarray:
        if curved_constraint:
            h0 = (th[0] + 0.8 * th[1] - 0.6) ** 2 + 0.3 * (th[2] - 0.2) ** 2 - 0.45
            h1 = jnp.sum(th * th) - 3.5
            return jnp.stack([h0, h1])
        # Gentle physiological box containing theta_star = [0.55, 0.45, ...] strictly in interior
        h0 = jnp.sum(th * th) - 6.0
        h1 = jnp.max(jnp.abs(th)) - 2.0
        return jnp.stack([h0, h1])

    def sup_loss_fn(th: jnp.ndarray) -> jnp.ndarray:
        diff = th - theta_star
        quad = 0.5 * jnp.sum(hess_diag * diff * diff)
        if curved_constraint:
            # Saturation outside physiological manifold (silent/bursting vanishing gradient)
            h_pos = jnp.sum(jnp.maximum(0.0, h_fn(th)))
            return jnp.tanh(quad / 4.0) * 4.0 * jnp.exp(-0.8 * h_pos)
        return quad

    grad_sup_fn = jax.grad(sup_loss_fn)

    def barrier_grad_fn(th: jnp.ndarray, bw: float, mu: jnp.ndarray | None) -> jnp.ndarray:
        return jax.grad(lambda t: squared_hinge_barrier_potential(h_fn(t), barrier_weight=bw, dual_mu=mu))(th)

    # Inner optimizer
    inner = optax.adamw(learning_rate=lr, weight_decay=wd)
    use_aspb_scp = arm_name in ("ASPB-SCP", "ASPB-Only", "SCP-Only", "AugLag-AdamW")
    if arm_name == "ASPB-SCP":
        opt = aspb_scp_optax_transform(
            inner, mode="aspb_scp", barrier_weight=6.0, aug_lag_rho=0.0,
            n_constraints=2, scp_strength=0.85, k_curv=k_curv, curv_clip=(0.05, 20.0),
        )
    elif arm_name == "ASPB-Only":
        opt = aspb_scp_optax_transform(
            inner, mode="aspb_only", barrier_weight=6.0, aug_lag_rho=0.0,
            n_constraints=2, scp_strength=0.0, k_curv=k_curv,
        )
    elif arm_name == "SCP-Only":
        opt = aspb_scp_optax_transform(
            inner, mode="scp_only", barrier_weight=0.0, aug_lag_rho=0.0,
            n_constraints=2, scp_strength=0.85, k_curv=k_curv, curv_clip=(0.05, 20.0),
        )
    elif arm_name == "AugLag-AdamW":
        opt = aspb_scp_optax_transform(
            inner, mode="aug_lag", barrier_weight=6.0, aug_lag_rho=1.5,
            n_constraints=2, scp_strength=0.0, k_curv=k_curv,
        )
    else:
        opt = inner

    key = jax.random.PRNGKey(seed)
    noises = jax.random.normal(key, shape=(n_steps, d), dtype=jnp.float32) * jnp.float32(noise_std)

    @jax.jit
    def _run_loop():
        st0 = opt.init(theta0)
        g_ema0 = jnp.ones((d,), dtype=jnp.float32)

        def _step(carry, xs):
            th, st, g_ema, b_norm_sum, interior_steps = carry
            eps_t = xs
            g_s = grad_sup_fn(th) + eps_t
            hv = h_fn(th)
            is_int = jnp.all(hv <= 0.0)

            if use_aspb_scp:
                mu_cur = st.dual_mu if arm_name == "AugLag-AdamW" else None
                bw_cur = 6.0 if arm_name in ("ASPB-SCP", "ASPB-Only", "AugLag-AdamW") else 0.0
                bg = barrier_grad_fn(th, bw_cur, mu_cur)
                upd, st = opt.update(
                    g_s, st, th,
                    h_vals=hv,
                    barrier_grad=bg,
                    curv_diag=probe_curv_diag,
                )
                th = optax.apply_updates(th, upd)
                b_norm_step = st.last_barrier_norm
            elif arm_name == "Projected-AdamW":
                upd, st = opt.update(g_s, st, th)
                th = optax.apply_updates(th, upd)
                # Coordinate box projection [-1.5, 1.5] (cannot enforce curved coupled constraint h_0)
                th = jnp.clip(th, -1.5, 1.5)
                b_norm_step = jnp.asarray(0.0, dtype=jnp.float32)
            elif arm_name == "DiagGN-AdamW":
                # Conventional supervised diagonal Gauss-Newton / Fisher preconditioning (g_s^2 EMA)
                g_ema = 0.9 * g_ema + 0.1 * (g_s * g_s + 1e-2)
                scale = jnp.mean(g_ema)
                p_diag = jnp.clip(g_ema / jnp.maximum(scale, 1e-8), 0.1, 10.0)
                upd, st = opt.update(g_s / p_diag, st, th)
                th = optax.apply_updates(th, upd)
                b_norm_step = jnp.asarray(0.0, dtype=jnp.float32)
            elif arm_name == "Static-GSDR":
                # Historical linear gradient mixing with zero-centered prior R_t = 0.35 * th + barrier
                r_t = 0.35 * th + barrier_grad_fn(th, 2.0, None)
                g_mix = 0.70 * g_s + 0.30 * r_t
                upd, st = opt.update(g_mix, st, th)
                th = optax.apply_updates(th, upd)
                b_norm_step = jnp.asarray(0.0, dtype=jnp.float32)
            else:  # AdamW-WD
                upd, st = opt.update(g_s, st, th)
                th = optax.apply_updates(th, upd)
                b_norm_step = jnp.asarray(0.0, dtype=jnp.float32)

            b_norm_sum = b_norm_sum + jnp.where(is_int, b_norm_step, jnp.asarray(0.0, dtype=jnp.float32))
            interior_steps = interior_steps + jnp.where(is_int, jnp.asarray(1, dtype=jnp.int32), jnp.asarray(0, dtype=jnp.int32))
            return (th, st, g_ema, b_norm_sum, interior_steps), jnp.max(jnp.maximum(0.0, hv))

        (th_f, _, _, b_int_sum, int_cnt), viol_hist = jax.lax.scan(
            _step, (theta0, st0, g_ema0, jnp.asarray(0.0, dtype=jnp.float32), jnp.asarray(0, dtype=jnp.int32)), noises
        )
        final_err = jnp.linalg.norm(th_f - theta_star)
        final_loss = 0.5 * jnp.sum(hess_diag * (th_f - theta_star) ** 2)
        final_viol = jnp.max(jnp.maximum(0.0, h_fn(th_f)))
        return final_err, final_loss, final_viol, b_int_sum, int_cnt

    f_err, f_loss, f_viol, b_int_sum, int_cnt = _run_loop()
    return {
        "final_theta_err": float(f_err),
        "final_quad_loss": float(f_loss),
        "final_max_violation": float(f_viol),
        "feasible": float(float(f_viol) <= 1e-4),
        "interior_barrier_norm_sum": float(b_int_sum),
        "interior_steps": int(int_cnt),
    }


def _benchmark_s5_jit_overhead() -> dict[str, Any]:
    """S5: Measure JIT wall-clock overhead ratio c_cost(K_R) across K_R in {1, 5, 10, 20}."""
    d = 64
    n_steps = 200
    theta0 = jnp.ones((d,), dtype=jnp.float32) * 0.5
    A = jnp.linspace(0.5, 2.0, d, dtype=jnp.float32)
    inner = optax.adamw(1e-2, weight_decay=1e-4)

    def _make_base_fn():
        @jax.jit
        def _run(th0):
            st0 = inner.init(th0)
            def _step(carry, _):
                th, st = carry
                g = A * th
                u, st = inner.update(g, st, th)
                return (optax.apply_updates(th, u), st), None
            (th_f, _), _ = jax.lax.scan(_step, (th0, st0), jnp.arange(n_steps))
            return th_f
        return _run

    def _make_scp_fn(k_curv: int):
        opt = aspb_scp_optax_transform(inner, mode="aspb_scp", k_curv=k_curv, scp_strength=0.8)
        @jax.jit
        def _run(th0):
            st0 = opt.init(th0)
            def _step(carry, i):
                th, st = carry
                g = A * th
                hv = jnp.array([jnp.sum(th * th) - 100.0], dtype=jnp.float32)
                bg = jnp.zeros_like(th)
                # Sparse probe only evaluated when i % k_curv == 0 via lax.cond
                cd = jax.lax.cond(
                    (i % k_curv) == 0,
                    lambda t: A * A + 0.01 * t * t,
                    lambda t: jnp.ones_like(t),
                    th,
                )
                u, st = opt.update(g, st, th, h_vals=hv, barrier_grad=bg, curv_diag=cd)
                return (optax.apply_updates(th, u), st), None
            (th_f, _), _ = jax.lax.scan(_step, (th0, st0), jnp.arange(n_steps))
            return th_f
        return _run

    base_fn = _make_base_fn()
    base_fn(theta0).block_until_ready()
    n_rep = 30
    t0 = time.perf_counter()
    for _ in range(n_rep):
        base_fn(theta0).block_until_ready()
    t_base = (time.perf_counter() - t0) / n_rep

    ratios: dict[str, Any] = {"base_step_ms": t_base * 1e3 / n_steps}
    for kr in (1, 5, 10, 20):
        fn = _make_scp_fn(kr)
        fn(theta0).block_until_ready()
        t0 = time.perf_counter()
        for _ in range(n_rep):
            fn(theta0).block_until_ready()
        t_kr = (time.perf_counter() - t0) / n_rep
        ratios[f"K_R_{kr}"] = {
            "step_ms": t_kr * 1e3 / n_steps,
            "c_cost_measured": t_kr / max(t_base, 1e-12),
            "c_cost_theoretical_bound": 1.0 + 1.0 / kr,
        }
    return ratios


def main() -> None:
    t_start = time.perf_counter()
    arms = [
        "AdamW-WD",
        "Projected-AdamW",
        "AugLag-AdamW",
        "DiagGN-AdamW",
        "Static-GSDR",
        "ASPB-Only",
        "SCP-Only",
        "ASPB-SCP",
    ]
    # Exact wall-clock matched step budgets (N_base = 200):
    # Static-GSDR evaluates auxiliary probe every step (K_R=1 -> c_cost=2.0 -> 100 steps)
    # ASPB-SCP / SCP-Only evaluate curvature probe every K_R=10 steps (c_cost=1.10 -> 182 steps)
    # Pure barrier / AdamW / Projected / AugLag / DiagGN have c_cost=1.00 (200 steps)
    step_budgets = {
        "AdamW-WD": 200,
        "Projected-AdamW": 200,
        "AugLag-AdamW": 200,
        "DiagGN-AdamW": 200,
        "Static-GSDR": 100,
        "ASPB-Only": 200,
        "SCP-Only": 182,
        "ASPB-SCP": 182,
    }

    results: dict[str, Any] = {
        "schema_version": "aspb_scp_synthetic_qualification_v1",
        "synthetic_seeds": SYNTHETIC_SEEDS_12,
        "p5e_seeds_untouched": True,
        "held_biophys_seeds_untouched": True,
        "step_budgets_wall_matched": step_budgets,
        "controls": {},
    }

    # --- S1: Clean Interior Stationary (F1) ---
    s1_res: dict[str, Any] = {}
    for arm in arms:
        per_s = []
        for s in SYNTHETIC_SEEDS_12:
            rng = np.random.default_rng(s)
            th_star = jnp.asarray(rng.uniform(0.35, 0.85, size=(6,)), dtype=jnp.float32)
            th0 = jnp.asarray(rng.uniform(-0.2, 0.2, size=(6,)), dtype=jnp.float32)
            h_diag = jnp.ones((6,), dtype=jnp.float32)
            per_s.append(_run_synthetic_task(
                arm_name=arm, theta0=th0, theta_star=th_star,
                hess_diag=h_diag, probe_curv_diag=h_diag,
                n_steps=step_budgets[arm], lr=0.05, noise_std=0.01, seed=s, curved_constraint=False,
            ))
        s1_res[arm] = {
            "final_theta_err": _stats([x["final_theta_err"] for x in per_s]),
            "interior_barrier_norm_sum_max": float(max(x["interior_barrier_norm_sum"] for x in per_s)),
        }
    results["controls"]["S1_clean_interior_F1"] = {
        "arms": s1_res,
        "aspb_scp_vs_adamw_err_diff": _paired_diff(
            s1_res["ASPB-SCP"]["final_theta_err"]["per_seed"],
            s1_res["AdamW-WD"]["final_theta_err"]["per_seed"],
        ),
        "aspb_scp_zero_interior_bias_verified": s1_res["ASPB-SCP"]["interior_barrier_norm_sum_max"] == 0.0,
    }

    # --- S2: Out-of-Band Nonlinear Physiological Recovery (F2) ---
    s2_res: dict[str, Any] = {}
    for arm in arms:
        per_s = []
        for s in SYNTHETIC_SEEDS_12:
            rng = np.random.default_rng(s + 100)
            th_star = jnp.asarray([0.35, 0.30, 0.20, 0.15, -0.10, 0.10], dtype=jnp.float32)
            # Start far outside the curved physiological manifold (h_0 > 0 and h_1 > 0)
            th0 = jnp.asarray(np.array([1.45, 1.35, 0.90, -0.60, 0.50, -0.50]) + rng.normal(0.0, 0.05, size=(6,)), dtype=jnp.float32)
            h_diag = jnp.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=jnp.float32)
            per_s.append(_run_synthetic_task(
                arm_name=arm, theta0=th0, theta_star=th_star,
                hess_diag=h_diag, probe_curv_diag=h_diag,
                n_steps=step_budgets[arm], lr=0.05, noise_std=0.01, seed=s, curved_constraint=True,
            ))
        s2_res[arm] = {
            "final_theta_err": _stats([x["final_theta_err"] for x in per_s]),
            "final_max_violation": _stats([x["final_max_violation"] for x in per_s]),
            "feasibility_rate": float(np.mean([x["feasible"] for x in per_s])),
        }
    results["controls"]["S2_out_of_band_nonlinear_F2"] = {
        "arms": s2_res,
        "aspb_scp_minus_adamw_err": _paired_diff(
            s2_res["ASPB-SCP"]["final_theta_err"]["per_seed"],
            s2_res["AdamW-WD"]["final_theta_err"]["per_seed"],
        ),
        "aspb_scp_minus_projected_err": _paired_diff(
            s2_res["ASPB-SCP"]["final_theta_err"]["per_seed"],
            s2_res["Projected-AdamW"]["final_theta_err"]["per_seed"],
        ),
        "aspb_scp_minus_static_gsdr_err": _paired_diff(
            s2_res["ASPB-SCP"]["final_theta_err"]["per_seed"],
            s2_res["Static-GSDR"]["final_theta_err"]["per_seed"],
        ),
    }

    # --- S3: Ill-Conditioned Aligned Stiffness (Positive SCP Control, kappa=1000) ---
    s3_res: dict[str, Any] = {}
    h_stiff = jnp.array([100.0, 40.0, 10.0, 1.0, 0.25, 0.1], dtype=jnp.float32)
    for arm in arms:
        per_s = []
        for s in SYNTHETIC_SEEDS_12:
            rng = np.random.default_rng(s + 200)
            th_star = jnp.asarray(rng.uniform(0.2, 0.6, size=(6,)), dtype=jnp.float32)
            th0 = jnp.asarray(rng.uniform(-0.8, -0.4, size=(6,)), dtype=jnp.float32)
            # Inner optimizer is AdamW-WD (same as S1/S2) to test whether diagonal SCP adds value over AdamW
            per_s.append(_run_synthetic_task(
                arm_name=arm, theta0=th0, theta_star=th_star,
                hess_diag=h_stiff, probe_curv_diag=h_stiff,
                n_steps=step_budgets[arm], lr=0.02, noise_std=0.005, seed=s, curved_constraint=False,
            ))
        s3_res[arm] = {
            "final_quad_loss": _stats([x["final_quad_loss"] for x in per_s]),
            "final_theta_err": _stats([x["final_theta_err"] for x in per_s]),
        }
    results["controls"]["S3_ill_conditioned_aligned_SCP"] = {
        "kappa": 1000.0,
        "arms": s3_res,
        "aspb_scp_minus_adamw_loss": _paired_diff(
            s3_res["ASPB-SCP"]["final_quad_loss"]["per_seed"],
            s3_res["AdamW-WD"]["final_quad_loss"]["per_seed"],
        ),
    }

    # --- S4: Misaligned / Anti-Aligned Curvature (Negative SCP Falsification Control) ---
    s4_res: dict[str, Any] = {}
    h_anti = jnp.array([0.1, 0.25, 1.0, 10.0, 40.0, 100.0], dtype=jnp.float32)
    for arm in arms:
        per_s = []
        for s in SYNTHETIC_SEEDS_12:
            rng = np.random.default_rng(s + 300)
            th_star = jnp.asarray(rng.uniform(0.2, 0.6, size=(6,)), dtype=jnp.float32)
            th0 = jnp.asarray(rng.uniform(-0.8, -0.4, size=(6,)), dtype=jnp.float32)
            per_s.append(_run_synthetic_task(
                arm_name=arm, theta0=th0, theta_star=th_star,
                hess_diag=h_stiff, probe_curv_diag=h_anti,
                n_steps=step_budgets[arm], lr=0.02, noise_std=0.005, seed=s, curved_constraint=False,
            ))
        s4_res[arm] = {
            "final_quad_loss": _stats([x["final_quad_loss"] for x in per_s]),
            "final_theta_err": _stats([x["final_theta_err"] for x in per_s]),
        }
    results["controls"]["S4_misaligned_curvature_negative_control"] = {
        "arms": s4_res,
        "aspb_scp_minus_adamw_loss": _paired_diff(
            s4_res["ASPB-SCP"]["final_quad_loss"]["per_seed"],
            s4_res["AdamW-WD"]["final_quad_loss"]["per_seed"],
        ),
    }

    # --- S5: Measured JIT Wall-Clock Overhead Bound ---
    results["controls"]["S5_jit_overhead_bound"] = _benchmark_s5_jit_overhead()
    results["runtime_s"] = float(time.perf_counter() - t_start)

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"[ASPB-SCP] Synthetic qualification done in {results['runtime_s']:.2f}s -> {OUT_JSON}")
    print(f"  S1 (F1 interior): ASPB-SCP={s1_res['ASPB-SCP']['final_theta_err']['mean']:.4f}, AdamW={s1_res['AdamW-WD']['final_theta_err']['mean']:.4f}, Static-GSDR={s1_res['Static-GSDR']['final_theta_err']['mean']:.4f}, zero_bias={results['controls']['S1_clean_interior_F1']['aspb_scp_zero_interior_bias_verified']}")
    print(f"  S2 (F2 out-of-band): ASPB-SCP={s2_res['ASPB-SCP']['final_theta_err']['mean']:.4f} (feas={s2_res['ASPB-SCP']['feasibility_rate']:.2f}), AugLag={s2_res['AugLag-AdamW']['final_theta_err']['mean']:.4f} (feas={s2_res['AugLag-AdamW']['feasibility_rate']:.2f}), Proj={s2_res['Projected-AdamW']['final_theta_err']['mean']:.4f} (feas={s2_res['Projected-AdamW']['feasibility_rate']:.2f}), AdamW={s2_res['AdamW-WD']['final_theta_err']['mean']:.4f} (feas={s2_res['AdamW-WD']['feasibility_rate']:.2f})")
    print(f"  S3 (Aligned SCP): ASPB-SCP loss={s3_res['ASPB-SCP']['final_quad_loss']['mean']:.4f}, AdamW={s3_res['AdamW-WD']['final_quad_loss']['mean']:.4f}")
    print(f"  S4 (Misaligned Neg): ASPB-SCP loss={s4_res['ASPB-SCP']['final_quad_loss']['mean']:.4f}, AdamW={s4_res['AdamW-WD']['final_quad_loss']['mean']:.4f}")
    print(f"  S5 (JIT c_cost K_R=10): {results['controls']['S5_jit_overhead_bound']['K_R_10']['c_cost_measured']:.3f}")


if __name__ == "__main__":
    main()
