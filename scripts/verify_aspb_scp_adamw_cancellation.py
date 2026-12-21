#!/usr/bin/env python3
"""Block A.1: Reproduce constant diagonal preconditioning cancellation under AdamW,
step-penalty confound in S3/S4, SGD positive control, rotation-blindness, and
boundary-active AL chattering vs Rockafellar AL.

Strictly uses fresh disjoint seeds [9101..9112]. Never touches held seeds.
Outputs: results/agsdr/aspb_scp_adamw_cancellation_audit_v1.json
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import optax

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from jomission.aspb_scp import aspb_scp_optax_transform, squared_hinge_barrier_potential

SEEDS = list(range(9101, 9113))
OUT_JSON = REPO_ROOT / "results" / "agsdr" / "aspb_scp_adamw_cancellation_audit_v1.json"


def _ci_stats(vals: list[float]) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    n = int(arr.size)
    mu = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    sem = sd / math.sqrt(max(n, 1))
    t_crit = 2.200985 if n == 12 else 1.96
    return {
        "mean": mu,
        "sd": sd,
        "sem": sem,
        "n": n,
        "ci95_low": mu - t_crit * sem,
        "ci95_high": mu + t_crit * sem,
    }


def _run_quad_trajectory(
    *,
    inner_name: str,
    use_scp: bool,
    hess_matrix: np.ndarray,
    probe_curv_diag: np.ndarray,
    theta0: np.ndarray,
    theta_star: np.ndarray,
    noises: np.ndarray,
    n_steps: int,
    lr: float,
    wd: float,
    eps: float,
    dtype: Any,
    scp_strength: float = 0.85,
    k_curv: int = 10,
    curv_clip: tuple[float, float] = (0.05, 20.0),
) -> tuple[np.ndarray, np.ndarray]:
    H = jnp.asarray(hess_matrix, dtype=dtype)
    p_curv = jnp.asarray(probe_curv_diag, dtype=dtype)
    th0 = jnp.asarray(theta0, dtype=dtype)
    th_s = jnp.asarray(theta_star, dtype=dtype)
    ns = jnp.asarray(noises[:n_steps], dtype=dtype)
    d = th0.shape[0]
    hv0 = jnp.asarray([-1.0], dtype=dtype)
    bg0 = jnp.zeros((d,), dtype=dtype)

    if inner_name == "adamw":
        inner = optax.adamw(learning_rate=lr, weight_decay=wd, eps=eps)
    elif inner_name == "sgd_mom":
        inner = optax.sgd(learning_rate=lr, momentum=0.9)
    else:
        raise ValueError(inner_name)

    if use_scp:
        opt = aspb_scp_optax_transform(
            inner,
            mode="scp_only",
            barrier_weight=0.0,
            aug_lag_rho=0.0,
            n_constraints=1,
            scp_strength=scp_strength,
            k_curv=k_curv,
            curv_clip=curv_clip,
        )
    else:
        opt = inner

    @jax.jit
    def _run():
        st0 = opt.init(th0)

        def _step(carry, eps_t):
            th, st = carry
            diff = th - th_s
            g = H @ diff + eps_t
            if use_scp:
                u, st = opt.update(g, st, th, h_vals=hv0, barrier_grad=bg0, curv_diag=p_curv)
            else:
                u, st = opt.update(g, st, th)
            th_n = optax.apply_updates(th, u)
            loss = 0.5 * jnp.dot(th_n - th_s, H @ (th_n - th_s))
            return (th_n, st), (th_n, loss)

        _, (traj, losses) = jax.lax.scan(_step, (th0, st0), ns)
        return traj, losses

    traj, losses = _run()
    return np.asarray(traj, dtype=np.float64), np.asarray(losses, dtype=np.float64)


def _make_problem(seed: int, *, kind: str, d: int = 8):
    rng = np.random.default_rng(seed)
    eigs = np.geomspace(1.0, 1000.0, d)
    if kind == "s3_aligned":
        H = np.diag(eigs)
        probe_curv = eigs.copy()
    elif kind == "s4_misaligned":
        H = np.diag(np.ones(d))
        probe_curv = eigs.copy()
    elif kind == "rotated_ill":
        # Random orthogonal rotation Q; diagonal of H is nearly uniform (rotation-blind)
        mat = rng.normal(size=(d, d))
        Q, _ = np.linalg.qr(mat)
        H = Q @ np.diag(eigs) @ Q.T
        probe_curv = np.diag(H).copy()
    else:
        raise ValueError(kind)
    th0 = np.ones(d) * 1.0
    th_s = np.zeros(d)
    noises = rng.normal(0.0, 0.005, size=(200, d))
    return H, probe_curv, th0, th_s, noises


def _run_boundary_active_al_test() -> dict[str, Any]:
    """Compare discontinuous mu*max(0,h) vs smooth Rockafellar AL on a boundary-active optimum.

    Problem: min 0.5 * (x - 2)^2 + 0.5 * y^2  s.t.  h(x, y) = x - 1 <= 0.
    True KKT optimum: (x*, y*) = (1, 0), h(x*, y*) = 0, grad L(x*, y*) = (-1, 0), mu* = 1.0.
    """
    lam = 10.0
    rho = 1.0
    n_steps = 400
    out: dict[str, Any] = {}
    for lr in (0.05, 0.01):
        res_lr: dict[str, Any] = {}
        for form in ("aspb_hinge_linear", "rockafellar_al"):
            th = jnp.array([1.5, 0.5], dtype=jnp.float64)
            mu = jnp.array([0.0], dtype=jnp.float64)
            xs = []
            mus = []
            kkt_res = []
            for _ in range(n_steps):
                h_val = th[0] - 1.0
                g_sup = jnp.array([th[0] - 2.0, th[1]], dtype=jnp.float64)
                if form == "aspb_hinge_linear":
                    def _pot(t, m):
                        return squared_hinge_barrier_potential(
                            jnp.array([t[0] - 1.0]), barrier_weight=lam, dual_mu=m
                        )
                    g_b = jax.grad(_pot)(th, mu)
                    mu_new = jnp.maximum(0.0, mu + rho * jnp.array([h_val]))
                else:
                    def _rock(t, m):
                        u = jnp.maximum(0.0, m + lam * jnp.array([t[0] - 1.0]))
                        return jnp.sum((u * u - m * m) / (2.0 * lam))
                    g_b = jax.grad(_rock)(th, mu)
                    mu_new = jnp.maximum(0.0, mu + lam * jnp.array([h_val]))
                g_tot = g_sup + g_b
                th = th - lr * g_tot
                mu = mu_new
                xs.append(float(th[0]))
                mus.append(float(mu[0]))
                # Stationarity + primal feasibility residual
                kkt_x = abs(float(th[0] - 2.0) + float(mu[0]))
                viol = max(0.0, float(th[0] - 1.0))
                kkt_res.append(math.hypot(kkt_x, viol))
            tail_x = np.asarray(xs[-100:], dtype=np.float64)
            res_lr[form] = {
                "final_x": float(xs[-1]),
                "final_mu": float(mus[-1]),
                "tail_x_mean": float(np.mean(tail_x)),
                "tail_x_ptp_chatter": float(np.ptp(tail_x)),
                "tail_x_std": float(np.std(tail_x)),
                "final_kkt_residual": float(kkt_res[-1]),
                "tail_kkt_mean": float(np.mean(kkt_res[-100:])),
                "chatter_over_lr": float(np.ptp(tail_x) / lr),
            }
        out[f"lr_{lr}"] = res_lr
    return out


def main() -> None:
    t0 = time.perf_counter()
    report: dict[str, Any] = {
        "schema_version": "aspb_scp_adamw_cancellation_audit_v1",
        "seeds": SEEDS,
        "held_seeds_untouched": True,
        "adamw_cancellation": {},
        "step_penalty_confound": {},
        "sgd_positive_control": {},
        "boundary_active_al": {},
    }

    # 1. Constant diagonal preconditioning cancellation under AdamW (matched 200 steps & matched noise)
    for dt_name, dtype in (("float32", jnp.float32), ("float64", jnp.float64)):
        for eps in (1e-8, 1e-12):
            max_traj_diffs = []
            loss_ratios = []
            for s in SEEDS:
                H, p_curv, th0, th_s, noises = _make_problem(s, kind="s3_aligned")
                tr_base, l_base = _run_quad_trajectory(
                    inner_name="adamw", use_scp=False, hess_matrix=H, probe_curv_diag=p_curv,
                    theta0=th0, theta_star=th_s, noises=noises, n_steps=200, lr=0.05, wd=1e-4,
                    eps=eps, dtype=dtype,
                )
                tr_scp, l_scp = _run_quad_trajectory(
                    inner_name="adamw", use_scp=True, hess_matrix=H, probe_curv_diag=p_curv,
                    theta0=th0, theta_star=th_s, noises=noises, n_steps=200, lr=0.05, wd=1e-4,
                    eps=eps, dtype=dtype,
                )
                max_traj_diffs.append(float(np.max(np.abs(tr_scp - tr_base))))
                loss_ratios.append(float(l_scp[-1] / max(l_base[-1], 1e-30)))
            report["adamw_cancellation"][f"{dt_name}_eps_{eps:.0e}"] = {
                "max_abs_traj_diff_linf": _ci_stats(max_traj_diffs),
                "final_loss_ratio_scp_over_base": _ci_stats(loss_ratios),
            }

    # 2. Step-penalty confound on S3 (aligned) and S4 (misaligned) with MATCHED noise slice [:182]
    for kind in ("s3_aligned", "s4_misaligned"):
        l_adam_200, l_adam_182, l_scp_182, diff_scp_vs_adam182, diff_scp_vs_adam200 = [], [], [], [], []
        for s in SEEDS:
            H, p_curv, th0, th_s, noises = _make_problem(s, kind=kind)
            _, la200 = _run_quad_trajectory(
                inner_name="adamw", use_scp=False, hess_matrix=H, probe_curv_diag=p_curv,
                theta0=th0, theta_star=th_s, noises=noises, n_steps=200, lr=0.05, wd=1e-4,
                eps=1e-8, dtype=jnp.float64,
            )
            _, la182 = _run_quad_trajectory(
                inner_name="adamw", use_scp=False, hess_matrix=H, probe_curv_diag=p_curv,
                theta0=th0, theta_star=th_s, noises=noises, n_steps=182, lr=0.05, wd=1e-4,
                eps=1e-8, dtype=jnp.float64,
            )
            _, ls182 = _run_quad_trajectory(
                inner_name="adamw", use_scp=True, hess_matrix=H, probe_curv_diag=p_curv,
                theta0=th0, theta_star=th_s, noises=noises, n_steps=182, lr=0.05, wd=1e-4,
                eps=1e-8, dtype=jnp.float64,
            )
            l_adam_200.append(float(la200[-1]))
            l_adam_182.append(float(la182[-1]))
            l_scp_182.append(float(ls182[-1]))
            diff_scp_vs_adam182.append(float(ls182[-1] - la182[-1]))
            diff_scp_vs_adam200.append(float(ls182[-1] - la200[-1]))
        report["step_penalty_confound"][kind] = {
            "adamw_200_final_loss": _ci_stats(l_adam_200),
            "adamw_182_final_loss": _ci_stats(l_adam_182),
            "scp_adamw_182_final_loss": _ci_stats(l_scp_182),
            "scp182_minus_adam182": _ci_stats(diff_scp_vs_adam182),
            "scp182_minus_adam200": _ci_stats(diff_scp_vs_adam200),
        }

    # 3. SGD + momentum positive control & rotation-blindness (matched 200 steps & noise)
    lr_sgd = 1.5e-3  # stable for lambda_max = 1000
    for kind in ("s3_aligned", "s4_misaligned", "rotated_ill"):
        l_sgd, l_scp_sgd, ratios, max_diffs = [], [], [], []
        for s in SEEDS:
            H, p_curv, th0, th_s, noises = _make_problem(s, kind=kind)
            tr_b, lb = _run_quad_trajectory(
                inner_name="sgd_mom", use_scp=False, hess_matrix=H, probe_curv_diag=p_curv,
                theta0=th0, theta_star=th_s, noises=noises, n_steps=200, lr=lr_sgd, wd=0.0,
                eps=0.0, dtype=jnp.float64,
            )
            tr_s, ls = _run_quad_trajectory(
                inner_name="sgd_mom", use_scp=True, hess_matrix=H, probe_curv_diag=p_curv,
                theta0=th0, theta_star=th_s, noises=noises, n_steps=200, lr=lr_sgd, wd=0.0,
                eps=0.0, dtype=jnp.float64,
            )
            l_sgd.append(float(lb[-1]))
            l_scp_sgd.append(float(ls[-1]))
            ratios.append(float(ls[-1] / max(lb[-1], 1e-30)))
            max_diffs.append(float(np.max(np.abs(tr_s - tr_b))))
        report["sgd_positive_control"][kind] = {
            "lr_sgd": lr_sgd,
            "sgd_200_final_loss": _ci_stats(l_sgd),
            "scp_sgd_200_final_loss": _ci_stats(l_scp_sgd),
            "loss_ratio_scp_over_sgd": _ci_stats(ratios),
            "max_abs_traj_diff_linf": _ci_stats(max_diffs),
        }

    # 4. Boundary-active AL test
    report["boundary_active_al"] = _run_boundary_active_al_test()

    # Assertions verifying positive and negative controls
    f64_12 = report["adamw_cancellation"]["float64_eps_1e-12"]["max_abs_traj_diff_linf"]["mean"]
    f64_08 = report["adamw_cancellation"]["float64_eps_1e-08"]["max_abs_traj_diff_linf"]["mean"]
    s3_sgd_ratio = report["sgd_positive_control"]["s3_aligned"]["loss_ratio_scp_over_sgd"]["mean"]
    rot_sgd_ratio = report["sgd_positive_control"]["rotated_ill"]["loss_ratio_scp_over_sgd"]["mean"]
    report["assertions"] = {
        "adamw_cancellation_f64_eps1e12_lt_1e9": bool(f64_12 < 1e-9),
        "adamw_cancellation_f64_eps1e8_lt_1e5": bool(f64_08 < 1e-5),
        "sgd_positive_control_s3_improves_gt_5x": bool(s3_sgd_ratio < 0.2),
        "sgd_rotated_ill_no_major_gain": bool(rot_sgd_ratio > 0.5),
        "rockafellar_beats_hinge_kkt_lr005": bool(
            report["boundary_active_al"]["lr_0.05"]["rockafellar_al"]["final_kkt_residual"]
            < report["boundary_active_al"]["lr_0.05"]["aspb_hinge_linear"]["final_kkt_residual"]
        ),
    }
    report["elapsed_s"] = float(time.perf_counter() - t0)

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "out": str(OUT_JSON),
        "adamw_f64_eps1e8_max_diff": f64_08,
        "adamw_f64_eps1e12_max_diff": f64_12,
        "s3_step_confound": {
            "adam200": report["step_penalty_confound"]["s3_aligned"]["adamw_200_final_loss"]["mean"],
            "adam182": report["step_penalty_confound"]["s3_aligned"]["adamw_182_final_loss"]["mean"],
            "scp182": report["step_penalty_confound"]["s3_aligned"]["scp_adamw_182_final_loss"]["mean"],
        },
        "s4_step_confound": {
            "adam200": report["step_penalty_confound"]["s4_misaligned"]["adamw_200_final_loss"]["mean"],
            "adam182": report["step_penalty_confound"]["s4_misaligned"]["adamw_182_final_loss"]["mean"],
            "scp182": report["step_penalty_confound"]["s4_misaligned"]["scp_adamw_182_final_loss"]["mean"],
        },
        "sgd_ratios": {k: v["loss_ratio_scp_over_sgd"]["mean"] for k, v in report["sgd_positive_control"].items()},
        "boundary_al_lr005": report["boundary_active_al"]["lr_0.05"],
        "assertions": report["assertions"],
        "elapsed_s": report["elapsed_s"],
    }, indent=2))


if __name__ == "__main__":
    main()
