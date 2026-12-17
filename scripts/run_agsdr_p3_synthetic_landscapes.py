#!/usr/bin/env python3
"""AGSDR-P3: Analytical & Synthetic Stochastic-Gradient Validation.

Pure CPU validation across 3 controlled regimes:
  1. Analytical MSE-optimal check (V_S=0.60, V_R=0.50, ||b||=0.50 -> alpha*=0.556, 44.4% MSE reduction)
     + Noisy quadratic optimization comparing SGD/Adam/AdamW vs AGSDR-V/MV/C/B.
  2. Adversarial high-bias unsupervised signal (cos < 0): tests safety of AGSDR-B/C vs static GSDR & AGSDR-V.
  3. Non-stationary stage-dependent bias/variance: early acceleration + late bias rejection.

Outputs:
  - results/agsdr/agsdr_p3_synthetic_validation_v1.json
  - results/agsdr/fig_agsdr_p3_landscapes.png
"""
from __future__ import annotations

import json
import pathlib
import sys
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jomission.agsdr_theory import (  # noqa: E402
    AdaptiveRuleStats,
    NestedOptimizer,
    alpha_mse_opt,
    combined_mse,
    compute_candidate_alpha,
)

OUT_JSON = ROOT / "results" / "agsdr" / "agsdr_p3_synthetic_validation_v1.json"
OUT_FIG = ROOT / "results" / "agsdr" / "fig_agsdr_p3_landscapes.png"


def _run_quadratic_regime(
    regime: str,
    mode: str,
    opt_kind: str = "adam",
    n_steps: int = 250,
    n_seeds: int = 5,
    dim: int = 20,
) -> dict[str, Any]:
    h_diag = np.geomspace(0.2, 4.0, dim)
    lr = 0.08 if opt_kind in ("adam", "adamw") else 0.05
    losses_all = np.zeros((n_seeds, n_steps + 1), dtype=np.float64)
    alphas_all = np.zeros((n_seeds, n_steps), dtype=np.float64)

    for si in range(n_seeds):
        rng = np.random.default_rng(1000 + si)
        w = np.ones(dim, dtype=np.float64) * 2.0
        opt = NestedOptimizer(opt_kind, (dim,), lr=lr)
        stats = AdaptiveRuleStats(ema_decay=0.88)
        losses_all[si, 0] = 0.5 * float(np.sum(h_diag * (w ** 2)))

        for t in range(n_steps):
            g_true = h_diag * w
            if regime == "ill_cond_noisy":
                sigma_s = math_sqrt_dim(0.60, dim)
                sigma_r = math_sqrt_dim(0.30, dim)
                bias = 0.15 * np.ones(dim) * np.linalg.norm(g_true) / np.sqrt(dim)
            elif regime == "adversarial_bias":
                sigma_s = math_sqrt_dim(0.20, dim)
                sigma_r = math_sqrt_dim(0.05, dim)
                # Strongly opposing bias
                bias = -2.2 * g_true - 0.8 * np.ones(dim)
            else:  # nonstationary
                sigma_s = math_sqrt_dim(0.60, dim)
                sigma_r = math_sqrt_dim(0.15, dim)
                if t < n_steps // 2:
                    bias = 0.05 * g_true
                else:
                    bias = -1.5 * g_true + 0.6 * np.ones(dim)

            s_t = g_true + rng.normal(0.0, sigma_s, size=dim)
            r_t = g_true + bias + rng.normal(0.0, sigma_r, size=dim)
            st = stats.update(s_t, r_t)
            alpha_t = compute_candidate_alpha(mode, st, static_alpha=0.5)
            alphas_all[si, t] = alpha_t
            w = opt.step(w, s_t, r_t, alpha_t)
            losses_all[si, t + 1] = 0.5 * float(np.sum(h_diag * (w ** 2)))

    return {
        "final_loss_mean": float(np.mean(losses_all[:, -1])),
        "final_loss_sem": float(np.std(losses_all[:, -1], ddof=1) / np.sqrt(n_seeds)),
        "mean_alpha": float(np.mean(alphas_all)),
        "loss_curve_mean": np.mean(losses_all, axis=0).tolist(),
        "alpha_curve_mean": np.mean(alphas_all, axis=0).tolist(),
    }


def math_sqrt_dim(total_var: float, dim: int) -> float:
    return float(np.sqrt(total_var / float(dim)))


def main() -> None:
    t0 = time.time()

    # Analytical benchmark matching user specification: V_S=0.60, V_R=0.50, ||b||=0.50 (b^2=0.25), C_SR=0
    a_opt = alpha_mse_opt(0.60, 0.50, 0.25, 0.0)
    mse_sup = combined_mse(1.0, 0.60, 0.50, 0.25, 0.0)
    mse_opt = combined_mse(a_opt, 0.60, 0.50, 0.25, 0.0)
    mse_reduction_frac = (mse_sup - mse_opt) / mse_sup

    # Exact nested equivalence check (alpha == 1.0 across SGD, Adam, AdamW)
    rng_eq = np.random.default_rng(42)
    max_equiv_diff = 0.0
    for kind in ("sgd", "adam", "adamw"):
        w1 = np.ones(8) * 1.5
        w2 = w1.copy()
        o1 = NestedOptimizer(kind, (8,), lr=0.05, momentum=0.4 if kind == "sgd" else 0.0, weight_decay=0.01)
        o2 = NestedOptimizer(kind, (8,), lr=0.05, momentum=0.4 if kind == "sgd" else 0.0, weight_decay=0.01)
        for _ in range(25):
            s = rng_eq.normal(size=8)
            r = rng_eq.normal(size=8)
            w1 = o1.step(w1, s, r, alpha_t=1.0)
            w2 = o2.step(w2, s, np.zeros_like(r), alpha_t=1.0)
            max_equiv_diff = max(max_equiv_diff, float(np.max(np.abs(w1 - w2))))

    modes = ["supervised", "static_gsdr", "AGSDR-V", "AGSDR-MV", "AGSDR-C", "AGSDR-B"]
    regimes = ["ill_cond_noisy", "adversarial_bias", "nonstationary"]
    results: dict[str, dict[str, Any]] = {}
    for reg in regimes:
        results[reg] = {}
        for m in modes:
            results[reg][m] = _run_quadratic_regime(reg, m, opt_kind="adam")

    out = {
        "schema_version": "agsdr.p3_synthetic_validation.v1",
        "analytical_check": {
            "V_S": 0.60,
            "V_R": 0.50,
            "bias_norm": 0.50,
            "C_SR": 0.0,
            "alpha_opt_mse": a_opt,
            "mse_supervised": mse_sup,
            "mse_optimal": mse_opt,
            "mse_reduction_frac": mse_reduction_frac,
        },
        "nested_supervised_equivalence_max_diff": max_equiv_diff,
        "regimes": {
            reg: {
                m: {k: v for k, v in d.items() if not k.endswith("_curve_mean")}
                for m, d in rdict.items()
            }
            for reg, rdict in results.items()
        },
        "runtime_s": round(time.time() - t0, 2),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")

    # 4-panel Fig AGSDR-P3
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.8), constrained_layout=True)
    colors = {
        "supervised": "black",
        "static_gsdr": "#7f7f7f",
        "AGSDR-V": "#1f77b4",
        "AGSDR-MV": "#ff7f0e",
        "AGSDR-C": "#2ca02c",
        "AGSDR-B": "#d62728",
    }

    # A: Analytical MSE(alpha) curve
    ax = axes[0, 0]
    a_grid = np.linspace(0.0, 1.0, 101)
    mse_curve = [combined_mse(a, 0.60, 0.50, 0.25, 0.0) for a in a_grid]
    ax.plot(a_grid, mse_curve, color="#4c72b0", lw=2.0)
    ax.plot(a_opt, mse_opt, "o", color="#d62728", ms=7, label=f"α*={a_opt:.3f} (−{100*mse_reduction_frac:.1f}% MSE)")
    ax.axhline(mse_sup, color="black", ls="--", lw=1.0, label=f"Supervised (α=1): {mse_sup:.2f}")
    ax.set_xlabel("Mixing weight α")
    ax.set_ylabel("Combined gradient MSE")
    ax.set_title("A. Analytical Bias–Variance Optimum (T5, T9)")
    ax.legend(frameon=False, fontsize=7.5)

    # B, C, D: Loss curves across 3 synthetic regimes
    for ax, (reg, ttl) in zip(
        [axes[0, 1], axes[1, 0], axes[1, 1]],
        [
            ("ill_cond_noisy", "B. Noisy Ill-Conditioned Quadratic"),
            ("adversarial_bias", "C. Adversarial Opposing-Bias Regime"),
            ("nonstationary", "D. Non-Stationary Stage-Dependent Bias"),
        ],
    ):
        for m in modes:
            ls = "--" if m in ("supervised", "static_gsdr") else "-"
            ax.plot(results[reg][m]["loss_curve_mean"], ls=ls, color=colors[m], lw=1.6, label=m)
        ax.set_yscale("log")
        ax.set_xlabel("Optimization step t")
        ax.set_ylabel("Objective loss (log)")
        ax.set_title(ttl)
        ax.legend(frameon=False, fontsize=7.0, ncol=2)

    fig.suptitle("AGSDR-P3: Analytical MSE Optimality and Synthetic Stochastic-Gradient Regimes (Nested Adam)")
    fig.savefig(OUT_FIG, dpi=180)
    plt.close(fig)
    print(f"Wrote {OUT_JSON} and {OUT_FIG} in {out['runtime_s']:.2f}s")


if __name__ == "__main__":
    main()
