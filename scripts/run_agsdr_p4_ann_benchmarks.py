#!/usr/bin/env python3
"""AGSDR-P4: Controlled ANN Learning Benchmarks (Oracle vs. Practical Implementable AGSDR).

Pure NumPy 2-layer MLP (32 -> 64 ReLU -> 6) with shared-encoder linear reconstruction
unsupervised auxiliary objective R_t (strictly label-free) on a non-saturated nonlinear
concentric-shell / overlapping-manifold task. Compares SGD, Adam, AdamW, Static-GSDR,
Scheduled-GSDR, Practical-AGSDR (V, C, B, B-Layer, H; online EMA stats only), and
Oracle-AGSDR (upper reference using clean full-batch supervised gradient) across 3 regimes (5 seeds):
  1. clean_full (100% clean labels)
  2. reduced_supervision (5% labeled + 95% unlabeled pool for R_t)
  3. corrupted_labels (30% symmetric train label noise, clean held-out test)

Outputs:
  - results/agsdr/agsdr_p4_ann_benchmarks_v1.json
  - results/agsdr/fig_agsdr_p4_benchmarks.png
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
    LayerwiseAdaptiveStats,
    NestedOptimizer,
    alpha_mse_opt,
    compute_candidate_alpha,
)

OUT_JSON = ROOT / "results" / "agsdr" / "agsdr_p4_ann_benchmarks_v1.json"
OUT_FIG = ROOT / "results" / "agsdr" / "fig_agsdr_p4_benchmarks.png"

D_IN = 32
D_HID = 64
D_OUT = 6
N_STEPS = 250
BATCH_SIZE = 64
SEEDS = [2001, 2002, 2003, 2004, 2005]


def _make_dataset(seed: int, n_train: int = 1200, n_val: int = 200, n_test: int = 500) -> dict[str, Any]:
    """Non-saturated nonlinear concentric-shell / overlapping-manifold 6-class task in R^32."""
    rng = np.random.default_rng(int(seed))
    lat_dim = 3
    # Random orthonormal 3D manifold basis in R^32
    raw_basis = rng.normal(0.0, 1.0, size=(D_IN, lat_dim))
    q_basis, _ = np.linalg.qr(raw_basis)  # (32, 3)

    total = n_train + n_val + n_test
    y_clean = rng.integers(0, D_OUT, size=total)
    shell_idx = y_clean % 3
    hemi_idx = y_clean // 3
    radii = np.array([1.0, 2.35, 3.70])[shell_idx]

    z_dir = rng.normal(0.0, 1.0, size=(total, lat_dim))
    z_dir /= np.maximum(np.linalg.norm(z_dir, axis=1, keepdims=True), 1e-9)
    # Hemisphere sign on latent axis 0 + nonlinear radial warp
    z_dir[:, 0] = np.abs(z_dir[:, 0]) * np.where(hemi_idx == 0, 1.0, -1.0)
    z_lat = radii[:, None] * z_dir + 0.20 * np.sin(1.2 * radii[:, None] * z_dir)
    z_lat += rng.normal(0.0, 0.14, size=(total, lat_dim))

    x = z_lat @ q_basis.T + rng.normal(0.0, 0.14, size=(total, D_IN))
    # Standardize using train stats only
    mu = x[:n_train].mean(axis=0, keepdims=True)
    sd = np.maximum(x[:n_train].std(axis=0, keepdims=True), 1e-6)
    x = (x - mu) / sd
    return {
        "x_train": x[:n_train],
        "y_train_clean": y_clean[:n_train],
        "x_val": x[n_train : n_train + n_val],
        "y_val": y_clean[n_train : n_train + n_val],
        "x_test": x[n_train + n_val :],
        "y_test": y_clean[n_train + n_val :],
    }


def _sup_grads(
    x: np.ndarray, y: np.ndarray, w1: np.ndarray, b1: np.ndarray, w2: np.ndarray, b2: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    n = float(x.shape[0])
    z1 = x @ w1 + b1
    h1 = np.maximum(z1, 0.0)
    logits = h1 @ w2 + b2
    logits = logits - np.max(logits, axis=1, keepdims=True)
    exp_l = np.exp(logits)
    probs = exp_l / np.sum(exp_l, axis=1, keepdims=True)
    loss = -float(np.mean(np.log(np.maximum(probs[np.arange(x.shape[0]), y], 1e-12))))
    acc = float(np.mean(np.argmax(probs, axis=1) == y))

    dlogits = probs
    dlogits[np.arange(x.shape[0]), y] -= 1.0
    dlogits /= n
    gw2 = h1.T @ dlogits
    gb2 = np.sum(dlogits, axis=0)
    dh1 = dlogits @ w2.T
    dz1 = dh1 * (z1 > 0.0)
    gw1 = x.T @ dz1
    gb1 = np.sum(dz1, axis=0)
    return gw1, gb1, gw2, gb2, loss, acc


def _unsup_recon_grads(
    x: np.ndarray, w1: np.ndarray, b1: np.ndarray, w_dec: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strictly label-free reconstruction gradient on shared encoder (w1, b1) + decoder w_dec."""
    n = float(x.shape[0])
    z1 = x @ w1 + b1
    h1 = np.maximum(z1, 0.0)
    x_hat = h1 @ w_dec
    diff = (x_hat - x) / (n * float(D_IN))
    gw_dec = h1.T @ diff
    dh1 = diff @ w_dec.T
    dz1 = dh1 * (z1 > 0.0)
    gw1 = x.T @ dz1
    gb1 = np.sum(dz1, axis=0)
    return gw1, gb1, gw_dec


def _run_one(method: str, regime: str, seed: int) -> dict[str, Any]:
    ds = _make_dataset(seed)
    rng = np.random.default_rng(int(seed) + 99)

    x_tr = ds["x_train"]
    y_tr = ds["y_train_clean"].copy()
    if regime == "reduced_supervision":
        sup_idx = np.arange(max(1, int(0.05 * x_tr.shape[0])))  # 5% labeled (60 / 1200)
    elif regime == "corrupted_labels":
        sup_idx = np.arange(x_tr.shape[0])
        flip_mask = rng.uniform(size=y_tr.shape[0]) < 0.30
        n_flips = int(np.sum(flip_mask))
        y_tr[flip_mask] = (y_tr[flip_mask] + rng.integers(1, D_OUT, size=n_flips)) % D_OUT
    else:
        sup_idx = np.arange(x_tr.shape[0])

    # Shared initialization across all methods for this seed
    w1 = rng.normal(0.0, np.sqrt(2.0 / D_IN), size=(D_IN, D_HID))
    b1 = np.zeros(D_HID, dtype=np.float64)
    w2 = rng.normal(0.0, np.sqrt(1.0 / D_HID), size=(D_HID, D_OUT))
    b2 = np.zeros(D_OUT, dtype=np.float64)
    w_dec = rng.normal(0.0, np.sqrt(1.0 / D_HID), size=(D_HID, D_IN))

    if method == "SGD":
        opt_kind, lr, mom = "sgd", 0.12, 0.9
    elif method == "Adam":
        opt_kind, lr, mom = "adam", 0.02, 0.0
    else:
        opt_kind, lr, mom = "adamw", 0.02, 0.0

    wd = 1e-4 if opt_kind == "adamw" else 0.0
    opt_w1 = NestedOptimizer(opt_kind, w1.shape, lr=lr, momentum=mom, weight_decay=wd)
    opt_b1 = NestedOptimizer(opt_kind, b1.shape, lr=lr, momentum=mom, weight_decay=0.0)
    opt_w2 = NestedOptimizer(opt_kind, w2.shape, lr=lr, momentum=mom, weight_decay=wd)
    opt_b2 = NestedOptimizer(opt_kind, b2.shape, lr=lr, momentum=mom, weight_decay=0.0)
    opt_dec = NestedOptimizer("adamw", w_dec.shape, lr=0.02, weight_decay=1e-4)

    stats = AdaptiveRuleStats(ema_decay=0.90, alpha_ema_decay=0.85)
    layer_stats = LayerwiseAdaptiveStats(["w1", "b1"], ema_decay=0.90, alpha_ema_decay=0.85)
    oracle_stats = AdaptiveRuleStats(ema_decay=0.90)
    alphas: list[float] = []
    test_accs: list[float] = []
    steps_to_75: int | None = None

    t_start = time.perf_counter()
    for t in range(N_STEPS):
        bi_s = rng.choice(sup_idx, size=min(BATCH_SIZE, sup_idx.size), replace=False)
        bi_u = rng.integers(0, x_tr.shape[0], size=BATCH_SIZE)

        gw1_s, gb1_s, gw2_s, gb2_s, _, _ = _sup_grads(x_tr[bi_s], y_tr[bi_s], w1, b1, w2, b2)
        gw1_u, gb1_u, gw_dec = _unsup_recon_grads(x_tr[bi_u], w1, b1, w_dec)

        s_vec = np.concatenate([gw1_s.ravel(), gb1_s.ravel()])
        r_vec = np.concatenate([gw1_u.ravel(), gb1_u.ravel()])

        alpha_w1: float
        alpha_b1: float
        if method in ("SGD", "Adam", "AdamW"):
            alpha_t = 1.0
            alpha_w1 = alpha_b1 = alpha_t
        elif method == "Static-GSDR-0.25":
            alpha_t = 0.25
            alpha_w1 = alpha_b1 = alpha_t
        elif method == "Static-GSDR-0.50":
            alpha_t = 0.50
            alpha_w1 = alpha_b1 = alpha_t
        elif method == "Static-GSDR-0.75":
            alpha_t = 0.75
            alpha_w1 = alpha_b1 = alpha_t
        elif method == "Scheduled-GSDR":
            alpha_t = 0.30 + 0.60 * (t / max(1, N_STEPS - 1))
            alpha_w1 = alpha_b1 = alpha_t
        elif method == "Practical-AGSDR-B-Layer":
            st_l = layer_stats.update(
                {"w1": gw1_s.ravel(), "b1": gb1_s.ravel()},
                {"w1": gw1_u.ravel(), "b1": gb1_u.ravel()},
            )
            a_l = layer_stats.compute_alphas("AGSDR-B", st_l)
            alpha_w1 = a_l["w1"]
            alpha_b1 = a_l["b1"]
            alpha_t = 0.5 * (alpha_w1 + alpha_b1)
        elif method == "Practical-AGSDR-H":
            st = stats.update(s_vec, r_vec)
            a_raw = compute_candidate_alpha("AGSDR-B", st)
            alpha_t = stats.smooth_alpha(a_raw)
            alpha_w1 = alpha_b1 = alpha_t
        elif method.startswith("Practical-"):
            st = stats.update(s_vec, r_vec)
            cand = method.replace("Practical-", "")
            alpha_t = compute_candidate_alpha(cand, st)
            alpha_w1 = alpha_b1 = alpha_t
        elif method == "Oracle-AGSDR":
            # Theoretical upper reference: uses clean full-batch supervised gradient
            gw1_or, gb1_or, _, _, _, _ = _sup_grads(x_tr, ds["y_train_clean"], w1, b1, w2, b2)
            or_vec = np.concatenate([gw1_or.ravel(), gb1_or.ravel()])
            st_o = oracle_stats.update(s_vec, r_vec)
            bias_true = float(np.sum((r_vec - or_vec) ** 2))
            alpha_t = alpha_mse_opt(st_o["v_s"], st_o["v_r"], bias_true, st_o["c_sr"])
            alpha_w1 = alpha_b1 = alpha_t
        else:
            raise ValueError(f"Unknown method: {method!r}")

        alphas.append(float(alpha_t))
        w1 = opt_w1.step(w1, gw1_s, gw1_u, alpha_w1)
        b1 = opt_b1.step(b1, gb1_s, gb1_u, alpha_b1)
        w2 = opt_w2.step(w2, gw2_s, gw2_s, 1.0)
        b2 = opt_b2.step(b2, gb2_s, gb2_s, 1.0)
        if min(alpha_w1, alpha_b1) < 1.0:
            w_dec = opt_dec.step(w_dec, gw_dec, gw_dec, 1.0)

        need_curve = (t + 1) % 10 == 0 or t == N_STEPS - 1
        if steps_to_75 is None or need_curve:
            _, _, _, _, _, acc_te = _sup_grads(ds["x_test"], ds["y_test"], w1, b1, w2, b2)
            if steps_to_75 is None and acc_te >= 0.75:
                steps_to_75 = t + 1
            if need_curve:
                test_accs.append(acc_te)

    wall_s = time.perf_counter() - t_start
    _, _, _, _, loss_te, acc_te = _sup_grads(ds["x_test"], ds["y_test"], w1, b1, w2, b2)
    return {
        "test_acc": acc_te,
        "test_loss": loss_te,
        "steps_to_75": N_STEPS + 1 if steps_to_75 is None else steps_to_75,
        "wall_s": wall_s,
        "mean_alpha": float(np.mean(alphas)),
        "acc_curve": test_accs,
    }


def main() -> None:
    t0 = time.time()
    methods = [
        "SGD",
        "Adam",
        "AdamW",
        "Static-GSDR-0.25",
        "Static-GSDR-0.50",
        "Static-GSDR-0.75",
        "Scheduled-GSDR",
        "Practical-AGSDR-V",
        "Practical-AGSDR-C",
        "Practical-AGSDR-B",
        "Practical-AGSDR-B-Layer",
        "Practical-AGSDR-H",
        "Oracle-AGSDR",
    ]
    regimes = ["clean_full", "reduced_supervision", "corrupted_labels"]
    summary: dict[str, dict[str, Any]] = {}

    for reg in regimes:
        summary[reg] = {}
        adamw_wall = None
        for m in methods:
            runs = [_run_one(m, reg, s) for s in SEEDS]
            wall_mean = float(np.mean([r["wall_s"] for r in runs]))
            if m == "AdamW":
                adamw_wall = wall_mean
            accs = [r["test_acc"] for r in runs]
            losses = [r["test_loss"] for r in runs]
            st75 = [r["steps_to_75"] for r in runs]
            summary[reg][m] = {
                "is_oracle": m == "Oracle-AGSDR",
                "test_acc_mean": float(np.mean(accs)),
                "test_acc_sem": float(np.std(accs, ddof=1) / np.sqrt(len(SEEDS))),
                "test_loss_mean": float(np.mean(losses)),
                "test_loss_sem": float(np.std(losses, ddof=1) / np.sqrt(len(SEEDS))),
                "steps_to_75_mean": float(np.mean(st75)),
                "wall_s_mean": wall_mean,
                "overhead_vs_adamw_pct": 0.0 if adamw_wall is None else 100.0 * (wall_mean - adamw_wall) / max(adamw_wall, 1e-9),
                "mean_alpha": float(np.mean([r["mean_alpha"] for r in runs])),
                "acc_curve_mean": np.mean([r["acc_curve"] for r in runs], axis=0).tolist(),
            }

    out = {
        "schema_version": "agsdr.p4_ann_benchmarks.v1",
        "architecture": f"{D_IN}->{D_HID}(ReLU)->{D_OUT}",
        "unsupervised_objective": "label-free linear encoder reconstruction MSE on X",
        "n_steps": N_STEPS,
        "batch_size": BATCH_SIZE,
        "n_seeds": len(SEEDS),
        "regimes": {
            reg: {
                m: {k: v for k, v in d.items() if k != "acc_curve_mean"}
                for m, d in rdict.items()
            }
            for reg, rdict in summary.items()
        },
        "runtime_s": round(time.time() - t0, 2),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")

    # 4-panel figure
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.2), constrained_layout=True)
    plot_methods = [
        "AdamW",
        "Static-GSDR-0.50",
        "Scheduled-GSDR",
        "Practical-AGSDR-V",
        "Practical-AGSDR-C",
        "Practical-AGSDR-B",
        "Practical-AGSDR-B-Layer",
        "Practical-AGSDR-H",
        "Oracle-AGSDR",
    ]
    cols = {
        "AdamW": "black",
        "Static-GSDR-0.50": "#7f7f7f",
        "Scheduled-GSDR": "#9467bd",
        "Practical-AGSDR-V": "#1f77b4",
        "Practical-AGSDR-C": "#2ca02c",
        "Practical-AGSDR-B": "#d62728",
        "Practical-AGSDR-B-Layer": "#17becf",
        "Practical-AGSDR-H": "#8c564b",
        "Oracle-AGSDR": "#ff7f0e",
    }
    x_eval = [10 * (i + 1) for i in range(len(summary["clean_full"]["AdamW"]["acc_curve_mean"]))]

    for ax, (reg, ttl) in zip(
        [axes[0, 0], axes[0, 1], axes[1, 0]],
        [
            ("clean_full", "A. Clean Full Supervision (100% labels)"),
            ("reduced_supervision", "B. Reduced Supervision (5% labeled + 95% unlabeled)"),
            ("corrupted_labels", "C. Corrupted Labels (30% noise, clean test)"),
        ],
    ):
        for m in plot_methods:
            ls = ":" if m == "Oracle-AGSDR" else ("--" if m in ("AdamW", "Static-GSDR-0.50") else "-")
            ax.plot(x_eval, summary[reg][m]["acc_curve_mean"], ls=ls, color=cols[m], lw=1.7, label=m)
        ax.set_xlabel("Training step")
        ax.set_ylabel("Held-out test accuracy")
        ax.set_ylim(0.15, 1.0)
        ax.set_title(ttl)
        ax.legend(frameon=False, fontsize=6.8, ncol=2)

    # Panel D: Oracle vs Practical vs Baselines final test accuracy bar comparison across regimes
    ax = axes[1, 1]
    bar_m = ["AdamW", "Static-GSDR-0.50", "Practical-AGSDR-B", "Practical-AGSDR-B-Layer", "Practical-AGSDR-H", "Oracle-AGSDR"]
    x = np.arange(len(regimes))
    w = 0.13
    for bi, m in enumerate(bar_m):
        vals = [summary[reg][m]["test_acc_mean"] for reg in regimes]
        errs = [summary[reg][m]["test_acc_sem"] for reg in regimes]
        ax.bar(x + (bi - 2.5) * w, vals, width=w, yerr=errs, color=cols[m], capsize=2.0, label=m)
    ax.set_xticks(x)
    ax.set_xticklabels(["Clean 100%", "Reduced 5%", "Corrupted 30%"])
    ax.set_ylim(0.0, 1.24)
    ax.set_ylabel("Final held-out test accuracy")
    ax.set_title("D. Final Test Accuracy (Mean ± SEM, n=5)")
    ax.legend(loc="upper right", frameon=False, fontsize=7.0, ncol=2)

    fig.suptitle("AGSDR-P4: Controlled ANN Benchmarks — Practical (Online) vs. Oracle AGSDR & Baselines")
    fig.savefig(OUT_FIG, dpi=180)
    plt.close(fig)
    print(f"Wrote {OUT_JSON} and {OUT_FIG} in {out['runtime_s']:.2f}s")


if __name__ == "__main__":
    main()
