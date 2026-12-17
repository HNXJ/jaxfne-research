#!/usr/bin/env python3
"""AGSDR-P4b: Sequential 2-Task Continual Learning Benchmark (AGSDR-B, AGSDR-W, AGSDR-X).

Pure NumPy 2-layer MLP (32 -> 64 ReLU -> 3 per task head) on sequential 3-class tasks:
  - Task A: 3-class concentric-shell classification in R^32
  - Task B: rotated and shifted 3-class concentric-shell task in R^32
During Task B, strictly label-free feature-consolidation replay (R_t) matches shared-encoder
hidden activations on unlabeled Task A replay samples (EWC-free, no Task A labels).
Compares: Supervised-AdamW (alpha=1), Static-GSDR-0.50, Practical-AGSDR-B, AGSDR-W, AGSDR-X
across 5 seeds.

Outputs:
  - results/agsdr/agsdr_p4b_continual_v1.json
  - results/agsdr/fig_agsdr_p4b_continual.png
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
    compute_activity_adaptive_alpha,
    compute_candidate_alpha,
    compute_weight_adaptive_alpha,
)

OUT_JSON = ROOT / "results" / "agsdr" / "agsdr_p4b_continual_v1.json"
OUT_FIG = ROOT / "results" / "agsdr" / "fig_agsdr_p4b_continual.png"

D_IN = 32
D_HID = 64
D_OUT = 3
N_STEPS_A = 160
N_STEPS_B = 180
BATCH_SIZE = 64
REPLAY_POOL_SIZE = 256
SEEDS = [3001, 3002, 3003, 3004, 3005]


def _make_shell_task(
    seed: int,
    n_train: int = 900,
    n_test: int = 400,
    rotate_seed_offset: int = 0,
    shift_scale: float = 0.0,
) -> dict[str, Any]:
    """Generate a 3-class concentric-shell task in R^32 (optionally rotated/shifted)."""
    rng = np.random.default_rng(int(seed) + rotate_seed_offset)
    lat_dim = 3
    raw_basis = rng.normal(0.0, 1.0, size=(D_IN, lat_dim))
    q_basis, _ = np.linalg.qr(raw_basis)

    total = n_train + n_test
    y = rng.integers(0, D_OUT, size=total)
    radii = np.array([1.0, 2.35, 3.70])[y]

    z_dir = rng.normal(0.0, 1.0, size=(total, lat_dim))
    z_dir /= np.maximum(np.linalg.norm(z_dir, axis=1, keepdims=True), 1e-9)
    z_lat = radii[:, None] * z_dir + 0.18 * np.sin(1.2 * radii[:, None] * z_dir)
    z_lat += rng.normal(0.0, 0.14, size=(total, lat_dim))

    shift = rng.normal(0.0, shift_scale, size=(1, D_IN)) if shift_scale > 0.0 else 0.0
    x = z_lat @ q_basis.T + shift + rng.normal(0.0, 0.14, size=(total, D_IN))

    mu = x[:n_train].mean(axis=0, keepdims=True)
    sd = np.maximum(x[:n_train].std(axis=0, keepdims=True), 1e-6)
    x = (x - mu) / sd
    return {
        "x_train": x[:n_train],
        "y_train": y[:n_train],
        "x_test": x[n_train:],
        "y_test": y[n_train:],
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


def _feature_consolidation_grads(
    x_rep: np.ndarray,
    h1_ref: np.ndarray,
    w1: np.ndarray,
    b1: np.ndarray,
    scale: float = 12.0,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Label-free EWC-free feature-consolidation gradient on shared encoder (w1, b1)."""
    n = float(x_rep.shape[0])
    z1 = x_rep @ w1 + b1
    h1 = np.maximum(z1, 0.0)
    dh1 = scale * (h1 - h1_ref) / (n * float(D_HID))
    dz1 = dh1 * (z1 > 0.0)
    gw1 = x_rep.T @ dz1
    gb1 = np.sum(dz1, axis=0)
    act_var = float(np.var(h1))
    act_sparsity = float(np.mean(h1 <= 0.0))
    return gw1, gb1, act_var, act_sparsity


def _train_task_a(seed: int) -> dict[str, Any]:
    """Train shared Task A checkpoint with Supervised-AdamW."""
    ds_a = _make_shell_task(seed, rotate_seed_offset=0, shift_scale=0.0)
    ds_b = _make_shell_task(seed, rotate_seed_offset=777, shift_scale=0.65)
    rng = np.random.default_rng(int(seed) + 51)

    w1 = rng.normal(0.0, np.sqrt(2.0 / D_IN), size=(D_IN, D_HID))
    b1 = np.zeros(D_HID, dtype=np.float64)
    w2_a = rng.normal(0.0, np.sqrt(1.0 / D_HID), size=(D_HID, D_OUT))
    b2_a = np.zeros(D_OUT, dtype=np.float64)

    opt_w1 = NestedOptimizer("adamw", w1.shape, lr=0.02, weight_decay=1e-4)
    opt_b1 = NestedOptimizer("adamw", b1.shape, lr=0.02, weight_decay=0.0)
    opt_w2 = NestedOptimizer("adamw", w2_a.shape, lr=0.02, weight_decay=1e-4)
    opt_b2 = NestedOptimizer("adamw", b2_a.shape, lr=0.02, weight_decay=0.0)

    x_tr, y_tr = ds_a["x_train"], ds_a["y_train"]
    for _ in range(N_STEPS_A):
        bi = rng.choice(x_tr.shape[0], size=BATCH_SIZE, replace=False)
        gw1, gb1, gw2, gb2, _, _ = _sup_grads(x_tr[bi], y_tr[bi], w1, b1, w2_a, b2_a)
        w1 = opt_w1.step(w1, gw1, gw1, 1.0)
        b1 = opt_b1.step(b1, gb1, gb1, 1.0)
        w2_a = opt_w2.step(w2_a, gw2, gw2, 1.0)
        b2_a = opt_b2.step(b2_a, gb2, gb2, 1.0)

    _, _, _, _, _, acc_a = _sup_grads(ds_a["x_test"], ds_a["y_test"], w1, b1, w2_a, b2_a)
    rep_idx = rng.choice(x_tr.shape[0], size=REPLAY_POOL_SIZE, replace=False)
    x_rep = x_tr[rep_idx]
    h1_rep_ref = np.maximum(x_rep @ w1 + b1, 0.0)

    return {
        "ds_a": ds_a,
        "ds_b": ds_b,
        "w1": w1,
        "b1": b1,
        "w2_a": w2_a,
        "b2_a": b2_a,
        "acc_a_after_a": acc_a,
        "x_rep": x_rep,
        "h1_rep_ref": h1_rep_ref,
        "target_var": max(float(np.var(h1_rep_ref)), 1e-6),
    }


def _run_task_b(method: str, ckpt: dict[str, Any], seed: int) -> dict[str, Any]:
    """Continue training on Task B from the shared Task A checkpoint."""
    rng = np.random.default_rng(int(seed) + 199)
    ds_a = ckpt["ds_a"]
    ds_b = ckpt["ds_b"]
    w1 = ckpt["w1"].copy()
    b1 = ckpt["b1"].copy()
    w2_a = ckpt["w2_a"]
    b2_a = ckpt["b2_a"]
    w2_b = rng.normal(0.0, np.sqrt(1.0 / D_HID), size=(D_HID, D_OUT))
    b2_b = np.zeros(D_OUT, dtype=np.float64)

    w_ref_vec = np.concatenate([ckpt["w1"].ravel(), ckpt["b1"].ravel()])
    x_rep = ckpt["x_rep"]
    h1_rep_ref = ckpt["h1_rep_ref"]
    target_var = ckpt["target_var"]

    opt_w1 = NestedOptimizer("adamw", w1.shape, lr=0.015, weight_decay=1e-4)
    opt_b1 = NestedOptimizer("adamw", b1.shape, lr=0.015, weight_decay=0.0)
    opt_w2_b = NestedOptimizer("adamw", w2_b.shape, lr=0.02, weight_decay=1e-4)
    opt_b2_b = NestedOptimizer("adamw", b2_b.shape, lr=0.02, weight_decay=0.0)

    stats = AdaptiveRuleStats(ema_decay=0.90, alpha_ema_decay=0.85)
    alphas: list[float] = []
    curve_a: list[float] = []
    curve_b: list[float] = []

    x_tr_b, y_tr_b = ds_b["x_train"], ds_b["y_train"]
    t_start = time.perf_counter()

    for t in range(N_STEPS_B):
        bi_b = rng.choice(x_tr_b.shape[0], size=BATCH_SIZE, replace=False)
        bi_r = rng.choice(x_rep.shape[0], size=BATCH_SIZE, replace=False)

        gw1_s, gb1_s, gw2_s, gb2_s, _, _ = _sup_grads(x_tr_b[bi_b], y_tr_b[bi_b], w1, b1, w2_b, b2_b)
        gw1_r, gb1_r, act_var, act_sparsity = _feature_consolidation_grads(
            x_rep[bi_r], h1_rep_ref[bi_r], w1, b1
        )

        s_vec = np.concatenate([gw1_s.ravel(), gb1_s.ravel()])
        r_vec = np.concatenate([gw1_r.ravel(), gb1_r.ravel()])
        st = stats.update(s_vec, r_vec)

        if method == "Supervised-AdamW":
            alpha_t = 1.0
        elif method == "Static-GSDR-0.50":
            alpha_t = 0.50
        elif method == "Practical-AGSDR-B":
            alpha_t = compute_candidate_alpha("AGSDR-B", st)
        elif method == "AGSDR-W":
            w_vec = np.concatenate([w1.ravel(), b1.ravel()])
            alpha_t = compute_weight_adaptive_alpha(st, w_vec, w_ref=w_ref_vec, weight_scale=1.5)
        elif method == "AGSDR-X":
            alpha_t = compute_activity_adaptive_alpha(
                st, act_var=act_var, act_sparsity=act_sparsity, target_var=target_var, activity_scale=0.8
            )
        else:
            raise ValueError(f"Unknown method: {method!r}")

        alphas.append(float(alpha_t))
        w1 = opt_w1.step(w1, gw1_s, gw1_r, alpha_t)
        b1 = opt_b1.step(b1, gb1_s, gb1_r, alpha_t)
        w2_b = opt_w2_b.step(w2_b, gw2_s, gw2_s, 1.0)
        b2_b = opt_b2_b.step(b2_b, gb2_s, gb2_s, 1.0)

        if (t + 1) % 10 == 0 or t == N_STEPS_B - 1:
            _, _, _, _, _, acc_a_t = _sup_grads(ds_a["x_test"], ds_a["y_test"], w1, b1, w2_a, b2_a)
            _, _, _, _, _, acc_b_t = _sup_grads(ds_b["x_test"], ds_b["y_test"], w1, b1, w2_b, b2_b)
            curve_a.append(acc_a_t)
            curve_b.append(acc_b_t)

    wall_s = time.perf_counter() - t_start
    acc_a_after_b = curve_a[-1]
    acc_b_after_b = curve_b[-1]
    forgetting = float(ckpt["acc_a_after_a"] - acc_a_after_b)
    avg_continual = 0.5 * float(acc_a_after_b + acc_b_after_b)

    return {
        "acc_a_after_a": float(ckpt["acc_a_after_a"]),
        "acc_a_after_b": float(acc_a_after_b),
        "acc_b_after_b": float(acc_b_after_b),
        "forgetting": forgetting,
        "avg_continual_acc": avg_continual,
        "mean_alpha": float(np.mean(alphas)),
        "wall_s": wall_s,
        "curve_a": curve_a,
        "curve_b": curve_b,
    }


def _mean_sem(vals: list[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return float(np.mean(arr)), float(np.std(arr, ddof=1) / np.sqrt(arr.size))


def main() -> None:
    t0 = time.time()
    methods = [
        "Supervised-AdamW",
        "Static-GSDR-0.50",
        "Practical-AGSDR-B",
        "AGSDR-W",
        "AGSDR-X",
    ]
    ckpts = {s: _train_task_a(s) for s in SEEDS}
    summary: dict[str, dict[str, Any]] = {}
    curves: dict[str, dict[str, list[float]]] = {}

    for m in methods:
        runs = [_run_task_b(m, ckpts[s], s) for s in SEEDS]
        a0_m, a0_s = _mean_sem([r["acc_a_after_a"] for r in runs])
        ab_m, ab_s = _mean_sem([r["acc_a_after_b"] for r in runs])
        bb_m, bb_s = _mean_sem([r["acc_b_after_b"] for r in runs])
        fg_m, fg_s = _mean_sem([r["forgetting"] for r in runs])
        av_m, av_s = _mean_sem([r["avg_continual_acc"] for r in runs])
        summary[m] = {
            "acc_a_after_a_mean": a0_m,
            "acc_a_after_a_sem": a0_s,
            "acc_a_retention_mean": ab_m,
            "acc_a_retention_sem": ab_s,
            "acc_b_acquisition_mean": bb_m,
            "acc_b_acquisition_sem": bb_s,
            "forgetting_mean": fg_m,
            "forgetting_sem": fg_s,
            "avg_continual_acc_mean": av_m,
            "avg_continual_acc_sem": av_s,
            "mean_alpha": float(np.mean([r["mean_alpha"] for r in runs])),
            "wall_s_mean": float(np.mean([r["wall_s"] for r in runs])),
        }
        curves[m] = {
            "curve_a_mean": np.mean([r["curve_a"] for r in runs], axis=0).tolist(),
            "curve_b_mean": np.mean([r["curve_b"] for r in runs], axis=0).tolist(),
        }

    out = {
        "schema_version": "agsdr.p4b_continual.v1",
        "architecture": f"{D_IN}->{D_HID}(ReLU)->{D_OUT} (shared encoder, task heads)",
        "unsupervised_objective": "label-free EWC-free Task A hidden-feature consolidation on unlabeled replay buffer",
        "n_steps_task_a": N_STEPS_A,
        "n_steps_task_b": N_STEPS_B,
        "batch_size": BATCH_SIZE,
        "n_seeds": len(SEEDS),
        "methods": summary,
        "runtime_s": round(time.time() - t0, 2),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")

    # 3-panel figure: A) Task A retention curve, B) Task B acquisition curve, C) Summary bars
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3), constrained_layout=True)
    cols = {
        "Supervised-AdamW": "black",
        "Static-GSDR-0.50": "#7f7f7f",
        "Practical-AGSDR-B": "#d62728",
        "AGSDR-W": "#1f77b4",
        "AGSDR-X": "#2ca02c",
    }
    x_eval = [10 * (i + 1) for i in range(len(curves["Supervised-AdamW"]["curve_a_mean"]))]

    for m in methods:
        ls = "--" if m in ("Supervised-AdamW", "Static-GSDR-0.50") else "-"
        axes[0].plot(x_eval, curves[m]["curve_a_mean"], ls=ls, color=cols[m], lw=1.8, label=m)
        axes[1].plot(x_eval, curves[m]["curve_b_mean"], ls=ls, color=cols[m], lw=1.8, label=m)

    axes[0].set_title("A. Task A Retention During Task B")
    axes[0].set_xlabel("Task B training step")
    axes[0].set_ylabel("Task A held-out accuracy")
    axes[0].set_ylim(0.25, 1.0)
    axes[0].legend(frameon=False, fontsize=7.5)

    axes[1].set_title("B. Task B Acquisition")
    axes[1].set_xlabel("Task B training step")
    axes[1].set_ylabel("Task B held-out accuracy")
    axes[1].set_ylim(0.25, 1.0)
    axes[1].legend(frameon=False, fontsize=7.5)

    ax = axes[2]
    x = np.arange(len(methods))
    w = 0.25
    ret = [summary[m]["acc_a_retention_mean"] for m in methods]
    ret_e = [summary[m]["acc_a_retention_sem"] for m in methods]
    acq = [summary[m]["acc_b_acquisition_mean"] for m in methods]
    acq_e = [summary[m]["acc_b_acquisition_sem"] for m in methods]
    avg = [summary[m]["avg_continual_acc_mean"] for m in methods]
    avg_e = [summary[m]["avg_continual_acc_sem"] for m in methods]

    ax.bar(x - w, ret, width=w, yerr=ret_e, capsize=2.0, color="#4c72b0", label="Task A Retention")
    ax.bar(x, acq, width=w, yerr=acq_e, capsize=2.0, color="#dd8452", label="Task B Acquisition")
    ax.bar(x + w, avg, width=w, yerr=avg_e, capsize=2.0, color="#55a868", label="Avg Continual")
    ax.set_xticks(x)
    ax.set_xticklabels(["AdamW", "Static-0.5", "AGSDR-B", "AGSDR-W", "AGSDR-X"], rotation=20, ha="right", fontsize=8)
    ax.set_ylim(0.0, 1.15)
    ax.set_ylabel("Accuracy (Mean ± SEM, n=5)")
    ax.set_title("C. Continual Learning Trade-off")
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")

    fig.suptitle("AGSDR-P4b: Sequential 2-Task Continual Learning (Concentric-Shell Task A -> Rotated/Shifted Task B)")
    fig.savefig(OUT_FIG, dpi=180)
    plt.close(fig)
    print(f"Wrote {OUT_JSON} and {OUT_FIG} in {out['runtime_s']:.2f}s")


if __name__ == "__main__":
    main()
