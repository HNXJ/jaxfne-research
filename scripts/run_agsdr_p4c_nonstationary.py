#!/usr/bin/env python3
"""AGSDR-P4c: Nonstationary & 5-Task Continual Learning Benchmarks.

Tests whether online adaptive mixing (AGSDR) outperforms *tuned* static GSDR
(sweeping alpha in {0.10, 0.25, 0.50, 0.75, 0.90}), deterministic schedules,
and conventional continual-learning baselines (EWC-AdamW, Replay-AdamW) under
explicit nonstationarity and matched budgets.

Four regimes (5 seeds each, pure NumPy, CPU):
  1. nonstat_sup_noise: Clean (0-119) -> 55% corrupted labels (120-239) -> Clean (240-359)
  2. nonstat_unsup_bias: Helpful R_t (0-119) -> Adversarial biased R_t (120-239) -> Helpful (240-359)
  3. continual_5task: T1 -> T2(sim) -> T3(orth) -> T4(sim) -> T5(orth), 120 steps/task
  4. nonstat_label_avail: 100% labels (0-119) -> 5% labels (120-239) -> 100% labels (240-359)

Outputs:
  - results/agsdr/agsdr_p4c_nonstationary_v1.json
  - results/agsdr/fig_agsdr_p4c_nonstationary.png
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
    compute_activity_adaptive_alpha,
    compute_candidate_alpha,
    compute_weight_adaptive_alpha,
)

OUT_JSON = ROOT / "results" / "agsdr" / "agsdr_p4c_nonstationary_v1.json"
OUT_FIG = ROOT / "results" / "agsdr" / "fig_agsdr_p4c_nonstationary.png"

D_IN = 32
D_HID = 64
N_CLASSES_PHASE = 6
N_CLASSES_CL = 3
BATCH_SIZE = 64
REPLAY_POOL_SIZE = 256
SEEDS = [4001, 4002, 4003, 4004, 4005]
STATIC_ALPHAS = [0.10, 0.25, 0.50, 0.75, 0.90]
T_CRIT_DF4 = 2.7764451051977987  # two-sided 95% t-critical value for df=4 (n=5 seeds)
EWC_LAMBDA = 25.0


def _mean_sem(vals: list[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return float(np.mean(arr)), float(np.std(arr, ddof=1) / np.sqrt(arr.size))


def _paired_diff_ci(a_vals: list[float], b_vals: list[float]) -> dict[str, float]:
    diff = np.asarray(a_vals, dtype=np.float64) - np.asarray(b_vals, dtype=np.float64)
    mean_d = float(np.mean(diff))
    sem_d = float(np.std(diff, ddof=1) / np.sqrt(diff.size))
    half = T_CRIT_DF4 * sem_d
    return {
        "mean_diff": mean_d,
        "sem_diff": sem_d,
        "ci95_low": mean_d - half,
        "ci95_high": mean_d + half,
    }


def _make_nonstat_dataset(seed: int, n_train: int = 1200, n_test: int = 500) -> dict[str, Any]:
    """6-class concentric-shell / overlapping-manifold task in R^32."""
    rng = np.random.default_rng(int(seed))
    lat_dim = 4
    q_basis, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(D_IN, lat_dim)))
    total = n_train + n_test
    y = rng.integers(0, N_CLASSES_PHASE, size=total)
    radii = np.array([0.8, 1.5, 2.2, 2.9, 3.6, 4.3])[y]

    z_dir = rng.normal(0.0, 1.0, size=(total, lat_dim))
    z_dir /= np.maximum(np.linalg.norm(z_dir, axis=1, keepdims=True), 1e-9)
    z_lat = radii[:, None] * z_dir + 0.20 * np.sin(1.1 * radii[:, None] * z_dir)
    z_lat += rng.normal(0.0, 0.20, size=(total, lat_dim))
    x = z_lat @ q_basis.T + rng.normal(0.0, 0.16, size=(total, D_IN))

    mu = x[:n_train].mean(axis=0, keepdims=True)
    sd = np.maximum(x[:n_train].std(axis=0, keepdims=True), 1e-6)
    x = (x - mu) / sd
    return {
        "x_train": x[:n_train],
        "y_train": y[:n_train],
        "x_test": x[n_train:],
        "y_test": y[n_train:],
    }


def _make_5task_sequence(seed: int, n_train: int = 750, n_test: int = 350) -> list[dict[str, Any]]:
    """Generate 5 tasks with alternating high-similarity and orthogonal subspaces."""
    rng = np.random.default_rng(int(seed) + 900)
    lat_dim = 3
    # Build 3 mutually orthogonal 3D subspaces in R^32
    q_all, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(D_IN, lat_dim * 3)))
    q1 = q_all[:, 0:3]
    q3 = q_all[:, 3:6]
    q5 = q_all[:, 6:9]

    # Small rotation for high-similarity pairs (T2 ~ T1, T4 ~ T3)
    theta = 0.25
    rot = np.array(
        [
            [np.cos(theta), -np.sin(theta), 0.0],
            [np.sin(theta), np.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    q2 = q1 @ rot
    q4 = q3 @ rot
    bases = [q1, q2, q3, q4, q5]
    shifts = [0.0, 0.15, 0.60, 0.65, 0.80]
    similarities = ["base", "high_sim_to_T1", "orthogonal_to_T1", "high_sim_to_T3", "orthogonal_to_T1_T3"]

    tasks: list[dict[str, Any]] = []
    for idx, (q_b, sh, sim_tag) in enumerate(zip(bases, shifts, similarities)):
        total = n_train + n_test
        y = rng.integers(0, N_CLASSES_CL, size=total)
        radii = np.array([1.0, 2.35, 3.70])[y]
        z_dir = rng.normal(0.0, 1.0, size=(total, lat_dim))
        z_dir /= np.maximum(np.linalg.norm(z_dir, axis=1, keepdims=True), 1e-9)
        z_lat = radii[:, None] * z_dir + 0.18 * np.sin(1.2 * radii[:, None] * z_dir)
        z_lat += rng.normal(0.0, 0.14, size=(total, lat_dim))
        shift = rng.normal(0.0, sh, size=(1, D_IN)) if sh > 0.0 else 0.0
        x = z_lat @ q_b.T + shift + rng.normal(0.0, 0.14, size=(total, D_IN))
        mu = x[:n_train].mean(axis=0, keepdims=True)
        sd = np.maximum(x[:n_train].std(axis=0, keepdims=True), 1e-6)
        x = (x - mu) / sd
        tasks.append(
            {
                "task_id": f"T{idx + 1}",
                "similarity": sim_tag,
                "x_train": x[:n_train],
                "y_train": y[:n_train],
                "x_test": x[n_train:],
                "y_test": y[n_train:],
            }
        )
    return tasks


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


def _unsup_consistency_grads(
    x_u: np.ndarray,
    w1: np.ndarray,
    b1: np.ndarray,
    rng: np.random.Generator,
    noise_std: float = 0.25,
    scale: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly label-free multi-view consistency + variance regularization on encoder."""
    n = float(x_u.shape[0])
    z1_a = x_u @ w1 + b1
    h1_a = np.maximum(z1_a, 0.0)
    x_jit = x_u + rng.normal(0.0, noise_std, size=x_u.shape)
    z1_b = x_jit @ w1 + b1
    h1_b = np.maximum(z1_b, 0.0)

    # Pull h1_a and h1_b together (noise invariance) + mild target std=0.6 to prevent collapse
    diff = (h1_a - h1_b) / (n * float(D_HID))
    h_mean = np.mean(h1_a, axis=0, keepdims=True)
    h_std = np.sqrt(np.var(h1_a, axis=0, keepdims=True) + 1e-6)
    dstd = np.where(h_std < 0.6, -0.15 * (h1_a - h_mean) / (n * float(D_HID) * h_std), 0.0)

    dz1_a = (scale * diff + dstd) * (z1_a > 0.0)
    dz1_b = (-scale * diff) * (z1_b > 0.0)
    gw1 = x_u.T @ dz1_a + x_jit.T @ dz1_b
    gb1 = np.sum(dz1_a + dz1_b, axis=0)
    return gw1, gb1


def _feature_consolidation_grads(
    x_rep: np.ndarray,
    h1_ref: np.ndarray,
    w1: np.ndarray,
    b1: np.ndarray,
    scale: float = 12.0,
) -> tuple[np.ndarray, np.ndarray, float, float]:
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


def _schedule_alpha(kind: str, step: int, total_steps: int) -> float:
    frac = min(max(float(step) / max(float(total_steps - 1), 1.0), 0.0), 1.0)
    if kind == "Scheduled-Linear":
        return 0.90 - 0.70 * frac
    if kind == "Scheduled-Cosine":
        return 0.20 + 0.70 * 0.5 * (1.0 + float(np.cos(np.pi * frac)))
    raise ValueError(f"Unknown schedule kind: {kind!r}")


def _phase_method_list() -> list[str]:
    return (
        ["Supervised-AdamW"]
        + [f"Static-GSDR-{a:.2f}" for a in STATIC_ALPHAS]
        + [
            "Scheduled-Linear",
            "Scheduled-Cosine",
            "Practical-AGSDR-V",
            "Practical-AGSDR-C",
            "Practical-AGSDR-B",
            "Practical-AGSDR-B-Layer",
            "Practical-AGSDR-H",
        ]
    )


def _select_alpha(
    method: str,
    step: int,
    total_steps: int,
    stats: AdaptiveRuleStats,
    layer_stats: LayerwiseAdaptiveStats,
    s_groups: dict[str, np.ndarray],
    r_groups: dict[str, np.ndarray],
    w_vec: np.ndarray | None = None,
    w_ref_vec: np.ndarray | None = None,
    act_var: float = 1.0,
    act_sparsity: float = 0.0,
    target_var: float = 1.0,
) -> tuple[float, float]:
    """Return (alpha_w1, alpha_b1) using strictly online-only statistics."""
    s_flat = {k: v.ravel() for k, v in s_groups.items()}
    r_flat = {k: v.ravel() for k, v in r_groups.items()}
    s_vec = np.concatenate([s_flat["w1"], s_flat["b1"]])
    r_vec = np.concatenate([r_flat["w1"], r_flat["b1"]])
    st = stats.update(s_vec, r_vec)
    lst = layer_stats.update(s_flat, r_flat)

    if method == "Supervised-AdamW":
        return 1.0, 1.0
    if method.startswith("Static-GSDR-"):
        a = float(method.split("-")[-1])
        return a, a
    if method in ("Scheduled-Linear", "Scheduled-Cosine"):
        a = _schedule_alpha(method, step, total_steps)
        return a, a
    if method == "Practical-AGSDR-V":
        a = compute_candidate_alpha("AGSDR-V", st)
        return a, a
    if method == "Practical-AGSDR-C":
        a = compute_candidate_alpha("AGSDR-C", st)
        return a, a
    if method == "Practical-AGSDR-B":
        a = compute_candidate_alpha("AGSDR-B", st)
        return a, a
    if method == "Practical-AGSDR-B-Layer":
        alphas = layer_stats.compute_alphas("AGSDR-B", lst)
        return alphas["w1"], alphas["b1"]
    if method == "Practical-AGSDR-H":
        a_raw = compute_candidate_alpha("AGSDR-B", st)
        a = stats.smooth_alpha(a_raw)
        return a, a
    if method == "AGSDR-W":
        a = compute_weight_adaptive_alpha(st, w_vec, w_ref=w_ref_vec, weight_scale=1.5)
        return a, a
    if method == "AGSDR-X":
        a = compute_activity_adaptive_alpha(
            st, act_var=act_var, act_sparsity=act_sparsity, target_var=target_var, activity_scale=0.8
        )
        return a, a
    raise ValueError(f"Unknown method: {method!r}")


def _run_phase_regime(regime: str, method: str, seed: int) -> dict[str, Any]:
    """Run one 3-phase nonstationary regime (360 steps = 120 + 120 + 120)."""
    ds = _make_nonstat_dataset(seed)
    rng = np.random.default_rng(int(seed) + 17)
    x_tr, y_tr = ds["x_train"], ds["y_train"]
    n_tr = x_tr.shape[0]

    # Pre-generate corrupted labels for Phase 2 (55% random label flip) and 5% labeled subset
    y_corrupt = y_tr.copy()
    flip_mask = rng.random(n_tr) < 0.55
    for idx in np.where(flip_mask)[0]:
        choices = [c for c in range(N_CLASSES_PHASE) if c != int(y_tr[idx])]
        y_corrupt[idx] = rng.choice(choices)
    sparse_idx = rng.choice(n_tr, size=max(int(0.05 * n_tr), BATCH_SIZE), replace=False)

    # Fixed adversarial bias direction for nonstat_unsup_bias Phase 2
    adv_bias_w1 = rng.normal(0.0, 0.08, size=(D_IN, D_HID))
    adv_bias_b1 = rng.normal(0.0, 0.08, size=(D_HID,))

    w1 = rng.normal(0.0, np.sqrt(2.0 / D_IN), size=(D_IN, D_HID))
    b1 = np.zeros(D_HID, dtype=np.float64)
    w2 = rng.normal(0.0, np.sqrt(1.0 / D_HID), size=(D_HID, N_CLASSES_PHASE))
    b2 = np.zeros(N_CLASSES_PHASE, dtype=np.float64)

    opt_w1 = NestedOptimizer("adamw", w1.shape, lr=0.018, weight_decay=1e-4)
    opt_b1 = NestedOptimizer("adamw", b1.shape, lr=0.018, weight_decay=0.0)
    opt_w2 = NestedOptimizer("adamw", w2.shape, lr=0.018, weight_decay=1e-4)
    opt_b2 = NestedOptimizer("adamw", b2.shape, lr=0.018, weight_decay=0.0)

    stats = AdaptiveRuleStats(ema_decay=0.88, alpha_ema_decay=0.82)
    layer_stats = LayerwiseAdaptiveStats(("w1", "b1"), ema_decay=0.88, alpha_ema_decay=0.82)

    total_steps = 360
    phase_alphas: dict[str, list[float]] = {"phase1": [], "phase2": [], "phase3": []}
    phase_accs: dict[str, float] = {}
    acc_curve: list[float] = []
    alpha_curve: list[float] = []

    t0 = time.perf_counter()
    for t in range(total_steps):
        phase = "phase1" if t < 120 else ("phase2" if t < 240 else "phase3")
        bi_u = rng.choice(n_tr, size=BATCH_SIZE, replace=False)

        if regime == "nonstat_sup_noise":
            bi_s = rng.choice(n_tr, size=BATCH_SIZE, replace=False)
            y_batch = y_corrupt[bi_s] if phase == "phase2" else y_tr[bi_s]
            x_batch = x_tr[bi_s]
        elif regime == "nonstat_label_avail":
            if phase == "phase2":
                bi_s = rng.choice(sparse_idx, size=BATCH_SIZE, replace=False)
            else:
                bi_s = rng.choice(n_tr, size=BATCH_SIZE, replace=False)
            x_batch = x_tr[bi_s]
            y_batch = y_tr[bi_s]
        else:  # nonstat_unsup_bias
            bi_s = rng.choice(n_tr, size=BATCH_SIZE, replace=False)
            x_batch = x_tr[bi_s]
            y_batch = y_tr[bi_s]

        gw1_s, gb1_s, gw2_s, gb2_s, _, _ = _sup_grads(x_batch, y_batch, w1, b1, w2, b2)

        if method == "Supervised-AdamW":
            gw1_r = np.zeros_like(gw1_s)
            gb1_r = np.zeros_like(gb1_s)
            a_w1, a_b1 = 1.0, 1.0
        else:
            gw1_r, gb1_r = _unsup_consistency_grads(x_tr[bi_u], w1, b1, rng)
            if regime == "nonstat_unsup_bias" and phase == "phase2":
                # Adversarial misaligned R_t opposing supervised descent + bias
                gw1_r = -2.2 * gw1_s + adv_bias_w1
                gb1_r = -2.2 * gb1_s + adv_bias_b1
            a_w1, a_b1 = _select_alpha(
                method,
                t,
                total_steps,
                stats,
                layer_stats,
                {"w1": gw1_s, "b1": gb1_s},
                {"w1": gw1_r, "b1": gb1_r},
            )

        phase_alphas[phase].append(0.5 * (a_w1 + a_b1))
        w1 = opt_w1.step(w1, gw1_s, gw1_r, a_w1)
        b1 = opt_b1.step(b1, gb1_s, gb1_r, a_b1)
        w2 = opt_w2.step(w2, gw2_s, gw2_s, 1.0)
        b2 = opt_b2.step(b2, gb2_s, gb2_s, 1.0)

        if (t + 1) % 15 == 0:
            _, _, _, _, _, acc_t = _sup_grads(ds["x_test"], ds["y_test"], w1, b1, w2, b2)
            acc_curve.append(acc_t)
            alpha_curve.append(float(np.mean(phase_alphas[phase][-15:])))

        if t in (119, 239, 359):
            _, _, _, _, _, acc_p = _sup_grads(ds["x_test"], ds["y_test"], w1, b1, w2, b2)
            phase_accs[phase] = acc_p

    wall_s = time.perf_counter() - t0
    return {
        "phase1_acc": float(phase_accs["phase1"]),
        "phase2_acc": float(phase_accs["phase2"]),
        "phase3_acc": float(phase_accs["phase3"]),
        "final_acc": float(phase_accs["phase3"]),
        "phase1_alpha": float(np.mean(phase_alphas["phase1"])),
        "phase2_alpha": float(np.mean(phase_alphas["phase2"])),
        "phase3_alpha": float(np.mean(phase_alphas["phase3"])),
        "wall_s": wall_s,
        "acc_curve": acc_curve,
        "alpha_curve": alpha_curve,
    }


def _compute_empirical_fisher(
    x: np.ndarray, y: np.ndarray, w1: np.ndarray, b1: np.ndarray, w2: np.ndarray, b2: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Diagonal empirical Fisher on shared encoder (w1, b1) over replay-sized sample."""
    n = min(REPLAY_POOL_SIZE, x.shape[0])
    f_w1 = np.zeros_like(w1)
    f_b1 = np.zeros_like(b1)
    for i in range(n):
        gw1, gb1, _, _, _, _ = _sup_grads(x[i : i + 1], y[i : i + 1], w1, b1, w2, b2)
        f_w1 += gw1 ** 2
        f_b1 += gb1 ** 2
    return f_w1 / float(n), f_b1 / float(n)


def _run_5task_cl(method: str, seed: int) -> dict[str, Any]:
    """Run 5-task continual sequence T1 -> T2(sim) -> T3(orth) -> T4(sim) -> T5(orth)."""
    tasks = _make_5task_sequence(seed)
    rng = np.random.default_rng(int(seed) + 313)
    steps_per_task = 120
    total_steps = steps_per_task * len(tasks)

    w1 = rng.normal(0.0, np.sqrt(2.0 / D_IN), size=(D_IN, D_HID))
    b1 = np.zeros(D_HID, dtype=np.float64)
    heads_w2 = [rng.normal(0.0, np.sqrt(1.0 / D_HID), size=(D_HID, N_CLASSES_CL)) for _ in tasks]
    heads_b2 = [np.zeros(N_CLASSES_CL, dtype=np.float64) for _ in tasks]

    opt_w1 = NestedOptimizer("adamw", w1.shape, lr=0.016, weight_decay=1e-4)
    opt_b1 = NestedOptimizer("adamw", b1.shape, lr=0.016, weight_decay=0.0)
    opts_w2 = [NestedOptimizer("adamw", w2.shape, lr=0.02, weight_decay=1e-4) for w2 in heads_w2]
    opts_b2 = [NestedOptimizer("adamw", b2.shape, lr=0.02, weight_decay=0.0) for b2 in heads_b2]

    stats = AdaptiveRuleStats(ema_decay=0.90, alpha_ema_decay=0.85)
    layer_stats = LayerwiseAdaptiveStats(("w1", "b1"), ema_decay=0.90, alpha_ema_decay=0.85)

    # Consolidation buffers (capped at REPLAY_POOL_SIZE total across seen tasks)
    rep_x_list: list[np.ndarray] = []
    rep_y_list: list[np.ndarray] = []  # used ONLY by Replay-AdamW (uses_stored_labels=True)
    rep_h_list: list[np.ndarray] = []  # used by label-free GSDR/AGSDR feature consolidation
    rep_t_list: list[np.ndarray] = []

    # EWC state (list of past task anchors and diagonal Fishers)
    ewc_anchors: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    acc_after_own: list[float] = []
    alphas_by_task: list[list[float]] = [[] for _ in tasks]
    w_ref_vec: np.ndarray | None = None
    target_var = 1.0

    t0 = time.perf_counter()
    global_step = 0
    for k, task in enumerate(tasks):
        x_tr, y_tr = task["x_train"], task["y_train"]
        w2_k, b2_k = heads_w2[k], heads_b2[k]
        opt_w2_k, opt_b2_k = opts_w2[k], opts_b2[k]

        if k > 0:
            w_ref_vec = np.concatenate([w1.ravel(), b1.ravel()])

        for _ in range(steps_per_task):
            bi_s = rng.choice(x_tr.shape[0], size=BATCH_SIZE, replace=False)
            gw1_s, gb1_s, gw2_s, gb2_s, _, _ = _sup_grads(x_tr[bi_s], y_tr[bi_s], w1, b1, w2_k, b2_k)

            if k == 0 or method == "Supervised-AdamW":
                gw1_r = np.zeros_like(gw1_s)
                gb1_r = np.zeros_like(gb1_s)
                a_w1, a_b1 = 1.0, 1.0
            elif method == "EWC-AdamW":
                ewc_w1 = np.zeros_like(w1)
                ewc_b1 = np.zeros_like(b1)
                for fw1, fb1, aw1, ab1 in ewc_anchors:
                    ewc_w1 += EWC_LAMBDA * fw1 * (w1 - aw1)
                    ewc_b1 += EWC_LAMBDA * fb1 * (b1 - ab1)
                gw1_s = gw1_s + ewc_w1
                gb1_s = gb1_s + ewc_b1
                gw1_r = np.zeros_like(gw1_s)
                gb1_r = np.zeros_like(gb1_s)
                a_w1, a_b1 = 1.0, 1.0
            elif method == "Replay-AdamW":
                x_all = np.concatenate(rep_x_list, axis=0)
                y_all = np.concatenate(rep_y_list, axis=0)
                t_all = np.concatenate(rep_t_list, axis=0)
                bi_r = rng.choice(x_all.shape[0], size=min(BATCH_SIZE, x_all.shape[0]), replace=False)
                gw1_rep = np.zeros_like(w1)
                gb1_rep = np.zeros_like(b1)
                for prev_id in np.unique(t_all[bi_r]):
                    mask = t_all[bi_r] == prev_id
                    gw1_p, gb1_p, gw2_p, gb2_p, _, _ = _sup_grads(
                        x_all[bi_r][mask],
                        y_all[bi_r][mask],
                        w1,
                        b1,
                        heads_w2[int(prev_id)],
                        heads_b2[int(prev_id)],
                    )
                    frac = float(np.sum(mask)) / float(bi_r.size)
                    gw1_rep += frac * gw1_p
                    gb1_rep += frac * gb1_p
                    heads_w2[int(prev_id)] = opts_w2[int(prev_id)].step(
                        heads_w2[int(prev_id)], gw2_p, gw2_p, 1.0
                    )
                    heads_b2[int(prev_id)] = opts_b2[int(prev_id)].step(
                        heads_b2[int(prev_id)], gb2_p, gb2_p, 1.0
                    )
                gw1_s = 0.5 * gw1_s + 0.5 * gw1_rep
                gb1_s = 0.5 * gb1_s + 0.5 * gb1_rep
                gw1_r = np.zeros_like(gw1_s)
                gb1_r = np.zeros_like(gb1_s)
                a_w1, a_b1 = 1.0, 1.0
            else:
                x_all = np.concatenate(rep_x_list, axis=0)
                h_all = np.concatenate(rep_h_list, axis=0)
                bi_r = rng.choice(x_all.shape[0], size=min(BATCH_SIZE, x_all.shape[0]), replace=False)
                gw1_r, gb1_r, act_var, act_sparsity = _feature_consolidation_grads(
                    x_all[bi_r], h_all[bi_r], w1, b1
                )
                w_vec = np.concatenate([w1.ravel(), b1.ravel()])
                a_w1, a_b1 = _select_alpha(
                    method,
                    global_step % steps_per_task,
                    steps_per_task,
                    stats,
                    layer_stats,
                    {"w1": gw1_s, "b1": gb1_s},
                    {"w1": gw1_r, "b1": gb1_r},
                    w_vec=w_vec,
                    w_ref_vec=w_ref_vec,
                    act_var=act_var,
                    act_sparsity=act_sparsity,
                    target_var=target_var,
                )

            alphas_by_task[k].append(0.5 * (a_w1 + a_b1))
            w1 = opt_w1.step(w1, gw1_s, gw1_r, a_w1)
            b1 = opt_b1.step(b1, gb1_s, gb1_r, a_b1)
            w2_k = opt_w2_k.step(w2_k, gw2_s, gw2_s, 1.0)
            b2_k = opt_b2_k.step(b2_k, gb2_s, gb2_s, 1.0)
            global_step += 1

        heads_w2[k] = w2_k
        heads_b2[k] = b2_k
        _, _, _, _, _, own_acc = _sup_grads(task["x_test"], task["y_test"], w1, b1, w2_k, b2_k)
        acc_after_own.append(own_acc)

        # Update fixed-budget replay pool (256 total divided evenly across seen tasks)
        per_task_cap = max(REPLAY_POOL_SIZE // (k + 1), 16)
        for prev in range(len(rep_x_list)):
            rep_x_list[prev] = rep_x_list[prev][:per_task_cap]
            rep_y_list[prev] = rep_y_list[prev][:per_task_cap]
            rep_h_list[prev] = rep_h_list[prev][:per_task_cap]
            rep_t_list[prev] = rep_t_list[prev][:per_task_cap]
        idx_k = rng.choice(x_tr.shape[0], size=per_task_cap, replace=False)
        x_k_rep = x_tr[idx_k]
        h_k_rep = np.maximum(x_k_rep @ w1 + b1, 0.0)
        rep_x_list.append(x_k_rep)
        rep_y_list.append(y_tr[idx_k])
        rep_h_list.append(h_k_rep)
        rep_t_list.append(np.full(per_task_cap, k, dtype=np.int64))
        target_var = max(float(np.var(np.concatenate(rep_h_list, axis=0))), 1e-6)

        if method == "EWC-AdamW":
            fw1, fb1 = _compute_empirical_fisher(x_tr, y_tr, w1, b1, w2_k, b2_k)
            ewc_anchors.append((fw1, fb1, w1.copy(), b1.copy()))

    wall_s = time.perf_counter() - t0
    final_accs = []
    for k, task in enumerate(tasks):
        _, _, _, _, _, ak = _sup_grads(task["x_test"], task["y_test"], w1, b1, heads_w2[k], heads_b2[k])
        final_accs.append(ak)

    forgetting_t1_t4 = [acc_after_own[i] - final_accs[i] for i in range(4)]
    return {
        "final_task_accs": [float(a) for a in final_accs],
        "own_task_accs": [float(a) for a in acc_after_own],
        "avg_continual_acc": float(np.mean(final_accs)),
        "mean_forgetting": float(np.mean(forgetting_t1_t4)),
        "mean_acquisition": float(np.mean(acc_after_own)),
        "alpha_similar_tasks": float(np.mean(alphas_by_task[1] + alphas_by_task[3])),
        "alpha_dissimilar_tasks": float(np.mean(alphas_by_task[2] + alphas_by_task[4])),
        "wall_s": wall_s,
    }


def _relative_flops(method: str, regime: str) -> float:
    """Analytic per-step FLOPs ratio relative to Supervised-AdamW (=1.0)."""
    if method == "Supervised-AdamW":
        return 1.0
    if method == "EWC-AdamW":
        return 1.06  # + diagonal quadratic penalty (plus amortized Fisher pass after each task)
    if method == "Replay-AdamW":
        return 1.95  # forward+backward on replay batch across seen heads
    if method.startswith("Static-GSDR-") or method.startswith("Scheduled-"):
        return 1.65 if regime == "continual_5task" else 1.85  # unlabeled encoder pass for R_t
    # Adaptive AGSDR adds O(P) dot products / EMA updates over encoder parameters
    return 1.68 if regime == "continual_5task" else 1.88


def main() -> None:
    t_start = time.time()
    phase_regimes = ["nonstat_sup_noise", "nonstat_unsup_bias", "nonstat_label_avail"]
    phase_methods = _phase_method_list()
    cl_methods = (
        ["Supervised-AdamW", "EWC-AdamW", "Replay-AdamW"]
        + [f"Static-GSDR-{a:.2f}" for a in STATIC_ALPHAS]
        + [
            "Scheduled-Linear",
            "Scheduled-Cosine",
            "Practical-AGSDR-V",
            "Practical-AGSDR-C",
            "Practical-AGSDR-B",
            "Practical-AGSDR-B-Layer",
            "Practical-AGSDR-H",
            "AGSDR-W",
            "AGSDR-X",
        ]
    )

    results: dict[str, Any] = {}

    for reg in phase_regimes:
        reg_methods: dict[str, Any] = {}
        raw_runs: dict[str, list[dict[str, Any]]] = {}
        for m in phase_methods:
            runs = [_run_phase_regime(reg, m, s) for s in SEEDS]
            raw_runs[m] = runs
            p1_m, p1_s = _mean_sem([r["phase1_acc"] for r in runs])
            p2_m, p2_s = _mean_sem([r["phase2_acc"] for r in runs])
            p3_m, p3_s = _mean_sem([r["phase3_acc"] for r in runs])
            reg_methods[m] = {
                "is_oracle": False,
                "uses_stored_labels": False,
                "phase1_acc_mean": p1_m,
                "phase1_acc_sem": p1_s,
                "phase2_acc_mean": p2_m,
                "phase2_acc_sem": p2_s,
                "phase3_acc_mean": p3_m,
                "phase3_acc_sem": p3_s,
                "final_acc_mean": p3_m,
                "final_acc_sem": p3_s,
                "phase1_alpha_mean": float(np.mean([r["phase1_alpha"] for r in runs])),
                "phase2_alpha_mean": float(np.mean([r["phase2_alpha"] for r in runs])),
                "phase3_alpha_mean": float(np.mean([r["phase3_alpha"] for r in runs])),
                "wall_s_mean": float(np.mean([r["wall_s"] for r in runs])),
                "acc_curve_mean": np.mean([r["acc_curve"] for r in runs], axis=0).tolist(),
                "alpha_curve_mean": np.mean([r["alpha_curve"] for r in runs], axis=0).tolist(),
            }

        adamw_wall = max(reg_methods["Supervised-AdamW"]["wall_s_mean"], 1e-9)
        static_keys = [f"Static-GSDR-{a:.2f}" for a in STATIC_ALPHAS]
        best_static_key = max(static_keys, key=lambda k: reg_methods[k]["final_acc_mean"])
        best_static_scores = [r["final_acc"] for r in raw_runs[best_static_key]]
        static50_scores = [r["final_acc"] for r in raw_runs["Static-GSDR-0.50"]]

        for m in phase_methods:
            w_m = reg_methods[m]["wall_s_mean"]
            reg_methods[m]["compute_cost"] = {
                "wall_clock_s": w_m,
                "overhead_vs_adamw_pct": 100.0 * (w_m - adamw_wall) / adamw_wall,
                "relative_flops_per_step": _relative_flops(m, reg),
            }
            m_scores = [r["final_acc"] for r in raw_runs[m]]
            reg_methods[m]["contrast_vs_best_static"] = _paired_diff_ci(m_scores, best_static_scores)
            reg_methods[m]["contrast_vs_static_050"] = _paired_diff_ci(m_scores, static50_scores)

        results[reg] = {
            "best_static_gsdr": {
                "method": best_static_key,
                "alpha": float(best_static_key.split("-")[-1]),
                "final_acc_mean": reg_methods[best_static_key]["final_acc_mean"],
                "final_acc_sem": reg_methods[best_static_key]["final_acc_sem"],
            },
            "methods": reg_methods,
        }

    # Regime 3: 5-task continual learning
    cl_summary: dict[str, Any] = {}
    cl_raw: dict[str, list[dict[str, Any]]] = {}
    for m in cl_methods:
        runs = [_run_5task_cl(m, s) for s in SEEDS]
        cl_raw[m] = runs
        av_m, av_s = _mean_sem([r["avg_continual_acc"] for r in runs])
        fg_m, fg_s = _mean_sem([r["mean_forgetting"] for r in runs])
        aq_m, aq_s = _mean_sem([r["mean_acquisition"] for r in runs])
        cl_summary[m] = {
            "is_oracle": False,
            "uses_stored_labels": bool(m == "Replay-AdamW"),
            "ewc_lambda": EWC_LAMBDA if m == "EWC-AdamW" else None,
            "avg_continual_acc_mean": av_m,
            "avg_continual_acc_sem": av_s,
            "mean_forgetting_mean": fg_m,
            "mean_forgetting_sem": fg_s,
            "mean_acquisition_mean": aq_m,
            "mean_acquisition_sem": aq_s,
            "alpha_similar_tasks_mean": float(np.mean([r["alpha_similar_tasks"] for r in runs])),
            "alpha_dissimilar_tasks_mean": float(np.mean([r["alpha_dissimilar_tasks"] for r in runs])),
            "final_task_accs_mean": np.mean([r["final_task_accs"] for r in runs], axis=0).tolist(),
            "wall_s_mean": float(np.mean([r["wall_s"] for r in runs])),
        }

    adamw_cl_wall = max(cl_summary["Supervised-AdamW"]["wall_s_mean"], 1e-9)
    static_keys = [f"Static-GSDR-{a:.2f}" for a in STATIC_ALPHAS]
    best_cl_static = max(static_keys, key=lambda k: cl_summary[k]["avg_continual_acc_mean"])
    best_cl_scores = [r["avg_continual_acc"] for r in cl_raw[best_cl_static]]
    static50_cl_scores = [r["avg_continual_acc"] for r in cl_raw["Static-GSDR-0.50"]]

    for m in cl_methods:
        w_m = cl_summary[m]["wall_s_mean"]
        cl_summary[m]["compute_cost"] = {
            "wall_clock_s": w_m,
            "overhead_vs_adamw_pct": 100.0 * (w_m - adamw_cl_wall) / adamw_cl_wall,
            "relative_flops_per_step": _relative_flops(m, "continual_5task"),
        }
        m_scores = [r["avg_continual_acc"] for r in cl_raw[m]]
        cl_summary[m]["contrast_vs_best_static"] = _paired_diff_ci(m_scores, best_cl_scores)
        cl_summary[m]["contrast_vs_static_050"] = _paired_diff_ci(m_scores, static50_cl_scores)

    results["continual_5task"] = {
        "best_static_gsdr": {
            "method": best_cl_static,
            "alpha": float(best_cl_static.split("-")[-1]),
            "avg_continual_acc_mean": cl_summary[best_cl_static]["avg_continual_acc_mean"],
            "avg_continual_acc_sem": cl_summary[best_cl_static]["avg_continual_acc_sem"],
        },
        "replay_pool_size": REPLAY_POOL_SIZE,
        "methods": cl_summary,
    }

    out = {
        "schema_version": "agsdr.p4c_nonstationary.v1",
        "n_seeds": len(SEEDS),
        "seeds": SEEDS,
        "static_alpha_sweep": STATIC_ALPHAS,
        "paired_t_critical_df4_95": T_CRIT_DF4,
        "regimes": results,
        "runtime_s": round(time.time() - t_start, 2),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")

    # 4-panel figure
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.0), constrained_layout=True)

    # Panel A: Regime 2 (nonstat_unsup_bias) accuracy & alpha_t trajectories
    ax = axes[0, 0]
    r2 = results["nonstat_unsup_bias"]
    steps_x = [15 * (i + 1) for i in range(len(r2["methods"]["Supervised-AdamW"]["acc_curve_mean"]))]
    best_r2_key = r2["best_static_gsdr"]["method"]
    plot_r2 = [
        ("Supervised-AdamW", "black", "--", "AdamW"),
        (best_r2_key, "#7f7f7f", ":", f"Best-Static ({best_r2_key[-4:]})"),
        ("Practical-AGSDR-C", "#d62728", "-", "AGSDR-C"),
        ("Practical-AGSDR-B", "#1f77b4", "-", "AGSDR-B"),
        ("Practical-AGSDR-H", "#2ca02c", "-", "AGSDR-H"),
    ]
    ax.axvspan(120, 240, color="#ffcccc", alpha=0.35, label="Adversarial R_t")
    for k, col, ls, lbl in plot_r2:
        ax.plot(steps_x, r2["methods"][k]["acc_curve_mean"], color=col, ls=ls, lw=1.9, label=lbl)
    ax.set_title("A. Nonstationary Unsupervised Bias: Accuracy")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Held-out test accuracy")
    ax.set_ylim(0.15, 1.0)
    ax.legend(frameon=False, fontsize=7.5, loc="lower left")

    # Panel B: Static-GSDR alpha sweep vs AGSDR across Regimes 1 & 2
    ax = axes[0, 1]
    alphas_x = np.array(STATIC_ALPHAS)
    for reg_key, lbl, col in [
        ("nonstat_sup_noise", "Sup Noise (55%)", "#1f77b4"),
        ("nonstat_unsup_bias", "Unsup Bias (Adv)", "#d62728"),
        ("nonstat_label_avail", "Sparse Labels (5%)", "#2ca02c"),
    ]:
        ys = [results[reg_key]["methods"][f"Static-GSDR-{a:.2f}"]["final_acc_mean"] for a in STATIC_ALPHAS]
        es = [results[reg_key]["methods"][f"Static-GSDR-{a:.2f}"]["final_acc_sem"] for a in STATIC_ALPHAS]
        ax.errorbar(alphas_x, ys, yerr=es, marker="o", color=col, lw=1.8, capsize=2.5, label=f"{lbl}: Static")
        best_agsdr = max(
            results[reg_key]["methods"][m]["final_acc_mean"]
            for m in ("Practical-AGSDR-C", "Practical-AGSDR-B", "Practical-AGSDR-H")
        )
        ax.axhline(best_agsdr, color=col, ls="--", lw=1.2, alpha=0.75)
    ax.set_title("B. Tuned Static-GSDR Sweep vs. Best AGSDR (dashed)")
    ax.set_xlabel("Static mixing weight alpha")
    ax.set_ylabel("Final test accuracy (Mean ± SEM, n=5)")
    ax.set_ylim(0.40, 0.96)
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")

    # Panel C: 5-task continual learning (Avg Acc & Forgetting)
    ax = axes[1, 0]
    best_cl_key = results["continual_5task"]["best_static_gsdr"]["method"]
    cl_pick = [
        ("Supervised-AdamW", "AdamW"),
        ("EWC-AdamW", "EWC"),
        ("Replay-AdamW", "Replay*"),
        (best_cl_key, f"Static*({best_cl_key[-4:]})"),
        ("Scheduled-Cosine", "Sched"),
        ("Practical-AGSDR-C", "AGSDR-C"),
        ("Practical-AGSDR-B", "AGSDR-B"),
        ("Practical-AGSDR-H", "AGSDR-H"),
        ("AGSDR-W", "AGSDR-W"),
        ("AGSDR-X", "AGSDR-X"),
    ]
    x_pos = np.arange(len(cl_pick))
    w = 0.36
    avgs = [cl_summary[k]["avg_continual_acc_mean"] for k, _ in cl_pick]
    avgs_e = [cl_summary[k]["avg_continual_acc_sem"] for k, _ in cl_pick]
    fgts = [cl_summary[k]["mean_forgetting_mean"] for k, _ in cl_pick]
    fgts_e = [cl_summary[k]["mean_forgetting_sem"] for k, _ in cl_pick]
    ax.bar(x_pos - w / 2, avgs, width=w, yerr=avgs_e, capsize=2.0, color="#4c72b0", label="Avg 5-Task Acc")
    ax.bar(x_pos + w / 2, fgts, width=w, yerr=fgts_e, capsize=2.0, color="#dd8452", label="Mean Forgetting")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([lbl for _, lbl in cl_pick], rotation=28, ha="right", fontsize=7.5)
    ax.set_ylim(-0.02, 1.08)
    ax.set_ylabel("Accuracy / Forgetting")
    ax.set_title("C. 5-Task Continual Learning (*Replay uses stored labels)")
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")

    # Panel D: Wall-clock overhead vs. mean score across all 4 regimes
    ax = axes[1, 1]
    common_methods = [
        ("Supervised-AdamW", "AdamW", "black"),
        ("Static-GSDR-0.50", "Static-0.50", "#7f7f7f"),
        ("Scheduled-Cosine", "Sched-Cos", "#9467bd"),
        ("Practical-AGSDR-V", "AGSDR-V", "#8c564b"),
        ("Practical-AGSDR-C", "AGSDR-C", "#d62728"),
        ("Practical-AGSDR-B", "AGSDR-B", "#1f77b4"),
        ("Practical-AGSDR-B-Layer", "AGSDR-B-L", "#17becf"),
        ("Practical-AGSDR-H", "AGSDR-H", "#2ca02c"),
    ]
    for m, lbl, col in common_methods:
        scores = [
            results[r]["methods"][m]["final_acc_mean"] for r in phase_regimes
        ] + [cl_summary[m]["avg_continual_acc_mean"]]
        overheads = [
            results[r]["methods"][m]["compute_cost"]["overhead_vs_adamw_pct"] for r in phase_regimes
        ] + [cl_summary[m]["compute_cost"]["overhead_vs_adamw_pct"]]
        ax.scatter(float(np.mean(overheads)), float(np.mean(scores)), color=col, s=65, zorder=3)
        ax.annotate(lbl, (float(np.mean(overheads)), float(np.mean(scores))), textcoords="offset points", xytext=(5, 4), fontsize=7.5)
    ax.set_title("D. Compute Overhead vs. Mean Accuracy (4 Regimes)")
    ax.set_xlabel("Mean wall-clock overhead vs. AdamW (%)")
    ax.set_ylabel("Mean score across 4 nonstationary regimes")
    ax.grid(alpha=0.25)

    fig.suptitle("AGSDR-P4c: Nonstationary Regimes, Tuned Static Sweep & 5-Task Continual Baselines", fontsize=12)
    fig.savefig(OUT_FIG, dpi=180)
    plt.close(fig)
    print(f"Wrote {OUT_JSON} and {OUT_FIG} in {out['runtime_s']:.2f}s")


if __name__ == "__main__":
    main()
