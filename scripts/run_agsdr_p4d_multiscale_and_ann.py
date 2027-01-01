#!/usr/bin/env python3
"""AGSDR-P4d: Compute/Wall-Time-Matched Baselines, Multiscale K-Step Adaptation,
Unseen Regime Transitions, and Conventional ANN Benchmarks.

Pure NumPy/CPU, 5 held-out seeds [5001..5005], zero oracle leakage.
Addresses:
  1. Compute-matched (FLOPs-matched extra steps) and wall-time-matched comparisons
     against AdamW, SGD (momentum=0.9), and tuned Static-GSDR (alpha sweep).
  2. Multiscale adaptation updating alpha_t every K steps (K in {1, 5, 10, 20})
     via `MultiscaleAdaptiveController`.
  3. Unseen 4-phase regime transition (`5% sparse -> adversarial R_t -> 50% label noise -> clean`)
     and two conventional ANN benchmarks:
     - `conventional_ann_moons_sparse` / `conventional_ann_moons_corrupt`:
       nonlinear Two-Moons in R^16 (2 manifold dims + 14 nuisance noise dims)
     - `conventional_ann_digits_clean` / `conventional_ann_digits_sparse`:
       64-dim (8x8) 10-class stroke-jittered digit-prototype classification

Outputs:
  - results/agsdr/agsdr_p4d_multiscale_and_ann_v1.json
  - results/agsdr/fig_agsdr_p4d_multiscale_and_ann.png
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
    MultiscaleAdaptiveController,
    NestedOptimizer,
    compute_candidate_alpha,
)

OUT_JSON = ROOT / "results" / "agsdr" / "agsdr_p4d_multiscale_and_ann_v1.json"
OUT_FIG = ROOT / "results" / "agsdr" / "fig_agsdr_p4d_multiscale_and_ann.png"

SEEDS = [5001, 5002, 5003, 5004, 5005]
STATIC_ALPHAS = [0.10, 0.25, 0.50, 0.75, 0.90]
K_INTERVALS = [1, 5, 10, 20]
T_CRIT_DF4 = 2.7764451051977987
BATCH_SIZE = 64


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


def _make_moons_dataset(seed: int, n_train: int = 1000, n_test: int = 400, d_in: int = 16) -> dict[str, Any]:
    """Conventional Two-Moons nonlinear manifold embedded in R^16 with nuisance dims."""
    rng = np.random.default_rng(int(seed))
    total = n_train + n_test
    n0 = total // 2
    n1 = total - n0
    t0 = rng.uniform(0.0, np.pi, size=n0)
    t1 = rng.uniform(0.0, np.pi, size=n1)
    x0 = np.stack([np.cos(t0), np.sin(t0)], axis=1)
    x1 = np.stack([1.0 - np.cos(t1), 0.5 - np.sin(t1)], axis=1)
    x_2d = np.vstack([x0, x1]) + rng.normal(0.0, 0.16, size=(total, 2))
    y = np.concatenate([np.zeros(n0, dtype=np.int64), np.ones(n1, dtype=np.int64)])

    perm = rng.permutation(total)
    x_2d = x_2d[perm]
    y = y[perm]

    # Embed 2D manifold via random orthonormal projection + 14 nuisance noise dims
    q_proj, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(d_in, 2)))
    x = x_2d @ q_proj.T + rng.normal(0.0, 0.25, size=(total, d_in))
    mu = x[:n_train].mean(axis=0, keepdims=True)
    sd = np.maximum(x[:n_train].std(axis=0, keepdims=True), 1e-6)
    x = (x - mu) / sd
    return {
        "x_train": x[:n_train],
        "y_train": y[:n_train],
        "x_test": x[n_train:],
        "y_test": y[n_train:],
        "d_in": d_in,
        "d_hid": 48,
        "d_out": 2,
    }


def _make_digits8x8_dataset(seed: int, n_train: int = 1000, n_test: int = 400) -> dict[str, Any]:
    """Conventional 64-dim (8x8) 10-class image-patch benchmark with spatial jitter."""
    rng = np.random.default_rng(int(seed) + 700)
    # 10 deterministic 8x8 stroke templates (0..9 stylized bitmaps)
    templates = np.zeros((10, 8, 8), dtype=np.float64)
    templates[0, 1:7, 2] = 1.0
    templates[0, 1:7, 5] = 1.0
    templates[0, 1, 2:6] = 1.0
    templates[0, 6, 2:6] = 1.0
    templates[1, 1:7, 4] = 1.0
    templates[1, 2, 3] = 1.0
    templates[1, 6, 2:6] = 1.0
    templates[2, 1, 2:6] = 1.0
    templates[2, 1:4, 5] = 1.0
    templates[2, 3, 2:6] = 1.0
    templates[2, 3:7, 2] = 1.0
    templates[2, 6, 2:6] = 1.0
    templates[3, 1, 2:6] = 1.0
    templates[3, 3, 2:6] = 1.0
    templates[3, 6, 2:6] = 1.0
    templates[3, 1:7, 5] = 1.0
    templates[4, 1:4, 2] = 1.0
    templates[4, 3, 2:6] = 1.0
    templates[4, 1:7, 5] = 1.0
    templates[5, 1, 2:6] = 1.0
    templates[5, 1:4, 2] = 1.0
    templates[5, 3, 2:6] = 1.0
    templates[5, 3:7, 5] = 1.0
    templates[5, 6, 2:6] = 1.0
    templates[6, 1:7, 2] = 1.0
    templates[6, 1, 2:6] = 1.0
    templates[6, 3, 2:6] = 1.0
    templates[6, 3:7, 5] = 1.0
    templates[6, 6, 2:6] = 1.0
    templates[7, 1, 2:6] = 1.0
    templates[7, 1:7, 5] = 1.0
    templates[7, 4, 4] = 1.0
    templates[8, 1:7, 2] = 1.0
    templates[8, 1:7, 5] = 1.0
    templates[8, 1, 2:6] = 1.0
    templates[8, 3, 2:6] = 1.0
    templates[8, 6, 2:6] = 1.0
    templates[9, 1:4, 2] = 1.0
    templates[9, 1:7, 5] = 1.0
    templates[9, 1, 2:6] = 1.0
    templates[9, 3, 2:6] = 1.0
    templates[9, 6, 2:6] = 1.0

    total = n_train + n_test
    y = rng.integers(0, 10, size=total)
    imgs = np.zeros((total, 8, 8), dtype=np.float64)
    for i in range(total):
        base = templates[y[i]]
        dx = int(rng.integers(-1, 2))
        dy = int(rng.integers(-1, 2))
        shifted = np.roll(np.roll(base, dx, axis=0), dy, axis=1)
        scale = rng.uniform(0.7, 1.3)
        imgs[i] = scale * shifted + rng.normal(0.0, 0.38, size=(8, 8))
    x = imgs.reshape(total, 64)
    mu = x[:n_train].mean(axis=0, keepdims=True)
    sd = np.maximum(x[:n_train].std(axis=0, keepdims=True), 1e-6)
    x = (x - mu) / sd
    return {
        "x_train": x[:n_train],
        "y_train": y[:n_train],
        "x_test": x[n_train:],
        "y_test": y[n_train:],
        "d_in": 64,
        "d_hid": 96,
        "d_out": 10,
    }


def _sup_grads(
    x: np.ndarray, y: np.ndarray, w1: np.ndarray, b1: np.ndarray, w2: np.ndarray, b2: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    n = float(x.shape[0])
    z1 = x @ w1 + b1
    h1 = np.maximum(z1, 0.0)
    logits = h1 @ w2 + b2
    logits = logits - np.max(logits, axis=1, keepdims=True)
    exp_l = np.exp(logits)
    probs = exp_l / np.sum(exp_l, axis=1, keepdims=True)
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
    return gw1, gb1, gw2, gb2, acc


def _unsup_consistency_grads(
    x_u: np.ndarray, w1: np.ndarray, b1: np.ndarray, rng: np.random.Generator, scale: float = 2.0
) -> tuple[np.ndarray, np.ndarray]:
    n = float(x_u.shape[0])
    d_hid = float(w1.shape[1])
    z1_a = x_u @ w1 + b1
    h1_a = np.maximum(z1_a, 0.0)
    x_jit = x_u + rng.normal(0.0, 0.25, size=x_u.shape)
    z1_b = x_jit @ w1 + b1
    h1_b = np.maximum(z1_b, 0.0)

    diff = (h1_a - h1_b) / (n * d_hid)
    h_mean = np.mean(h1_a, axis=0, keepdims=True)
    h_std = np.sqrt(np.var(h1_a, axis=0, keepdims=True) + 1e-6)
    dstd = np.where(h_std < 0.6, -0.15 * (h1_a - h_mean) / (n * d_hid * h_std), 0.0)

    dz1_a = (scale * diff + dstd) * (z1_a > 0.0)
    dz1_b = (-scale * diff) * (z1_b > 0.0)
    gw1 = x_u.T @ dz1_a + x_jit.T @ dz1_b
    gb1 = np.sum(dz1_a + dz1_b, axis=0)
    return gw1, gb1


def _run_benchmark(
    benchmark: str,
    method: str,
    seed: int,
    target_wall_s: float | None = None,
) -> dict[str, Any]:
    """Run one benchmark arm with fixed steps, FLOPs-matched steps, or wall-time budget."""
    if benchmark == "unseen_transition_schedule":
        ds = _make_moons_dataset(seed, d_in=24)
        ds["d_hid"] = 64
        base_steps = 400
    elif benchmark in ("conventional_ann_moons_sparse", "conventional_ann_moons_corrupt"):
        ds = _make_moons_dataset(seed, d_in=16)
        base_steps = 300
    elif benchmark in ("conventional_ann_digits_clean", "conventional_ann_digits_sparse"):
        ds = _make_digits8x8_dataset(seed)
        base_steps = 300
    else:
        raise ValueError(f"Unknown benchmark: {benchmark!r}")

    d_in, d_hid, d_out = ds["d_in"], ds["d_hid"], ds["d_out"]
    x_tr, y_tr = ds["x_train"], ds["y_train"]
    n_tr = x_tr.shape[0]
    rng = np.random.default_rng(int(seed) + 33)

    y_corrupt = y_tr.copy()
    flip_rate = 0.50 if benchmark == "unseen_transition_schedule" else 0.35
    flip_mask = rng.random(n_tr) < flip_rate
    for idx in np.where(flip_mask)[0]:
        choices = [c for c in range(d_out) if c != int(y_tr[idx])]
        y_corrupt[idx] = rng.choice(choices)
    sparse_idx = rng.choice(n_tr, size=max(int(0.08 * n_tr), BATCH_SIZE), replace=False)

    adv_bias_w1 = rng.normal(0.0, 0.08, size=(d_in, d_hid))
    adv_bias_b1 = rng.normal(0.0, 0.08, size=(d_hid,))

    w1 = rng.normal(0.0, np.sqrt(2.0 / d_in), size=(d_in, d_hid))
    b1 = np.zeros(d_hid, dtype=np.float64)
    w2 = rng.normal(0.0, np.sqrt(1.0 / d_hid), size=(d_hid, d_out))
    b2 = np.zeros(d_out, dtype=np.float64)

    use_sgd = method.startswith("Supervised-SGD")
    opt_kind = "sgd" if use_sgd else "adamw"
    lr = 0.06 if use_sgd else 0.018
    mom = 0.9 if use_sgd else 0.0
    wd = 1e-4

    opt_w1 = NestedOptimizer(opt_kind, w1.shape, lr=lr, momentum=mom, weight_decay=wd)
    opt_b1 = NestedOptimizer(opt_kind, b1.shape, lr=lr, momentum=mom, weight_decay=0.0)
    opt_w2 = NestedOptimizer(opt_kind, w2.shape, lr=lr, momentum=mom, weight_decay=wd)
    opt_b2 = NestedOptimizer(opt_kind, b2.shape, lr=lr, momentum=mom, weight_decay=0.0)

    # Determine step count (compute-matched gives pure AdamW/SGD 1.85x steps)
    is_flops_matched = method.endswith("-FLOPsMatched")
    is_wall_matched = method.endswith("-WallMatched")
    total_steps = int(round(1.85 * base_steps)) if is_flops_matched else base_steps
    if is_wall_matched:
        total_steps = 4 * base_steps  # upper bound; exits on wall-clock budget

    k_interval = 1
    if method.startswith("Multiscale-AGSDR-H-K"):
        k_interval = int(method.split("K")[-1])
    ms_ctrl = MultiscaleAdaptiveController(mode="AGSDR-H", update_interval=k_interval, ema_decay=0.88, alpha_ema_decay=0.82)
    layer_stats = LayerwiseAdaptiveStats(("w1", "b1"), ema_decay=0.88, alpha_ema_decay=0.82)
    stats_c = AdaptiveRuleStats(ema_decay=0.88, alpha_ema_decay=0.82)

    alphas: list[float] = []
    t0 = time.perf_counter()
    steps_run = 0

    for t in range(total_steps):
        if is_wall_matched and target_wall_s is not None and (time.perf_counter() - t0) >= target_wall_s:
            break
        steps_run += 1

        # Select batch according to benchmark / unseen phase
        if benchmark == "unseen_transition_schedule":
            # Map effective progress onto 4 unseen phases: Sparse -> Adversarial R_t -> 50% Noise -> Clean
            if is_wall_matched and target_wall_s is not None:
                phase_frac = min((time.perf_counter() - t0) / max(target_wall_s, 1e-9), 0.9999)
            else:
                phase_frac = float(t) / float(max(total_steps, 1))
            if phase_frac < 0.25:
                bi_s = rng.choice(sparse_idx, size=BATCH_SIZE, replace=False)
                x_b, y_b = x_tr[bi_s], y_tr[bi_s]
                adv_r = False
            elif phase_frac < 0.50:
                bi_s = rng.choice(n_tr, size=BATCH_SIZE, replace=False)
                x_b, y_b = x_tr[bi_s], y_tr[bi_s]
                adv_r = True
            elif phase_frac < 0.75:
                bi_s = rng.choice(n_tr, size=BATCH_SIZE, replace=False)
                x_b, y_b = x_tr[bi_s], y_corrupt[bi_s]
                adv_r = False
            else:
                bi_s = rng.choice(n_tr, size=BATCH_SIZE, replace=False)
                x_b, y_b = x_tr[bi_s], y_tr[bi_s]
                adv_r = False
        elif benchmark in ("conventional_ann_moons_sparse", "conventional_ann_digits_sparse"):
            bi_s = rng.choice(sparse_idx, size=BATCH_SIZE, replace=False)
            x_b, y_b = x_tr[bi_s], y_tr[bi_s]
            adv_r = False
        elif benchmark == "conventional_ann_moons_corrupt":
            bi_s = rng.choice(n_tr, size=BATCH_SIZE, replace=False)
            x_b, y_b = x_tr[bi_s], y_corrupt[bi_s]
            adv_r = False
        else:  # clean
            bi_s = rng.choice(n_tr, size=BATCH_SIZE, replace=False)
            x_b, y_b = x_tr[bi_s], y_tr[bi_s]
            adv_r = False

        gw1_s, gb1_s, gw2_s, gb2_s, _ = _sup_grads(x_b, y_b, w1, b1, w2, b2)

        if method.startswith("Supervised-"):
            gw1_r = np.zeros_like(gw1_s)
            gb1_r = np.zeros_like(gb1_s)
            a_w1, a_b1 = 1.0, 1.0
        else:
            bi_u = rng.choice(n_tr, size=BATCH_SIZE, replace=False)
            gw1_r, gb1_r = _unsup_consistency_grads(x_tr[bi_u], w1, b1, rng)
            if adv_r:
                gw1_r = -2.2 * gw1_s + adv_bias_w1
                gb1_r = -2.2 * gb1_s + adv_bias_b1

            if method.startswith("Static-GSDR-"):
                a = float(method.split("-")[-1])
                a_w1, a_b1 = a, a
            elif method.startswith("Multiscale-AGSDR-H-K"):
                s_vec = np.concatenate([gw1_s.ravel(), gb1_s.ravel()])
                r_vec = np.concatenate([gw1_r.ravel(), gb1_r.ravel()])
                a = ms_ctrl.step_alpha(s_vec, r_vec)
                a_w1, a_b1 = a, a
            elif method == "Practical-AGSDR-B-Layer":
                lst = layer_stats.update({"w1": gw1_s.ravel(), "b1": gb1_s.ravel()}, {"w1": gw1_r.ravel(), "b1": gb1_r.ravel()})
                al = layer_stats.compute_alphas("AGSDR-B", lst)
                a_w1, a_b1 = al["w1"], al["b1"]
            elif method == "Practical-AGSDR-C":
                s_vec = np.concatenate([gw1_s.ravel(), gb1_s.ravel()])
                r_vec = np.concatenate([gw1_r.ravel(), gb1_r.ravel()])
                st = stats_c.update(s_vec, r_vec)
                a = compute_candidate_alpha("AGSDR-C", st)
                a_w1, a_b1 = a, a
            else:
                raise ValueError(f"Unknown method: {method!r}")

        alphas.append(0.5 * (a_w1 + a_b1))
        w1 = opt_w1.step(w1, gw1_s, gw1_r, a_w1)
        b1 = opt_b1.step(b1, gb1_s, gb1_r, a_b1)
        w2 = opt_w2.step(w2, gw2_s, gw2_s, 1.0)
        b2 = opt_b2.step(b2, gb2_s, gb2_s, 1.0)

    wall_s = time.perf_counter() - t0
    _, _, _, _, final_acc = _sup_grads(ds["x_test"], ds["y_test"], w1, b1, w2, b2)
    return {
        "final_acc": float(final_acc),
        "mean_alpha": float(np.mean(alphas)),
        "wall_s": float(wall_s),
        "steps_run": int(steps_run),
        "alpha_updates": int(ms_ctrl.alpha_updates if method.startswith("Multiscale-AGSDR-H-K") else steps_run),
    }


def _relative_flops(method: str) -> float:
    if method in ("Supervised-AdamW", "Supervised-SGD"):
        return 1.0
    if method.endswith("-FLOPsMatched"):
        return 1.85  # 1.85x steps at 1.0x cost/step = compute-matched total FLOPs
    if method.endswith("-WallMatched"):
        return 1.0  # per-step FLOPs; total FLOPs matched by wall clock
    if method.startswith("Static-GSDR-"):
        return 1.85
    if method.startswith("Multiscale-AGSDR-H-K"):
        k = int(method.split("K")[-1])
        return 1.85 + 0.03 / float(k)
    return 1.88


def main() -> None:
    t0 = time.time()
    benchmarks = [
        "unseen_transition_schedule",
        "conventional_ann_moons_sparse",
        "conventional_ann_moons_corrupt",
        "conventional_ann_digits_clean",
        "conventional_ann_digits_sparse",
    ]
    fixed_methods = (
        ["Supervised-AdamW", "Supervised-SGD", "Supervised-AdamW-FLOPsMatched", "Supervised-SGD-FLOPsMatched"]
        + [f"Static-GSDR-{a:.2f}" for a in STATIC_ALPHAS]
        + [f"Multiscale-AGSDR-H-K{k}" for k in K_INTERVALS]
        + ["Practical-AGSDR-B-Layer", "Practical-AGSDR-C"]
    )
    wall_methods = ["Supervised-AdamW-WallMatched", "Supervised-SGD-WallMatched"]

    out_benchmarks: dict[str, Any] = {}
    for bm in benchmarks:
        bm_methods: dict[str, Any] = {}
        raw: dict[str, list[dict[str, Any]]] = {}
        for m in fixed_methods:
            runs = [_run_benchmark(bm, m, s) for s in SEEDS]
            raw[m] = runs

        # Wall-time target = mean wall_s of Multiscale-AGSDR-H-K1
        target_wall = float(np.mean([r["wall_s"] for r in raw["Multiscale-AGSDR-H-K1"]]))
        for m in wall_methods:
            runs = [_run_benchmark(bm, m, s, target_wall_s=target_wall) for s in SEEDS]
            raw[m] = runs

        all_m = fixed_methods + wall_methods
        adamw_wall = max(float(np.mean([r["wall_s"] for r in raw["Supervised-AdamW"]])), 1e-9)

        for m in all_m:
            runs = raw[m]
            acc_m, acc_s = _mean_sem([r["final_acc"] for r in runs])
            w_m = float(np.mean([r["wall_s"] for r in runs]))
            bm_methods[m] = {
                "is_oracle": False,
                "acc_mean": acc_m,
                "acc_sem": acc_s,
                "mean_alpha": float(np.mean([r["mean_alpha"] for r in runs])),
                "steps_run_mean": float(np.mean([r["steps_run"] for r in runs])),
                "alpha_updates_mean": float(np.mean([r["alpha_updates"] for r in runs])),
                "compute_cost": {
                    "wall_clock_s": w_m,
                    "overhead_vs_adamw_pct": 100.0 * (w_m - adamw_wall) / adamw_wall,
                    "relative_total_flops": _relative_flops(m),
                },
            }

        static_keys = [f"Static-GSDR-{a:.2f}" for a in STATIC_ALPHAS]
        best_static_key = max(static_keys, key=lambda k: bm_methods[k]["acc_mean"])
        best_static_scores = [r["final_acc"] for r in raw[best_static_key]]
        flops_adamw_scores = [r["final_acc"] for r in raw["Supervised-AdamW-FLOPsMatched"]]
        for m in all_m:
            m_scores = [r["final_acc"] for r in raw[m]]
            bm_methods[m]["contrast_vs_best_static"] = _paired_diff_ci(m_scores, best_static_scores)
            bm_methods[m]["contrast_vs_adamw_flops_matched"] = _paired_diff_ci(m_scores, flops_adamw_scores)

        out_benchmarks[bm] = {
            "best_static_gsdr": {
                "method": best_static_key,
                "alpha": float(best_static_key.split("-")[-1]),
                "acc_mean": bm_methods[best_static_key]["acc_mean"],
                "acc_sem": bm_methods[best_static_key]["acc_sem"],
            },
            "methods": bm_methods,
        }

    out = {
        "schema_version": "agsdr.p4d_multiscale_and_ann.v1",
        "n_seeds": len(SEEDS),
        "seeds": SEEDS,
        "k_intervals": K_INTERVALS,
        "static_alpha_sweep": STATIC_ALPHAS,
        "benchmarks": out_benchmarks,
        "runtime_s": round(time.time() - t0, 2),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")

    # 3-panel summary figure
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.4), constrained_layout=True)

    # Panel A: Multiscale K-step overhead vs. 5-benchmark mean accuracy
    ax = axes[0]
    for k in K_INTERVALS:
        m = f"Multiscale-AGSDR-H-K{k}"
        acc_mean = float(np.mean([out_benchmarks[b]["methods"][m]["acc_mean"] for b in benchmarks]))
        ovh_mean = float(np.mean([out_benchmarks[b]["methods"][m]["compute_cost"]["overhead_vs_adamw_pct"] for b in benchmarks]))
        ax.scatter(ovh_mean, acc_mean, s=80, color="#2ca02c" if k > 1 else "#1f77b4", zorder=3)
        ax.annotate(f"K={k}", (ovh_mean, acc_mean), textcoords="offset points", xytext=(5, 4), fontsize=8)
    for m, lbl, col in [
        ("Supervised-AdamW", "AdamW", "black"),
        ("Supervised-AdamW-FLOPsMatched", "AdamW-FLOPs", "#444444"),
        ("Supervised-AdamW-WallMatched", "AdamW-Wall", "#888888"),
        ("Static-GSDR-0.50", "Static-0.50", "#d62728"),
    ]:
        acc_mean = float(np.mean([out_benchmarks[b]["methods"][m]["acc_mean"] for b in benchmarks]))
        ovh_mean = float(np.mean([out_benchmarks[b]["methods"][m]["compute_cost"]["overhead_vs_adamw_pct"] for b in benchmarks]))
        ax.scatter(ovh_mean, acc_mean, s=65, color=col, marker="s", zorder=3)
        ax.annotate(lbl, (ovh_mean, acc_mean), textcoords="offset points", xytext=(5, -8), fontsize=7.5)
    ax.set_title("A. Compute-Matched & Multiscale K-Step")
    ax.set_xlabel("Mean wall-clock overhead vs. AdamW (%)")
    ax.set_ylabel("Mean test accuracy (5 benchmarks)")
    ax.grid(alpha=0.25)

    # Panel B: Unseen 4-phase transition comparison
    ax = axes[1]
    u_bm = out_benchmarks["unseen_transition_schedule"]
    best_u = u_bm["best_static_gsdr"]["method"]
    picks = [
        ("Supervised-SGD", "SGD"),
        ("Supervised-AdamW", "AdamW"),
        ("Supervised-AdamW-FLOPsMatched", "AdamW-FLOP"),
        ("Supervised-AdamW-WallMatched", "AdamW-Wall"),
        (best_u, f"Static*({best_u[-4:]})"),
        ("Multiscale-AGSDR-H-K1", "H-K1"),
        ("Multiscale-AGSDR-H-K10", "H-K10"),
        ("Practical-AGSDR-B-Layer", "B-Layer"),
        ("Practical-AGSDR-C", "AGSDR-C"),
    ]
    x = np.arange(len(picks))
    ys = [u_bm["methods"][k]["acc_mean"] for k, _ in picks]
    es = [u_bm["methods"][k]["acc_sem"] for k, _ in picks]
    ax.bar(x, ys, yerr=es, capsize=2.5, color="#4c72b0")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in picks], rotation=30, ha="right", fontsize=7.5)
    ax.set_ylim(0.40, 0.95)
    ax.set_ylabel("Final test accuracy")
    ax.set_title("B. Unseen 4-Phase Transition")

    # Panel C: Conventional ANN benchmarks (Moons Sparse/Corrupt + Digits Clean/Sparse)
    ax = axes[2]
    ann_bms = ["conventional_ann_moons_sparse", "conventional_ann_moons_corrupt", "conventional_ann_digits_clean", "conventional_ann_digits_sparse"]
    ann_lbls = ["Moons\nSparse", "Moons\nCorrupt", "Digits\nClean", "Digits\nSparse"]
    x_a = np.arange(len(ann_bms))
    w = 0.20
    for idx_m, (m, lbl, col) in enumerate([
        ("Supervised-AdamW-FLOPsMatched", "AdamW-FLOPs", "#444444"),
        ("Static-GSDR-0.50", "Static-0.50", "#dd8452"),
        ("Multiscale-AGSDR-H-K1", "AGSDR-H (K=1)", "#1f77b4"),
        ("Multiscale-AGSDR-H-K10", "AGSDR-H (K=10)", "#2ca02c"),
    ]):
        vals = [out_benchmarks[b]["methods"][m]["acc_mean"] for b in ann_bms]
        errs = [out_benchmarks[b]["methods"][m]["acc_sem"] for b in ann_bms]
        ax.bar(x_a + (idx_m - 1.5) * w, vals, width=w, yerr=errs, capsize=2.0, color=col, label=lbl)
    ax.set_xticks(x_a)
    ax.set_xticklabels(ann_lbls, fontsize=8)
    ax.set_ylim(0.10, 0.95)
    ax.set_ylabel("Test accuracy (Mean ± SEM)")
    ax.set_title("C. Conventional ANN Benchmarks")
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")

    fig.suptitle("AGSDR-P4d: Compute-Matched Baselines, Multiscale K-Step, Unseen Transitions & Conventional ANNs")
    fig.savefig(OUT_FIG, dpi=180)
    plt.close(fig)
    print(f"Wrote {OUT_JSON} and {OUT_FIG} in {out['runtime_s']:.2f}s")


if __name__ == "__main__":
    main()
