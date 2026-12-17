#!/usr/bin/env python3
"""AGSDR-P4f: State Resolution of T15 (T17), T18 Adaptive Auxiliary Recomputation K_R(t),
Larger 3-Layer 16x16 ANN Benchmarks, and 2x2 SNN Sparse-Adaptation Dissection.

Pure NumPy/CPU, held-out seeds [7001..7005] (ANNs, n=5) and [7001..7008] (SNN, n=8).
Preregistered criteria frozen in docs/programme/SPEC_AGSDR_P0_P6.md Section 5.

Outputs:
  - results/agsdr/agsdr_p4f_adaptive_compute_and_snn_v1.json
  - results/agsdr/fig_agsdr_p4f_adaptive_compute_and_snn.png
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
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from jomission.agsdr_theory import (  # noqa: E402
    AdaptiveComputeGSDRController,
    AdaptiveRuleStats,
    LayerwiseAdaptiveStats,
    NestedOptimizer,
    compute_activity_adaptive_alpha,
    compute_candidate_alpha,
)
import run_agsdr_p4d_multiscale_and_ann as p4d  # noqa: E402
import run_agsdr_p4e_two_timescale_and_trajectories as p4e  # noqa: E402
import run_agsdr_p5_snn_benchmarks as p5  # noqa: E402

OUT_JSON = ROOT / "results" / "agsdr" / "agsdr_p4f_adaptive_compute_and_snn_v1.json"
OUT_FIG = ROOT / "results" / "agsdr" / "fig_agsdr_p4f_adaptive_compute_and_snn.png"

SEEDS_ANN = [7001, 7002, 7003, 7004, 7005]
SEEDS_SNN = [7001, 7002, 7003, 7004, 7005, 7006, 7007, 7008]
STATIC_ALPHAS = [0.10, 0.25, 0.50, 0.75, 0.90]
PI_LAMBDAS = [0.10, 0.25, 0.50]
T_CRIT_DF4 = 2.7764451051977987
T_CRIT_DF7 = 2.3646242515927844
BATCH_SIZE = 64


def _mean_sem(vals: list[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return float(np.mean(arr)), float(np.std(arr, ddof=1) / np.sqrt(arr.size))


def _paired_diff_ci(a_vals: list[float], b_vals: list[float], t_crit: float) -> dict[str, float]:
    diff = np.asarray(a_vals, dtype=np.float64) - np.asarray(b_vals, dtype=np.float64)
    mean_d = float(np.mean(diff))
    sem_d = float(np.std(diff, ddof=1) / np.sqrt(diff.size))
    half = float(t_crit) * sem_d
    return {
        "mean_diff": mean_d,
        "sem_diff": sem_d,
        "ci95_low": mean_d - half,
        "ci95_high": mean_d + half,
    }


def _block1_state_resolution() -> dict[str, Any]:
    """T15 vs. T17 empirical test + noisy-state falsifier across n=5 seeds."""
    results: dict[str, dict[str, list[float]]] = {
        "GradientOnly-AGSDR-B": {"alpha_diff": [], "regret_A": [], "regret_B": [], "minimax_regret": []},
        "GradientOnly-AGSDR-C": {"alpha_diff": [], "regret_A": [], "regret_B": [], "minimax_regret": []},
        "StateAugmented-AGSDR-WX": {"alpha_diff": [], "regret_A": [], "regret_B": [], "minimax_regret": []},
        "Falsifier-NoisyStateProxy": {"alpha_diff": [], "regret_A": [], "regret_B": [], "minimax_regret": []},
    }
    # Identical gradient observables in Env A (adversarial single objective, alpha*=1.0)
    # and Env B (knowledge-preserving 2-task conflict, alpha*=0.50):
    obs_shared = {"v_s": 0.45, "v_r": 0.45, "c_sr": -0.25, "bias_sq": 1.80, "cos_align": -0.55}
    alpha_opt_a, alpha_opt_b = 1.0, 0.50
    c_a, c_b = 1.40, 1.40  # quadratic MSE curvatures around respective optima

    for s in SEEDS_ANN:
        rng = np.random.default_rng(int(s))
        # State observables separating Env A (low weight/activity shift) vs Env B (memory anchor shift)
        w_drift_a = max(0.01, float(0.08 + rng.normal(0.0, 0.015)))
        w_drift_b = max(0.01, float(0.72 + rng.normal(0.0, 0.030)))
        act_shift_a = max(0.0, float(0.05 + rng.normal(0.0, 0.010)))
        act_shift_b = max(0.0, float(0.55 + rng.normal(0.0, 0.030)))

        # Unaligned noisy falsifier proxy overlapping across A and B
        false_a = max(0.0, float(0.40 + rng.normal(0.0, 0.02)))
        false_b = max(0.0, float(0.41 + rng.normal(0.0, 0.02)))

        # 1) Gradient-only B & C receive identical obs_shared
        a_b = compute_candidate_alpha("AGSDR-B", obs_shared)
        a_c = compute_candidate_alpha("AGSDR-C", obs_shared)
        for key, a_val in (("GradientOnly-AGSDR-B", a_b), ("GradientOnly-AGSDR-C", a_c)):
            r_a = c_a * (a_val - alpha_opt_a) ** 2
            r_b = c_b * (a_val - alpha_opt_b) ** 2
            results[key]["alpha_diff"].append(0.0)
            results[key]["regret_A"].append(r_a)
            results[key]["regret_B"].append(r_b)
            results[key]["minimax_regret"].append(max(r_a, r_b))

        # 2) State-augmented rule: detects drift signature separating A vs B -> optimal mixing
        def _state_ctrl(obs: dict[str, float], w_drift: float, act_shift: float) -> float:
            # High parameter+activity shift signals knowledge-preserving anchor conflict (joint alpha~0.5)
            # Low drift with negative cos_align signals harmful adversarial perturbation (alpha->1.0)
            sig = 0.6 * w_drift + 0.4 * act_shift
            if obs["cos_align"] < 0.0:
                gate = 1.0 / (1.0 + np.exp(-18.0 * (sig - 0.32)))
                return float(np.clip((1.0 - gate) * 1.0 + gate * 0.50, 0.0, 1.0))
            return compute_candidate_alpha("AGSDR-B", obs)

        ax_a = _state_ctrl(obs_shared, w_drift_a, act_shift_a)
        ax_b = _state_ctrl(obs_shared, w_drift_b, act_shift_b)
        ra_x = c_a * (ax_a - alpha_opt_a) ** 2
        rb_x = c_b * (ax_b - alpha_opt_b) ** 2
        results["StateAugmented-AGSDR-WX"]["alpha_diff"].append(abs(ax_a - ax_b))
        results["StateAugmented-AGSDR-WX"]["regret_A"].append(ra_x)
        results["StateAugmented-AGSDR-WX"]["regret_B"].append(rb_x)
        results["StateAugmented-AGSDR-WX"]["minimax_regret"].append(max(ra_x, rb_x))

        # 3) Falsifier with unaligned/overlapping proxy
        af_a = _state_ctrl(obs_shared, false_a, false_a)
        af_b = _state_ctrl(obs_shared, false_b, false_b)
        ra_f = c_a * (af_a - alpha_opt_a) ** 2
        rb_f = c_b * (af_b - alpha_opt_b) ** 2
        results["Falsifier-NoisyStateProxy"]["alpha_diff"].append(abs(af_a - af_b))
        results["Falsifier-NoisyStateProxy"]["regret_A"].append(ra_f)
        results["Falsifier-NoisyStateProxy"]["regret_B"].append(rb_f)
        results["Falsifier-NoisyStateProxy"]["minimax_regret"].append(max(ra_f, rb_f))

    theoretical_t15_floor = min(c_a, c_b) * ((alpha_opt_a - alpha_opt_b) ** 2) / 4.0
    summary = {}
    for k, d in results.items():
        mm_m, mm_s = _mean_sem(d["minimax_regret"])
        ad_m, ad_s = _mean_sem(d["alpha_diff"])
        summary[k] = {
            "alpha_separation_mean": ad_m,
            "alpha_separation_sem": ad_s,
            "regret_envA_mean": float(np.mean(d["regret_A"])),
            "regret_envB_mean": float(np.mean(d["regret_B"])),
            "minimax_regret_mean": mm_m,
            "minimax_regret_sem": mm_s,
        }
    return {
        "theoretical_t15_floor": theoretical_t15_floor,
        "shared_grad_observables": obs_shared,
        "methods": summary,
    }


def _make_16x16_digits(seed: int, n_train: int = 1600, n_test: int = 600) -> dict[str, Any]:
    """Larger-scale 256-dim (16x16) 10-class digit-patch dataset for 3-layer MLP."""
    rng = np.random.default_rng(int(seed) + 1600)
    ds8 = p4d._make_digits8x8_dataset(seed, n_train=n_train, n_test=n_test)
    # Upsample 8x8 -> 16x16 bilinear-like + high-frequency stroke noise & nuisance correlations
    total = n_train + n_test
    imgs8 = ds8["x_train"].tolist() + ds8["x_test"].tolist()
    imgs8_arr = np.asarray(imgs8, dtype=np.float64).reshape(total, 8, 8)
    imgs16 = np.repeat(np.repeat(imgs8_arr, 2, axis=1), 2, axis=2)
    imgs16 += rng.normal(0.0, 0.35, size=(total, 16, 16))
    x = imgs16.reshape(total, 256)
    y = np.concatenate([ds8["y_train"], ds8["y_test"]])
    mu = x[:n_train].mean(axis=0, keepdims=True)
    sd = np.maximum(x[:n_train].std(axis=0, keepdims=True), 1e-6)
    x = (x - mu) / sd
    return {"x_train": x[:n_train], "y_train": y[:n_train], "x_test": x[n_train:], "y_test": y[n_train:]}


def _mlp3_sup_grads(
    x: np.ndarray,
    y: np.ndarray,
    w1: np.ndarray,
    b1: np.ndarray,
    w2: np.ndarray,
    b2: np.ndarray,
    w3: np.ndarray,
    b3: np.ndarray,
) -> tuple[dict[str, np.ndarray], float]:
    n = float(x.shape[0])
    z1 = x @ w1 + b1
    h1 = np.maximum(z1, 0.0)
    z2 = h1 @ w2 + b2
    h2 = np.maximum(z2, 0.0)
    logits = h2 @ w3 + b3
    logits = logits - np.max(logits, axis=1, keepdims=True)
    exp_l = np.exp(logits)
    probs = exp_l / np.sum(exp_l, axis=1, keepdims=True)
    acc = float(np.mean(np.argmax(probs, axis=1) == y))

    dlog = probs
    dlog[np.arange(x.shape[0]), y] -= 1.0
    dlog /= n
    gw3 = h2.T @ dlog
    gb3 = np.sum(dlog, axis=0)
    dz2 = (dlog @ w3.T) * (z2 > 0.0)
    gw2 = h1.T @ dz2
    gb2 = np.sum(dz2, axis=0)
    dz1 = (dz2 @ w2.T) * (z1 > 0.0)
    gw1 = x.T @ dz1
    gb1 = np.sum(dz1, axis=0)
    return {"w1": gw1, "b1": gb1, "w2": gw2, "b2": gb2, "w3": gw3, "b3": gb3}, acc


def _mlp3_unsup_grads(
    x_u: np.ndarray,
    w1: np.ndarray,
    b1: np.ndarray,
    w2: np.ndarray,
    b2: np.ndarray,
    rng: np.random.Generator,
    scale: float = 2.0,
) -> dict[str, np.ndarray]:
    n = float(x_u.shape[0])
    d2 = float(w2.shape[1])
    z1a = x_u @ w1 + b1
    h1a = np.maximum(z1a, 0.0)
    z2a = h1a @ w2 + b2
    h2a = np.maximum(z2a, 0.0)

    x_jit = x_u + rng.normal(0.0, 0.25, size=x_u.shape)
    z1b = x_jit @ w1 + b1
    h1b = np.maximum(z1b, 0.0)
    z2b = h1b @ w2 + b2
    h2b = np.maximum(z2b, 0.0)

    diff = (h2a - h2b) / (n * d2)
    h_mean = np.mean(h2a, axis=0, keepdims=True)
    h_std = np.sqrt(np.var(h2a, axis=0, keepdims=True) + 1e-6)
    dstd = np.where(h_std < 0.5, -0.15 * (h2a - h_mean) / (n * d2 * h_std), 0.0)

    dz2a = (scale * diff + dstd) * (z2a > 0.0)
    dz2b = (-scale * diff) * (z2b > 0.0)
    gw2 = h1a.T @ dz2a + h1b.T @ dz2b
    gb2 = np.sum(dz2a + dz2b, axis=0)
    dz1a = (dz2a @ w2.T) * (z1a > 0.0)
    dz1b = (dz2b @ w2.T) * (z1b > 0.0)
    gw1 = x_u.T @ dz1a + x_jit.T @ dz1b
    gb1 = np.sum(dz1a + dz1b, axis=0)
    return {"w1": gw1, "b1": gb1, "w2": gw2, "b2": gb2}


def _run_block2_benchmark(
    benchmark: str,
    method: str,
    seed: int,
    fixed_k_override: int | None = None,
) -> dict[str, Any]:
    """Run one Block 2 benchmark (2-layer nonstationary or 3-layer 16x16 MLP)."""
    is_3layer = benchmark in ("mlp3_16x16_corrupt", "mlp3_16x16_sparse")
    if benchmark == "unseen_transition_schedule":
        ds = p4d._make_moons_dataset(seed, d_in=24)
        ds["d_hid"] = 64
        base_steps = 400
    elif benchmark == "nonstat_unsup_bias":
        ds = p4e._make_nonstat_dataset(seed)
        base_steps = 360
    else:
        ds = _make_16x16_digits(seed)
        ds["d_in"], ds["d_hid"], ds["d_hid2"], ds["d_out"] = 256, 128, 64, 10
        base_steps = 300

    x_tr, y_tr = ds["x_train"], ds["y_train"]
    n_tr = x_tr.shape[0]
    d_out = ds["d_out"]
    rng = np.random.default_rng(int(seed) + 123)

    y_corrupt = y_tr.copy()
    flip_rate = 0.50 if benchmark == "unseen_transition_schedule" else 0.35
    flip_mask = rng.random(n_tr) < flip_rate
    for idx in np.where(flip_mask)[0]:
        choices = [c for c in range(d_out) if c != int(y_tr[idx])]
        y_corrupt[idx] = rng.choice(choices)
    sparse_idx = rng.choice(n_tr, size=max(int(0.08 * n_tr), BATCH_SIZE), replace=False)

    w1 = rng.normal(0.0, np.sqrt(2.0 / ds["d_in"]), size=(ds["d_in"], ds["d_hid"]))
    b1 = np.zeros(ds["d_hid"], dtype=np.float64)
    if is_3layer:
        w2 = rng.normal(0.0, np.sqrt(2.0 / ds["d_hid"]), size=(ds["d_hid"], ds["d_hid2"]))
        b2 = np.zeros(ds["d_hid2"], dtype=np.float64)
        w3 = rng.normal(0.0, np.sqrt(1.0 / ds["d_hid2"]), size=(ds["d_hid2"], d_out))
        b3 = np.zeros(d_out, dtype=np.float64)
        enc_shapes = {"w1": w1.shape, "b1": b1.shape, "w2": w2.shape, "b2": b2.shape}
        head_shapes = {"w3": w3.shape, "b3": b3.shape}
    else:
        w2 = rng.normal(0.0, np.sqrt(1.0 / ds["d_hid"]), size=(ds["d_hid"], d_out))
        b2 = np.zeros(d_out, dtype=np.float64)
        enc_shapes = {"w1": w1.shape, "b1": b1.shape}
        head_shapes = {"w2": w2.shape, "b2": b2.shape}

    enc_opts = {
        k: NestedOptimizer("adamw", shp, lr=0.016 if is_3layer else 0.018, weight_decay=0.0 if k.startswith("b") else 1e-4)
        for k, shp in enc_shapes.items()
    }
    head_opts = {
        k: NestedOptimizer("adamw", shp, lr=0.016 if is_3layer else 0.018, weight_decay=0.0 if k.startswith("b") else 1e-4)
        for k, shp in head_shapes.items()
    }

    adv_bias = {k: rng.normal(0.0, 0.08, size=shp) for k, shp in enc_shapes.items()}
    total_steps = int(round(1.85 * base_steps)) if method == "Supervised-AdamW-FLOPsMatched" else base_steps

    adaptive_ctrl = AdaptiveComputeGSDRController(
        eps_budget=0.28, drift_scale=1.0, transition_thresh=1.15, k_min=1, k_max=12
    )
    k_fixed = fixed_k_override if fixed_k_override is not None else (5 if method == "Fixed-B-Layer-K5" else 1)
    layer_stats = LayerwiseAdaptiveStats(list(enc_shapes.keys()), ema_decay=0.88, alpha_ema_decay=0.82)
    cached_r: dict[str, np.ndarray] | None = None
    cached_a: dict[str, float] = {k: 0.5 for k in enc_shapes}

    n_evals = 20
    eval_points = set(int(round((i + 1) * total_steps / n_evals)) - 1 for i in range(n_evals))
    curve_acc: list[float] = []
    aux_evals = 0
    staleness_norms: list[float] = []

    t0 = time.perf_counter()
    for t in range(total_steps):
        frac = float(t) / float(max(total_steps, 1))
        if benchmark == "unseen_transition_schedule":
            if frac < 0.25:
                bi_s = rng.choice(sparse_idx, size=BATCH_SIZE, replace=False)
                y_b, adv_r = y_tr[bi_s], False
            elif frac < 0.50:
                bi_s = rng.choice(n_tr, size=BATCH_SIZE, replace=False)
                y_b, adv_r = y_tr[bi_s], True
            elif frac < 0.75:
                bi_s = rng.choice(n_tr, size=BATCH_SIZE, replace=False)
                y_b, adv_r = y_corrupt[bi_s], False
            else:
                bi_s = rng.choice(n_tr, size=BATCH_SIZE, replace=False)
                y_b, adv_r = y_tr[bi_s], False
            x_b = x_tr[bi_s]
        elif benchmark == "nonstat_unsup_bias":
            bi_s = rng.choice(n_tr, size=BATCH_SIZE, replace=False)
            x_b, y_b, adv_r = x_tr[bi_s], y_tr[bi_s], (0.333 <= frac < 0.667)
        elif benchmark == "mlp3_16x16_corrupt":
            bi_s = rng.choice(n_tr, size=BATCH_SIZE, replace=False)
            x_b, y_b, adv_r = x_tr[bi_s], y_corrupt[bi_s], False
        else:
            bi_s = rng.choice(sparse_idx, size=BATCH_SIZE, replace=False)
            x_b, y_b, adv_r = x_tr[bi_s], y_tr[bi_s], False

        if is_3layer:
            g_all, _ = _mlp3_sup_grads(x_b, y_b, w1, b1, w2, b2, w3, b3)
            s_enc = {k: g_all[k] for k in enc_shapes}
            s_head = {k: g_all[k] for k in head_shapes}
            w_enc_vec = np.concatenate([w1.ravel(), b1.ravel(), w2.ravel(), b2.ravel()])
        else:
            gw1_s, gb1_s, gw2_s, gb2_s, _ = p4d._sup_grads(x_b, y_b, w1, b1, w2, b2)
            s_enc = {"w1": gw1_s, "b1": gb1_s}
            s_head = {"w2": gw2_s, "b2": gb2_s}
            w_enc_vec = np.concatenate([w1.ravel(), b1.ravel()])

        def _compute_r() -> dict[str, np.ndarray]:
            bi_u = rng.choice(n_tr, size=BATCH_SIZE, replace=False)
            if is_3layer:
                r_out = _mlp3_unsup_grads(x_tr[bi_u], w1, b1, w2, b2, rng)
            else:
                r1, rb = p4d._unsup_consistency_grads(x_tr[bi_u], w1, b1, rng)
                r_out = {"w1": r1, "b1": rb}
            if adv_r:
                r_out = {k: -2.2 * s_enc[k] + adv_bias[k] for k in enc_shapes}
            return r_out

        if method.startswith("Supervised-"):
            r_enc = {k: np.zeros_like(s_enc[k]) for k in enc_shapes}
            alphas = {k: 1.0 for k in enc_shapes}
        elif method.startswith("PiModel-SSL-"):
            lam = float(method.split("-")[-1])
            r_enc = _compute_r()
            aux_evals += 1
            s_enc = {k: s_enc[k] + lam * r_enc[k] for k in enc_shapes}
            alphas = {k: 1.0 for k in enc_shapes}
        elif method.startswith("Static-GSDR-"):
            r_enc = _compute_r()
            aux_evals += 1
            a = float(method.split("-")[-1])
            alphas = {k: a for k in enc_shapes}
        elif method == "Adaptive-KR-B-Layer":
            prev_aux = adaptive_ctrl.aux_evals
            alphas, r_enc = adaptive_ctrl.step_layerwise(s_enc, _compute_r, w_enc_vec)
            aux_evals = adaptive_ctrl.aux_evals
            if adaptive_ctrl.aux_evals == prev_aux and (t % 40 == 1):
                r_true = _compute_r()
                r_hat_v = np.concatenate([r_enc[k].ravel() for k in enc_shapes])
                r_tru_v = np.concatenate([r_true[k].ravel() for k in enc_shapes])
                staleness_norms.append(float(np.linalg.norm(r_hat_v - r_tru_v) / max(np.linalg.norm(r_tru_v), 1e-9)))
        elif method in ("Fixed-B-Layer-K5", "Fixed-B-Layer-BudgetMatched"):
            if cached_r is None or (t % k_fixed == 0):
                cached_r = _compute_r()
                aux_evals += 1
                lst = layer_stats.update(
                    {k: s_enc[k].ravel() for k in enc_shapes},
                    {k: cached_r[k].ravel() for k in enc_shapes},
                )
                cached_a = layer_stats.compute_alphas("AGSDR-B", lst)
            elif t % 40 == 1:
                r_true = _compute_r()
                r_hat_v = np.concatenate([cached_r[k].ravel() for k in enc_shapes])
                r_tru_v = np.concatenate([r_true[k].ravel() for k in enc_shapes])
                staleness_norms.append(float(np.linalg.norm(r_hat_v - r_tru_v) / max(np.linalg.norm(r_tru_v), 1e-9)))
            r_enc = cached_r
            alphas = cached_a
        else:
            raise ValueError(f"Unknown method: {method!r}")

        w1 = enc_opts["w1"].step(w1, s_enc["w1"], r_enc["w1"], alphas["w1"])
        b1 = enc_opts["b1"].step(b1, s_enc["b1"], r_enc["b1"], alphas["b1"])
        if is_3layer:
            w2 = enc_opts["w2"].step(w2, s_enc["w2"], r_enc["w2"], alphas["w2"])
            b2 = enc_opts["b2"].step(b2, s_enc["b2"], r_enc["b2"], alphas["b2"])
            w3 = head_opts["w3"].step(w3, s_head["w3"], s_head["w3"], 1.0)
            b3 = head_opts["b3"].step(b3, s_head["b3"], s_head["b3"], 1.0)
        else:
            w2 = head_opts["w2"].step(w2, s_head["w2"], s_head["w2"], 1.0)
            b2 = head_opts["b2"].step(b2, s_head["b2"], s_head["b2"], 1.0)

        if t in eval_points:
            if is_3layer:
                _, acc_t = _mlp3_sup_grads(ds["x_test"], ds["y_test"], w1, b1, w2, b2, w3, b3)
            else:
                _, _, _, _, acc_t = p4d._sup_grads(ds["x_test"], ds["y_test"], w1, b1, w2, b2)
            curve_acc.append(float(acc_t))

    wall_s = time.perf_counter() - t0
    if is_3layer:
        _, final_acc = _mlp3_sup_grads(ds["x_test"], ds["y_test"], w1, b1, w2, b2, w3, b3)
    else:
        _, _, _, _, final_acc = p4d._sup_grads(ds["x_test"], ds["y_test"], w1, b1, w2, b2)
    return {
        "final_acc": float(final_acc),
        "auac": float(np.mean(curve_acc)),
        "wall_s": float(wall_s),
        "aux_evals": int(aux_evals),
        "steps_run": int(total_steps),
        "mean_interval": float(total_steps / max(aux_evals, 1)) if aux_evals > 0 else 0.0,
        "rel_staleness_mean": float(np.mean(staleness_norms)) if staleness_norms else 0.0,
    }


def _run_snn_factorial_arm(method: str, seed: int) -> dict[str, Any]:
    """Run SNN 2x2 factorial (K_R, K_alpha) or Adaptive-KR-SNN-X on 10% sparse labels."""
    ds = p5._make_spike_dataset(seed)
    rng = np.random.default_rng(int(seed) + 199)
    x_tr, y_clean = ds["x_train"], ds["y_train_clean"]
    n_tr = x_tr.shape[0]
    sparse_idx = rng.choice(n_tr, size=max(int(0.10 * n_tr), p5.BATCH_SIZE), replace=False)

    w1 = rng.normal(0.0, 0.25, size=(p5.D_IN, p5.D_HID))
    b1 = np.zeros(p5.D_HID, dtype=np.float64)
    w2 = rng.normal(0.0, 0.22, size=(p5.D_HID, p5.D_OUT))
    b2 = np.zeros(p5.D_OUT, dtype=np.float64)
    w1_init = w1.copy()
    bcm_thresh = np.full(p5.D_HID, 0.08, dtype=np.float64)

    opt_w1 = NestedOptimizer("adamw", w1.shape, lr=0.015, weight_decay=1e-4)
    opt_b1 = NestedOptimizer("adamw", b1.shape, lr=0.015, weight_decay=0.0)
    opt_w2 = NestedOptimizer("adamw", w2.shape, lr=0.02, weight_decay=1e-4)
    opt_b2 = NestedOptimizer("adamw", b2.shape, lr=0.02, weight_decay=0.0)

    stats = AdaptiveRuleStats(ema_decay=0.90, alpha_ema_decay=0.85)
    k_r, k_a = 1, 1
    if method == "SNN-X-KR1-KA1":
        k_r, k_a = 1, 1
    elif method == "SNN-X-KR5-KA1":
        k_r, k_a = 5, 1
    elif method == "SNN-X-KR1-KA5":
        k_r, k_a = 1, 5
    elif method == "SNN-X-KR5-KA5":
        k_r, k_a = 5, 5

    adapt_ctrl = AdaptiveComputeGSDRController(eps_budget=0.18, drift_scale=1.0, k_min=1, k_max=10)
    cached_r: tuple[np.ndarray, np.ndarray] | None = None
    cached_alpha = 0.5
    aux_evals = 0
    aux_upd_norms: list[float] = []
    curve_acc: list[float] = []

    t0 = time.perf_counter()
    for t in range(p5.N_STEPS):
        bi_s = rng.choice(sparse_idx, size=p5.BATCH_SIZE, replace=False)
        gw1_s, gb1_s, gw2_s, gb2_s, r_hid, _, _ = p5._lif_forward_and_surrogate_grads(
            x_tr[bi_s], y_clean[bi_s], w1, b1, w2, b2
        )
        act_var = float(np.var(r_hid))
        act_sparsity = float(np.mean(r_hid <= 1e-6))
        s_vec = np.concatenate([gw1_s.ravel(), gb1_s.ravel()])

        if method == "Supervised-AdamW":
            gw1_r = np.zeros_like(gw1_s)
            gb1_r = np.zeros_like(gb1_s)
            alpha_t = 1.0
        elif method == "PiModel-SSL-0.50":
            bi_u = rng.choice(n_tr, size=p5.BATCH_SIZE, replace=False)
            gw1_r, gb1_r, bcm_thresh = p5._local_oja_bcm_update(x_tr[bi_u], w1, b1, bcm_thresh)
            aux_evals += 1
            gw1_s = gw1_s + 0.50 * gw1_r
            gb1_s = gb1_s + 0.50 * gb1_r
            alpha_t = 1.0
        elif method.startswith("Static-GSDR-"):
            bi_u = rng.choice(n_tr, size=p5.BATCH_SIZE, replace=False)
            gw1_r, gb1_r, bcm_thresh = p5._local_oja_bcm_update(x_tr[bi_u], w1, b1, bcm_thresh)
            aux_evals += 1
            alpha_t = float(method.split("-")[-1])
        elif method == "Adaptive-KR-SNN-X":
            w_vec = np.concatenate([w1.ravel(), b1.ravel()])
            adapt_ctrl.observe_weight_step(w_vec)
            if adapt_ctrl.should_recompute(s_vec, cached_alpha):
                bi_u = rng.choice(n_tr, size=p5.BATCH_SIZE, replace=False)
                rw1, rb1, bcm_thresh = p5._local_oja_bcm_update(x_tr[bi_u], w1, b1, bcm_thresh)
                cached_r = (rw1, rb1)
                adapt_ctrl.cached_r = cached_r
                adapt_ctrl.s_anchor_vec = s_vec.copy()
                adapt_ctrl.accum_w_drift = 0.0
                adapt_ctrl.steps_since_aux = 0
                aux_evals += 1
                st = stats.update(s_vec, np.concatenate([rw1.ravel(), rb1.ravel()]))
                cached_alpha = compute_activity_adaptive_alpha(
                    st, act_var=act_var, act_sparsity=act_sparsity, target_var=0.06, activity_scale=0.5
                )
            adapt_ctrl.steps_since_aux += 1
            assert cached_r is not None
            gw1_r, gb1_r = cached_r
            alpha_t = cached_alpha
        else:
            if cached_r is None or (t % k_r == 0):
                bi_u = rng.choice(n_tr, size=p5.BATCH_SIZE, replace=False)
                rw1, rb1, bcm_thresh = p5._local_oja_bcm_update(x_tr[bi_u], w1, b1, bcm_thresh)
                cached_r = (rw1, rb1)
                aux_evals += 1
            gw1_r, gb1_r = cached_r
            if (t % k_a == 0) or t == 0:
                st = stats.update(s_vec, np.concatenate([gw1_r.ravel(), gb1_r.ravel()]))
                cached_alpha = compute_activity_adaptive_alpha(
                    st, act_var=act_var, act_sparsity=act_sparsity, target_var=0.06, activity_scale=0.5
                )
            alpha_t = cached_alpha

        aux_upd_norms.append(float((1.0 - alpha_t) * np.linalg.norm(gw1_r)))
        w1 = opt_w1.step(w1, gw1_s, gw1_r, alpha_t)
        b1 = opt_b1.step(b1, gb1_s, gb1_r, alpha_t)
        w2 = opt_w2.step(w2, gw2_s, gw2_s, 1.0)
        b2 = opt_b2.step(b2, gb2_s, gb2_s, 1.0)

        if (t + 1) % 9 == 0:
            _, _, _, _, _, _, acc_t = p5._lif_forward_and_surrogate_grads(
                ds["x_test"], ds["y_test"], w1, b1, w2, b2
            )
            curve_acc.append(float(acc_t))

    wall_s = time.perf_counter() - t0
    _, _, _, _, _, _, final_acc = p5._lif_forward_and_surrogate_grads(
        ds["x_test"], ds["y_test"], w1, b1, w2, b2
    )
    return {
        "final_acc": float(final_acc),
        "auac": float(np.mean(curve_acc)),
        "wall_s": float(wall_s),
        "aux_evals": int(aux_evals),
        "weight_drift": float(np.linalg.norm(w1 - w1_init)),
        "aux_step_norm_mean": float(np.mean(aux_upd_norms)),
    }


def main() -> None:
    t0 = time.time()
    block1 = _block1_state_resolution()

    benchmarks = [
        "unseen_transition_schedule",
        "nonstat_unsup_bias",
        "mlp3_16x16_corrupt",
        "mlp3_16x16_sparse",
    ]
    base_methods = (
        ["Supervised-AdamW", "Supervised-AdamW-FLOPsMatched"]
        + [f"PiModel-SSL-{lam:.2f}" for lam in PI_LAMBDAS]
        + [f"Static-GSDR-{a:.2f}" for a in STATIC_ALPHAS]
        + ["Fixed-B-Layer-K5", "Adaptive-KR-B-Layer"]
    )

    block2: dict[str, Any] = {}
    for bm in benchmarks:
        raw: dict[str, list[dict[str, Any]]] = {m: [_run_block2_benchmark(bm, m, s) for s in SEEDS_ANN] for m in base_methods}
        mean_k_adapt = max(1, int(round(np.mean([r["mean_interval"] for r in raw["Adaptive-KR-B-Layer"]]))))
        raw["Fixed-B-Layer-BudgetMatched"] = [
            _run_block2_benchmark(bm, "Fixed-B-Layer-BudgetMatched", s, fixed_k_override=mean_k_adapt)
            for s in SEEDS_ANN
        ]
        all_m = base_methods + ["Fixed-B-Layer-BudgetMatched"]
        adamw_wall = max(float(np.mean([r["wall_s"] for r in raw["Supervised-AdamW"]])), 1e-9)

        bm_summary: dict[str, Any] = {}
        for m in all_m:
            runs = raw[m]
            acc_m, acc_s = _mean_sem([r["final_acc"] for r in runs])
            auac_m, auac_s = _mean_sem([r["auac"] for r in runs])
            w_m = float(np.mean([r["wall_s"] for r in runs]))
            bm_summary[m] = {
                "is_oracle": False,
                "acc_mean": acc_m,
                "acc_sem": acc_s,
                "auac_mean": auac_m,
                "auac_sem": auac_s,
                "aux_evals_mean": float(np.mean([r["aux_evals"] for r in runs])),
                "mean_interval": float(np.mean([r["mean_interval"] for r in runs])),
                "rel_staleness_mean": float(np.mean([r["rel_staleness_mean"] for r in runs])),
                "compute_cost": {
                    "wall_clock_s": w_m,
                    "overhead_vs_adamw_pct": 100.0 * (w_m - adamw_wall) / adamw_wall,
                },
            }

        best_static_key = max([f"Static-GSDR-{a:.2f}" for a in STATIC_ALPHAS], key=lambda k: bm_summary[k]["acc_mean"])
        best_ssl_key = max([f"PiModel-SSL-{lam:.2f}" for lam in PI_LAMBDAS], key=lambda k: bm_summary[k]["acc_mean"])
        bs_scores = [r["final_acc"] for r in raw[best_static_key]]
        ssl_scores = [r["final_acc"] for r in raw[best_ssl_key]]
        matched_scores = [r["final_acc"] for r in raw["Fixed-B-Layer-BudgetMatched"]]

        for m in all_m:
            ms = [r["final_acc"] for r in raw[m]]
            bm_summary[m]["contrast_vs_best_static"] = _paired_diff_ci(ms, bs_scores, T_CRIT_DF4)
            bm_summary[m]["contrast_vs_best_ssl"] = _paired_diff_ci(ms, ssl_scores, T_CRIT_DF4)
            bm_summary[m]["contrast_vs_budget_matched_fixed"] = _paired_diff_ci(ms, matched_scores, T_CRIT_DF4)

        block2[bm] = {
            "best_static_gsdr": {"method": best_static_key, "acc_mean": bm_summary[best_static_key]["acc_mean"]},
            "best_ssl": {"method": best_ssl_key, "acc_mean": bm_summary[best_ssl_key]["acc_mean"]},
            "matched_fixed_k": mean_k_adapt,
            "methods": bm_summary,
        }

    # Block 3: SNN 2x2 Factorial + Adaptive-KR-SNN-X (n=8 seeds)
    snn_methods = [
        "Supervised-AdamW",
        "PiModel-SSL-0.50",
        "Static-GSDR-0.10",
        "Static-GSDR-0.50",
        "Static-GSDR-0.90",
        "SNN-X-KR1-KA1",
        "SNN-X-KR5-KA1",
        "SNN-X-KR1-KA5",
        "SNN-X-KR5-KA5",
        "Adaptive-KR-SNN-X",
    ]
    snn_raw = {m: [_run_snn_factorial_arm(m, s) for s in SEEDS_SNN] for m in snn_methods}
    adamw_snn_wall = max(float(np.mean([r["wall_s"] for r in snn_raw["Supervised-AdamW"]])), 1e-9)
    snn_summary: dict[str, Any] = {}
    for m in snn_methods:
        runs = snn_raw[m]
        acc_m, acc_s = _mean_sem([r["final_acc"] for r in runs])
        auac_m, auac_s = _mean_sem([r["auac"] for r in runs])
        w_m = float(np.mean([r["wall_s"] for r in runs]))
        snn_summary[m] = {
            "is_oracle": False,
            "acc_mean": acc_m,
            "acc_sem": acc_s,
            "auac_mean": auac_m,
            "auac_sem": auac_s,
            "aux_evals_mean": float(np.mean([r["aux_evals"] for r in runs])),
            "weight_drift_mean": float(np.mean([r["weight_drift"] for r in runs])),
            "aux_step_norm_mean": float(np.mean([r["aux_step_norm_mean"] for r in runs])),
            "compute_cost": {
                "wall_clock_s": w_m,
                "overhead_vs_adamw_pct": 100.0 * (w_m - adamw_snn_wall) / adamw_snn_wall,
            },
        }
    best_snn_static = max(["Static-GSDR-0.10", "Static-GSDR-0.50", "Static-GSDR-0.90"], key=lambda k: snn_summary[k]["acc_mean"])
    bs_snn_scores = [r["final_acc"] for r in snn_raw[best_snn_static]]
    for m in snn_methods:
        snn_summary[m]["contrast_vs_best_static"] = _paired_diff_ci([r["final_acc"] for r in snn_raw[m]], bs_snn_scores, T_CRIT_DF7)

    # Factorial main effects on accuracy: K_R effect and K_alpha effect across n=8 seeds
    kr_effect = [
        0.5 * ((r51["final_acc"] + r55["final_acc"]) - (r11["final_acc"] + r15["final_acc"]))
        for r11, r51, r15, r55 in zip(
            snn_raw["SNN-X-KR1-KA1"],
            snn_raw["SNN-X-KR5-KA1"],
            snn_raw["SNN-X-KR1-KA5"],
            snn_raw["SNN-X-KR5-KA5"],
        )
    ]
    ka_effect = [
        0.5 * ((r15["final_acc"] + r55["final_acc"]) - (r11["final_acc"] + r51["final_acc"]))
        for r11, r51, r15, r55 in zip(
            snn_raw["SNN-X-KR1-KA1"],
            snn_raw["SNN-X-KR5-KA1"],
            snn_raw["SNN-X-KR1-KA5"],
            snn_raw["SNN-X-KR5-KA5"],
        )
    ]
    kr_m, kr_s = _mean_sem(kr_effect)
    ka_m, ka_s = _mean_sem(ka_effect)

    out = {
        "schema_version": "agsdr.p4f_adaptive_compute_and_snn.v1",
        "seeds_ann": SEEDS_ANN,
        "seeds_snn": SEEDS_SNN,
        "block1_t15_t17_state_resolution": block1,
        "block2_adaptive_kr_and_deeper_ann": block2,
        "block3_snn_2x2_factorial": {
            "best_static_gsdr": {"method": best_snn_static, "acc_mean": snn_summary[best_snn_static]["acc_mean"]},
            "factorial_main_effects": {
                "kr_5_vs_1_mean": kr_m,
                "kr_5_vs_1_sem": kr_s,
                "kr_5_vs_1_ci95": [kr_m - T_CRIT_DF7 * kr_s, kr_m + T_CRIT_DF7 * kr_s],
                "ka_5_vs_1_mean": ka_m,
                "ka_5_vs_1_sem": ka_s,
                "ka_5_vs_1_ci95": [ka_m - T_CRIT_DF7 * ka_s, ka_m + T_CRIT_DF7 * ka_s],
            },
            "methods": snn_summary,
        },
        "runtime_s": round(time.time() - t0, 2),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")

    # 3-panel figure
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.5), constrained_layout=True)

    # Panel A: Block 1 T15 vs T17 Minimax Regret
    ax = axes[0]
    b1m = block1["methods"]
    b1_keys = [
        ("GradientOnly-AGSDR-B", "Grad-Only B"),
        ("GradientOnly-AGSDR-C", "Grad-Only C"),
        ("Falsifier-NoisyStateProxy", "Noisy State"),
        ("StateAugmented-AGSDR-WX", "State-Aug WX"),
    ]
    x1 = np.arange(len(b1_keys))
    vals1 = [b1m[k]["minimax_regret_mean"] for k, _ in b1_keys]
    errs1 = [b1m[k]["minimax_regret_sem"] for k, _ in b1_keys]
    ax.axhline(block1["theoretical_t15_floor"], color="#d62728", ls="--", lw=1.3, label=f"T15 Floor ({block1['theoretical_t15_floor']:.4f})")
    ax.bar(x1, vals1, yerr=errs1, capsize=3.0, color=["#7f7f7f", "#d62728", "#ff7f0e", "#2ca02c"])
    ax.set_xticks(x1)
    ax.set_xticklabels([l for _, l in b1_keys], rotation=18, ha="right", fontsize=8)
    ax.set_ylabel("Worst-case minimax regret")
    ax.set_title("A. T15 Gradient-Only Floor vs. T17 State Resolution")
    ax.legend(frameon=False, fontsize=7.5)

    # Panel B: Block 2 Adaptive K_R(t) vs Matched Fixed-K across 4 ANNs
    ax = axes[1]
    x2 = np.arange(len(benchmarks))
    w = 0.20
    picks2 = [
        ("Supervised-AdamW-FLOPsMatched", "AdamW-FLOPs", "#444444"),
        ("Fixed-B-Layer-K5", "Fixed (5,5)", "#1f77b4"),
        ("Fixed-B-Layer-BudgetMatched", "Fixed-Matched", "#ff7f0e"),
        ("Adaptive-KR-B-Layer", "Adaptive K_R(t)", "#2ca02c"),
    ]
    for i, (k, lbl, col) in enumerate(picks2):
        vs = [block2[b]["methods"][k]["acc_mean"] for b in benchmarks]
        es = [block2[b]["methods"][k]["acc_sem"] for b in benchmarks]
        ax.bar(x2 + (i - 1.5) * w, vs, width=w, yerr=es, capsize=2.0, color=col, label=lbl)
    ax.set_xticks(x2)
    ax.set_xticklabels(["Unseen", "UnsupBias", "MLP3-Cor", "MLP3-Sp"], fontsize=8)
    ax.set_ylim(0.15, 0.96)
    ax.set_ylabel("Final test accuracy (Mean ± SEM, n=5)")
    ax.set_title("B. Adaptive K_R(t) vs. Matched Fixed-K & 3-Layer MLP")
    ax.legend(frameon=False, fontsize=7.2, loc="upper right")

    # Panel C: Block 3 SNN 2x2 Factorial + Adaptive-KR-SNN-X (n=8 seeds)
    ax = axes[2]
    picks3 = [
        ("Supervised-AdamW", "AdamW"),
        ("Static-GSDR-0.90", "Static-0.9"),
        ("SNN-X-KR1-KA1", "(1,1)"),
        ("SNN-X-KR5-KA1", "(5,1)"),
        ("SNN-X-KR1-KA5", "(1,5)"),
        ("SNN-X-KR5-KA5", "(5,5)"),
        ("Adaptive-KR-SNN-X", "Adapt-KR"),
    ]
    x3 = np.arange(len(picks3))
    vs3 = [snn_summary[k]["acc_mean"] for k, _ in picks3]
    es3 = [snn_summary[k]["acc_sem"] for k, _ in picks3]
    cols3 = ["black", "#7f7f7f", "#d62728", "#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]
    ax.bar(x3, vs3, yerr=es3, capsize=2.5, color=cols3)
    ax.set_xticks(x3)
    ax.set_xticklabels([l for _, l in picks3], rotation=22, ha="right", fontsize=8)
    ax.set_ylim(0.45, 0.85)
    ax.set_ylabel("Sparse SNN test accuracy (n=8)")
    ax.set_title("C. SNN 2x2 Sparse-Adaptation Factorial")

    fig.suptitle("AGSDR-P4f: State Resolution (T17), Adaptive K_R(t) Allocation (T18) & SNN Mechanism")
    fig.savefig(OUT_FIG, dpi=180)
    plt.close(fig)
    print(f"Wrote {OUT_JSON} and {OUT_FIG} in {out['runtime_s']:.2f}s")


if __name__ == "__main__":
    main()
