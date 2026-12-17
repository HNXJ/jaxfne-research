#!/usr/bin/env python3
"""AGSDR-P4g: Stochasticity Dissection (Experiment A: A1-A8), Curvature-Noise
Trace Interaction (T21: tr(H Sigma_G)), and Temporal Autocovariance Persistence (T22).

Seeds: [7001..7005] (n=5) for landscapes & ANNs; [7001..7008] (n=8) for LIF SNN.
Outputs:
  - results/agsdr/agsdr_p4g_stochasticity_dissection_v1.json
  - results/agsdr/fig_agsdr_p4g_stochasticity_dissection.png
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

from jomission.agsdr_theory import LayerwiseAdaptiveStats, NestedOptimizer  # noqa: E402
import run_agsdr_p4d_multiscale_and_ann as p4d  # noqa: E402
import run_agsdr_p5_snn_benchmarks as p5  # noqa: E402

OUT_JSON = ROOT / "results" / "agsdr" / "agsdr_p4g_stochasticity_dissection_v1.json"
OUT_FIG = ROOT / "results" / "agsdr" / "fig_agsdr_p4g_stochasticity_dissection.png"

SEEDS_ANN = [7001, 7002, 7003, 7004, 7005]
SEEDS_SNN = [7001, 7002, 7003, 7004, 7005, 7006, 7007, 7008]
T_CRIT_DF4 = 2.7764451051977987
T_CRIT_DF7 = 2.3646242515927844

ARMS = [
    "A1-Supervised-AdamW",
    "A2-Sup-IsotropicNoise",
    "A3-Sup-CovMatchedNoise",
    "A4-Sup-CorrAR1Noise",
    "A5-StaticGSDR-MeanR",
    "A6-StaticGSDR-StochR",
    "A7-AGSDR-B-Layer-11",
    "A8-TwoTimescale-55",
]


def _mean_sem(vals: list[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return float(np.mean(arr)), float(np.std(arr, ddof=1) / np.sqrt(arr.size))


def _paired_ci(a: list[float], b: list[float], t_crit: float) -> dict[str, float]:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    m = float(np.mean(diff))
    s = float(np.std(diff, ddof=1) / np.sqrt(diff.size))
    return {"mean_diff": m, "sem_diff": s, "ci95_low": m - t_crit * s, "ci95_high": m + t_crit * s}


def _landscape_trial(scenario: str, arm: str, seed: int) -> dict[str, float]:
    """Run analytical quadratic valley (H > 0) or double-well saddle (lambda_min < 0)."""
    rng = np.random.default_rng(int(seed) + (11 if scenario == "positive_valley" else 29))
    d = 8
    lr = 0.05
    n_steps = 160
    # Positive valley: H = diag([2.0, 2.0, 1.0, ..., 1.0])
    # Saddle escape: L(w) = -0.5 * 1.4 * w[0]^2 + 0.25 * w[0]^4 + 0.5 * sum_{j>=1} h_j * w[j]^2
    # Minimum is at (+/- sqrt(1.4), 0, ...), value -0.25 * 1.4^2 = -0.49; init near unstable saddle w[0]=0.02
    h_pos = np.array([2.0, 2.0, 1.2, 1.0, 0.8, 0.6, 0.5, 0.4], dtype=np.float64)
    if scenario == "positive_valley":
        w = np.array([0.8, -0.7, 0.5, -0.4, 0.3, -0.2, 0.2, -0.1], dtype=np.float64)
    else:
        w = np.array([0.008, 0.45, -0.35, 0.25, -0.20, 0.15, -0.10, 0.08], dtype=np.float64)

    # Structured auxiliary covariance Sigma_R loads negative/principal escape axis in saddle,
    # or isotropic/diagonal covariance in positive valley
    sigma_r_diag = np.array([0.90, 0.06, 0.06, 0.04, 0.04, 0.03, 0.03, 0.02], dtype=np.float64)
    trace_cov_r = float(np.sum(sigma_r_diag))
    iso_sd = np.sqrt(trace_cov_r / d)

    def _loss(wv: np.ndarray) -> float:
        if scenario == "positive_valley":
            return float(0.5 * np.sum(h_pos * (wv ** 2)))
        return float(-0.7 * (wv[0] ** 2) + 0.25 * (wv[0] ** 4) + 0.5 * np.sum(h_pos[1:] * (wv[1:] ** 2)))

    def _hess(wv: np.ndarray) -> np.ndarray:
        if scenario == "positive_valley":
            return h_pos.copy()
        h_diag = h_pos.copy()
        h_diag[0] = -1.4 + 3.0 * (wv[0] ** 2)
        return h_diag

    def _grad(wv: np.ndarray) -> np.ndarray:
        if scenario == "positive_valley":
            return h_pos * wv
        g = h_pos * wv
        g[0] = -1.4 * wv[0] + (wv[0] ** 3)
        return g

    # Track empirical lag covariances and tr(H Sigma_G)
    eps_hist: list[np.ndarray] = []
    tr_h_sigma_vals: list[float] = []
    ar_state = np.zeros(d, dtype=np.float64)
    cached_r = np.zeros(d, dtype=np.float64)
    cached_a = 0.5
    stats = LayerwiseAdaptiveStats(["w"], ema_decay=0.85, alpha_ema_decay=0.80)

    for t in range(n_steps):
        g_true = _grad(w)
        h_now = _hess(w)
        s_t = g_true + rng.normal(0.0, 0.05, size=d)
        # Auxiliary signal has structural mean toward target valley/saddle-well + covariance Sigma_R
        target_dir = np.zeros(d, dtype=np.float64) if scenario == "positive_valley" else np.array([np.sign(w[0] + 1e-6) * 1.1832] + [0.0] * (d - 1))
        mean_r = 0.65 * (w - target_dir)
        stoch_r = rng.normal(0.0, np.sqrt(sigma_r_diag))
        r_stoch = mean_r + stoch_r

        if arm == "A1-Supervised-AdamW":
            g_upd = s_t
            eps_t = s_t - g_true
        elif arm == "A2-Sup-IsotropicNoise":
            xi = rng.normal(0.0, iso_sd, size=d)
            g_upd = s_t + 0.5 * xi
            eps_t = (s_t - g_true) + 0.5 * xi
        elif arm == "A3-Sup-CovMatchedNoise":
            xi = rng.normal(0.0, np.sqrt(sigma_r_diag))
            g_upd = s_t + 0.5 * xi
            eps_t = (s_t - g_true) + 0.5 * xi
        elif arm == "A4-Sup-CorrAR1Noise":
            innov = rng.normal(0.0, np.sqrt(1.0 - 0.85 ** 2) * iso_sd, size=d)
            ar_state = 0.85 * ar_state + innov
            g_upd = s_t + 0.5 * ar_state
            eps_t = (s_t - g_true) + 0.5 * ar_state
        elif arm == "A5-StaticGSDR-MeanR":
            g_upd = 0.5 * s_t + 0.5 * mean_r
            eps_t = 0.5 * (s_t - g_true)
        elif arm == "A6-StaticGSDR-StochR":
            g_upd = 0.5 * s_t + 0.5 * r_stoch
            eps_t = 0.5 * (s_t - g_true) + 0.5 * stoch_r
        elif arm == "A7-AGSDR-B-Layer-11":
            st = stats.update({"w": s_t}, {"w": r_stoch})
            a = stats.compute_alphas("AGSDR-B", st)["w"]
            g_upd = a * s_t + (1.0 - a) * r_stoch
            eps_t = a * (s_t - g_true) + (1.0 - a) * stoch_r
        elif arm == "A8-TwoTimescale-55":
            if t % 5 == 0:
                cached_r = r_stoch.copy()
                st = stats.update({"w": s_t}, {"w": cached_r})
                cached_a = stats.compute_alphas("AGSDR-B", st)["w"]
            g_upd = cached_a * s_t + (1.0 - cached_a) * cached_r
            eps_t = cached_a * (s_t - g_true) + (1.0 - cached_a) * (cached_r - mean_r)
        else:
            raise ValueError(arm)

        eps_hist.append(eps_t.copy())
        tr_h_sigma_vals.append(float(np.sum(h_now * (eps_t ** 2))))
        w = np.clip(w - lr * g_upd, -3.0, 3.0)

    eps_mat = np.stack(eps_hist, axis=0)
    sum_var = float(np.sum(np.sum(eps_mat, axis=0) ** 2))
    diag_var = float(np.sum(eps_mat ** 2))
    persistence_ratio = sum_var / max(diag_var, 1e-12)
    final_loss = _loss(w)
    escaped = 1.0 if (scenario == "saddle_escape" and abs(w[0]) > 0.8) else (1.0 if final_loss < 0.05 else 0.0)
    return {
        "final_loss": float(final_loss),
        "success_or_escape": float(escaped),
        "tr_h_sigma_mean": float(np.mean(tr_h_sigma_vals)),
        "persistence_var_ratio": float(persistence_ratio),
    }


def _ann_stochasticity_trial(benchmark: str, arm: str, seed: int) -> dict[str, float]:
    """Run Experiment A (A1-A8) on corrupted Two-Moons or 10% sparse Digits."""
    rng = np.random.default_rng(int(seed) + 411)
    if benchmark == "moons_corrupt":
        ds = p4d._make_moons_dataset(seed, d_in=24)
        y_clean = ds["y_train"].copy()
        flip = rng.random(size=y_clean.shape[0]) < 0.42
        y_tr = np.where(flip, 1 - y_clean, y_clean)
        sparse_frac = 1.0
        n_steps = 360
    else:
        ds = p4d._make_digits8x8_dataset(seed)
        y_tr = ds["y_train"]
        sparse_frac = 0.10
        n_steps = 360

    x_tr = ds["x_train"]
    n_tr, d_in = x_tr.shape
    d_hid, d_out = 64, int(ds.get("d_out", np.max(y_tr) + 1))
    sup_idx = rng.choice(n_tr, size=n_tr if sparse_frac >= 1.0 else max(int(sparse_frac * n_tr), 64), replace=False)

    w1 = rng.normal(0.0, np.sqrt(2.0 / d_in), size=(d_in, d_hid))
    b1 = np.zeros(d_hid, dtype=np.float64)
    w2 = rng.normal(0.0, np.sqrt(2.0 / d_hid), size=(d_hid, d_out))
    b2 = np.zeros(d_out, dtype=np.float64)
    enc_opts = {
        "w1": NestedOptimizer("adamw", w1.shape, lr=0.015, weight_decay=1e-4),
        "b1": NestedOptimizer("adamw", b1.shape, lr=0.015, weight_decay=0.0),
    }
    head_opts = {
        "w2": NestedOptimizer("adamw", w2.shape, lr=0.015, weight_decay=1e-4),
        "b2": NestedOptimizer("adamw", b2.shape, lr=0.015, weight_decay=0.0),
    }
    layer_stats = LayerwiseAdaptiveStats(["w1", "b1"], ema_decay=0.88, alpha_ema_decay=0.82)

    # Estimate R covariance scale on initial step to calibrate A2/A3/A4 noise levels fairly
    r0_samples = [p4d._unsup_consistency_grads(x_tr[rng.choice(n_tr, size=64, replace=False)], w1, b1, rng) for _ in range(8)]
    r0_w1 = np.stack([x[0] for x in r0_samples], axis=0)
    r0_b1 = np.stack([x[1] for x in r0_samples], axis=0)
    r_sd_w1 = np.maximum(np.std(r0_w1, axis=0), 1e-4)
    r_sd_b1 = np.maximum(np.std(r0_b1, axis=0), 1e-4)
    iso_w1 = float(np.sqrt(np.mean(r_sd_w1 ** 2)))
    iso_b1 = float(np.sqrt(np.mean(r_sd_b1 ** 2)))

    ar_w1 = np.zeros_like(w1)
    ar_b1 = np.zeros_like(b1)
    cached_r: tuple[np.ndarray, np.ndarray] | None = None
    cached_a = {"w1": 0.5, "b1": 0.5}
    eps_hist: list[np.ndarray] = []

    t0 = time.perf_counter()
    for t in range(n_steps):
        bi_s = rng.choice(sup_idx, size=64, replace=False)
        gw1_s, gb1_s, gw2_s, gb2_s, _ = p4d._sup_grads(x_tr[bi_s], y_tr[bi_s], w1, b1, w2, b2)

        if arm == "A1-Supervised-AdamW":
            r1, rb1 = np.zeros_like(gw1_s), np.zeros_like(gb1_s)
            alphas = {"w1": 1.0, "b1": 1.0}
        elif arm == "A2-Sup-IsotropicNoise":
            r1 = rng.normal(0.0, iso_w1, size=w1.shape)
            rb1 = rng.normal(0.0, iso_b1, size=b1.shape)
            alphas = {"w1": 0.5, "b1": 0.5}
        elif arm == "A3-Sup-CovMatchedNoise":
            r1 = rng.normal(0.0, r_sd_w1)
            rb1 = rng.normal(0.0, r_sd_b1)
            alphas = {"w1": 0.5, "b1": 0.5}
        elif arm == "A4-Sup-CorrAR1Noise":
            scale_in = np.sqrt(1.0 - 0.80 ** 2)
            ar_w1 = 0.80 * ar_w1 + rng.normal(0.0, scale_in * iso_w1, size=w1.shape)
            ar_b1 = 0.80 * ar_b1 + rng.normal(0.0, scale_in * iso_b1, size=b1.shape)
            r1, rb1 = ar_w1.copy(), ar_b1.copy()
            alphas = {"w1": 0.5, "b1": 0.5}
        elif arm == "A5-StaticGSDR-MeanR":
            # Full-batch smoothed mean R approximation (mean over 4 minibatches to suppress sampling noise)
            acc_w, acc_b = np.zeros_like(w1), np.zeros_like(b1)
            for _ in range(4):
                rw, rb = p4d._unsup_consistency_grads(x_tr[rng.choice(n_tr, size=64, replace=False)], w1, b1, rng)
                acc_w += rw * 0.25
                acc_b += rb * 0.25
            r1, rb1 = acc_w, acc_b
            alphas = {"w1": 0.5, "b1": 0.5}
        elif arm == "A6-StaticGSDR-StochR":
            r1, rb1 = p4d._unsup_consistency_grads(x_tr[rng.choice(n_tr, size=64, replace=False)], w1, b1, rng)
            alphas = {"w1": 0.5, "b1": 0.5}
        elif arm == "A7-AGSDR-B-Layer-11":
            r1, rb1 = p4d._unsup_consistency_grads(x_tr[rng.choice(n_tr, size=64, replace=False)], w1, b1, rng)
            lst = layer_stats.update({"w1": gw1_s.ravel(), "b1": gb1_s.ravel()}, {"w1": r1.ravel(), "b1": rb1.ravel()})
            alphas = layer_stats.compute_alphas("AGSDR-B", lst)
        elif arm == "A8-TwoTimescale-55":
            if cached_r is None or (t % 5 == 0):
                cached_r = p4d._unsup_consistency_grads(x_tr[rng.choice(n_tr, size=64, replace=False)], w1, b1, rng)
                lst = layer_stats.update(
                    {"w1": gw1_s.ravel(), "b1": gb1_s.ravel()},
                    {"w1": cached_r[0].ravel(), "b1": cached_r[1].ravel()},
                )
                cached_a = layer_stats.compute_alphas("AGSDR-B", lst)
            r1, rb1 = cached_r
            alphas = cached_a
        else:
            raise ValueError(arm)

        if t % 10 == 0:
            eps_hist.append(((1.0 - alphas["w1"]) * r1.ravel())[:64])

        w1 = enc_opts["w1"].step(w1, gw1_s, r1, alphas["w1"])
        b1 = enc_opts["b1"].step(b1, gb1_s, rb1, alphas["b1"])
        w2 = head_opts["w2"].step(w2, gw2_s, gw2_s, 1.0)
        b2 = head_opts["b2"].step(b2, gb2_s, gb2_s, 1.0)

    wall_s = time.perf_counter() - t0
    _, _, _, _, acc_test = p4d._sup_grads(ds["x_test"], ds["y_test"], w1, b1, w2, b2)
    eps_mat = np.stack(eps_hist, axis=0)
    pers_ratio = float(np.sum(np.sum(eps_mat, axis=0) ** 2) / max(np.sum(eps_mat ** 2), 1e-12))
    return {"final_acc": float(acc_test), "wall_s": float(wall_s), "persistence_var_ratio": pers_ratio}


def _snn_persistence_trial(arm: str, seed: int) -> dict[str, float]:
    """Compare SNN-X under (1,1) vs (5,5) vs AR(1)-noise vs Static-CovMatched on 10% sparse LIF SNN."""
    ds = p5._make_spike_dataset(seed)
    rng = np.random.default_rng(int(seed) + 523)
    x_tr, y_tr = ds["x_train"], ds["y_train_clean"]
    n_tr = x_tr.shape[0]
    sparse_idx = rng.choice(n_tr, size=max(int(0.10 * n_tr), p5.BATCH_SIZE), replace=False)

    w1 = rng.normal(0.0, 0.25, size=(p5.D_IN, p5.D_HID))
    b1 = np.zeros(p5.D_HID, dtype=np.float64)
    w2 = rng.normal(0.0, 0.22, size=(p5.D_HID, p5.D_OUT))
    b2 = np.zeros(p5.D_OUT, dtype=np.float64)
    bcm_thresh = np.full(p5.D_HID, 0.08, dtype=np.float64)
    opt_w1 = NestedOptimizer("adamw", w1.shape, lr=0.02, weight_decay=1e-4)
    opt_b1 = NestedOptimizer("adamw", b1.shape, lr=0.02, weight_decay=0.0)
    opt_w2 = NestedOptimizer("adamw", w2.shape, lr=0.02, weight_decay=1e-4)
    opt_b2 = NestedOptimizer("adamw", b2.shape, lr=0.02, weight_decay=0.0)

    r0_list = [p5._local_oja_bcm_update(x_tr[rng.choice(n_tr, size=p5.BATCH_SIZE, replace=False)], w1, b1, bcm_thresh.copy())[0] for _ in range(6)]
    r_sd = np.maximum(np.std(np.stack(r0_list, axis=0), axis=0), 1e-4)
    iso_sd = float(np.sqrt(np.mean(r_sd ** 2)))
    ar_w1 = np.zeros_like(w1)
    cached_r: tuple[np.ndarray, np.ndarray] | None = None
    aux_norms: list[float] = []

    t0 = time.perf_counter()
    for t in range(p5.N_STEPS):
        bi_s = rng.choice(sparse_idx, size=p5.BATCH_SIZE, replace=False)
        gw1_s, gb1_s, gw2_s, gb2_s, _, _, _ = p5._lif_forward_and_surrogate_grads(x_tr[bi_s], y_tr[bi_s], w1, b1, w2, b2)
        if arm == "A1-Supervised-AdamW":
            r1, rb1 = np.zeros_like(gw1_s), np.zeros_like(gb1_s)
            alpha_t = 1.0
        elif arm == "A2-Sup-IsotropicNoise":
            r1 = rng.normal(0.0, iso_sd, size=w1.shape)
            rb1 = np.zeros_like(b1)
            alpha_t = 0.5
        elif arm == "A3-Sup-CovMatchedNoise":
            r1 = rng.normal(0.0, r_sd)
            rb1 = np.zeros_like(b1)
            alpha_t = 0.5
        elif arm == "A4-Sup-CorrAR1Noise":
            ar_w1 = 0.80 * ar_w1 + rng.normal(0.0, np.sqrt(1.0 - 0.80 ** 2) * iso_sd, size=w1.shape)
            r1 = ar_w1.copy()
            rb1 = np.zeros_like(b1)
            alpha_t = 0.5
        elif arm == "A6-StaticGSDR-StochR":
            bi_u = rng.choice(n_tr, size=p5.BATCH_SIZE, replace=False)
            r1, rb1, bcm_thresh = p5._local_oja_bcm_update(x_tr[bi_u], w1, b1, bcm_thresh)
            alpha_t = 0.5
        elif arm == "A8-Persistent-KR5":
            if cached_r is None or (t % 5 == 0):
                bi_u = rng.choice(n_tr, size=p5.BATCH_SIZE, replace=False)
                rw1, rb1, bcm_thresh = p5._local_oja_bcm_update(x_tr[bi_u], w1, b1, bcm_thresh)
                cached_r = (rw1, rb1)
            r1, rb1 = cached_r
            alpha_t = 0.5
        else:
            raise ValueError(arm)

        aux_norms.append(float((1.0 - alpha_t) * np.linalg.norm(r1)))
        w1 = opt_w1.step(w1, gw1_s, r1, alpha_t)
        b1 = opt_b1.step(b1, gb1_s, rb1, alpha_t)
        w2 = opt_w2.step(w2, gw2_s, gw2_s, 1.0)
        b2 = opt_b2.step(b2, gb2_s, gb2_s, 1.0)

    wall_s = time.perf_counter() - t0
    _, _, _, _, _, _, acc_test = p5._lif_forward_and_surrogate_grads(ds["x_test"], ds["y_test"], w1, b1, w2, b2)
    return {"final_acc": float(acc_test), "wall_s": float(wall_s), "aux_step_norm_mean": float(np.mean(aux_norms))}


def main() -> None:
    t0 = time.time()
    landscapes: dict[str, Any] = {}
    for sc in ("positive_valley", "saddle_escape"):
        raw = {arm: [_landscape_trial(sc, arm, s) for s in SEEDS_ANN] for arm in ARMS}
        sup = [r["final_loss"] for r in raw["A1-Supervised-AdamW"]]
        summary = {}
        for arm in ARMS:
            runs = raw[arm]
            lm, ls = _mean_sem([r["final_loss"] for r in runs])
            em, _ = _mean_sem([r["success_or_escape"] for r in runs])
            tm, ts = _mean_sem([r["tr_h_sigma_mean"] for r in runs])
            pm, _ = _mean_sem([r["persistence_var_ratio"] for r in runs])
            summary[arm] = {
                "is_oracle": False,
                "final_loss_mean": lm,
                "final_loss_sem": ls,
                "success_rate": em,
                "tr_h_sigma_mean": tm,
                "tr_h_sigma_sem": ts,
                "persistence_var_ratio_mean": pm,
                "loss_diff_vs_supervised": _paired_ci([r["final_loss"] for r in runs], sup, T_CRIT_DF4),
            }
        landscapes[sc] = summary

    ann: dict[str, Any] = {}
    for bm in ("moons_corrupt", "digits_sparse"):
        raw = {arm: [_ann_stochasticity_trial(bm, arm, s) for s in SEEDS_ANN] for arm in ARMS}
        sup = [r["final_acc"] for r in raw["A1-Supervised-AdamW"]]
        cov = [r["final_acc"] for r in raw["A3-Sup-CovMatchedNoise"]]
        w0 = max(float(np.mean([r["wall_s"] for r in raw["A1-Supervised-AdamW"]])), 1e-9)
        summary = {}
        for arm in ARMS:
            runs = raw[arm]
            am, as_ = _mean_sem([r["final_acc"] for r in runs])
            wm = float(np.mean([r["wall_s"] for r in runs]))
            summary[arm] = {
                "is_oracle": False,
                "acc_mean": am,
                "acc_sem": as_,
                "persistence_var_ratio_mean": float(np.mean([r["persistence_var_ratio"] for r in runs])),
                "overhead_vs_adamw_pct": 100.0 * (wm - w0) / w0,
                "contrast_vs_supervised": _paired_ci([r["final_acc"] for r in runs], sup, T_CRIT_DF4),
                "contrast_vs_cov_matched": _paired_ci([r["final_acc"] for r in runs], cov, T_CRIT_DF4),
            }
        ann[bm] = summary

    snn_arms = [
        "A1-Supervised-AdamW",
        "A2-Sup-IsotropicNoise",
        "A3-Sup-CovMatchedNoise",
        "A4-Sup-CorrAR1Noise",
        "A6-StaticGSDR-StochR",
        "A8-Persistent-KR5",
    ]
    snn_raw = {arm: [_snn_persistence_trial(arm, s) for s in SEEDS_SNN] for arm in snn_arms}
    snn_sup = [r["final_acc"] for r in snn_raw["A1-Supervised-AdamW"]]
    snn_cov = [r["final_acc"] for r in snn_raw["A3-Sup-CovMatchedNoise"]]
    snn_summary = {}
    for arm in snn_arms:
        runs = snn_raw[arm]
        am, as_ = _mean_sem([r["final_acc"] for r in runs])
        snn_summary[arm] = {
            "is_oracle": False,
            "acc_mean": am,
            "acc_sem": as_,
            "aux_step_norm_mean": float(np.mean([r["aux_step_norm_mean"] for r in runs])),
            "contrast_vs_supervised": _paired_ci([r["final_acc"] for r in runs], snn_sup, T_CRIT_DF7),
            "contrast_vs_cov_matched": _paired_ci([r["final_acc"] for r in runs], snn_cov, T_CRIT_DF7),
        }

    out = {
        "schema_version": "agsdr.p4g_stochasticity_dissection.v1",
        "seeds_ann": SEEDS_ANN,
        "seeds_snn": SEEDS_SNN,
        "landscapes_t21_t22": landscapes,
        "ann_experiment_a": ann,
        "snn_persistence_experiment_a": snn_summary,
        "runtime_s": round(time.time() - t0, 2),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")

    # 3-panel figure
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.5), constrained_layout=True)
    short = ["A1 Sup", "A2 Iso", "A3 Cov", "A4 AR1", "A5 MeanR", "A6 StocR", "A7 AGSDR", "A8 TT55"]

    ax = axes[0]
    x = np.arange(len(ARMS))
    w = 0.36
    ax.bar(x - w / 2, [landscapes["positive_valley"][a]["final_loss_mean"] for a in ARMS], width=w, color="#1f77b4", label="H>0 Valley Loss")
    ax.bar(x + w / 2, [landscapes["saddle_escape"][a]["final_loss_mean"] for a in ARMS], width=w, color="#d62728", label="Saddle Loss (-0.49=opt)")
    ax.axhline(-0.49, color="#d62728", ls="--", lw=1.0, alpha=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(short, rotation=26, ha="right", fontsize=7.5)
    ax.set_ylabel("Final loss (n=5)")
    ax.set_title("A. T21 Noise-Curvature & Saddle Escape")
    ax.legend(frameon=False, fontsize=7.2)

    ax = axes[1]
    ax.bar(
        x - w / 2,
        [ann["moons_corrupt"][a]["acc_mean"] for a in ARMS],
        width=w,
        yerr=[ann["moons_corrupt"][a]["acc_sem"] for a in ARMS],
        capsize=2.0,
        color="#2ca02c",
        label="Moons Corrupt",
    )
    ax.bar(
        x + w / 2,
        [ann["digits_sparse"][a]["acc_mean"] for a in ARMS],
        width=w,
        yerr=[ann["digits_sparse"][a]["acc_sem"] for a in ARMS],
        capsize=2.0,
        color="#ff7f0e",
        label="Digits Sparse 10%",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(short, rotation=26, ha="right", fontsize=7.5)
    ax.set_ylim(0.15, 0.85)
    ax.set_ylabel("Test accuracy (n=5)")
    ax.set_title("B. Exp A: Information vs. Noise Dissection")
    ax.legend(frameon=False, fontsize=7.2)

    ax = axes[2]
    x3 = np.arange(len(snn_arms))
    s_short = ["A1 Sup", "A2 Iso", "A3 Cov", "A4 AR1", "A6 StocR", "A8 KR=5"]
    vs3 = [snn_summary[a]["acc_mean"] for a in snn_arms]
    es3 = [snn_summary[a]["acc_sem"] for a in snn_arms]
    ax.bar(x3, vs3, yerr=es3, capsize=2.5, color=["black", "#7f7f7f", "#ff7f0e", "#9467bd", "#d62728", "#2ca02c"])
    ax.set_xticks(x3)
    ax.set_xticklabels(s_short, rotation=22, ha="right", fontsize=8)
    ax.set_ylim(0.35, 0.85)
    ax.set_ylabel("Sparse LIF SNN accuracy (n=8)")
    ax.set_title("C. SNN Persistence (T22) vs. Noise Controls")

    fig.suptitle("AGSDR-P4g: Stochasticity Dissection (A1-A8), Noise-Curvature & Temporal Persistence")
    fig.savefig(OUT_FIG, dpi=180)
    plt.close(fig)
    print(f"Wrote {OUT_JSON} and {OUT_FIG} in {out['runtime_s']:.2f}s")


if __name__ == "__main__":
    main()
