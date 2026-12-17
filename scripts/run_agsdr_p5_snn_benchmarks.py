#!/usr/bin/env python3
"""AGSDR-P5: Deterministic LIF Spiking Neural Network Learning Benchmarks.

Pure NumPy deterministic Leaky Integrate-and-Fire (LIF) network (24 -> 48 LIF -> 6)
trained with SuperSpike surrogate-gradient supervised updates (S_t) and strictly
label-free local Oja/BCM synaptic plasticity (R_t), integrated via AGSDR nested
AdamW optimization across 3 regimes (5 seeds):
  1. clean (100% clean labels)
  2. sparse_supervision (10% labeled + 90% unlabeled pool for local plasticity R_t)
  3. corrupted_labels (30% symmetric train label noise, clean held-out test)

Outputs:
  - results/agsdr/agsdr_p5_snn_benchmarks_v1.json
  - results/agsdr/fig_agsdr_p5_snn.png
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
    compute_candidate_alpha,
)

OUT_JSON = ROOT / "results" / "agsdr" / "agsdr_p5_snn_benchmarks_v1.json"
OUT_FIG = ROOT / "results" / "agsdr" / "fig_agsdr_p5_snn.png"

D_IN = 24
D_HID = 48
D_OUT = 6
T_SIM = 12
N_STEPS = 180
BATCH_SIZE = 48
BETA_MEM = 0.85
V_TH = 1.0
SURR_GAMMA = 4.0
SEEDS = [3001, 3002, 3003, 3004, 3005]


def _make_spike_dataset(
    seed: int, n_train: int = 480, n_test: int = 300
) -> dict[str, Any]:
    """Generate deterministic 6-class spatiotemporal spike trains with nonlinear overlap."""
    rng = np.random.default_rng(int(seed))
    # 6 class prototypes in R^24 with partial overlap + nonlinear rate modulation
    protos = rng.normal(0.0, 1.0, size=(D_OUT, D_IN))
    total = n_train + n_test
    y_clean = rng.integers(0, D_OUT, size=total)
    drive = 1.0 * protos[y_clean] + rng.normal(0.0, 1.45, size=(total, D_IN))
    probs = 1.0 / (1.0 + np.exp(-1.5 * drive))
    probs = np.clip(0.03 + 0.82 * probs, 0.03, 0.85)
    # Deterministic spike trains (total, T_SIM, D_IN)
    spikes = (rng.uniform(0.0, 1.0, size=(total, T_SIM, D_IN)) < probs[:, None, :]).astype(np.float64)

    return {
        "x_train": spikes[:n_train],
        "y_train_clean": y_clean[:n_train],
        "x_test": spikes[n_train:],
        "y_test": y_clean[n_train:],
    }


def _lif_forward_and_surrogate_grads(
    x_seq: np.ndarray,
    y: np.ndarray,
    w1: np.ndarray,
    b1: np.ndarray,
    w2: np.ndarray,
    b2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Deterministic LIF forward pass + SuperSpike surrogate BPTT supervised gradients."""
    bsz = x_seq.shape[0]
    u = np.zeros((bsz, D_HID), dtype=np.float64)
    s_prev = np.zeros((bsz, D_HID), dtype=np.float64)
    u_hist = np.zeros((T_SIM, bsz, D_HID), dtype=np.float64)
    s_hist = np.zeros((T_SIM, bsz, D_HID), dtype=np.float64)

    for t in range(T_SIM):
        u = BETA_MEM * u + x_seq[:, t, :] @ w1 + b1 - V_TH * s_prev
        s = (u >= V_TH).astype(np.float64)
        u_hist[t] = u
        s_hist[t] = s
        s_prev = s

    r_hid = np.mean(s_hist, axis=0)  # (bsz, D_HID)
    logits = r_hid @ w2 + b2
    logits = logits - np.max(logits, axis=1, keepdims=True)
    exp_l = np.exp(logits)
    probs = exp_l / np.sum(exp_l, axis=1, keepdims=True)
    loss = -float(np.mean(np.log(np.maximum(probs[np.arange(bsz), y], 1e-12))))
    acc = float(np.mean(np.argmax(probs, axis=1) == y))

    dlogits = probs
    dlogits[np.arange(bsz), y] -= 1.0
    dlogits /= float(bsz)
    gw2 = r_hid.T @ dlogits
    gb2 = np.sum(dlogits, axis=0)

    dr_hid = dlogits @ w2.T
    ds_t = dr_hid / float(T_SIM)

    gw1 = np.zeros_like(w1)
    gb1 = np.zeros_like(b1)
    du_next = np.zeros((bsz, D_HID), dtype=np.float64)
    for t in range(T_SIM - 1, -1, -1):
        surr = 1.0 / (1.0 + SURR_GAMMA * np.abs(u_hist[t] - V_TH)) ** 2
        du = surr * (ds_t - V_TH * du_next) + BETA_MEM * du_next
        gw1 += x_seq[:, t, :].T @ du
        gb1 += np.sum(du, axis=0)
        du_next = du

    return gw1, gb1, gw2, gb2, r_hid, loss, acc


def _local_oja_bcm_update(
    x_seq: np.ndarray,
    w1: np.ndarray,
    b1: np.ndarray,
    bcm_thresh: np.ndarray,
    ema_decay: float = 0.9,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strictly label-free local Oja/BCM plasticity rule returned as descent-signed R_t."""
    bsz = x_seq.shape[0]
    u = np.zeros((bsz, D_HID), dtype=np.float64)
    s_prev = np.zeros((bsz, D_HID), dtype=np.float64)
    s_sum = np.zeros((bsz, D_HID), dtype=np.float64)
    for t in range(T_SIM):
        u = BETA_MEM * u + x_seq[:, t, :] @ w1 + b1 - V_TH * s_prev
        s = (u >= V_TH).astype(np.float64)
        s_sum += s
        s_prev = s
    y_post = s_sum / float(T_SIM)
    x_pre = np.mean(x_seq, axis=1)  # (bsz, D_IN)

    new_thresh = ema_decay * bcm_thresh + (1.0 - ema_decay) * np.mean(y_post ** 2, axis=0)
    # Oja-stabilized BCM Hebbian plasticity (ascent direction -> negated for descent)
    phi_bcm = y_post * (y_post - new_thresh[None, :])
    oja_norm = np.mean(y_post ** 2, axis=0, keepdims=True)
    dw_hebb = (x_pre.T @ phi_bcm) / float(bsz) - 0.5 * w1 * oja_norm
    # Homeostatic target firing rate ~ 0.25 for hidden bias
    db_homeo = np.mean(y_post - 0.25, axis=0)
    r_w1 = -0.25 * dw_hebb
    r_b1 = 0.05 * db_homeo
    return r_w1, r_b1, new_thresh


def _run_one(method: str, regime: str, seed: int) -> dict[str, Any]:
    ds = _make_spike_dataset(seed)
    rng = np.random.default_rng(int(seed) + 77)

    x_tr = ds["x_train"]
    y_tr = ds["y_train_clean"].copy()
    if regime == "sparse_supervision":
        sup_idx = np.arange(48)  # 10% labeled (48 / 480)
    elif regime == "corrupted_labels":
        sup_idx = np.arange(x_tr.shape[0])
        flip_mask = rng.uniform(size=y_tr.shape[0]) < 0.30
        n_flips = int(np.sum(flip_mask))
        y_tr[flip_mask] = (y_tr[flip_mask] + rng.integers(1, D_OUT, size=n_flips)) % D_OUT
    else:
        sup_idx = np.arange(x_tr.shape[0])

    w1 = rng.normal(0.0, np.sqrt(1.5 / D_IN), size=(D_IN, D_HID))
    b1 = np.full(D_HID, 0.05, dtype=np.float64)
    w2 = rng.normal(0.0, np.sqrt(1.0 / D_HID), size=(D_HID, D_OUT))
    b2 = np.zeros(D_OUT, dtype=np.float64)

    lr = 0.025
    wd = 1e-4
    opt_w1 = NestedOptimizer("adamw", w1.shape, lr=lr, weight_decay=wd)
    opt_b1 = NestedOptimizer("adamw", b1.shape, lr=lr, weight_decay=0.0)
    opt_w2 = NestedOptimizer("adamw", w2.shape, lr=lr, weight_decay=wd)
    opt_b2 = NestedOptimizer("adamw", b2.shape, lr=lr, weight_decay=0.0)

    bcm_thresh = np.full(D_HID, 0.06, dtype=np.float64)
    stats = AdaptiveRuleStats(ema_decay=0.90, alpha_ema_decay=0.85)
    alphas: list[float] = []
    test_accs: list[float] = []
    mean_rates: list[float] = []

    t_start = time.perf_counter()
    for t in range(N_STEPS):
        bi_s = rng.choice(sup_idx, size=min(BATCH_SIZE, sup_idx.size), replace=False)
        bi_u = rng.integers(0, x_tr.shape[0], size=BATCH_SIZE)

        gw1_s, gb1_s, gw2_s, gb2_s, _, _, _ = _lif_forward_and_surrogate_grads(
            x_tr[bi_s], y_tr[bi_s], w1, b1, w2, b2
        )
        rw1_u, rb1_u, bcm_thresh = _local_oja_bcm_update(x_tr[bi_u], w1, b1, bcm_thresh)

        s_vec = np.concatenate([gw1_s.ravel(), gb1_s.ravel()])
        r_vec = np.concatenate([rw1_u.ravel(), rb1_u.ravel()])

        if method == "Supervised-AdamW":
            alpha_t = 1.0
        elif method == "Static-GSDR-0.50":
            alpha_t = 0.50
        elif method == "Scheduled-GSDR":
            alpha_t = 0.30 + 0.60 * (t / max(1, N_STEPS - 1))
        elif method == "Practical-AGSDR-H":
            st = stats.update(s_vec, r_vec)
            alpha_t = stats.smooth_alpha(compute_candidate_alpha("AGSDR-B", st))
        elif method.startswith("Practical-"):
            st = stats.update(s_vec, r_vec)
            cand = method.replace("Practical-", "")
            alpha_t = compute_candidate_alpha(cand, st)
        else:
            raise ValueError(f"Unknown method: {method!r}")

        alphas.append(float(alpha_t))
        w1 = opt_w1.step(w1, gw1_s, rw1_u, alpha_t)
        b1 = opt_b1.step(b1, gb1_s, rb1_u, alpha_t)
        w2 = opt_w2.step(w2, gw2_s, gw2_s, 1.0)
        b2 = opt_b2.step(b2, gb2_s, gb2_s, 1.0)

        if (t + 1) % 10 == 0 or t == N_STEPS - 1:
            _, _, _, _, r_te, _, acc_te = _lif_forward_and_surrogate_grads(
                ds["x_test"], ds["y_test"], w1, b1, w2, b2
            )
            test_accs.append(acc_te)
            mean_rates.append(float(np.mean(r_te)))

    wall_s = time.perf_counter() - t_start
    _, _, _, _, r_te, loss_te, acc_te = _lif_forward_and_surrogate_grads(
        ds["x_test"], ds["y_test"], w1, b1, w2, b2
    )
    return {
        "test_acc": acc_te,
        "test_loss": loss_te,
        "mean_hid_rate": float(np.mean(r_te)),
        "wall_s": wall_s,
        "mean_alpha": float(np.mean(alphas)),
        "acc_curve": test_accs,
    }


def main() -> None:
    t0 = time.time()
    methods = [
        "Supervised-AdamW",
        "Static-GSDR-0.50",
        "Scheduled-GSDR",
        "Practical-AGSDR-V",
        "Practical-AGSDR-C",
        "Practical-AGSDR-B",
        "Practical-AGSDR-H",
    ]
    regimes = ["clean", "sparse_supervision", "corrupted_labels"]
    summary: dict[str, dict[str, Any]] = {}

    for reg in regimes:
        summary[reg] = {}
        sup_wall = None
        for m in methods:
            runs = [_run_one(m, reg, s) for s in SEEDS]
            wall_mean = float(np.mean([r["wall_s"] for r in runs]))
            if m == "Supervised-AdamW":
                sup_wall = wall_mean
            accs = [r["test_acc"] for r in runs]
            losses = [r["test_loss"] for r in runs]
            rates = [r["mean_hid_rate"] for r in runs]
            summary[reg][m] = {
                "test_acc_mean": float(np.mean(accs)),
                "test_acc_sem": float(np.std(accs, ddof=1) / np.sqrt(len(SEEDS))),
                "test_loss_mean": float(np.mean(losses)),
                "test_loss_sem": float(np.std(losses, ddof=1) / np.sqrt(len(SEEDS))),
                "mean_hid_rate": float(np.mean(rates)),
                "wall_s_mean": wall_mean,
                "overhead_vs_sup_pct": 0.0 if sup_wall is None else 100.0 * (wall_mean - sup_wall) / max(sup_wall, 1e-9),
                "mean_alpha": float(np.mean([r["mean_alpha"] for r in runs])),
                "acc_curve_mean": np.mean([r["acc_curve"] for r in runs], axis=0).tolist(),
            }

    out = {
        "schema_version": "agsdr.p5_snn_benchmarks.v1",
        "architecture": f"{D_IN}->{D_HID}(LIF,T={T_SIM})->{D_OUT}",
        "supervised_rule": "SuperSpike surrogate-gradient BPTT",
        "unsupervised_rule": "label-free local Oja/BCM synaptic plasticity + firing-rate homeostasis",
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
    cols = {
        "Supervised-AdamW": "black",
        "Static-GSDR-0.50": "#7f7f7f",
        "Scheduled-GSDR": "#9467bd",
        "Practical-AGSDR-V": "#1f77b4",
        "Practical-AGSDR-C": "#2ca02c",
        "Practical-AGSDR-B": "#d62728",
        "Practical-AGSDR-H": "#8c564b",
    }
    x_eval = [10 * (i + 1) for i in range(len(summary["clean"]["Supervised-AdamW"]["acc_curve_mean"]))]

    for ax, (reg, ttl) in zip(
        [axes[0, 0], axes[0, 1], axes[1, 0]],
        [
            ("clean", "A. Clean Supervision (100% labels)"),
            ("sparse_supervision", "B. Sparse Supervision (10% labeled + 90% local Oja/BCM)"),
            ("corrupted_labels", "C. Corrupted Labels (30% noise, clean test)"),
        ],
    ):
        for m in methods:
            ls = "--" if m in ("Supervised-AdamW", "Static-GSDR-0.50") else "-"
            ax.plot(x_eval, summary[reg][m]["acc_curve_mean"], ls=ls, color=cols[m], lw=1.7, label=m)
        ax.set_xlabel("Training step")
        ax.set_ylabel("Held-out test accuracy")
        ax.set_ylim(0.15, 1.0)
        ax.set_title(ttl)
        ax.legend(frameon=False, fontsize=6.8, ncol=2)

    ax = axes[1, 1]
    bar_m = ["Supervised-AdamW", "Static-GSDR-0.50", "Practical-AGSDR-C", "Practical-AGSDR-B", "Practical-AGSDR-H"]
    x = np.arange(len(regimes))
    w = 0.15
    for bi, m in enumerate(bar_m):
        vals = [summary[reg][m]["test_acc_mean"] for reg in regimes]
        errs = [summary[reg][m]["test_acc_sem"] for reg in regimes]
        ax.bar(x + (bi - 2.0) * w, vals, width=w, yerr=errs, color=cols[m], capsize=2.0, label=m)
    ax.set_xticks(x)
    ax.set_xticklabels(["Clean 100%", "Sparse 10%", "Corrupted 30%"])
    ax.set_ylim(0.0, 1.15)
    ax.set_ylabel("Final held-out test accuracy")
    ax.set_title("D. Final SNN Test Accuracy (Mean ± SEM, n=5)")
    ax.legend(loc="upper right", frameon=False, fontsize=6.8, ncol=2)

    fig.suptitle("AGSDR-P5: Deterministic LIF SNN Benchmarks (Surrogate BPTT + Local Oja/BCM)")
    fig.savefig(OUT_FIG, dpi=180)
    plt.close(fig)
    print(f"Wrote {OUT_JSON} and {OUT_FIG} in {out['runtime_s']:.2f}s")


if __name__ == "__main__":
    main()
