#!/usr/bin/env python3
"""AGSDR-P5a: Oscillatory Learning Theory (T23-T25), Cycle-Averaged Identity,
Controlled Phase-Shuffled Comparisons (Experiment B: B1-B7), and SNN Frequency Sweep.

Seeds: [7001..7005] (n=5) analytical & ANN; [7001..7008] (n=8) feedforward LIF SNN.
Outputs:
  - results/agsdr/agsdr_p5a_oscillatory_controls_v1.json
  - results/agsdr/fig_agsdr_p5a_oscillatory_controls.png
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
    AdaptiveOscillatoryController,
    AdaptiveRuleStats,
    NestedOptimizer,
    compute_activity_adaptive_alpha,
    oscillatory_alpha,
)
import run_agsdr_p4d_multiscale_and_ann as p4d  # noqa: E402
import run_agsdr_p5_snn_benchmarks as p5  # noqa: E402

OUT_JSON = ROOT / "results" / "agsdr" / "agsdr_p5a_oscillatory_controls_v1.json"
OUT_FIG = ROOT / "results" / "agsdr" / "fig_agsdr_p5a_oscillatory_controls.png"

SEEDS_ANN = [7001, 7002, 7003, 7004, 7005]
SEEDS_SNN = [7001, 7002, 7003, 7004, 7005, 7006, 7007, 7008]
T_CRIT_DF4 = 2.7764451051977987
T_CRIT_DF7 = 2.3646242515927844

ARMS_B = [
    "B1-Constant-Alpha0",
    "B2-Random-Fluctuating",
    "B3-Periodic-MatchedOmega",
    "B4-PhaseShuffled-Control",
    "B5-NeuralPhaseLocked",
    "B6-ActivityAGSDR-X",
    "B7-AdaptivePhaseAmp-AGSDR",
]


def _mean_sem(vals: list[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return float(np.mean(arr)), float(np.std(arr, ddof=1) / np.sqrt(arr.size))


def _paired_ci(a: list[float], b: list[float], t_crit: float) -> dict[str, float]:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    m = float(np.mean(diff))
    s = float(np.std(diff, ddof=1) / np.sqrt(diff.size))
    return {"mean_diff": m, "sem_diff": s, "ci95_low": m - t_crit * s, "ci95_high": m + t_crit * s}


def _verify_cycle_average_t24() -> dict[str, Any]:
    """Numerical check of T24: G_bar = R_bar + alpha0 * d0 + (A * d1 / 2) * cos(phi - psi)."""
    r_bar, alpha_0, amp, d0, d1, psi = 0.20, 0.50, 0.35, 0.40, 1.20, 0.65
    n_quad = 720
    theta = np.linspace(0.0, 2.0 * np.pi, n_quad, endpoint=False)
    rel_phases = [0.0, np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0, np.pi]
    records = []
    max_err = 0.0
    for delta in rel_phases:
        phi = psi + delta
        alpha_t = alpha_0 + amp * np.cos(theta + phi)
        d_t = d0 + d1 * np.cos(theta + psi)
        g_num = float(np.mean(r_bar + alpha_t * d_t))
        g_ana = float(r_bar + alpha_0 * d0 + 0.5 * amp * d1 * np.cos(delta))
        err = abs(g_num - g_ana)
        max_err = max(max_err, err)
        records.append({"rel_phase_rad": float(delta), "g_numerical": g_num, "g_analytical_t24": g_ana, "abs_err": err})
    return {"max_abs_err": float(max_err), "phase_curve": records}


def _ann_oscillatory_trial(scenario: str, arm: str, seed: int) -> dict[str, float]:
    """Run Experiment B (B1-B7) on Two-Moons under oscillatory S/R quality vs stationary control."""
    ds = p4d._make_moons_dataset(seed, d_in=24)
    rng = np.random.default_rng(int(seed) + (607 if scenario == "phase_coupled_nonstat" else 709))
    x_tr, y_clean = ds["x_train"], ds["y_train"]
    n_tr, d_in = x_tr.shape
    d_hid, d_out = 64, int(ds.get("d_out", 2))

    w1 = rng.normal(0.0, np.sqrt(2.0 / d_in), size=(d_in, d_hid))
    b1 = np.zeros(d_hid, dtype=np.float64)
    w2 = rng.normal(0.0, np.sqrt(2.0 / d_hid), size=(d_hid, d_out))
    b2 = np.zeros(d_out, dtype=np.float64)
    opt_w1 = NestedOptimizer("adamw", w1.shape, lr=0.012, weight_decay=1e-4)
    opt_b1 = NestedOptimizer("adamw", b1.shape, lr=0.012, weight_decay=0.0)
    opt_w2 = NestedOptimizer("adamw", w2.shape, lr=0.012, weight_decay=1e-4)
    opt_b2 = NestedOptimizer("adamw", b2.shape, lr=0.012, weight_decay=0.0)

    n_steps = 360
    dt = 0.005  # 200 Hz simulation -> 1.8 s
    omega = 2.0 * np.pi * 10.0  # 10 Hz rhythm
    psi = 0.70  # underlying task/sensory phase offset
    alpha_0, amp = 0.50, 0.35

    # Precompute phase-shuffled schedule matching exact marginal values of cos schedule
    theta_seq = np.array([omega * t * dt for t in range(n_steps)], dtype=np.float64)
    shuffled_phases = rng.permutation(theta_seq)
    rand_alphas = np.clip(alpha_0 + amp * np.cos(rng.uniform(0.0, 2.0 * np.pi, size=n_steps)), 0.0, 1.0)

    stats = AdaptiveRuleStats(ema_decay=0.88, alpha_ema_decay=0.82)
    osc_ctrl = AdaptiveOscillatoryController(alpha_0=alpha_0, max_amp=amp, ema_decay=0.88)
    alpha_hist: list[float] = []
    phase_align_vals: list[float] = []

    for t in range(n_steps):
        theta_t = float(theta_seq[t])
        # Neural oscillation phase modulates signal reliability in phase_coupled_nonstat;
        # stationary_null_control keeps stationary S/R reliability (negative test for phase-locking!)
        phase_mod = float(np.cos(theta_t + psi)) if scenario == "phase_coupled_nonstat" else 0.0
        bi_s = rng.choice(n_tr, size=64, replace=False)
        bi_u = rng.choice(n_tr, size=64, replace=False)

        if scenario == "phase_coupled_nonstat":
            # When phase_mod > 0: sensory reliability high (clean labels); when phase_mod < 0: sensory noisy, internal R favored
            corrupt_p = float(np.clip(0.32 - 0.30 * phase_mod, 0.0, 0.75))
            y_batch = y_clean[bi_s].copy()
            flip_mask = rng.random(size=y_batch.shape[0]) < corrupt_p
            y_batch[flip_mask] = 1 - y_batch[flip_mask]
            s_gain = 1.0 + 0.55 * phase_mod
            r_gain = 1.0 - 0.45 * phase_mod
        else:
            y_batch = y_clean[bi_s]
            s_gain = 1.0
            r_gain = 1.0

        gw1_s, gb1_s, gw2_s, gb2_s, _ = p4d._sup_grads(x_tr[bi_s], y_batch, w1, b1, w2, b2)
        gw1_s = s_gain * gw1_s
        gb1_s = s_gain * gb1_s
        rw1, rb1 = p4d._unsup_consistency_grads(x_tr[bi_u], w1, b1, rng)
        rw1 = r_gain * rw1
        rb1 = r_gain * rb1

        h_hid = np.maximum(x_tr[bi_s] @ w1 + b1, 0.0)
        act_var = float(np.var(h_hid))
        act_sp = float(np.mean(h_hid <= 1e-6))

        if arm == "B1-Constant-Alpha0":
            alpha_t = alpha_0
        elif arm == "B2-Random-Fluctuating":
            alpha_t = float(rand_alphas[t])
        elif arm == "B3-Periodic-MatchedOmega":
            alpha_t = oscillatory_alpha(alpha_0, amp, theta_t)  # fixed phi=0 (mismatched vs psi=0.70 or close)
        elif arm == "B4-PhaseShuffled-Control":
            alpha_t = oscillatory_alpha(alpha_0, amp, float(shuffled_phases[t]))
        elif arm == "B5-NeuralPhaseLocked":
            alpha_t = oscillatory_alpha(alpha_0, amp, theta_t + psi)  # locked phi = psi
        elif arm == "B6-ActivityAGSDR-X":
            st = stats.update(np.concatenate([gw1_s.ravel(), gb1_s.ravel()]), np.concatenate([rw1.ravel(), rb1.ravel()]))
            alpha_t = compute_activity_adaptive_alpha(st, act_var=act_var, act_sparsity=act_sp, target_var=0.25, activity_scale=0.5)
        elif arm == "B7-AdaptivePhaseAmp-AGSDR":
            alpha_t = osc_ctrl.step(np.concatenate([gw1_s.ravel(), gb1_s.ravel()]), np.concatenate([rw1.ravel(), rb1.ravel()]), theta_t)
        else:
            raise ValueError(arm)

        alpha_hist.append(float(alpha_t))
        phase_align_vals.append(float((alpha_t - np.mean(alpha_hist)) * np.cos(theta_t + psi)))
        w1 = opt_w1.step(w1, gw1_s, rw1, alpha_t)
        b1 = opt_b1.step(b1, gb1_s, rb1, alpha_t)
        w2 = opt_w2.step(w2, gw2_s, gw2_s, 1.0)
        b2 = opt_b2.step(b2, gb2_s, gb2_s, 1.0)

    _, _, _, _, acc_test = p4d._sup_grads(ds["x_test"], ds["y_test"], w1, b1, w2, b2)
    return {
        "final_acc": float(acc_test),
        "alpha_mean": float(np.mean(alpha_hist)),
        "alpha_std": float(np.std(alpha_hist)),
        "phase_coupling": float(np.mean(phase_align_vals)),
    }


def _snn_freq_sweep_trial(freq_label: str, freq_hz: float, arm: str, seed: int) -> dict[str, float]:
    """Prescribed-frequency sweep in feedforward LIF SNN (10% sparse labels, phase-coupled drive)."""
    ds = p5._make_spike_dataset(seed)
    rng = np.random.default_rng(int(seed) + 811)
    x_tr, y_clean = ds["x_train"], ds["y_train_clean"]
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

    dt = 0.005  # step = 5 ms -> 180 steps = 0.9 s
    omega = 2.0 * np.pi * freq_hz
    alpha_0, amp = 0.65, 0.25
    psi = 0.40
    shuffled_idx = rng.permutation(p5.N_STEPS)
    stats = AdaptiveRuleStats(ema_decay=0.88, alpha_ema_decay=0.82)
    osc_ctrl = AdaptiveOscillatoryController(alpha_0=alpha_0, max_amp=amp, ema_decay=0.88)

    for t in range(p5.N_STEPS):
        theta_t = omega * t * dt
        # Sensory phase modulation when freq_hz > 0
        mod = float(np.cos(theta_t + psi)) if freq_hz > 0.0 else 0.0
        bi_s = rng.choice(sparse_idx, size=p5.BATCH_SIZE, replace=False)
        bi_u = rng.choice(n_tr, size=p5.BATCH_SIZE, replace=False)
        # Rhythmic excitability modulates input gain
        x_s_mod = x_tr[bi_s] * (1.0 + 0.30 * mod)
        gw1_s, gb1_s, gw2_s, gb2_s, r_hid, _, _ = p5._lif_forward_and_surrogate_grads(
            x_s_mod, y_clean[bi_s], w1, b1, w2, b2
        )
        rw1, rb1, bcm_thresh = p5._local_oja_bcm_update(x_tr[bi_u], w1, b1, bcm_thresh)

        if arm == "B1-Constant-Alpha0":
            alpha_t = alpha_0
        elif arm == "B4-PhaseShuffled-Control":
            theta_shuf = omega * float(shuffled_idx[t]) * dt
            alpha_t = oscillatory_alpha(alpha_0, amp, theta_shuf + psi)
        elif arm == "B5-NeuralPhaseLocked":
            alpha_t = oscillatory_alpha(alpha_0, amp, theta_t + psi)
        elif arm == "B6-ActivityAGSDR-X":
            st = stats.update(np.concatenate([gw1_s.ravel(), gb1_s.ravel()]), np.concatenate([rw1.ravel(), rb1.ravel()]))
            alpha_t = compute_activity_adaptive_alpha(
                st, act_var=float(np.var(r_hid)), act_sparsity=float(np.mean(r_hid <= 1e-6)), target_var=0.06, activity_scale=0.5
            )
        elif arm == "B7-AdaptivePhaseAmp-AGSDR":
            alpha_t = osc_ctrl.step(np.concatenate([gw1_s.ravel(), gb1_s.ravel()]), np.concatenate([rw1.ravel(), rb1.ravel()]), theta_t)
        else:
            raise ValueError(arm)

        w1 = opt_w1.step(w1, gw1_s, rw1, alpha_t)
        b1 = opt_b1.step(b1, gb1_s, rb1, alpha_t)
        w2 = opt_w2.step(w2, gw2_s, gw2_s, 1.0)
        b2 = opt_b2.step(b2, gb2_s, gb2_s, 1.0)

    _, _, _, _, _, _, acc_test = p5._lif_forward_and_surrogate_grads(ds["x_test"], ds["y_test"], w1, b1, w2, b2)
    return {"freq_label": freq_label, "final_acc": float(acc_test)}


def main() -> None:
    t0 = time.time()
    t24_check = _verify_cycle_average_t24()

    ann_osc: dict[str, Any] = {}
    for sc in ("phase_coupled_nonstat", "stationary_null_control"):
        raw = {arm: [_ann_oscillatory_trial(sc, arm, s) for s in SEEDS_ANN] for arm in ARMS_B}
        b1_vals = [r["final_acc"] for r in raw["B1-Constant-Alpha0"]]
        b4_vals = [r["final_acc"] for r in raw["B4-PhaseShuffled-Control"]]
        summary = {}
        for arm in ARMS_B:
            runs = raw[arm]
            am, as_ = _mean_sem([r["final_acc"] for r in runs])
            summary[arm] = {
                "is_oracle": False,
                "acc_mean": am,
                "acc_sem": as_,
                "alpha_mean": float(np.mean([r["alpha_mean"] for r in runs])),
                "alpha_std": float(np.mean([r["alpha_std"] for r in runs])),
                "phase_coupling": float(np.mean([r["phase_coupling"] for r in runs])),
                "contrast_vs_constant": _paired_ci([r["final_acc"] for r in runs], b1_vals, T_CRIT_DF4),
                "contrast_vs_phase_shuffled": _paired_ci([r["final_acc"] for r in runs], b4_vals, T_CRIT_DF4),
            }
        ann_osc[sc] = summary

    freqs = [("DC", 0.0), ("4Hz", 4.0), ("10Hz", 10.0), ("20Hz", 20.0), ("50Hz", 50.0)]
    snn_arms = ["B1-Constant-Alpha0", "B4-PhaseShuffled-Control", "B5-NeuralPhaseLocked", "B6-ActivityAGSDR-X", "B7-AdaptivePhaseAmp-AGSDR"]
    snn_sweep: dict[str, Any] = {}
    for flbl, fhz in freqs:
        raw_f = {arm: [_snn_freq_sweep_trial(flbl, fhz, arm, s) for s in SEEDS_SNN] for arm in snn_arms}
        b1f = [r["final_acc"] for r in raw_f["B1-Constant-Alpha0"]]
        b4f = [r["final_acc"] for r in raw_f["B4-PhaseShuffled-Control"]]
        f_sum = {}
        for arm in snn_arms:
            runs = raw_f[arm]
            am, as_ = _mean_sem([r["final_acc"] for r in runs])
            f_sum[arm] = {
                "is_oracle": False,
                "acc_mean": am,
                "acc_sem": as_,
                "contrast_vs_constant": _paired_ci([r["final_acc"] for r in runs], b1f, T_CRIT_DF7),
                "contrast_vs_phase_shuffled": _paired_ci([r["final_acc"] for r in runs], b4f, T_CRIT_DF7),
            }
        snn_sweep[flbl] = f_sum

    out = {
        "schema_version": "agsdr.p5a_oscillatory_controls.v1",
        "seeds_ann": SEEDS_ANN,
        "seeds_snn": SEEDS_SNN,
        "t24_cycle_average_check": t24_check,
        "ann_experiment_b": ann_osc,
        "snn_frequency_sweep": snn_sweep,
        "runtime_s": round(time.time() - t0, 2),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")

    # 3-panel figure
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.5), constrained_layout=True)

    # Panel A: T24 Cycle-average check vs relative phase
    ax = axes[0]
    phis = [r["rel_phase_rad"] / np.pi for r in t24_check["phase_curve"]]
    g_n = [r["g_numerical"] for r in t24_check["phase_curve"]]
    g_a = [r["g_analytical_t24"] for r in t24_check["phase_curve"]]
    ax.plot(phis, g_a, "k-", lw=1.6, label="T24 Analytical")
    ax.plot(phis, g_n, "ro", ms=5.5, label="Numerical Quad (720 pts)")
    ax.axhline(0.20 + 0.50 * 0.40, color="#7f7f7f", ls="--", lw=1.1, label="Constant A=0")
    ax.set_xlabel("Relative phase (phi - psi) / pi")
    ax.set_ylabel("Cycle-averaged update G_bar")
    ax.set_title("A. T24 Exact Cycle-Averaging Identity")
    ax.legend(frameon=False, fontsize=7.5)

    # Panel B: Experiment B1-B7 on Phase-Coupled vs Stationary Null Control
    ax = axes[1]
    x = np.arange(len(ARMS_B))
    w = 0.36
    b_lbls = ["B1 Const", "B2 Rand", "B3 Per0", "B4 Shuf", "B5 Lock", "B6 ActX", "B7 AdOsc"]
    ax.bar(
        x - w / 2,
        [ann_osc["phase_coupled_nonstat"][a]["acc_mean"] for a in ARMS_B],
        width=w,
        yerr=[ann_osc["phase_coupled_nonstat"][a]["acc_sem"] for a in ARMS_B],
        capsize=2.0,
        color="#1f77b4",
        label="Phase-Coupled Stream",
    )
    ax.bar(
        x + w / 2,
        [ann_osc["stationary_null_control"][a]["acc_mean"] for a in ARMS_B],
        width=w,
        yerr=[ann_osc["stationary_null_control"][a]["acc_sem"] for a in ARMS_B],
        capsize=2.0,
        color="#7f7f7f",
        label="Stationary Null Control",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(b_lbls, rotation=24, ha="right", fontsize=7.5)
    ax.set_ylim(0.60, 0.96)
    ax.set_ylabel("Test accuracy (n=5)")
    ax.set_title("B. Exp B: Phase-Locked vs. Shuffled Controls")
    ax.legend(frameon=False, fontsize=7.2, loc="lower right")

    # Panel C: LIF SNN Prescribed Frequency Sweep
    ax = axes[2]
    xf = np.arange(len(freqs))
    cols = {"B1-Constant-Alpha0": "#444444", "B4-PhaseShuffled-Control": "#d62728", "B5-NeuralPhaseLocked": "#2ca02c", "B7-AdaptivePhaseAmp-AGSDR": "#1f77b4"}
    names = {"B1-Constant-Alpha0": "B1 Const", "B4-PhaseShuffled-Control": "B4 Shuf", "B5-NeuralPhaseLocked": "B5 Locked", "B7-AdaptivePhaseAmp-AGSDR": "B7 AdOsc"}
    for arm, col in cols.items():
        vs = [snn_sweep[fl][arm]["acc_mean"] for fl, _ in freqs]
        es = [snn_sweep[fl][arm]["acc_sem"] for fl, _ in freqs]
        ax.errorbar(xf, vs, yerr=es, marker="o", capsize=3.0, lw=1.4, color=col, label=names[arm])
    ax.set_xticks(xf)
    ax.set_xticklabels([fl for fl, _ in freqs], fontsize=8)
    ax.set_xlabel("Prescribed oscillation frequency")
    ax.set_ylabel("Sparse LIF SNN accuracy (n=8)")
    ax.set_title("C. SNN Frequency Sweep (No Pre-Assumed Band)")
    ax.legend(frameon=False, fontsize=7.2, loc="lower right")

    fig.suptitle("AGSDR-P5a: Oscillatory Mixing Theory (T24-T25), Shuffled Controls & SNN Sweep")
    fig.savefig(OUT_FIG, dpi=180)
    plt.close(fig)
    print(f"Wrote {OUT_JSON} and {OUT_FIG} in {out['runtime_s']:.2f}s")


if __name__ == "__main__":
    main()
