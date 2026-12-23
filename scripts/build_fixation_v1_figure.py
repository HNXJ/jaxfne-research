#!/usr/bin/env python3
"""Build analytical foundation figure for Fixation Boat pre-execution candidate v1."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from jomission.fixation_boat.env import (
    Case2PDController,
    FixationBoatConfig,
    FixationBoatEnv,
    ShuffledCase2Controller,
    ZeroActionController,
    dev_starts_2025,
    verify_case1_case3_symmetry_null,
)

ROOT = Path(__file__).resolve().parents[1]
OUT_PNG = ROOT / "paper/_archive/jomission_fixation_v1/figures/fig_fixation_v1_foundations.png"
TENSOR_JSON = ROOT / "results/anatomy/macaque_population_tensor.json"
DISC_JSON = ROOT / "results/anatomy/discrepancy_and_prospective_analysis.json"


def _run_controller(
    starts: np.ndarray,
    controller,
    *,
    restoring_k: float,
    n_steps: int = 200,
) -> tuple[np.ndarray, np.ndarray]:
    """Run deterministic FixationBoatEnv without ITI for analytical baseline visualization."""
    radii = np.zeros((starts.shape[0], n_steps + 1), dtype=np.float64)
    acquired_frac = np.zeros(n_steps + 1, dtype=np.float64)
    cfg = FixationBoatConfig(
        dt_s=0.02,
        beta=0.5,
        restoring_k=restoring_k,
        start_iti=False,
        case="case2",
    )
    for i, p0 in enumerate(starts):
        env = FixationBoatEnv(cfg)
        obs = env.reset(p0)
        radii[i, 0] = float(np.hypot(env.p[0], env.p[1]))
        acquired_frac[0] += float(env.n_acquired > 0)
        for t in range(1, n_steps + 1):
            act = controller(obs, env.v, env.state)
            obs, info = env.step(act)
            radii[i, t] = info["r"]
            acquired_frac[t] += float(env.n_acquired > 0)
    acquired_frac /= float(starts.shape[0])
    return radii, acquired_frac


def _check_text_overlaps(fig: plt.Figure) -> int:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = []
    for ax in fig.axes:
        for txt in ax.texts:
            if not txt.get_text().strip():
                continue
            boxes.append(txt.get_window_extent(renderer=renderer))
    overlaps = 0
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if boxes[i].overlaps(boxes[j]):
                overlaps += 1
    return overlaps


def main() -> int:
    starts = dev_starts_2025(n_starts=20, radius=5.0)
    n_steps = 200
    t_s = np.arange(n_steps + 1, dtype=np.float64) * 0.02

    # Panel A: Theorem 1 restoring-force confound
    zero_ctrl = ZeroActionController()
    r_k05, acq_k05 = _run_controller(starts, zero_ctrl, restoring_k=0.5, n_steps=n_steps)
    r_k00, acq_k00 = _run_controller(starts, zero_ctrl, restoring_k=0.0, n_steps=n_steps)

    # Panel B: Theorem 2 & 3 baseline controllers at k=0.0 + symmetry null
    pd_ctrl = Case2PDController(kp=1.5, kd=1.2)
    shuf_ctrl = ShuffledCase2Controller(kp=1.5, kd=0.0)
    r_pd, acq_pd = _run_controller(starts, pd_ctrl, restoring_k=0.0, n_steps=n_steps)
    r_shuf, acq_shuf = _run_controller(starts, shuf_ctrl, restoring_k=0.0, n_steps=n_steps)
    sym = verify_case1_case3_symmetry_null(lambda obs: np.array([float(obs[0]), 0.0]))
    assert sym["ok"]

    # Panel C: Chen 2023 visual-to-oculomotor-executive gradient + JS divergence
    tensor_data = json.loads(TENSOR_JSON.read_text(encoding="utf-8"))
    disc_data = json.loads(DISC_JSON.read_text(encoding="utf-8"))
    areas = ["V1", "V4", "LIPd", "8Ad", "46d"]
    sst_pv_s = [tensor_data["areas"][a]["modules_4"]["S"]["sst_over_pv_n1"] for a in areas]
    sst_pv_m = [tensor_data["areas"][a]["modules_4"]["M"]["sst_over_pv_n1"] for a in areas]
    sst_pv_d = [tensor_data["areas"][a]["modules_4"]["D"]["sst_over_pv_n1"] for a in areas]
    chc_pct = [100.0 * tensor_data["areas"][a]["mmc5_area_neuronal_composition"]["CHC"] for a in areas]

    js_canon = disc_data["discrepancies"]["jaxfne_canonical_vs_V1"]["mean_js_divergence_bits"]
    js_suite2 = disc_data["discrepancies"]["jaxfne_suite2_v1_vs_V1"]["mean_js_divergence_bits"]

    plt.rcParams.update({
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "legend.fontsize": 7.5,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
    })

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.0), dpi=300)

    # Panel A
    ax = axes[0]
    ax.plot(t_s, r_k00.mean(axis=0), color="#1f77b4", lw=2.0, label=f"k = 0.0 (acq = {100*acq_k00[-1]:.0f}%)")
    ax.plot(t_s, r_k05.mean(axis=0), color="#d62728", lw=2.0, label=f"k = 0.5 (acq = {100*acq_k05[-1]:.0f}%)")
    ax.axhline(1.0, color="#555555", ls="--", lw=1.0, label="Acq radius (1.0)")
    ax.set_title("A. Theorem 1: Restoring-Force Confound")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Mean radial distance r(t)")
    ax.set_ylim(0.0, 5.8)
    ax.legend(loc="upper right", frameon=False)
    ax.text(0.04, 0.08, "Zero-action policy\ndev_starts_2025 (n=20)", transform=ax.transAxes, fontsize=7.5, color="#333333")

    # Panel B
    ax = axes[1]
    ax.plot(t_s, r_pd.mean(axis=0), color="#2ca02c", lw=2.0, label=f"Case2 PD (acq = {100*acq_pd[-1]:.0f}%)")
    ax.plot(t_s, r_k00.mean(axis=0), color="#1f77b4", lw=1.8, ls="-.", label=f"Zero action (acq = {100*acq_k00[-1]:.0f}%)")
    ax.plot(t_s, r_shuf.mean(axis=0), color="#ff7f0e", lw=1.8, ls=":", label=f"Shuffled Case2 (acq = {100*acq_shuf[-1]:.0f}%)")
    ax.axhline(1.0, color="#555555", ls="--", lw=1.0)
    ax.set_title("B. Theorems 2-3: Reference Plant (k = 0)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Mean radial distance r(t)")
    ax.set_ylim(0.0, 10.8)
    ax.legend(loc="upper left", frameon=False)
    ax.text(
        0.42,
        0.24,
        "Case 1/3 radial bias = 0.0\n(antipodal symmetry null)",
        transform=ax.transAxes,
        fontsize=7.3,
        color="#333333",
    )

    # Panel C
    ax = axes[2]
    x = np.arange(len(areas))
    w = 0.24
    ax.bar(x - w, sst_pv_s, width=w, color="#4c72b0", label="S (SST/PV)")
    ax.bar(x, sst_pv_m, width=w, color="#55a868", label="M (SST/PV)")
    ax.bar(x + w, sst_pv_d, width=w, color="#c44e52", label="D (SST/PV)")
    ax.set_xticks(x)
    ax.set_xticklabels(areas)
    ax.set_ylim(0.0, 2.55)
    ax.set_ylabel("Laminar SST / PV ratio (n=1)")
    ax.set_title("C. Chen 2023 Gradient & Scaffold Audit")
    ax.legend(loc="upper left", ncol=2, frameon=False)

    ax2 = ax.twinx()
    ax2.plot(x, chc_pct, color="#222222", marker="o", lw=1.6, ms=4.5, label="CHC (%)")
    ax2.set_ylabel("Chandelier CHC (% neurons)")
    ax2.set_ylim(0.0, 0.48)
    ax2.legend(loc="upper right", frameon=False)

    ax.text(
        0.03,
        0.77,
        f"V1 JS vs JaxFNE:\ncanon={js_canon:.4f}, Suite2={js_suite2:.4f} bits",
        transform=ax.transAxes,
        fontsize=7.1,
        color="#222222",
    )

    fig.tight_layout()
    n_overlaps = _check_text_overlaps(fig)
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=300)
    plt.close(fig)
    print(f"FIXATION_V1_FIG_PASS: out={OUT_PNG} overlaps={n_overlaps}")
    return 0 if n_overlaps == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
