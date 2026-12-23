"""Build Fixation v1 Figure 5: Trace vs. Behavioral Optimum, Delay-Eligibility Phase, Engaged Homeostasis & FHB/UUB/GAS."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "results/fixation_boat/experimental_readiness_and_plasticity_phase.json"
OUT_PATH = ROOT / "paper/_archive/jomission_fixation_v1/figures/fig_fixation_v1_readiness_and_phase.png"


def main() -> None:
    payload = json.loads(DATA_PATH.read_text(encoding="utf-8"))

    plt.rcParams.update({
        "font.size": 8.4,
        "axes.titlesize": 9.3,
        "axes.labelsize": 8.3,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
        "legend.fontsize": 6.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.1), dpi=300)

    # Panel A: Trace optimum vs. distinct gain, acquisition, and occupancy curves
    ax = axes[0]
    tb = payload["trace_vs_behavior"]
    sw = tb["behavioral_sweep"]
    taus = np.asarray([r["tau_e_s"] for r in sw], dtype=float)
    kps = np.asarray([r["kp_eff_restoring"] for r in sw], dtype=float)
    acqs = np.asarray([r["acquisition_rate"] for r in sw], dtype=float)
    occs = np.asarray([r["mean_occupancy"] for r in sw], dtype=float)
    tau_trace = tb["analytical_trace_optimum"]["tau_e_double_star_s"]

    ax.plot(taus, kps, color="#D55E00", lw=1.8, marker="s", ms=3.5, label=r"Restoring gain $k_{p,\mathrm{eff}}$")
    ax.plot(taus, acqs, color="#0072B2", lw=1.9, marker="o", ms=3.8, label="Acquisition rate")
    ax.plot(taus, occs, color="#009E73", lw=1.9, marker="^", ms=4.0, label="Fixation occupancy")
    ax.axvline(tau_trace, color="#111111", ls="--", lw=1.1, label=rf"Trace opt $\tau_e^{{**}}={tau_trace:.2f}$s")
    ax.axvline(tb["optima_comparison"]["tau_e_acq_opt_s"], color="#0072B2", ls=":", lw=1.1,
               label=rf"Behav opt={tb['optima_comparison']['tau_e_acq_opt_s']:.2f}s")
    ax.set_xscale("log")
    ax.set_xlabel(r"Eligibility time constant $\tau_e$ (s)")
    ax.set_ylabel("Outcome metric")
    ax.set_title("A. Trace vs. behavioral optima")
    ax.set_ylim(-0.04, 1.18)
    ax.grid(alpha=0.25, lw=0.6)
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.90, edgecolor="none")

    # Panel B: 2D (tau_loop, tau_e) occupancy heatmap with analytical tau_e**(tau_loop) overlay
    ax = axes[1]
    ph = payload["delay_eligibility_phase"]
    tls = ph["tau_loops_s"]
    tes = ph["tau_es_s"]
    mat = np.zeros((len(tls), len(tes)), dtype=float)
    cell_map = {(c["tau_loop_s"], c["tau_e_s"]): c for c in ph["cells"]}
    for i, tl in enumerate(tls):
        for j, te in enumerate(tes):
            mat[i, j] = cell_map[(tl, te)]["mean_occupancy"]

    im = ax.imshow(mat, aspect="auto", origin="lower", cmap="viridis", vmin=0.0, vmax=max(0.25, float(np.max(mat))))
    for i, tl in enumerate(tls):
        for j, te in enumerate(tes):
            c = cell_map[(tl, te)]
            txt = f"{c['mean_occupancy']:.2f}"
            color = "white" if c["mean_occupancy"] < 0.14 else "black"
            ax.text(j, i, txt, ha="center", va="center", fontsize=6.6, color=color)

    # Overlay trace_opt curve mapped onto x-axis index space
    x_interp = np.interp(
        [cell_map[(tl, tes[0])]["trace_opt_tau_e_s"] for tl in tls],
        tes,
        np.arange(len(tes)),
    )
    ax.plot(x_interp, np.arange(len(tls)), color="#E69F00", lw=1.8, marker="o", ms=4.0, label=r"$\tau_e^{**}(\tau_{\mathrm{loop}})$")
    ax.set_xticks(np.arange(len(tes)))
    ax.set_xticklabels([f"{x:.2f}" for x in tes])
    ax.set_yticks(np.arange(len(tls)))
    ax.set_yticklabels([f"{y:.2f}" for y in tls])
    ax.set_xlabel(r"Eligibility $\tau_e$ (s)")
    ax.set_ylabel(r"Loop delay $\tau_{\mathrm{loop}}$ (s)")
    ax.set_title(r"B. $(\tau_{\mathrm{loop}}, \tau_e)$ occupancy phase")
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.85, edgecolor="none")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("Occupancy", fontsize=7.5)

    # Panel C: Engaged homeostasis (H0..H3) + FHB vs UUB vs GAS horizon scaling
    ax = axes[2]
    hc = payload["engaged_homeostasis"]["conditions"]
    names = ["H0\n(uncon.)", "H1\n(cap 10)", "H2\n(cap 0.6)", "H3\n(cap 0.15)"]
    keys = ["H0_unconstrained_high_eta", "H1_unengaged_control_cap", "H2_engaged_stabilizing_cap", "H3_overtight_cap_failure"]
    acqs_h = [hc[k]["acquisition_rate"] for k in keys]
    engs_h = [hc[k]["cap_engagement_fraction"] for k in keys]
    x_h = np.arange(len(keys))
    w = 0.36
    ax.bar(x_h - w / 2, acqs_h, width=w, color="#0072B2", label="Acquisition rate")
    ax.bar(x_h + w / 2, engs_h, width=w, color="#E69F00", label="Cap engagement frac")
    for xi, a_val, e_val in zip(x_h, acqs_h, engs_h):
        ax.text(xi - w / 2, a_val + 0.02, f"{a_val:.2f}", ha="center", va="bottom", fontsize=6.6)
        ax.text(xi + w / 2, e_val + 0.02, f"{e_val:.2f}", ha="center", va="bottom", fontsize=6.6)
    ax.set_xticks(x_h)
    ax.set_xticklabels(names)
    ax.set_ylim(0.0, 0.82)
    ax.set_ylabel("Fraction")
    ax.set_title(r"C. Engaged homeostasis ($\eta=0.80$)")
    ax.grid(axis="y", alpha=0.25, lw=0.6)
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.88, edgecolor="none")

    fhb = payload["fhb_uub_gas_separation"]["regimes"]
    note = (
        "Horizon T=10s -> 200s:\n"
        f"GAS final_r: {fhb['GAS_damped_pd']['horizons']['T_200s']['final_r']:.0e} (max 5.0)\n"
        f"UUB max_r: {fhb['UUB_saturated_limit_cycle']['horizons']['T_10s']['max_r']:.2f}->{fhb['UUB_saturated_limit_cycle']['horizons']['T_200s']['max_r']:.2f}\n"
        f"FHB drift max_r: {fhb['FHB_only_slow_bias_drift']['horizons']['T_10s']['max_r']:.2f}->{fhb['FHB_only_slow_bias_drift']['horizons']['T_200s']['max_r']:.1f}"
    )
    ax.text(0.03, 0.72, note, transform=ax.transAxes, fontsize=6.4, va="top",
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "#F7F7F7", "edgecolor": "#CCCCCC"})

    fig.tight_layout(w_pad=1.5)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
