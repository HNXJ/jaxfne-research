#!/usr/bin/env python3
"""Generate the 5 human-facing Phase 2 figures for G-LANSA and G-FIXATION-GLO."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LANSA_JSON = ROOT / "results" / "lansa_divergence" / "lansa_herrera_phase2_v1.json"
GLO_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_phase2_2025_v1.json"

OUT_LANSA_DIR = ROOT / "docs" / "laminar_motif" / "figures"
OUT_GLO_DIR = ROOT / "docs" / "subprojects" / "fixation-sailor" / "figures"

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.5,
    "figure.dpi": 180,
})


def _plot_lansa_figures(data: dict) -> None:
    OUT_LANSA_DIR.mkdir(parents=True, exist_ok=True)
    mod_a = data["moduleA_hypotheses"]
    mod_b = data["moduleB_spont_gratings_natural"]
    mod_c = data["moduleC_contrast_and_tf"]
    mod_d = data["moduleD_silencing"]
    mod_e = data["moduleE_l4_and_swaps"]
    mod_f = data["moduleF_ephaptic_ablations"]
    mod_g = data["moduleG_finite_size_scaling"]

    # --- Fig H1: Spont vs Grating rasters, SL maps, and H0..H3 hypothesis comparison ---
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.6), constrained_layout=True)

    r_sp = mod_b["rasters_and_sl_maps_seed0"]["spontaneous"]
    r_gr = mod_b["rasters_and_sl_maps_seed0"]["grating_deg0"]

    for ax, r_obj, title in (
        (axes[0, 0], r_sp, "A. H3 Spontaneous Spike Raster (500 ms)"),
        (axes[0, 1], r_gr, "B. H3 Drifting Grating (0 deg, C=0.8, 2 Hz)"),
    ):
        t_arr = np.asarray(r_obj["t_ms"])
        n_arr = np.asarray(r_obj["neuron_slot"])
        colors = np.where(n_arr < 30, "#2563eb", np.where(n_arr < 60, "#16a34a", "#dc2626"))
        ax.scatter(t_arr, n_arr, s=3.5, c=colors, alpha=0.8, linewidths=0)
        ax.axhline(29.5, color="#94a3b8", ls="--", lw=0.7)
        ax.axhline(59.5, color="#94a3b8", ls="--", lw=0.7)
        ax.set_xlim(0, 500)
        ax.set_ylim(-1, 90)
        ax.set_yticks([15, 45, 75])
        ax.set_yticklabels(["L2/3 (S)", "L4 (M)", "L5/6 (D)"])
        ax.set_xlabel("Time (ms)")
        ax.set_title(title)

    # Panel C: H3 SL Map (Grating 0 deg)
    freqs = np.asarray(r_gr["sl_freqs_hz"])
    sl_gr = np.asarray(r_gr["sl_map_3xf"])
    im = axes[0, 2].imshow(
        sl_gr, aspect="auto", origin="upper", cmap="viridis", vmin=0.0, vmax=1.0,
        extent=[float(freqs[0]), float(freqs[-1]), 2.5, -0.5]
    )
    axes[0, 2].set_yticks([0, 1, 2])
    axes[0, 2].set_yticklabels(["S (L2/3)", "M (L4)", "D (L5/6)"])
    axes[0, 2].set_xlabel("Frequency (Hz)")
    axes[0, 2].set_title(
        f"C. H3 SL Map (Spont vs Grat r={mod_b['sl_similarity_spont_vs_gratings']['pearson_r']:.2f}, "
        f"SSIM={mod_b['sl_similarity_spont_vs_gratings']['ssim']:.2f})"
    )
    fig.colorbar(im, ax=axes[0, 2], fraction=0.046, pad=0.04, label="Norm. Power")

    # Panel D: H0..H3 D/S ab and M/D gm50-80 (n=3 mean +- SEM)
    hyps = ["H0_untrained_async", "H1_like_to_like_tuned", "H2_physiologic_rec_balance", "H3_canonical_macaque_ephaptic"]
    hlabels = ["H0\nUntrained", "H1\nLike-to-like", "H2\nRec balance", "H3\nFull + eph1"]
    x = np.arange(len(hyps))
    ds_m = [mod_a[h]["summary"]["D_over_S_ab_herrera"]["mean"] for h in hyps]
    ds_s = [mod_a[h]["summary"]["D_over_S_ab_herrera"]["sem"] for h in hyps]
    md_m = [mod_a[h]["summary"]["M_over_D_gm50_80_herrera"]["mean"] for h in hyps]
    md_s = [mod_a[h]["summary"]["M_over_D_gm50_80_herrera"]["sem"] for h in hyps]
    axes[1, 0].bar(x - 0.18, ds_m, 0.34, yerr=ds_s, capsize=3, label=r"$D/S_{\alpha\beta}$ (10–30 Hz)", color="#dc2626")
    axes[1, 0].bar(x + 0.18, md_m, 0.34, yerr=md_s, capsize=3, label=r"$M/D_{\gamma}$ (50–80 Hz)", color="#16a34a")
    axes[1, 0].axhline(1.0, color="#334155", ls="--", lw=0.8)
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels(hlabels)
    axes[1, 0].set_ylabel("Layer Power Ratio")
    axes[1, 0].set_title("D. Spectrum-Blind Hypotheses (n=3 seeds)")
    axes[1, 0].legend(loc="upper left")

    # Panel E: Pairwise Synchrony & g_rec/g_ext
    sync_m = [mod_a[h]["summary"]["mean_e_pairwise_sync_10ms"]["mean"] * 1e3 for h in hyps]
    sync_s = [mod_a[h]["summary"]["mean_e_pairwise_sync_10ms"]["sem"] * 1e3 for h in hyps]
    grec_m = [mod_a[h]["summary"]["g_rec_over_g_ext_mean"]["mean"] for h in hyps]
    ax_e = axes[1, 1]
    ax_e2 = ax_e.twinx()
    b1 = ax_e.bar(x - 0.18, sync_m, 0.34, yerr=sync_s, capsize=3, color="#2563eb", label=r"E sync ($\times 10^{-3}$)")
    b2 = ax_e2.bar(x + 0.18, grec_m, 0.34, color="#f59e0b", alpha=0.85, label=r"$g_{\mathrm{rec}}/g_{\mathrm{ext}}$")
    ax_e.set_xticks(x)
    ax_e.set_xticklabels(hlabels)
    ax_e.set_ylabel(r"Mean E Pairwise Sync ($\times 10^{-3}$)", color="#2563eb")
    ax_e2.set_ylabel(r"$g_{\mathrm{rec}} / g_{\mathrm{ext}}$", color="#b45309")
    ax_e.set_title("E. Synchrony & Recurrent/External Balance")
    lines1, labels1 = ax_e.get_legend_handles_labels()
    lines2, labels2 = ax_e2.get_legend_handles_labels()
    ax_e.legend(lines1 + lines2, labels1 + labels2, loc="upper left")

    # Panel F: Kirchhoff V1 LFP correspondence & Spont vs Grating vs Natural
    conds_b = ["Spontaneous", "Grating (0 deg)", "Natural Scene"]
    v1_ab = [
        mod_b["spontaneous"]["summary"]["V1_r_ab"]["mean"],
        mod_b["drifting_grating_deg0_3seeds"]["summary"]["V1_r_ab"]["mean"],
        mod_b["natural_scenes"]["summary"]["V1_r_ab"]["mean"],
    ]
    v1_gm = [
        mod_b["spontaneous"]["summary"]["V1_r_gm40"]["mean"],
        mod_b["drifting_grating_deg0_3seeds"]["summary"]["V1_r_gm40"]["mean"],
        mod_b["natural_scenes"]["summary"]["V1_r_gm40"]["mean"],
    ]
    xb = np.arange(3)
    axes[1, 2].bar(xb - 0.18, v1_ab, 0.34, label=r"V1 LFP $r_{\alpha\beta}$", color="#7c3aed")
    axes[1, 2].bar(xb + 0.18, v1_gm, 0.34, label=r"V1 LFP $r_{\gamma}$", color="#0891b2")
    axes[1, 2].axhline(0.0, color="#334155", lw=0.7)
    axes[1, 2].set_xticks(xb)
    axes[1, 2].set_xticklabels(conds_b)
    axes[1, 2].set_ylim(-0.6, 1.0)
    axes[1, 2].set_ylabel("Kirchhoff V1 LFP Correlation")
    axes[1, 2].set_title("F. H3 Physical Forward LFP Across Stimuli")
    axes[1, 2].legend(loc="upper right")

    fig.savefig(OUT_LANSA_DIR / "fig_h1_herrera_spont_grating_and_hypotheses.png")
    plt.close(fig)

    # --- Fig H2: Contrast sweep, TF sweep, Whole-column & Layer-specific silencing ---
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.6), constrained_layout=True)

    cs = [0.05, 0.10, 0.20, 0.40, 0.60, 0.80]
    c_keys = ["c_0.05", "c_0.1", "c_0.2", "c_0.4", "c_0.6", "c_0.8"]
    c_gm = [mod_c["contrast_sweep"][k]["gm50_80_power_by_layer"][1] for k in c_keys]
    c_ab = [mod_c["contrast_sweep"][k]["ab_power_by_layer"][2] for k in c_keys]
    axes[0, 0].plot(cs, c_gm, "o-", color="#16a34a", label=r"L4 $\gamma$ (50–80 Hz)")
    axes[0, 0].plot(cs, c_ab, "s-", color="#dc2626", label=r"L5/6 $\alpha/\beta$ (10–30 Hz)")
    axes[0, 0].set_xlabel("Grating Contrast")
    axes[0, 0].set_ylabel(r"Welch Power $((\mathrm{spikes/s})^2)$")
    axes[0, 0].set_title("A. Contrast Sweep (2 Hz Grating, H3)")
    axes[0, 0].legend(loc="upper left")

    tfs = [1.0, 2.0, 4.0, 8.0, 15.0, 30.0]
    tf_keys = ["tf_1", "tf_2", "tf_4", "tf_8", "tf_15", "tf_30"]
    tf_gm = [mod_c["tf_sweep"][k]["gm50_80_power_by_layer"][1] for k in tf_keys]
    tf_ab = [mod_c["tf_sweep"][k]["ab_power_by_layer"][2] for k in tf_keys]
    axes[0, 1].plot(tfs, tf_gm, "o-", color="#16a34a", label=r"L4 $\gamma$ (50–80 Hz)")
    axes[0, 1].plot(tfs, tf_ab, "s-", color="#dc2626", label=r"L5/6 $\alpha/\beta$ (10–30 Hz)")
    axes[0, 1].set_xscale("log")
    axes[0, 1].set_xticks(tfs)
    axes[0, 1].set_xticklabels([str(int(t)) for t in tfs])
    axes[0, 1].set_xlabel("Temporal Frequency (Hz)")
    axes[0, 1].set_ylabel(r"Welch Power $((\mathrm{spikes/s})^2)$")
    axes[0, 1].set_title("B. Temporal Frequency Sweep (C=0.8, H3)")
    axes[0, 1].legend(loc="upper left")

    # Panel C: Whole-column silencing vs H3 baseline
    base_h3 = mod_a["H3_canonical_macaque_ephaptic"]["per_seed"][0]
    sil_names = ["Baseline", "sil PV", "sil SST", "sil VIP"]
    sil_objs = [base_h3] + [mod_d["whole_column"][f"silence_{c}"] for c in ("PV", "SST", "VIP")]
    xs = np.arange(len(sil_names))
    axes[1, 0].bar(xs - 0.18, [o["gm50_80_power_by_layer"][1] for o in sil_objs], 0.34, color="#16a34a", label=r"L4 $\gamma$")
    axes[1, 0].bar(xs + 0.18, [o["ab_power_by_layer"][2] for o in sil_objs], 0.34, color="#dc2626", label=r"L5/6 $\alpha/\beta$")
    axes[1, 0].set_xticks(xs)
    axes[1, 0].set_xticklabels(sil_names)
    axes[1, 0].set_ylabel(r"Welch Power $((\mathrm{spikes/s})^2)$")
    axes[1, 0].set_title("C. Whole-Column Inhibitory Silencing")
    axes[1, 0].legend(loc="upper right")

    # Panel D: 7 Layer-specific silencing conditions
    lsil_keys = ["S_PV", "M_PV", "D_PV", "S_SST", "M_SST", "D_SST", "S_VIP"]
    lsil_objs = [mod_d["layer_specific"][f"silence_{k}"] for k in lsil_keys]
    xl = np.arange(len(lsil_keys))
    axes[1, 1].bar(xl - 0.18, [o["D_over_S_ab_herrera"] for o in lsil_objs], 0.34, color="#dc2626", label=r"$D/S_{\alpha\beta}$")
    axes[1, 1].bar(xl + 0.18, [o["M_over_D_gm50_80_herrera"] for o in lsil_objs], 0.34, color="#16a34a", label=r"$M/D_{\gamma}$")
    axes[1, 1].axhline(1.0, color="#334155", ls="--", lw=0.8)
    axes[1, 1].set_xticks(xl)
    axes[1, 1].set_xticklabels(lsil_keys, rotation=20)
    axes[1, 1].set_ylabel("Layer Power Ratio")
    axes[1, 1].set_title("D. Layer-Specific Silencing (Herrera Suppl. Fig 5–6)")
    axes[1, 1].legend(loc="upper right")

    fig.savefig(OUT_LANSA_DIR / "fig_h2_herrera_contrast_tf_silencing.png")
    plt.close(fig)

    # --- Fig H3: L4 isolation/silencing, swaps, eph1 ablation, finite-size scaling ---
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.6), constrained_layout=True)

    e_keys = ["H3_baseline", "l4_isolated_M", "l4_silenced_M", "l4_pv_sst_tau_swap", "l4_d_synaptic_weight_swap"]
    e_labels = ["H3\nBase", "L4\nIsolated", "L4\nSilenced", "L4 PV<->SST\ntau swap", "L4<->D\nwt swap"]
    e_summaries = [mod_a["H3_canonical_macaque_ephaptic"]["summary"]] + [mod_e[k]["summary"] for k in e_keys[1:]]
    xe = np.arange(len(e_keys))
    md_vals = [s["M_over_D_gm50_80_herrera"]["mean"] for s in e_summaries]
    md_errs = [s["M_over_D_gm50_80_herrera"]["sem"] for s in e_summaries]
    ds_vals = [s["D_over_S_ab_herrera"]["mean"] for s in e_summaries]
    ds_errs = [s["D_over_S_ab_herrera"]["sem"] for s in e_summaries]
    md_plot = [min(v, 4.5) for v in md_vals]
    md_err_plot = [0.0 if v > 4.5 else e for v, e in zip(md_vals, md_errs)]
    axes[0, 0].bar(xe - 0.18, md_plot, 0.34, yerr=md_err_plot, capsize=3, color="#16a34a", label=r"$M/D_{\gamma}$")
    axes[0, 0].bar(xe + 0.18, ds_vals, 0.34, yerr=ds_errs, capsize=3, color="#dc2626", label=r"$D/S_{\alpha\beta}$")
    for idx_v, raw_v in enumerate(md_vals):
        if raw_v > 4.5:
            axes[0, 0].text(idx_v - 0.18, 4.6, f"{raw_v:.1e}\n(D=0)", ha="center", va="bottom", fontsize=7)
    axes[0, 0].set_ylim(0.0, 5.4)
    axes[0, 0].axhline(1.0, color="#334155", ls="--", lw=0.8)
    axes[0, 0].set_xticks(xe)
    axes[0, 0].set_xticklabels(e_labels)
    axes[0, 0].set_ylabel("Layer Power Ratio")
    axes[0, 0].set_title("A. L4 Origin & Kinetic/Weight Swaps (n=3 seeds)")
    axes[0, 0].legend(loc="upper right")

    # Panel B: Canonical eph1 sweep
    alphas = ["alpha_0", "alpha_1", "alpha_20"]
    alabels = [r"$\alpha=0$", r"$\alpha=1$", r"$\alpha=20$"]
    xa = np.arange(3)
    dv_m = [mod_f[a]["summary"]["dV_eph_rms_D_mV"]["mean"] for a in alphas]
    dv_s = [mod_f[a]["summary"]["dV_eph_rms_D_mV"]["sem"] for a in alphas]
    ds_a = [mod_f[a]["summary"]["D_over_S_ab_herrera"]["mean"] for a in alphas]
    ax_b = axes[0, 1]
    ax_b2 = ax_b.twinx()
    b1 = ax_b.bar(xa - 0.18, dv_m, 0.34, yerr=dv_s, capsize=3, color="#7c3aed", label=r"Deep $dV_{\mathrm{eph}}$ RMS (mV)")
    b2 = ax_b2.bar(xa + 0.18, ds_a, 0.34, color="#dc2626", alpha=0.8, label=r"$D/S_{\alpha\beta}$")
    ax_b.set_xticks(xa)
    ax_b.set_xticklabels(alabels)
    ax_b.set_ylim(0.0, 0.185)
    ax_b2.set_ylim(0.0, 1.65)
    ax_b.set_ylabel("Deep Ephaptic RMS (mV)", color="#7c3aed")
    ax_b2.set_ylabel(r"$D/S_{\alpha\beta}$", color="#dc2626")
    ax_b.set_title("B. Canonical EPH-1 Ablations (n=3 seeds)")
    l1, lb1 = ax_b.get_legend_handles_labels()
    l2, lb2 = ax_b2.get_legend_handles_labels()
    ax_b.legend(l1 + l2, lb1 + lb2, loc="upper left")

    # Panel C: 3-point finite-size scaling
    ns = [1350, 2700, 4050]
    nkeys = ["N_1350", "N_2700", "N_4050"]
    axes[1, 0].plot(ns, [mod_g[k]["D_over_S_ab_herrera"] for k in nkeys], "s-", color="#dc2626", label=r"$D/S_{\alpha\beta}$")
    axes[1, 0].plot(ns, [mod_g[k]["M_over_D_gm50_80_herrera"] for k in nkeys], "o-", color="#16a34a", label=r"$M/D_{\gamma}$")
    axes[1, 0].axhline(1.0, color="#334155", ls="--", lw=0.8)
    axes[1, 0].set_xticks(ns)
    axes[1, 0].set_xlabel("Column Size N")
    axes[1, 0].set_ylabel("Layer Power Ratio")
    axes[1, 0].set_title("C. Finite-Size Scaling (N=1350 -> 2700 -> 4050)")
    axes[1, 0].legend(loc="best")

    # Panel D: Mean E synchrony & V1 Kirchhoff LFP across N
    axes[1, 1].plot(ns, [mod_g[k]["mean_e_pairwise_sync_10ms"] * 1e3 for k in nkeys], "o-", color="#2563eb", label=r"E sync ($\times 10^{-3}$)")
    axes[1, 1].plot(ns, [mod_g[k]["V1_r_ab"] for k in nkeys], "s--", color="#7c3aed", label=r"V1 LFP $r_{\alpha\beta}$")
    axes[1, 1].plot(ns, [mod_g[k]["V1_r_gm40"] for k in nkeys], "^--", color="#0891b2", label=r"V1 LFP $r_{\gamma}$")
    axes[1, 1].axhline(0.0, color="#334155", lw=0.7)
    axes[1, 1].set_xticks(ns)
    axes[1, 1].set_xlabel("Column Size N")
    axes[1, 1].set_ylabel("Metric Value")
    axes[1, 1].set_title("D. Scaling of Synchrony & Kirchhoff LFP")
    axes[1, 1].legend(loc="best")

    fig.savefig(OUT_LANSA_DIR / "fig_h3_herrera_l4_ephaptic_scaling.png")
    plt.close(fig)


def _plot_glo_figures(data: dict) -> None:
    OUT_GLO_DIR.mkdir(parents=True, exist_ok=True)
    part_a = data["partA_discriminating_controls"]
    glo_960 = data["partA_nontrivial_960_reward_glo"]
    part_b = data["partB_spiking_glo_5seed"]

    # --- Fig GLO1: Discriminating controls, 2D trajectories, 960-reward curve & decoupling ---
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.6), constrained_layout=True)

    ctrls = part_a["controllers"]
    cnames = ["Passive_W0_zero", "Untrained_static_W0", "Position_only_P_controller", "Learned_T1_B6_spiking", "Matched_Linear_PD_oracle_ref"]
    clabels = ["Passive\nW=0", "Untrained\nW0", "Pos-only\nP", "Learned\nT1+B6", "Linear PD\n(oracle)"]
    xc = np.arange(len(cnames))
    acq_r = [ctrls[c]["acquisition_rate"] * 100.0 for c in cnames]
    val_r = [ctrls[c]["valid_reward_rate"] * 100.0 for c in cnames]
    axes[0, 0].bar(xc - 0.18, acq_r, 0.34, color="#64748b", label="Acquisition (%)")
    axes[0, 0].bar(xc + 0.18, val_r, 0.34, color="#2563eb", label="Valid Reward (%)")
    axes[0, 0].set_xticks(xc)
    axes[0, 0].set_xticklabels(clabels)
    axes[0, 0].set_ylim(0, 112)
    axes[0, 0].set_ylabel("Success Rate (%)")
    axes[0, 0].set_title(f"A. Matched 100-Trial Controls (r0={part_a['r0']}, sigma={part_a['sigma_dist']})")
    axes[0, 0].legend(loc="upper left")

    # Panel B: 2D Trajectories
    trajs = part_a["sample_trajectories"]
    th = np.linspace(0, 2 * np.pi, 100)
    axes[0, 1].plot(np.cos(th), np.sin(th), "k--", lw=1.0, label="Target (r=1.0)")
    for k, col, lbl in (
        ("Passive_W0_zero", "#94a3b8", "Passive W=0"),
        ("Position_only_P_controller", "#f59e0b", "Pos-only P"),
        ("Learned_T1_B6_spiking", "#2563eb", "Learned T1+B6"),
        ("Matched_Linear_PD_oracle_ref", "#16a34a", "Linear PD (oracle)"),
    ):
        arr = np.asarray(trajs[k])
        axes[0, 1].plot(arr[:, 0], arr[:, 1], color=col, lw=1.5, alpha=0.9, label=lbl)
    axes[0, 1].set_xlim(-4.0, 4.0)
    axes[0, 1].set_ylim(-4.0, 4.0)
    axes[0, 1].set_aspect("equal")
    axes[0, 1].set_xlabel("x")
    axes[0, 1].set_ylabel("y")
    axes[0, 1].set_title("B. 2D Boat Trajectories (Sample Trial)")
    axes[0, 1].legend(loc="upper right", fontsize=7)

    # Panel C: 960-reward learning curve
    bins = glo_960["block_learning_curve_120r_bins"]
    rx = [b["rewards_cum"] for b in bins]
    rr = [b["block_reward_rate"] * 100.0 for b in bins]
    wd = [b["weight_drift_from_glo_start"] for b in bins]
    ax_c = axes[1, 0]
    ax_c2 = ax_c.twinx()
    ax_c.plot(rx, rr, "o-", color="#2563eb", label="Block Reward Rate (%)")
    ax_c2.plot(rx, wd, "s--", color="#dc2626", label=r"$\|\Delta W\|_F$")
    ax_c.axvline(480, color="#64748b", ls=":", lw=1.0)
    ax_c.set_ylim(0, 108)
    ax_c.set_xlabel("Cumulative Valid Rewards (Block A | Block B)")
    ax_c.set_ylabel("Block Reward Rate (%)", color="#2563eb")
    ax_c2.set_ylabel("Weight Drift from GLO Start", color="#dc2626")
    ax_c.set_title(f"C. 960-Reward Non-Trivial GLO ({glo_960['trials_attempted']} attempts, k_v=0)")
    l1, lb1 = ax_c.get_legend_handles_labels()
    l2, lb2 = ax_c2.get_legend_handles_labels()
    ax_c.legend(l1 + l2, lb1 + lb2, loc="lower right")

    # Panel D: Visual-Mechanical Decoupling at P4
    dec = glo_960["visual_mechanical_decoupling"]
    xd = np.arange(2)
    axes[1, 1].bar(xd - 0.16, [dec["p4_radius_A_mean"], dec["p4_radius_B_mean"]], 0.30, color="#0891b2", label="P4 Mean Radius")
    axes[1, 1].bar(xd + 0.16, [dec["p4_act_rms_A_mean"], dec["p4_act_rms_B_mean"]], 0.30, color="#7c3aed", label="P4 Control RMS")
    axes[1, 1].set_xticks(xd)
    axes[1, 1].set_xticklabels(["P4 = A (45 deg)", "P4 = B (135 deg)"])
    axes[1, 1].set_ylim(0.0, 3.2)
    axes[1, 1].set_ylabel("Mean Value")
    axes[1, 1].set_title(f"D. Visual–Mechanical Decoupling (p_rad={dec['p4_radius_p']:.2f}, p_act={dec['p4_act_rms_p']:.2f})")
    axes[1, 1].legend(loc="upper center", ncol=2)

    fig.savefig(OUT_GLO_DIR / "fig_glo1_discriminating_controls_and_960r.png")
    plt.close(fig)

    # --- Fig GLO2: Sample spiking rasters, P4 PSTHs, and 5-seed physically matched inference ---
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 7.8), constrained_layout=True)

    rasts = part_b["sample_rasters_seed2025"]
    for ax, cname, title in (
        (axes[0, 0], "AAAB", "A. Seed 2025 Spiking Hierarchy: AAAB (P3->D3->P4)"),
        (axes[0, 1], "AAAA", "B. Seed 2025 Spiking Hierarchy: AAAA Global Oddball"),
    ):
        ro = rasts[cname]
        ax.scatter(ro["lgn_t_ms"], np.asarray(ro["lgn_u"]) * 0.6, s=2.5, c="#64748b", alpha=0.6, label="LGN (Poisson)")
        ax.scatter(ro["v1_t_ms"], np.asarray(ro["v1_u"]) + 50.0, s=3.5, c="#2563eb", alpha=0.8, label="V1 (N=160)")
        ax.scatter(ro["h_t_ms"], np.asarray(ro["h_u"]) + 215.0, s=4.5, c="#dc2626", alpha=0.9, label="H_seq (N=80)")
        ax.axvline(531.0, color="#334155", ls="--", lw=0.8)
        ax.axvline(1031.0, color="#334155", ls="--", lw=0.8)
        ax.set_yticks([22, 130, 255])
        ax.set_yticklabels(["LGN", "V1-like", "H_seq"])
        ax.set_ylim(-5, 340)
        ax.set_xlabel("Time from P3 Onset (ms)")
        ax.set_title(title)
        ax.legend(loc="upper right", ncol=3, markerscale=2.0, fontsize=7)

    # Panel C: H_seq 20ms P4 PSTH (5-seed mean +- SEM) for physically matched A-at-P4
    psth_h = part_b["p4_psth_20ms"]["H_seq"]
    t_bins = np.arange(27) * 20.0 + 10.0
    for cname, col, lbl in (
        ("AAAA", "#dc2626", "AAAA (Global Oddball, A)"),
        ("RRRR_AA", "#2563eb", "RRRR_AA (Matched Repeat, A)"),
        ("RRRR_BA", "#16a34a", "RRRR_BA (Matched Alt, A)"),
    ):
        mu = np.asarray(psth_h[cname]["mean"])
        sem = np.asarray(psth_h[cname]["sem"])
        axes[1, 0].plot(t_bins, mu, color=col, lw=1.8, label=lbl)
        axes[1, 0].fill_between(t_bins, mu - sem, mu + sem, color=col, alpha=0.2)
    axes[1, 0].set_xlabel("Time in P4 (ms)")
    axes[1, 0].set_ylabel("H_seq Firing Rate (Hz)")
    axes[1, 0].set_title("C. H_seq P4 PSTH (n=5 Dev Seeds, Physical A Matched)")
    axes[1, 0].legend(loc="upper right", fontsize=7.5)

    # Panel D: 5-seed physically matched contrast summary (V1_E vs H_seq)
    v1_c = part_b["V1_E_contrasts"]
    h_c = part_b["H_seq_contrasts"]
    ckeys = ["global_oddball_pooled", "global_standard_pooled", "local_oddball_pooled_in_RRRR"]
    clbls = ["Global Oddball\n(AAAA-R_AA, BBBB-R_BB)", "Global Standard\n(BBBA-R_BA, AAAB-R_AB)", "Local Oddball\n(RRRR Alt - Rep)"]
    xd = np.arange(3)
    axes[1, 1].bar(
        xd - 0.18, [v1_c[k]["mean_delta_hz"] for k in ckeys], 0.34,
        yerr=[v1_c[k]["sem_delta_hz"] for k in ckeys], capsize=3, color="#2563eb", label="V1_E (early sensory)"
    )
    axes[1, 1].bar(
        xd + 0.18, [h_c[k]["mean_delta_hz"] for k in ckeys], 0.34,
        yerr=[h_c[k]["sem_delta_hz"] for k in ckeys], capsize=3, color="#dc2626", label="H_seq (higher-order)"
    )
    axes[1, 1].axhline(0.0, color="#334155", lw=0.8)
    axes[1, 1].set_xticks(xd)
    axes[1, 1].set_xticklabels(clbls)
    axes[1, 1].set_ylabel(r"Matched $\Delta$ Rate at P4 (Hz, n=5 seeds)")
    axes[1, 1].set_title("D. Physically Matched 5-Seed Inference (V1_E vs H_seq)")
    axes[1, 1].legend(loc="best")

    fig.savefig(OUT_GLO_DIR / "fig_glo2_lgn_spiking_rasters_and_glo_inference.png")
    plt.close(fig)


def main() -> None:
    lansa_data = json.loads(LANSA_JSON.read_text(encoding="utf-8"))
    glo_data = json.loads(GLO_JSON.read_text(encoding="utf-8"))
    _plot_lansa_figures(lansa_data)
    _plot_glo_figures(glo_data)
    print("Generated 5 Phase 2 figures successfully.")


if __name__ == "__main__":
    main()
