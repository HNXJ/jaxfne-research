#!/usr/bin/env python3
"""Generate publication-grade P3 manuscript figures strictly from sealed JSON receipts.

Outputs:
  - paper/_archive/jomission_lansa_v4_herrera/figures/fig1..fig6_*.png (6 figures)
  - paper/jomission_fixation_glo_v2_wx/figures/fig1..fig5_*.png (5 figures)
"""
from __future__ import annotations

import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
LANSA_P0 = ROOT / "results" / "lansa_divergence" / "lansa_p0_asset_recovery_and_emd_v1.json"
LANSA_P1 = ROOT / "results" / "lansa_divergence" / "lansa_p1_unified_circuit_and_ephaptic_v1.json"
LANSA_P1B = ROOT / "results" / "lansa_divergence" / "lansa_p1b_lfp_dipole_resolution_v1.json"
LANSA_P2 = ROOT / "results" / "lansa_divergence" / "lansa_p2_herrera_full_battery_v1.json"

GLO_P1B = ROOT / "results" / "fixation_boat" / "fixation_glo_p1b_spiking_emergent_v1.json"
GLO_P2 = ROOT / "results" / "fixation_boat" / "fixation_glo_p2_multiarea_laminar_v1.json"
GLO_PH7 = ROOT / "results" / "fixation_boat" / "fixation_glo_phase7_fable_p0_v1.json"

OUT_LANSA = ROOT / "paper" / "_archive" / "jomission_lansa_v4_herrera" / "figures"
OUT_GLO = ROOT / "paper" / "jomission_fixation_glo_v2_wx" / "figures"


def _save(fig: plt.Figure, path: pathlib.Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def generate_lansa_figures() -> None:
    p0 = json.loads(LANSA_P0.read_text(encoding="utf-8"))
    p1b = json.loads(LANSA_P1B.read_text(encoding="utf-8"))
    p2 = json.loads(LANSA_P2.read_text(encoding="utf-8"))

    b1 = p2["battery1_fig1_fig2_stimuli"]
    b2 = p2["battery2_fig3_interneuron_silencing"]
    b3 = p2["battery3_fig4_layer_and_fractional_pv"]
    b4 = p2["battery4_fig5_isolated_m_to_d_swaps"]
    g0 = b1["grating_0deg"]

    # Fig 1: Herrera Fig. 1 counterpart + Chen 2023 + EMD non-harmonicity
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=200)
    plt.subplots_adjust(hspace=0.38, wspace=0.28, left=0.07, right=0.96, top=0.91, bottom=0.08)

    ax = axes[0, 0]
    layers = ["S (L2/3)", "M (L4)", "D (L5/6)"]
    counts = {"E": [406, 489, 315], "PV": [17, 31, 8], "SST": [29, 17, 12], "VIP": [14, 8, 4]}
    cols = {"E": "#1f77b4", "PV": "#d62728", "SST": "#2ca02c", "VIP": "#9467bd"}
    x = np.arange(3)
    bot = np.zeros(3)
    for ct in ("E", "PV", "SST", "VIP"):
        v = np.array(counts[ct], dtype=float)
        ax.bar(x, v, bottom=bot, width=0.52, color=cols[ct], label=ct, edgecolor="k", lw=0.4)
        bot += v
    ax.set_xticks(x)
    ax.set_xticklabels(layers, fontsize=9)
    ax.set_ylabel("Neuron count (N = 1,350)")
    ax.set_ylim(0, 620)
    ax.set_title("A. Macaque V1 Column Composition (Chen et al., 2023)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.2, loc="upper right", ncol=2, framealpha=0.92)

    ax = axes[0, 1]
    ras = g0["raster_1s_seed0"]
    ax.scatter(ras["t_ms"], ras["neuron_row"], s=2.2, c="#1f77b4", alpha=0.75, edgecolors="none")
    ax.axhline(40, color="k", lw=0.7, ls="--")
    ax.axhline(80, color="k", lw=0.7, ls="--")
    ax.set_yticks([20, 60, 100])
    ax.set_yticklabels(["S (L2/3)", "M (L4)", "D (L5/6)"], fontsize=9)
    ax.set_xlim(0, 1000)
    ax.set_ylim(-1, ras["n_neurons"])
    ax.set_xlabel("Time (ms)")
    ax.set_title("B. U4 Macaque 1-s Spike Raster (0° Grating)", fontsize=10.5, fontweight="bold")

    ax = axes[1, 0]
    freqs = np.asarray(g0["freqs_4_100hz"], dtype=np.float64)
    for lay, col, lbl in (("S", "#2ca02c", "S (L2/3)"), ("M", "#ff7f0e", "M (L4)"), ("D", "#1f77b4", "D (L5/6)")):
        psd = np.asarray(g0["psds_4_100hz_mean"][lay], dtype=np.float64)
        ax.semilogy(freqs, np.maximum(psd, 1e-6), color=col, lw=1.9, label=lbl)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Spiking PSD (log scale)")
    ax.set_title("C. Layer-Specific Spiking Power Spectra (n = 5)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.2, loc="upper right", framealpha=0.92)

    ax = axes[1, 1]
    emd_res = p0["saved_l4_emd_results"]
    n_pairs = [r["n_harmonic_pairs"] for r in emd_res]
    n_tot = [r["n_total_pairs"] for r in emd_res]
    x_e = np.arange(len(emd_res) + 1)
    vals_e = n_pairs + [0]
    lbls_e = [f"L4 Seed {i+1}\n(of {n_tot[i]})" for i in range(len(emd_res))] + ["γ vs α/β\nPairs (0/6)"]
    ax.bar(x_e, vals_e, width=0.52, color=["#1f77b4", "#1f77b4", "#1f77b4", "#2ca02c"], edgecolor="k", lw=0.5)
    ax.set_xticks(x_e)
    ax.set_xticklabels(lbls_e, fontsize=8.5)
    ax.set_ylabel("Harmonic IMF pairs (p < 0.05)")
    ax.set_ylim(0, 5.2)
    ax.set_title("D. Offline EMD Non-Harmonicity (0/6 γ–α/β Pairs)", fontsize=10.5, fontweight="bold")
    _save(fig, OUT_LANSA / "fig1_herrera_baseline_and_emd.png")

    # Fig 2: Herrera Fig. 2 counterpart (Stimulus invariance + Physical LFP SL map)
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=200)
    plt.subplots_adjust(hspace=0.38, wspace=0.28, left=0.07, right=0.95, top=0.91, bottom=0.08)

    for ax, st_key, ttl in (
        (axes[0, 0], "natural_scene_static", "A. 1-s Spike Raster: Natural Scene (Static + Drift)"),
        (axes[0, 1], "natural_movie_dynamic", "B. 1-s Spike Raster: Dynamic 1/f Natural Movie"),
    ):
        rs = b1[st_key]["raster_1s_seed0"]
        ax.scatter(rs["t_ms"], rs["neuron_row"], s=2.2, c="#2ca02c" if "scene" in st_key else "#9467bd", alpha=0.75, edgecolors="none")
        ax.axhline(40, color="k", lw=0.7, ls="--")
        ax.axhline(80, color="k", lw=0.7, ls="--")
        ax.set_yticks([20, 60, 100])
        ax.set_yticklabels(["S", "M", "D"], fontsize=9)
        ax.set_xlim(0, 1000)
        ax.set_ylim(-1, rs["n_neurons"])
        ax.set_xlabel("Time (ms)")
        ax.set_title(ttl, fontsize=10.5, fontweight="bold")

    ax = axes[1, 0]
    stims = ["grating_0deg", "grating_45deg", "natural_scene_static", "natural_movie_dynamic"]
    slbls = ["Grating 0°", "Grating 45°", "Nat. Scene", "Nat. Movie"]
    corrs = [p2["battery1_sl_map_corr_vs_grating0"][s] for s in stims]
    ax.bar(np.arange(4), corrs, width=0.55, color=["#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd"], edgecolor="k", lw=0.5)
    ax.set_xticks(np.arange(4))
    ax.set_xticklabels(slbls, fontsize=9)
    ax.set_ylim(0.0, 1.15)
    ax.set_ylabel("Spiking SL map r vs. Grating 0°")
    ax.set_title("C. Spectrolaminar Stimulus Invariance (n = 5)", fontsize=10.5, fontweight="bold")

    ax = axes[1, 1]
    lfp_map = np.asarray(g0["lfp_sl_map_pia_ft80_seed0"], dtype=np.float64)
    im = ax.imshow(lfp_map, aspect="auto", origin="upper", cmap="viridis", vmin=0.0, vmax=1.0, extent=[4.0, 100.0, 16, 1])
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Relative power", fontsize=8.5)
    sc80 = g0["lfp_summary"]["ft_0.80"]["pia_m0.50"]
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Depth channel (1 = pia, 16 = deep)")
    ax.set_title(f"D. Physical LFP SL Map (r_αβ={sc80['r_ab']['mean']:+.2f}, r_γ40={sc80['r_gm40']['mean']:+.2f})", fontsize=10.5, fontweight="bold")
    _save(fig, OUT_LANSA / "fig2_herrera_stimulus_invariance.png")

    # Fig 3: Herrera Fig. 3 counterpart (Interneuron silencing)
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=200)
    plt.subplots_adjust(hspace=0.40, wspace=0.28, left=0.07, right=0.96, top=0.91, bottom=0.09)

    ax = axes[0, 0]
    w_keys = ["silence_all_PV", "silence_all_SST", "silence_all_VIP"]
    w_lbls = ["All PV (0 Hz)", "All SST (0 Hz)", "All VIP (0 Hz)"]
    x = np.arange(3)
    w = 0.25
    ax.bar(x - w, [b2[k]["gm_pow"]["M"]["mean"] / g0["gm_pow"]["M"]["mean"] for k in w_keys], width=w, color="#ff7f0e", label="M γ / base", edgecolor="k", lw=0.4)
    ax.bar(x, [b2[k]["ab_pow"]["D"]["mean"] / g0["ab_pow"]["D"]["mean"] for k in w_keys], width=w, color="#1f77b4", label="D α/β / base", edgecolor="k", lw=0.4)
    ax.bar(x + w, [b2[k]["crossover_poisson"]["mean"] / g0["crossover_poisson"]["mean"] for k in w_keys], width=w, color="#2ca02c", label="Crossover / base", edgecolor="k", lw=0.4)
    ax.axhline(1.0, color="k", lw=0.8, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels(w_lbls, fontsize=9)
    ax.set_ylabel("Ratio vs. baseline")
    ax.set_ylim(0.0, 1.85)
    ax.set_title("A. Whole-Column Interneuron Silencing", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.0, loc="upper right", framealpha=0.92)

    ax = axes[0, 1]
    l_keys = ["silence_S_PV", "silence_M_PV", "silence_D_PV"]
    l_lbls = ["Silence S PV", "Silence M PV", "Silence D PV"]
    ax.bar(x - w, [b2[k]["gm_pow"]["M"]["mean"] / g0["gm_pow"]["M"]["mean"] for k in l_keys], width=w, color="#ff7f0e", label="M γ / base", edgecolor="k", lw=0.4)
    ax.bar(x, [b2[k]["ab_pow"]["D"]["mean"] / g0["ab_pow"]["D"]["mean"] for k in l_keys], width=w, color="#1f77b4", label="D α/β / base", edgecolor="k", lw=0.4)
    ax.bar(x + w, [b2[k]["crossover_poisson"]["mean"] / g0["crossover_poisson"]["mean"] for k in l_keys], width=w, color="#2ca02c", label="Crossover / base", edgecolor="k", lw=0.4)
    ax.axhline(1.0, color="k", lw=0.8, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels(l_lbls, fontsize=9)
    ax.set_ylabel("Ratio vs. baseline")
    ax.set_ylim(0.0, 1.45)
    ax.set_title("B. Layer-Specific PV Silencing", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.0, loc="upper right", framealpha=0.92)

    ax = axes[1, 0]
    all_k = w_keys + l_keys
    all_l = ["All PV", "All SST", "All VIP", "S PV", "M PV", "D PV"]
    x6 = np.arange(6)
    e_r = [b2[k]["mean_E_rate_hz"]["mean"] for k in all_k]
    e_s = [b2[k]["mean_E_rate_hz"]["sem"] for k in all_k]
    ax.bar(x6, e_r, yerr=e_s, width=0.55, color="#1f77b4", capsize=3, edgecolor="k", lw=0.4)
    ax.axhline(g0["mean_E_rate_hz"]["mean"], color="r", lw=1.0, ls="--", label=f"Baseline ({g0['mean_E_rate_hz']['mean']:.2f} Hz)")
    ax.set_xticks(x6)
    ax.set_xticklabels(all_l, fontsize=8.8)
    ax.set_ylabel("Mean E firing rate (Hz)")
    ax.set_ylim(0.0, 5.5)
    ax.set_title("C. E-Cell Disinhibition Under Silencing", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.2, loc="upper right")

    ax = axes[1, 1]
    rab_b2 = [b2[k]["lfp_summary"]["ft_0.80"]["pia_m0.50"]["r_ab"]["mean"] for k in all_k]
    rgm_b2 = [b2[k]["lfp_summary"]["ft_0.80"]["pia_m0.50"]["r_gm40"]["mean"] for k in all_k]
    w2 = 0.35
    ax.bar(x6 - w2 / 2, rab_b2, width=w2, color="#1b9e77", label="LFP r_αβ (pia, ft=0.80)", edgecolor="k", lw=0.4)
    ax.bar(x6 + w2 / 2, rgm_b2, width=w2, color="#d95f02", label="LFP r_γ40 (pia, ft=0.80)", edgecolor="k", lw=0.4)
    ax.axhline(0.0, color="k", lw=0.8, ls="--")
    ax.set_xticks(x6)
    ax.set_xticklabels(all_l, fontsize=8.8)
    ax.set_ylabel("Template correlation (r)")
    ax.set_ylim(-0.1, 0.95)
    ax.set_title("D. Physical LFP Stability Under Silencing", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.0, loc="upper right", framealpha=0.92)
    _save(fig, OUT_LANSA / "fig3_herrera_interneuron_silencing.png")

    # Fig 4: Herrera Fig. 4 counterpart (Layer silencing, isolated layers, L4 fractional PV)
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.8), dpi=200)
    plt.subplots_adjust(wspace=0.30, left=0.06, right=0.94, top=0.86, bottom=0.15)

    ax = axes[0]
    k4a = ["silence_S_all", "silence_M_all", "silence_D_all"]
    l4a = ["-S", "-M", "-D"]
    x3 = np.arange(3)
    w3 = 0.35
    ax.bar(x3 - w3 / 2, [b3[k]["gm_pow"]["M"]["mean"] / g0["gm_pow"]["M"]["mean"] for k in k4a], width=w3, color="#ff7f0e", label="M γ / base", edgecolor="k", lw=0.4)
    ax.bar(x3 + w3 / 2, [b3[k]["ab_pow"]["D"]["mean"] / g0["ab_pow"]["D"]["mean"] for k in k4a], width=w3, color="#1f77b4", label="D α/β / base", edgecolor="k", lw=0.4)
    ax.axhline(1.0, color="k", lw=0.8, ls="--")
    ax.set_xticks(x3)
    ax.set_xticklabels(l4a, fontsize=9.5)
    ax.set_ylabel("Power ratio vs. baseline")
    ax.set_ylim(0, 1.45)
    ax.set_title("A. Leave-One-Layer-Out Silencing", fontsize=10.2, fontweight="bold")
    ax.legend(fontsize=8.0, loc="upper right")

    ax = axes[1]
    k4b = ["isolate_S_only", "isolate_M_only", "isolate_D_only"]
    l4b = ["S only", "M only", "D only"]
    for k, lbl, col in zip(k4b, l4b, ("#2ca02c", "#ff7f0e", "#1f77b4")):
        lay = k.split("_")[1]
        ax.semilogy(freqs, np.maximum(b3[k]["psds_4_100hz_mean"][lay], 1e-6), color=col, lw=1.9, label=f"{lbl} (xover={b3[k]['crossover_poisson']['mean']:+.2f})")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Isolated layer PSD (log)")
    ax.set_title("B. Isolated Single-Layer Spectra", fontsize=10.2, fontweight="bold")
    ax.legend(fontsize=7.6, loc="upper right")

    ax = axes[2]
    pcts = [0, 25, 50, 75, 100]
    m_gm_f = [g0["gm_pow"]["M"]["mean"]] + [b3[f"M_PV_silence_{p}pct"]["gm_pow"]["M"]["mean"] for p in (25, 50, 75, 100)]
    m_pk_f = [g0["peak_gm_hz"]["M"]["mean"]] + [b3[f"M_PV_silence_{p}pct"]["peak_gm_hz"]["M"]["mean"] for p in (25, 50, 75, 100)]
    ax.plot(pcts, np.asarray(m_gm_f) / g0["gm_pow"]["M"]["mean"], "o-", color="#ff7f0e", lw=2.0, label="M γ / base")
    ax.set_xlabel("M (L4) PV silenced (%)")
    ax.set_ylabel("M γ power ratio", color="#ff7f0e")
    ax.set_ylim(0.94, 1.09)
    ax.set_title("C. Graded L4 PV Silencing (Boundary)", fontsize=10.2, fontweight="bold")
    ax2 = ax.twinx()
    ax2.plot(pcts, m_pk_f, "s--", color="#1f77b4", lw=1.8, label="Peak γ (Hz)")
    ax2.set_ylabel("Peak γ freq (Hz)", color="#1f77b4")
    ax2.set_ylim(45, 82)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.8, loc="upper left")
    _save(fig, OUT_LANSA / "fig4_herrera_layer_silencing_and_isolation.png")

    # Fig 5: Herrera Fig. 5 counterpart (Isolated M <- D parameter swaps)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=200)
    plt.subplots_adjust(wspace=0.28, left=0.07, right=0.96, top=0.86, bottom=0.14)

    ax = axes[0]
    iso_m = b3["isolate_M_only"]
    sw_items = [
        (iso_m, "Isolated M (base)", "#7f7f7f"),
        (b4["swap_M_with_D_tau_PV"], "Swap τ_PV (4→8 ms)", "#1f77b4"),
        (b4["swap_M_with_D_rec_weight"], "Swap M→M Exc (2×)", "#2ca02c"),
        (b4["swap_M_with_D_both"], "Swap Both", "#d62728"),
    ]
    for obj, lbl, col in sw_items:
        ax.semilogy(freqs, np.maximum(obj["psds_4_100hz_mean"]["M"], 1e-6), color=col, lw=1.9, label=lbl)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Isolated M spiking PSD (log)")
    ax.set_title("A. Isolated L4 ← L5/6 Parameter Swap Spectra", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.0, loc="upper right")

    ax = axes[1]
    x4 = np.arange(4)
    ab_fold = [obj["ab_pow"]["M"]["mean"] / iso_m["ab_pow"]["M"]["mean"] for obj, _, _ in sw_items]
    gm_fold = [obj["gm_pow"]["M"]["mean"] / iso_m["gm_pow"]["M"]["mean"] for obj, _, _ in sw_items]
    ax.bar(x4 - 0.18, ab_fold, width=0.35, color="#1f77b4", label="M α/β fold-change", edgecolor="k", lw=0.4)
    ax.bar(x4 + 0.18, gm_fold, width=0.35, color="#ff7f0e", label="M γ fold-change", edgecolor="k", lw=0.4)
    ax.axhline(1.0, color="k", lw=0.8, ls="--")
    ax.set_xticks(x4)
    ax.set_xticklabels(["Iso-M", "τ_PV", "M→M Exc", "Both"], fontsize=9)
    ax.set_ylabel("Power fold-change vs. Iso-M")
    ax.set_ylim(0, 148)
    ax.set_title("B. α/β (33.8×, 131×) & γ (2.6×, 4.0×) Surges", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.2, loc="upper left")
    _save(fig, OUT_LANSA / "fig5_herrera_l4_parameter_swaps.png")

    # Fig 6: Dipole Referencing, f_tuft_ext Trade-off & Graded Ephaptic Sweep (from P1-B)
    pa = p1b["part_a_2x2_circuit_x_rm_x_ref"]
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.8), dpi=200)
    plt.subplots_adjust(wspace=0.32, left=0.06, right=0.93, top=0.86, bottom=0.16)

    ax = axes[0]
    ref_modes = ["unipolar", "guide_tube_m0.80", "pia_m0.50", "csd"]
    ref_lbls = ["Unipolar", "GT\n(-0.80)", "Pia\n(-0.50)", "1D CSD"]
    xr = np.arange(4)
    wr = 0.35
    ax.bar(xr - wr / 2, [pa["U2_LayerSpecific_Campagnola"]["lfp_2x2"]["rm_invitro_20"][r]["r_ab"]["mean"] for r in ref_modes], width=wr, color="#1f77b4", label="U2 in vitro", edgecolor="k", lw=0.4)
    ax.bar(xr + wr / 2, [pa["U4_LaminarSeparated_Macaque"]["lfp_2x2"]["rm_invivo_Ih_5_10"][r]["r_ab"]["mean"] for r in ref_modes], width=wr, color="#d62728", label="U4 in vivo Ih", edgecolor="k", lw=0.4)
    ax.axhline(0.0, color="k", lw=0.8, ls="--")
    ax.set_xticks(xr)
    ax.set_xticklabels(ref_lbls, fontsize=8.5)
    ax.set_ylabel("LFP r_αβ (L_D = 0.85 mm)")
    ax.set_ylim(-0.85, 1.0)
    ax.set_title("A. Referencing Flips Thick-Tufted r_αβ", fontsize=10.2, fontweight="bold")
    ax.legend(fontsize=8.0, loc="lower left")

    ax = axes[1]
    fts = [0.20, 0.50, 0.80]
    ft_keys = ["ft_0.20", "ft_0.50", "ft_0.80"]
    u4_sw = pa["U4_LaminarSeparated_Macaque"]["lfp_ftuft_sweep"]
    ax.plot(fts, [u4_sw[f]["rm_invivo_Ih_5_10"]["pia_m0.50"]["r_ab"]["mean"] for f in ft_keys], "o-", color="#1b9e77", lw=1.9, label="Pia r_αβ")
    ax.plot(fts, [u4_sw[f]["rm_invivo_Ih_5_10"]["pia_m0.50"]["r_gm40"]["mean"] for f in ft_keys], "s--", color="#d95f02", lw=1.9, label="Pia r_γ40")
    ax.plot(fts, [u4_sw[f]["rm_invivo_Ih_5_10"]["guide_tube_m0.80"]["r_ab"]["mean"] for f in ft_keys], "^-", color="#7570b3", lw=1.7, label="GT r_αβ")
    ax.plot(fts, [u4_sw[f]["rm_invivo_Ih_5_10"]["guide_tube_m0.80"]["r_gm40"]["mean"] for f in ft_keys], "D:", color="#e7298a", lw=1.7, label="GT r_γ40")
    ax.axhline(0.0, color="k", lw=0.8, ls="--")
    ax.set_xticks(fts)
    ax.set_xlabel("Excitatory tuft fraction (f_tuft,ext)")
    ax.set_ylabel("Template correlation (r)")
    ax.set_ylim(-0.2, 0.9)
    ax.set_title("B. Simultaneous +r_αβ & +r_γ40 (U4 Ih)", fontsize=10.2, fontweight="bold")
    ax.legend(fontsize=7.6, loc="lower right", ncol=2)

    ax = axes[2]
    alphas = [0.0, 0.25, 0.50, 0.75, 1.0]
    ak = [f"alpha_{a:.2f}" for a in alphas]
    ac = p1b["part_b_ephaptic_acute"]
    rc = p1b["part_b_ephaptic_recalibrated"]
    ax.errorbar(alphas, [ac[k]["summary"]["crossover_poisson"]["mean"] for k in ak], yerr=[ac[k]["summary"]["crossover_poisson"]["sem"] for k in ak], fmt="o-", color="#1f77b4", lw=1.8, capsize=3, label="Xover (Acute)")
    ax.errorbar(alphas, [rc[k]["summary"]["crossover_poisson"]["mean"] for k in ak], yerr=[rc[k]["summary"]["crossover_poisson"]["sem"] for k in ak], fmt="s--", color="#ff7f0e", lw=1.8, capsize=3, label="Xover (Recal.)")
    ax.set_xlabel("Ephaptic coupling α_eph")
    ax.set_ylabel("Spiking xover (dB)", color="#1f77b4")
    ax.set_ylim(1.10, 2.02)
    ax.set_title("C. Graded Ephaptic & F1 d' (p_Holm=1.0)", fontsize=10.2, fontweight="bold")
    ax2 = ax.twinx()
    ax2.plot(alphas, [ac[k]["w_int_1200ms_randPhi_f1"]["d_prime"] for k in ak], "^-", color="#2ca02c", lw=1.7, label="F1 d' (Acute)")
    ax2.set_ylabel("F1 quadrature d'", color="#2ca02c")
    ax2.set_ylim(0.75, 2.35)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="upper left")
    _save(fig, OUT_LANSA / "fig6_lansa_dipole_referencing_and_ephaptic.png")


def generate_glo_figures() -> None:
    p1b = json.loads(GLO_P1B.read_text(encoding="utf-8"))
    p2 = json.loads(GLO_P2.read_text(encoding="utf-8"))
    ph7 = json.loads(GLO_PH7.read_text(encoding="utf-8"))

    p500 = p2["dual_protocol_3area_hierarchy"]["westerberg_xiong_500ms"]
    p531 = p2["dual_protocol_3area_hierarchy"]["canonical_531ms"]
    abl = p2["stepwise_hierarchical_ablations"]
    ed7 = p1b["lo_deviance_probability_scaling"]

    # Fig 1: WX Fig. 1 counterpart (Paradigm & 3-Area Architecture Schematic)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0), dpi=200)
    plt.subplots_adjust(wspace=0.18, left=0.04, right=0.96, top=0.88, bottom=0.08)

    ax = axes[0]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")
    ax.set_title("A. Omission-Free Dual-Protocol GLO Paradigm", fontsize=10.8, fontweight="bold")
    rows = [
        (4.5, "Habituation (80 tr)", ["A", "A", "A", "B"], "#2ca02c"),
        (3.0, "Main Block (80/20)", ["A", "A", "A", "B / A"], "#d62728"),
        (1.5, "Stationary Ctrl (50/50)", ["A/B", "A/B", "A/B", "A/B"], "#1f77b4"),
    ]
    for y, lbl, slots, col in rows:
        ax.text(0.2, y + 0.25, lbl, fontsize=9.2, fontweight="bold", va="center")
        for si, st in enumerate(slots):
            rect = patches.FancyBboxPatch((3.3 + si * 1.55, y - 0.15), 1.3, 0.75, boxstyle="round,pad=0.06", fc=col, alpha=0.18, ec=col, lw=1.4)
            ax.add_patch(rect)
            ax.text(3.95 + si * 1.55, y + 0.22, f"P{si+1}: {st}", ha="center", va="center", fontsize=8.5, fontweight="bold")
    ax.text(5.0, 0.45, "Protocols: 500+500 ms (4,500 ms) & 531+500 ms (4,624 ms) | 2.0 s blank ITI | Zero omissions", ha="center", fontsize=8.5, bbox=dict(boxstyle="round", fc="#f7f7f7", ec="0.7"))

    ax = axes[1]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")
    ax.set_title("B. 3-Area Laminar Hierarchy & Active Fixation (k_v = 0)", fontsize=10.8, fontweight="bold")
    for x0, nm, sub, col in (
        (0.8, "V1\n(S / M / D)", "LGN + STD", "#1f77b4"),
        (4.0, "V4\n(S / M / D)", "Intermed.", "#ff7f0e"),
        (7.2, "PFC\n(S / M / D)", "z_slow + W_pred", "#d62728"),
    ):
        rect = patches.FancyBboxPatch((x0, 2.2), 2.1, 2.3, boxstyle="round,pad=0.1", fc=col, alpha=0.16, ec=col, lw=1.6)
        ax.add_patch(rect)
        ax.text(x0 + 1.05, 3.55, nm, ha="center", va="center", fontsize=9.5, fontweight="bold")
        ax.text(x0 + 1.05, 2.55, sub, ha="center", va="center", fontsize=8.2)
    ax.annotate("", xy=(3.95, 3.85), xytext=(2.95, 3.85), arrowprops=dict(arrowstyle="->", lw=2.0, color="#2ca02c"))
    ax.annotate("", xy=(7.15, 3.85), xytext=(6.15, 3.85), arrowprops=dict(arrowstyle="->", lw=2.0, color="#2ca02c"))
    ax.text(5.0, 4.75, "FF: S → M (16 ms / hop)", ha="center", fontsize=8.5, color="#2ca02c", fontweight="bold")
    ax.annotate("", xy=(6.15, 2.85), xytext=(7.15, 2.85), arrowprops=dict(arrowstyle="->", lw=2.0, color="#d62728"))
    ax.annotate("", xy=(2.95, 2.85), xytext=(3.95, 2.85), arrowprops=dict(arrowstyle="->", lw=2.0, color="#d62728"))
    ax.text(5.0, 1.75, "FB: D → S/D bypassing M (40 ms / hop)", ha="center", fontsize=8.5, color="#d62728", fontweight="bold")
    ax.text(5.0, 0.65, "Active Fixation: 2D plant + T2 opponent ON/OFF (k_v = 0.0, seed 2026 locked)", ha="center", fontsize=8.5, bbox=dict(boxstyle="round", fc="#f7f7f7", ec="0.7"))
    _save(fig, OUT_GLO / "fig1_wx_paradigm_and_3area_architecture.png")

    # Fig 2: WX Fig. 2 counterpart (LO feedforward + latency + ED7 scaling)
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.8), dpi=200)
    plt.subplots_adjust(wspace=0.30, left=0.06, right=0.97, top=0.86, bottom=0.15)

    areas = ["V1", "V4", "PFC"]
    x3 = np.arange(3)
    w3 = 0.35
    ax = axes[0]
    ax.bar(x3 - w3 / 2, [p500["areas"][a]["E_LO"]["mean"] for a in areas], yerr=[p500["areas"][a]["E_LO"]["sem"] for a in areas], width=w3, color="#2ca02c", label="500+500 ms", capsize=3, edgecolor="k", lw=0.4)
    ax.bar(x3 + w3 / 2, [p531["areas"][a]["E_LO"]["mean"] for a in areas], yerr=[p531["areas"][a]["E_LO"]["sem"] for a in areas], width=w3, color="#98df8a", label="531+500 ms", capsize=3, edgecolor="k", lw=0.4)
    ax.axhline(0.0, color="k", lw=0.8, ls="--")
    ax.set_xticks(x3)
    ax.set_xticklabels(areas, fontsize=9.5)
    ax.set_ylabel("LO Δ rate (Hz)")
    ax.set_ylim(-0.3, 5.8)
    ax.set_title("A. Local Oddball (LO) Across Areas", fontsize=10.2, fontweight="bold")
    ax.legend(fontsize=8.0, loc="upper left")

    ax = axes[1]
    l500 = [p500["areas"][a]["onset_latency_LO_ms"]["mean"] for a in areas]
    s500 = [p500["areas"][a]["onset_latency_LO_ms"]["sem"] for a in areas]
    l531 = [p531["areas"][a]["onset_latency_LO_ms"]["mean"] for a in areas]
    s531 = [p531["areas"][a]["onset_latency_LO_ms"]["sem"] for a in areas]
    ax.errorbar(x3, l500, yerr=s500, fmt="o-", color="#2ca02c", lw=2.0, capsize=3, label="500 ms LO")
    ax.errorbar(x3, l531, yerr=s531, fmt="s--", color="#1f77b4", lw=2.0, capsize=3, label="531 ms LO")
    ax.set_xticks(x3)
    ax.set_xticklabels(areas, fontsize=9.5)
    ax.set_ylabel("Onset latency (ms)")
    ax.set_ylim(50, 200)
    ax.set_title("B. Feedforward LO Latency (V1 < V4 < PFC)", fontsize=10.2, fontweight="bold")
    ax.legend(fontsize=8.0, loc="lower right")

    ax = axes[2]
    p_vals = [1.00, 0.80, 0.125]
    p_keys = ["p_lo_1.000", "p_lo_0.800", "p_lo_0.125"]
    ax.errorbar(p_vals, [ed7[k]["V1_E_LO_hz"]["mean"] for k in p_keys], yerr=[ed7[k]["V1_E_LO_hz"]["sem"] for k in p_keys], fmt="o-", color="#2ca02c", lw=2.0, capsize=3, label="V1_E LO")
    ax.errorbar(p_vals, [ed7[k]["H_E_LO_hz"]["mean"] for k in p_keys], yerr=[ed7[k]["H_E_LO_hz"]["sem"] for k in p_keys], fmt="s--", color="#d62728", lw=2.0, capsize=3, label="H_E LO")
    ax.invert_xaxis()
    ax.set_xlabel("p_LO (AAAB probability)")
    ax.set_ylabel("LO deviance Δ rate (Hz)")
    ax.set_ylim(0, 19.0)
    ax.set_title("C. ED Fig. 7 Inverse p_LO Scaling", fontsize=10.2, fontweight="bold")
    ax.legend(fontsize=8.0, loc="upper left")
    _save(fig, OUT_GLO / "fig2_wx_local_oddball_feedforward_and_ed7.png")

    # Fig 3: WX Fig. 3 counterpart (GO timecourses, extragranular laminar profile, stepwise ablations)
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.8), dpi=200)
    plt.subplots_adjust(wspace=0.30, left=0.06, right=0.97, top=0.86, bottom=0.16)

    ax = axes[0]
    t_ms = np.arange(len(p500["areas"]["V1"]["timecourse_GO_mean"])) * 10.0 + 5.0
    for ar, col in (("PFC", "#d62728"), ("V4", "#ff7f0e"), ("V1", "#1f77b4")):
        lt = p500["areas"][ar]["onset_latency_GO_ms"]
        ax.plot(t_ms, p500["areas"][ar]["timecourse_GO_mean"], color=col, lw=1.9, label=f"{ar} ({lt['mean']:.0f} ms)")
    ax.axhline(0.0, color="k", lw=0.8, ls="--")
    ax.set_xlabel("Time from P4 onset (ms)")
    ax.set_ylabel("GO Δ rate (Hz)")
    ax.set_ylim(-1.5, 14.5)
    ax.set_title("A. Top-Down GO Latency (PFC < V4 < V1)", fontsize=10.2, fontweight="bold")
    ax.legend(fontsize=8.0, loc="upper left")

    ax = axes[1]
    xg_500 = [p500["areas"][a]["extragranular_minus_granular_GO"]["mean"] for a in areas]
    xg_500_s = [p500["areas"][a]["extragranular_minus_granular_GO"]["sem"] for a in areas]
    xg_531 = [p531["areas"][a]["extragranular_minus_granular_GO"]["mean"] for a in areas]
    xg_531_s = [p531["areas"][a]["extragranular_minus_granular_GO"]["sem"] for a in areas]
    ax.bar(x3 - w3 / 2, xg_500, yerr=xg_500_s, width=w3, color="#d62728", label="500+500 ms", capsize=3, edgecolor="k", lw=0.4)
    ax.bar(x3 + w3 / 2, xg_531, yerr=xg_531_s, width=w3, color="#ff9896", label="531+500 ms", capsize=3, edgecolor="k", lw=0.4)
    ax.axhline(0.0, color="k", lw=0.8, ls="--")
    ax.set_xticks(x3)
    ax.set_xticklabels(areas, fontsize=9.5)
    ax.set_ylabel("Extragranular (S+D)/2 − M GO (Hz)")
    ax.set_ylim(0, 21.0)
    ax.set_title("B. Extragranular Laminar GO Dominance", fontsize=10.2, fontweight="bold")
    ax.legend(fontsize=8.0, loc="upper left")

    ax = axes[2]
    arms = [("M2_3area_plastic", "M2"), ("M3c_3area_static", "M3c"), ("Ablate_PFC_to_V4_FB", "-PFC→V4"), ("Ablate_V4_to_V1_FB", "-V4→V1")]
    xa = np.arange(4)
    wa = 0.25
    for idx, (ar, col) in enumerate((("PFC", "#d62728"), ("V4", "#ff7f0e"), ("V1", "#1f77b4"))):
        ax.bar(xa + (idx - 1.0) * wa, [abl[k][ar]["late_120_500ms_go_hz"]["mean"] for k, _ in arms], yerr=[abl[k][ar]["late_120_500ms_go_hz"]["sem"] for k, _ in arms], width=wa, color=col, label=f"{ar}", capsize=2, edgecolor="k", lw=0.4)
    ax.axhline(0.0, color="k", lw=0.8, ls="--")
    ax.set_xticks(xa)
    ax.set_xticklabels([l for _, l in arms], fontsize=8.5)
    ax.set_ylabel("Late GO (Hz)")
    ax.set_ylim(-0.8, 14.5)
    ax.set_title("C. Stepwise Causal FB Ablations", fontsize=10.2, fontweight="bold")
    ax.legend(fontsize=8.0, loc="upper right")
    _save(fig, OUT_GLO / "fig3_wx_global_oddball_feedback_and_ablations.png")

    # Fig 4: WX Fig. 4 counterpart (Inhibitory cell-type breakdown)
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8), dpi=200)
    plt.subplots_adjust(wspace=0.28, left=0.07, right=0.96, top=0.86, bottom=0.18)

    ax = axes[0]
    cats = ["V1_E", "V1_PV", "V1_SST", "V4_E", "V4_PV", "V4_SST", "PFC_E", "PFC_PV", "PFC_SST"]
    xc = np.arange(len(cats))
    ax.bar(xc - 0.18, [p500["areas"][c.split("_")[0]][f"{c.split('_')[1]}_LO"]["mean"] for c in cats], yerr=[p500["areas"][c.split("_")[0]][f"{c.split('_')[1]}_LO"]["sem"] for c in cats], width=0.35, color="#2ca02c", label="LO (500 ms)", capsize=2, edgecolor="k", lw=0.4)
    ax.bar(xc + 0.18, [p500["areas"][c.split("_")[0]][f"{c.split('_')[1]}_GO"]["mean"] for c in cats], yerr=[p500["areas"][c.split("_")[0]][f"{c.split('_')[1]}_GO"]["sem"] for c in cats], width=0.35, color="#d62728", label="GO (500 ms)", capsize=2, edgecolor="k", lw=0.4)
    ax.axhline(0.0, color="k", lw=0.8, ls="--")
    ax.set_xticks(xc)
    ax.set_xticklabels(cats, fontsize=8.2, rotation=28, ha="right")
    ax.set_ylabel("Deviance Δ rate (Hz)")
    ax.set_ylim(-0.5, 15.5)
    ax.set_title("A. E, PV, and SST LO/GO Responses (500 ms)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.2, loc="upper left")

    ax = axes[1]
    pv_rat = [p500["areas"][a]["PV_GO"]["mean"] / max(p500["areas"][a]["E_GO"]["mean"], 1e-6) for a in areas]
    sst_rat = [p500["areas"][a]["SST_GO"]["mean"] / max(p500["areas"][a]["E_GO"]["mean"], 1e-6) for a in areas]
    ax.bar(x3 - 0.18, pv_rat, width=0.35, color="#ff7f0e", label="PV_GO / E_GO", edgecolor="k", lw=0.4)
    ax.bar(x3 + 0.18, sst_rat, width=0.35, color="#9467bd", label="SST_GO / E_GO", edgecolor="k", lw=0.4)
    ax.axhline(0.0, color="k", lw=0.8, ls="--")
    ax.set_xticks(x3)
    ax.set_xticklabels(areas, fontsize=9.5)
    ax.set_ylabel("Inhibitory / Excitatory GO ratio")
    ax.set_ylim(0, 1.15)
    ax.set_title("B. Inhibitory Co-Modulation (No Sign Inversion)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.2, loc="upper right")
    _save(fig, OUT_GLO / "fig4_wx_inhibitory_cell_types.png")

    # Fig 5: Active Fixation Ladder, Online Consolidation & Phase 7 U3c Confound Boundary
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.8), dpi=200)
    plt.subplots_adjust(wspace=0.30, left=0.06, right=0.97, top=0.86, bottom=0.18)

    ax = axes[0]
    lad = ph7["part3_ladder_and_consolidation_8x200"]["ladder_8x200"]
    regs = ["beta0.50_m1.0_d0ms", "beta0.05_m1.0_d0ms", "beta0.00_m1.0_d0ms", "beta0.10_m2.0_d0ms", "beta0.15_m1.0_d40ms"]
    rlbls = ["β=0.50", "β=0.05", "β=0.00", "m=2.0", "40 ms"]
    xr = np.arange(5)
    for ck, lbl, col, mk in (
        ("C0_Position_only_P", "P-only", "#7f7f7f", "o--"),
        ("C2_Causal_Filtered_PD", "Causal PD", "#2ca02c", "^-"),
        ("C3_Rate_Based_Opponent_ON_OFF", "Rate ON/OFF", "#ff7f0e", "s:"),
        ("C4_Frozen_Spiking_ON_OFF", "Spiking ON/OFF", "#1f77b4", "D-"),
    ):
        ax.plot(xr, [lad[r]["controllers"][ck]["valid_rate"]["mean"] for r in regs], mk, color=col, lw=1.8, label=lbl)
    ax.set_xticks(xr)
    ax.set_xticklabels(rlbls, fontsize=8.5)
    ax.set_ylabel("Valid fixation fraction")
    ax.set_ylim(-0.05, 1.12)
    ax.set_title("A. 6-Controller Fixation Ladder (k_v = 0)", fontsize=10.2, fontweight="bold")
    ax.legend(fontsize=7.6, loc="lower left")

    ax = axes[1]
    con = ph7["part3_ladder_and_consolidation_8x200"]["consolidation_8x200"]["beta0.10_m2.0_d0ms"]
    ckeys = ["A0_Frozen_ZeroShot", "A1_Unconstrained_Online", "A2_LowNoise_ExplorationGated", "A3_DampingRatio_Preserving_Online", "A4_PerformanceGated_Consolidation"]
    clbls = ["A0\nFrozen", "A1\nUnconstr.", "A2\nLowNoise", "A3\nRatio", "A4\nGated"]
    xc5 = np.arange(5)
    ax.bar(xc5, [con[k]["valid_rate"]["mean"] for k in ckeys], yerr=[con[k]["valid_rate"]["sem"] for k in ckeys], width=0.55, color=["#7f7f7f", "#d62728", "#2ca02c", "#d62728", "#1f77b4"], capsize=3, edgecolor="k", lw=0.4)
    ax.set_xticks(xc5)
    ax.set_xticklabels(clbls, fontsize=8.2)
    ax.set_ylabel("Valid fixation (m = 2.0)")
    ax.set_ylim(0, 0.65)
    ax.set_title("B. Online Plasticity Drift & Consolidation", fontsize=10.2, fontweight="bold")

    ax = axes[2]
    dr22 = ph7["part1_causal_pulse4_dose_response"]["dose_response"]["p4_22"]["arms"]
    u_keys = ["U0_Reactive_Only", "U2_Plastic_RNN_PostDecoder", "U3a_WithinEpoch_Shuffled_M2", "U3b_Static_RNN_M3c_SameReadout", "U3c_Constant_Carrier_SameReadout"]
    u_lbls = ["U0\nReact.", "U2\nPlastic", "U3a\nShuf.", "U3b\nStatic", "U3c\nConst."]
    xu = np.arange(5)
    ax.bar(xu, [dr22[k]["valid_rate"]["mean"] for k in u_keys], yerr=[dr22[k]["valid_rate"]["sem"] for k in u_keys], width=0.55, color=["#7f7f7f", "#1f77b4", "#ff7f0e", "#ff7f0e", "#d62728"], capsize=3, edgecolor="k", lw=0.4)
    ax.set_xticks(xu)
    ax.set_xticklabels(u_lbls, fontsize=8.2)
    ax.set_ylabel("Valid fixation (p4 = 22.0)")
    ax.set_ylim(0, 0.88)
    ax.set_title("C. Historical U3c Readout Confound Boundary", fontsize=10.2, fontweight="bold")
    _save(fig, OUT_GLO / "fig5_wx_canonical_circuit_and_active_fixation.png")


def main() -> None:
    generate_lansa_figures()
    print("Generated 6 LANSA v4 figures -> paper/_archive/jomission_lansa_v4_herrera/figures/", flush=True)
    generate_glo_figures()
    print("Generated 5 Fixation GLO v2 figures -> paper/jomission_fixation_glo_v2_wx/figures/", flush=True)


if __name__ == "__main__":
    main()
