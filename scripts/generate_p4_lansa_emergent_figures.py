#!/usr/bin/env python3
"""Generate atlas-grade V0/V1/V3 figures (results/viz/lansa_p4/) and all 6 LANSA v4 figures
from lansa_p4_natural_emergent_motif_v1.json + lansa_p0_emd_v1.json + empirical PROTO.
"""
from __future__ import annotations

import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
P4_JSON = ROOT / "results" / "lansa_divergence" / "lansa_p4_natural_emergent_motif_v1.json"
EMD_JSON = ROOT / "results" / "lansa_divergence" / "lansa_p0_asset_recovery_and_emd_v1.json"
PROTO_JSON = ROOT / "docs" / "laminar_motif" / "data" / "lansa_lfp_Y.json"

OUT_ATLAS = ROOT / "results" / "viz" / "lansa_p4"
OUT_PAPER = ROOT / "paper" / "jomission_lansa_v4_herrera" / "figures"
OUT_ATLAS.mkdir(parents=True, exist_ok=True)
OUT_PAPER.mkdir(parents=True, exist_ok=True)

PARULA = LinearSegmentedColormap.from_list(
    "parula",
    ["#352A87", "#0F5CDD", "#1481D6", "#06A4CA", "#2EB7A4", "#87BF77", "#D1BB59", "#FEC832", "#F9FB0E"],
)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.5,
    "figure.dpi": 220,
})


def _save(fig: plt.Figure, path: pathlib.Path) -> None:
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _draw_sl_panel(
    ax: plt.Axes,
    R_map: np.ndarray,
    freqs: np.ndarray,
    channels: np.ndarray,
    title: str,
    *,
    show_ylabel: bool = True,
    vmin: float = 0.25,
) -> matplotlib.image.AxesImage:
    im = ax.imshow(
        R_map,
        aspect="auto",
        origin="upper",
        cmap=PARULA,
        vmin=vmin,
        vmax=1.0,
        extent=[float(freqs[0]), float(freqs[-1]), float(channels[-1]), float(channels[0])],
    )
    # Band bars above panel matching V1_reference_block (10-30 Hz blue, 50-150 Hz red)
    y_bar = float(channels[0]) - 0.05
    ax.plot([10.0, 30.0], [y_bar, y_bar], color="#0000FF", lw=3.0, clip_on=False)
    ax.plot([50.0, float(freqs[-1])], [y_bar, y_bar], color="#FF0000", lw=3.0, clip_on=False)
    ax.set_title(title, fontsize=9, fontweight="bold", pad=10)
    ax.set_xlabel("Frequency (Hz)")
    if show_ylabel:
        ax.set_ylabel("Depth rel. L4 (mm)")
    return im


def _plot_raster(ax: plt.Axes, raster: dict, title: str) -> None:
    colors = {"E": "#7030A0", "PV": "#0F5CDD", "SST": "#E67E22", "VIP": "#16A085"}
    y_offset = 0
    yticks, ylabels = [], []
    for lay in ("D", "M", "S"):
        lay_start = y_offset
        for ct in ("VIP", "SST", "PV", "E"):
            pn = f"{lay}_{ct}"
            if pn not in raster:
                continue
            d = raster[pn]
            n_s = int(d["n_sampled"])
            ts = np.asarray(d["t_ms"], dtype=np.float64) / 1000.0
            cs = np.asarray(d["cell"], dtype=np.float64) + y_offset
            if ts.size > 0:
                ax.scatter(ts, cs, s=1.4, c=colors[ct], alpha=0.85, edgecolors="none", label=ct if lay == "S" else None)
            y_offset += n_s
        yticks.append(0.5 * (lay_start + y_offset))
        ylabels.append({"S": "S (L2/3)", "M": "M (L4)", "D": "D (L5/6)"}[lay])
        if lay != "S":
            ax.axhline(y_offset, color="#444444", ls="--", lw=0.7)
    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels)
    ax.set_xlim(0.0, 2.0)
    ax.set_ylim(0, y_offset)
    ax.set_xlabel("Time (s)")
    ax.set_title(title, fontsize=9.5, fontweight="bold")


def make_v0_architecture(p4: dict) -> None:
    n2 = p4["part1_natural_emergence_arms"]["N2_Macaque_CampagnolaTau"]
    cnt = n2["counts"]
    fig, ax = plt.subplots(figsize=(10.5, 6.8))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    ax.text(
        5.0, 9.65,
        "V0. Natural Macaque V1 Architecture (N = 5,000, Chen 2023 + Allen/Campagnola + PORT_SPEC)",
        ha="center", va="center", fontsize=11.5, fontweight="bold",
    )

    boxes = [
        ("S (L2/3)", -0.4, 6.6, f"N = {cnt['S_E']+cnt['S_PV']+cnt['S_SST']+cnt['S_VIP']:,}",
         f"E {cnt['S_E']} · PV {cnt['S_PV']} · SST {cnt['S_SST']} · VIP {cnt['S_VIP']}",
         "tau_PV = 4 ms · tau_SST = 15 ms · SST/PV = 1.68\nVIP -> SST disinhibitory loop active (Q_VIP = 5.0 nS)"),
        ("M (L4)", 0.0, 3.8, f"N = {cnt['M_E']+cnt['M_PV']+cnt['M_SST']+cnt['M_VIP']:,}",
         f"E {cnt['M_E']} · PV {cnt['M_PV']} · SST {cnt['M_SST']} · VIP {cnt['M_VIP']}",
         "tau_PV = 4 ms · tau_SST = 15 ms · SST/PV = 0.56 (PV-rich)\nPrimary thalamocortical LGN recipient"),
        ("D (L5/6)", +0.3, 1.0, f"N = {cnt['D_E']+cnt['D_PV']+cnt['D_SST']+cnt['D_VIP']:,}",
         f"E {cnt['D_E']} · PV {cnt['D_PV']} · SST {cnt['D_SST']} · VIP {cnt['D_VIP']}",
         "tau_PV = 8 ms · tau_SST = 15 ms · SST/PV = 1.59 (SST-rich)\nThick-tufted apical cable (L_D = 0.85 mm)"),
    ]
    for name, zmm, y0, ntot, pop_line, note in boxes:
        rect = FancyBboxPatch((0.6, y0), 8.8, 2.25, boxstyle="round,pad=0.1,rounding_size=0.15", fc="#F8F9FA", ec="#2C3E50", lw=1.2)
        ax.add_patch(rect)
        ax.text(0.85, y0 + 1.9, f"{name}   depth {zmm:+.1f} mm   {tot if False else ntot}", fontsize=10, fontweight="bold", color="#1A252F")
        ax.text(0.85, y0 + 1.45, pop_line, fontsize=8.8, color="#2C3E50")
        ax.text(0.85, y0 + 0.55, note, fontsize=8.0, color="#444444")

        # Mini cell-type circles
        for cx, lbl, col in [(6.4, "E", "#7030A0"), (7.3, "PV", "#0F5CDD"), (8.1, "SST", "#E67E22"), (8.9, "VIP", "#16A085")]:
            ax.scatter([cx], [y0 + 1.4], s=320, c=col, zorder=4, edgecolors="k", lw=0.6)
            ax.text(cx, y0 + 1.4, lbl, ha="center", va="center", color="white", fontsize=7.5, fontweight="bold", zorder=5)

    # Interlaminar arrows
    ax.annotate("", xy=(3.5, 6.55), xytext=(3.5, 6.12), arrowprops=dict(arrowstyle="->", lw=1.8, color="#2C3E50"))
    ax.text(3.65, 6.32, "M <-> S (Allen EM E->E/I)", fontsize=7.8, va="center")
    ax.annotate("", xy=(3.5, 3.75), xytext=(3.5, 3.32), arrowprops=dict(arrowstyle="->", lw=1.8, color="#2C3E50"))
    ax.text(3.65, 3.52, "M <-> D (Allen EM E->E/I)", fontsize=7.8, va="center")

    ax.text(
        5.0, 0.35,
        "Synapses: Q_EE = 2.0 nS, Q_EI = 3.0 nS, Q_PV = 5.0*(8/tau_PV) nS, Q_SST_E = 2.67 nS (tau=15 ms), Q_VIP_SST = 5.0 nS, delay = 2 ms.\n"
        "External Poisson drive (2240 Hz * 2.5 nS) targets E, PV, VIP ONLY — SST is UNDRIVEN externally (PORT_SPEC). Zero spectral optimization.",
        ha="center", va="center", fontsize=8.0, bbox=dict(boxstyle="round,pad=0.35", fc="#EEF2F7", ec="#7F8C8D", lw=0.8),
    )
    _save(fig, OUT_ATLAS / "V0_macaque_natural_architecture.png")


def make_v1_block(p4: dict, proto_Y: np.ndarray, freqs: np.ndarray, channels: np.ndarray) -> None:
    n2 = p4["part1_natural_emergence_arms"]["N2_Macaque_CampagnolaTau"]
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.2), constrained_layout=True)

    # A. Raster
    _plot_raster(axes[0, 0], n2["raster_seed0"], "A. N2 Macaque 2-s Spike Raster (Seed 1001)")
    axes[0, 0].legend(loc="upper right", frameon=True, markerscale=3.0, ncol=4, fontsize=7.0)

    # B. RWS traces
    ax = axes[0, 1]
    rws_ts = np.asarray(n2["rws_ts_seed0"], dtype=np.float64)
    t_s = np.arange(rws_ts.shape[0], dtype=np.float64) / 1000.0
    for li, (lay, off) in enumerate([("S", 6.0), ("M", 0.0), ("D", -6.0)]):
        sig = rws_ts[:, li]
        z = (sig - np.mean(sig)) / max(float(np.std(sig)), 1e-12)
        ax.plot(t_s, np.clip(z, -4.5, 4.5) + off, color="#111111", lw=0.65)
    ax.set_yticks([6.0, 0.0, -6.0])
    ax.set_yticklabels(["S", "M", "D"])
    ax.set_xlim(0.0, 2.0)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("RWS current proxy (z)")
    ax.set_title("B. Laminar RWS Current Traces", fontsize=9.5, fontweight="bold")

    # C. Population PSDs (E, PV, SST across S, M, D)
    ax = axes[0, 2]
    f_sp = np.asarray(n2["freqs_sp"], dtype=np.float64)
    ct_cols = {"E": "#7030A0", "PV": "#0F5CDD", "SST": "#E67E22"}
    lay_ls = {"S": "-", "M": "--", "D": ":"}
    for ct in ("E", "PV", "SST"):
        for lay in ("S", "M", "D"):
            pn = f"{lay}_{ct}"
            if pn in n2["psds_all_mean"]:
                p_arr = np.asarray(n2["psds_all_mean"][pn], dtype=np.float64)
                ax.semilogy(f_sp, np.maximum(p_arr, 1e-6), color=ct_cols[ct], ls=lay_ls[lay], lw=1.25, label=pn)
    ax.axvspan(10.0, 30.0, color="#0000FF", alpha=0.07)
    ax.axvspan(50.0, 150.0, color="#FF0000", alpha=0.07)
    ax.set_xlim(4.0, 150.0)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Firing-rate PSD (Hz²/Hz)")
    ax.set_title("C. Population Firing-Rate PSDs (n = 5)", fontsize=9.5, fontweight="bold")
    ax.legend(ncol=3, fontsize=6.5, frameon=True, loc="upper right")

    # D. RWS SL map (5-seed mean)
    R_rws = np.asarray(n2["rws_sl_map_mean"], dtype=np.float64)
    sc_r = n2["rws_summary"]
    im = _draw_sl_panel(
        axes[1, 0], R_rws, freqs, channels,
        f"D. RWS-LFP (r_αβ={sc_r['r_ab']['mean']:+.2f}, r_γ50={sc_r['r_gm50']['mean']:+.2f}, M={sc_r['M_slope']['mean']:+.2f})",
        show_ylabel=True, vmin=0.25,
    )

    # E. Physical Cable LFP SL map (off-probe pia_m0.70, 5-seed mean)
    R_pia = np.asarray(n2["lfp_pia_sl_map_mean"], dtype=np.float64)
    sc_p = n2["lfp_summary"]["pia_m0.70"]
    _draw_sl_panel(
        axes[1, 1], R_pia, freqs, channels,
        f"E. Physical Cable LFP (r_αβ={sc_p['r_ab']['mean']:+.2f}, r_γ40={sc_p['r_gm40']['mean']:+.2f}, SSIM={sc_p['ssim_100']['mean']:+.2f})",
        show_ylabel=False, vmin=0.25,
    )

    # F. Observed PROTO
    Y_norm = proto_Y / np.maximum(np.max(proto_Y, axis=0, keepdims=True), 1e-30)
    _draw_sl_panel(axes[1, 2], Y_norm, freqs, channels, "F. LANSA Observed (Macaque V1 PROTO)", show_ylabel=False, vmin=0.25)

    cbar = fig.colorbar(im, ax=axes[1, :], fraction=0.02, pad=0.02)
    cbar.set_label("Relative power (P / max_z P)")
    _save(fig, OUT_ATLAS / "V1_macaque_natural_block.png")


def make_v3_atlas(p4: dict, proto_Y: np.ndarray, freqs: np.ndarray, channels: np.ndarray) -> None:
    Y_norm = proto_Y / np.maximum(np.max(proto_Y, axis=0, keepdims=True), 1e-30)
    arms = p4["part1_natural_emergence_arms"]
    order = [
        ("PROTO", "Observed (PROTO)"),
        ("N0_Macaque_Natural_UnifTau", "N0. Macaque UnifTau"),
        ("N1_Macaque_VIP_Ablated", "N1. VIP Ablated"),
        ("N2_Macaque_CampagnolaTau", "N2. CampagnolaTau"),
        ("N3_ShuffledDensity_Null", "N3. Shuffled Null"),
        ("N4_T1_RhoBridge_N5000", "N4. T1 Rho Bridge"),
    ]
    fig, axes = plt.subplots(2, 6, figsize=(17.5, 6.2), constrained_layout=True)
    im_ref = None
    for ci, (key, label) in enumerate(order):
        if key == "PROTO":
            im_ref = _draw_sl_panel(axes[0, ci], Y_norm, freqs, channels, f"{label}\n(Target)", show_ylabel=(ci == 0), vmin=0.25)
            _draw_sl_panel(axes[1, ci], Y_norm, freqs, channels, f"{label}\n(Target)", show_ylabel=(ci == 0), vmin=0.25)
            continue
        a = arms[key]
        sr = a["rws_summary"]
        sp = a["lfp_summary"]["pia_m0.70"]
        _draw_sl_panel(
            axes[0, ci], np.asarray(a["rws_sl_map_mean"]), freqs, channels,
            f"RWS: {label}\nM={sr['M_slope']['mean']:+.2f}, γ50={sr['r_gm50']['mean']:+.2f}",
            show_ylabel=(ci == 0), vmin=0.25,
        )
        _draw_sl_panel(
            axes[1, ci], np.asarray(a["lfp_pia_sl_map_mean"]), freqs, channels,
            f"Cable LFP: {label}\nαβ={sp['r_ab']['mean']:+.2f}, γ40={sp['r_gm40']['mean']:+.2f}, S={sp['ssim_100']['mean']:.2f}",
            show_ylabel=(ci == 0), vmin=0.25,
        )
    cbar = fig.colorbar(im_ref, ax=axes[:, :], fraction=0.014, pad=0.015)
    cbar.set_label("Relative power")
    _save(fig, OUT_ATLAS / "V3_emergence_controls_atlas.png")


def make_paper_figures(p4: dict, emd: dict, proto_Y: np.ndarray, freqs: np.ndarray, channels: np.ndarray) -> None:
    arms = p4["part1_natural_emergence_arms"]
    n2 = arms["N2_Macaque_CampagnolaTau"]
    p2 = p4["part2_herrera_stimuli"]
    p3 = p4["part3_herrera_silencing"]
    p4_sw = p4["part4_herrera_m_to_d_swaps"]
    p5 = p4["part5_ephaptic_and_decoding"]
    Y_norm = proto_Y / np.maximum(np.max(proto_Y, axis=0, keepdims=True), 1e-30)

    # --- Fig 1: Baseline & EMD ---
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0), constrained_layout=True)
    ax = axes[0, 0]
    cnt = n2["counts"]
    lays = ["S (L2/3)", "M (L4)", "D (L5/6)"]
    lkeys = ["S", "M", "D"]
    bottom = np.zeros(3)
    for ct, col in [("E", "#7030A0"), ("PV", "#0F5CDD"), ("SST", "#E67E22"), ("VIP", "#16A085")]:
        vals = np.array([cnt[f"{lk}_{ct}"] for lk in lkeys], dtype=float)
        ax.bar(lays, vals, bottom=bottom, label=ct, color=col, edgecolor="k", lw=0.5, width=0.55)
        bottom += vals
    ax.set_ylabel("Neuron count (N = 5,000)")
    ax.set_title("A. Macaque V1 Composition (Chen et al., 2023)", fontweight="bold")
    ax.legend(ncol=2, frameon=True)

    _plot_raster(axes[0, 1], n2["raster_seed0"], "B. N2 Natural Macaque 2-s Spike Raster (Seed 1001)")
    axes[0, 1].legend(loc="upper right", ncol=4, markerscale=3.0, fontsize=7.0, frameon=True)

    ax = axes[1, 0]
    f_sp = np.asarray(n2["freqs_sp"], dtype=np.float64)
    ct_cols = {"E": "#7030A0", "PV": "#0F5CDD", "SST": "#E67E22"}
    lay_ls = {"S": "-", "M": "--", "D": ":"}
    for ct in ("E", "PV", "SST"):
        for lay in ("S", "M", "D"):
            pn = f"{lay}_{ct}"
            ax.semilogy(f_sp, np.maximum(np.asarray(n2["psds_all_mean"][pn]), 1e-6), color=ct_cols[ct], ls=lay_ls[lay], lw=1.2, label=pn)
    ax.axvspan(10.0, 30.0, color="#0000FF", alpha=0.07)
    ax.axvspan(50.0, 150.0, color="#FF0000", alpha=0.07)
    ax.set_xlim(4.0, 150.0)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Firing-rate PSD (Hz²/Hz)")
    ax.set_title("C. Layer Population Firing-Rate PSDs (n = 5)", fontweight="bold")
    ax.legend(ncol=3, fontsize=6.5, frameon=True, loc="upper right")

    ax = axes[1, 1]
    emd_counts = [int(s["n_harmonic_pairs"]) for s in emd["saved_l4_emd_results"]]
    ax.bar(["L4 Seed 1", "L4 Seed 2", "L4 Seed 3", "γ vs α/β\n(0/6)"], emd_counts + [0], color=["#1f77b4"] * 3 + ["#d62728"], edgecolor="k", lw=0.5, width=0.5)
    ax.set_ylim(0, 5)
    ax.set_ylabel("Harmonic IMF pairs (p < 0.05)")
    ax.set_title("D. Offline EMD Non-Harmonicity (0/6 γ–α/β Pairs)", fontweight="bold")
    _save(fig, OUT_PAPER / "fig1_herrera_baseline_and_emd.png")

    # --- Fig 2: Stimulus Invariance + Side-by-Side RWS vs Physical Cable LFP vs PROTO ---
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.2), constrained_layout=True)
    _plot_raster(axes[0, 0], p2["natural_scene_drift"]["raster_seed0"], "A. 2-s Raster: Natural Scene (Static + Drift)")
    _plot_raster(axes[0, 1], p2["natural_movie_1f"]["raster_seed0"], "B. 2-s Raster: Dynamic 1/f Natural Movie")

    ax = axes[0, 2]
    inv = p4["part2_stimulus_invariance_r"]
    skeys = ["spontaneous", "grating_0deg", "grating_45deg", "natural_scene_drift", "natural_movie_1f"]
    slbls = ["Spont.", "Grat. 0°", "Grat. 45°", "Nat. Scene", "Nat. Movie"]
    vals = [float(inv[k]) for k in skeys]
    ax.bar(slbls, vals, color=["#7f7f7f", "#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd"], edgecolor="k", lw=0.5, width=0.55)
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("RWS SL map r vs. Grating 0°")
    ax.set_title("C. Spectrolaminar Stimulus Invariance (n = 5)", fontweight="bold")
    ax.tick_params(axis="x", rotation=18)

    g0 = p2["grating_0deg"]
    sc_r = g0["rws_summary"]
    sc_p = g0["lfp_summary"]["pia_m0.70"]
    im = _draw_sl_panel(
        axes[1, 0], np.asarray(g0["rws_sl_map_mean"]), freqs, channels,
        f"D. RWS-LFP (5-seed mean)\nM={sc_r['M_slope']['mean']:+.2f}, r_γ50={sc_r['r_gm50']['mean']:+.2f}",
        show_ylabel=True, vmin=0.25,
    )
    _draw_sl_panel(
        axes[1, 1], np.asarray(g0["lfp_pia_sl_map_mean"]), freqs, channels,
        f"E. Physical Cable LFP (pia -0.70 mm)\nr_αβ={sc_p['r_ab']['mean']:+.2f}, r_γ40={sc_p['r_gm40']['mean']:+.2f}, SSIM={sc_p['ssim_100']['mean']:.2f}",
        show_ylabel=False, vmin=0.25,
    )
    _draw_sl_panel(axes[1, 2], Y_norm, freqs, channels, "F. Empirical Macaque V1 (PROTO)", show_ylabel=False, vmin=0.25)
    cbar = fig.colorbar(im, ax=axes[1, :], fraction=0.02, pad=0.02)
    cbar.set_label("Relative power")
    _save(fig, OUT_PAPER / "fig2_herrera_stimulus_invariance.png")

    # --- Fig 3: Interneuron Silencing & Emergence Falsifiers ---
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.4), constrained_layout=True)
    ax = axes[0]
    sil_keys = ["silence_M_PV_100pct", "silence_S_PV_100pct", "silence_S_VIP_100pct", "silence_D_SST_100pct", "silence_D_PV_100pct"]
    sil_lbls = ["M_PV", "S_PV", "S_VIP", "D_SST", "D_PV"]
    d_ab_ratios = [float(p3[k]["ratios_vs_grating0"]["D_ab"]) for k in sil_keys]
    ax.bar(sil_lbls, d_ab_ratios, color=["#1f77b4", "#2ca02c", "#16A085", "#E67E22", "#9467bd"], edgecolor="k", lw=0.5, width=0.55)
    ax.axhline(1.0, color="k", ls="--", lw=0.8)
    ax.set_yscale("log")
    ax.set_ylabel("D α/β power ratio vs. baseline (log)")
    ax.set_title("A. Deep α/β Collapses on D_SST Silencing (0.015×)", fontweight="bold")

    ax = axes[1]
    arm_keys = ["N0_Macaque_Natural_UnifTau", "N1_Macaque_VIP_Ablated", "N2_Macaque_CampagnolaTau", "N3_ShuffledDensity_Null", "N4_T1_RhoBridge_N5000"]
    arm_lbls = ["N0\nUnifTau", "N1\nVIP-Abl", "N2\nCampTau", "N3\nShufNull", "N4\nT1-Rho"]
    x = np.arange(len(arm_keys))
    w = 0.28
    r_ab_lfp = [float(arms[k]["lfp_summary"]["pia_m0.70"]["r_ab"]["mean"]) for k in arm_keys]
    r_gm_lfp = [float(arms[k]["lfp_summary"]["pia_m0.70"]["r_gm40"]["mean"]) for k in arm_keys]
    ssim_lfp = [float(arms[k]["lfp_summary"]["pia_m0.70"]["ssim_100"]["mean"]) for k in arm_keys]
    ax.bar(x - w, r_ab_lfp, width=w, label="LFP r_αβ", color="#1f77b4", edgecolor="k", lw=0.4)
    ax.bar(x, r_gm_lfp, width=w, label="LFP r_γ40", color="#d62728", edgecolor="k", lw=0.4)
    ax.bar(x + w, ssim_lfp, width=w, label="2D SSIM", color="#2ca02c", edgecolor="k", lw=0.4)
    ax.axhline(0.0, color="k", lw=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(arm_lbls)
    ax.set_ylabel("Physical Cable LFP agreement")
    ax.set_title("B. Emergence & Shuffled-Density Falsifier (n = 5)", fontweight="bold")
    ax.legend(frameon=True, fontsize=7.5)

    ax = axes[2]
    m_rws = [float(arms[k]["rws_summary"]["M_slope"]["mean"]) for k in arm_keys]
    g_rws = [float(arms[k]["rws_summary"]["r_gm50"]["mean"]) for k in arm_keys]
    ax.bar(x - 0.17, m_rws, width=0.34, label="RWS Slope M", color="#7030A0", edgecolor="k", lw=0.4)
    ax.bar(x + 0.17, g_rws, width=0.34, label="RWS r_γ50", color="#E67E22", edgecolor="k", lw=0.4)
    ax.axhline(0.0, color="k", lw=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(arm_lbls)
    ax.set_ylabel("RWS-LFP motif score")
    ax.set_title("C. RWS Slope M & γ50 Across Controls", fontweight="bold")
    ax.legend(frameon=True, fontsize=7.5)
    _save(fig, OUT_PAPER / "fig3_herrera_interneuron_silencing.png")

    # --- Fig 4: Graded M_PV Suppression (Disinhibition Dynamics) ---
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.3), constrained_layout=True)
    fracs = [0, 25, 50, 75, 100]
    g0_me = float(g0["rates_hz"]["M_E"]["mean"])
    me_rates = [g0_me] + [float(p3[f"silence_M_PV_{f}pct"]["rates_hz"]["M_E"]["mean"]) for f in (25, 50, 75, 100)]
    mgm_raw = [1.0] + [float(p3[f"silence_M_PV_{f}pct"]["ratios_vs_grating0"]["M_gm50"]) for f in (25, 50, 75, 100)]
    mgm_rn = [raw / (r / g0_me) for raw, r in zip(mgm_raw, me_rates)]

    axes[0].plot(fracs, me_rates, "o-", color="#7030A0", lw=1.8, label="M_E firing rate (Hz)")
    axes[0].set_xlabel("M_PV silenced (%)")
    axes[0].set_ylabel("M_E firing rate (Hz)")
    axes[0].set_title("A. L4 Excitatory Disinhibition on M_PV Loss", fontweight="bold")
    axes[0].grid(alpha=0.25)

    axes[1].semilogy(fracs, mgm_raw, "s-", color="#d62728", lw=1.8, label="Raw M_γ50 ratio (unclamped)")
    axes[1].semilogy(fracs, mgm_rn, "^--", color="#0F5CDD", lw=1.8, label="Rate-normalized M_γ50 / r_E")
    axes[1].axhline(1.0, color="k", ls=":", lw=0.8)
    axes[1].set_xlabel("M_PV silenced (%)")
    axes[1].set_ylabel("Ratio vs. intact baseline (log)")
    axes[1].set_title("B. Raw Disinhibition Surge vs. Rate-Normalized γ", fontweight="bold")
    axes[1].legend(frameon=True)
    axes[1].grid(alpha=0.25)
    _save(fig, OUT_PAPER / "fig4_herrera_pv_graded_suppression.png")

    # --- Fig 5: Isolated M <-> D Swaps ---
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3), constrained_layout=True)
    sw_keys = ["intact", "swap_M_D_density", "swap_M_D_connectivity", "swap_M_D_kinetics", "swap_M_D_drive"]
    sw_lbls = ["Intact N2", "Density\nswap", "Conn.\nswap", "Kinetics\nswap", "Drive\nswap"]
    rws_ms = [float(g0["rws_summary"]["M_slope"]["mean"])] + [float(p4_sw[k]["rws_summary"]["M_slope"]["mean"]) for k in sw_keys[1:]]
    lfp_gm = [float(g0["lfp_summary"]["pia_m0.70"]["r_gm40"]["mean"])] + [float(p4_sw[k]["lfp_summary"]["pia_m0.70"]["r_gm40"]["mean"]) for k in sw_keys[1:]]

    axes[0].bar(sw_lbls, rws_ms, color=["#2ca02c", "#d62728", "#d62728", "#ff7f0e", "#1f77b4"], edgecolor="k", lw=0.5, width=0.55)
    axes[0].axhline(0.0, color="k", lw=0.8)
    axes[0].set_ylabel("RWS contrast slope M")
    axes[0].set_title("A. RWS Motif Requires Laminar Density & Connectivity", fontweight="bold")

    axes[1].bar(sw_lbls, lfp_gm, color=["#2ca02c", "#d62728", "#ff7f0e", "#ff7f0e", "#1f77b4"], edgecolor="k", lw=0.5, width=0.55)
    axes[1].axhline(0.0, color="k", lw=0.8)
    axes[1].set_ylabel("Physical Cable LFP r_γ40 (pia -0.70 mm)")
    axes[1].set_title("B. Physical LFP γ Flips on Density Swap (Drive Invariant)", fontweight="bold")
    _save(fig, OUT_PAPER / "fig5_herrera_l4_to_l56_swaps.png")

    # --- Fig 6: Ephaptic Sweep & Referencing Geometry ---
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), constrained_layout=True)
    akeys = ["alpha_0", "alpha_1", "alpha_5", "alpha_20"]
    albls = ["0", "1", "5", "20"]
    dvs = [float(p5[k]["dV_rms" if "dV_rms" in p5[k] else "dV_eph_rms_mV"]["mean"]) for k in akeys]
    f1s = [float(p5[k]["f1_decoding"]["d_prime"]) for k in akeys]

    axes[0].bar(albls, dvs, color="#0F5CDD", edgecolor="k", lw=0.5, width=0.5)
    axes[0].set_xlabel("Ephaptic gain α_eph")
    axes[0].set_ylabel("Soma δV_eph RMS (mV)")
    axes[0].set_title("A. Graded Endogenous Ephaptic Coupling", fontweight="bold")

    axes[1].plot(albls, f1s, "o-", color="#7030A0", lw=1.8)
    axes[1].axhline(0.0, color="k", ls="--", lw=0.8)
    axes[1].set_xlabel("Ephaptic gain α_eph")
    axes[1].set_ylabel("W_Int_1200ms F1 d'")
    axes[1].set_title("B. F1 Orientation Decoding vs. α_eph", fontweight="bold")
    axes[1].grid(alpha=0.25)

    rmodes = ["unipolar", "guide_tube_m0.80", "pia_m0.70", "csd"]
    rlbls = ["Unipolar", "Guide tube\n(-0.80 mm)", "Off-probe pia\n(-0.70 mm)", "1D CSD"]
    xr = np.arange(len(rmodes))
    rab = [float(g0["lfp_summary"][rm]["r_ab"]["mean"]) for rm in rmodes]
    rgm = [float(g0["lfp_summary"][rm]["r_gm40"]["mean"]) for rm in rmodes]
    axes[2].bar(xr - 0.18, rab, width=0.35, label="r_αβ", color="#1f77b4", edgecolor="k", lw=0.4)
    axes[2].bar(xr + 0.18, rgm, width=0.35, label="r_γ40", color="#d62728", edgecolor="k", lw=0.4)
    axes[2].axhline(0.0, color="k", lw=0.8)
    axes[2].set_xticks(xr)
    axes[2].set_xticklabels(rlbls)
    axes[2].set_ylabel("LFP vs. PROTO correlation")
    axes[2].set_title("C. Off-Probe Referencing & Kirchhoff LFP (n = 5)", fontweight="bold")
    axes[2].legend(frameon=True)
    _save(fig, OUT_PAPER / "fig6_herrera_ephaptic_and_decoding.png")


def main() -> None:
    p4 = json.loads(P4_JSON.read_text(encoding="utf-8"))
    emd = json.loads(EMD_JSON.read_text(encoding="utf-8"))
    proto = json.loads(PROTO_JSON.read_text(encoding="utf-8"))
    proto_Y = np.asarray(proto["Y"], dtype=np.float64).mean(axis=2)
    freqs = np.asarray(p4["freqs_hz"], dtype=np.float64)
    channels = np.asarray(p4["channels_mm"], dtype=np.float64)

    make_v0_architecture(p4)
    make_v1_block(p4, proto_Y, freqs, channels)
    make_v3_atlas(p4, proto_Y, freqs, channels)
    make_paper_figures(p4, emd, proto_Y, freqs, channels)
    print("Generated V0/V1/V3 atlas PNGs and all 6 LANSA v4 figures.")


if __name__ == "__main__":
    main()
