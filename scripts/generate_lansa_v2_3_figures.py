#!/usr/bin/env python3
"""Generate the six cortical-neuroscience figures for LANSA v2.3.

Reads only existing sealed JSON and NPZ artifacts (zero new simulations)
and produces print-sized (7.2 in wide, 300 dpi) PNG figures aligned with
Bastos et al. (2020) and Herrera et al. (2026) visual grammar.
"""
from __future__ import annotations

import json
import pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
from scipy.signal import welch

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "paper" / "_archive" / "jomission_lansa_v2_3" / "figures"

# Consistent cortical neuroscience palette
C_EXC = "#d62728"   # Excitatory
C_PV = "#1565c0"    # Parvalbumin (PV)
C_SST = "#2e7d32"   # Somatostatin (SST)
C_EMP = "#111111"   # Empirical macaque target
C_PROXY = "#ff9800" # Synaptic proxy
C_LFP = "#1565c0"   # Biophysical forward LFP
C_CSD = "#00acc1"   # 1D CSD
C_RED = "#e53935"   # Negative / null / exclusion

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8.0,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "legend.fontsize": 6.8,
    "axes.linewidth": 0.7,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "lines.linewidth": 1.4,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def load_json(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text())


def panel_label(ax, letter: str, x: float = -0.14, y: float = 1.06) -> None:
    ax.text(
        x, y, letter, transform=ax.transAxes,
        fontsize=10.5, fontweight="bold", va="bottom", ha="left", color="#000000",
    )


def add_layer_guides(ax, x_text: float | None = None, show_labels: bool = True) -> None:
    for y in [-0.20, 0.15]:
        ax.axhline(y, color="white", ls="--", lw=0.7, alpha=0.85)
    if show_labels and x_text is not None:
        ax.text(x_text, -0.40, "L2/3", color="white", fontsize=7, fontweight="bold", va="center")
        ax.text(x_text, -0.02, "L4", color="white", fontsize=7, fontweight="bold", va="center")
        ax.text(x_text, 0.28, "L5/6", color="white", fontsize=7, fontweight="bold", va="center")


def draw_column_schematic(
    ax,
    title: str,
    highlight: str = "none",
    somatic_ff: bool = False,
    dend_sst: bool = False,
    dend_fb: bool = False,
    apical_return: bool = False,
) -> None:
    """Compact anatomical cortical-column schematic (L2/3 top, L4 mid, L5/6 bottom)."""
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=8.0, fontweight="bold", pad=4)

    layers = [
        ("L2/3", 6.8, 2.7, "#eef5fc"),
        ("L4",   3.7, 2.7, "#f6f8fa"),
        ("L5/6", 0.6, 2.7, "#fdf3eb"),
    ]
    for name, y0, h, bg in layers:
        rect = FancyBboxPatch(
            (0.9, y0), 8.2, h, boxstyle="round,pad=0.12",
            facecolor=bg, edgecolor="#b0bec5", linewidth=0.7,
        )
        ax.add_patch(rect)
        ax.text(0.15, y0 + h / 2, name, fontsize=7.2, fontweight="bold", va="center", ha="left")

    # Population circles (Exc, PV, SST)
    y_centers = {"L2/3": 8.15, "L4": 5.05, "L5/6": 1.95}
    for lname, yc in y_centers.items():
        ax.add_patch(Circle((2.6, yc), 0.55, facecolor=C_EXC, edgecolor="white", lw=0.7))
        ax.add_patch(Circle((5.1, yc), 0.45, facecolor=C_PV, edgecolor="white", lw=0.7))
        sst_ec = "#000000" if (dend_sst and lname == "L2/3") else "white"
        sst_lw = 1.6 if (dend_sst and lname == "L2/3") else 0.7
        ax.add_patch(Circle((7.5, yc), 0.45, facecolor=C_SST, edgecolor=sst_ec, lw=sst_lw))
        if lname == "L2/3":
            ax.text(2.6, yc + 0.85, "Exc", fontsize=6.5, ha="center", color=C_EXC, fontweight="bold")
            ax.text(5.1, yc + 0.85, "PV", fontsize=6.5, ha="center", color=C_PV, fontweight="bold")
            ax.text(7.5, yc + 0.85, "SST", fontsize=6.5, ha="center", color=C_SST, fontweight="bold")

    # Pathway arrows
    if somatic_ff:
        ax.add_patch(FancyArrowPatch((2.6, 5.65), (2.6, 7.55), arrowstyle="-|>", mutation_scale=10, lw=2.0, color=C_EXC))
        ax.add_patch(FancyArrowPatch((2.6, 4.45), (2.6, 2.55), arrowstyle="-|>", mutation_scale=10, lw=2.0, color=C_EXC))
        ax.text(3.3, 6.6, "FF (soma)\n4.98x γ", fontsize=6.3, color=C_EXC, fontweight="bold")
    elif dend_sst:
        ax.add_patch(FancyArrowPatch((7.0, 8.15), (3.2, 8.15), arrowstyle="-|>", mutation_scale=9, lw=1.8, color=C_SST))
        ax.text(5.1, 6.25, "Dendritic SST\nbypassed at 80 Hz", fontsize=6.0, ha="center", va="center", color=C_SST, fontweight="bold")
    elif dend_fb:
        ax.add_patch(FancyArrowPatch((2.3, 7.55), (2.3, 5.65), arrowstyle="-|>", mutation_scale=9, lw=1.7, color="#6a1b9a"))
        ax.add_patch(FancyArrowPatch((2.3, 2.55), (2.3, 4.45), arrowstyle="-|>", mutation_scale=9, lw=1.7, color="#6a1b9a"))
        ax.text(5.8, 6.25, "FB (dend)\n−α/β, no flip", fontsize=6.0, ha="center", va="center", color="#6a1b9a", fontweight="bold")
    elif highlight == "2comp":
        ax.plot([2.6, 2.6], [1.95, 8.15], color="#37474f", lw=1.4, ls=":")
        ax.text(5.8, 6.25, "2-comp AdEx\n0/64 pass", fontsize=6.0, ha="center", va="center", color="#37474f", fontweight="bold")
    elif apical_return:
        ax.add_patch(FancyArrowPatch((2.6, 2.55), (2.6, 8.15), arrowstyle="-|>", mutation_scale=10, lw=2.0, color=C_LFP))
        ax.text(5.7, 5.05, "Extended apical\nreturn (L_ap ≈ 0.3 mm)", fontsize=6.3, ha="center", color=C_LFP, fontweight="bold")


# ---------------------------------------------------------------------------
# Figure 1: Phenomenon, Cortical Microcircuit, and Macaque Anatomy
# ---------------------------------------------------------------------------
def make_fig1() -> None:
    ep = load_json("results/lansa_nulls/forward_lfp_route_a/evidence_packet_data.json")
    chen = load_json("results/anatomy/chen2023_summary.json")

    depths = np.asarray(ep["depths"], dtype=float)
    freqs = np.asarray(ep["freqs_hz"], dtype=float)
    mask = (freqs >= 4) & (freqs <= 100)
    f_sub = freqs[mask]
    proto_map = np.asarray(ep["proto"]["mean_map_21x150"], dtype=float)[:, mask]
    ab_prof = np.asarray(ep["proto"]["ab_profile"], dtype=float)
    gm_prof = np.asarray(ep["proto"]["gm_profile"], dtype=float)

    fig = plt.figure(figsize=(7.2, 5.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05], width_ratios=[1.25, 1.0], hspace=0.42, wspace=0.35)

    # A: Empirical macaque SL map
    axA = fig.add_subplot(gs[0, 0])
    im = axA.pcolormesh(f_sub, depths, proto_map, shading="auto", cmap="viridis", vmin=0.45, vmax=0.95)
    axA.invert_yaxis()
    add_layer_guides(axA, x_text=6.0, show_labels=True)
    axA.axvspan(10, 30, color="white", alpha=0.08)
    axA.axvspan(40, 100, color="white", alpha=0.05)
    axA.text(20, -0.54, "α/β\n10–30 Hz", color="white", fontsize=6.5, ha="center", va="top")
    axA.text(70, -0.54, "γ\n40–100 Hz", color="white", fontsize=6.5, ha="center", va="top")
    axA.set_xlabel("Frequency (Hz)")
    axA.set_ylabel("Depth rel. L4 (mm)")
    axA.set_title("Experimental macaque SL map")
    cb = fig.colorbar(im, ax=axA, fraction=0.046, pad=0.03)
    cb.set_label("Rel. power", fontsize=7.0)
    panel_label(axA, "A")

    # B: Depth profiles of alpha/beta and gamma
    axB = fig.add_subplot(gs[0, 1])
    axB.plot(gm_prof, depths, color=C_EXC, lw=1.6, label="γ (40–100 Hz)")
    axB.plot(ab_prof, depths, color=C_PV, lw=1.6, label="α/β (10–30 Hz)")
    axB.invert_yaxis()
    axB.axhline(-0.20, color="#90a4ae", ls="--", lw=0.7)
    axB.axhline(0.15, color="#90a4ae", ls="--", lw=0.7)
    axB.set_xlabel("Normalized power")
    axB.set_ylabel("Depth rel. L4 (mm)")
    axB.set_title("Laminar band peaks")
    axB.legend(frameon=False, loc="lower left")
    panel_label(axB, "B")

    # C: Cortical column & two-compartment biophysical neuron schematic
    axC = fig.add_subplot(gs[1, 0])
    axC.set_xlim(0, 10)
    axC.set_ylim(0, 10)
    axC.axis("off")
    axC.set_title("Laminar cortical microcircuit (N = 14,251)", fontsize=8.3, fontweight="bold", pad=6)
    for lname, y0, h, col in [("L2/3 (S)", 6.5, 2.7, "#eef5fc"), ("L4 (M)", 3.5, 2.7, "#f6f8fa"), ("L5/6 (D)", 0.5, 2.7, "#fdf3eb")]:
        axC.add_patch(FancyBboxPatch((0.2, y0), 6.1, h, boxstyle="round,pad=0.1", facecolor=col, edgecolor="#b0bec5", lw=0.7))
        axC.text(0.4, y0 + h - 0.45, lname, fontsize=7.0, fontweight="bold", color="#263238")
    for yc in [7.7, 4.7, 1.7]:
        axC.add_patch(Circle((1.7, yc), 0.48, facecolor=C_EXC, edgecolor="white", lw=0.7))
        axC.add_patch(Circle((3.4, yc), 0.40, facecolor=C_PV, edgecolor="white", lw=0.7))
        axC.add_patch(Circle((5.1, yc), 0.40, facecolor=C_SST, edgecolor="white", lw=0.7))
    axC.text(1.7, 9.45, "Exc", fontsize=7.0, color=C_EXC, fontweight="bold", ha="center")
    axC.text(3.4, 9.45, "PV", fontsize=7.0, color=C_PV, fontweight="bold", ha="center")
    axC.text(5.1, 9.45, "SST", fontsize=7.0, color=C_SST, fontweight="bold", ha="center")
    # FF and FB arrows
    axC.add_patch(FancyArrowPatch((1.7, 5.25), (1.7, 7.15), arrowstyle="-|>", mutation_scale=9, lw=1.4, color=C_EXC))
    axC.add_patch(FancyArrowPatch((1.7, 4.15), (1.7, 2.25), arrowstyle="-|>", mutation_scale=9, lw=1.4, color=C_EXC))
    axC.add_patch(FancyArrowPatch((2.15, 7.25), (2.15, 5.25), arrowstyle="-|>", mutation_scale=8, lw=1.1, ls="--", color="#546e7a"))
    axC.text(2.35, 6.2, "FF / FB", fontsize=6.4, color="#37474f")

    # Right inset: 2-compartment Kirchhoff unit
    axC.add_patch(FancyBboxPatch((6.7, 1.0), 3.1, 8.0, boxstyle="round,pad=0.12", facecolor="#fafafa", edgecolor="#90a4ae", lw=0.7))
    axC.text(8.25, 8.5, "2-Comp Neuron", fontsize=7.0, fontweight="bold", ha="center")
    axC.add_patch(FancyBboxPatch((7.3, 6.2), 1.9, 1.3, boxstyle="round,pad=0.08", facecolor="#e3f2fd", edgecolor=C_LFP, lw=0.9))
    axC.text(8.25, 6.85, "Dendrite $V_d$\n$C_d, I_{m,d}$", fontsize=6.3, ha="center", va="center")
    axC.plot([8.25, 8.25], [4.5, 6.15], color="#37474f", lw=1.5)
    axC.text(8.45, 5.3, "$g_c, I_{\\mathrm{ax}}$", fontsize=6.3, va="center")
    axC.add_patch(FancyBboxPatch((7.3, 3.1), 1.9, 1.3, boxstyle="round,pad=0.08", facecolor="#ffebee", edgecolor=C_EXC, lw=0.9))
    axC.text(8.25, 3.75, "Soma $V_s$\n$C_s, I_{m,s}$", fontsize=6.3, ha="center", va="center")
    axC.text(8.25, 1.85, "Kirchhoff:\n$I_{m,s}+I_{m,d}=0$", fontsize=6.4, ha="center", va="center", fontweight="bold", color="#263238")
    panel_label(axC, "C", x=-0.04, y=1.08)

    # D: Macaque Chen 2023 laminar SST/PV audit vs prescribed ramp
    axD = fig.add_subplot(gs[1, 1])
    y_pos = np.array([0, 1, 2])
    v1_laminar = [1.688, 0.558, 1.584]
    v4_laminar = [1.498, 0.815, 1.227]
    prescribed = [0.25, 1.00, 2.00]
    axD.plot(prescribed, y_pos, "o--", color="#616161", label="Prescribed ramp")
    axD.plot(v1_laminar, y_pos, "s-", color=C_PV, label="Macaque V1 (n=1)")
    axD.plot(v4_laminar, y_pos, "^-", color=C_SST, label="Macaque V4 (n=1)")
    axD.invert_yaxis()
    axD.set_yticks(y_pos)
    axD.set_yticklabels(["L2/3 (S)", "L4 (M)", "L5/6 (D)"])
    axD.set_xlabel("SST / PV ratio")
    axD.set_title("Macaque laminar composition audit")
    axD.set_xlim(0, 2.35)
    axD.legend(frameon=False, loc="center right", bbox_to_anchor=(1.02, 0.52), fontsize=6.4)
    panel_label(axD, "D")

    fig.savefig(OUT_DIR / "fig1_phenomenon_and_circuit.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: Laminar Spiking, Cell-Type Spectra, and Extracellular Potentials
# ---------------------------------------------------------------------------
def make_fig2() -> None:
    z = np.load(ROOT / "results/laminar_e2/t8_ref_n4000_s1_T8.npz", allow_pickle=True)
    counts = z["counts"]  # (80000, 9), dt = 0.1 ms, T = 8 s
    lfp = z["lfp_pA"]     # (80000, 3)

    # Top: A (raster 2.0-3.0 s) and B (laminar traces 2.0-2.5 s)
    # Bottom: C (3x4 grid of Welch spectra: L2/3, L4, L5/6 x Exc, PV, SST, Total)
    fig = plt.figure(figsize=(7.2, 6.8))
    gs_top = fig.add_gridspec(1, 2, top=0.95, bottom=0.63, left=0.09, right=0.98, width_ratios=[1.4, 1.0], wspace=0.28)
    gs_bot = fig.add_gridspec(3, 4, top=0.52, bottom=0.07, left=0.09, right=0.98, hspace=0.42, wspace=0.32)

    axA = fig.add_subplot(gs_top[0, 0])
    keys_order = [
        ("S_E", C_EXC, 200), ("S_PV", C_PV, 60), ("S_SOM", C_SST, 40),
        ("M_E", C_EXC, 200), ("M_PV", C_PV, 60), ("M_SOM", C_SST, 40),
        ("D_E", C_EXC, 200), ("D_PV", C_PV, 60), ("D_SOM", C_SST, 40),
    ]
    y_cursor = 0
    layer_bounds = []
    for idx, (k, col, max_cells) in enumerate(keys_order):
        t_ms = z[f"{k}_t"] * 0.1
        c_id = z[f"{k}_c"]
        m = (t_ms >= 2000.0) & (t_ms <= 3000.0) & (c_id < max_cells)
        axA.scatter((t_ms[m] - 2000.0), y_cursor + c_id[m], s=0.8, c=col, alpha=0.8, linewidths=0)
        y_cursor += max_cells + 12
        if idx in (2, 5):
            layer_bounds.append(y_cursor - 6)
    for yb in layer_bounds:
        axA.axhline(yb, color="#455a64", lw=0.7, ls="--")
    axA.invert_yaxis()
    axA.set_xlim(0, 1000)
    axA.set_ylim(y_cursor, -5)
    axA.set_yticks([150, 480, 810])
    axA.set_yticklabels(["L2/3", "L4", "L5/6"])
    axA.set_xlabel("Time (ms)")
    axA.set_title("Laminar spike raster (1 s window)")
    panel_label(axA, "A", x=-0.13, y=1.06)

    axB = fig.add_subplot(gs_top[0, 1])
    t_trace = np.arange(20000, 25000) * 0.1 - 2000.0
    for li, (lname, col, offset) in enumerate([("L2/3", C_EXC, 4.0), ("L4", C_PV, 0.0), ("L5/6", C_SST, -4.0)]):
        sig = lfp[20000:25000, li].astype(float)
        sig_z = (sig - sig.mean()) / (sig.std() + 1e-12)
        axB.plot(t_trace, sig_z + offset, color=col, lw=0.8)
    axB.set_yticks([4.0, 0.0, -4.0])
    axB.set_yticklabels(["L2/3", "L4", "L5/6"])
    axB.set_xlim(0, 500)
    axB.set_xlabel("Time (ms)")
    axB.set_title("Normalized synaptic/LFP traces")
    panel_label(axB, "B", x=-0.18, y=1.06)

    # C: 3x4 Welch spectra (2 ms bins after 1 s transient -> 3500 bins at 500 Hz)
    c_bin = counts[10000:].reshape(-1, 20, 9).sum(axis=1) / 0.002  # spikes/s
    layer_cols = [
        ("L2/3", [0, 1, 2]),
        ("L4",   [3, 4, 5]),
        ("L5/6", [6, 7, 8]),
    ]
    col_titles = ["Exc", "PV", "SST", "Layer Total"]
    col_colors = [C_EXC, C_PV, C_SST, "#263238"]
    for ri, (lname, idxs) in enumerate(layer_cols):
        for ci in range(4):
            ax = fig.add_subplot(gs_bot[ri, ci])
            sig = c_bin[:, idxs[ci]] if ci < 3 else c_bin[:, idxs].sum(axis=1)
            f_w, p_w = welch(sig, fs=500.0, nperseg=500, scaling="spectrum")
            m = (f_w >= 4) & (f_w <= 100)
            ax.plot(f_w[m], p_w[m], color=col_colors[ci], lw=1.1)
            ax.fill_between(f_w[m], 0, p_w[m], color=col_colors[ci], alpha=0.14)
            ax.set_xlim(4, 100)
            ax.set_ylim(bottom=0)
            ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
            ax.yaxis.get_offset_text().set_fontsize(6.0)
            if ri == 0:
                ax.set_title(col_titles[ci], fontsize=8.0, fontweight="bold", color=col_colors[ci])
            if ci == 0:
                ax.set_ylabel(f"{lname}\n[(spks/s)²]", fontsize=7.0)
            if ri == 2:
                ax.set_xlabel("Freq (Hz)", fontsize=7.0)
            else:
                ax.set_xticklabels([])
            if ri == 0 and ci == 0:
                panel_label(ax, "C", x=-0.35, y=1.18)

    fig.savefig(OUT_DIR / "fig2_spiking_spectra_and_lfp.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3: Biophysical Field Closure Falsifies Synaptic Proxies
# ---------------------------------------------------------------------------
def make_fig3() -> None:
    ep = load_json("results/lansa_nulls/forward_lfp_route_a/evidence_packet_data.json")
    n0c = load_json("results/lansa_nulls/node0c_factorial/summary.json")

    depths = np.asarray(ep["depths"], dtype=float)
    freqs = np.asarray(ep["freqs_hz"], dtype=float)
    mask = (freqs >= 4) & (freqs <= 100)
    f_sub = freqs[mask]

    emp_map = np.asarray(ep["proto"]["mean_map_21x150"], dtype=float)[:, mask]
    proxy_map = np.asarray(ep["profiles"]["Stage2:Ref"]["Lminus_s015"]["mean_map_21x150"], dtype=float)[:, mask]
    lfp_map = np.asarray(ep["profiles"]["Stage2:Ref"]["RouteA_canonical"]["mean_map_21x150"], dtype=float)[:, mask]

    fig = plt.figure(figsize=(7.2, 5.6))
    gs_top = fig.add_gridspec(1, 3, top=0.93, bottom=0.56, left=0.09, right=0.91, wspace=0.18)
    gs_bot = fig.add_gridspec(1, 2, top=0.43, bottom=0.09, left=0.09, right=0.97, width_ratios=[1.0, 1.35], wspace=0.52)

    maps = [
        ("A", "Experimental macaque", emp_map, "Target SL motif"),
        ("B", "Synaptic proxy (point neurons)", proxy_map, "r_αβ = 0.860, r_γ = 0.365"),
        ("C", "Conservation-closed LFP", lfp_map, "Direct r_αβ = 0.143 (replay −0.666)"),
    ]
    for ci, (let, title, mdata, sub) in enumerate(maps):
        ax = fig.add_subplot(gs_top[0, ci])
        im = ax.pcolormesh(f_sub, depths, mdata, shading="auto", cmap="viridis", vmin=0.0, vmax=1.0)
        ax.invert_yaxis()
        add_layer_guides(ax, x_text=6.0, show_labels=(ci == 0))
        ax.set_title(f"{title}\n({sub})", fontsize=7.4)
        ax.set_xlabel("Frequency (Hz)")
        if ci == 0:
            ax.set_ylabel("Depth rel. L4 (mm)")
        else:
            ax.set_yticklabels([])
        panel_label(ax, let, x=-0.10, y=1.08)
    cax = fig.add_axes([0.925, 0.56, 0.015, 0.37])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Rel. power", fontsize=7.0)

    # D: Alpha-beta depth profiles comparison
    axD = fig.add_subplot(gs_bot[0, 0])
    axD.plot(ep["proto"]["ab_profile"], depths, color=C_EMP, lw=1.7, label="Experimental α/β")
    axD.plot(ep["profiles"]["Stage2:Ref"]["Lminus_s015"]["ab_profile"]["mean"], depths, color=C_PROXY, lw=1.5, ls="--", label="Synaptic proxy α/β")
    axD.plot(ep["profiles"]["Stage2:Ref"]["RouteA_canonical"]["ab_profile"]["mean"], depths, color=C_LFP, lw=1.6, label="Forward LFP α/β")
    axD.invert_yaxis()
    axD.axhline(-0.20, color="#b0bec5", ls=":", lw=0.7)
    axD.axhline(0.15, color="#b0bec5", ls=":", lw=0.7)
    axD.set_xlabel("Normalized α/β power")
    axD.set_ylabel("Depth rel. L4 (mm)")
    axD.set_title("α/β depth profile collapse")
    axD.legend(frameon=False, loc="upper right", fontsize=6.4)
    panel_label(axD, "D", x=-0.18, y=1.07)

    # E: ANOVA eta^2 & reference-electrode dominance
    axE = fig.add_subplot(gs_bot[0, 1])
    factors = ["Electrode ref. (R)", "Synaptic kinetics (K)", "Inhib. targeting (T)", "Axial coupling (G)", "Morphology (M)"]
    etas = [0.6485, 0.0990, 0.0608, 0.0153, 0.0061]
    y_f = np.arange(len(factors))
    colors = [C_RED, C_LFP, "#607d8b", "#90a4ae", "#b0bec5"]
    bars = axE.barh(y_f, etas, color=colors, height=0.6)
    axE.invert_yaxis()
    axE.set_yticks(y_f)
    axE.set_yticklabels(factors, fontsize=7.2)
    axE.set_xlabel("Fraction of r_αβ variance explained (η²)")
    axE.set_xlim(0, 0.85)
    axE.set_title("324-config dendritic factorial: 0/324 joint pass")
    for b, v in zip(bars, etas):
        axE.text(v + 0.015, b.get_y() + b.get_height() / 2, f"{v:.4f}", va="center", fontsize=6.8)
    max_ref = n0c["central_falsifier"]["admissible_dendritic_324"]["max_r_ab_by_reference"]
    axE.text(
        0.34, 0.22,
        f"Max r_αβ by reference:\n• Unipolar ∞: {max_ref['unipolar_inf']:.3f}\n• 200 μm guide: {max_ref['ref_guide_tube_200um']:.3f}\n• 0 μm pia: {max_ref['ref_pia_0um']:.3f}",
        transform=axE.transAxes, fontsize=6.6,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#f5f5f5", edgecolor="#cfd8dc"),
    )
    panel_label(axE, "E", x=-0.14, y=1.07)

    fig.savefig(OUT_DIR / "fig3_proxy_vs_biophysical_lfp.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 4: Circuit Perturbations (Herrera Figs. 3-4 Grammar)
# ---------------------------------------------------------------------------
def make_fig4() -> None:
    s1 = load_json("results/lansa_nulls/cl1_tier3_stage1/stage1_summary.json")
    s2b = load_json("results/lansa_nulls/cl1_tier3_stage2b/stage2b_summary.json")
    sr = load_json("results/lansa_nulls/cl1_tier3_stage2b_residuals/stage2b_residuals_summary.json")

    fig = plt.figure(figsize=(7.2, 6.4))
    gs = fig.add_gridspec(2, 4, width_ratios=[0.78, 1.25, 0.78, 1.25], hspace=0.44, wspace=0.38)

    # A: 2-comp coupling & SST targeting shift
    axA_sch = fig.add_subplot(gs[0, 0])
    draw_column_schematic(axA_sch, "", highlight="2comp")
    panel_label(axA_sch, "A", x=-0.10, y=1.08)

    axA = fig.add_subplot(gs[0, 1])
    vals_a = [-0.605, -0.046]
    bars_a = axA.bar([0, 1], vals_a, color=["#78909c", C_LFP], width=0.52)
    axA.axhline(0, color="#263238", lw=0.7)
    axA.axhline(0.60, color=C_RED, ls="--", lw=0.8, label="Pass ≥ 0.60")
    axA.set_xticks([0, 1])
    axA.set_xticklabels(["Dendritic\nSST", "Somatic\nSST"])
    axA.set_ylim(-0.75, 0.75)
    axA.set_ylabel("200 μm LFP r_αβ")
    axA.set_title("2-comp recovery: 0/64 pass", fontsize=8.0)
    for b, v in zip(bars_a, vals_a):
        axA.text(b.get_x() + b.get_width() / 2, v - 0.08, f"{v:.3f}", ha="center", va="top", fontsize=6.8)
    axA.text(0.5, 0.12, "Δ = +0.552\n(non-separable)", ha="center", fontsize=6.5, color="#37474f")

    # B: Somatic FF routing (L4 -> L2/3, L5/6)
    axB_sch = fig.add_subplot(gs[0, 2])
    draw_column_schematic(axB_sch, "", somatic_ff=True)
    panel_label(axB_sch, "B", x=-0.10, y=1.08)

    axB = fig.add_subplot(gs[0, 3])
    g0 = np.asarray(s1["per_seed_paired_arrays"]["A0_abs_G_MS_gm"], dtype=float)
    g1 = np.asarray(s1["per_seed_paired_arrays"]["A1_abs_G_MS_gm"], dtype=float)
    for x0, x1 in zip(g0, g1):
        axB.plot([0, 1], [x0, x1], "o-", color="#90a4ae", ms=3.5, lw=0.9)
    axB.plot([0, 1], [g0.mean(), g1.mean()], "s-", color=C_EXC, ms=5.5, lw=2.0, label="Mean (n=8 seeds)")
    axB.set_xticks([0, 1])
    axB.set_xticklabels(["Dendritic\nFF", "Somatic\nFF"])
    axB.set_xlim(-0.3, 1.3)
    axB.set_ylim(0, 0.42)
    axB.set_ylabel("|G_{M→S}|_γ (a.u.)")
    axB.set_title("Somatic FF: 4.98× γ (p=0.0156)", fontsize=8.0)
    axB.text(0.5, 0.35, f"{g0.mean():.4f} → {g1.mean():.4f}", ha="center", fontsize=6.7, color=C_EXC, fontweight="bold")

    # C: Dendritic SST capacitive bypass
    axC_sch = fig.add_subplot(gs[1, 0])
    draw_column_schematic(axC_sch, "", dend_sst=True)
    panel_label(axC_sch, "C", x=-0.10, y=1.08)

    axC = fig.add_subplot(gs[1, 1])
    f_sh = np.linspace(5, 100, 200)
    omega = 2 * np.pi * f_sh
    g_eff0, c_d_nF, dg_sst = 10.0, 0.100, 12.822  # 100 pF = 0.1 nF -> w*Cd in nS
    y0_mag = np.sqrt(g_eff0**2 + (omega * c_d_nF)**2)
    y1_mag = np.sqrt((g_eff0 + dg_sst)**2 + (omega * c_d_nF)**2)
    shunt_pct = 100.0 * (1.0 - y0_mag / y1_mag)
    axC.plot(f_sh, shunt_pct, color=C_SST, lw=1.7)
    axC.plot([20, 80], [38.36, 7.16], "o", color=C_SST, ms=5)
    axC.annotate("20 Hz: 38.4%\n(5.36× stronger)", xy=(20, 38.36), xytext=(28, 42),
                 arrowprops=dict(arrowstyle="->", lw=0.7), fontsize=6.4, color=C_SST, fontweight="bold")
    axC.annotate("80 Hz: 7.2%\n(p_Holm = 1.0)", xy=(80, 7.16), xytext=(48, 17),
                 arrowprops=dict(arrowstyle="->", lw=0.7), fontsize=6.4, color="#37474f")
    axC.set_xlim(5, 100)
    axC.set_ylim(0, 56)
    axC.set_xlabel("Frequency (Hz)")
    axC.set_ylabel("Dendritic shunting (%)")
    axC.set_title("Capacitive bypass of SST", fontsize=8.0)

    # D: Dendritic FB attenuation & LFP laminar share
    axD_sch = fig.add_subplot(gs[1, 2])
    draw_column_schematic(axD_sch, "", dend_fb=True)
    panel_label(axD_sch, "D", x=-0.10, y=1.08)

    axD = fig.add_subplot(gs[1, 3])
    dps = sr["part_b_lfp_12ch_ab_decomposition"]["ref_guide_tube_200um"]["A0_B0_C0"]["diag_power_share"]
    shares = [dps["S"] * 100.0, dps["M"] * 100.0, dps["D"] * 100.0]
    bars_d = axD.bar([0, 1, 2], shares, color=[C_EXC, "#607d8b", C_LFP], width=0.55)
    axD.set_xticks([0, 1, 2])
    axD.set_xticklabels(["L2/3 (S)", "L4 (M)", "L5/6 (D)"])
    axD.set_ylim(0, 100)
    axD.set_ylabel("200 μm LFP α/β share (%)")
    axD.set_title("Superficial LFP dominance", fontsize=8.0)
    for b, v in zip(bars_d, shares):
        axD.text(b.get_x() + b.get_width() / 2, v + 2.5, f"{v:.1f}%", ha="center", fontsize=6.7)
    axD.text(0.42, 0.72, "Dend FB ΔG = −0.216\n(p=0.0234, cos=+0.303)", transform=axD.transAxes,
             fontsize=6.2, bbox=dict(boxstyle="round,pad=0.25", facecolor="#f5f5f5", edgecolor="#cfd8dc"))

    fig.savefig(OUT_DIR / "fig4_circuit_perturbations.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 5: Apical Dipole Geometry and Cross-Area Macaque Heterogeneity
# ---------------------------------------------------------------------------
def make_fig5() -> None:
    ep = load_json("results/lansa_nulls/forward_lfp_route_a/evidence_packet_data.json")
    hb = load_json("results/anatomy/lansa_hierarchy_and_t4_bounds.json")
    het = load_json("results/anatomy/lansa_heterogeneity_and_coherence.json")

    depths = np.asarray(ep["depths"], dtype=float)
    ab_proto = np.asarray(ep["proto"]["ab_profile"], dtype=float)

    fig = plt.figure(figsize=(7.2, 4.9))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.1, 1.0, 1.25], wspace=0.36)

    # A: 12-target KKT non-negative cone ceiling vs unconstrained signed
    axA = fig.add_subplot(gs[0, 0])
    per_t = hb["hierarchy_cone_audit"]["per_area"]
    labels = sorted(per_t.keys(), key=lambda k: (0 if k == "PROTO" else 1, k))
    kkt_vals = [per_t[k]["global_max_r_ab_kkt"] for k in labels]
    sig_vals = [per_t[k]["global_max_r_ab_signed"] for k in labels]
    y_t = np.arange(len(labels))
    axA.barh(y_t - 0.17, kkt_vals, height=0.32, color=C_RED, label="Non-neg. KKT")
    axA.barh(y_t + 0.17, sig_vals, height=0.32, color="#90a4ae", label="Unconstrained signed")
    axA.axvline(0.60, color="#111111", ls="--", lw=0.8)
    axA.invert_yaxis()
    axA.set_yticks(y_t)
    axA.set_yticklabels(labels, fontsize=6.6)
    axA.set_xlim(0, 1.05)
    axA.set_xlabel("Max α/β correlation (r_αβ)")
    axA.set_title("Non-neg. reweighting ceiling\n(0/12 pass 0.60)", fontsize=8.0)
    axA.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.48, -0.14), ncol=2, fontsize=6.2)
    panel_label(axA, "A", x=-0.22, y=1.06)

    # B: Kirchhoff-exact distributed apical-return profiles
    axB = fig.add_subplot(gs[0, 1])
    z_snk, r0 = 0.30, 0.10
    def phi_dist(z, L_ap):
        if L_ap == 0.0:  # 2-point symmetric dipole at z_snk - 0.30 and z_snk
            return -1.0 / np.sqrt((z - z_snk)**2 + r0**2) + 1.0 / np.sqrt((z - (z_snk - 0.30))**2 + r0**2)
        return -1.0 / np.sqrt((z - z_snk)**2 + r0**2) + (1.0 / L_ap) * (
            np.arcsinh((z_snk - z) / r0) - np.arcsinh((z_snk - L_ap - z) / r0)
        )
    axB.plot(ab_proto, depths, color=C_EMP, lw=1.7, label="Experimental PROTO")
    for L_ap, col, ls, lbl in [
        (0.0, "#78909c", ":", "2-pt symmetric"),
        (0.20, "#ffb300", "--", "L_ap = 0.20 mm"),
        (0.30, C_LFP, "-", "L_ap = 0.30 mm"),
        (1.00, C_SST, "-.", "L_ap = 1.00 mm"),
    ]:
        p = phi_dist(depths, L_ap)**2
        p /= p.max()
        axB.plot(p, depths, color=col, ls=ls, lw=1.3, label=lbl)
    axB.invert_yaxis()
    axB.set_xlabel("Normalized α/β power")
    axB.set_ylabel("Depth rel. L4 (mm)")
    axB.set_title("Distributed apical return")
    axB.legend(frameon=False, loc="upper left", fontsize=5.9)
    panel_label(axB, "B", x=-0.18, y=1.06)

    # C: Cross-area physiological coherence attainability
    axC = fig.add_subplot(gs[0, 2])
    per_area = het["coherence_attainability_gamma_0p20"]["per_area"]
    areas_ord = sorted(per_area.keys(), key=lambda a: (9.9 if per_area[a]["xi_req_abs"] is None else per_area[a]["xi_req_abs"]))
    xi_vals = [1.08 if per_area[a]["xi_req_abs"] is None else per_area[a]["xi_req_abs"] for a in areas_ord]
    tier_colors = []
    for a in areas_ord:
        v = per_area[a]["xi_req_abs"]
        if v is None:
            tier_colors.append(C_RED)
        elif v == 0.0:
            tier_colors.append(C_SST)
        elif v <= 0.40:
            tier_colors.append(C_LFP)
        else:
            tier_colors.append(C_PROXY)
    y_a = np.arange(len(areas_ord))
    axC.barh(y_a, xi_vals, color=tier_colors, height=0.62)
    axC.axvline(0.40, color="#111111", ls="--", lw=0.8)
    axC.text(0.43, 3.6, "|ξ| ≤ 0.40\n(6/11 pass)", fontsize=6.4, color="#111111")
    axC.invert_yaxis()
    axC.set_yticks(y_a)
    axC.set_yticklabels(areas_ord, fontsize=6.8)
    axC.set_xlim(0, 1.22)
    axC.set_xlabel("Required coherence |ξ|_req")
    axC.set_title("Cross-area attainability\n(1-DOF sink: 4/11 flat)")
    for i, a in enumerate(areas_ord):
        v = per_area[a]["xi_req_abs"]
        if v is None:
            axC.text(1.09, i, "unatt.", va="center", fontsize=6.0, color=C_RED)
        elif v == 0.0:
            axC.text(0.03, i, "0.0 (incoh. pass)", va="center", fontsize=5.8, color=C_SST)
    panel_label(axC, "C", x=-0.16, y=1.06)

    fig.savefig(OUT_DIR / "fig5_dipole_geometry_and_areas.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 6: Identifiability, LFP-CSD Discrimination, and Integrative Synthesis
# ---------------------------------------------------------------------------
def make_fig6() -> None:
    ni = load_json("results/anatomy/lansa_noise_and_identifiability.json")
    het = load_json("results/anatomy/lansa_heterogeneity_and_coherence.json")

    fig = plt.figure(figsize=(7.2, 5.4))
    gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.35)

    # A: Singular value spectrum of A_LFP vs A_CSD
    axA = fig.add_subplot(gs[0, 0])
    z_c = np.linspace(-0.6, 0.4, 21)
    r0, sigma = 0.10, 0.30
    K_lfp = 1.0 / (4 * np.pi * sigma * np.sqrt((z_c[:, None] - z_c[None, :])**2 + r0**2))
    # Orthonormal basis Q of zero-sum hyperplane H_0
    u, _, _ = np.linalg.svd(np.ones((21, 1)), full_matrices=True)
    Q = u[:, 1:]
    D2 = np.zeros((19, 21))
    for i in range(19):
        D2[i, i] = 1.0
        D2[i, i + 1] = -2.0
        D2[i, i + 2] = 1.0
    s_lfp = np.linalg.svd(K_lfp @ Q, compute_uv=False)
    s_csd = np.linalg.svd((-D2 @ K_lfp) @ Q, compute_uv=False)[:19]
    axA.semilogy(np.arange(1, 21), s_lfp / s_lfp[0], "o-", ms=3.0, color=C_LFP, label="LFP (κ = 535.8)")
    axA.semilogy(np.arange(1, 20), s_csd / s_csd[0], "s-", ms=3.0, color=C_CSD, label="1D CSD (κ = 14.9)")
    axA.set_xlabel("Singular mode index")
    axA.set_ylabel("Normalized σ_i / σ_1")
    axA.set_title("Ill-conditioning vs. sub-grid nullspace")
    axA.legend(frameon=False, loc="lower left", fontsize=6.5)
    axA.text(0.05, 0.34, "Sub-grid (N=41, M=21):\ndim ker = 19 silent modes", transform=axA.transAxes,
             fontsize=6.3, color="#37474f")
    panel_label(axA, "A")

    # B: Quadrupolar split-sink non-uniqueness (LFP r=0.99 vs CSD r=0.64)
    axB = fig.add_subplot(gs[0, 1])
    knu = het["kirchhoff_non_uniqueness"]
    z_mm = np.asarray(knu["z_mm"], dtype=float)
    vA = np.asarray(knu["v_A_nV"], dtype=float)
    vB = np.asarray(knu["v_B_nV"], dtype=float)
    cA = np.asarray(knu["csd_A"], dtype=float)
    cB = np.asarray(knu["csd_B"], dtype=float)
    axB.plot(vA / np.max(np.abs(vA)), z_mm, color=C_LFP, lw=1.5, label="LFP A (mono)")
    axB.plot(vB / np.max(np.abs(vA)), z_mm, color=C_LFP, lw=1.3, ls="--", label="LFP B (split, r=0.99)")
    axB.plot(cA / np.max(np.abs(cA)), z_mm[1:-1], color=C_CSD, lw=1.4, label="CSD A")
    axB.plot(cB / np.max(np.abs(cA)), z_mm[1:-1], color=C_RED, lw=1.3, ls=":", label="CSD B (r=0.64)")
    axB.invert_yaxis()
    axB.set_xlabel("Normalized amplitude")
    axB.set_ylabel("Depth rel. L4 (mm)")
    axB.set_title("Split-sink discrimination (4.11× CSD)")
    axB.legend(frameon=False, loc="upper left", fontsize=6.0)
    panel_label(axB, "B")

    # C: Propagated noise-covariance SNR ratio (DPI vs unwhitened crossover)
    axC = fig.add_subplot(gs[1, 0])
    ns = ni["propagated_lfp_noise"]["noise_sweep"]
    lcs = [r["corr_length_mm"] for r in ns]
    raw_r = [r["raw_ratio_csd_over_lfp"] for r in ns]
    dpi_r = [r["dpi_ratio_csd_over_lfp_whitened"] for r in ns]
    axC.plot(lcs, raw_r, "o-", color=C_EXC, ms=3.5, label="Unwhitened SNR ratio")
    axC.plot(lcs, dpi_r, "s-", color=C_LFP, ms=3.5, label="Whitened DPI ratio (≤ 1)")
    axC.axhline(1.0, color="#263238", ls="--", lw=0.8)
    axC.axvline(0.2005, color="#78909c", ls=":", lw=0.8)
    axC.text(0.22, 1.15, "ℓ_c* = 0.2005 mm", fontsize=6.5, color="#37474f")
    axC.set_xlabel("Noise correlation length ℓ_c (mm)")
    axC.set_ylabel("SNR_CSD / SNR_LFP")
    axC.set_title("Covariance-aware DPI & crossover")
    axC.legend(frameon=False, loc="upper left", fontsize=6.3)
    panel_label(axC, "C")

    # D: Bookend integrative biophysical synthesis schematic (Bastos Fig. 6 style)
    axD = fig.add_subplot(gs[1, 1])
    axD.set_xlim(0, 10)
    axD.set_ylim(0, 10)
    axD.axis("off")
    axD.set_title("Integrative biophysical framework", fontsize=8.5, fontweight="bold")
    for lname, y0, h, col in [("L2/3", 6.8, 2.5, "#eef5fc"), ("L4", 3.8, 2.5, "#f6f8fa"), ("L5/6", 0.8, 2.5, "#fdf3eb")]:
        axD.add_patch(FancyBboxPatch((0.2, y0), 9.6, h, boxstyle="round,pad=0.1", facecolor=col, edgecolor="#b0bec5", lw=0.7))
        axD.text(0.45, y0 + h / 2, lname, fontsize=7.2, fontweight="bold", va="center")
    # 1. Somatic FF gamma
    axD.add_patch(FancyArrowPatch((1.9, 5.1), (1.9, 7.8), arrowstyle="-|>", mutation_scale=9, lw=1.8, color=C_EXC))
    axD.text(2.1, 6.4, "Somatic FF\n4.98× γ", fontsize=6.1, color=C_EXC, fontweight="bold")
    # 2. Frequency-selective SST shunting
    axD.add_patch(FancyArrowPatch((5.9, 8.0), (4.4, 8.0), arrowstyle="-|>", mutation_scale=8, lw=1.6, color=C_SST))
    axD.text(7.8, 8.0, "Dendritic SST:\n20 Hz gated (38%)\n80 Hz bypassed (7%)", fontsize=5.8, ha="center", va="center", color=C_SST, fontweight="bold")
    # 3. Deep L5/6 apical-return dipole
    axD.add_patch(FancyArrowPatch((4.7, 2.0), (4.7, 7.5), arrowstyle="-|>", mutation_scale=9, lw=1.8, color=C_LFP))
    axD.text(7.3, 2.05, "L5/6 apical return\n(L_ap ≈ 0.3 mm)\n+ CSD disambiguation", fontsize=6.0, ha="center", va="center", color=C_LFP, fontweight="bold")
    panel_label(axD, "D", x=-0.05, y=1.06)

    fig.savefig(OUT_DIR / "fig6_identifiability_and_synthesis.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    print("GENERATED_6_LANSA_V2_3_FIGURES")


if __name__ == "__main__":
    main()
