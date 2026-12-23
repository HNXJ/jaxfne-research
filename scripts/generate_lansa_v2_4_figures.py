#!/usr/bin/env python3
"""Generate the seven biological figures for LANSA v2.4.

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
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Polygon
from scipy.signal import welch

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "paper" / "_archive" / "jomission_lansa_v2_4" / "figures"

C_EXC = "#c62828"   # Pyramidal / Excitatory
C_PV = "#1565c0"    # Parvalbumin (PV) basket
C_SST = "#2e7d32"   # Somatostatin (SST) Martinotti
C_EMP = "#111111"   # Empirical macaque target
C_PROXY = "#ef6c00" # Synaptic current proxy
C_LFP = "#1565c0"   # Biophysical forward LFP
C_CSD = "#00838f"   # 1D CSD
C_RED = "#d32f2f"   # Negative / null / highlight

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8.0,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "legend.fontsize": 6.6,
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


def draw_pyramidal(ax, x: float, y_soma: float, y_tuft: float, scale: float = 1.0,
                   color: str = C_EXC, alpha: float = 1.0) -> None:
    """Draw a recognizable cortical pyramidal neuron with soma, apical trunk, and tuft."""
    w = 0.28 * scale
    h = 0.42 * scale
    tri = Polygon([(x - w, y_soma - h * 0.5), (x + w, y_soma - h * 0.5), (x, y_soma + h * 0.7)],
                  closed=True, facecolor=color, edgecolor="white", lw=0.6, alpha=alpha, zorder=4)
    ax.add_patch(tri)
    # Apical trunk + tuft branches
    ax.plot([x, x], [y_soma + h * 0.65, y_tuft], color=color, lw=1.6 * scale, alpha=alpha, zorder=3)
    ax.plot([x, x - 0.35 * scale], [y_tuft - 0.25 * scale, y_tuft + 0.15 * scale], color=color, lw=1.1 * scale, alpha=alpha, zorder=3)
    ax.plot([x, x + 0.35 * scale], [y_tuft - 0.25 * scale, y_tuft + 0.15 * scale], color=color, lw=1.1 * scale, alpha=alpha, zorder=3)


def draw_interneuron(ax, x: float, y: float, color: str, label: str = "", r: float = 0.23,
                     ec: str = "white", lw: float = 0.7) -> None:
    ax.add_patch(Circle((x, y), r, facecolor=color, edgecolor=ec, lw=lw, zorder=5))
    if label:
        ax.text(x, y - r - 0.26, label, fontsize=5.8, ha="center", va="top", color=color, fontweight="bold")


# ---------------------------------------------------------------------------
# Figure 1: Phenomenon & Cellular Cortical Column Anatomy (NO transcriptomics)
# ---------------------------------------------------------------------------
def make_fig1() -> None:
    ep = load_json("results/lansa_nulls/forward_lfp_route_a/evidence_packet_data.json")
    depths = np.asarray(ep["depths"], dtype=float)
    freqs = np.asarray(ep["freqs_hz"], dtype=float)
    mask = (freqs >= 4) & (freqs <= 100)
    f_sub = freqs[mask]
    proto_map = np.asarray(ep["proto"]["mean_map_21x150"], dtype=float)[:, mask]
    ab_prof = np.asarray(ep["proto"]["ab_profile"], dtype=float)
    gm_prof = np.asarray(ep["proto"]["gm_profile"], dtype=float)

    fig = plt.figure(figsize=(7.2, 5.4))
    gs_top = fig.add_gridspec(1, 2, top=0.93, bottom=0.58, left=0.09, right=0.97, width_ratios=[1.3, 1.0], wspace=0.35)
    gs_bot = fig.add_gridspec(1, 1, top=0.45, bottom=0.05, left=0.04, right=0.97)

    # A: Empirical macaque SL map
    axA = fig.add_subplot(gs_top[0, 0])
    im = axA.pcolormesh(f_sub, depths, proto_map, shading="auto", cmap="viridis", vmin=0.45, vmax=0.95)
    axA.invert_yaxis()
    add_layer_guides(axA, x_text=6.0, show_labels=True)
    axA.text(20, -0.54, "α/β\n10–30 Hz", color="white", fontsize=6.5, ha="center", va="top")
    axA.text(70, -0.54, "γ\n40–100 Hz", color="white", fontsize=6.5, ha="center", va="top")
    axA.set_xlabel("Frequency (Hz)")
    axA.set_ylabel("Depth rel. L4 (mm)")
    axA.set_title("Experimental macaque SL map")
    cb = fig.colorbar(im, ax=axA, fraction=0.046, pad=0.03)
    cb.set_label("Rel. power", fontsize=7.0)
    panel_label(axA, "A")

    # B: Empirical laminar band peaks
    axB = fig.add_subplot(gs_top[0, 1])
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

    # C: Cellular & laminar cortical column anatomy (conceptual, not reconstructed morphology)
    axC = fig.add_subplot(gs_bot[0, 0])
    axC.set_xlim(0, 12)
    axC.set_ylim(0, 10)
    axC.axis("off")
    axC.set_title("Conceptual laminar cortical microcircuit & extracellular recording geometry (N = 14,251)", fontsize=8.3, fontweight="bold")

    layer_bands = [
        ("L2/3\n(Superficial)", 6.7, 2.7, "#eef5fc"),
        ("L4\n(Granular)",      3.6, 2.7, "#f5f7f9"),
        ("L5/6\n(Deep)",        0.5, 2.7, "#fdf3eb"),
    ]
    for lname, y0, h, bg in layer_bands:
        axC.add_patch(FancyBboxPatch((1.3, y0), 8.2, h, boxstyle="round,pad=0.08", facecolor=bg, edgecolor="#b0bec5", lw=0.7))
        axC.text(0.15, y0 + h / 2, lname, fontsize=7.0, fontweight="bold", va="center", ha="left", color="#263238")

    # Pyramidal neurons with apical trunks spanning layers
    draw_pyramidal(axC, 3.0, 7.25, 9.0, scale=0.85, color=C_EXC)
    draw_pyramidal(axC, 3.0, 4.15, 6.0, scale=0.85, color=C_EXC)
    draw_pyramidal(axC, 3.0, 1.05, 8.6, scale=0.95, color=C_EXC)  # Deep L5/6 long apical trunk into L2/3

    # Perisomatic PV basket cells (blue) & dendrite-targeting SST Martinotti cells (green)
    for yc_s, yc_d, lname in [(7.25, 8.7, "L2/3"), (4.15, 5.7, "L4"), (1.05, 2.7, "L5/6")]:
        draw_interneuron(axC, 5.1, yc_s, C_PV, label=("PV (perisomatic)" if lname == "L5/6" else ""), r=0.26)
        axC.add_patch(FancyArrowPatch((4.82, yc_s), (3.32, yc_s), arrowstyle="-|>", mutation_scale=7, lw=1.1, color=C_PV))
        draw_interneuron(axC, 6.8, yc_d - 0.3, C_SST, label=("SST (dendritic)" if lname == "L5/6" else ""), r=0.26)
        axC.add_patch(FancyArrowPatch((6.52, yc_d - 0.2), (3.18, yc_d), arrowstyle="-|>", mutation_scale=7, lw=1.1, color=C_SST, ls="--"))

    # Feedforward / feedback arrows + external Poisson drive
    axC.add_patch(FancyArrowPatch((2.15, 4.5), (2.15, 7.1), arrowstyle="-|>", mutation_scale=8, lw=1.3, color="#b71c1c"))
    axC.text(1.5, 5.8, "FF", fontsize=6.4, color="#b71c1c", fontweight="bold")
    axC.add_patch(FancyArrowPatch((3.95, 7.0), (3.95, 4.6), arrowstyle="-|>", mutation_scale=8, lw=1.1, ls=":", color="#455a64"))
    axC.text(4.08, 5.8, "FB", fontsize=6.4, color="#455a64", fontweight="bold")
    axC.text(8.4, 8.0, "External Poisson\ninput (4 Hz, p·N_E)\nonto Exc & PV", fontsize=6.2, ha="center", va="center",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#fffde7", edgecolor="#fbc02d", lw=0.7))

    # 21-contact laminar probe shaft on right
    axC.plot([10.4, 10.4], [0.7, 9.2], color="#37474f", lw=2.2)
    for zk in np.linspace(0.9, 9.0, 15):
        axC.add_patch(Circle((10.4, zk), 0.11, facecolor="#ffd54f", edgecolor="#37474f", lw=0.5, zorder=6))
    axC.text(10.85, 5.0, "21-contact\nlaminar probe\n(0.05 mm)\nφ(z_k, t)", fontsize=6.4, va="center", color="#263238")
    axC.text(8.4, 2.0, "Two-comp. Exc:\nI_{m,s} + I_{m,d} = 0\n(Kirchhoff closed)", fontsize=6.2, ha="center", va="center",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#e3f2fd", edgecolor=C_LFP, lw=0.7))

    panel_label(axC, "C", x=0.0, y=1.04)
    fig.savefig(OUT_DIR / "fig1_phenomenon_and_anatomy.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: Laminar Spiking, Synaptic Current Proxy, and Multi-Seed Spectra
# ---------------------------------------------------------------------------
def make_fig2() -> None:
    z1 = np.load(ROOT / "results/laminar_e2/t8_ref_n4000_s1_T8.npz", allow_pickle=True)
    lfp = z1["lfp_pA"]

    fig = plt.figure(figsize=(7.2, 6.9))
    gs_top = fig.add_gridspec(1, 2, top=0.94, bottom=0.63, left=0.09, right=0.98, width_ratios=[1.35, 1.0], wspace=0.28)
    gs_bot = fig.add_gridspec(3, 4, top=0.52, bottom=0.07, left=0.09, right=0.98, hspace=0.42, wspace=0.33)

    # A: Sampled raster + external drive + 3-seed firing statistics
    axA = fig.add_subplot(gs_top[0, 0])
    keys_order = [
        ("S_E", C_EXC, 200), ("S_PV", C_PV, 60), ("S_SOM", C_SST, 40),
        ("M_E", C_EXC, 200), ("M_PV", C_PV, 60), ("M_SOM", C_SST, 40),
        ("D_E", C_EXC, 200), ("D_PV", C_PV, 60), ("D_SOM", C_SST, 40),
    ]
    y_cursor = 0
    layer_bounds = []
    for idx, (k, col, max_cells) in enumerate(keys_order):
        t_ms = z1[f"{k}_t"] * 0.1
        c_id = z1[f"{k}_c"]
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
    axA.set_title("Sampled spike raster (300/layer of 14,251; Poisson 4 Hz drive)", fontsize=7.6)
    axA.text(0.02, 0.03, "3-seed CV_ISI: Exc 0.64–0.68, PV 0.71–0.87, SST 0.43–0.48",
             transform=axA.transAxes, fontsize=5.8, bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.88, edgecolor="#cfd8dc"))
    panel_label(axA, "A", x=-0.13, y=1.06)

    # B: Recurrent synaptic current proxy traces (unambiguous label)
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
    axB.set_title("Recurrent synaptic current proxy (z-scored)", fontsize=7.6)
    panel_label(axB, "B", x=-0.18, y=1.06)

    # C: 3x4 Welch spectra averaged across n = 3 independent seeds (mean ± SEM)
    specs_seeds = []
    for s in [1, 2, 3]:
        zs = np.load(ROOT / f"results/laminar_e2/t8_ref_n4000_s{s}_T8.npz", allow_pickle=True)
        c_bin = zs["counts"][10000:].reshape(-1, 20, 9).sum(axis=1) / 0.002
        specs_seeds.append(c_bin)

    layer_cols = [("L2/3", [0, 1, 2]), ("L4", [3, 4, 5]), ("L5/6", [6, 7, 8])]
    col_titles = ["Exc", "PV", "SST", "Layer Total"]
    col_colors = [C_EXC, C_PV, C_SST, "#263238"]
    for ri, (lname, idxs) in enumerate(layer_cols):
        for ci in range(4):
            ax = fig.add_subplot(gs_bot[ri, ci])
            p_list = []
            for c_bin in specs_seeds:
                sig = c_bin[:, idxs[ci]] if ci < 3 else c_bin[:, idxs].sum(axis=1)
                f_w, p_w = welch(sig, fs=500.0, nperseg=500, scaling="spectrum")
                p_list.append(p_w)
            p_arr = np.asarray(p_list)
            m = (f_w >= 4) & (f_w <= 100)
            p_mean = p_arr[:, m].mean(axis=0)
            p_sem = p_arr[:, m].std(axis=0, ddof=1) / np.sqrt(3.0)
            ax.plot(f_w[m], p_mean, color=col_colors[ci], lw=1.1)
            ax.fill_between(f_w[m], np.maximum(0, p_mean - p_sem), p_mean + p_sem, color=col_colors[ci], alpha=0.22)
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

    fig.savefig(OUT_DIR / "fig2_spiking_and_laminar_spectra.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3: Measurement Models & Extracellular LFP Divergence (Central Figure)
# ---------------------------------------------------------------------------
def make_fig3() -> None:
    ep = load_json("results/lansa_nulls/forward_lfp_route_a/evidence_packet_data.json")
    n0c = load_json("results/lansa_nulls/node0c_factorial/summary.json")
    adj = load_json("results/anatomy/lansa_v2_referee_adjudication.json")
    f4 = next(f for f in adj["findings"] if f["finding_id"] == "F4")
    eta324 = f4["admissible_324_r_ab"]["main_eta2"]

    depths = np.asarray(ep["depths"], dtype=float)
    freqs = np.asarray(ep["freqs_hz"], dtype=float)
    mask = (freqs >= 4) & (freqs <= 100)
    f_sub = freqs[mask]

    emp_map = np.asarray(ep["proto"]["mean_map_21x150"], dtype=float)[:, mask]
    proxy_map = np.asarray(ep["profiles"]["Stage2:Ref"]["Lminus_s015"]["mean_map_21x150"], dtype=float)[:, mask]
    lfp_map = np.asarray(ep["profiles"]["Stage2:Ref"]["RouteA_canonical"]["mean_map_21x150"], dtype=float)[:, mask]

    fig = plt.figure(figsize=(7.2, 7.6))
    gs_sch = fig.add_gridspec(1, 1, top=0.97, bottom=0.77, left=0.04, right=0.97)
    gs_map = fig.add_gridspec(1, 3, top=0.69, bottom=0.40, left=0.09, right=0.91, wspace=0.18)
    gs_bot = fig.add_gridspec(1, 2, top=0.30, bottom=0.06, left=0.09, right=0.97, width_ratios=[1.0, 1.35], wspace=0.52)

    # A: Conceptual comparison of measurement models
    axA = fig.add_subplot(gs_sch[0, 0])
    axA.set_xlim(0, 12)
    axA.set_ylim(0, 5)
    axA.axis("off")
    axA.set_title("Conceptual comparison of extracellular measurement models", fontsize=8.3, fontweight="bold")
    # Left: Synaptic current proxy
    axA.add_patch(FancyBboxPatch((0.2, 0.3), 5.3, 4.2, boxstyle="round,pad=0.1", facecolor="#fff8e1", edgecolor=C_PROXY, lw=0.9))
    axA.text(2.85, 4.1, "Synaptic current proxy (point neurons)", fontsize=7.4, fontweight="bold", ha="center", color="#e65100")
    draw_pyramidal(axA, 1.8, 1.3, 2.5, scale=0.8, color=C_PROXY)
    axA.text(4.0, 2.3, "Local scalar:\n|I_AMPA| + |I_GABA|\n• No return currents\n• No distance decay\n• No electrode reference",
             fontsize=6.3, va="center", ha="center", color="#37474f")
    # Right: Conservation-closed forward LFP
    axA.add_patch(FancyBboxPatch((6.3, 0.3), 5.5, 4.2, boxstyle="round,pad=0.1", facecolor="#e3f2fd", edgecolor=C_LFP, lw=0.9))
    axA.text(9.05, 4.1, "Conservation-closed forward LFP", fontsize=7.4, fontweight="bold", ha="center", color=C_LFP)
    draw_pyramidal(axA, 7.6, 1.0, 3.3, scale=0.85, color=C_LFP)
    axA.text(7.6, 0.55, "Sink I_{m,s}", fontsize=5.8, ha="center", color=C_LFP, fontweight="bold")
    axA.text(7.6, 3.55, "Return I_{m,d}", fontsize=5.8, ha="center", color=C_LFP, fontweight="bold")
    axA.plot([8.7, 8.7], [0.8, 3.4], color="#37474f", lw=1.6)
    axA.text(10.35, 2.2, "I_{m,s} + I_{m,d} = 0\nφ(z_k) = Σ K·I_m − φ_ref\n• Volume conduction (1/r)\n• Electrode reference φ_ref",
             fontsize=6.2, va="center", ha="center", color="#263238")
    panel_label(axA, "A", x=0.0, y=1.05)

    # B-D: Matched SL maps
    maps = [
        ("B", "Experimental macaque", emp_map, "Target SL motif"),
        ("C", "Synaptic current proxy", proxy_map, "r_αβ = 0.860, r_γ = 0.365"),
        ("D", "Forward LFP (closed)", lfp_map, "Direct r_αβ = 0.143 (replay −0.666)"),
    ]
    for ci, (let, title, mdata, sub) in enumerate(maps):
        ax = fig.add_subplot(gs_map[0, ci])
        im = ax.pcolormesh(f_sub, depths, mdata, shading="auto", cmap="viridis", vmin=0.0, vmax=1.0)
        ax.invert_yaxis()
        add_layer_guides(ax, x_text=6.0, show_labels=(ci == 0))
        ax.set_title(f"{title}\n({sub})", fontsize=7.2)
        ax.set_xlabel("Frequency (Hz)")
        if ci == 0:
            ax.set_ylabel("Depth rel. L4 (mm)")
        else:
            ax.set_yticklabels([])
        panel_label(ax, let, x=-0.10, y=1.08)
    cax = fig.add_axes([0.925, 0.40, 0.015, 0.29])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Rel. power", fontsize=7.0)

    # E: Alpha/beta depth profile collapse (legend above plot, zero overlap)
    axE = fig.add_subplot(gs_bot[0, 0])
    axE.plot(ep["proto"]["ab_profile"], depths, color=C_EMP, lw=1.7, label="Experimental")
    axE.plot(ep["profiles"]["Stage2:Ref"]["Lminus_s015"]["ab_profile"]["mean"], depths, color=C_PROXY, lw=1.5, ls="--", label="Synaptic proxy")
    axE.plot(ep["profiles"]["Stage2:Ref"]["RouteA_canonical"]["ab_profile"]["mean"], depths, color=C_LFP, lw=1.6, label="Forward LFP")
    axE.invert_yaxis()
    axE.axhline(-0.20, color="#b0bec5", ls=":", lw=0.7)
    axE.axhline(0.15, color="#b0bec5", ls=":", lw=0.7)
    axE.set_xlabel("Normalized α/β power")
    axE.set_ylabel("Depth rel. L4 (mm)")
    axE.set_title("α/β depth profile divergence", pad=16)
    axE.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=5.8, handlelength=1.4, columnspacing=0.8)
    panel_label(axE, "E", x=-0.18, y=1.14)

    # F: Consistent 324-config dendritic factorial ANOVA
    axF = fig.add_subplot(gs_bot[0, 1])
    factors = ["Electrode ref. (R)", "Synaptic kinetics (K)", "Inhib. targeting (T)", "Axial coupling (G)", "Morphology (M)"]
    etas = [eta324["R_reference"], eta324["K_kinetics"], eta324["T_targeting"], eta324["G_axial"], eta324["M_morphology"]]
    y_f = np.arange(len(factors))
    colors = [C_RED, C_LFP, "#607d8b", "#90a4ae", "#b0bec5"]
    bars = axF.barh(y_f, etas, color=colors, height=0.6)
    axF.invert_yaxis()
    axF.set_yticks(y_f)
    axF.set_yticklabels(factors, fontsize=7.0)
    axF.set_xlabel("r_αβ profile-correlation variance (η², 324 dendritic)")
    axF.set_xlim(0, 0.85)
    axF.set_title("324-config dendritic factorial: 0/324 joint pass")
    for b, v in zip(bars, etas):
        axF.text(v + 0.015, b.get_y() + b.get_height() / 2, f"{v:.4f}", va="center", fontsize=6.7)
    max_ref = n0c["central_falsifier"]["admissible_dendritic_324"]["max_r_ab_by_reference"]
    axF.text(
        0.34, 0.22,
        f"Max r_αβ by reference:\n• Unipolar ∞: {max_ref['unipolar_inf']:.3f}\n• 200 μm guide: {max_ref['ref_guide_tube_200um']:.3f}\n• 0 μm pia: {max_ref['ref_pia_0um']:.3f}",
        transform=axF.transAxes, fontsize=6.4,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#f5f5f5", edgecolor="#cfd8dc"),
    )
    panel_label(axF, "F", x=-0.14, y=1.14)

    fig.savefig(OUT_DIR / "fig3_measurement_models_and_lfp_divergence.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 4: Compartment-Specific Perturbations (Simulation vs Hypothesis)
# ---------------------------------------------------------------------------
def draw_perturbation_cell(ax, mode: str) -> None:
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    for lname, y0, h, bg in [("L2/3", 6.6, 2.8, "#eef5fc"), ("L4", 3.5, 2.8, "#f6f8fa"), ("L5/6", 0.4, 2.8, "#fdf3eb")]:
        ax.add_patch(FancyBboxPatch((1.3, y0), 8.2, h, boxstyle="round,pad=0.08", facecolor=bg, edgecolor="#cfd8dc", lw=0.6))
        ax.text(0.1, y0 + h / 2, lname, fontsize=6.6, fontweight="bold", va="center", color="#263238")

    if mode == "sst_shift":
        draw_pyramidal(ax, 4.0, 7.2, 9.0, scale=0.8, color=C_EXC)
        draw_interneuron(ax, 7.5, 8.6, C_SST, r=0.45, ec="#90a4ae", lw=1.0)
        draw_interneuron(ax, 7.5, 7.2, C_SST, r=0.45, ec="#000000", lw=1.4)
        ax.add_patch(FancyArrowPatch((7.0, 8.6), (4.3, 8.8), arrowstyle="-|>", mutation_scale=7, lw=1.0, ls=":", color="#78909c"))
        ax.add_patch(FancyArrowPatch((7.0, 7.2), (4.5, 7.2), arrowstyle="-|>", mutation_scale=8, lw=1.6, color=C_SST))
        ax.text(5.7, 5.0, "Dend → Soma\nSST shift", fontsize=6.2, ha="center", va="center", color=C_SST, fontweight="bold")
    elif mode == "somatic_ff":
        draw_pyramidal(ax, 3.3, 7.1, 9.0, scale=0.8, color=C_EXC)
        draw_pyramidal(ax, 3.3, 4.0, 5.9, scale=0.75, color=C_EXC)
        ax.add_patch(FancyArrowPatch((3.9, 4.4), (3.9, 7.1), arrowstyle="-|>", mutation_scale=9, lw=2.0, color=C_EXC))
        ax.text(6.9, 6.2, "L4 → L2/3\nsomatic FF", fontsize=6.0, ha="center", va="center", color=C_EXC, fontweight="bold")
    elif mode == "dend_fb":
        draw_pyramidal(ax, 3.3, 4.0, 6.1, scale=0.8, color=C_EXC)
        draw_pyramidal(ax, 3.3, 7.2, 8.8, scale=0.7, color="#78909c")
        ax.add_patch(FancyArrowPatch((4.0, 7.2), (3.6, 6.0), arrowstyle="-|>", mutation_scale=9, lw=1.8, color="#6a1b9a"))
        ax.text(7.0, 5.2, "Apical FB\n→ L4 dend", fontsize=6.0, ha="center", va="center", color="#6a1b9a", fontweight="bold")
    elif mode == "sst_drive":
        draw_pyramidal(ax, 4.0, 7.1, 9.0, scale=0.8, color=C_EXC)
        draw_interneuron(ax, 7.5, 8.4, C_SST, r=0.48, ec="#000000", lw=1.5)
        ax.add_patch(FancyArrowPatch((7.0, 8.4), (4.3, 8.7), arrowstyle="-|>", mutation_scale=8, lw=1.8, color=C_SST))
        ax.text(7.5, 7.3, "+700 pA", fontsize=6.0, ha="center", color="#000000", fontweight="bold")


def make_fig4() -> None:
    s1 = load_json("results/lansa_nulls/cl1_tier3_stage1/stage1_summary.json")
    s2a = load_json("results/lansa_nulls/cl1_tier3_stage2a/stage2a_summary.json")
    sr = load_json("results/lansa_nulls/cl1_tier3_stage2b_residuals/stage2b_residuals_summary.json")

    fig = plt.figure(figsize=(7.2, 6.8))
    gs = fig.add_gridspec(2, 4, width_ratios=[0.78, 1.25, 0.78, 1.25], hspace=0.46, wspace=0.40)

    # A: Simulation — parameter sweep (2-comp recovery 0/64)
    axA_sch = fig.add_subplot(gs[0, 0])
    draw_perturbation_cell(axA_sch, "sst_shift")
    panel_label(axA_sch, "A", x=-0.08, y=1.08)

    axA = fig.add_subplot(gs[0, 1])
    vals_a = [-0.605, -0.046]
    bars_a = axA.bar([0, 1], vals_a, color=["#78909c", C_LFP], width=0.52)
    axA.axhline(0, color="#263238", lw=0.7)
    axA.axhline(0.60, color=C_RED, ls="--", lw=0.8)
    axA.set_xticks([0, 1])
    axA.set_xticklabels(["Dendritic\nSST", "Somatic\nSST"])
    axA.set_ylim(-0.75, 0.75)
    axA.set_ylabel("200 μm LFP r_αβ")
    axA.set_title("Sim. sweep (0/64 pass)", fontsize=8.0)
    for b, v in zip(bars_a, vals_a):
        axA.text(b.get_x() + b.get_width() / 2, v - 0.08, f"{v:.3f}", ha="center", va="top", fontsize=6.7)
    axA.text(0.5, 0.14, "Δ = +0.552\n(non-separable)", ha="center", fontsize=6.4, color="#37474f")

    # B: Simulation — paired seeds n=8 (Somatic FF)
    axB_sch = fig.add_subplot(gs[0, 2])
    draw_perturbation_cell(axB_sch, "somatic_ff")
    panel_label(axB_sch, "B", x=-0.08, y=1.08)

    axB = fig.add_subplot(gs[0, 3])
    g0 = np.asarray(s1["per_seed_paired_arrays"]["A0_abs_G_MS_gm"], dtype=float)
    g1 = np.asarray(s1["per_seed_paired_arrays"]["A1_abs_G_MS_gm"], dtype=float)
    for x0, x1 in zip(g0, g1):
        axB.plot([0, 1], [x0, x1], "o-", color="#90a4ae", ms=3.5, lw=0.9)
    axB.plot([0, 1], [g0.mean(), g1.mean()], "s-", color=C_EXC, ms=5.5, lw=2.0)
    axB.set_xticks([0, 1])
    axB.set_xticklabels(["Dendritic\nFF", "Somatic\nFF"])
    axB.set_xlim(-0.3, 1.3)
    axB.set_ylim(0, 0.42)
    axB.set_ylabel("|G_{L4→L2/3}|_γ (a.u.)")
    axB.set_title("Sim. (n=8): 4.98× γ (p=0.0156)", fontsize=8.0)
    axB.text(0.5, 0.36, f"{g0.mean():.4f} → {g1.mean():.4f}", ha="center", fontsize=6.6, color=C_EXC, fontweight="bold")

    # C: Simulation — paired seeds + current-source decomposition (Dendritic FB)
    axC_sch = fig.add_subplot(gs[1, 0])
    draw_perturbation_cell(axC_sch, "dend_fb")
    panel_label(axC_sch, "C", x=-0.08, y=1.08)

    axC = fig.add_subplot(gs[1, 1])
    dps = sr["part_b_lfp_12ch_ab_decomposition"]["ref_guide_tube_200um"]["A0_B0_C0"]["diag_power_share"]
    shares = [dps["S"] * 100.0, dps["M"] * 100.0, dps["D"] * 100.0]
    bars_c = axC.bar([0, 1, 2], shares, color=[C_EXC, "#607d8b", C_LFP], width=0.55)
    axC.set_xticks([0, 1, 2])
    axC.set_xticklabels(["L2/3", "L4", "L5/6"])
    axC.set_ylim(0, 100)
    axC.set_ylabel("200 μm LFP α/β share (%)")
    axC.set_title("Sim. decomp.: L2/3 dominance", fontsize=8.0)
    for b, v in zip(bars_c, shares):
        axC.text(b.get_x() + b.get_width() / 2, v + 2.5, f"{v:.1f}%", ha="center", fontsize=6.6)
    axC.text(0.38, 0.72, "Dend FB ΔG = −0.216\n(p=0.0234, no flip)", transform=axC.transAxes,
             fontsize=6.1, bbox=dict(boxstyle="round,pad=0.22", facecolor="#f5f5f5", edgecolor="#cfd8dc"))

    # D: Separated Simulation Null (left subpanel) vs Analytical Hypothesis (right subpanel)
    axD_sch = fig.add_subplot(gs[1, 2])
    draw_perturbation_cell(axD_sch, "sst_drive")
    panel_label(axD_sch, "D", x=-0.08, y=1.08)

    gs_d = gs[1, 3].subgridspec(2, 1, hspace=0.55)
    axD1 = fig.add_subplot(gs_d[0, 0])
    p2a = s2a["per_seed_2x2_arrays"]
    r_a0 = np.asarray(p2a["A0_B0_C1_G_MS"], dtype=float) / np.asarray(p2a["A0_B0_C0_G_MS"], dtype=float)
    r_a1 = np.asarray(p2a["A1_B0_C1_G_MS"], dtype=float) / np.asarray(p2a["A1_B0_C0_G_MS"], dtype=float)
    axD1.bar([0, 1], [r_a0.mean(), r_a1.mean()], yerr=[r_a0.std(ddof=1) / np.sqrt(len(r_a0)), r_a1.std(ddof=1) / np.sqrt(len(r_a1))],
             color=["#78909c", C_SST], width=0.5, capsize=3)
    axD1.axhline(1.0, color="#263238", ls="--", lw=0.7)
    axD1.set_xticks([0, 1])
    axD1.set_xticklabels(["Dend FF", "Soma FF"], fontsize=6.5)
    axD1.set_ylim(0, 1.4)
    axD1.set_ylabel("γ retention", fontsize=6.6)
    axD1.set_title("Sim. (n=8): SST null (p=1.0)", fontsize=7.2, fontweight="bold")

    axD2 = fig.add_subplot(gs_d[1, 0])
    f_sh = np.linspace(5, 100, 200)
    omega = 2 * np.pi * f_sh
    g_eff0, c_d_nF, dg_sst = 10.0, 0.100, 12.822
    shunt_pct = 100.0 * (1.0 - np.sqrt(g_eff0**2 + (omega * c_d_nF)**2) / np.sqrt((g_eff0 + dg_sst)**2 + (omega * c_d_nF)**2))
    axD2.plot(f_sh, shunt_pct, color=C_SST, lw=1.5)
    axD2.plot([20, 80], [38.36, 7.16], "o", color=C_SST, ms=4)
    axD2.text(24, 38, "20 Hz: 38.4%", fontsize=6.0, color=C_SST, fontweight="bold")
    axD2.text(58, 13, "80 Hz: 7.2%", fontsize=6.0, color="#37474f")
    axD2.set_xlim(5, 100)
    axD2.set_ylim(0, 56)
    axD2.set_xlabel("Freq (Hz)", fontsize=6.6)
    axD2.set_ylabel("Shunt (%)", fontsize=6.6)
    axD2.set_title("Analytical hypothesis: ωC_d bypass", fontsize=7.2, fontweight="bold")

    fig.savefig(OUT_DIR / "fig4_compartment_perturbations.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 5: Physical Apical Geometry, Bounds, Cross-Area Heterogeneity & Chen 2023
# ---------------------------------------------------------------------------
def make_fig5() -> None:
    ep = load_json("results/lansa_nulls/forward_lfp_route_a/evidence_packet_data.json")
    hb = load_json("results/anatomy/lansa_hierarchy_and_t4_bounds.json")
    het = load_json("results/anatomy/lansa_heterogeneity_and_coherence.json")

    depths = np.asarray(ep["depths"], dtype=float)
    ab_proto = np.asarray(ep["proto"]["ab_profile"], dtype=float)

    fig = plt.figure(figsize=(7.2, 6.2))
    gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.35)

    # A: Explicit physical schematic of pyramidal current-source configurations
    axA = fig.add_subplot(gs[0, 0])
    axA.set_xlim(0, 10)
    axA.set_ylim(0.45, -0.65)  # cortical depth axis matching B!
    axA.axhline(-0.20, color="#cfd8dc", ls="--", lw=0.7)
    axA.axhline(0.15, color="#cfd8dc", ls="--", lw=0.7)
    axA.set_xticks([2.2, 5.2, 8.0])
    axA.set_xticklabels(["2-pt\ndipole", "L_ap =\n0.30 mm", "L_ap =\n1.00 mm"], fontsize=6.8)
    axA.set_ylabel("Depth rel. L4 (mm)")
    axA.set_title("Pyramidal source configurations")
    # 1. Compact 2-pt symmetric dipole
    axA.plot([2.2, 2.2], [0.30, 0.0], color="#78909c", lw=2.0)
    axA.scatter([2.2], [0.30], s=45, color=C_RED, zorder=5)
    axA.scatter([2.2], [0.00], s=45, color=C_LFP, zorder=5)
    axA.text(2.2, -0.10, "+I_0", fontsize=6.0, ha="center", color=C_LFP)
    axA.text(2.2, 0.39, "−I_0", fontsize=6.0, ha="center", color=C_RED)
    # 2. L_ap = 0.30 mm distributed apical return
    axA.add_patch(FancyBboxPatch((4.85, 0.0), 0.7, 0.28, boxstyle="round,pad=0.01", facecolor="#bbdefb", edgecolor=C_LFP, lw=1.0))
    axA.scatter([5.2], [0.30], s=50, color=C_RED, zorder=5)
    axA.text(5.2, -0.06, "+I_0/L_ap", fontsize=5.8, ha="center", color=C_LFP)
    # 3. L_ap = 1.00 mm distributed apical return
    axA.add_patch(FancyBboxPatch((7.65, -0.60), 0.7, 0.88, boxstyle="round,pad=0.01", facecolor="#c8e6c9", edgecolor=C_SST, lw=1.0))
    axA.scatter([8.0], [0.30], s=50, color=C_RED, zorder=5)
    axA.text(8.0, 0.39, "L5/6 sink", fontsize=5.8, ha="center", color=C_RED)
    panel_label(axA, "A")

    # B: Resulting normalized alpha/beta depth profiles (legend cleanly outside top)
    axB = fig.add_subplot(gs[0, 1])
    z_snk, r0 = 0.30, 0.10
    def phi_dist(z, L_ap):
        if L_ap == 0.0:
            return -1.0 / np.sqrt((z - z_snk)**2 + r0**2) + 1.0 / np.sqrt((z - (z_snk - 0.30))**2 + r0**2)
        return -1.0 / np.sqrt((z - z_snk)**2 + r0**2) + (1.0 / L_ap) * (
            np.arcsinh((z_snk - z) / r0) - np.arcsinh((z_snk - L_ap - z) / r0)
        )
    axB.plot(ab_proto, depths, color=C_EMP, lw=1.7, label="PROTO")
    for L_ap, col, ls, lbl in [
        (0.0, "#78909c", ":", "2-pt"),
        (0.20, "#ffb300", "--", "0.20 mm"),
        (0.30, C_LFP, "-", "0.30 mm"),
        (1.00, C_SST, "-.", "1.00 mm"),
    ]:
        p = phi_dist(depths, L_ap)**2
        p /= p.max()
        axB.plot(p, depths, color=col, ls=ls, lw=1.3, label=lbl)
    axB.invert_yaxis()
    axB.set_xlabel("Normalized α/β power")
    axB.set_ylabel("Depth rel. L4 (mm)")
    axB.set_title("Resulting α/β depth profiles", pad=22)
    axB.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=3, fontsize=5.8, handlelength=1.4, columnspacing=0.6)
    panel_label(axB, "B", x=-0.14, y=1.15)

    # C: Fixed-template non-negative reweighting ceiling across 12 targets
    axC = fig.add_subplot(gs[1, 0])
    per_t = hb["hierarchy_cone_audit"]["per_area"]
    labels = sorted(per_t.keys(), key=lambda k: (0 if k == "PROTO" else 1, k))
    kkt_vals = [per_t[k]["global_max_r_ab_kkt"] for k in labels]
    sig_vals = [per_t[k]["global_max_r_ab_signed"] for k in labels]
    y_t = np.arange(len(labels))
    axC.barh(y_t - 0.17, kkt_vals, height=0.32, color=C_RED, label="Fixed-template KKT")
    axC.barh(y_t + 0.17, sig_vals, height=0.32, color="#90a4ae", label="Signed subspace")
    axC.axvline(0.60, color="#111111", ls="--", lw=0.8)
    axC.invert_yaxis()
    axC.set_yticks(y_t)
    axC.set_yticklabels(labels, fontsize=6.3)
    axC.set_xlim(0, 1.05)
    axC.set_xlabel("Max α/β correlation (r_αβ)")
    axC.set_title("Fixed-template reweighting (0/12 pass)")
    axC.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=6.0)
    panel_label(axC, "C")

    # D: Cross-area attainability + Chen 2023 anatomical comparison inset
    axD = fig.add_subplot(gs[1, 1])
    per_area = het["coherence_attainability_gamma_0p20"]["per_area"]
    areas_ord = sorted(per_area.keys(), key=lambda a: (9.9 if per_area[a]["xi_req_abs"] is None else per_area[a]["xi_req_abs"]))
    xi_vals = [1.08 if per_area[a]["xi_req_abs"] is None else per_area[a]["xi_req_abs"] for a in areas_ord]
    tier_colors = [C_RED if per_area[a]["xi_req_abs"] is None else (C_SST if per_area[a]["xi_req_abs"] == 0.0 else (C_LFP if per_area[a]["xi_req_abs"] <= 0.40 else C_PROXY)) for a in areas_ord]
    y_a = np.arange(len(areas_ord))
    axD.barh(y_a, xi_vals, color=tier_colors, height=0.62)
    axD.axvline(0.40, color="#111111", ls="--", lw=0.8)
    axD.text(0.42, 4.8, "|ξ| ≤ 0.40\n(6/11)", fontsize=6.0)
    for i, a in enumerate(areas_ord):
        v = per_area[a]["xi_req_abs"]
        if v is None:
            axD.text(1.09, i, "unatt.", va="center", fontsize=5.8, color=C_RED)
        elif v == 0.0:
            axD.text(0.03, i, "0.0 (incoh.)", va="center", fontsize=5.6, color=C_SST)
    axD.invert_yaxis()
    axD.set_yticks(y_a)
    axD.set_yticklabels(areas_ord, fontsize=6.4)
    axD.set_xlim(0, 1.24)
    axD.set_xlabel("Required coherence |ξ|_req")
    axD.set_title("Cross-area attainability & Chen 2023 note")
    # Small clean inset showing Chen 2023 U-shaped SST/PV in V1/V4 vs monotone ramp
    ins = axD.inset_axes([0.59, 0.56, 0.38, 0.38])
    y_pos = np.array([0, 1, 2])
    ins.plot([0.25, 1.00, 2.00], y_pos, "o--", ms=3, lw=1.0, color="#616161", label="Model")
    ins.plot([1.688, 0.558, 1.584], y_pos, "s-", ms=3, lw=1.0, color=C_PV, label="V1")
    ins.plot([1.498, 0.815, 1.227], y_pos, "^-", ms=3, lw=1.0, color=C_SST, label="V4")
    ins.invert_yaxis()
    ins.set_yticks(y_pos)
    ins.set_yticklabels(["S", "M", "D"], fontsize=5.5)
    ins.set_xlabel("SST/PV", fontsize=5.5)
    ins.tick_params(labelsize=5.5)
    ins.set_title("Chen 2023 (n=1)", fontsize=5.8, pad=2)
    panel_label(axD, "D")

    fig.savefig(OUT_DIR / "fig5_apical_geometry_and_macaque_areas.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 6: Dedicated Inverse-Problem & LFP-CSD Identifiability Figure
# ---------------------------------------------------------------------------
def make_fig6() -> None:
    ni = load_json("results/anatomy/lansa_noise_and_identifiability.json")
    het = load_json("results/anatomy/lansa_heterogeneity_and_coherence.json")

    fig = plt.figure(figsize=(7.2, 5.3))
    gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.36)

    # A: Singular value spectrum
    axA = fig.add_subplot(gs[0, 0])
    z_c = np.linspace(-0.6, 0.4, 21)
    r0, sigma = 0.10, 0.30
    K_lfp = 1.0 / (4 * np.pi * sigma * np.sqrt((z_c[:, None] - z_c[None, :])**2 + r0**2))
    u, _, _ = np.linalg.svd(np.ones((21, 1)), full_matrices=True)
    Q = u[:, 1:]
    D2 = np.zeros((19, 21))
    for i in range(19):
        D2[i, i], D2[i, i + 1], D2[i, i + 2] = 1.0, -2.0, 1.0
    s_lfp = np.linalg.svd(K_lfp @ Q, compute_uv=False)
    s_csd = np.linalg.svd((-D2 @ K_lfp) @ Q, compute_uv=False)[:19]
    axA.semilogy(np.arange(1, 21), s_lfp / s_lfp[0], "o-", ms=3.0, color=C_LFP, label="LFP (κ = 535.8)")
    axA.semilogy(np.arange(1, 20), s_csd / s_csd[0], "s-", ms=3.0, color=C_CSD, label="1D CSD (κ = 14.9)")
    axA.set_xlabel("Singular mode index")
    axA.set_ylabel("Normalized σ_i / σ_1")
    axA.set_title("Ill-conditioning vs. sub-grid nullspace")
    axA.legend(frameon=False, loc="lower left", fontsize=6.4)
    axA.text(0.05, 0.34, "Sub-grid (N=41, M=21):\ndim ker = 19 silent modes", transform=axA.transAxes, fontsize=6.2, color="#37474f")
    panel_label(axA, "A")

    # B: Split-sink non-uniqueness
    axB = fig.add_subplot(gs[0, 1])
    knu = het["kirchhoff_non_uniqueness"]
    z_mm = np.asarray(knu["z_mm"], dtype=float)
    vA, vB = np.asarray(knu["v_A_nV"], dtype=float), np.asarray(knu["v_B_nV"], dtype=float)
    cA, cB = np.asarray(knu["csd_A"], dtype=float), np.asarray(knu["csd_B"], dtype=float)
    axB.plot(vA / np.max(np.abs(vA)), z_mm, color=C_LFP, lw=1.5, label="LFP A (mono)")
    axB.plot(vB / np.max(np.abs(vA)), z_mm, color=C_LFP, lw=1.3, ls="--", label="LFP B (split, r=0.99)")
    axB.plot(cA / np.max(np.abs(cA)), z_mm[1:-1], color=C_CSD, lw=1.4, label="CSD A")
    axB.plot(cB / np.max(np.abs(cA)), z_mm[1:-1], color=C_RED, lw=1.3, ls=":", label="CSD B (r=0.64)")
    axB.invert_yaxis()
    axB.set_xlabel("Normalized amplitude")
    axB.set_ylabel("Depth rel. L4 (mm)")
    axB.set_title("Split-sink estimator contrast (4.11×)")
    axB.legend(frameon=False, loc="upper left", fontsize=5.9)
    panel_label(axB, "B")

    # C: Propagated noise-covariance SNR ratio
    axC = fig.add_subplot(gs[1, 0])
    ns = ni["propagated_lfp_noise"]["noise_sweep"]
    lcs = [r["corr_length_mm"] for r in ns]
    raw_r = [r["raw_ratio_csd_over_lfp"] for r in ns]
    dpi_r = [r["dpi_ratio_csd_over_lfp_whitened"] for r in ns]
    axC.plot(lcs, raw_r, "o-", color=C_EXC, ms=3.5, label="Unwhitened SNR ratio")
    axC.plot(lcs, dpi_r, "s-", color=C_LFP, ms=3.5, label="Whitened DPI ratio (≤ 1)")
    axC.axhline(1.0, color="#263238", ls="--", lw=0.8)
    axC.axvline(0.2005, color="#78909c", ls=":", lw=0.8)
    axC.text(0.22, 1.15, "ℓ_c* = 0.2005 mm", fontsize=6.4, color="#37474f")
    axC.set_xlabel("Noise correlation length ℓ_c (mm)")
    axC.set_ylabel("SNR_CSD / SNR_LFP")
    axC.set_title("Covariance-aware DPI & crossover")
    axC.legend(frameon=False, loc="upper left", fontsize=6.2)
    panel_label(axC, "C")

    # D: Physical constraint funnel
    axD = fig.add_subplot(gs[1, 1])
    stages = ["Full dipole grid", "LFP match (r ≥ 0.60)", "Phys. coherence\n(|ξ| ≤ 0.40)"]
    counts = [1512, 24, 4]
    bars = axD.bar([0, 1, 2], counts, color=["#90a4ae", C_LFP, C_SST], width=0.52)
    axD.set_yscale("log")
    axD.set_ylim(1, 4000)
    axD.set_xticks([0, 1, 2])
    axD.set_xticklabels(stages, fontsize=6.8)
    axD.set_ylabel("Admissible configs (log)")
    axD.set_title("Constraint funnel (1,512 → 24 → 4)")
    for b, v in zip(bars, counts):
        axD.text(b.get_x() + b.get_width() / 2, v * 1.18, f"{v}", ha="center", fontsize=7.0, fontweight="bold")
    panel_label(axD, "D")

    fig.savefig(OUT_DIR / "fig6_source_identifiability_and_csd.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 7: Standalone Bastos Fig. 6-Style Integrative Synthesis Figure
# ---------------------------------------------------------------------------
def make_fig7() -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 8)
    ax.axis("off")
    ax.set_title("Circuit generation of oscillations versus extracellular LFP expression", fontsize=9.0, fontweight="bold", pad=6)

    # Left and right panels inside unified cortical depth frame
    for x0, w, title_txt, bg_ec in [
        (0.2, 5.5, "1. Circuit generation of laminar oscillations", C_EXC),
        (6.3, 5.5, "2. Extracellular field expression & measurement", C_LFP),
    ]:
        ax.add_patch(FancyBboxPatch((x0, 0.2), w, 7.4, boxstyle="round,pad=0.1", facecolor="#fafafa", edgecolor=bg_ec, lw=1.0))
        ax.text(x0 + w / 2, 7.25, title_txt, fontsize=7.0, fontweight="bold", ha="center", color=bg_ec)

    for lname, y0, h, col in [("L2/3", 4.9, 1.9, "#eef5fc"), ("L4", 2.7, 1.9, "#f5f7f9"), ("L5/6", 0.5, 1.9, "#fdf3eb")]:
        ax.add_patch(FancyBboxPatch((0.4, y0), 5.1, h, boxstyle="round,pad=0.06", facecolor=col, edgecolor="#cfd8dc", lw=0.6))
        ax.add_patch(FancyBboxPatch((6.5, y0), 5.1, h, boxstyle="round,pad=0.06", facecolor=col, edgecolor="#cfd8dc", lw=0.6))
        ax.text(0.55, y0 + h / 2, lname, fontsize=6.8, fontweight="bold", va="center", color="#263238")

    # Left: Circuit generation (pyramidal cells, PV, SST, gamma & alpha/beta waves)
    draw_pyramidal(ax, 2.0, 5.3, 6.5, scale=0.7, color=C_EXC)
    draw_pyramidal(ax, 2.0, 3.1, 4.3, scale=0.7, color=C_EXC)
    draw_pyramidal(ax, 2.0, 0.9, 2.1, scale=0.7, color=C_EXC)
    draw_interneuron(ax, 3.2, 5.3, C_PV, r=0.22)
    draw_interneuron(ax, 3.2, 6.2, C_SST, r=0.22)
    ax.add_patch(FancyArrowPatch((2.35, 3.4), (2.35, 5.2), arrowstyle="-|>", mutation_scale=8, lw=1.7, color=C_EXC))
    ax.text(4.3, 5.8, "Somatic FF:\nγ amplification\n(40–100 Hz)", fontsize=6.2, ha="center", va="center", color=C_EXC, fontweight="bold")
    ax.text(4.3, 3.6, "Dendritic SST:\npassive RC favors\nlow-freq gating", fontsize=6.2, ha="center", va="center", color=C_SST, fontweight="bold")
    ax.text(4.3, 1.4, "Deep L5/6:\nα/β rhythm\n(10–30 Hz)", fontsize=6.2, ha="center", va="center", color="#37474f", fontweight="bold")

    # Right: Extracellular field expression (apical return, probe, reference, identifiability)
    draw_pyramidal(ax, 7.3, 0.9, 6.4, scale=0.85, color=C_LFP)
    ax.add_patch(FancyArrowPatch((7.3, 1.3), (7.3, 6.0), arrowstyle="-|>", mutation_scale=8, lw=1.6, color=C_LFP))
    ax.plot([8.35, 8.35], [0.7, 6.6], color="#37474f", lw=2.0)
    for zk in np.linspace(0.9, 6.4, 12):
        ax.add_patch(Circle((8.35, zk), 0.09, facecolor="#ffd54f", edgecolor="#37474f", lw=0.5, zorder=6))
    ax.text(10.1, 5.8, "Electrode ref. φ_ref\ndominates r_αβ\nprofile correlation", fontsize=6.1, ha="center", va="center", color=C_RED, fontweight="bold")
    ax.text(10.1, 3.6, "Extended apical return\nshapes deep α/β\nLFP expression", fontsize=6.1, ha="center", va="center", color=C_LFP, fontweight="bold")
    ax.text(10.1, 1.4, "Sub-grid nullspace\n(dim ker = 19) &\nLFP–CSD DPI bound", fontsize=6.1, ha="center", va="center", color="#263238", fontweight="bold")

    fig.savefig(OUT_DIR / "fig7_integrative_model.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    make_fig7()
    print("GENERATED_7_LANSA_V2_4_FIGURES")


if __name__ == "__main__":
    main()
