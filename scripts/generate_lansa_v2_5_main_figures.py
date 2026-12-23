#!/usr/bin/env python3
"""Generate the seven upgraded biological figures for LANSA v2.5.

Reads only existing sealed JSON and NPZ artifacts (zero new simulations)
and produces print-sized (7.2 in wide, 300 dpi, optimized PNG) figures aligned
with Bastos et al. (2020) and Herrera et al. (2026) visual grammar.
"""
from __future__ import annotations

import json
import pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Polygon, Arc
from scipy.signal import welch

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "paper" / "_archive" / "jomission_lansa_v2_5" / "figures"

C_EXC = "#c62828"   # Pyramidal / Excitatory
C_PV = "#1565c0"    # Parvalbumin (PV) basket
C_SST = "#2e7d32"   # Somatostatin (SST) Martinotti
C_EMP = "#111111"   # Empirical macaque target
C_PROXY = "#ef6c00" # Synaptic current proxy
C_LFP = "#1565c0"   # Biophysical forward LFP
C_CSD = "#00838f"   # 1D CSD
C_RED = "#d32f2f"   # Negative / null / highlight

PNG_KW = {"dpi": 300, "bbox_inches": "tight", "pil_kwargs": {"optimize": True}}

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
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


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
    """Draw a cortical pyramidal neuron with soma, basal dendrites, apical trunk, and tuft."""
    w = 0.26 * scale
    h = 0.40 * scale
    tri = Polygon([(x - w, y_soma - h * 0.5), (x + w, y_soma - h * 0.5), (x, y_soma + h * 0.7)],
                  closed=True, facecolor=color, edgecolor="white", lw=0.6, alpha=alpha, zorder=4)
    ax.add_patch(tri)
    # Basal dendrites
    ax.plot([x - w * 0.8, x - w * 1.6], [y_soma - h * 0.45, y_soma - h * 0.85], color=color, lw=0.9 * scale, alpha=alpha, zorder=3)
    ax.plot([x + w * 0.8, x + w * 1.6], [y_soma - h * 0.45, y_soma - h * 0.85], color=color, lw=0.9 * scale, alpha=alpha, zorder=3)
    # Apical trunk + oblique & tuft branches
    ax.plot([x, x], [y_soma + h * 0.65, y_tuft], color=color, lw=1.5 * scale, alpha=alpha, zorder=3)
    ymid = y_soma + 0.45 * (y_tuft - y_soma)
    ax.plot([x, x - 0.28 * scale], [ymid, ymid + 0.18 * scale], color=color, lw=0.85 * scale, alpha=alpha, zorder=3)
    ax.plot([x, x + 0.28 * scale], [ymid, ymid + 0.18 * scale], color=color, lw=0.85 * scale, alpha=alpha, zorder=3)
    ax.plot([x, x - 0.42 * scale], [y_tuft - 0.22 * scale, y_tuft + 0.16 * scale], color=color, lw=1.05 * scale, alpha=alpha, zorder=3)
    ax.plot([x, x + 0.42 * scale], [y_tuft - 0.22 * scale, y_tuft + 0.16 * scale], color=color, lw=1.05 * scale, alpha=alpha, zorder=3)
    ax.plot([x - 0.18 * scale, x - 0.35 * scale], [y_tuft - 0.04 * scale, y_tuft + 0.22 * scale], color=color, lw=0.8 * scale, alpha=alpha, zorder=3)
    ax.plot([x + 0.18 * scale, x + 0.35 * scale], [y_tuft - 0.04 * scale, y_tuft + 0.22 * scale], color=color, lw=0.8 * scale, alpha=alpha, zorder=3)


def draw_pv_basket(ax, x: float, y: float, x_target: float, scale: float = 1.0,
                   color: str = C_PV, label: str = "") -> None:
    """Draw a multipolar PV basket interneuron with local dendrites and perisomatic basket terminals."""
    r = 0.16 * scale
    # Multipolar soma (hexagon-like polygon)
    angles = np.linspace(0, 2 * np.pi, 7)[:-1]
    pts = [(x + r * np.cos(a), y + r * 1.15 * np.sin(a)) for a in angles]
    ax.add_patch(Polygon(pts, closed=True, facecolor=color, edgecolor="white", lw=0.5, zorder=5))
    # Local multipolar dendrites
    for ang in [0.6, 2.5, 3.8, 5.6]:
        ax.plot([x, x + 0.36 * scale * np.cos(ang)], [y, y + 0.36 * scale * np.sin(ang)],
                color=color, lw=0.85 * scale, zorder=4)
    # Horizontal axon + perisomatic basket terminal branches around target soma
    ax.plot([x - r, x_target + 0.28 * scale], [y, y], color=color, lw=1.15 * scale, zorder=4)
    for dy, rad in [(0.16, 0.22), (0.0, 0.20), (-0.16, 0.22)]:
        ax.plot([x_target + 0.28 * scale, x_target + rad * scale], [y, y + dy * scale],
                color=color, lw=0.95 * scale, zorder=5)
        ax.add_patch(Circle((x_target + rad * scale, y + dy * scale), 0.045 * scale,
                            facecolor=color, edgecolor="white", lw=0.3, zorder=6))
    if label:
        ax.text(x, y - 0.42 * scale, label, fontsize=5.8, ha="center", va="top", color=color, fontweight="bold")


def draw_sst_martinotti(ax, x: float, y_soma: float, x_target: float, y_apical: float,
                        scale: float = 1.0, color: str = C_SST, label: str = "") -> None:
    """Draw an ovoid SST Martinotti interneuron with ascending axon and apical-tuft arbor."""
    r = 0.15 * scale
    # Ovoid/bitufted soma
    t = np.linspace(0, 2 * np.pi, 24)
    pts = [(x + 0.85 * r * np.cos(ti), y_soma + 1.25 * r * np.sin(ti)) for ti in t]
    ax.add_patch(Polygon(pts, closed=True, facecolor=color, edgecolor="white", lw=0.5, zorder=5))
    # Bitufted local dendrites
    ax.plot([x, x - 0.18 * scale], [y_soma - r, y_soma - 0.36 * scale], color=color, lw=0.8 * scale, zorder=4)
    ax.plot([x, x + 0.18 * scale], [y_soma - r, y_soma - 0.36 * scale], color=color, lw=0.8 * scale, zorder=4)
    # Ascending Martinotti axon + horizontal L1/apical tuft arborization
    ax.plot([x, x], [y_soma + r, y_apical], color=color, lw=1.15 * scale, ls="-", zorder=4)
    ax.plot([x, x_target + 0.18 * scale], [y_apical, y_apical], color=color, lw=1.1 * scale, zorder=4)
    for dx, dy in [(0.35, 0.16), (0.05, 0.22), (-0.22, 0.14)]:
        ax.plot([x_target + 0.22 * scale, x_target + dx * scale], [y_apical, y_apical + dy * scale],
                color=color, lw=0.85 * scale, zorder=5)
        ax.add_patch(Circle((x_target + dx * scale, y_apical + dy * scale), 0.045 * scale,
                            facecolor=color, edgecolor="white", lw=0.3, zorder=6))
    if label:
        ax.text(x, y_soma - 0.42 * scale, label, fontsize=5.8, ha="center", va="top", color=color, fontweight="bold")


# ---------------------------------------------------------------------------
# Figure 1: Phenomenon & Conceptual Cellular Cortical Column Anatomy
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

    fig = plt.figure(figsize=(7.2, 5.5))
    gs_top = fig.add_gridspec(1, 2, top=0.93, bottom=0.58, left=0.09, right=0.97, width_ratios=[1.3, 1.0], wspace=0.35)
    gs_bot = fig.add_gridspec(1, 1, top=0.45, bottom=0.04, left=0.04, right=0.97)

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

    # C: Conceptual cellular cortical column anatomy (explicitly not reconstructed morphology)
    axC = fig.add_subplot(gs_bot[0, 0])
    axC.set_xlim(0, 12)
    axC.set_ylim(0, 10.2)
    axC.axis("off")
    axC.set_title(
        "Conceptual cellular microcircuit & recording geometry (N = 14,251; not explicit simulated morphology)",
        fontsize=8.0, fontweight="bold", pad=4,
    )

    layer_bands = [
        ("L2/3\n(Superficial)", 6.7, 2.8, "#eef5fc"),
        ("L4\n(Granular)",      3.6, 2.8, "#f5f7f9"),
        ("L5/6\n(Deep)",        0.5, 2.8, "#fdf3eb"),
    ]
    for lname, y0, h, bg in layer_bands:
        axC.add_patch(FancyBboxPatch((1.3, y0), 8.2, h, boxstyle="round,pad=0.08", facecolor=bg, edgecolor="#b0bec5", lw=0.7))
        axC.text(0.15, y0 + h / 2, lname, fontsize=7.0, fontweight="bold", va="center", ha="left", color="#263238")

    # Pyramidal neurons with basal, oblique, and apical tufts spanning layers
    draw_pyramidal(axC, 3.0, 7.30, 9.15, scale=0.82, color=C_EXC)
    draw_pyramidal(axC, 3.0, 4.20, 6.05, scale=0.82, color=C_EXC)
    draw_pyramidal(axC, 3.0, 1.15, 8.75, scale=0.92, color=C_EXC)

    # Recognizable PV basket (perisomatic) & SST Martinotti (ascending axon to apical tuft)
    for yc_s, yc_d, lname in [(7.30, 8.95, "L2/3"), (4.20, 5.85, "L4"), (1.15, 2.80, "L5/6")]:
        draw_pv_basket(axC, 5.05, yc_s, x_target=3.0, scale=0.85, color=C_PV,
                       label=("PV basket\n(perisomatic)" if lname == "L5/6" else ""))
        draw_sst_martinotti(axC, 6.75, yc_s + 0.15, x_target=3.0, y_apical=yc_d, scale=0.85, color=C_SST,
                            label=("SST Martinotti\n(apical tuft)" if lname == "L5/6" else ""))

    # Feedforward / feedback arrows + external drive + Kirchhoff box
    axC.add_patch(FancyArrowPatch((2.05, 4.55), (2.05, 7.15), arrowstyle="-|>", mutation_scale=8, lw=1.35, color="#b71c1c"))
    axC.text(1.45, 5.85, "FF", fontsize=6.4, color="#b71c1c", fontweight="bold")
    axC.add_patch(FancyArrowPatch((3.95, 7.05), (3.95, 4.65), arrowstyle="-|>", mutation_scale=8, lw=1.1, ls=":", color="#455a64"))
    axC.text(4.08, 5.85, "FB", fontsize=6.4, color="#455a64", fontweight="bold")
    axC.text(8.35, 8.15, "External Poisson\ninput (4 Hz, p·N_E)\nonto Exc & PV", fontsize=6.1, ha="center", va="center",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#fffde7", edgecolor="#fbc02d", lw=0.7))
    axC.text(8.35, 2.0, "Two-comp. Exc:\nI_{m,s} + I_{m,d} = 0\n(Kirchhoff closed)", fontsize=6.1, ha="center", va="center",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#e3f2fd", edgecolor=C_LFP, lw=0.7))

    # 21-contact laminar probe
    axC.plot([10.35, 10.35], [0.7, 9.3], color="#37474f", lw=2.2)
    for zk in np.linspace(0.9, 9.1, 15):
        axC.add_patch(Circle((10.35, zk), 0.10, facecolor="#ffd54f", edgecolor="#37474f", lw=0.5, zorder=6))
    axC.text(10.8, 5.0, "21-contact\nlaminar probe\n(0.05 mm)\nφ(z_k, t)", fontsize=6.4, va="center", color="#263238")

    panel_label(axC, "C", x=0.0, y=1.04)
    fig.savefig(OUT_DIR / "fig1_phenomenon_and_anatomy.png", **PNG_KW)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: Laminar Spiking, Synaptic Current Proxy, and Multi-Seed Spectra
# ---------------------------------------------------------------------------
def make_fig2() -> None:
    z1 = np.load(ROOT / "results/laminar_e2/t8_ref_n4000_s1_T8.npz", allow_pickle=True)
    lfp = z1["lfp_pA"]

    fig = plt.figure(figsize=(7.2, 7.0))
    gs_top = fig.add_gridspec(1, 2, top=0.94, bottom=0.63, left=0.09, right=0.98, width_ratios=[1.35, 1.0], wspace=0.28)
    gs_bot = fig.add_gridspec(3, 4, top=0.495, bottom=0.07, left=0.09, right=0.98, hspace=0.42, wspace=0.33)

    # A: Sampled raster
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

    # B: Recurrent synaptic current proxy traces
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
                panel_label(ax, "C", x=-0.35, y=1.22)
    fig.text(0.54, 0.558, "Population firing-rate spectra (mean ± SEM, n = 3 seeds; individual seeds & common-scale power in Fig. S9)",
             ha="center", fontsize=6.7, color="#37474f")

    fig.savefig(OUT_DIR / "fig2_spiking_and_laminar_spectra.png", **PNG_KW)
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
    axA.add_patch(FancyBboxPatch((0.2, 0.3), 5.3, 4.2, boxstyle="round,pad=0.1", facecolor="#fff8e1", edgecolor=C_PROXY, lw=0.9))
    axA.text(2.85, 4.1, "Synaptic current proxy (point neurons)", fontsize=7.4, fontweight="bold", ha="center", color="#e65100")
    draw_pyramidal(axA, 1.8, 1.3, 2.5, scale=0.8, color=C_PROXY)
    axA.text(4.0, 2.3, "Local scalar:\n|I_AMPA| + |I_GABA|\n• No return currents\n• No distance decay\n• No electrode reference",
             fontsize=6.3, va="center", ha="center", color="#37474f")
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
        im = ax.pcolormesh(f_sub, depths, mdata, shading="auto", cmap="viridis", vmin=0.45, vmax=0.95)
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

    # E: Alpha/beta depth profile collapse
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
    axF.set_xlim(0, 0.86)
    axF.set_title("324-config dendritic factorial (0/324 pass; maps: Fig. S12)", fontsize=7.8)
    for b, v in zip(bars, etas):
        axF.text(v + 0.015, b.get_y() + b.get_height() / 2, f"{v:.4f}", va="center", fontsize=6.7)
    max_ref = n0c["central_falsifier"]["admissible_dendritic_324"]["max_r_ab_by_reference"]
    axF.text(
        0.34, 0.22,
        f"Max r_αβ by reference:\n• Unipolar ∞: {max_ref['unipolar_inf']:.3f}\n• 200 μm guide: {max_ref['ref_guide_tube_200um']:.3f}\n• 0 μm pia: {max_ref['ref_pia_0um']:.3f}",
        transform=axF.transAxes, fontsize=6.3,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#f5f5f5", edgecolor="#cfd8dc"),
    )
    panel_label(axF, "F", x=-0.14, y=1.14)

    fig.savefig(OUT_DIR / "fig3_measurement_models_and_lfp_divergence.png", **PNG_KW)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 4: Compartment-Specific Perturbations (Frequency-Resolved + Hypothesis)
# ---------------------------------------------------------------------------
def draw_perturbation_cell(ax, mode: str) -> None:
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    for lname, y0, h, bg in [("L2/3", 6.6, 2.8, "#eef5fc"), ("L4", 3.5, 2.8, "#f6f8fa"), ("L5/6", 0.4, 2.8, "#fdf3eb")]:
        ax.add_patch(FancyBboxPatch((1.3, y0), 8.2, h, boxstyle="round,pad=0.08", facecolor=bg, edgecolor="#cfd8dc", lw=0.6))
        ax.text(0.1, y0 + h / 2, lname, fontsize=6.6, fontweight="bold", va="center", color="#263238")

    if mode == "sst_shift":
        draw_pyramidal(ax, 3.8, 7.2, 9.0, scale=0.75, color=C_EXC)
        draw_sst_martinotti(ax, 7.2, 7.2, 3.8, 8.85, scale=0.85, color=C_SST)
        ax.add_patch(FancyArrowPatch((6.8, 7.2), (4.3, 7.2), arrowstyle="-|>", mutation_scale=8, lw=1.5, color=C_SST))
        ax.text(5.7, 5.0, "Dend → Soma\nSST shift", fontsize=6.1, ha="center", va="center", color=C_SST, fontweight="bold")
    elif mode == "somatic_ff":
        draw_pyramidal(ax, 3.0, 7.1, 9.0, scale=0.72, color=C_EXC)
        draw_pyramidal(ax, 3.0, 4.0, 5.9, scale=0.70, color=C_EXC)
        ax.add_patch(FancyArrowPatch((3.65, 4.4), (3.65, 7.1), arrowstyle="-|>", mutation_scale=9, lw=2.0, color=C_EXC))
        ax.text(7.1, 6.2, "L4 → L2/3\nsomatic FF", fontsize=5.8, ha="center", va="center", color=C_EXC, fontweight="bold")
    elif mode == "dend_fb":
        draw_pyramidal(ax, 3.3, 4.0, 6.1, scale=0.75, color=C_EXC)
        draw_pyramidal(ax, 3.3, 7.2, 8.8, scale=0.68, color="#78909c")
        ax.add_patch(FancyArrowPatch((4.0, 7.2), (3.6, 6.0), arrowstyle="-|>", mutation_scale=9, lw=1.8, color="#6a1b9a"))
        ax.text(7.0, 5.2, "Apical FB\n→ L4 dend", fontsize=6.0, ha="center", va="center", color="#6a1b9a", fontweight="bold")
    elif mode == "sst_drive":
        draw_pyramidal(ax, 3.8, 7.1, 9.0, scale=0.75, color=C_EXC)
        draw_sst_martinotti(ax, 7.2, 7.3, 3.8, 8.85, scale=0.85, color=C_SST)
        ax.text(7.2, 6.4, "+700 pA", fontsize=6.0, ha="center", color="#000000", fontweight="bold")


def make_fig4() -> None:
    s1 = load_json("results/lansa_nulls/cl1_tier3_stage1/stage1_summary.json")
    s2a = load_json("results/lansa_nulls/cl1_tier3_stage2a/stage2a_summary.json")
    sr = load_json("results/lansa_nulls/cl1_tier3_stage2b_residuals/stage2b_residuals_summary.json")

    fig = plt.figure(figsize=(7.2, 6.9))
    gs = fig.add_gridspec(2, 4, width_ratios=[0.74, 1.28, 0.74, 1.28], hspace=0.46, wspace=0.42)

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

    # B: Frequency-resolved feedforward transfer |G_{L4->L2/3}(f)| (n=8 seeds)
    axB_sch = fig.add_subplot(gs[0, 2])
    draw_perturbation_cell(axB_sch, "somatic_ff")
    panel_label(axB_sch, "B", x=-0.08, y=1.08)

    axB = fig.add_subplot(gs[0, 3])
    f_m = np.asarray(s1["per_arm_runs"]["A0_B0_C0"][0]["freq_transfer"]["F_M_hz"], dtype=float)
    g_dend = np.asarray([r["freq_transfer"]["abs_G_MS_by_f"] for r in s1["per_arm_runs"]["A0_B0_C0"]], dtype=float)
    g_soma = np.asarray([r["freq_transfer"]["abs_G_MS_by_f"] for r in s1["per_arm_runs"]["A1_B0_C0"]], dtype=float)
    axB.axvspan(10, 30, color="#e3f2fd", alpha=0.55, zorder=0)
    axB.axvspan(50, 100, color="#ffebee", alpha=0.55, zorder=0)
    m_d, se_d = g_dend.mean(axis=0), g_dend.std(axis=0, ddof=1) / np.sqrt(len(g_dend))
    m_s, se_s = g_soma.mean(axis=0), g_soma.std(axis=0, ddof=1) / np.sqrt(len(g_soma))
    axB.plot(f_m, m_d, "o--", color="#607d8b", ms=3.0, lw=1.2, label="Dendritic FF")
    axB.fill_between(f_m, m_d - se_d, m_d + se_d, color="#607d8b", alpha=0.18)
    axB.plot(f_m, m_s, "s-", color=C_EXC, ms=3.2, lw=1.4, label="Somatic FF")
    axB.fill_between(f_m, m_s - se_s, m_s + se_s, color=C_EXC, alpha=0.20)
    axB.set_xlim(8, 100)
    y_top = float(np.max(m_s + se_s)) * 1.14
    axB.set_ylim(0, max(0.55, y_top))
    axB.set_xlabel("Frequency (Hz)")
    axB.set_ylabel("|G_{L4→L2/3}(f)| (a.u.)")
    axB.set_title("Sim. (n=8): 4.98× γ (p=0.0156)", fontsize=7.8)
    axB.legend(frameon=False, loc="upper right", fontsize=5.8)
    axB.text(78, 0.36, "γ: 4.98×\n(Fig. S18)", fontsize=6.0, color=C_EXC, fontweight="bold", ha="center")

    # C: Simulation — current-source decomposition (Dendritic FB)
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
    axC.text(0.36, 0.68, "Dend FB ΔG = −0.216\n(p=0.0234, no flip;\nFigs. S19, S21)", transform=axC.transAxes,
             fontsize=5.9, bbox=dict(boxstyle="round,pad=0.22", facecolor="#f5f5f5", edgecolor="#cfd8dc"))

    # D: Separated Simulation Null (top) vs Analytical Admittance Hypothesis (bottom)
    axD_sch = fig.add_subplot(gs[1, 2])
    draw_perturbation_cell(axD_sch, "sst_drive")
    panel_label(axD_sch, "D", x=-0.08, y=1.08)

    gs_d = gs[1, 3].subgridspec(2, 1, hspace=0.58)
    axD1 = fig.add_subplot(gs_d[0, 0])
    p2a = s2a["per_seed_2x2_arrays"]
    r_a0 = np.asarray(p2a["A0_B0_C1_G_MS"], dtype=float) / np.asarray(p2a["A0_B0_C0_G_MS"], dtype=float)
    r_a1 = np.asarray(p2a["A1_B0_C1_G_MS"], dtype=float) / np.asarray(p2a["A1_B0_C0_G_MS"], dtype=float)
    axD1.bar([0, 1], [r_a0.mean(), r_a1.mean()],
             yerr=[r_a0.std(ddof=1) / np.sqrt(len(r_a0)), r_a1.std(ddof=1) / np.sqrt(len(r_a1))],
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
    axD2.text(56, 14, "80 Hz: 7.2%", fontsize=6.0, color="#37474f")
    axD2.set_xlim(5, 100)
    axD2.set_ylim(0, 56)
    axD2.set_xlabel("Freq (Hz)", fontsize=6.6)
    axD2.set_ylabel("Shunt (%)", fontsize=6.6)
    axD2.set_title("Analytical: ωC_d bypass (Fig. S20)", fontsize=7.0, fontweight="bold")

    fig.savefig(OUT_DIR / "fig4_compartment_perturbations.png", **PNG_KW)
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

    # A: Physical schematic of pyramidal current-source configurations
    axA = fig.add_subplot(gs[0, 0])
    axA.set_xlim(0, 10)
    axA.set_ylim(0.45, -0.65)
    axA.axhline(-0.20, color="#cfd8dc", ls="--", lw=0.7)
    axA.axhline(0.15, color="#cfd8dc", ls="--", lw=0.7)
    axA.set_xticks([2.2, 5.2, 8.0])
    axA.set_xticklabels(["2-pt\ndipole", "L_ap =\n0.30 mm", "L_ap =\n1.00 mm"], fontsize=6.8)
    axA.set_ylabel("Depth rel. L4 (mm)")
    axA.set_title("Pyramidal source configurations")
    axA.plot([2.2, 2.2], [0.30, 0.0], color="#78909c", lw=2.0)
    axA.scatter([2.2], [0.30], s=45, color=C_RED, zorder=5)
    axA.scatter([2.2], [0.00], s=45, color=C_LFP, zorder=5)
    axA.text(2.2, -0.10, "+I_0", fontsize=6.0, ha="center", color=C_LFP)
    axA.text(2.2, 0.39, "−I_0", fontsize=6.0, ha="center", color=C_RED)
    axA.add_patch(FancyBboxPatch((4.85, 0.0), 0.7, 0.28, boxstyle="round,pad=0.01", facecolor="#bbdefb", edgecolor=C_LFP, lw=1.0))
    axA.scatter([5.2], [0.30], s=50, color=C_RED, zorder=5)
    axA.text(5.2, -0.06, "+I_0/L_ap", fontsize=5.8, ha="center", color=C_LFP)
    axA.add_patch(FancyBboxPatch((7.65, -0.60), 0.7, 0.88, boxstyle="round,pad=0.01", facecolor="#c8e6c9", edgecolor=C_SST, lw=1.0))
    axA.scatter([8.0], [0.30], s=50, color=C_RED, zorder=5)
    axA.text(8.0, 0.39, "L5/6 sink", fontsize=5.8, ha="center", color=C_RED)
    panel_label(axA, "A")

    # B: Resulting normalized alpha/beta depth profiles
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

    # D: Cross-area attainability WITHOUT bars past physical |xi|=1.0 + Chen 2023 inset
    axD = fig.add_subplot(gs[1, 1])
    per_area = het["coherence_attainability_gamma_0p20"]["per_area"]
    areas_ord = sorted(per_area.keys(), key=lambda a: (9.9 if per_area[a]["xi_req_abs"] is None else per_area[a]["xi_req_abs"], -per_area[a]["r_max"]))
    y_a = np.arange(len(areas_ord))
    axD.axvline(0.40, color="#455a64", ls="--", lw=0.8)
    axD.axvline(1.00, color="#111111", ls="-", lw=0.9)
    axD.text(0.42, 4.4, "|ξ| ≤ 0.40\n(6/11)", fontsize=5.8, color="#37474f")
    axD.text(1.03, 8.15, "Physical |ξ|=1.0", fontsize=5.4, color="#111111", ha="left", va="center")
    for i, a in enumerate(areas_ord):
        v = per_area[a]["xi_req_abs"]
        rmax = per_area[a]["r_max"]
        if v is None:
            axD.plot(1.03, i, "x", color=C_RED, ms=5.5, mew=1.6, zorder=5)
            axD.text(1.07, i, f"unatt. (r={rmax:.2f})", va="center", fontsize=5.5, color=C_RED, fontweight="bold")
        else:
            col = C_SST if v == 0.0 else (C_LFP if v <= 0.40 else C_PROXY)
            axD.barh(i, v, color=col, height=0.60)
            if v == 0.0:
                axD.text(0.03, i, "0.0 (incoh.)", va="center", fontsize=5.6, color=C_SST)
    axD.invert_yaxis()
    axD.set_yticks(y_a)
    axD.set_yticklabels(areas_ord, fontsize=6.4)
    axD.set_xlim(0, 1.48)
    axD.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axD.set_xlabel("Required coherence |ξ|_req")
    axD.set_title("Cross-area attainability (Figs. S23–S25)")
    ins = axD.inset_axes([0.55, 0.50, 0.40, 0.40])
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

    fig.savefig(OUT_DIR / "fig5_apical_geometry_and_macaque_areas.png", **PNG_KW)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 6: Inverse-Problem, Current-Source Profiles, and Noise Bounds
# ---------------------------------------------------------------------------
def make_fig6() -> None:
    ni = load_json("results/anatomy/lansa_noise_and_identifiability.json")
    het = load_json("results/anatomy/lansa_heterogeneity_and_coherence.json")

    fig = plt.figure(figsize=(7.2, 5.4))
    gs = fig.add_gridspec(2, 2, hspace=0.44, wspace=0.36)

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

    # B: Split-sink non-uniqueness in LFP vs 1D CSD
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

    # D: Actual transmembrane current-source profiles (funnel moved to Fig. S26D)
    axD = fig.add_subplot(gs[1, 1])
    z_sub = np.linspace(-0.6, 0.4, 41)
    K_under = 1.0 / (4 * np.pi * sigma * np.sqrt((z_c[:, None] - z_sub[None, :])**2 + r0**2))
    u_sub, _, _ = np.linalg.svd(np.ones((41, 1)), full_matrices=True)
    Q_sub = u_sub[:, 1:]
    _, _, vt_sub = np.linalg.svd(K_under @ Q_sub, full_matrices=True)
    i_silent = Q_sub @ vt_sub[-1]
    i_silent = i_silent / np.max(np.abs(i_silent))

    i_A = np.zeros_like(z_sub)
    ret_mask = (z_sub >= 0.0) & (z_sub < 0.30)
    i_A[ret_mask] = 1.0 / ret_mask.sum()
    i_A[np.argmin(np.abs(z_sub - 0.30))] -= 1.0
    i_A = i_A / np.max(np.abs(i_A))

    i_B = np.zeros_like(z_sub)
    i_B[ret_mask] = 1.0 / ret_mask.sum()
    i_B[np.argmin(np.abs(z_sub - 0.25))] -= 0.5
    i_B[np.argmin(np.abs(z_sub - 0.35))] -= 0.5
    i_B = i_B / np.max(np.abs(i_A))

    axD.axvline(0.0, color="#90a4ae", lw=0.7)
    axD.plot(i_A, z_sub, color=C_LFP, lw=1.6, label="Mono sink I_A(z)")
    axD.plot(i_B, z_sub, color=C_RED, lw=1.4, ls="--", label="Split mimic I_B(z)")
    axD.plot(i_silent, z_sub, color=C_SST, lw=1.3, ls="-.", label="Silent mode (Φ=0)")
    axD.invert_yaxis()
    axD.axhline(-0.20, color="#cfd8dc", ls=":", lw=0.7)
    axD.axhline(0.15, color="#cfd8dc", ls=":", lw=0.7)
    axD.set_xlim(-1.15, 1.15)
    axD.set_xlabel("Normalized current I_m(z)")
    axD.set_ylabel("Depth rel. L4 (mm)")
    axD.set_title("Current-source & silent-mode profiles (Fig. S26)", fontsize=7.6)
    axD.legend(frameon=False, loc="upper left", fontsize=5.8)
    panel_label(axD, "D")

    fig.savefig(OUT_DIR / "fig6_source_identifiability_and_csd.png", **PNG_KW)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 7: True Integrative Biological Model with Epistemic Line/Badge Key
# ---------------------------------------------------------------------------
def make_fig7() -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.9))
    ax.set_xlim(0, 12.6)
    ax.set_ylim(-0.6, 8.2)
    ax.axis("off")
    ax.set_title("Integrative cortical model: circuit oscillation generation vs. extracellular LFP expression",
                 fontsize=8.6, fontweight="bold", pad=6)

    # Laminar background bands spanning the whole cortical column
    for lname, y0, h, col in [
        ("L1 / L2/3\n(Superficial)", 5.1, 2.3, "#eef5fc"),
        ("L4\n(Granular)",           2.8, 2.1, "#f5f7f9"),
        ("L5/6\n(Infragranular)",    0.5, 2.1, "#fdf3eb"),
    ]:
        ax.add_patch(FancyBboxPatch((1.35, y0), 10.95, h, boxstyle="round,pad=0.06", facecolor=col, edgecolor="#cfd8dc", lw=0.6))
        ax.text(0.15, y0 + h / 2, lname, fontsize=6.7, fontweight="bold", va="center", ha="left", color="#263238")

    # Left-center: cortical microcircuit cells (solid = demonstrated, dashed = analytical, dotted = prospective)
    draw_pyramidal(ax, 3.0, 5.45, 7.15, scale=0.68, color=C_EXC)
    draw_pyramidal(ax, 3.0, 3.15, 4.65, scale=0.68, color=C_EXC)
    draw_pyramidal(ax, 3.0, 0.90, 6.85, scale=0.78, color=C_LFP)  # Deep L5/6 pyramidal with extended apical trunk

    draw_pv_basket(ax, 4.7, 5.45, x_target=3.0, scale=0.72, color=C_PV)
    draw_sst_martinotti(ax, 5.85, 5.55, x_target=3.0, y_apical=6.95, scale=0.72, color=C_SST)
    draw_pv_basket(ax, 4.7, 1.05, x_target=3.0, scale=0.72, color=C_PV)
    draw_sst_martinotti(ax, 5.85, 1.15, x_target=3.0, y_apical=2.40, scale=0.72, color=C_SST)

    # Demonstrated (solid) somatic FF gamma pathway
    ax.add_patch(FancyArrowPatch((2.38, 3.45), (2.38, 5.35), arrowstyle="-|>", mutation_scale=8, lw=1.8, color=C_EXC))
    ax.text(1.78, 4.4, "Somatic FF\n4.98× γ\n(40–100 Hz)", fontsize=5.6, ha="center", va="center", color=C_EXC, fontweight="bold")

    # Demonstrated (solid) deep L5/6 alpha/beta rhythm
    ax.text(7.72, 1.45, "Deep L5/6 α/β rhythm\n(10–30 Hz)", fontsize=5.9, ha="center", va="center",
            color="#263238", bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#263238", lw=0.9))

    # Analytical (dashed) passive dendritic RC admittance explanation
    ax.text(7.72, 6.35, "Passive dendritic RC admittance:\nωC_d bypasses 80 Hz SST (7.2%)\nbut shunts 20 Hz (38.4%)",
            fontsize=5.8, ha="center", va="center", color=C_SST,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=C_SST, lw=0.9, ls="--"))
    ax.add_patch(FancyArrowPatch((5.85, 6.95), (4.5, 6.95), arrowstyle="-|>", mutation_scale=7, lw=1.1, ls="--", color=C_SST))

    # Analytical (dashed) Kirchhoff distributed apical return & probe field
    ax.add_patch(FancyArrowPatch((3.25, 1.25), (3.25, 6.65), arrowstyle="-|>", mutation_scale=8, lw=1.3, ls="--", color=C_LFP))
    ax.text(4.65, 3.85, "Deep sink (z_snk ≈ +0.30 mm)\n+ distributed apical return\n+I_0/L_ap (Kirchhoff closed)", fontsize=5.7, ha="center", va="center",
            color=C_LFP, bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor=C_LFP, lw=0.8, ls="--"))

    # Right: 21-contact laminar probe + reference + prospective biological hypothesis
    ax.plot([9.65, 9.65], [0.7, 7.2], color="#37474f", lw=2.1)
    for zk in np.linspace(0.9, 7.0, 12):
        ax.add_patch(Circle((9.65, zk), 0.085, facecolor="#ffd54f", edgecolor="#37474f", lw=0.5, zorder=6))
    ax.text(9.65, 7.45, "φ_ref (η²_R = 0.677)", fontsize=6.0, ha="center", color=C_RED, fontweight="bold")
    ax.add_patch(Circle((9.65, 7.2), 0.11, facecolor=C_RED, edgecolor="white", lw=0.5, zorder=7))

    ax.text(11.1, 4.1, "Sub-grid silent\nmodes (dim ker=19)\n& LFP–CSD DPI\n(ℓ_c* = 0.201 mm)",
            fontsize=5.8, ha="center", va="center", color="#263238",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#455a64", lw=0.9, ls="--"))

    ax.text(11.1, 1.55, "Prospective:\nMulti-comp. L5/6\ndendrites + Chen 2023\narea composition\n& coherence ξ",
            fontsize=5.8, ha="center", va="center", color="#6a1b9a",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#faf5ff", edgecolor="#6a1b9a", lw=1.0, ls=":"))

    # Explicit epistemic legend bar at bottom
    ax.plot([1.4, 1.95], [-0.25, -0.25], color="#263238", lw=1.6, ls="-")
    ax.text(2.05, -0.25, "Demonstrated (spiking sim.)", fontsize=6.1, va="center", color="#263238", fontweight="bold")
    ax.plot([5.55, 6.10], [-0.25, -0.25], color=C_LFP, lw=1.5, ls="--")
    ax.text(6.20, -0.25, "Analytical / reduced model", fontsize=6.1, va="center", color=C_LFP, fontweight="bold")
    ax.plot([9.45, 10.00], [-0.25, -0.25], color="#6a1b9a", lw=1.5, ls=":")
    ax.text(10.10, -0.25, "Prospective hypothesis", fontsize=6.1, va="center", color="#6a1b9a", fontweight="bold")

    fig.savefig(OUT_DIR / "fig7_integrative_model.png", **PNG_KW)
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
    print("GENERATED_7_LANSA_V2_5_MAIN_FIGURES")


if __name__ == "__main__":
    main()
