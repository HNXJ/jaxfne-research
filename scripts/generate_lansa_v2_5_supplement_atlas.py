#!/usr/bin/env python3
"""Generate the 26-figure Scientific Supplement Atlas (S1–S26) for LANSA v2.5.

Zero new spiking-network simulations: reads only retained empirical, simulation,
and analytical artifacts on disk, plus deterministic single-neuron AdEx2Comp
integration (S6) and exact linear cable / FFT replay from retained NPZ archives.
"""
from __future__ import annotations

import json
import pathlib
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle
from scipy.signal import welch, csd

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "paper" / "_archive" / "jomission_lansa_v2_5" / "supplement_figures"
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

C_EXC = "#c62828"
C_PV = "#1565c0"
C_SST = "#2e7d32"
C_EMP = "#111111"
C_PROXY = "#ef6c00"
C_LFP = "#1565c0"
C_CSD = "#00838f"
C_RED = "#d32f2f"

PNG_KW = {"dpi": 220, "bbox_inches": "tight", "pil_kwargs": {"optimize": True}}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 7.6,
    "axes.titlesize": 8.0,
    "axes.labelsize": 7.6,
    "xtick.labelsize": 6.8,
    "ytick.labelsize": 6.8,
    "legend.fontsize": 6.2,
    "axes.linewidth": 0.65,
    "lines.linewidth": 1.3,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def load_json(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def savefig(fig: plt.Figure, name: str) -> None:
    fig.savefig(OUT_DIR / name, **PNG_KW)
    plt.close(fig)


def add_layer_guides(ax, x_text: float | None = None, col: str = "white") -> None:
    for y in [-0.20, 0.15]:
        ax.axhline(y, color=col, ls="--", lw=0.6, alpha=0.8)
    if x_text is not None:
        ax.text(x_text, -0.40, "L2/3", color=col, fontsize=5.8, fontweight="bold", va="center")
        ax.text(x_text, -0.02, "L4", color=col, fontsize=5.8, fontweight="bold", va="center")
        ax.text(x_text, 0.28, "L5/6", color=col, fontsize=5.8, fontweight="bold", va="center")


def panel_lbl(ax, letter: str, x: float = -0.14, y: float = 1.06) -> None:
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=9.8, fontweight="bold", va="bottom", ha="left")


# ===========================================================================
# PART I — EMPIRICAL SPECTROLAMINAR ATLAS (S1–S4)
# ===========================================================================
def make_s01_to_s04() -> None:
    yd = load_json("docs/laminar_motif/data/lansa_lfp_Y.json")
    Y = np.asarray(yd["Y"], dtype=float)  # [21, 150, 11]
    depths = np.asarray(yd["axes"]["bin_center_rel_L4"], dtype=float)
    freqs = np.asarray(yd["axes"]["freq_hz"], dtype=float)
    areas = list(yd["axes"]["areas"])
    proto = Y.mean(axis=2)

    m_sl = (freqs >= 4) & (freqs <= 100)
    f_sl = freqs[m_sl]
    m_al = (freqs >= 8) & (freqs <= 14)
    m_be = (freqs >= 15) & (freqs <= 30)
    m_ab = (freqs >= 10) & (freqs <= 30)
    m_gm = (freqs >= 40) & (freqs <= 100)

    # S1: Schematic macaque cortical surface + empirical r_proto & crossover separation
    fig = plt.figure(figsize=(7.2, 4.3))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.0], wspace=0.48)
    axA = fig.add_subplot(gs[0, 0])
    axA.set_xlim(0, 10)
    axA.set_ylim(-0.3, 6.5)
    axA.axis("off")
    axA.set_title("Schematic macaque lateral cortex (not registered MRI)", fontsize=7.8, fontweight="bold")
    # Stylized brain outline
    t = np.linspace(0, 2 * np.pi, 100)
    bx = 5.0 + 4.1 * np.cos(t) - 0.35 * np.sin(2 * t)
    by = 3.2 + 2.3 * np.sin(t) + 0.25 * np.cos(t)
    axA.fill(bx, by, facecolor="#f5f5f5", edgecolor="#455a64", lw=1.2)
    coords = {
        "V1": (8.3, 2.7, C_SST), "V3": (7.4, 3.6, C_RED), "V4": (6.7, 2.5, C_PROXY),
        "MT": (6.2, 3.4, C_SST), "MST": (5.6, 4.0, C_SST), "TEO": (6.1, 1.8, C_SST),
        "LIP": (5.2, 4.7, C_PROXY), "7A": (4.5, 4.3, C_RED), "PMD": (3.2, 4.7, C_PROXY),
        "8A": (2.5, 3.7, C_LFP), "PFC": (1.6, 3.0, C_LFP),
    }
    for name, (cx, cy, col) in coords.items():
        axA.add_patch(Circle((cx, cy), 0.26, facecolor=col, edgecolor="white", lw=0.7, zorder=4))
        axA.text(cx, cy + 0.34, name, fontsize=6.4, ha="center", va="bottom", fontweight="bold", color="#263238")
    axA.text(5.0, 0.25, "Tier color: incoh. pass (green), phys. coh. (blue),\nextreme coh. (orange), unattainable (red)",
             fontsize=5.4, ha="center", va="center", color="#455a64")
    panel_lbl(axA, "A", x=-0.04, y=1.04)

    axB = fig.add_subplot(gs[0, 1])
    r_proto = [np.corrcoef(Y[:, m_ab, i].mean(axis=1), proto[:, m_ab].mean(axis=1))[0, 1] for i in range(11)]
    dz = [depths[np.argmax(Y[:, m_ab, i].mean(axis=1))] - depths[np.argmax(Y[:, m_gm, i].mean(axis=1))] for i in range(11)]
    y_i = np.arange(11)
    cols = [coords[a][2] for a in areas]
    axB.barh(y_i, r_proto, color=cols, height=0.6)
    axB.axvline(0.60, color="#111111", ls="--", lw=0.8)
    axB.invert_yaxis()
    axB.set_yticks(y_i)
    axB.set_yticklabels([f"{a} (Δz={d:+.2f})" for a, d in zip(areas, dz)], fontsize=6.2)
    axB.set_xlim(0, 1.05)
    axB.set_xlabel("α/β correlation with PROTO (r)")
    axB.set_title("Empirical area similarity to PROTO", fontsize=8.0, fontweight="bold")
    panel_lbl(axB, "B", x=-0.22, y=1.04)
    fig.suptitle("Supplementary Fig. S1 (Empirical): Macaque cortical areas & motif prevalence", fontsize=8.6, fontweight="bold", y=1.02)
    savefig(fig, "figS01_macaque_cortical_areas.png")

    # S2: 4x3 empirical SL maps across all 11 areas + PROTO
    fig, axes = plt.subplots(3, 4, figsize=(7.4, 5.8), sharex=True, sharey=True)
    panels = [("PROTO (mean)", proto)] + [(a, Y[:, :, i]) for i, a in enumerate(areas)]
    im = None
    for idx, (lbl, m_full) in enumerate(panels):
        ax = axes.flat[idx]
        im = ax.pcolormesh(f_sl, depths, m_full[:, m_sl], shading="auto", cmap="viridis", vmin=0.45, vmax=0.95)
        add_layer_guides(ax, x_text=(6.0 if idx == 0 else None))
        ax.set_title(lbl, fontsize=7.3, fontweight="bold")
        if idx % 4 == 0:
            ax.set_ylabel("Depth (mm)")
        if idx >= 8:
            ax.set_xlabel("Freq (Hz)")
    axes.flat[0].invert_yaxis()
    fig.subplots_adjust(right=0.90, hspace=0.28, wspace=0.14, top=0.90)
    cax = fig.add_axes([0.92, 0.14, 0.018, 0.72])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Relative power", fontsize=7.2)
    fig.suptitle("Supplementary Fig. S2 (Empirical): Spectrolaminar maps across 11 macaque areas & PROTO", fontsize=8.6, fontweight="bold")
    savefig(fig, "figS02_empirical_sl_maps_11areas.png")

    # S3: 4x3 area-specific alpha, beta, gamma depth profiles
    fig, axes = plt.subplots(3, 4, figsize=(7.4, 5.8), sharex=True, sharey=True)
    for idx, (lbl, m_full) in enumerate(panels):
        ax = axes.flat[idx]
        p_al = m_full[:, m_al].mean(axis=1)
        p_be = m_full[:, m_be].mean(axis=1)
        p_gm = m_full[:, m_gm].mean(axis=1)
        ax.plot(p_al, depths, color="#1e88e5", lw=1.2, ls="--", label="α (8–14)")
        ax.plot(p_be, depths, color="#0d47a1", lw=1.3, label="β (15–30)")
        ax.plot(p_gm, depths, color=C_EXC, lw=1.4, label="γ (40–100)")
        ax.axhline(-0.20, color="#cfd8dc", ls=":", lw=0.6)
        ax.axhline(0.15, color="#cfd8dc", ls=":", lw=0.6)
        ax.set_title(lbl, fontsize=7.3, fontweight="bold")
        if idx % 4 == 0:
            ax.set_ylabel("Depth (mm)")
        if idx >= 8:
            ax.set_xlabel("Norm. power")
        if idx == 0:
            ax.legend(frameon=False, loc="lower left", fontsize=5.3)
    axes.flat[0].invert_yaxis()
    fig.subplots_adjust(hspace=0.28, wspace=0.14, top=0.90)
    fig.suptitle("Supplementary Fig. S3 (Empirical): Alpha, beta, and gamma laminar depth profiles", fontsize=8.6, fontweight="bold")
    savefig(fig, "figS03_empirical_band_profiles_11areas.png")

    # S4: Peak depths, crossover separation, pairwise r_map, freq-resolved similarity
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.6))
    fig.subplots_adjust(hspace=0.40, wspace=0.35, top=0.90)
    ab_pk = [depths[np.argmax(Y[:, m_ab, i].mean(axis=1))] for i in range(11)]
    gm_pk = [depths[np.argmax(Y[:, m_gm, i].mean(axis=1))] for i in range(11)]
    x_a = np.arange(11)
    axes[0, 0].plot(x_a, ab_pk, "o-", color=C_PV, label="α/β peak")
    axes[0, 0].plot(x_a, gm_pk, "s-", color=C_EXC, label="γ peak")
    axes[0, 0].invert_yaxis()
    axes[0, 0].set_xticks(x_a)
    axes[0, 0].set_xticklabels(areas, rotation=45, ha="right", fontsize=6.0)
    axes[0, 0].set_ylabel("Peak depth rel. L4 (mm)")
    axes[0, 0].set_title("Band peak depths by area")
    axes[0, 0].legend(frameon=False, fontsize=6.0)
    panel_lbl(axes[0, 0], "A")

    # B: Crossover depth & separation
    sep = np.array(ab_pk) - np.array(gm_pk)
    axes[0, 1].bar(x_a, sep, color=[C_SST if s > 0.25 else C_RED for s in sep], width=0.6)
    axes[0, 1].axhline(0.0, color="#263238", lw=0.7)
    axes[0, 1].set_xticks(x_a)
    axes[0, 1].set_xticklabels(areas, rotation=45, ha="right", fontsize=6.0)
    axes[0, 1].set_ylabel("Δz = z_αβ − z_γ (mm)")
    axes[0, 1].set_title("Laminar peak separation")
    panel_lbl(axes[0, 1], "B")

    # C: 11x11 pairwise r_map matrix
    sim_mat = np.corrcoef(Y[:, m_sl, :].reshape(-1, 11).T)
    im_s = axes[1, 0].imshow(sim_mat, cmap="RdBu_r", vmin=-0.5, vmax=1.0)
    axes[1, 0].set_xticks(x_a)
    axes[1, 0].set_yticks(x_a)
    axes[1, 0].set_xticklabels(areas, rotation=45, ha="right", fontsize=5.8)
    axes[1, 0].set_yticklabels(areas, fontsize=5.8)
    axes[1, 0].set_title("Pairwise SL map correlation")
    fig.colorbar(im_s, ax=axes[1, 0], fraction=0.046, pad=0.03)
    panel_lbl(axes[1, 0], "C")

    # D: Frequency-resolved correlation against PROTO
    for i, a in enumerate(areas):
        rf = [np.corrcoef(Y[:, fi, i], proto[:, fi])[0, 1] for fi in range(len(freqs))]
        col = C_RED if a == "V3" else (C_PROXY if a == "7A" else (C_LFP if a == "V1" else "#90a4ae"))
        ls = "--" if a == "7A" else "-"
        lw = 1.4 if a in ("V3", "7A", "V1") else 0.75
        axes[1, 1].plot(freqs, rf, color=col, ls=ls, lw=lw, label=(a if a in ("V1", "V3", "7A") else None))
    axes[1, 1].axhline(0.60, color="#111111", ls="--", lw=0.7)
    axes[1, 1].set_xlim(1, 150)
    axes[1, 1].set_xlabel("Frequency (Hz)")
    axes[1, 1].set_ylabel("r(area, PROTO)")
    axes[1, 1].set_title("Frequency-resolved similarity to PROTO")
    axes[1, 1].legend(frameon=False, fontsize=6.0, loc="lower right")
    panel_lbl(axes[1, 1], "D")
    fig.suptitle("Supplementary Fig. S4 (Empirical): Peak depths, separation, and cross-area similarity", fontsize=8.6, fontweight="bold")
    savefig(fig, "figS04_empirical_peaks_crossovers_similarity.png")


# ===========================================================================
# PART II — LAMINAR MICROCIRCUIT ATLAS (S5–S10)
# ===========================================================================
def make_s05_to_s10() -> None:
    rec = load_json("results/laminar_e2/t8_ref_n4000_s1_T8.json")
    pops = ["S_E", "S_PV", "S_SOM", "M_E", "M_PV", "M_SOM", "D_E", "D_PV", "D_SOM"]
    sizes = [rec["sizes"][p.split("_")[0]][p.split("_")[1]] for p in pops]

    # S5: 9-population connectivity matrix, weights, and kinetics
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 3.2))
    fig.subplots_adjust(wspace=0.45, top=0.82)
    # Build realized connection probability matrix P_ij = edges / (N_pre * N_post)
    P = np.zeros((9, 9))
    edges = rec["edges"]
    layer_idx = {"S": 0, "M": 3, "D": 6}
    type_idx = {"E": 0, "PV": 1, "SOM": 2, "pv": 1, "sst": 2, "som": 2, "e": 0}
    for k, cnt in edges.items():
        if k.startswith("x_"):
            _, src_l, dst_l, pre_t, post_t = k.split("_")
            i_pre = layer_idx[src_l] + type_idx[pre_t]
            i_post = layer_idx[dst_l] + type_idx[post_t]
        else:
            pre_t, post_t, lay = k.split("_")
            i_pre = layer_idx[lay] + type_idx[pre_t]
            i_post = layer_idx[lay] + type_idx[post_t]
        P[i_post, i_pre] = cnt / (sizes[i_pre] * sizes[i_post])
    im = axes[0].imshow(P, cmap="Blues", vmin=0.0, vmax=0.16)
    axes[0].set_xticks(range(9))
    axes[0].set_yticks(range(9))
    axes[0].set_xticklabels(pops, rotation=45, ha="right", fontsize=5.5)
    axes[0].set_yticklabels(pops, fontsize=5.5)
    axes[0].set_xlabel("Presynaptic")
    axes[0].set_ylabel("Postsynaptic")
    axes[0].set_title("Realized p_conn")
    fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.03)
    panel_lbl(axes[0], "A")

    # B: Population sizes (N = 14,251)
    cols9 = [C_EXC, C_PV, C_SST] * 3
    axes[1].barh(range(9), sizes, color=cols9, height=0.65)
    axes[1].invert_yaxis()
    axes[1].set_yticks(range(9))
    axes[1].set_yticklabels(pops, fontsize=6.0)
    axes[1].set_xlabel("Neuron count")
    axes[1].set_title("Column composition (N=14,251)")
    panel_lbl(axes[1], "B")

    # C: Synaptic kinetics & weights
    t_ms = np.linspace(0, 50, 250)
    for lbl, tau, q, col in [("AMPA (2 ms, Q=2–3 nS)", 2.0, 2.0, C_EXC),
                             ("GABA_PV (8 ms, Q=5 nS)", 8.0, 5.0, C_PV),
                             ("GABA_SST (15 ms, Q=5 nS)", 15.0, 5.0, C_SST)]:
        axes[2].plot(t_ms, q * np.exp(-t_ms / tau), color=col, label=lbl)
    axes[2].set_xlabel("Time (ms)")
    axes[2].set_ylabel("Conductance g(t) (nS)")
    axes[2].set_title("Synaptic decay kernels")
    axes[2].legend(frameon=False, fontsize=5.6, loc="upper right")
    panel_lbl(axes[2], "C")
    fig.suptitle("Supplementary Fig. S5 (Model Spec): Nine-population connectivity, sizes, and kinetics", fontsize=8.4, fontweight="bold")
    savefig(fig, "figS05_connectivity_matrix_and_kinetics.png")

    # S6: Single-neuron AdEx2Comp deterministic traces + network V_s, V_d, I_ax traces
    import lansa_cl1_tier2_qual as t2q
    p = t2q.AdEx2CompParams(g_c_nS=20.0)
    dt = 0.1
    n_steps = 4000
    vs_tr, vd_tr, w_tr, iax_tr, k_err = np.zeros(n_steps), np.zeros(n_steps), np.zeros(n_steps), np.zeros(n_steps), np.zeros(n_steps)
    vs, vd, w, ref = p.EL_mV, p.EL_mV, 0.0, 0
    for i in range(n_steps):
        t_cur = i * dt
        i_ext_s = 280.0 if (80.0 <= t_cur <= 280.0) else 0.0
        g_sst_d = 12.0 if (150.0 <= t_cur <= 220.0) else 0.0
        vs, vd, w, ref, _, diag = t2q.adex2comp_step(vs, vd, w, ref, I_ext_s=i_ext_s, I_ext_d=0.0,
                                                      g_s=(0.0, 0.0, 0.0), g_d=(0.0, 0.0, g_sst_d), p=p, dt_ms=dt)
        vs_tr[i], vd_tr[i], w_tr[i], iax_tr[i], k_err[i] = vs, vd, w, diag["I_ax_s"], diag["Im_s"] + diag["Im_d"]

    z_net = np.load(ROOT / "outputs/lansa_cl1_t3_stage1/prod/cl1_t3_s1_A0_B0_C0_s1_T8.npz")
    t_1n = np.arange(n_steps) * dt
    t_net = np.arange(20000, 25000) * 0.1 - 2000.0
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.8))
    fig.subplots_adjust(hspace=0.42, wspace=0.34, top=0.88)
    axes[0, 0].plot(t_1n, vs_tr, color=C_EXC, lw=1.0, label="V_s (soma)")
    axes[0, 0].plot(t_1n, vd_tr, color=C_LFP, lw=1.1, ls="--", label="V_d (dendrite)")
    axes[0, 0].axvspan(150, 220, color="#e8f5e9", alpha=0.8, label="SST g_d=12 nS")
    axes[0, 0].set_xlabel("Time (ms)")
    axes[0, 0].set_ylabel("Membrane potential (mV)")
    axes[0, 0].set_title("Single-neuron AdEx2Comp (analytical test)")
    axes[0, 0].legend(frameon=False, fontsize=5.6, loc="lower right")
    panel_lbl(axes[0, 0], "A")

    ax_w = axes[0, 1].twinx()
    axes[0, 1].plot(t_1n, iax_tr, color=C_LFP, lw=1.0, label="I_ax (pA)")
    ax_w.plot(t_1n, w_tr, color=C_PROXY, lw=1.0, ls="--", label="w (pA)")
    axes[0, 1].set_xlabel("Time (ms)")
    axes[0, 1].set_ylabel("Axial current I_ax (pA)", color=C_LFP)
    ax_w.set_ylabel("Adaptation w (pA)", color=C_PROXY)
    axes[0, 1].set_title(f"Axial current & adaptation (max |ΣI_m|={np.max(np.abs(k_err)):.1e} pA)", fontsize=7.2)
    panel_lbl(axes[0, 1], "B")

    # Bottom: real network population-mean V_s, V_d, I_ax
    for li, (ln, col) in enumerate([("L2/3", C_EXC), ("L4", C_PV), ("L5/6", C_SST)]):
        axes[1, 0].plot(t_net, z_net["v_s_mean_mV"][20000:25000, li], color=col, lw=0.9, label=f"{ln} V_s")
    axes[1, 0].set_xlabel("Time (ms)")
    axes[1, 0].set_ylabel("Pop. mean V_s (mV)")
    axes[1, 0].set_title("Network simulation: population mean V_s(t)")
    axes[1, 0].legend(frameon=False, fontsize=5.8, ncol=3, loc="upper right")
    panel_lbl(axes[1, 0], "C")

    for li, (ln, col) in enumerate([("L2/3", C_EXC), ("L4", C_PV), ("L5/6", C_SST)]):
        axes[1, 1].plot(t_net, z_net["i_ax_solved_sum_pA"][20000:25000, li] * 1e-6, color=col, lw=0.8, label=ln)
    axes[1, 1].set_xlabel("Time (ms)")
    axes[1, 1].set_ylabel("Total layer I_ax (μA)")
    axes[1, 1].set_title("Network simulation: layer axial current")
    axes[1, 1].legend(frameon=False, fontsize=5.8, ncol=3, loc="upper right")
    panel_lbl(axes[1, 1], "D")
    fig.suptitle("Supplementary Fig. S6 (Single-Neuron & Network Traces): Voltage, adaptation, and axial current", fontsize=8.4, fontweight="bold")
    savefig(fig, "figS06_single_neuron_and_membrane_traces.png")

    # S7: Full 3-seed laminar spike rasters + population rate traces
    fig, axes = plt.subplots(2, 3, figsize=(7.4, 4.8), gridspec_kw={"height_ratios": [2.2, 1.0]})
    fig.subplots_adjust(hspace=0.30, wspace=0.22, top=0.88)
    keys_order = [("S_E", C_EXC, 200), ("S_PV", C_PV, 60), ("S_SOM", C_SST, 40),
                  ("M_E", C_EXC, 200), ("M_PV", C_PV, 60), ("M_SOM", C_SST, 40),
                  ("D_E", C_EXC, 200), ("D_PV", C_PV, 60), ("D_SOM", C_SST, 40)]
    z_seeds = [np.load(ROOT / f"results/laminar_e2/t8_ref_n4000_s{s}_T8.npz", allow_pickle=True) for s in (1, 2, 3)]
    for si, zs in enumerate(z_seeds):
        axR = axes[0, si]
        y_cur = 0
        for idx, (k, col, mc) in enumerate(keys_order):
            tm = zs[f"{k}_t"] * 0.1
            cid = zs[f"{k}_c"]
            m = (tm >= 2000.0) & (tm <= 3000.0) & (cid < mc)
            axR.scatter(tm[m] - 2000.0, y_cur + cid[m], s=0.5, c=col, alpha=0.75, linewidths=0)
            y_cur += mc + 10
            if idx in (2, 5):
                axR.axhline(y_cur - 5, color="#455a64", lw=0.6, ls="--")
        axR.invert_yaxis()
        axR.set_xlim(0, 1000)
        axR.set_ylim(y_cur, -5)
        axR.set_title(f"Seed {si+1} (t = 2.0–3.0 s)", fontsize=7.6, fontweight="bold")
        if si == 0:
            axR.set_yticks([150, 470, 790])
            axR.set_yticklabels(["L2/3", "L4", "L5/6"])
        else:
            axR.set_yticklabels([])
        axP = axes[1, si]
        c_bin = zs["counts"][20000:30000].reshape(-1, 50, 9).sum(axis=1) / 0.005  # 5 ms bins
        t_b = np.arange(c_bin.shape[0]) * 5.0
        for li, (ln, cols_i, col) in enumerate([("L2/3", [0, 1, 2], C_EXC), ("L4", [3, 4, 5], C_PV), ("L5/6", [6, 7, 8], C_SST)]):
            axP.plot(t_b, c_bin[:, cols_i].sum(axis=1) * 1e-3, color=col, lw=0.7, label=ln)
        axP.set_xlim(0, 1000)
        axP.set_xlabel("Time (ms)")
        if si == 0:
            axP.set_ylabel("Pop. spikes/s (×10³)")
            axP.legend(frameon=False, fontsize=5.3, ncol=3, loc="upper right")
    fig.suptitle("Supplementary Fig. S7 (Simulation): Full laminar spike rasters & population rates across 3 seeds", fontsize=8.4, fontweight="bold")
    savefig(fig, "figS07_laminar_rasters_3seeds.png")

    # S8: Firing-rate distributions & CV_ISI across all 9 populations (pooled 3 seeds)
    fig, axes = plt.subplots(3, 3, figsize=(7.4, 5.4))
    fig.subplots_adjust(hspace=0.45, wspace=0.35, top=0.88)
    for pi, p_name in enumerate(pops):
        ax = axes.flat[pi]
        lay, tp = p_name.split("_")
        n_cells = rec["sizes"][lay][tp]
        col = C_EXC if tp == "E" else (C_PV if tp == "PV" else C_SST)
        rates_all, cvs_all = [], []
        for zs in z_seeds:
            tm = zs[f"{p_name}_t"] * 0.1
            cid = zs[f"{p_name}_c"]
            m = tm >= 1000.0  # discard 1.0 s
            cnts = np.bincount(cid[m], minlength=n_cells)
            rates_all.append(cnts / 7.0)
            for c in np.where(cnts >= 4)[0][:400]:
                ts = np.sort(tm[m & (cid == c)])
                isis = np.diff(ts)
                if len(isis) >= 3 and isis.mean() > 0:
                    cvs_all.append(isis.std() / isis.mean())
        r_cat = np.concatenate(rates_all)
        ax.hist(r_cat, bins=25, color=col, alpha=0.72, density=True)
        ax.axvline(r_cat.mean(), color="#111111", ls="--", lw=0.9)
        ax.set_title(f"{p_name}: {r_cat.mean():.2f} Hz | CV={np.median(cvs_all):.2f}", fontsize=6.9, fontweight="bold")
        if pi % 3 == 0:
            ax.set_ylabel("Density")
        if pi >= 6:
            ax.set_xlabel("Firing rate (Hz)")
    fig.suptitle("Supplementary Fig. S8 (Simulation): Firing-rate distributions & median CV_ISI (3 seeds)", fontsize=8.4, fontweight="bold")
    savefig(fig, "figS08_firing_rates_isi_cv_distributions.png")

    # S9: Individual seeds + complementary common-scale log-y absolute power spectra
    fig = plt.figure(figsize=(7.4, 7.2))
    gs_top = fig.add_gridspec(3, 3, top=0.92, bottom=0.38, hspace=0.38, wspace=0.32)
    gs_bot = fig.add_gridspec(1, 3, top=0.27, bottom=0.06, wspace=0.30)
    seed_cols = ["#90a4ae", "#78909c", "#b0bec5"]
    layer_specs = {}
    for pi, p_name in enumerate(pops):
        r, c = divmod(pi, 3)
        ax = fig.add_subplot(gs_top[r, c])
        lay, tp = p_name.split("_")
        col = C_EXC if tp == "E" else (C_PV if tp == "PV" else C_SST)
        p_seeds = []
        for si, zs in enumerate(z_seeds):
            sig = zs["counts"][10000:].reshape(-1, 20, 9).sum(axis=1)[:, pi] / 0.002
            fw, pw = welch(sig, fs=500.0, nperseg=500, scaling="spectrum")
            m = (fw >= 4) & (fw <= 100)
            p_seeds.append(pw[m])
            ax.plot(fw[m], pw[m], color=seed_cols[si], lw=0.75, alpha=0.85, label=(f"s{si+1}" if pi == 0 else None))
        p_arr = np.asarray(p_seeds)
        layer_specs[p_name] = (fw[m], p_arr.mean(axis=0))
        ax.plot(fw[m], p_arr.mean(axis=0), color=col, lw=1.4, label=("Mean" if pi == 0 else None))
        ax.set_xlim(4, 100)
        ax.set_ylim(bottom=0)
        ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
        ax.yaxis.get_offset_text().set_fontsize(5.5)
        ax.set_title(p_name, fontsize=7.2, fontweight="bold", color=col)
        if c == 0:
            ax.set_ylabel("Power [(spks/s)²]")
        if r == 2:
            ax.set_xlabel("Freq (Hz)")
        else:
            ax.set_xticklabels([])
        if pi == 0:
            ax.legend(frameon=False, fontsize=5.3, ncol=2)

    # Bottom 1x3: Common-scale absolute power (log-y) comparing L2/3, L4, L5/6
    for ti, tp in enumerate(["E", "PV", "SOM"]):
        ax = fig.add_subplot(gs_bot[0, ti])
        for lay, col_l, ls in [("S", C_EXC, "-"), ("M", C_PV, "--"), ("D", C_SST, "-.")]:
            fw_m, pm = layer_specs[f"{lay}_{tp}"]
            ax.semilogy(fw_m, np.maximum(pm, 1e1), color=col_l, ls=ls, lw=1.3, label=({"S": "L2/3", "M": "L4", "D": "L5/6"}[lay]))
        ax.set_xlim(4, 100)
        ax.set_ylim(1e2, 2e7)
        ax.set_xlabel("Freq (Hz)")
        if ti == 0:
            ax.set_ylabel("Common-scale [(spks/s)²]")
            ax.legend(frameon=False, fontsize=5.8, loc="upper right")
        else:
            ax.set_yticklabels([])
        ax.set_title(f"Common-scale: {tp}", fontsize=7.4, fontweight="bold")
    fig.suptitle("Supplementary Fig. S9 (Simulation): Individual-seed realizations & common-scale absolute spectra", fontsize=8.4, fontweight="bold", y=0.98)
    savefig(fig, "figS09_multiseed_and_common_scale_spectra.png")

    # S10: PV & SST synaptic kinetics dependence
    ep = load_json("results/lansa_nulls/forward_lfp_route_a/evidence_packet_data.json")
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2))
    fig.subplots_adjust(hspace=0.42, wspace=0.35, top=0.88)
    # A: Uniform tau_sst sweep
    sst_vals = [("5p3", 5.3), ("7p5", 7.5), ("10p6", 10.6), ("15", 15.0), ("21", 21.0), ("30", 30.0), ("42", 42.0)]
    taus, r_ab_m, r_ab_s, r_gm_m, r_gm_s = [], [], [], [], []
    for tok, tv in sst_vals:
        rab, rgm = [], []
        for s in (1, 2, 3):
            vd = load_json(f"results/laminar_e2/t1_sst{tok}_n4000_s{s}_T8_verdict.json")
            rab.append(vd["r_ab_manuscript"])
            rgm.append(vd["r_gm_manuscript"])
        taus.append(tv)
        r_ab_m.append(np.mean(rab))
        r_ab_s.append(np.std(rab, ddof=1) / np.sqrt(3))
        r_gm_m.append(np.mean(rgm))
        r_gm_s.append(np.std(rgm, ddof=1) / np.sqrt(3))
    axes[0, 0].errorbar(taus, r_ab_m, yerr=r_ab_s, fmt="o-", color=C_PV, capsize=2.5, label="Proxy r_αβ")
    axes[0, 0].errorbar(taus, r_gm_m, yerr=r_gm_s, fmt="s-", color=C_EXC, capsize=2.5, label="Proxy r_γ")
    axes[0, 0].axhline(0.60, color="#111111", ls="--", lw=0.7)
    axes[0, 0].set_xscale("log")
    axes[0, 0].set_xlabel("Uniform τ_SST (ms)")
    axes[0, 0].set_ylabel("Proxy correlation r")
    axes[0, 0].set_title("Uniform SST kinetics sweep (n=3)")
    axes[0, 0].legend(frameon=False, fontsize=5.8)
    panel_lbl(axes[0, 0], "A")

    # B: Deep-only tau_sst_D sweep
    sstd_vals = [("7p5", 7.5), ("10p6", 10.6), ("15", 15.0), ("21", 21.0), ("30", 30.0), ("42", 42.0), ("60", 60.0)]
    taus_d, r_ab_dm, r_gm_dm = [], [], []
    for tok, tv in sstd_vals:
        rab = [load_json(f"results/laminar_e2/t1_sstd{tok}_n4000_s{s}_T8_verdict.json")["r_ab_manuscript"] for s in (1, 2, 3)]
        rgm = [load_json(f"results/laminar_e2/t1_sstd{tok}_n4000_s{s}_T8_verdict.json")["r_gm_manuscript"] for s in (1, 2, 3)]
        taus_d.append(tv)
        r_ab_dm.append(np.mean(rab))
        r_gm_dm.append(np.mean(rgm))
    axes[0, 1].plot(taus_d, r_ab_dm, "o-", color=C_PV, label="Proxy r_αβ")
    axes[0, 1].plot(taus_d, r_gm_dm, "s-", color=C_EXC, label="Proxy r_γ")
    axes[0, 1].axhline(0.60, color="#111111", ls="--", lw=0.7)
    axes[0, 1].set_xscale("log")
    axes[0, 1].set_xlabel("Deep-layer τ_SST,D (ms)")
    axes[0, 1].set_ylabel("Proxy correlation r")
    axes[0, 1].set_title("Deep SST kinetics sweep (n=3)")
    panel_lbl(axes[0, 1], "B")

    # C: PV kinetic perturbation firing-rate spectra (from retained NPZs)
    pve_arms = [
        ("Ref", "pve_kin1b_s2_Ref_s11.npz", "#263238"),
        ("Fast PV (τ=4.5 ms)", "pve_kin1b_s2_A1_tau4p5_Q40_s11.npz", C_EXC),
        ("Slow PV (τ=8 ms, matched)", "pve_kin1b_s2_W1_tau8_matchA1_s11.npz", C_LFP),
    ]
    for lbl, fname, col in pve_arms:
        zp = np.load(ROOT / "outputs/pve_kin_1b_stage2" / fname)
        sig = zp["counts"][10000:].reshape(-1, 20, 9).sum(axis=1)[:, 0] / 0.002  # L2/3 Exc
        fw, pw = welch(sig, fs=500.0, nperseg=500, scaling="spectrum")
        m = (fw >= 4) & (fw <= 100)
        axes[1, 0].semilogy(fw[m], np.maximum(pw[m], 1e1), color=col, lw=1.2, label=lbl)
    axes[1, 0].set_xlabel("Freq (Hz)")
    axes[1, 0].set_ylabel("L2/3 Exc power [(spks/s)²]")
    axes[1, 0].set_title("PV kinetics shift L2/3 γ resonance")
    axes[1, 0].legend(frameon=False, fontsize=5.6)
    panel_lbl(axes[1, 0], "C")

    # D: Forward-LFP vs proxy under PV kinetic arms
    depths = np.asarray(ep["depths"], dtype=float)
    axes[1, 1].plot(ep["proto"]["ab_profile"], depths, color=C_EMP, lw=1.6, label="PROTO")
    for arm_k, col, ls, lbl in [
        ("Stage2:Ref", "#455a64", "-", "Ref (forward LFP)"),
        ("Stage2:A1_tau4p5_Q40", C_EXC, "--", "Fast PV (forward LFP)"),
        ("Stage2:W1_tau8_matchA1", C_LFP, "-.", "Matched PV (forward LFP)"),
    ]:
        axes[1, 1].plot(ep["profiles"][arm_k]["RouteA_canonical"]["ab_profile"]["mean"], depths, color=col, ls=ls, lw=1.2, label=lbl)
    axes[1, 1].invert_yaxis()
    axes[1, 1].set_xlabel("Normalized α/β power")
    axes[1, 1].set_ylabel("Depth rel. L4 (mm)")
    axes[1, 1].set_title("Forward LFP fails across all PV arms")
    axes[1, 1].legend(frameon=False, fontsize=5.5, loc="upper right")
    panel_lbl(axes[1, 1], "D")
    fig.suptitle("Supplementary Fig. S10 (Simulation & Replay): Dependence on PV and SST synaptic kinetics", fontsize=8.4, fontweight="bold")
    savefig(fig, "figS10_pv_sst_kinetics_dependence.png")


# ===========================================================================
# PART III — EXTRACELLULAR MEASUREMENT & MODEL SENSITIVITY (S11–S16)
# ===========================================================================
def _compute_3seed_csd_9ch() -> tuple[np.ndarray, np.ndarray]:
    """Compute 3-seed cross-spectral density S_mean [150, 9, 9] (1..150 Hz) from t8_ref NPZs."""
    import lansa_forward_lfp_route_a as ra
    S_list = []
    for s in (1, 2, 3):
        z = np.load(ROOT / f"results/laminar_e2/t8_ref_n4000_s{s}_T8.npz")
        rec = load_json(f"results/laminar_e2/t8_ref_n4000_s{s}_T8.json")
        # g_nS is [80000, 9] in pA-proxy units or nS; extract exact 9-channel receptor currents
        g = z["g_nS"][10000:].astype(np.float64)
        k = 10  # 0.1 ms -> 1 ms
        n1 = g.shape[0] // k
        g1 = g[:n1 * k].reshape(n1, k, 9).mean(axis=1)
        # Convert conductance to synaptic current proxy at V0=-65 mV: I = g*(E_r - V0)
        rev = np.array(rec["g_reversal_mV"], dtype=np.float64)
        x = g1 * (rev[None, :] - (-65.0))
        S_seed = np.zeros((150, 9, 9), dtype=np.complex128)
        for u in range(9):
            f_c, p_uu = csd(x[:, u], x[:, u], fs=1000.0, nperseg=1000, noverlap=500)
            S_seed[:, u, u] = p_uu[1:151]
            for v in range(u + 1, 9):
                _, p_uv = csd(x[:, u], x[:, v], fs=1000.0, nperseg=1000, noverlap=500)
                S_seed[:, u, v] = p_uv[1:151]
                S_seed[:, v, u] = np.conj(p_uv[1:151])
        S_list.append(S_seed)
    return np.mean(S_list, axis=0), np.arange(1, 151, dtype=float)


def _sl_map_from_kernel(K_21_150_9: np.ndarray, S_150_9_9: np.ndarray) -> np.ndarray:
    """Evaluate P(c, f) = Re sum_{u,v} K_{c,f,u} S_{f,u,v} conj(K_{c,f,v}) -> [21, 150] rel power."""
    P = np.einsum("cfu,fuv,cfv->cf", K_21_150_9, S_150_9_9, np.conj(K_21_150_9)).real
    P = np.maximum(P, 0.0)
    return P / np.maximum(P.max(axis=0, keepdims=True), 1e-30)


def make_s11_to_s16() -> None:
    import lansa_node0c_factorial as n0c_mod
    ep = load_json("results/lansa_nulls/forward_lfp_route_a/evidence_packet_data.json")
    n0c = load_json("results/lansa_nulls/node0c_factorial/summary.json")
    adj = load_json("results/anatomy/lansa_v2_referee_adjudication.json")
    yd = load_json("docs/laminar_motif/data/lansa_lfp_Y.json")
    depths = np.asarray(ep["depths"], dtype=float)
    freqs = np.asarray(ep["freqs_hz"], dtype=float)
    m_sl = (freqs >= 4) & (freqs <= 100)
    f_sl = freqs[m_sl]
    m_ab = (freqs >= 10) & (freqs <= 30)
    m_gm = (freqs >= 50) & (freqs <= 150)
    ab_proto = np.asarray(ep["proto"]["ab_profile"], dtype=float)

    S_mean, _ = _compute_3seed_csd_9ch()
    grids, _ = n0c_mod.build_node0c_kernels()
    K_prim = grids["primary_grid"]  # (4, 3, 3, 4, 3, 21, 150, 9)

    # S11: Population activity, synaptic proxy, transmembrane currents, LFP & 1D CSD
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2))
    fig.subplots_adjust(hspace=0.40, wspace=0.35, top=0.88)
    # A: RWS proxy vs Forward LFP (unipolar, 200 um, pia) vs 1D CSD alpha/beta depth profiles
    P_uni = _sl_map_from_kernel(K_prim[0, 1, 1, 0, 0], S_mean)
    P_gt = _sl_map_from_kernel(K_prim[0, 1, 1, 0, 1], S_mean)
    P_pia = _sl_map_from_kernel(K_prim[0, 1, 1, 0, 2], S_mean)
    # 1D CSD from unipolar potential
    D2 = np.zeros((19, 21))
    for i in range(19):
        D2[i, i], D2[i, i + 1], D2[i, i + 2] = 1.0, -2.0, 1.0
    K_csd = np.einsum("mc,cfu->mfu", -D2, K_prim[0, 1, 1, 0, 0])
    P_csd_raw = np.einsum("mfu,fuv,mfv->mf", K_csd, S_mean, np.conj(K_csd)).real
    P_csd = P_csd_raw / np.maximum(P_csd_raw.max(axis=0, keepdims=True), 1e-30)

    axes[0, 0].plot(ab_proto, depths, color=C_EMP, lw=1.7, label="Empirical PROTO")
    axes[0, 0].plot(ep["profiles"]["T8B:ref"]["Lminus_s015"]["ab_profile"]["mean"], depths, color=C_PROXY, lw=1.4, ls="--", label="Synaptic proxy")
    axes[0, 0].plot(P_uni[:, m_ab].mean(axis=1), depths, color="#78909c", lw=1.3, label="LFP (unipolar ∞)")
    axes[0, 0].plot(P_gt[:, m_ab].mean(axis=1), depths, color=C_LFP, lw=1.4, label="LFP (200 μm)")
    axes[0, 0].plot(P_csd[:, m_ab].mean(axis=1), depths[1:-1], color=C_CSD, lw=1.3, ls="-.", label="1D CSD")
    axes[0, 0].invert_yaxis()
    axes[0, 0].set_xlabel("Normalized α/β power")
    axes[0, 0].set_ylabel("Depth rel. L4 (mm)")
    axes[0, 0].set_title("α/β depth profiles across operators")
    axes[0, 0].legend(frameon=False, fontsize=5.3, loc="upper left")
    panel_lbl(axes[0, 0], "A")

    # B: Gamma depth profiles across operators
    gm_proto = np.asarray(ep["proto"]["gm_profile"], dtype=float)
    axes[0, 1].plot(gm_proto, depths, color=C_EMP, lw=1.7, label="Empirical PROTO")
    axes[0, 1].plot(ep["profiles"]["T8B:ref"]["Lminus_s015"]["gm_profile"]["mean"], depths, color=C_PROXY, lw=1.4, ls="--", label="Synaptic proxy")
    axes[0, 1].plot(P_gt[:, m_gm].mean(axis=1), depths, color=C_LFP, lw=1.4, label="LFP (200 μm)")
    axes[0, 1].plot(P_csd[:, m_gm].mean(axis=1), depths[1:-1], color=C_CSD, lw=1.3, ls="-.", label="1D CSD")
    axes[0, 1].invert_yaxis()
    axes[0, 1].set_xlabel("Normalized γ power")
    axes[0, 1].set_ylabel("Depth rel. L4 (mm)")
    axes[0, 1].set_title("γ depth profiles across operators")
    panel_lbl(axes[0, 1], "B")

    # C: Diagonal vs cross-spectral decomposition
    n0b = load_json("results/lansa_nulls/node0b_source_decomp/summary.json")
    bs = n0b["primary_groups"]["T8B:ref"]["block_shares_ab_mean"]
    axes[1, 0].bar([0, 1, 2, 3], [bs["P_S"] * 100, bs["P_M"] * 100, bs["P_D"] * 100, (bs["P_SxM"] + bs["P_SxD"] + bs["P_MxD"]) * 100],
                   color=[C_EXC, "#607d8b", C_LFP, C_PROXY], width=0.55)
    axes[1, 0].set_xticks([0, 1, 2, 3])
    axes[1, 0].set_xticklabels(["L2/3 (S)", "L4 (M)", "L5/6 (D)", "Cross"])
    axes[1, 0].set_ylabel("Source input share (%)")
    axes[1, 0].set_title("Layer source-power decomposition (α/β)")
    panel_lbl(axes[1, 0], "C")

    # D: Transmembrane return current conservation vs LFP
    axD = axes[1, 1]
    z_sub = np.linspace(-0.6, 0.4, 21)
    axD.plot(P_pia[:, m_ab].mean(axis=1), depths, color=C_RED, lw=1.5, label="LFP (0 μm pia)")
    axD.plot(P_gt[:, m_ab].mean(axis=1), depths, color=C_LFP, lw=1.5, label="LFP (200 μm)")
    axD.plot(P_uni[:, m_ab].mean(axis=1), depths, color="#78909c", lw=1.5, label="LFP (unipolar ∞)")
    axD.invert_yaxis()
    axD.set_xlabel("Normalized α/β power")
    axD.set_ylabel("Depth rel. L4 (mm)")
    axD.set_title("Reference shift dominates deep power")
    axD.legend(frameon=False, fontsize=5.6)
    panel_lbl(axes[1, 1], "D")
    fig.suptitle("Supplementary Fig. S11 (Linear Cable Replay): Signals from synaptic proxy to LFP and 1D CSD", fontsize=8.4, fontweight="bold")
    savefig(fig, "figS11_signals_proxy_transmembrane_lfp_csd.png")

    # S12: Systematic 4x3 grid of SL maps under the 3 electrode references
    rows_s12 = [
        ("Canonical distal apical\n(K=15 ms, R_a=150, L5E_mean)", 0, 1, 1, 0),
        ("Proximal apical\n(K=15 ms, R_a=150, L5E_mean)", 1, 1, 1, 0),
        ("Somatic control\n(K=15 ms, R_a=150, L5E_mean)", 2, 1, 1, 0),
        ("Max r_αβ cell (distal)\n(K=8 ms, R_a=75, L6E_51-2a)", 0, 0, 0, 3),
    ]
    ref_names = ["Unipolar ∞", "200 μm guide tube", "0 μm pia"]
    rab_5d = np.asarray(n0c["primary_groups"]["T8B:ref"]["r_ab_mean_5d"], dtype=float)
    fig, axes = plt.subplots(4, 3, figsize=(7.2, 7.6), sharex=True, sharey=True)
    im = None
    for ri, (rtitle, ti, ki, gi, mi) in enumerate(rows_s12):
        for ci, rname in enumerate(ref_names):
            ax = axes[ri, ci]
            m_map = _sl_map_from_kernel(K_prim[ti, ki, gi, mi, ci], S_mean)[:, m_sl]
            im = ax.pcolormesh(f_sl, depths, m_map, shading="auto", cmap="viridis", vmin=0.45, vmax=0.95)
            add_layer_guides(ax, x_text=(6.0 if (ri == 0 and ci == 0) else None))
            r_val = rab_5d[ti, ki, gi, mi, ci]
            if ri == 0:
                ax.set_title(f"{rname}\n(r_αβ = {r_val:+.3f})", fontsize=7.0, fontweight="bold")
            else:
                ax.set_title(f"r_αβ = {r_val:+.3f}", fontsize=6.8)
            if ci == 0:
                ax.set_ylabel(f"{rtitle}\nDepth (mm)", fontsize=6.2)
            if ri == 3:
                ax.set_xlabel("Freq (Hz)")
    axes[0, 0].invert_yaxis()
    fig.subplots_adjust(right=0.90, hspace=0.28, wspace=0.14, top=0.90)
    cax = fig.add_axes([0.92, 0.12, 0.018, 0.74])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Relative power", fontsize=7.2)
    fig.suptitle("Supplementary Fig. S12 (Linear Cable Replay): Reference-dependent SL maps (4–100 Hz)", fontsize=8.4, fontweight="bold")
    savefig(fig, "figS12_reference_dependent_sl_maps.png")

    # S13: Inhibitory targeting sensitivity (distal_apical, proximal_apical, somatic, basal)
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2))
    fig.subplots_adjust(hspace=0.42, wspace=0.35, top=0.88)
    t_lbls = [("distal_apical", C_SST, "-"), ("proximal_apical", C_LFP, "--"), ("somatic", C_EXC, "-."), ("basal", C_PROXY, ":")]
    axes[0, 0].plot(ab_proto, depths, color=C_EMP, lw=1.6, label="PROTO")
    for ti, (tl, col, ls) in enumerate(t_lbls):
        pm = _sl_map_from_kernel(K_prim[ti, 1, 1, 0, 1], S_mean)  # 200 um guide tube
        axes[0, 0].plot(pm[:, m_ab].mean(axis=1), depths, color=col, ls=ls, lw=1.3, label=tl.replace("_", " "))
        axes[0, 1].plot(pm[:, m_gm].mean(axis=1), depths, color=col, ls=ls, lw=1.3, label=tl.replace("_", " "))
    axes[0, 0].invert_yaxis()
    axes[0, 1].invert_yaxis()
    axes[0, 0].set_title("α/β profiles by targeting (200 μm)")
    axes[0, 1].set_title("γ profiles by targeting (200 μm)")
    axes[0, 0].set_xlabel("Norm. α/β power")
    axes[0, 1].set_xlabel("Norm. γ power")
    axes[0, 0].set_ylabel("Depth rel. L4 (mm)")
    axes[0, 0].legend(frameon=False, fontsize=5.3, loc="upper left")
    panel_lbl(axes[0, 0], "A")
    panel_lbl(axes[0, 1], "B")

    # C & D: Marginal r_ab and r_gm across targeting x reference
    x_t = np.arange(4)
    for ri, (rn, col) in enumerate([("Unipolar ∞", "#78909c"), ("200 μm guide", C_LFP), ("0 μm pia", C_RED)]):
        rab_t = rab_5d[:, :, :, :, ri].mean(axis=(1, 2, 3))
        rgm_5d = np.asarray(n0c["primary_groups"]["T8B:ref"]["r_gm_mean_5d"], dtype=float)
        rgm_t = rgm_5d[:, :, :, :, ri].mean(axis=(1, 2, 3))
        axes[1, 0].plot(x_t, rab_t, "o-", color=col, label=rn)
        axes[1, 1].plot(x_t, rgm_t, "s-", color=col, label=rn)
    for ax in (axes[1, 0], axes[1, 1]):
        ax.axhline(0.60, color="#111111", ls="--", lw=0.7)
        ax.set_xticks(x_t)
        ax.set_xticklabels(["Dist.\napical", "Prox.\napical", "Somatic", "Basal"], fontsize=6.2)
    axes[1, 0].set_ylabel("Marginal mean r_αβ")
    axes[1, 1].set_ylabel("Marginal mean r_γ")
    axes[1, 0].set_title("Targeting × reference (α/β)")
    axes[1, 1].set_title("Targeting × reference (γ)")
    axes[1, 0].legend(frameon=False, fontsize=5.6)
    panel_lbl(axes[1, 0], "C")
    panel_lbl(axes[1, 1], "D")
    fig.suptitle("Supplementary Fig. S13 (Linear Cable Replay): Effects of inhibitory compartment targeting", fontsize=8.4, fontweight="bold")
    savefig(fig, "figS13_inhibitory_targeting_sensitivity.png")

    # S14: Axial resistivity R_a & reconstructed morphology sensitivity
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2))
    fig.subplots_adjust(hspace=0.42, wspace=0.35, top=0.88)
    axes[0, 0].plot(ab_proto, depths, color=C_EMP, lw=1.6, label="PROTO")
    for gi, (ra_v, col, ls) in enumerate([(75, C_SST, "-"), (150, C_LFP, "--"), (300, C_RED, "-.")]):
        pm = _sl_map_from_kernel(K_prim[0, 1, gi, 0, 1], S_mean)
        axes[0, 0].plot(pm[:, m_ab].mean(axis=1), depths, color=col, ls=ls, lw=1.3, label=f"R_a = {ra_v} Ω·cm")
    axes[0, 0].invert_yaxis()
    axes[0, 0].set_xlabel("Norm. α/β power")
    axes[0, 0].set_ylabel("Depth rel. L4 (mm)")
    axes[0, 0].set_title("Axial resistivity R_a (200 μm)")
    axes[0, 0].legend(frameon=False, fontsize=5.6)
    panel_lbl(axes[0, 0], "A")

    axes[0, 1].plot(ab_proto, depths, color=C_EMP, lw=1.6, label="PROTO")
    for mi, (mlbl, col, ls) in enumerate([("L5E_mean", C_LFP, "-"), ("L5E_j4a", C_SST, "--"), ("L5E_oi15rpy4", C_PROXY, "-."), ("L6E_51-2a", C_RED, ":")]):
        pm = _sl_map_from_kernel(K_prim[0, 1, 1, mi, 1], S_mean)
        axes[0, 1].plot(pm[:, m_ab].mean(axis=1), depths, color=col, ls=ls, lw=1.3, label=mlbl)
    axes[0, 1].invert_yaxis()
    axes[0, 1].set_xlabel("Norm. α/β power")
    axes[0, 1].set_ylabel("Depth rel. L4 (mm)")
    axes[0, 1].set_title("Deep pyramidal morphology (200 μm)")
    axes[0, 1].legend(frameon=False, fontsize=5.3)
    panel_lbl(axes[0, 1], "B")

    # C & D: Marginal r_ab across R_a and morphology by reference
    for ri, (rn, col) in enumerate([("Unipolar ∞", "#78909c"), ("200 μm guide", C_LFP), ("0 μm pia", C_RED)]):
        axes[1, 0].plot([75, 150, 300], rab_5d[:, :, :, :, ri].mean(axis=(0, 1, 3)), "o-", color=col, label=rn)
        axes[1, 1].plot(range(4), rab_5d[:, :, :, :, ri].mean(axis=(0, 1, 2)), "s-", color=col, label=rn)
    axes[1, 0].set_xticks([75, 150, 300])
    axes[1, 0].set_xlabel("Axial resistivity R_a (Ω·cm)")
    axes[1, 0].set_ylabel("Marginal mean r_αβ")
    axes[1, 0].set_title("R_a × reference")
    axes[1, 0].legend(frameon=False, fontsize=5.5)
    axes[1, 1].set_xticks(range(4))
    axes[1, 1].set_xticklabels(["L5E_mean", "L5E_j4a", "L5E_oi15", "L6E_51-2a"], rotation=20, ha="right", fontsize=5.8)
    axes[1, 1].set_ylabel("Marginal mean r_αβ")
    axes[1, 1].set_title("Morphology × reference")
    panel_lbl(axes[1, 0], "C")
    panel_lbl(axes[1, 1], "D")
    fig.suptitle("Supplementary Fig. S14 (Linear Cable Replay): Axial resistivity and dendritic morphology", fontsize=8.4, fontweight="bold")
    savefig(fig, "figS14_axial_resistivity_and_morphology.png")

    # S15: Full 432-configuration factorial & two-way interactions
    rgm_5d = np.asarray(n0c["primary_groups"]["T8B:ref"]["r_gm_mean_5d"], dtype=float)
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4))
    fig.subplots_adjust(hspace=0.44, wspace=0.35, top=0.88)
    for ri, (rn, col) in enumerate([("Unipolar ∞", "#78909c"), ("200 μm guide", C_LFP), ("0 μm pia", C_RED)]):
        x_v = rab_5d[:, :, :, :, ri].ravel()
        y_v = rgm_5d[:, :, :, :, ri].ravel()
        axes[0, 0].scatter(x_v, y_v, s=10, color=col, alpha=0.65, label=rn)
    axes[0, 0].axvline(0.60, color="#111111", ls="--", lw=0.7)
    axes[0, 0].axhline(0.60, color="#111111", ls="--", lw=0.7)
    axes[0, 0].set_xlabel("r_αβ")
    axes[0, 0].set_ylabel("r_γ")
    axes[0, 0].set_title("All 432 configurations (0/432 joint pass)")
    axes[0, 0].legend(frameon=False, fontsize=5.5, loc="lower left")
    panel_lbl(axes[0, 0], "A")

    # B: Structured 2D heatmap of 432 cells: (T*K*G*M=144) x (R=3)
    mat_432 = rab_5d.reshape(-1, 3)
    im_f = axes[0, 1].imshow(mat_432, aspect="auto", cmap="RdBu_r", vmin=-0.8, vmax=0.8)
    axes[0, 1].set_xticks([0, 1, 2])
    axes[0, 1].set_xticklabels(["Unipol.", "200 μm", "0 μm"])
    axes[0, 1].set_ylabel("144 (T×K×G×M) configs")
    axes[0, 1].set_title("432-cell r_αβ landscape")
    fig.colorbar(im_f, ax=axes[0, 1], fraction=0.046, pad=0.03)
    panel_lbl(axes[0, 1], "B")

    # C: Main + 2-way interaction eta^2 (full 432)
    anv = n0c["primary_groups"]["T8B:ref"]["anova_r_ab"]
    items = [
        ("Ref (R)", anv["main_eta2"]["R_reference"], C_RED),
        ("Kinetics (K)", anv["main_eta2"]["K_kinetics"], C_LFP),
        ("T × R", anv["two_way_eta2"]["T_targetingxR_reference"], C_PROXY),
        ("Targeting (T)", anv["main_eta2"]["T_targeting"], "#607d8b"),
        ("G × R", anv["two_way_eta2"]["G_axialxR_reference"], "#78909c"),
        ("Axial (G)", anv["main_eta2"]["G_axial"], "#90a4ae"),
        ("Morph. (M)", anv["main_eta2"]["M_morphology"], "#b0bec5"),
    ]
    axes[1, 0].barh(range(len(items)), [v[1] for v in items], color=[v[2] for v in items], height=0.6)
    axes[1, 0].invert_yaxis()
    axes[1, 0].set_yticks(range(len(items)))
    axes[1, 0].set_yticklabels([v[0] for v in items], fontsize=6.2)
    axes[1, 0].set_xlabel("Variance explained (η², 432 configs)")
    axes[1, 0].set_title("Main & interaction effects")
    panel_lbl(axes[1, 0], "C")

    # D: Secondary cohort comparison (45 runs)
    sec = n0c["secondary_o38s"]["r_ab_mean_15_cells"] if "r_ab_mean_15_cells" in n0c.get("secondary_o38s", {}) else None
    max_ref = n0c["central_falsifier"]["admissible_dendritic_324"]["max_r_ab_by_reference"]
    axes[1, 1].bar([0, 1, 2], [max_ref["unipolar_inf"], max_ref["ref_guide_tube_200um"], max_ref["ref_pia_0um"]],
                   color=["#78909c", C_LFP, C_RED], width=0.5)
    axes[1, 1].axhline(0.60, color="#111111", ls="--", lw=0.7)
    axes[1, 1].set_xticks([0, 1, 2])
    axes[1, 1].set_xticklabels(["Unipolar ∞", "200 μm", "0 μm pia"])
    axes[1, 1].set_ylabel("Max dendritic r_αβ")
    axes[1, 1].set_title("324-cell dendritic ceiling by ref.")
    panel_lbl(axes[1, 1], "D")
    fig.suptitle("Supplementary Fig. S15 (Linear Cable Replay): Full 432-configuration factorial & interactions", fontsize=8.4, fontweight="bold")
    savefig(fig, "figS15_full_432_factorial_and_interactions.png")

    # S16: Interactive two-compartment network results across all 64 configurations
    c2 = load_json("results/lansa_nulls/cl1_tier2_2comp/summary.json")
    dec = load_json("results/lansa_nulls/cl1_tier2_decomp/decomp_summary.json")
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2))
    fig.subplots_adjust(hspace=0.42, wspace=0.36, top=0.88)
    # A: Paired SST shift in discovery & confirmation (L5/6 D dendritic V_d)
    for si, (spl, off, col) in enumerate([("discovery", -0.15, C_LFP), ("confirmation", 0.15, C_SST)]):
        arms = c2["splits"][spl]["arm_summaries"]
        axes[0, 0].bar([0 + off, 1 + off], [arms["Q00"]["v_d_mean_mV"]["D"]["mean"], arms["Q10"]["v_d_mean_mV"]["D"]["mean"]],
                       width=0.28, color=col, label=spl.capitalize())
    axes[0, 0].set_xticks([0, 1])
    axes[0, 0].set_xticklabels(["Dendritic SST", "Somatic SST"])
    axes[0, 0].set_ylabel("Mean V_d (mV)")
    axes[0, 0].set_title("Interactive 2-comp: 0/64 pass")
    axes[0, 0].legend(frameon=False, fontsize=5.8)
    panel_lbl(axes[0, 0], "A")

    # B: Paired r_ab shift across splits
    for si, (spl, off, col) in enumerate([("discovery", -0.15, C_LFP), ("confirmation", 0.15, C_SST)]):
        d2 = dec["splits"][spl]["decomp_2x2"]["ref_guide_tube_200um"]["drive_avg"]["r_ab"]
        axes[0, 1].bar([0 + off, 1 + off], [d2["F_I0_H0"]["mean"], d2["F_I1_H1"]["mean"]], width=0.28, color=col, label=spl.capitalize())
    axes[0, 1].axhline(0.60, color=C_RED, ls="--", lw=0.7)
    axes[0, 1].set_xticks([0, 1])
    axes[0, 1].set_xticklabels(["Dendritic SST", "Somatic SST"])
    axes[0, 1].set_ylabel("200 μm LFP r_αβ")
    axes[0, 1].set_title("SST shift Δ = +0.552 (both < 0)")
    axes[0, 1].legend(frameon=False, fontsize=5.8)
    panel_lbl(axes[0, 1], "B")

    # C: Arm firing rates across L2/3, L4, L5/6
    arms_d = c2["splits"]["discovery"]["arm_summaries"]
    arm_names = ["Q00", "Q01", "Q10", "Q11"]
    axes[1, 0].bar(range(4), [arms_d[a]["rates_e_hz"]["S"]["mean"] for a in arm_names], color=C_EXC, width=0.5, label="L2/3 Exc")
    axes[1, 0].plot(range(4), [arms_d[a]["rates_e_hz"]["D"]["mean"] for a in arm_names], "s-", color=C_LFP, label="L5/6 Exc")
    axes[1, 0].legend(frameon=False, fontsize=5.3)
    axes[1, 0].set_xticks(range(4))
    axes[1, 0].set_xticklabels(arm_names)
    axes[1, 0].set_ylabel("Mean Exc rate (Hz)")
    axes[1, 0].set_title("Firing rates across 2×2 SST/drive arms")
    panel_lbl(axes[1, 0], "C")

    # D: Descriptive Shapley attribution (non-separability)
    sh_d = dec["splits"]["discovery"]["decomp_2x2"]["ref_guide_tube_200um"]["drive_avg"]["r_ab"]
    sh_c = dec["splits"]["confirmation"]["decomp_2x2"]["ref_guide_tube_200um"]["drive_avg"]["r_ab"]
    d_expr = 100.0 * sh_d["shapley_expr"]["mean"] / sh_d["delta_tot"]["mean"]
    d_dyn = 100.0 * sh_d["shapley_dyn"]["mean"] / sh_d["delta_tot"]["mean"]
    c_expr = 100.0 * sh_c["shapley_expr"]["mean"] / sh_c["delta_tot"]["mean"]
    c_dyn = 100.0 * sh_c["shapley_dyn"]["mean"] / sh_c["delta_tot"]["mean"]
    axes[1, 1].bar([0 - 0.15, 1 - 0.15], [d_expr, d_dyn], width=0.28, color=C_LFP, label="Discovery")
    axes[1, 1].bar([0 + 0.15, 1 + 0.15], [c_expr, c_dyn], width=0.28, color=C_SST, label="Confirmation")
    axes[1, 1].set_xticks([0, 1])
    axes[1, 1].set_xticklabels(["Spatial\nexpression", "Endogenous\ndynamics"])
    axes[1, 1].set_ylim(0, 80)
    axes[1, 1].set_ylabel("Shapley share (%)")
    axes[1, 1].set_title("Non-separable expression vs dynamics")
    axes[1, 1].legend(frameon=False, fontsize=5.8)
    panel_lbl(axes[1, 1], "D")
    fig.suptitle("Supplementary Fig. S16 (Interactive 2-Comp Simulation): 64-configuration null & non-separability", fontsize=8.4, fontweight="bold")
    savefig(fig, "figS16_interactive_2comp_64configs.png")


# ===========================================================================
# PART IV — CIRCUIT MECHANISMS & PERTURBATIONS (S17–S21)
# ===========================================================================
def _compute_fft_tf_from_npz(npz_path: pathlib.Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute |G_{M->S}(f_M)| and |G_{S->M}(f_S)| from a retained Stage 1/2a/2b NPZ."""
    import lansa_cl1_t3_stage1_qual as s1q
    with np.load(npz_path) as z:
        counts = z["counts"][20000:]  # discard 2.0 s
        u_m = z["u_m_pA"][20000:]
        u_s = z["u_s_pA"][20000:]
    n1 = counts.shape[0] // 10
    c1 = counts[:n1 * 10].reshape(n1, 10, 9).sum(axis=1)
    um1 = u_m[:n1 * 10].reshape(n1, 10).mean(axis=1)
    us1 = u_s[:n1 * 10].reshape(n1, 10).mean(axis=1)
    r_s = c1[:, :3].sum(axis=1).astype(float)
    r_m = c1[:, 3:6].sum(axis=1).astype(float)
    step_ep = int(round(s1q.T_PERIOD_S * 1000.0))
    n_ep = r_m.size // step_ep
    Rm = np.fft.rfft(r_m[:n_ep * step_ep].reshape(n_ep, step_ep), axis=1)
    Rs = np.fft.rfft(r_s[:n_ep * step_ep].reshape(n_ep, step_ep), axis=1)
    Um = np.fft.rfft(um1[:n_ep * step_ep].reshape(n_ep, step_ep), axis=1)
    Us = np.fft.rfft(us1[:n_ep * step_ep].reshape(n_ep, step_ep), axis=1)
    fm = np.array(list(s1q.F_M_AB) + list(s1q.F_M_GM), dtype=float)
    fs = np.array(list(s1q.F_S_AB) + list(s1q.F_S_GM), dtype=float)
    im = np.array([int(round(f / s1q.DF_HZ)) for f in fm], dtype=np.int64)
    is_ = np.array([int(round(f / s1q.DF_HZ)) for f in fs], dtype=np.int64)
    g_ms = np.abs(np.mean(Rs[:, im] * np.conj(Um[:, im]), axis=0) / np.mean(np.abs(Um[:, im]) ** 2, axis=0))
    g_sm = np.abs(np.mean(Rm[:, is_] * np.conj(Us[:, is_]), axis=0) / np.mean(np.abs(Us[:, is_]) ** 2, axis=0))
    return fm, g_ms, fs, g_sm


def make_s17_to_s21() -> None:
    q = load_json("results/lansa_nulls/cl1_tier2_qual/qual_summary.json")
    s1 = load_json("results/lansa_nulls/cl1_tier3_stage1/stage1_summary.json")
    s2a = load_json("results/lansa_nulls/cl1_tier3_stage2a/stage2a_summary.json")
    s2b = load_json("results/lansa_nulls/cl1_tier3_stage2b/stage2b_summary.json")
    sr = load_json("results/lansa_nulls/cl1_tier3_stage2b_residuals/stage2b_residuals_summary.json")

    # S17: Eight single-neuron biophysical controls (Q1-Q8)
    fig, axes = plt.subplots(2, 4, figsize=(7.6, 4.7))
    fig.subplots_adjust(hspace=0.58, wspace=0.54, top=0.86)
    # Q1: decoupling
    axes[0, 0].bar([0, 1], [q["Q1_decoupling"]["max_abs_Vs_diff_mV"], q["Q1_decoupling"]["max_abs_Vd_diff_mV"]], color=[C_EXC, C_LFP])
    axes[0, 0].set_xticks([0, 1]); axes[0, 0].set_xticklabels(["ΔV_s", "ΔV_d"])
    axes[0, 0].set_title("Q1: g_c=0 decouple (0.0)", fontsize=7.0)
    # Q2: isopotential O(1/g_c)
    q2s = q["Q2_isopotential_reduction"]["sweep"]
    axes[0, 1].loglog([r["g_c_nS"] for r in q2s], [r["max_abs_Vs_minus_Vd_mV"] for r in q2s], "o-", color=C_LFP)
    axes[0, 1].set_xlabel("g_c (nS)"); axes[0, 1].set_ylabel("|V_s−V_d| (mV)")
    axes[0, 1].set_title("Q2: O(1/g_c) reduction", fontsize=7.0)
    # Q3: passive impedance Z(omega)
    q3t = q["Q3_passive_impedance"]["freq_table_dt025"]
    axes[0, 2].loglog([r["freq_hz"] for r in q3t], [r["Z_ds_ana_abs"] for r in q3t], "-", color="#111111", label="Ana")
    axes[0, 2].loglog([r["freq_hz"] for r in q3t], [r["Z_ds_sim_abs"] for r in q3t], "o", ms=3, color=C_EXC, label="Sim")
    axes[0, 2].set_xlabel("Freq (Hz)"); axes[0, 2].set_title("Q3: Z(ω) match", fontsize=7.0)
    axes[0, 2].legend(frameon=False, fontsize=5.2)
    # Q4: current conservation
    axes[0, 3].bar([0], [max(q["Q4_current_conservation"]["max_kirchhoff_err_pA"], 1e-12)], color=C_SST)
    axes[0, 3].set_yscale("log"); axes[0, 3].set_ylim(1e-13, 1e-8)
    axes[0, 3].set_xticks([0]); axes[0, 3].set_xticklabels(["Max |ΣI_m|"])
    axes[0, 3].set_title(f"Q4: Kirchhoff ({q['Q4_current_conservation']['max_kirchhoff_err_pA']:.1e})", fontsize=6.8)
    # Q5: dt convergence
    q5c = q["Q5_dt_convergence_and_covariance"]["convergence"]
    axes[1, 0].loglog([r["dt_ms"] for r in q5c], [r["rmse_Vs_mV"] for r in q5c], "o-", color=C_EXC, label="V_s")
    axes[1, 0].loglog([r["dt_ms"] for r in q5c], [r["rmse_Vd_mV"] for r in q5c], "s-", color=C_LFP, label="V_d")
    axes[1, 0].set_xlabel("Δt (ms)"); axes[1, 0].set_title("Q5: Δt convergence", fontsize=7.0)
    axes[1, 0].legend(frameon=False, fontsize=5.2)
    # Q6: f-I curve vs point-neuron reduction
    q6f = q["Q6_jaxfne_point_reduction"]["fi_table"]
    axes[1, 1].plot([r["I_pA"] for r in q6f], [r["jaxfne_1comp_hz"] for r in q6f], "-", color="#111111", label="1-comp")
    axes[1, 1].plot([r["I_pA"] for r in q6f], [r["adex2comp_iso_hz"] for r in q6f], "o", ms=3, color=C_EXC, label="Iso 2c")
    axes[1, 1].plot([r["I_pA"] for r in q6f], [r["adex2comp_gc10_hz"] for r in q6f], "^--", ms=3, color=C_LFP, label="g_c=10")
    axes[1, 1].set_xlabel("I_ext (pA)"); axes[1, 1].set_title("Q6: f–I reduction", fontsize=7.0)
    axes[1, 1].legend(frameon=False, fontsize=5.0)
    # Q7: targeting positive control
    q7 = q["Q7_targeting_positive_control"]
    axes[1, 2].bar([0, 1], [q7["gc_5_nS"]["max_abs_Vs_diff_mV"], q7["gc_10_nS"]["max_abs_Vs_diff_mV"]], color=C_SST)
    axes[1, 2].set_xticks([0, 1]); axes[1, 2].set_xticklabels(["g_c=5", "g_c=10"])
    axes[1, 2].set_ylabel("ΔV_s (mV)"); axes[1, 2].set_title("Q7: SST pos. ctrl", fontsize=7.0)
    # Q8: targeting negative control
    axes[1, 3].bar([0, 1], [q["Q8_targeting_negative_control"]["max_abs_Vs_diff_dend_sst_vs_no_sst_mV"],
                           abs(q["Q8_targeting_negative_control"]["mean_Vd_diff_mV"])], color=["#78909c", C_LFP])
    axes[1, 3].set_xticks([0, 1]); axes[1, 3].set_xticklabels(["ΔV_s (0)", "|ΔV_d|"])
    axes[1, 3].set_title("Q8: g_c=0 neg. ctrl", fontsize=7.0)
    fig.suptitle("Supplementary Fig. S17 (Single-Neuron Qualification): Eight biophysical controls (Q1–Q8)", fontsize=8.4, fontweight="bold")
    savefig(fig, "figS17_single_neuron_biophysical_controls_q1_q8.png")

    # S18: Frequency-resolved feedforward transfer (n=8 paired seeds)
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2))
    fig.subplots_adjust(hspace=0.42, wspace=0.35, top=0.88)
    f_m = np.asarray(s1["per_arm_runs"]["A0_B0_C0"][0]["freq_transfer"]["F_M_hz"], dtype=float)
    f_s = np.asarray(s1["per_arm_runs"]["A0_B0_C0"][0]["freq_transfer"]["F_S_hz"], dtype=float)
    g_ms_d = np.asarray([r["freq_transfer"]["abs_G_MS_by_f"] for r in s1["per_arm_runs"]["A0_B0_C0"]], dtype=float)
    g_ms_s = np.asarray([r["freq_transfer"]["abs_G_MS_by_f"] for r in s1["per_arm_runs"]["A1_B0_C0"]], dtype=float)
    g_sm_d = np.asarray([r["freq_transfer"]["abs_G_SM_by_f"] for r in s1["per_arm_runs"]["A0_B0_C0"]], dtype=float)
    g_sm_s = np.asarray([r["freq_transfer"]["abs_G_SM_by_f"] for r in s1["per_arm_runs"]["A1_B0_C0"]], dtype=float)
    for arr, col, lbl in [(g_ms_d, "#607d8b", "Dendritic FF"), (g_ms_s, C_EXC, "Somatic FF")]:
        for row in arr:
            axes[0, 0].plot(f_m, row, color=col, lw=0.5, alpha=0.25)
        axes[0, 0].plot(f_m, arr.mean(axis=0), "o-", color=col, ms=3, lw=1.5, label=lbl)
    axes[0, 0].set_xlabel("Freq (Hz)"); axes[0, 0].set_ylabel("|G_{L4→L2/3}(f)|")
    axes[0, 0].set_title("Feedforward transfer (8 seeds + mean)")
    axes[0, 0].legend(frameon=False, fontsize=5.8)
    panel_lbl(axes[0, 0], "A")

    for arr, col, lbl in [(g_sm_d, "#607d8b", "Dendritic FF"), (g_sm_s, C_LFP, "Somatic FF")]:
        axes[0, 1].plot(f_s, arr.mean(axis=0), "s-", color=col, ms=3, lw=1.4, label=lbl)
    axes[0, 1].set_xlabel("Freq (Hz)"); axes[0, 1].set_ylabel("|G_{L2/3→L4}(f)|")
    axes[0, 1].set_title("Reverse transfer |G_{L2/3→L4}(f)|")
    axes[0, 1].legend(frameon=False, fontsize=5.8)
    panel_lbl(axes[0, 1], "B")

    p1 = s1["per_seed_paired_arrays"]
    for a0, a1 in zip(p1["A0_abs_G_MS_gm"], p1["A1_abs_G_MS_gm"]):
        axes[1, 0].plot([0, 1], [a0, a1], "o-", color="#90a4ae", ms=3, lw=0.8)
    axes[1, 0].plot([0, 1], [np.mean(p1["A0_abs_G_MS_gm"]), np.mean(p1["A1_abs_G_MS_gm"])], "s-", color=C_EXC, ms=5, lw=1.8)
    axes[1, 0].set_xticks([0, 1]); axes[1, 0].set_xticklabels(["Dend. FF", "Somatic FF"])
    axes[1, 0].set_ylabel("γ-band |G_{M→S}|")
    axes[1, 0].set_title("Paired 4.98× γ gain (p=0.0156)")
    panel_lbl(axes[1, 0], "C")

    for a0, a1 in zip(p1["A0_DAI_G_gm"], p1["A1_DAI_G_gm"]):
        axes[1, 1].plot([0, 1], [a0, a1], "o-", color="#90a4ae", ms=3, lw=0.8)
    axes[1, 1].plot([0, 1], [np.mean(p1["A0_DAI_G_gm"]), np.mean(p1["A1_DAI_G_gm"])], "s-", color=C_LFP, ms=5, lw=1.8)
    axes[1, 1].axhline(0, color="#263238", ls="--", lw=0.7)
    axes[1, 1].set_xticks([0, 1]); axes[1, 1].set_xticklabels(["Dend. FF", "Somatic FF"])
    axes[1, 1].set_ylabel("DAI_{M→S, γ}")
    axes[1, 1].set_title("Directional asymmetry Δ = +0.992")
    panel_lbl(axes[1, 1], "D")
    fig.suptitle("Supplementary Fig. S18 (Simulation, n=8): Frequency-resolved feedforward transfer", fontsize=8.4, fontweight="bold")
    savefig(fig, "figS18_freq_resolved_feedforward_transfer.png")

    # S19: Frequency-resolved feedback transfer & axial-current polarity (from retained NPZs)
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2))
    fig.subplots_adjust(hspace=0.42, wspace=0.35, top=0.88)
    g_sm_fb_dend, g_sm_fb_soma = [], []
    for seed in range(1, 9):
        _, _, fs_v, gsm_d = _compute_fft_tf_from_npz(ROOT / f"outputs/lansa_cl1_t3_stage1/prod/cl1_t3_s1_A0_B0_C0_s{seed}_T8.npz")
        _, _, _, gsm_s = _compute_fft_tf_from_npz(ROOT / f"outputs/lansa_cl1_t3_stage2b/prod/cl1_t3_s2b_A0_Bsoma_C0_s{seed}_T8.npz")
        g_sm_fb_dend.append(gsm_d)
        g_sm_fb_soma.append(gsm_s)
    g_sm_fb_dend = np.asarray(g_sm_fb_dend)
    g_sm_fb_soma = np.asarray(g_sm_fb_soma)
    axes[0, 0].axvspan(10, 30, color="#e3f2fd", alpha=0.6)
    axes[0, 0].plot(fs_v, g_sm_fb_dend.mean(axis=0), "o-", color="#6a1b9a", ms=3, label="Dendritic FB")
    axes[0, 0].fill_between(fs_v, g_sm_fb_dend.mean(axis=0) - g_sm_fb_dend.std(axis=0, ddof=1)/np.sqrt(8),
                            g_sm_fb_dend.mean(axis=0) + g_sm_fb_dend.std(axis=0, ddof=1)/np.sqrt(8), color="#6a1b9a", alpha=0.18)
    axes[0, 0].plot(fs_v, g_sm_fb_soma.mean(axis=0), "s--", color=C_LFP, ms=3, label="Somatic FB")
    axes[0, 0].set_xlabel("Freq (Hz)"); axes[0, 0].set_ylabel("|G_{L2/3→L4}(f)|")
    axes[0, 0].set_title("Feedback transfer (n=8 seeds)")
    axes[0, 0].legend(frameon=False, fontsize=5.8)
    panel_lbl(axes[0, 0], "A")

    p2b = s2b["per_seed_2x2_arrays"]
    for a0, a1 in zip(p2b["A0_Bsoma_C0_DAI_SM_ab"], p2b["A0_B0_C0_DAI_SM_ab"]):
        axes[0, 1].plot([0, 1], [a0, a1], "o-", color="#90a4ae", ms=3, lw=0.8)
    axes[0, 1].plot([0, 1], [np.mean(p2b["A0_Bsoma_C0_DAI_SM_ab"]), np.mean(p2b["A0_B0_C0_DAI_SM_ab"])], "s-", color="#6a1b9a", ms=5, lw=1.8)
    axes[0, 1].set_xticks([0, 1]); axes[0, 1].set_xticklabels(["Soma FB", "Dend. FB"])
    axes[0, 1].set_ylabel("DAI_{S→M, αβ}")
    axes[0, 1].set_title("α/β FB attenuation (p=0.0234)")
    panel_lbl(axes[0, 1], "B")

    axes[1, 0].hist(p2b["A0_cos_dphi_ab"], bins=6, color=C_LFP, alpha=0.75, label="A0")
    axes[1, 0].axvline(0.0, color=C_RED, ls="--", lw=0.9)
    axes[1, 0].axvline(np.mean(p2b["A0_cos_dphi_ab"]), color="#111111", lw=1.2)
    axes[1, 0].set_xlabel("cos Δφ_{αβ} (polarity alignment)")
    axes[1, 0].set_ylabel("Seed count")
    axes[1, 0].set_title("No dipole flip (mean cos = +0.303)")
    panel_lbl(axes[1, 0], "C")

    axes[1, 1].bar([0, 1], [np.mean(p2b["M_AMPA_soma_A0_Bdend"]) * 1e-3, np.mean(p2b["M_AMPA_soma_A0_Bsoma"]) * 1e-3],
                   color=[C_EXC, C_LFP], width=0.5)
    axes[1, 1].axhline(0, color="#111111", lw=0.7)
    axes[1, 1].set_xticks([0, 1]); axes[1, 1].set_xticklabels(["Dend. FB", "Soma FB"])
    axes[1, 1].set_ylabel("L4 AMPA current (nA/Hz)")
    axes[1, 1].set_title("L4 dendritic (+792) vs somatic (−77)")
    panel_lbl(axes[1, 1], "D")
    fig.suptitle("Supplementary Fig. S19 (Simulation, n=8): Feedback transfer & axial-current polarity", fontsize=8.4, fontweight="bold")
    savefig(fig, "figS19_freq_resolved_feedback_and_polarity.png")

    # S20: SST activation gamma-shielding null & passive dendritic admittance
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2))
    fig.subplots_adjust(hspace=0.42, wspace=0.35, top=0.88)
    g_c0, g_c1 = [], []
    for seed in range(1, 9):
        fm_v, gms_0, _, _ = _compute_fft_tf_from_npz(ROOT / f"outputs/lansa_cl1_t3_stage1/prod/cl1_t3_s1_A1_B0_C0_s{seed}_T8.npz")
        _, gms_1, _, _ = _compute_fft_tf_from_npz(ROOT / f"outputs/lansa_cl1_t3_stage2a/prod/cl1_t3_s2a_A1_B0_C1_s{seed}_T8.npz")
        g_c0.append(gms_0)
        g_c1.append(gms_1)
    g_c0, g_c1 = np.asarray(g_c0), np.asarray(g_c1)
    axes[0, 0].plot(fm_v, g_c0.mean(axis=0), "o-", color="#607d8b", ms=3, label="Baseline SST")
    axes[0, 0].plot(fm_v, g_c1.mean(axis=0), "s--", color=C_SST, ms=3, label="+700 pA SST")
    axes[0, 0].set_xlabel("Freq (Hz)"); axes[0, 0].set_ylabel("|G_{L4→L2/3}(f)|")
    axes[0, 0].set_title("SST activation does not shield γ (n=8)")
    axes[0, 0].legend(frameon=False, fontsize=5.8)
    panel_lbl(axes[0, 0], "A")

    p2a = s2a["per_seed_2x2_arrays"]
    r_a0 = np.asarray(p2a["A0_B0_C1_G_MS"]) / np.asarray(p2a["A0_B0_C0_G_MS"])
    r_a1 = np.asarray(p2a["A1_B0_C1_G_MS"]) / np.asarray(p2a["A1_B0_C0_G_MS"])
    axes[0, 1].bar([0, 1], [r_a0.mean(), r_a1.mean()], yerr=[r_a0.std(ddof=1)/np.sqrt(8), r_a1.std(ddof=1)/np.sqrt(8)],
                   color=["#78909c", C_SST], width=0.5, capsize=3)
    axes[0, 1].axhline(1.0, color="#111111", ls="--", lw=0.7)
    axes[0, 1].set_xticks([0, 1]); axes[0, 1].set_xticklabels(["Dend. FF", "Soma FF"])
    axes[0, 1].set_ylabel("γ retention ratio (C1/C0)")
    axes[0, 1].set_title("Observed null (p_Holm = 1.0)")
    panel_lbl(axes[0, 1], "B")

    # C: Analytical passive dendritic admittance |Y_0(omega)| vs omega*C_d
    f_an = np.linspace(1, 150, 300)
    om = 2 * np.pi * f_an
    g0, cd, dg = 10.0, 0.100, 12.822
    axes[1, 0].plot(f_an, np.full_like(f_an, g0), "--", color="#78909c", label="g_eff,0 = 10 nS")
    axes[1, 0].plot(f_an, om * cd, "-", color=C_LFP, label="ωC_d (100 pF)")
    axes[1, 0].axhline(dg, color=C_SST, ls=":", label="Δg_SST = 12.82 nS")
    axes[1, 0].set_xlabel("Freq (Hz)"); axes[1, 0].set_ylabel("Admittance (nS)")
    axes[1, 0].set_title("Analytical: capacitive susceptance")
    axes[1, 0].legend(frameon=False, fontsize=5.3)
    panel_lbl(axes[1, 0], "C")

    # D: Shunting % across C_d values
    for cd_v, col, ls in [(0.05, "#78909c", "--"), (0.10, C_SST, "-"), (0.20, C_LFP, "-.")]:
        sh = 100.0 * (1.0 - np.sqrt(g0**2 + (om * cd_v)**2) / np.sqrt((g0 + dg)**2 + (om * cd_v)**2))
        axes[1, 1].plot(f_an, sh, color=col, ls=ls, label=f"C_d = {int(cd_v*1000)} pF")
    axes[1, 1].plot([20, 80], [38.36, 7.16], "o", color=C_SST, ms=4)
    axes[1, 1].set_xlabel("Freq (Hz)"); axes[1, 1].set_ylabel("Shunting (%)")
    axes[1, 1].set_title("Analytical: 38.4% (20 Hz) vs 7.2% (80 Hz)")
    axes[1, 1].legend(frameon=False, fontsize=5.5)
    panel_lbl(axes[1, 1], "D")
    fig.suptitle("Supplementary Fig. S20 (Simulation Null vs Analytical): SST activation & dendritic admittance", fontsize=8.4, fontweight="bold")
    savefig(fig, "figS20_sst_activation_shielding_and_admittance.png")

    # S21: Layer-specific 12-ch current-source contributions
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2))
    fig.subplots_adjust(hspace=0.42, wspace=0.35, top=0.88)
    z_mp = np.linspace(-0.6, 0.4, len(sr["part_b_lfp_12ch_ab_decomposition"]["ref_guide_tube_200um"]["A0_B0_C0"]["mean_profiles"]["p_full"]))
    for col_i, (ref_k, ttl) in enumerate([("ref_guide_tube_200um", "200 μm guide tube"), ("unipolar_inf", "Unipolar ∞")]):
        mp = sr["part_b_lfp_12ch_ab_decomposition"][ref_k]["A0_B0_C0"]["mean_profiles"]
        for k, col, ls, lbl in [("p_full", "#111111", "-", "Full"), ("p_S", C_EXC, "--", "L2/3"),
                                ("p_M", "#607d8b", "-.", "L4"), ("p_D", C_LFP, ":", "L5/6")]:
            v = np.asarray(mp[k], dtype=float)
            axes[0, col_i].plot(v / np.max(v), z_mp, color=col, ls=ls, lw=1.3, label=lbl)
        axes[0, col_i].invert_yaxis()
        axes[0, col_i].set_xlabel("Normalized α/β power")
        axes[0, col_i].set_ylabel("Depth rel. L4 (mm)")
        axes[0, col_i].set_title(ttl)
        if col_i == 0:
            axes[0, col_i].legend(frameon=False, fontsize=5.5)
        panel_lbl(axes[0, col_i], ("A" if col_i == 0 else "B"))

    # C: Layer variance shares across all 4 arms
    arms4 = ["A0_B0_C0", "A0_Bsoma_C0", "A1_B0_C0", "A1_Bsoma_C0"]
    s_sh = [sr["part_b_lfp_12ch_ab_decomposition"]["ref_guide_tube_200um"][a]["diag_power_share"]["S"] * 100 for a in arms4]
    m_sh = [sr["part_b_lfp_12ch_ab_decomposition"]["ref_guide_tube_200um"][a]["diag_power_share"]["M"] * 100 for a in arms4]
    d_sh = [sr["part_b_lfp_12ch_ab_decomposition"]["ref_guide_tube_200um"][a]["diag_power_share"]["D"] * 100 for a in arms4]
    x4 = np.arange(4)
    axes[1, 0].bar(x4, s_sh, color=C_EXC, label="L2/3")
    axes[1, 0].bar(x4, m_sh, bottom=s_sh, color="#607d8b", label="L4")
    axes[1, 0].bar(x4, d_sh, bottom=np.array(s_sh) + np.array(m_sh), color=C_LFP, label="L5/6")
    axes[1, 0].set_xticks(x4); axes[1, 0].set_xticklabels(["Dend\nFF/FB", "Dend FF\nSoma FB", "Soma FF\nDend FB", "Soma\nFF/FB"], fontsize=5.7)
    axes[1, 0].set_ylabel("200 μm LFP α/β share (%)")
    axes[1, 0].set_title("Superficial L2/3 dominates (53–86%)")
    axes[1, 0].legend(frameon=False, fontsize=5.4, ncol=3, loc="upper right")
    panel_lbl(axes[1, 0], "C")

    # D: Peak depth of deep L5/6 layer contribution
    zpks = [sr["part_b_lfp_12ch_ab_decomposition"]["ref_guide_tube_200um"][a]["z_pk_mm"]["D"] for a in arms4]
    axes[1, 1].bar(x4, zpks, color=C_LFP, width=0.5)
    axes[1, 1].axhline(0.30, color=C_EMP, ls="--", lw=0.8, label="Empirical +0.30 mm")
    axes[1, 1].set_xticks(x4); axes[1, 1].set_xticklabels(["A0B0", "A0Bs", "A1B0", "A1Bs"], fontsize=6.0)
    axes[1, 1].set_ylabel("L5/6 peak depth (mm)")
    axes[1, 1].set_title("Deep unit peaks at +0.10 mm, not +0.30")
    axes[1, 1].legend(frameon=False, fontsize=5.5)
    panel_lbl(axes[1, 1], "D")
    fig.suptitle("Supplementary Fig. S21 (12-Ch Closure Simulation): Layer-specific current-source expression", fontsize=8.4, fontweight="bold")
    savefig(fig, "figS21_layer_current_sources_12ch_expression.png")


# ===========================================================================
# PART V — CURRENT-SOURCE GEOMETRY & CROSS-AREA GENERALIZATION (S22–S26)
# ===========================================================================
def make_s22_to_s26() -> None:
    t4 = load_json("results/anatomy/lansa_t4_coherence_and_asymmetry.json")
    hb = load_json("results/anatomy/lansa_hierarchy_and_t4_bounds.json")
    het = load_json("results/anatomy/lansa_heterogeneity_and_coherence.json")
    idn = load_json("results/anatomy/lansa_identifiability_and_constraints.json")
    ni = load_json("results/anatomy/lansa_noise_and_identifiability.json")
    ten = load_json("results/anatomy/macaque_population_tensor.json")
    yd = load_json("docs/laminar_motif/data/lansa_lfp_Y.json")
    depths = np.asarray(yd["axes"]["bin_center_rel_L4"], dtype=float)
    freqs = np.asarray(yd["axes"]["freq_hz"], dtype=float)
    Y = np.asarray(yd["Y"], dtype=float)
    areas = list(yd["axes"]["areas"])
    m_ab = (freqs >= 10) & (freqs <= 30)
    proto_ab = Y[:, m_ab, :].mean(axis=(1, 2))

    def phi_dist(z, z_snk=0.30, L_ap=0.30, r0=0.10):
        if L_ap == 0.0:
            return -1.0 / np.sqrt((z - z_snk)**2 + r0**2) + 1.0 / np.sqrt((z - (z_snk - 0.30))**2 + r0**2)
        return -1.0 / np.sqrt((z - z_snk)**2 + r0**2) + (1.0 / L_ap) * (
            np.arcsinh((z_snk - z) / r0) - np.arcsinh((z_snk - L_ap - z) / r0)
        )

    # S22: Dipole geometry atlas (arsinh ratio, 66-pt grid, sink depth sweep, split-sink)
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2))
    fig.subplots_adjust(hspace=0.42, wspace=0.35, top=0.88)
    as_law = t4["exact_asymmetry_law"]
    axes[0, 0].plot([r["L_ap_mm"] for r in as_law], [r["deep_to_return_power_ratio"] for r in as_law], "o-", color=C_LFP)
    axes[0, 0].set_xlabel("Apical return span L_ap (mm)")
    axes[0, 0].set_ylabel("Deep-to-return power ratio")
    axes[0, 0].set_title("Asymmetry grows with apical span")
    panel_lbl(axes[0, 0], "A")

    # B: 66-point 1D point-dipole grid (z_snk x gamma_S/D)
    z_grid = np.linspace(0.10, 0.40, 11)
    g_grid = np.linspace(0.0, 0.50, 6)
    phi_s = phi_dist(depths, z_snk=-0.40, L_ap=0.20)**2; phi_s /= phi_s.max()
    r_mat = np.zeros((len(z_grid), len(g_grid)))
    for zi, zs in enumerate(z_grid):
        phi_d = phi_dist(depths, z_snk=zs, L_ap=0.30)**2; phi_d /= phi_d.max()
        for gi, gsd in enumerate(g_grid):
            p = gsd * phi_s + phi_d
            r_mat[zi, gi] = np.corrcoef(p, proto_ab)[0, 1]
    im_g = axes[0, 1].imshow(r_mat, aspect="auto", cmap="viridis", vmin=0.2, vmax=0.75)
    axes[0, 1].set_xticks(range(len(g_grid))); axes[0, 1].set_xticklabels([f"{g:.1f}" for g in g_grid])
    axes[0, 1].set_yticks(range(0, len(z_grid), 2)); axes[0, 1].set_yticklabels([f"{z_grid[i]:.2f}" for i in range(0, len(z_grid), 2)])
    axes[0, 1].set_xlabel("Power ratio γ_{S/D}"); axes[0, 1].set_ylabel("Sink depth z_snk (mm)")
    axes[0, 1].set_title("66-point dipole grid (r_αβ)")
    fig.colorbar(im_g, ax=axes[0, 1], fraction=0.046, pad=0.03)
    panel_lbl(axes[0, 1], "B")

    # C: Sink depth profiles vs PROTO
    axes[1, 0].plot(proto_ab, depths, color=C_EMP, lw=1.7, label="PROTO")
    for zs, col, ls in [(0.15, C_PROXY, ":"), (0.25, C_LFP, "--"), (0.30, C_SST, "-"), (0.35, C_RED, "-.")]:
        p = phi_dist(depths, z_snk=zs, L_ap=0.30)**2; p /= p.max()
        axes[1, 0].plot(p, depths, color=col, ls=ls, label=f"z_snk={zs:.2f}")
    axes[1, 0].invert_yaxis()
    axes[1, 0].set_xlabel("Norm. α/β power"); axes[1, 0].set_ylabel("Depth rel. L4 (mm)")
    axes[1, 0].set_title("Effect of deep sink position")
    axes[1, 0].legend(frameon=False, fontsize=5.5, loc="upper left")
    panel_lbl(axes[1, 0], "C")

    # D: Quadrupolar split-sink perturbation sweep
    qs = ni["exact_vs_illconditioned"]
    q_sw = load_json("results/anatomy/lansa_noise_and_identifiability.json")
    # Compute split-sink contrast sweep directly from exact formula
    dzs = np.linspace(0.0, 0.12, 13)
    lfp_diff, csd_diff = [], []
    D2 = np.zeros((19, 21))
    for i in range(19):
        D2[i, i], D2[i, i + 1], D2[i, i + 2] = 1.0, -2.0, 1.0
    p0 = phi_dist(depths, 0.30, 0.30)
    c0 = -D2 @ p0
    for dz in dzs:
        ps = 0.5 * (phi_dist(depths, 0.30 - dz, 0.30) + phi_dist(depths, 0.30 + dz, 0.30))
        cs_v = -D2 @ ps
        lfp_diff.append(100.0 * np.linalg.norm(ps - p0) / np.linalg.norm(p0))
        csd_diff.append(100.0 * np.linalg.norm(cs_v - c0) / np.linalg.norm(c0))
    axes[1, 1].plot(dzs, lfp_diff, "o-", color=C_LFP, ms=3, label="LFP rel. diff (%)")
    axes[1, 1].plot(dzs, csd_diff, "s-", color=C_CSD, ms=3, label="1D CSD rel. diff (%)")
    axes[1, 1].set_xlabel("Split half-width Δz (mm)"); axes[1, 1].set_ylabel("Relative change (%)")
    axes[1, 1].set_title("Split-sink: CSD 4.1× more sensitive")
    axes[1, 1].legend(frameon=False, fontsize=5.6)
    panel_lbl(axes[1, 1], "D")
    fig.suptitle("Supplementary Fig. S22 (Analytical): Dipole geometry, sink depth, and split-sink atlas", fontsize=8.4, fontweight="bold")
    savefig(fig, "figS22_dipole_geometry_atlas.png")

    # S23: Coherence-dependent attainable r(xi) across all 11 areas + PROTO (canonical T4 operators)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from jomission.anatomy.lansa_t4_analytical import distributed_return_dipole_potential, two_point_dipole_potential
    v_s_2, _ = two_point_dipole_potential(depths, -0.45, -0.25, sigma_e_S_per_m=0.3, eps_mm=0.08)
    v_d_2, _ = distributed_return_dipole_potential(depths, 0.30, -0.05, 0.25, sigma_e_S_per_m=0.3, eps_mm=0.08)
    a_t = 0.20 * (v_s_2**2) + (v_d_2**2)
    b_t = 2.0 * np.sqrt(0.20) * (v_s_2 * v_d_2)
    y_proto_med = np.median(Y, axis=2)[:, m_ab].mean(axis=1)
    xis = np.linspace(-1.0, 1.0, 201)
    panels = [("PROTO", y_proto_med)] + [(a, Y[:, m_ab, i].mean(axis=1)) for i, a in enumerate(areas)]
    per_kkt = hb["hierarchy_cone_audit"]["per_area"]
    per_coh = het["coherence_attainability_gamma_0p20"]["per_area"]

    fig, axes = plt.subplots(3, 4, figsize=(7.4, 5.8), sharex=True, sharey=True)
    for idx, (lbl, tgt) in enumerate(panels):
        ax = axes.flat[idx]
        r_xi = [np.corrcoef(a_t + xi * b_t, tgt)[0, 1] for xi in xis]
        ax.axvspan(-0.40, 0.40, color="#e8f5e9", alpha=0.8)
        ax.axhline(0.60, color="#111111", ls="--", lw=0.7)
        ax.axhline(per_kkt[lbl]["global_max_r_ab_kkt"], color=C_RED, ls=":", lw=0.8)
        ax.plot(xis, r_xi, color=C_LFP, lw=1.4)
        rmax = max(r_xi)
        col_t = C_RED if rmax < 0.60 else C_SST
        ax.set_title(f"{lbl} (max={rmax:.2f})", fontsize=7.0, fontweight="bold", color=col_t)
        ax.set_ylim(-0.2, 0.85)
        if idx % 4 == 0:
            ax.set_ylabel("r_αβ(ξ)")
        if idx >= 8:
            ax.set_xlabel("Coherence ξ")
    fig.subplots_adjust(hspace=0.34, wspace=0.16, top=0.90)
    fig.suptitle("Supplementary Fig. S23 (Analytical): Coherence attainability r_αβ(ξ) across 11 areas (γ_{S/D}=0.20)", fontsize=8.3, fontweight="bold")
    savefig(fig, "figS23_coherence_attainability_11areas.png")

    # S24: Empirical vs modeled profiles for all 11 areas + PROTO (including failures V3, 7A)
    fig, axes = plt.subplots(3, 4, figsize=(7.4, 5.8), sharex=True, sharey=True)
    p_incoh = a_t / np.max(a_t)
    for idx, (lbl, tgt) in enumerate(panels):
        ax = axes.flat[idx]
        r_xi = [np.corrcoef(a_t + xi * b_t, tgt)[0, 1] for xi in xis]
        xi_best = xis[int(np.argmax(r_xi))]
        p_best = a_t + xi_best * b_t
        p_best = p_best / np.max(p_best)
        ax.plot(tgt / np.max(tgt), depths, color=C_EMP, lw=1.6, label="Empirical")
        ax.plot(p_incoh, depths, color=C_PROXY, lw=1.1, ls="--", label="Incoh. (ξ=0)")
        ax.plot(p_best, depths, color=C_LFP, lw=1.2, label=f"Best (ξ={xi_best:+.2f})")
        ax.set_title(f"{lbl} (r*={max(r_xi):.2f})", fontsize=6.9, fontweight="bold")
        if idx % 4 == 0:
            ax.set_ylabel("Depth (mm)")
        if idx >= 8:
            ax.set_xlabel("Norm. α/β")
        if idx == 0:
            ax.legend(frameon=False, fontsize=4.8, loc="upper left")
    axes.flat[0].invert_yaxis()
    fig.subplots_adjust(hspace=0.30, wspace=0.16, top=0.90)
    fig.suptitle("Supplementary Fig. S24 (Empirical vs Analytical): Area-by-area α/β profile fits & failures", fontsize=8.3, fontweight="bold")
    savefig(fig, "figS24_area_empirical_vs_modeled_profiles.png")

    # S25: Chen 2023 macaque anatomy & 8-area OLS heterogeneity
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2))
    fig.subplots_adjust(hspace=0.44, wspace=0.36, top=0.88)
    reg = het["heterogeneity_regression_8_unambiguous_areas"]
    areas8 = reg["areas"]
    r_inc_8 = [per_coh[a]["r_incoherent"] for a in areas8]
    # A: Area-level CHC & SST/PV across hierarchy (from macaque_population_tensor.json)
    hier_areas = ["V1", "V3d", "V4", "MT", "MST", "TEO", "LIPd", "8Av", "46d"]
    chc_vals = [ten["areas"][a]["mmc5_area_neuronal_composition"]["CHC"] * 100.0 for a in hier_areas if a in ten["areas"]]
    h_lbls = [a for a in hier_areas if a in ten["areas"]]
    axes[0, 0].bar(range(len(h_lbls)), chc_vals, color="#6a1b9a", width=0.6)
    axes[0, 0].set_xticks(range(len(h_lbls))); axes[0, 0].set_xticklabels(h_lbls, rotation=35, ha="right", fontsize=5.8)
    axes[0, 0].set_ylabel("Chandelier (CHC) %")
    axes[0, 0].set_title("Chen 2023: ~4× CHC gradient")
    panel_lbl(axes[0, 0], "A")

    # B: n=1 laminar SST/PV in V1 and V4 vs model
    axes[0, 1].plot([0, 1, 2], [0.25, 1.00, 2.00], "o--", color="#616161", label="Model ramp")
    axes[0, 1].plot([0, 1, 2], [1.688, 0.558, 1.584], "s-", color=C_PV, label="V1 (n=1)")
    axes[0, 1].plot([0, 1, 2], [1.498, 0.815, 1.227], "^-", color=C_SST, label="V4 (n=1)")
    axes[0, 1].set_xticks([0, 1, 2]); axes[0, 1].set_xticklabels(["L2/3", "L4", "L5/6"])
    axes[0, 1].set_ylabel("SST / PV ratio")
    axes[0, 1].set_title("Provisional n=1 laminar U-shape")
    axes[0, 1].legend(frameon=False, fontsize=5.6)
    panel_lbl(axes[0, 1], "B")

    # C: 8-area OLS SST/PV vs r_incoh
    amap = {"V1": ["V1"], "V4": ["V4"], "MT": ["MT"], "MST": ["MST"], "TEO": ["TEO"],
            "LIP": ["LIPd", "LIPv"], "8A": ["8Ad", "8Av"], "PFC": ["46d", "46v"]}
    sst_pv_8 = [
        np.mean([ten["areas"][k]["mmc5_area_neuronal_composition"]["SST"] / ten["areas"][k]["mmc5_area_neuronal_composition"]["PV"] for k in amap[a]])
        for a in areas8
    ]
    axes[1, 0].scatter(sst_pv_8, r_inc_8, color=C_LFP, s=28)
    for a, xv, yv in zip(areas8, sst_pv_8, r_inc_8):
        axes[1, 0].text(xv, yv + 0.005, a, fontsize=5.6, ha="center")
    axes[1, 0].axhline(0.60, color="#111111", ls="--", lw=0.7)
    axes[1, 0].set_xlabel("Area SST / PV (Chen 2023)")
    axes[1, 0].set_ylabel("r_incoh")
    axes[1, 0].set_title("8-area OLS null (r=−0.56, p=0.148)")
    panel_lbl(axes[1, 0], "C")

    # D: Statistical power curve for n=8
    rs = np.linspace(0.05, 0.90, 50)
    # Fisher z approx power for n=8, alpha=0.05 two-sided
    from scipy.stats import norm
    z_crit = norm.ppf(0.975)
    pwr = 1.0 - norm.cdf(z_crit - np.sqrt(5.0) * np.arctanh(rs)) + norm.cdf(-z_crit - np.sqrt(5.0) * np.arctanh(rs))
    axes[1, 1].plot(rs, pwr * 100.0, color=C_RED, lw=1.5)
    axes[1, 1].plot([0.50], [22.3], "o", color="#111111", ms=4.5)
    axes[1, 1].text(0.52, 24, "r=0.50: 22.3% power", fontsize=6.0)
    axes[1, 1].axhline(80.0, color="#607d8b", ls="--", lw=0.7)
    axes[1, 1].set_xlabel("True correlation |r|")
    axes[1, 1].set_ylabel("Power at n=8, α=0.05 (%)")
    axes[1, 1].set_title("Post-hoc power constraint")
    panel_lbl(axes[1, 1], "D")
    fig.suptitle("Supplementary Fig. S25 (Anatomy & Regression): Chen 2023 composition & cross-area test", fontsize=8.3, fontweight="bold")
    savefig(fig, "figS25_macaque_anatomy_chen2023_heterogeneity.png")

    # S26: LFP/CSD inverse problem, 3 silent current modes, noise DPI & constraint funnel
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2))
    fig.subplots_adjust(hspace=0.44, wspace=0.36, top=0.88)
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
    axes[0, 0].semilogy(range(1, 21), s_lfp / s_lfp[0], "o-", ms=2.8, color=C_LFP, label="LFP (κ=535.8)")
    axes[0, 0].semilogy(range(1, 20), s_csd / s_csd[0], "s-", ms=2.8, color=C_CSD, label="1D CSD (κ=14.9)")
    axes[0, 0].set_xlabel("Mode index"); axes[0, 0].set_ylabel("σ_i / σ_1")
    axes[0, 0].set_title("Matched-grid conditioning (36.1×)")
    axes[0, 0].legend(frameon=False, fontsize=5.8)
    panel_lbl(axes[0, 0], "A")

    # B: Three unit-norm sub-grid silent modes (N=41, M=21)
    z_sub = np.linspace(-0.6, 0.4, 41)
    K_under = 1.0 / (4 * np.pi * sigma * np.sqrt((z_c[:, None] - z_sub[None, :])**2 + r0**2))
    u_sub, _, _ = np.linalg.svd(np.ones((41, 1)), full_matrices=True)
    Q_sub = u_sub[:, 1:]
    _, _, vt_sub = np.linalg.svd(K_under @ Q_sub, full_matrices=True)
    for mi, col, lbl in [(-1, C_SST, "Mode 40"), (-2, C_LFP, "Mode 39"), (-3, C_PROXY, "Mode 38")]:
        imode = Q_sub @ vt_sub[mi]
        axes[0, 1].plot(imode / np.max(np.abs(imode)), z_sub, color=col, lw=1.0, label=lbl)
    axes[0, 1].invert_yaxis()
    axes[0, 1].set_xlabel("Normalized silent I_m(z)"); axes[0, 1].set_ylabel("Depth (mm)")
    axes[0, 1].set_title("Sub-grid silent modes (dim ker=19)")
    axes[0, 1].legend(frameon=False, fontsize=5.5)
    panel_lbl(axes[0, 1], "B")

    # C: Noise sweep DPI vs raw SNR
    ns = ni["propagated_lfp_noise"]["noise_sweep"]
    lcs = [r["corr_length_mm"] for r in ns]
    axes[1, 0].plot(lcs, [r["raw_ratio_csd_over_lfp"] for r in ns], "o-", color=C_EXC, label="Unwhitened ratio")
    axes[1, 0].plot(lcs, [r["dpi_ratio_csd_over_lfp_whitened"] for r in ns], "s-", color=C_LFP, label="Whitened DPI (≤1)")
    axes[1, 0].axhline(1.0, color="#111111", ls="--", lw=0.7)
    axes[1, 0].axvline(0.2005, color="#78909c", ls=":", lw=0.8)
    axes[1, 0].set_xlabel("Noise corr. length ℓ_c (mm)"); axes[1, 0].set_ylabel("SNR_CSD / SNR_LFP")
    axes[1, 0].set_title("DPI bound & ℓ_c* = 0.2005 mm")
    axes[1, 0].legend(frameon=False, fontsize=5.6)
    panel_lbl(axes[1, 0], "C")

    # D: Constraint funnel (1,512 -> 24 -> 4) relocated from Main Fig 6D
    stages = ["Full dipole\ngrid", "LFP match\n(r ≥ 0.60)", "Phys. coh.\n(|ξ| ≤ 0.40)"]
    cnts = [1512, 24, 4]
    bars = axes[1, 1].bar([0, 1, 2], cnts, color=["#90a4ae", C_LFP, C_SST], width=0.5)
    axes[1, 1].set_yscale("log"); axes[1, 1].set_ylim(1, 4000)
    axes[1, 1].set_xticks([0, 1, 2]); axes[1, 1].set_xticklabels(stages, fontsize=6.0)
    axes[1, 1].set_ylabel("Admissible configs (log)")
    axes[1, 1].set_title("Joint constraint funnel (1,512 → 4)")
    for b, v in zip(bars, cnts):
        axes[1, 1].text(b.get_x() + b.get_width()/2, v * 1.18, str(v), ha="center", fontsize=6.8, fontweight="bold")
    panel_lbl(axes[1, 1], "D")
    fig.suptitle("Supplementary Fig. S26 (Analytical): Inverse problem, silent modes, DPI, and constraint funnel", fontsize=8.2, fontweight="bold")
    savefig(fig, "figS26_inverse_problem_silent_modes_and_funnel.png")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    make_s01_to_s04()
    print("DONE_PART_I_S01_S04", flush=True)
    make_s05_to_s10()
    print("DONE_PART_II_S05_S10", flush=True)
    make_s11_to_s16()
    print("DONE_PART_III_S11_S16", flush=True)
    make_s17_to_s21()
    print("DONE_PART_IV_S17_S21", flush=True)
    make_s22_to_s26()
    print("DONE_PART_V_S22_S26", flush=True)
    print("GENERATED_26_LANSA_V2_5_SUPPLEMENT_FIGURES")


if __name__ == "__main__":
    main()
