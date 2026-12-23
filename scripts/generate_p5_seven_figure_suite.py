#!/usr/bin/env python3
"""Generate all 7 P5 publication figures into paper/_archive/jomission_lansa_v4_herrera/figures/ and results/viz/lansa_p5/."""
from __future__ import annotations

import argparse
import json
import pathlib
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
P5_JSON = ROOT / "results" / "lansa_divergence" / "lansa_p5_seven_figure_programme_v1.json"
PROTO_JSON = ROOT / "docs" / "laminar_motif" / "data" / "lansa_lfp_Y.json"
OUT_PAPER = ROOT / "paper" / "_archive" / "jomission_lansa_v4_herrera" / "figures"
OUT_VIZ = ROOT / "results" / "viz" / "lansa_p5"
OUT_PAPER.mkdir(parents=True, exist_ok=True)
OUT_VIZ.mkdir(parents=True, exist_ok=True)

PARULA = LinearSegmentedColormap.from_list(
    "parula",
    ["#352A87", "#0F5CDD", "#1481D6", "#06A4CA", "#2EB7A4", "#87BF77", "#D1BB59", "#FEC832", "#F9FB0E"],
)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.0,
    "figure.dpi": 220,
})


def _save(fig: plt.Figure, name: str) -> None:
    p_paper = OUT_PAPER / name
    p_viz = OUT_VIZ / name
    fig.savefig(p_paper, dpi=220, bbox_inches="tight")
    plt.close(fig)
    shutil.copy2(p_paper, p_viz)


def _draw_sl_panel(
    ax: plt.Axes,
    R_map: np.ndarray,
    freqs: np.ndarray,
    channels: np.ndarray,
    title: str,
    *,
    show_ylabel: bool = True,
    show_xlabel: bool = True,
    vmin: float = 0.25,
    fs_title: float = 8.8,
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
    y_bar = float(channels[0]) - 0.05
    ax.plot([10.0, 30.0], [y_bar, y_bar], color="#0000FF", lw=2.5, clip_on=False)
    ax.plot([50.0, float(freqs[-1])], [y_bar, y_bar], color="#FF0000", lw=2.5, clip_on=False)
    ax.set_title(title, fontsize=fs_title, fontweight="bold", pad=8)
    if show_xlabel:
        ax.set_xlabel("Frequency (Hz)")
    if show_ylabel:
        ax.set_ylabel("Depth rel. L4 (mm)")
    return im


def make_fig1(p5: dict) -> None:
    ma = p5["module_a_rate_matched_baseline"]
    cnt = ma["counts"]
    pmat = np.asarray(ma["allen_prob_matrix"], dtype=np.float64)
    pnames = ma["pop_names"]

    fig = plt.figure(figsize=(14.5, 5.2), constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.35, 1.15])

    # A. Chen 2023 Counts
    ax = fig.add_subplot(gs[0, 0])
    lays = ["S (L2/3)", "M (L4)", "D (L5/6)"]
    lkeys = ["S", "M", "D"]
    bottom = np.zeros(3)
    for ct, col in [("E", "#7030A0"), ("PV", "#0F5CDD"), ("SST", "#E67E22"), ("VIP", "#16A085")]:
        vals = np.array([cnt[f"{lk}_{ct}"] for lk in lkeys], dtype=float)
        ax.bar(lays, vals, bottom=bottom, label=ct, color=col, edgecolor="k", lw=0.5, width=0.55)
        bottom += vals
    ax.set_ylabel("Neuron count (N = 5,000)")
    ax.set_title("A. Macaque V1 Composition (Chen 2023)", fontweight="bold")
    ax.legend(ncol=2, frameon=True)

    # B. Full 12x12 Allen V1 Connectivity Matrix
    ax = fig.add_subplot(gs[0, 1])
    im = ax.imshow(pmat, cmap="viridis", aspect="auto")
    ax.set_xticks(np.arange(12))
    ax.set_yticks(np.arange(12))
    ax.set_xticklabels(pnames, rotation=45, ha="right", fontsize=6.8)
    ax.set_yticklabels(pnames, fontsize=6.8)
    ax.set_xlabel("Postsynaptic population")
    ax.set_ylabel("Presynaptic population")
    ax.set_title("B. Full 12×12 Allen V1 Connectivity (K-Scaled)", fontweight="bold")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("Connection probability p_eff")

    # C. Spiking -> Cable LFP Pipeline Schematic
    ax = fig.add_subplot(gs[0, 2])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("C. End-to-End Biophysical Pipeline", fontweight="bold")
    steps = [
        (8.0, "1. 3D Macaque V1 Column (N = 5,000)\nChen 2023 densities + 3D Allen (σ_xy=0.20mm)\nIntralaminar PV, 3D delays (1–9 ms), α_eph=1.0"),
        (5.4, "2. Homeostatic Rate Matching (Zero Spectral Loss)\nTargets awake V1 rates: E 2/4/5, PV 15/18/16,\nSST 6/7/8, VIP 8/6/5 Hz (sync=0.000, Fano≈0.83)"),
        (2.8, "3. Exact Population-Sum Cable LFP (P_indep + P_coh)\n32-seg Rall cables (Kirchhoff err < 1e-12)\nOff-probe pia (-0.70 mm) & 0°..90° angular probe"),
        (0.4, "4. Dynamic & Statistical Tests (Figs. 03–07)\n2×2×2 E×PV×SST & S×M×D sweeps, twin FTLE,\nand frozen Campbell spatial point-process toy"),
    ]
    for y0, txt in steps:
        box = FancyBboxPatch((0.4, y0), 9.2, 1.75, boxstyle="round,pad=0.1,rounding_size=0.15", fc="#F4F6F9", ec="#2C3E50", lw=1.0)
        ax.add_patch(box)
        ax.text(5.0, y0 + 0.88, txt, ha="center", va="center", fontsize=7.6, color="#1A252F")
    for y_arr in (7.95, 5.35, 2.75):
        ax.annotate("", xy=(5.0, y_arr - 0.55), xytext=(5.0, y_arr), arrowprops=dict(arrowstyle="->", lw=1.5, color="#2C3E50"))

    _save(fig, "fig1_architecture_overview.png")


def make_fig2(p5: dict, proto_Y: np.ndarray, freqs: np.ndarray, channels: np.ndarray) -> None:
    ma = p5["module_a_rate_matched_baseline"]
    Y_norm = proto_Y / np.maximum(np.max(proto_Y, axis=0, keepdims=True), 1e-30)

    fig = plt.figure(figsize=(15.5, 8.6), constrained_layout=True)
    gs = fig.add_gridspec(2, 4)

    # A. Sparse AI Raster
    ax = fig.add_subplot(gs[0, 0])
    colors = {"E": "#7030A0", "PV": "#0F5CDD", "SST": "#E67E22", "VIP": "#16A085"}
    raster = ma["raster_seed0"]
    y_off = 0
    yticks, ylbls = [], []
    for lay in ("D", "M", "S"):
        ls = y_off
        for ct in ("VIP", "SST", "PV", "E"):
            d = raster[f"{lay}_{ct}"]
            ts = np.asarray(d["t_ms"]) / 1000.0
            cs = np.asarray(d["cell"]) + y_off
            if ts.size > 0:
                ax.scatter(ts, cs, s=1.4, c=colors[ct], alpha=0.85, edgecolors="none", label=ct if lay == "S" else None)
            y_off += int(d["n_sampled"])
        yticks.append(0.5 * (ls + y_off))
        ylbls.append({"S": "S", "M": "M", "D": "D"}[lay])
        if lay != "S":
            ax.axhline(y_off, color="#444444", ls="--", lw=0.7)
    ax.set_yticks(yticks)
    ax.set_yticklabels(ylbls)
    ax.set_xlim(0.0, 2.0)
    ax.set_ylim(0, y_off)
    ax.set_xlabel("Time (s)")
    ax.set_title(f"A. Rate-Matched AI Raster (CV={ma['irregularity']['cv_isi']['mean']:.2f})", fontweight="bold")
    ax.legend(loc="upper right", ncol=2, markerscale=3.0, fontsize=6.5, frameon=True)

    # B. Achieved vs Target Rates
    ax = fig.add_subplot(gs[0, 1])
    pnames = ma["pop_names"]
    obs = [float(ma["rates_hz"][pn]["mean"]) for pn in pnames]
    tgt = [float(ma["rate_targets_hz"][pn]) for pn in pnames]
    x = np.arange(len(pnames))
    ax.bar(x - 0.18, tgt, width=0.35, label="Awake Target", color="#BDC3C7", edgecolor="k", lw=0.4)
    ax.bar(x + 0.18, obs, width=0.35, label="Model (n=5)", color="#0F5CDD", edgecolor="k", lw=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(pnames, rotation=45, ha="right", fontsize=6.5)
    ax.set_ylabel("Firing rate (Hz)")
    ax.set_title("B. Firing Rates vs. Empirical Targets", fontweight="bold")
    ax.legend(frameon=True)

    # C. Population PSDs
    ax = fig.add_subplot(gs[0, 2])
    f_sp = np.asarray(ma["freqs_sp"])
    ct_cols = {"E": "#7030A0", "PV": "#0F5CDD", "SST": "#E67E22"}
    lay_ls = {"S": "-", "M": "--", "D": ":"}
    for ct in ("E", "PV", "SST"):
        for lay in ("S", "M", "D"):
            pn = f"{lay}_{ct}"
            ax.semilogy(f_sp, np.maximum(np.asarray(ma["psds_all_mean"][pn]), 1e-6), color=ct_cols[ct], ls=lay_ls[lay], lw=1.1, label=pn)
    ax.axvspan(10.0, 30.0, color="#0000FF", alpha=0.06)
    ax.axvspan(50.0, 150.0, color="#FF0000", alpha=0.06)
    ax.set_xlim(4.0, 150.0)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("PSD (Hz²/Hz)")
    ax.set_title("C. Asynchronous PSDs (No Comb Harmonics)", fontweight="bold")
    ax.legend(ncol=3, fontsize=5.8, frameon=True, loc="upper right")

    # D. RWS Traces
    ax = fig.add_subplot(gs[0, 3])
    rws_ts = np.asarray(ma["rws_ts_seed0"])
    t_s = np.arange(rws_ts.shape[0]) / 1000.0
    for li, off in enumerate([5.0, 0.0, -5.0]):
        sig = rws_ts[:, li]
        z = (sig - np.mean(sig)) / max(float(np.std(sig)), 1e-12)
        ax.plot(t_s, np.clip(z, -3.5, 3.5) + off, color="#111111", lw=0.6)
    ax.set_yticks([5.0, 0.0, -5.0])
    ax.set_yticklabels(["S", "M", "D"])
    ax.set_xlim(0.0, 2.0)
    ax.set_xlabel("Time (s)")
    ax.set_title("D. Laminar RWS Current Traces", fontweight="bold")

    # E. RWS SL Map
    sr = ma["rws_summary"]
    im = _draw_sl_panel(
        fig.add_subplot(gs[1, 0]), np.asarray(ma["rws_sl_map_mean"]), freqs, channels,
        f"E. RWS-LFP (n=5)\nr_γ40={sr['r_gm40']['mean']:+.2f}, r_γ50={sr['r_gm50']['mean']:+.2f}, M={sr['M_slope']['mean']:+.2f}",
        show_ylabel=True,
    )
    # F. Physical Cable LFP (pia -0.70)
    sp_l = ma["lfp_summary"]["pia_m0.70"]
    _draw_sl_panel(
        fig.add_subplot(gs[1, 1]), np.asarray(ma["lfp_pia_sl_map_mean"]), freqs, channels,
        f"F. Cable LFP (0° pia -0.70 mm)\nr_αβ={sp_l['r_ab']['mean']:+.2f}, r_γ40={sp_l['r_gm40']['mean']:+.2f}, SSIM={sp_l['ssim_100']['mean']:+.2f}",
        show_ylabel=False,
    )
    # G. Guide tube (-0.80)
    sg_l = ma["lfp_summary"]["guide_tube_m0.80"]
    _draw_sl_panel(
        fig.add_subplot(gs[1, 2]), np.asarray(ma["lfp_gt_sl_map_mean"]), freqs, channels,
        f"G. Cable LFP (GT -0.80 mm)\nr_αβ={sg_l['r_ab']['mean']:+.2f}, r_γ40={sg_l['r_gm40']['mean']:+.2f}, SSIM={sg_l['ssim_100']['mean']:+.2f}",
        show_ylabel=False,
    )
    # H. Empirical PROTO
    _draw_sl_panel(
        fig.add_subplot(gs[1, 3]), Y_norm, freqs, channels,
        "H. Empirical Macaque V1 (PROTO)", show_ylabel=False,
    )
    cbar = fig.colorbar(im, ax=fig.axes[4:], fraction=0.015, pad=0.02)
    cbar.set_label("Relative power")
    _save(fig, "fig2_rate_matched_spiking_to_lfp.png")


def make_fig3(p5: dict, freqs: np.ndarray, channels: np.ndarray) -> None:
    mb = p5["module_b_angular_probe"]["angles"]
    mc = p5["module_c_celltype_2x2x2"]

    fig = plt.figure(figsize=(15.5, 8.8), constrained_layout=True)
    gs = fig.add_gridspec(3, 4)

    # Row 0: Angular probe schematic + 0, 45, 90 deg SL maps
    ax_s = fig.add_subplot(gs[0, 0])
    ang_vals = [mb[f"deg_{a}"]["angle_deg"] for a in (0, 15, 30, 45, 60, 75, 90)]
    m_vals = [mb[f"deg_{a}"]["scores"]["M_slope"] for a in (0, 15, 30, 45, 60, 75, 90)]
    rab_vals = [mb[f"deg_{a}"]["scores"]["r_ab"] for a in (0, 15, 30, 45, 60, 75, 90)]
    rgm_vals = [mb[f"deg_{a}"]["scores"]["r_gm40"] for a in (0, 15, 30, 45, 60, 75, 90)]
    ax_s.plot(ang_vals, m_vals, "o-", color="#7030A0", lw=1.8, label="Contrast M_slope")
    ax_s.axhline(0.0, color="k", ls="--", lw=0.7)
    ax_s.set_xlabel("Probe angle θ (0°=perp., 90°=par.)")
    ax_s.set_ylabel("LFP contrast slope M")
    ax_s.set_title("A. Angular Probe Collapse (0° -> 90°)", fontweight="bold")
    ax_s.grid(alpha=0.25)
    ax_s.legend(frameon=True)

    im_ref = None
    for idx, (ang, lbl) in enumerate([(0, "B. θ = 0° (Perpendicular)"), (45, "C. θ = 45° (Oblique)"), (90, "D. θ = 90° (Parallel)")]):
        d = mb[f"deg_{ang}"]
        sc = d["scores"]
        im_ref = _draw_sl_panel(
            fig.add_subplot(gs[0, idx + 1]), np.asarray(d["lfp_sl_map"]), freqs, channels,
            f"{lbl}\nM={sc['M_slope']:+.3f}, r_αβ={sc['r_ab']:+.2f}", show_ylabel=(idx == 0),
        )

    # Rows 1-2: All 8 corners of 2x2x2 E x PV x SST
    corners = list(mc.keys())
    for ci, cname in enumerate(corners):
        r_idx = 1 + ci // 4
        c_idx = ci % 4
        d = mc[cname]
        sc_p = d["lfp_summary"]["pia_m0.70"]
        sc_r = d["rws_summary"]
        _draw_sl_panel(
            fig.add_subplot(gs[r_idx, c_idx]), np.asarray(d["rws_sl_map_mean"]), freqs, channels,
            f"{cname} (RWS M={sc_r['M_slope']['mean']:+.2f}, γ50={sc_r['r_gm50']['mean']:+.2f})\nCable αβ={sc_p['r_ab']['mean']:+.2f}, γ40={sc_p['r_gm40']['mean']:+.2f}",
            show_ylabel=(c_idx == 0), show_xlabel=(r_idx == 2), fs_title=8.0,
        )
    cbar = fig.colorbar(im_ref, ax=fig.axes[1:], fraction=0.012, pad=0.015)
    cbar.set_label("Relative power")
    _save(fig, "fig3_angular_probe_and_2x2x2_celltypes.png")


def _plot_lyapunov_fig(sweep_dict: dict, title_prefix: str, axis_a: str, axis_b: str, slice_var: str, out_name: str, extra_dict: dict | None = None) -> None:
    keys = list(sweep_dict.keys())
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2), constrained_layout=True)

    # A. Twin-trajectory divergence log d(t)
    ax = axes[0, 0]
    cmap = plt.cm.tab10(np.linspace(0, 1, len(keys)))
    for i, k in enumerate(keys):
        ly = sweep_dict[k]["lyapunov"]
        ax.plot(ly["t_rel_s"], ly["log_d_curve"], color=cmap[i], lw=1.3, label=f"{k} (λ={ly['lambda_ftle_per_s']:+.2f}/s)")
    ax.set_xlabel("Time post-perturbation (s)")
    ax.set_ylabel("log ||ΔRWS(t)||₂")
    ax.set_title(f"A. {title_prefix}: Twin-Trajectory Divergence", fontweight="bold")
    ax.legend(ncol=2, fontsize=6.2, frameon=True)
    ax.grid(alpha=0.25)

    # B. FTLE vs Motif SSIM / M_slope phase plane
    ax = axes[0, 1]
    ftles = [float(sweep_dict[k]["lyapunov"]["lambda_ftle_per_s"]) for k in keys]
    ms = [float(sweep_dict[k]["rws_summary"]["M_slope"]["mean"]) for k in keys]
    cvs = [float(sweep_dict[k]["irregularity"]["cv_isi"]["mean"]) for k in keys]
    sc = ax.scatter(ftles, ms, c=cvs, cmap="plasma", s=95, edgecolors="k", lw=0.7)
    x_span = max(ftles) - min(ftles)
    y_span = max(ms) - min(ms)
    ax.set_xlim(min(ftles) - 0.16 * x_span, max(ftles) + 0.18 * x_span)
    ax.set_ylim(min(ms) - 0.18 * y_span, max(ms) + 0.18 * y_span)
    offsets_map = {
        "E0.7_PV0.7_SST0.7": (-8, -14, "right"),
        "E0.7_PV0.7_SST1.3": (8, -4, "left"),
        "E0.7_PV1.3_SST0.7": (8, 6, "left"),
        "E0.7_PV1.3_SST1.3": (-10, 12, "right"),
        "E1.3_PV0.7_SST0.7": (-6, -16, "right"),
        "E1.3_PV0.7_SST1.3": (-10, 14, "right"),
        "E1.3_PV1.3_SST0.7": (-10, -14, "right"),
        "E1.3_PV1.3_SST1.3": (10, 4, "left"),
        "S0.6_M0.6_D0.6": (10, -4, "left"),
        "S0.6_M0.6_D1.4": (10, 4, "left"),
        "S0.6_M1.4_D0.6": (-10, -14, "right"),
        "S0.6_M1.4_D1.4": (-10, 16, "right"),
        "S1.4_M0.6_D0.6": (0, -22, "right"),
        "S1.4_M0.6_D1.4": (-10, 10, "right"),
        "S1.4_M1.4_D0.6": (-10, -14, "right"),
        "S1.4_M1.4_D1.4": (10, -18, "left"),
    }
    for k, x_pt, y_pt in zip(keys, ftles, ms):
        dx, dy, ha = offsets_map.get(k, (6, 6, "left"))
        ax.annotate(
            k.replace("_", " "), (x_pt, y_pt), fontsize=5.8,
            xytext=(dx, dy), textcoords="offset points", ha=ha,
            arrowprops=dict(arrowstyle="-", lw=0.45, color="#555555"),
        )
    ax.set_xlabel("Lyapunov proxy λ_FTLE (1/s)")
    ax.set_ylabel("RWS spectrolaminar slope M")
    ax.set_title("B. Dynamical Stability vs. Spectrolaminar Contrast", fontweight="bold")
    ax.grid(alpha=0.25)
    cb = fig.colorbar(sc, ax=ax)
    cb.set_label("CV_ISI")

    # C. Irregularity & Fano landscape across corners
    ax = axes[1, 0]
    fanos = [float(sweep_dict[k]["irregularity"]["fano"]["mean"]) for k in keys]
    x = np.arange(len(keys))
    ax.bar(x - 0.18, cvs, width=0.35, label="CV_ISI", color="#0F5CDD", edgecolor="k", lw=0.4)
    ax.bar(x + 0.18, fanos, width=0.35, label="Fano (50 ms)", color="#E67E22", edgecolor="k", lw=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(keys, rotation=30, ha="right", fontsize=6.8)
    ax.set_ylabel("Irregularity metric")
    ax.set_title("C. Irregularity (CV_ISI) & Fano Across 2×2×2 Corners", fontweight="bold")
    ax.legend(frameon=True)

    # D. Phase portrait (RWS_S, RWS_D) or sensitivity comparison
    ax = axes[1, 1]
    if extra_dict is None:
        for idx, k in enumerate([keys[0], keys[-1]]):
            ly = sweep_dict[k]["lyapunov"]
            ax.plot(ly["phase_rws_S_z"], ly["phase_rws_D_z"], lw=1.0, alpha=0.85, label=f"{k} (λ={ly['lambda_ftle_per_s']:+.2f}/s)")
        ax.set_xlabel("Superficial RWS_S (z)")
        ax.set_ylabel("Deep RWS_D (z)")
        ax.set_title("D. (RWS_S, RWS_D) Attractor Phase Portraits", fontweight="bold")
        ax.legend(frameon=True)
        ax.grid(alpha=0.25)
    else:
        ft_c = [float(v["lyapunov"]["lambda_ftle_per_s"]) for v in extra_dict.values()]
        ft_d = [float(v["lyapunov"]["lambda_ftle_per_s"]) for v in sweep_dict.values()]
        ax.boxplot([ft_c, ft_d], tick_labels=["Intrinsic\n(E×PV×SST)", "Extrinsic\n(S×M×D Drive)"])
        ax.set_ylabel("Lyapunov proxy λ_FTLE (1/s)")
        ax.set_title("D. Intrinsic vs. Extrinsic Dynamical Stability Range", fontweight="bold")
        ax.grid(alpha=0.25)

    _save(fig, out_name)


def make_fig5(p5: dict, freqs: np.ndarray, channels: np.ndarray) -> None:
    md = p5["module_d_drive_2x2x2"]
    keys = list(md.keys())
    fig = plt.figure(figsize=(15.5, 8.6), constrained_layout=True)
    gs = fig.add_gridspec(3, 4)

    im_ref = None
    for ci, dname in enumerate(keys):
        r_idx = ci // 4
        c_idx = ci % 4
        d = md[dname]
        sc_p = d["lfp_summary"]["pia_m0.70"]
        sc_r = d["rws_summary"]
        im_ref = _draw_sl_panel(
            fig.add_subplot(gs[r_idx, c_idx]), np.asarray(d["rws_sl_map_mean"]), freqs, channels,
            f"{dname} (RWS M={sc_r['M_slope']['mean']:+.2f})\nCable αβ={sc_p['r_ab']['mean']:+.2f}, γ40={sc_p['r_gm40']['mean']:+.2f}",
            show_ylabel=(c_idx == 0), show_xlabel=(r_idx == 1), fs_title=8.0,
        )

    # Bottom row: firing rate shift & 2x2x2 factorial main effects on Cable LFP SSIM & RWS M
    ax = fig.add_subplot(gs[2, 0:2])
    x = np.arange(len(keys))
    se = [float(md[k]["rates_hz"]["S_E"]["mean"]) for k in keys]
    me = [float(md[k]["rates_hz"]["M_E"]["mean"]) for k in keys]
    de = [float(md[k]["rates_hz"]["D_E"]["mean"]) for k in keys]
    ax.plot(x, se, "o-", label="S_E (Hz)", color="#16A085")
    ax.plot(x, me, "s-", label="M_E (Hz)", color="#0F5CDD")
    ax.plot(x, de, "^-", label="D_E (Hz)", color="#7030A0")
    ax.set_xticks(x)
    ax.set_xticklabels(keys, rotation=25, ha="right", fontsize=7.0)
    ax.set_ylabel("Mean E firing rate (Hz)")
    ax.set_title("I. Layer E Rates Across S×M×D Poisson Drive 2×2×2", fontweight="bold")
    ax.legend(frameon=True)
    ax.grid(alpha=0.25)

    ax = fig.add_subplot(gs[2, 2:4])
    # Compute exact 2x2x2 main effects on RWS M_slope and Cable LFP SSIM
    def _main_eff(field_fn):
        effs = []
        for attr in ("drive_S", "drive_M", "drive_D"):
            hi = np.mean([field_fn(v) for v in md.values() if v[attr] > 1.0])
            lo = np.mean([field_fn(v) for v in md.values() if v[attr] < 1.0])
            effs.append(float(hi - lo))
        return effs

    eff_m = _main_eff(lambda v: v["rws_summary"]["M_slope"]["mean"])
    eff_s = _main_eff(lambda v: v["lfp_summary"]["pia_m0.70"]["ssim_100"]["mean"])
    xf = np.arange(3)
    ax.bar(xf - 0.17, eff_m, width=0.34, label="Δ RWS Slope M", color="#7030A0", edgecolor="k", lw=0.4)
    ax.bar(xf + 0.17, eff_s, width=0.34, label="Δ Cable LFP SSIM", color="#E67E22", edgecolor="k", lw=0.4)
    ax.axhline(0.0, color="k", lw=0.7)
    ax.set_xticks(xf)
    ax.set_xticklabels(["Drive S (1.4−0.6)", "Drive M (1.4−0.6)", "Drive D (1.4−0.6)"])
    ax.set_ylabel("Factorial main effect (high − low)")
    ax.set_title("J. 2×2×2 Factorial Main Effects of Laminar Drive", fontweight="bold")
    ax.legend(frameon=True)

    cbar = fig.colorbar(im_ref, ax=fig.axes[:8], fraction=0.012, pad=0.015)
    cbar.set_label("Relative power")
    _save(fig, "fig5_poisson_drive_2x2x2_sweeps.png")


def make_fig7(p5: dict, proto_Y: np.ndarray, freqs: np.ndarray, channels: np.ndarray) -> None:
    me = p5["module_e_spatial_toy_model"]
    ma = p5["module_a_rate_matched_baseline"]
    Y_norm = proto_Y / np.maximum(np.max(proto_Y, axis=0, keepdims=True), 1e-30)

    fig = plt.figure(figsize=(15.5, 8.2), constrained_layout=True)
    gs = fig.add_gridspec(2, 3)

    # A. 3D Spatial Scatter of rate-matched point-process neurons
    ax = fig.add_subplot(gs[0, 0], projection="3d")
    coords = me["coords_sample"]
    for ct, col in [("E", "#7030A0"), ("PV", "#0F5CDD"), ("SST", "#E67E22")]:
        xs = np.concatenate([coords[f"{l}_{ct}"]["x"] for l in ("S", "M", "D")])
        ys = np.concatenate([coords[f"{l}_{ct}"]["y"] for l in ("S", "M", "D")])
        zs = np.concatenate([coords[f"{l}_{ct}"]["z"] for l in ("S", "M", "D")])
        ax.scatter(xs, ys, zs, s=8, c=col, alpha=0.7, label=ct)
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_zlabel("z rel. L4 (mm)")
    ax.invert_zaxis()
    ax.set_title("A. Uncoupled 3D Spatial Poisson Sources", fontweight="bold")
    ax.legend(frameon=True)

    # B. Campbell T -> inf analytical SL map (rho = 0)
    c0 = me["analytical_campbell"]["rho_0"]
    sc0 = c0["scores"]
    im = _draw_sl_panel(
        fig.add_subplot(gs[0, 1]), np.asarray(c0["sl_map"]), freqs, channels,
        f"B. Campbell T→∞ Analytical (ρ=0)\nr_αβ={sc0['r_ab']:+.2f}, r_γ40={sc0['r_gm40']:+.2f}, SSIM={sc0['ssim_100']:.2f}",
        show_ylabel=True,
    )

    # C. T = 60s Monte Carlo SL map
    mc60 = me["mc_convergence"]["T_60s"]
    sc60 = mc60["scores"]
    _draw_sl_panel(
        fig.add_subplot(gs[0, 2]), np.asarray(mc60["sl_map"]), freqs, channels,
        f"C. Point-Process MC (T = 60 s)\nr_αβ={sc60['r_ab']:+.2f}, r_γ40={sc60['r_gm40']:+.2f}, SSIM={sc60['ssim_100']:.2f}",
        show_ylabel=False,
    )

    # D. Empirical PROTO for direct visual comparison
    _draw_sl_panel(
        fig.add_subplot(gs[1, 0]), Y_norm, freqs, channels,
        "D. Empirical Macaque V1 (PROTO)", show_ylabel=True,
    )

    # E. Monte Carlo Convergence T -> inf
    ax = fig.add_subplot(gs[1, 1])
    ts = [me["mc_convergence"][k]["T_s"] for k in ("T_2s", "T_5s", "T_20s", "T_60s")]
    ss_mc = [me["mc_convergence"][k]["scores"]["ssim_100"] for k in ("T_2s", "T_5s", "T_20s", "T_60s")]
    rg_mc = [me["mc_convergence"][k]["scores"]["r_gm40"] for k in ("T_2s", "T_5s", "T_20s", "T_60s")]
    ax.plot(ts, ss_mc, "o-", color="#2ca02c", lw=1.8, label="MC 2D SSIM")
    ax.plot(ts, rg_mc, "s-", color="#d62728", lw=1.8, label="MC r_γ40")
    ax.axhline(sc0["ssim_100"], color="#2ca02c", ls="--", lw=1.0, label=f"Campbell SSIM ({sc0['ssim_100']:.2f})")
    ax.axhline(sc0["r_gm40"], color="#d62728", ls="--", lw=1.0, label=f"Campbell r_γ40 ({sc0['r_gm40']:.2f})")
    ax.set_xscale("log")
    ax.minorticks_off()
    ax.set_xticks([2, 5, 20, 60])
    ax.set_xticklabels(["2", "5", "20", "60"])
    ax.set_xlabel("Integration horizon T (s, log scale)")
    ax.set_ylabel("Score vs. PROTO")
    ax.set_title("E. Long-Term Convergence to Campbell Limit", fontweight="bold")
    ax.legend(frameon=True, fontsize=6.5)
    ax.grid(alpha=0.25)

    # F. Toy rho sweep vs Coupled Fig. 02
    ax = fig.add_subplot(gs[1, 2])
    lbls = ["Toy\nρ=0", "Toy\nρ=0.005", "Toy\nρ=0.02", "Toy\nρ=0.05", "Coupled\nFig.02"]
    rkeys = ["rho_0", "rho_0.005", "rho_0.02", "rho_0.05"]
    rab_v = [me["analytical_campbell"][k]["scores"]["r_ab"] for k in rkeys] + [ma["lfp_summary"]["pia_m0.70"]["r_ab"]["mean"]]
    rgm_v = [me["analytical_campbell"][k]["scores"]["r_gm40"] for k in rkeys] + [ma["lfp_summary"]["pia_m0.70"]["r_gm40"]["mean"]]
    ssm_v = [me["analytical_campbell"][k]["scores"]["ssim_100"] for k in rkeys] + [ma["lfp_summary"]["pia_m0.70"]["ssim_100"]["mean"]]
    x = np.arange(len(lbls))
    w = 0.25
    ax.bar(x - w, rab_v, width=w, label="r_αβ", color="#1f77b4", edgecolor="k", lw=0.4)
    ax.bar(x, rgm_v, width=w, label="r_γ40", color="#d62728", edgecolor="k", lw=0.4)
    ax.bar(x + w, ssm_v, width=w, label="SSIM", color="#2ca02c", edgecolor="k", lw=0.4)
    ax.axhline(0.0, color="k", lw=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(lbls, fontsize=7.2)
    ax.set_ylabel("Agreement with PROTO")
    ax.set_title("F. Spatial Toy Model vs. Coupled AI Network", fontweight="bold")
    ax.legend(frameon=True, fontsize=6.8)

    cbar = fig.colorbar(im, ax=[fig.axes[1], fig.axes[2], fig.axes[3]], fraction=0.015, pad=0.02)
    cbar.set_label("Relative power")
    _save(fig, "fig7_spatial_point_process_toy_model.png")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate P5-C LANSA figures")
    parser.add_argument("--regenerate-fig7", action="store_true", help="Regenerate Figure 7 (frozen by default)")
    args = parser.parse_args()

    p5 = json.loads(P5_JSON.read_text(encoding="utf-8"))
    proto = json.loads(PROTO_JSON.read_text(encoding="utf-8"))
    proto_Y = np.asarray(proto["Y"], dtype=np.float64).mean(axis=2)
    freqs = np.asarray(p5["freqs_hz"], dtype=np.float64)
    channels = np.asarray(p5["channels_mm"], dtype=np.float64)

    make_fig1(p5)
    make_fig2(p5, proto_Y, freqs, channels)
    make_fig3(p5, freqs, channels)
    _plot_lyapunov_fig(p5["module_c_celltype_2x2x2"], "E×PV×SST", "g_E", "g_PV", "g_SST", "fig4_lyapunov_dynamics_celltype_2x2x2.png")
    make_fig5(p5, freqs, channels)
    _plot_lyapunov_fig(p5["module_d_drive_2x2x2"], "S×M×D Drive", "drive_M", "drive_D", "drive_S", "fig6_lyapunov_dynamics_drive_2x2x2.png", extra_dict=p5["module_c_celltype_2x2x2"])
    if args.regenerate_fig7:
        make_fig7(p5, proto_Y, freqs, channels)
        print("Generated all 7 P5 figures in paper/_archive/jomission_lansa_v4_herrera/figures/ and results/viz/lansa_p5/.")
    else:
        print("Generated P5 figures 1-6 (Figure 7 frozen per owner directive).")


if __name__ == "__main__":
    main()
