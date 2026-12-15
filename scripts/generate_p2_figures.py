#!/usr/bin/env python3
"""Generate publication-quality P2 figures strictly from sealed JSON receipts."""
from __future__ import annotations

import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
LANSA_P2_JSON = ROOT / "results" / "lansa_divergence" / "lansa_p2_herrera_full_battery_v1.json"
GLO_P2_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_p2_multiarea_laminar_v1.json"

FIG_LANSA_12 = ROOT / "docs" / "laminar_motif" / "figures" / "fig_p2_lansa_herrera_fig1_fig2_stim_invariance.png"
FIG_LANSA_345 = ROOT / "docs" / "laminar_motif" / "figures" / "fig_p2_lansa_herrera_fig3_fig4_fig5_perturbations.png"
FIG_GLO_P2 = ROOT / "docs" / "subprojects" / "fixation-sailor" / "figures" / "fig_p2_glo_multiarea_laminar_hierarchy_and_wx_fig4.png"


def make_glo_p2_figure() -> None:
    d = json.loads(GLO_P2_JSON.read_text(encoding="utf-8"))
    p500 = d["dual_protocol_3area_hierarchy"]["westerberg_xiong_500ms"]
    p531 = d["dual_protocol_3area_hierarchy"]["canonical_531ms"]
    abl = d["stepwise_hierarchical_ablations"]

    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.8), dpi=180)
    plt.subplots_adjust(hspace=0.40, wspace=0.28, left=0.07, right=0.96, top=0.90, bottom=0.08)

    # Panel A: Hierarchical LO & GO across V1, V4, PFC (500ms & 531ms)
    ax = axes[0, 0]
    areas = ["V1", "V4", "PFC"]
    x = np.arange(len(areas))
    w = 0.20
    lo_500 = [p500["areas"][a]["E_LO"]["mean"] for a in areas]
    lo_500_s = [p500["areas"][a]["E_LO"]["sem"] for a in areas]
    go_500 = [p500["areas"][a]["E_GO"]["mean"] for a in areas]
    go_500_s = [p500["areas"][a]["E_GO"]["sem"] for a in areas]
    lo_531 = [p531["areas"][a]["E_LO"]["mean"] for a in areas]
    lo_531_s = [p531["areas"][a]["E_LO"]["sem"] for a in areas]
    go_531 = [p531["areas"][a]["E_GO"]["mean"] for a in areas]
    go_531_s = [p531["areas"][a]["E_GO"]["sem"] for a in areas]

    ax.bar(x - 1.5 * w, lo_500, yerr=lo_500_s, width=w, color="#2ca02c", label="LO (500 ms)", capsize=2, edgecolor="k", lw=0.4)
    ax.bar(x - 0.5 * w, lo_531, yerr=lo_531_s, width=w, color="#98df8a", label="LO (531 ms)", capsize=2, edgecolor="k", lw=0.4)
    ax.bar(x + 0.5 * w, go_500, yerr=go_500_s, width=w, color="#d62728", label="GO (500 ms)", capsize=2, edgecolor="k", lw=0.4)
    ax.bar(x + 1.5 * w, go_531, yerr=go_531_s, width=w, color="#ff9896", label="GO (531 ms)", capsize=2, edgecolor="k", lw=0.4)
    ax.axhline(0.0, color="k", lw=0.8, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels(areas, fontsize=9.5)
    ax.set_ylabel(r"$\Delta$ Rate $(P_4 - P_3)_{\mathrm{main}} - (P_4 - P_3)_{\mathrm{ctrl}}$ (Hz)")
    ymax_a = max(max(lo_500 + go_500 + lo_531 + go_531) * 1.28, 12.0)
    ax.set_ylim(-1.0, ymax_a)
    ax.set_title("A. Hierarchical LO & GO Across V1 → V4 → PFC ($n=8$)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=7.8, loc="upper left", ncol=2, framealpha=0.92)

    # Panel B: Top-down GO timecourses & onset latency ordering + laminar GO (S, M, D)
    ax = axes[0, 1]
    t_ms = np.arange(len(p500["areas"]["V1"]["timecourse_GO_mean"])) * 10.0 + 5.0
    for ar, col in (("PFC", "#d62728"), ("V4", "#ff7f0e"), ("V1", "#1f77b4")):
        tc = np.asarray(p500["areas"][ar]["timecourse_GO_mean"], dtype=np.float64)
        lat = p500["areas"][ar]["onset_latency_GO_ms"]
        lbl = f"{ar} GO (lat={lat['mean']:.0f}±{lat['sem']:.0f} ms)" if lat else f"{ar} GO"
        ax.plot(t_ms, tc, color=col, lw=2.0, label=lbl)
    ax.axhline(0.0, color="k", lw=0.8, ls="--")
    ax.set_xlabel("Time from P4 onset (ms)")
    ax.set_ylabel("GO $\\Delta$ rate (Hz)")
    ax.set_ylim(-2.0, max(np.max(p500["areas"]["PFC"]["timecourse_GO_mean"]) * 1.32, 12.0))
    ax.set_title("B. Top-Down GO Latency Crossover (PFC < V4 < V1)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.0, loc="upper left", framealpha=0.92)

    # Panel C: Step-by-step hierarchical causal ablations (late V1/V4/PFC GO)
    ax = axes[1, 0]
    arms = [
        ("M2_3area_plastic", "M2 Plastic\n(Full FB)"),
        ("M3c_3area_static", "M3c Static\n(No Learn)"),
        ("Ablate_PFC_to_V4_FB", "Ablate\nPFC→V4 FB"),
        ("Ablate_V4_to_V1_FB", "Ablate\nV4→V1 FB"),
    ]
    x_c = np.arange(len(arms))
    w_c = 0.25
    for idx, (ar, col) in enumerate((("PFC", "#d62728"), ("V4", "#ff7f0e"), ("V1", "#1f77b4"))):
        vals = [abl[ak][ar]["late_120_500ms_go_hz"]["mean"] for ak, _ in arms]
        sems = [abl[ak][ar]["late_120_500ms_go_hz"]["sem"] for ak, _ in arms]
        ax.bar(x_c + (idx - 1.0) * w_c, vals, yerr=sems, width=w_c, color=col, label=f"{ar} late GO", capsize=2.5, edgecolor="k", lw=0.4)
    ax.axhline(0.0, color="k", lw=0.8, ls="--")
    ax.set_xticks(x_c)
    ax.set_xticklabels([lbl for _, lbl in arms], fontsize=8.5)
    ax.set_ylabel("Counterbalanced late GO (Hz)")
    ax.set_ylim(-0.6, 14.5)
    ax.set_title("C. Stepwise Hierarchical Causal FB Ablations", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.2, loc="upper right", framealpha=0.92)

    # Panel D: WX Fig. 4 Cell-type (E, PV, SST) & Extragranular Laminar GO Breakdown
    ax = axes[1, 1]
    cats = ["V1_E", "V1_PV", "V1_SST", "V4_E", "V4_PV", "V4_SST", "PFC_E", "PFC_PV", "PFC_SST"]
    x_d = np.arange(len(cats))
    w_d = 0.36
    lo_ct, lo_ct_s, go_ct, go_ct_s = [], [], [], []
    for c in cats:
        ar, ct = c.split("_")
        lo_ct.append(p500["areas"][ar][f"{ct}_LO"]["mean"])
        lo_ct_s.append(p500["areas"][ar][f"{ct}_LO"]["sem"])
        go_ct.append(p500["areas"][ar][f"{ct}_GO"]["mean"])
        go_ct_s.append(p500["areas"][ar][f"{ct}_GO"]["sem"])
    ax.bar(x_d - w_d / 2, lo_ct, yerr=lo_ct_s, width=w_d, color="#2ca02c", label="LO (AAAB)", capsize=2, edgecolor="k", lw=0.4)
    ax.bar(x_d + w_d / 2, go_ct, yerr=go_ct_s, width=w_d, color="#d62728", label="GO (AAAA)", capsize=2, edgecolor="k", lw=0.4)
    ax.axhline(0.0, color="k", lw=0.8, ls="--")
    ax.set_xticks(x_d)
    ax.set_xticklabels(cats, fontsize=7.8, rotation=28, ha="right")
    ax.set_ylabel("Deviance $\\Delta$ rate (Hz)")
    ax.set_title("D. WX Fig. 4 Cell-Type (E / PV / SST) Breakdown (500 ms)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.2, loc="upper left", framealpha=0.92)

    fig.suptitle("Fixation GLO P2: 3-Area Laminar Hierarchy (V1 → V4 → PFC), Stepwise Ablations & WX Fig. 4 ($n=8$)", fontsize=12.0, fontweight="bold")
    FIG_GLO_P2.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_GLO_P2, dpi=180)
    plt.close(fig)


def make_lansa_p2_figures() -> None:
    d = json.loads(LANSA_P2_JSON.read_text(encoding="utf-8"))
    b1 = d["battery1_fig1_fig2_stimuli"]
    b2 = d["battery2_fig3_interneuron_silencing"]
    b3 = d["battery3_fig4_layer_and_fractional_pv"]
    b4 = d["battery4_fig5_isolated_m_to_d_swaps"]

    # Figure 1 & 2: Raster + PSDs + Stimulus Invariance + Physical LFP SL Map
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.8), dpi=180)
    plt.subplots_adjust(hspace=0.38, wspace=0.28, left=0.07, right=0.95, top=0.90, bottom=0.08)

    # Panel A: 1-s Spike Raster (Herrera Fig. 1B)
    ax = axes[0, 0]
    ras = b1["grating_0deg"]["raster_1s_seed0"]
    ax.scatter(ras["t_ms"], ras["neuron_row"], s=2.2, c="#1f77b4", alpha=0.75, edgecolors="none")
    ax.axhline(40, color="k", lw=0.7, ls="--")
    ax.axhline(80, color="k", lw=0.7, ls="--")
    ax.set_yticks([20, 60, 100])
    ax.set_yticklabels(["S (L2/3)", "M (L4)", "D (L5/6)"], fontsize=9)
    ax.set_xlim(0, 1000)
    ax.set_ylim(-1, ras["n_neurons"])
    ax.set_xlabel("Time (ms)")
    ax.set_title("A. U4 Macaque 1-s Spike Raster (Herrera Fig. 1B)", fontsize=10.5, fontweight="bold")

    # Panel B: Layer PSDs on grating_0deg (Herrera Fig. 1C)
    ax = axes[0, 1]
    freqs = np.asarray(b1["grating_0deg"]["freqs_4_100hz"], dtype=np.float64)
    for lay, col in (("S", "#2ca02c"), ("M", "#ff7f0e"), ("D", "#1f77b4")):
        psd = np.asarray(b1["grating_0deg"]["psds_4_100hz_mean"][lay], dtype=np.float64)
        ax.semilogy(freqs, np.maximum(psd, 1e-6), color=col, lw=1.8, label=f"Layer {lay}")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Spiking PSD (log scale)")
    ax.set_title("B. Layer-Specific Power Spectra (Herrera Fig. 1C)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.5, loc="upper right", framealpha=0.92)

    # Panel C: Stimulus Invariance SL Map Correlation vs Grating 0 (Herrera Fig. 2)
    ax = axes[1, 0]
    stims = ["grating_0deg", "grating_45deg", "natural_scene_static", "natural_movie_dynamic"]
    slbls = ["Grating 0°", "Grating 45°", "Nat. Scene", "Nat. Movie"]
    corrs = [d["battery1_sl_map_corr_vs_grating0"][s] for s in stims]
    x_s = np.arange(len(stims))
    ax.bar(x_s, corrs, width=0.55, color=["#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd"], edgecolor="k", lw=0.5)
    ax.set_xticks(x_s)
    ax.set_xticklabels(slbls, fontsize=8.8)
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("Spiking SL map $r$ vs. Grating 0°")
    ax.set_title("C. Spectrolaminar Stimulus Invariance (Herrera Fig. 2)", fontsize=10.5, fontweight="bold")

    # Panel D: Physical LFP SL Map (Pia Ref, f_tuft=0.80, in vivo Ih)
    ax = axes[1, 1]
    lfp_map = np.asarray(b1["grating_0deg"]["lfp_sl_map_pia_ft80_seed0"], dtype=np.float64)
    im = ax.imshow(lfp_map, aspect="auto", origin="upper", cmap="viridis", vmin=0.0, vmax=1.0, extent=[4.0, 100.0, 16, 1])
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Relative power", fontsize=8.5)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Depth channel (1=pia, 16=deep)")
    sc80 = b1["grating_0deg"]["lfp_summary"]["ft_0.80"]["pia_m0.50"]
    ax.set_title(f"D. Physical LFP SL Map ($r_{{\\alpha\\beta}}={sc80['r_ab']['mean']:+.2f}, r_{{\\gamma 40}}={sc80['r_gm40']['mean']:+.2f}$)", fontsize=10.5, fontweight="bold")

    fig.suptitle("LANSA P2: Herrera Fig. 1–2 Baseline Dynamics, Stimulus Invariance & Physical LFP ($n=5$)", fontsize=12.0, fontweight="bold")
    FIG_LANSA_12.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_LANSA_12, dpi=180)
    plt.close(fig)

    # Figure 3, 4 & 5: Interneuron Silencing, Layer/Fractional PV, & M<-D Swaps
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.8), dpi=180)
    plt.subplots_adjust(hspace=0.42, wspace=0.28, left=0.07, right=0.96, top=0.90, bottom=0.09)

    base = b1["grating_0deg"]
    # Panel A: Herrera Fig. 3 Interneuron Silencing (normalized M_gm and D_ab)
    ax = axes[0, 0]
    b2_keys = ["silence_all_PV", "silence_all_SST", "silence_all_VIP", "silence_S_PV", "silence_M_PV", "silence_D_PV"]
    b2_lbls = ["All PV", "All SST", "All VIP", "S PV", "M PV", "D PV"]
    x2 = np.arange(len(b2_keys))
    w2 = 0.36
    mgm = [b2[k]["gm_pow"]["M"]["mean"] / max(base["gm_pow"]["M"]["mean"], 1e-12) for k in b2_keys]
    dab = [b2[k]["ab_pow"]["D"]["mean"] / max(base["ab_pow"]["D"]["mean"], 1e-12) for k in b2_keys]
    ax.bar(x2 - w2 / 2, mgm, width=w2, color="#ff7f0e", label="M γ power / base", edgecolor="k", lw=0.4)
    ax.bar(x2 + w2 / 2, dab, width=w2, color="#1f77b4", label="D α/β power / base", edgecolor="k", lw=0.4)
    ax.axhline(1.0, color="k", lw=0.8, ls="--")
    ax.set_xticks(x2)
    ax.set_xticklabels(b2_lbls, fontsize=8.5, rotation=20, ha="right")
    ax.set_ylabel("Power ratio vs. baseline")
    ax.set_title("A. Interneuron Silencing (Herrera Fig. 3)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.0, loc="upper right", framealpha=0.92)

    # Panel B: Herrera Fig. 4 Layer Silencing & Isolated Layers
    ax = axes[0, 1]
    b3_keys = ["silence_S_all", "silence_M_all", "silence_D_all", "isolate_S_only", "isolate_M_only", "isolate_D_only"]
    b3_lbls = ["-S", "-M", "-D", "S only", "M only", "D only"]
    x3 = np.arange(len(b3_keys))
    gm_s = [b3[k]["gm_pow"]["S"]["mean"] / max(base["gm_pow"]["S"]["mean"], 1e-12) for k in b3_keys]
    gm_m = [b3[k]["gm_pow"]["M"]["mean"] / max(base["gm_pow"]["M"]["mean"], 1e-12) for k in b3_keys]
    ax.bar(x3 - w2 / 2, gm_s, width=w2, color="#2ca02c", label="S γ / base", edgecolor="k", lw=0.4)
    ax.bar(x3 + w2 / 2, gm_m, width=w2, color="#ff7f0e", label="M γ / base", edgecolor="k", lw=0.4)
    ax.axhline(1.0, color="k", lw=0.8, ls="--")
    ax.set_xticks(x3)
    ax.set_xticklabels(b3_lbls, fontsize=8.5)
    ax.set_ylabel("Gamma power ratio vs. baseline")
    ax.set_title("B. Layer Silencing & Isolated Layers (Herrera Fig. 4A–D)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.0, loc="upper right", framealpha=0.92)

    # Panel C: Herrera Fig. 4E Fractional L4 (M) PV Silencing
    ax = axes[1, 0]
    pcts = [0, 25, 50, 75, 100]
    m_gm_f = [base["gm_pow"]["M"]["mean"]] + [b3[f"M_PV_silence_{p}pct"]["gm_pow"]["M"]["mean"] for p in (25, 50, 75, 100)]
    m_pk_f = [base["peak_gm_hz"]["M"]["mean"]] + [b3[f"M_PV_silence_{p}pct"]["peak_gm_hz"]["M"]["mean"] for p in (25, 50, 75, 100)]
    ax.plot(pcts, np.asarray(m_gm_f) / max(base["gm_pow"]["M"]["mean"], 1e-12), "o-", color="#ff7f0e", lw=2.0, label="M γ power / base")
    ax.set_xlabel("Fraction of M (L4) PV silenced (%)")
    ax.set_ylabel("M γ power ratio vs. baseline", color="#ff7f0e")
    ax.set_title("C. Graded L4 PV Silencing (Herrera Fig. 4E)", fontsize=10.5, fontweight="bold")
    ax2 = ax.twinx()
    ax2.plot(pcts, m_pk_f, "s--", color="#1f77b4", lw=1.8, label="M peak γ freq (Hz)")
    ax2.set_ylabel("M peak γ freq (Hz)", color="#1f77b4")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8.0, loc="upper left", framealpha=0.92)

    # Panel D: Herrera Fig. 5 Isolated M <- D Swaps
    ax = axes[1, 1]
    iso_m = b3["isolate_M_only"]
    b4_keys = ["isolate_M_only", "swap_M_with_D_tau_PV", "swap_M_with_D_rec_weight", "swap_M_with_D_both"]
    b4_lbls = ["M only\n(Base)", "Swap\nτ_PV (4→8)", "Swap\nM→M Exc (2×)", "Swap\nBoth"]
    x4 = np.arange(len(b4_keys))
    gm_4 = [iso_m["gm_pow"]["M"]["mean"]] + [b4[k]["gm_pow"]["M"]["mean"] for k in b4_keys[1:]]
    ab_4 = [iso_m["ab_pow"]["M"]["mean"]] + [b4[k]["ab_pow"]["M"]["mean"] for k in b4_keys[1:]]
    ax.bar(x4 - w2 / 2, np.asarray(gm_4) / max(iso_m["gm_pow"]["M"]["mean"], 1e-12), width=w2, color="#ff7f0e", label="M γ / iso-M", edgecolor="k", lw=0.4)
    ax.bar(x4 + w2 / 2, np.asarray(ab_4) / max(iso_m["ab_pow"]["M"]["mean"], 1e-12), width=w2, color="#1f77b4", label="M α/β / iso-M", edgecolor="k", lw=0.4)
    ax.axhline(1.0, color="k", lw=0.8, ls="--")
    ax.set_xticks(x4)
    ax.set_xticklabels(b4_lbls, fontsize=8.5)
    ax.set_ylabel("Power ratio vs. isolated M")
    ax.set_title("D. Isolated L4 ← L5/6 Parameter Swaps (Herrera Fig. 5)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.0, loc="upper left", framealpha=0.92)

    fig.suptitle("LANSA P2: Herrera Fig. 3–5 Causal Cell-Type, Layer & Kinetic Perturbations ($n=5$)", fontsize=12.0, fontweight="bold")
    FIG_LANSA_345.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_LANSA_345, dpi=180)
    plt.close(fig)


def main() -> None:
    if GLO_P2_JSON.exists():
        make_glo_p2_figure()
        print(f"Saved {FIG_GLO_P2.relative_to(ROOT)}", flush=True)
    if LANSA_P2_JSON.exists():
        make_lansa_p2_figures()
        print(f"Saved {FIG_LANSA_12.relative_to(ROOT)} and {FIG_LANSA_345.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
