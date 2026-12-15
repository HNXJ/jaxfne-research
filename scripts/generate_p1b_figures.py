#!/usr/bin/env python3
"""Generate publication-quality P1-B figures strictly from sealed JSON receipts."""
from __future__ import annotations

import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

LANSA_JSON = ROOT / "results" / "lansa_divergence" / "lansa_p1b_lfp_dipole_resolution_v1.json"
GLO_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_p1b_spiking_emergent_v1.json"

FIG_LANSA = ROOT / "docs" / "laminar_motif" / "figures" / "fig_p1b_lansa_dipole_resolution_and_sl_maps.png"
FIG_GLO = ROOT / "docs" / "subprojects" / "fixation-sailor" / "figures" / "fig_p1b_glo_spiking_emergent_and_latency_crossover.png"


def make_lansa_figure() -> None:
    d = json.loads(LANSA_JSON.read_text(encoding="utf-8"))
    pa = d["part_a_2x2_circuit_x_rm_x_ref"]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=180)
    plt.subplots_adjust(hspace=0.38, wspace=0.30, left=0.07, right=0.92, top=0.90, bottom=0.08)

    # Panel A: 2x2x4 Referencing x rm_regime x Circuit (r_ab and r_gm40)
    ax = axes[0, 0]
    ref_modes = ["unipolar", "guide_tube_m0.80", "pia_m0.50", "csd"]
    ref_labels = ["Unipolar", "Guide tube\n(-0.80 mm)", "Pia\n(-0.50 mm)", "1D CSD"]
    x = np.arange(len(ref_modes))
    w = 0.19
    combos = [
        ("U2_LayerSpecific_Campagnola", "rm_invitro_20", "U2 in vitro", "#1f77b4"),
        ("U2_LayerSpecific_Campagnola", "rm_invivo_Ih_5_10", "U2 in vivo Ih", "#aec7e8"),
        ("U4_LaminarSeparated_Macaque", "rm_invitro_20", "U4 in vitro", "#d62728"),
        ("U4_LaminarSeparated_Macaque", "rm_invivo_Ih_5_10", "U4 in vivo Ih", "#ff9896"),
    ]
    for idx, (cn, rm_k, lbl, col) in enumerate(combos):
        vals = [pa[cn]["lfp_2x2"][rm_k][r]["r_ab"]["mean"] for r in ref_modes]
        sems = [pa[cn]["lfp_2x2"][rm_k][r]["r_ab"]["sem"] for r in ref_modes]
        ax.bar(x + (idx - 1.5) * w, vals, yerr=sems, width=w, color=col, label=lbl, capsize=2, edgecolor="k", linewidth=0.4)
    ax.axhline(0.0, color="k", lw=0.8, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels(ref_labels, fontsize=8.5)
    ax.set_ylabel(r"LFP $\alpha/\beta$ correlation ($r_{\alpha\beta}$)")
    ax.set_ylim(-0.95, 1.05)
    ax.set_title("A. Referencing Flips Thick-Tufted ($L_D=0.85$ mm) $r_{\\alpha\\beta}$", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=7.5, loc="lower right", ncol=2, framealpha=0.9)

    # Panel B: f_tuft_ext trade-off curves under guide_tube_m0.80 & pia_m0.50
    ax = axes[0, 1]
    fts = [0.20, 0.50, 0.80]
    ft_keys = ["ft_0.20", "ft_0.50", "ft_0.80"]
    for cn, ls, mk in [("U2_LayerSpecific_Campagnola", "-", "o"), ("U4_LaminarSeparated_Macaque", "--", "s")]:
        short = "U2" if cn.startswith("U2") else "U4"
        for rmode, rlbl, col_ab, col_gm in [
            ("pia_m0.50", "Pia -0.50", "#1b9e77", "#d95f02"),
            ("guide_tube_m0.80", "GT -0.80", "#7570b3", "#e7298a"),
        ]:
            rab = [pa[cn]["lfp_ftuft_sweep"][fk]["rm_invivo_Ih_5_10"][rmode]["r_ab"]["mean"] for fk in ft_keys]
            rgm = [pa[cn]["lfp_ftuft_sweep"][fk]["rm_invivo_Ih_5_10"][rmode]["r_gm40"]["mean"] for fk in ft_keys]
            ax.plot(fts, rab, ls=ls, marker=mk, color=col_ab, lw=1.8, label=f"{short} {rlbl} r_ab")
            ax.plot(fts, rgm, ls=":", marker=mk, color=col_gm, lw=1.6, label=f"{short} {rlbl} r_gm40")
    ax.axhline(0.0, color="k", lw=0.8, ls="--")
    ax.set_xticks(fts)
    ax.set_xlabel(r"Excitatory tuft targeting fraction ($f_{\mathrm{tuft,ext}}$)")
    ax.set_ylabel("Template correlation ($r$)")
    ax.set_ylim(-0.65, 1.05)
    ax.set_title("B. $\\alpha/\\beta$ vs. $\\gamma$ Trade-Off Across $f_{\\mathrm{tuft,ext}}$ ($I_h$ Cable)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=6.8, loc="lower left", ncol=2, framealpha=0.9)

    # Panel C: Reconstructed SL map (4-100 Hz) for U4 rm_invivo_Ih pia_m0.50 at ft_0.20
    ax = axes[1, 0]
    sl_dict = pa["U4_LaminarSeparated_Macaque"]["sl_maps_mean_4_100hz"]
    map_key = "ft_0.20|rm_invivo_Ih_5_10|pia_m0.50"
    if map_key not in sl_dict:
        map_key = next(iter(sl_dict))
    sl_map = np.asarray(sl_dict[map_key], dtype=np.float64)
    im = ax.imshow(sl_map, aspect="auto", origin="upper", cmap="viridis", vmin=0.0, vmax=1.0, extent=[4.0, 100.0, 16, 1])
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Relative power", fontsize=8.5)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Cortical depth channel (1=pia, 16=deep)")
    ax.set_title("C. U4 $I_h$ + Pia Ref SL Map (4–100 Hz, $f_{\\mathrm{tuft}}=0.20$)", fontsize=10.5, fontweight="bold")

    # Panel D: Acute vs Recalibrated Graded Ephaptic Sweep + W_Int_1200ms_randPhi F1 d'
    ax = axes[1, 1]
    alphas = [0.0, 0.25, 0.50, 0.75, 1.0]
    akeys = [f"alpha_{a:.2f}" for a in alphas]
    ac = d["part_b_ephaptic_acute"]
    rc = d["part_b_ephaptic_recalibrated"]
    x_ac = [ac[k]["summary"]["crossover_poisson"]["mean"] for k in akeys]
    s_ac = [ac[k]["summary"]["crossover_poisson"]["sem"] for k in akeys]
    x_rc = [rc[k]["summary"]["crossover_poisson"]["mean"] for k in akeys]
    s_rc = [rc[k]["summary"]["crossover_poisson"]["sem"] for k in akeys]
    ax.errorbar(alphas, x_ac, yerr=s_ac, fmt="o-", color="#1f77b4", lw=1.8, capsize=3, label="Spiking xover (Acute)")
    ax.errorbar(alphas, x_rc, yerr=s_rc, fmt="s--", color="#ff7f0e", lw=1.8, capsize=3, label="Spiking xover (Recal.)")
    ax.set_xlabel(r"Ephaptic coupling $\alpha_{\mathrm{eph}}$")
    ax.set_ylabel("Spiking crossover (dB)", color="#1f77b4")
    ax.set_title("D. Graded Ephaptic Sweep & $W_{\\mathrm{Int,1200ms}}$ F1 $d'$", fontsize=10.5, fontweight="bold")

    ax2 = ax.twinx()
    f1_ac = [ac[k]["w_int_1200ms_randPhi_f1"]["d_prime"] for k in akeys]
    rc_alphas = [a for a in alphas if rc[f"alpha_{a:.2f}"]["w_int_1200ms_randPhi_f1"] is not None]
    f1_rc = [rc[f"alpha_{a:.2f}"]["w_int_1200ms_randPhi_f1"]["d_prime"] for a in rc_alphas]
    ax2.plot(alphas, f1_ac, "^-", color="#2ca02c", lw=1.6, label="F1 d' (Acute)")
    ax2.plot(rc_alphas, f1_rc, "D:", color="#9467bd", lw=1.6, label="F1 d' (Recal.)")
    ax.set_ylim(1.10, 1.98)
    ax2.set_ylim(0.75, 2.35)
    ax2.set_ylabel("F1 quadrature $d'$", color="#2ca02c")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.2, loc="upper right", framealpha=0.9)

    fig.suptitle("LANSA P1-B: Thick-Tufted Dipole Referencing, $f_{\\mathrm{tuft,ext}}$ Trade-Off & Graded Ephaptic Sweep", fontsize=12.5, fontweight="bold")
    FIG_LANSA.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_LANSA, dpi=180)
    plt.close(fig)


def make_glo_figure() -> None:
    d = json.loads(GLO_JSON.read_text(encoding="utf-8"))
    dp = d["dual_protocol_westerberg_xiong"]
    p500 = dp["westerberg_xiong_500ms"]
    p531 = dp["canonical_531ms"]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=180)
    plt.subplots_adjust(hspace=0.38, wspace=0.28, left=0.07, right=0.97, top=0.90, bottom=0.08)

    # Panel A: Dual-protocol Spiking (P4 - P3)_main - (P4 - P3)_ctrl
    ax = axes[0, 0]
    metrics = ["V1_E_LO", "H_E_GO", "V1_E_GO"]
    mlbls = ["V1 LO\n(AAAB - ctrl)", "H GO\n(AAAA - ctrl)", "V1 GO\n(AAAA - ctrl)"]
    x = np.arange(len(metrics))
    w = 0.34
    v500 = [p500[m]["mean"] for m in metrics]
    s500 = [p500[m]["sem"] for m in metrics]
    v531 = [p531[m]["mean"] for m in metrics]
    s531 = [p531[m]["sem"] for m in metrics]
    ax.bar(x - w / 2, v500, yerr=s500, width=w, color="#1f77b4", label="500+500 ms (WX)", capsize=3, edgecolor="k", linewidth=0.5)
    ax.bar(x + w / 2, v531, yerr=s531, width=w, color="#ff7f0e", label="531+500 ms (Canon.)", capsize=3, edgecolor="k", linewidth=0.5)
    ax.axhline(0.0, color="k", lw=0.8, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels(mlbls, fontsize=9)
    ax.set_ylabel(r"$\Delta$ Rate $(P_4 - P_3)_{\mathrm{main}} - (P_4 - P_3)_{\mathrm{ctrl}}$ (Hz)")
    ax.set_ylim(-0.5, 13.0)
    ax.set_title("A. Dual-Protocol Spiking LIF Deviance ($n=8$ seeds)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.5, loc="upper right")

    # Panel B: Spiking Timecourses + Onset Latency Crossover
    ax = axes[0, 1]
    tc_lo = np.asarray(p500["timecourse_V1_LO_mean"], dtype=np.float64)
    tc_go = np.asarray(p500["timecourse_H_GO_mean"], dtype=np.float64)
    t_ms = np.arange(tc_lo.size) * 10.0 + 5.0
    ax.plot(t_ms, tc_lo, color="#2ca02c", lw=2.0, label="V1 LO timecourse")
    ax.plot(t_ms, tc_go, color="#d62728", lw=2.0, label="H GO timecourse")
    ax.axhline(0.0, color="k", lw=0.8, ls="--")
    ax.set_xlabel("Time from P4 onset (ms)")
    ax.set_ylabel("Mean baseline-subtracted rate diff (Hz)")
    ax.set_ylim(-3.5, 19.5)
    ax.set_title("B. P4 Timecourses & Top-Down Latency Crossover", fontsize=10.5, fontweight="bold")
    lat = p500["onset_latency_ms"]
    lat_txt = (
        f"500ms onset latency (mean ± sem):\n"
        f"  LO V1: {lat['LO_V1']['mean']:.1f} ± {lat['LO_V1']['sem']:.1f} ms\n"
        f"  LO H : {lat['LO_H']['mean']:.1f} ± {lat['LO_H']['sem']:.1f} ms\n"
        f"  GO H : {lat['GO_H']['mean']:.1f} ± {lat['GO_H']['sem']:.1f} ms\n"
        f"  GO V1: {lat['GO_V1']['mean']:.1f} ± {lat['GO_V1']['sem']:.1f} ms"
    )
    ax.text(0.03, 0.96, lat_txt, transform=ax.transAxes, va="top", ha="left", fontsize=7.8,
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="0.7", alpha=0.92))
    ax.legend(fontsize=8.2, loc="lower right")

    # Panel C: De-confounded 8x8 Counterbalanced Reversal + Ablations
    ax = axes[1, 0]
    rev = d["deconfounded_8x8_reversal_and_ablations"]
    arms = [
        ("M2_spiking_emergent", "M2 Plastic\n(FB=1.0)", "#1f77b4"),
        ("M3c_static_control", "M3c Static\n(FB=1.0)", "#7f7f7f"),
        ("M2_topdown_fb_ablated", "M2 No-FB\n(FB=0.0)", "#d62728"),
    ]
    x_c = np.arange(len(arms))
    w_c = 0.25
    go_m = [rev[k]["counterbalanced_go_minus_std_hz"]["mean"] for k, _, _ in arms]
    go_s = [rev[k]["counterbalanced_go_minus_std_hz"]["sem"] for k, _, _ in arms]
    v1l_m = [rev[k]["v1_late_120_500ms_go_hz"]["mean"] for k, _, _ in arms]
    v1l_s = [rev[k]["v1_late_120_500ms_go_hz"]["sem"] for k, _, _ in arms]
    cv_m = [rev[k]["cross_epoch_pop_sign_cv"]["mean"] for k, _, _ in arms]
    cv_s = [rev[k]["cross_epoch_pop_sign_cv"]["sem"] for k, _, _ in arms]
    ax.bar(x_c - w_c, go_m, yerr=go_s, width=w_c, color="#1f77b4", label="H GO-Std (Hz)", capsize=2.5, edgecolor="k", lw=0.4)
    ax.bar(x_c, v1l_m, yerr=v1l_s, width=w_c, color="#2ca02c", label="V1 late GO (Hz)", capsize=2.5, edgecolor="k", lw=0.4)
    ax.bar(x_c + w_c, cv_m, yerr=cv_s, width=w_c, color="#9467bd", label="Cross-epoch CV", capsize=2.5, edgecolor="k", lw=0.4)
    ax.axhline(0.0, color="k", lw=0.8, ls="--")
    ax.set_xticks(x_c)
    ax.set_xticklabels([lbl for _, lbl, _ in arms], fontsize=9)
    ax.set_ylabel("Effect size (Hz / CV units)")
    ax.set_title("C. 8×8 Counterbalanced Reversal & Causal Ablations", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.0, loc="upper right")

    # Panel D: ED7 LO Deviance Probability Scaling
    ax = axes[1, 1]
    ed7 = d["lo_deviance_probability_scaling"]
    p_vals = [1.00, 0.80, 0.125]
    p_keys = ["p_lo_1.000", "p_lo_0.800", "p_lo_0.125"]
    v1_m = [ed7[k]["V1_E_LO_hz"]["mean"] for k in p_keys]
    v1_s = [ed7[k]["V1_E_LO_hz"]["sem"] for k in p_keys]
    h_m = [ed7[k]["H_E_LO_hz"]["mean"] for k in p_keys]
    h_s = [ed7[k]["H_E_LO_hz"]["sem"] for k in p_keys]
    ax.errorbar(p_vals, v1_m, yerr=v1_s, fmt="o-", color="#2ca02c", lw=2.0, capsize=3, label="V1_E LO deviance")
    ax.errorbar(p_vals, h_m, yerr=h_s, fmt="s--", color="#d62728", lw=2.0, capsize=3, label="H_E LO deviance")
    ax.axhline(0.0, color="k", lw=0.8, ls="--")
    ax.invert_xaxis()
    ax.set_xlabel(r"Probability of AAAB local oddball ($p_{\mathrm{LO}}$)")
    ax.set_ylabel(r"LO deviance $\Delta$ rate (Hz)")
    ax.set_title("D. ED7 Local-Oddball Probability Scaling ($p_{\\mathrm{LO}}$)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.5, loc="upper left")

    fig.suptitle("Fixation GLO P1-B: GPU-Vectorized Spiking LIF Emergent Context & Latency Crossover ($n=8$, seed 2026 locked)", fontsize=12.0, fontweight="bold")
    FIG_GLO.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_GLO, dpi=180)
    plt.close(fig)


def main() -> None:
    if LANSA_JSON.exists():
        make_lansa_figure()
        print(f"Saved {FIG_LANSA.relative_to(ROOT)}", flush=True)
    if GLO_JSON.exists():
        make_glo_figure()
        print(f"Saved {FIG_GLO.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
