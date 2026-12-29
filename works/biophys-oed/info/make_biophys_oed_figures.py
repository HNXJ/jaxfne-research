#!/usr/bin/env python3
"""Generate publication-quality Okabe-Ito figures for works/biophys-oed/paper/figures/.

Reads verified JSON receipts directly (zero hardcoded scientific numbers):
  - works/biophys-oed/data/biophys_oed_inverse_bias_diagnosis_v1.json
  - works/biophys-oed/data/biophys_oed_inverse_stress_debiased_psd_v2.json
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
V1_PATH = ROOT / "works" / "biophys-oed" / "data" / "biophys_oed_inverse_bias_diagnosis_v1.json"
V2_PATH = ROOT / "works" / "biophys-oed" / "data" / "biophys_oed_inverse_stress_debiased_psd_v2.json"
FIG_DIR = ROOT / "works" / "biophys-oed" / "paper" / "figures"

# Okabe-Ito colorblind-safe palette
OI_BLUE = "#0072B2"
OI_ORANGE = "#E69F00"
OI_SKY = "#56B4E9"
OI_GREEN = "#009E73"
OI_VERMILION = "#D55E00"
OI_PURPLE = "#CC79A7"
OI_GRAY = "#666666"

DOMAINS = ("sensory", "motor", "cognitive")
DOM_LABELS = ("Sensory", "Motor", "Cognitive")


def _style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle=":", alpha=0.45, color="#999999")
    ax.set_axisbelow(True)


def make_fig1(v1: dict) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1), dpi=300)
    plt.subplots_adjust(wspace=0.30, left=0.06, right=0.98, top=0.84, bottom=0.20)

    # Panel A: Relative feature bias (%) at 10 dB
    ax = axes[0]
    keys = [
        ("raw", "meg_wins", "raw |MEG|"),
        ("raw", "meg_psd", "raw MEG PSD"),
        ("raw", "eeg_wins", "raw EEG win"),
        ("raw", "eeg_psd", "raw EEG PSD"),
        ("linear_unbiased", "meg_contrast_wins", "lin MEG"),
        ("linear_unbiased", "eeg_contrast_wins", "lin EEG"),
    ]
    x = np.arange(len(keys))
    w = 0.25
    colors = [OI_BLUE, OI_VERMILION, OI_ORANGE]
    for di, (dom, lbl) in enumerate(zip(DOMAINS, DOM_LABELS)):
        vals = [v1["feature_bias_10db"][dom][grp][k]["rel_bias_pct"] for grp, k, _ in keys]
        ax.bar(x + (di - 1) * w, vals, width=w, color=colors[di], label=lbl, edgecolor="white", linewidth=0.5)
    ax.axhline(0.0, color="#333333", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, _, lbl in keys], rotation=32, ha="right", fontsize=8)
    ax.set_ylabel("Mean relative bias (%)", fontsize=9)
    ax.set_title("A. Feature noise bias (10 dB, n=10)", fontsize=10, fontweight="bold", pad=8)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    _style_ax(ax)

    # Panel B: 2x2 CRN factorial lm_e_r2 at 10 dB
    ax = axes[1]
    cells = [
        ("Passive_Raw", "Pass\nRaw", OI_VERMILION),
        ("OED_Raw", "OED\nRaw", OI_ORANGE),
        ("Passive_LinearUnbiased", "Pass\nLin", OI_SKY),
        ("OED_LinearUnbiased", "OED\nLin", OI_GREEN),
    ]
    x = np.arange(len(DOMAINS))
    w = 0.19
    for ci, (cname, clbl, col) in enumerate(cells):
        means = [v1["factorial_10db"][d][cname]["summary"]["lm_e_r2"]["mean"] for d in DOMAINS]
        lo = [m - v1["factorial_10db"][d][cname]["summary"]["lm_e_r2"]["ci95_low"] for d, m in zip(DOMAINS, means)]
        hi = [v1["factorial_10db"][d][cname]["summary"]["lm_e_r2"]["ci95_high"] - m for d, m in zip(DOMAINS, means)]
        bars = ax.bar(x + (ci - 1.5) * w, means, width=w, yerr=[lo, hi], capsize=2.0,
                      color=col, label=clbl.replace("\n", " "), edgecolor="white", linewidth=0.5,
                      error_kw={"lw": 0.9, "ecolor": "#222222"})
        for bi, d in enumerate(DOMAINS):
            cnt = v1["factorial_10db"][d][cname]["summary"]["g_sst_at_bound_count"]
            if cnt > 0:
                y_txt = v1["factorial_10db"][d][cname]["summary"]["lm_e_r2"]["ci95_low"] - 0.11
                ax.text(bars[bi].get_x() + bars[bi].get_width() / 2, y_txt, f"{cnt}/10",
                        ha="center", va="top", fontsize=6.5, color="#8B0000", fontweight="bold")
    ax.axhline(0.0, color="#333333", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(DOM_LABELS, fontsize=9)
    ax.set_ylim(-1.85, 1.25)
    ax.set_ylabel(r"Recovered $r_E$ ($R^2$, 95% $t_9$ CI)", fontsize=9)
    ax.set_title("B. 2×2 CRN factorial (bound hits labeled)", fontsize=10, fontweight="bold", pad=8)
    ax.legend(frameon=False, fontsize=7, ncol=2, loc="lower right")
    _style_ax(ax)

    # Panel C: SNR sweep (seed=1001, motor & cognitive)
    ax = axes[2]
    snrs = ["snr_infdB", "snr_20dB", "snr_10dB", "snr_5dB"]
    snr_labels = ["∞", "20", "10", "5"]
    sx = np.arange(len(snrs))
    for dom, ls, mk in (("motor", "-", "o"), ("cognitive", "--", "s")):
        y_pr = [v1["snr_sweep_seed1001"][dom][sk]["Passive_Raw"]["lm_e_r2"] for sk in snrs]
        y_ol = [v1["snr_sweep_seed1001"][dom][sk]["OED_LinearUnbiased"]["lm_e_r2"] for sk in snrs]
        ax.plot(sx, y_pr, linestyle=ls, marker=mk, color=OI_VERMILION, lw=1.6, ms=4.5,
                label=f"{dom.title()} Pass Raw")
        ax.plot(sx, y_ol, linestyle=ls, marker=mk, color=OI_GREEN, lw=1.8, ms=4.5,
                label=f"{dom.title()} OED Lin")
    ax.axhline(0.0, color="#333333", linewidth=0.8)
    ax.set_xticks(sx)
    ax.set_xticklabels(snr_labels, fontsize=9)
    ax.set_xlabel("Sensor SNR (dB)", fontsize=9)
    ax.set_ylabel(r"Recovered $r_E$ ($R^2$)", fontsize=9)
    ax.set_ylim(-1.75, 1.15)
    ax.set_title("C. SNR sweep (seed=1001)", fontsize=10, fontweight="bold", pad=8)
    ax.legend(frameon=False, fontsize=6.8, loc="lower left")
    _style_ax(ax)

    fig.suptitle("Quadratic EEG PSD noise-floor bias drives finite-SNR inverse failure",
                 fontsize=11.5, fontweight="bold", y=0.96)
    out = FIG_DIR / "fig1_bias_decomposition_and_factorial.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def make_fig2(v1: dict) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0), dpi=300)
    plt.subplots_adjust(wspace=0.28, left=0.08, right=0.97, top=0.83, bottom=0.19)

    cells = [
        ("Passive_Raw", "Pass Raw", OI_VERMILION),
        ("OED_Raw", "OED Raw", OI_ORANGE),
        ("Passive_LinearUnbiased", "Pass Lin", OI_SKY),
        ("OED_LinearUnbiased", "OED Lin", OI_GREEN),
    ]
    x = np.arange(len(DOMAINS))
    w = 0.19

    # Panel A: Noiseless log_det(FIM)
    ax = axes[0]
    for ci, (cname, clbl, col) in enumerate(cells):
        vals = [v1["fim_comparison"][d][cname]["log_det_fim"] for d in DOMAINS]
        ax.bar(x + (ci - 1.5) * w, vals, width=w, color=col, label=clbl, edgecolor="white", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(DOM_LABELS, fontsize=9)
    ax.set_ylim(20, 39)
    ax.set_ylabel(r"$\log\det(\mathrm{FIM})$ (noiseless, rank=4)", fontsize=9)
    ax.set_title("A. Local Fisher information (bias–variance tradeoff)", fontsize=10, fontweight="bold", pad=8)
    ax.legend(frameon=False, fontsize=7.5, ncol=2, loc="upper left")
    _style_ax(ax)

    # Panel B: Macaque allometry-scaled LFP R^2
    ax = axes[1]
    for ci, (cname, clbl, col) in enumerate(cells):
        means = [v1["factorial_10db"][d][cname]["summary"]["mac_lfp_scaled_r2"]["mean"] for d in DOMAINS]
        lo = [m - v1["factorial_10db"][d][cname]["summary"]["mac_lfp_scaled_r2"]["ci95_low"] for d, m in zip(DOMAINS, means)]
        hi = [v1["factorial_10db"][d][cname]["summary"]["mac_lfp_scaled_r2"]["ci95_high"] - m for d, m in zip(DOMAINS, means)]
        bars = ax.bar(x + (ci - 1.5) * w, means, width=w, yerr=[lo, hi], capsize=2.0,
                      color=col, label=clbl, edgecolor="white", linewidth=0.5,
                      error_kw={"lw": 0.9, "ecolor": "#222222"})
        for bi, d in enumerate(DOMAINS):
            s = v1["factorial_10db"][d][cname]["summary"]["mac_lfp_scaled_r2"]
            if s["ci95_low"] < -0.75 or s["ci95_high"] > 1.15:
                ax.text(bars[bi].get_x() + bars[bi].get_width() / 2, -0.68,
                        f"[{s['ci95_low']:.1f},{s['ci95_high']:.1f}]",
                        ha="center", va="bottom", fontsize=6.0, color="#333333",
                        bbox={"facecolor": "white", "edgecolor": "#cccccc", "pad": 1.0, "alpha": 0.9})
    ax.axhline(0.0, color="#333333", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(DOM_LABELS, fontsize=9)
    ax.set_ylim(-0.75, 1.18)
    ax.set_ylabel(r"Macaque LFP $R^2$ (95% $t_9$ CI)", fontsize=9)
    ax.set_title("B. Cross-species Human→Macaque LFP transfer (10 dB)", fontsize=10, fontweight="bold", pad=8)
    ax.legend(frameon=False, fontsize=7.5, ncol=2, loc="lower left")
    _style_ax(ax)

    fig.suptitle("Pharmacology OED restores Fisher curvature and cross-species transfer",
                 fontsize=11.5, fontweight="bold", y=0.96)
    out = FIG_DIR / "fig2_fim_and_macaque_transfer.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def make_fig3(v2: dict) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.1), dpi=300)
    plt.subplots_adjust(wspace=0.28, left=0.06, right=0.98, top=0.83, bottom=0.20)

    x = np.arange(len(DOMAINS))

    # Panel A: Debiased PSD vs LinearUnbiased vs Raw (OED, 10 dB)
    ax = axes[0]
    a_arms = [
        ("OED_Raw", "OED Raw", OI_VERMILION),
        ("OED_LinearUnbiased", "OED Lin", OI_SKY),
        ("OED_DebiasedPSD_Oracle", "OED Deb (Or)", OI_BLUE),
        ("OED_DebiasedPSD_EstVar", "OED Deb (Est)", OI_GREEN),
    ]
    w = 0.19
    for ci, (cname, clbl, col) in enumerate(a_arms):
        means = [v2["exp_a_debiased_psd_10db"][d][cname]["summary"]["lm_e_r2"]["mean"] for d in DOMAINS]
        lo = [m - v2["exp_a_debiased_psd_10db"][d][cname]["summary"]["lm_e_r2"]["ci95_low"] for d, m in zip(DOMAINS, means)]
        hi = [v2["exp_a_debiased_psd_10db"][d][cname]["summary"]["lm_e_r2"]["ci95_high"] - m for d, m in zip(DOMAINS, means)]
        ax.bar(x + (ci - 1.5) * w, means, width=w, yerr=[lo, hi], capsize=2.0,
               color=col, label=clbl, edgecolor="white", linewidth=0.5,
               error_kw={"lw": 0.9, "ecolor": "#222222"})
    ax.axhline(0.0, color="#333333", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(DOM_LABELS, fontsize=9)
    ax.set_ylim(-1.52, 1.22)
    ax.set_ylabel(r"Recovered $r_E$ ($R^2$, 95% $t_9$ CI)", fontsize=9)
    ax.set_title("A. Debiased PSD vs LinearUnbiased (10 dB)", fontsize=10, fontweight="bold", pad=8)
    ax.legend(frameon=False, fontsize=7.0, ncol=2, loc="lower center")
    _style_ax(ax)

    # Panel B & C: Non-inverse-crime mismatch stress (10 dB)
    stress_arms = [
        ("Passive_Raw", "Pass Raw", OI_VERMILION),
        ("OED_Raw", "OED Raw", OI_ORANGE),
        ("OED_LinearUnbiased", "OED Lin", OI_SKY),
        ("OED_DebiasedPSD_EstVar", "OED Deb (Est)", OI_GREEN),
    ]
    for ax, key, title in (
        (axes[1], "exp_b_skull_2x_mismatch", "B. 2× skull conductivity stress (10 dB)"),
        (axes[2], "exp_b_tau_1p4x_mismatch", r"C. 1.4× $\tau_{\mathrm{NMDA/SST}}$ stress (10 dB)"),
    ):
        for ci, (cname, clbl, col) in enumerate(stress_arms):
            means = [v2[key][d]["snr_10db"][cname]["summary"]["lm_e_r2"]["mean"] for d in DOMAINS]
            lo = [m - v2[key][d]["snr_10db"][cname]["summary"]["lm_e_r2"]["ci95_low"] for d, m in zip(DOMAINS, means)]
            hi = [v2[key][d]["snr_10db"][cname]["summary"]["lm_e_r2"]["ci95_high"] - m for d, m in zip(DOMAINS, means)]
            ax.bar(x + (ci - 1.5) * w, means, width=w, yerr=[lo, hi], capsize=2.0,
                   color=col, label=clbl, edgecolor="white", linewidth=0.5,
                   error_kw={"lw": 0.9, "ecolor": "#222222"})
        ax.axhline(0.0, color="#333333", linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(DOM_LABELS, fontsize=9)
        ax.set_ylabel(r"Recovered $r_E$ ($R^2$, 95% $t_9$ CI)", fontsize=9)
        ax.set_title(title, fontsize=10, fontweight="bold", pad=8)
        ax.legend(frameon=False, fontsize=7.0, loc="lower left")
        _style_ax(ax)

    fig.suptitle("Debiased PSD recovery and non-inverse-crime structural mismatch stress",
                 fontsize=11.5, fontweight="bold", y=0.96)
    out = FIG_DIR / "fig3_debiased_psd_and_mismatch_stress.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    v1 = json.loads(V1_PATH.read_text(encoding="utf-8"))
    v2 = json.loads(V2_PATH.read_text(encoding="utf-8"))
    outs = [make_fig1(v1), make_fig2(v1), make_fig3(v2)]
    for p in outs:
        print(f"WROTE {p} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
