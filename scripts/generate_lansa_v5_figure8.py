#!/usr/bin/env python3
"""Generate improved Figure 8 for LANSA v5 strictly from retained P8 JSON receipts."""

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

from run_lansa_realizability_audit_and_spiking_transfer import CHANNELS, FREQS, PROTO

P8_JSON = ROOT / "results/lansa_divergence/lansa_p8_scientific_closure_v1.json"
OUT_FIG = ROOT / "paper/_archive/jomission_lansa_v5/figures/fig8_v5_p8_synthesis.png"


def _col_norm(P: np.ndarray, mask: np.ndarray) -> np.ndarray:
    sub = np.maximum(np.asarray(P, dtype=np.float64)[:, mask], 0.0)
    return sub / np.maximum(np.max(sub, axis=0, keepdims=True), 1e-30)


def main() -> None:
    d = json.loads(P8_JSON.read_text(encoding="utf-8"))
    f100 = (FREQS >= 4.0) & (FREQS <= 100.0)
    freqs_100 = FREQS[f100]

    plt.rcParams.update({
        "font.size": 10.0,
        "axes.titlesize": 11.0,
        "axes.labelsize": 10.0,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "legend.fontsize": 8.8,
    })

    fig = plt.figure(figsize=(16.0, 10.8), dpi=300)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], width_ratios=[1.12, 1.0], hspace=0.36, wspace=0.40)

    # --- Panel A: Observation Physics (4 normalized spectral maps, 4-100 Hz) ---
    gs_a = gs[0, 0].subgridspec(2, 2, hspace=0.42, wspace=0.32)
    b1 = d["block1_nearfield_operators"]["arms"]
    maps = d["retained_spectral_maps_21xF"]
    panel_a_specs = [
        ("Local baseline: LSA (0.03 mm)", maps["Baseline__O1_LSA_excl0.030"], b1["Baseline"]["O1_LSA_excl0.030"]["scores_exact"]),
        ("Local baseline: Point (r0=0.10)", maps["Baseline__O3_Point_r0_0.10"], b1["Baseline"]["O3_Point_r0_0.10"]["scores_exact"]),
        ("Uniform (Allen): LSA (0.03 mm)", maps["sigma_inf_raw__O1_LSA_excl0.030"], b1["sigma_inf_raw"]["O1_LSA_excl0.030"]["scores_exact"]),
        ("Empirical macaque PROTO", PROTO, None),
    ]
    im_last = None
    axes_a = []
    for idx, (title, pmat, sc) in enumerate(panel_a_specs):
        ax = fig.add_subplot(gs_a[idx // 2, idx % 2])
        axes_a.append(ax)
        zn = _col_norm(np.asarray(pmat, dtype=np.float64), f100)
        im_last = ax.imshow(
            zn,
            aspect="auto",
            origin="upper",
            extent=[freqs_100[0], freqs_100[-1], CHANNELS[-1], CHANNELS[0]],
            cmap="viridis",
            vmin=0.0,
            vmax=1.0,
        )
        ax.axhline(0.0, color="white", ls="--", lw=0.7, alpha=0.6)
        if sc is not None:
            zc = sc.get("z_cross_mm", {}).get("mean")
            zc_str = f" zc={zc:+.2f}" if zc is not None else ""
            sub = f"ab={sc['r_ab']['mean']:+.2f} gm={sc['r_gm40']['mean']:+.2f} SSIM={sc['ssim_100']['mean']:+.2f}{zc_str}"
            ax.set_title(f"{title}\n{sub}", fontsize=8.5, pad=4)
        else:
            ax.set_title(f"{title}\n(Empirical macaque V1 template)", fontsize=8.5, pad=4)
        if idx // 2 == 1:
            ax.set_xlabel("Frequency (Hz)")
        if idx % 2 == 0:
            ax.set_ylabel("Depth rel. L4 (mm)")
    cbar = fig.colorbar(im_last, ax=axes_a, fraction=0.028, pad=0.03)
    cbar.set_label("Rel. power (col-norm)", fontsize=9.0)
    axes_a[0].text(-0.24, 1.25, "A", transform=axes_a[0].transAxes, fontsize=14, fontweight="bold", va="top")

    # --- Panel B: Collective Dimensionality Collapse vs In-Degree ---
    gs_b = gs[0, 1].subgridspec(1, 2, wspace=0.32)
    ax_pr = fig.add_subplot(gs_b[0, 0])
    ax_m1 = fig.add_subplot(gs_b[0, 1])
    b3 = d["block3_indegree_weight_sweep"]
    mks = [1, 3, 9]
    laws = [
        ("w_const", "w = const", "#0072B2", "o"),
        ("w_invK", "w ~ 1/K", "#D55E00", "s"),
        ("w_invSqrtK", "w ~ 1/sqrt(K)", "#009E73", "^"),
    ]
    for law_key, lbl, col, mk in laws:
        prs = [b3[f"mK{m}_{law_key}"]["modes_O1_LSA"]["gm"]["pr"]["mean"] for m in mks]
        m1s = [100.0 * b3[f"mK{m}_{law_key}"]["modes_O1_LSA"]["gm"]["lfp_frac_m1"]["mean"] for m in mks]
        ax_pr.plot(mks, prs, marker=mk, color=col, lw=1.9, ms=6, label=lbl)
        ax_m1.plot(mks, m1s, marker=mk, color=col, lw=1.9, ms=6, label=lbl)
    ax_pr.set_xticks(mks)
    ax_pr.set_xticklabels(["1x", "3x", "9x"])
    ax_pr.set_xlabel("In-degree multiplier")
    ax_pr.set_ylabel("Gamma Participation Ratio (PR)")
    ax_pr.set_title("Collective Dimensionality", fontsize=10.0)
    ax_pr.set_ylim(0, 12.5)
    ax_pr.grid(True, alpha=0.25)
    ax_pr.legend(frameon=False, loc="upper right", fontsize=8.5)

    ax_m1.set_xticks(mks)
    ax_m1.set_xticklabels(["1x", "3x", "9x"])
    ax_m1.set_xlabel("In-degree multiplier")
    ax_m1.set_ylabel("Mode-1 Gamma LFP Power (%)")
    ax_m1.set_title("Mode-1 Condensation", fontsize=10.0)
    ax_m1.set_ylim(0, 85)
    ax_m1.grid(True, alpha=0.25)
    ax_pr.text(-0.28, 1.13, "B", transform=ax_pr.transAxes, fontsize=14, fontweight="bold", va="top")

    # --- Panel C: Band-Limited Driven Susceptibility chi(omega) ---
    ax_c = fig.add_subplot(gs[1, 0])
    b2 = d["block2_broadband_susceptibility"]
    chi_020 = np.asarray(b2["sigma_0.20_raw"]["chi_rate_mag_mean_3x3xF"], dtype=np.float64)
    chi_inf = np.asarray(b2["sigma_inf_raw"]["chi_rate_mag_mean_3x3xF"], dtype=np.float64)
    diag_020 = np.mean(chi_020[[0, 1, 2], [0, 1, 2]][:, f100], axis=0)
    diag_inf = np.mean(chi_inf[[0, 1, 2], [0, 1, 2]][:, f100], axis=0)
    ax_c.plot(
        freqs_100, diag_020, color="#0072B2", lw=2.0,
        label=f"Local baseline (pooled SNR={b2['sigma_0.20_raw']['pooled_min_snr']:.2f}, cos_LFP={b2['sigma_0.20_raw']['linearity_check_half_vs_full_S_seed0']['cos_sim_lfp']:.2f})",
    )
    ax_c.plot(
        freqs_100, diag_inf, color="#D55E00", lw=1.8, ls="--",
        label=f"Uniform Allen (pooled SNR={b2['sigma_inf_raw']['pooled_min_snr']:.2f}, cos_LFP={b2['sigma_inf_raw']['linearity_check_half_vs_full_S_seed0']['cos_sim_lfp']:.2f})",
    )
    ax_c.axvspan(10, 30, color="#E69F00", alpha=0.10, label="alpha/beta (10-30 Hz)")
    ax_c.axvspan(40, 100, color="#56B4E9", alpha=0.10, label="gamma (40-100 Hz)")
    ax_c.set_xlabel("Frequency (Hz)")
    ax_c.set_ylabel("Mean |chi_ll(omega)| (Hz / pA)")
    ax_c.set_title("Band-Limited Driven Rate Susceptibility (80 pA, 2-150 Hz)", fontsize=10.5)
    ax_c.grid(True, alpha=0.25)
    ax_c.legend(frameon=False, loc="upper right", fontsize=8.5)
    ax_c.text(-0.14, 1.11, "C", transform=ax_c.transAxes, fontsize=14, fontweight="bold", va="top")

    # --- Panel D: Paired-Seed Contrasts (Observation Operators + Circuit Ablations) ---
    ax_d = fig.add_subplot(gs[1, 1])
    b4 = d["block4_paired_contrasts"]
    rows_d = [
        ("LSA - Point (r0=0.10)", b4["operators_Baseline"]["O1_LSA_minus_O3_Point_0.10"]["ssim_100"], "#009E73"),
        ("Disk-LSA - LSA", b4["operators_Baseline"]["O2_DiskLSA_minus_O1_LSA"]["ssim_100"], "#009E73"),
        ("Ephaptic (20x - 0)", b4["ephaptic_alpha20_minus_alpha0"]["O1_LSA_excl0.030"]["ssim_100"], "#7F7F7F"),
        ("Delays shuffled - Base", b4["ablations_minus_Baseline_O1_LSA"]["Del_shuffled_strat_minus_Baseline"]["ssim_100"], "#0072B2"),
        ("Flat kinetics (peak) - Base", b4["ablations_minus_Baseline_O1_LSA"]["K_flat_peak_minus_Baseline"]["ssim_100"], "#0072B2"),
        ("Passive shot (L0) - Base", b4["ablations_minus_Baseline_O1_LSA"]["L0_passive_shot_minus_Baseline"]["ssim_100"], "#D55E00"),
        ("Flat kinetics (charge) - Base", b4["ablations_minus_Baseline_O1_LSA"]["K_flat_charge_minus_Baseline"]["ssim_100"], "#0072B2"),
        ("PV cross-layer - Base", b4["ablations_minus_Baseline_O1_LSA"]["PV_cross_minus_Baseline"]["ssim_100"], "#0072B2"),
        ("Flat morphology - Base", b4["ablations_minus_Baseline_O1_LSA"]["M_flat_minus_Baseline"]["ssim_100"], "#0072B2"),
    ]
    y_pos = np.arange(len(rows_d))[::-1]
    for y, (lbl, st, col) in zip(y_pos, rows_d):
        md = float(st["mean_delta"])
        lo, hi = float(st["ci95"][0]), float(st["ci95"][1])
        ax_d.errorbar(md, y, xerr=[[md - lo], [hi - md]], fmt="o", color=col, ecolor=col, elinewidth=1.7, capsize=3.5, ms=5.5)
    ax_d.axvline(0.0, color="black", ls=":", lw=1.0)
    ax_d.axhline(6.5, color="#555555", ls="--", lw=0.9)
    ax_d.text(-0.225, 7.65, "Observation operators", fontsize=8.0, color="#007A59", style="italic", va="center")
    ax_d.text(-0.225, 6.15, "Circuit & ephaptic (finite LSA)", fontsize=8.0, color="#333333", style="italic", va="center")
    ax_d.set_yticks(y_pos)
    ax_d.set_yticklabels([r[0] for r in rows_d], fontsize=9.0)
    ax_d.set_xlabel("Paired Delta SSIM (nominal 95% t-CI, df=2, seed variability)")
    ax_d.set_title("Paired-Seed Contrasts: Observation & Circuit Ablations (n=3)", fontsize=10.5)
    ax_d.set_xlim(-0.235, 0.11)
    ax_d.grid(True, axis="x", alpha=0.25)
    ax_d.text(-0.28, 1.11, "D", transform=ax_d.transAxes, fontsize=14, fontweight="bold", va="top")

    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {OUT_FIG} ({OUT_FIG.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
