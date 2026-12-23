#!/usr/bin/env python3
"""Generate LANSA v2.11 main Fig 11 and supplementary Fig S31 from sealed JSON receipts."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
IN_JSON = ROOT / "results" / "lansa_divergence" / "complex_L_collective_modes_and_swaps_v1.json"
OUT_MAIN = ROOT / "paper" / "_archive" / "jomission_lansa_v2_11" / "figures" / "fig11_complex_L_collective_modes_and_swaps.png"
OUT_SUPP = ROOT / "paper" / "_archive" / "jomission_lansa_v2_11" / "supplement_figures" / "figS31_nyquist_resolvent_and_biophysical_sweep.png"

plt.rcParams.update({
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def main() -> None:
    d = json.loads(IN_JSON.read_text(encoding="utf-8"))
    p12 = d["part1_2_complex_L_and_biophysical_sweep"]
    p3 = d["part3_controlled_cross_area_swaps"]

    conds = [
        ("C0_baseline", "Base"),
        ("C1_no_adaptation", "No-Ad"),
        ("C2_slow_inh_kinetics", "Slow-I"),
        ("C3_balanced_high_rec", "Hi-Rec"),
        ("C4_high_rec_no_adapt", "HiRec\nNoAd"),
        ("C5_laminar_asym_biophys", "Lam\nAsym"),
    ]

    # --- Main Figure 11 (2x2) ---
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 8.2), dpi=220)
    fig.subplots_adjust(hspace=0.36, wspace=0.28, left=0.07, right=0.97, top=0.93, bottom=0.08)

    # Panel A: Nyquist margin min sigma_min(I - L) vs peak resolvent gain
    ax = axes[0, 0]
    xc = np.arange(len(conds))
    min_sig = [p12[k]["linear_response_L_omega"]["min_sigma_min_I_minus_L"] for k, _ in conds]
    res_ab = [p12[k]["linear_response_L_omega"]["peak_resolvent_ab"] for k, _ in conds]
    ax.bar(xc - 0.18, min_sig, 0.34, color="#1f4e78", label=r"$\min_\omega \sigma_{\min}(I - L(\omega))$")
    ax.set_xticks(xc)
    ax.set_xticklabels([l for _, l in conds])
    ax.set_ylabel("Nyquist stability margin")
    ax.set_ylim(0.0, 0.55)
    ax2 = ax.twinx()
    ax2.plot(xc + 0.18, res_ab, "o-", color="#d95f02", lw=1.7, label=r"Peak $\|(I-L)^{-1}\|_2$ ($\alpha/\beta$)")
    ax2.set_ylabel(r"Peak resolvent gain ($\alpha/\beta$)", color="#d95f02")
    ax2.tick_params(axis="y", labelcolor="#d95f02")
    ax2.spines["top"].set_visible(False)
    ax2.set_ylim(1.2, 2.55)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, loc="upper right")
    ax.set_title(r"A. Complex $L(\omega)$ stability margin & resolvent gain")

    # Panel B: Collective mode condensation vs LFP motif alignment
    ax = axes[0, 1]
    top1_ab = [p12[k]["top1_var_frac_ab"]["mean"] for k, _ in conds]
    ov_lr = [p12[k]["u1_overlap_LR_vs_AdEx_ab"]["mean"] for k, _ in conds]
    rab_m = [p12[k]["V1_r_ab"]["mean"] for k, _ in conds]
    w = 0.25
    ax.bar(xc - w, top1_ab, w, color="#1f4e78", label=r"AdEx $\lambda_1/\Sigma\lambda$ ($\alpha/\beta$)")
    ax.bar(xc, ov_lr, w, color="#2ca02c", label=r"$|\langle u_1^{\mathrm{LR}}, u_1^{\mathrm{AdEx}}\rangle|^2$")
    ax.bar(xc + w, rab_m, w, color="#d95f02", label=r"Blind V1 $r_{\alpha\beta}$")
    ax.axhline(0.0, color="#333333", lw=0.7)
    ax.set_xticks(xc)
    ax.set_xticklabels([l for _, l in conds])
    ax.set_ylim(-0.48, 0.72)
    ax.set_ylabel("Fraction / Overlap / Correlation")
    ax.set_title("B. Collective mode condensation vs. motif alignment")
    ax.legend(frameon=False, loc="upper left", ncol=2)

    # Panel C: Controlled 2x2x2 Shapley attribution (r_ab & r_gm40)
    ax = axes[1, 0]
    sw_v4_ab = p3["controlled_swaps_2x2x2_G2"]["V1_to_V4_IT_macaque"]["factorial_shapley_r_ab"]
    sw_dl_ab = p3["controlled_swaps_2x2x2_G2"]["V1_to_dlPFC_macaque"]["factorial_shapley_r_ab"]
    sw_v4_gm = p3["controlled_swaps_2x2x2_G2"]["V1_to_V4_IT_macaque"]["factorial_shapley_r_gm40"]
    sw_dl_gm = p3["controlled_swaps_2x2x2_G2"]["V1_to_dlPFC_macaque"]["factorial_shapley_r_gm40"]
    cats = ["Morphology\n(M)", "Chen2023\nAbund. (P)", "Compens.\nDyn. (C)"]
    xs = np.arange(3)
    ws = 0.19
    ax.bar(xs - 1.5 * ws, [sw_v4_ab["shapley_S"], sw_v4_ab["shapley_M"], sw_v4_ab["shapley_D"]], ws, color="#1f4e78", label=r"V4/IT $\Delta r_{\alpha\beta}$")
    ax.bar(xs - 0.5 * ws, [sw_dl_ab["shapley_S"], sw_dl_ab["shapley_M"], sw_dl_ab["shapley_D"]], ws, color="#6baed6", label=r"dlPFC $\Delta r_{\alpha\beta}$")
    ax.bar(xs + 0.5 * ws, [sw_v4_gm["shapley_S"], sw_v4_gm["shapley_M"], sw_v4_gm["shapley_D"]], ws, color="#d95f02", label=r"V4/IT $\Delta r_{\gamma}$")
    ax.bar(xs + 1.5 * ws, [sw_dl_gm["shapley_S"], sw_dl_gm["shapley_M"], sw_dl_gm["shapley_D"]], ws, color="#fdbe85", label=r"dlPFC $\Delta r_{\gamma}$")
    ax.axhline(0.0, color="#333333", lw=0.7)
    ax.set_xticks(xs)
    ax.set_xticklabels(cats)
    ax.set_ylim(-0.18, 0.62)
    ax.set_ylabel("Exact Shapley attribution")
    ax.set_title(r"C. Controlled $2\times 2\times 2$ cross-area operator swaps")
    ax.legend(frameon=False, loc="upper right", ncol=2)

    # Panel D: 3x3 cross-area transfer matrix (r_ab)
    ax = axes[1, 1]
    areas = ["V1_macaque", "V4_IT_macaque", "dlPFC_macaque"]
    albls = ["V1", "V4/IT", "dlPFC"]
    tmat = np.array([[p3["transfer_matrix_3x3_G2"][ka][sa]["r_ab"] for sa in areas] for ka in areas])
    im = ax.imshow(tmat, cmap="YlGnBu", vmin=0.65, vmax=0.98)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label=r"$r_{\alpha\beta}$")
    ax.set_xticks(np.arange(3))
    ax.set_xticklabels(albls)
    ax.set_yticks(np.arange(3))
    ax.set_yticklabels(albls)
    ax.set_xlabel(r"Circuit covariance $\mathbf{S}_I^{\mathrm{area}}$")
    ax.set_ylabel(r"Forward morphology $K_{\mathrm{area}}$")
    ax.set_title(r"D. $3\times 3$ cross-area transfer ($r_{\alpha\beta}$, $G_{\max}=2.0$)")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{tmat[i, j]:.3f}", ha="center", va="center", color=("white" if tmat[i, j] > 0.85 else "black"), fontsize=8.0)

    OUT_MAIN.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_MAIN, dpi=220)
    plt.close(fig)

    # --- Supplementary Figure S31 (1x2) ---
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2), dpi=220)
    fig.subplots_adjust(wspace=0.28, left=0.07, right=0.97, top=0.88, bottom=0.16)

    ax = axes[0]
    det_min = [p12[k]["linear_response_L_omega"]["det_min_mod"] for k, _ in conds]
    res_gm = [p12[k]["linear_response_L_omega"]["peak_resolvent_gm40"] for k, _ in conds]
    ax.bar(xc - 0.18, det_min, 0.34, color="#31a354", label=r"$\min_\omega |\det(I - L(\omega))|$")
    ax.set_xticks(xc)
    ax.set_xticklabels([l for _, l in conds])
    ax.set_ylabel(r"$\min_\omega |\det(I-L(\omega))|$")
    ax.set_ylim(0.0, 0.90)
    ax2 = ax.twinx()
    ax2.plot(xc + 0.18, res_gm, "s-", color="#99000d", lw=1.6, label=r"Peak $\|(I-L)^{-1}\|_2$ ($\gamma$)")
    ax2.set_ylabel(r"Peak resolvent gain ($\gamma$)", color="#99000d")
    ax2.tick_params(axis="y", labelcolor="#99000d")
    ax2.spines["top"].set_visible(False)
    ax2.set_ylim(1.5, 6.2)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, loc="upper left")
    ax.set_title(r"A. Characteristic determinant & $\gamma$ resolvent")

    ax = axes[1]
    erank_ab = [p12[k]["effective_rank_ab"]["mean"] for k, _ in conds]
    erank_gm = [p12[k]["effective_rank_gm40"]["mean"] for k, _ in conds]
    ax.bar(xc - 0.18, erank_ab, 0.34, color="#1f4e78", label=r"$\alpha/\beta$ effective rank")
    ax.bar(xc + 0.18, erank_gm, 0.34, color="#d95f02", label=r"$\gamma$ effective rank")
    ax.set_xticks(xc)
    ax.set_xticklabels([l for _, l in conds])
    ax.set_ylabel(r"Realized AdEx $\mathbf{S}_I$ effective rank")
    ax.set_title("B. Spectrum-blind biophysical effective rank")
    ax.legend(frameon=False, loc="upper right")

    OUT_SUPP.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_SUPP, dpi=220)
    plt.close(fig)
    print(f"Wrote {OUT_MAIN} and {OUT_SUPP}")


if __name__ == "__main__":
    main()
