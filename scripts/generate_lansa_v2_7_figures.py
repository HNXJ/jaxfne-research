#!/usr/bin/env python3
"""Generate updated/new figures for LANSA v2.7 (fig3, figS15, figS27)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import generate_lansa_v2_4_figures as v24  # noqa: E402
import generate_lansa_v2_5_supplement_atlas as v25s  # noqa: E402

V27_DIR = ROOT / "paper" / "_archive" / "jomission_lansa_v2_7"
MAIN_FIG_DIR = V27_DIR / "figures"
SUPP_FIG_DIR = V27_DIR / "supplement_figures"


def regen_fig3() -> None:
    """Regenerate Main Fig 3 with updated Panel F title distinguishing band-only vs +ordering."""
    old_out = v24.OUT_DIR
    v24.OUT_DIR = MAIN_FIG_DIR
    try:
        v24.make_fig3()
    finally:
        v24.OUT_DIR = old_out

    # Re-render fig3 directly with updated Panel F title by patching title cleanly in a copy
    # Better: call v24.make_fig3 logic? Wait: v24.make_fig3 wrote fig3_measurement_models_and_lfp_divergence.png.
    # Let's draw fig3 with exact v24 helper + updated title so it is 100% reproducible!
    ep = json.loads((ROOT / "results/lansa_nulls/forward_lfp_route_a/evidence_packet_data.json").read_text(encoding="utf-8"))
    n0c = json.loads((ROOT / "results/lansa_nulls/node0c_factorial/summary.json").read_text(encoding="utf-8"))
    yd = json.loads((ROOT / "docs/laminar_motif/data/lansa_lfp_Y.json").read_text(encoding="utf-8"))

    depths = np.asarray(yd["axes"]["bin_center_rel_L4"], dtype=float)
    freqs = np.asarray(yd["axes"]["freq_hz"], dtype=float)
    f_mask = (freqs >= 4) & (freqs <= 100)
    f_sub = freqs[f_mask]

    emp_map = np.asarray(yd["Y"], dtype=float).mean(axis=2)[:, f_mask]
    emp_map = emp_map / np.maximum(emp_map.max(axis=0, keepdims=True), 1e-12)

    proxy_raw = np.asarray(ep["profiles"]["Stage2:Ref"]["Lminus_s015"]["mean_map_21x150"], dtype=float)[:, f_mask]
    proxy_map = proxy_raw / np.maximum(proxy_raw.max(axis=0, keepdims=True), 1e-12)

    lfp_raw = np.asarray(ep["profiles"]["Stage2:Ref"]["RouteA_canonical"]["mean_map_21x150"], dtype=float)[:, f_mask]
    lfp_map = lfp_raw / np.maximum(lfp_raw.max(axis=0, keepdims=True), 1e-12)

    rab_5d = np.asarray(n0c["primary_groups"]["Stage2:Ref"]["r_ab_mean_5d"], dtype=float)
    adm_rab = np.delete(rab_5d, 2, axis=0)
    if adm_rab.shape != (3, 3, 3, 4, 3):
        raise RuntimeError(f"Unexpected adm_rab shape {adm_rab.shape}")
    import lansa_node0c_factorial as n0c_mod
    eta324 = n0c_mod.compute_balanced_anova_5way(adm_rab)["main_eta2"]

    from matplotlib.patches import FancyBboxPatch
    fig = plt.figure(figsize=(7.4, 7.6))
    gs_top = fig.add_gridspec(1, 1, left=0.07, right=0.95, top=0.96, bottom=0.75)
    gs_map = fig.add_gridspec(1, 3, left=0.07, right=0.91, top=0.69, bottom=0.40, wspace=0.14)
    gs_bot = fig.add_gridspec(1, 2, left=0.07, right=0.96, top=0.30, bottom=0.07, wspace=0.36)

    axA = fig.add_subplot(gs_top[0, 0])
    axA.set_xlim(0, 12)
    axA.set_ylim(0, 4.8)
    axA.axis("off")
    axA.add_patch(FancyBboxPatch((0.2, 0.3), 5.3, 4.2, boxstyle="round,pad=0.1", facecolor="#fff3e0", edgecolor=v24.C_PROXY, lw=0.9))
    axA.text(2.85, 4.1, "Synaptic current proxy (point neurons)", fontsize=7.4, fontweight="bold", ha="center", color="#e65100")
    v24.draw_pyramidal(axA, 1.8, 1.3, 2.5, scale=0.8, color=v24.C_PROXY)
    axA.text(4.0, 2.3, "Local scalar:\n|I_AMPA| + |I_GABA|\n• No return currents\n• No distance decay\n• No electrode reference",
             fontsize=6.3, va="center", ha="center", color="#37474f")
    axA.add_patch(FancyBboxPatch((6.3, 0.3), 5.5, 4.2, boxstyle="round,pad=0.1", facecolor="#e3f2fd", edgecolor=v24.C_LFP, lw=0.9))
    axA.text(9.05, 4.1, "Conservation-closed forward LFP", fontsize=7.4, fontweight="bold", ha="center", color=v24.C_LFP)
    v24.draw_pyramidal(axA, 7.6, 1.0, 3.3, scale=0.85, color=v24.C_LFP)
    axA.text(7.6, 0.55, "Sink I_{m,s}", fontsize=5.8, ha="center", color=v24.C_LFP, fontweight="bold")
    axA.text(7.6, 3.55, "Return I_{m,d}", fontsize=5.8, ha="center", color=v24.C_LFP, fontweight="bold")
    axA.plot([8.7, 8.7], [0.8, 3.4], color="#37474f", lw=1.6)
    axA.text(10.35, 2.2, "I_{m,s} + I_{m,d} = 0\nφ(z_k) = Σ K·I_m − φ_ref\n• Volume conduction (1/r)\n• Electrode reference φ_ref",
             fontsize=6.2, va="center", ha="center", color="#263238")
    v24.panel_label(axA, "A", x=0.0, y=1.05)

    maps = [
        ("B", "Experimental macaque", emp_map, "Target SL motif"),
        ("C", "Synaptic current proxy", proxy_map, "r_αβ = 0.860, r_γ = 0.365"),
        ("D", "Forward LFP (closed)", lfp_map, "Direct r_αβ = 0.143 (replay −0.666)"),
    ]
    for ci, (let, title, mdata, sub) in enumerate(maps):
        ax = fig.add_subplot(gs_map[0, ci])
        im = ax.pcolormesh(f_sub, depths, mdata, shading="auto", cmap="viridis", vmin=0.0, vmax=1.0)
        ax.invert_yaxis()
        v24.add_layer_guides(ax, x_text=6.0, show_labels=(ci == 0))
        ax.set_title(f"{title}\n({sub})", fontsize=7.2)
        ax.set_xlabel("Frequency (Hz)")
        if ci == 0:
            ax.set_ylabel("Depth rel. L4 (mm)")
        else:
            ax.set_yticklabels([])
        v24.panel_label(ax, let, x=-0.10, y=1.08)
    cax = fig.add_axes([0.925, 0.40, 0.015, 0.29])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Rel. power", fontsize=7.0)

    axE = fig.add_subplot(gs_bot[0, 0])
    axE.plot(ep["proto"]["ab_profile"], depths, color=v24.C_EMP, lw=1.7, label="Experimental")
    axE.plot(ep["profiles"]["Stage2:Ref"]["Lminus_s015"]["ab_profile"]["mean"], depths, color=v24.C_PROXY, lw=1.5, ls="--", label="Synaptic proxy")
    axE.plot(ep["profiles"]["Stage2:Ref"]["RouteA_canonical"]["ab_profile"]["mean"], depths, color=v24.C_LFP, lw=1.6, label="Forward LFP")
    axE.invert_yaxis()
    axE.axhline(-0.20, color="#b0bec5", ls=":", lw=0.7)
    axE.axhline(0.15, color="#b0bec5", ls=":", lw=0.7)
    axE.set_xlabel("Normalized α/β power")
    axE.set_ylabel("Depth rel. L4 (mm)")
    axE.set_title("α/β depth profile divergence", pad=16)
    axE.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=5.8, handlelength=1.4, columnspacing=0.8)
    v24.panel_label(axE, "E", x=-0.18, y=1.14)

    axF = fig.add_subplot(gs_bot[0, 1])
    factors = ["Electrode ref. (R)", "Synaptic kinetics (K)", "Inhib. targeting (T)", "Axial coupling (G)", "Morphology (M)"]
    etas = [eta324["R_reference"], eta324["K_kinetics"], eta324["T_targeting"], eta324["G_axial"], eta324["M_morphology"]]
    y_f = np.arange(len(factors))
    colors = [v24.C_RED, v24.C_LFP, "#607d8b", "#90a4ae", "#b0bec5"]
    bars = axF.barh(y_f, etas, color=colors, height=0.6)
    axF.invert_yaxis()
    axF.set_yticks(y_f)
    axF.set_yticklabels(factors, fontsize=7.0)
    axF.set_xlabel("r_αβ profile-correlation variance (η², 324 dendritic)")
    axF.set_xlim(0, 0.85)
    axF.set_title("324-config factorial (1/324 bands; 0/324 + ord.)", fontsize=7.6)
    for b, v in zip(bars, etas):
        axF.text(v + 0.015, b.get_y() + b.get_height() / 2, f"{v:.4f}", va="center", fontsize=6.7)
    max_ref = n0c["central_falsifier"]["admissible_dendritic_324"]["max_r_ab_by_reference"]
    axF.text(
        0.34, 0.22,
        f"Max r_αβ by reference:\n• Unipolar ∞: {max_ref['unipolar_inf']:.3f}\n• 200 μm guide: {max_ref['ref_guide_tube_200um']:.3f}\n• 0 μm pia: {max_ref['ref_pia_0um']:.3f}",
        transform=axF.transAxes, fontsize=6.4,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#f5f5f5", edgecolor="#cfd8dc"),
    )
    v24.panel_label(axF, "F", x=-0.14, y=1.14)

    fig.savefig(MAIN_FIG_DIR / "fig3_measurement_models_and_lfp_divergence.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def regen_figS15() -> None:
    """Regenerate Fig S15 using Stage2:Ref and highlighting the single pia band-matching cell."""
    n0c = json.loads((ROOT / "results/lansa_nulls/node0c_factorial/summary.json").read_text(encoding="utf-8"))
    s2 = n0c["primary_groups"]["Stage2:Ref"]
    rab_5d = np.asarray(s2["r_ab_mean_5d"], dtype=float)
    rgm_5d = np.asarray(s2["r_gm_mean_5d"], dtype=float)

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4))
    fig.subplots_adjust(hspace=0.44, wspace=0.35, top=0.88)
    for ri, (rn, col) in enumerate([("Unipolar ∞", "#78909c"), ("200 μm guide", v25s.C_LFP), ("0 μm pia", v25s.C_RED)]):
        x_v = rab_5d[:, :, :, :, ri].ravel()
        y_v = rgm_5d[:, :, :, :, ri].ravel()
        axes[0, 0].scatter(x_v, y_v, s=10, color=col, alpha=0.65, label=rn)
    axes[0, 0].axvline(0.60, color="#111111", ls="--", lw=0.7)
    axes[0, 0].axhline(0.60, color="#111111", ls="--", lw=0.7)
    # Highlight the single pia band-matching cell (0.685, 0.605)
    ce_x = float(rab_5d[0, 0, 0, 2, 2])
    ce_y = float(rgm_5d[0, 0, 0, 2, 2])
    axes[0, 0].scatter([ce_x], [ce_y], s=55, facecolors="none", edgecolors="#111111", linewidths=1.2, zorder=5)
    axes[0, 0].annotate(
        f"1/324 bands (pia)\n({ce_x:.3f}, {ce_y:.3f})\nfails pert. order",
        xy=(ce_x, ce_y), xytext=(0.24, -0.32),
        fontsize=5.5, fontweight="bold", color="#111111",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#cfd8dc", alpha=0.9),
        arrowprops=dict(arrowstyle="->", lw=0.75, color="#111111"),
    )
    axes[0, 0].set_xlabel("r_αβ")
    axes[0, 0].set_ylabel("r_γ")
    axes[0, 0].set_title("All 432 configs (1/324 bands; 0/324 + ord.)", fontsize=7.6)
    axes[0, 0].legend(frameon=False, fontsize=5.5, loc="lower left")
    v25s.panel_lbl(axes[0, 0], "A")

    mat_432 = rab_5d.reshape(-1, 3)
    im_f = axes[0, 1].imshow(mat_432, aspect="auto", cmap="RdBu_r", vmin=-0.8, vmax=0.8)
    axes[0, 1].set_xticks([0, 1, 2])
    axes[0, 1].set_xticklabels(["Unipol.", "200 μm", "0 μm"])
    axes[0, 1].set_ylabel("144 (T×K×G×M) configs")
    axes[0, 1].set_title("432-cell r_αβ landscape")
    fig.colorbar(im_f, ax=axes[0, 1], fraction=0.046, pad=0.03)
    v25s.panel_lbl(axes[0, 1], "B")

    anv = s2["anova_r_ab"]
    items = [
        ("Ref (R)", anv["main_eta2"]["R_reference"], v25s.C_RED),
        ("Kinetics (K)", anv["main_eta2"]["K_kinetics"], v25s.C_LFP),
        ("T × R", anv["two_way_eta2"]["T_targetingxR_reference"], v25s.C_PROXY),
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
    v25s.panel_lbl(axes[1, 0], "C")

    max_ref = n0c["central_falsifier"]["admissible_dendritic_324"]["max_r_ab_by_reference"]
    axes[1, 1].bar([0, 1, 2], [max_ref["unipolar_inf"], max_ref["ref_guide_tube_200um"], max_ref["ref_pia_0um"]],
                   color=["#78909c", v25s.C_LFP, v25s.C_RED], width=0.5)
    axes[1, 1].axhline(0.60, color="#111111", ls="--", lw=0.7)
    axes[1, 1].set_xticks([0, 1, 2])
    axes[1, 1].set_xticklabels(["Unipolar ∞", "200 μm", "0 μm pia"])
    axes[1, 1].set_ylabel("Max dendritic r_αβ")
    axes[1, 1].set_title("324-cell dendritic ceiling by ref.")
    v25s.panel_lbl(axes[1, 1], "D")
    fig.suptitle("Supplementary Fig. S15 (Linear Cable Replay): Full 432-configuration factorial & interactions", fontsize=8.4, fontweight="bold")
    fig.savefig(SUPP_FIG_DIR / "figS15_full_432_factorial_and_interactions.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_figS27() -> None:
    """Create Fig S27: Band-matching pia counterexample SL maps, profiles, and perturbation failure."""
    d = json.loads((ROOT / "results/anatomy/lansa_v2_7_matched_gamma_sensitivity.json").read_text(encoding="utf-8"))
    yd = json.loads((ROOT / "docs/laminar_motif/data/lansa_lfp_Y.json").read_text(encoding="utf-8"))

    ce = d["counterexample_pia_band_matching"]
    depths = np.asarray(ce["depths_mm"], dtype=float)
    freqs = np.asarray(ce["freqs_hz"], dtype=float)
    f_mask = (freqs >= 4.0) & (freqs <= 150.0)
    f_sub = freqs[f_mask]

    emp_map = np.asarray(yd["Y"], dtype=float).mean(axis=2)[:, f_mask]
    emp_map = emp_map / np.maximum(emp_map.max(axis=0, keepdims=True), 1e-12)
    ce_map = np.asarray(ce["ref_mean_norm_map_21x150"], dtype=float)[:, f_mask]

    b_ab = (freqs >= 10.0) & (freqs <= 30.0)
    b_gm50 = (freqs >= 50.0) & (freqs <= 150.0)
    emp_full = np.asarray(yd["Y"], dtype=float).mean(axis=2)
    emp_full = emp_full / np.maximum(emp_full.max(axis=0, keepdims=True), 1e-12)
    emp_ab = emp_full[:, b_ab].mean(axis=1)
    emp_gm50 = emp_full[:, b_gm50].mean(axis=1)

    ce_ab = np.asarray(ce["ref_prof_ab"], dtype=float)
    ce_gm50 = np.asarray(ce["ref_prof_gm50"], dtype=float)
    a2_gm50 = np.asarray(ce["a2_prof_gm50"], dtype=float)

    f50_ce = d["factorial_324_dendritic_matched"]["50_150_Hz"]["counterexample_cell"]

    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.8))
    fig.subplots_adjust(hspace=0.42, wspace=0.34, top=0.88)

    # A: Empirical PROTO SL map
    axA = axes[0, 0]
    imA = axA.pcolormesh(f_sub, depths, emp_map, shading="auto", cmap="viridis", vmin=0.0, vmax=1.0)
    axA.invert_yaxis()
    v24.add_layer_guides(axA, x_text=10.0, show_labels=True)
    axA.set_title("Empirical macaque (PROTO)\nTarget SL motif", fontsize=7.4)
    axA.set_xlabel("Frequency (Hz)")
    axA.set_ylabel("Depth rel. L4 (mm)")
    v25s.panel_lbl(axA, "A")

    # B: Pia-referenced band-matching model SL map
    axB = axes[0, 1]
    imB = axB.pcolormesh(f_sub, depths, ce_map, shading="auto", cmap="viridis", vmin=0.0, vmax=1.0)
    axB.invert_yaxis()
    v24.add_layer_guides(axB, x_text=10.0, show_labels=False)
    axB.set_title(f"Pia band-matching config (0 μm)\n(r_αβ = {f50_ce['r_ab']:.3f}, r_γ = {f50_ce['r_gm']:.3f})", fontsize=7.4)
    axB.set_xlabel("Frequency (Hz)")
    axB.set_ylabel("Depth rel. L4 (mm)")
    cb = fig.colorbar(imB, ax=[axA, axB], fraction=0.022, pad=0.02)
    cb.set_label("Rel. power", fontsize=6.5)
    v25s.panel_lbl(axB, "B")

    # C: Baseline normalized depth profile overlay
    axC = axes[1, 0]
    axC.plot(emp_ab, depths, color="#111111", lw=1.5, label="Emp. α/β (10–30 Hz)")
    axC.plot(ce_ab, depths, color=v25s.C_LFP, lw=1.4, ls="--", label=f"Model α/β (r={f50_ce['r_ab']:.3f})")
    axC.plot(emp_gm50, depths, color="#546e7a", lw=1.4, label="Emp. γ (50–150 Hz)")
    axC.plot(ce_gm50, depths, color=v25s.C_RED, lw=1.4, ls="--", label=f"Model γ (r={f50_ce['r_gm']:.3f})")
    axC.invert_yaxis()
    axC.axhline(0.0, color="#b0bec5", ls=":", lw=0.7)
    axC.set_xlabel("Normalized band power")
    axC.set_ylabel("Depth rel. L4 (mm)")
    axC.set_title("Baseline profile match (pia 0 μm)", fontsize=7.4)
    axC.legend(frameon=True, facecolor="white", edgecolor="#e0e0e0", framealpha=0.88, fontsize=5.1, loc="lower left")
    v25s.panel_lbl(axC, "C")

    # D: Perturbation response failure (A2 mid-gamma drop) + 6-check audit box
    axD = axes[1, 1]
    axD.plot(ce_gm50, depths, color=v25s.C_LFP, lw=1.5, label=f"Baseline mid-γ = {f50_ce['s2_ref_mid']:.3f}")
    axD.plot(a2_gm50, depths, color=v25s.C_RED, lw=1.5, ls="-.", label=f"Kinetic pert. mid-γ = {f50_ce['s2_a2_mid']:.3f}")
    axD.axhspan(-0.20, 0.0, color="#ffe0b2", alpha=0.35, label="Mid-layer eval band")
    axD.invert_yaxis()
    axD.set_xlabel("Normalized γ power (50–150 Hz)")
    axD.set_ylabel("Depth rel. L4 (mm)")
    axD.set_title("Perturbation failure: mid-γ drops (−0.335)", fontsize=7.4)
    axD.legend(frameon=False, fontsize=5.3, loc="lower right")
    axD.text(
        0.04, 0.62,
        "Ordering checks (5/6 pass):\n• Inv1–3 & multi-area: PASS\n• Kinetic pert. (mid-γ ↑): FAIL",
        transform=axD.transAxes, fontsize=5.5,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#ffebee", edgecolor=v25s.C_RED, lw=0.7),
    )
    v25s.panel_lbl(axD, "D")

    fig.suptitle("Supplementary Fig. S27: Baseline band-matching pia counterexample fails kinetic perturbation", fontsize=8.3, fontweight="bold")
    fig.savefig(SUPP_FIG_DIR / "figS27_band_matching_counterexample.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    regen_fig3()
    regen_figS15()
    make_figS27()
    print("V27_FIGURES_OK")


if __name__ == "__main__":
    main()
