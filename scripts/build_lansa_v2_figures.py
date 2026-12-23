#!/usr/bin/env python3
"""Build publication-grade figures for paper/_archive/jomission_lansa_v2/ from hashed JSON receipts."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import lansa_cl1_figures as cl1f  # noqa: E402
import lansa_node0_replay as n0r  # noqa: E402

FIG_DIR = ROOT / "paper" / "_archive" / "jomission_lansa_v2" / "figures"


def _load(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def build_fig_forward_lfp_closure() -> Path:
    ra = _load("results/lansa_nulls/forward_lfp_route_a/summary.json")
    n0 = _load("results/lansa_nulls/node0_replay/summary.json")
    n0c = _load("results/lansa_nulls/node0c_factorial/summary.json")
    pve = _load("results/pve_kin_1b/stage2_summary.json")

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.8), constrained_layout=True)

    # Panel A: Stage2:Ref r_ab and r_gm across forward-LFP hierarchy + Node 0c max admissible
    labels = [
        "RWS (L-)\nStage2:Ref",
        "Route A\n3-comp",
        "Node 0\nHagen Inf",
        "Node 0c\nMax gt200",
        "Node 0c\nMax Pia",
    ]
    r_ab = [
        float(pve["arms"]["Ref"]["tier3_Lminus_s015"]["mean_r_ab_150"]),
        float(ra["groups"]["Stage2:Ref"]["configs"]["canonical"]["mean_r_ab"]),
        float(n0["primary_groups"]["Stage2:Ref"]["kernels"]["primary"]["r_ab"]["mean"]),
        float(n0c["central_falsifier"]["admissible_dendritic_324"]["max_r_ab_by_reference"]["ref_guide_tube_200um"]),
        float(n0c["central_falsifier"]["admissible_dendritic_324"]["max_r_ab_by_reference"]["ref_pia_0um"]),
    ]
    r_gm = [
        float(pve["arms"]["Ref"]["tier3_Lminus_s015"]["mean_r_gm_150"]),
        float(ra["groups"]["Stage2:Ref"]["configs"]["canonical"]["mean_r_gm"]),
        float(n0["primary_groups"]["Stage2:Ref"]["kernels"]["primary"]["r_gm"]["mean"]),
        float(np.mean(np.asarray(n0c["primary_groups"]["Stage2:Ref"]["r_gm_mean_5d"])[..., 1])),
        float(n0c["central_falsifier"]["admissible_dendritic_324"]["best_cell"]["r_gm"]),
    ]
    x = np.arange(len(labels))
    w = 0.36
    axes[0].bar(x - w / 2, r_ab, width=w, color="#1565c0", label="alpha-beta r_ab (10-30 Hz)")
    axes[0].bar(x + w / 2, r_gm, width=w, color="#6a1b9a", label="gamma r_gm (50-150 Hz)")
    axes[0].axhline(0.60, color="#c62828", ls="--", lw=1.0, label="Motif threshold (0.60)")
    axes[0].axhline(0.0, color="#444444", lw=0.7)
    axes[0].set_ylim(-0.85, 1.05)
    axes[0].set_xticks(x, labels, fontsize=8.0)
    axes[0].set_ylabel("Depth Profile Correlation (r)")
    axes[0].set_title("A: Forward-LFP Collapse & Passive Closure (0/324 Joint)", fontsize=9.2, fontweight="bold")
    axes[0].legend(fontsize=7.3, frameon=True, loc="lower left")
    axes[0].grid(alpha=0.25, axis="y")

    # Panel B: Node 0c 5-way ANOVA main-effect eta^2
    eta_ab = n0c["primary_groups"]["Stage2:Ref"]["anova_r_ab"]["main_eta2"]
    eta_gm = n0c["primary_groups"]["Stage2:Ref"]["anova_r_gm"]["main_eta2"]
    factors = ["R_reference", "T_targeting", "K_kinetics", "M_morphology", "G_axial"]
    f_lbls = ["Reference (R)", "Targeting (T)", "Kinetics (K)", "Morphology (M)", "Axial (G)"]
    y = np.arange(len(factors))
    h = 0.36
    axes[1].barh(y - h / 2, [100.0 * eta_ab[f] for f in factors], height=h, color="#1565c0", label="r_ab variance (%)")
    axes[1].barh(y + h / 2, [100.0 * eta_gm[f] for f in factors], height=h, color="#6a1b9a", label="r_gm variance (%)")
    axes[1].set_yticks(y, f_lbls, fontsize=8.2)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Main-Effect Variance Explained (% eta^2)")
    axes[1].set_xlim(0.0, 78.0)
    axes[1].set_title("B: Node 0c 432-Cell Factorial Variance Decomposition", fontsize=9.2, fontweight="bold")
    axes[1].legend(fontsize=7.6, frameon=True, loc="lower right")
    axes[1].grid(alpha=0.25, axis="x")

    fig.canvas.draw()
    ov = cl1f.check_text_overlaps(fig)
    if ov:
        raise RuntimeError(f"fig_v2_forward_lfp_closure overlap: {ov}")
    out_p = FIG_DIR / "fig_v2_forward_lfp_closure.png"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_p, dpi=220)
    plt.close(fig)
    return out_p


def build_fig_cl1_t3_and_residuals() -> Path:
    s1 = _load("results/lansa_nulls/cl1_tier3_stage1/stage1_summary.json")
    s2a = _load("results/lansa_nulls/cl1_tier3_stage2a/stage2a_summary.json")
    s2b = _load("results/lansa_nulls/cl1_tier3_stage2b/stage2b_summary.json")
    res = _load("results/lansa_nulls/cl1_tier3_stage2b_residuals/stage2b_residuals_summary.json")

    fig, axes = plt.subplots(2, 2, figsize=(13.4, 9.0), constrained_layout=True)

    # Panel A: Stage 1 + Stage 2A |G_{M->S}|_gm (50-100 Hz)
    co2a = s2a["co_reported"]
    axes[0, 0].plot(
        [0, 1],
        [co2a["abs_G_MS_gm"]["A0_B0_C0"]["mean"], co2a["abs_G_MS_gm"]["A0_B0_C1"]["mean"]],
        "o--", color="#757575", label="Dendritic FF (A0)",
    )
    axes[0, 0].plot(
        [0, 1],
        [co2a["abs_G_MS_gm"]["A1_B0_C0"]["mean"], co2a["abs_G_MS_gm"]["A1_B0_C1"]["mean"]],
        "o-", color="#2e7d32", lw=2.0, label="Somatic FF (A1, 4.98x at C0)",
    )
    axes[0, 0].set_xticks([0, 1], ["Baseline SST (C0)", "Elevated SST (C1, +700 pA)"])
    axes[0, 0].set_xlim(-0.3, 1.3)
    axes[0, 0].set_ylim(0.0, 0.38)
    axes[0, 0].set_ylabel("FF Gamma Gain |G_{M->S}| (Hz/pA)")
    axes[0, 0].set_title(
        f"A: Stages 1 & 2A FF Gain & Capacitive Buffering\n(Stage 1 p_holm={s1['outcome']['primary_holm']['Delta_G_FF_gm']['p_holm']:.4f}; 2A p_holm={s2a['outcome']['primary_holm']['I_log_G_FF']['p_holm']:.2f})",
        fontsize=8.6, fontweight="bold",
    )
    axes[0, 0].legend(fontsize=7.6, frameon=True, loc="center right")
    axes[0, 0].grid(alpha=0.25)

    # Panel B: Stage 2B |G_{S->M}|_ab (10-30 Hz)
    co2b = s2b["co_reported"]
    axes[0, 1].plot(
        [0, 1],
        [co2b["abs_G_SM_ab"]["A0_Bsoma_C0"]["mean"], co2b["abs_G_SM_ab"]["A0_B0_C0"]["mean"]],
        "s--", color="#757575", label="Dendritic FF (A0)",
    )
    axes[0, 1].plot(
        [0, 1],
        [co2b["abs_G_SM_ab"]["A1_Bsoma_C0"]["mean"], co2b["abs_G_SM_ab"]["A1_B0_C0"]["mean"]],
        "s-", color="#ef6c00", lw=2.0, label="Somatic FF (A1)",
    )
    axes[0, 1].set_xticks([0, 1], ["Somatic FB (B_soma)", "Dendritic FB (B_dend)"])
    axes[0, 1].set_xlim(-0.3, 1.3)
    axes[0, 1].set_ylim(0.0, 0.38)
    axes[0, 1].set_ylabel("FB Alpha-Beta Gain |G_{S->M}| (Hz/pA)")
    axes[0, 1].set_title(
        f"B: Stage 2B Dendritic FB Attenuation\n(Delta_G_FB={s2b['outcome']['primary_holm']['Delta_G_FB_ab']['mean']:+.3f} Hz/pA, p_holm={s2b['outcome']['primary_holm']['Delta_G_FB_ab']['p_holm']:.4f})",
        fontsize=8.6, fontweight="bold",
    )
    axes[0, 1].legend(fontsize=7.6, frameon=True, loc="upper right")
    axes[0, 1].grid(alpha=0.25)

    # Panel C: Stage 2B Residual Dissection Part A (M_E axial current projection)
    pa = res["part_a_m_layer_dipole_decomposition"]["by_arm"]
    ckeys = ("AMPA_soma", "AMPA_dend", "GABA_PV_soma", "GABA_SST_dend", "active_residual")
    clbls = ["AMPA_s", "AMPA_d", "PV_s", "SST_d", "Active"]
    xc = np.arange(len(ckeys))
    w = 0.20
    cols = ["#1565c0", "#90caf9", "#e65100", "#ffcc80"]
    for idx_a, (arm, lbl) in enumerate((("A0_Bsoma_C0", "A0_Bsoma"), ("A0_B0_C0", "A0_Bdend"), ("A1_Bsoma_C0", "A1_Bsoma"), ("A1_B0_C0", "A1_Bdend"))):
        axes[1, 0].bar(xc + (idx_a - 1.5) * w, [pa[arm]["proj_pA_per_Hz"][k]["mean"] / 1e3 for k in ckeys], width=w, color=cols[idx_a], label=lbl)
    axes[1, 0].axhline(0.0, color="#444444", lw=0.8)
    axes[1, 0].set_xticks(xc, clbls, fontsize=8.0)
    axes[1, 0].set_ylabel("Projection onto T_obs (nA/Hz)")
    axes[1, 0].set_title("C: M_E Axial Dipole Channel Decomposition (10-30 Hz)", fontsize=8.6, fontweight="bold")
    axes[1, 0].legend(fontsize=7.4, frameon=True, loc="lower left")
    axes[1, 0].grid(alpha=0.25, axis="y")

    # Panel D: Stage 2B Residual Dissection Part B (12-ch gt200 laminar profiles)
    b_ab = (np.arange(1, 151) >= 10.0) & (np.arange(1, 151) <= 30.0)
    tgt_ab = n0r.sc.PROTO[:, b_ab].mean(axis=1)
    depths = n0r.mf.CHANNELS.astype(np.float64)
    pb_a0 = res["part_b_lfp_12ch_ab_decomposition"]["ref_guide_tube_200um"]["A0_B0_C0"]
    prof = pb_a0["mean_profiles"]
    def _nrm(v):
        a = np.asarray(v, dtype=np.float64)
        return a / max(float(np.max(a)), 1e-30)
    axes[1, 1].plot(depths, _nrm(tgt_ab), "k-", lw=2.2, label="Empirical PROTO_ab")
    axes[1, 1].plot(depths, _nrm(prof["p_full"]), "o-", color="#c62828", ms=3.2, lw=1.5, label=f"Full (r={pb_a0['r_full']['mean']:.2f})")
    axes[1, 1].plot(depths, _nrm(prof["p_S"]), "--", color="#1565c0", lw=1.3, label=f"S only (r={pb_a0['r_S_mean']:.2f})")
    axes[1, 1].plot(depths, _nrm(prof["p_D"]), "--", color="#ef6c00", lw=1.3, label=f"D only (r={pb_a0['r_D_mean']:.2f})")
    axes[1, 1].set_ylim(-0.05, 1.28)
    axes[1, 1].set_xlabel("Cortical Depth Rel. Mid-L4 (mm)")
    axes[1, 1].set_ylabel("Normalized 10-30 Hz Power")
    axes[1, 1].set_title("D: 12-ch gt200 Alpha-Beta Profiles (max r_ab <= +0.22)", fontsize=8.6, fontweight="bold")
    axes[1, 1].legend(fontsize=7.3, frameon=True, loc="upper left", ncol=2)
    axes[1, 1].grid(alpha=0.25)

    fig.canvas.draw()
    ov = cl1f.check_text_overlaps(fig)
    if ov:
        raise RuntimeError(f"fig_v2_cl1_t3_communication_and_residuals overlap: {ov}")
    out_p = FIG_DIR / "fig_v2_cl1_t3_communication_and_residuals.png"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_p, dpi=220)
    plt.close(fig)
    return out_p


if __name__ == "__main__":
    p1 = build_fig_forward_lfp_closure()
    p2 = build_fig_cl1_t3_and_residuals()
    print(json.dumps({"fig1": str(p1), "fig2": str(p2)}, indent=1))
