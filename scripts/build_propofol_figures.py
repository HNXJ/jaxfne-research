#!/usr/bin/env python3
"""Build 4 publication-quality figures for SCI-PROPOFOL-MULTISCALE (Stage 7)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
RES_DIR = REPO_ROOT / "results" / "propofol"
FIG_DIR = RES_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def fig1_component_and_pe() -> None:
    d = json.loads((RES_DIR / "propofol_stage1_component_qual_v1.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4), dpi=160)

    # Panel A: PK mass conservation audit (log scale)
    ax = axes[0]
    p1a = d["part_1a_pkpd_audit"]
    labels = ["Exact\nmass-conserving", "Legacy prototype\n(missing V_i/V_j)"]
    vals = [
        max(p1a["exact_mass_conserving"]["max_mass_balance_rel_err"], 1e-16),
        max(p1a["legacy_prototype_bug"]["max_mass_balance_rel_err"], 1e-16),
    ]
    bars = ax.bar(labels, vals, color=["#2a7b6f", "#c04b3d"], width=0.55)
    ax.set_yscale("log")
    ax.set_ylabel("Max relative mass-balance error")
    ax.set_title("A. 3-Compartment PK Mass Conservation Audit")
    ax.set_ylim(1e-17, 1e2)
    ax.grid(axis="y", alpha=0.3)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.8, f"{v:.1e}", ha="center", va="bottom", fontsize=9)

    # Panel B: Liang (2015) PE dissection across controls
    ax = axes[1]
    p1c = d["part_1c_liang_pe_dissection"]
    tgt = d["published_liang_pe_target"]
    x_pos = np.array([0, 1, 2])
    x_lbl = ["Awake", "LOC", "Recovery"]
    ax.plot(x_pos, [tgt["awake"], tgt["loc"], tgt["recovery"]], "k--o", lw=2.0, label="Liang 2015 target")
    c1 = p1c["C1_literal_adiabatic_raw_m6_tau1"]["pe"]
    ax.plot(x_pos, [c1["awake"], c1["loc"], c1["recovery"]], "-s", color="#c04b3d", label="C1: Adiabatic raw (m=6, τ=1)")
    c2 = p1c["C2_adiabatic_bandpass_0p5_30"]["pe"]
    ax.plot(x_pos, [c2["awake"], c2["loc"], c2["recovery"]], "-^", color="#d9822b", label="C2: Adiabatic BP 0.5–30 Hz")
    c4 = p1c["C4_nonadiabatic_2nd_order_psp"]["pe_raw"]
    ax.plot(x_pos, [c4["awake"], c4["loc"], c4["recovery"]], "-D", color="#2a7b6f", label="C4: 2nd-order synaptic PSP")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_lbl)
    ax.set_ylabel("Normalized permutation entropy (m=6)")
    ax.set_title("B. Liang (2015) Permutation-Entropy Dissection")
    ax.set_ylim(0.55, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower left")

    fig.tight_layout(pad=1.6)
    fig.savefig(FIG_DIR / "fig1_component_qual_and_pe_dissection.png", dpi=160)
    plt.close(fig)


def fig2_calibration_and_nhp2() -> None:
    d = json.loads((RES_DIR / "propofol_stage3_multiscale_calibration_v1.json").read_text())
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2), dpi=160)

    # Panel A: NHP1 calibrated vs NHP2 held-out firing rates
    ax = axes[0]
    cats = ["NHP1 Aw", "NHP1 LOC", "NHP2 Aw\n(held-out)", "NHP2 LOC\n(held-out)"]
    s1 = d["nhp1_calibrated_summary"]
    s2 = d["nhp2_heldout_summary"]
    m_vals = [s1["awake_rate_hz"]["mean"], s1["loc_rate_hz"]["mean"], s2["awake_rate_hz"]["mean"], s2["loc_rate_hz"]["mean"]]
    sd_vals = [s1["awake_rate_hz"]["sd"], s1["loc_rate_hz"]["sd"], s2["awake_rate_hz"]["sd"], s2["loc_rate_hz"]["sd"]]
    ax.bar(cats, m_vals, yerr=sd_vals, capsize=4, color=["#3465a4", "#204a87", "#5c9e8f", "#2a7b6f"])
    ax.axhline(7.0, color="gray", ls="--", lw=1.0, label="Xiong awake (~7 Hz)")
    ax.axhline(1.0, color="black", ls=":", lw=1.2, label="Xiong LOC (~1 Hz)")
    ax.set_ylabel("Cortical firing rate (Hz)")
    ax.set_title("A. NHP1 Fit & Held-Out NHP2 Rates")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    # Panel B: 1D profile loss on EC50 & nmm_lambda_max_add
    ax = axes[1]
    for k, col in (("ec50_ug_ml", "#2a7b6f"), ("nmm_lambda_max_add", "#c04b3d"), ("tau_slow_gain", "#3465a4")):
        pr = d["profile_losses"][k]
        g = np.asarray(pr["grid"])
        g_norm = (g - g.min()) / max(g.max() - g.min(), 1e-9)
        ax.plot(g_norm, pr["loss"], "-o", color=col, lw=1.8, markersize=4, label=k)
    ax.set_xlabel("Normalized parameter range [0, 1]")
    ax.set_ylabel("NHP1 objective loss")
    ax.set_title("B. 1D Profile-Loss Curves")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # Panel C: Ablation tau_ratio comparison on NHP2 held-out
    ax = axes[2]
    ab = d["ablation_comparison"]
    anames = list(ab.keys())
    short = [a.replace("_bidirectional", "\nbidir").replace("_unidirectional", "\nunidir").replace("_matched_dc", "\nDC").replace("_nmm_only", "\nNMM").replace("_static_coupling", "\nstatic") for a in anames]
    tr_v = [ab[a]["nhp2_heldout"]["tau_ratio"]["mean"] for a in anames]
    tr_sd = [ab[a]["nhp2_heldout"]["tau_ratio"]["sd"] for a in anames]
    ax.bar(short, tr_v, yerr=tr_sd, capsize=3, color="#3b6e8c")
    ax.axhline(2.0, color="black", ls="--", lw=1.2, label="Eisen target (~2.0x)")
    ax.set_ylabel("VAR(1) timescale ratio (LOC / awake)")
    ax.set_title("C. Ablation Comparison (NHP2 Held-Out)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout(pad=1.6)
    fig.savefig(FIG_DIR / "fig2_calibration_and_nhp2_heldout.png", dpi=160)
    plt.close(fig)


def fig3_mechanistic_discrimination() -> None:
    d = json.loads((RES_DIR / "propofol_stage4_mechanistic_discrimination_v1.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.3), dpi=160)

    # Panel A: Linearized Jacobian dominant timescale across C_e
    ax = axes[0]
    for label, col, ls in (("full_model", "#2a7b6f", "-o"), ("no_cort_gabaa", "#c04b3d", "--s"), ("with_reg_hetero", "#3465a4", ":^")):
        rows = d["part_4a_linearized_jacobian"][label]
        ax.plot([r["ce_ug_ml"] for r in rows], [r["tau_dom_ms"] for r in rows], ls, color=col, lw=1.8, label=label)
    ax.set_xlabel("Effect-site concentration $C_e$ ($\\mu$g/mL)")
    ax.set_ylabel("Dominant linearized $\\tau$ (ms)")
    ax.set_title("A. Linearized Stability Timescale vs $C_e$")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # Panel B: Necessity deltas (ablation minus full)
    ax = axes[1]
    nec = d["part_4b_necessity_matrix"]
    names = list(nec.keys())
    y = np.arange(len(names))
    d_tau = [nec[k]["delta_tau_ratio"] for k in names]
    d_rate = [nec[k]["delta_rate_drop_hz"] for k in names]
    h = 0.36
    ax.barh(y - h / 2, d_tau, height=h, color="#2a7b6f", label="$\\Delta$ tau ratio")
    ax.barh(y + h / 2, d_rate, height=h, color="#d9822b", label="$\\Delta$ rate drop (Hz)")
    ax.axvline(0.0, color="black", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8)
    ax.set_xlabel("Change relative to full model")
    ax.set_title("B. Single-Mechanism Ablation Impact")
    ax.legend(fontsize=8)
    ax.grid(axis="x", alpha=0.3)

    fig.tight_layout(pad=1.6)
    fig.savefig(FIG_DIR / "fig3_mechanistic_discrimination_7mech.png", dpi=160)
    plt.close(fig)


def fig4_dosing_predictions() -> None:
    d = json.loads((RES_DIR / "propofol_stage5_dosing_predictions_v1.json").read_text())
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.2), dpi=160)
    protos = d["protocols"]
    for ax, (pname, pd) in zip(axes.ravel(), protos.items()):
        t = np.asarray(pd["t_min"])
        med = np.asarray(pd["rate_hz_median"])
        q10 = np.asarray(pd["rate_hz_q10"])
        q90 = np.asarray(pd["rate_hz_q90"])
        ax.fill_between(t, q10, q90, color="#2a7b6f", alpha=0.22, label="q10–q90")
        ax.plot(t, med, color="#2a7b6f", lw=2.0, label="median rate")
        ax.axhline(2.5, color="#c04b3d", ls=":", lw=1.0, label="LOC thr (2.5 Hz)")
        ax.set_title(pname.replace("_", " "), fontsize=9.5)
        ax.set_xlabel("Time (min)", fontsize=8)
        ax.set_ylabel("Mean cortical rate (Hz)", fontsize=8)
        ax.set_ylim(0.0, 9.0)
        ax.grid(alpha=0.3)
        if pname == "P1_single_bolus":
            ax.legend(fontsize=7, loc="lower right")

    fig.suptitle("Exploratory Macaque-Model IV Protocol Predictions (Propagated PK/PD Uncertainty; NOT Clinical Dosing)", fontsize=10.5, y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.96], pad=1.4)
    fig.savefig(FIG_DIR / "fig4_dosing_predictions_uncertainty.png", dpi=160)
    plt.close(fig)


def main() -> None:
    fig1_component_and_pe()
    fig2_calibration_and_nhp2()
    fig3_mechanistic_discrimination()
    fig4_dosing_predictions()
    print(f"WROTE 4 figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
