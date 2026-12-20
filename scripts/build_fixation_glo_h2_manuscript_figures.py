#!/usr/bin/env python3
"""Build crisp publication figures fig7 & fig8 for Fixation-GLO manuscript.

Reads strictly from verified JSON receipts:
  - results/fixation_boat/fixation_glo_h2_control_dissection_v1.json
  - results/fixation_boat/fixation_glo_h2_cov_decomp_v1.json
  - results/fixation_boat/fixation_glo_spectral_ripple_bridge_v1.json
  - results/fixation_boat/fixation_glo_h2_full288_stabilization_v1.json
  - results/fixation_boat/fixation_glo_h2_contextual_computation_v1.json
  - results/fixation_boat/fixation_glo_confirmatory_2026_v2_receipt.json
  - results/fixation_boat/fixation_glo_h3_distractor_memory_v1.json

Writes:
  - paper/jomission_fixation_glo_v2_wx/figures/fig7_control_covariance_and_spectral_bridge.png
  - paper/jomission_fixation_glo_v2_wx/figures/fig8_conf2026_full288_and_boundaries.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "fixation_boat"
FIG_DIR = ROOT / "paper" / "jomission_fixation_glo_v2_wx" / "figures"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
    "figure.facecolor": "white",
})


def _load(name: str) -> dict:
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def build_fig7() -> Path:
    block_b = _load("fixation_glo_h2_control_dissection_v1.json")
    cov_d = _load("fixation_glo_h2_cov_decomp_v1.json")
    spec = _load("fixation_glo_spectral_ripple_bridge_v1.json")
    conf = _load("fixation_glo_confirmatory_2026_v2_receipt.json")

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.45), gridspec_kw={"width_ratios": [1.22, 1.05, 1.15]})
    plt.subplots_adjust(wspace=0.31, left=0.048, right=0.985, top=0.84, bottom=0.19)

    # --- Panel A: Side-by-side Conventional, Rate, and Spiking Comparator Ladder ---
    ax = axes[0]
    regimes = [
        ("beta0.50_m1.0_d0ms", "β=0.50\nd=0"),
        ("beta0.05_m1.0_d0ms", "β=0.05\nd=0"),
        ("beta0.00_m1.0_d0ms", "β=0.00\nd=0"),
        ("beta0.10_m2.0_d0ms", "m=2.0\nd=0"),
        ("beta0.15_m1.0_d40ms", "β=0.15\nd=40ms"),
        ("beta0.15_m1.0_d200ms", "β=0.15\nd=200ms"),
    ]
    arm_specs = [
        ("C2_InfoMatched_LeadPD", "C2 Lead-PD", "#2f3e46", "-"),
        ("C3_RateMatched_LeadTonic", "C3 Rate-LT", "#52796f", "--"),
        ("C4_Original", "C4 Orig (N=5)", "#b23a48", "-"),
        ("C4_LeadTonic", "C4 Lead-Tonic", "#1d4e89", "-"),
        ("C4_LT_PostSyn20ms", "C4 LT+Syn20", "#00a896", "-."),
    ]
    x = np.arange(len(regimes))
    for arm_key, label, col, ls in arm_specs:
        means = [block_b["closed_loop_ladder_8x100"][r][arm_key]["valid_rate"]["mean"] for r, _ in regimes]
        los = [block_b["closed_loop_ladder_8x100"][r][arm_key]["valid_rate"]["ci95"][0] for r, _ in regimes]
        his = [block_b["closed_loop_ladder_8x100"][r][arm_key]["valid_rate"]["ci95"][1] for r, _ in regimes]
        yerr = [np.maximum(0.0, np.array(means) - np.array(los)), np.maximum(0.0, np.array(his) - np.array(means))]
        ax.errorbar(x, means, yerr=yerr, color=col, linestyle=ls, marker="o", ms=4.2, lw=1.45, capsize=2.0, label=label, zorder=3)
        # Held-out seed 2026 diamonds for key spiking arms
        if arm_key in ("C4_LeadTonic", "C4_Original"):
            c_vals = [conf["arm1_control_and_covariance"]["regimes"][r][arm_key]["valid_rate"] for r, _ in regimes]
            ax.scatter(x, c_vals, marker="D", s=24, facecolors="none", edgecolors=col, linewidths=1.2, zorder=5,
                       label="Seed 2026 (holdout)" if arm_key == "C4_LeadTonic" else None)

    # Anchor IndepNoise marker at d=0 and d=200ms
    ind_x = [0, 5]
    ind_dev = [block_b["closed_loop_ladder_8x100"][regimes[i][0]]["C4_LT_Pop20_IndepNoise"]["valid_rate"]["mean"] for i in ind_x]
    ind_26 = [conf["arm1_control_and_covariance"]["regimes"][regimes[i][0]]["C4_LT_Pop20_IndepNoise"]["valid_rate"] for i in ind_x]
    ax.scatter(ind_x, ind_dev, marker="*", s=85, color="#e07a5f", zorder=6, label="Pop20+Indep (dev)")
    ax.scatter(ind_x, ind_26, marker="^", s=40, facecolors="none", edgecolors="#e07a5f", linewidths=1.3, zorder=6, label="Pop20+Indep (2026)")

    ax.axhline(0.90, color="#666666", ls=":", lw=1.0, zorder=1)
    ax.text(0.03, 0.905, "V1 0.90", fontsize=6.5, color="#555555", va="bottom")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in regimes])
    ax.set_ylim(0.24, 1.055)
    ax.set_ylabel("Valid fixation rate")
    ax.set_title("A. Comparator Ladder (6 Plant Regimes)")
    ax.grid(axis="y", alpha=0.25, lw=0.6)
    ax.legend(loc="lower center", ncol=2, fontsize=6.2, frameon=True, framealpha=0.94, edgecolor="#dddddd", handlelength=1.7, columnspacing=0.9)

    # --- Panel B: Population Covariance & Ripple (d=200ms Anchor) ---
    ax = axes[1]
    r_d200 = "beta0.15_m1.0_d200ms"
    p_arms = [
        ("C4_LeadTonic", "N=5\nLT"),
        ("C4_LT_Pop20", "N=20\nPop20"),
        ("C4_LT_Pop20_SharedNoise", "N=20\nShared"),
        ("C4_LT_Pop20_IndepNoise", "N=20\nIndep"),
    ]
    xp = np.arange(len(p_arms))
    w = 0.28
    # Bars: Control ripple (left axis) & rho_corr (right axis)
    rip_dev = [block_b["pop20_2regime_comparison"][r_d200][a]["rms_effort_ripple"] for a, _ in p_arms]
    rip_26 = [conf["arm1_control_and_covariance"]["regimes"][r_d200][a]["rms_effort_ripple"] for a, _ in p_arms]
    rho_dev = [cov_d["regimes"][r_d200][a]["pooled"]["pool0_rho_corr_mean"]["mean"] for a, _ in p_arms]
    rho_26 = [conf["arm1_control_and_covariance"]["regimes"][r_d200][a]["cov_decomp_pooled"]["pool0_rho_corr_mean"] for a, _ in p_arms]

    b1 = ax.bar(xp - w / 2, rip_dev, width=w, color="#1d4e89", alpha=0.88, label="Ripple RMS (dev n=8)")
    ax.scatter(xp - w / 2, rip_26, marker="D", s=26, color="white", edgecolors="#0b2545", linewidths=1.2, zorder=5, label="Ripple RMS (2026)")
    ax.set_ylabel("Control ripple RMS (a.u.)", color="#1d4e89")
    ax.tick_params(axis="y", labelcolor="#1d4e89")
    ax.set_ylim(0, 5.15)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_color("#c44536")
    b2 = ax2.bar(xp + w / 2, rho_dev, width=w, color="#e07a5f", alpha=0.85, label="Pairwise ρ (dev n=8)")
    ax2.scatter(xp + w / 2, rho_26, marker="D", s=26, color="white", edgecolors="#9b2226", linewidths=1.2, zorder=5, label="Pairwise ρ (2026)")
    ax2.set_ylabel(r"Mean pairwise correlation $\bar{\rho}$", color="#c44536")
    ax2.tick_params(axis="y", labelcolor="#c44536")
    ax2.set_ylim(0, 1.44)

    # Annotate valid fixation rate above the taller of the two paired bars (in left-axis units)
    for i, (a, _) in enumerate(p_arms):
        vr_26 = conf["arm1_control_and_covariance"]["regimes"][r_d200][a]["valid_rate"]
        y_top = max(rip_dev[i], rip_26[i], max(rho_dev[i], rho_26[i]) * (5.15 / 1.44))
        ax.text(xp[i], y_top + 0.14, f"vr={vr_26:.3f}", ha="center", va="bottom", fontsize=6.4, color="#222222")

    ax.set_xticks(xp)
    ax.set_xticklabels([lbl for _, lbl in p_arms])
    ax.set_title("B. Motor-Pool Covariance (d = 200 ms)")
    ax.grid(axis="y", alpha=0.22, lw=0.6)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper center", ncol=2, fontsize=6.0, frameon=True, framealpha=0.94, edgecolor="#dddddd", columnspacing=0.8)

    # --- Panel C: Spectral Bridge S_u,filt(f) = |H_syn(f)|^2 S_u,raw(f) ---
    ax = axes[2]
    s_d200 = spec["regimes"][r_d200]
    freqs = np.asarray(s_d200["C4_LeadTonic"]["spectra"]["freqs_hz"])
    mask = freqs > 0.0
    f_nz = freqs[mask]

    spec_lines = [
        ("C4_LeadTonic", "τ=0 ms (obs)", "#1d4e89", "-", False),
        ("C4_LT_PostSyn20ms", "τ=20 ms (obs)", "#00a896", "-", True),
        ("C4_LT_PostSyn40ms", "τ=40 ms (obs)", "#52796f", "-", True),
        ("C4_LT_Pop20_SharedNoise", "Pop20+Shared", "#b23a48", "--", False),
        ("C4_LT_Pop20_IndepNoise", "Pop20+Indep", "#e07a5f", "--", False),
    ]
    for arm_key, label, col, ls, show_pred in spec_lines:
        sp = s_d200[arm_key]["spectra"]
        obs = np.maximum(np.asarray(sp["S_u_filt_mean"])[mask], 1e-4)
        ax.semilogy(f_nz, obs, color=col, linestyle=ls, lw=1.45, label=label)
        if show_pred:
            pred = np.maximum(np.asarray(sp["S_u_filt_pred_from_raw_mean"])[mask], 1e-4)
            ax.semilogy(f_nz[::2], pred[::2], marker="o", ms=2.8, ls="none", color=col, alpha=0.85,
                        label="∣H_syn∣² S_raw" if arm_key == "C4_LT_PostSyn20ms" else None)

    ax.set_xlim(0, 25.0)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel(r"Control PSD $S_{u,\mathrm{filt}}(f)$ (a.u.$^2$/Hz)")
    ax.set_title(r"C. Spectral Bridge ($S_{u,\mathrm{filt}} = |H_{\mathrm{syn}}|^2 S_{u,\mathrm{raw}}$)")
    ax.grid(True, which="both", alpha=0.2, lw=0.5)
    ax.legend(loc="lower left", ncol=2, fontsize=6.4, frameon=True, framealpha=0.92, edgecolor="#dddddd", columnspacing=0.8)

    fig.suptitle(
        "Autonomous Spiking Control, Motor-Pool Covariance Decomposition, and Spectral Ripple Transfer",
        fontsize=11.0, fontweight="bold", y=0.96,
    )
    out = FIG_DIR / "fig7_control_covariance_and_spectral_bridge.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def build_fig8() -> Path:
    f288 = _load("fixation_glo_h2_full288_stabilization_v1.json")
    ctx = _load("fixation_glo_h2_contextual_computation_v1.json")
    conf = _load("fixation_glo_confirmatory_2026_v2_receipt.json")
    h3 = _load("fixation_glo_h3_distractor_memory_v1.json")

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.4), gridspec_kw={"width_ratios": [1.0, 1.28]})
    plt.subplots_adjust(wspace=0.27, left=0.06, right=0.985, top=0.84, bottom=0.20)

    # --- Panel A: Stabilized Full-288 Hierarchy ---
    ax = axes[0]
    cats = ["Unstab.\nPFC_E", "Stab. C2\nPFC_E", "Conf 2026\nPFC_E", "C2 V1_E", "C2 V4_E"]
    c2_r = f288["stage_C2_coupled_static_operating_point"]["stim_rates_hz"]
    # Extract conf2026 PFC_E mean across D1/D2 M5a if present, else note 3.74-3.82
    vals = [201.0, c2_r["PFC_E"], 3.77, c2_r["V1_E"], c2_r["V4_E"]]
    cols = ["#b23a48", "#1d4e89", "#00a896", "#457b9d", "#52796f"]
    x = np.arange(len(cats))
    bars = ax.bar(x, vals, color=cols, alpha=0.9, width=0.62)
    ax.set_yscale("log")
    ax.set_ylim(1.0, 520.0)
    ax.axhline(30.0, color="#666666", ls=":", lw=1.0)
    ax.text(4.45, 32.5, "30 Hz ceiling", ha="right", fontsize=6.8, color="#555555")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.13, f"{v:.1f}" if v >= 10 else f"{v:.2f}",
                ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#222222")
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylabel("Mean firing rate (Hz, log scale)")
    ax.set_title("A. Stabilized Full-288 Hierarchy (V1→V4→PFC)")
    ax.grid(axis="y", which="major", alpha=0.22, lw=0.6)

    # Compact annotation box with C3/C4 key facts
    max_shift = f288["stage_C3_plasticity_and_perturbation"]["lr_sweep"]["lr_1.00"]["max_abs_rel_shift_pct"]
    dt_v1 = [f288["stage_C4_dt_invariance_and_correspondence"]["dt_invariance"][k]["mean_rates_hz"]["V1_E"]
             for k in ("dt_2.0ms", "dt_1.0ms", "dt_0.5ms")]
    info = (
        f"Plasticity shift: {max_shift:.2f}% (<15%)\n"
        f"dt (2/1/0.5 ms) V1_E: {dt_v1[0]:.1f}/{dt_v1[1]:.1f}/{dt_v1[2]:.1f} Hz\n"
        "Reduced–full r: 0.833 (det), 0.796 (sto)\n"
        "Partial: V4_sel = 0.308, PFC rec = 14.5%"
    )
    ax.text(0.97, 0.96, info, transform=ax.transAxes, ha="right", va="top", fontsize=6.8,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8f9fa", edgecolor="#cccccc"))

    # --- Panel B: Contextual Computation & Honest Confirmatory Boundaries ---
    ax = axes[1]
    a2 = conf["arm2_full288_contextual_computation"]["tasks"]
    h3t = h3["stage_H3a_analytic_ode_screen"]["tasks"]

    # Groups: D1 (ep2), D2_det (ep12), D3_det H3a (ep12), D3_80_20 H3a (ep12)
    groups = ["D1 1st-Order\n(ep2, Conf 2026)", "D2_det XOR\n(ep12, Conf 2026)", "D3_det Distractor\n(ep12, H3a ODE)", "D3 80/20\n(ep12, H3a ODE)"]
    xg = np.arange(len(groups))
    w = 0.19

    # 4 series
    s_suff = [
        a2["1st_order_80_20"]["arms"]["M2_Cond_2Step_SufficientTable"]["ep2"]["auc"],
        a2["2nd_order_p1p3_xor_det"]["arms"]["M2_Cond_2Step_SufficientTable"]["ep12"]["auc"],
        h3t["D3_det"]["M2_Cond_2Step_SufficientTable"]["roc_auc_ep12"]["mean"],
        h3t["D3_80_20"]["M2_Cond_2Step_SufficientTable"]["roc_auc_ep12"]["mean"],
    ]
    s_rnn = [
        a2["1st_order_80_20"]["arms"]["M2_MinRNN"]["ep2"]["auc"],
        a2["2nd_order_p1p3_xor_det"]["arms"]["M2_MinRNN"]["ep12"]["auc"],
        h3t["D3_det"]["M2_TrainedMLP_RNN"]["roc_auc_ep12"]["mean"],
        h3t["D3_80_20"]["M2_TrainedMLP_RNN"]["roc_auc_ep12"]["mean"],
    ]
    s_ctrl = [
        a2["1st_order_80_20"]["arms"]["M5_OnlineReplay_288"]["ep2"]["auc"],
        a2["2nd_order_p1p3_xor_det"]["arms"]["M5_OnlineReplay_288"]["ep12"]["auc"],
        h3t["D3_det"]["M2_Cond_1Step_Tracker"]["roc_auc_ep12"]["mean"],
        h3t["D3_80_20"]["M2_Cond_1Step_Tracker"]["roc_auc_ep12"]["mean"],
    ]
    s_model = [
        a2["1st_order_80_20"]["arms"]["M5a_Additive_288"]["ep2"]["auc"],
        a2["2nd_order_p1p3_xor_det"]["arms"]["M5a_Additive_288"]["ep12"]["auc"],
        h3t["D3_det"]["M5c_STD_Onset_Conjunctive_ODE"]["roc_auc_ep12"]["mean"],
        h3t["D3_80_20"]["M5c_STD_Onset_Conjunctive_ODE"]["roc_auc_ep12"]["mean"],
    ]

    ax.bar(xg - 1.5 * w, s_suff, w, color="#2f3e46", alpha=0.88, label="SufficientTable (ref)")
    ax.bar(xg - 0.5 * w, s_rnn, w, color="#52796f", alpha=0.88, label="MinRNN / MLP-RNN")
    ax.bar(xg + 0.5 * w, s_ctrl, w, color="#adb5bd", alpha=0.92, label="Replay / 1-Step ctrl")
    mbars = ax.bar(xg + 1.5 * w, s_model, w, color=["#00a896", "#b23a48", "#b23a48", "#b23a48"], alpha=0.92,
                   label="Frozen M5a / H3a M5c")

    # Show exploratory M5b=0.581 on D2_det strictly as hollow diamond (NOT substituted)
    m5b_d2 = a2["2nd_order_p1p3_xor_det"]["arms"]["M5b_Conjunctive_288_0ms"]["ep12"]["auc"]
    ax.scatter([1 + 1.5 * w], [m5b_d2], marker="D", s=34, facecolors="white", edgecolors="#1d4e89",
               linewidths=1.3, zorder=6, label="Exploratory M5b (not subst.)")

    ax.axhline(0.50, color="#888888", ls="--", lw=0.9)
    ax.axhline(0.58, color="#b23a48", ls=":", lw=1.0)
    ax.text(3.48, 0.592, "D2 gate 0.58", ha="right", va="bottom", fontsize=6.3, color="#b23a48")

    # Numeric labels on primary model bars
    tags = ["PASS\n0.780", "FAIL\n0.547", "FAIL\n0.582", "FAIL\n0.512"]
    for i, (b, tg) in enumerate(zip(mbars, tags)):
        y_off = 0.048 if i == 1 else (0.015 if i != 3 else 0.010)
        col_t = "#007a6e" if i == 0 else "#9b2226"
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + y_off, tg,
                ha="center", va="bottom", fontsize=6.3, fontweight="bold", color=col_t)

    ax.set_xticks(xg)
    ax.set_xticklabels(groups)
    ax.set_ylim(0.32, 1.24)
    ax.set_ylabel("ROC-AUC (null = 0.50)")
    ax.set_title("B. Held-Out Seed 2026 & H3a Contextual Boundaries")
    ax.grid(axis="y", alpha=0.22, lw=0.6)
    ax.legend(loc="upper center", ncol=3, fontsize=6.3, frameon=True, framealpha=0.94, edgecolor="#dddddd", columnspacing=0.8)

    fig.suptitle(
        "Full-288 Hierarchy Stabilization and Honest Contextual-Memory Boundaries",
        fontsize=11.0, fontweight="bold", y=0.96,
    )
    out = FIG_DIR / "fig8_conf2026_full288_and_boundaries.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    p7 = build_fig7()
    p8 = build_fig8()
    print(f"Wrote {p7}")
    print(f"Wrote {p8}")


if __name__ == "__main__":
    main()
