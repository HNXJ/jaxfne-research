"""Build Figure 3 for Fixation v1: 4-null FWER CIs, stochastic escape/Regime II, and 3-regime separation."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
IN_JSON = ROOT / "results/fixation_boat/confirmatory_inference_and_escape.json"
OUT_PNG = ROOT / "paper/_archive/jomission_fixation_v1/figures/fig_fixation_v1_inference_and_escape.png"


def main() -> None:
    data = json.loads(IN_JSON.read_text(encoding="utf-8"))
    iq = data["inference_qualification"]
    sr = data["stochastic_escape_and_regimes"]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1), dpi=300)
    plt.subplots_adjust(wspace=0.32, bottom=0.20, top=0.86, left=0.06, right=0.98)

    # Panel A: 4-null FWER + Clopper-Pearson 95% CIs
    ax = axes[0]
    reg_keys = [
        ("symmetric_gaussian", "Gauss\n(sym)"),
        ("symmetric_heavy_tail_t3", "t_3\n(sym)"),
        ("exchangeable_bounded_occupancy", "Beta(2,2)\n(exch)"),
        ("asymmetric_weak_null_violation", "Exp-1\n(asym!)"),
    ]
    x = np.arange(len(reg_keys))
    w = 0.26
    methods = [
        ("sign_flip_holm", "Sign-flip + Holm", "#2563eb"),
        ("paired_t_holm", "Paired-t + Holm", "#0d9488"),
        ("bootstrap_holm", "Bootstrap + Holm", "#dc2626"),
    ]
    for idx, (mkey, mlabel, col) in enumerate(methods):
        vals, lo_e, hi_e = [], [], []
        for rkey, _ in reg_keys:
            rec = iq["regimes"][rkey]["methods"][mkey]
            f = rec["fwer"]
            lo, hi = rec["ci95_clopper_pearson"]
            vals.append(f)
            lo_e.append(f - lo)
            hi_e.append(hi - f)
        ax.bar(x + (idx - 1) * w, vals, width=w, color=col, alpha=0.88, label=mlabel)
        ax.errorbar(x + (idx - 1) * w, vals, yerr=[lo_e, hi_e], fmt="none", ecolor="#111827", elinewidth=1.0, capsize=2.5)
    ax.axhline(0.05, color="#111827", ls="--", lw=1.1, label=r"$\alpha = 0.05$")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in reg_keys], fontsize=8)
    ax.set_ylabel("Empirical FWER (95% CP CI)", fontsize=9)
    ax.set_ylim(0, 0.29)
    ax.set_title("A. Sign-Flip Assumption Qualification", fontsize=10, fontweight="bold")
    ax.legend(fontsize=7, loc="upper left", frameon=False)

    # Panel B: Stochastic Escape & Regime II Gap
    ax = axes[1]
    sweep = sr["noise_sweep"]
    sigs = [r["sigma_u"] for r in sweep]
    rms_vals = [r["rms_r_sim"] for r in sweep]
    pesc_10 = [r["escape_prob_horizon"] for r in sweep]
    fout = [r["time_outside_fraction"] for r in sweep]

    ax.plot(sigs, rms_vals, "o-", color="#2563eb", lw=1.8, ms=4, label=r"RMS $r$ (sim)")
    ax.plot(sigs, pesc_10, "s-", color="#dc2626", lw=1.8, ms=4, label=r"$P_{\mathrm{esc}}(10\mathrm{s})$")
    ax.plot(sigs, fout, "^--", color="#d97706", lw=1.4, ms=4, label=r"Time outside $f_{\mathrm{out}}$")
    ax.axhline(1.0, color="#2563eb", ls=":", lw=1.0)
    ax.axhline(0.05, color="#dc2626", ls=":", lw=1.0)
    ax.axvspan(sr["max_sigma_u_behavioral_pesc_le_005"], sr["max_sigma_u_rms_le_1"], color="#fef3c7", alpha=0.65, label="Regime II gap")
    ax.set_xscale("log")
    ax.set_xlabel(r"Decoder noise $\sigma_u$", fontsize=9)
    ax.set_ylabel("Metric value", fontsize=9)
    ax.set_ylim(-0.04, 1.18)
    ax.set_title("B. Escape Probability vs. RMS Error", fontsize=10, fontweight="bold")
    ax.legend(fontsize=7, loc="upper left", frameon=False)

    # Panel C: 3-Regime Separation
    ax = axes[2]
    sep = sr["three_regime_separation"]
    r1 = sep["regime_I_stable_bounded_success"]["metrics"]
    r2 = sep["regime_II_stable_bounded_behavioral_failure"]["metrics"]
    r3 = sep["regime_III_linear_unstable_nonlinear_bounded_behavioral_failure"]
    r3_nl = r3["nonlinear_metrics"]

    cats = ["Regime I\n(Stable,\nSuccess)", "Regime II\n(Stable,\nEscapes)", "Regime III\n(Lin. Unstab.,\nNL Bounded)"]
    xc = np.arange(3)
    nl_max_v = [r1["max_v_inf"], r2["max_v_inf"], r3_nl["max_v_inf"]]
    pesc_vals = [r1["escape_prob_horizon"], r2["escape_prob_horizon"], r3_nl["escape_prob_horizon"]]
    lin_cap = [min(r1["max_r"], 15.0), min(r2["max_r"], 15.0), 15.0]  # capped bar for 349.6

    ax.bar(xc - 0.25, pesc_vals, width=0.24, color="#dc2626", label=r"$P_{\mathrm{esc}}$")
    ax.bar(xc, [v / sr["v_bound_analytic"] for v in nl_max_v], width=0.24, color="#0d9488", label=r"$\max|v| / (u_{\max}/\beta)$")
    ax.bar(xc + 0.25, [v / 15.0 for v in lin_cap], width=0.24, color="#6b7280", label=r"$\max r / 15$ (NL I--II; Lin III=349.6)")
    ax.axhline(1.0, color="#111827", ls="--", lw=0.9)
    ax.set_xticks(xc)
    ax.set_xticklabels(cats, fontsize=8)
    ax.set_ylabel("Normalized magnitude", fontsize=9)
    ax.set_ylim(0, 1.22)
    ax.set_title("C. Three-Regime Separation (Thm 7)", fontsize=10, fontweight="bold")
    ax.legend(fontsize=7, loc="upper left", frameon=False)

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=300)
    plt.close(fig)
    print(f"Wrote {OUT_PNG}")


if __name__ == "__main__":
    main()
