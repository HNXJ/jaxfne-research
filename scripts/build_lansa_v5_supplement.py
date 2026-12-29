#!/usr/bin/env python3
"""Generate all 12 supplementary figures for LANSA v5 (pure CPU, archived receipts only).

Outputs:
  paper/_archive/jomission_lansa_v5/supplement_figures/figS01..figS12.png
"""
from __future__ import annotations

import json
import math
import pathlib
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import run_lansa_p9_campbell_anatomy as p9  # noqa: E402
from run_lansa_realizability_audit_and_spiking_transfer import CHANNELS, FREQS, PROTO  # noqa: E402

RES_DIR = ROOT / "results" / "lansa_divergence"
LFP_Y_JSON = ROOT / "docs" / "laminar_motif" / "data" / "lansa_lfp_Y.json"
CAMPBELL_JSON = RES_DIR / "lansa_campbell_anatomy_robustness_v1.json"
P5_JSON = RES_DIR / "lansa_p5_seven_figure_programme_v1.json"
P7_JSON = RES_DIR / "lansa_p7_mechanistic_dissection_v1.json"
P8_JSON = RES_DIR / "lansa_p8_scientific_closure_v1.json"
TENSOR_JSON = ROOT / "results" / "anatomy" / "macaque_population_tensor.json"
OUT_DIR = ROOT / "paper" / "_archive" / "jomission_lansa_v5" / "supplement_figures"

plt.rcParams.update({
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "figure.titlesize": 11.0,
})


def _load_json(path: pathlib.Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def make_figS01_empirical_11area(y_data: dict[str, Any]) -> None:
    """Fig S1: 11-area empirical macaque SL maps (4-100 Hz) + PROTO mean."""
    Y = np.asarray(y_data["Y"], dtype=np.float64)  # (21, 150, 11)
    areas = list(y_data["axes"]["areas"])
    freqs = np.asarray(y_data["axes"]["freq_hz"], dtype=np.float64)
    z_mm = np.asarray(y_data["axes"]["bin_center_rel_L4"], dtype=np.float64)
    f100 = (freqs >= 4.0) & (freqs <= 100.0)
    f_sub = freqs[f100]

    fig, axes = plt.subplots(3, 4, figsize=(12.0, 8.2), sharex=True, sharey=True, constrained_layout=True)
    axes_flat = axes.ravel()
    im = None
    for idx in range(11):
        ax = axes_flat[idx]
        m = Y[:, f100, idx]
        m_norm = m / np.maximum(np.max(m, axis=0, keepdims=True), 1e-30)
        im = ax.imshow(
            m_norm,
            aspect="auto",
            origin="upper",
            extent=[f_sub[0], f_sub[-1], z_mm[-1], z_mm[0]],
            cmap="viridis",
            vmin=0.0,
            vmax=1.0,
        )
        ax.axhline(0.0, color="white", ls="--", lw=0.7, alpha=0.8)
        ax.set_title(f"{areas[idx]} (empirical)")
        if idx >= 8:
            ax.set_xlabel("Frequency (Hz)")
        if idx % 4 == 0:
            ax.set_ylabel("Depth rel. L4 (mm)")

    ax_p = axes_flat[11]
    proto_norm = PROTO[:, f100] / np.maximum(np.max(PROTO[:, f100], axis=0, keepdims=True), 1e-30)
    im = ax_p.imshow(
        proto_norm,
        aspect="auto",
        origin="upper",
        extent=[f_sub[0], f_sub[-1], z_mm[-1], z_mm[0]],
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
    )
    ax_p.axhline(0.0, color="white", ls="--", lw=0.7, alpha=0.8)
    ax_p.set_title("PROTO (11-area mean)")
    ax_p.set_xlabel("Frequency (Hz)")

    if im is not None:
        cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.85, pad=0.02)
        cbar.set_label("Column max-normalized power")
    fig.suptitle("Figure S1. Empirical Macaque Spectrolaminar Atlas Across 11 Areas and PROTO Template (4–100 Hz)")
    fig.savefig(OUT_DIR / "figS01_empirical_11area_sl_maps.png", dpi=180)
    plt.close(fig)


def make_figS02_empirical_profiles_and_cross_area(y_data: dict[str, Any], campbell: dict[str, Any]) -> None:
    """Fig S2: Empirical band profiles across 11 areas + 9x9 zero-fit cross-area matrix."""
    Y = np.asarray(y_data["Y"], dtype=np.float64)
    areas_11 = list(y_data["axes"]["areas"])
    freqs = np.asarray(y_data["axes"]["freq_hz"], dtype=np.float64)
    z_mm = np.asarray(y_data["axes"]["bin_center_rel_L4"], dtype=np.float64)
    ab_mask = (freqs >= 10.0) & (freqs <= 30.0)
    gm_mask = (freqs >= 40.0) & (freqs <= 100.0)

    fig = plt.figure(figsize=(12.2, 4.6), constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.25])

    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1], sharey=ax1)
    for idx, area in enumerate(areas_11):
        m = Y[:, :, idx]
        m_norm = m / np.maximum(np.max(m, axis=0, keepdims=True), 1e-30)
        p_ab = np.mean(m_norm[:, ab_mask], axis=1)
        p_gm = np.mean(m_norm[:, gm_mask], axis=1)
        ax1.plot(p_ab, z_mm, lw=1.0, alpha=0.55, color="#1f77b4")
        ax2.plot(p_gm, z_mm, lw=1.0, alpha=0.55, color="#d62728")
    p_ab_proto = np.mean((PROTO / np.maximum(np.max(PROTO, axis=0, keepdims=True), 1e-30))[:, ab_mask], axis=1)
    p_gm_proto = np.mean((PROTO / np.maximum(np.max(PROTO, axis=0, keepdims=True), 1e-30))[:, gm_mask], axis=1)
    ax1.plot(p_ab_proto, z_mm, lw=2.4, color="black", label="PROTO mean")
    ax2.plot(p_gm_proto, z_mm, lw=2.4, color="black", label="PROTO mean")
    for ax, ttl in ((ax1, "A. Empirical α/β (10–30 Hz) Profiles"), (ax2, "B. Empirical γ (40–100 Hz) Profiles")):
        ax.invert_yaxis()
        ax.axhline(0.0, color="gray", ls="--", lw=0.8)
        ax.set_xlabel("Mean normalized power")
        ax.set_title(ttl)
        ax.legend(loc="best", frameon=False)
    ax1.set_ylabel("Depth rel. L4 (mm)")

    ax3 = fig.add_subplot(gs[0, 2])
    p3 = campbell["part3_cross_area_zero_fit"]
    areas_9 = list(p3["areas"].keys())
    x9 = np.arange(len(areas_9))
    ss_area = [float(p3["areas"][a]["ssim_100"]) for a in areas_9]
    ss_v1 = [float(p3["areas"][a]["common_v1_ssim_100"]) for a in areas_9]
    ax3.bar(x9 - 0.18, ss_area, width=0.35, color="#4c72b0", label=f"Area-specific ({p3['matched_mean_ssim_100']:.3f})")
    ax3.bar(x9 + 0.18, ss_v1, width=0.35, color="#dd8452", alpha=0.85, label=f"Common V1 ({p3['common_v1_mean_ssim_100']:.3f})")
    ax3.axhline(float(p3["offdiag_mean_ssim_100"]), color="black", ls="--", lw=1.0, label=f"Off-diag mean ({p3['offdiag_mean_ssim_100']:.3f})")
    ax3.set_xticks(x9)
    ax3.set_xticklabels(areas_9, rotation=40, ha="right")
    ax3.set_ylabel(r"$\mathrm{SSIM}_{100}$ vs. empirical area")
    ax3.set_title("C. 9-Area Zero-Fit vs. Common-V1 Baseline")
    ax3.legend(loc="upper right", frameon=False, fontsize=7.0)
    fig.suptitle("Figure S2. Empirical Band Depth Profiles (11 Areas) and Zero-Fit Cross-Area Generalization Matrix")
    fig.savefig(OUT_DIR / "figS02_empirical_profiles_and_cross_area_matrix.png", dpi=180)
    plt.close(fig)


FIGS03_LABELS = {
    "Baseline_Campbell": "No change",
    "A1a_Homog_LayerDensity": "Uniform laminar density",
    "A1b_Homog_AllCounts": "Uniform counts, all populations",
    "A2_Homog_Morphology": "Uniform morphology",
    "A3_Homog_Kinetics": "Uniform synaptic kinetics",
    "A4a_Homog_LayerRates": "Uniform rates across layers",
    "A4b_Uniform_AllRates": "Uniform rates, all populations",
    "A5_Swap_SD_Morphology": "Sup. and deep morphology swapped",
    "A6_Swap_SD_Density": "Sup. and deep density swapped",
}


def campbell_intervention_maps(p5: dict[str, Any]) -> dict[str, tuple[dict[str, float], np.ndarray]]:
    """Scores and maps of the 9 single changes; the scores equal `part1_interventions` in CAMPBELL_JSON."""
    mod_a = p5["module_a_rate_matched_baseline"]
    rates_base = {k: float(v["mean"]) for k, v in mod_a["rates_hz"].items()}
    sp_base = p9.build_macaque_allen_spec(n_total=5000, w_rec_scale=1.00, seed=1)
    base_counts = dict(sp_base["counts"])
    edge_counts = dict(sp_base["edge_counts"])
    pop_names = list(sp_base["pop_names"])

    K_base = p9.build_cable_operator(L_means=p9.BASELINE_L, d_means=p9.BASELINE_D, soma_ums=p9.BASELINE_SOMA)
    K_unif = p9.build_cable_operator(
        L_means={"S": 0.50, "M": 0.50, "D": 0.50},
        d_means={"S": 2.4, "M": 2.4, "D": 2.4},
        soma_ums={"S": 17.0, "M": 17.0, "D": 17.0},
    )
    K_swap = p9.build_cable_operator(
        L_means={"S": p9.BASELINE_L["D"], "M": p9.BASELINE_L["M"], "D": p9.BASELINE_L["S"]},
        d_means={"S": p9.BASELINE_D["D"], "M": p9.BASELINE_D["M"], "D": p9.BASELINE_D["S"]},
        soma_ums={"S": p9.BASELINE_SOMA["D"], "M": p9.BASELINE_SOMA["M"], "D": p9.BASELINE_SOMA["S"]},
    )

    counts_homog_all = {}
    for ct in ("E", "PV", "SST", "VIP"):
        mean_ct = int(round(sum(base_counts[f"{lay}_{ct}"] for lay in ("S", "M", "D")) / 3.0))
        for lay in ("S", "M", "D"):
            counts_homog_all[f"{lay}_{ct}"] = max(1, mean_ct)

    counts_homog_layer = {}
    for lay in ("S", "M", "D"):
        lay_tot = sum(base_counts[f"{lay}_{ct}"] for ct in ("E", "PV", "SST", "VIP"))
        for ct in ("E", "PV", "SST", "VIP"):
            counts_homog_layer[f"{lay}_{ct}"] = max(1, int(round((5000.0 / 3.0) * base_counts[f"{lay}_{ct}"] / lay_tot)))

    counts_swap_sd = dict(base_counts)
    for ct in ("E", "PV", "SST", "VIP"):
        counts_swap_sd[f"S_{ct}"], counts_swap_sd[f"D_{ct}"] = base_counts[f"D_{ct}"], base_counts[f"S_{ct}"]

    rates_homog_layer = {}
    for lay in ("S", "M", "D"):
        for ct in ("E", "PV", "SST", "VIP"):
            rates_homog_layer[f"{lay}_{ct}"] = float(np.mean([rates_base[f"{l2}_{ct}"] for l2 in ("S", "M", "D")]))
    mean_rate_all = float(np.mean(list(rates_base.values())))
    rates_unif_all = {k: mean_rate_all for k in pop_names}

    taus_homog = {k: 5.0 for k in p9.BASELINE_TAUS}

    specs = [
        ("Baseline_Campbell", K_base, base_counts, rates_base, p9.BASELINE_TAUS),
        ("A1a_Homog_LayerDensity", K_base, counts_homog_layer, rates_base, p9.BASELINE_TAUS),
        ("A1b_Homog_AllCounts", K_base, counts_homog_all, rates_base, p9.BASELINE_TAUS),
        ("A2_Homog_Morphology", K_unif, base_counts, rates_base, p9.BASELINE_TAUS),
        ("A3_Homog_Kinetics", K_base, base_counts, rates_base, taus_homog),
        ("A4a_Homog_LayerRates", K_base, base_counts, rates_homog_layer, p9.BASELINE_TAUS),
        ("A4b_Uniform_AllRates", K_base, base_counts, rates_unif_all, p9.BASELINE_TAUS),
        ("A5_Swap_SD_Morphology", K_swap, base_counts, rates_base, p9.BASELINE_TAUS),
        ("A6_Swap_SD_Density", K_base, counts_swap_sd, rates_base, p9.BASELINE_TAUS),
    ]

    # Uniform kinetics keep the charge of each synapse (weight times time constant).
    return {
        name: p9.compute_campbell_scores(
            K_use, cnt, rt, tu, base_counts, edge_counts, pop_names, charge_preserve_tau=name == "A3_Homog_Kinetics"
        )
        for name, K_use, cnt, rt, tu in specs
    }


def make_figS03_campbell_9_interventions(p5: dict[str, Any], out_dir: pathlib.Path = OUT_DIR) -> None:
    """Fig S3: 3x3 SL maps for all 9 Campbell single-factor anatomical interventions."""
    f100 = (FREQS >= 4.0) & (FREQS <= 100.0)
    f_sub = FREQS[f100]
    # Drawn at the printed text width (6.8 in), so font sizes are the sizes on the page.
    fig, axes = plt.subplots(3, 3, figsize=(6.8, 6.4), sharex=True, sharey=True, constrained_layout=True)
    im = None
    for idx, (name, (sc, R_c)) in enumerate(campbell_intervention_maps(p5).items()):
        ax = axes.ravel()[idx]
        im = ax.imshow(
            R_c[:, f100],
            aspect="auto",
            origin="upper",
            extent=[f_sub[0], f_sub[-1], CHANNELS[-1], CHANNELS[0]],
            cmap="viridis",
            vmin=0.0,
            vmax=1.0,
        )
        ax.axhline(0.0, color="white", ls="--", lw=0.7, alpha=0.8)
        ax.set_title(
            f"{FIGS03_LABELS[name]}\n"
            rf"SSIM {sc['ssim_100']:.3f}, $r_{{\alpha\beta}}$ {sc['r_ab']:.2f}, $r_{{\gamma 40}}$ {sc['r_gm40']:.2f}",
            fontsize=7.0,
        )
        if idx >= 6:
            ax.set_xlabel("Frequency (Hz)")
        if idx % 3 == 0:
            ax.set_ylabel("Depth from L4 (mm)")
    if im is not None:
        cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.85, pad=0.02)
        cbar.set_label("Power / maximum over depth")
    fig.savefig(out_dir / "figS03_campbell_9_interventions_maps.png", dpi=300)
    plt.close(fig)


def make_figS04_log_firing_rates(p5: dict[str, Any]) -> None:
    """Fig S4: Logarithmic per-cell firing-rate distributions across all 12 populations (resolves v2_12 comment)."""
    mod_a = p5["module_a_rate_matched_baseline"]
    raster = mod_a["raster_seed0"]
    targets = mod_a["rate_targets_hz"]
    means_5seed = mod_a["rates_hz"]
    irreg = mod_a["irregularity"]

    layers = ["S", "M", "D"]
    cts = ["E", "PV", "SST", "VIP"]
    colors = {"E": "#c44e52", "PV": "#4c72b0", "SST": "#55a868", "VIP": "#8172b3"}

    fig = plt.figure(figsize=(12.6, 8.8), constrained_layout=True)
    gs = fig.add_gridspec(4, 4, height_ratios=[1.0, 1.0, 1.0, 0.85])

    for li, lay in enumerate(layers):
        for ci, ct in enumerate(cts):
            pop = f"{lay}_{ct}"
            ax = fig.add_subplot(gs[li, ci])
            d = raster[pop]
            cells = np.asarray(d["cell"], dtype=int)
            n_samp = int(d["n_sampled"])
            rates = np.bincount(cells, minlength=n_samp) / 2.0  # 2.0 s window
            pos = rates[rates > 0.0]
            zero_frac = float(np.mean(rates == 0.0))

            lo_exp = math.floor(math.log10(max(0.25, float(pos.min()) * 0.7)))
            hi_exp = math.ceil(math.log10(max(1.5, float(pos.max()) * 1.35)))
            x_lo = max(0.25, float(pos.min()) * 0.75)
            x_hi = max(1.5, float(pos.max()) * 1.35)
            bins = np.geomspace(x_lo, x_hi, 14)

            ax.hist(pos, bins=bins, density=False, weights=np.ones_like(pos) / max(1, n_samp),
                    color=colors[ct], alpha=0.82, edgecolor="white", lw=0.6)
            ax.set_xscale("log")
            ax.set_xlim(x_lo, x_hi)
            ax.xaxis.set_minor_formatter(mticker.NullFormatter())
            ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
            m5 = float(means_5seed[pop]["mean"])
            tgt = float(targets[pop])
            ax.axvline(m5, color="black", ls="--", lw=1.3, label=f"mean {m5:.2f}")
            ax.axvline(tgt, color="#dd8452", ls=":", lw=1.3, label=f"tgt {tgt:.0f}")
            ax.set_title(f"{pop} (n={n_samp}, silent={100*zero_frac:.0f}%)", fontsize=8.5)
            if li == 2:
                ax.set_xlabel("Firing rate (Hz, log scale)")
            if ci == 0:
                ax.set_ylabel("Cell fraction")
            ax.legend(loc="upper left", frameon=False, fontsize=6.8)

    # Bottom summary row: 5-seed mean rates vs targets + irregularity metrics
    ax_sum = fig.add_subplot(gs[3, :3])
    pops = [f"{lay}_{ct}" for lay in layers for ct in cts]
    x = np.arange(len(pops))
    y_mean = [float(means_5seed[p]["mean"]) for p in pops]
    y_sem = [float(means_5seed[p]["sem"]) for p in pops]
    y_tgt = [float(targets[p]) for p in pops]
    ax_sum.bar(x - 0.18, y_mean, width=0.35, yerr=y_sem, color="#4c72b0", label="5-seed mean ± SEM", capsize=2)
    ax_sum.bar(x + 0.18, y_tgt, width=0.35, color="#dd8452", alpha=0.85, label="Neuropixels target")
    ax_sum.set_yscale("log")
    ax_sum.set_xticks(x)
    ax_sum.set_xticklabels(pops, rotation=30, ha="right")
    ax_sum.set_ylabel("Rate (Hz, log)")
    ax_sum.set_title("5-Seed Mean Firing Rates vs. Independent Neuropixels Targets")
    ax_sum.legend(loc="upper right", frameon=False)

    ax_ir = fig.add_subplot(gs[3, 3])
    metrics = ["CV_ISI", "Fano", "Sync(5%)"]
    vals = [
        float(irreg["cv_isi"]["mean"]),
        float(irreg["fano"]["mean"]),
        float(irreg["sync_frac_5pct"]["mean"]),
    ]
    sems = [
        float(irreg["cv_isi"]["sem"]),
        float(irreg["fano"]["sem"]),
        float(irreg["sync_frac_5pct"]["sem"]),
    ]
    ax_ir.bar(metrics, vals, yerr=sems, color=["#55a868", "#8172b3", "#937860"], capsize=3)
    ax_ir.set_ylim(0.0, 1.05)
    ax_ir.set_title("5-Seed Irregularity & Synchrony")
    for xi, vi in enumerate(vals):
        ax_ir.text(xi, vi + 0.04, f"{vi:.3f}", ha="center", va="bottom", fontsize=7.5)

    fig.suptitle("Figure S4. Logarithmic Per-Cell Firing-Rate Distributions Across All 12 Populations (Rate-Matched Baseline)")
    fig.savefig(OUT_DIR / "figS04_v5_firing_rate_distributions_log.png", dpi=180)
    plt.close(fig)


def make_figS05_250draw_marginals(campbell: dict[str, Any]) -> None:
    """Fig S5: 250-draw marginals, raw DS/SD polarity vs normalized contrast, and z-score parity."""
    p2 = campbell["part2_uncertainty_sweep"]
    p1 = campbell["part1_interventions"]["Baseline_Campbell"]
    pf = p2["pass_fractions"]
    pts = np.asarray(p2["draw_points"], dtype=np.float64)  # (250, 3): r_ab, r_gm40, ssim_100
    r_ab = pts[:, 0]
    r_gm = pts[:, 1]
    ssim = pts[:, 2]

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.6), constrained_layout=True)

    ax = axes[0, 0]
    sc = ax.scatter(r_ab, r_gm, c=ssim, cmap="viridis", s=18, alpha=0.85)
    ax.axvline(0.0, color="black", ls="--", lw=1.0)
    ax.axhline(0.0, color="black", ls="--", lw=1.0)
    ax.axvline(0.3, color="gray", ls=":", lw=0.9)
    ax.axhline(0.3, color="gray", ls=":", lw=0.9)
    fig.colorbar(sc, ax=ax, shrink=0.88, label=r"$\mathrm{SSIM}_{100}$")
    ax.set_xlabel(r"$r_{\alpha\beta}$ (10–30 Hz)")
    ax.set_ylabel(r"$r_{\gamma 40}$ (40–100 Hz)")
    ax.set_title(
        f"A. 250-Draw Joint Profile Correlation\n"
        f"(both>0: {100*pf['r_ab_gt_0_and_r_gm40_gt_0']:.1f}%, both>0.3: {100*pf['r_ab_gt_0p3_and_r_gm40_gt_0p3']:.1f}%)"
    )

    ax = axes[0, 1]
    ax.hist(ssim, bins=20, color="#4c72b0", edgecolor="white", alpha=0.85)
    ax.axvline(float(np.median(ssim)), color="black", ls="--", lw=1.3, label=f"median {np.median(ssim):.3f}")
    ax.set_xlabel(r"$\mathrm{SSIM}_{100}$")
    ax.set_ylabel("Draws (of 250)")
    ax.set_title(f"B. Structural Similarity Distribution (IQR [{p2['ssim_100']['q25']:.3f}, {p2['ssim_100']['q75']:.3f}])")
    ax.legend(frameon=False)

    ax = axes[1, 0]
    metrics = [
        ("Raw DS_ab (>1: 44.0%)", p2["ds_ab"], 1.0, "#1f77b4"),
        ("Raw SD_gm40 (>1: 58.4%)", p2["sd_gm40"], 1.0, "#d62728"),
        ("Norm M_slope (>0: 86.8%)", p2["M_slope"], 0.0, "#55a868"),
    ]
    for yi, (lbl, stats, ref_line, col) in enumerate(metrics):
        ax.plot([stats["p05"], stats["p95"]], [yi, yi], color=col, lw=2.0, alpha=0.5)
        ax.plot([stats["q25"], stats["q75"]], [yi, yi], color=col, lw=6.0, alpha=0.85)
        ax.plot(stats["median"], yi, "o", color="black", ms=6)
        ax.axvline(ref_line, color="gray", ls=":", lw=0.8)
    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels([m[0] for m in metrics])
    ax.invert_yaxis()
    ax.set_xlabel("Value (median, IQR, 5th–95th percentile)")
    ax.set_title(f"C. Raw Polarity vs. Normalized Contrast\n(Simultaneous DS>1 & SD>1: {100*pf['direct_polarity_ds_gt_1_and_sd_gt_1']:.1f}%)")

    ax = axes[1, 1]
    labels = ["r_ab\n(z-score)", "r_ab\n(max-norm)", "r_gm40\n(z-score)", "r_gm40\n(max-norm)"]
    vals = [p1["r_ab_zscore"], p1["r_ab_maxnorm"], p1["r_gm40_zscore"], p1["r_gm40_maxnorm"]]
    ax.bar(labels, vals, color=["#1f77b4", "#6baed6", "#d62728", "#fc9272"])
    ax.set_ylim(0.0, 0.7)
    for xi, vi in enumerate(vals):
        ax.text(xi, vi + 0.015, f"{vi:.4f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_ylabel("Correlation with PROTO")
    ax.set_title("D. Normalization Parity (Campbell Baseline)")

    fig.suptitle("Figure S5. 250-Draw Physiological Sweep: Normalized Contrast vs. Raw Unnormalized Polarity & Normalization Parity")
    fig.savefig(OUT_DIR / "figS05_250draw_marginals_and_polarity.png", dpi=180)
    plt.close(fig)


def make_figS06_observation_kernels(p7: dict[str, Any], p8: dict[str, Any]) -> None:
    """Fig S6: Retained 21xF maps across O1_LSA, O2_DiskLSA, O3_Point + r0 sensitivity."""
    ret = p8["retained_spectral_maps_21xF"]
    keys = [
        ("Baseline__O1_LSA_excl0.030", "Baseline + O1_LSA (0.030 mm)"),
        ("Baseline__O2_DiskLSA_a0.025", "Baseline + O2_DiskLSA (a=0.025)"),
        ("Baseline__O3_Point_r0_0.10", "Baseline + O3_Point (r0=0.10)"),
        ("sigma_inf_raw__O1_LSA_excl0.030", "Unrestricted + O1_LSA"),
        ("sigma_inf_raw__O3_Point_r0_0.10", "Unrestricted + O3_Point"),
        ("L0_passive_shot__O1_LSA_excl0.030", "Passive Shot + O1_LSA"),
    ]
    fig = plt.figure(figsize=(12.0, 7.2), constrained_layout=True)
    gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 1.05])
    im = None
    for idx, (k, title) in enumerate(keys):
        r, c = divmod(idx, 3)
        ax = fig.add_subplot(gs[r, c])
        m = np.asarray(ret[k], dtype=np.float64)
        m = m / np.maximum(np.max(m, axis=0, keepdims=True), 1e-30)
        f_hi = 100.0 if m.shape[1] >= 97 else float(m.shape[1])
        im = ax.imshow(
            m,
            aspect="auto",
            origin="upper",
            extent=[4.0, f_hi, CHANNELS[-1], CHANNELS[0]],
            cmap="viridis",
            vmin=0.0,
            vmax=1.0,
        )
        ax.axhline(0.0, color="white", ls="--", lw=0.7, alpha=0.8)
        ax.set_title(title, fontsize=8.3)
        if r == 1:
            ax.set_xlabel("Frequency (Hz)")
        if c == 0:
            ax.set_ylabel("Depth rel. L4 (mm)")

    # Right column: r0 sensitivity from P7
    ax_r0 = fig.add_subplot(gs[:, 3])
    r0_dict = p7["block4_scaling_and_r0"]["r0_sensitivity"]
    r0_keys = ["r0_0.02", "r0_0.05", "r0_0.10", "r0_0.15", "r0_0.20"]
    r0_vals = [float(k.split("_")[1]) for k in r0_keys]
    ab_m = [float(r0_dict[k]["scores_exact"]["r_ab"]["mean"]) for k in r0_keys]
    gm_m = [float(r0_dict[k]["scores_exact"]["r_gm40"]["mean"]) for k in r0_keys]
    ss_m = [float(r0_dict[k]["scores_exact"]["ssim_100"]["mean"]) for k in r0_keys]
    ax_r0.plot(r0_vals, ab_m, "o-", color="#1f77b4", label="r_ab")
    ax_r0.plot(r0_vals, gm_m, "s-", color="#d62728", label="r_gm40")
    ax_r0.plot(r0_vals, ss_m, "^-", color="#2ca02c", label="SSIM_100")
    ax_r0.axhline(0.0, color="gray", ls="--", lw=0.8)
    ax_r0.set_xlabel("Point-source softening r0 (mm)")
    ax_r0.set_ylabel("Score vs. PROTO")
    ax_r0.set_title("Point-Source r0 Sensitivity\n(sigma=0.20, 3 seeds)")
    ax_r0.legend(frameon=False)

    if im is not None:
        fig.colorbar(im, ax=fig.axes[:6], shrink=0.8, pad=0.02, label="Normalized power")
    fig.suptitle("Figure S6. Observation Physics Sensitivity: Finite LSA, Disk LSA, Point-Source Softening, and r0 Dependence")
    fig.savefig(OUT_DIR / "figS06_observation_kernels_and_r0_sensitivity.png", dpi=180)
    plt.close(fig)


def make_figS07_signed_covariance_and_modes(p7: dict[str, Any]) -> None:
    """Fig S7: Signed covariance budget and 12-mode concentration across spatial locality."""
    regimes = ["sigma_0.10_raw", "sigma_0.20_raw", "sigma_inf_Kmatched", "sigma_inf_raw"]
    labels = ["σ=0.10", "σ=0.20", "σ=∞ (K-match)", "σ=∞ (raw)"]
    b1 = p7["block1_spatial_and_modes"]

    fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.0), constrained_layout=True)

    # A: signed power fractions (self, within, between normalized to P_exact)
    ax = axes[0]
    x = np.arange(len(regimes))
    p_self = [float(b1[r]["power_budget"]["P_self_gm"]["mean"]) / max(float(b1[r]["power_budget"]["P_exact_gm"]["mean"]), 1e-30) for r in regimes]
    p_with = [float(b1[r]["power_budget"]["P_within_gm"]["mean"]) / max(float(b1[r]["power_budget"]["P_exact_gm"]["mean"]), 1e-30) for r in regimes]
    p_betw = [float(b1[r]["power_budget"]["P_between_gm"]["mean"]) / max(float(b1[r]["power_budget"]["P_exact_gm"]["mean"]), 1e-30) for r in regimes]
    w = 0.25
    ax.bar(x - w, p_self, width=w, label="P_self / P_exact", color="#4c72b0")
    ax.bar(x, p_with, width=w, label="P_within / P_exact", color="#55a868")
    ax.bar(x + w, p_betw, width=w, label="P_between / P_exact", color="#c44e52")
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Fraction of exact γ LFP power")
    ax.set_title("A. Signed γ Covariance Budget")
    ax.legend(frameon=False, fontsize=7.2)

    # B: PR (bounded by R=12)
    ax = axes[1]
    pr_ab = [float(b1[r]["modes"]["ab"]["pr"]["mean"]) for r in regimes]
    pr_gm = [float(b1[r]["modes"]["gm"]["pr"]["mean"]) for r in regimes]
    ax.bar(x - 0.18, pr_ab, width=0.35, label="α/β PR", color="#1f77b4")
    ax.bar(x + 0.18, pr_gm, width=0.35, label="γ PR", color="#d62728")
    ax.axhline(12.0, color="black", ls="--", lw=1.0, label="R=12 rank ceiling (T8)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Participation ratio PR")
    ax.set_title("B. Intracellular Mode PR (1 ≤ PR ≤ 12)")
    ax.legend(frameon=False, fontsize=7.2)

    # C: M1 LFP power fraction
    ax = axes[2]
    m1_ab = [float(b1[r]["modes"]["ab"]["lfp_frac_m1"]["mean"]) for r in regimes]
    m1_gm = [float(b1[r]["modes"]["gm"]["lfp_frac_m1"]["mean"]) for r in regimes]
    ax.bar(x - 0.18, m1_ab, width=0.35, label="α/β M_1", color="#1f77b4")
    ax.bar(x + 0.18, m1_gm, width=0.35, label="γ M_1", color="#d62728")
    ax.set_ylim(0.0, 1.05)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Mode-1 LFP power fraction M_1")
    ax.set_title("C. Extracellular Mode-1 Dominance")
    ax.legend(frameon=False, fontsize=7.2)

    fig.suptitle("Figure S7. Signed Cross-Cell Power Budget and 12-Realization Modal Concentration Across Spatial Locality")
    fig.savefig(OUT_DIR / "figS07_signed_covariance_and_12mode_spectra.png", dpi=180)
    plt.close(fig)


def make_figS08_indegree_scaling(p8: dict[str, Any]) -> None:
    """Fig S8: Uniform in-degree scaling (1x, 3x, 9x) x weight regime (const, 1/mK, 1/sqrt(mK))."""
    b3 = p8["block3_indegree_weight_sweep"]
    m_vals = [1, 3, 9]
    w_regimes = [("w_const", "w = const", "#c44e52"), ("w_invK", "w = 1/m_K", "#4c72b0"), ("w_invSqrtK", "w = 1/√m_K", "#55a868")]

    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.9), constrained_layout=True)
    for w_key, w_lbl, col in w_regimes:
        keys = [f"mK{m}_{w_key}" for m in m_vals]
        pr_gm = [float(b3[k]["modes_O1_LSA"]["gm"]["pr"]["mean"]) for k in keys]
        m1_gm = [float(b3[k]["modes_O1_LSA"]["gm"]["lfp_frac_m1"]["mean"]) for k in keys]
        ss_lsa = [float(b3[k]["O1_LSA_excl0.030"]["ssim_100"]["mean"]) for k in keys]
        axes[0].plot(m_vals, pr_gm, "o-", color=col, label=w_lbl)
        axes[1].plot(m_vals, m1_gm, "s-", color=col, label=w_lbl)
        axes[2].plot(m_vals, ss_lsa, "^-", color=col, label=w_lbl)

    axes[0].axhline(12.0, color="black", ls="--", lw=0.9, label="R=12 ceiling")
    axes[0].set_title("A. γ Participation Ratio (PR)")
    axes[0].set_ylabel("PR (1 ≤ PR ≤ 12)")
    axes[1].set_title("B. γ Mode-1 LFP Fraction (M_1)")
    axes[1].set_ylabel("M_1")
    axes[2].set_title("C. O1_LSA SSIM_100")
    axes[2].set_ylabel("SSIM_100")
    for ax in axes:
        ax.set_xticks(m_vals)
        ax.set_xticklabels(["1×", "3×", "9×"])
        ax.set_xlabel("Uniform degree multiplier m_K")
        ax.legend(frameon=False, fontsize=7.2)

    fig.suptitle("Figure S8. Uniform In-Degree Scaling (1× → 9×) Across Synaptic Weight Scalings (Finite LSA Projection)")
    fig.savefig(OUT_DIR / "figS08_indegree_scaling_and_weight_regimes.png", dpi=180)
    plt.close(fig)


def make_figS09_ablations_delays_ephaptic(p7: dict[str, Any], p8: dict[str, Any]) -> None:
    """Fig S9: Per-seed ablation contrasts, delay isolation, and acute ephaptic sweep."""
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.1), constrained_layout=True)

    # A: O1_LSA paired contrasts (P8)
    ax = axes[0]
    abl = p8["block4_paired_contrasts"]["ablations_minus_Baseline_O1_LSA"]
    names = ["M_flat", "K_flat_charge", "K_flat_peak", "PV_cross", "Del_shuf", "L0_shot"]
    keys = [
        "M_flat_minus_Baseline",
        "K_flat_charge_minus_Baseline",
        "K_flat_peak_minus_Baseline",
        "PV_cross_minus_Baseline",
        "Del_shuffled_strat_minus_Baseline",
        "L0_passive_shot_minus_Baseline",
    ]
    means = [float(abl[k]["ssim_100"]["mean_delta"]) for k in keys]
    ci_lo = [float(abl[k]["ssim_100"]["ci95"][0]) for k in keys]
    ci_hi = [float(abl[k]["ssim_100"]["ci95"][1]) for k in keys]
    yerr = np.array([[m - lo, hi - m] for m, lo, hi in zip(means, ci_lo, ci_hi)]).T
    cols = ["#c44e52" if m < 0 else "#4c72b0" for m in means]
    ax.barh(names, means, xerr=yerr, color=cols, capsize=2.5)
    ax.axvline(0.0, color="black", lw=0.8)
    ax.invert_yaxis()
    ax.set_xlabel(r"$\Delta\mathrm{SSIM}_{100}$ vs. Baseline (O1_LSA)")
    ax.set_title("A. Paired-Seed Ablation Contrasts (n=3)")

    # B: Delay isolation (P7)
    ax = axes[1]
    d3 = p7["block3_delay_isolation"]
    d_keys = ["Del_3d_orig", "Del_det_2ms", "Del_det_lam", "Del_shuffled_strat"]
    d_lbls = ["3D orig", "Det 2 ms", "Det laminar", "Shuffled"]
    ab_d = [float(d3[k]["scores_exact"]["r_ab"]["mean"]) for k in d_keys]
    gm_d = [float(d3[k]["scores_exact"]["r_gm40"]["mean"]) for k in d_keys]
    ss_d = [float(d3[k]["scores_exact"]["ssim_100"]["mean"]) for k in d_keys]
    x = np.arange(len(d_keys))
    ax.bar(x - 0.25, ab_d, width=0.25, label="r_ab", color="#1f77b4")
    ax.bar(x, gm_d, width=0.25, label="r_gm40", color="#d62728")
    ax.bar(x + 0.25, ss_d, width=0.25, label="SSIM_100", color="#2ca02c")
    ax.set_xticks(x)
    ax.set_xticklabels(d_lbls, rotation=20, ha="right")
    ax.set_ylabel("Score vs. PROTO")
    ax.set_title("B. Conduction-Delay Isolation")
    ax.legend(frameon=False, fontsize=7.2)

    # C: Acute ephaptic sweep (P7)
    ax = axes[2]
    b6 = p7["block6_ephaptic_strength"]
    a_keys = ["alpha_0.0", "alpha_1.0", "alpha_5.0", "alpha_20.0"]
    a_vals = [0.0, 1.0, 5.0, 20.0]
    ab_e = [float(b6[k]["scores_exact"]["r_ab"]["mean"]) for k in a_keys]
    gm_e = [float(b6[k]["scores_exact"]["r_gm40"]["mean"]) for k in a_keys]
    ss_e = [float(b6[k]["scores_exact"]["ssim_100"]["mean"]) for k in a_keys]
    ax.plot(a_vals, ab_e, "o-", label="r_ab", color="#1f77b4")
    ax.plot(a_vals, gm_e, "s-", label="r_gm40", color="#d62728")
    ax.plot(a_vals, ss_e, "^-", label="SSIM_100", color="#2ca02c")
    ax.set_xlabel(r"Ephaptic coupling scale $\alpha_{\mathrm{eph}}$")
    ax.set_ylabel("Score vs. PROTO")
    ax.set_title("C. Acute Ephaptic Coupling Sweep")
    ax.legend(frameon=False, fontsize=7.2)

    fig.suptitle("Figure S9. Paired-Seed Ablations (n=3), Conduction-Delay Isolation, and Acute Ephaptic Sweep")
    fig.savefig(OUT_DIR / "figS09_ablation_and_delay_isolation_per_seed.png", dpi=180)
    plt.close(fig)


def make_figS10_driven_susceptibility(p8: dict[str, Any]) -> None:
    """Fig S10: 3x3 driven susceptibility |chi_ml(f)| and circular-shift null SNR."""
    b2 = p8["block2_broadband_susceptibility"]
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.2), constrained_layout=True)

    for col, (reg, ttl) in enumerate([("sigma_0.20_raw", "Localized (σ = 0.20)"), ("sigma_inf_raw", "Unrestricted (σ = ∞)")]):
        d = b2[reg]
        chi = np.asarray(d["chi_rate_mag_mean_3x3xF"], dtype=np.float64)  # (3, 3, F)
        f_arr = np.linspace(4.0, 100.0, chi.shape[2])
        ax = axes[0, col]
        layers = ["S", "M", "D"]
        colors = ["#1f77b4", "#2ca02c", "#d62728"]
        for i in range(3):
            ax.plot(f_arr, chi[i, i], color=colors[i], lw=1.8, label=f"{layers[i]}←{layers[i]}")
        ax.plot(f_arr, chi[2, 0], color="#9467bd", ls="--", lw=1.3, label="D←S")
        ax.plot(f_arr, chi[0, 2], color="#8c564b", ls=":", lw=1.3, label="S←D")
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel(r"Susceptibility $|\hat{\chi}_{ml}(f)|$")
        ax.set_title(f"{ttl}: Diagonal & Cross Susceptibility")
        ax.legend(frameon=False, fontsize=7.2)

        ax_s = axes[1, col]
        snr_by_layer = d["pooled_snr_by_layer"]
        vals_rate = [float(snr_by_layer[l]["snr_rate_self"]) for l in layers]
        vals_lfp = [float(snr_by_layer[l]["snr_lfp_peak"]) for l in layers]
        xl = np.arange(len(layers))
        ax_s.bar(xl - 0.18, vals_rate, width=0.35, color="#4c72b0", label="Rate self SNR")
        ax_s.bar(xl + 0.18, vals_lfp, width=0.35, color="#dd8452", label="LFP peak SNR")
        ax_s.axhline(float(d["pooled_min_snr"]), color="black", ls="--", lw=1.0, label=f"min SNR={d['pooled_min_snr']:.2f}")
        ax_s.set_xticks(xl)
        ax_s.set_xticklabels(layers)
        ax_s.set_ylabel("Pooled SNR vs. 30 circular shifts")
        ax_s.set_title(f"{ttl}: Shift-Null SNR (3 seeds × 24)")
        ax_s.legend(frameon=False, fontsize=7.0)

    fig.suptitle("Figure S10. Broadband Driven Layer-to-Layer Susceptibility |χ_ml(ω)| and Circular-Shift Null SNR")
    fig.savefig(OUT_DIR / "figS10_driven_susceptibility_3x3_and_null_snr.png", dpi=180)
    plt.close(fig)


def make_figS11_angle_and_2x2x2_sweeps(p5: dict[str, Any]) -> None:
    """Fig S11: Probe angle (0-90 deg) and 2x2x2 cell-type / drive sweeps."""
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.0), constrained_layout=True)

    # A: Probe angle sweep
    ax = axes[0]
    angs = p5["module_b_angular_probe"]["angles"]
    degs = sorted(angs.keys(), key=lambda k: angs[k]["angle_deg"])
    x_deg = [float(angs[k]["angle_deg"]) for k in degs]
    ab_a = [float(angs[k]["scores"]["r_ab"]) for k in degs]
    gm_a = [float(angs[k]["scores"]["r_gm40"]) for k in degs]
    ss_a = [float(angs[k]["scores"]["ssim_100"]) for k in degs]
    ax.plot(x_deg, ab_a, "o-", label="r_ab", color="#1f77b4")
    ax.plot(x_deg, gm_a, "s-", label="r_gm40", color="#d62728")
    ax.plot(x_deg, ss_a, "^-", label="SSIM_100", color="#2ca02c")
    ax.axhline(0.0, color="gray", ls="--", lw=0.8)
    ax.set_xlabel("Probe angle θ (deg, 0°=perpendicular)")
    ax.set_ylabel("Score vs. PROTO")
    ax.set_title("A. Probe-Angle Sensitivity (0°–90°)")
    ax.legend(frameon=False, fontsize=7.2)

    # B: 2x2x2 cell-type conductance sweep
    ax = axes[1]
    c_arms = p5["module_c_celltype_2x2x2"]
    c_keys = list(c_arms.keys())
    c_ss = [float(c_arms[k]["lfp_pia_mean_map_scores"]["ssim_100"]) for k in c_keys]
    short_c = [k.replace("E", "E").replace("_PV", "/P").replace("_SST", "/S") for k in c_keys]
    ax.barh(short_c, c_ss, color="#4c72b0")
    ax.invert_yaxis()
    ax.set_xlabel("SSIM_100 (pial LFP)")
    ax.set_title("B. 2×2×2 E/PV/SST Conductance Sweep")

    # C: 2x2x2 Poisson drive sweep
    ax = axes[2]
    d_arms = p5["module_d_drive_2x2x2"]
    d_keys = list(d_arms.keys())
    d_ss = [float(d_arms[k]["lfp_pia_mean_map_scores"]["ssim_100"]) for k in d_keys]
    short_d = [k.replace("S", "S").replace("_M", "/M").replace("_D", "/D") for k in d_keys]
    ax.barh(short_d, d_ss, color="#55a868")
    ax.invert_yaxis()
    ax.set_xlabel("SSIM_100 (pial LFP)")
    ax.set_title("C. 2×2×2 S/M/D Poisson Drive Sweep")

    fig.suptitle("Figure S11. Probe-Angle Rotation (0°–90°) and 2×2×2 Cell-Type / Drive Parameter Sweeps")
    fig.savefig(OUT_DIR / "figS11_probe_angle_and_2x2x2_sweeps_detail.png", dpi=180)
    plt.close(fig)


def make_figS12_lean4_architecture() -> None:
    """Fig S12: 3-Layer Verification Architecture and Lean 4 Theorem Dependency Map (T1-T8)."""
    fig, ax = plt.subplots(figsize=(11.5, 5.8), constrained_layout=True)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")

    boxes = [
        (0.3, 4.1, 9.4, 1.55, "#e8f1fa", "#2b5c8f",
         "LAYER 1 — Deductive Mathematical Verification (Lean 4.28.0 + Mathlib, 22 Theorems, Standard Axioms Only)\n"
         "• Quadratic & Modal: T1 (Positivity), T2 (Layer Split), T3 (Modal Projection + Nullspace), T4 (Diagonal Additivity)\n"
         "• Scaling & Coherence: T5 (Uniform Density Invariance), T5b (Uniform Correlation Scaling)\n"
         "• Spectral Crossover & Rank: T6 (Unique ω*), T7 (Open Robust Ω_SL), T8 (1 ≤ PR ≤ support ≤ rank(Q Q†) ≤ min(N, R))"),
        (0.3, 2.2, 9.4, 1.55, "#eef7ee", "#2e6b3e",
         "LAYER 2 — Biophysical & Electromagnetic Realization (Rall Cable Admittance + Finite LSA + AdEx Network)\n"
         "• 32-segment Kirchhoff-conserving Rall cylinders (err < 10⁻¹²); O1 finite LSA (r_⊥,excl = 0.030 mm) & O2 DiskLSA\n"
         "• 5,000-neuron AdEx column (no spectral objective); R = 12 multitaper realizations enforcing PR ≤ 12 (T8)\n"
         "• Separates observation geometry (H), recurrent resolvent (R), and driving fluctuations (Q)"),
        (0.3, 0.3, 9.4, 1.55, "#fdf3e7", "#9a5b13",
         "LAYER 3 — Biological & Anatomical Correspondence (Macaque LFP PROTO + Chen et al. 2023 Cytoarchitecture)\n"
         "• 11-area empirical macaque template (PROTO); 250-draw physiological robustness (94.8% joint r>0, 4.8% raw DS/SD>1)\n"
         "• 9-area zero-fit prediction (+0.293 vs. common-V1 +0.310); Neuropixels firing-rate targets (Siegle et al. 2021)"),
    ]
    for x, y, w, h, fc, ec, txt in boxes:
        rect = plt.Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, lw=1.8)
        ax.add_patch(rect)
        ax.text(x + 0.2, y + h - 0.18, txt, va="top", ha="left", fontsize=8.4, linespacing=1.42)

    for y_top, y_bot in [(4.1, 3.75), (2.2, 1.85)]:
        ax.annotate("", xy=(5.0, y_bot), xytext=(5.0, y_top),
                    arrowprops=dict(arrowstyle="->", lw=2.0, color="#444444"))

    ax.set_title("Figure S12. Three-Layer Verification Architecture Separating Deductive Proofs (T1–T8), Physics, and Biology", fontsize=10.5)
    fig.savefig(OUT_DIR / "figS12_lean4_proof_architecture_and_3layer_map.png", dpi=180)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    y_data = _load_json(LFP_Y_JSON)
    campbell = _load_json(CAMPBELL_JSON)
    p5 = _load_json(P5_JSON)
    p7 = _load_json(P7_JSON)
    p8 = _load_json(P8_JSON)

    make_figS01_empirical_11area(y_data)
    make_figS02_empirical_profiles_and_cross_area(y_data, campbell)
    make_figS03_campbell_9_interventions(p5)
    make_figS04_log_firing_rates(p5)
    make_figS05_250draw_marginals(campbell)
    make_figS06_observation_kernels(p7, p8)
    make_figS07_signed_covariance_and_modes(p7)
    make_figS08_indegree_scaling(p8)
    make_figS09_ablations_delays_ephaptic(p7, p8)
    make_figS10_driven_susceptibility(p8)
    make_figS11_angle_and_2x2x2_sweeps(p5)
    make_figS12_lean4_architecture()
    print(f"Generated 12 supplement figures in {OUT_DIR}")


if __name__ == "__main__":
    main()
