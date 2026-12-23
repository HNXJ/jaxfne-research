#!/usr/bin/env python3
"""LANSA v5 Dendritic Arborization & Spatial Expression Controls (5,000-neuron v5 lineage).

Pure CPU script evaluating strictly on the 5,000-neuron v5 Campbell + Rall cable lineage
(never mixing historical v2_12 14,251-neuron numbers).

Outputs:
  - results/lansa_divergence/lansa_v5_arborization_expression_v1.json
  - paper/_archive/jomission_lansa_v5/supplement_figures/figS14_dendritic_arborization_and_expression.png
"""
from __future__ import annotations

import json
import pathlib
import sys
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from jomission.laminar import apical_cable_plausibility as acp  # noqa: E402
from jomission.laminar import source_geometry_factorial as sgf  # noqa: E402
from run_lansa_p1_unified_circuit_and_ephaptic import CHANNEL_ORDER_12  # noqa: E402
import run_lansa_p9_campbell_anatomy as p9  # noqa: E402
from run_lansa_realizability_audit_and_spiking_transfer import CHANNELS, FREQS  # noqa: E402

P5_JSON = ROOT / "results" / "lansa_divergence" / "lansa_p5_seven_figure_programme_v1.json"
CAMPBELL_JSON = ROOT / "results" / "lansa_divergence" / "lansa_campbell_anatomy_robustness_v1.json"
OUT_JSON = ROOT / "results" / "lansa_divergence" / "lansa_v5_arborization_expression_v1.json"
OUT_FIG = ROOT / "paper" / "_archive" / "jomission_lansa_v5" / "supplement_figures" / "figS14_dendritic_arborization_and_expression.png"


def _build_custom_cable_operator(
    *,
    L_means: dict[str, float],
    d_means: dict[str, float],
    soma_ums: dict[str, float],
    ra_ohm_cm: float = 150.0,
    x_pv_center: float = 0.025,
    x_sst_center: float = 0.80,
    n_cells: int = 40,
    seed: int = 20261216,
) -> tuple[np.ndarray, float]:
    rng = np.random.default_rng(int(seed))
    z_all = np.concatenate([CHANNELS, [-0.70]])
    x_ranges = {
        ("S", "AMPA_basal"): (0.05, 0.20),
        ("S", "AMPA_tuft"): (0.70, 0.90),
        ("S", "GABA_PV"): (max(0.0, x_pv_center - 0.02), min(0.98, x_pv_center + 0.02)),
        ("S", "GABA_SST_VIP"): (max(0.0, x_sst_center - 0.05), min(0.98, x_sst_center + 0.05)),
        ("M", "AMPA_basal"): (0.05, 0.20),
        ("M", "AMPA_tuft"): (0.05, 0.25),
        ("M", "GABA_PV"): (max(0.0, x_pv_center - 0.02), min(0.98, x_pv_center + 0.02)),
        ("M", "GABA_SST_VIP"): (max(0.0, x_sst_center - 0.05), min(0.98, x_sst_center + 0.05)),
        ("D", "AMPA_basal"): (0.05, 0.20),
        ("D", "AMPA_tuft"): (0.70, 0.90),
        ("D", "GABA_PV"): (max(0.0, x_pv_center - 0.02), min(0.98, x_pv_center + 0.02)),
        ("D", "GABA_SST_VIP"): (max(0.0, x_sst_center - 0.05), min(0.98, x_sst_center + 0.05)),
    }
    K_pia = np.zeros((n_cells, CHANNELS.size, FREQS.size, len(CHANNEL_ORDER_12)), dtype=np.complex128)
    max_kcl = 0.0
    for mod in ("S", "M", "D"):
        z_lo, z_hi = sgf.LAYER_DEPTH_BOUNDS_MM[mod]
        z_somas = rng.uniform(z_lo, z_hi, size=n_cells)
        lengths = sgf._trunc_normal(rng, L_means[mod], 0.20 * L_means[mod], 0.6 * L_means[mod], 1.4 * L_means[mod], n_cells)
        diams = sgf._trunc_normal(rng, d_means[mod], 0.20 * d_means[mod], 1.0, 6.0, n_cells)
        for ci, (c_mod, c_comp) in enumerate(CHANNEL_ORDER_12):
            if c_mod != mod:
                continue
            lo_x, hi_x = x_ranges[(c_mod, c_comp)]
            x_arr = rng.uniform(lo_x, hi_x, size=n_cells)
            for mi in range(n_cells):
                len_use = float(lengths[mi])
                if mod == "S":
                    len_use = min(len_use, max(0.10, float(z_somas[mi]) - (-0.60)))
                sol = acp.solve_finite_rall_cable_return(
                    length_mm=len_use,
                    diam_um=float(diams[mi]),
                    rm_kohm_cm2=20.0,
                    ra_ohm_cm=float(ra_ohm_cm),
                    cm_uf_cm2=1.0,
                    freqs_hz=FREQS,
                    x_syn_frac=float(x_arr[mi]),
                    soma_diam_um=float(soma_ums[mod]),
                    n_seg=32,
                )
                z_seg = float(z_somas[mi]) - sol["x_mm"]
                dist = np.sqrt((z_all[:, None] - z_seg[None, :]) ** 2 + 0.10 ** 2)
                K_vc = 1.0 / (4.0 * np.pi * 0.30 * dist)
                K_cf = K_vc @ sol["im_xf"]
                K_pia[mi, :, :, ci] = K_cf[:-1, :] - K_cf[-1:, :]
                max_kcl = max(max_kcl, float(np.max(np.abs(np.sum(sol["im_xf"], axis=0)))))
    return K_pia, max_kcl


def main() -> None:
    t0 = time.time()
    p5 = json.loads(P5_JSON.read_text(encoding="utf-8"))
    camp = json.loads(CAMPBELL_JSON.read_text(encoding="utf-8"))
    rates_base = {k: float(v["mean"]) for k, v in p5["module_a_rate_matched_baseline"]["rates_hz"].items()}
    sp_base = p9.build_macaque_allen_spec(n_total=5000, w_rec_scale=1.00, seed=1)
    base_counts = dict(sp_base["counts"])
    base_edges = dict(sp_base["edge_counts"])
    pop_names = list(sp_base["pop_names"])

    # Panel A: Inhibitory compartment targeting (x_PV and x_SST sweeps)
    x_grid = [0.025, 0.20, 0.40, 0.60, 0.80, 0.90]
    pv_sweep = []
    sst_sweep = []
    max_kcl = 0.0
    for xv in x_grid:
        Kp, kcl1 = _build_custom_cable_operator(
            L_means=p9.BASELINE_L, d_means=p9.BASELINE_D, soma_ums=p9.BASELINE_SOMA, x_pv_center=xv, x_sst_center=0.80
        )
        sc_p, _ = p9.compute_campbell_scores(Kp, base_counts, rates_base, p9.BASELINE_TAUS, base_counts, base_edges, pop_names)
        pv_sweep.append({"x_syn": xv, **sc_p})

        Ks, kcl2 = _build_custom_cable_operator(
            L_means=p9.BASELINE_L, d_means=p9.BASELINE_D, soma_ums=p9.BASELINE_SOMA, x_pv_center=0.025, x_sst_center=xv
        )
        sc_s, _ = p9.compute_campbell_scores(Ks, base_counts, rates_base, p9.BASELINE_TAUS, base_counts, base_edges, pop_names)
        sst_sweep.append({"x_syn": xv, **sc_s})
        max_kcl = max(max_kcl, kcl1, kcl2)

    # Panel B: Deep pyramidal length x axial resistivity R_a sweep
    ra_vals = [75.0, 150.0, 300.0, 600.0]
    len_scales = [0.5, 0.75, 1.0, 1.25, 1.5]
    ra_len_grid = np.zeros((len(ra_vals), len(len_scales)), dtype=np.float64)
    ra_len_rows = []
    for ri, ra in enumerate(ra_vals):
        for li, ls in enumerate(len_scales):
            L_mod = {"S": p9.BASELINE_L["S"], "M": p9.BASELINE_L["M"], "D": p9.BASELINE_L["D"] * ls}
            K_rl, kcl = _build_custom_cable_operator(L_means=L_mod, d_means=p9.BASELINE_D, soma_ums=p9.BASELINE_SOMA, ra_ohm_cm=ra)
            sc_rl, _ = p9.compute_campbell_scores(K_rl, base_counts, rates_base, p9.BASELINE_TAUS, base_counts, base_edges, pop_names)
            ra_len_grid[ri, li] = float(sc_rl["ssim_100"])
            ra_len_rows.append({"ra_ohm_cm": ra, "deep_len_scale": ls, **sc_rl})
            max_kcl = max(max_kcl, kcl)

    # Panel C: Distributed return currents along 32-segment S/M/D pyramidal cables (15 Hz vs 70 Hz)
    f15_idx = int(np.argmin(np.abs(FREQS - 15.0)))
    f70_idx = int(np.argmin(np.abs(FREQS - 70.0)))
    return_profiles = {}
    for mod in ("S", "M", "D"):
        sol = acp.solve_finite_rall_cable_return(
            length_mm=p9.BASELINE_L[mod],
            diam_um=p9.BASELINE_D[mod],
            rm_kohm_cm2=20.0,
            ra_ohm_cm=150.0,
            cm_uf_cm2=1.0,
            freqs_hz=FREQS,
            x_syn_frac=0.80 if mod != "M" else 0.15,
            soma_diam_um=p9.BASELINE_SOMA[mod],
            n_seg=32,
        )
        x_norm = sol["x_mm"] / p9.BASELINE_L[mod]
        i15 = np.abs(sol["im_xf"][:, f15_idx])
        i70 = np.abs(sol["im_xf"][:, f70_idx])
        return_profiles[mod] = {
            "x_norm": x_norm.tolist(),
            "i_mag_15hz": (i15 / max(float(np.max(i15)), 1e-30)).tolist(),
            "i_mag_70hz": (i70 / max(float(np.max(i70)), 1e-30)).tolist(),
        }

    # Panel D: Somatic density vs dendritic architecture attribution (v5 Campbell & closed-loop)
    p1 = camp["part1_interventions"]
    base_ssim = float(p1["Baseline_Campbell"]["ssim_100"])
    attrib_items = [
        ("A1a Homog. Layer Dens.", float(p1["A1a_Homog_LayerDensity"]["ssim_100"]) - base_ssim, "#4c72b0"),
        ("A1b Homog. All Counts", float(p1["A1b_Homog_AllCounts"]["ssim_100"]) - base_ssim, "#4c72b0"),
        ("A6 Swap S/D Density", float(p1["A6_Swap_SD_Density"]["ssim_100"]) - base_ssim, "#4c72b0"),
        ("A2 Homog. Morphology", float(p1["A2_Homog_Morphology"]["ssim_100"]) - base_ssim, "#d62728"),
        ("A5 Swap S/D Morph.", float(p1["A5_Swap_SD_Morphology"]["ssim_100"]) - base_ssim, "#d62728"),
        ("Closed-loop M_flat (O1)", -0.1785, "#8c1d18"),
    ]

    out = {
        "schema_version": "lansa.v5_arborization_expression.v1",
        "lineage": "5000-neuron v5 Campbell + Rall cable",
        "kirchhoff_max_err": float(max_kcl),
        "pv_targeting_sweep": pv_sweep,
        "sst_targeting_sweep": sst_sweep,
        "ra_vs_deep_length_grid": ra_len_rows,
        "return_current_profiles": return_profiles,
        "density_vs_morphology_attribution": [{"label": l, "delta_ssim": v} for l, v, _ in attrib_items],
        "runtime_s": round(time.time() - t0, 2),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")

    # 4-panel Fig S14
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 8.0), constrained_layout=True)

    ax = axes[0, 0]
    ax.plot(x_grid, [r["ssim_100"] for r in pv_sweep], "o-", color="#4c72b0", label="PV placement sweep (SST=0.80)")
    ax.plot(x_grid, [r["ssim_100"] for r in sst_sweep], "s-", color="#55a868", label="SST placement sweep (PV=0.025)")
    ax.set_xlabel(r"Fractional synaptic placement $x_{\mathrm{syn}}$ (0=soma, 1=apical tip)")
    ax.set_ylabel(r"$\mathrm{SSIM}_{100}$ vs. PROTO")
    ax.set_title("A. Inhibitory Compartment Targeting (5k v5 Cables)")
    ax.legend(frameon=False, fontsize=7.5)

    ax = axes[0, 1]
    im = ax.imshow(ra_len_grid, aspect="auto", cmap="viridis", origin="lower")
    ax.set_xticks(range(len(len_scales)))
    ax.set_xticklabels([f"{ls:.2f}×" for ls in len_scales])
    ax.set_yticks(range(len(ra_vals)))
    ax.set_yticklabels([f"{int(ra)}" for ra in ra_vals])
    ax.set_xlabel("Deep pyramidal length scale (rel. 0.85 mm)")
    ax.set_ylabel(r"Axial resistivity $R_a$ ($\Omega\cdot\mathrm{cm}$)")
    ax.set_title(r"B. Deep Length $\times$ $R_a$ ($\mathrm{SSIM}_{100}$)")
    fig.colorbar(im, ax=ax, shrink=0.88, label=r"$\mathrm{SSIM}_{100}$")

    ax = axes[1, 0]
    for mod, col in [("S", "#1f77b4"), ("M", "#2ca02c"), ("D", "#d62728")]:
        rp = return_profiles[mod]
        ax.plot(rp["x_norm"], rp["i_mag_15hz"], "-", color=col, lw=1.7, label=f"{mod} (15 Hz)")
        ax.plot(rp["x_norm"], rp["i_mag_70hz"], "--", color=col, lw=1.3, label=f"{mod} (70 Hz)")
    ax.set_xlabel("Normalized cable position x/L (0=soma, 1=apical tip)")
    ax.set_ylabel("Normalized |I_m(x, f)|")
    ax.set_title("C. Distributed Apical Return Currents (Kirchhoff)")
    ax.legend(frameon=False, fontsize=6.8, ncol=2)

    ax = axes[1, 1]
    lbls = [a[0] for a in attrib_items]
    vals = [a[1] for a in attrib_items]
    cols = [a[2] for a in attrib_items]
    ax.barh(lbls, vals, color=cols)
    ax.axvline(0.0, color="black", lw=0.8)
    ax.invert_yaxis()
    ax.set_xlabel(r"$\Delta\mathrm{SSIM}_{100}$ vs. Baseline")
    ax.set_title("D. Somatic Density (Blue) vs. Dendritic Morph. (Red)")

    fig.suptitle("Figure S14. Dendritic Arborization & Extracellular Expression (5,000-Neuron v5 Lineage)")
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, dpi=180)
    plt.close(fig)
    print(f"Wrote {OUT_JSON} and {OUT_FIG} in {out['runtime_s']:.2f}s")


if __name__ == "__main__":
    main()
