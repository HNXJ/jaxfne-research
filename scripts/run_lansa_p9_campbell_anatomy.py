#!/usr/bin/env python3
"""Analytical Campbell Anatomical Sensitivity, Robustness & Cross-Area Dissection for LANSA v5.

Pure analytical / CPU script (no GPU simulations, no empirical LFP fitting).
Outputs:
  - results/lansa_divergence/lansa_campbell_anatomy_robustness_v1.json
  - paper/_archive/jomission_lansa_v5/figures/fig9_v5_campbell_anatomy_robustness.png
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import pathlib
import sys
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
import os as _os

for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
if _env_jaxfne := _os.environ.get("JAXFNE_REPO"):
    if _env_jaxfne not in sys.path:
        sys.path.append(_env_jaxfne)

from jomission.laminar import apical_cable_plausibility as acp  # noqa: E402
from jomission.laminar import emergence_adex as em  # noqa: E402
from jomission.laminar import source_geometry_factorial as sgf  # noqa: E402
from run_lansa_p1_unified_circuit_and_ephaptic import CHANNEL_ORDER_12, _ssim_2d  # noqa: E402
from run_lansa_p4_natural_emergent_motif import _score_map_with_gm50  # noqa: E402
from run_lansa_p5_full_programme import build_macaque_allen_spec  # noqa: E402
from run_lansa_realizability_audit_and_spiking_transfer import CHANNELS, FREQS, PROTO, _pearson  # noqa: E402

P5_JSON = ROOT / "results" / "lansa_divergence" / "lansa_p5_seven_figure_programme_v1.json"
TENSOR_JSON = ROOT / "results" / "anatomy" / "macaque_population_tensor.json"
LFP_Y_JSON = ROOT / "docs" / "laminar_motif" / "data" / "lansa_lfp_Y.json"

OUT_JSON = ROOT / "results" / "lansa_divergence" / "lansa_campbell_anatomy_robustness_v1.json"
OUT_FIG9 = ROOT / "paper" / "_archive" / "jomission_lansa_v5" / "figures" / "fig9_v5_campbell_anatomy_robustness.png"

BASELINE_L = {"S": 0.35, "M": 0.12, "D": 0.85}
BASELINE_D = {"S": 2.0, "M": 1.5, "D": 3.2}
BASELINE_SOMA = {"S": 16.0, "M": 14.0, "D": 22.0}

BASELINE_TAUS = {
    ("S", "AMPA_basal"): 2.0, ("S", "AMPA_tuft"): 2.0, ("S", "GABA_PV"): 4.0, ("S", "GABA_SST_VIP"): 15.0,
    ("M", "AMPA_basal"): 2.0, ("M", "AMPA_tuft"): 2.0, ("M", "GABA_PV"): 4.0, ("M", "GABA_SST_VIP"): 15.0,
    ("D", "AMPA_basal"): 2.0, ("D", "AMPA_tuft"): 2.0, ("D", "GABA_PV"): 8.0, ("D", "GABA_SST_VIP"): 15.0,
}


def build_cable_operator(
    *,
    L_means: dict[str, float],
    d_means: dict[str, float],
    soma_ums: dict[str, float],
    n_cells: int = 50,
    seed: int = 20261215,
) -> np.ndarray:
    """Build 12-channel pial-referenced Kirchhoff-conserving cable operator."""
    rng = np.random.default_rng(int(seed))
    z_all = np.concatenate([CHANNELS, [-0.70]])
    x_ranges = {
        ("S", "AMPA_basal"): (0.05, 0.20),
        ("S", "AMPA_tuft"): (0.70, 0.90),
        ("S", "GABA_PV"): (0.00, 0.05),
        ("S", "GABA_SST_VIP"): (0.65, 0.95),
        ("M", "AMPA_basal"): (0.05, 0.20),
        ("M", "AMPA_tuft"): (0.05, 0.25),
        ("M", "GABA_PV"): (0.00, 0.05),
        ("M", "GABA_SST_VIP"): (0.65, 0.95),
        ("D", "AMPA_basal"): (0.05, 0.20),
        ("D", "AMPA_tuft"): (0.70, 0.90),
        ("D", "GABA_PV"): (0.00, 0.05),
        ("D", "GABA_SST_VIP"): (0.65, 0.95),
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
                K_cf, sol = acp.build_cable_lfp_kernel(
                    z_contacts_mm=z_all,
                    z_soma_mm=float(z_somas[mi]),
                    length_mm=len_use,
                    diam_um=float(diams[mi]),
                    rm_kohm_cm2=20.0,
                    ra_ohm_cm=150.0,
                    cm_uf_cm2=1.0,
                    freqs_hz=FREQS,
                    x_syn_frac=float(x_arr[mi]),
                    soma_diam_um=float(soma_ums[mod]),
                    n_seg=32,
                    direction=-1.0,
                )
                max_kcl = max(max_kcl, float(sol["kirchhoff_err"]))
                K_pia[mi, :, :, ci] = K_cf[:-1, :] - K_cf[-1:, :]
    if max_kcl >= 1e-12:
        raise RuntimeError(f"Kirchhoff conservation violated: {max_kcl}")
    return K_pia


def compute_campbell_scores(
    K_pia: np.ndarray,
    counts: dict[str, int],
    rates_hz: dict[str, float],
    taus: dict[tuple[str, str], float],
    base_counts: dict[str, int],
    base_edges: dict[str, int],
    pop_names: list[str],
    w_rec_scale: float = 1.0,
    target_map: np.ndarray | None = None,
    charge_preserve_tau: bool = False,
) -> tuple[dict[str, float], np.ndarray]:
    """Evaluate exact analytical Campbell (rho=0) spectrum and SL metrics."""
    omega = 2.0 * math.pi * (FREQS / 1000.0)
    S_12 = np.zeros((FREQS.size, 12, 12), dtype=np.complex128)
    for ci, (lay, comp) in enumerate(CHANNEL_ORDER_12):
        n_post = max(1, int(counts[f"{lay}_E"]))
        tau = float(taus[(lay, comp)])
        dv = 58.0 if comp.startswith("AMPA") else 22.0
        psd_single_cell = np.zeros(FREQS.size, dtype=np.float64)
        for pname_pre in pop_names:
            lay_pre, ct_pre = pname_pre.split("_")
            if comp.startswith("AMPA") and ct_pre != "E":
                continue
            if comp == "GABA_PV" and ct_pre != "PV":
                continue
            if comp == "GABA_SST_VIP" and ct_pre not in ("SST", "VIP"):
                continue
            edge_key = f"{pname_pre}->{lay}_E"
            base_pre = max(1, int(base_counts[pname_pre]))
            base_post = max(1, int(base_counts[f"{lay}_E"]))
            k_in_base = float(base_edges.get(edge_key, 0)) / float(base_post)
            k_in = k_in_base * (float(counts[pname_pre]) / float(base_pre))
            if comp == "AMPA_tuft":
                if not (lay_pre == "S" and lay == "D"):
                    continue
                w_syn = 2.0 * w_rec_scale
            elif comp == "AMPA_basal":
                if lay_pre == "S" and lay == "D":
                    continue
                w_syn = 2.0 * w_rec_scale
            elif comp == "GABA_PV":
                w_syn = 5.0 * (8.0 / float(BASELINE_TAUS[(lay, "GABA_PV")])) * w_rec_scale
            elif ct_pre == "SST":
                w_syn = 5.0 * (8.0 / 15.0) * w_rec_scale
            else:
                w_syn = 5.0 * w_rec_scale
            r_pre = float(rates_hz[pname_pre])
            tau_pre = float(taus[(lay, "GABA_SST_VIP")]) * (8.0 / 15.0) if (ct_pre == "VIP" and not charge_preserve_tau) else tau
            if charge_preserve_tau and ct_pre == "PV":
                # Keep synaptic charge w * tau invariant when homogenizing kinetics
                tau_orig = float(BASELINE_TAUS[(lay, "GABA_PV")])
                w_syn = w_syn * (tau_orig / tau_pre)
            elif charge_preserve_tau and ct_pre == "SST":
                w_syn = w_syn * (15.0 / tau_pre)
            elif charge_preserve_tau and ct_pre == "VIP":
                w_syn = w_syn * (8.0 / tau_pre)
            elif charge_preserve_tau and ct_pre == "E":
                w_syn = w_syn * (2.0 / tau_pre)
            h2 = (w_syn * dv * tau_pre) ** 2 / (1.0 + (omega * tau_pre) ** 2)
            psd_single_cell += k_in * r_pre * h2
        S_12[:, ci, ci] = float(n_post) * psd_single_cell

    P_c = np.zeros((CHANNELS.size, FREQS.size), dtype=np.float64)
    for fi in range(FREQS.size):
        Kf = K_pia[:, :, fi, :]
        P_c[:, fi] = np.maximum(np.einsum("mci,ij,mcj->c", Kf, S_12[fi], Kf.conj()).real / float(K_pia.shape[0]), 0.0)
    R_c = P_c / np.maximum(np.max(P_c, axis=0, keepdims=True), 1e-30)

    f100 = (FREQS >= 4.0) & (FREQS <= 100.0)
    ref_map = PROTO if target_map is None else target_map
    Y100 = ref_map[:, f100] / np.maximum(np.max(ref_map[:, f100], axis=0, keepdims=True), 1e-30)

    ab_mask = (FREQS >= 10.0) & (FREQS <= 30.0)
    gm_mask = (FREQS >= 40.0) & (FREQS <= 100.0)
    s_mask = CHANNELS < -0.175
    d_mask = CHANNELS > 0.175

    # Column max-normalized profiles (R_c) vs ref_map
    r_ab_max_prof = np.mean(R_c[:, ab_mask], axis=1)
    r_gm_max_prof = np.mean(R_c[:, gm_mask], axis=1)
    y_ab_max_prof = np.mean(ref_map[:, ab_mask] / np.maximum(np.max(ref_map[:, ab_mask], axis=0, keepdims=True), 1e-30), axis=1)
    y_gm_max_prof = np.mean(ref_map[:, gm_mask] / np.maximum(np.max(ref_map[:, gm_mask], axis=0, keepdims=True), 1e-30), axis=1)

    # Column z-scored profiles (Z_c) vs ref_map
    mu_p = P_c.mean(axis=0, keepdims=True)
    sd_p = np.maximum(P_c.std(axis=0, keepdims=True), 1e-12)
    Z_c = (P_c - mu_p) / sd_p
    mu_y = ref_map.mean(axis=0, keepdims=True)
    sd_y = np.maximum(ref_map.std(axis=0, keepdims=True), 1e-12)
    Z_y = (ref_map - mu_y) / sd_y
    r_ab_z_prof = np.mean(Z_c[:, ab_mask], axis=1)
    r_gm_z_prof = np.mean(Z_c[:, gm_mask], axis=1)
    y_ab_z_prof = np.mean(Z_y[:, ab_mask], axis=1)
    y_gm_z_prof = np.mean(Z_y[:, gm_mask], axis=1)

    if target_map is None:
        sc = _score_map_with_gm50(P_c)
        sc["r_ab_zscore"] = float(sc["r_ab"])
        sc["r_gm40_zscore"] = float(sc["r_gm40"])
        sc["r_ab_maxnorm"] = float(_pearson(r_ab_max_prof, y_ab_max_prof))
        sc["r_gm40_maxnorm"] = float(_pearson(r_gm_max_prof, y_gm_max_prof))
    else:
        p_sup_ab = float(P_c[s_mask][:, ab_mask].mean())
        p_deep_ab = float(P_c[d_mask][:, ab_mask].mean())
        p_sup_gm = float(P_c[s_mask][:, gm_mask].mean())
        p_deep_gm = float(P_c[d_mask][:, gm_mask].mean())
        sc = {
            "r_ab": float(_pearson(r_ab_max_prof, y_ab_max_prof)),
            "r_gm40": float(_pearson(r_gm_max_prof, y_gm_max_prof)),
            "r_ab_maxnorm": float(_pearson(r_ab_max_prof, y_ab_max_prof)),
            "r_gm40_maxnorm": float(_pearson(r_gm_max_prof, y_gm_max_prof)),
            "r_ab_zscore": float(_pearson(r_ab_z_prof, y_ab_z_prof)),
            "r_gm40_zscore": float(_pearson(r_gm_z_prof, y_gm_z_prof)),
            "ds_ab": float(p_deep_ab / max(p_sup_ab, 1e-30)),
            "sd_gm40": float(p_sup_gm / max(p_deep_gm, 1e-30)),
        }

    sc["ssim_100"] = float(_ssim_2d(R_c[:, f100], Y100))
    sc["l2_err"] = float(np.sqrt(np.mean((R_c[:, f100] - Y100) ** 2)))

    # M_slope (outer-layer band-difference contrast) and z_cross
    r_ab_z = r_ab_max_prof
    r_gm_z = r_gm_max_prof
    sup_contrast = float(np.mean(r_gm_z[s_mask]) - np.mean(r_ab_z[s_mask]))
    deep_contrast = float(np.mean(r_ab_z[d_mask]) - np.mean(r_gm_z[d_mask]))
    sc["M_slope"] = 0.5 * (sup_contrast + deep_contrast)

    diff = r_ab_z - r_gm_z
    z_cross = float("nan")
    best_dist = 1e9
    for idx in range(len(CHANNELS) - 1):
        d0, d1 = diff[idx], diff[idx + 1]
        if (d0 <= 0.0 <= d1) or (d1 <= 0.0 <= d0):
            frac = 0.0 if abs(d1 - d0) < 1e-12 else abs(d0) / abs(d1 - d0)
            zc = float(CHANNELS[idx] + frac * (CHANNELS[idx + 1] - CHANNELS[idx]))
            if abs(zc) < best_dist:
                best_dist = abs(zc)
                z_cross = zc
    sc["z_cross_mm"] = z_cross if not math.isnan(z_cross) else None
    return sc, R_c


def _area_counts_from_tensor(area_obj: dict[str, Any], n_total: int = 5000) -> dict[str, int]:
    """Map 6-layer Chen 2023 simplex into S (L2/3), M (L4), D (L5/6) counts summing to n_total."""
    layer_map = {"S": ["L2", "L3"], "M": ["L4"], "D": ["L5", "L6"]}
    raw: dict[str, float] = {}
    for lay, src_layers in layer_map.items():
        for ct in ("E", "PV", "SST", "VIP"):
            val = 0.0
            for sl in src_layers:
                lobj = area_obj["layers_6"][sl]
                share = float(lobj["derived_neuronal_share_of_area"])
                simp = lobj["derived_neuronal_simplex"]
                val += share * float(simp[ct])
            raw[f"{lay}_{ct}"] = max(val, 1e-6)
    tot = sum(raw.values())
    counts = {k: max(1, int(round(n_total * v / tot))) for k, v in raw.items()}
    # Adjust S_E to match exact n_total
    diff = n_total - sum(counts.values())
    counts["S_E"] += diff
    return counts


def _eval_one_draw(args_tuple: tuple[Any, ...]) -> dict[str, float]:
    (
        di,
        sd_mult,
        ls,
        lm,
        ld,
        tau_mult,
        rate_mult_s,
        rate_mult_m,
        rate_mult_d,
        base_counts,
        rates_base,
        base_edges,
        pop_names,
    ) = args_tuple
    cnt_d = dict(base_counts)
    base_sd = sum(base_counts[f"S_{ct}"] for ct in ("E", "PV", "SST", "VIP")) / sum(
        base_counts[f"D_{ct}"] for ct in ("E", "PV", "SST", "VIP")
    )
    rel_sd = sd_mult / base_sd
    for ct in ("E", "PV", "SST", "VIP"):
        cnt_d[f"S_{ct}"] = max(1, int(round(base_counts[f"S_{ct}"] * math.sqrt(rel_sd))))
        cnt_d[f"D_{ct}"] = max(1, int(round(base_counts[f"D_{ct}"] / math.sqrt(rel_sd))))
    K_d = build_cable_operator(
        L_means={"S": ls, "M": lm, "D": ld},
        d_means=BASELINE_D,
        soma_ums=BASELINE_SOMA,
        n_cells=20,
        seed=20261216 + di,
    )
    taus_d = {k: float(v * tau_mult) for k, v in BASELINE_TAUS.items()}
    rates_d = {}
    for k, v in rates_base.items():
        mult = rate_mult_s if k.startswith("S_") else (rate_mult_m if k.startswith("M_") else rate_mult_d)
        rates_d[k] = float(v * mult)
    sc_d, _ = compute_campbell_scores(K_d, cnt_d, rates_d, taus_d, base_counts, base_edges, pop_names)
    return sc_d


def main() -> None:
    t0 = time.time()
    p5 = json.loads(P5_JSON.read_text(encoding="utf-8"))
    rates_base = {k: float(v["mean"]) for k, v in p5["module_a_rate_matched_baseline"]["rates_hz"].items()}
    sp_base = build_macaque_allen_spec(n_total=5000, w_rec_scale=1.00, seed=1)
    base_counts = dict(sp_base["counts"])
    base_edges = dict(sp_base["edge_counts"])
    pop_names = list(sp_base["pop_names"])

    K_base = build_cable_operator(L_means=BASELINE_L, d_means=BASELINE_D, soma_ums=BASELINE_SOMA)
    K_homog = build_cable_operator(
        L_means={"S": 0.50, "M": 0.50, "D": 0.50},
        d_means={"S": 2.4, "M": 2.4, "D": 2.4},
        soma_ums={"S": 17.0, "M": 17.0, "D": 17.0},
    )
    K_swap = build_cable_operator(
        L_means={"S": 0.85, "M": 0.12, "D": 0.35},
        d_means={"S": 3.2, "M": 1.5, "D": 2.0},
        soma_ums={"S": 22.0, "M": 14.0, "D": 16.0},
    )

    # Part 1: Single-factor anatomical interventions
    sc_base, _ = compute_campbell_scores(K_base, base_counts, rates_base, BASELINE_TAUS, base_counts, base_edges, pop_names)

    # A1a: Equalize total neuron count per layer (5000/3) preserving within-layer cell-type shares
    counts_a1a: dict[str, int] = {}
    for lay in ("S", "M", "D"):
        lay_tot = sum(base_counts[f"{lay}_{ct}"] for ct in ("E", "PV", "SST", "VIP"))
        for ct in ("E", "PV", "SST", "VIP"):
            counts_a1a[f"{lay}_{ct}"] = max(1, int(round((5000.0 / 3.0) * base_counts[f"{lay}_{ct}"] / lay_tot)))

    # A1b: Equalize all 12 population counts across S/M/D (mean across layers per cell type)
    counts_a1b: dict[str, int] = {}
    for ct in ("E", "PV", "SST", "VIP"):
        mean_ct = int(round(sum(base_counts[f"{lay}_{ct}"] for lay in ("S", "M", "D")) / 3.0))
        for lay in ("S", "M", "D"):
            counts_a1b[f"{lay}_{ct}"] = max(1, mean_ct)

    # A3: Charge-preserving uniform kinetics (tau = 5.0 ms)
    taus_a3 = {k: 5.0 for k in BASELINE_TAUS}

    # A4a: Equalize firing rates across S/M/D per cell type
    rates_a4a: dict[str, float] = {}
    for ct in ("E", "PV", "SST", "VIP"):
        m_r = float(np.mean([rates_base[f"{lay}_{ct}"] for lay in ("S", "M", "D")]))
        for lay in ("S", "M", "D"):
            rates_a4a[f"{lay}_{ct}"] = m_r

    # A4b: Uniform firing rate across all 12 populations
    mean_all_r = float(np.mean(list(rates_base.values())))
    rates_a4b = {k: mean_all_r for k in rates_base}

    # A6: Swap S and D counts
    counts_a6 = dict(base_counts)
    for ct in ("E", "PV", "SST", "VIP"):
        counts_a6[f"S_{ct}"], counts_a6[f"D_{ct}"] = base_counts[f"D_{ct}"], base_counts[f"S_{ct}"]

    interventions_spec = [
        ("Baseline_Campbell", K_base, base_counts, rates_base, BASELINE_TAUS, False),
        ("A1a_Homog_LayerDensity", K_base, counts_a1a, rates_base, BASELINE_TAUS, False),
        ("A1b_Homog_AllCounts", K_base, counts_a1b, rates_base, BASELINE_TAUS, False),
        ("A2_Homog_Morphology", K_homog, base_counts, rates_base, BASELINE_TAUS, False),
        ("A3_Homog_Kinetics", K_base, base_counts, rates_base, taus_a3, True),
        ("A4a_Homog_LayerRates", K_base, base_counts, rates_a4a, BASELINE_TAUS, False),
        ("A4b_Uniform_AllRates", K_base, base_counts, rates_a4b, BASELINE_TAUS, False),
        ("A5_Swap_SD_Morphology", K_swap, base_counts, rates_base, BASELINE_TAUS, False),
        ("A6_Swap_SD_Density", K_base, counts_a6, rates_base, BASELINE_TAUS, False),
    ]

    part1 = {}
    for name, K_op, cnt, rts, ts, cp in interventions_spec:
        sc, _ = compute_campbell_scores(K_op, cnt, rts, ts, base_counts, base_edges, pop_names, charge_preserve_tau=cp)
        part1[name] = {
            **sc,
            "delta_r_ab": float(sc["r_ab"] - sc_base["r_ab"]),
            "delta_r_gm40": float(sc["r_gm40"] - sc_base["r_gm40"]),
            "delta_ssim_100": float(sc["ssim_100"] - sc_base["ssim_100"]),
            "delta_M_slope": float(sc["M_slope"] - sc_base["M_slope"]),
        }

    # Part 2: Joint physiological uncertainty sweep (N_draw = 250)
    n_draws = 250
    rng = np.random.default_rng(20261216)
    draw_args = []
    for di in range(n_draws):
        draw_args.append(
            (
                di,
                float(rng.uniform(0.8, 2.2)),
                float(rng.uniform(0.25, 0.45)),
                float(rng.uniform(0.08, 0.20)),
                float(rng.uniform(0.65, 1.05)),
                float(rng.uniform(0.7, 1.4)),
                float(rng.uniform(0.6, 1.6)),
                float(rng.uniform(0.6, 1.6)),
                float(rng.uniform(0.6, 1.6)),
                base_counts,
                rates_base,
                base_edges,
                pop_names,
            )
        )
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        draw_rows = list(ex.map(_eval_one_draw, draw_args))

    def _stats(arr: list[float]) -> dict[str, float]:
        a = np.asarray(arr, dtype=np.float64)
        return {
            "median": float(np.median(a)),
            "q25": float(np.percentile(a, 25)),
            "q75": float(np.percentile(a, 75)),
            "p05": float(np.percentile(a, 5)),
            "p95": float(np.percentile(a, 95)),
        }

    pass_joint_pos = sum(1 for r in draw_rows if r["r_ab"] > 0.0 and r["r_gm40"] > 0.0) / n_draws
    pass_joint_03 = sum(1 for r in draw_rows if r["r_ab"] > 0.3 and r["r_gm40"] > 0.3) / n_draws
    pass_slope_pos = sum(1 for r in draw_rows if r["M_slope"] > 0.0) / n_draws
    pass_zcross = sum(1 for r in draw_rows if r["z_cross_mm"] is not None and -0.35 <= r["z_cross_mm"] <= 0.30) / n_draws
    pass_ds_ab_gt_1 = sum(1 for r in draw_rows if r["ds_ab"] > 1.0) / n_draws
    pass_sd_gm_gt_1 = sum(1 for r in draw_rows if r["sd_gm40"] > 1.0) / n_draws
    pass_direct_joint = sum(1 for r in draw_rows if r["ds_ab"] > 1.0 and r["sd_gm40"] > 1.0) / n_draws

    part2 = {
        "n_draws": n_draws,
        "seed": 20261216,
        "sampling_spec": {
            "distribution": "independent_uniform",
            "sd_density_ratio": [0.8, 2.2],
            "L_S_mm": [0.25, 0.45],
            "L_M_mm": [0.08, 0.20],
            "L_D_mm": [0.65, 1.05],
            "tau_multiplier": [0.7, 1.4],
            "layer_rate_multipliers_S_M_D": [0.6, 1.6],
            "n_cells_per_layer_per_draw": 20,
        },
        "pass_fractions": {
            "r_ab_gt_0_and_r_gm40_gt_0": float(pass_joint_pos),
            "r_ab_gt_0p3_and_r_gm40_gt_0p3": float(pass_joint_03),
            "M_slope_gt_0": float(pass_slope_pos),
            "z_cross_in_m0p35_to_p0p30": float(pass_zcross),
            "ds_ab_gt_1": float(pass_ds_ab_gt_1),
            "sd_gm40_gt_1": float(pass_sd_gm_gt_1),
            "direct_polarity_ds_gt_1_and_sd_gt_1": float(pass_direct_joint),
        },
        "r_ab": _stats([r["r_ab"] for r in draw_rows]),
        "r_gm40": _stats([r["r_gm40"] for r in draw_rows]),
        "ssim_100": _stats([r["ssim_100"] for r in draw_rows]),
        "M_slope": _stats([r["M_slope"] for r in draw_rows]),
        "ds_ab": _stats([r["ds_ab"] for r in draw_rows]),
        "sd_gm40": _stats([r["sd_gm40"] for r in draw_rows]),
        "draw_points": [[float(r["r_ab"]), float(r["r_gm40"]), float(r["ssim_100"])] for r in draw_rows],
    }

    # Part 3: Independent 9-area zero-fit cross-area prediction
    tensor = json.loads(TENSOR_JSON.read_text(encoding="utf-8"))["areas"]
    lfp_y = json.loads(LFP_Y_JSON.read_text(encoding="utf-8"))
    y_areas = lfp_y["axes"]["areas"]
    y_data = np.asarray(lfp_y["Y"], dtype=np.float64)  # (21, 150, 11)

    area_mapping = {
        "V1": ["V1"],
        "V3": ["V3d", "V3v"],
        "V4": ["V4", "V4v"],
        "MT": ["MT"],
        "MST": ["MST"],
        "LIP": ["LIPd", "LIPv"],
        "TEO": ["TEO"],
        "8A": ["8Ad", "8Av"],
        "PFC": ["46d", "46v"],
    }

    per_area = {}
    pred_maps = {}
    emp_maps = {}
    for area, t_keys in area_mapping.items():
        # Average normalized counts across sub-parcels if multiple
        c_sum: dict[str, float] = {k: 0.0 for k in base_counts}
        for tk in t_keys:
            ac = _area_counts_from_tensor(tensor[tk], n_total=5000)
            for k, v in ac.items():
                c_sum[k] += float(v) / float(len(t_keys))
        cnt_area = {k: max(1, int(round(v))) for k, v in c_sum.items()}
        a_idx = y_areas.index(area)
        emp_map = y_data[:, :, a_idx]
        sc_a, R_a = compute_campbell_scores(K_base, cnt_area, rates_base, BASELINE_TAUS, base_counts, base_edges, pop_names, target_map=emp_map)
        per_area[area] = {**sc_a, "S_over_D_ratio": float(sum(cnt_area[f"S_{c}"] for c in ("E", "PV", "SST", "VIP")) / sum(cnt_area[f"D_{c}"] for c in ("E", "PV", "SST", "VIP")))}
        pred_maps[area] = R_a
        emp_maps[area] = emp_map

    # Matched vs off-diagonal SSIM_100
    f100 = (FREQS >= 4.0) & (FREQS <= 100.0)
    matched_ssims = []
    offdiag_ssims = []
    area_names = list(area_mapping.keys())
    for a1 in area_names:
        R1 = pred_maps[a1][:, f100]
        for a2 in area_names:
            Y2 = emp_maps[a2][:, f100] / np.maximum(np.max(emp_maps[a2][:, f100], axis=0, keepdims=True), 1e-30)
            val = float(_ssim_2d(R1, Y2))
            if a1 == a2:
                matched_ssims.append(val)
            else:
                offdiag_ssims.append(val)

    # Common-V1-anatomy baseline: evaluate frozen V1 Chen2023 map against each area's empirical LFP
    _, R_v1_common = compute_campbell_scores(K_base, base_counts, rates_base, BASELINE_TAUS, base_counts, base_edges, pop_names)
    ab_mask_c = (FREQS >= 10.0) & (FREQS <= 30.0)
    gm_mask_c = (FREQS >= 40.0) & (FREQS <= 100.0)
    v1_ab_prof = np.mean(R_v1_common[:, ab_mask_c], axis=1)
    v1_gm_prof = np.mean(R_v1_common[:, gm_mask_c], axis=1)
    common_v1_ssims = []
    common_v1_rabs = []
    common_v1_rgms = []
    for a in area_names:
        Ya = emp_maps[a]
        Y_f100 = Ya[:, f100] / np.maximum(np.max(Ya[:, f100], axis=0, keepdims=True), 1e-30)
        y_ab_p = np.mean(Ya[:, ab_mask_c] / np.maximum(np.max(Ya[:, ab_mask_c], axis=0, keepdims=True), 1e-30), axis=1)
        y_gm_p = np.mean(Ya[:, gm_mask_c] / np.maximum(np.max(Ya[:, gm_mask_c], axis=0, keepdims=True), 1e-30), axis=1)
        c_ssim = float(_ssim_2d(R_v1_common[:, f100], Y_f100))
        c_rab = float(_pearson(v1_ab_prof, y_ab_p))
        c_rgm = float(_pearson(v1_gm_prof, y_gm_p))
        per_area[a]["common_v1_ssim_100"] = c_ssim
        per_area[a]["common_v1_r_ab"] = c_rab
        per_area[a]["common_v1_r_gm40"] = c_rgm
        common_v1_ssims.append(c_ssim)
        common_v1_rabs.append(c_rab)
        common_v1_rgms.append(c_rgm)

    part3 = {
        "n_areas": len(area_names),
        "areas": per_area,
        "matched_mean_ssim_100": float(np.mean(matched_ssims)),
        "offdiag_mean_ssim_100": float(np.mean(offdiag_ssims)),
        "matched_minus_offdiag_ssim_100": float(np.mean(matched_ssims) - np.mean(offdiag_ssims)),
        "matched_mean_r_ab": float(np.mean([per_area[a]["r_ab"] for a in area_names])),
        "matched_mean_r_gm40": float(np.mean([per_area[a]["r_gm40"] for a in area_names])),
        "common_v1_mean_ssim_100": float(np.mean(common_v1_ssims)),
        "common_v1_mean_r_ab": float(np.mean(common_v1_rabs)),
        "common_v1_mean_r_gm40": float(np.mean(common_v1_rgms)),
        "area_specific_minus_common_v1_ssim_100": float(np.mean(matched_ssims) - np.mean(common_v1_ssims)),
    }

    out = {
        "schema_version": "lansa.campbell_anatomy_robustness.v1",
        "runtime_s": round(time.time() - t0, 2),
        "part1_interventions": part1,
        "part2_uncertainty_sweep": part2,
        "part3_cross_area_zero_fit": part3,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    plot_fig9(out)
    print(
        f"DONE in {time.time() - t0:.2f}s | Baseline SSIM={sc_base['ssim_100']:+.3f} | "
        f"Joint>0={100*pass_joint_pos:.1f}% | 9-area mean SSIM={part3['matched_mean_ssim_100']:+.3f}",
        flush=True,
    )


def plot_fig9(out: dict[str, Any]) -> None:
    part1 = out["part1_interventions"]
    sc_base = part1["Baseline_Campbell"]
    part2 = out["part2_uncertainty_sweep"]
    part3 = out["part3_cross_area_zero_fit"]
    per_area = part3["areas"]
    area_names = list(per_area.keys())
    n_draws = int(part2["n_draws"])
    pass_joint_pos = float(part2["pass_fractions"]["r_ab_gt_0_and_r_gm40_gt_0"])
    draw_pts = part2["draw_points"]

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.2), dpi=220)
    plt.subplots_adjust(hspace=0.35, wspace=0.46)

    # Panel A: Two-population crossover parameter space & band-specific wedge
    ax = axes[0, 0]
    tau_ratio = np.linspace(0.15, 0.98, 300)  # tau_S / tau_D
    # Band-specific example: f_ab = 30 Hz, f_gm = 40 Hz, tau_D = 15 ms -> tau_S = tau_ratio * 15 ms
    w_ab = 2.0 * math.pi * 0.030  # rad/ms
    w_gm = 2.0 * math.pi * 0.040
    tau_d_ex = 15.0
    tau_s_arr = tau_ratio * tau_d_ex
    lo_band = (1.0 + (w_gm * tau_s_arr) ** 2) / (1.0 + (w_gm * tau_d_ex) ** 2)
    hi_band = (1.0 + (w_ab * tau_s_arr) ** 2) / (1.0 + (w_ab * tau_d_ex) ** 2)
    ax.fill_between(tau_ratio, tau_ratio ** 2, 1.0, color="#dbeafe", alpha=0.85, label=r"$\Omega_{\mathrm{SL}}$ (crossover $>0$)")
    ax.fill_between(tau_ratio, lo_band, np.minimum(1.0, hi_band), color="#2563eb", alpha=0.45, label=r"$\Omega_{\mathrm{SL}}(30,40\mathrm{\ Hz}\mid\tau_D=15\mathrm{\ ms})$")
    ax.plot(tau_ratio, tau_ratio ** 2, "k--", lw=1.2, label=r"$A_S/A_D = (\tau_S/\tau_D)^2$")
    ax.axhline(1.0, color="k", lw=1.0)
    ax.set_xlim(0.15, 0.98)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel(r"Time-constant ratio $\tau_S / \tau_D$")
    ax.set_ylabel(r"DC power ratio $A_S / A_D$")
    ax.set_title("A. Nonoscillatory Crossover Region (Thm T6–T7)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8, loc="upper left", frameon=True)

    # Panel B: Single-factor anatomical interventions (delta SSIM_100 & delta r_gm40)
    ax = axes[0, 1]
    labels_b = [
        ("A1a Homog. Layer Dens.", "A1a_Homog_LayerDensity"),
        ("A1b Homog. All Counts", "A1b_Homog_AllCounts"),
        ("A2 Homog. Morphology", "A2_Homog_Morphology"),
        ("A3 Homog. Kinetics", "A3_Homog_Kinetics"),
        ("A4a Homog. Layer Rates", "A4a_Homog_LayerRates"),
        ("A4b Uniform All Rates", "A4b_Uniform_AllRates"),
        ("A5 Swap S/D Morph.", "A5_Swap_SD_Morphology"),
        ("A6 Swap S/D Density", "A6_Swap_SD_Density"),
    ]
    y_pos = np.arange(len(labels_b))
    d_ssim = [part1[k]["delta_ssim_100"] for _, k in labels_b]
    colors_b = ["#dc2626" if v < -0.05 else ("#2563eb" if v > 0.02 else "#64748b") for v in d_ssim]
    ax.barh(y_pos, d_ssim, color=colors_b, height=0.62)
    ax.axvline(0.0, color="k", lw=1.0)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([lbl for lbl, _ in labels_b], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel(r"$\Delta \mathrm{SSIM}_{100}$ vs. Baseline Campbell")
    ax.set_title("B. Single-Factor Anatomical Interventions", fontsize=10.5, fontweight="bold")

    # Panel C: 250-draw physiological uncertainty sweep
    ax = axes[1, 0]
    r_ab_vals = [p[0] for p in draw_pts]
    r_gm_vals = [p[1] for p in draw_pts]
    ssim_vals = [p[2] for p in draw_pts]
    sc_plot = ax.scatter(r_ab_vals, r_gm_vals, c=ssim_vals, cmap="viridis", s=18, alpha=0.82, edgecolors="none")
    ax.axvline(0.0, color="k", ls="--", lw=0.9)
    ax.axhline(0.0, color="k", ls="--", lw=0.9)
    ax.scatter([sc_base["r_ab"]], [sc_base["r_gm40"]], color="red", s=65, marker="*", zorder=5, label="Baseline")
    cb = fig.colorbar(sc_plot, ax=ax, shrink=0.88)
    cb.set_label(r"$\mathrm{SSIM}_{100}$", fontsize=8.5)
    ax.set_xlabel(r"$r_{\alpha\beta}$ (10–30 Hz)")
    ax.set_ylabel(r"$r_{\gamma 40}$ (40–100 Hz)")
    ax.set_title(f"C. {n_draws}-Draw Physiological Sweep ({100*pass_joint_pos:.1f}% joint $>0$)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8, loc="lower left")

    # Panel D: 9-area zero-fit cross-area prediction
    ax = axes[1, 1]
    x_a = np.arange(len(area_names))
    w = 0.27
    ax.bar(x_a - w, [per_area[a]["r_ab"] for a in area_names], width=w, label=r"$r_{\alpha\beta}$", color="#2563eb")
    ax.bar(x_a, [per_area[a]["r_gm40"] for a in area_names], width=w, label=r"$r_{\gamma 40}$", color="#dc2626")
    ax.bar(x_a + w, [per_area[a]["ssim_100"] for a in area_names], width=w, label=r"$\mathrm{SSIM}_{100}$", color="#16a34a")
    ax.axhline(0.0, color="k", lw=0.9)
    ax.set_xticks(x_a)
    ax.set_xticklabels(area_names, fontsize=8.5, rotation=20)
    ax.set_ylabel("Score vs. area empirical LFP")
    ax.set_title("D. 9-Area Zero-Fit Cross-Area Prediction", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8, loc="lower right", ncol=3)

    fig.savefig(OUT_FIG9, bbox_inches="tight", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Campbell anatomical sensitivity & robustness for LANSA v5")
    parser.add_argument("--plot-only", action="store_true", help="Regenerate Fig 9 from existing JSON")
    args = parser.parse_args()
    if args.plot_only:
        plot_fig9(json.loads(OUT_JSON.read_text(encoding="utf-8")))
    else:
        main()
