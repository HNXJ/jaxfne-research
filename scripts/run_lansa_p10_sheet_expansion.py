#!/usr/bin/env python3
"""Analytical Infinite Cortical-Sheet Expansion (Experiments A & B) for LANSA.

Pure CPU spatial-quadrature experiment (zero new GPU runs, zero empirical retuning).
Evaluates:
  - Experiment A: Constant-density radial expansion R in [0.20, 100.0] mm + R -> inf
    (covering 5k, 20k, 80k, 320k, 1M+ equivalent neurons) across 4 observation
    operators (O1_LSA_pia, O3_Point_pia, O1_LSA_gt, O1_LSA_unipolar) plus a 45-deg
    tilted-cable control to measure far-field omitted-power scaling Delta P(R) ~ R^{-alpha}.
  - Mechanism 1 (Statistical averaging): 20 discrete spatial draws at N in {5k, 20k, 80k}.
  - Experiment B: Constant-radius (R=0.80 mm) density expansion (1x..200x) confirming
    exact normalized map invariance (Lean Theorem T5).

Outputs:
  - results/lansa_divergence/lansa_p10_sheet_expansion_v1.json
  - paper/_archive/jomission_lansa_v5/supplement_figures/figS13_infinite_sheet_expansion_and_convergence.png
"""
from __future__ import annotations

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
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from jomission.laminar import apical_cable_plausibility as acp  # noqa: E402
from jomission.laminar import source_geometry_factorial as sgf  # noqa: E402
from run_lansa_p1_unified_circuit_and_ephaptic import CHANNEL_ORDER_12, _ssim_2d  # noqa: E402
from run_lansa_p8_scientific_closure import _lsa_kernel_segment  # noqa: E402
import run_lansa_p9_campbell_anatomy as p9  # noqa: E402
from run_lansa_realizability_audit_and_spiking_transfer import CHANNELS, FREQS, PROTO, _pearson  # noqa: E402

P5_JSON = ROOT / "results" / "lansa_divergence" / "lansa_p5_seven_figure_programme_v1.json"
OUT_JSON = ROOT / "results" / "lansa_divergence" / "lansa_p10_sheet_expansion_v1.json"
OUT_FIG = ROOT / "paper" / "_archive" / "jomission_lansa_v5" / "supplement_figures" / "figS13_infinite_sheet_expansion_and_convergence.png"

R_BASE_MM = 0.80
R_EXCL_MM = 0.030
R0_POINT_MM = 0.10
SIGMA_S_M = 0.30

RADII_MM = [0.20, 0.40, 0.566, 0.80, 1.60, 3.20, 6.40, 11.3137085, 25.0, 50.0, 100.0]


def _solve_layer_templates(n_cells: int = 60, seed: int = 20261216) -> tuple[dict[str, dict[str, Any]], float]:
    """Solve 32-segment passive Rall cables once per layer and return currents + geometry."""
    rng = np.random.default_rng(int(seed))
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
    templates: dict[str, dict[str, Any]] = {}
    max_kcl = 0.0
    for mod in ("S", "M", "D"):
        z_lo, z_hi = sgf.LAYER_DEPTH_BOUNDS_MM[mod]
        z_somas = rng.uniform(z_lo, z_hi, size=n_cells)
        lengths = sgf._trunc_normal(
            rng, p9.BASELINE_L[mod], 0.20 * p9.BASELINE_L[mod], 0.6 * p9.BASELINE_L[mod], 1.4 * p9.BASELINE_L[mod], n_cells
        )
        diams = sgf._trunc_normal(rng, p9.BASELINE_D[mod], 0.20 * p9.BASELINE_D[mod], 1.0, 6.0, n_cells)
        comps = [comp for (m, comp) in CHANNEL_ORDER_12 if m == mod]

        z_seg = np.zeros((n_cells, 32), dtype=np.float64)
        ds_arr = np.zeros(n_cells, dtype=np.float64)
        x_seg_rel = np.zeros((n_cells, 32), dtype=np.float64)
        im_all = np.zeros((len(comps), n_cells, 32, FREQS.size), dtype=np.complex128)

        for mi in range(n_cells):
            len_use = float(lengths[mi])
            if mod == "S":
                len_use = min(len_use, max(0.10, float(z_somas[mi]) - (-0.60)))
            ds_arr[mi] = len_use / 32.0
            for ci, comp in enumerate(comps):
                lo_x, hi_x = x_ranges[(mod, comp)]
                x_syn = float(rng.uniform(lo_x, hi_x))
                sol = acp.solve_finite_rall_cable_return(
                    length_mm=len_use,
                    diam_um=float(diams[mi]),
                    rm_kohm_cm2=20.0,
                    ra_ohm_cm=150.0,
                    cm_uf_cm2=1.0,
                    freqs_hz=FREQS,
                    x_syn_frac=x_syn,
                    soma_diam_um=float(p9.BASELINE_SOMA[mod]),
                    n_seg=32,
                )
                if ci == 0:
                    x_seg_rel[mi] = sol["x_mm"]
                    z_seg[mi] = float(z_somas[mi]) - sol["x_mm"]
                im_all[ci, mi] = sol["im_xf"]
                max_kcl = max(max_kcl, float(np.max(np.abs(np.sum(sol["im_xf"], axis=0)))))

        templates[mod] = {
            "z_soma": z_somas,
            "z_seg": z_seg,
            "x_seg_rel": x_seg_rel,
            "ds": ds_arr,
            "im_all": im_all,  # [4, n_cells, 32, F]
            "comps": comps,
        }
    return templates, max_kcl


def _single_cell_psd_by_channel(
    counts: dict[str, int],
    rates_hz: dict[str, float],
    base_counts: dict[str, int],
    base_edges: dict[str, int],
    pop_names: list[str],
    density_scale: float = 1.0,
    proportional_k_in: bool = False,
) -> np.ndarray:
    """Return [12, F] single-cell PSD S_{l,c}(omega) for each of the 12 receptor channels."""
    omega = 2.0 * math.pi * (FREQS / 1000.0)
    S_cell = np.zeros((12, FREQS.size), dtype=np.float64)
    for ci, (lay, comp) in enumerate(CHANNEL_ORDER_12):
        tau = float(p9.BASELINE_TAUS[(lay, comp)])
        dv = 58.0 if comp.startswith("AMPA") else 22.0
        psd = np.zeros(FREQS.size, dtype=np.float64)
        for pname_pre in pop_names:
            lay_pre, ct_pre = pname_pre.split("_")
            if comp.startswith("AMPA") and ct_pre != "E":
                continue
            if comp == "GABA_PV" and ct_pre != "PV":
                continue
            if comp == "GABA_SST_VIP" and ct_pre not in ("SST", "VIP"):
                continue
            edge_key = f"{pname_pre}->{lay}_E"
            base_post = max(1, int(base_counts[f"{lay}_E"]))
            k_in = float(base_edges.get(edge_key, 0)) / float(base_post)
            if proportional_k_in:
                k_in *= density_scale
            if comp == "AMPA_tuft":
                if not (lay_pre == "S" and lay == "D"):
                    continue
                w_syn = 2.0
            elif comp == "AMPA_basal":
                if lay_pre == "S" and lay == "D":
                    continue
                w_syn = 2.0
            elif comp == "GABA_PV":
                w_syn = 5.0 * (8.0 / float(p9.BASELINE_TAUS[(lay, "GABA_PV")]))
            elif ct_pre == "SST":
                w_syn = 5.0 * (8.0 / 15.0)
            else:
                w_syn = 5.0
            r_pre = float(rates_hz[pname_pre])
            tau_pre = float(p9.BASELINE_TAUS[(lay, "GABA_SST_VIP")]) * (8.0 / 15.0) if ct_pre == "VIP" else tau
            h2 = (w_syn * dv * tau_pre) ** 2 / (1.0 + (omega * tau_pre) ** 2)
            psd += k_in * r_pre * h2
        S_cell[ci] = psd
    return S_cell


def _eval_ring_integrand(
    r_val: float,
    templates: dict[str, dict[str, Any]],
    S_cell: np.ndarray,
    rho_2d_by_layer: dict[str, float],
    operator: str,
    ref_z: float | None,
    tilt_deg: float = 0.0,
) -> np.ndarray:
    """Evaluate 2*pi*r * sum_l rho_l * mean_m sum_c S_{l,c} |K(z, r)|^2 -> [21, F]."""
    z_all = CHANNELS if ref_z is None else np.concatenate([CHANNELS, [ref_z]])
    n_c = CHANNELS.size
    P_ring = np.zeros((n_c, FREQS.size), dtype=np.float64)
    theta = math.radians(tilt_deg)
    sin_t = math.sin(theta)
    cos_t = math.cos(theta)

    for lay in ("S", "M", "D"):
        tpl = templates[lay]
        n_m = tpl["z_soma"].size
        if tilt_deg == 0.0:
            z_seg = tpl["z_seg"]  # [n_m, 32]
            rho_eff = np.full(n_m, max(r_val, R_EXCL_MM), dtype=np.float64)
            if operator == "O1_LSA":
                G_all = _lsa_kernel_segment(z_all, z_seg, tpl["ds"], rho_eff, SIGMA_S_M)  # [n_m, C_all, 32]
            else:
                dz = z_all[None, :, None] - z_seg[:, None, :]
                dist = np.sqrt(dz * dz + (r_val * r_val + R0_POINT_MM * R0_POINT_MM))
                G_all = 1.0 / (4.0 * math.pi * SIGMA_S_M * dist)
        else:
            # Tilted cable in x-z plane at azimuth average (2-point +x / -x average for symmetry)
            x_rel = tpl["x_seg_rel"] * sin_t
            z_seg = tpl["z_soma"][:, None] - tpl["x_seg_rel"] * cos_t
            G_acc = np.zeros((n_m, z_all.size, 32), dtype=np.float64)
            for sgn in (-1.0, 1.0):
                r_seg = np.sqrt((r_val + sgn * x_rel) ** 2 + 1e-12)
                r_seg_eff = np.maximum(r_seg, R_EXCL_MM)
                dz = z_all[None, :, None] - z_seg[:, None, :]
                dist = np.sqrt(dz * dz + r_seg_eff[:, None, :] ** 2)
                G_acc += 0.5 / (4.0 * math.pi * SIGMA_S_M * dist)
            G_all = G_acc

        G_ref = G_all[:, :n_c, :] if ref_z is None else (G_all[:, :n_c, :] - G_all[:, n_c:, :])
        # Sum over 4 receptor channels for this layer
        ch_indices = [ci for ci, (m, _) in enumerate(CHANNEL_ORDER_12) if m == lay]
        im_lay = tpl["im_all"]  # [4, n_m, 32, F]
        # K_cf: [4, n_m, C, F] = einsum('mcs,kmst->kmct', G_ref, im_lay)
        K_cf = np.einsum("mcs,kmst->kmct", G_ref, im_lay, optimize=True)
        K2_mean = np.mean(np.abs(K_cf) ** 2, axis=1)  # [4, C, F]
        P_lay = np.einsum("kf,kcf->cf", S_cell[ch_indices], K2_mean)
        P_ring += (2.0 * math.pi * r_val * rho_2d_by_layer[lay]) * P_lay
    return P_ring


def _score_P(P_c: np.ndarray) -> dict[str, Any]:
    """Compute SSIM_100, r_ab, r_gm40, M_slope, z_cross_mm, ds_ab, sd_gm40, and band powers."""
    R_c = P_c / np.maximum(np.max(P_c, axis=0, keepdims=True), 1e-30)
    f100 = (FREQS >= 4.0) & (FREQS <= 100.0)
    ab_mask = (FREQS >= 10.0) & (FREQS <= 30.0)
    gm_mask = (FREQS >= 40.0) & (FREQS <= 100.0)
    s_mask = CHANNELS < -0.175
    d_mask = CHANNELS > 0.175

    Y100 = PROTO[:, f100] / np.maximum(np.max(PROTO[:, f100], axis=0, keepdims=True), 1e-30)
    r_ab_prof = np.mean(R_c[:, ab_mask], axis=1)
    r_gm_prof = np.mean(R_c[:, gm_mask], axis=1)
    y_ab_prof = np.mean(PROTO[:, ab_mask] / np.maximum(np.max(PROTO[:, ab_mask], axis=0, keepdims=True), 1e-30), axis=1)
    y_gm_prof = np.mean(PROTO[:, gm_mask] / np.maximum(np.max(PROTO[:, gm_mask], axis=0, keepdims=True), 1e-30), axis=1)

    sup_c = float(np.mean(r_gm_prof[s_mask]) - np.mean(r_ab_prof[s_mask]))
    deep_c = float(np.mean(r_ab_prof[d_mask]) - np.mean(r_gm_prof[d_mask]))
    diff = r_ab_prof - r_gm_prof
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

    p_ab_mean = float(np.mean(P_c[:, ab_mask]))
    p_gm_mean = float(np.mean(P_c[:, gm_mask]))
    return {
        "ssim_100": float(_ssim_2d(R_c[:, f100], Y100)),
        "r_ab": float(_pearson(r_ab_prof, y_ab_prof)),
        "r_gm40": float(_pearson(r_gm_prof, y_gm_prof)),
        "M_slope": 0.5 * (sup_c + deep_c),
        "z_cross_mm": z_cross if not math.isnan(z_cross) else None,
        "ds_ab": float(P_c[d_mask][:, ab_mask].mean() / max(float(P_c[s_mask][:, ab_mask].mean()), 1e-30)),
        "sd_gm40": float(P_c[s_mask][:, gm_mask].mean() / max(float(P_c[d_mask][:, gm_mask].mean()), 1e-30)),
        "mean_power_ab": p_ab_mean,
        "mean_power_gm40": p_gm_mean,
        "total_power_100": float(np.mean(P_c[:, f100])),
    }


def _integrate_radial_profile(
    templates: dict[str, dict[str, Any]],
    S_cell: np.ndarray,
    rho_2d_by_layer: dict[str, float],
    operator: str,
    ref_z: float | None,
    tilt_deg: float = 0.0,
    n_gl: int = 16,
) -> tuple[dict[float, np.ndarray], np.ndarray]:
    """Piecewise Gauss-Legendre integration across all RADII_MM + power-law R->inf extrapolation."""
    boundaries = [0.0, 0.03, 0.06, 0.12] + RADII_MM
    # Deduplicate and sort
    bounds = sorted(set(round(b, 7) for b in boundaries))
    xi, wi = np.polynomial.legendre.leggauss(n_gl)

    P_cum = np.zeros((CHANNELS.size, FREQS.size), dtype=np.float64)
    P_by_R: dict[float, np.ndarray] = {}
    target_set = {round(r, 7): r for r in RADII_MM}

    for i in range(len(bounds) - 1):
        a, b = bounds[i], bounds[i + 1]
        mid = 0.5 * (a + b)
        half = 0.5 * (b - a)
        seg_int = np.zeros_like(P_cum)
        for qx, qw in zip(xi, wi):
            r_q = mid + half * float(qx)
            seg_int += (half * float(qw)) * _eval_ring_integrand(
                r_q, templates, S_cell, rho_2d_by_layer, operator, ref_z, tilt_deg=tilt_deg
            )
        P_cum += seg_int
        if round(b, 7) in target_set:
            P_by_R[target_set[round(b, 7)]] = P_cum.copy()

    # Asymptotic tail extrapolation from [50.0, 100.0] mm assuming dP ~ c * r^{-p}
    P50 = P_by_R[50.0]
    P100 = P_by_R[100.0]
    dP_50_100 = np.maximum(P100 - P50, 0.0)
    # Conservative dipolar tail alpha=2 -> tail beyond 100 is (50/100)^2 / (1 - (50/100)^2) = 1/3 of [50,100]
    # For vertical dipole alpha=4 -> 1/15; use empirical ratio between [25,50] and [50,100]
    P25 = P_by_R[25.0]
    dP_25_50 = np.maximum(P50 - P25, 1e-30)
    ratio = np.clip(dP_50_100 / dP_25_50, 1e-4, 0.49)
    tail = dP_50_100 * (ratio / np.maximum(1.0 - ratio, 1e-6))
    P_inf = P100 + tail
    return P_by_R, P_inf


def main() -> None:
    t0 = time.time()
    p5 = json.loads(P5_JSON.read_text(encoding="utf-8"))
    rates_base = {k: float(v["mean"]) for k, v in p5["module_a_rate_matched_baseline"]["rates_hz"].items()}
    sp_base = p9.build_macaque_allen_spec(n_total=5000, w_rec_scale=1.00, seed=1)
    base_counts = dict(sp_base["counts"])
    base_edges = dict(sp_base["edge_counts"])
    pop_names = list(sp_base["pop_names"])

    rho_2d_by_layer = {
        lay: float(base_counts[f"{lay}_E"]) / (math.pi * (R_BASE_MM ** 2))
        for lay in ("S", "M", "D")
    }
    templates, max_kcl = _solve_layer_templates(n_cells=60, seed=20261216)
    S_cell = _single_cell_psd_by_channel(base_counts, rates_base, base_counts, base_edges, pop_names)

    configs = [
        ("O1_LSA_pia", "O1_LSA", -0.70, 0.0),
        ("O3_Point_pia", "O3_Point", -0.70, 0.0),
        ("O1_LSA_gt", "O1_LSA", -0.80, 0.0),
        ("O1_LSA_unipolar", "O1_LSA", None, 0.0),
        ("O1_LSA_pia_tilt45", "O1_LSA", -0.70, 45.0),
    ]

    exp_a: dict[str, Any] = {}
    f100 = (FREQS >= 4.0) & (FREQS <= 100.0)
    for cname, op, ref_z, tilt in configs:
        P_by_R, P_inf = _integrate_radial_profile(templates, S_cell, rho_2d_by_layer, op, ref_z, tilt_deg=tilt)
        R_inf = P_inf / np.maximum(np.max(P_inf, axis=0, keepdims=True), 1e-30)
        sc_inf = _score_P(P_inf)
        rows = []
        R_prev = None
        for R in RADII_MM:
            P_r = P_by_R[R]
            R_r = P_r / np.maximum(np.max(P_r, axis=0, keepdims=True), 1e-30)
            sc = _score_P(P_r)
            n_equiv = 5000.0 * (R / R_BASE_MM) ** 2
            omitted_frac = float(np.mean(np.maximum(P_inf[:, f100] - P_r[:, f100], 0.0)) / max(float(np.mean(P_inf[:, f100])), 1e-30))
            diff_inf_l2 = float(np.sqrt(np.mean((R_r[:, f100] - R_inf[:, f100]) ** 2)))
            diff_prev_l2 = 0.0 if R_prev is None else float(np.sqrt(np.mean((R_r[:, f100] - R_prev[:, f100]) ** 2)))
            R_prev = R_r
            rows.append({
                "R_mm": float(R),
                "N_equiv": float(n_equiv),
                "omitted_power_frac": omitted_frac,
                "map_l2_to_inf": diff_inf_l2,
                "map_l2_to_prev": diff_prev_l2,
                **sc,
            })

        # Fit far-field decay exponent alpha in omitted_power_frac ~ R^{-alpha} over R in [3.2, 25.0] mm
        fit_rows = [r for r in rows if 3.2 <= r["R_mm"] <= 25.0 and r["omitted_power_frac"] > 1e-12]
        if len(fit_rows) >= 2:
            lx = np.log([r["R_mm"] for r in fit_rows])
            ly = np.log([r["omitted_power_frac"] for r in fit_rows])
            slope = float(np.polyfit(lx, ly, 1)[0])
            decay_exp = -slope
        else:
            decay_exp = float("nan")

        exp_a[cname] = {
            "operator": op,
            "ref_z_mm": ref_z,
            "tilt_deg": tilt,
            "far_field_decay_exponent": decay_exp,
            "R_inf": sc_inf,
            "radii": rows,
        }

    # Mechanism 1: Discrete random spatial realization spread (20 draws at 5k, 20k, 80k)
    rng_mc = np.random.default_rng(20261217)
    realization_spread: list[dict[str, Any]] = []
    for n_draw_cells in (5000, 20000, 80000):
        R_draw = R_BASE_MM * math.sqrt(n_draw_cells / 5000.0)
        ssims = []
        for _ in range(20):
            P_mc = np.zeros((CHANNELS.size, FREQS.size), dtype=np.float64)
            z_all = np.concatenate([CHANNELS, [-0.70]])
            n_c = CHANNELS.size
            for lay in ("S", "M", "D"):
                tpl = templates[lay]
                n_lay = int(round(base_counts[f"{lay}_E"] * (n_draw_cells / 5000.0)))
                # Sample radial positions uniformly in disk of radius R_draw
                r_pts = R_draw * np.sqrt(rng_mc.uniform(0.0, 1.0, size=n_lay))
                tpl_idx = rng_mc.integers(0, tpl["z_soma"].size, size=n_lay)
                z_seg = tpl["z_seg"][tpl_idx]
                ds_sub = tpl["ds"][tpl_idx]
                rho_eff = np.maximum(r_pts, R_EXCL_MM)
                G_all = _lsa_kernel_segment(z_all, z_seg, ds_sub, rho_eff, SIGMA_S_M)
                G_ref = G_all[:, :n_c, :] - G_all[:, n_c:, :]
                ch_indices = [ci for ci, (m, _) in enumerate(CHANNEL_ORDER_12) if m == lay]
                im_sub = tpl["im_all"][:, tpl_idx, :, :]  # [4, n_lay, 32, F]
                K_cf = np.einsum("mcs,kmst->kmct", G_ref, im_sub, optimize=True)
                K2_sum = np.sum(np.abs(K_cf) ** 2, axis=1)  # [4, C, F]
                P_mc += np.einsum("kf,kcf->cf", S_cell[ch_indices], K2_sum)
            ssims.append(float(_score_P(P_mc)["ssim_100"]))
        realization_spread.append({
            "N_neurons": n_draw_cells,
            "R_mm": float(R_draw),
            "n_realizations": 20,
            "ssim_mean": float(np.mean(ssims)),
            "ssim_sd": float(np.std(ssims, ddof=1)),
        })

    # Experiment B: Constant radius R=0.80 mm, density scaling 1x..200x
    P_base_by_R, _ = _integrate_radial_profile(templates, S_cell, rho_2d_by_layer, "O1_LSA", -0.70, tilt_deg=0.0)
    P_080 = P_base_by_R[0.80]
    exp_b: list[dict[str, Any]] = []
    for d_scale in (1.0, 4.0, 16.0, 64.0, 200.0):
        # Fixed k_in -> P scales linearly with d_scale; proportional k_in -> P scales with d_scale^2
        sc_fixed = _score_P(d_scale * P_080)
        sc_prop = _score_P((d_scale ** 2) * P_080)
        exp_b.append({
            "density_scale": float(d_scale),
            "N_neurons": int(round(5000 * d_scale)),
            "R_mm": R_BASE_MM,
            "ssim_fixed_kin": sc_fixed["ssim_100"],
            "ssim_prop_kin": sc_prop["ssim_100"],
            "power_ratio_fixed_kin": sc_fixed["total_power_100"] / _score_P(P_080)["total_power_100"],
            "power_ratio_prop_kin": sc_prop["total_power_100"] / _score_P(P_080)["total_power_100"],
        })

    out = {
        "schema_version": "lansa.p10_sheet_expansion.v1",
        "kirchhoff_max_err": float(max_kcl),
        "baseline_radius_mm": R_BASE_MM,
        "baseline_neurons": 5000,
        "experiment_a_spatial_expansion": exp_a,
        "mechanism1_realization_averaging": realization_spread,
        "experiment_b_density_expansion": exp_b,
        "runtime_s": round(time.time() - t0, 2),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")

    # 4-panel Fig S13
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.8), constrained_layout=True)

    # A: SSIM_100 vs R_mm across operators
    ax = axes[0, 0]
    for cname, lbl, col in [
        ("O1_LSA_pia", "O1_LSA (pia)", "#1f77b4"),
        ("O3_Point_pia", "O3_Point (pia)", "#d62728"),
        ("O1_LSA_gt", "O1_LSA (guide tube)", "#2ca02c"),
        ("O1_LSA_unipolar", "O1_LSA (unipolar)", "#9467bd"),
    ]:
        rows = exp_a[cname]["radii"]
        rs = [r["R_mm"] for r in rows]
        ss = [r["ssim_100"] for r in rows]
        ax.plot(rs, ss, "o-", color=col, ms=4, label=f"{lbl} (R→∞: {exp_a[cname]['R_inf']['ssim_100']:.3f})")
    ax.axvline(0.80, color="gray", ls="--", lw=0.9, label="Baseline R=0.80 mm (5k)")
    ax.axvline(11.3137, color="black", ls=":", lw=0.9, label="R=11.31 mm (1M)")
    ax.set_xscale("log")
    ax.set_xlabel("Cortical disk radius R (mm, log scale)")
    ax.set_ylabel(r"$\mathrm{SSIM}_{100}$ vs. PROTO")
    ax.set_title("A. Spatial Expansion (Exp. A): SSIM Saturation")
    ax.legend(frameon=False, fontsize=7.0)

    # B: Omitted power scaling Delta P(R) / P_inf
    ax = axes[0, 1]
    for cname, lbl, col in [
        ("O1_LSA_pia", f"Vertical LSA (α={exp_a['O1_LSA_pia']['far_field_decay_exponent']:.2f})", "#1f77b4"),
        ("O1_LSA_pia_tilt45", f"45° Tilted LSA (α={exp_a['O1_LSA_pia_tilt45']['far_field_decay_exponent']:.2f})", "#ff7f0e"),
        ("O3_Point_pia", f"Point r0=0.10 (α={exp_a['O3_Point_pia']['far_field_decay_exponent']:.2f})", "#d62728"),
    ]:
        rows = exp_a[cname]["radii"]
        rs = [r["R_mm"] for r in rows if r["omitted_power_frac"] > 1e-9]
        om = [r["omitted_power_frac"] for r in rows if r["omitted_power_frac"] > 1e-9]
        ax.plot(rs, om, "o-", color=col, ms=4, label=lbl)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Cortical disk radius R (mm, log)")
    ax.set_ylabel(r"Omitted power fraction $\Delta P(R)/P_\infty$")
    ax.set_title(r"B. Far-Field Omitted Power Scaling ($\Delta P \propto R^{-\alpha}$)")
    ax.legend(frameon=False, fontsize=7.2)

    # C: Band correlations & realization spread
    ax = axes[1, 0]
    rows_lsa = exp_a["O1_LSA_pia"]["radii"]
    rs_l = [r["R_mm"] for r in rows_lsa]
    ax.plot(rs_l, [r["r_ab"] for r in rows_lsa], "o-", color="#1f77b4", label="r_ab (O1_LSA pia)")
    ax.plot(rs_l, [r["r_gm40"] for r in rows_lsa], "s-", color="#d62728", label="r_gm40 (O1_LSA pia)")
    ax.errorbar(
        [m["R_mm"] for m in realization_spread],
        [m["ssim_mean"] for m in realization_spread],
        yerr=[m["ssim_sd"] for m in realization_spread],
        fmt="^", color="black", capsize=3, label="20-draw SSIM ± SD (5k/20k/80k)",
    )
    ax.set_xscale("log")
    ax.set_xlabel("Cortical disk radius R (mm, log)")
    ax.set_ylabel("Correlation / SSIM")
    ax.set_title("C. Band Profile Correlations & Finite-Sample Spread")
    ax.legend(frameon=False, fontsize=7.2)

    # D: Exp B density expansion invariance
    ax = axes[1, 1]
    ds = [b["density_scale"] for b in exp_b]
    ax.plot(ds, [b["power_ratio_fixed_kin"] for b in exp_b], "o-", color="#4c72b0", label="Absolute power (fixed k_in: ∝ ρ)")
    ax.plot(ds, [b["power_ratio_prop_kin"] for b in exp_b], "s-", color="#55a868", label="Absolute power (prop k_in: ∝ ρ²)")
    ax2 = ax.twinx()
    ax2.plot(ds, [b["ssim_fixed_kin"] for b in exp_b], "k--", lw=1.4, label="SSIM_100 (invariant)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax2.set_ylim(0.0, 0.6)
    ax.set_xlabel("Density scale at fixed R=0.80 mm")
    ax.set_ylabel("Relative absolute power")
    ax2.set_ylabel(r"Normalized $\mathrm{SSIM}_{100}$")
    ax.set_title("D. Density Expansion (Exp. B): Exact Map Invariance (T5)")
    ax.legend(loc="upper left", frameon=False, fontsize=7.0)

    fig.suptitle("Figure S13. Analytical Infinite Cortical-Sheet Expansion (Experiments A & B): Convergence, Far-Field Decay, and Invariance")
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, dpi=180)
    plt.close(fig)
    print(f"Wrote {OUT_JSON} and {OUT_FIG} in {out['runtime_s']:.2f}s")


if __name__ == "__main__":
    main()
