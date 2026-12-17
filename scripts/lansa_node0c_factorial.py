#!/usr/bin/env python3
"""Node 0c: Prospective Orthogonal Operator-Factorization Factorial.

Factorizes Y(omega) = -R L G_ax A(omega)^{-1} J(omega) across 5 orthogonal operator factors:
  T (4): D_GABA_SST relative targeting (distal_apical, proximal_apical, somatic, basal)
  K (3): D_GABA_SST causal kinetics tau_sst (8.0, 15.0, 30.0 ms, DC-conserving)
  G (3): Axial resistivity R_a (75.0, 150.0, 300.0 Ohm*cm; G_ax proportional to 1/R_a)
  M (4): Qualified deep pyramidal morphology (L5E_mean, L5E_j4a, L5E_oi15rpy4, L6E_51-2a)
  R (3): Independently supported reference (unipolar_inf, ref_guide_tube_200um, ref_pia_0um)
Plus a 36-cell companion all-layer SST sub-grid (T_all x K_all x R).

Zero real-trajectory execution on import; main() executes only upon Auth N0c authorization.
Writes results/lansa_nulls/node0c_factorial/summary.json when executed.
"""
from __future__ import annotations

import gc
import importlib
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

hc = importlib.import_module("jaxfne.fields.hagen2016_cells")
klfp = importlib.import_module("jaxfne.fields.kernel_lfp")

import e2_motif_figure as mf  # noqa: E402
import e2_scorer as sc  # noqa: E402
import lansa_forward_lfp_route_a as ra  # noqa: E402
import lansa_node0_qual as n0q  # noqa: E402
import lansa_node0_replay as n0r  # noqa: E402
import lansa_node0b_source_decomp as n0b  # noqa: E402
import lansa_nulls_rws_scan as rws  # noqa: E402
import pve_kin_1b_stage1_analyze as s1  # noqa: E402

OUT_JSON = ROOT / "results" / "lansa_nulls" / "node0c_factorial" / "summary.json"

T_LEVELS = ("distal_apical", "proximal_apical", "somatic", "basal")
K_LEVELS = (8.0, 15.0, 30.0)
G_LEVELS = (75.0, 150.0, 300.0)
M_LEVELS = ("L5E_mean", "L5E_j4a", "L5E_oi15rpy4", "L6E_51-2a")
R_LEVELS = ("unipolar_inf", "ref_guide_tube_200um", "ref_pia_0um")

PRIMARY_FACTORS = ("T_targeting", "K_kinetics", "G_axial", "M_morphology", "R_reference")
COMPANION_FACTORS = ("T_all_targeting", "K_all_kinetics", "R_reference")

FREQS = sc.F.astype(np.float64)
B_AB = (FREQS >= 10.0) & (FREQS <= 30.0)
B_GM = (FREQS >= 50.0) & (FREQS <= 150.0)
MID_SEL = (mf.CHANNELS >= -0.2) & (mf.CHANNELS <= 0.0)
TGT_AB = sc.PROTO[:, B_AB].mean(axis=1)
TGT_GM = sc.PROTO[:, B_GM].mean(axis=1)

TAU_SST_BASE_MS = 15.0


def build_single_hagen_profile_cell(
    profile_name: str,
    layer_name: str,
    target_bounds_um=n0q.TARGET_BOUNDS_HAGEN_1750,
    *,
    merge: int = 1,
) -> klfp.CableCell:
    """Build a single reduced Hagen 2016 profile cell mapped onto target_bounds_um."""
    if profile_name == "L5E_mean":
        return hc.hagen2016_cell("L5E", target_bounds_um, merge=merge)
    if profile_name not in hc.PROFILES:
        raise ValueError(f"Unknown Hagen profile {profile_name!r}")
    if layer_name not in hc._LAYER_INDEX:
        raise ValueError(f"Unknown layer {layer_name!r}")

    prof = hc.PROFILES[profile_name]
    tb = np.asarray(target_bounds_um, dtype=np.float64)
    s_len = float(prof["soma_length_um"])
    s_diam = float(prof["soma_diam_um"])
    li = hc._LAYER_INDEX[layer_name]
    src_soma = 0.5 * (hc.SOURCE_BOUNDS_UM[li] + hc.SOURCE_BOUNDS_UM[li + 1])
    soma = float(hc._map(np.array(src_soma), hc.SOURCE_BOUNDS_UM, tb))
    half = 0.5 * s_len
    branches = []
    for key, sign in (("up", -1.0), ("down", 1.0)):
        area = np.asarray(prof[f"{key}_area_um2"], dtype=np.float64)
        d32 = np.asarray(prof[f"{key}_rall_d32"], dtype=np.float64)
        if merge != 1:
            n = len(area) // merge * merge
            rest = len(area) - n
            if rest:
                area = np.concatenate([area[:n].reshape(-1, merge).sum(1), [area[n:].sum()]])
                d32 = np.concatenate([d32[:n].reshape(-1, merge).mean(1), [d32[n:].mean()]])
                far = np.concatenate([np.arange(1, n // merge + 1) * merge, [n + rest]]) * hc.BIN_UM
            else:
                area = area.reshape(-1, merge).sum(1)
                d32 = d32.reshape(-1, merge).mean(1)
                far = np.arange(1, n // merge + 1) * merge * hc.BIN_UM
        else:
            far = np.arange(1, len(area) + 1) * hc.BIN_UM
        edges = hc._map(src_soma + sign * (half + far), hc.SOURCE_BOUNDS_UM, tb)
        edges = np.concatenate([[soma + sign * half], edges])
        branches.append({"edges_um": edges, "area_um2": area, "diam_um": d32 ** (2.0 / 3.0)})
    return klfp.profile_cell(soma, s_diam, s_len, branches)


def targeting_weights(cell: klfp.CableCell, target_mode: str) -> np.ndarray:
    """Return pairwise-disjoint, area-weighted, unit-sum compartment weights for target_mode."""
    soma_z = float(cell.mid[0])
    lo = float(min(cell.z0.min(), cell.z1.min()))
    hi_distal = lo + max(80.0, 0.25 * (soma_z - lo))
    idx = np.arange(cell.n_comp)

    if target_mode == "distal_apical":
        w = klfp.synapse_weights_in_depth_range(cell, lo, hi_distal)
    elif target_mode == "proximal_apical":
        w_dist = klfp.synapse_weights_in_depth_range(cell, lo, hi_distal)
        hi_prox = soma_z - 0.15 * (soma_z - lo)
        mask = (idx > 0) & (cell.mid < soma_z) & (cell.mid <= hi_prox) & (w_dist == 0.0)
        if not np.any(mask):
            raise RuntimeError(f"Empty proximal_apical mask for cell n_comp={cell.n_comp}")
        w = np.where(mask, cell.area_cm2, 0.0)
        w = w / w.sum()
    elif target_mode == "somatic":
        w = np.zeros(cell.n_comp, dtype=np.float64)
        w[0] = 1.0
    elif target_mode == "basal":
        mask = (idx > 0) & (cell.mid > soma_z)
        if not np.any(mask):
            raise RuntimeError(f"Empty basal mask for cell n_comp={cell.n_comp}")
        w = np.where(mask, cell.area_cm2, 0.0)
        w = w / w.sum()
    else:
        raise ValueError(f"Unknown target_mode {target_mode!r}")

    if not np.all(w >= 0.0) or abs(float(w.sum()) - 1.0) >= 1e-14:
        raise RuntimeError(f"Invalid targeting weights for {target_mode}: sum={w.sum():.16f}")
    return w


def kinetics_filter_ratio(
    freqs_hz: np.ndarray,
    tau_base_ms: float = TAU_SST_BASE_MS,
    tau_new_ms: float = TAU_SST_BASE_MS,
) -> np.ndarray:
    """Return DC-conserving causal exponential filter ratio F(omega) = (1+i*om*tau_base)/(1+i*om*tau_new)."""
    omega = 2.0 * np.pi * np.asarray(freqs_hz, dtype=np.float64) * 1e-3
    return (1.0 + 1j * omega * float(tau_base_ms)) / (1.0 + 1j * omega * float(tau_new_ms))


def _solve_cell_transfer(
    cell: klfp.CableCell,
    w: np.ndarray,
    ra_ohm_cm: float,
    radius_um: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Return (K_unipolar [21, F], K_gt200 [21, F], K_pia0 [21, F], max_kirchhoff_err)."""
    kw = dict(
        cm_uF_cm2=n0q.PASSIVE_CANON["cm_uF_cm2"],
        rm_ohm_cm2=n0q.PASSIVE_CANON["rm_ohm_cm2"],
        ra_ohm_cm=float(ra_ohm_cm),
        radius_um=float(radius_um),
        n_radii=32,
        sigma_S_m=n0q.SIGMA_E,
        min_distance_um=10.0,
    )
    K_uni, ke1 = n0q.build_hagen_transfer_kernel(cell, w, n0q.Z_CONTACTS_BELOW_PIA_UM, FREQS, **kw)
    K_gt, ke2 = n0q.build_hagen_transfer_kernel(cell, w, np.array([-200.0], dtype=np.float64), FREQS, **kw)
    K_p0, ke3 = n0q.build_hagen_transfer_kernel(cell, w, np.array([0.0], dtype=np.float64), FREQS, **kw)
    max_kirch = max(ke1, ke2, ke3)
    if max_kirch >= 1e-12:
        raise RuntimeError(f"Kirchhoff violation in Node 0c solve: {max_kirch:.3e}")
    return K_uni, K_uni - K_gt, K_uni - K_p0, max_kirch


def build_node0c_kernels() -> tuple[dict[str, np.ndarray], dict]:
    """Build primary (4,3,3,4,3,21,150,9) and companion (4,3,3,21,150,9) kernel arrays."""
    cells_base = {
        mod: hc.hagen2016_cell(n0r.POP_BY_MODULE[mod], n0q.TARGET_BOUNDS_HAGEN_1750, merge=1)
        for mod in ra.MODULES
    }
    deep_cells = {
        "L5E_mean": cells_base["D"],
        "L5E_j4a": build_single_hagen_profile_cell("L5E_j4a", "L5"),
        "L5E_oi15rpy4": build_single_hagen_profile_cell("L5E_oi15rpy4", "L5"),
        "L6E_51-2a": build_single_hagen_profile_cell("L6E_51-2a.CNG", "L6"),
    }

    max_kirch = 0.0
    # Cache fixed S and M kernels by (ra_ohm_cm, r_idx) and (mod, rec)
    fixed_sm: dict[tuple[float, str, str], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for ra_val in G_LEVELS:
        for mod in ("S", "M"):
            rad = n0r.RADII_EPH1[mod]
            cell = cells_base[mod]
            for rec in ra.RECEPTORS:
                w = n0q._hagen_synapse_weights(cell, n0r.POP_BY_MODULE[mod], rec)
                Ku, Kgt, Kp0, ke = _solve_cell_transfer(cell, w, ra_val, rad)
                max_kirch = max(max_kirch, ke)
                fixed_sm[(ra_val, mod, rec)] = (Ku, Kgt, Kp0)

    # Cache D AMPA/PV by (ra_ohm_cm, m_name, rec)
    deep_fixed: dict[tuple[float, str, str], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for ra_val in G_LEVELS:
        rad = n0r.RADII_EPH1["D"]
        for m_name, cell in deep_cells.items():
            pop_lbl = "L6E" if m_name.startswith("L6") else "L5E"
            for rec in ("AMPA", "GABA_PV"):
                w = n0q._hagen_synapse_weights(cell, pop_lbl, rec)
                Ku, Kgt, Kp0, ke = _solve_cell_transfer(cell, w, ra_val, rad)
                max_kirch = max(max_kirch, ke)
                deep_fixed[(ra_val, m_name, rec)] = (Ku, Kgt, Kp0)

    # Cache D_GABA_SST by (t_name, ra_ohm_cm, m_name)
    deep_sst: dict[tuple[str, float, str], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for t_name in T_LEVELS:
        for ra_val in G_LEVELS:
            for m_name, cell in deep_cells.items():
                w = targeting_weights(cell, t_name)
                Ku, Kgt, Kp0, ke = _solve_cell_transfer(cell, w, ra_val, n0r.RADII_EPH1["D"])
                max_kirch = max(max_kirch, ke)
                deep_sst[(t_name, ra_val, m_name)] = (Ku, Kgt, Kp0)

    k_filters = {tau: kinetics_filter_ratio(FREQS, TAU_SST_BASE_MS, tau) for tau in K_LEVELS}

    nT, nK, nG, nM, nR = len(T_LEVELS), len(K_LEVELS), len(G_LEVELS), len(M_LEVELS), len(R_LEVELS)
    K_prim_grid = np.zeros((nT, nK, nG, nM, nR, 21, FREQS.size, 9), dtype=np.complex128)
    for gi, ra_val in enumerate(G_LEVELS):
        for mi, m_name in enumerate(M_LEVELS):
            for ti, t_name in enumerate(T_LEVELS):
                sst_3 = deep_sst[(t_name, ra_val, m_name)]
                for ri in range(nR):
                    base_9 = np.zeros((21, FREQS.size, 9), dtype=np.complex128)
                    for ci, (mod, rec) in enumerate(ra.CHANNEL_ORDER):
                        if mod in ("S", "M"):
                            base_9[:, :, ci] = fixed_sm[(ra_val, mod, rec)][ri]
                        elif rec in ("AMPA", "GABA_PV"):
                            base_9[:, :, ci] = deep_fixed[(ra_val, m_name, rec)][ri]
                        else:
                            base_9[:, :, ci] = sst_3[ri]
                    for ki, tau in enumerate(K_LEVELS):
                        K_cell = base_9.copy()
                        K_cell[:, :, 8] *= k_filters[tau][None, :]
                        K_prim_grid[ti, ki, gi, mi, ri] = K_cell

    # Companion all-layer SST sub-grid: (T_all, K_all, R) at G=150, M=L5E_mean
    K_comp_grid = np.zeros((nT, nK, nR, 21, FREQS.size, 9), dtype=np.complex128)
    sm_sst_cache: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for mod in ("S", "M"):
        cell = cells_base[mod]
        rad = n0r.RADII_EPH1[mod]
        for t_name in T_LEVELS:
            w = targeting_weights(cell, t_name)
            Ku, Kgt, Kp0, ke = _solve_cell_transfer(cell, w, 150.0, rad)
            max_kirch = max(max_kirch, ke)
            sm_sst_cache[(mod, t_name)] = (Ku, Kgt, Kp0)

    for ti, t_name in enumerate(T_LEVELS):
        for ri in range(nR):
            base_9 = np.zeros((21, FREQS.size, 9), dtype=np.complex128)
            for ci, (mod, rec) in enumerate(ra.CHANNEL_ORDER):
                if mod in ("S", "M") and rec == "GABA_SST":
                    base_9[:, :, ci] = sm_sst_cache[(mod, t_name)][ri]
                elif mod in ("S", "M"):
                    base_9[:, :, ci] = fixed_sm[(150.0, mod, rec)][ri]
                elif rec in ("AMPA", "GABA_PV"):
                    base_9[:, :, ci] = deep_fixed[(150.0, "L5E_mean", rec)][ri]
                else:
                    base_9[:, :, ci] = deep_sst[(t_name, 150.0, "L5E_mean")][ri]
            for ki, tau in enumerate(K_LEVELS):
                K_cell = base_9.copy()
                flt = k_filters[tau][None, :]
                K_cell[:, :, 2] *= flt
                K_cell[:, :, 5] *= flt
                K_cell[:, :, 8] *= flt
                K_comp_grid[ti, ki, ri] = K_cell

    # Control checks: pia0 contact 0 and common-mode nulls
    pia0_c0_max = float(np.max(np.abs(K_prim_grid[:, :, :, :, 2, 0, :, :])))
    K_u_base = K_prim_grid[0, 1, 1, 0, 0]
    K_gt_base = K_prim_grid[0, 1, 1, 0, 1]
    K_p0_base = K_prim_grid[0, 1, 1, 0, 2]
    cm = np.ones((1, FREQS.size, 9), dtype=np.complex128)
    gt_cm_err = float(np.max(np.abs((K_u_base + cm) - ((K_u_base - K_gt_base) + cm) - K_gt_base)))
    p0_cm_err = float(np.max(np.abs((K_u_base + cm) - ((K_u_base - K_p0_base) + cm) - K_p0_base)))
    if pia0_c0_max >= 1e-15 or gt_cm_err >= 1e-12 or p0_cm_err >= 1e-12:
        raise RuntimeError(f"C5 reference control failed: pia0={pia0_c0_max:.3e} gt={gt_cm_err:.3e} p0={p0_cm_err:.3e}")

    return (
        {
            "primary_grid": K_prim_grid,
            "companion_grid": K_comp_grid,
        },
        {
            "max_kirchhoff_err": max_kirch,
            "pia0_contact0_max_abs": pia0_c0_max,
            "gt200_common_mode_err": gt_cm_err,
            "pia0_common_mode_err": p0_cm_err,
            "n_primary_cells": int(nT * nK * nG * nM * nR),
            "n_companion_cells": int(nT * nK * nR),
        },
    )


def score_power_grid_vectorized(S_mean: np.ndarray, K_batch: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Score batch of K [N, 21, F, 9] against S_mean [F, 9, 9]; return (r_ab, r_gm, mid_gamma) [N]."""
    P = np.einsum("ncfi,fij,ncfj->ncf", K_batch, S_mean, K_batch.conj()).real
    R = P / np.maximum(P.max(axis=1, keepdims=True), 1e-30)
    prof_ab = R[:, :, B_AB].mean(axis=2)
    prof_gm = R[:, :, B_GM].mean(axis=2)

    def _pearson_batch(X: np.ndarray, y: np.ndarray) -> np.ndarray:
        xc = X - X.mean(axis=1, keepdims=True)
        yc = y - y.mean()
        den = np.sqrt((xc ** 2).sum(axis=1) * float((yc ** 2).sum()))
        return np.where(den > 0.0, (xc * yc[None, :]).sum(axis=1) / np.maximum(den, 1e-30), 0.0)

    r_ab = _pearson_batch(prof_ab, TGT_AB)
    r_gm = _pearson_batch(prof_gm, TGT_GM)
    mid_gamma = R[:, MID_SEL, :][:, :, B_GM].mean(axis=(1, 2))
    return r_ab, r_gm, mid_gamma


def compute_balanced_anova_5way(grid_5d: np.ndarray, factor_names: tuple[str, ...] = PRIMARY_FACTORS) -> dict:
    """Exact orthogonal ANOVA variance partition (5 main + 10 2-way + higher_order) on balanced 5D grid."""
    y = np.asarray(grid_5d, dtype=np.float64)
    if y.ndim != 5:
        raise ValueError(f"Expected 5D grid, got {y.shape}")
    mu = float(y.mean())
    ss_total = float(np.sum((y - mu) ** 2))
    denom = max(ss_total, 1e-30)

    n_dims = y.ndim
    main_ss: dict[str, float] = {}
    main_eff: list[np.ndarray] = []
    for i, name in enumerate(factor_names):
        other = tuple(ax for ax in range(n_dims) if ax != i)
        eff = y.mean(axis=other, keepdims=True) - mu
        main_eff.append(eff)
        main_ss[name] = float(np.sum(np.broadcast_to(eff, y.shape) ** 2))

    two_way_ss: dict[str, float] = {}
    sum_two = 0.0
    for i in range(n_dims):
        for j in range(i + 1, n_dims):
            other = tuple(ax for ax in range(n_dims) if ax not in (i, j))
            eff_ij = y.mean(axis=other, keepdims=True) - mu - main_eff[i] - main_eff[j]
            ss_ij = float(np.sum(np.broadcast_to(eff_ij, y.shape) ** 2))
            two_way_ss[f"{factor_names[i]}x{factor_names[j]}"] = ss_ij
            sum_two += ss_ij

    sum_main = sum(main_ss.values())
    ss_higher = max(0.0, ss_total - sum_main - sum_two)
    if ss_total > 1e-24 and abs((sum_main + sum_two + ss_higher) - ss_total) / ss_total >= 1e-12:
        raise RuntimeError("ANOVA sum of squares reconciliation failed")

    return {
        "grand_mean": mu,
        "ss_total": ss_total,
        "main_eta2": {k: v / denom for k, v in main_ss.items()},
        "two_way_eta2": {k: v / denom for k, v in two_way_ss.items()},
        "higher_order_eta2": ss_higher / denom,
        "marginal_means": {
            name: y.mean(axis=tuple(ax for ax in range(n_dims) if ax != i)).tolist()
            for i, name in enumerate(factor_names)
        },
    }


def compute_balanced_anova_3way(grid_3d: np.ndarray, factor_names: tuple[str, ...] = COMPANION_FACTORS) -> dict:
    """Exact orthogonal ANOVA variance partition (3 main + 3 2-way + 3-way remainder) on balanced 3D grid."""
    y = np.asarray(grid_3d, dtype=np.float64)
    if y.ndim != 3:
        raise ValueError(f"Expected 3D grid, got {y.shape}")
    mu = float(y.mean())
    ss_total = float(np.sum((y - mu) ** 2))
    denom = max(ss_total, 1e-30)

    n_dims = y.ndim
    main_ss: dict[str, float] = {}
    main_eff: list[np.ndarray] = []
    for i, name in enumerate(factor_names):
        other = tuple(ax for ax in range(n_dims) if ax != i)
        eff = y.mean(axis=other, keepdims=True) - mu
        main_eff.append(eff)
        main_ss[name] = float(np.sum(np.broadcast_to(eff, y.shape) ** 2))

    two_way_ss: dict[str, float] = {}
    sum_two = 0.0
    for i in range(n_dims):
        for j in range(i + 1, n_dims):
            other = tuple(ax for ax in range(n_dims) if ax not in (i, j))
            eff_ij = y.mean(axis=other, keepdims=True) - mu - main_eff[i] - main_eff[j]
            ss_ij = float(np.sum(np.broadcast_to(eff_ij, y.shape) ** 2))
            two_way_ss[f"{factor_names[i]}x{factor_names[j]}"] = ss_ij
            sum_two += ss_ij

    sum_main = sum(main_ss.values())
    ss_3way = max(0.0, ss_total - sum_main - sum_two)
    if ss_total > 1e-24 and abs((sum_main + sum_two + ss_3way) - ss_total) / ss_total >= 1e-12:
        raise RuntimeError("3-way ANOVA sum of squares reconciliation failed")

    return {
        "grand_mean": mu,
        "ss_total": ss_total,
        "main_eta2": {k: v / denom for k, v in main_ss.items()},
        "two_way_eta2": {k: v / denom for k, v in two_way_ss.items()},
        "three_way_eta2": ss_3way / denom,
        "marginal_means": {
            name: y.mean(axis=tuple(ax for ax in range(n_dims) if ax != i)).tolist()
            for i, name in enumerate(factor_names)
        },
    }


def _evaluate_one_archive(
    npz_p: Path,
    json_p: Path,
    sha_exp: str,
    K_prim_flat: np.ndarray,
    K_comp_flat: np.ndarray,
    sealed_n0_run: dict | None,
) -> tuple[dict, float]:
    """Stream one archive, verify K2 SHA-256 + baseline Node 0 parity, score 432 + 36 cells."""
    sha_got = s1.sha256_file(npz_p)
    if sha_got != sha_exp:
        raise RuntimeError(f"SHA-256 mismatch on {npz_p.name}: {sha_got} != {sha_exp}")

    rec = json.loads(json_p.read_text(encoding="utf-8"))
    tau_dict = rec.get("tau_sst_e_ms") or {}
    if not all(abs(float(tau_dict[u]) - TAU_SST_BASE_MS) < 1e-12 for u in ("S", "M", "D")):
        raise RuntimeError(f"Baseline tau_sst_e_ms != {TAU_SST_BASE_MS} on {npz_p.name}: {tau_dict}")
    with np.load(npz_p) as zf:
        g_nS = np.asarray(zf["g_nS"], dtype=np.float64)
    dt_ms = float(rec["dt_ms"])
    g_9, rev_9 = ra.extract_grouped_conductances(g_nS, rec)
    g_1ms = rws.bin_1ms_post_discard(g_9, dt_ms, 2.0)
    _, F_g = rws.dpss_rfft(g_1ms)
    I_65 = F_g[:, :, 1:151, :] * (rev_9 - (-65.0))[None, None, None, :]
    S_65 = np.einsum("wkfi,wkfj->wfij", I_65, I_65.conj()) / float(I_65.shape[1])
    S_mean = S_65.mean(axis=0)

    r_ab_p, r_gm_p, mid_p = score_power_grid_vectorized(S_mean, K_prim_flat)
    r_ab_c, r_gm_c, mid_c = score_power_grid_vectorized(S_mean, K_comp_flat)

    # Parity check on baseline cell (0, 1, 1, 0, 0) -> (distal_apical, 15.0, 150.0, L5E_mean, unipolar_inf)
    base_idx = np.ravel_multi_index((0, 1, 1, 0, 0), (4, 3, 3, 4, 3))
    max_parity = 0.0
    if sealed_n0_run is not None:
        n0_prim = sealed_n0_run["kernels"]["primary"]
        max_parity = max(
            abs(float(r_ab_p[base_idx]) - n0_prim["r_ab"]),
            abs(float(r_gm_p[base_idx]) - n0_prim["r_gm"]),
            abs(float(mid_p[base_idx]) - n0_prim["mid_gamma"]),
        )
        if max_parity >= 1e-12:
            raise RuntimeError(f"Node 0 baseline parity mismatch on {npz_p.stem}: {max_parity:.3e}")

    del g_nS, g_9, g_1ms, F_g, I_65, S_65, S_mean
    gc.collect()
    return (
        {
            "r_ab_prim": r_ab_p.reshape(4, 3, 3, 4, 3),
            "r_gm_prim": r_gm_p.reshape(4, 3, 3, 4, 3),
            "mid_prim": mid_p.reshape(4, 3, 3, 4, 3),
            "r_ab_comp": r_ab_c.reshape(4, 3, 3),
            "r_gm_comp": r_gm_c.reshape(4, 3, 3),
            "mid_comp": mid_c.reshape(4, 3, 3),
        },
        max_parity,
    )


def _aggregate_group_5d(runs: list[dict]) -> dict:
    r_ab = np.stack([r["r_ab_prim"] for r in runs], axis=0)
    r_gm = np.stack([r["r_gm_prim"] for r in runs], axis=0)
    mid = np.stack([r["mid_prim"] for r in runs], axis=0)
    r_ab_c = np.stack([r["r_ab_comp"] for r in runs], axis=0)
    r_gm_c = np.stack([r["r_gm_comp"] for r in runs], axis=0)

    mean_ab = r_ab.mean(axis=0)
    mean_gm = r_gm.mean(axis=0)
    mean_mid = mid.mean(axis=0)
    return {
        "n": len(runs),
        "r_ab_mean_5d": mean_ab.tolist(),
        "r_gm_mean_5d": mean_gm.tolist(),
        "mid_mean_5d": mean_mid.tolist(),
        "r_ab_sd_5d": (r_ab.std(axis=0, ddof=1) if len(runs) > 1 else np.zeros_like(mean_ab)).tolist(),
        "r_gm_sd_5d": (r_gm.std(axis=0, ddof=1) if len(runs) > 1 else np.zeros_like(mean_gm)).tolist(),
        "anova_r_ab": compute_balanced_anova_5way(mean_ab, PRIMARY_FACTORS),
        "anova_r_gm": compute_balanced_anova_5way(mean_gm, PRIMARY_FACTORS),
        "companion_r_ab_mean_3d": r_ab_c.mean(axis=0).tolist(),
        "companion_r_gm_mean_3d": r_gm_c.mean(axis=0).tolist(),
        "companion_mid_mean_3d": np.stack([r["mid_comp"] for r in runs], axis=0).mean(axis=0).tolist(),
        "companion_anova_r_ab": compute_balanced_anova_3way(r_ab_c.mean(axis=0), COMPANION_FACTORS),
        "companion_anova_r_gm": compute_balanced_anova_3way(r_gm_c.mean(axis=0), COMPANION_FACTORS),
    }


def _summarize_5d_subset(
    mask: np.ndarray,
    s2_ref: np.ndarray,
    s2_ref_gm: np.ndarray,
    pass_ab_060: np.ndarray,
    pass_gm_030: np.ndarray,
    pass_gm_060: np.ndarray,
    pass_ord: np.ndarray,
) -> dict:
    """Summarize falsifier counts and best cell inside a boolean subset mask."""
    sub_ab = np.where(mask, s2_ref, -np.inf)
    best_idx = np.unravel_index(int(np.argmax(sub_ab)), s2_ref.shape)
    return {
        "n_cells": int(np.sum(mask)),
        "n_pass_ab_060": int(np.sum(mask & pass_ab_060)),
        "n_pass_ab_gamma_disrupted": int(np.sum(mask & pass_ab_060 & (~pass_gm_030))),
        "n_pass_ab_gm030_ord": int(np.sum(mask & pass_ab_060 & pass_gm_030 & pass_ord)),
        "n_pass_ab_gm060_ord": int(np.sum(mask & pass_ab_060 & pass_gm_060 & pass_ord)),
        "best_cell": {
            "levels": [
                T_LEVELS[best_idx[0]],
                K_LEVELS[best_idx[1]],
                G_LEVELS[best_idx[2]],
                M_LEVELS[best_idx[3]],
                R_LEVELS[best_idx[4]],
            ],
            "r_ab": float(s2_ref[best_idx]),
            "r_gm": float(s2_ref_gm[best_idx]),
        },
        "max_r_ab_by_reference": {
            R_LEVELS[ri]: float(np.max(np.where(mask[:, :, :, :, ri], s2_ref[:, :, :, :, ri], -np.inf)))
            for ri in range(len(R_LEVELS))
        },
    }


def _evaluate_central_falsifier(prim_groups: dict[str, dict], o38s_groups: dict[str, dict]) -> dict:
    """Evaluate prospective central falsifier separating admissible dendritic (324) vs somatic control (108)."""
    s2_ref = np.asarray(prim_groups["Stage2:Ref"]["r_ab_mean_5d"])
    s2_ref_gm = np.asarray(prim_groups["Stage2:Ref"]["r_gm_mean_5d"])
    s2_ref_mid = np.asarray(prim_groups["Stage2:Ref"]["mid_mean_5d"])
    s2_a1 = np.asarray(prim_groups["Stage2:A1_tau4p5_Q40"]["r_ab_mean_5d"])
    s2_a2_mid = np.asarray(prim_groups["Stage2:A2_tau3p0_rm"]["mid_mean_5d"])

    t_ref_gm = np.asarray(prim_groups["T8B:ref"]["r_gm_mean_5d"])
    t_dflat_gm = np.asarray(prim_groups["T8B:dflat"]["r_gm_mean_5d"])
    t_drev_gm = np.asarray(prim_groups["T8B:drev"]["r_gm_mean_5d"])
    t_ref_ab = np.asarray(prim_groups["T8B:ref"]["r_ab_mean_5d"])
    t_rflat_ab = np.asarray(prim_groups["T8B:rflat"]["r_ab_mean_5d"])
    t_rrev_ab = np.asarray(prim_groups["T8B:rrev"]["r_ab_mean_5d"])

    o_pc_ab = np.asarray(o38s_groups["pc_ref"]["r_ab_mean_5d"])
    o_pc_gm = np.asarray(o38s_groups["pc_ref"]["r_gm_mean_5d"])
    o_others_ab = np.stack([np.asarray(o38s_groups[a]["r_ab_mean_5d"]) for a in n0r.O38S_ARMS if a != "pc_ref"], axis=0)
    o_others_gm = np.stack([np.asarray(o38s_groups[a]["r_gm_mean_5d"]) for a in n0r.O38S_ARMS if a != "pc_ref"], axis=0)

    pass_ab_060 = s2_ref >= 0.60
    pass_gm_030 = s2_ref_gm >= 0.30
    pass_gm_060 = s2_ref_gm >= 0.60
    pass_inv1 = s2_ref > s2_a1
    pass_inv2 = (t_ref_gm > t_dflat_gm) & (t_ref_gm > t_drev_gm)
    pass_inv3 = (t_ref_ab > t_rflat_ab) & (t_ref_ab > t_rrev_ab)
    pass_a2 = s2_a2_mid > s2_ref_mid
    pass_o38s_ab = np.all(o_pc_ab[None, ...] > o_others_ab, axis=0)
    pass_o38s_gm = np.all(o_pc_gm[None, ...] > o_others_gm, axis=0)
    pass_ord = pass_inv1 & pass_inv2 & pass_inv3 & pass_a2 & pass_o38s_ab & pass_o38s_gm

    somatic_ti = T_LEVELS.index("somatic")
    adm_mask = np.ones(s2_ref.shape, dtype=bool)
    adm_mask[somatic_ti, :, :, :, :] = False
    som_mask = ~adm_mask
    all_mask = np.ones(s2_ref.shape, dtype=bool)

    adm_sum = _summarize_5d_subset(adm_mask, s2_ref, s2_ref_gm, pass_ab_060, pass_gm_030, pass_gm_060, pass_ord)
    som_sum = _summarize_5d_subset(som_mask, s2_ref, s2_ref_gm, pass_ab_060, pass_gm_030, pass_gm_060, pass_ord)
    all_sum = _summarize_5d_subset(all_mask, s2_ref, s2_ref_gm, pass_ab_060, pass_gm_030, pass_gm_060, pass_ord)

    if adm_sum["n_pass_ab_gm060_ord"] >= 1:
        disposition = "CANDIDATE_JOINT_RECONSTRUCTION"
    elif adm_sum["n_pass_ab_gm030_ord"] >= 1:
        disposition = "PARTIAL_AB_GAMMA_PRESERVED_030"
    elif adm_sum["n_pass_ab_gamma_disrupted"] >= 1:
        disposition = "AB_RECOVERED_GAMMA_DISRUPTED"
    elif adm_sum["best_cell"]["r_ab"] >= 0.0:
        disposition = "SENSITIVE_NO_ADMISSIBLE_RECOVERY"
    else:
        disposition = "NEGATIVE_NULL_FACTORIAL"

    # Companion 36-cell summary (admissible 27 vs somatic 9)
    c_ab = np.asarray(prim_groups["Stage2:Ref"]["companion_r_ab_mean_3d"])
    c_gm = np.asarray(prim_groups["Stage2:Ref"]["companion_r_gm_mean_3d"])
    c_adm_mask = np.ones(c_ab.shape, dtype=bool)
    c_adm_mask[somatic_ti, :, :] = False
    c_adm_ab = np.where(c_adm_mask, c_ab, -np.inf)
    c_best_idx = np.unravel_index(int(np.argmax(c_adm_ab)), c_ab.shape)
    c_som_ab = np.where(~c_adm_mask, c_ab, -np.inf)
    c_som_idx = np.unravel_index(int(np.argmax(c_som_ab)), c_ab.shape)

    return {
        "outcome_disposition": disposition,
        "admissible_dendritic_324": adm_sum,
        "somatic_control_108": som_sum,
        "all_432": all_sum,
        "o38s_pc_ref_max_r_ab_admissible": float(np.max(np.where(adm_mask, o_pc_ab, -np.inf))),
        "companion_36": {
            "admissible_27": {
                "n_pass_ab_060": int(np.sum(c_adm_mask & (c_ab >= 0.60))),
                "best_cell": {
                    "levels": [T_LEVELS[c_best_idx[0]], K_LEVELS[c_best_idx[1]], R_LEVELS[c_best_idx[2]]],
                    "r_ab": float(c_ab[c_best_idx]),
                    "r_gm": float(c_gm[c_best_idx]),
                },
            },
            "somatic_control_9": {
                "n_pass_ab_060": int(np.sum((~c_adm_mask) & (c_ab >= 0.60))),
                "best_cell": {
                    "levels": [T_LEVELS[c_som_idx[0]], K_LEVELS[c_som_idx[1]], R_LEVELS[c_som_idx[2]]],
                    "r_ab": float(c_ab[c_som_idx]),
                    "r_gm": float(c_gm[c_som_idx]),
                },
            },
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    n0_summary = json.loads(n0b.NODE0_SUMMARY.read_text(encoding="utf-8"))
    n0_prim_by_tag = {r["tag"]: r for r in n0_summary["primary_runs"]}
    n0_o38s_by_tag = {r["tag"]: r for r in n0_summary["secondary_o38s_runs"]}

    k_dict, k_meta = build_node0c_kernels()
    K_prim_flat = k_dict["primary_grid"].reshape(-1, 21, FREQS.size, 9)
    K_comp_flat = k_dict["companion_grid"].reshape(-1, 21, FREQS.size, 9)

    prim_inv, pinned_shas = n0r.load_primary_archive_inventory()
    o38s_inv, o38s_dups = n0r.load_o38s_inventory()

    max_parity = 0.0
    distinct_prim = set()
    prim_groups_raw: dict[str, list[dict]] = {}
    for cohort, arm, seed, npz_p, json_p in prim_inv:
        tag = npz_p.stem
        sha_exp = pinned_shas[tag]
        distinct_prim.add(n0_prim_by_tag[tag]["npz_sha256"])
        res, perr = _evaluate_one_archive(npz_p, json_p, sha_exp, K_prim_flat, K_comp_flat, n0_prim_by_tag[tag])
        res["seed"] = seed
        max_parity = max(max_parity, perr)
        gk = f"{cohort}:{arm}"
        prim_groups_raw.setdefault(gk, []).append(res)

    o38s_groups_raw: dict[str, list[dict]] = {}
    for arm, seed, npz_p, json_p, sha_exp in o38s_inv:
        res, perr = _evaluate_one_archive(npz_p, json_p, sha_exp, K_prim_flat, K_comp_flat, n0_o38s_by_tag[npz_p.stem])
        res["seed"] = seed
        max_parity = max(max_parity, perr)
        o38s_groups_raw.setdefault(arm, []).append(res)

    prim_groups = {gk: _aggregate_group_5d(sorted(grp, key=lambda x: x["seed"])) for gk, grp in prim_groups_raw.items()}
    o38s_groups = {arm: _aggregate_group_5d(sorted(o38s_groups_raw[arm], key=lambda x: x["seed"])) for arm in n0r.O38S_ARMS}
    falsifier = _evaluate_central_falsifier(prim_groups, o38s_groups)

    wall_s = float(time.perf_counter() - t0)
    vmhwm_mb = n0b.read_proc_vmhwm_mb()
    ru_maxrss_mb = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
    all_ok = bool(
        k_meta["max_kirchhoff_err"] < 1e-12
        and k_meta["pia0_contact0_max_abs"] < 1e-15
        and k_meta["gt200_common_mode_err"] < 1e-12
        and k_meta["pia0_common_mode_err"] < 1e-12
        and max_parity < 1e-12
        and vmhwm_mb < 1000.0
    )

    payload = {
        "schema": "jomission.node0c_factorial.v1",
        "protocol": "docs/laminar_motif/PROTOCOL_NODE0C_FACTORIAL_2026-12-06.md",
        "all_ok": all_ok,
        "design": {
            "T_LEVELS": list(T_LEVELS),
            "K_LEVELS": list(K_LEVELS),
            "G_LEVELS": list(G_LEVELS),
            "M_LEVELS": list(M_LEVELS),
            "R_LEVELS": list(R_LEVELS),
        },
        "controls_and_provenance": {
            "n_primary_archives": sum(len(v) for v in prim_groups_raw.values()),
            "n_primary_distinct_sha256": len(distinct_prim),
            "n_o38s_distinct_archives": sum(len(v) for v in o38s_groups_raw.values()),
            "o38s_excluded_duplicates": o38s_dups,
            **k_meta,
            "c5_max_node0_baseline_parity_err": max_parity,
            "wall_s": wall_s,
            "peak_rss_vmhwm_mb": vmhwm_mb,
            "inherited_ru_maxrss_mb": ru_maxrss_mb,
        },
        "central_falsifier": falsifier,
        "primary_groups": prim_groups,
        "secondary_o38s": o38s_groups,
    }
    s1.assert_all_finite(payload)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    print(f"NODE0C_OK={all_ok} parity={max_parity:.2e} wall={wall_s:.2f}s vmhwm={vmhwm_mb:.1f}MB")
    if not all_ok:
        raise RuntimeError(f"Node 0c closing criteria failed (vmhwm={vmhwm_mb:.1f}MB)")


if __name__ == "__main__":
    main()
