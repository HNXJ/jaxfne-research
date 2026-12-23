#!/usr/bin/env python3
"""Node 0 Forward-LFP & Burst-Conditioned Replay (Auth N0 at 4aed7e60, Zero Spiking Simulations).

Implements SEAL_NODE0_FORWARD_LFP_2026-12-06.md:
  - Reuses jaxfne.fields.hagen2016_cells & jaxfne.fields.kernel_lfp via lansa_node0_qual.py.
  - Evaluates 68 primary archives (65 distinct SHA-256s) + 47 read-only secondary O38S archives
    (45 distinct SHA-256s, reported strictly separately) across Primary Unipolar Hagen 2016
    (merge=1), 11 anatomical/biophysical brackets, 3 recording-reference contrasts, and
    OCMA burst-conditioned + 500 ms window stratification on Stage 2 (n=40).
  - Enforces fail-closed K2 SHA-256, Kirchhoff (< 1e-12), 3-term P_full (< 1e-12),
    burst Parseval (< 1e-12), Route A / RWS parity (< 1e-12), and finiteness gates.

Writes results/lansa_nulls/node0_replay/summary.json.
"""
from __future__ import annotations

import importlib
import itertools
import json
import re
import resource
import sys
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal.windows import dpss
from scipy.stats import t as student_t
from scipy.stats import ttest_ind, ttest_rel

ROOT = Path(__file__).resolve().parents[1]
MAIN_O38S_DIR = Path("/mnt/d/repos/jomission/results/laminar_e2")
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

hc = importlib.import_module("jaxfne.fields.hagen2016_cells")
klfp = importlib.import_module("jaxfne.fields.kernel_lfp")

import e2_motif_figure as mf  # noqa: E402
import e2_motif_similarity as sim  # noqa: E402
import e2_scorer as sc  # noqa: E402
import lansa_forward_lfp_route_a as ra  # noqa: E402
import lansa_node0_qual as n0q  # noqa: E402
import lansa_nulls_rws_scan as rws  # noqa: E402
import pve_kin_1b_stage1_analyze as s1  # noqa: E402

OUT_JSON = ROOT / "results" / "lansa_nulls" / "node0_replay" / "summary.json"
ROUTE_A_SUMMARY = ROOT / "results" / "lansa_nulls" / "forward_lfp_route_a" / "summary.json"

POP_BY_MODULE = {"S": "L23E", "M": "L4E", "D": "L5E"}
RADII_EPH1 = {"S": 197.6, "M": 124.1, "D": 133.5}
N_E_TOT = 12000.0
BOOT_SEED = 20261206
BOOT_DRAWS = 5000

PROTO_BIPOLAR = 0.5 * (sc.PROTO[:-1] + sc.PROTO[1:])
CHANNELS_BIPOLAR = 0.5 * (mf.CHANNELS[:-1] + mf.CHANNELS[1:])

PRIMARY_BRACKETS = (
    "primary",
    "morph_l4_pyr",
    "morph_l4_stellate",
    "morph_deep_l5l6",
    "bounds_eph1",
    "rm_shunted_3400",
    "ampa_70_30",
    "ampa_30_70",
    "disk_r400",
    "soma_scatter_75",
    "pia_csf_wm_images",
    "ref_car",
    "ref_bipolar",
    "ref_csd_1d",
)

O38S_ARMS = ("pc_ref", "pc_flat", "pc_rev", "v1", "mt", "mst", "teo", "chc", "shape")


def build_single_profile_hagen_cell(
    profile_name: str,
    layer_key: str,
    target_bounds_um: tuple[float, ...],
    *,
    merge: int = 1,
) -> klfp.CableCell:
    """Build a single-morphology CableCell from hc.PROFILES using exact hagen2016_cells mapping."""
    prof = hc.PROFILES[profile_name]
    tb = np.asarray(target_bounds_um, dtype=np.float64)
    li = {"L23": 1, "L4": 2, "L5": 3, "L6": 4}[layer_key]
    src_soma = 0.5 * (hc.SOURCE_BOUNDS_UM[li] + hc.SOURCE_BOUNDS_UM[li + 1])
    soma = float(hc._map(np.array(src_soma), hc.SOURCE_BOUNDS_UM, tb))
    s_len = float(prof["soma_length_um"])
    s_diam = float(prof["soma_diam_um"])
    half = 0.5 * s_len
    branches = []
    for key, sign in (("up", -1.0), ("down", 1.0)):
        area = np.asarray(prof[key + "_area_um2"], dtype=np.float64)
        d32 = np.asarray(prof[key + "_rall_d32"], dtype=np.float64)
        n = len(area) // merge * merge
        rest = len(area) - n
        if rest:
            area = np.concatenate([area[:n].reshape(-1, merge).sum(1), [area[n:].sum()]])
            d32 = np.concatenate([d32[:n].reshape(-1, merge).mean(1), [d32[n:].mean()]])
            far = np.concatenate([np.arange(1, n // merge + 1) * merge, [n + rest]]) * hc.BIN_UM
        else:
            area = area[:n].reshape(-1, merge).sum(1)
            d32 = d32[:n].reshape(-1, merge).mean(1)
            far = np.arange(1, n // merge + 1) * merge * hc.BIN_UM
        edges = hc._map(src_soma + sign * (half + far), hc.SOURCE_BOUNDS_UM, tb)
        edges = np.concatenate([[soma + sign * half], edges])
        branches.append({"edges_um": edges, "area_um2": area, "diam_um": d32 ** (2.0 / 3.0)})
    return klfp.profile_cell(soma, s_diam, s_len, branches)


def ampa_split_weights(cell: klfp.CableCell, basal_frac: float) -> np.ndarray:
    """Partition non-soma dendritic compartments into basal (mid > soma) and apical (mid < soma)."""
    idx = np.arange(cell.n_comp)
    soma = float(cell.mid[0])
    basal_mask = (idx > 0) & (cell.mid > soma)
    apical_mask = (idx > 0) & (cell.mid < soma)
    if not np.any(basal_mask) or not np.any(apical_mask):
        raise RuntimeError(f"Empty basal or apical mask: basal={basal_mask.sum()}, apical={apical_mask.sum()}")
    if np.any((idx > 0) & ~(basal_mask | apical_mask)):
        raise RuntimeError("Non-soma compartment has mid == soma")
    w_basal = np.where(basal_mask, cell.area_cm2, 0.0)
    w_apical = np.where(apical_mask, cell.area_cm2, 0.0)
    w_basal = w_basal / w_basal.sum()
    w_apical = w_apical / w_apical.sum()
    return basal_frac * w_basal + (1.0 - basal_frac) * w_apical


def build_9ch_hagen_kernel(
    *,
    l4_mode: str = "mix",
    deep_mode: str = "l5e",
    bounds_um: tuple[float, ...] = n0q.TARGET_BOUNDS_HAGEN_1750,
    rm_ohm_cm2: float = n0q.PASSIVE_CANON["rm_ohm_cm2"],
    ampa_basal_frac: float | None = None,
    radius_override_um: float | None = None,
    sigma_z_um: float = 0.0,
    boundary_mode: str = "infinite",
    reference_mode: str = "unipolar",
    freqs_hz: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Build [n_contacts, F, 9] Hagen 2016 merge=1 kernel and return (K, max_kirchhoff_err)."""
    freqs = sc.F.astype(np.float64) if freqs_hz is None else np.asarray(freqs_hz, dtype=np.float64)
    n_ch = 20 if reference_mode == "bipolar" else 21
    K_all = np.zeros((n_ch, freqs.size, 9), dtype=np.complex128)
    max_kirch = 0.0

    def _cell_for(mod: str) -> list[tuple[float, klfp.CableCell, str]]:
        if mod == "S":
            return [(1.0, hc.hagen2016_cell("L23E", bounds_um, merge=1), "L23E")]
        if mod == "M":
            if l4_mode == "mix":
                return [(1.0, hc.hagen2016_cell("L4E", bounds_um, merge=1), "L4E")]
            if l4_mode == "pyr":
                return [(1.0, build_single_profile_hagen_cell("L4E_53rpy1", "L4", bounds_um, merge=1), "L4E")]
            if l4_mode == "stellate":
                return [(1.0, build_single_profile_hagen_cell("L4E_j7_L4stellate", "L4", bounds_um, merge=1), "L4E")]
            raise ValueError(f"Unknown l4_mode: {l4_mode!r}")
        if mod == "D":
            if deep_mode == "l5e":
                return [(1.0, hc.hagen2016_cell("L5E", bounds_um, merge=1), "L5E")]
            if deep_mode == "l5l6_mix":
                return [
                    (0.5, hc.hagen2016_cell("L5E", bounds_um, merge=1), "L5E"),
                    (0.5, hc.hagen2016_cell("L6E", bounds_um, merge=1), "L6E"),
                ]
            raise ValueError(f"Unknown deep_mode: {deep_mode!r}")
        raise ValueError(f"Unknown module: {mod!r}")

    cell_cache = {mod: _cell_for(mod) for mod in ra.MODULES}
    for ci, (mod, rec) in enumerate(ra.CHANNEL_ORDER):
        rad = RADII_EPH1[mod] if radius_override_um is None else float(radius_override_um)
        K_acc = np.zeros((n_ch, freqs.size), dtype=np.complex128)
        for wt, cell, pop_name in cell_cache[mod]:
            if rec == "AMPA" and ampa_basal_frac is not None:
                if mod == "M" and l4_mode == "stellate":
                    w = n0q._hagen_synapse_weights(cell, pop_name, rec)
                else:
                    w = ampa_split_weights(cell, ampa_basal_frac)
            else:
                w = n0q._hagen_synapse_weights(cell, pop_name, rec)
            K_raw, kerr = n0q.build_hagen_transfer_kernel(
                cell,
                w,
                n0q.Z_CONTACTS_BELOW_PIA_UM,
                freqs,
                cm_uF_cm2=n0q.PASSIVE_CANON["cm_uF_cm2"],
                rm_ohm_cm2=rm_ohm_cm2,
                ra_ohm_cm=n0q.PASSIVE_CANON["ra_ohm_cm"],
                radius_um=rad,
                n_radii=32,
                sigma_S_m=n0q.SIGMA_E,
                min_distance_um=10.0,
                sigma_z_um=sigma_z_um,
                boundary_mode=boundary_mode,
            )
            max_kirch = max(max_kirch, kerr)
            if kerr >= 1e-12:
                raise RuntimeError(f"Kirchhoff violation ({kerr:.3e}) on {mod}/{rec}/{pop_name}")
            K_acc += wt * n0q.apply_reference_operator(K_raw, reference_mode)
        K_all[:, :, ci] = K_acc
    return K_all, max_kirch


def build_all_node0_kernels() -> tuple[dict[str, np.ndarray], float]:
    """Build primary + 10 structural/biophysical brackets + 3 reference contrasts."""
    specs = {
        "primary": {},
        "morph_l4_pyr": {"l4_mode": "pyr"},
        "morph_l4_stellate": {"l4_mode": "stellate"},
        "morph_deep_l5l6": {"deep_mode": "l5l6_mix"},
        "bounds_eph1": {"bounds_um": n0q.TARGET_BOUNDS_EPH1_1750},
        "rm_shunted_3400": {"rm_ohm_cm2": 3400.0},
        "ampa_70_30": {"ampa_basal_frac": 0.70},
        "ampa_30_70": {"ampa_basal_frac": 0.30},
        "disk_r400": {"radius_override_um": 400.0},
        "soma_scatter_75": {"sigma_z_um": 75.0},
        "pia_csf_wm_images": {"boundary_mode": "pia_csf_wm_images"},
        "ref_car": {"reference_mode": "car"},
        "ref_bipolar": {"reference_mode": "bipolar"},
        "ref_csd_1d": {"reference_mode": "csd_1d"},
    }
    kernels: dict[str, np.ndarray] = {}
    max_kirch = 0.0
    for name, kw in specs.items():
        K, kerr = build_9ch_hagen_kernel(**kw)
        kernels[name] = K
        max_kirch = max(max_kirch, kerr)
    return kernels, max_kirch


def _r_over_bins_target(A: np.ndarray, B: np.ndarray) -> float:
    a = A - A.mean(axis=0)
    b = B - B.mean(axis=0)
    den = np.sqrt((a ** 2).sum(axis=0) * (b ** 2).sum(axis=0))
    ok = den > 0
    return float(((a * b).sum(axis=0)[ok] / den[ok]).mean())


def score_forward_power(
    S_9: np.ndarray,
    K: np.ndarray,
    *,
    freqs_hz: np.ndarray | None = None,
    proto_target: np.ndarray = sc.PROTO,
    channels_grid: np.ndarray = mf.CHANNELS,
) -> dict:
    """Compute P_full = P_diag + P_cross_within + P_cross_inter and LANSA motif metrics."""
    freqs = sc.F.astype(np.float64) if freqs_hz is None else np.asarray(freqs_hz, dtype=np.float64)
    W = S_9.shape[0]
    P_win = np.einsum("cfi,wfij,cfj->wcf", K, S_9, K.conj()).real
    S_mean = S_9.mean(axis=0)
    P_full = P_win.mean(axis=0)

    idx9 = np.arange(9)
    S_diag = np.zeros_like(S_mean)
    S_diag[:, idx9, idx9] = S_mean[:, idx9, idx9]
    P_diag = np.einsum("cfi,fij,cfj->cf", K, S_diag, K.conj()).real

    within_mask = np.zeros((9, 9), dtype=bool)
    for b in range(3):
        sl = slice(3 * b, 3 * (b + 1))
        within_mask[sl, sl] = True
    within_mask[idx9, idx9] = False
    P_cross_within = np.einsum("cfi,fij,cfj->cf", K, S_mean * within_mask[None], K.conj()).real

    inter_mask = ~within_mask
    inter_mask[idx9, idx9] = False
    P_cross_inter = np.einsum("cfi,fij,cfj->cf", K, S_mean * inter_mask[None], K.conj()).real

    decomp_err = float(np.max(np.abs(P_full - (P_diag + P_cross_within + P_cross_inter))))
    scale = max(1.0, float(np.max(np.abs(P_full))))
    if decomp_err > 1e-12 * scale:
        raise RuntimeError(f"P_full decomposition residual exceeded 1e-12: {decomp_err:.3e} (scale={scale:.3e})")

    R_full = P_full / np.maximum(P_full.max(axis=0, keepdims=True), 1e-30)
    R_diag = P_diag / np.maximum(P_diag.max(axis=0, keepdims=True), 1e-30)

    b_ab = (freqs >= 10.0) & (freqs <= 30.0)
    b_gm = (freqs >= 50.0) & (freqs <= 150.0)
    prof_ab = R_full[:, b_ab].mean(axis=1)
    prof_gm = R_full[:, b_gm].mean(axis=1)
    tgt_ab = proto_target[:, b_ab].mean(axis=1)
    tgt_gm = proto_target[:, b_gm].mean(axis=1)

    r_ab = float(sim.pearson(prof_ab, tgt_ab))
    r_gm = float(sim.pearson(prof_gm, tgt_gm))
    r_ab_diag = float(sim.pearson(R_diag[:, b_ab].mean(axis=1), tgt_ab))
    r_gm_diag = float(sim.pearson(R_diag[:, b_gm].mean(axis=1), tgt_gm))
    r_ab_raw = float(sim.pearson(P_full[:, b_ab].mean(axis=1), tgt_ab))
    r_gm_raw = float(sim.pearson(P_full[:, b_gm].mean(axis=1), tgt_gm))
    r_proto = _r_over_bins_target(R_full, proto_target)

    mid_sel = (channels_grid >= -0.2) & (channels_grid <= 0.0)
    mid_gamma = float(R_full[np.ix_(mid_sel, b_gm)].mean())

    P_loo = (P_win.sum(axis=0, keepdims=True) - P_win) / float(W - 1)
    R_loo = P_loo / np.maximum(P_loo.max(axis=1, keepdims=True), 1e-30)
    diff_loo = R_loo[:, :, b_ab].mean(axis=2) - R_loo[:, :, b_gm].mean(axis=2)
    diff_full = prof_ab - prof_gm
    se = np.sqrt((W - 1) / float(W) * ((diff_loo - diff_loo.mean(axis=0, keepdims=True)) ** 2).sum(axis=0))
    crossing_2se = bool(diff_full[0] < -2.0 * se[0] and diff_full[-1] > 2.0 * se[-1])

    def _half_r_se(Ph: np.ndarray) -> tuple[float, float]:
        nw = Ph.shape[0]
        Pm = Ph.mean(axis=0)
        Rh = Pm / np.maximum(Pm.max(axis=0, keepdims=True), 1e-30)
        rp = _r_over_bins_target(Rh, proto_target)
        Pl = (Ph.sum(axis=0, keepdims=True) - Ph) / float(nw - 1)
        Rl = Pl / np.maximum(Pl.max(axis=1, keepdims=True), 1e-30)
        rps = np.array([_r_over_bins_target(Rl[i], proto_target) for i in range(nw)], dtype=np.float64)
        se_h = float(np.sqrt((nw - 1) / float(nw) * ((rps - rps.mean()) ** 2).sum()))
        return float(rp), se_h

    r1, se1 = _half_r_se(P_win[: W // 2])
    r2, se2 = _half_r_se(P_win[W // 2 :])
    halves_agree = bool(abs(r1 - r2) <= 2.0 * np.sqrt(se1 ** 2 + se2 ** 2))

    # Mean power fractions across contacts in each band
    p_ab_tot = float(np.sum(P_full[:, b_ab]))
    p_gm_tot = float(np.sum(P_full[:, b_gm]))
    frac_ab = {
        "diag": float(np.sum(P_diag[:, b_ab]) / max(p_ab_tot, 1e-30)),
        "cross_within": float(np.sum(P_cross_within[:, b_ab]) / max(p_ab_tot, 1e-30)),
        "cross_inter": float(np.sum(P_cross_inter[:, b_ab]) / max(p_ab_tot, 1e-30)),
    }
    frac_gm = {
        "diag": float(np.sum(P_diag[:, b_gm]) / max(p_gm_tot, 1e-30)),
        "cross_within": float(np.sum(P_cross_within[:, b_gm]) / max(p_gm_tot, 1e-30)),
        "cross_inter": float(np.sum(P_cross_inter[:, b_gm]) / max(p_gm_tot, 1e-30)),
    }

    return {
        "r_ab": r_ab,
        "r_gm": r_gm,
        "r_proto": r_proto,
        "mid_gamma": mid_gamma,
        "r_ab_raw": r_ab_raw,
        "r_gm_raw": r_gm_raw,
        "r_ab_diag": r_ab_diag,
        "r_gm_diag": r_gm_diag,
        "crossing_2se": crossing_2se,
        "halves_agree": halves_agree,
        "decomp_err": decomp_err,
        "decomp_rel_err": decomp_err / scale,
        "frac_ab": frac_ab,
        "frac_gm": frac_gm,
        "prof_ab": prof_ab,
        "prof_gm": prof_gm,
    }


def summarize_series(vals: list[float], *, boot_seed: int = BOOT_SEED) -> dict:
    """Absolute motif summary with SD, median, min/max, 95% t-CI, and 5000-draw bootstrap CI."""
    arr = np.asarray(vals, dtype=np.float64)
    n = int(arr.size)
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    med = float(np.median(arr))
    lo_t, hi_t = (mean, mean)
    if n > 1 and sd > 0.0:
        half = float(student_t.ppf(0.975, df=n - 1) * sd / np.sqrt(n))
        lo_t, hi_t = mean - half, mean + half
    if n > 1:
        rng = np.random.default_rng(boot_seed)
        idx = rng.integers(0, n, size=(BOOT_DRAWS, n))
        boots = np.mean(arr[idx], axis=1)
        lo_b, hi_b = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
    else:
        lo_b, hi_b = mean, mean
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "median": med,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "ci95_t": [float(lo_t), float(hi_t)],
        "ci95_boot": [lo_b, hi_b],
    }


def exact_sign_flip_perm_p(diffs: np.ndarray) -> float:
    """Exact two-sided sign-flip permutation p-value for paired differences (n <= 12)."""
    n = int(diffs.size)
    if n == 0:
        raise ValueError("Empty diffs")
    obs = abs(float(np.mean(diffs)))
    if n <= 12:
        signs = np.asarray(list(itertools.product((-1.0, 1.0), repeat=n)), dtype=np.float64)
        means = np.abs((signs @ diffs) / float(n))
        return float(np.mean(means >= obs - 1e-15))
    rng = np.random.default_rng(BOOT_SEED)
    signs = rng.choice((-1.0, 1.0), size=(20000, n))
    means = np.abs((signs @ diffs) / float(n))
    return float((1.0 + np.sum(means >= obs - 1e-15)) / 20001.0)


def paired_stats(a: list[float], b: list[float]) -> dict:
    """Seed-paired statistics on a - b."""
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    if xa.shape != xb.shape or xa.size < 2:
        raise ValueError(f"Paired stats require matching length >=2, got {xa.shape} vs {xb.shape}")
    d = xa - xb
    n = int(d.size)
    md = float(np.mean(d))
    sd = float(np.std(d, ddof=1))
    dz = float(md / sd) if sd > 0 else 0.0
    if sd > 0:
        half = float(student_t.ppf(0.975, df=n - 1) * sd / np.sqrt(n))
        p_t = float(ttest_rel(xa, xb).pvalue)
    else:
        half = 0.0
        p_t = 1.0 if abs(md) < 1e-15 else 0.0
    return {
        "n": n,
        "paired": True,
        "mean_diff": md,
        "sd_diff": sd,
        "ci95_t": [md - half, md + half],
        "dz": dz,
        "p_t": p_t,
        "p_perm_exact": exact_sign_flip_perm_p(d),
    }


def unpaired_welch(a: list[float], b: list[float]) -> dict:
    """Unpaired Welch t-test on a - b."""
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    md = float(np.mean(xa) - np.mean(xb))
    res = ttest_ind(xa, xb, equal_var=False)
    se = float(np.sqrt(np.var(xa, ddof=1) / xa.size + np.var(xb, ddof=1) / xb.size))
    df = float(res.df) if hasattr(res, "df") and np.isfinite(res.df) else float(xa.size + xb.size - 2)
    half = float(student_t.ppf(0.975, df=df) * se) if se > 0 else 0.0
    return {
        "n_a": int(xa.size),
        "n_b": int(xb.size),
        "paired": False,
        "mean_diff": md,
        "ci95_welch": [md - half, md + half],
        "p_welch": float(res.pvalue),
    }


def holm_bonferroni(pvals: list[float]) -> list[float]:
    """Holm-Bonferroni step-down adjusted p-values preserving original order."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * float(m - rank))
        running_max = max(running_max, val)
        adj[idx] = float(running_max)
    return adj


def score_500ms_windows(I_9_1ms: np.ndarray, K: np.ndarray, mask_1ms: np.ndarray) -> dict:
    """Taper-free 500 ms non-overlapping DPSS (df=2 Hz) window stratification on primary kernel."""
    nper = 500
    n_win = I_9_1ms.shape[0] // nper
    tapers = dpss(nper, 4.0 * nper / 1000.0, Kmax=3)
    freqs_2hz = np.fft.rfftfreq(nper, 1.0 / 1000.0)
    f_sel = (freqs_2hz >= 1.0) & (freqs_2hz <= 150.0)
    f_vals = freqs_2hz[f_sel]
    f_idx = np.round(f_vals).astype(int) - 1
    proto_2hz = sc.PROTO[:, f_idx]
    b_ab = (f_vals >= 10.0) & (f_vals <= 30.0)
    b_gm = (f_vals >= 50.0) & (f_vals <= 150.0)

    ib_P, br_P = [], []
    for wi in range(n_win):
        seg = I_9_1ms[wi * nper : (wi + 1) * nper]
        m_seg = mask_1ms[wi * nper : (wi + 1) * nper]
        F_seg = np.fft.rfft(tapers[:, :, None] * (seg - seg.mean(axis=0))[None], axis=1)[:, f_sel, :]
        S_w = np.einsum("kfi,kfj->fij", F_seg, F_seg.conj()) / float(tapers.shape[0])
        P_w = np.einsum("cfi,fij,cfj->cf", K[:, f_idx, :], S_w, K[:, f_idx, :].conj()).real
        if np.any(m_seg):
            br_P.append(P_w)
        else:
            ib_P.append(P_w)

    def _r_from_P(P_list: list[np.ndarray]) -> dict | None:
        if not P_list:
            return None
        Pm = np.mean(P_list, axis=0)
        Rm = Pm / np.maximum(Pm.max(axis=0, keepdims=True), 1e-30)
        return {
            "n_win": len(P_list),
            "r_ab": float(sim.pearson(Rm[:, b_ab].mean(axis=1), proto_2hz[:, b_ab].mean(axis=1))),
            "r_gm": float(sim.pearson(Rm[:, b_gm].mean(axis=1), proto_2hz[:, b_gm].mean(axis=1))),
        }

    return {
        "interburst_500ms": _r_from_P(ib_P),
        "burst_500ms": _r_from_P(br_P),
        "all_500ms": _r_from_P(ib_P + br_P),
    }


def load_primary_archive_inventory() -> tuple[list[tuple[str, str, int, Path, Path]], dict[str, str]]:
    """Return 68 primary (cohort, arm, seed, npz_path, json_path) + pinned SHA-256 map."""
    pinned = ra.load_pinned_sha256_map()
    np_md = (ROOT / "docs" / "laminar_motif" / "SEAL_NULL_POISSON.md").read_text(encoding="utf-8")
    for m in re.finditer(r"\|\s*\d+\s*\|\s*(e2x_\S+)\s*\|\s*([0-9a-f]{64})\s*\|", np_md):
        pinned[m.group(1)] = m.group(2)

    runs: list[tuple[str, str, int, Path, Path]] = []
    for cohort, arm, npz_p, json_p in ra.collect_runs():
        m_seed = re.search(r"_s(\d+)(?:_T8)?$", npz_p.stem)
        seed = int(m_seed.group(1)) if m_seed else -1
        runs.append((cohort, arm, seed, npz_p, json_p))

    e2x_dir = ROOT / "paper" / "_archive" / "jomission_lansa" / "data" / "weight_runs"
    for npz_p in sorted(e2x_dir.glob("e2x_*.npz")):
        json_p = npz_p.with_suffix(".json")
        runs.append(("e2x", npz_p.stem, 1, npz_p, json_p))
    return runs, pinned


def load_o38s_inventory() -> tuple[list[tuple[str, int, Path, Path, str]], dict]:
    """Load 45 distinct O38S archives + verify 2 duplicate smoke files against pc_ref_s1."""
    pc_int = json.loads((ROOT / "results" / "laminar_e2" / "o38s_pc_integrity.json").read_text(encoding="utf-8"))
    s2_int = json.loads((ROOT / "results" / "laminar_e2" / "o38s_s2_integrity.json").read_text(encoding="utf-8"))
    pinned = {r["tag"]: r["npz_sha256"] for r in pc_int["runs"] + s2_int["runs"]}

    items: list[tuple[str, int, Path, Path, str]] = []
    for arm in O38S_ARMS:
        prefix = f"o38s_{arm}_n4000"
        for seed in range(1, 6):
            tag = f"{prefix}_s{seed}_T8"
            if tag not in pinned:
                raise RuntimeError(f"Missing {tag} in O38S integrity manifests")
            npz_p = MAIN_O38S_DIR / f"{tag}.npz"
            json_p = MAIN_O38S_DIR / f"{tag}.json"
            if not npz_p.is_file() or not json_p.is_file():
                raise FileNotFoundError(f"Missing O38S archive: {npz_p}")
            items.append((arm, seed, npz_p, json_p, pinned[tag]))

    pc_ref_s1_sha = pinned["o38s_pc_ref_n4000_s1_T8"]
    dup_info = {}
    for dup_tag in ("o38s_ref_n4000_s1_T8", "o38s_nc_n4000_s1_T8"):
        dup_p = MAIN_O38S_DIR / f"{dup_tag}.npz"
        if not dup_p.is_file():
            raise FileNotFoundError(f"Missing O38S duplicate archive {dup_p}")
        dup_sha = s1.sha256_file(dup_p)
        if dup_sha != pc_ref_s1_sha:
            raise RuntimeError(f"Expected {dup_tag} == o38s_pc_ref_s1 ({pc_ref_s1_sha}), got {dup_sha}")
        dup_info[dup_tag] = {"sha256": dup_sha, "matches_o38s_pc_ref_s1": True}
    return items, dup_info


def _group_aggregate(run_rows: list[dict], kernel_names: tuple[str, ...]) -> dict:
    """Aggregate absolute reconstruction, pass counts, cross-spectral fractions, and mean profiles."""
    out = {}
    for kname in kernel_names:
        vals_ab = [r["kernels"][kname]["r_ab"] for r in run_rows]
        vals_gm = [r["kernels"][kname]["r_gm"] for r in run_rows]
        vals_rp = [r["kernels"][kname]["r_proto"] for r in run_rows]
        vals_mg = [r["kernels"][kname]["mid_gamma"] for r in run_rows]
        vals_ab_d = [r["kernels"][kname]["r_ab_diag"] for r in run_rows]
        vals_gm_d = [r["kernels"][kname]["r_gm_diag"] for r in run_rows]
        n = len(run_rows)
        out[kname] = {
            "r_ab": summarize_series(vals_ab),
            "r_gm": summarize_series(vals_gm),
            "r_proto": summarize_series(vals_rp),
            "mid_gamma": summarize_series(vals_mg),
            "r_ab_diag_mean": float(np.mean(vals_ab_d)),
            "r_gm_diag_mean": float(np.mean(vals_gm_d)),
            "pass_r_ab_06": int(sum(1 for x in vals_ab if x >= sc.R_MIN)),
            "pass_r_gm_06": int(sum(1 for x in vals_gm if x >= sc.R_MIN)),
            "pass_joint_06": int(sum(1 for a, g in zip(vals_ab, vals_gm) if a >= sc.R_MIN and g >= sc.R_MIN)),
            "crossing_count": int(sum(1 for r in run_rows if r["kernels"][kname]["crossing_2se"])),
            "halves_count": int(sum(1 for r in run_rows if r["kernels"][kname]["halves_agree"])),
            "n": n,
            "frac_ab_mean": {
                k: float(np.mean([r["kernels"][kname]["frac_ab"][k] for r in run_rows]))
                for k in ("diag", "cross_within", "cross_inter")
            },
            "frac_gm_mean": {
                k: float(np.mean([r["kernels"][kname]["frac_gm"][k] for r in run_rows]))
                for k in ("diag", "cross_within", "cross_inter")
            },
            "mean_prof_ab": np.mean([r["kernels"][kname]["prof_ab"] for r in run_rows], axis=0).tolist(),
            "mean_prof_gm": np.mean([r["kernels"][kname]["prof_gm"] for r in run_rows], axis=0).tolist(),
        }
    return out


def classify_node0_outcome(summary_primary: dict, mech_survival: dict, burst_summary: dict) -> dict:
    """Deterministic classification per SEAL_NODE0_FORWARD_LFP_2026-12-06.md Section 4."""
    ref_s2 = summary_primary["Stage2:Ref"]["kernels"]["primary"]
    ref_rab = ref_s2["r_ab"]["mean"]
    ref_rgm = ref_s2["r_gm"]["mean"]
    drev_rgm = summary_primary["T8B:drev"]["kernels"]["primary"]["r_gm"]["mean"]

    anatomical_brackets = [k for k in PRIMARY_BRACKETS if not k.startswith("ref_")]
    all_brackets_ref_fail = all(
        summary_primary["Stage2:Ref"]["kernels"][b]["r_ab"]["mean"] < sc.R_MIN
        or summary_primary["Stage2:Ref"]["kernels"][b]["r_gm"]["mean"] < sc.R_MIN
        for b in anatomical_brackets
    )
    inv1_ok = mech_survival["Inv1_Ref_gt_A1_rab"]["mean_diff"] > 0.0 and mech_survival["Inv1_Ref_gt_A1_rab"]["p_holm"] < 0.05
    inv3_ok = (
        mech_survival["Inv3_ref_gt_rflat_rab"]["mean_diff"] > 0.0
        and mech_survival["Inv3_ref_gt_rrev_rab"]["mean_diff"] > 0.0
    )
    a2_full = burst_summary["arms"]["A2_tau3p0_rm"]["full"]["r_ab"]["mean"]
    a2_ib = burst_summary["arms"]["A2_tau3p0_rm"]["interburst"]["r_ab"]["mean"]
    burst_restores_a2 = a2_ib > a2_full + 0.10

    ref_modes = ("ref_car", "ref_bipolar", "ref_csd_1d")
    ref_mode_flips = any(
        summary_primary["Stage2:Ref"]["kernels"][rm]["r_ab"]["mean"] >= sc.R_MIN
        and summary_primary["Stage2:Ref"]["kernels"][rm]["r_gm"]["mean"] >= sc.R_MIN
        for rm in ref_modes
    )

    if (ref_rab >= sc.R_MIN and ref_rgm >= sc.R_MIN) or (ref_rab >= sc.R_MIN and drev_rgm <= -0.5):
        label = "OBSERVATION_MODEL_DEFICIENCY"
    elif all_brackets_ref_fail and inv1_ok and inv3_ok and burst_restores_a2:
        label = "CIRCUIT_DYNAMICAL_DEFICIENCY_CONFIRMED"
    elif ref_mode_flips:
        label = "REFERENCE_CONVENTION_DISCREPANCY"
    else:
        label = "MIXED_OR_UNRESOLVED"

    return {
        "classification": label,
        "stage2_ref_primary_r_ab": ref_rab,
        "stage2_ref_primary_r_gm": ref_rgm,
        "t8b_drev_primary_r_gm": drev_rgm,
        "all_anatomical_brackets_ref_fail": all_brackets_ref_fail,
        "inv1_survives_holm": inv1_ok,
        "inv3_positive_direction": inv3_ok,
        "a2_burst_excision_lifts_r_ab": burst_restores_a2,
        "ref_mode_joint_pass": ref_mode_flips,
    }


def main() -> None:
    t_start = time.perf_counter()
    kernels, max_kirch_err = build_all_node0_kernels()
    K_ra_canon = ra.build_transfer_kernel(sc.F)
    zu = np.array([ra.K015_DEPTH[u] for u in ra.MODULES], dtype=np.float64)
    K015 = np.exp(-((mf.CHANNELS[:, None] - zu[None, :]) ** 2) / (2.0 * 0.15 ** 2))
    K020 = np.exp(-((mf.CHANNELS[:, None] - zu[None, :]) ** 2) / (2.0 * 0.20 ** 2))

    sealed_ra = json.loads(ROUTE_A_SUMMARY.read_text(encoding="utf-8"))
    sealed_ra_by_tag = {r["tag"]: r for r in sealed_ra["runs"]}

    primary_inv, pinned_shas = load_primary_archive_inventory()
    o38s_inv, o38s_dups = load_o38s_inventory()

    max_decomp_err = 0.0
    max_ra_parity_err = 0.0
    max_parseval_err = 0.0
    max_burst_power_err = 0.0

    def _process_archive(cohort: str, arm: str, seed: int, npz_p: Path, json_p: Path, expected_sha: str) -> dict:
        nonlocal max_decomp_err, max_ra_parity_err
        if not npz_p.is_file() or not json_p.is_file():
            raise FileNotFoundError(f"Missing {npz_p} or {json_p}")
        tag = npz_p.stem
        sha = s1.sha256_file(npz_p)
        if sha != expected_sha:
            raise RuntimeError(f"K2 SHA-256 mismatch for {tag}: actual={sha}, expected={expected_sha}")
        rec = json.loads(json_p.read_text(encoding="utf-8"))
        with np.load(npz_p) as z:
            g_nS = z["g_nS"].astype(np.float64)
            counts = z["counts"].astype(np.float64) if "counts" in z.files else None
        dt_ms = float(rec["dt_ms"])
        g_9, rev_9 = ra.extract_grouped_conductances(g_nS, rec)
        g_1ms = rws.bin_1ms_post_discard(g_9, dt_ms, 2.0)
        _, F_g = rws.dpss_rfft(g_1ms)

        I_65 = F_g[:, :, 1:151, :] * (rev_9 - (-65.0))[None, None, None, :]
        S_65 = np.einsum("wkfi,wkfj->wfij", I_65, I_65.conj()) / float(I_65.shape[1])

        k_res = {}
        for kname, K in kernels.items():
            tgt = PROTO_BIPOLAR if kname == "ref_bipolar" else sc.PROTO
            ch_grid = CHANNELS_BIPOLAR if kname == "ref_bipolar" else mf.CHANNELS
            res = score_forward_power(S_65, K, proto_target=tgt, channels_grid=ch_grid)
            max_decomp_err = max(max_decomp_err, res["decomp_rel_err"])
            k_res[kname] = res

        vref_res = {}
        for vref in (-70.0, -55.0):
            I_v = F_g[:, :, 1:151, :] * (rev_9 - vref)[None, None, None, :]
            S_v = np.einsum("wkfi,wkfj->wfij", I_v, I_v.conj()) / float(I_v.shape[1])
            rv = score_forward_power(S_v, kernels["primary"])
            max_decomp_err = max(max_decomp_err, rv["decomp_rel_err"])
            vref_res[f"vref_{int(vref)}"] = {
                k: rv[k] for k in ("r_ab", "r_gm", "r_proto", "mid_gamma", "crossing_2se", "halves_agree")
            }

        ra_res = score_forward_power(S_65, K_ra_canon)
        rws_res = ra._rws_metrics(g_nS, dt_ms, rec, K015, K020)
        if tag in sealed_ra_by_tag:
            sr = sealed_ra_by_tag[tag]
            for mkey in ("r_ab", "r_gm", "r_proto", "mid_gamma"):
                max_ra_parity_err = max(max_ra_parity_err, abs(ra_res[mkey] - sr["configs"]["canonical"][mkey]))
                for rname in ("Lminus_s015", "Lplus_s015"):
                    max_ra_parity_err = max(max_ra_parity_err, abs(rws_res[rname][mkey] - sr["rws"][rname][mkey]))
            if max_ra_parity_err > 1e-12:
                raise RuntimeError(f"Route A / RWS parity failure on {tag}: {max_ra_parity_err:.3e}")

        return {
            "cohort": cohort,
            "arm": arm,
            "seed": seed,
            "tag": tag,
            "npz_sha256": sha,
            "dt_ms": dt_ms,
            "kernels": k_res,
            "vref_sensitivity": vref_res,
            "route_a_canon": {k: ra_res[k] for k in ("r_ab", "r_gm", "r_proto", "mid_gamma")},
            "rws": rws_res,
            "_counts": counts,
            "_g_9": g_9,
            "_rev_9": rev_9,
        }

    primary_rows = []
    for cohort, arm, seed, npz_p, json_p in primary_inv:
        tag = npz_p.stem
        if tag not in pinned_shas:
            raise RuntimeError(f"Unpinned tag {tag}")
        primary_rows.append(_process_archive(cohort, arm, seed, npz_p, json_p, pinned_shas[tag]))

    o38s_rows = []
    for arm, seed, npz_p, json_p, sha_exp in o38s_inv:
        o38s_rows.append(_process_archive("O38S", arm, seed, npz_p, json_p, sha_exp))

    # Stage 2 OCMA burst-conditioned + 500 ms window stratification on primary kernel
    s2_rows = [r for r in primary_rows if r["cohort"] == "Stage2"]
    s2_by_arm: dict[str, list[dict]] = {}
    ref_smooth_rates = []
    for r in s2_rows:
        counts = r["_counts"]
        if counts is None or counts.shape != (80000, 9):
            raise RuntimeError(f"Unexpected counts shape in {r['tag']}")
        c_1ms = counts[20000:].reshape(6000, 10, 9).sum(axis=1)
        r_totE_1ms = (c_1ms[:, 0] + c_1ms[:, 3] + c_1ms[:, 6]) * (1000.0 / N_E_TOT)
        r_sm = gaussian_filter1d(r_totE_1ms, sigma=4.0)
        r["_r_totE_sm"] = r_sm
        if r["arm"] == "Ref":
            ref_smooth_rates.append(r_sm)
        s2_by_arm.setdefault(r["arm"], []).append(r)

    ref_cat = np.concatenate(ref_smooth_rates)
    mu_ref = float(np.mean(ref_cat))
    sd_ref = float(np.std(ref_cat))
    thresh_by_k = {f"k{k}_SD": mu_ref + float(k) * sd_ref for k in (4, 6, 8)}

    K_prim = kernels["primary"]
    b_ab = (sc.F >= 10.0) & (sc.F <= 30.0)
    b_gm = (sc.F >= 50.0) & (sc.F <= 150.0)

    burst_k_results = {}
    for kname, th in thresh_by_k.items():
        arms_burst = {}
        for arm, grp in s2_by_arm.items():
            seed_burst_rows = []
            for r in grp:
                g_1ms = rws.bin_1ms_post_discard(r["_g_9"], r["dt_ms"], 2.0)
                I_1ms = g_1ms * (r["_rev_9"] - (-65.0))[None, :]
                mask = n0q._detect_burst_mask_1ms(r["_r_totE_sm"], thresh_hz=th, min_gap_ms=50, pad_ms=25)
                w_b = n0q._smooth_taper_mask(mask, taper_ms=10)
                w_ib = 1.0 - w_b

                _, F_tot = rws.dpss_rfft(I_1ms)
                _, F_b = rws.dpss_rfft(I_1ms * w_b[:, None])
                _, F_ib = rws.dpss_rfft(I_1ms * w_ib[:, None])

                p_err = float(np.max(np.abs(F_tot - (F_b + F_ib))) / max(float(np.max(np.abs(F_tot))), 1e-30))
                max_parseval_err = max(max_parseval_err, p_err)
                if p_err >= 1e-12:
                    raise RuntimeError(f"Burst Parseval failure on {r['tag']}: {p_err:.3e}")

                F_tot_s, F_b_s, F_ib_s = F_tot[:, :, 1:151, :], F_b[:, :, 1:151, :], F_ib[:, :, 1:151, :]
                S_tot = np.einsum("wkfi,wkfj->wfij", F_tot_s, F_tot_s.conj()) / float(F_tot_s.shape[1])
                S_b = np.einsum("wkfi,wkfj->wfij", F_b_s, F_b_s.conj()) / float(F_b_s.shape[1])
                S_ib = np.einsum("wkfi,wkfj->wfij", F_ib_s, F_ib_s.conj()) / float(F_ib_s.shape[1])

                P_tot_m = np.einsum("cfi,wfij,cfj->wcf", K_prim, S_tot, K_prim.conj()).real.mean(axis=0)
                P_b_m = np.einsum("cfi,wfij,cfj->wcf", K_prim, S_b, K_prim.conj()).real.mean(axis=0)
                P_ib_m = np.einsum("cfi,wfij,cfj->wcf", K_prim, S_ib, K_prim.conj()).real.mean(axis=0)
                S_x_m = (
                    np.einsum("wkfi,wkfj->wfij", F_b_s, F_ib_s.conj())
                    + np.einsum("wkfi,wkfj->wfij", F_ib_s, F_b_s.conj())
                ).mean(axis=0) / float(F_tot_s.shape[1])
                P_x_m = np.einsum("cfi,fij,cfj->cf", K_prim, S_x_m, K_prim.conj()).real
                bp_err = float(np.max(np.abs(P_tot_m - (P_b_m + P_ib_m + P_x_m))) / max(float(np.max(np.abs(P_tot_m))), 1e-30))
                max_burst_power_err = max(max_burst_power_err, bp_err)
                if bp_err >= 1e-12:
                    raise RuntimeError(f"Burst 3-term power partition failure on {r['tag']}: {bp_err:.3e}")

                sc_tot = score_forward_power(S_tot, K_prim)
                sc_ib = score_forward_power(S_ib, K_prim)
                has_burst = bool(np.any(mask))
                sc_br = score_forward_power(S_b, K_prim) if has_burst else None
                w5 = score_500ms_windows(I_1ms, K_prim, mask)

                # Burst power share across total LFP power in 10-30 Hz and 50-150 Hz
                br_share_ab = float(np.sum(P_b_m[:, b_ab]) / max(float(np.sum(P_tot_m[:, b_ab])), 1e-30))
                br_share_gm = float(np.sum(P_b_m[:, b_gm]) / max(float(np.sum(P_tot_m[:, b_gm])), 1e-30))

                seed_burst_rows.append({
                    "seed": r["seed"],
                    "duty_cycle": float(np.mean(mask)),
                    "has_burst": has_burst,
                    "full_r_ab": sc_tot["r_ab"],
                    "full_r_gm": sc_tot["r_gm"],
                    "ib_r_ab": sc_ib["r_ab"],
                    "ib_r_gm": sc_ib["r_gm"],
                    "br_r_ab": sc_br["r_ab"] if sc_br else None,
                    "br_r_gm": sc_br["r_gm"] if sc_br else None,
                    "br_share_ab": br_share_ab,
                    "br_share_gm": br_share_gm,
                    "w500_ib_r_ab": w5["interburst_500ms"]["r_ab"] if w5["interburst_500ms"] else None,
                    "w500_br_r_ab": w5["burst_500ms"]["r_ab"] if w5["burst_500ms"] else None,
                    "w500_all_r_ab": w5["all_500ms"]["r_ab"],
                })

            br_ab_vals = [x["br_r_ab"] for x in seed_burst_rows if x["br_r_ab"] is not None]
            br_gm_vals = [x["br_r_gm"] for x in seed_burst_rows if x["br_r_gm"] is not None]
            w5_ib_vals = [x["w500_ib_r_ab"] for x in seed_burst_rows if x["w500_ib_r_ab"] is not None]
            w5_br_vals = [x["w500_br_r_ab"] for x in seed_burst_rows if x["w500_br_r_ab"] is not None]
            arms_burst[arm] = {
                "n": len(seed_burst_rows),
                "n_with_bursts": len(br_ab_vals),
                "duty_cycle": summarize_series([x["duty_cycle"] for x in seed_burst_rows]),
                "burst_lfp_power_share_ab": summarize_series([x["br_share_ab"] for x in seed_burst_rows]),
                "burst_lfp_power_share_gm": summarize_series([x["br_share_gm"] for x in seed_burst_rows]),
                "full": {
                    "r_ab": summarize_series([x["full_r_ab"] for x in seed_burst_rows]),
                    "r_gm": summarize_series([x["full_r_gm"] for x in seed_burst_rows]),
                },
                "interburst": {
                    "r_ab": summarize_series([x["ib_r_ab"] for x in seed_burst_rows]),
                    "r_gm": summarize_series([x["ib_r_gm"] for x in seed_burst_rows]),
                },
                "burst_only": {
                    "r_ab": summarize_series(br_ab_vals) if br_ab_vals else None,
                    "r_gm": summarize_series(br_gm_vals) if br_gm_vals else None,
                },
                "window_500ms": {
                    "n_runs_with_ib": len(w5_ib_vals),
                    "n_runs_with_br": len(w5_br_vals),
                    "interburst_r_ab": summarize_series(w5_ib_vals) if w5_ib_vals else None,
                    "burst_r_ab": summarize_series(w5_br_vals) if w5_br_vals else None,
                    "all_r_ab": summarize_series([x["w500_all_r_ab"] for x in seed_burst_rows]),
                },
                "paired_ib_minus_full_r_ab": paired_stats(
                    [x["ib_r_ab"] for x in seed_burst_rows],
                    [x["full_r_ab"] for x in seed_burst_rows],
                ),
                "paired_ib_minus_full_r_gm": paired_stats(
                    [x["ib_r_gm"] for x in seed_burst_rows],
                    [x["full_r_gm"] for x in seed_burst_rows],
                ),
                "seeds": seed_burst_rows,
            }
        # Paired A2_interburst vs Ref_full
        a2_ib_vs_ref = paired_stats(
            [x["ib_r_ab"] for x in arms_burst["A2_tau3p0_rm"]["seeds"]],
            [x["full_r_ab"] for x in arms_burst["Ref"]["seeds"]],
        )
        burst_k_results[kname] = {
            "threshold_hz": float(th),
            "arms": arms_burst,
            "paired_A2_ib_minus_Ref_full_r_ab": a2_ib_vs_ref,
        }

    # Group summaries (Primary vs Secondary O38S kept strictly separate)
    prim_groups_raw: dict[str, list[dict]] = {}
    for r in primary_rows:
        gk = f"{r['cohort']}:{r['arm']}" if r["cohort"] != "e2x" else r["arm"]
        prim_groups_raw.setdefault(gk, []).append(r)

    summary_primary = {}
    for gk, grp in prim_groups_raw.items():
        grp_sorted = sorted(grp, key=lambda x: x["seed"])
        vref_sum = {
            vk: {
                "r_ab": summarize_series([r["vref_sensitivity"][vk]["r_ab"] for r in grp_sorted]),
                "r_gm": summarize_series([r["vref_sensitivity"][vk]["r_gm"] for r in grp_sorted]),
                "mid_gamma": summarize_series([r["vref_sensitivity"][vk]["mid_gamma"] for r in grp_sorted]),
            }
            for vk in ("vref_-70", "vref_-55")
        }
        rws_sum = {
            rk: {
                "r_ab": summarize_series([r["rws"][rk]["r_ab"] for r in grp_sorted]),
                "r_gm": summarize_series([r["rws"][rk]["r_gm"] for r in grp_sorted]),
                "r_proto": summarize_series([r["rws"][rk]["r_proto"] for r in grp_sorted]),
                "mid_gamma": summarize_series([r["rws"][rk]["mid_gamma"] for r in grp_sorted]),
            }
            for rk in ("Lminus_s015", "Lplus_s015", "Lminus_s020", "Lplus_s020")
        }
        summary_primary[gk] = {
            "n": len(grp_sorted),
            "kernels": _group_aggregate(grp_sorted, PRIMARY_BRACKETS),
            "vref_sensitivity": vref_sum,
            "route_a_canon": {
                "r_ab": summarize_series([r["route_a_canon"]["r_ab"] for r in grp_sorted]),
                "r_gm": summarize_series([r["route_a_canon"]["r_gm"] for r in grp_sorted]),
                "r_proto": summarize_series([r["route_a_canon"]["r_proto"] for r in grp_sorted]),
            },
            "rws": rws_sum,
        }

    # Mechanism survival paired tests on Primary Unipolar (Holm-Bonferroni across 7 tests)
    def _vals(gk: str, metric: str) -> list[float]:
        return [r["kernels"]["primary"][metric] for r in sorted(prim_groups_raw[gk], key=lambda x: x["seed"])]

    mech_tests = {
        "Inv1_Ref_gt_A1_rab": paired_stats(_vals("Stage2:Ref", "r_ab"), _vals("Stage2:A1_tau4p5_Q40", "r_ab")),
        "Inv2_ref_vs_dflat_rgm": paired_stats(_vals("T8B:ref", "r_gm"), _vals("T8B:dflat", "r_gm")),
        "Inv2_ref_vs_drev_rgm": paired_stats(_vals("T8B:ref", "r_gm"), _vals("T8B:drev", "r_gm")),
        "Inv3_ref_gt_rflat_rab": paired_stats(_vals("T8B:ref", "r_ab"), _vals("T8B:rflat", "r_ab")),
        "Inv3_ref_gt_rrev_rab": paired_stats(_vals("T8B:ref", "r_ab"), _vals("T8B:rrev", "r_ab")),
        "A1_le_W1_rab": paired_stats(_vals("Stage2:W1_tau8_matchA1", "r_ab"), _vals("Stage2:A1_tau4p5_Q40", "r_ab")),
        "A2_gt_Ref_mid_gamma": paired_stats(_vals("Stage2:A2_tau3p0_rm", "mid_gamma"), _vals("Stage2:Ref", "mid_gamma")),
    }
    holm_p = holm_bonferroni([mech_tests[k]["p_t"] for k in mech_tests])
    for k, hp in zip(mech_tests, holm_p):
        mech_tests[k]["p_holm"] = hp

    # Secondary O38S cohort (strictly separate from primary)
    o38s_by_arm: dict[str, list[dict]] = {}
    for r in o38s_rows:
        o38s_by_arm.setdefault(r["arm"], []).append(r)

    summary_o38s = {}
    for arm in O38S_ARMS:
        grp_sorted = sorted(o38s_by_arm[arm], key=lambda x: x["seed"])
        summary_o38s[arm] = {
            "n": len(grp_sorted),
            "kernels": _group_aggregate(grp_sorted, PRIMARY_BRACKETS),
            "rws": {
                rk: {
                    "r_ab": summarize_series([r["rws"][rk]["r_ab"] for r in grp_sorted]),
                    "r_gm": summarize_series([r["rws"][rk]["r_gm"] for r in grp_sorted]),
                }
                for rk in ("Lminus_s015", "Lplus_s015")
            },
        }

    # O38S paired tests: pc_ref vs each of the 8 other arms on primary r_ab and r_gm (Holm across 8 arms each)
    o38s_ref_ab = [r["kernels"]["primary"]["r_ab"] for r in sorted(o38s_by_arm["pc_ref"], key=lambda x: x["seed"])]
    o38s_ref_gm = [r["kernels"]["primary"]["r_gm"] for r in sorted(o38s_by_arm["pc_ref"], key=lambda x: x["seed"])]
    o38s_paired_ab = {}
    o38s_paired_gm = {}
    for arm in O38S_ARMS:
        if arm == "pc_ref":
            continue
        arm_sorted = sorted(o38s_by_arm[arm], key=lambda x: x["seed"])
        o38s_paired_ab[arm] = paired_stats(o38s_ref_ab, [r["kernels"]["primary"]["r_ab"] for r in arm_sorted])
        o38s_paired_gm[arm] = paired_stats(o38s_ref_gm, [r["kernels"]["primary"]["r_gm"] for r in arm_sorted])
    for dmap in (o38s_paired_ab, o38s_paired_gm):
        keys = list(dmap.keys())
        hps = holm_bonferroni([dmap[k]["p_t"] for k in keys])
        for k, hp in zip(keys, hps):
            dmap[k]["p_holm"] = hp

    outcome = classify_node0_outcome(summary_primary, mech_tests, burst_k_results["k6_SD"])

    # Strip large raw arrays before JSON serialization
    def _clean_rows(rows: list[dict]) -> list[dict]:
        cleaned = []
        for r in rows:
            cleaned.append({
                "cohort": r["cohort"],
                "arm": r["arm"],
                "seed": r["seed"],
                "tag": r["tag"],
                "npz_sha256": r["npz_sha256"],
                "dt_ms": r["dt_ms"],
                "kernels": {
                    kn: {k: v for k, v in kd.items() if k not in ("prof_ab", "prof_gm")}
                    for kn, kd in r["kernels"].items()
                },
                "vref_sensitivity": r["vref_sensitivity"],
                "route_a_canon": r["route_a_canon"],
                "rws": r["rws"],
            })
        return cleaned

    wall_s = float(time.perf_counter() - t_start)
    rss_mb = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
    all_ok = bool(
        max_kirch_err < 1e-12
        and max_decomp_err < 1e-12
        and max_ra_parity_err < 1e-12
        and max_parseval_err < 1e-12
        and max_burst_power_err < 1e-12
    )

    payload = {
        "schema": "jomission.node0_replay.v1",
        "seal": "docs/laminar_motif/SEAL_NODE0_FORWARD_LFP_2026-12-06.md",
        "auth": "Auth N0 at 4aed7e601c099e4de6a9af5c7ce712b3a30aafc9",
        "all_ok": all_ok,
        "provenance_and_stop_states": {
            "n_primary_archives": len(primary_rows),
            "n_primary_distinct_sha256": len({r["npz_sha256"] for r in primary_rows}),
            "n_o38s_distinct_archives": len(o38s_rows),
            "o38s_excluded_duplicates": o38s_dups,
            "max_kirchhoff_err": max_kirch_err,
            "max_decomp_err": max_decomp_err,
            "max_route_a_rws_parity_err": max_ra_parity_err,
            "max_burst_parseval_err": max_parseval_err,
            "max_burst_power_err": max_burst_power_err,
            "wall_s": wall_s,
            "peak_rss_mb": rss_mb,
        },
        "outcome": outcome,
        "primary_groups": summary_primary,
        "mechanism_survival": mech_tests,
        "stage2_burst_stratification": {
            "ref_smooth_total_e_mean_hz": mu_ref,
            "ref_smooth_total_e_sd_hz": sd_ref,
            "by_threshold": burst_k_results,
        },
        "secondary_o38s": {
            "arms": summary_o38s,
            "paired_pc_ref_minus_arm_r_ab": o38s_paired_ab,
            "paired_pc_ref_minus_arm_r_gm": o38s_paired_gm,
        },
        "primary_runs": _clean_rows(primary_rows),
        "secondary_o38s_runs": _clean_rows(o38s_rows),
    }
    s1.assert_all_finite(payload)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    print(
        f"NODE0_REPLAY_OK={all_ok} outcome={outcome['classification']} "
        f"primary={len(primary_rows)} o38s={len(o38s_rows)} wall={wall_s:.2f}s rss={rss_mb:.1f}MB"
    )
    if not all_ok:
        raise RuntimeError("Node 0 stop state violated")


if __name__ == "__main__":
    main()
