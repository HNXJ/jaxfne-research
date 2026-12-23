#!/usr/bin/env python3
"""Pre-execution Node 0 Qualification & Oracle Suite (Zero Spiking Simulations, Zero Real-Trajectory Scoring).

Reuses jaxfne.fields.kernel_lfp and jaxfne.fields.hagen2016_cells directly (no reimplementation
of cable physics or line-source volume conduction) and executes five synthetic/analytical +
provenance qualification checks (Q1-Q5):
  Q1: Rall (1959) continuous-cable PDE convergence oracle across N in {3, 15, 31, 63, 127}.
  Q2: jaxfne.fields.kernel_lfp.synapse_kernel (expm time-domain) vs frequency-domain adapter equivalence.
  Q3: Hagen (2016) compartment-discretization convergence (merge in {1, 2, 4, 8}) & Kirchhoff conservation.
  Q4: Cross-spectral 3-term identity, recording-reference common-mode nulls, & OCMA burst Parseval partition.
  Q5: 68-archive SHA-256 provenance verification & Node 0 CPU wall-time / memory benchmark.

Writes results/lansa_nulls/node0_qual/qual_summary.json.
"""
from __future__ import annotations

import importlib
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

hc = importlib.import_module("jaxfne.fields.hagen2016_cells")
klfp = importlib.import_module("jaxfne.fields.kernel_lfp")

import e2_motif_figure as mf  # noqa: E402
import e2_scorer as sc  # noqa: E402
import lansa_forward_lfp_route_a as ra  # noqa: E402
import lansa_nulls_rws_scan as rws  # noqa: E402
import pve_kin_1b_stage1_analyze as s1  # noqa: E402

OUT_JSON = ROOT / "results" / "lansa_nulls" / "node0_qual" / "qual_summary.json"

T_UM = 1750.0
# Depth convention below pia (um): depth_rel_L4 = -0.60 is pia (0 um), +0.40 is WM (1750 um)
Z_CONTACTS_BELOW_PIA_UM = (mf.CHANNELS + 0.60) * T_UM
TARGET_BOUNDS_HAGEN_1750 = tuple(float(x) for x in np.asarray(hc.SOURCE_BOUNDS_UM) * (T_UM / hc.SOURCE_BOUNDS_UM[-1]))
TARGET_BOUNDS_EPH1_1750 = (0.0, 95.7, 743.75, 1356.25, 1553.125, 1750.0)

PASSIVE_CANON = {"cm_uF_cm2": 1.0, "rm_ohm_cm2": 20000.0, "ra_ohm_cm": 150.0}
Z_PIA_UM = 0.0
Z_WM_UM = 1750.0
SIGMA_E = 0.30
GAMMA_PIA = (SIGMA_E - 1.65) / (SIGMA_E + 1.65)
GAMMA_WM = (SIGMA_E - 0.15) / (SIGMA_E + 0.15)


def build_cable_laplacian(
    cell: klfp.CableCell,
    *,
    cm_uF_cm2: float,
    rm_ohm_cm2: float,
    ra_ohm_cm: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (c_nF, gl_uS, lap_uS) matching jaxfne.fields.kernel_lfp.passive_membrane_currents."""
    n = cell.n_comp
    c_nF = cm_uF_cm2 * cell.area_cm2 * 1e3
    gl_uS = cell.area_cm2 / rm_ohm_cm2 * 1e6
    r_half = ra_ohm_cm * (cell.length * 1e-4 / 2.0) / (np.pi * (cell.diam * 1e-4 / 2.0) ** 2)
    lap = np.zeros((n, n), dtype=np.float64)
    for k, p in enumerate(cell.parent):
        if p >= 0:
            g = 1e6 / (r_half[k] + r_half[p])
            lap[k, k] += g
            lap[p, p] += g
            lap[k, p] -= g
            lap[p, k] -= g
    return c_nF, gl_uS, lap


def cable_frequency_transfer_currents(
    cell: klfp.CableCell,
    syn_weights: np.ndarray,
    freqs_hz: np.ndarray,
    *,
    cm_uF_cm2: float,
    rm_ohm_cm2: float,
    ra_ohm_cm: float,
) -> np.ndarray:
    """Solve (i*omega*C + G_L + lap) V(omega) = syn_weights; return outward I_trans = -lap @ V [F, n_comp]."""
    c_nF, gl_uS, lap = build_cable_laplacian(
        cell, cm_uF_cm2=cm_uF_cm2, rm_ohm_cm2=rm_ohm_cm2, ra_ohm_cm=ra_ohm_cm
    )
    omega_rad_ms = 2.0 * np.pi * np.asarray(freqs_hz, dtype=np.float64) * 1e-3
    w = np.asarray(syn_weights, dtype=np.complex128)
    out = np.zeros((omega_rad_ms.size, cell.n_comp), dtype=np.complex128)
    for fi, om in enumerate(omega_rad_ms):
        # c_nF * (rad/ms) = uS (1e-9 F * 1e3 / s = 1e-6 S = uS)
        Y = np.diag(gl_uS + 1j * om * c_nF) + lap
        V = np.linalg.solve(Y, w)
        out[fi] = -(lap @ V)
    return out


def equal_area_disk_radii(radius_um: float, n_radii: int = 32) -> np.ndarray:
    """Equal-area concentric disk quadrature radii (jaxfne.fields.kernel_lfp.line_source_matrix docstring)."""
    return radius_um * np.sqrt((np.arange(n_radii, dtype=np.float64) + 0.5) / float(n_radii))


def build_hagen_transfer_kernel(
    cell: klfp.CableCell,
    syn_weights: np.ndarray,
    contact_depths_um: np.ndarray,
    freqs_hz: np.ndarray,
    *,
    cm_uF_cm2: float,
    rm_ohm_cm2: float,
    ra_ohm_cm: float,
    radius_um: float,
    n_radii: int = 32,
    sigma_S_m: float = SIGMA_E,
    min_distance_um: float = 10.0,
    sigma_z_um: float = 0.0,
    boundary_mode: str = "infinite",
) -> tuple[np.ndarray, float]:
    """Return (K [n_contacts, F] in mV/pA, max_kirchhoff_err)."""
    itrans = cable_frequency_transfer_currents(
        cell,
        syn_weights,
        freqs_hz,
        cm_uF_cm2=cm_uF_cm2,
        rm_ohm_cm2=rm_ohm_cm2,
        ra_ohm_cm=ra_ohm_cm,
    )
    max_kirchhoff_err = float(np.max(np.abs(itrans.sum(axis=1))))
    radii = equal_area_disk_radii(radius_um, n_radii=n_radii)
    zc = np.asarray(contact_depths_um, dtype=np.float64)

    def _lead_at(dz: float) -> np.ndarray:
        L = klfp.line_source_matrix(
            cell, zc - dz, radii_um=radii, sigma_S_m=sigma_S_m, min_distance_um=min_distance_um
        )
        if boundary_mode == "pia_csf_wm_images":
            L_pia = klfp.line_source_matrix(
                cell, 2.0 * Z_PIA_UM - zc - dz, radii_um=radii, sigma_S_m=sigma_S_m, min_distance_um=min_distance_um
            )
            L_wm = klfp.line_source_matrix(
                cell, 2.0 * Z_WM_UM - zc - dz, radii_um=radii, sigma_S_m=sigma_S_m, min_distance_um=min_distance_um
            )
            L = L + GAMMA_PIA * L_pia + GAMMA_WM * L_wm
        elif boundary_mode != "infinite":
            raise ValueError(f"Unknown boundary_mode: {boundary_mode!r}")
        return L

    if sigma_z_um > 0.0:
        x_gh, w_gh = np.polynomial.hermite.hermgauss(11)
        dz_nodes = np.sqrt(2.0) * sigma_z_um * x_gh
        soma_z = float(cell.mid[0])
        keep = (soma_z + dz_nodes >= 0.0) & (soma_z + dz_nodes <= T_UM)
        dz_nodes = dz_nodes[keep]
        weights = w_gh[keep] / np.sum(w_gh[keep])
        L_mat = np.zeros((zc.size, cell.n_comp), dtype=np.float64)
        for dz, wt in zip(dz_nodes, weights):
            L_mat += wt * _lead_at(float(dz))
    else:
        L_mat = _lead_at(0.0)

    # line_source_matrix is mV/nA; 1 pA = 1e-3 nA -> K in mV/pA
    K = 1e-3 * (L_mat @ itrans.T)
    return K, max_kirchhoff_err


def apply_reference_operator(K: np.ndarray, mode: str) -> np.ndarray:
    """Apply linear recording-reference operator along axis 0 (contacts) before squaring."""
    if mode == "unipolar":
        return K
    if mode == "car":
        return K - K.mean(axis=0, keepdims=True)
    if mode == "bipolar":
        return K[1:] - K[:-1]
    if mode == "csd_1d":
        dz_mm = float(abs(mf.CHANNELS[1] - mf.CHANNELS[0]) * T_UM * 1e-3)
        K_pad = np.concatenate([K[:1], K, K[-1:]], axis=0)
        return -(K_pad[:-2] - 2.0 * K_pad[1:-1] + K_pad[2:]) / (dz_mm ** 2)
    raise ValueError(f"Unknown reference mode: {mode!r}")


def rall_sealed_cable_analytic_itrans(
    length_um: float,
    diam_um: float,
    freqs_hz: np.ndarray,
    x_edges_um: np.ndarray,
    *,
    cm_uF_cm2: float,
    rm_ohm_cm2: float,
    ra_ohm_cm: float,
) -> np.ndarray:
    """Exact Rall (1959) continuous-cable PDE transmembrane current integrated per bin [F, n_bins]."""
    tau_m_ms = cm_uF_cm2 * rm_ohm_cm2 * 1e-3
    lambda_0_um = 1e4 * np.sqrt((rm_ohm_cm2 * (diam_um * 1e-4)) / (4.0 * ra_ohm_cm))
    omega_rad_ms = 2.0 * np.pi * np.asarray(freqs_hz, dtype=np.float64) * 1e-3
    x0 = np.asarray(x_edges_um[:-1], dtype=np.float64)
    x1 = np.asarray(x_edges_um[1:], dtype=np.float64)
    out = np.zeros((omega_rad_ms.size, x0.size), dtype=np.complex128)
    for fi, om in enumerate(omega_rad_ms):
        gamma = np.sqrt(1.0 + 1j * om * tau_m_ms) / lambda_0_um
        denom = np.sinh(gamma * length_um)
        itrans = (np.sinh(gamma * (length_um - x0)) - np.sinh(gamma * (length_um - x1))) / denom
        itrans[0] -= 1.0  # inward unit point injection at x = 0
        out[fi] = itrans
    return out


def q1_rall_convergence_oracle() -> dict:
    """Q1: Continuous-cable PDE convergence check across N in {3, 15, 31, 63, 127}."""
    L_um = 600.0
    diam_um = 2.5
    freqs = np.array([20.0, 80.0], dtype=np.float64)
    z_soma = 1000.0
    contacts = np.linspace(300.0, 1100.0, 21)
    radii = np.array([100.0], dtype=np.float64)

    errs = {}
    kirchhoff = {}
    for n_comp in (3, 15, 31, 63, 127):
        cell = klfp.cable_cell([{"z0": z_soma, "z1": z_soma - L_um, "diam": diam_um, "n": n_comp, "parent": -1}])
        w = np.zeros(n_comp, dtype=np.float64)
        w[0] = 1.0
        it_num = cable_frequency_transfer_currents(cell, w, freqs, **PASSIVE_CANON)
        kirchhoff[str(n_comp)] = float(np.max(np.abs(it_num.sum(axis=1))))
        x_edges = np.linspace(0.0, L_um, n_comp + 1)
        it_exact = rall_sealed_cable_analytic_itrans(L_um, diam_um, freqs, x_edges, **PASSIVE_CANON)
        L_mat = klfp.line_source_matrix(cell, contacts, radii_um=radii, sigma_S_m=SIGMA_E, min_distance_um=1.0)
        phi_num = L_mat @ it_num.T
        phi_exact = L_mat @ it_exact.T
        rel_err = float(np.linalg.norm(phi_num - phi_exact) / np.linalg.norm(phi_exact))
        errs[str(n_comp)] = rel_err

    monotone = errs["127"] < errs["63"] < errs["31"] < errs["15"] < errs["3"]
    ok = bool(monotone and errs["31"] < 2e-3 and max(kirchhoff.values()) < 1e-12)
    return {
        "ok": ok,
        "monotone_convergence": monotone,
        "relative_lfp_errors_by_n_comp": errs,
        "max_kirchhoff_err": float(max(kirchhoff.values())),
    }


def q2_jaxfne_expm_equivalence() -> dict:
    """Q2: Compare jaxfne.fields.kernel_lfp.synapse_kernel FFT vs build_hagen_transfer_kernel."""
    cell = hc.hagen2016_cell("L5E", TARGET_BOUNDS_HAGEN_1750, merge=2)
    w = klfp.synapse_weights_in_depth_range(cell, TARGET_BOUNDS_HAGEN_1750[0], TARGET_BOUNDS_HAGEN_1750[2])
    tau_syn_ms = 5.0
    dt_ms = 0.05
    n_steps = 20000  # 1000.0 ms -> 1 Hz bins
    radii = equal_area_disk_radii(133.5, n_radii=32)

    k_time = klfp.synapse_kernel(
        cell,
        w,
        Z_CONTACTS_BELOW_PIA_UM,
        tau_syn_ms=tau_syn_ms,
        dt_ms=dt_ms,
        n_steps=n_steps,
        radii_um=radii,
        sigma_S_m=SIGMA_E,
        min_distance_um=10.0,
        **PASSIVE_CANON,
    )
    # rfft over 1000 ms gives bins at 1..150 Hz; kernel_lfp uses nA -> convert to mV/pA with 1e-3
    F_time = np.fft.rfft(k_time, axis=1)[:, 1:151] * 1e-3

    freqs = sc.F.astype(np.float64)
    K_freq, kirch_err = build_hagen_transfer_kernel(
        cell,
        w,
        Z_CONTACTS_BELOW_PIA_UM,
        freqs,
        radius_um=133.5,
        n_radii=32,
        sigma_S_m=SIGMA_E,
        min_distance_um=10.0,
        **PASSIVE_CANON,
    )
    # Continuous-time Fourier transform of exp(-t/tau) sampled at dt_ms: (1/dt) / (1/tau + i*omega)
    omega = 2.0 * np.pi * freqs * 1e-3
    H_syn = (1.0 / dt_ms) / (1.0 / tau_syn_ms + 1j * omega)
    F_freq = K_freq * H_syn[None, :]

    rel_frob_err = float(np.linalg.norm(F_time - F_freq) / np.linalg.norm(F_freq))
    return {
        "ok": bool(rel_frob_err < 1e-4 and kirch_err < 1e-12),
        "rel_frobenius_err_1_to_150hz": rel_frob_err,
        "max_kirchhoff_err": kirch_err,
        "n_comp_merge2": int(cell.n_comp),
    }


def _hagen_synapse_weights(cell: klfp.CableCell, pop: str, rec_type: str) -> np.ndarray:
    soma = float(cell.mid[0])
    if rec_type == "GABA_PV":
        w = np.zeros(cell.n_comp, dtype=np.float64)
        w[0] = 1.0  # perisomatic basket-cell target on soma compartment
        return w
    if rec_type == "GABA_SST":
        lo = float(min(cell.z0.min(), cell.z1.min()))
        hi = lo + max(80.0, 0.25 * (soma - lo))
        return klfp.synapse_weights_in_depth_range(cell, lo, hi)
    if rec_type == "AMPA":
        # Dendritic compartments only (excluding soma compartment 0)
        w = np.where(np.arange(cell.n_comp) > 0, cell.area_cm2, 0.0)
        return w / w.sum()
    raise ValueError(f"Unknown receptor type: {rec_type!r}")


def q3_hagen_discretization_convergence() -> dict:
    """Q3: Compartment convergence across merge in {1, 2, 4, 8} and Kirchhoff conservation."""
    freqs = sc.F.astype(np.float64)
    pops = ("L23E", "L4E", "L5E", "L6E")
    radii_map = {"L23E": 197.6, "L4E": 124.1, "L5E": 133.5, "L6E": 133.5}
    results = {}
    max_kirch = 0.0
    max_merge2_err = 0.0

    monotone_all = True
    for pop in pops:
        pop_res = {}
        for rec_type in ("AMPA", "GABA_PV", "GABA_SST"):
            ref_K = None
            by_merge = {}
            for merge in (1, 2, 4, 8):
                cell = hc.hagen2016_cell(pop, TARGET_BOUNDS_HAGEN_1750, merge=merge)
                w = _hagen_synapse_weights(cell, pop, rec_type)
                K, kerr = build_hagen_transfer_kernel(
                    cell,
                    w,
                    Z_CONTACTS_BELOW_PIA_UM,
                    freqs,
                    radius_um=radii_map[pop],
                    n_radii=32,
                    sigma_S_m=SIGMA_E,
                    min_distance_um=10.0,
                    **PASSIVE_CANON,
                )
                max_kirch = max(max_kirch, kerr)
                if merge == 1:
                    ref_K = K
                    rel = 0.0
                else:
                    rel = float(np.linalg.norm(K - ref_K) / np.linalg.norm(ref_K))
                if merge == 2:
                    max_merge2_err = max(max_merge2_err, rel)
                by_merge[str(merge)] = {"n_comp": int(cell.n_comp), "rel_err_vs_m1": rel}
            if not (
                by_merge["2"]["rel_err_vs_m1"] < by_merge["4"]["rel_err_vs_m1"]
                and by_merge["2"]["rel_err_vs_m1"] < by_merge["8"]["rel_err_vs_m1"]
            ):
                monotone_all = False
            pop_res[rec_type] = by_merge
        results[pop] = pop_res

    return {
        "ok": bool(max_kirch < 1e-12 and monotone_all and max_merge2_err < 0.08),
        "merge2_below_merge4_and_8": monotone_all,
        "max_kirchhoff_err": max_kirch,
        "max_merge2_rel_err_vs_merge1": max_merge2_err,
        "recommended_node0_merge": 1,
        "by_population": results,
    }


def _detect_burst_mask_1ms(r_smooth_1ms: np.ndarray, thresh_hz: float = 3.787, min_gap_ms: int = 50, pad_ms: int = 25) -> np.ndarray:
    raw = r_smooth_1ms > thresh_hz
    n = raw.size
    if not np.any(raw):
        return np.zeros(n, dtype=bool)
    padded = np.concatenate([[False], raw, [False]])
    starts = np.where(padded[1:] & ~padded[:-1])[0]
    ends = np.where(~padded[1:] & padded[:-1])[0]
    merged: list[tuple[int, int]] = []
    for st, en in zip(starts, ends):
        if merged and st - merged[-1][1] < min_gap_ms:
            merged[-1] = (merged[-1][0], int(en))
        else:
            merged.append((int(st), int(en)))
    final_epochs: list[tuple[int, int]] = []
    for st, en in merged:
        s_p, e_p = max(0, st - pad_ms), min(n, en + pad_ms)
        if final_epochs and s_p <= final_epochs[-1][1]:
            final_epochs[-1] = (final_epochs[-1][0], max(final_epochs[-1][1], e_p))
        else:
            final_epochs.append((s_p, e_p))
    mask = np.zeros(n, dtype=bool)
    for st, en in final_epochs:
        mask[st:en] = True
    return mask


def _smooth_taper_mask(mask_bool: np.ndarray, taper_ms: int = 10) -> np.ndarray:
    w = mask_bool.astype(np.float64)
    if taper_ms <= 0 or not np.any(mask_bool) or np.all(mask_bool):
        return w
    padded = np.concatenate([[False], mask_bool, [False]])
    starts = np.where(padded[1:] & ~padded[:-1])[0]
    ends = np.where(~padded[1:] & padded[:-1])[0]
    n = mask_bool.size
    for st in starts:
        if st > 0:
            s0 = max(0, st - taper_ms)
            k = st - s0
            t = np.linspace(0.0, np.pi, k + 2)[1:-1]
            w[s0:st] = np.maximum(w[s0:st], 0.5 * (1.0 - np.cos(t)))
    for en in ends:
        if en < n:
            e1 = min(n, en + taper_ms)
            k = e1 - en
            t = np.linspace(0.0, np.pi, k + 2)[1:-1]
            w[en:e1] = np.maximum(w[en:e1], 0.5 * (1.0 + np.cos(t)))
    return w


def q4_reference_cross_and_burst_checks() -> dict:
    """Q4: 3-term cross-spectral identity, common-mode nulls, and OCMA burst Parseval check."""
    rng = np.random.default_rng(77)
    A = rng.standard_normal((6, 150, 9, 9)) + 1j * rng.standard_normal((6, 150, 9, 9))
    S = np.einsum("wfui,wfvi->wfuv", A, A.conj())
    K_base = ra.build_transfer_kernel(sc.F)

    common = rng.standard_normal((1, 150, 9)) + 1j * rng.standard_normal((1, 150, 9))
    K_shifted = K_base + common

    ref_checks = {}
    for mode in ("unipolar", "car", "bipolar", "csd_1d"):
        K_m = apply_reference_operator(K_base, mode)
        K_ms = apply_reference_operator(K_shifted, mode)
        cm_diff = float(np.max(np.abs(K_ms - K_m)))

        P_win = np.einsum("cfi,wfij,cfj->wcf", K_m, S, K_m.conj()).real
        S_mean = S.mean(axis=0)
        P_full = P_win.mean(axis=0)
        idx9 = np.arange(9)
        S_diag = np.zeros_like(S_mean)
        S_diag[:, idx9, idx9] = S_mean[:, idx9, idx9]
        P_diag = np.einsum("cfi,fij,cfj->cf", K_m, S_diag, K_m.conj()).real
        within_mask = np.zeros((9, 9), dtype=bool)
        for b in range(3):
            sl = slice(3 * b, 3 * (b + 1))
            within_mask[sl, sl] = True
        within_mask[idx9, idx9] = False
        P_within = np.einsum("cfi,fij,cfj->cf", K_m, S_mean * within_mask[None], K_m.conj()).real
        inter_mask = ~within_mask
        inter_mask[idx9, idx9] = False
        P_inter = np.einsum("cfi,fij,cfj->cf", K_m, S_mean * inter_mask[None], K_m.conj()).real
        decomp_err = float(np.max(np.abs(P_full - (P_diag + P_within + P_inter))))
        ref_checks[mode] = {"n_channels": int(K_m.shape[0]), "common_mode_diff": cm_diff, "decomp_err": decomp_err}

    # OCMA burst-conditioned Parseval partition check
    t_ms = np.arange(6000, dtype=np.float64)
    rate_1ms = 0.7 + 0.3 * rng.standard_normal(6000)
    rate_1ms[1000:1060] += 8.0
    rate_1ms[3500:3560] += 8.0
    r_sm = gaussian_filter1d(rate_1ms, sigma=4.0)
    mask = _detect_burst_mask_1ms(r_sm)
    w_b = _smooth_taper_mask(mask, taper_ms=10)
    w_ib = 1.0 - w_b

    sig = rng.standard_normal((6000, 3))
    sig_b = sig * w_b[:, None]
    sig_ib = sig * w_ib[:, None]
    _, F_tot = rws.dpss_rfft(sig)
    _, F_b = rws.dpss_rfft(sig_b)
    _, F_ib = rws.dpss_rfft(sig_ib)
    # Parseval linear superposition in DPSS domain (before squaring)
    _, F_sum = rws.dpss_rfft(sig_b + sig_ib)
    parseval_err = float(np.max(np.abs(F_tot - (F_b + F_ib))) / np.max(np.abs(F_tot)))
    sum_err = float(np.max(np.abs(F_tot - F_sum)))

    ok = bool(
        ref_checks["unipolar"]["common_mode_diff"] > 1e-3
        and ref_checks["car"]["common_mode_diff"] < 1e-12
        and ref_checks["bipolar"]["common_mode_diff"] < 1e-12
        and ref_checks["csd_1d"]["common_mode_diff"] < 1e-12
        and max(v["decomp_err"] for v in ref_checks.values()) < 1e-12
        and parseval_err < 1e-12
        and sum_err < 1e-12
    )
    return {
        "ok": ok,
        "reference_operators": ref_checks,
        "ocma_burst_parseval_rel_err": parseval_err,
        "burst_duty_fraction": float(mask.mean()),
    }


def q5_provenance_and_cost_benchmark() -> dict:
    """Q5: Verify 68 self-contained .npz SHA-256s and benchmark Node 0 CPU wall time."""
    pinned = ra.load_pinned_sha256_map()
    np_md = (ROOT / "docs" / "laminar_motif" / "SEAL_NULL_POISSON.md").read_text(encoding="utf-8")
    import re

    for m in re.finditer(r"\|\s*\d+\s*\|\s*(e2x_\S+)\s*\|\s*([0-9a-f]{64})\s*\|", np_md):
        pinned[m.group(1)] = m.group(2)

    runs_65 = ra.collect_runs()
    e2x_dir = ROOT / "paper" / "_archive" / "jomission_lansa" / "data" / "weight_runs"
    e2x_paths = sorted(e2x_dir.glob("e2x_*.npz"))
    all_paths = [p[2] for p in runs_65] + e2x_paths

    verified = 0
    distinct_shas = set()
    for npz_p in all_paths:
        if not npz_p.is_file():
            raise FileNotFoundError(f"Missing {npz_p}")
        sha = s1.sha256_file(npz_p)
        tag = npz_p.stem
        if tag not in pinned or sha != pinned[tag]:
            raise RuntimeError(f"SHA mismatch or unpinned tag for {tag}: actual={sha}, pinned={pinned.get(tag)}")
        verified += 1
        distinct_shas.add(sha)

    o38s_main = sorted(Path("/mnt/d/repos/jomission/results/laminar_e2").glob("o38s_*.npz"))

    # Benchmark kernel build (3 pops x 3 receptors, merge=2)
    t0 = time.perf_counter()
    freqs = sc.F.astype(np.float64)
    for pop, rad in (("L23E", 197.6), ("L4E", 124.1), ("L5E", 133.5)):
        cell = hc.hagen2016_cell(pop, TARGET_BOUNDS_HAGEN_1750, merge=2)
        for rec_type in ("AMPA", "GABA_PV", "GABA_SST"):
            w = _hagen_synapse_weights(cell, pop, rec_type)
            build_hagen_transfer_kernel(
                cell,
                w,
                Z_CONTACTS_BELOW_PIA_UM,
                freqs,
                radius_um=rad,
                n_radii=32,
                sigma_S_m=SIGMA_E,
                min_distance_um=10.0,
                **PASSIVE_CANON,
            )
    kernel_build_s = float(time.perf_counter() - t0)

    # Benchmark 1 synthetic 8s 9-ch DPSS + 10-kernel projection
    rng = np.random.default_rng(0)
    g_syn = rng.standard_normal((80000, 9))
    t1 = time.perf_counter()
    g_1ms = g_syn[20000:].reshape(6000, 10, 9).mean(axis=1)
    _, F_g = rws.dpss_rfft(g_1ms)
    S_65 = np.einsum("wkfi,wkfj->wfij", F_g[:, :, 1:151, :], F_g[:, :, 1:151, :].conj()) / float(F_g.shape[1])
    K_dummy = np.ones((21, 150, 9), dtype=np.complex128)
    for _ in range(10):
        ra.forward_power_decomp(S_65, K_dummy)
    per_run_s = float(time.perf_counter() - t1)

    rss_mb = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
    projected_68_runs_s = kernel_build_s * 8.0 + per_run_s * 68.0
    return {
        "ok": bool(verified == 68),
        "n_self_contained_archives_verified": verified,
        "n_distinct_sha256": len(distinct_shas),
        "n_o38s_archives_on_main_checkout": len(o38s_main),
        "kernel_build_9ch_s": kernel_build_s,
        "per_run_dpss_plus_10_kernels_s": per_run_s,
        "projected_node0_68_runs_cpu_s": projected_68_runs_s,
        "peak_rss_mb": rss_mb,
    }


def main() -> None:
    q1 = q1_rall_convergence_oracle()
    q2 = q2_jaxfne_expm_equivalence()
    q3 = q3_hagen_discretization_convergence()
    q4 = q4_reference_cross_and_burst_checks()
    q5 = q5_provenance_and_cost_benchmark()
    all_ok = bool(q1["ok"] and q2["ok"] and q3["ok"] and q4["ok"] and q5["ok"])
    payload = {
        "schema": "jomission.node0_qual.v1",
        "all_ok": all_ok,
        "q1_rall_convergence": q1,
        "q2_jaxfne_expm_equivalence": q2,
        "q3_hagen_discretization": q3,
        "q4_reference_cross_burst": q4,
        "q5_provenance_and_cost": q5,
    }
    s1.assert_all_finite(payload)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    print(f"NODE0_QUAL_ALL_OK={all_ok} wrote {OUT_JSON}")
    if not all_ok:
        raise RuntimeError(f"Node 0 qualification failed: {payload}")


if __name__ == "__main__":
    main()
