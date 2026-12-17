#!/usr/bin/env python3
"""Node 0b: Source-Resolved Spectral Decomposition & Empirical Reference Verification.

Zero new spiking simulations. Streaming per-archive execution (peak RSS < 1000 MB) across:
  - Primary cohort: 68 archives (65 distinct SHA-256s: 15 T8B + 40 Stage2 + 10 EPH1_off + 3 e2x).
  - Secondary O38S cohort (strictly separate): 45 distinct archives (9 arms x 5 seeds;
    o38s_ref_s1 & o38s_nc_s1 verified duplicates excluded).

Separates 5 physical/modeling factors on the locked Node 0 Primary Unipolar Hagen 2016
(merge=1) operator:
  1. Source Amplitude (S/M/D & AMPA/PV/SST power, per-cell N_E normalization, F1_equal_broadband_amp, F1_per_cell_norm)
  2. Spectral Composition (AB/GM ratio, F2_flat_spectral_shape, F2_equal_band_amp)
  3. Geometry (kernel norms, F3_equal_kernel_norm, F3_equal_radius, F3_uniform_l5e_morph, F3_uniform_l23e_morph)
  4. Return Currents (exact K = K_syn + K_ret linearity, F4_dc_return)
  5. Cross-Spectral Contributions (exact 6-block S/M/D + within-unit 6-term partitions; F5_diag_only, F5_no_inter, F5_no_within)
Plus independent empirical recording-reference diagnostics (unipolar_inf, ref_pia_0um,
ref_guide_tube_200um, ref_car, ref_bipolar, ref_csd_1d) without operator selection.

Writes results/lansa_nulls/node0b_source_decomp/summary.json.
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
import lansa_nulls_rws_scan as rws  # noqa: E402
import pve_kin_1b_stage1_analyze as s1  # noqa: E402

OUT_JSON = ROOT / "results" / "lansa_nulls" / "node0b_source_decomp" / "summary.json"
NODE0_SUMMARY = ROOT / "results" / "lansa_nulls" / "node0_replay" / "summary.json"

N_E_BY_MOD = {"S": 5785.0, "M": 3668.0, "D": 2547.0}
MOD_SLICES = {"S": slice(0, 3), "M": slice(3, 6), "D": slice(6, 9)}
BLOCK_NAMES_6 = ("P_S", "P_M", "P_D", "P_SxM", "P_SxD", "P_MxD")

FREQS = sc.F.astype(np.float64)
B_AB = (FREQS >= 10.0) & (FREQS <= 30.0)
B_GM = (FREQS >= 50.0) & (FREQS <= 150.0)


def read_proc_vmhwm_mb() -> float:
    """Return process high-water mark RSS (VmHWM) in MB from /proc/self/status."""
    with Path("/proc/self/status").open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("VmHWM:"):
                parts = line.split()
                return float(parts[1]) / 1024.0
    raise RuntimeError("VmHWM not found in /proc/self/status")


def shift_cell_to_soma(cell: klfp.CableCell, target_soma_z: float) -> klfp.CableCell:
    """Return a copy of CableCell rigidly shifted so its soma sits at target_soma_z."""
    dz = float(target_soma_z) - float(cell.mid[0])
    return klfp.CableCell(
        z0=cell.z0 + dz,
        z1=cell.z1 + dz,
        diam=cell.diam,
        parent=cell.parent,
        area_factor=cell.area_factor,
    )


def build_syn_ret_split_kernel(
    cell: klfp.CableCell,
    syn_weights: np.ndarray,
    freqs_hz: np.ndarray,
    *,
    radius_um: float,
    dc_only: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Build (K_total, K_syn, K_ret, max_kirchhoff_err) on Z_CONTACTS_BELOW_PIA_UM."""
    c_nF, gl_uS, lap = n0q.build_cable_laplacian(cell, **n0q.PASSIVE_CANON)
    w = np.asarray(syn_weights, dtype=np.complex128)
    eval_freqs = np.zeros_like(freqs_hz) if dc_only else freqs_hz
    omega_rad_ms = 2.0 * np.pi * eval_freqs * 1e-3

    it_syn = np.broadcast_to(-w[None, :], (eval_freqs.size, cell.n_comp)).copy()
    it_tot = np.zeros((eval_freqs.size, cell.n_comp), dtype=np.complex128)
    it_ret_solve = np.zeros((eval_freqs.size, cell.n_comp), dtype=np.complex128)
    for fi, om in enumerate(omega_rad_ms):
        Y = np.diag(gl_uS + 1j * om * c_nF) + lap
        V = np.linalg.solve(Y, w)
        it_tot[fi] = -(lap @ V)
        it_ret_solve[fi] = (gl_uS + 1j * om * c_nF) * V
    it_ret = it_tot - it_syn
    solve_res = float(np.max(np.abs(it_ret - it_ret_solve)) / max(float(np.max(np.abs(it_tot))), 1e-30))
    if solve_res >= 1e-9:
        raise RuntimeError(f"Linear solve residual in split kernel: {solve_res:.3e}")

    max_kirch = float(np.max(np.abs(it_tot.sum(axis=1))))
    if max_kirch >= 1e-12:
        raise RuntimeError(f"Kirchhoff violation in split kernel: {max_kirch:.3e}")

    radii = n0q.equal_area_disk_radii(radius_um, n_radii=32)
    L_mat = klfp.line_source_matrix(
        cell, n0q.Z_CONTACTS_BELOW_PIA_UM, radii_um=radii, sigma_S_m=n0q.SIGMA_E, min_distance_um=10.0
    )
    K_syn = 1e-3 * (L_mat @ it_syn.T)
    K_ret = 1e-3 * (L_mat @ it_ret.T)
    K_tot = 1e-3 * (L_mat @ it_tot.T)
    return K_tot, K_syn, K_ret, max_kirch


def build_reference_point_kernel(
    cell: klfp.CableCell,
    syn_weights: np.ndarray,
    freqs_hz: np.ndarray,
    *,
    radius_um: float,
    z_ref_um: float,
) -> np.ndarray:
    """Compute [1, F] transfer kernel at single reference electrode depth z_ref_um."""
    K_ref, kerr = n0q.build_hagen_transfer_kernel(
        cell,
        syn_weights,
        np.array([z_ref_um], dtype=np.float64),
        freqs_hz,
        radius_um=radius_um,
        n_radii=32,
        sigma_S_m=n0q.SIGMA_E,
        min_distance_um=10.0,
        **n0q.PASSIVE_CANON,
    )
    if kerr >= 1e-12:
        raise RuntimeError(f"Kirchhoff violation in ref point kernel: {kerr:.3e}")
    return K_ref[0]


def build_node0b_kernels() -> tuple[dict[str, np.ndarray], dict]:
    """Build all locked Node 0b geometry, return-current, and reference kernels."""
    cells_prim = {mod: hc.hagen2016_cell(n0r.POP_BY_MODULE[mod], n0q.TARGET_BOUNDS_HAGEN_1750, merge=1) for mod in ra.MODULES}
    soma_z = {mod: float(cells_prim[mod].mid[0]) for mod in ra.MODULES}

    K_prim = np.zeros((21, FREQS.size, 9), dtype=np.complex128)
    K_syn = np.zeros((21, FREQS.size, 9), dtype=np.complex128)
    K_ret = np.zeros((21, FREQS.size, 9), dtype=np.complex128)
    K_dc = np.zeros((21, FREQS.size, 9), dtype=np.complex128)
    K_eq_rad = np.zeros((21, FREQS.size, 9), dtype=np.complex128)
    K_uni_l5 = np.zeros((21, FREQS.size, 9), dtype=np.complex128)
    K_uni_l23 = np.zeros((21, FREQS.size, 9), dtype=np.complex128)
    K_pia0 = np.zeros((21, FREQS.size, 9), dtype=np.complex128)
    K_gt200 = np.zeros((21, FREQS.size, 9), dtype=np.complex128)

    max_kirch = 0.0
    max_split_err = 0.0

    for ci, (mod, rec) in enumerate(ra.CHANNEL_ORDER):
        cell = cells_prim[mod]
        pop = n0r.POP_BY_MODULE[mod]
        rad = n0r.RADII_EPH1[mod]
        w = n0q._hagen_synapse_weights(cell, pop, rec)

        Kt, Ks, Kr, ke = build_syn_ret_split_kernel(cell, w, FREQS, radius_um=rad, dc_only=False)
        K_prim[:, :, ci] = Kt
        K_syn[:, :, ci] = Ks
        K_ret[:, :, ci] = Kr
        max_kirch = max(max_kirch, ke)

        K_check, ke2 = n0q.build_hagen_transfer_kernel(
            cell, w, n0q.Z_CONTACTS_BELOW_PIA_UM, FREQS, radius_um=rad, n_radii=32, sigma_S_m=n0q.SIGMA_E, min_distance_um=10.0, **n0q.PASSIVE_CANON
        )
        max_kirch = max(max_kirch, ke2)
        max_split_err = max(max_split_err, float(np.max(np.abs(Kt - K_check)) / max(float(np.max(np.abs(K_check))), 1e-30)))

        K_dc_c, _, _, ke_dc = build_syn_ret_split_kernel(cell, w, FREQS, radius_um=rad, dc_only=True)
        K_dc[:, :, ci] = K_dc_c
        max_kirch = max(max_kirch, ke_dc)

        K_er, ke_er = n0q.build_hagen_transfer_kernel(
            cell, w, n0q.Z_CONTACTS_BELOW_PIA_UM, FREQS, radius_um=150.0, n_radii=32, sigma_S_m=n0q.SIGMA_E, min_distance_um=10.0, **n0q.PASSIVE_CANON
        )
        K_eq_rad[:, :, ci] = K_er
        max_kirch = max(max_kirch, ke_er)

        # Uniform morphology (L5E or L23E rigidly shifted to each layer's soma depth)
        c_l5 = shift_cell_to_soma(cells_prim["D"], soma_z[mod])
        w_l5 = n0q._hagen_synapse_weights(c_l5, "L5E", rec)
        K_u5, ke_u5 = n0q.build_hagen_transfer_kernel(
            c_l5, w_l5, n0q.Z_CONTACTS_BELOW_PIA_UM, FREQS, radius_um=rad, n_radii=32, sigma_S_m=n0q.SIGMA_E, min_distance_um=10.0, **n0q.PASSIVE_CANON
        )
        K_uni_l5[:, :, ci] = K_u5
        max_kirch = max(max_kirch, ke_u5)

        c_l23 = shift_cell_to_soma(cells_prim["S"], soma_z[mod])
        w_l23 = n0q._hagen_synapse_weights(c_l23, "L23E", rec)
        K_u23, ke_u23 = n0q.build_hagen_transfer_kernel(
            c_l23, w_l23, n0q.Z_CONTACTS_BELOW_PIA_UM, FREQS, radius_um=rad, n_radii=32, sigma_S_m=n0q.SIGMA_E, min_distance_um=10.0, **n0q.PASSIVE_CANON
        )
        K_uni_l23[:, :, ci] = K_u23
        max_kirch = max(max_kirch, ke_u23)

        # Physical reference geometries
        K_p0 = build_reference_point_kernel(cell, w, FREQS, radius_um=rad, z_ref_um=0.0)
        K_g2 = build_reference_point_kernel(cell, w, FREQS, radius_um=rad, z_ref_um=-200.0)
        K_pia0[:, :, ci] = Kt - K_p0[None, :]
        K_gt200[:, :, ci] = Kt - K_g2[None, :]

    # F3_equal_kernel_norm: equalize ||K_u||_F across S, M, D
    norms = {m: float(np.linalg.norm(K_prim[:, :, MOD_SLICES[m]])) for m in ra.MODULES}
    mean_norm = float(np.mean(list(norms.values())))
    K_eq_norm = K_prim.copy()
    for m in ra.MODULES:
        K_eq_norm[:, :, MOD_SLICES[m]] *= mean_norm / norms[m]

    # Linear reference operators
    K_car = n0q.apply_reference_operator(K_prim, "car")
    K_bip = n0q.apply_reference_operator(K_prim, "bipolar")
    K_csd = n0q.apply_reference_operator(K_prim, "csd_1d")

    # C2 & C3 checks
    pia0_contact0_err = float(np.max(np.abs(K_pia0[0])))
    if max_split_err >= 1e-12 or pia0_contact0_err >= 1e-15:
        raise RuntimeError(f"C2/C3 violation: split={max_split_err:.3e}, pia0_c0={pia0_contact0_err:.3e}")

    kernels = {
        "primary": K_prim,
        "K_syn": K_syn,
        "K_ret": K_ret,
        "F3_equal_kernel_norm": K_eq_norm,
        "F3_equal_radius": K_eq_rad,
        "F3_uniform_l5e_morph": K_uni_l5,
        "F3_uniform_l23e_morph": K_uni_l23,
        "F4_dc_return": K_dc,
        "ref_pia_0um": K_pia0,
        "ref_guide_tube_200um": K_gt200,
        "ref_car": K_car,
        "ref_bipolar": K_bip,
        "ref_csd_1d": K_csd,
    }
    kernel_norms = {
        f"{m}_{r}": float(np.linalg.norm(K_prim[:, :, i]))
        for i, (m, r) in enumerate(ra.CHANNEL_ORDER)
    }
    meta = {
        "max_kirchhoff_err": max_kirch,
        "max_syn_ret_split_rel_err": max_split_err,
        "pia0_contact0_max_abs": pia0_contact0_err,
        "module_frob_norms": norms,
        "channel_frob_norms": kernel_norms,
    }
    return kernels, meta


def verify_common_mode_nulls(kernels: dict[str, np.ndarray]) -> dict[str, float]:
    """C3: Verify common-mode shift annihilation on all referenced operators."""
    rng = np.random.default_rng(20261206)
    common = rng.standard_normal((1, FREQS.size, 9)) + 1j * rng.standard_normal((1, FREQS.size, 9))
    K_p = kernels["primary"]
    # For point-referenced kernels, common-mode shift at probe + reference cancels identically
    # For linear operators (car, bipolar, csd_1d), apply_reference_operator(K_p + common) == apply_reference_operator(K_p)
    cm_errs = {}
    for mode, kname in (("car", "ref_car"), ("bipolar", "ref_bipolar"), ("csd_1d", "ref_csd_1d")):
        K_shifted = n0q.apply_reference_operator(K_p + common, mode)
        cm_errs[kname] = float(np.max(np.abs(K_shifted - kernels[kname])))
        if cm_errs[kname] >= 1e-12:
            raise RuntimeError(f"C3 common-mode failure on {kname}: {cm_errs[kname]:.3e}")
    # For pia_0um and guide_tube_200um, (K + c) - (K_ref + c) == K - K_ref identically
    for kname in ("ref_pia_0um", "ref_guide_tube_200um"):
        diff = (K_p + common) - ((K_p - kernels[kname]) + common) - kernels[kname]
        cm_errs[kname] = float(np.max(np.abs(diff)))
        if cm_errs[kname] >= 1e-12:
            raise RuntimeError(f"C3 common-mode failure on {kname}: {cm_errs[kname]:.3e}")
    return cm_errs


def partition_6block_and_within(S_mean: np.ndarray, K: np.ndarray) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], float]:
    """C1: Exact 6-block S/M/D partition and within-module 6-term partition."""
    P_full = np.einsum("cfi,fij,cfj->cf", K, S_mean, K.conj()).real
    blocks: dict[str, np.ndarray] = {}
    for mod, sl in MOD_SLICES.items():
        mask = np.zeros((9, 9), dtype=bool)
        mask[sl, sl] = True
        blocks[f"P_{mod}"] = np.einsum("cfi,fij,cfj->cf", K, S_mean * mask[None], K.conj()).real
    for m1, m2, bname in (("S", "M", "P_SxM"), ("S", "D", "P_SxD"), ("M", "D", "P_MxD")):
        mask = np.zeros((9, 9), dtype=bool)
        mask[MOD_SLICES[m1], MOD_SLICES[m2]] = True
        mask[MOD_SLICES[m2], MOD_SLICES[m1]] = True
        blocks[bname] = np.einsum("cfi,fij,cfj->cf", K, S_mean * mask[None], K.conj()).real

    sum_6 = sum(blocks.values())
    scale = max(1.0, float(np.max(np.abs(P_full))))
    err_6 = float(np.max(np.abs(P_full - sum_6)) / scale)
    if err_6 >= 1e-12:
        raise RuntimeError(f"C1 6-block partition failed: {err_6:.3e}")

    # Within-module receptor + cross partition for S, M, D
    within_terms: dict[str, np.ndarray] = {}
    for mod, sl in MOD_SLICES.items():
        idx0 = sl.start
        recs = ("AMPA", "PV", "SST")
        acc = np.zeros_like(P_full)
        for ri, rname in enumerate(recs):
            mask = np.zeros((9, 9), dtype=bool)
            mask[idx0 + ri, idx0 + ri] = True
            term = np.einsum("cfi,fij,cfj->cf", K, S_mean * mask[None], K.conj()).real
            within_terms[f"{mod}_{rname}"] = term
            acc += term
        for i1, i2, cname in ((0, 1, "AMPAxPV"), (0, 2, "AMPAxSST"), (1, 2, "PVxSST")):
            mask = np.zeros((9, 9), dtype=bool)
            mask[idx0 + i1, idx0 + i2] = True
            mask[idx0 + i2, idx0 + i1] = True
            term = np.einsum("cfi,fij,cfj->cf", K, S_mean * mask[None], K.conj()).real
            within_terms[f"{mod}_{cname}"] = term
            acc += term
        err_w = float(np.max(np.abs(blocks[f"P_{mod}"] - acc)) / scale)
        if err_w >= 1e-12:
            raise RuntimeError(f"C1 within-module partition failed for {mod}: {err_w:.3e}")

    return blocks, within_terms, err_6


def transform_S_counterfactual(S_9: np.ndarray, mode: str) -> np.ndarray:
    """Apply exact F1/F2/F5 counterfactual transformation to S_9 [W, 150, 9, 9]."""
    S_out = S_9.copy()
    if mode == "F1_equal_broadband_amp":
        S_mean = S_9.mean(axis=0)
        tot_p = {m: float(np.sum(np.trace(S_mean[:, MOD_SLICES[m], MOD_SLICES[m]], axis1=1, axis2=2).real)) for m in ra.MODULES}
        tgt = float(np.mean(list(tot_p.values())))
        scale = np.ones(9, dtype=np.float64)
        for m in ra.MODULES:
            scale[MOD_SLICES[m]] = np.sqrt(tgt / max(tot_p[m], 1e-30))
        S_out *= scale[None, None, :, None] * scale[None, None, None, :]
        return S_out
    if mode == "F1_per_cell_norm":
        scale = np.ones(9, dtype=np.float64)
        for m in ra.MODULES:
            scale[MOD_SLICES[m]] = 1.0 / N_E_BY_MOD[m]
        S_out *= scale[None, None, :, None] * scale[None, None, None, :]
        return S_out
    if mode == "F2_flat_spectral_shape":
        S_mean = S_9.mean(axis=0)
        idx9 = np.arange(9)
        diag_mean = np.mean(S_mean[:, idx9, idx9].real, axis=0)  # [9]
        diag_f = np.maximum(S_mean[:, idx9, idx9].real, 1e-30)  # [150, 9]
        ratio = np.sqrt(diag_mean[None, :] / diag_f)  # [150, 9]
        S_out *= ratio[None, :, :, None] * ratio[None, :, None, :]
        return S_out
    if mode == "F2_equal_band_amp":
        S_mean = S_9.mean(axis=0)
        scale = np.ones((FREQS.size, 9), dtype=np.float64)
        for bmask in (B_AB, B_GM):
            tot_p = {
                m: float(np.sum(np.trace(S_mean[bmask][:, MOD_SLICES[m], MOD_SLICES[m]], axis1=1, axis2=2).real))
                for m in ra.MODULES
            }
            tgt = float(np.mean(list(tot_p.values())))
            for m in ra.MODULES:
                scale[bmask, MOD_SLICES[m]] = np.sqrt(tgt / max(tot_p[m], 1e-30))
        S_out *= scale[None, :, :, None] * scale[None, :, None, :]
        return S_out
    if mode == "F5_diag_only":
        idx9 = np.arange(9)
        mask = np.zeros((9, 9), dtype=bool)
        mask[idx9, idx9] = True
        return S_out * mask[None, None, :, :]
    if mode == "F5_no_inter":
        mask = np.zeros((9, 9), dtype=bool)
        for sl in MOD_SLICES.values():
            mask[sl, sl] = True
        return S_out * mask[None, None, :, :]
    if mode == "F5_no_within":
        mask = np.ones((9, 9), dtype=bool)
        idx9 = np.arange(9)
        for sl in MOD_SLICES.values():
            mask[sl, sl] = False
        mask[idx9, idx9] = True
        return S_out * mask[None, None, :, :]
    raise ValueError(f"Unknown counterfactual mode: {mode!r}")


def _evaluate_one_archive(
    npz_p: Path,
    json_p: Path,
    expected_sha: str,
    kernels: dict[str, np.ndarray],
    sealed_n0_run: dict | None,
) -> dict:
    """Stream one archive, verify SHA-256 & Node 0 parity, compute all 5 factors + refs."""
    sha = s1.sha256_file(npz_p)
    if sha != expected_sha:
        raise RuntimeError(f"K2 SHA-256 mismatch for {npz_p.stem}: {sha} != {expected_sha}")
    rec = json.loads(json_p.read_text(encoding="utf-8"))
    with np.load(npz_p) as z:
        g_nS = z["g_nS"].astype(np.float64)
    dt_ms = float(rec["dt_ms"])
    g_9, rev_9 = ra.extract_grouped_conductances(g_nS, rec)
    g_1ms = rws.bin_1ms_post_discard(g_9, dt_ms, 2.0)
    _, F_g = rws.dpss_rfft(g_1ms)
    I_65 = F_g[:, :, 1:151, :] * (rev_9 - (-65.0))[None, None, None, :]
    S_65 = np.einsum("wkfi,wkfj->wfij", I_65, I_65.conj()) / float(I_65.shape[1])
    S_mean = S_65.mean(axis=0)

    # C5: Parity against sealed Node 0 summary.json
    max_n0_parity = 0.0
    K_prim = kernels["primary"]

    scores = {}
    kernel_eval_names = (
        "primary",
        "F3_equal_kernel_norm",
        "F3_equal_radius",
        "F3_uniform_l5e_morph",
        "F3_uniform_l23e_morph",
        "F4_dc_return",
        "ref_pia_0um",
        "ref_guide_tube_200um",
        "ref_car",
        "ref_bipolar",
        "ref_csd_1d",
    )
    for kname in kernel_eval_names:
        tgt = n0r.PROTO_BIPOLAR if kname == "ref_bipolar" else sc.PROTO
        ch_grid = n0r.CHANNELS_BIPOLAR if kname == "ref_bipolar" else mf.CHANNELS
        res = n0r.score_forward_power(S_65, kernels[kname], proto_target=tgt, channels_grid=ch_grid)
        scores[kname] = {
            "r_ab": res["r_ab"],
            "r_gm": res["r_gm"],
            "r_proto": res["r_proto"],
            "mid_gamma": res["mid_gamma"],
            "prof_ab": res["prof_ab"],
            "prof_gm": res["prof_gm"],
        }
        if sealed_n0_run is not None and kname in ("primary", "ref_car", "ref_bipolar", "ref_csd_1d"):
            for mk in ("r_ab", "r_gm", "r_proto", "mid_gamma"):
                err = abs(res[mk] - sealed_n0_run["kernels"][kname][mk])
                max_n0_parity = max(max_n0_parity, err)
                if err >= 1e-12:
                    raise RuntimeError(f"C5 Node 0 parity mismatch on {npz_p.stem}/{kname}/{mk}: {err:.3e}")

    # S-level counterfactuals evaluated on primary kernel
    for cf_name in (
        "F1_equal_broadband_amp",
        "F1_per_cell_norm",
        "F2_flat_spectral_shape",
        "F2_equal_band_amp",
        "F5_diag_only",
        "F5_no_inter",
        "F5_no_within",
    ):
        S_cf = transform_S_counterfactual(S_65, cf_name)
        res = n0r.score_forward_power(S_cf, K_prim)
        scores[cf_name] = {
            "r_ab": res["r_ab"],
            "r_gm": res["r_gm"],
            "r_proto": res["r_proto"],
            "mid_gamma": res["mid_gamma"],
            "prof_ab": res["prof_ab"],
            "prof_gm": res["prof_gm"],
        }

    # Source input current power [9] in AB and GM
    idx9 = np.arange(9)
    S_diag_f = S_mean[:, idx9, idx9].real  # [150, 9]
    src_ab = S_diag_f[B_AB].mean(axis=0)
    src_gm = S_diag_f[B_GM].mean(axis=0)

    # 6-block + within-module partition on primary
    blocks, within_terms, err_6 = partition_6block_and_within(S_mean, K_prim)
    P_full = sum(blocks.values())
    tot_ab = float(np.sum(P_full[:, B_AB]))
    tot_gm = float(np.sum(P_full[:, B_GM]))
    block_shares_ab = {bn: float(np.sum(blocks[bn][:, B_AB]) / max(tot_ab, 1e-30)) for bn in BLOCK_NAMES_6}
    block_shares_gm = {bn: float(np.sum(blocks[bn][:, B_GM]) / max(tot_gm, 1e-30)) for bn in BLOCK_NAMES_6}
    within_shares_ab = {wn: float(np.sum(within_terms[wn][:, B_AB]) / max(tot_ab, 1e-30)) for wn in within_terms}
    within_shares_gm = {wn: float(np.sum(within_terms[wn][:, B_GM]) / max(tot_gm, 1e-30)) for wn in within_terms}

    # Depth-resolved power profiles [21] for P_S, P_M, P_D, P_cross_inter (normalized by max_c P_full_band)
    p_ab_max = max(float(np.max(P_full[:, B_AB].mean(axis=1))), 1e-30)
    p_gm_max = max(float(np.max(P_full[:, B_GM].mean(axis=1))), 1e-30)
    depth_budget_ab = {
        "P_S": (blocks["P_S"][:, B_AB].mean(axis=1) / p_ab_max).tolist(),
        "P_M": (blocks["P_M"][:, B_AB].mean(axis=1) / p_ab_max).tolist(),
        "P_D": (blocks["P_D"][:, B_AB].mean(axis=1) / p_ab_max).tolist(),
        "P_inter": ((blocks["P_SxM"] + blocks["P_SxD"] + blocks["P_MxD"])[:, B_AB].mean(axis=1) / p_ab_max).tolist(),
    }
    depth_budget_gm = {
        "P_S": (blocks["P_S"][:, B_GM].mean(axis=1) / p_gm_max).tolist(),
        "P_M": (blocks["P_M"][:, B_GM].mean(axis=1) / p_gm_max).tolist(),
        "P_D": (blocks["P_D"][:, B_GM].mean(axis=1) / p_gm_max).tolist(),
        "P_inter": ((blocks["P_SxM"] + blocks["P_SxD"] + blocks["P_MxD"])[:, B_GM].mean(axis=1) / p_gm_max).tolist(),
    }

    # Synaptic vs Return current power split: P_full = P_syn + P_ret + P_interf
    P_syn = np.einsum("cfi,fij,cfj->cf", kernels["K_syn"], S_mean, kernels["K_syn"].conj()).real
    P_ret = np.einsum("cfi,fij,cfj->cf", kernels["K_ret"], S_mean, kernels["K_ret"].conj()).real
    P_interf = P_full - (P_syn + P_ret)
    syn_ret_shares_ab = {
        "P_syn": float(np.sum(P_syn[:, B_AB]) / max(tot_ab, 1e-30)),
        "P_ret": float(np.sum(P_ret[:, B_AB]) / max(tot_ab, 1e-30)),
        "P_interf": float(np.sum(P_interf[:, B_AB]) / max(tot_ab, 1e-30)),
    }
    syn_ret_shares_gm = {
        "P_syn": float(np.sum(P_syn[:, B_GM]) / max(tot_gm, 1e-30)),
        "P_ret": float(np.sum(P_ret[:, B_GM]) / max(tot_gm, 1e-30)),
        "P_interf": float(np.sum(P_interf[:, B_GM]) / max(tot_gm, 1e-30)),
    }

    del g_nS, g_9, g_1ms, F_g, I_65, S_65
    gc.collect()

    return {
        "scores": scores,
        "src_ab": src_ab.tolist(),
        "src_gm": src_gm.tolist(),
        "block_shares_ab": block_shares_ab,
        "block_shares_gm": block_shares_gm,
        "within_shares_ab": within_shares_ab,
        "within_shares_gm": within_shares_gm,
        "syn_ret_shares_ab": syn_ret_shares_ab,
        "syn_ret_shares_gm": syn_ret_shares_gm,
        "depth_budget_ab": depth_budget_ab,
        "depth_budget_gm": depth_budget_gm,
        "max_6block_err": err_6,
        "max_n0_parity_err": max_n0_parity,
    }


def _aggregate_group(rows: list[dict], factor_names: tuple[str, ...]) -> dict:
    """Aggregate group-level statistics, paired factor deltas vs primary, and mean budgets."""
    n = len(rows)
    factors = {}
    prim_ab = [r["scores"]["primary"]["r_ab"] for r in rows]
    prim_gm = [r["scores"]["primary"]["r_gm"] for r in rows]

    for fn in factor_names:
        v_ab = [r["scores"][fn]["r_ab"] for r in rows]
        v_gm = [r["scores"][fn]["r_gm"] for r in rows]
        v_rp = [r["scores"][fn]["r_proto"] for r in rows]
        v_mg = [r["scores"][fn]["mid_gamma"] for r in rows]
        d_ab = n0r.paired_stats(v_ab, prim_ab) if n >= 2 and fn != "primary" else None
        d_gm = n0r.paired_stats(v_gm, prim_gm) if n >= 2 and fn != "primary" else None
        factors[fn] = {
            "r_ab": n0r.summarize_series(v_ab),
            "r_gm": n0r.summarize_series(v_gm),
            "r_proto": n0r.summarize_series(v_rp),
            "mid_gamma": n0r.summarize_series(v_mg),
            "delta_vs_primary_r_ab": d_ab,
            "delta_vs_primary_r_gm": d_gm,
            "mean_prof_ab": np.mean([r["scores"][fn]["prof_ab"] for r in rows], axis=0).tolist(),
            "mean_prof_gm": np.mean([r["scores"][fn]["prof_gm"] for r in rows], axis=0).tolist(),
        }

    # Holm-Bonferroni across the non-primary factors within this group (parametric paired-t)
    if n >= 2:
        non_prim = [fn for fn in factor_names if fn != "primary"]
        for metric_key, delta_key in (("r_ab", "delta_vs_primary_r_ab"), ("r_gm", "delta_vs_primary_r_gm")):
            pvals = [factors[fn][delta_key]["p_t"] for fn in non_prim]
            hps = n0r.holm_bonferroni(pvals)
            for fn, hp in zip(non_prim, hps):
                factors[fn][delta_key]["p_holm_parametric"] = hp

    src_ab_mean = np.mean([r["src_ab"] for r in rows], axis=0)
    src_gm_mean = np.mean([r["src_gm"] for r in rows], axis=0)
    mod_ab = {m: float(np.sum(src_ab_mean[MOD_SLICES[m]])) for m in ra.MODULES}
    mod_gm = {m: float(np.sum(src_gm_mean[MOD_SLICES[m]])) for m in ra.MODULES}

    return {
        "n": n,
        "factors": factors,
        "source_input_power": {
            "channel_ab_mean": {f"{m}_{rec}": float(src_ab_mean[i]) for i, (m, rec) in enumerate(ra.CHANNEL_ORDER)},
            "channel_gm_mean": {f"{m}_{rec}": float(src_gm_mean[i]) for i, (m, rec) in enumerate(ra.CHANNEL_ORDER)},
            "module_ab_mean": mod_ab,
            "module_gm_mean": mod_gm,
            "module_ab_per_cell_mean": {m: float(mod_ab[m] / (N_E_BY_MOD[m] ** 2)) for m in ra.MODULES},
            "module_gm_per_cell_mean": {m: float(mod_gm[m] / (N_E_BY_MOD[m] ** 2)) for m in ra.MODULES},
        },
        "block_shares_ab_mean": {bn: float(np.mean([r["block_shares_ab"][bn] for r in rows])) for bn in BLOCK_NAMES_6},
        "block_shares_gm_mean": {bn: float(np.mean([r["block_shares_gm"][bn] for r in rows])) for bn in BLOCK_NAMES_6},
        "within_shares_ab_mean": {
            wn: float(np.mean([r["within_shares_ab"][wn] for r in rows])) for wn in rows[0]["within_shares_ab"]
        },
        "within_shares_gm_mean": {
            wn: float(np.mean([r["within_shares_gm"][wn] for r in rows])) for wn in rows[0]["within_shares_gm"]
        },
        "syn_ret_shares_ab_mean": {
            k: float(np.mean([r["syn_ret_shares_ab"][k] for r in rows])) for k in ("P_syn", "P_ret", "P_interf")
        },
        "syn_ret_shares_gm_mean": {
            k: float(np.mean([r["syn_ret_shares_gm"][k] for r in rows])) for k in ("P_syn", "P_ret", "P_interf")
        },
        "depth_budget_ab_mean": {
            k: np.mean([r["depth_budget_ab"][k] for r in rows], axis=0).tolist() for k in ("P_S", "P_M", "P_D", "P_inter")
        },
        "depth_budget_gm_mean": {
            k: np.mean([r["depth_budget_gm"][k] for r in rows], axis=0).tolist() for k in ("P_S", "P_M", "P_D", "P_inter")
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    kernels, kernel_meta = build_node0b_kernels()
    cm_errs = verify_common_mode_nulls(kernels)

    sealed_n0 = json.loads(NODE0_SUMMARY.read_text(encoding="utf-8"))
    n0_prim_by_tag = {r["tag"]: r for r in sealed_n0["primary_runs"]}
    n0_o38s_by_tag = {r["tag"]: r for r in sealed_n0["secondary_o38s_runs"]}

    prim_inv, pinned_shas = n0r.load_primary_archive_inventory()
    o38s_inv, o38s_dups = n0r.load_o38s_inventory()

    prim_groups_raw: dict[str, list[dict]] = {}
    distinct_prim_shas = set()
    max_6block_err = 0.0
    max_n0_parity_err = 0.0

    for cohort, arm, seed, npz_p, json_p in prim_inv:
        tag = npz_p.stem
        res = _evaluate_one_archive(npz_p, json_p, pinned_shas[tag], kernels, n0_prim_by_tag[tag])
        res["seed"] = seed
        res["tag"] = tag
        distinct_prim_shas.add(n0_prim_by_tag[tag]["npz_sha256"])
        max_6block_err = max(max_6block_err, res["max_6block_err"])
        max_n0_parity_err = max(max_n0_parity_err, res["max_n0_parity_err"])
        gk = f"{cohort}:{arm}" if cohort != "e2x" else arm
        prim_groups_raw.setdefault(gk, []).append(res)

    o38s_groups_raw: dict[str, list[dict]] = {}
    for arm, seed, npz_p, json_p, sha_exp in o38s_inv:
        tag = npz_p.stem
        res = _evaluate_one_archive(npz_p, json_p, sha_exp, kernels, n0_o38s_by_tag[tag])
        res["seed"] = seed
        res["tag"] = tag
        max_6block_err = max(max_6block_err, res["max_6block_err"])
        max_n0_parity_err = max(max_n0_parity_err, res["max_n0_parity_err"])
        o38s_groups_raw.setdefault(arm, []).append(res)

    factor_names = (
        "primary",
        "F1_equal_broadband_amp",
        "F1_per_cell_norm",
        "F2_flat_spectral_shape",
        "F2_equal_band_amp",
        "F3_equal_kernel_norm",
        "F3_equal_radius",
        "F3_uniform_l5e_morph",
        "F3_uniform_l23e_morph",
        "F4_dc_return",
        "F5_diag_only",
        "F5_no_inter",
        "F5_no_within",
        "ref_pia_0um",
        "ref_guide_tube_200um",
        "ref_car",
        "ref_bipolar",
        "ref_csd_1d",
    )

    primary_groups = {
        gk: _aggregate_group(sorted(grp, key=lambda x: x["seed"]), factor_names)
        for gk, grp in prim_groups_raw.items()
    }
    secondary_o38s = {
        arm: _aggregate_group(sorted(o38s_groups_raw[arm], key=lambda x: x["seed"]), factor_names)
        for arm in n0r.O38S_ARMS
    }

    wall_s = float(time.perf_counter() - t0)
    vmhwm_mb = read_proc_vmhwm_mb()
    ru_maxrss_mb = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
    all_ok = bool(
        kernel_meta["max_kirchhoff_err"] < 1e-12
        and kernel_meta["max_syn_ret_split_rel_err"] < 1e-12
        and kernel_meta["pia0_contact0_max_abs"] < 1e-15
        and max_6block_err < 1e-12
        and max_n0_parity_err < 1e-12
        and vmhwm_mb < 1000.0
    )

    payload = {
        "schema": "jomission.node0b_source_decomp.v1",
        "seal": "docs/laminar_motif/SEAL_NODE0B_SOURCE_DECOMP_2026-12-06.md",
        "all_ok": all_ok,
        "controls_and_provenance": {
            "n_primary_archives": sum(len(v) for v in prim_groups_raw.values()),
            "n_primary_distinct_sha256": len(distinct_prim_shas),
            "n_o38s_distinct_archives": sum(len(v) for v in o38s_groups_raw.values()),
            "o38s_excluded_duplicates": o38s_dups,
            "c1_max_6block_err": max_6block_err,
            "c2_max_kirchhoff_err": kernel_meta["max_kirchhoff_err"],
            "c2_max_syn_ret_split_rel_err": kernel_meta["max_syn_ret_split_rel_err"],
            "c3_common_mode_errs": cm_errs,
            "c3_pia0_contact0_max_abs": kernel_meta["pia0_contact0_max_abs"],
            "c5_max_node0_parity_err": max_n0_parity_err,
            "wall_s": wall_s,
            "peak_rss_vmhwm_mb": vmhwm_mb,
            "inherited_ru_maxrss_mb": ru_maxrss_mb,
        },
        "kernel_geometry_norms": {
            "module_frob_norms": kernel_meta["module_frob_norms"],
            "channel_frob_norms": kernel_meta["channel_frob_norms"],
        },
        "primary_groups": primary_groups,
        "secondary_o38s": secondary_o38s,
    }
    s1.assert_all_finite(payload)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    print(
        f"NODE0B_OK={all_ok} c1={max_6block_err:.2e} c2={kernel_meta['max_kirchhoff_err']:.2e} "
        f"c5={max_n0_parity_err:.2e} wall={wall_s:.2f}s vmhwm={vmhwm_mb:.1f}MB ru_maxrss={ru_maxrss_mb:.1f}MB"
    )
    if not all_ok:
        raise RuntimeError(f"Node 0b closing criteria failed (vmhwm={vmhwm_mb:.1f}MB ru_maxrss={ru_maxrss_mb:.1f}MB)")


if __name__ == "__main__":
    main()
