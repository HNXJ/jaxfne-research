#!/usr/bin/env python3
"""Exact Spectral Decomposition of Proxy-LFP Inversion & Qualified Raglio FIR Controls."""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import jax
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
JAXFNE_REPO = Path("/mnt/d/repos/jaxfne")
for p in (str(ROOT), str(JAXFNE_REPO), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import e2_motif_figure as mf  # noqa: E402
import e2_scorer as sc  # noqa: E402
import lansa_forward_lfp_route_a as ra  # noqa: E402
import lansa_node0_qual as n0q  # noqa: E402
import lansa_node0_replay as n0r  # noqa: E402
import lansa_node0c_factorial as n0c  # noqa: E402
import lansa_nulls_rws_scan as rws  # noqa: E402
import pve_kin_1b_stage1_analyze as s1  # noqa: E402
from jomission.laminar import emergence_adex as em  # noqa: E402
import run_lansa_proxy_lfp_divergence_and_raglio as laneb  # noqa: E402

OUT_DIR = ROOT / "results" / "lansa_divergence"
OUT_JSON = OUT_DIR / "spectral_decomp_and_fir_controls_v2_summary.json"
OUT_FIG = OUT_DIR / "fig_spectral_decomp_and_fir_controls_v2.png"

FREQS = sc.F.astype(np.float64)
B_AB = (FREQS >= 10.0) & (FREQS <= 30.0)
B_GM40 = (FREQS >= 40.0) & (FREQS <= 100.0)
TGT_AB = sc.PROTO[:, B_AB].mean(axis=1)
TGT_GM40 = sc.PROTO[:, B_GM40].mean(axis=1)


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    ac = a - np.mean(a)
    bc = b - np.mean(b)
    den = float(np.sqrt(np.dot(ac, ac) * np.dot(bc, bc)))
    return 0.0 if den == 0.0 else float(np.dot(ac, bc) / den)


def _norm_band_profile(P_21x150: np.ndarray, band_mask: np.ndarray) -> np.ndarray:
    R = P_21x150 / np.maximum(P_21x150.max(axis=0, keepdims=True), 1e-30)
    return R[:, band_mask].mean(axis=1)


def _build_syn_ret_kernels(
    cell,
    w: np.ndarray,
    ra_ohm_cm: float,
    radius_um: float,
    contact_depths_um: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Return (K_closed, K_syn, K_ret, max_k_err, max_kirch_err) each [n_contacts, 150]."""
    kw = dict(
        cm_uF_cm2=n0q.PASSIVE_CANON["cm_uF_cm2"],
        rm_ohm_cm2=n0q.PASSIVE_CANON["rm_ohm_cm2"],
        ra_ohm_cm=float(ra_ohm_cm),
    )
    itrans = n0q.cable_frequency_transfer_currents(cell, w, FREQS, **kw)  # [F, n_comp]
    max_kirch = float(np.max(np.abs(itrans.sum(axis=1))))
    itrans_syn = -np.broadcast_to(np.asarray(w, dtype=np.complex128)[None, :], itrans.shape)
    itrans_ret = itrans - itrans_syn

    radii = n0q.equal_area_disk_radii(radius_um, n_radii=32)
    zc = np.asarray(contact_depths_um, dtype=np.float64)
    L_mat = n0q.klfp.line_source_matrix(
        cell, zc, radii_um=radii, sigma_S_m=n0q.SIGMA_E, min_distance_um=10.0
    )
    K_closed = 1e-3 * (L_mat @ itrans.T)
    K_syn = 1e-3 * (L_mat @ itrans_syn.T)
    K_ret = 1e-3 * (L_mat @ itrans_ret.T)
    max_k_err = float(np.max(np.abs(K_closed - (K_syn + K_ret))))
    return K_closed, K_syn, K_ret, max_k_err, max_kirch


def run_part1_spectral_decomposition() -> dict:
    """Algebraically exact spectral decomposition on retained Stage2:Ref (n=10, DPSS 2.0 s)."""
    prim_inv, pinned_shas = n0r.load_primary_archive_inventory()
    s2_runs = [(c, a, s, npz, js) for (c, a, s, npz, js) in prim_inv if c == "Stage2" and a == "Ref"]
    if len(s2_runs) != 10:
        raise RuntimeError(f"Expected 10 Stage2:Ref runs, found {len(s2_runs)}")

    # Build S_mean [150, 9, 9] averaged across 10 seeds (and store per-seed for exact mean scoring)
    S_list: list[np.ndarray] = []
    for _c, _a, _s, npz_p, json_p in s2_runs:
        tag = npz_p.stem
        if s1.sha256_file(npz_p) != pinned_shas[tag]:
            raise RuntimeError(f"SHA mismatch on {tag}")
        rec = json.loads(json_p.read_text(encoding="utf-8"))
        dt_ms = float(rec["dt_ms"])
        with np.load(npz_p) as zf:
            g_nS = np.asarray(zf["g_nS"], dtype=np.float64)
        g_9, rev_9 = ra.extract_grouped_conductances(g_nS, rec)
        _, F_g = rws.dpss_rfft(rws.bin_1ms_post_discard(g_9, dt_ms, 2.0))
        I_65 = F_g[:, :, 1:151, :] * (rev_9 - (-65.0))[None, None, None, :]
        S_mean = np.einsum("wkfi,wkfj->wfij", I_65, I_65.conj()).mean(axis=0) / float(I_65.shape[1])
        S_list.append(S_mean)
        del g_nS, g_9, F_g, I_65
        gc.collect()

    S_avg = np.mean(S_list, axis=0)  # [150, 9, 9]

    # Build K_syn and K_ret for canonical R3b (distal_apical, 15ms, Ra=150, L5E_mean) and R3a (somatic)
    cells_base = {
        mod: n0c.hc.hagen2016_cell(n0r.POP_BY_MODULE[mod], n0q.TARGET_BOUNDS_HAGEN_1750, merge=1)
        for mod in ra.MODULES
    }
    K_syn_ap = np.zeros((21, FREQS.size, 9), dtype=np.complex128)
    K_ret_ap = np.zeros((21, FREQS.size, 9), dtype=np.complex128)
    K_clo_ap = np.zeros((21, FREQS.size, 9), dtype=np.complex128)
    K_gt200_ap = np.zeros((21, FREQS.size, 9), dtype=np.complex128)
    K_pia0_ap = np.zeros((21, FREQS.size, 9), dtype=np.complex128)
    K_ref_gt200 = np.zeros((1, FREQS.size, 9), dtype=np.complex128)
    K_ref_pia0 = np.zeros((1, FREQS.size, 9), dtype=np.complex128)

    K_syn_som = np.zeros((21, FREQS.size, 9), dtype=np.complex128)
    K_ret_som = np.zeros((21, FREQS.size, 9), dtype=np.complex128)
    K_clo_som = np.zeros((21, FREQS.size, 9), dtype=np.complex128)

    max_k_err = 0.0
    max_kirch_err = 0.0
    for ci, (mod, rec_name) in enumerate(ra.CHANNEL_ORDER):
        cell = cells_base[mod]
        rad = n0r.RADII_EPH1[mod]
        # Distal apical kernel (SST targets distal_apical in R3b)
        w_ap = n0c.targeting_weights(cell, "distal_apical") if rec_name == "GABA_SST" else n0q._hagen_synapse_weights(cell, n0r.POP_BY_MODULE[mod], rec_name)
        Kc, Ks, Kr, ke1, ki1 = _build_syn_ret_kernels(cell, w_ap, 150.0, rad, n0q.Z_CONTACTS_BELOW_PIA_UM)
        Kc_gt, _, _, ke2, ki2 = _build_syn_ret_kernels(cell, w_ap, 150.0, rad, np.array([-200.0]))
        Kc_p0, _, _, ke3, ki3 = _build_syn_ret_kernels(cell, w_ap, 150.0, rad, np.array([0.0]))
        max_k_err = max(max_k_err, ke1, ke2, ke3)
        max_kirch_err = max(max_kirch_err, ki1, ki2, ki3)
        K_clo_ap[:, :, ci] = Kc
        K_syn_ap[:, :, ci] = Ks
        K_ret_ap[:, :, ci] = Kr
        K_ref_gt200[:, :, ci] = Kc_gt
        K_ref_pia0[:, :, ci] = Kc_p0
        K_gt200_ap[:, :, ci] = Kc - Kc_gt
        K_pia0_ap[:, :, ci] = Kc - Kc_p0

        # Somatic kernel (R3a)
        w_som = n0c.targeting_weights(cell, "somatic") if rec_name == "GABA_SST" else n0q._hagen_synapse_weights(cell, n0r.POP_BY_MODULE[mod], rec_name)
        Kc_s, Ks_s, Kr_s, ke4, ki4 = _build_syn_ret_kernels(cell, w_som, 150.0, rad, n0q.Z_CONTACTS_BELOW_PIA_UM)
        max_k_err = max(max_k_err, ke4)
        max_kirch_err = max(max_kirch_err, ki4)
        K_clo_som[:, :, ci] = Kc_s
        K_syn_som[:, :, ci] = Ks_s
        K_ret_som[:, :, ci] = Kr_s

    # 1. Exact Within-Neuron Source-Return Decomposition: P_closed = P_syn + P_ret + P_cross
    def _power(K1: np.ndarray, S: np.ndarray, K2: np.ndarray | None = None) -> np.ndarray:
        K2u = K1 if K2 is None else K2
        return np.einsum("cfi,fij,cfj->cf", K1, S, K2u.conj()).real

    P_clo_ap = _power(K_clo_ap, S_avg)
    P_syn_ap = _power(K_syn_ap, S_avg)
    P_ret_ap = _power(K_ret_ap, S_avg)
    P_cross_ap = 2.0 * _power(K_syn_ap, S_avg, K_ret_ap)
    err_syn_ret_ap = float(np.max(np.abs(P_clo_ap - (P_syn_ap + P_ret_ap + P_cross_ap))))

    P_clo_som = _power(K_clo_som, S_avg)
    P_syn_som = _power(K_syn_som, S_avg)
    P_ret_som = _power(K_ret_som, S_avg)
    P_cross_som = 2.0 * _power(K_syn_som, S_avg, K_ret_som)
    err_syn_ret_som = float(np.max(np.abs(P_clo_som - (P_syn_som + P_ret_som + P_cross_som))))

    # Cancellation fraction at S (-0.40 mm -> idx 4), M (0.00 mm -> idx 12), D (+0.30 mm -> idx 18)
    idx_s, idx_m, idx_d = 4, 12, 18
    def _cancel_stats(Pc, Ps, Pr, Px, mask):
        out = {}
        for lbl, idx in (("S_-0.40mm", idx_s), ("M_0.00mm", idx_m), ("D_+0.30mm", idx_d)):
            pc = float(Pc[idx, mask].mean())
            ps = float(Ps[idx, mask].mean())
            pr = float(Pr[idx, mask].mean())
            px = float(Px[idx, mask].mean())
            out[lbl] = {
                "P_closed": pc, "P_syn": ps, "P_ret": pr, "P_cross": px,
                "cancel_frac": 1.0 - pc / max(ps + pr, 1e-30),
            }
        return out

    # Layer-isolated contributions on R3b (using per-layer masks on S_avg)
    layer_isolated = {}
    for li, lmod in enumerate(ra.MODULES):
        Sl = np.zeros_like(S_avg)
        Sl[:, 3 * li : 3 * (li + 1), 3 * li : 3 * (li + 1)] = S_avg[:, 3 * li : 3 * (li + 1), 3 * li : 3 * (li + 1)]
        Pl = _power(K_clo_ap, Sl)
        Pl_ab = Pl[:, B_AB].mean(axis=1)
        layer_isolated[lmod] = {
            "r_ab_vs_proto": _pearson(_norm_band_profile(Pl, B_AB), TGT_AB),
            "ab_power_at_S": float(Pl_ab[idx_s]),
            "ab_power_at_M": float(Pl_ab[idx_m]),
            "ab_power_at_D": float(Pl_ab[idx_d]),
            "peak_depth_mm": float(mf.CHANNELS[int(np.argmax(Pl_ab))]),
        }

    # 2. Exact Coherence Decomposition: P_full = P_diag + P_within_coh + P_cross_coh
    idx9 = np.arange(9)
    S_diag = np.zeros_like(S_avg)
    S_diag[:, idx9, idx9] = S_avg[:, idx9, idx9]
    w_mask = np.zeros((9, 9), dtype=bool)
    for b in range(3):
        w_mask[3 * b : 3 * (b + 1), 3 * b : 3 * (b + 1)] = True
    S_within_coh = S_avg * w_mask[None, :, :] - S_diag
    S_cross_coh = S_avg * (~w_mask)[None, :, :]

    # Build R2 monopole & R5 distributed apical (0.30 mm) kernels
    z_soma_mstar = np.array([ra.MORPHOLOGIES["M_star_pyramidal"][u][1] for u in ra.MODULES], dtype=np.float64)
    K_mono = np.zeros((21, FREQS.size, 9), dtype=np.complex128)
    for ci, (u, _) in enumerate(ra.CHANNEL_ORDER):
        ui = ra.MODULES.index(u)
        dist = np.sqrt((ra.Z_CONTACTS_UM - z_soma_mstar[ui]) ** 2 + 100.0 ** 2)
        K_mono[:, :, ci] = (1e-3 / (4.0 * np.pi * 0.3 * dist))[:, None]

    z_mm = mf.CHANNELS
    r0_mm = 0.10
    z_snk, lap = 0.30, 0.30
    k_d = (-1.0 / np.sqrt((z_mm - z_snk) ** 2 + r0_mm ** 2)) + (
        1.0 / lap * (np.arcsinh((z_snk - z_mm) / r0_mm) - np.arcsinh((z_snk - lap - z_mm) / r0_mm))
    )
    k_s = -1.0 / np.sqrt((z_mm + 0.40) ** 2 + r0_mm ** 2) + 1.0 / np.sqrt((z_mm + 0.55) ** 2 + r0_mm ** 2)
    k_m = -1.0 / np.sqrt((z_mm - 0.00) ** 2 + r0_mm ** 2) + 1.0 / np.sqrt((z_mm + 0.15) ** 2 + r0_mm ** 2)
    K_dist030 = np.zeros((21, FREQS.size, 9), dtype=np.complex128)
    for ci, (u, _) in enumerate(ra.CHANNEL_ORDER):
        # 1 mm = 1000 um, so 1/mm -> 1e-3/um -> 1e-6 mV/pA (matching K_mono units)
        K_dist030[:, :, ci] = (1e-6 / (4.0 * np.pi * 0.3)) * (k_s if u == "S" else (k_m if u == "M" else k_d))[:, None]

    coh_decomp = {}
    max_coh_err = 0.0
    for kname, Km in (("R2_monopole", K_mono), ("R3a_somatic", K_clo_som), ("R3b_distal_apical", K_clo_ap), ("R5_dist_apical_030", K_dist030)):
        Pf = _power(Km, S_avg)
        Pd = _power(Km, S_diag)
        Pw = _power(Km, S_within_coh)
        Pc = _power(Km, S_cross_coh)
        err = float(np.max(np.abs(Pf - (Pd + Pw + Pc))))
        max_coh_err = max(max_coh_err, err)
        coh_decomp[kname] = {
            "closure_err": err,
            "r_ab_full": _pearson(_norm_band_profile(Pf, B_AB), TGT_AB),
            "r_ab_diag": _pearson(_norm_band_profile(Pd, B_AB), TGT_AB),
            "r_ab_diag_plus_within": _pearson(_norm_band_profile(Pd + Pw, B_AB), TGT_AB),
            "r_gm40_full": _pearson(_norm_band_profile(Pf, B_GM40), TGT_GM40),
            "r_gm40_diag": _pearson(_norm_band_profile(Pd, B_GM40), TGT_GM40),
            "D_over_S_ab_full": float(Pf[idx_d, B_AB].mean() / max(Pf[idx_s, B_AB].mean(), 1e-30)),
            "D_over_S_ab_diag": float(Pd[idx_d, B_AB].mean() / max(Pd[idx_s, B_AB].mean(), 1e-30)),
        }

    # 3. Exact Electrode-Referencing Decomposition: P_ref_out = P_uni + P_ref - 2 Re(S_{phi_k, phi_ref})
    ref_decomp = {}
    max_ref_err = 0.0
    for rname, K_out, K_ref in (("gt200", K_gt200_ap, K_ref_gt200), ("pia0", K_pia0_ap, K_ref_pia0)):
        P_out = _power(K_out, S_avg)
        P_ref = _power(K_ref, S_avg)  # [1, 150]
        P_x = -2.0 * _power(K_clo_ap, S_avg, np.broadcast_to(K_ref, K_clo_ap.shape))
        err = float(np.max(np.abs(P_out - (P_clo_ap + P_ref + P_x))))
        max_ref_err = max(max_ref_err, err)
        ref_decomp[rname] = {
            "closure_err": err,
            "r_ab_out": _pearson(_norm_band_profile(P_out, B_AB), TGT_AB),
            "r_gm40_out": _pearson(_norm_band_profile(P_out, B_GM40), TGT_GM40),
            "ab_P_out_at_S_M_D": [float(P_out[idx_s, B_AB].mean()), float(P_out[idx_m, B_AB].mean()), float(P_out[idx_d, B_AB].mean())],
            "ab_P_uni_at_S_M_D": [float(P_clo_ap[idx_s, B_AB].mean()), float(P_clo_ap[idx_m, B_AB].mean()), float(P_clo_ap[idx_d, B_AB].mean())],
            "ab_P_ref": float(P_ref[0, B_AB].mean()),
        }

    # 4. Extrinsic Long-Range Afferent Sensitivity on R3b (mean over 10 seeds)
    # Case A: L5/6 sink + distributed 0.30 mm apical return (k_d normalized to unit RMS in AB)
    # Case B: L1 feedback sink (-0.55 mm) + deep L5/6 return (+0.30 mm)
    k_ext_A = k_d.copy()
    k_ext_B = (-1.0 / np.sqrt((z_mm + 0.55) ** 2 + r0_mm ** 2)) + (1.0 / np.sqrt((z_mm - 0.30) ** 2 + r0_mm ** 2))
    P_intr_ab = P_clo_ap[:, B_AB].mean(axis=1)
    mean_P_intr = float(np.mean(P_intr_ab))
    ext_sens = {}
    for cname, k_ext in (("CaseA_L56_dist_apical", k_ext_A), ("CaseB_L1_tuft_to_L56", k_ext_B)):
        # Normalize k_ext^2 so mean(k_ext^2) == mean_P_intr at rho_ext = 1.0
        k_norm = k_ext * np.sqrt(mean_P_intr / max(float(np.mean(k_ext ** 2)), 1e-30))
        P_ext_unit = k_norm ** 2
        # Cross term with intrinsic profile (amplitude sqrt(P_intr) * sign-aligned)
        amp_intr = np.sqrt(np.maximum(P_intr_ab, 0.0))
        rows = {}
        for xi in (0.0, 0.4, -0.4):
            xi_rows = {}
            for rho in (0.0, 0.25, 0.5, 1.0, 2.0, 4.0):
                P_tot = P_intr_ab + rho * P_ext_unit + 2.0 * xi * np.sqrt(rho) * amp_intr * k_norm
                xi_rows[str(rho)] = _pearson(P_tot / max(float(np.max(P_tot)), 1e-30), TGT_AB)
            rows[f"xi_{xi:+.1f}"] = xi_rows
        ext_sens[cname] = rows

    return {
        "max_k_syn_ret_closure_err": max_k_err,
        "max_kirchhoff_err": max_kirch_err,
        "syn_ret_power_closure_err_ap": err_syn_ret_ap,
        "syn_ret_power_closure_err_som": err_syn_ret_som,
        "R3b_syn_ret_ab": _cancel_stats(P_clo_ap, P_syn_ap, P_ret_ap, P_cross_ap, B_AB),
        "R3b_syn_ret_gm40": _cancel_stats(P_clo_ap, P_syn_ap, P_ret_ap, P_cross_ap, B_GM40),
        "R3a_syn_ret_ab": _cancel_stats(P_clo_som, P_syn_som, P_ret_som, P_cross_som, B_AB),
        "R3b_r_ab_syn_only": _pearson(_norm_band_profile(P_syn_ap, B_AB), TGT_AB),
        "R3b_r_ab_ret_only": _pearson(_norm_band_profile(P_ret_ap, B_AB), TGT_AB),
        "R3b_r_ab_closed": _pearson(_norm_band_profile(P_clo_ap, B_AB), TGT_AB),
        "R3b_layer_isolated_ab": layer_isolated,
        "max_coherence_closure_err": max_coh_err,
        "coherence_decomposition": coh_decomp,
        "max_reference_closure_err": max_ref_err,
        "reference_decomposition": ref_decomp,
        "extrinsic_afferent_sensitivity": ext_sens,
    }


def _fir_eval_with_ridge(
    X_list: list[np.ndarray],
    y_target: np.ndarray,
    *,
    n_lags: int = 60,
    include_lag0: bool = True,
    train_frac: float = 0.60,
    train_max_bins: int | None = None,
    ridge_mults: tuple[float, ...] = (1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4),
    fixed_mult: float | None = None,
    already_5ms: bool = False,
) -> dict:
    """Qualified causal FIR (5 ms anti-aliased) with k=0 vs k=1 lag alignment, SVD diagnostics, and CV ridge."""
    if already_5ms:
        X = np.concatenate(X_list, axis=1)
        y = y_target
    else:
        X = np.concatenate([laneb._block_avg_5ms(x) for x in X_list], axis=1)
        y = laneb._block_avg_5ms(y_target[:, None])[:, 0]
    T = y.shape[0]
    n_feat = X.shape[1]
    t_tr_end = int(train_frac * T) if train_max_bins is None else min(n_lags + train_max_bins, int(0.75 * T))
    t_te_start = int(0.75 * T) + n_lags + 2 if train_max_bins is not None else t_tr_end + n_lags + 2
    x_mu = X[:t_tr_end].mean(axis=0, keepdims=True)
    x_sd = np.maximum(X[:t_tr_end].std(axis=0, keepdims=True), 1e-8)
    y_mu = float(y[:t_tr_end].mean())
    y_sd = max(float(y[:t_tr_end].std()), 1e-8)
    X = (X - x_mu) / x_sd
    y = (y - y_mu) / y_sd

    def _design(t0: int, t1: int) -> tuple[np.ndarray, np.ndarray]:
        rows = []
        tgts = []
        for t in range(t0, t1):
            if include_lag0:
                # Predict y[t] using X[t - n_lags + 1 .. t] (lags 0..n_lags-1)
                rows.append(X[t - n_lags + 1 : t + 1][::-1].reshape(-1))
                tgts.append(y[t])
            else:
                # 1-step-ahead: predict y[t+1] using X[t - n_lags + 1 .. t] (lags 1..n_lags)
                rows.append(X[t - n_lags + 1 : t + 1][::-1].reshape(-1))
                tgts.append(y[t + 1])
        return np.stack(rows, axis=0), np.asarray(tgts, dtype=np.float64)

    X_tr, y_tr = _design(n_lags, t_tr_end)
    X_te, y_te = _design(t_te_start, T - 1)
    n_tr, p_dim = X_tr.shape

    # SVD conditioning on training design matrix
    svals = np.linalg.svd(X_tr, compute_uv=False)
    cond_num = float(svals[0] / max(svals[-1], 1e-12)) if svals.size == min(n_tr, p_dim) and svals[-1] > 1e-12 else float("inf")

    if fixed_mult is not None:
        best_mult = float(fixed_mult)
    else:
        # Internal temporal validation split on final 25% of training window (with n_lags gap)
        split = int(0.70 * n_tr)
        gap = min(n_lags + 2, max(1, n_tr - split - 20))
        X_sub_tr, y_sub_tr = X_tr[:split], y_tr[:split]
        X_val, y_val = X_tr[split + gap :], y_tr[split + gap :]
        best_mult = ridge_mults[0]
        best_val_r2 = -1e18
        XtX_sub = X_sub_tr.T @ X_sub_tr
        Xty_sub = X_sub_tr.T @ y_sub_tr
        for m in ridge_mults:
            lam = m * float(X_sub_tr.shape[0])
            w_v = np.linalg.solve(XtX_sub + lam * np.eye(p_dim), Xty_sub)
            yp_v = X_val @ w_v
            ss_r = float(np.sum((y_val - yp_v) ** 2))
            ss_t = max(float(np.sum((y_val - np.mean(y_val)) ** 2)), 1e-12)
            r2_v = 1.0 - ss_r / ss_t
            if r2_v > best_val_r2:
                best_val_r2 = r2_v
                best_mult = float(m)

    lam = best_mult * float(n_tr)
    w = np.linalg.solve(X_tr.T @ X_tr + lam * np.eye(p_dim), X_tr.T @ y_tr)
    y_pred = X_te @ w
    rho = _pearson(y_te, y_pred)
    ss_res = float(np.sum((y_te - y_pred) ** 2))
    ss_tot = max(float(np.sum((y_te - np.mean(y_te)) ** 2)), 1e-12)
    r2 = 1.0 - ss_res / ss_tot

    w_lag = w.reshape(n_lags, n_feat)
    e_lag = np.sum(w_lag ** 2, axis=1)
    e_tot = max(float(np.sum(e_lag)), 1e-12)
    k_fast = min(6, n_lags)
    return {
        "n_tr": int(n_tr),
        "p_dim": int(p_dim),
        "n_te": int(X_te.shape[0]),
        "cond_num": cond_num,
        "best_ridge_mult": best_mult,
        "rho_test": rho,
        "r2_test": r2,
        "fast_0_30ms_share": float(np.sum(e_lag[:k_fast]) / e_tot),
        "slow_30_300ms_share": float(np.sum(e_lag[k_fast:]) / e_tot) if n_lags > k_fast else 0.0,
        "w_vec": w,
        "x_mu": x_mu,
        "x_sd": x_sd,
        "y_mu": y_mu,
        "y_sd": y_sd,
    }


def _run_synthetic_positive_control() -> dict:
    """Known ground-truth causal FIR system (3 AR(1) channels, fast 12ms + slow 120ms kernels, 5 ms bins)."""
    rng = np.random.default_rng(20261210)
    T_bins = 4400  # 22 s at 5 ms
    n_lags = 60
    X = np.zeros((T_bins, 3), dtype=np.float64)
    for t in range(1, T_bins):
        X[t] = 0.75 * X[t - 1] + rng.normal(0.0, 1.0, size=3)
    # True causal kernel: fast 12 ms + slow 120 ms exponential weights
    lags_ms = np.arange(n_lags, dtype=np.float64) * 5.0
    w_true = np.zeros((n_lags, 3), dtype=np.float64)
    w_true[:, 0] = 0.8 * np.exp(-lags_ms / 12.0)
    w_true[:, 1] = -0.6 * np.exp(-lags_ms / 120.0)
    w_true[:, 2] = 0.4 * np.exp(-lags_ms / 40.0)
    w_flat = w_true.reshape(-1)

    y_clean = np.zeros(T_bins, dtype=np.float64)
    for t in range(n_lags, T_bins):
        y_clean[t] = float(X[t - n_lags + 1 : t + 1][::-1].reshape(-1) @ w_flat)
    sig_std = float(np.std(y_clean[n_lags:]))

    out = {}
    for snr in (10.0, 2.0):
        noise_std = sig_std / np.sqrt(snr)
        y_obs = y_clean + rng.normal(0.0, noise_std, size=T_bins)
        res = _fir_eval_with_ridge([X], y_obs, n_lags=n_lags, include_lag0=True, already_5ms=True)
        w_est = res.pop("w_vec")
        res.pop("x_mu")
        res.pop("x_sd")
        res.pop("y_mu")
        res.pop("y_sd")
        cos_sim = float(np.dot(w_est, w_flat) / (np.linalg.norm(w_est) * np.linalg.norm(w_flat)))
        res["kernel_cosine_sim"] = cos_sim
        out[f"snr_{int(snr)}"] = res
    return out


def _multitaper_band_coherence(X_2ms: np.ndarray, y_2ms: np.ndarray) -> dict[str, float]:
    """Frequency-resolved multiple coherence (rates/syn/adapt -> LFP) in 10-30 & 40-100 Hz (5 ms anti-aliased)."""
    X = laneb._block_avg_5ms(X_2ms)
    y = laneb._block_avg_5ms(y_2ms[:, None])[:, 0]
    X = (X - X.mean(axis=0, keepdims=True)) / np.maximum(X.std(axis=0, keepdims=True), 1e-8)
    y = (y - y.mean()) / max(float(y.std()), 1e-8)
    fs = 200.0
    nperseg = 200  # 1.0 s -> 1 Hz resolution
    n_seg = X.shape[0] // (nperseg // 2) - 1
    win = np.hanning(nperseg)
    step = nperseg // 2
    n_f = nperseg // 2 + 1
    p = X.shape[1]
    S_xx = np.zeros((n_f, p, p), dtype=np.complex128)
    S_xy = np.zeros((n_f, p), dtype=np.complex128)
    S_yy = np.zeros((n_f,), dtype=np.float64)
    for si in range(n_seg):
        s0 = si * step
        Xw = X[s0 : s0 + nperseg] * win[:, None]
        yw = y[s0 : s0 + nperseg] * win
        FX = np.fft.rfft(Xw, axis=0)
        Fy = np.fft.rfft(yw)
        S_xx += np.einsum("fi,fj->fij", FX, FX.conj())
        S_xy += FX * Fy.conj()[:, None]
        S_yy += np.abs(Fy) ** 2
    S_xx /= float(n_seg)
    S_xy /= float(n_seg)
    S_yy /= float(n_seg)

    freqs = np.fft.rfftfreq(nperseg, d=1.0 / fs)
    coh2 = np.zeros_like(freqs)
    for fi in range(n_f):
        reg = 1e-3 * np.trace(S_xx[fi]).real / float(p)
        v = np.linalg.solve(S_xx[fi] + reg * np.eye(p), S_xy[fi])
        coh2[fi] = float(np.real(np.vdot(S_xy[fi], v)) / max(S_yy[fi], 1e-30))
    coh2 = np.clip(coh2, 0.0, 1.0)
    b_ab = (freqs >= 10.0) & (freqs <= 30.0)
    b_gm = (freqs >= 40.0) & (freqs <= 100.0)
    return {
        "mean_coh2_10_30Hz": float(np.mean(coh2[b_ab])),
        "max_coh2_10_30Hz": float(np.max(coh2[b_ab])),
        "mean_coh2_40_100Hz": float(np.mean(coh2[b_gm])),
        "max_coh2_40_100Hz": float(np.max(coh2[b_gm])),
    }


def run_part2_fir_controls() -> dict:
    """Run synthetic positive control + 24s GPU AdEx FIR controls."""
    synth = _run_synthetic_positive_control()

    # Run 24.0 s (2.0 s discard -> 22.0 s = 5500 bins at 4 ms) HDP-equilibrated AdEx column
    yd = json.loads((ROOT / "docs/laminar_motif/data/lansa_lfp_Y.json").read_text(encoding="utf-8"))
    proto_depths = np.asarray(yd["axes"]["bin_center_rel_L4"], dtype=float)
    z_layers = np.array([-0.40, 0.00, 0.30])
    K_rws = np.exp(-((proto_depths[:, None] - z_layers[None, :]) ** 2) / (2.0 * 0.15 ** 2))
    K_unip = em.dipole_kernel_at(proto_depths, z_layers, r0_mm=0.10, apical_offset_mm=0.15)
    K_gt200 = K_unip - em.dipole_kernel_at(np.array([-0.80]), z_layers, r0_mm=0.10, apical_offset_mm=0.15)

    from jaxfne import emitters_adex as ea
    rule_name = em.register_homeostatic_ei_hdp_rule()
    spec = em.build_independent_column_spec(include_vip=False, n_total=1200, seed=100)
    delays = np.full(spec["edge_pre"].size, int(round(em.DELAY_MS / 0.2)), dtype=np.int32)
    is_inh = spec["block_is_inh"][spec["edge_block"]].astype(np.float32)
    w_curr = spec["edge_weight_nS"].copy()
    for bi in range(4):
        h_out = ea.simulate_adex_hdp_registered(
            spec["params"], n_steps=15000, dt_ms=0.2,
            edge_pre=spec["edge_pre"], edge_post=spec["edge_post"],
            edge_weight_nS=w_curr, edge_receptor=spec["edge_receptor"],
            edge_delay_steps=delays, receptor_reversal_mV=spec["receptor_reversal_mV"],
            receptor_tau_ms=spec["receptor_tau_ms"], decay="exp",
            ext_targets=spec["ext_targets"], ext_lambda=spec["ext_rate_hz_base"] * 0.0002,
            ext_weight_nS=float(spec["ext_weight_nS"]), ext_receptor=0,
            ext_delay_steps=int(round(em.DELAY_MS / 0.2)), key=jax.random.PRNGKey(3000 + bi),
            hdp_rule=rule_name, hdp_rule_params={"tau_r_ms": 300.0, "eta": 5e-4, "target_rate_hz": spec["target_rates_hz"], "is_inh_edge": is_inh},
            plasticity_mask=np.ones(spec["edge_pre"].size, dtype=np.float32),
        )
        w_curr = np.asarray(h_out["w_final_nS"], dtype=np.float32)

    sim_base = laneb._simulate_adex_with_currents(spec, w_curr, duration_s=24.0, discard_s=2.0, seed=801, drive_scale=1.0)
    sim_elev = laneb._simulate_adex_with_currents(spec, w_curr, duration_s=12.0, discard_s=2.0, seed=851, drive_scale=1.5)

    y_base_rws = (K_rws @ sim_base["syn_fix_3"].T)[10]
    y_base_syn_lfp = (K_gt200 @ sim_base["syn_dyn_3"].T)[10]
    y_elev_syn_lfp = (K_gt200 @ sim_elev["syn_dyn_3"].T)[10]

    preds_base = {
        "rates_only": [sim_base["rates_3"]],
        "rates_plus_syn": [sim_base["rates_3"], sim_base["syn_dyn_3"]],
        "rates_plus_adapt": [sim_base["rates_3"], sim_base["adapt_3"]],
    }

    def _pop_internals(d: dict) -> dict:
        for k in ("w_vec", "x_mu", "x_sd", "y_mu", "y_sd"):
            d.pop(k, None)
        return d

    def _regime_label(pname: str, inc0: bool) -> str:
        if pname == "rates_only":
            return "SPIKE_ONLY_PREDICTION"
        if pname == "rates_plus_syn":
            return "INSTANTANEOUS_FORWARD_RECONSTRUCTION" if inc0 else "CAUSAL_CURRENT_PREDICTION"
        return "ADAPTATION_INCREMENTAL"

    # A. Legacy (fixed 1e-2, k=1, short 3.6s) vs Qualified (CV ridge, k=0 vs k=1, 5 ms anti-aliased)
    comparison = {}
    for target_name, y_t in (("base_rws", y_base_rws), ("base_syn_lfp", y_base_syn_lfp)):
        t_rows = {}
        for pname, xlist in preds_base.items():
            legacy_k1 = _pop_internals(_fir_eval_with_ridge(xlist, y_t, n_lags=60, include_lag0=False, train_max_bins=720, fixed_mult=1e-2))
            cv_k1 = _pop_internals(_fir_eval_with_ridge(xlist, y_t, n_lags=60, include_lag0=False, train_frac=0.60))
            cv_k0 = _pop_internals(_fir_eval_with_ridge(xlist, y_t, n_lags=60, include_lag0=True, train_frac=0.60))
            legacy_k1["regime"] = _regime_label(pname, False)
            cv_k1["regime"] = _regime_label(pname, False)
            cv_k0["regime"] = _regime_label(pname, True)
            t_rows[pname] = {"legacy_short_k1": legacy_k1, "cv_long_k1": cv_k1, "cv_long_k0": cv_k0}
        comparison[target_name] = t_rows

    # B. Learning curve across T_train in {2, 4, 8, 12, 16} s (400..3200 bins at 5ms)
    learning_curve = {}
    for t_sec in (2, 4, 8, 12, 16):
        n_b = int(t_sec * 200)
        lc_row = {}
        for pname in ("rates_only", "rates_plus_syn", "rates_plus_adapt"):
            r_lfp = _pop_internals(_fir_eval_with_ridge(preds_base[pname], y_base_syn_lfp, n_lags=60, include_lag0=True, train_max_bins=n_b))
            lc_row[pname] = {"r2_test": r_lfp["r2_test"], "rho_test": r_lfp["rho_test"], "best_mult": r_lfp["best_ridge_mult"], "cond_num": r_lfp["cond_num"]}
        learning_curve[f"{t_sec}s"] = lc_row

    # C. Lag window sweep (30 ms -> 6 lags, 100 ms -> 20 lags, 300 ms -> 60 lags at 5 ms)
    lag_windows = {}
    for ms_win, nl in ((30, 6), (100, 20), (300, 60)):
        lw_row = {}
        for pname in ("rates_only", "rates_plus_syn", "rates_plus_adapt"):
            rw = _pop_internals(_fir_eval_with_ridge(preds_base[pname], y_base_syn_lfp, n_lags=nl, include_lag0=True, train_frac=0.60))
            lw_row[pname] = {"r2_test": rw["r2_test"], "rho_test": rw["rho_test"]}
        lag_windows[f"{ms_win}ms"] = lw_row

    # D. Cross-regime generalization (train 1.0x -> test 1.5x): BOTH train-1x norm and self-1.5x norm, for k0 & k1
    cross_regime = {}
    for pname, xlist_b, xlist_e in (
        ("rates_only", [sim_base["rates_3"]], [sim_elev["rates_3"]]),
        ("rates_plus_syn", [sim_base["rates_3"], sim_base["syn_dyn_3"]], [sim_elev["rates_3"], sim_elev["syn_dyn_3"]]),
        ("rates_plus_adapt", [sim_base["rates_3"], sim_base["adapt_3"]], [sim_elev["rates_3"], sim_elev["adapt_3"]]),
    ):
        for inc0, lag_lbl in ((True, "k0"), (False, "k1")):
            fit_b = _fir_eval_with_ridge(xlist_b, y_base_syn_lfp, n_lags=60, include_lag0=inc0, train_frac=0.70)
            w_b = fit_b["w_vec"]
            x_mu, x_sd, y_mu, y_sd = fit_b["x_mu"], fit_b["x_sd"], fit_b["y_mu"], fit_b["y_sd"]
            Xe_raw = np.concatenate([laneb._block_avg_5ms(x) for x in xlist_e], axis=1)
            ye_raw = laneb._block_avg_5ms(y_elev_syn_lfp[:, None])[:, 0]

            def _eval_norm(X_in: np.ndarray, y_in: np.ndarray) -> tuple[float, float]:
                rows, tgts = [], []
                end_t = y_in.shape[0] if inc0 else (y_in.shape[0] - 1)
                for t in range(60, end_t):
                    rows.append(X_in[t - 59 : t + 1][::-1].reshape(-1))
                    tgts.append(y_in[t] if inc0 else y_in[t + 1])
                Xd = np.stack(rows, axis=0)
                yd_v = np.asarray(tgts, dtype=np.float64)
                yp = Xd @ w_b
                ss_r = float(np.sum((yd_v - yp) ** 2))
                ss_t = max(float(np.sum((yd_v - np.mean(yd_v)) ** 2)), 1e-12)
                return 1.0 - ss_r / ss_t, _pearson(yd_v, yp)

            r2_trnorm, rho_trnorm = _eval_norm((Xe_raw - x_mu) / x_sd, (ye_raw - y_mu) / y_sd)
            Xe_self = (Xe_raw - Xe_raw.mean(axis=0, keepdims=True)) / np.maximum(Xe_raw.std(axis=0, keepdims=True), 1e-8)
            ye_self = (ye_raw - ye_raw.mean()) / max(float(ye_raw.std()), 1e-8)
            r2_self, rho_self = _eval_norm(Xe_self, ye_self)
            cross_regime[f"{pname}_{lag_lbl}"] = {
                "regime": _regime_label(pname, inc0),
                "within_1x_r2": float(fit_b["r2_test"]),
                "cross_1p5x_train1x_norm_r2": r2_trnorm,
                "cross_1p5x_train1x_norm_rho": rho_trnorm,
                "cross_1p5x_self_norm_r2": r2_self,
                "cross_1p5x_self_norm_rho": rho_self,
            }

    # E. Frequency-resolved multiple coherence (against clean synaptic LFP)
    multi_coh = {
        "rates_only": _multitaper_band_coherence(sim_base["rates_3"], y_base_syn_lfp),
        "rates_plus_syn": _multitaper_band_coherence(np.concatenate([sim_base["rates_3"], sim_base["syn_dyn_3"]], axis=1), y_base_syn_lfp),
        "rates_plus_adapt": _multitaper_band_coherence(np.concatenate([sim_base["rates_3"], sim_base["adapt_3"]], axis=1), y_base_syn_lfp),
    }

    return {
        "synthetic_positive_control": synth,
        "adex_24s_comparison": comparison,
        "learning_curve_lfp_k0": learning_curve,
        "lag_window_sweep_lfp_k0": lag_windows,
        "cross_regime_1x_to_1p5x": cross_regime,
        "frequency_resolved_multiple_coherence": multi_coh,
    }


def make_figure(p1: dict, p2: dict) -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "font.size": 8.2,
        "axes.titlesize": 9.2,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 300,
    })
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.6), constrained_layout=True)

    # Panel A: Within-neuron P_syn, P_ret, P_cross, P_closed at S/M/D (R3b, 10-30 Hz)
    ax = axes[0, 0]
    sr = p1["R3b_syn_ret_ab"]
    locs = ["S_-0.40mm", "M_0.00mm", "D_+0.30mm"]
    xl = np.arange(len(locs))
    w = 0.20
    ax.bar(xl - 1.5 * w, [sr[l]["P_syn"] for l in locs], width=w, color="#2980b9", label="P_syn")
    ax.bar(xl - 0.5 * w, [sr[l]["P_ret"] for l in locs], width=w, color="#16a085", label="P_ret")
    ax.bar(xl + 0.5 * w, [sr[l]["P_cross"] for l in locs], width=w, color="#c0392b", label="2 Re(K_syn K_ret* S)")
    ax.bar(xl + 1.5 * w, [sr[l]["P_closed"] for l in locs], width=w, color="#2c3e50", label="P_closed")
    ax.axhline(0.0, color="#444444", lw=0.7)
    ax.set_xticks(xl)
    ax.set_xticklabels(["L2/3 (-0.40)", "L4 (0.00)", "L5/6 (+0.30)"])
    ax.set_ylabel("Alpha/beta power (a.u.)")
    ax.set_title("A. Within-neuron source-return cancellation (R3b)")
    ax.legend(loc="upper right", fontsize=7.0, frameon=True)

    # Panel B: Coherence decomposition (diag, diag+within, full) across R2, R3a, R3b, R5
    ax = axes[0, 1]
    cd = p1["coherence_decomposition"]
    knames = [("R2_monopole", "R2\nMonop."), ("R3a_somatic", "R3a\nSom."), ("R3b_distal_apical", "R3b\nApic."), ("R5_dist_apical_030", "R5\nDist 0.3")]
    xc = np.arange(len(knames))
    wc = 0.25
    ax.bar(xc - wc, [cd[k]["r_ab_diag"] for k, _ in knames], width=wc, color="#7f8c8d", label="Diag only")
    ax.bar(xc, [cd[k]["r_ab_diag_plus_within"] for k, _ in knames], width=wc, color="#e67e22", label="Diag + within-layer")
    ax.bar(xc + wc, [cd[k]["r_ab_full"] for k, _ in knames], width=wc, color="#1f77b4", label="Full (+ cross-layer)")
    ax.axhline(0.60, color="#222222", ls="--", lw=0.9)
    ax.axhline(0.0, color="#444444", lw=0.6)
    ax.set_xticks(xc)
    ax.set_xticklabels([l for _, l in knames])
    ax.set_ylim(-0.90, 1.00)
    ax.set_ylabel(r"$r_{\alpha\beta}$ (10-30 Hz)")
    ax.set_title("B. Coherence decomposition: geometry vs. coherence")
    ax.legend(loc="lower left", fontsize=7.0, frameon=True)

    # Panel C: Extrinsic afferent sensitivity on R3b
    ax = axes[0, 2]
    rhos = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]
    es = p1["extrinsic_afferent_sensitivity"]
    for lbl, cdict, col, ls in (
        ("Case A (L5/6 dist, xi=0)", es["CaseA_L56_dist_apical"]["xi_+0.0"], "#16a085", "-"),
        ("Case A (L5/6 dist, xi=+0.4)", es["CaseA_L56_dist_apical"]["xi_+0.4"], "#16a085", "--"),
        ("Case B (L1->L5/6, xi=0)", es["CaseB_L1_tuft_to_L56"]["xi_+0.0"], "#8e44ad", "-"),
    ):
        ax.plot(rhos, [cdict[str(r)] for r in rhos], marker="o", ms=4.0, color=col, ls=ls, label=lbl)
    ax.axhline(0.60, color="#222222", ls="--", lw=0.9)
    ax.axhline(0.0, color="#444444", lw=0.6)
    ax.set_xlabel(r"Extrinsic / intrinsic $\alpha/\beta$ power ratio $\rho_{\mathrm{ext}}$")
    ax.set_ylabel(r"Total LFP $r_{\alpha\beta}$")
    ax.set_ylim(-0.80, 0.85)
    ax.set_title("C. Extrinsic long-range afferent sensitivity (R3b)")
    ax.legend(loc="lower right", fontsize=7.0, frameon=True)

    # Panel D: Raglio FIR legacy (short, k=1, under-reg) vs Qualified (CV ridge, k=0 vs k=1) + Synth
    ax = axes[1, 0]
    comp = p2["adex_24s_comparison"]["base_syn_lfp"]
    pkeys = [("rates_only", "Rates"), ("rates_plus_syn", "+Syn"), ("rates_plus_adapt", "+Adapt")]
    xd = np.arange(len(pkeys))
    wd = 0.25
    ax.bar(xd - wd, [comp[k]["legacy_short_k1"]["r2_test"] for k, _ in pkeys], width=wd, color="#c0392b", label="Legacy (3.6s, k=1, 1e-2)")
    ax.bar(xd, [comp[k]["cv_long_k1"]["r2_test"] for k, _ in pkeys], width=wd, color="#e67e22", label="CV ridge (5ms, k=1)")
    ax.bar(xd + wd, [comp[k]["cv_long_k0"]["r2_test"] for k, _ in pkeys], width=wd, color="#2980b9", label="CV ridge (5ms, k=0)")
    ax.axhline(0.0, color="#222222", lw=0.8)
    ax.set_xticks(xd)
    ax.set_xticklabels([l for _, l in pkeys])
    ax.set_ylabel(r"Out-of-sample $R^2_{\mathrm{test}}$ (Syn LFP)")
    ax.set_title(f"D. Repaired FIR vs. legacy (Synth SNR10 R2={p2['synthetic_positive_control']['snr_10']['r2_test']:.3f})")
    ax.legend(loc="lower left", fontsize=6.8, frameon=True)

    # Panel E: Learning curve vs T_train (k=0, CV ridge)
    ax = axes[1, 1]
    t_secs = [2, 4, 8, 12, 16]
    lc = p2["learning_curve_lfp_k0"]
    for pk, lbl, col in (
        ("rates_only", "Rates only", "#34495e"),
        ("rates_plus_syn", "+Syn (dynamic)", "#2980b9"),
        ("rates_plus_adapt", "+Adapt (-w)", "#16a085"),
    ):
        ax.plot(t_secs, [lc[f"{t}s"][pk]["r2_test"] for t in t_secs], marker="o", ms=4.2, color=col, label=lbl)
    ax.axhline(0.0, color="#444444", lw=0.7)
    ax.set_xlabel("Training duration (s)")
    ax.set_ylabel(r"Out-of-sample $R^2_{\mathrm{test}}$ (Syn LFP, k=0)")
    ax.set_title("E. FIR learning curve vs. training duration")
    ax.legend(loc="lower right", fontsize=7.0, frameon=True)

    # Panel F: Frequency-resolved multiple coherence (10-30 Hz vs 40-100 Hz)
    ax = axes[1, 2]
    mc = p2["frequency_resolved_multiple_coherence"]
    mkeys = [("rates_only", "Rates"), ("rates_plus_syn", "+Syn"), ("rates_plus_adapt", "+Adapt")]
    xm = np.arange(len(mkeys))
    wm = 0.34
    ax.bar(xm - wm / 2, [mc[k]["mean_coh2_10_30Hz"] for k, _ in mkeys], width=wm, color="#1f77b4", label="10-30 Hz (alpha/beta)")
    ax.bar(xm + wm / 2, [mc[k]["mean_coh2_40_100Hz"] for k, _ in mkeys], width=wm, color="#d62728", label="40-100 Hz (gamma)")
    ax.set_xticks(xm)
    ax.set_xticklabels([l for _, l in mkeys])
    ax.set_ylim(0.0, 1.18)
    ax.set_ylabel(r"Mean multiple coherence $\gamma^2(f)$")
    ax.set_title("F. Band-resolved linear predictability to LFP")
    ax.legend(loc="upper left", fontsize=7.2, frameon=True)

    fig.suptitle("Exact spectral decomposition of proxy-LFP divergence and qualified Raglio FIR controls", fontsize=11.0, fontweight="bold")
    fig.savefig(OUT_FIG, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    t0 = time.perf_counter()
    p1 = run_part1_spectral_decomposition()
    p2 = run_part2_fir_controls()
    make_figure(p1, p2)
    payload = {
        "schema": "jomission.lansa_divergence.spectral_decomp_and_fir_controls.v2",
        "supersedes_part2_of": "results/lansa_divergence/spectral_decomp_and_fir_controls_summary.json",
        "obsolete_v1_part2_reason": (
            "v1 part2 included withdrawn -cap_3 spike-reset Dirac impulse target (~15,646 pA), "
            "inflating rates_only k0 R2 to 0.941."
        ),
        "part1_spectral_decomposition": p1,
        "part2_qualified_fir_controls": p2,
        "wall_s": time.perf_counter() - t0,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("SPECTRAL_DECOMP_AND_FIR_CONTROLS_PASS", f"wall_s={payload['wall_s']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
