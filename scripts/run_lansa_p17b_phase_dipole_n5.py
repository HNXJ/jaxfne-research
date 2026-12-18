#!/usr/bin/env python3
"""LANSA-P17b: n=5 Paired-Seed Replication of Dipolar Phase Interference, Observation Geometry,
SST vs VIP Separation, and Circuit Phase-Origin Budget.

Specification: docs/programme/SPEC_LANSA_P17B_PHASE_DIPOLE_N5.md (sealed on origin/dev @ 884903b).
Memory-safe architecture:
  - Runs each seed in an isolated child process (--seed <S>) routed strictly through
    /home/hamm/.cache/claude-tmp/gpu_queue_run.py (~/.claude/suite.lock + MemAvailable >= 60 GiB
    + systemd-run --user --scope 12 GiB cgroup).
  - Writes compact checkpoint JSON to ~/.cache/claude-tmp/jomission_p17b/seed_<S>.json and exits.

Outputs:
  - results/lansa_divergence/lansa_p17b_phase_dipole_n5_v1.json
  - results/lansa_divergence/fig_lansa_p17b_phase_dipole_n5.png
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import pathlib
import resource
import subprocess
import sys
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

OUT_JSON = ROOT / "results" / "lansa_divergence" / "lansa_p17b_phase_dipole_n5_v1.json"
OUT_FIG = ROOT / "results" / "lansa_divergence" / "fig_lansa_p17b_phase_dipole_n5.png"
CKPT_DIR = pathlib.Path("/home/hamm/.cache/claude-tmp/jomission_p17b")
GPU_QUEUE_WRAPPER = pathlib.Path("/home/hamm/.cache/claude-tmp/gpu_queue_run.py")

SEEDS_N5 = [1001, 1002, 1003, 1004, 1005]
T_CRIT_DF4 = 2.776445105  # t_{0.975, df=4}
ARMS = ("R0_Baseline", "R3_Sup_Ih_Plus_SST")
GEOMS = ("LSA_Pia", "LSA_Unipolar", "Point_Pia")
CH_NAMES = ("AMPA_local", "AMPA_S2D", "PV", "SST_VIP")
PAIRS = [
    (0, 1, "AMPA_local__AMPA_S2D"),
    (0, 2, "AMPA_local__PV"),
    (0, 3, "AMPA_local__SST_VIP"),
    (1, 2, "AMPA_S2D__PV"),
    (1, 3, "AMPA_S2D__SST_VIP"),
    (2, 3, "PV__SST_VIP"),
]
SUP_POPS = ("S_E", "S_PV", "S_SST", "S_VIP")


def _peak_rss_mib() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def build_three_geometry_kernels(
    x_pos: np.ndarray,
    y_pos: np.ndarray,
    z_pos: np.ndarray,
    sp_base: dict[str, Any],
    freqs_hz: np.ndarray,
    rho_excl_mm: float = 0.030,
    n_tpl: int = 100,
    seed: int = 20261215,
) -> tuple[dict[str, np.ndarray], float]:
    """Build LSA_Pia, LSA_Unipolar, and Point_Pia kernels [N_E, 21, F, 4] matching _build_lsa_kernels_for_freqs."""
    from jomission.laminar import apical_cable_plausibility as acp, emergence_adex as em, source_geometry_factorial as sgf
    from run_lansa_p8_scientific_closure import _lsa_kernel_segment
    from run_lansa_realizability_audit_and_spiking_transfer import CHANNELS

    rng = np.random.default_rng(int(seed))
    L_means = {"S": 0.35, "M": 0.12, "D": 0.85}
    d_means = {"S": 2.0, "M": 1.5, "D": 3.2}
    soma_ums = {"S": 16.0, "M": 14.0, "D": 22.0}
    x_ranges = {
        ("S", 0): (0.05, 0.20), ("S", 1): (0.70, 0.90), ("S", 2): (0.00, 0.05), ("S", 3): (0.65, 0.95),
        ("M", 0): (0.05, 0.20), ("M", 1): (0.05, 0.25), ("M", 2): (0.00, 0.05), ("M", 3): (0.65, 0.95),
        ("D", 0): (0.05, 0.20), ("D", 1): (0.70, 0.90), ("D", 2): (0.00, 0.05), ("D", 3): (0.65, 0.95),
    }
    e_idx_list = [np.arange(sp_base["pop_slices"][f"{l}_E"].start, sp_base["pop_slices"][f"{l}_E"].stop, dtype=np.int32) for l in em.LAYERS]
    n_e = int(sum(x.size for x in e_idx_list))
    z_all = np.concatenate([CHANNELS, [-0.80, -0.70]])
    K_lsa_pia = np.zeros((n_e, CHANNELS.size, freqs_hz.size, 4), dtype=np.complex64)
    K_lsa_uni = np.zeros((n_e, CHANNELS.size, freqs_hz.size, 4), dtype=np.complex64)
    K_pt_pia = np.zeros((n_e, CHANNELS.size, freqs_hz.size, 4), dtype=np.complex64)
    max_kcl = 0.0
    offset = 0
    for lay, idx_l in zip(em.LAYERS, e_idx_list):
        n_l = int(idx_l.size)
        lengths = sgf._trunc_normal(rng, L_means[lay], 0.20 * L_means[lay], 0.6 * L_means[lay], 1.4 * L_means[lay], n_tpl)
        diams = sgf._trunc_normal(rng, d_means[lay], 0.20 * d_means[lay], 1.0, 6.0, n_tpl)
        x_l, y_l, z_l = x_pos[idx_l], y_pos[idx_l], z_pos[idx_l]
        tpl_idx = np.arange(n_l) % n_tpl
        rho_raw = np.sqrt(x_l ** 2 + y_l ** 2)
        rho_eff = np.maximum(rho_raw, float(rho_excl_mm))
        for ri in range(4):
            x_syns = rng.uniform(*x_ranges[(lay, ri)], size=n_tpl)
            x_mm_tpl = np.zeros((n_tpl, 32), dtype=np.float64)
            im_tpl = np.zeros((n_tpl, 32, freqs_hz.size), dtype=np.complex128)
            ds_tpl = np.zeros(n_tpl, dtype=np.float64)
            for ti in range(n_tpl):
                len_use = min(float(lengths[ti]), 0.45) if lay == "S" else float(lengths[ti])
                ds_tpl[ti] = len_use / 32.0
                sol = acp.solve_finite_rall_cable_return(
                    length_mm=len_use, diam_um=float(diams[ti]), rm_kohm_cm2=20.0,
                    ra_ohm_cm=150.0, cm_uf_cm2=1.0, freqs_hz=freqs_hz, x_syn_frac=float(x_syns[ti]),
                    soma_diam_um=float(soma_ums[lay]), n_seg=32,
                )
                max_kcl = max(max_kcl, float(sol["kirchhoff_err"]))
                x_mm_tpl[ti] = sol["x_mm"]
                im_tpl[ti] = sol["im_xf"]
            z_seg = z_l[:, None] - x_mm_tpl[tpl_idx]
            K_vc_lsa = _lsa_kernel_segment(z_all, z_seg, ds_tpl[tpl_idx], rho_eff, sigma_s_m=0.30)
            K_cf_lsa = np.einsum("ncs,nsf->ncf", K_vc_lsa, im_tpl[tpl_idx])
            K_lsa_uni[offset : offset + n_l, :, :, ri] = K_cf_lsa[:, :-2, :].astype(np.complex64)
            K_lsa_pia[offset : offset + n_l, :, :, ri] = (K_cf_lsa[:, :-2, :] - K_cf_lsa[:, -1:, :]).astype(np.complex64)

            # Softened point-source Green kernel (r0 = rho_excl_mm, same units as _lsa_kernel_segment)
            r_pt_mm = np.sqrt(rho_raw[:, None, None] ** 2 + (z_all[None, :, None] - z_seg[:, None, :]) ** 2 + float(rho_excl_mm) ** 2)
            K_vc_pt = 1.0 / (4.0 * math.pi * 0.30 * (r_pt_mm * 1e-3))
            K_cf_pt = np.einsum("ncs,nsf->ncf", K_vc_pt, im_tpl[tpl_idx])
            K_pt_pia[offset : offset + n_l, :, :, ri] = (K_cf_pt[:, :-2, :] - K_cf_pt[:, -1:, :]).astype(np.complex64)
        offset += n_l
    if max_kcl >= 1e-12:
        raise RuntimeError(f"Kirchhoff violated: max_kcl={max_kcl}")
    return {"LSA_Pia": K_lsa_pia, "LSA_Unipolar": K_lsa_uni, "Point_Pia": K_pt_pia}, max_kcl


def compute_sst_vip_and_spike_phase_budget(
    sp_eval: np.ndarray,
    sp_arm: dict[str, Any],
    idx_f_fine: np.ndarray,
    freqs_fine: np.ndarray,
    dt_ms: float = 0.1,
) -> dict[str, Any]:
    """Separate SST (rec 2) vs VIP (rec 3) onto S_E and compute 4x4 superficial spike cross-spectra."""
    from scipy.signal import lfilter
    from scipy.signal.windows import dpss

    bin_steps = int(round(1.0 / dt_ms))
    n_ms = sp_eval.shape[0] // bin_steps
    sp_1ms = sp_eval[: n_ms * bin_steps].reshape(n_ms, bin_steps, -1).sum(axis=1)  # [T_ms, N_total]

    # 1. Population spike-rate 1ms traces for S_E, S_PV, S_SST, S_VIP
    rates_1ms = np.zeros((n_ms, 4), dtype=np.float64)
    for pi, pname in enumerate(SUP_POPS):
        sl = sp_arm["pop_slices"][pname]
        rates_1ms[:, pi] = sp_1ms[:, sl].mean(axis=1) * 1000.0  # Hz

    # 2. Exact conductance-current reconstruction onto S_E separately for PV (rec 1), SST (rec 2), VIP (rec 3)
    pre = sp_arm["edge_pre"]
    post = sp_arm["edge_post"]
    w = sp_arm["edge_weight_nS"]
    rec = sp_arm["edge_receptor"]
    s_e = sp_arm["pop_slices"]["S_E"]
    m_se_post = (post >= s_e.start) & (post < s_e.stop)

    # Population-summed presynaptic spike drive weighted by realized out-weight onto S_E
    rec_defs = (("PV", 1, 4.0), ("SST", 2, 15.0), ("VIP", 3, 8.0))
    I_rec = np.zeros((n_ms, 3), dtype=np.float64)
    df_mv = -15.0  # E_inh (-80 mV) - V_hold (-65 mV)
    for ci, (cname, rid, tau_ms) in enumerate(rec_defs):
        m_r = m_se_post & (rec == rid)
        if np.any(m_r):
            # Sum weights per presynaptic neuron targeting S_E
            w_pre = np.bincount(pre[m_r], weights=w[m_r], minlength=sp_eval.shape[1])
            drive_1ms = sp_1ms @ w_pre  # total nS impulse per ms across all S_E
            alpha = math.exp(-1.0 / tau_ms)
            g_1ms = lfilter([1.0], [1.0, -alpha], drive_1ms)
            I_rec[:, ci] = g_1ms * df_mv

    # Multitaper cross-spectra for 4-pop spikes and 3-rec reconstructed currents
    tapers = dpss(1000, 2.0, Kmax=3)
    n_win = n_ms // 1000
    n_real = float(n_win * tapers.shape[0])
    S_spk = np.zeros((freqs_fine.size, 4, 4), dtype=np.complex128)
    S_rec = np.zeros((freqs_fine.size, 3, 3), dtype=np.complex128)
    for wi in range(n_win):
        seg_s = rates_1ms[wi * 1000 : (wi + 1) * 1000]
        seg_s = seg_s - seg_s.mean(axis=0, keepdims=True)
        seg_r = I_rec[wi * 1000 : (wi + 1) * 1000]
        seg_r = seg_r - seg_r.mean(axis=0, keepdims=True)
        for ki in range(tapers.shape[0]):
            Qs = np.fft.rfft(tapers[ki, :, None] * seg_s, axis=0)[idx_f_fine]
            S_spk += Qs[:, :, None] * np.conj(Qs[:, None, :])
            Qr = np.fft.rfft(tapers[ki, :, None] * seg_r, axis=0)[idx_f_fine]
            S_rec += Qr[:, :, None] * np.conj(Qr[:, None, :])
    S_spk /= n_real
    S_rec /= n_real

    d_spk = np.sqrt(np.maximum(np.diagonal(S_spk.real, axis1=1, axis2=2), 1e-30))
    cos_spk = S_spk.real / np.maximum(d_spk[:, :, None] * d_spk[:, None, :], 1e-30)
    coh_spk = np.abs(S_spk) / np.maximum(d_spk[:, :, None] * d_spk[:, None, :], 1e-30)

    d_rec = np.sqrt(np.maximum(np.diagonal(S_rec.real, axis1=1, axis2=2), 1e-30))
    cos_rec = S_rec.real / np.maximum(d_rec[:, :, None] * d_rec[:, None, :], 1e-30)

    bands = {
        "theta": (freqs_fine >= 4.0) & (freqs_fine <= 8.0),
        "ab": (freqs_fine >= 10.0) & (freqs_fine <= 30.0),
        "high_beta": (freqs_fine >= 22.0) & (freqs_fine <= 30.0),
        "gamma": (freqs_fine >= 30.0) & (freqs_fine <= 90.0),
    }
    out: dict[str, Any] = {}
    for bname, fmask in bands.items():
        p_sst = float(np.mean(S_rec[fmask, 1, 1].real))
        p_vip = float(np.mean(S_rec[fmask, 2, 2].real))
        p_sum_ch4 = float(np.mean((S_rec[fmask, 1, 1] + S_rec[fmask, 2, 2] + 2.0 * S_rec[fmask, 1, 2]).real))
        out[bname] = {
            "spk_cos_PV_SST": float(np.mean(cos_spk[fmask, 1, 2])),
            "spk_coh_PV_SST": float(np.mean(coh_spk[fmask, 1, 2])),
            "spk_cos_PV_VIP": float(np.mean(cos_spk[fmask, 1, 3])),
            "spk_cos_SST_VIP": float(np.mean(cos_spk[fmask, 2, 3])),
            "rec_cos_PV_SST": float(np.mean(cos_rec[fmask, 0, 1])),
            "rec_cos_PV_VIP": float(np.mean(cos_rec[fmask, 0, 2])),
            "rec_sst_power_share": float(p_sst / max(p_sst + p_vip, 1e-30)),
            "rec_vip_power_share": float(p_vip / max(p_sst + p_vip, 1e-30)),
            "rec_ch4_total_power": p_sum_ch4,
        }
    return out


def compute_oscillation_peaks(
    i5_all: np.ndarray,
    K_lsa_pia: np.ndarray,
    idx_f_fine: np.ndarray,
    freqs_fine: np.ndarray,
    channels: np.ndarray,
) -> dict[str, float]:
    """Aperiodic-subtracted narrowband peak power in superficial theta (4-8 Hz) and alpha/beta (10-30 Hz)."""
    from scipy.signal.windows import dpss

    x_cells = i5_all[:, :, [0, 1, 3, 4]]
    T = x_cells.shape[0]
    C, F = K_lsa_pia.shape[1], K_lsa_pia.shape[2]
    tapers = dpss(1000, 2.0, Kmax=3)
    n_win = T // 1000
    n_real = float(n_win * tapers.shape[0])
    P_exact = np.zeros((C, F), dtype=np.float64)
    for wi in range(n_win):
        seg = x_cells[wi * 1000 : (wi + 1) * 1000]
        seg_c = seg - seg.mean(axis=0, keepdims=True)
        for ki in range(tapers.shape[0]):
            Q = np.fft.rfft(tapers[ki, :, None, None] * seg_c, axis=0)[idx_f_fine].transpose(1, 0, 2)
            phi_tot = np.einsum("ncfr,nfr->cf", K_lsa_pia, Q)
            P_exact += phi_tot.real ** 2 + phi_tot.imag ** 2
    P_exact /= n_real

    ch_s = (channels >= -0.55) & (channels <= -0.15)
    p_sup = np.mean(P_exact[ch_s], axis=0)
    # 1/f linear fit in log10(f) vs log10(P) over [2..90 Hz]
    m_fit = (freqs_fine >= 2.0) & (freqs_fine <= 90.0)
    slope, intercept = np.polyfit(np.log10(freqs_fine[m_fit]), np.log10(np.maximum(p_sup[m_fit], 1e-30)), 1)
    resid_db = 10.0 * (np.log10(np.maximum(p_sup, 1e-30)) - (slope * np.log10(freqs_fine) + intercept))
    m_th = (freqs_fine >= 4.0) & (freqs_fine <= 8.0)
    m_ab = (freqs_fine >= 10.0) & (freqs_fine <= 30.0)
    return {
        "sup_theta_peak_db": float(np.max(resid_db[m_th])),
        "sup_ab_peak_db": float(np.max(resid_db[m_ab])),
        "aperiodic_slope": float(slope),
    }


def run_single_seed(seed: int, allow_cpu: bool = False) -> None:
    import jax
    from run_lansa_p1_unified_circuit_and_ephaptic import _JIT_SCAN_P1_CACHE
    from run_lansa_p5_full_programme import calibrate_rate_matched_drive
    from run_lansa_p6_exact_spatial_and_ablation import build_p6_spec
    from run_lansa_p12_interareal_theta import _verify_runtime_provenance
    from run_lansa_p16_ih_resonance import build_p16_arm_spec
    from run_lansa_p17a_pairwise_phase_dipole import decompose_6pair_phase_dipole
    from run_lansa_realizability_audit_and_spiking_transfer import CHANNELS
    from run_scz_h0_h3_healthy_gamma import (
        DT_MS,
        DURATION_MS,
        FREQS_FINE,
        _make_nonoscillatory_stim,
        _run_sim,
    )

    t0 = time.time()
    prov = _verify_runtime_provenance(allow_cpu=allow_cpu)
    sp_base, x_pos, y_pos, z_pos = build_p6_spec(sigma_xy_mm=0.20, intralaminar_pv=True, delay_mode="3d", seed=seed)
    all_e_idx = np.concatenate([
        np.arange(sp_base["pop_slices"][f"{l}_E"].start, sp_base["pop_slices"][f"{l}_E"].stop, dtype=np.int32)
        for l in ("S", "M", "D")
    ])
    K_geoms, max_kcl = build_three_geometry_kernels(x_pos, y_pos, z_pos, sp_base, FREQS_FINE, rho_excl_mm=0.030)
    f_w = np.fft.rfftfreq(1000, d=0.001)
    idx_f_fine = np.array([int(np.argmin(np.abs(f_w - fq))) for fq in FREQS_FINE], dtype=np.int64)
    stim_spont, _ = _make_nonoscillatory_stim(sp_base, "H0_Spontaneous", seed=seed, n_ms=int(round(DURATION_MS)))

    arms_out: dict[str, Any] = {}
    for arm in ARMS:
        sp_arm, _ = build_p16_arm_spec(sp_base, arm)
        ext_hz = calibrate_rate_matched_drive(sp_arm, n_iters=6)
        i5_all, sp_eval, rates = _run_sim(sp_arm, ext_hz, all_e_idx, seed, stim_spont)

        geom_out: dict[str, Any] = {}
        for gname in GEOMS:
            dec = decompose_6pair_phase_dipole(i5_all, K_geoms[gname], idx_f_fine, FREQS_FINE, CHANNELS)
            # Add explicit absolute cross-power for PV__SST_VIP and total_cross
            for bname in ("theta", "ab", "gamma"):
                bd = dec["bands"][bname]
                pt = bd["total_power"]
                bd["pv_sst_abs_cross"] = float(bd["pair_frac"]["PV__SST_VIP"] * pt)
                bd["total_abs_cross"] = float(bd["cross_total_frac"] * pt)
            geom_out[gname] = {
                "max_closure_rel_err": dec["max_closure_rel_err"],
                "bands": dec["bands"],
            }

        sst_vip = compute_sst_vip_and_spike_phase_budget(sp_eval, sp_arm, idx_f_fine, FREQS_FINE, dt_ms=DT_MS)
        osc = compute_oscillation_peaks(i5_all, K_geoms["LSA_Pia"], idx_f_fine, FREQS_FINE, CHANNELS)
        arms_out[arm] = {
            "geometries": geom_out,
            "sst_vip_budget": sst_vip,
            "oscillation_peaks": osc,
            "rates": {k: float(v) for k, v in rates.items()},
        }
        del i5_all, sp_eval, sp_arm
        _JIT_SCAN_P1_CACHE.clear()
        jax.clear_caches()
        gc.collect()
        r_th = geom_out["LSA_Pia"]["bands"]["theta"]["pair_frac"]["PV__SST_VIP"]
        r_ab = geom_out["LSA_Pia"]["bands"]["ab"]["pair_frac"]["PV__SST_VIP"]
        spk_th = sst_vip["theta"]["spk_cos_PV_SST"]
        sst_sh = sst_vip["theta"]["rec_sst_power_share"]
        print(
            f"[LANSA-P17b s{seed}] {arm:18s} PV-SST(LSA_Pia): th={r_th:+.3f} ab={r_ab:+.3f} "
            f"spk_cos(th)={spk_th:+.3f} SST_share={sst_sh:.3f} th_pk={osc['sup_theta_peak_db']:+.2f}dB | rss={_peak_rss_mib():.0f}MiB",
            flush=True,
        )

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt = {
        "seed": int(seed),
        "provenance": prov,
        "max_kcl_err": float(max_kcl),
        "arms": arms_out,
        "elapsed_s": float(time.time() - t0),
        "peak_rss_mib": _peak_rss_mib(),
    }
    (CKPT_DIR / f"seed_{seed}.json").write_text(json.dumps(ckpt, indent=2) + "\n")
    print(f"[LANSA-P17b s{seed}] DONE in {ckpt['elapsed_s']:.1f}s | peak_rss={ckpt['peak_rss_mib']:.0f} MiB", flush=True)


def _mean_ci(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    n = int(arr.size)
    m = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0
    tc = T_CRIT_DF4 if n == 5 else 1.96
    return {
        "n": n,
        "mean": m,
        "sd": sd,
        "ci95_lo": float(m - tc * se),
        "ci95_hi": float(m + tc * se),
        "values": [float(x) for x in vals],
    }


def _plot_p17b(payload: dict[str, Any]) -> None:
    r0 = payload["summary"]["R0_Baseline"]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=180)

    # Panel A: PV-SST cross-power fraction across 3 observation geometries (n=5, 95% CI)
    ax = axes[0]
    x = np.arange(len(GEOMS))
    w = 0.34
    th_m = [r0["geometries"][g]["theta"]["pv_sst_pair_frac"]["mean"] for g in GEOMS]
    th_e = [r0["geometries"][g]["theta"]["pv_sst_pair_frac"]["ci95_hi"] - m for g, m in zip(GEOMS, th_m)]
    ab_m = [r0["geometries"][g]["ab"]["pv_sst_pair_frac"]["mean"] for g in GEOMS]
    ab_e = [r0["geometries"][g]["ab"]["pv_sst_pair_frac"]["ci95_hi"] - m for g, m in zip(GEOMS, ab_m)]
    ax.bar(x - w / 2, th_m, w, yerr=th_e, capsize=4, label="Superficial theta (4-8 Hz)", color="#4c78a8")
    ax.bar(x + w / 2, ab_m, w, yerr=ab_e, capsize=4, label="Superficial alpha/beta (10-30 Hz)", color="#e45756")
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(["LSA\n(Pia ref)", "LSA\n(Unipolar)", "Point\n(Pia ref)"], fontsize=9)
    ax.set_ylabel("PV–SST cross-power fraction (n=5, 95% CI)")
    ax.set_title("A. Geometry Invariance of PV–SST Sign Flip (R0)")
    ax.legend(fontsize=8, loc="best", frameon=False)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: SST vs VIP separation (reconstructed channel-4 power share & PV phase)
    ax = axes[1]
    bands_b = ("theta", "ab", "high_beta")
    xb = np.arange(len(bands_b))
    sst_sh = [r0["sst_vip_budget"][b]["rec_sst_power_share"]["mean"] for b in bands_b]
    vip_sh = [r0["sst_vip_budget"][b]["rec_vip_power_share"]["mean"] for b in bands_b]
    ax.bar(xb, sst_sh, 0.5, label="GABA_SST (rec 2, 15 ms)", color="#54a24b")
    ax.bar(xb, vip_sh, 0.5, bottom=sst_sh, label="GABA_VIP (rec 3, 8 ms)", color="#f58518")
    ax.set_xticks(xb)
    ax.set_xticklabels(["Theta\n(4-8 Hz)", "Alpha/Beta\n(10-30 Hz)", "High Beta\n(22-30 Hz)"], fontsize=9)
    ax.set_ylabel("Share of channel-4 power onto S_E")
    ax.set_ylim(0.0, 1.12)
    ax.set_title("B. Exact SST vs VIP Separation onto S_E (R0, n=5)")
    ax.legend(fontsize=8, loc="upper right", frameon=False)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Phase-origin budget (Spiking vs Reconstructed Current vs Live Current)
    ax = axes[2]
    spk_m = [r0["sst_vip_budget"][b]["spk_cos_PV_SST"]["mean"] for b in bands_b]
    rec_m = [r0["sst_vip_budget"][b]["rec_cos_PV_SST"]["mean"] for b in bands_b]
    w3 = 0.28
    ax.bar(xb - w3 / 2, spk_m, w3, label="Spiking S_PV–S_SST cos(phi)", color="#4c78a8")
    ax.bar(xb + w3 / 2, rec_m, w3, label="Reconstructed I_PV–I_SST cos(phi)", color="#e45756")
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xticks(xb)
    ax.set_xticklabels(["Theta\n(4-8 Hz)", "Alpha/Beta\n(10-30 Hz)", "High Beta\n(22-30 Hz)"], fontsize=9)
    ax.set_ylabel("Phase cosine cos(phi)")
    ax.set_title("C. Spiking vs Current PV–SST Phase (R0, n=5)")
    ax.legend(fontsize=8, loc="best", frameon=False)
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, dpi=180, bbox_inches="tight")
    plt.close(fig)


def aggregate_checkpoints(seeds: list[int]) -> dict[str, Any]:
    ckpts = [json.loads((CKPT_DIR / f"seed_{s}.json").read_text()) for s in seeds]
    summary: dict[str, Any] = {}
    for arm in ARMS:
        g_sum: dict[str, Any] = {}
        for gname in GEOMS:
            g_sum[gname] = {}
            for bname in ("theta", "ab", "gamma"):
                g_sum[gname][bname] = {
                    "total_power": _mean_ci([c["arms"][arm]["geometries"][gname]["bands"][bname]["total_power"] for c in ckpts]),
                    "pv_sst_pair_frac": _mean_ci([c["arms"][arm]["geometries"][gname]["bands"][bname]["pair_frac"]["PV__SST_VIP"] for c in ckpts]),
                    "pv_sst_abs_cross": _mean_ci([c["arms"][arm]["geometries"][gname]["bands"][bname]["pv_sst_abs_cross"] for c in ckpts]),
                    "total_cross_frac": _mean_ci([c["arms"][arm]["geometries"][gname]["bands"][bname]["cross_total_frac"] for c in ckpts]),
                    "total_abs_cross": _mean_ci([c["arms"][arm]["geometries"][gname]["bands"][bname]["total_abs_cross"] for c in ckpts]),
                    "pv_sst_dipole_cos": _mean_ci([c["arms"][arm]["geometries"][gname]["bands"][bname]["dipole_cos_K"]["PV__SST_VIP"] for c in ckpts]),
                    "pv_sst_current_phase_cos": _mean_ci([c["arms"][arm]["geometries"][gname]["bands"][bname]["current_phase_cos"]["PV__SST_VIP"] for c in ckpts]),
                }
        sv_sum: dict[str, Any] = {}
        for bname in ("theta", "ab", "high_beta", "gamma"):
            keys = list(ckpts[0]["arms"][arm]["sst_vip_budget"][bname].keys())
            sv_sum[bname] = {k: _mean_ci([c["arms"][arm]["sst_vip_budget"][bname][k] for c in ckpts]) for k in keys}
        osc_sum = {
            k: _mean_ci([c["arms"][arm]["oscillation_peaks"][k] for c in ckpts])
            for k in ("sup_theta_peak_db", "sup_ab_peak_db", "aperiodic_slope")
        }
        summary[arm] = {
            "geometries": g_sum,
            "sst_vip_budget": sv_sum,
            "oscillation_peaks": osc_sum,
        }

    max_closure = max(
        c["arms"][arm]["geometries"][g]["max_closure_rel_err"]
        for c in ckpts for arm in ARMS for g in GEOMS
    )
    payload = {
        "study": "LANSA-P17b",
        "spec": "docs/programme/SPEC_LANSA_P17B_PHASE_DIPOLE_N5.md",
        "seeds": seeds,
        "n_seeds": len(seeds),
        "provenance": ckpts[0]["provenance"],
        "max_closure_rel_err": float(max_closure),
        "max_kcl_err": float(max(c["max_kcl_err"] for c in ckpts)),
        "max_peak_rss_mib": float(max(c["peak_rss_mib"] for c in ckpts)),
        "summary": summary,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n")
    _plot_p17b(payload)
    print(f"[LANSA-P17b] Aggregated n={len(seeds)} | max_closure={max_closure:.2e} | max_rss={payload['max_peak_rss_mib']:.0f} MiB", flush=True)
    return payload


def run_all_seeds_isolated(seeds: list[int], allow_cpu: bool = False, force: bool = False) -> dict[str, Any]:
    for s in seeds:
        ckpt = CKPT_DIR / f"seed_{s}.json"
        if ckpt.exists() and not force:
            print(f"[LANSA-P17b] Reusing existing checkpoint {ckpt}", flush=True)
            continue
        cmd = [
            sys.executable,
            str(GPU_QUEUE_WRAPPER),
            "--",
            sys.executable,
            str(pathlib.Path(__file__).resolve()),
            "--seed",
            str(s),
        ]
        if allow_cpu:
            cmd.append("--allow-cpu")
        print(f"[LANSA-P17b] Launching isolated queued seed {s}...", flush=True)
        res = subprocess.run(cmd, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"LANSA-P17b seed {s} failed with exit code {res.returncode}")
    return aggregate_checkpoints(seeds)


def main() -> None:
    ap = argparse.ArgumentParser(description="LANSA-P17b: n=5 Phase-Dipole Replication & SST/VIP Dissection")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--aggregate-only", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--allow-cpu", action="store_true")
    args = ap.parse_args()

    if args.seed is not None:
        run_single_seed(args.seed, allow_cpu=args.allow_cpu)
        return
    seeds = [SEEDS_N5[0]] if args.smoke else SEEDS_N5
    if args.aggregate_only:
        aggregate_checkpoints(seeds)
    else:
        run_all_seeds_isolated(seeds, allow_cpu=args.allow_cpu, force=args.force)


if __name__ == "__main__":
    main()
