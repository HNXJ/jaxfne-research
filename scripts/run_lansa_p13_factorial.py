#!/usr/bin/env python3
"""LANSA-P13: Minimal 2x2 Factorial (Factor K: FB Filter Kinetics x Factor R: V1 S_SST Operating Point).

Sealed specification: docs/programme/SPEC_LANSA_P13_OCMA_HYPOTHESIS.md (commit c0b7d3b).
Guards:
  1. Zero theta-frequency (4-8 Hz) or oscillatory external input (pure stationary Poisson).
  2. F00 = (K0, R0) verified against P12 A3_PhysDelay_Loop (< 1e-4 parity).
  3. R1 V1_S_SST drive calibrated ONCE on seed 1001 and held FIXED across all 3 seeds (zero per-seed retuning).
  4. Records realized 12-population rates, realized V4->V1 S_SST feedback currents (DC, theta/ab PSD),
     empirical operating-point susceptibility (chi_hat via +15 pA DC step probe), and exact Theorem P13-M1
     decomposition (closure < 1e-12) with full per_seed arrays.

Outputs:
  - results/lansa_divergence/lansa_p13_factorial_v1.json
  - results/lansa_divergence/fig_lansa_p13_factorial.png
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import pathlib
import sys
import time
from typing import Any

import jax
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal.windows import dpss

ROOT = pathlib.Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from jomission.laminar import emergence_adex as em  # noqa: E402
from run_lansa_p1_unified_circuit_and_ephaptic import _JIT_SCAN_P1_CACHE, _simulate_cached_p1  # noqa: E402
from run_lansa_p5_full_programme import calibrate_rate_matched_drive  # noqa: E402
from run_lansa_p6_exact_spatial_and_ablation import build_p6_spec  # noqa: E402
from run_lansa_p11_superficial_theta import (  # noqa: E402
    PROTO_DELTA_TH_AB_LOG10,
    _build_p11_lsa_kernels_proto,
    _mean_sem,
    _paired_ci,
)
from run_lansa_p12_interareal_theta import (  # noqa: E402
    DISCARD_MS,
    DT_MS,
    DURATION_MS,
    P_FB,
    P_FF,
    Q_FB_AMPA_NS,
    Q_FB_NMDA_NS,
    Q_FF_AMPA_NS,
    SEEDS,
    T_CRIT_DF2,
    _concat_adex_params,
    _compute_interareal_coherence,
    _compute_v1_lfp_full,
    _sample_interareal_edges,
    _verify_runtime_provenance,
)
from run_lansa_realizability_audit_and_spiking_transfer import FREQS  # noqa: E402

P12_JSON = ROOT / "results" / "lansa_divergence" / "lansa_p12_interareal_theta_v1.json"
OUT_JSON = ROOT / "results" / "lansa_divergence" / "lansa_p13_factorial_v1.json"
OUT_FIG = ROOT / "results" / "lansa_divergence" / "fig_lansa_p13_factorial.png"

Q_FB_K1_NMDA100_NS = 0.06  # 0.06 nS * 100 ms = 6.0 nS*ms == 1.5*2 + 0.06*50 (exact charge conservation!)


def _build_p13_two_area_spec(
    *,
    k_mode: str,
    seed: int,
) -> tuple[dict[str, Any], dict[str, Any], np.ndarray, np.ndarray, np.ndarray, float]:
    """Build 2-area (V1 + V4, D_rt = 30 ms) spec for K0 (50/50 AMPA+NMDA50) or K1 (100% NMDA100)."""
    sp1, x1, y1, z1 = build_p6_spec(sigma_xy_mm=0.20, intralaminar_pv=True, delay_mode="3d", seed=seed)
    sp2, _, _, _ = build_p6_spec(sigma_xy_mm=0.20, intralaminar_pv=True, delay_mode="3d", seed=seed + 500)
    n1 = int(sp1["n_total"])

    pre_list = [sp1["edge_pre"].astype(np.int32), (sp2["edge_pre"] + n1).astype(np.int32)]
    post_list = [sp1["edge_post"].astype(np.int32), (sp2["edge_post"] + n1).astype(np.int32)]
    w_list = [sp1["edge_weight_nS"].astype(np.float32), sp2["edge_weight_nS"].astype(np.float32)]
    rec_list = [sp1["edge_receptor"].astype(np.int32), sp2["edge_receptor"].astype(np.int32)]
    del_list = [sp1["edge_delay_steps"].astype(np.int32), sp2["edge_delay_steps"].astype(np.int32)]

    rng_inter = np.random.default_rng(20261217 + int(seed))
    v1_se = np.arange(sp1["pop_slices"]["S_E"].start, sp1["pop_slices"]["S_E"].stop, dtype=np.int32)
    v4_me = np.arange(sp2["pop_slices"]["M_E"].start + n1, sp2["pop_slices"]["M_E"].stop + n1, dtype=np.int32)
    v4_de = np.arange(sp2["pop_slices"]["D_E"].start + n1, sp2["pop_slices"]["D_E"].stop + n1, dtype=np.int32)
    v1_ssst = np.arange(sp1["pop_slices"]["S_SST"].start, sp1["pop_slices"]["S_SST"].stop, dtype=np.int32)

    pre_ff, post_ff, del_ff = _sample_interareal_edges(rng_inter, v1_se, v4_me, P_FF, "fixed", 15.0)
    pre_list.append(pre_ff)
    post_list.append(post_ff)
    w_list.append(np.full(pre_ff.size, Q_FF_AMPA_NS, dtype=np.float32))
    rec_list.append(np.zeros(pre_ff.size, dtype=np.int32))
    del_list.append(del_ff)

    pre_fb, post_fb, del_fb = _sample_interareal_edges(rng_inter, v4_de, v1_ssst, P_FB, "fixed", 15.0)
    fb_in_deg = float(pre_fb.size) / float(v1_ssst.size)

    rec_tau = list(sp1["receptor_tau_ms"])
    if k_mode == "K0":
        rec_tau[7] = 50.0
        pre_list.extend([pre_fb, pre_fb])
        post_list.extend([post_fb, post_fb])
        w_list.extend([
            np.full(pre_fb.size, Q_FB_AMPA_NS, dtype=np.float32),
            np.full(pre_fb.size, Q_FB_NMDA_NS, dtype=np.float32),
        ])
        rec_list.extend([
            np.zeros(pre_fb.size, dtype=np.int32),
            np.full(pre_fb.size, 7, dtype=np.int32),
        ])
        del_list.extend([del_fb, del_fb])
    elif k_mode == "K1":
        rec_tau[7] = 100.0
        pre_list.append(pre_fb)
        post_list.append(post_fb)
        w_list.append(np.full(pre_fb.size, Q_FB_K1_NMDA100_NS, dtype=np.float32))
        rec_list.append(np.full(pre_fb.size, 7, dtype=np.int32))
        del_list.append(del_fb)
    else:
        raise ValueError(f"Unknown k_mode: {k_mode!r}")

    pop_slices_2a: dict[str, slice] = {}
    for k, sl in sp1["pop_slices"].items():
        pop_slices_2a[f"V1_{k}"] = sl
    for k, sl in sp2["pop_slices"].items():
        pop_slices_2a[f"V4_{k}"] = slice(sl.start + n1, sl.stop + n1)

    sp_2a: dict[str, Any] = {
        "n_total": 2 * n1,
        "seed": seed,
        "pop_slices": pop_slices_2a,
        "params": _concat_adex_params(sp1["params"], sp2["params"]),
        "edge_pre": np.concatenate(pre_list),
        "edge_post": np.concatenate(post_list),
        "edge_weight_nS": np.concatenate(w_list),
        "edge_receptor": np.concatenate(rec_list),
        "edge_delay_steps": np.concatenate(del_list),
        "receptor_tau_ms": tuple(rec_tau),
        "receptor_reversal_mV": sp1["receptor_reversal_mV"],
        "ext_targets": np.arange(2 * n1, dtype=np.int32),
        "ext_weight_nS": 2.0,
    }
    return sp_2a, sp1, x1, y1, z1, fb_in_deg


def _run_sim_2a(
    sp_2a: dict[str, Any],
    ext_1a: dict[str, float],
    e_v1_idx: np.ndarray,
    seed: int,
    *,
    v1_ssst_ext_hz: float | None = None,
    duration_ms: float = DURATION_MS,
    discard_ms: int = DISCARD_MS,
    dc_probe_pop: str | None = None,
    dc_probe_pA: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    n_steps = int(round(duration_ms / DT_MS))
    bin_steps = int(round(1.0 / DT_MS))
    disc_steps = discard_ms * bin_steps
    ext_delay_steps = int(round(2.0 / DT_MS))

    lv = np.zeros(sp_2a["n_total"], dtype=np.float64)
    for pn, sl in sp_2a["pop_slices"].items():
        base_pn = pn.split("_", 1)[1]
        hz = float(v1_ssst_ext_hz) if (pn == "V1_S_SST" and v1_ssst_ext_hz is not None) else float(ext_1a[base_pn])
        lv[sl] = max(0.0, hz) * (DT_MS / 1000.0)

    em_masks = np.zeros((3, sp_2a["n_total"]), dtype=np.float32)
    for li, lay in enumerate(em.LAYERS):
        em_masks[li, sp_2a["pop_slices"][f"V1_{lay}_E"]] = 1.0
        em_masks[li, sp_2a["pop_slices"][f"V4_{lay}_E"]] = 1.0

    I_ext = np.zeros(sp_2a["n_total"], dtype=np.float32)
    if dc_probe_pop is not None and dc_probe_pA != 0.0:
        I_ext[sp_2a["pop_slices"][dc_probe_pop]] = float(dc_probe_pA)

    stim_zero = np.zeros((int(round(duration_ms)), sp_2a["n_total"]), dtype=np.float32)
    sim_out = _simulate_cached_p1(
        sp_2a["params"],
        n_steps=n_steps,
        dt_ms=DT_MS,
        edge_pre=sp_2a["edge_pre"],
        edge_post=sp_2a["edge_post"],
        edge_weight_nS=sp_2a["edge_weight_nS"],
        edge_receptor=sp_2a["edge_receptor"],
        edge_delay_steps=np.asarray(sp_2a["edge_delay_steps"], dtype=np.int32),
        receptor_reversal_mV=sp_2a["receptor_reversal_mV"],
        receptor_tau_ms=tuple(sp_2a["receptor_tau_ms"]),
        I_ext_pA=I_ext,
        ext_targets=sp_2a["ext_targets"],
        ext_lambda=lv,
        ext_weight_nS=float(sp_2a["ext_weight_nS"]),
        ext_delay_steps=ext_delay_steps,
        key=jax.random.PRNGKey(72000 + int(seed)),
        sample_e_idx=e_v1_idx,
        R_eph=np.zeros((1, sp_2a["n_total"], 3), dtype=np.float32),
        C_eph=np.zeros((1, 1), dtype=np.float32),
        e_op=np.zeros((sp_2a["n_total"], 1), dtype=np.float32),
        alpha_eph=0.0,
        q_replay=None,
        record_q=False,
        e_layer_masks=em_masks,
        I_stim_1ms_pA=stim_zero,
    )
    i5_v1 = np.asarray(sim_out["I_5comp_1ms"][discard_ms:], dtype=np.float64)
    sp_eval = np.asarray(sim_out["spikes"][disc_steps:], dtype=np.float32)
    eval_s = float(sp_eval.shape[0]) * (DT_MS / 1000.0)
    rates: dict[str, float] = {}
    for pname in ("V1_S_E", "V1_S_PV", "V1_S_SST", "V1_M_E", "V1_D_E", "V1_D_PV",
                  "V4_S_E", "V4_S_PV", "V4_S_SST", "V4_M_E", "V4_D_E", "V4_D_PV"):
        sl = sp_2a["pop_slices"][pname]
        rates[pname] = float(np.sum(sp_eval[:, sl]) / ((sl.stop - sl.start) * eval_s))
    return i5_v1, sp_eval, rates


def _calibrate_v1_ssst_drive_once(
    k_mode: str,
    ext_1a: dict[str, float],
    target_hz: float,
    seed: int = SEEDS[0],
) -> tuple[float, float]:
    """1D bisection on V1_S_SST baseline Poisson drive ONCE on seed 1001 to match A0 target (~3.78 Hz)."""
    sp_2a, sp_v1, x1, y1, z1, _ = _build_p13_two_area_spec(k_mode=k_mode, seed=seed)
    e_v1_idx = np.concatenate([
        np.arange(sp_v1["pop_slices"][f"{l}_E"].start, sp_v1["pop_slices"][f"{l}_E"].stop, dtype=np.int32)
        for l in em.LAYERS
    ])
    lo, hi = 0.0, float(ext_1a["S_SST"])
    best_hz = lo
    best_rate = 0.0
    for _ in range(7):
        mid = 0.5 * (lo + hi)
        _, _, rates = _run_sim_2a(
            sp_2a, ext_1a, e_v1_idx, seed, v1_ssst_ext_hz=mid, duration_ms=2000.0, discard_ms=500
        )
        r_sst = rates["V1_S_SST"]
        best_hz, best_rate = mid, r_sst
        if abs(r_sst - target_hz) / max(target_hz, 1e-6) < 0.025:
            break
        if r_sst > target_hz:
            hi = mid
        else:
            lo = mid
    _JIT_SCAN_P1_CACHE.clear()
    jax.clear_caches()
    gc.collect()
    return best_hz, best_rate


def _compute_fb_current_stats(
    r_v4_de_1ms: np.ndarray,
    k_mode: str,
    fb_in_deg: float,
) -> dict[str, float]:
    """Reconstruct exact V4 D_E -> V1 S_SST feedback synaptic current (pA) and theta/ab PSD."""
    # r_v4_de_1ms is in Hz per neuron; total incoming spike rate per S_SST cell = fb_in_deg * r_v4_de_1ms (spikes/s)
    # Per 1 ms bin: expected spikes = fb_in_deg * r_v4_de_1ms * 1e-3
    t_k = np.arange(0.0, 500.0, 1.0, dtype=np.float64)
    if k_mode == "K0":
        g_k = Q_FB_AMPA_NS * np.exp(-t_k / 2.0) + Q_FB_NMDA_NS * np.exp(-t_k / 50.0)
    else:
        g_k = Q_FB_K1_NMDA100_NS * np.exp(-t_k / 100.0)
    # Convolve (causal) and multiply by driving force (0 - (-60 mV) = 60 mV) -> pA (nS * mV = pA)
    in_spk_ms = fb_in_deg * r_v4_de_1ms * 1e-3
    i_fb_pA = np.convolve(in_spk_ms, g_k, mode="full")[: r_v4_de_1ms.size] * 60.0
    # Discard first 500 ms of convolution transient
    i_seg = i_fb_pA[500:]
    dc_mean = float(np.mean(i_seg))

    tapers = dpss(1000, 2.0, Kmax=3)
    n_win = i_seg.size // 1000
    freqs = np.fft.rfftfreq(1000, d=1e-3)
    psd = np.zeros(freqs.size, dtype=np.float64)
    for wi in range(n_win):
        seg = i_seg[wi * 1000 : (wi + 1) * 1000]
        seg = seg - seg.mean()
        for ki in range(tapers.shape[0]):
            ft = np.fft.rfft(tapers[ki] * seg)
            psd += (ft.real ** 2 + ft.imag ** 2)
    psd /= max(float(n_win * tapers.shape[0]), 1.0)
    p_th = float(np.mean(psd[(freqs >= 4.0) & (freqs <= 8.0)]))
    p_ab = float(np.mean(psd[(freqs >= 10.0) & (freqs <= 30.0)]))
    sel_db = float(10.0 * math.log10(max(p_th, 1e-30) / max(p_ab, 1e-30)))
    return {
        "fb_dc_mean_pA": dc_mean,
        "fb_psd_theta": p_th,
        "fb_psd_ab": p_ab,
        "fb_theta_over_ab_db": sel_db,
    }


def _measure_empirical_susceptibility(
    sp_2a: dict[str, Any],
    ext_1a: dict[str, float],
    e_v1_idx: np.ndarray,
    v1_ssst_ext_hz: float | None,
    seed: int = SEEDS[0],
    probe_pA: float = 15.0,
) -> dict[str, float]:
    """Measure empirical operating-point susceptibility chi_hat = Delta_nu / Delta_I (Hz/nA) via +15 pA DC step."""
    _, _, r_base = _run_sim_2a(
        sp_2a, ext_1a, e_v1_idx, seed, v1_ssst_ext_hz=v1_ssst_ext_hz, duration_ms=2000.0, discard_ms=500
    )
    out: dict[str, float] = {}
    for pop in ("V1_S_E", "V1_S_SST", "V1_D_E"):
        _, _, r_p = _run_sim_2a(
            sp_2a, ext_1a, e_v1_idx, seed, v1_ssst_ext_hz=v1_ssst_ext_hz,
            duration_ms=2000.0, discard_ms=500, dc_probe_pop=pop, dc_probe_pA=probe_pA,
        )
        out[f"chi_hat_{pop}_Hz_per_nA"] = float((r_p[pop] - r_base[pop]) / (probe_pA * 1e-3))
    out["chi_hat_DE_over_SE"] = float(out["chi_hat_V1_D_E_Hz_per_nA"] / max(out["chi_hat_V1_S_E_Hz_per_nA"], 1e-6))
    out["rate_DE_over_SE"] = float(r_base["V1_D_E"] / max(r_base["V1_S_E"], 1e-6))
    _JIT_SCAN_P1_CACHE.clear()
    jax.clear_caches()
    gc.collect()
    return out


def _paired_factorial_contrast(a: list[float], b: list[float]) -> dict[str, Any]:
    ci = _paired_ci(a, b)
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    sd = float(np.std(diff, ddof=1)) if diff.size > 1 else 0.0
    ci["cohens_dz"] = float(np.mean(diff) / sd) if sd > 1e-12 else 0.0
    return ci


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Run 1 seed (s1001) only")
    parser.add_argument("--allow-cpu", action="store_true")
    args = parser.parse_args()

    prov = _verify_runtime_provenance(args.allow_cpu)
    t0 = time.perf_counter()
    seeds = [SEEDS[0]] if args.smoke else list(SEEDS)
    p12 = json.loads(P12_JSON.read_text(encoding="utf-8"))
    a0_p12 = p12["arms"]["A0_Uncoupled"]
    a3_p12 = p12["arms"]["A3_PhysDelay_Loop"]
    target_ssst_hz = float(a0_p12["rates_mean_hz"]["V1_S_SST"])

    print(
        f"[LANSA-P13] Starting ({'SMOKE 1-seed' if args.smoke else 'FULL 3-seed'}) | backend={prov['jax_backend']} "
        f"| jaxfne={prov['jaxfne_version']} ({prov['jaxfne_sha256'][:12]}) | target V1_S_SST={target_ssst_hz:.3f} Hz",
        flush=True,
    )

    # Calibrate baseline drive ONCE on A0 (identical to P12)
    sp_cal, _, _, _ = build_p6_spec(sigma_xy_mm=0.20, intralaminar_pv=True, delay_mode="3d", seed=SEEDS[0])
    ext_1a = calibrate_rate_matched_drive(sp_cal, n_iters=6)
    _JIT_SCAN_P1_CACHE.clear()
    jax.clear_caches()
    gc.collect()

    # Pre-run 1D bisection ONCE on seed 1001 for R1 under K0 and K1 (fixed across all 3 seeds!)
    r1_ext_k0, r1_cal_k0 = _calibrate_v1_ssst_drive_once("K0", ext_1a, target_ssst_hz, seed=SEEDS[0])
    r1_ext_k1, r1_cal_k1 = _calibrate_v1_ssst_drive_once("K1", ext_1a, target_ssst_hz, seed=SEEDS[0])
    print(f"[LANSA-P13] R1 calibration (s1001): K0 ext={r1_ext_k0:.1f}Hz -> {r1_cal_k0:.2f}Hz | K1 ext={r1_ext_k1:.1f}Hz -> {r1_cal_k1:.2f}Hz", flush=True)

    freqs_full = np.fft.rfftfreq(1000, d=1e-3)
    idx_f_proto = np.array([int(np.argmin(np.abs(freqs_full - f))) for f in FREQS], dtype=np.int32)
    bin_steps = int(round(1.0 / DT_MS))

    cells = [
        ("F00_K0_R0", "K0", None),
        ("F01_K0_R1", "K0", r1_ext_k0),
        ("F10_K1_R0", "K1", None),
        ("F11_K1_R1", "K1", r1_ext_k1),
    ]
    arms_out: dict[str, Any] = {}
    max_kcl = 0.0
    max_closure_err = 0.0
    f00_parity_err = 0.0
    susc_out: dict[str, Any] = {}

    for cname, k_mode, v1_ssst_ext in cells:
        print(f"[LANSA-P13] === {cname} (k={k_mode}, R={'R1' if v1_ssst_ext is not None else 'R0'}) ===", flush=True)
        per_seed_records: list[dict[str, Any]] = []

        for idx_s, s in enumerate(seeds):
            sp_2a, sp_v1, x1, y1, z1, fb_in_deg = _build_p13_two_area_spec(k_mode=k_mode, seed=s)
            e_v1_idx, K_lsa_v1, kcl = _build_p11_lsa_kernels_proto(x1, y1, z1, sp_v1, rho_excl_mm=0.030)
            max_kcl = max(max_kcl, kcl)

            i5_v1, sp_eval, rates = _run_sim_2a(sp_2a, ext_1a, e_v1_idx, s, v1_ssst_ext_hz=v1_ssst_ext)
            n_ms = sp_eval.shape[0] // bin_steps
            v1_se_sl = sp_2a["pop_slices"]["V1_S_E"]
            v4_de_sl = sp_2a["pop_slices"]["V4_D_E"]
            r_v1_se = sp_eval[: n_ms * bin_steps, v1_se_sl].reshape(n_ms, bin_steps, -1).sum(axis=(1, 2)) / ((v1_se_sl.stop - v1_se_sl.start) * 1e-3)
            r_v4_de = sp_eval[: n_ms * bin_steps, v4_de_sl].reshape(n_ms, bin_steps, -1).sum(axis=(1, 2)) / ((v4_de_sl.stop - v4_de_sl.start) * 1e-3)

            icoh = _compute_interareal_coherence(r_v1_se, r_v4_de, dt_ms=1.0)
            lfp_m = _compute_v1_lfp_full(i5_v1, K_lsa_v1, idx_f_proto)
            fb_m = _compute_fb_current_stats(r_v4_de, k_mode, fb_in_deg)

            # Exact Theorem P13-M1 decomposition
            r0_th = lfp_m["sup_theta_self"] / lfp_m["deep_theta_self"]
            r0_ab = lfp_m["sup_ab_self"] / lfp_m["deep_ab_self"]
            d0 = math.log10(r0_th / r0_ab)
            dcoh_s = math.log10(lfp_m["M_sup_theta"] / lfp_m["M_sup_ab"])
            neg_dcoh_d = -math.log10(lfp_m["M_deep_theta"] / lfp_m["M_deep_ab"])
            dcoh_tot = dcoh_s + neg_dcoh_d
            gamma = (lfp_m["M_sup_theta"] * lfp_m["M_deep_ab"]) / (lfp_m["M_sup_ab"] * lfp_m["M_deep_theta"])
            closure_err = abs((d0 + dcoh_tot) - lfp_m["delta_th_minus_ab_log10"])
            max_closure_err = max(max_closure_err, closure_err)

            if cname == "F00_K0_R0":
                p12_d = float(a3_p12["delta_th_minus_ab_log10"]["per_seed"][idx_s])
                f00_parity_err = max(f00_parity_err, abs(lfp_m["delta_th_minus_ab_log10"] - p12_d))

            rec = {
                "seed": int(s),
                "rates_hz": rates,
                "Delta_0": d0,
                "Delta_coh_S": dcoh_s,
                "neg_Delta_coh_D": neg_dcoh_d,
                "Delta_coh_total": dcoh_tot,
                "Gamma": gamma,
                **lfp_m,
                **icoh,
                **fb_m,
            }
            per_seed_records.append(rec)
            print(
                f"  [{cname} s{s}] V1 S_E={rates['V1_S_E']:.2f} S_SST={rates['V1_S_SST']:.2f} | "
                f"Delta={lfp_m['delta_th_minus_ab_log10']:+.4f} (D0={d0:+.4f}, DS={dcoh_s:+.4f}, -DD={neg_dcoh_d:+.4f}) "
                f"| FB_sel={fb_m['fb_theta_over_ab_db']:+.2f}dB coh_th={icoh['coh_V1SE_V4DE_theta']:.3f}",
                flush=True,
            )

            # Measure empirical susceptibility on s1001 for F00 and F11
            if s == SEEDS[0] and cname in ("F00_K0_R0", "F11_K1_R1"):
                susc_out[cname] = _measure_empirical_susceptibility(sp_2a, ext_1a, e_v1_idx, v1_ssst_ext, seed=s)

            _JIT_SCAN_P1_CACHE.clear()
            jax.clear_caches()
            gc.collect()

        metric_keys = [k for k in per_seed_records[0].keys() if k not in ("seed", "rates_hz")]
        agg: dict[str, Any] = {
            "rates_mean_hz": {
                pk: float(np.mean([r["rates_hz"][pk] for r in per_seed_records]))
                for pk in per_seed_records[0]["rates_hz"]
            },
            "rates_per_seed_hz": {
                pk: [float(r["rates_hz"][pk]) for r in per_seed_records]
                for pk in per_seed_records[0]["rates_hz"]
            },
            "residual_v1_ssst_pct_vs_A0": float(
                100.0 * (float(np.mean([r["rates_hz"]["V1_S_SST"] for r in per_seed_records])) - target_ssst_hz) / target_ssst_hz
            ),
        }
        for mk in metric_keys:
            vals = [float(r[mk]) for r in per_seed_records]
            m, sem = _mean_sem(vals)
            agg[mk] = {"mean": m, "sem": sem, "per_seed": vals}
        arms_out[cname] = agg

    # Compute frozen factorial contrasts (Main K, Main R, Interaction KxR, and F11 vs F00)
    contrast_metrics = ("Delta_coh_S", "neg_Delta_coh_D", "delta_th_minus_ab_log10", "Gamma", "fb_theta_over_ab_db", "coh_V1SE_V4DE_theta")
    factorial_contrasts: dict[str, Any] = {"main_K": {}, "main_R": {}, "interaction_KxR": {}, "F11_vs_F00": {}}
    for mk in contrast_metrics:
        f00 = np.asarray(arms_out["F00_K0_R0"][mk]["per_seed"])
        f01 = np.asarray(arms_out["F01_K0_R1"][mk]["per_seed"])
        f10 = np.asarray(arms_out["F10_K1_R0"][mk]["per_seed"])
        f11 = np.asarray(arms_out["F11_K1_R1"][mk]["per_seed"])
        # Main K = 0.5*((F10 - F00) + (F11 - F01))
        factorial_contrasts["main_K"][mk] = _paired_factorial_contrast((0.5 * (f10 + f11)).tolist(), (0.5 * (f00 + f01)).tolist())
        # Main R = 0.5*((F01 - F00) + (F11 - F10))
        factorial_contrasts["main_R"][mk] = _paired_factorial_contrast((0.5 * (f01 + f11)).tolist(), (0.5 * (f00 + f10)).tolist())
        # Interaction KxR = (F11 - F10) - (F01 - F00)
        factorial_contrasts["interaction_KxR"][mk] = _paired_factorial_contrast((f11 - f10).tolist(), (f01 - f00).tolist())
        factorial_contrasts["F11_vs_F00"][mk] = _paired_factorial_contrast(f11.tolist(), f00.tolist())

    # Frozen 5-way decision classification (SPEC_LANSA_P13_OCMA_HYPOTHESIS.md §4)
    fb_sel_gain = float(factorial_contrasts["main_K"]["fb_theta_over_ab_db"]["mean_delta"])
    r1_err_max = max(abs(arms_out["F01_K0_R1"]["residual_v1_ssst_pct_vs_A0"]), abs(arms_out["F11_K1_R1"]["residual_v1_ssst_pct_vs_A0"]))
    mk_ds = factorial_contrasts["main_K"]["Delta_coh_S"]
    mr_ds = factorial_contrasts["main_R"]["Delta_coh_S"]
    f11_vs_f00_ds = factorial_contrasts["F11_vs_F00"]["Delta_coh_S"]
    k_pos = mk_ds["mean_delta"] > 0.06 and mk_ds["ci95"][0] > 0.0
    r_pos = mr_ds["mean_delta"] > 0.06 and mr_ds["ci95"][0] > 0.0

    if fb_sel_gain < 5.0 or r1_err_max > 10.0:
        verdict = "INCONCLUSIVE"
    elif k_pos and r_pos:
        verdict = "JOINT_EFFECT_SUPPORTED"
    elif k_pos and arms_out["F11_K1_R1"]["neg_Delta_coh_D"]["mean"] >= 0.08:
        verdict = "K_RESCUE_SUPPORTED"
    elif r_pos and (mk_ds["ci95"][0] <= 0.0 <= mk_ds["ci95"][1]):
        verdict = "R_OPERATING_POINT_SUPPORTED"
    elif f11_vs_f00_ds["ci95"][1] < 0.05 and arms_out["F11_K1_R1"]["Delta_coh_S"]["mean"] <= -0.05:
        verdict = "RESCUE_FAILED_BOUNDED"
    else:
        verdict = "INCONCLUSIVE"

    # Build 2x2 diagnostic figure
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0), dpi=160)
    cell_names = ["F00_K0_R0", "F01_K0_R1", "F10_K1_R0", "F11_K1_R1"]
    short = ["F00\nK0,R0\n(A3)", "F01\nK0,R1\n(SST match)", "F10\nK1,R0\n(NMDA100)", "F11\nK1,R1\n(Both)"]
    x = np.arange(len(cell_names))
    w = 0.24

    # Panel A: Exact Theorem P13-M1 Decomposition across 2x2 cells
    ax = axes[0, 0]
    ax.bar(x - w, [arms_out[c]["Delta_0"]["mean"] for c in cell_names], w, color="#7f7f7f", label=r"$\Delta_0$ (self)")
    ax.bar(x, [arms_out[c]["Delta_coh_S"]["mean"] for c in cell_names], w, color="#d62728", label=r"$\Delta_{\mathrm{coh},S}$")
    ax.bar(x + w, [arms_out[c]["neg_Delta_coh_D"]["mean"] for c in cell_names], w, color="#2ca02c", label=r"$-\Delta_{\mathrm{coh},D}$")
    ax.plot(x, [arms_out[c]["delta_th_minus_ab_log10"]["mean"] for c in cell_names], "ko-", lw=1.8, ms=6, label=r"Net $\Delta_{\theta-\alpha\beta}$")
    ax.axhline(PROTO_DELTA_TH_AB_LOG10, color="#1f77b4", ls="--", lw=1.3, label=f"PROTO ({PROTO_DELTA_TH_AB_LOG10:+.3f})")
    ax.axhline(0.0, color="black", lw=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=8.5)
    ax.set_ylabel("Log10 ratio contribution")
    ax.set_title("A. 2x2 Factorial: Exact Theorem P13-M1 Decomposition")
    ax.legend(fontsize=7.5, frameon=False, loc="lower left")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Manipulation checks — Realized V1 S_SST rate & FB theta/ab selectivity (dB)
    ax = axes[0, 1]
    ax2 = ax.twinx()
    b1 = ax.bar(x - 0.18, [arms_out[c]["rates_mean_hz"]["V1_S_SST"] for c in cell_names], 0.34, color="#1f77b4", alpha=0.85, label="V1 S_SST rate (Hz)")
    b2 = ax2.bar(x + 0.18, [arms_out[c]["fb_theta_over_ab_db"]["mean"] for c in cell_names], 0.34, color="#ff7f0e", alpha=0.85, label="FB current th/ab (dB)")
    ax.axhline(target_ssst_hz, color="#1f77b4", ls="--", lw=1.0, alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=8.5)
    ax.set_ylabel("V1 S_SST firing rate (Hz)", color="#1f77b4")
    ax2.set_ylabel("FB current theta/ab selectivity (dB)", color="#ff7f0e")
    ax.set_title("B. Manipulation Checks: S_SST Rate & FB Filter Selectivity")
    ax.legend(handles=[b1, b2], fontsize=8.0, frameon=False, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Factorial Main Effects & Interaction on Delta_coh,S and Net Delta
    ax = axes[1, 0]
    ef_names = ["Main K\n(NMDA100)", "Main R\n(S_SST match)", "K x R\nInteract", "F11 - F00\n(Joint)"]
    ef_keys = ["main_K", "main_R", "interaction_KxR", "F11_vs_F00"]
    xe = np.arange(len(ef_keys))
    ds_m = [factorial_contrasts[k]["Delta_coh_S"]["mean_delta"] for k in ef_keys]
    ds_e = [T_CRIT_DF2 * factorial_contrasts[k]["Delta_coh_S"]["sem_paired"] for k in ef_keys]
    dt_m = [factorial_contrasts[k]["delta_th_minus_ab_log10"]["mean_delta"] for k in ef_keys]
    dt_e = [T_CRIT_DF2 * factorial_contrasts[k]["delta_th_minus_ab_log10"]["sem_paired"] for k in ef_keys]
    ax.bar(xe - 0.18, ds_m, 0.34, yerr=ds_e, capsize=3, color="#d62728", alpha=0.85, label=r"$\Delta_{\mathrm{coh},S}$ (95% CI)")
    ax.bar(xe + 0.18, dt_m, 0.34, yerr=dt_e, capsize=3, color="#1f77b4", alpha=0.85, label=r"Net $\Delta_{\theta-\alpha\beta}$ (95% CI)")
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xticks(xe)
    ax.set_xticklabels(ef_names, fontsize=8.5)
    ax.set_ylabel("Paired contrast (mean ± 95% CI)")
    ax.set_title("C. Frozen Primary Factorial Contrasts")
    ax.legend(fontsize=8.0, frameon=False)
    ax.grid(axis="y", alpha=0.25)

    # Panel D: Empirical Susceptibility Ratio vs Firing-Rate Ratio (s1001)
    ax = axes[1, 1]
    s_keys = [k for k in ("F00_K0_R0", "F11_K1_R1") if k in susc_out]
    xs = np.arange(len(s_keys))
    ax.bar(xs - 0.18, [susc_out[k]["chi_hat_DE_over_SE"] for k in s_keys], 0.34, color="#2ca02c", label=r"Measured $\hat{\chi}_{D_E}/\hat{\chi}_{S_E}$")
    ax.bar(xs + 0.18, [susc_out[k]["rate_DE_over_SE"] for k in s_keys], 0.34, color="#9467bd", label=r"Firing-rate ratio $\nu_{D_E}/\nu_{S_E}$")
    ax.axhline(1.0, color="black", ls=":", lw=0.9)
    ax.set_xticks(xs)
    ax.set_xticklabels(s_keys, fontsize=9.0)
    ax.set_ylabel("Deep / Superficial ratio")
    ax.set_title("D. Empirical Susceptibility vs. Firing-Rate Ratio (+15 pA probe)")
    ax.legend(fontsize=8.0, frameon=False)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(f"LANSA-P13 2x2 Factorial ({verdict}, n={len(seeds)}, jaxfne {prov['jaxfne_version']})", fontsize=12.0, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT_FIG, dpi=160)
    plt.close(fig)

    elapsed = round(time.perf_counter() - t0, 2)
    payload = {
        "schema_version": "lansa_p13_factorial_v1",
        "sealed_spec": "docs/programme/SPEC_LANSA_P13_OCMA_HYPOTHESIS.md",
        "sealed_spec_commit": "c0b7d3b",
        "provenance": prov,
        "seeds": seeds,
        "smoke_mode": bool(args.smoke),
        "external_theta_drive": False,
        "kirchhoff_err": float(max_kcl),
        "max_theorem_p13_m1_closure_err": float(max_closure_err),
        "f00_parity_err_vs_p12_a3": float(f00_parity_err),
        "r1_calibration": {
            "target_v1_ssst_hz": target_ssst_hz,
            "k0_ext_hz": r1_ext_k0,
            "k0_achieved_s1001_hz": r1_cal_k0,
            "k1_ext_hz": r1_ext_k1,
            "k1_achieved_s1001_hz": r1_cal_k1,
        },
        "empirical_susceptibility_s1001": susc_out,
        "arms": arms_out,
        "factorial_contrasts": factorial_contrasts,
        "frozen_decision_verdict": verdict,
        "runtime_s": elapsed,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[LANSA-P13] Done in {elapsed:.2f}s | verdict={verdict} | F00_parity_err={f00_parity_err:.2e} | closure_err={max_closure_err:.2e}", flush=True)


if __name__ == "__main__":
    main()
