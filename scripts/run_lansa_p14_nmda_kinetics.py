#!/usr/bin/env python3
"""LANSA-P14: Confirmatory n=8 Interareal NMDA Kinetics & AMPA-Suppression Study.

Specification: docs/programme/SPEC_LANSA_P14_NMDA_KINETICS.md (sealed on dev).
Memory-safe architecture:
  - Runs each seed in an isolated child process (--seed <S>) that writes a compact
    checkpoint JSON to ~/.cache/claude-tmp/jomission_p14/seed_<S>.json and exits so
    the OS reclaims 100% of JAX/XLA/numpy memory between seeds.
  - Checks system available RAM (>= 25 GiB) before launching each child process.
  - Clears _JIT_SCAN_P1_CACHE, jax.clear_caches(), and gc.collect() between arms.

Arms (all charge-conserving: exact Q = w * tau = 6.0 nS*ms on V4_D_E -> V1_S_SST):
  - K0_AMPA50_NMDA50: 50% AMPA (2ms, 1.50nS) + 50% NMDA (50ms, 0.06nS) [exact P13 F00]
  - K1_NMDA50:        100% NMDA (50ms, 0.12nS)                         [pure AMPA removal]
  - K2_NMDA100:       100% NMDA (100ms, 0.06nS)                        [exact P13 F10]
  - K3_NMDA150:       100% NMDA (150ms, 0.04nS)                        [saturation control]

Outputs:
  - results/lansa_divergence/lansa_p14_nmda_kinetics_v1.json
  - results/lansa_divergence/fig_lansa_p14_nmda_kinetics.png
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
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

OUT_JSON = ROOT / "results" / "lansa_divergence" / "lansa_p14_nmda_kinetics_v1.json"
OUT_FIG = ROOT / "results" / "lansa_divergence" / "fig_lansa_p14_nmda_kinetics.png"
P13_JSON = ROOT / "results" / "lansa_divergence" / "lansa_p13_factorial_v1.json"
CKPT_DIR = pathlib.Path("/home/hamm/.cache/claude-tmp/jomission_p14")

SEEDS_N8 = [1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008]
T_CRIT_DF7 = 2.364624251  # t_{0.975, df=7}
T_CRIT_DF2 = 4.302652730
MIN_AVAIL_GIB = 25.0

ARM_CONFIGS: dict[str, dict[str, Any]] = {
    "K0_AMPA50_NMDA50": {"ampa_w": 1.50, "ampa_tau": 2.0, "nmda_w": 0.06, "nmda_tau": 50.0, "charge_nS_ms": 6.0},
    "K1_NMDA50":        {"ampa_w": 0.00, "ampa_tau": 2.0, "nmda_w": 0.12, "nmda_tau": 50.0, "charge_nS_ms": 6.0},
    "K2_NMDA100":       {"ampa_w": 0.00, "ampa_tau": 2.0, "nmda_w": 0.06, "nmda_tau": 100.0, "charge_nS_ms": 6.0},
    "K3_NMDA150":       {"ampa_w": 0.00, "ampa_tau": 2.0, "nmda_w": 0.04, "nmda_tau": 150.0, "charge_nS_ms": 6.0},
}
ARMS = list(ARM_CONFIGS.keys())


def _avail_ram_gib() -> float:
    with open("/proc/meminfo", "r", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("MemAvailable:"):
                kb = float(line.split()[1])
                return kb / (1024.0 * 1024.0)
    return 0.0


def _peak_rss_mib() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def analytical_kernel_selectivity_db(arm: str) -> float:
    """Analytical band-averaged |H(theta)|^2 / |H(alpha/beta)|^2 in dB (4-8 Hz vs 10-30 Hz)."""
    cfg = ARM_CONFIGS[arm]
    f_th = np.linspace(4.0, 8.0, 41)
    f_ab = np.linspace(10.0, 30.0, 201)

    def _h2(f_hz: np.ndarray) -> np.ndarray:
        w_rad = 2.0 * math.pi * f_hz
        ta = cfg["ampa_tau"] * 1e-3
        tn = cfg["nmda_tau"] * 1e-3
        # Charge-weighted transfer H(w) = (w_a * ta)/(1 + i w ta) + (w_n * tn)/(1 + i w tn)
        ha = (cfg["ampa_w"] * cfg["ampa_tau"]) / (1.0 + 1j * w_rad * ta)
        hn = (cfg["nmda_w"] * cfg["nmda_tau"]) / (1.0 + 1j * w_rad * tn)
        h = ha + hn
        return (h.real ** 2 + h.imag ** 2)

    return float(10.0 * math.log10(np.mean(_h2(f_th)) / np.mean(_h2(f_ab))))


def build_p14_two_area_spec(arm: str, seed: int) -> tuple[dict[str, Any], dict[str, Any], np.ndarray, np.ndarray, np.ndarray, float]:
    """Build 2-area (V1 + V4, D_rt = 30 ms) spec with exact P13 parity on K0 and K2."""
    from run_lansa_p6_exact_spatial_and_ablation import build_p6_spec
    from run_lansa_p12_interareal_theta import P_FB, P_FF, Q_FF_AMPA_NS, _concat_adex_params, _sample_interareal_edges

    cfg = ARM_CONFIGS[arm]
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
    rec_tau[7] = float(cfg["nmda_tau"])
    if cfg["ampa_w"] > 0.0:
        pre_list.extend([pre_fb, pre_fb])
        post_list.extend([post_fb, post_fb])
        w_list.extend([
            np.full(pre_fb.size, float(cfg["ampa_w"]), dtype=np.float32),
            np.full(pre_fb.size, float(cfg["nmda_w"]), dtype=np.float32),
        ])
        rec_list.extend([
            np.zeros(pre_fb.size, dtype=np.int32),
            np.full(pre_fb.size, 7, dtype=np.int32),
        ])
        del_list.extend([del_fb, del_fb])
    else:
        pre_list.append(pre_fb)
        post_list.append(post_fb)
        w_list.append(np.full(pre_fb.size, float(cfg["nmda_w"]), dtype=np.float32))
        rec_list.append(np.full(pre_fb.size, 7, dtype=np.int32))
        del_list.append(del_fb)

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


def _compute_fb_psd_for_arm(r_v4_de_1ms: np.ndarray, arm: str, fb_in_deg: float) -> dict[str, float]:
    """Compute realized feedback current PSD theta/ab selectivity (matching P13 convention)."""
    from scipy.signal import lfilter
    from scipy.signal.windows import dpss

    cfg = ARM_CONFIGS[arm]
    r_ms = np.asarray(r_v4_de_1ms, dtype=np.float64) * 1e-3  # spikes / ms / neuron
    lam_1ms = fb_in_deg * r_ms
    # Driving force (E_exc - V_rest) = (0 - (-65)) = 65 mV -> pA = nS * mV
    df_mv = 65.0
    i_tot = np.zeros_like(lam_1ms)
    if cfg["ampa_w"] > 0.0:
        a_a = math.exp(-1.0 / float(cfg["ampa_tau"]))
        g_a = lfilter([float(cfg["ampa_w"])], [1.0, -a_a], lam_1ms)
        i_tot += g_a * df_mv
    a_n = math.exp(-1.0 / float(cfg["nmda_tau"]))
    g_n = lfilter([float(cfg["nmda_w"])], [1.0, -a_n], lam_1ms)
    i_tot += g_n * df_mv

    tapers = dpss(1000, 2.0, Kmax=3)
    f_w = np.fft.rfftfreq(1000, d=1e-3)
    m_th = (f_w >= 4.0) & (f_w <= 8.0)
    m_ab = (f_w >= 10.0) & (f_w <= 30.0)
    psd = np.zeros(f_w.size, dtype=np.float64)
    n_win = i_tot.size // 1000
    for wi in range(n_win):
        seg = i_tot[wi * 1000 : (wi + 1) * 1000]
        seg = seg - seg.mean()
        for ki in range(tapers.shape[0]):
            sp_f = np.fft.rfft(tapers[ki] * seg)
            psd += sp_f.real ** 2 + sp_f.imag ** 2
    psd /= float(max(n_win * tapers.shape[0], 1))
    p_th = float(np.mean(psd[m_th]))
    p_ab = float(np.mean(psd[m_ab]))
    return {
        "fb_dc_mean_pA": float(np.mean(i_tot)),
        "fb_psd_theta": p_th,
        "fb_psd_ab": p_ab,
        "fb_theta_over_ab_db": float(10.0 * math.log10(max(p_th, 1e-30) / max(p_ab, 1e-30))),
    }


def run_calibrate_ext(allow_cpu: bool = False) -> None:
    import jax
    from run_lansa_p1_unified_circuit_and_ephaptic import _JIT_SCAN_P1_CACHE
    from run_lansa_p5_full_programme import calibrate_rate_matched_drive
    from run_lansa_p6_exact_spatial_and_ablation import build_p6_spec
    from run_lansa_p12_interareal_theta import _verify_runtime_provenance

    prov = _verify_runtime_provenance(allow_cpu=allow_cpu)
    sp_cal, _, _, _ = build_p6_spec(sigma_xy_mm=0.20, intralaminar_pv=True, delay_mode="3d", seed=SEEDS_N8[0])
    ext_1a = calibrate_rate_matched_drive(sp_cal, n_iters=6)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    (CKPT_DIR / "ext_1a.json").write_text(json.dumps({"provenance": prov, "ext_1a": ext_1a}, indent=2) + "\n")
    _JIT_SCAN_P1_CACHE.clear()
    jax.clear_caches()
    gc.collect()
    print(f"[LANSA-P14] Calibrated ext_1a on s{SEEDS_N8[0]} | peak_rss={_peak_rss_mib():.0f} MiB", flush=True)


def run_single_seed(seed: int, allow_cpu: bool = False) -> None:
    import jax
    from run_lansa_p1_unified_circuit_and_ephaptic import _JIT_SCAN_P1_CACHE
    from run_lansa_p11_superficial_theta import _build_p11_lsa_kernels_proto
    from run_lansa_p12_interareal_theta import DT_MS, _compute_interareal_coherence, _compute_v1_lfp_full, _verify_runtime_provenance
    from run_lansa_p13_factorial import _run_sim_2a
    from run_lansa_realizability_audit_and_spiking_transfer import FREQS

    t0 = time.time()
    prov = _verify_runtime_provenance(allow_cpu=allow_cpu)
    ext_payload = json.loads((CKPT_DIR / "ext_1a.json").read_text())
    ext_1a = ext_payload["ext_1a"]

    freqs_full = np.fft.rfftfreq(1000, d=1e-3)
    idx_f_proto = np.array([int(np.argmin(np.abs(freqs_full - f))) for f in FREQS], dtype=np.int32)
    bin_steps = int(round(1.0 / DT_MS))

    # Build V1 LSA kernel ONCE per seed (shared across all 4 arms!)
    sp_2a_0, sp_v1_0, x1, y1, z1, _ = build_p14_two_area_spec(ARMS[0], seed)
    e_v1_idx, K_lsa_v1, kcl = _build_p11_lsa_kernels_proto(x1, y1, z1, sp_v1_0, rho_excl_mm=0.030)
    del sp_2a_0, sp_v1_0

    arms_seed: dict[str, Any] = {}
    max_closure_err = 0.0
    for arm in ARMS:
        sp_2a, _, _, _, _, fb_in_deg = build_p14_two_area_spec(arm, seed)
        i5_v1, sp_eval, rates = _run_sim_2a(sp_2a, ext_1a, e_v1_idx, seed, v1_ssst_ext_hz=None)
        n_ms = sp_eval.shape[0] // bin_steps
        v1_se_sl = sp_2a["pop_slices"]["V1_S_E"]
        v4_de_sl = sp_2a["pop_slices"]["V4_D_E"]
        r_v1_se = sp_eval[: n_ms * bin_steps, v1_se_sl].reshape(n_ms, bin_steps, -1).sum(axis=(1, 2)) / ((v1_se_sl.stop - v1_se_sl.start) * 1e-3)
        r_v4_de = sp_eval[: n_ms * bin_steps, v4_de_sl].reshape(n_ms, bin_steps, -1).sum(axis=(1, 2)) / ((v4_de_sl.stop - v4_de_sl.start) * 1e-3)
        coh = _compute_interareal_coherence(r_v1_se, r_v4_de)
        fb = _compute_fb_psd_for_arm(r_v4_de, arm, fb_in_deg)
        lfp = _compute_v1_lfp_full(i5_v1, K_lsa_v1, idx_f_proto)

        # Theorem P13-M1 exact decomposition
        s_th, s_ab = float(lfp["sup_theta_raw"]), float(lfp["sup_ab_raw"])
        d_th, d_ab = float(lfp["deep_theta_raw"]), float(lfp["deep_ab_raw"])
        s_th0, s_ab0 = float(lfp["sup_theta_self"]), float(lfp["sup_ab_self"])
        d_th0, d_ab0 = float(lfp["deep_theta_self"]), float(lfp["deep_ab_self"])
        m_s_th, m_s_ab = s_th / s_th0, s_ab / s_ab0
        m_d_th, m_d_ab = d_th / d_th0, d_ab / d_ab0
        d0 = math.log10((s_th0 / d_th0) / (s_ab0 / d_ab0))
        d_coh_s = math.log10(m_s_th / m_s_ab)
        neg_d_coh_d = -math.log10(m_d_th / m_d_ab)
        delta_net = float(lfp["delta_th_minus_ab_log10"])
        cerr = abs(delta_net - (d0 + d_coh_s + neg_d_coh_d))
        max_closure_err = max(max_closure_err, cerr)
        gamma_val = (m_s_th / m_d_th) / (m_s_ab / m_d_ab)

        rec = {
            "seed": seed,
            "arm": arm,
            "rates_hz": rates,
            "Delta_0": d0,
            "Delta_coh_S": d_coh_s,
            "neg_Delta_coh_D": neg_d_coh_d,
            "delta_th_minus_ab_log10": delta_net,
            "Gamma": gamma_val,
            "closure_err": cerr,
            "r_th": float(lfp["r_th"]),
            "r_ab": float(lfp["r_ab"]),
            "r_gm40": float(lfp["r_gm40"]),
            "ssim_100": float(lfp["ssim_100"]),
            "coh_V1SE_V4DE_theta": float(coh["coh_V1SE_V4DE_theta"]),
            "coh_V1SE_V4DE_ab": float(coh["coh_V1SE_V4DE_ab"]),
            **fb,
        }
        arms_seed[arm] = rec
        print(
            f"  [s{seed} {arm}] Delta={delta_net:+.4f} (D0={d0:+.4f}, DS={d_coh_s:+.4f}, -DD={neg_d_coh_d:+.4f}) "
            f"| FB={fb['fb_theta_over_ab_db']:+.2f}dB | S_E={rates['V1_S_E']:.2f} S_SST={rates['V1_S_SST']:.2f} | rss={_peak_rss_mib():.0f}MiB",
            flush=True,
        )
        # Immediately release per-arm arrays and JIT caches
        del sp_2a, i5_v1, sp_eval, r_v1_se, r_v4_de, lfp
        _JIT_SCAN_P1_CACHE.clear()
        jax.clear_caches()
        gc.collect()

    out = {
        "seed": seed,
        "provenance": prov,
        "kirchhoff_err": float(kcl),
        "max_closure_err": float(max_closure_err),
        "peak_rss_mib": round(_peak_rss_mib(), 1),
        "runtime_s": round(time.time() - t0, 2),
        "arms": arms_seed,
    }
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    (CKPT_DIR / f"seed_{seed}.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"[LANSA-P14] Seed {seed} saved in {out['runtime_s']:.1f}s | peak_rss={out['peak_rss_mib']:.0f} MiB | closure_err={max_closure_err:.2e}", flush=True)


def _paired_contrast(vals_a: list[float], vals_b: list[float]) -> dict[str, float]:
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    d = a - b
    n = int(d.size)
    mean_d = float(np.mean(d))
    if n < 2:
        return {"mean_diff": mean_d, "sem": 0.0, "ci95_lo": mean_d, "ci95_hi": mean_d, "cohens_dz": 0.0, "n": n}
    sd = float(np.std(d, ddof=1))
    sem = sd / math.sqrt(n)
    t_crit = T_CRIT_DF7 if n == 8 else (T_CRIT_DF2 if n == 3 else 1.96)
    return {
        "mean_diff": mean_d,
        "sem": sem,
        "ci95_lo": mean_d - t_crit * sem,
        "ci95_hi": mean_d + t_crit * sem,
        "cohens_dz": float(mean_d / sd) if sd > 1e-12 else 0.0,
        "n": n,
    }


def _plot_p14(summary: dict[str, Any], contrasts: dict[str, Any], n_seeds: int, verdict: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.5), dpi=180)
    short = ["K0\n50/50\nAMPA+NMDA", "K1\n100%\nNMDA 50ms", "K2\n100%\nNMDA 100ms", "K3\n100%\nNMDA 150ms"]
    x = np.arange(len(ARMS))

    # Panel A: Theorem P13-M1 decomposition across kinetics
    ax = axes[0]
    d0 = [summary[a]["Delta_0"]["mean"] for a in ARMS]
    ds = [summary[a]["Delta_coh_S"]["mean"] for a in ARMS]
    nd = [summary[a]["neg_Delta_coh_D"]["mean"] for a in ARMS]
    dn = [summary[a]["delta_th_minus_ab_log10"]["mean"] for a in ARMS]
    dn_s = [summary[a]["delta_th_minus_ab_log10"]["sem"] for a in ARMS]
    ax.bar(x - 0.25, d0, 0.22, color="#888888", label=r"$\Delta_0$ (self)")
    ax.bar(x, ds, 0.22, color="#d62728", label=r"$\Delta_{\mathrm{coh},S}$")
    ax.bar(x + 0.25, nd, 0.22, color="#2ca02c", label=r"$-\Delta_{\mathrm{coh},D}$")
    ax.errorbar(x, dn, yerr=dn_s, fmt="ko-", linewidth=1.8, markersize=5.5, capsize=3, label=r"Net $\Delta_{\theta-\alpha\beta}$")
    ax.axhline(0.1018, color="#1f77b4", linestyle="--", linewidth=1.1, label="PROTO (+0.102)")
    ax.axhline(0.0, color="k", linewidth=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=8.5)
    ax.set_ylabel("Log10 ratio contribution")
    ax.set_title(f"A. Theorem P13-M1 Decomposition (n={n_seeds})")
    ax.legend(fontsize=7.5, frameon=False, loc="lower right")

    # Panel B: Analytical vs realized FB selectivity (dB) and r_gm40
    ax = axes[1]
    an_db = [analytical_kernel_selectivity_db(a) for a in ARMS]
    rl_db = [summary[a]["fb_theta_over_ab_db"]["mean"] for a in ARMS]
    rl_s = [summary[a]["fb_theta_over_ab_db"]["sem"] for a in ARMS]
    ax.plot(x, an_db, "s--", color="#ff7f0e", linewidth=1.5, markersize=6, label="Analytical |H(θ)/H(αβ)|² (dB)")
    ax.errorbar(x, rl_db, yerr=rl_s, fmt="o-", color="#1f77b4", linewidth=1.8, markersize=6, capsize=3, label="Realized FB PSD θ/αβ (dB)")
    ax.axhline(0.0, color="k", linewidth=0.7, linestyle=":")
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=8.5)
    ax.set_ylabel("Feedback selectivity (dB)")
    ax.set_title("B. Analytical vs. Realized FB Filtering")
    ax.legend(fontsize=8, frameon=False)

    # Panel C: Paired contrasts C1..C4 (95% t-CI)
    ax = axes[2]
    c_keys = ["C1_K2_minus_K0", "C2_K1_minus_K0", "C3_K2_minus_K1", "C4_K3_minus_K2"]
    c_lbls = ["C1: NMDA100 - K0", "C2: NMDA50 - K0", "C3: 100 - 50ms", "C4: 150 - 100ms"]
    y = np.arange(len(c_keys))
    for offset, mk, col, lbl in ((-0.14, "delta_th_minus_ab_log10", "#1f77b4", r"Net $\Delta_{\theta-\alpha\beta}$"),
                                (+0.14, "Delta_coh_S", "#d62728", r"$\Delta_{\mathrm{coh},S}$")):
        ms = [contrasts[k][mk]["mean_diff"] for k in c_keys]
        lo = [contrasts[k][mk]["mean_diff"] - contrasts[k][mk]["ci95_lo"] for k in c_keys]
        hi = [contrasts[k][mk]["ci95_hi"] - contrasts[k][mk]["mean_diff"] for k in c_keys]
        ax.errorbar(ms, y + offset, xerr=[lo, hi], fmt="o", color=col, ecolor=col, elinewidth=1.8, capsize=3.5, label=lbl)
    ax.axvline(0.0, color="k", linewidth=0.8, linestyle="--")
    ax.set_yticks(y)
    ax.set_yticklabels(c_lbls, fontsize=8.5)
    ax.set_xlabel("Paired difference (95% t-CI)")
    ax.set_title("C. Pre-Specified Kinetics Contrasts")
    ax.legend(fontsize=8, frameon=False)

    fig.suptitle(f"LANSA-P14 Interareal NMDA Kinetics ({verdict}, n={n_seeds}, jaxfne 0.5.17)", fontweight="bold")
    fig.tight_layout()
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG)
    plt.close(fig)


def aggregate_seeds(seeds: list[int], total_runtime_s: float) -> dict[str, Any]:
    seed_data = [json.loads((CKPT_DIR / f"seed_{s}.json").read_text()) for s in seeds]
    prov = seed_data[0]["provenance"]
    max_kcl = max(float(d["kirchhoff_err"]) for d in seed_data)
    max_cerr = max(float(d["max_closure_err"]) for d in seed_data)
    max_rss_mib = max(float(d["peak_rss_mib"]) for d in seed_data)

    # Parity check against P13 on s1001..s1003
    p13_parity_err = 0.0
    if P13_JSON.exists():
        p13 = json.loads(P13_JSON.read_text())
        for si, s in enumerate([1001, 1002, 1003]):
            if s in seeds:
                d_s = seed_data[seeds.index(s)]
                p13_f00 = float(p13["arms"]["F00_K0_R0"]["delta_th_minus_ab_log10"]["per_seed"][si])
                p13_f10 = float(p13["arms"]["F10_K1_R0"]["delta_th_minus_ab_log10"]["per_seed"][si])
                p13_parity_err = max(
                    p13_parity_err,
                    abs(float(d_s["arms"]["K0_AMPA50_NMDA50"]["delta_th_minus_ab_log10"]) - p13_f00),
                    abs(float(d_s["arms"]["K2_NMDA100"]["delta_th_minus_ab_log10"]) - p13_f10),
                )

    metrics = [
        "Delta_0", "Delta_coh_S", "neg_Delta_coh_D", "delta_th_minus_ab_log10",
        "Gamma", "r_th", "r_ab", "r_gm40", "ssim_100",
        "coh_V1SE_V4DE_theta", "coh_V1SE_V4DE_ab", "fb_dc_mean_pA", "fb_theta_over_ab_db",
    ]
    summary: dict[str, Any] = {}
    for arm in ARMS:
        summary[arm] = {"analytical_selectivity_db": analytical_kernel_selectivity_db(arm)}
        for mk in metrics:
            vals = np.array([float(d["arms"][arm][mk]) for d in seed_data], dtype=np.float64)
            summary[arm][mk] = {
                "mean": float(np.mean(vals)),
                "sem": float(np.std(vals, ddof=1) / math.sqrt(vals.size)) if vals.size > 1 else 0.0,
                "per_seed": [float(v) for v in vals],
            }
        # Also store mean V1_S_E and V1_S_SST rates
        summary[arm]["V1_S_E_hz"] = float(np.mean([d["arms"][arm]["rates_hz"]["V1_S_E"] for d in seed_data]))
        summary[arm]["V1_S_SST_hz"] = float(np.mean([d["arms"][arm]["rates_hz"]["V1_S_SST"] for d in seed_data]))

    contrast_pairs = {
        "C1_K2_minus_K0": ("K2_NMDA100", "K0_AMPA50_NMDA50"),
        "C2_K1_minus_K0": ("K1_NMDA50", "K0_AMPA50_NMDA50"),
        "C3_K2_minus_K1": ("K2_NMDA100", "K1_NMDA50"),
        "C4_K3_minus_K2": ("K3_NMDA150", "K2_NMDA100"),
    }
    contrasts: dict[str, Any] = {}
    for cname, (a, b) in contrast_pairs.items():
        contrasts[cname] = {
            mk: _paired_contrast(summary[a][mk]["per_seed"], summary[b][mk]["per_seed"])
            for mk in ("delta_th_minus_ab_log10", "Delta_coh_S", "neg_Delta_coh_D", "Gamma", "fb_theta_over_ab_db", "r_gm40", "ssim_100")
        }

    c1_net = contrasts["C1_K2_minus_K0"]["delta_th_minus_ab_log10"]["ci95_lo"] > 0.0
    c1_ds = contrasts["C1_K2_minus_K0"]["Delta_coh_S"]["ci95_lo"] > 0.0
    c2_net = contrasts["C2_K1_minus_K0"]["delta_th_minus_ab_log10"]["ci95_lo"] > 0.0
    c3_net = contrasts["C3_K2_minus_K1"]["delta_th_minus_ab_log10"]["ci95_lo"] > 0.0
    if c1_net and c1_ds and c2_net:
        verdict = "CONFIRMED_AMPA_REMOVAL"
    elif c1_net and c1_ds and c3_net:
        verdict = "CONFIRMED_SLOW_NMDA_SPECIFIC"
    elif c1_net:
        verdict = "PARTIAL_NMDA_RESCUE"
    else:
        verdict = "NULL_OR_INCONCLUSIVE"

    payload = {
        "schema_version": "lansa_p14_nmda_kinetics_v1",
        "sealed_spec": "docs/programme/SPEC_LANSA_P14_NMDA_KINETICS.md",
        "provenance": prov,
        "seeds": seeds,
        "external_theta_drive": False,
        "p13_parity_max_abs_err": float(p13_parity_err),
        "max_theorem_p13_m1_closure_err": float(max_cerr),
        "kirchhoff_err": float(max_kcl),
        "max_seed_peak_rss_mib": float(max_rss_mib),
        "frozen_decision_verdict": verdict,
        "summary": summary,
        "contrasts": contrasts,
        "runtime_s": round(total_runtime_s, 2),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n")
    _plot_p14(summary, contrasts, len(seeds), verdict)
    print(
        f"[LANSA-P14] Aggregated n={len(seeds)} | verdict={verdict} | p13_parity={p13_parity_err:.2e} "
        f"| closure={max_cerr:.2e} | max_peak_rss={max_rss_mib:.0f} MiB",
        flush=True,
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibrate-ext", action="store_true")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--aggregate", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Run 1-seed isolated smoke (s1001)")
    parser.add_argument("--allow-cpu", action="store_true")
    args = parser.parse_args()

    if args.calibrate_ext:
        run_calibrate_ext(allow_cpu=args.allow_cpu)
        return
    if args.seed is not None:
        run_single_seed(args.seed, allow_cpu=args.allow_cpu)
        return

    seeds = [SEEDS_N8[0]] if args.smoke else list(SEEDS_N8)
    if args.aggregate:
        aggregate_seeds(seeds, total_runtime_s=0.0)
        return

    t0 = time.time()
    env = os.environ.copy()
    env["JAX_DEFAULT_MATMUL_PRECISION"] = "highest"
    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    env["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.50"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["MALLOC_TRIM_THRESHOLD_"] = "65536"

    if not (CKPT_DIR / "ext_1a.json").exists():
        avail = _avail_ram_gib()
        if avail < MIN_AVAIL_GIB:
            raise RuntimeError(f"Aborted before calibration: MemAvailable={avail:.1f} GiB < {MIN_AVAIL_GIB} GiB")
        cmd = [sys.executable, str(pathlib.Path(__file__).resolve()), "--calibrate-ext"]
        if args.allow_cpu:
            cmd.append("--allow-cpu")
        subprocess.run(cmd, env=env, check=True)

    for s in seeds:
        ckpt = CKPT_DIR / f"seed_{s}.json"
        if ckpt.exists():
            print(f"[LANSA-P14] Reusing cached checkpoint {ckpt.name}", flush=True)
            continue
        avail = _avail_ram_gib()
        print(f"[LANSA-P14] Launching isolated subprocess for seed {s} | MemAvailable={avail:.1f} GiB", flush=True)
        if avail < MIN_AVAIL_GIB:
            raise RuntimeError(f"Aborted before seed {s}: MemAvailable={avail:.1f} GiB < {MIN_AVAIL_GIB} GiB")
        queue_wrapper = "/home/hamm/.cache/claude-tmp/gpu_queue_run.py"
        cmd = [sys.executable, queue_wrapper, "--", sys.executable, str(pathlib.Path(__file__).resolve()), "--seed", str(s)]
        if args.allow_cpu:
            cmd.append("--allow-cpu")
        subprocess.run(cmd, env=env, check=True)

    aggregate_seeds(seeds, total_runtime_s=time.time() - t0)


if __name__ == "__main__":
    main()
