#!/usr/bin/env python3
"""LANSA-P16: Intrinsic Superficial Ih/HCN Subthreshold Theta Resonance & Current-Channel Attribution (n=5).

Specification: docs/programme/SPEC_LANSA_P16_IH_RESONANCE.md (sealed on origin/dev @ 163e69f).
Memory-safe architecture:
  - Runs each seed in an isolated child process (--seed <S>) routed strictly through
    /home/hamm/.cache/claude-tmp/gpu_queue_run.py (~/.claude/suite.lock + MemAvailable >= 60 GiB
    + systemd-run --user --scope 12 GiB cgroup).
  - Writes compact checkpoint JSON to ~/.cache/claude-tmp/jomission_p16/seed_<S>.json and exits
    so the OS reclaims 100% of JAX/XLA/numpy memory between seeds.
  - Clears _JIT_SCAN_P1_CACHE, jax.clear_caches(), and gc.collect() between arms.

Arms (single 5,000-neuron macaque V1 column, O1_LSA_excl0.030, homeostatically rate-matched):
  - R0_Baseline:        S_E (gL=10, a=4, tauw=500),  S_SST->S_E 1.0x  (Rin=71.4 MOhm, f_pk=1.55 Hz, Q=1.37)
  - R1_Sup_Ih_Theta:    S_E (gL=10, a=12, tauw=80),  S_SST->S_E 1.0x  (Rin=45.5 MOhm, f_pk=5.43 Hz, Q=1.87)
  - R2_Sup_LeakControl: S_E (gL=22, a=0, tauw=500),  S_SST->S_E 1.0x  (Rin=45.5 MOhm, f_pk=0.50 Hz, Q=1.00)
  - R3_Sup_Ih_Plus_SST: S_E (gL=10, a=12, tauw=80),  S_SST->S_E 1.5x  (Rin=45.5 MOhm, f_pk=5.43 Hz, Q=1.87)

Outputs:
  - results/lansa_divergence/lansa_p16_ih_resonance_v1.json
  - results/lansa_divergence/fig_lansa_p16_ih_resonance.png
"""
from __future__ import annotations

import argparse
import copy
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

OUT_JSON = ROOT / "results" / "lansa_divergence" / "lansa_p16_ih_resonance_v1.json"
OUT_FIG = ROOT / "results" / "lansa_divergence" / "fig_lansa_p16_ih_resonance.png"
CKPT_DIR = pathlib.Path("/home/hamm/.cache/claude-tmp/jomission_p16")
GPU_QUEUE_WRAPPER = pathlib.Path("/home/hamm/.cache/claude-tmp/gpu_queue_run.py")

SEEDS_N5 = [1001, 1002, 1003, 1004, 1005]
T_CRIT_DF4 = 2.776445105  # t_{0.975, df=4}
T_CRIT_DF2 = 4.302652730

ARM_CONFIGS: dict[str, dict[str, float]] = {
    "R0_Baseline":        {"gL_nS": 10.0, "a_nS": 4.0,  "tauw_ms": 500.0, "sst_scale": 1.0},
    "R1_Sup_Ih_Theta":    {"gL_nS": 10.0, "a_nS": 12.0, "tauw_ms": 80.0,  "sst_scale": 1.0},
    "R2_Sup_LeakControl": {"gL_nS": 22.0, "a_nS": 0.0,  "tauw_ms": 500.0, "sst_scale": 1.0},
    "R3_Sup_Ih_Plus_SST": {"gL_nS": 10.0, "a_nS": 12.0, "tauw_ms": 80.0,  "sst_scale": 1.5},
}
ARMS = list(ARM_CONFIGS.keys())
COMP_NAMES = ("AMPA_local", "AMPA_S2D", "PV", "SST_VIP", "cross_component")


def _peak_rss_mib() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def adex_impedance_summary(gL_nS: float, a_nS: float, tauw_ms: float, C_pF: float = 200.0) -> dict[str, float]:
    """Exact linearized AdEx subthreshold impedance Z(omega) summary."""
    freqs = np.linspace(0.5, 60.0, 596)
    w = 2.0 * math.pi * freqs
    C = C_pF * 1e-12
    gL = gL_nS * 1e-9
    a = a_nS * 1e-9
    tw = tauw_ms * 1e-3
    num = 1.0 + 1j * w * tw
    den = (gL + a - C * tw * (w ** 2)) + 1j * w * (C + gL * tw)
    Z_mag = np.abs(num / den)  # Ohms
    z_dc = 1.0 / (gL + a)
    pk_idx = int(np.argmax(Z_mag))
    m_th = (freqs >= 4.0) & (freqs <= 8.0)
    m_ab = (freqs >= 10.0) & (freqs <= 30.0)
    th_ab_db = float(10.0 * math.log10(np.mean(Z_mag[m_th] ** 2) / np.mean(Z_mag[m_ab] ** 2)))
    return {
        "r_in_MOhm": float(z_dc * 1e-6),
        "f_peak_Hz": float(freqs[pk_idx]),
        "q_resonance": float(Z_mag[pk_idx] / z_dc),
        "theta_over_ab_db": th_ab_db,
    }


def build_p16_arm_spec(sp_base: dict[str, Any], arm: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Apply P16 S_E AdEx impedance and optional S_SST->S_E scaling to sp_base."""
    if arm not in ARM_CONFIGS:
        raise ValueError(f"Unknown LANSA-P16 arm: {arm!r}")
    cfg = ARM_CONFIGS[arm]
    sp = copy.deepcopy(sp_base)
    s_e = sp["pop_slices"]["S_E"]
    s_sst = sp["pop_slices"]["S_SST"]

    # Update AdEx parameters on S_E only
    p = sp["params"]
    gL = np.array(p.gL_nS, dtype=np.float32, copy=True)
    a = np.array(p.a_nS, dtype=np.float32, copy=True)
    tauw = np.array(p.tauw_ms, dtype=np.float32, copy=True)
    gL[s_e] = float(cfg["gL_nS"])
    a[s_e] = float(cfg["a_nS"])
    tauw[s_e] = float(cfg["tauw_ms"])
    sp["params"] = p._replace(gL_nS=gL, a_nS=a, tauw_ms=tauw)

    # Optional S_SST -> S_E scaling
    n_sst_edges = 0
    if cfg["sst_scale"] != 1.0:
        w = sp["edge_weight_nS"].copy()
        pre = sp["edge_pre"]
        post = sp["edge_post"]
        mask = (pre >= s_sst.start) & (pre < s_sst.stop) & (post >= s_e.start) & (post < s_e.stop)
        w[mask] *= float(cfg["sst_scale"])
        sp["edge_weight_nS"] = w
        n_sst_edges = int(np.sum(mask))

    meta = {
        "arm": arm,
        "s_e_params": {"gL_nS": cfg["gL_nS"], "a_nS": cfg["a_nS"], "tauw_ms": cfg["tauw_ms"]},
        "sst_scale": cfg["sst_scale"],
        "n_sst_edges_scaled": n_sst_edges,
        "impedance": adex_impedance_summary(cfg["gL_nS"], cfg["a_nS"], cfg["tauw_ms"]),
    }
    return sp, meta


def compute_sup_band_component_attribution(
    i5_all: np.ndarray,
    K_fine: np.ndarray,
    idx_f_fine: np.ndarray,
    freqs_fine: np.ndarray,
    channels: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Exact 5-component synaptic current-channel attribution in superficial theta (4-8 Hz) and alpha/beta (10-30 Hz)."""
    from scipy.signal.windows import dpss

    x_cells = i5_all[:, :, [0, 1, 3, 4]]
    T, _, _ = x_cells.shape
    C, F = K_fine.shape[1], K_fine.shape[2]
    tapers = dpss(1000, 2.0, Kmax=3)
    n_win = T // 1000
    n_real = float(n_win * tapers.shape[0])

    P_exact = np.zeros((C, F), dtype=np.float64)
    P_comp = np.zeros((C, F, 4), dtype=np.float64)
    for wi in range(n_win):
        seg = x_cells[wi * 1000 : (wi + 1) * 1000]
        seg_c = seg - seg.mean(axis=0, keepdims=True)
        for ki in range(tapers.shape[0]):
            Q = np.fft.rfft(tapers[ki, :, None, None] * seg_c, axis=0)[idx_f_fine].transpose(1, 0, 2)
            phi_comp = np.einsum("ncfr,nfr->cfr", K_fine, Q)
            phi_tot = np.sum(phi_comp, axis=2)
            P_exact += phi_tot.real ** 2 + phi_tot.imag ** 2
            P_comp += phi_comp.real ** 2 + phi_comp.imag ** 2

    P_exact /= n_real
    P_comp /= n_real

    ch_s = (channels >= -0.55) & (channels <= -0.15)
    bands = {
        "theta": (freqs_fine >= 4.0) & (freqs_fine <= 8.0),
        "ab": (freqs_fine >= 10.0) & (freqs_fine <= 30.0),
    }
    out: dict[str, dict[str, float]] = {}
    for bname, fmask in bands.items():
        p_tot = float(np.mean(P_exact[ch_s][:, fmask]))
        c_vals = [float(np.mean(P_comp[ch_s][:, fmask, ri])) for ri in range(4)]
        c_dict = {
            "AMPA_local": c_vals[0],
            "AMPA_S2D": c_vals[1],
            "PV": c_vals[2],
            "SST_VIP": c_vals[3],
            "cross_component": float(p_tot - sum(c_vals)),
            "total": p_tot,
        }
        rel_err = abs(sum(c_dict[k] for k in COMP_NAMES) - p_tot) / max(p_tot, 1e-30)
        if rel_err >= 1e-8:
            raise RuntimeError(f"Superficial {bname} component attribution conservation failed: {rel_err}")
        out[bname] = c_dict
    return out


def paired_stats(vals_a: list[float], vals_b: list[float]) -> dict[str, float]:
    d = np.asarray(vals_a, dtype=np.float64) - np.asarray(vals_b, dtype=np.float64)
    n = int(d.size)
    mean = float(np.mean(d))
    sd = float(np.std(d, ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0
    t_crit = T_CRIT_DF4 if n == 5 else (T_CRIT_DF2 if n == 3 else 1.96)
    dz = float(mean / sd) if sd > 1e-15 else 0.0
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "se": se,
        "ci95_lo": float(mean - t_crit * se),
        "ci95_hi": float(mean + t_crit * se),
        "dz": dz,
        "excludes_zero": bool((mean - t_crit * se) > 0.0 or (mean + t_crit * se) < 0.0),
    }


def classify_p16_verdict(contrasts: dict[str, dict[str, Any]]) -> str:
    """Frozen verdict rule from docs/programme/SPEC_LANSA_P16_IH_RESONANCE.md."""
    c1 = contrasts["C1_Ih_vs_Base"]["delta_th_minus_ab_log10"]
    c2 = contrasts["C2_Ih_vs_Leak"]["delta_th_minus_ab_log10"]
    c4 = contrasts["C4_Joint_vs_Base"]["delta_th_minus_ab_log10"]
    c1_pos = c1["ci95_lo"] > 0.0
    c2_pos = c2["ci95_lo"] > 0.0
    c4_pos = c4["ci95_lo"] > 0.0
    if c1_pos and c2_pos:
        return "IH_RESONANCE_CONFIRMED"
    if c1_pos and not c2_pos:
        return "LEAK_CONFOUND_ONLY"
    if c4_pos and not c1_pos:
        return "JOINT_IH_SST_SUPPORTED"
    return "NULL_OR_INCONCLUSIVE"


def run_single_seed(seed: int, allow_cpu: bool = False) -> None:
    import jax
    from jomission.laminar import emergence_adex as em
    from run_lansa_p1_unified_circuit_and_ephaptic import _JIT_SCAN_P1_CACHE
    from run_lansa_p5_full_programme import calibrate_rate_matched_drive
    from run_lansa_p6_exact_spatial_and_ablation import build_p6_spec
    from run_lansa_p8_scientific_closure import build_exact_lsa_4490_kernels
    from run_lansa_p12_interareal_theta import _compute_v1_lfp_full, _verify_runtime_provenance
    from run_lansa_realizability_audit_and_spiking_transfer import CHANNELS, FREQS
    from run_scz_h0_h3_healthy_gamma import (
        DURATION_MS,
        FREQS_FINE,
        _build_lsa_kernels_for_freqs,
        _make_nonoscillatory_stim,
        _run_sim,
    )

    t0 = time.time()
    prov = _verify_runtime_provenance(allow_cpu=allow_cpu)
    sp_base, x_pos, y_pos, z_pos = build_p6_spec(sigma_xy_mm=0.20, intralaminar_pv=True, delay_mode="3d", seed=seed)
    all_e_idx, K_std, _, _ = build_exact_lsa_4490_kernels(x_pos, y_pos, z_pos, sp_base, rho_excl_mm=0.030)
    K_fine, max_kcl = _build_lsa_kernels_for_freqs(x_pos, y_pos, z_pos, sp_base, FREQS_FINE, rho_excl_mm=0.030)
    n_e_layers = tuple(int(sp_base["pop_slices"][f"{l}_E"].stop - sp_base["pop_slices"][f"{l}_E"].start) for l in em.LAYERS)
    f_w = np.fft.rfftfreq(1000, d=0.001)
    idx_f_proto = np.array([int(np.argmin(np.abs(f_w - fq))) for fq in FREQS], dtype=np.int64)
    idx_f_fine = np.array([int(np.argmin(np.abs(f_w - fq))) for fq in FREQS_FINE], dtype=np.int64)
    n_ms = int(round(DURATION_MS))
    stim_spont, _ = _make_nonoscillatory_stim(sp_base, "H0_Spontaneous", seed=seed, n_ms=n_ms)

    arms_out: dict[str, Any] = {}
    arm_meta: dict[str, Any] = {}
    for arm in ARMS:
        sp_arm, meta = build_p16_arm_spec(sp_base, arm)
        arm_meta[arm] = meta
        ext_hz = calibrate_rate_matched_drive(sp_arm, n_iters=6)
        i5_all, _, rates = _run_sim(sp_arm, ext_hz, all_e_idx, seed, stim_spont)
        lfp = _compute_v1_lfp_full(i5_all, K_std, idx_f_proto)
        comp = compute_sup_band_component_attribution(i5_all, K_fine, idx_f_fine, FREQS_FINE, CHANNELS)

        # Theorem P13-M1 exact decomposition
        d_th_ab = float(lfp["delta_th_minus_ab_log10"])
        d0 = float(
            math.log10(max(lfp["sup_theta_self"], 1e-30) / max(lfp["deep_theta_self"], 1e-30))
            - math.log10(max(lfp["sup_ab_self"], 1e-30) / max(lfp["deep_ab_self"], 1e-30))
        )
        d_coh_s = float(math.log10(max(lfp["M_sup_theta"], 1e-30) / max(lfp["M_sup_ab"], 1e-30)))
        d_coh_d = float(math.log10(max(lfp["M_deep_theta"], 1e-30) / max(lfp["M_deep_ab"], 1e-30)))
        closure_err = abs((d0 + d_coh_s - d_coh_d) - d_th_ab)
        if closure_err >= 1e-12:
            raise RuntimeError(f"Theorem P13-M1 closure error {closure_err:.3e} >= 1e-12 on {arm} s{seed}")

        arms_out[arm] = {
            "delta_th_minus_ab_log10": d_th_ab,
            "delta_0_log10": d0,
            "delta_coh_s_log10": d_coh_s,
            "neg_delta_coh_d_log10": -d_coh_d,
            "closure_err": float(closure_err),
            "r_th": float(lfp["r_th"]),
            "r_ab": float(lfp["r_ab"]),
            "r_gm40": float(lfp["r_gm40"]),
            "ssim_100": float(lfp["ssim_100"]),
            "sup_theta_components": comp["theta"],
            "sup_ab_components": comp["ab"],
            "rates": {k: float(v) for k, v in rates.items()},
            "ext_hz": {k: float(v) for k, v in ext_hz.items()},
        }
        del i5_all, sp_arm
        _JIT_SCAN_P1_CACHE.clear()
        jax.clear_caches()
        gc.collect()
        print(
            f"[LANSA-P16 s{seed}] {arm:20s} d_th_ab={d_th_ab:+.4f} d0={d0:+.4f} "
            f"d_coh_S={d_coh_s:+.4f} -d_coh_D={-d_coh_d:+.4f} r_th={lfp['r_th']:+.3f} "
            f"r_gm40={lfp['r_gm40']:+.3f} S_E={rates['S_E']:.2f}Hz | rss={_peak_rss_mib():.0f}MiB",
            flush=True,
        )

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt = {
        "seed": int(seed),
        "provenance": prov,
        "max_kcl_err": float(max_kcl),
        "arm_meta": arm_meta,
        "arms": arms_out,
        "elapsed_s": float(time.time() - t0),
        "peak_rss_mib": _peak_rss_mib(),
    }
    (CKPT_DIR / f"seed_{seed}.json").write_text(json.dumps(ckpt, indent=2) + "\n")
    print(f"[LANSA-P16 s{seed}] DONE in {ckpt['elapsed_s']:.1f}s | peak_rss={ckpt['peak_rss_mib']:.0f} MiB", flush=True)


def _plot_p16(payload: dict[str, Any]) -> None:
    arm_sum = payload["arm_summary"]
    contrasts = payload["contrasts"]
    short = ["R0\nBase", "R1\nSup Ih", "R2\nLeakCtl", "R3\nIh+SST"]
    x = np.arange(len(ARMS))

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=180)

    # Panel A: Theorem P13-M1 decomposition
    ax = axes[0]
    w = 0.20
    d0 = [arm_sum[a]["delta_0_log10"]["mean"] for a in ARMS]
    dcs = [arm_sum[a]["delta_coh_s_log10"]["mean"] for a in ARMS]
    ndcd = [arm_sum[a]["neg_delta_coh_d_log10"]["mean"] for a in ARMS]
    net = [arm_sum[a]["delta_th_minus_ab_log10"]["mean"] for a in ARMS]
    ax.bar(x - 1.5 * w, d0, w, label=r"$\Delta_0$ (self)", color="#4c78a8")
    ax.bar(x - 0.5 * w, dcs, w, label=r"$\Delta_{\mathrm{coh},S}$", color="#e45756")
    ax.bar(x + 0.5 * w, ndcd, w, label=r"$-\Delta_{\mathrm{coh},D}$", color="#54a24b")
    ax.bar(x + 1.5 * w, net, w, label=r"Net $\Delta_{\theta-\alpha\beta}$", color="#222222")
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=9)
    ax.set_ylabel("Log10 ratio")
    ax.set_title("A. Theorem P13-M1 Decomposition (n=5)")
    ax.legend(fontsize=7.5, loc="best", frameon=False)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: 5-component synaptic attribution in superficial alpha/beta vs theta (R0 vs R1)
    ax = axes[1]
    colors = ["#1f77b4", "#ff7f0e", "#d62728", "#2ca02c", "#9467bd"]
    labels = ["AMPA_loc", "AMPA_S2D", "PV", "SST_VIP", "Cross"]
    y_pos = np.arange(len(COMP_NAMES))
    th_r0 = [arm_sum["R0_Baseline"]["sup_theta_frac"][c] for c in COMP_NAMES]
    ab_r0 = [arm_sum["R0_Baseline"]["sup_ab_frac"][c] for c in COMP_NAMES]
    th_r1 = [arm_sum["R1_Sup_Ih_Theta"]["sup_theta_frac"][c] for c in COMP_NAMES]
    ab_r1 = [arm_sum["R1_Sup_Ih_Theta"]["sup_ab_frac"][c] for c in COMP_NAMES]
    h = 0.20
    ax.barh(y_pos - 1.5 * h, th_r0, h, label="R0 theta", color="#4c78a8")
    ax.barh(y_pos - 0.5 * h, ab_r0, h, label="R0 alpha/beta", color="#9ecae9")
    ax.barh(y_pos + 0.5 * h, th_r1, h, label="R1 Ih theta", color="#e45756")
    ax.barh(y_pos + 1.5 * h, ab_r1, h, label="R1 Ih alpha/beta", color="#f58518")
    ax.axvline(0.0, color="black", lw=0.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlabel("Fraction of superficial band power")
    ax.set_title("B. Superficial Current-Channel Attribution")
    ax.legend(fontsize=7.5, loc="best", frameon=False)
    ax.grid(axis="x", alpha=0.25)

    # Panel C: Pre-specified paired contrasts on net delta_th_minus_ab_log10
    ax = axes[2]
    c_keys = ["C1_Ih_vs_Base", "C2_Ih_vs_Leak", "C3_SST_Synergy", "C4_Joint_vs_Base"]
    c_lbls = ["C1: R1-R0\n(Ih vs Base)", "C2: R1-R2\n(Ih vs Leak)", "C3: R3-R1\n(SST synergy)", "C4: R3-R0\n(Joint)"]
    means = [contrasts[k]["delta_th_minus_ab_log10"]["mean"] for k in c_keys]
    errs = [
        [contrasts[k]["delta_th_minus_ab_log10"]["mean"] - contrasts[k]["delta_th_minus_ab_log10"]["ci95_lo"] for k in c_keys],
        [contrasts[k]["delta_th_minus_ab_log10"]["ci95_hi"] - contrasts[k]["delta_th_minus_ab_log10"]["mean"] for k in c_keys],
    ]
    yc = np.arange(len(c_keys))
    ax.errorbar(means, yc, xerr=errs, fmt="o", color="#222222", ecolor="#d62728", capsize=4, lw=1.6)
    ax.axvline(0.0, color="black", ls="--", lw=0.9)
    ax.set_yticks(yc)
    ax.set_yticklabels(c_lbls, fontsize=8.5)
    ax.set_xlabel(r"Paired $\Delta(\Delta_{\theta-\alpha\beta})$ (95% t-CI, df=4)")
    ax.set_title(f"C. Paired Contrasts [{payload['verdict']}]")
    ax.grid(axis="x", alpha=0.25)

    plt.tight_layout()
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, dpi=180, bbox_inches="tight")
    plt.close(fig)


def aggregate_checkpoints(seeds: list[int]) -> dict[str, Any]:
    ckpts = []
    for s in seeds:
        p = CKPT_DIR / f"seed_{s}.json"
        if not p.exists():
            raise FileNotFoundError(f"Missing LANSA-P16 checkpoint: {p}")
        ckpts.append(json.loads(p.read_text()))

    scalar_keys = [
        "delta_th_minus_ab_log10",
        "delta_0_log10",
        "delta_coh_s_log10",
        "neg_delta_coh_d_log10",
        "r_th",
        "r_ab",
        "r_gm40",
        "ssim_100",
    ]
    arm_summary: dict[str, Any] = {}
    for arm in ARMS:
        sdict: dict[str, Any] = {}
        for k in scalar_keys:
            vals = [c["arms"][arm][k] for c in ckpts]
            sdict[k] = {
                "mean": float(np.mean(vals)),
                "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "values": vals,
            }
        # Fractional synaptic component attribution (mean across seeds)
        for band in ("theta", "ab"):
            fracs = {}
            for cname in COMP_NAMES:
                fvals = [
                    c["arms"][arm][f"sup_{band}_components"][cname]
                    / max(c["arms"][arm][f"sup_{band}_components"]["total"], 1e-30)
                    for c in ckpts
                ]
                fracs[cname] = float(np.mean(fvals))
            sdict[f"sup_{band}_frac"] = fracs
        sdict["rates_mean"] = {
            pop: float(np.mean([c["arms"][arm]["rates"][pop] for c in ckpts]))
            for pop in ckpts[0]["arms"][arm]["rates"]
        }
        arm_summary[arm] = sdict

    contrast_pairs = {
        "C1_Ih_vs_Base": ("R1_Sup_Ih_Theta", "R0_Baseline"),
        "C2_Ih_vs_Leak": ("R1_Sup_Ih_Theta", "R2_Sup_LeakControl"),
        "C3_SST_Synergy": ("R3_Sup_Ih_Plus_SST", "R1_Sup_Ih_Theta"),
        "C4_Joint_vs_Base": ("R3_Sup_Ih_Plus_SST", "R0_Baseline"),
    }
    contrasts: dict[str, Any] = {}
    for cname, (a, b) in contrast_pairs.items():
        contrasts[cname] = {
            k: paired_stats(
                [c["arms"][a][k] for c in ckpts],
                [c["arms"][b][k] for c in ckpts],
            )
            for k in ("delta_th_minus_ab_log10", "delta_0_log10", "delta_coh_s_log10", "neg_delta_coh_d_log10", "r_th", "r_gm40", "ssim_100")
        }

    verdict = classify_p16_verdict(contrasts)
    max_closure = max(
        c["arms"][arm]["closure_err"] for c in ckpts for arm in ARMS
    )
    max_rss = max(c["peak_rss_mib"] for c in ckpts)

    payload = {
        "study": "LANSA-P16",
        "spec": "docs/programme/SPEC_LANSA_P16_IH_RESONANCE.md",
        "seeds": seeds,
        "n_seeds": len(seeds),
        "provenance": ckpts[0]["provenance"],
        "arm_meta": ckpts[0]["arm_meta"],
        "max_closure_err": float(max_closure),
        "max_kcl_err": float(max(c["max_kcl_err"] for c in ckpts)),
        "max_peak_rss_mib": float(max_rss),
        "arm_summary": arm_summary,
        "contrasts": contrasts,
        "verdict": verdict,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n")
    _plot_p16(payload)
    print(f"[LANSA-P16] Aggregated n={len(seeds)} | verdict={verdict} | max_closure={max_closure:.2e} | max_rss={max_rss:.0f} MiB", flush=True)
    return payload


def run_all_seeds_isolated(seeds: list[int], allow_cpu: bool = False, force: bool = False) -> dict[str, Any]:
    """Run each missing seed in an isolated child process through gpu_queue_run.py."""
    for s in seeds:
        ckpt = CKPT_DIR / f"seed_{s}.json"
        if ckpt.exists() and not force:
            print(f"[LANSA-P16] Reusing existing checkpoint {ckpt}", flush=True)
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
        print(f"[LANSA-P16] Launching isolated queued seed {s}...", flush=True)
        res = subprocess.run(cmd, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"LANSA-P16 seed {s} failed with exit code {res.returncode}")
    return aggregate_checkpoints(seeds)


def main() -> None:
    ap = argparse.ArgumentParser(description="LANSA-P16: Intrinsic Superficial Ih/HCN Subthreshold Theta Resonance")
    ap.add_argument("--seed", type=int, default=None, help="Run a single isolated seed and write checkpoint")
    ap.add_argument("--smoke", action="store_true", help="Run 1-seed smoke test (seed 1001)")
    ap.add_argument("--aggregate-only", action="store_true", help="Aggregate existing checkpoints only")
    ap.add_argument("--force", action="store_true", help="Re-run even if checkpoint exists")
    ap.add_argument("--allow-cpu", action="store_true", help="Allow CPU backend for tests")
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
