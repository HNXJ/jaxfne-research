#!/usr/bin/env python3
"""SCZ-M3b: Complete 2x2 PV Density x Synaptic Efficacy Factorial (n=5, memory-isolated).

Specification: docs/programme/SPEC_SCZ_M3B_DENSITY_FACTORIAL.md (sealed on dev).
Memory-safe architecture:
  - Runs each seed in an isolated child process (--seed <S>) that writes a compact
    checkpoint JSON to ~/.cache/claude-tmp/jomission_scz_m3b/seed_<S>.json and exits.
  - Checks system available RAM (>= 25 GiB) before launching each child process.
  - Clears _JIT_SCAN_P1_CACHE, jax.clear_caches(), and gc.collect() between arms.

Arms (all homeostatically rate-matched to healthy spontaneous targets):
  - D1_G1_Healthy:       1.0 N_PV, 1.0 g  (Ng=1.0, Ng^2=1.0) [exact M0]
  - D1_G05_EfficacyLoss: 1.0 N_PV, 0.5 g  (Ng=0.5, Ng^2=0.25) [exact M1]
  - D05_G1_UncompLoss:   0.5 N_PV, 1.0 g  (Ng=0.5, Ng^2=0.50) [new M3u]
  - D05_G2_CompLoss:     0.5 N_PV, 2.0 g  (Ng=1.0, Ng^2=2.00) [exact M3c]

Outputs:
  - results/lansa_scz/scz_m3b_density_factorial_v1.json
  - results/lansa_scz/fig_scz_m3b_density_factorial.png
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

OUT_JSON = ROOT / "results" / "lansa_scz" / "scz_m3b_density_factorial_v1.json"
OUT_FIG = ROOT / "results" / "lansa_scz" / "fig_scz_m3b_density_factorial.png"
M1_M4_JSON = ROOT / "results" / "lansa_scz" / "scz_m1_m4_discrimination_v1.json"
CKPT_DIR = pathlib.Path("/home/hamm/.cache/claude-tmp/jomission_scz_m3b")

SEEDS_N5 = [1001, 1002, 1003, 1004, 1005]
T_CRIT_DF4 = 2.776445105  # t_{0.975, df=4}
T_CRIT_DF2 = 4.302652730
MIN_AVAIL_GIB = 25.0

ARMS = [
    "D1_G1_Healthy",
    "D1_G05_EfficacyLoss",
    "D05_G1_UncompLoss",
    "D05_G2_CompLoss",
]


def _avail_ram_gib() -> float:
    with open("/proc/meminfo", "r", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("MemAvailable:"):
                return float(line.split()[1]) / (1024.0 * 1024.0)
    return 0.0


def _peak_rss_mib() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def build_m3b_arm_spec(sp_base: dict[str, Any], arm: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Apply exact 2x2 PV Density x Synaptic Efficacy perturbation to sp_base."""
    sp = copy.deepcopy(sp_base)
    w = sp["edge_weight_nS"].copy()
    pre = sp["edge_pre"]
    post = sp["edge_post"]
    s_e = sp["pop_slices"]["S_E"]
    s_pv = sp["pop_slices"]["S_PV"]

    in_s_pv_pre = (pre >= s_pv.start) & (pre < s_pv.stop)
    in_s_pv_post = (post >= s_pv.start) & (post < s_pv.stop)
    in_s_e_post = (post >= s_e.start) & (post < s_e.stop)

    n_full = int(s_pv.stop - s_pv.start)
    mid = s_pv.start + n_full // 2
    meta: dict[str, Any] = {"arm": arm, "n_alive_s_pv": n_full}

    if arm == "D1_G1_Healthy":
        pass
    elif arm == "D1_G05_EfficacyLoss":
        mask = in_s_pv_pre & (in_s_e_post | in_s_pv_post)
        w[mask] *= 0.50
        meta["n_edges_modified"] = int(np.sum(mask))
    elif arm == "D05_G1_UncompLoss":
        dead_pre = (pre >= mid) & (pre < s_pv.stop)
        dead_post = (post >= mid) & (post < s_pv.stop)
        w[dead_pre | dead_post] = 0.0
        sp["pop_slices"]["S_PV"] = slice(s_pv.start, mid)
        meta["n_alive_s_pv"] = int(mid - s_pv.start)
        meta["n_silenced_s_pv"] = int(s_pv.stop - mid)
        meta["n_edges_zeroed"] = int(np.sum(dead_pre | dead_post))
    elif arm == "D05_G2_CompLoss":
        alive_pre = (pre >= s_pv.start) & (pre < mid)
        dead_pre = (pre >= mid) & (pre < s_pv.stop)
        dead_post = (post >= mid) & (post < s_pv.stop)
        w[dead_pre | dead_post] = 0.0
        w[alive_pre] *= 2.0
        sp["pop_slices"]["S_PV"] = slice(s_pv.start, mid)
        meta["n_alive_s_pv"] = int(mid - s_pv.start)
        meta["n_silenced_s_pv"] = int(s_pv.stop - mid)
        meta["n_edges_zeroed"] = int(np.sum(dead_pre | dead_post))
        meta["n_edges_doubled"] = int(np.sum(alive_pre))
    else:
        raise ValueError(f"Unknown SCZ-M3b arm: {arm!r}")

    sp["edge_weight_nS"] = w
    return sp, meta


def run_single_seed(seed: int, allow_cpu: bool = False) -> None:
    import jax
    from jomission.laminar import emergence_adex as em
    from run_lansa_p1_unified_circuit_and_ephaptic import _JIT_SCAN_P1_CACHE
    from run_lansa_p5_full_programme import calibrate_rate_matched_drive
    from run_lansa_p6_exact_spatial_and_ablation import build_p6_spec
    from run_lansa_p7_mechanistic_dissection import _exact_with_map_metrics
    from run_lansa_p8_scientific_closure import build_exact_lsa_4490_kernels
    from run_lansa_p12_interareal_theta import _verify_runtime_provenance
    from run_lansa_realizability_audit_and_spiking_transfer import FREQS
    from run_scz_h0_h3_healthy_gamma import (
        DT_MS,
        DURATION_MS,
        FREQS_FINE,
        _build_lsa_kernels_for_freqs,
        _compute_epv_lag_and_coherence,
        _compute_fine_lfp_decomposition,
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
    stim_dc, stim_audit = _make_nonoscillatory_stim(sp_base, "H1_DC_Step", seed=seed, n_ms=n_ms)
    if stim_audit["input_gamma_peak_db"] > 0.1:
        raise RuntimeError(f"Non-zero gamma peak in DC step input: {stim_audit}")

    arms_out: dict[str, Any] = {}
    arm_meta: dict[str, Any] = {}
    for arm in ARMS:
        sp_arm, meta = build_m3b_arm_spec(sp_base, arm)
        arm_meta[arm] = meta
        ext_hz = calibrate_rate_matched_drive(sp_arm, n_iters=6)
        arms_out[arm] = {}
        for state_name, stim_arr in (("Spont", stim_spont), ("StimDC", stim_dc)):
            i5_all, sp_eval, rates = _run_sim(sp_arm, ext_hz, all_e_idx, seed, stim_arr)
            fine = _compute_fine_lfp_decomposition(i5_all, K_fine, n_e_layers, idx_f_fine)
            epv = _compute_epv_lag_and_coherence(sp_eval, sp_arm["pop_slices"], DT_MS)
            std_m = _exact_with_map_metrics(i5_all, K_std, n_e_layers, idx_f_proto)
            rec = {
                "r_gm40": float(std_m["scores_exact"]["r_gm40"]),
                "r_ab": float(std_m["scores_exact"]["r_ab"]),
                "ssim_100": float(std_m["scores_exact"]["ssim_100"]),
                "sup_deep_gamma_ratio": float(fine["sup_deep_gamma_ratio"]),
                "sup_f_cross_gamma": float(fine["sup_f_cross_gamma"]),
                "sup_gamma_peak_db": float(fine["fit_sup"]["peak_db"]),
                "chi_12_140": float(fine["fit_sup"]["chi_exponent"]),
                "S_epv_gamma_coh": float(epv["S_epv_gamma_coherence"]),
                "comp_PV": float(fine["sup_gamma_components"]["PV"]),
                "comp_SST_VIP": float(fine["sup_gamma_components"]["SST_VIP"]),
                "comp_AMPA_local": float(fine["sup_gamma_components"]["AMPA_local"]),
                "comp_cross": float(fine["sup_gamma_components"]["cross_component"]),
                "rates_hz": rates,
            }
            arms_out[arm][state_name] = rec
            print(
                f"  [s{seed} {arm} {state_name}] r_gm40={rec['r_gm40']:+.3f} ssim={rec['ssim_100']:.3f} "
                f"coh={rec['S_epv_gamma_coh']:.3f} PV={rec['comp_PV']:.2e} chi={rec['chi_12_140']:.3f} "
                f"S_E={rates['S_E']:.2f} S_PV={rates['S_PV']:.2f} | rss={_peak_rss_mib():.0f}MiB",
                flush=True,
            )
            del i5_all, sp_eval, fine, std_m
        del sp_arm
        _JIT_SCAN_P1_CACHE.clear()
        jax.clear_caches()
        gc.collect()

    out = {
        "seed": seed,
        "provenance": prov,
        "kirchhoff_err": float(max_kcl),
        "peak_rss_mib": round(_peak_rss_mib(), 1),
        "runtime_s": round(time.time() - t0, 2),
        "arm_meta": arm_meta,
        "arms": arms_out,
    }
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    (CKPT_DIR / f"seed_{seed}.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"[SCZ-M3b] Seed {seed} saved in {out['runtime_s']:.1f}s | peak_rss={out['peak_rss_mib']:.0f} MiB", flush=True)


def _paired_diff(vals: list[float]) -> dict[str, float]:
    d = np.asarray(vals, dtype=np.float64)
    n = int(d.size)
    mean_d = float(np.mean(d))
    if n < 2:
        return {"mean_diff": mean_d, "sem": 0.0, "ci95_lo": mean_d, "ci95_hi": mean_d, "cohens_dz": 0.0, "n": n}
    sd = float(np.std(d, ddof=1))
    sem = sd / math.sqrt(n)
    t_crit = T_CRIT_DF4 if n == 5 else (T_CRIT_DF2 if n == 3 else 1.96)
    return {
        "mean_diff": mean_d,
        "sem": sem,
        "ci95_lo": mean_d - t_crit * sem,
        "ci95_hi": mean_d + t_crit * sem,
        "cohens_dz": float(mean_d / sd) if sd > 1e-12 else 0.0,
        "n": n,
    }


def _plot_m3b(summary: dict[str, Any], contrasts: dict[str, Any], n_seeds: int, verdict: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.5), dpi=180)
    colors = ["#2b5c8f", "#d94f3d", "#e08b26", "#7a5195"]
    short = ["D1, G1\nHealthy\n(Ng=1, Ng²=1)", "D1, G0.5\nEfficacy Loss\n(Ng=0.5, Ng²=0.25)",
             "D0.5, G1\nUncomp Loss\n(Ng=0.5, Ng²=0.5)", "D0.5, G2\nComp Loss\n(Ng=1, Ng²=2)"]
    x = np.arange(len(ARMS))

    ax = axes[0]
    rm = [summary[a]["StimDC"]["r_gm40"]["mean"] for a in ARMS]
    rs = [summary[a]["StimDC"]["r_gm40"]["sem"] for a in ARMS]
    sm = [summary[a]["StimDC"]["ssim_100"]["mean"] for a in ARMS]
    ss = [summary[a]["StimDC"]["ssim_100"]["sem"] for a in ARMS]
    ax.bar(x - 0.18, rm, 0.34, yerr=rs, color=colors, alpha=0.9, capsize=3, label="r_gm40")
    ax.bar(x + 0.18, sm, 0.34, yerr=ss, color=colors, alpha=0.45, edgecolor="k", linewidth=0.6, capsize=3, label="SSIM_100")
    ax.axhline(0.0, color="k", linewidth=0.7, linestyle="--")
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=8)
    ax.set_ylabel("Spatial-Spectral Correspondence")
    ax.set_title(f"A. 2×2 Density × Efficacy (StimDC, n={n_seeds})")
    ax.legend(fontsize=8, frameon=False)

    ax = axes[1]
    coh_m = [summary[a]["StimDC"]["S_epv_gamma_coh"]["mean"] for a in ARMS]
    coh_s = [summary[a]["StimDC"]["S_epv_gamma_coh"]["sem"] for a in ARMS]
    pv0 = max(summary["D1_G1_Healthy"]["StimDC"]["comp_PV"]["mean"], 1e-12)
    pv_m = [summary[a]["StimDC"]["comp_PV"]["mean"] / pv0 for a in ARMS]
    ax.bar(x - 0.18, coh_m, 0.34, yerr=coh_s, color=colors, alpha=0.9, capsize=3, label="S E-PV γ coh")
    ax.plot(x + 0.18, pv_m, "ko-", linewidth=1.6, markersize=5.5, label="PV curr / Healthy")
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=8)
    ax.set_ylabel("Coherence / Relative PV Power")
    ax.set_title("B. E-PV Coherence vs. PV Current Power")
    ax.legend(fontsize=8, frameon=False)

    ax = axes[2]
    c_keys = ["C1_MeanCond_Effect", "C2_Density_At_MatchedCond", "C3_Uncomp_vs_Healthy", "C4_Comp_Rescue", "C5_Uncomp_vs_Efficacy"]
    c_lbls = ["C1: Mean Ng\n(1.0 vs 0.5)", "C2: Density\n(0.5N vs 1N)", "C3: Uncomp\n(M3u - M0)", "C4: Rescue\n(M3c - M3u)", "C5: M3u - M1\n(at 0.5 Ng)"]
    y = np.arange(len(c_keys))
    ms = [contrasts[k]["StimDC"]["r_gm40"]["mean_diff"] for k in c_keys]
    lo = [contrasts[k]["StimDC"]["r_gm40"]["mean_diff"] - contrasts[k]["StimDC"]["r_gm40"]["ci95_lo"] for k in c_keys]
    hi = [contrasts[k]["StimDC"]["r_gm40"]["ci95_hi"] - contrasts[k]["StimDC"]["r_gm40"]["mean_diff"] for k in c_keys]
    ax.errorbar(ms, y, xerr=[lo, hi], fmt="o", color="#222222", ecolor="#d94f3d", elinewidth=2.0, capsize=4)
    ax.axvline(0.0, color="k", linewidth=0.8, linestyle="--")
    ax.set_yticks(y)
    ax.set_yticklabels(c_lbls, fontsize=8)
    ax.set_xlabel("Paired Δ r_gm40 (95% t-CI)")
    ax.set_title("C. Pre-Specified Factorial Contrasts")

    fig.suptitle(f"SCZ-M3b 2×2 PV Density × Efficacy Factorial ({verdict}, n={n_seeds})", fontweight="bold")
    fig.tight_layout()
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG)
    plt.close(fig)


def aggregate_seeds(seeds: list[int], total_runtime_s: float) -> dict[str, Any]:
    seed_data = [json.loads((CKPT_DIR / f"seed_{s}.json").read_text()) for s in seeds]
    prov = seed_data[0]["provenance"]
    max_kcl = max(float(d["kirchhoff_err"]) for d in seed_data)
    max_rss = max(float(d["peak_rss_mib"]) for d in seed_data)

    # Parity check against SCZ-M1-M4 on s1001..s1003
    m1_m4_parity_err = 0.0
    if M1_M4_JSON.exists():
        ref = json.loads(M1_M4_JSON.read_text())
        mapping = [
            ("D1_G1_Healthy", "M0_Healthy"),
            ("D1_G05_EfficacyLoss", "M1_PV_Output_Loss"),
            ("D05_G2_CompLoss", "M3_PV_Density_Loss"),
        ]
        for s in (1001, 1002, 1003):
            if s in seeds:
                d_s = seed_data[seeds.index(s)]
                for a_new, a_old in mapping:
                    v_new = float(d_s["arms"][a_new]["StimDC"]["r_gm40"])
                    v_old = float(ref["per_seed"][a_old]["StimDC"][str(s)]["r_gm40"])
                    m1_m4_parity_err = max(m1_m4_parity_err, abs(v_new - v_old))

    metrics = [
        "r_gm40", "r_ab", "ssim_100", "sup_deep_gamma_ratio", "sup_f_cross_gamma",
        "sup_gamma_peak_db", "chi_12_140", "S_epv_gamma_coh", "comp_PV", "comp_SST_VIP", "comp_cross",
    ]
    summary: dict[str, Any] = {}
    for arm in ARMS:
        summary[arm] = {}
        for st in ("Spont", "StimDC"):
            summary[arm][st] = {}
            for mk in metrics:
                vals = np.array([float(d["arms"][arm][st][mk]) for d in seed_data], dtype=np.float64)
                summary[arm][st][mk] = {
                    "mean": float(np.mean(vals)),
                    "sem": float(np.std(vals, ddof=1) / math.sqrt(vals.size)) if vals.size > 1 else 0.0,
                    "per_seed": [float(v) for v in vals],
                }

    c_metrics = ("r_gm40", "ssim_100", "S_epv_gamma_coh", "comp_PV", "sup_deep_gamma_ratio", "chi_12_140")
    contrasts: dict[str, Any] = {
        k: {"Spont": {}, "StimDC": {}}
        for k in ("C1_MeanCond_Effect", "C2_Density_At_MatchedCond", "C3_Uncomp_vs_Healthy", "C4_Comp_Rescue", "C5_Uncomp_vs_Efficacy")
    }
    for st in ("Spont", "StimDC"):
        for mk in c_metrics:
            m0 = summary["D1_G1_Healthy"][st][mk]["per_seed"]
            m1 = summary["D1_G05_EfficacyLoss"][st][mk]["per_seed"]
            m3u = summary["D05_G1_UncompLoss"][st][mk]["per_seed"]
            m3c = summary["D05_G2_CompLoss"][st][mk]["per_seed"]
            contrasts["C1_MeanCond_Effect"][st][mk] = _paired_diff([0.5 * ((a + b) - (c + d)) for a, b, c, d in zip(m0, m3c, m1, m3u)])
            contrasts["C2_Density_At_MatchedCond"][st][mk] = _paired_diff([0.5 * ((b - a) + (d - c)) for a, b, c, d in zip(m0, m3c, m1, m3u)])
            contrasts["C3_Uncomp_vs_Healthy"][st][mk] = _paired_diff([d - a for a, d in zip(m0, m3u)])
            contrasts["C4_Comp_Rescue"][st][mk] = _paired_diff([b - d for b, d in zip(m3c, m3u)])
            contrasts["C5_Uncomp_vs_Efficacy"][st][mk] = _paired_diff([d - c for c, d in zip(m1, m3u)])

    c1_r = contrasts["C1_MeanCond_Effect"]["StimDC"]["r_gm40"]["ci95_lo"] > 0.0
    c1_p = contrasts["C1_MeanCond_Effect"]["StimDC"]["comp_PV"]["ci95_lo"] > 0.0
    c4_r = contrasts["C4_Comp_Rescue"]["StimDC"]["r_gm40"]["ci95_lo"] > 0.0
    c3_neg = contrasts["C3_Uncomp_vs_Healthy"]["StimDC"]["r_gm40"]["ci95_hi"] < 0.0
    c2_coh = (contrasts["C2_Density_At_MatchedCond"]["StimDC"]["S_epv_gamma_coh"]["ci95_hi"] < 0.0) or (
        contrasts["C2_Density_At_MatchedCond"]["StimDC"]["S_epv_gamma_coh"]["ci95_lo"] > 0.0
    )
    c2_chi = (contrasts["C2_Density_At_MatchedCond"]["StimDC"]["chi_12_140"]["ci95_hi"] < 0.0) or (
        contrasts["C2_Density_At_MatchedCond"]["StimDC"]["chi_12_140"]["ci95_lo"] > 0.0
    )
    if c1_r and c1_p and c4_r and (c2_coh or c2_chi):
        verdict = "MEAN_CONDUCTANCE_DOMINANT_WITH_DENSITY_SIGNATURE"
    elif c1_r and c1_p and c4_r:
        verdict = "MEAN_CONDUCTANCE_ONLY"
    elif c3_neg and not c4_r:
        verdict = "DENSITY_LOSS_IRREVERSIBLE"
    else:
        verdict = "NULL_OR_INCONCLUSIVE"

    payload = {
        "schema_version": "scz_m3b_density_factorial_v1",
        "sealed_spec": "docs/programme/SPEC_SCZ_M3B_DENSITY_FACTORIAL.md",
        "provenance": prov,
        "seeds": seeds,
        "m1_m4_parity_max_abs_err": float(m1_m4_parity_err),
        "kirchhoff_err": float(max_kcl),
        "max_seed_peak_rss_mib": float(max_rss),
        "frozen_decision_verdict": verdict,
        "summary": summary,
        "contrasts": contrasts,
        "runtime_s": round(total_runtime_s, 2),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n")
    _plot_m3b(summary, contrasts, len(seeds), verdict)
    print(
        f"[SCZ-M3b] Aggregated n={len(seeds)} | verdict={verdict} | m1_m4_parity={m1_m4_parity_err:.2e} "
        f"| max_peak_rss={max_rss:.0f} MiB",
        flush=True,
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--aggregate", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--allow-cpu", action="store_true")
    args = parser.parse_args()

    if args.seed is not None:
        run_single_seed(args.seed, allow_cpu=args.allow_cpu)
        return

    seeds = [SEEDS_N5[0]] if args.smoke else list(SEEDS_N5)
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

    for s in seeds:
        ckpt = CKPT_DIR / f"seed_{s}.json"
        if ckpt.exists():
            print(f"[SCZ-M3b] Reusing cached checkpoint {ckpt.name}", flush=True)
            continue
        avail = _avail_ram_gib()
        print(f"[SCZ-M3b] Launching isolated subprocess for seed {s} | MemAvailable={avail:.1f} GiB", flush=True)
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
