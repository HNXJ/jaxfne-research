#!/usr/bin/env python3
"""LANSA-P17c: Discriminating Causal Circuit Ablation of Superficial PV-SST Phase Crossover (n=5).

Specification: docs/programme/SPEC_LANSA_P17C_CAUSAL_ABLATION.md (sealed on origin/dev).
Memory-safe architecture:
  - Runs each seed in an isolated child process (--seed <S>) routed strictly through
    /home/hamm/.cache/claude-tmp/gpu_queue_run.py (~/.claude/suite.lock + MemAvailable >= 60 GiB
    + systemd-run --user --scope 12 GiB cgroup).

Arms (all homeostatically rate-matched via calibrate_rate_matched_drive):
  - I0_Baseline:                Untouched R0_Baseline (exact parity 0.0 vs LANSA-P17b)
  - I1_Uniform_PV_SST_Kinetics: Charge-matched tau_PV = tau_SST = 8.0 ms (H-Kin)
  - I2_No_SST_PV_Mutual:        Zero S_PV <-> S_SST mutual inhibition (H-MutInh)
  - I3_No_VIP_Disinhib:         Zero S_VIP -> S_SST, S_PV disinhibition (H-VIP)

Outputs:
  - results/lansa_divergence/lansa_p17c_causal_ablation_v1.json
  - results/lansa_divergence/fig_lansa_p17c_causal_ablation.png
"""
from __future__ import annotations

import argparse
import copy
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

OUT_JSON = ROOT / "results" / "lansa_divergence" / "lansa_p17c_causal_ablation_v1.json"
OUT_FIG = ROOT / "results" / "lansa_divergence" / "fig_lansa_p17c_causal_ablation.png"
P17B_JSON = ROOT / "results" / "lansa_divergence" / "lansa_p17b_phase_dipole_n5_v1.json"
CKPT_DIR = pathlib.Path("/home/hamm/.cache/claude-tmp/jomission_p17c")
GPU_QUEUE_WRAPPER = pathlib.Path("/home/hamm/.cache/claude-tmp/gpu_queue_run.py")

SEEDS_N5 = [1001, 1002, 1003, 1004, 1005]
T_CRIT_DF4 = 2.776445105
ARMS = (
    "I0_Baseline",
    "I1_Uniform_PV_SST_Kinetics",
    "I2_No_SST_PV_Mutual",
    "I3_No_VIP_Disinhib",
)


def _peak_rss_mib() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def build_p17c_arm_spec(sp_base: dict[str, Any], arm: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build exact causal ablation arm from sp_base."""
    sp = copy.deepcopy(sp_base)
    w = sp["edge_weight_nS"].copy()
    pre = sp["edge_pre"]
    post = sp["edge_post"]
    rec = sp["edge_receptor"]
    taus = list(sp["receptor_tau_ms"])

    s_pv = sp["pop_slices"]["S_PV"]
    s_sst = sp["pop_slices"]["S_SST"]
    s_vip = sp["pop_slices"]["S_VIP"]

    in_pv_pre = (pre >= s_pv.start) & (pre < s_pv.stop)
    in_pv_post = (post >= s_pv.start) & (post < s_pv.stop)
    in_sst_pre = (pre >= s_sst.start) & (pre < s_sst.stop)
    in_sst_post = (post >= s_sst.start) & (post < s_sst.stop)
    in_vip_pre = (pre >= s_vip.start) & (pre < s_vip.stop)

    meta: dict[str, Any] = {"arm": arm, "n_edges_zeroed": 0}
    if arm == "I0_Baseline":
        pass
    elif arm == "I1_Uniform_PV_SST_Kinetics":
        # Exact charge conservation Q = w * tau on rec 1 (PV S/M: 4 -> 8 ms) and rec 2 (SST: 15 -> 8 ms)
        old_tau1 = float(taus[1])
        old_tau2 = float(taus[2])
        m1 = rec == 1
        m2 = rec == 2
        w[m1] *= old_tau1 / 8.0
        w[m2] *= old_tau2 / 8.0
        taus[1] = 8.0
        taus[2] = 8.0
        sp["receptor_tau_ms"] = tuple(taus)
        meta["n_rec1_scaled"] = int(np.sum(m1))
        meta["n_rec2_scaled"] = int(np.sum(m2))
    elif arm == "I2_No_SST_PV_Mutual":
        mask = (in_pv_pre & in_sst_post) | (in_sst_pre & in_pv_post)
        w[mask] = 0.0
        meta["n_edges_zeroed"] = int(np.sum(mask))
    elif arm == "I3_No_VIP_Disinhib":
        mask = in_vip_pre & (in_sst_post | in_pv_post)
        w[mask] = 0.0
        meta["n_edges_zeroed"] = int(np.sum(mask))
    else:
        raise ValueError(f"Unknown LANSA-P17c arm: {arm!r}")

    sp["edge_weight_nS"] = w
    meta["tau_pv_ms"] = float(sp["receptor_tau_ms"][1])
    meta["tau_sst_ms"] = float(sp["receptor_tau_ms"][2])
    return sp, meta


def paired_stats(vals_a: list[float], vals_b: list[float]) -> dict[str, float]:
    d = np.asarray(vals_a, dtype=np.float64) - np.asarray(vals_b, dtype=np.float64)
    n = int(d.size)
    mean = float(np.mean(d))
    sd = float(np.std(d, ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0
    tc = T_CRIT_DF4 if n == 5 else 1.96
    dz = float(mean / sd) if sd > 1e-15 else 0.0
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "se": se,
        "ci95_lo": float(mean - tc * se),
        "ci95_hi": float(mean + tc * se),
        "dz": dz,
        "excludes_zero": bool((mean - tc * se) > 0.0 or (mean + tc * se) < 0.0),
    }


def classify_p17c_verdict(contrasts: dict[str, dict[str, Any]]) -> str:
    """Frozen verdict rule from docs/programme/SPEC_LANSA_P17C_CAUSAL_ABLATION.md."""
    c1_th = contrasts["C1_Kin_vs_Base"]["pv_sst_pair_frac_theta"]
    c2_th = contrasts["C2_NoMutInh_vs_Base"]["pv_sst_pair_frac_theta"]
    c3_th = contrasts["C3_NoVIP_vs_Base"]["pv_sst_pair_frac_theta"]
    c2_spk = contrasts["C2_NoMutInh_vs_Base"]["spk_cos_PV_SST_theta"]

    c1_sig = c1_th["ci95_hi"] < 0.0
    c2_sig = c2_th["ci95_hi"] < 0.0
    c3_sig = c3_th["ci95_hi"] < 0.0
    n_sig = int(c1_sig) + int(c2_sig) + int(c3_sig)

    if c2_sig and (c2_spk["ci95_lo"] > 0.0) and (not c1_sig) and (not c3_sig):
        return "MUTUAL_INHIBITION_CONFIRMED"
    if c1_sig and (not c2_sig or abs(c1_th["mean"]) > abs(c2_th["mean"])) and n_sig == 1:
        return "KINETICS_DOMINANT"
    if c3_sig and (not c2_sig or abs(c3_th["mean"]) > abs(c2_th["mean"])) and n_sig == 1:
        return "VIP_DISINHIBITION_DOMINANT"
    if n_sig >= 2:
        return "MULTI_MECHANISM_OR_MIXED"
    return "NULL_OR_INCONCLUSIVE"


def run_single_seed(seed: int, allow_cpu: bool = False) -> None:
    import jax
    from run_lansa_p1_unified_circuit_and_ephaptic import _JIT_SCAN_P1_CACHE
    from run_lansa_p5_full_programme import calibrate_rate_matched_drive
    from run_lansa_p6_exact_spatial_and_ablation import build_p6_spec
    from run_lansa_p8_scientific_closure import build_exact_lsa_4490_kernels
    from run_lansa_p12_interareal_theta import _compute_v1_lfp_full, _verify_runtime_provenance
    from run_lansa_p17a_pairwise_phase_dipole import decompose_6pair_phase_dipole
    from run_lansa_p17b_phase_dipole_n5 import compute_oscillation_peaks, compute_sst_vip_and_spike_phase_budget
    from run_lansa_realizability_audit_and_spiking_transfer import CHANNELS, FREQS
    from run_scz_h0_h3_healthy_gamma import (
        DT_MS,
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
    f_w = np.fft.rfftfreq(1000, d=0.001)
    idx_f_proto = np.array([int(np.argmin(np.abs(f_w - fq))) for fq in FREQS], dtype=np.int64)
    idx_f_fine = np.array([int(np.argmin(np.abs(f_w - fq))) for fq in FREQS_FINE], dtype=np.int64)
    stim_spont, _ = _make_nonoscillatory_stim(sp_base, "H0_Spontaneous", seed=seed, n_ms=int(round(DURATION_MS)))

    arms_out: dict[str, Any] = {}
    arm_meta: dict[str, Any] = {}
    for arm in ARMS:
        sp_arm, meta = build_p17c_arm_spec(sp_base, arm)
        arm_meta[arm] = meta
        ext_hz = calibrate_rate_matched_drive(sp_arm, n_iters=6)
        i5_all, sp_eval, rates = _run_sim(sp_arm, ext_hz, all_e_idx, seed, stim_spont)

        dec = decompose_6pair_phase_dipole(i5_all, K_fine, idx_f_fine, FREQS_FINE, CHANNELS)
        lfp = _compute_v1_lfp_full(i5_all, K_std, idx_f_proto)
        sv = compute_sst_vip_and_spike_phase_budget(sp_eval, sp_arm, idx_f_fine, FREQS_FINE, dt_ms=DT_MS)
        osc = compute_oscillation_peaks(i5_all, K_fine, idx_f_fine, FREQS_FINE, CHANNELS)

        arms_out[arm] = {
            "pv_sst_pair_frac_theta": float(dec["bands"]["theta"]["pair_frac"]["PV__SST_VIP"]),
            "pv_sst_pair_frac_ab": float(dec["bands"]["ab"]["pair_frac"]["PV__SST_VIP"]),
            "pv_sst_abs_cross_theta": float(dec["bands"]["theta"]["pair_frac"]["PV__SST_VIP"] * dec["bands"]["theta"]["total_power"]),
            "pv_sst_abs_cross_ab": float(dec["bands"]["ab"]["pair_frac"]["PV__SST_VIP"] * dec["bands"]["ab"]["total_power"]),
            "spk_cos_PV_SST_theta": float(sv["theta"]["spk_cos_PV_SST"]),
            "spk_cos_PV_SST_ab": float(sv["ab"]["spk_cos_PV_SST"]),
            "spk_cos_PV_SST_high_beta": float(sv["high_beta"]["spk_cos_PV_SST"]),
            "rec_cos_PV_SST_theta": float(sv["theta"]["rec_cos_PV_SST"]),
            "rec_cos_PV_SST_ab": float(sv["ab"]["rec_cos_PV_SST"]),
            "delta_th_minus_ab_log10": float(lfp["delta_th_minus_ab_log10"]),
            "r_th": float(lfp["r_th"]),
            "r_gm40": float(lfp["r_gm40"]),
            "ssim_100": float(lfp["ssim_100"]),
            "sup_theta_peak_db": float(osc["sup_theta_peak_db"]),
            "max_closure_rel_err": float(dec["max_closure_rel_err"]),
            "rates": {k: float(v) for k, v in rates.items()},
        }
        del i5_all, sp_eval, sp_arm
        _JIT_SCAN_P1_CACHE.clear()
        jax.clear_caches()
        gc.collect()
        a = arms_out[arm]
        print(
            f"[LANSA-P17c s{seed}] {arm:26s} PV-SST: th={a['pv_sst_pair_frac_theta']:+.3f} "
            f"ab={a['pv_sst_pair_frac_ab']:+.3f} spk_th={a['spk_cos_PV_SST_theta']:+.3f} "
            f"d_th_ab={a['delta_th_minus_ab_log10']:+.3f} S_E={rates['S_E']:.2f}Hz | rss={_peak_rss_mib():.0f}MiB",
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
    print(f"[LANSA-P17c s{seed}] DONE in {ckpt['elapsed_s']:.1f}s | peak_rss={ckpt['peak_rss_mib']:.0f} MiB", flush=True)


def _plot_p17c(payload: dict[str, Any]) -> None:
    arm_sum = payload["arm_summary"]
    contrasts = payload["contrasts"]
    short = ["I0\nBase", "I1\nUnifKin", "I2\nNoMutInh", "I3\nNoVIP"]
    x = np.arange(len(ARMS))

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=180)

    # Panel A: PV-SST cross-power fraction in theta vs alpha/beta
    ax = axes[0]
    w = 0.35
    th_m = [arm_sum[a]["pv_sst_pair_frac_theta"]["mean"] for a in ARMS]
    th_sd = [arm_sum[a]["pv_sst_pair_frac_theta"]["sd"] for a in ARMS]
    ab_m = [arm_sum[a]["pv_sst_pair_frac_ab"]["mean"] for a in ARMS]
    ab_sd = [arm_sum[a]["pv_sst_pair_frac_ab"]["sd"] for a in ARMS]
    ax.bar(x - w / 2, th_m, w, yerr=th_sd, capsize=3, label="Theta (4-8 Hz)", color="#4c78a8")
    ax.bar(x + w / 2, ab_m, w, yerr=ab_sd, capsize=3, label="Alpha/Beta (10-30 Hz)", color="#e45756")
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=9)
    ax.set_ylabel("PV–SST cross-power fraction (mean ± SD)")
    ax.set_title("A. Causal Ablation on PV–SST Interference (n=5)")
    ax.legend(fontsize=8, loc="best", frameon=False)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Spiking S_PV–S_SST phase cosine in theta vs high-beta
    ax = axes[1]
    s_th = [arm_sum[a]["spk_cos_PV_SST_theta"]["mean"] for a in ARMS]
    s_hb = [arm_sum[a]["spk_cos_PV_SST_high_beta"]["mean"] for a in ARMS]
    ax.bar(x - w / 2, s_th, w, label="Spiking cos(phi) theta", color="#4c78a8")
    ax.bar(x + w / 2, s_hb, w, label="Spiking cos(phi) high-beta", color="#f58518")
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=9)
    ax.set_ylabel("Spiking phase cosine cos(phi)")
    ax.set_title("B. Spiking S_PV–S_SST Coordination (n=5)")
    ax.legend(fontsize=8, loc="best", frameon=False)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Paired contrasts on pv_sst_pair_frac_theta (95% t-CI)
    ax = axes[2]
    ck = ["C1_Kin_vs_Base", "C2_NoMutInh_vs_Base", "C3_NoVIP_vs_Base", "C4_NoMutInh_vs_Kin"]
    cl = ["C1: I1-I0\n(UnifKin)", "C2: I2-I0\n(NoMutInh)", "C3: I3-I0\n(NoVIP)", "C4: I2-I1\n(MutInh vs Kin)"]
    means = [contrasts[k]["pv_sst_pair_frac_theta"]["mean"] for k in ck]
    errs = [
        [contrasts[k]["pv_sst_pair_frac_theta"]["mean"] - contrasts[k]["pv_sst_pair_frac_theta"]["ci95_lo"] for k in ck],
        [contrasts[k]["pv_sst_pair_frac_theta"]["ci95_hi"] - contrasts[k]["pv_sst_pair_frac_theta"]["mean"] for k in ck],
    ]
    yc = np.arange(len(ck))
    ax.errorbar(means, yc, xerr=errs, fmt="o", color="#222222", ecolor="#d62728", capsize=4, lw=1.6)
    ax.axvline(0.0, color="black", ls="--", lw=0.9)
    ax.set_yticks(yc)
    ax.set_yticklabels(cl, fontsize=8.5)
    ax.set_xlabel(r"Paired $\Delta$ PV–SST $\theta$ cross frac (95% t-CI)")
    ax.set_title(f"C. Contrasts [{payload['verdict']}]")
    ax.grid(axis="x", alpha=0.25)

    plt.tight_layout()
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, dpi=180, bbox_inches="tight")
    plt.close(fig)


def aggregate_checkpoints(seeds: list[int]) -> dict[str, Any]:
    ckpts = [json.loads((CKPT_DIR / f"seed_{s}.json").read_text()) for s in seeds]
    scalar_keys = [
        "pv_sst_pair_frac_theta",
        "pv_sst_pair_frac_ab",
        "pv_sst_abs_cross_theta",
        "pv_sst_abs_cross_ab",
        "spk_cos_PV_SST_theta",
        "spk_cos_PV_SST_ab",
        "spk_cos_PV_SST_high_beta",
        "rec_cos_PV_SST_theta",
        "rec_cos_PV_SST_ab",
        "delta_th_minus_ab_log10",
        "r_th",
        "r_gm40",
        "ssim_100",
        "sup_theta_peak_db",
    ]
    arm_summary: dict[str, Any] = {}
    for arm in ARMS:
        arm_summary[arm] = {
            k: {
                "mean": float(np.mean([c["arms"][arm][k] for c in ckpts])),
                "sd": float(np.std([c["arms"][arm][k] for c in ckpts], ddof=1)) if len(ckpts) > 1 else 0.0,
                "values": [float(c["arms"][arm][k]) for c in ckpts],
            }
            for k in scalar_keys
        }
        arm_summary[arm]["rates_mean"] = {
            pop: float(np.mean([c["arms"][arm]["rates"][pop] for c in ckpts]))
            for pop in ckpts[0]["arms"][arm]["rates"]
        }

    contrast_pairs = {
        "C1_Kin_vs_Base": ("I1_Uniform_PV_SST_Kinetics", "I0_Baseline"),
        "C2_NoMutInh_vs_Base": ("I2_No_SST_PV_Mutual", "I0_Baseline"),
        "C3_NoVIP_vs_Base": ("I3_No_VIP_Disinhib", "I0_Baseline"),
        "C4_NoMutInh_vs_Kin": ("I2_No_SST_PV_Mutual", "I1_Uniform_PV_SST_Kinetics"),
    }
    contrasts: dict[str, Any] = {}
    for cname, (a, b) in contrast_pairs.items():
        contrasts[cname] = {
            k: paired_stats([c["arms"][a][k] for c in ckpts], [c["arms"][b][k] for c in ckpts])
            for k in (
                "pv_sst_pair_frac_theta",
                "pv_sst_pair_frac_ab",
                "spk_cos_PV_SST_theta",
                "rec_cos_PV_SST_theta",
                "delta_th_minus_ab_log10",
                "r_th",
                "r_gm40",
            )
        }

    # Exact parity check against LANSA-P17b R0_Baseline on shared seeds
    p17b_parity_err = None
    if P17B_JSON.exists():
        p17b = json.loads(P17B_JSON.read_text())
        p17b_vals = p17b["summary"]["R0_Baseline"]["geometries"]["LSA_Pia"]["theta"]["pv_sst_pair_frac"]["values"]
        p17c_vals = arm_summary["I0_Baseline"]["pv_sst_pair_frac_theta"]["values"]
        n_cmp = min(len(p17b_vals), len(p17c_vals))
        p17b_parity_err = float(max(abs(p17b_vals[i] - p17c_vals[i]) for i in range(n_cmp)))

    verdict = classify_p17c_verdict(contrasts)
    max_closure = max(c["arms"][arm]["max_closure_rel_err"] for c in ckpts for arm in ARMS)
    payload = {
        "study": "LANSA-P17c",
        "spec": "docs/programme/SPEC_LANSA_P17C_CAUSAL_ABLATION.md",
        "seeds": seeds,
        "n_seeds": len(seeds),
        "provenance": ckpts[0]["provenance"],
        "arm_meta": ckpts[0]["arm_meta"],
        "p17b_parity_max_err": p17b_parity_err,
        "max_closure_rel_err": float(max_closure),
        "max_kcl_err": float(max(c["max_kcl_err"] for c in ckpts)),
        "max_peak_rss_mib": float(max(c["peak_rss_mib"] for c in ckpts)),
        "arm_summary": arm_summary,
        "contrasts": contrasts,
        "verdict": verdict,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n")
    _plot_p17c(payload)
    print(f"[LANSA-P17c] Aggregated n={len(seeds)} | verdict={verdict} | parity={p17b_parity_err} | max_rss={payload['max_peak_rss_mib']:.0f} MiB", flush=True)
    return payload


def run_all_seeds_isolated(seeds: list[int], allow_cpu: bool = False, force: bool = False) -> dict[str, Any]:
    for s in seeds:
        ckpt = CKPT_DIR / f"seed_{s}.json"
        if ckpt.exists() and not force:
            print(f"[LANSA-P17c] Reusing existing checkpoint {ckpt}", flush=True)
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
        print(f"[LANSA-P17c] Launching isolated queued seed {s}...", flush=True)
        res = subprocess.run(cmd, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"LANSA-P17c seed {s} failed with exit code {res.returncode}")
    return aggregate_checkpoints(seeds)


def main() -> None:
    ap = argparse.ArgumentParser(description="LANSA-P17c: Discriminating Causal Ablation (n=5)")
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
