#!/usr/bin/env python3
"""SCZ-M3c: Symmetric 2x2 Edge-Scope Reconciliation & 0.5.8 -> 0.5.17 Version Bridge (n=3).

Part A (Engine-Version Comparability on jaxfne==0.5.17 vs archived 0.5.8 SCZ-H0-H3):
  - Runs H0_Spontaneous, H1_DC_Step, H3_PV50_RM, H3_SST50_RM on seeds [1001..1003]
    in jaxfne==0.5.17 to verify invariance of broadband gamma amplification and PV vs SST specificity.

Part B (Symmetric 2x2 Edge-Scope Reconciliation for SCZ-M3b):
  - Runs D1_G05_AllOut (halving ALL outgoing S_PV edges, matching D05_G2_CompLoss) and
    D05_G2_EPVOnly (doubling ONLY S_PV -> {S_E, S_PV}, matching D1_G05_EfficacyLoss)
    on seeds [1001..1003] to verify that mean-conductance dominance and the closed-loop
    N x g coherence interaction hold under strictly symmetric edge scope.

Runs isolated via /home/hamm/.cache/claude-tmp/gpu_queue_run.py.
Output: results/lansa_scz/scz_m3c_edge_scope_and_version_bridge_v1.json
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

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

OUT_JSON = ROOT / "results" / "lansa_scz" / "scz_m3c_edge_scope_and_version_bridge_v1.json"
GPU_QUEUE_WRAPPER = pathlib.Path("/home/hamm/.cache/claude-tmp/gpu_queue_run.py")
SEEDS = [1001, 1002, 1003]
T_CRIT_DF2 = 4.302652730


def _peak_rss_mib() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _paired_ci(a: list[float], b: list[float]) -> dict[str, float]:
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    m = float(np.mean(d))
    sd = float(np.std(d, ddof=1))
    se = sd / math.sqrt(d.size)
    return {
        "mean_diff": m,
        "sem": se,
        "ci95_lo": float(m - T_CRIT_DF2 * se),
        "ci95_hi": float(m + T_CRIT_DF2 * se),
        "dz": float(m / sd) if sd > 1e-15 else 0.0,
    }


def _build_arm(sp_base: dict[str, Any], arm: str) -> dict[str, Any]:
    sp = copy.deepcopy(sp_base)
    w = sp["edge_weight_nS"].copy()
    pre, post = sp["edge_pre"], sp["edge_post"]
    s_e, s_pv, s_sst = sp["pop_slices"]["S_E"], sp["pop_slices"]["S_PV"], sp["pop_slices"]["S_SST"]
    in_pv_pre = (pre >= s_pv.start) & (pre < s_pv.stop)
    in_pv_post = (post >= s_pv.start) & (post < s_pv.stop)
    in_e_post = (post >= s_e.start) & (post < s_e.stop)
    in_sst_pre = (pre >= s_sst.start) & (pre < s_sst.stop)
    n_full = int(s_pv.stop - s_pv.start)
    mid = s_pv.start + n_full // 2

    if arm == "Healthy":
        pass
    elif arm == "H3_PV50_RM":
        w[in_pv_pre & (in_e_post | in_pv_post)] *= 0.50
    elif arm == "H3_SST50_RM":
        w[in_sst_pre & in_e_post] *= 0.50
    elif arm == "D1_G05_AllOut":
        w[in_pv_pre] *= 0.50
    elif arm == "D05_G2_EPVOnly":
        alive_pre = (pre >= s_pv.start) & (pre < mid)
        dead_pre = (pre >= mid) & (pre < s_pv.stop)
        dead_post = (post >= mid) & (post < s_pv.stop)
        w[dead_pre | dead_post] = 0.0
        w[alive_pre & (in_e_post | in_pv_post)] *= 2.0
        sp["pop_slices"]["S_PV"] = slice(s_pv.start, mid)
    else:
        raise ValueError(arm)
    sp["edge_weight_nS"] = w
    return sp


def run_worker(allow_cpu: bool = False) -> None:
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
    f_w = np.fft.rfftfreq(1000, d=0.001)
    idx_f_proto = np.array([int(np.argmin(np.abs(f_w - fq))) for fq in FREQS], dtype=np.int64)
    idx_f_fine = np.array([int(np.argmin(np.abs(f_w - fq))) for fq in FREQS_FINE], dtype=np.int64)

    arms = ("Healthy", "H3_PV50_RM", "H3_SST50_RM", "D1_G05_AllOut", "D05_G2_EPVOnly")
    recs: dict[str, dict[str, list[float]]] = {
        a: {"r_gm40": [], "ssim_100": [], "S_epv_gamma_coh": [], "sup_gamma_raw": [], "sup_f_cross_gamma": [], "S_E_hz": [], "S_PV_hz": []}
        for a in arms
    }
    spont_gamma: list[float] = []

    for s in SEEDS:
        sp_base, x_pos, y_pos, z_pos = build_p6_spec(sigma_xy_mm=0.20, intralaminar_pv=True, delay_mode="3d", seed=s)
        all_e_idx, K_std, _, _ = build_exact_lsa_4490_kernels(x_pos, y_pos, z_pos, sp_base, rho_excl_mm=0.030)
        K_fine, _ = _build_lsa_kernels_for_freqs(x_pos, y_pos, z_pos, sp_base, FREQS_FINE, rho_excl_mm=0.030)
        n_e_layers = tuple(int(sp_base["pop_slices"][f"{l}_E"].stop - sp_base["pop_slices"][f"{l}_E"].start) for l in em.LAYERS)
        stim_spont, _ = _make_nonoscillatory_stim(sp_base, "H0_Spontaneous", seed=s, n_ms=int(round(DURATION_MS)))
        stim_dc, _ = _make_nonoscillatory_stim(sp_base, "H1_DC_Step", seed=s, n_ms=int(round(DURATION_MS)))

        for arm in arms:
            sp_arm = _build_arm(sp_base, arm)
            ext_hz = calibrate_rate_matched_drive(sp_arm, n_iters=6)
            if arm == "Healthy":
                i5_sp, _, _ = _run_sim(sp_arm, ext_hz, all_e_idx, s, stim_spont)
                f_sp = _compute_fine_lfp_decomposition(i5_sp, K_fine, n_e_layers, idx_f_fine)
                spont_gamma.append(float(f_sp["fit_sup"]["gamma_mean_raw"]))
                del i5_sp
            i5, sp_eval, rates = _run_sim(sp_arm, ext_hz, all_e_idx, s, stim_dc)
            fine = _compute_fine_lfp_decomposition(i5, K_fine, n_e_layers, idx_f_fine)
            epv = _compute_epv_lag_and_coherence(sp_eval, sp_arm["pop_slices"], DT_MS)
            std_m = _exact_with_map_metrics(i5, K_std, n_e_layers, idx_f_proto)["scores_exact"]
            recs[arm]["r_gm40"].append(float(std_m["r_gm40"]))
            recs[arm]["ssim_100"].append(float(std_m["ssim_100"]))
            recs[arm]["S_epv_gamma_coh"].append(float(epv["S_epv_gamma_coherence"]))
            recs[arm]["sup_gamma_raw"].append(float(fine["fit_sup"]["gamma_mean_raw"]))
            recs[arm]["sup_f_cross_gamma"].append(float(fine["sup_f_cross_gamma"]))
            recs[arm]["S_E_hz"].append(float(rates["S_E"]))
            recs[arm]["S_PV_hz"].append(float(rates["S_PV"]))
            del i5, sp_eval, sp_arm
            _JIT_SCAN_P1_CACHE.clear()
            jax.clear_caches()
            gc.collect()
        print(f"[SCZ-M3c s{s}] DONE | rss={_peak_rss_mib():.0f} MiB", flush=True)

    summary = {
        a: {k: {"mean": float(np.mean(v)), "sem": float(np.std(v, ddof=1) / math.sqrt(len(v))), "values": v} for k, v in d.items()}
        for a, d in recs.items()
    }
    h1_pct = float(100.0 * (np.mean(recs["Healthy"]["sup_gamma_raw"]) - np.mean(spont_gamma)) / np.mean(spont_gamma))
    contrasts = {
        "H3_PV_minus_SST_0517": {
            k: _paired_ci(recs["H3_PV50_RM"][k], recs["H3_SST50_RM"][k]) for k in ("r_gm40", "ssim_100", "S_epv_gamma_coh")
        },
        "Symm_AllOut_minus_EPVOnly_G05": {
            k: _paired_ci(recs["D1_G05_AllOut"][k], recs["H3_PV50_RM"][k]) for k in ("r_gm40", "ssim_100", "S_epv_gamma_coh")
        },
        "Symm_D05G2_EPVOnly_minus_Healthy": {
            k: _paired_ci(recs["D05_G2_EPVOnly"][k], recs["Healthy"][k]) for k in ("r_gm40", "ssim_100", "S_epv_gamma_coh")
        },
    }
    payload = {
        "study": "SCZ-M3c-EdgeScope-And-VersionBridge",
        "seeds": SEEDS,
        "provenance": prov,
        "h1_dc_gamma_amp_pct_0517": h1_pct,
        "summary": summary,
        "contrasts": contrasts,
        "elapsed_s": float(time.time() - t0),
        "peak_rss_mib": _peak_rss_mib(),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"[SCZ-M3c] H1 amp={h1_pct:+.1f}% | H3 PV-SST r_gm40={contrasts['H3_PV_minus_SST_0517']['r_gm40']['mean_diff']:+.3f} | AllOut-EPVOnly r_gm40={contrasts['Symm_AllOut_minus_EPVOnly_G05']['r_gm40']['mean_diff']:+.3f} | D05G2_EPVOnly-Healthy coh={contrasts['Symm_D05G2_EPVOnly_minus_Healthy']['S_epv_gamma_coh']['mean_diff']:+.3f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--allow-cpu", action="store_true")
    args = ap.parse_args()
    if args.worker:
        run_worker(allow_cpu=args.allow_cpu)
        return
    cmd = [sys.executable, str(GPU_QUEUE_WRAPPER), "--", sys.executable, str(pathlib.Path(__file__).resolve()), "--worker"]
    if args.allow_cpu:
        cmd.append("--allow-cpu")
    res = subprocess.run(cmd, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"SCZ-M3c worker failed: {res.returncode}")


if __name__ == "__main__":
    main()
