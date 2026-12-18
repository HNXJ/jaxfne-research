#!/usr/bin/env python3
"""LANSA-P18: Matched Version & Configuration Attribution of the 0.5.8 -> 0.5.17 Baseline Shift.

Decomposes the observed finite-LSA localized baseline difference between LANSA P8 (JaxFNE 0.5.8:
r_gamma40=+0.246, SSIM_100=+0.310, r_ab=+0.919) and LANSA P16 (JaxFNE 0.5.17: r_gamma40=+0.434,
SSIM_100=+0.367, r_ab=+0.927) across 4 matched conditions on jaxfne==0.5.17 (seeds [1001..1003]):
  - S0_P8_ExactConfig_0517: build_p6_spec(seed=1), n_iters=8, _exact_with_map_metrics
      -> isolates pure engine-version shift (0.5.8 -> 0.5.17)
  - S1_PerSeedWiring_n8:    build_p6_spec(seed=s), n_iters=8, _exact_with_map_metrics
      -> isolates fixed (seed=1) vs per-seed wiring realization
  - S2_PerSeedWiring_n6:    build_p6_spec(seed=s), n_iters=6, _exact_with_map_metrics
      -> isolates homeostatic calibration iterations (8 -> 6)
  - S3_P16_MetricConv:      S2 evaluated via _compute_v1_lfp_full (max-norm vs z-scored r_gm40)
      -> isolates metric normalization convention

Runs isolated via /home/hamm/.cache/claude-tmp/gpu_queue_run.py.
Output: results/lansa_divergence/lansa_p18_shift_attribution_v1.json
"""
from __future__ import annotations

import argparse
import gc
import json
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

OUT_JSON = ROOT / "results" / "lansa_divergence" / "lansa_p18_shift_attribution_v1.json"
GPU_QUEUE_WRAPPER = pathlib.Path("/home/hamm/.cache/claude-tmp/gpu_queue_run.py")
SEEDS = [1001, 1002, 1003]

# Archived P8 (JaxFNE 0.5.8, seeds 1001..1003) baseline reference from lansa_p8_scientific_closure_v1.json
P8_REF_058 = {"r_ab": 0.919, "r_gm40": 0.246, "ssim_100": 0.310}


def _peak_rss_mib() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def run_worker(allow_cpu: bool = False) -> None:
    import jax
    from jomission.laminar import emergence_adex as em
    from run_lansa_p1_unified_circuit_and_ephaptic import _JIT_SCAN_P1_CACHE
    from run_lansa_p5_full_programme import calibrate_rate_matched_drive
    from run_lansa_p6_exact_spatial_and_ablation import build_p6_spec
    from run_lansa_p7_mechanistic_dissection import _exact_with_map_metrics
    from run_lansa_p8_scientific_closure import _simulate_4490, build_exact_lsa_4490_kernels
    from run_lansa_p12_interareal_theta import _compute_v1_lfp_full, _verify_runtime_provenance
    from run_lansa_realizability_audit_and_spiking_transfer import FREQS

    t0 = time.time()
    prov = _verify_runtime_provenance(allow_cpu=allow_cpu)
    f_w = np.fft.rfftfreq(1000, d=0.001)
    idx_f_proto = np.array([int(np.argmin(np.abs(f_w - fq))) for fq in FREQS], dtype=np.int64)

    conds: dict[str, dict[str, list[float]]] = {
        k: {"r_ab": [], "r_gm40": [], "ssim_100": []}
        for k in ("S0_P8_ExactConfig_0517", "S1_PerSeedWiring_n8", "S2_PerSeedWiring_n6", "S3_P16_MetricConv")
    }

    # S0: exact P8 config (wiring seed=1, n_iters=8)
    sp1, x1, y1, z1 = build_p6_spec(sigma_xy_mm=0.20, intralaminar_pv=True, delay_mode="3d", seed=1)
    all_e_1, K1, _, _ = build_exact_lsa_4490_kernels(x1, y1, z1, sp1, rho_excl_mm=0.030)
    n_e_1 = tuple(int(sp1["pop_slices"][f"{l}_E"].stop - sp1["pop_slices"][f"{l}_E"].start) for l in em.LAYERS)
    ext_s0 = calibrate_rate_matched_drive(sp1, n_iters=8)
    for s in SEEDS:
        i5, _, _, _ = _simulate_4490(sp1, ext_s0, all_e_1, s, alpha_eph=1.0)
        m = _exact_with_map_metrics(i5, K1, n_e_1, idx_f_proto)["scores_exact"]
        conds["S0_P8_ExactConfig_0517"]["r_ab"].append(float(m["r_ab"]))
        conds["S0_P8_ExactConfig_0517"]["r_gm40"].append(float(m["r_gm40"]))
        conds["S0_P8_ExactConfig_0517"]["ssim_100"].append(float(m["ssim_100"]))
        del i5
    _JIT_SCAN_P1_CACHE.clear()
    jax.clear_caches()
    gc.collect()

    # S1, S2, S3: per-seed wiring (seed=s)
    for s in SEEDS:
        sps, xs, ys, zs = build_p6_spec(sigma_xy_mm=0.20, intralaminar_pv=True, delay_mode="3d", seed=s)
        all_e_s, Ks, _, _ = build_exact_lsa_4490_kernels(xs, ys, zs, sps, rho_excl_mm=0.030)
        n_e_s = tuple(int(sps["pop_slices"][f"{l}_E"].stop - sps["pop_slices"][f"{l}_E"].start) for l in em.LAYERS)

        ext_n8 = calibrate_rate_matched_drive(sps, n_iters=8)
        i5_n8, _, _, _ = _simulate_4490(sps, ext_n8, all_e_s, s, alpha_eph=1.0)
        m1 = _exact_with_map_metrics(i5_n8, Ks, n_e_s, idx_f_proto)["scores_exact"]
        conds["S1_PerSeedWiring_n8"]["r_ab"].append(float(m1["r_ab"]))
        conds["S1_PerSeedWiring_n8"]["r_gm40"].append(float(m1["r_gm40"]))
        conds["S1_PerSeedWiring_n8"]["ssim_100"].append(float(m1["ssim_100"]))
        del i5_n8

        ext_n6 = calibrate_rate_matched_drive(sps, n_iters=6)
        i5_n6, _, _, _ = _simulate_4490(sps, ext_n6, all_e_s, s, alpha_eph=1.0)
        m2 = _exact_with_map_metrics(i5_n6, Ks, n_e_s, idx_f_proto)["scores_exact"]
        conds["S2_PerSeedWiring_n6"]["r_ab"].append(float(m2["r_ab"]))
        conds["S2_PerSeedWiring_n6"]["r_gm40"].append(float(m2["r_gm40"]))
        conds["S2_PerSeedWiring_n6"]["ssim_100"].append(float(m2["ssim_100"]))

        m3 = _compute_v1_lfp_full(i5_n6, Ks, idx_f_proto)
        conds["S3_P16_MetricConv"]["r_ab"].append(float(m3["r_ab"]))
        conds["S3_P16_MetricConv"]["r_gm40"].append(float(m3["r_gm40"]))
        conds["S3_P16_MetricConv"]["ssim_100"].append(float(m3["ssim_100"]))
        del i5_n6
        _JIT_SCAN_P1_CACHE.clear()
        jax.clear_caches()
        gc.collect()

    summary = {}
    for cname, d in conds.items():
        summary[cname] = {
            k: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)), "values": v}
            for k, v in d.items()
        }

    attribution = {
        "delta_engine_058_to_0517": {
            k: float(summary["S0_P8_ExactConfig_0517"][k]["mean"] - P8_REF_058[k]) for k in ("r_ab", "r_gm40", "ssim_100")
        },
        "delta_wiring_seed1_to_perseed": {
            k: float(summary["S1_PerSeedWiring_n8"][k]["mean"] - summary["S0_P8_ExactConfig_0517"][k]["mean"]) for k in ("r_ab", "r_gm40", "ssim_100")
        },
        "delta_calib_n8_to_n6": {
            k: float(summary["S2_PerSeedWiring_n6"][k]["mean"] - summary["S1_PerSeedWiring_n8"][k]["mean"]) for k in ("r_ab", "r_gm40", "ssim_100")
        },
        "delta_metric_conv": {
            k: float(summary["S3_P16_MetricConv"][k]["mean"] - summary["S2_PerSeedWiring_n6"][k]["mean"]) for k in ("r_ab", "r_gm40", "ssim_100")
        },
    }

    payload = {
        "study": "LANSA-P18-ShiftAttribution",
        "seeds": SEEDS,
        "provenance": prov,
        "p8_ref_058": P8_REF_058,
        "summary": summary,
        "attribution": attribution,
        "elapsed_s": float(time.time() - t0),
        "peak_rss_mib": _peak_rss_mib(),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n")
    for cname, s in summary.items():
        print(f"[LANSA-P18] {cname:24s} r_ab={s['r_ab']['mean']:+.3f} r_gm40={s['r_gm40']['mean']:+.3f} ssim={s['ssim_100']['mean']:+.3f}", flush=True)
    print(f"[LANSA-P18] DONE in {payload['elapsed_s']:.1f}s | peak_rss={payload['peak_rss_mib']:.0f} MiB", flush=True)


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
        raise RuntimeError(f"LANSA-P18 worker failed: {res.returncode}")


if __name__ == "__main__":
    main()
