#!/usr/bin/env python3
"""Portable 10-seed reproducibility and +/-1% repeat-run check for LANSA-SCZ on JaxFNE >= 0.5.19.

Evaluates the core paired rate-matched PV-vs-SST perturbation contrast (`H3_Red_S_PV_50_RateMatched`
minus `H3_Red_S_SST_50_RateMatched`, stimulus DC step) in the 5,000-neuron macaque V1 column
(O1_LSA_excl0.030, non-oscillatory drive, zero fitting to SCZ outcomes) across 10 independent
seeds (default: 1001..1010), and repeats seed 1001 to verify per-seed repeat-run reproducibility
within +/-1% relative tolerance.

Usage:
    python works/lansa-scz/info/reproduce_scz_10seeds_0519.py \
        --out-json works/lansa-scz/data/scz_0519_10seed_reproducibility.json
"""
from __future__ import annotations

import argparse
import gc
import importlib.metadata
import json
import math
import pathlib
import resource
import sys
import time
from typing import Any

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))


def _parse_ver(v: str) -> tuple[int, ...]:
    parts = []
    for tok in v.split("+")[0].split("."):
        digits = "".join(ch for ch in tok if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts)


def _stats(vals: list[float]) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    n = int(arr.size)
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    sem = sd / math.sqrt(n) if n > 1 else 0.0
    t_crit_map = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}
    t_crit = t_crit_map.get(n - 1, 1.96)
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "sem": sem,
        "ci95_low": mean - t_crit * sem,
        "ci95_high": mean + t_crit * sem,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "cohen_dz": float(mean / sd) if sd > 1e-12 else 0.0,
        "values": [float(x) for x in arr],
    }


def _rel_diff(a: float, b: float) -> float:
    return abs(a - b) / max(abs(a), abs(b), 1e-12)


def main() -> int:
    parser = argparse.ArgumentParser(description="LANSA-SCZ 10-seed H3 PV-vs-SST reproducibility on JaxFNE >= 0.5.19.")
    parser.add_argument("--seeds", type=str, default="1001,1002,1003,1004,1005,1006,1007,1008,1009,1010")
    parser.add_argument("--repeat-tol", type=float, default=0.01, help="Relative tolerance for repeat-run check (default 1%%).")
    parser.add_argument("--no-repeat-check", action="store_true")
    parser.add_argument("--out-json", type=pathlib.Path, default=REPO_ROOT / "works" / "lansa-scz" / "data" / "scz_0519_10seed_reproducibility.json")
    args = parser.parse_args()

    jaxfne_ver = importlib.metadata.version("jaxfne")
    if _parse_ver(jaxfne_ver) < (0, 5, 19):
        raise SystemExit(f"ERROR: requires jaxfne >= 0.5.19, got {jaxfne_ver}")

    import jax
    import run_scz_h0_h3_healthy_gamma as sh3
    from run_lansa_p5_full_programme import calibrate_rate_matched_drive
    from run_lansa_p6_exact_spatial_and_ablation import build_p6_spec
    from run_lansa_p7_mechanistic_dissection import _exact_with_map_metrics
    from run_lansa_p8_scientific_closure import build_exact_lsa_4490_kernels
    from run_lansa_realizability_audit_and_spiking_transfer import FREQS

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    t_start = time.time()

    # Build fixed healthy template & rate-matched PV/SST perturbations (matching SCZ-H3)
    sp_base, x_pos, y_pos, z_pos = build_p6_spec(sigma_xy_mm=0.20, intralaminar_pv=True, delay_mode="3d", seed=1)
    n_e_layers = (int(sp_base["counts"]["S_E"]), int(sp_base["counts"]["M_E"]), int(sp_base["counts"]["D_E"]))
    f_w = np.fft.rfftfreq(1000, d=0.001)
    idx_f_proto = np.array([int(np.argmin(np.abs(f_w - fq))) for fq in FREQS], dtype=np.int64)
    idx_f_fine = np.array([int(np.argmin(np.abs(f_w - fq))) for fq in sh3.FREQS_FINE], dtype=np.int64)
    all_e_idx, K_lsa_proto, _, _ = build_exact_lsa_4490_kernels(x_pos, y_pos, z_pos, sp_base, rho_excl_mm=0.030)
    K_lsa_fine, _ = sh3._build_lsa_kernels_for_freqs(x_pos, y_pos, z_pos, sp_base, sh3.FREQS_FINE, rho_excl_mm=0.030)

    sp_pv = sh3._perturb_spec(sp_base, "H3_Red_S_PV_50_RateMatched")
    ext_pv = calibrate_rate_matched_drive(sp_pv, n_iters=6)
    sp_sst = sh3._perturb_spec(sp_base, "H3_Red_S_SST_50_RateMatched")
    ext_sst = calibrate_rate_matched_drive(sp_sst, n_iters=6)
    n_ms_tot = int(round(sh3.DURATION_MS))

    def _eval_one(sp_arm: dict[str, Any], ext_arm: dict[str, float], seed: int) -> dict[str, float]:
        stim, _ = sh3._make_nonoscillatory_stim(sp_arm, "H1_DC_Step", seed, n_ms_tot)
        i5, _, rates = sh3._run_sim(sp_arm, ext_arm, all_e_idx, seed, stim)
        rex = _exact_with_map_metrics(i5, K_lsa_proto, n_e_layers, idx_f_proto)
        fine = sh3._compute_fine_lfp_decomposition(i5, K_lsa_fine, n_e_layers, idx_f_fine)
        out = {
            "sup_deep_gamma_ratio": float(fine["sup_deep_gamma_ratio"]),
            "r_gm40": float(rex["scores_exact"]["r_gm40"]),
            "ssim_100": float(rex["scores_exact"]["ssim_100"]),
            "r_ab": float(rex["scores_exact"]["r_ab"]),
            "S_E_hz": float(rates["S_E"]),
            "M_E_hz": float(rates["M_E"]),
            "S_PV_hz": float(rates["S_PV"]),
        }
        del i5
        gc.collect()
        return out

    per_seed: list[dict[str, Any]] = []
    for s in seeds:
        t0 = time.time()
        pv_r = _eval_one(sp_pv, ext_pv, s)
        sst_r = _eval_one(sp_sst, ext_sst, s)
        delta = {
            m: float(pv_r[m] - sst_r[m])
            for m in ("sup_deep_gamma_ratio", "r_gm40", "ssim_100", "r_ab", "S_E_hz", "M_E_hz", "S_PV_hz")
        }
        row = {"seed": int(s), "pv_rm": pv_r, "sst_rm": sst_r, "pv_minus_sst": delta, "wall_s": round(time.time() - t0, 2)}
        per_seed.append(row)
        print(
            f"seed={s} dS/D_gm={delta['sup_deep_gamma_ratio']:+.4f} "
            f"dr_gm40={delta['r_gm40']:+.4f} dSSIM={delta['ssim_100']:+.4f} wall_s={row['wall_s']}",
            flush=True,
        )

    repeat_check: dict[str, Any] = {"enabled": not args.no_repeat_check}
    if not args.no_repeat_check and seeds:
        s0 = seeds[0]
        rep_pv = _eval_one(sp_pv, ext_pv, s0)
        rep_sst = _eval_one(sp_sst, ext_sst, s0)
        diffs = {}
        for m in ("sup_deep_gamma_ratio", "r_gm40", "ssim_100", "r_ab"):
            diffs[f"pv_rm.{m}"] = _rel_diff(per_seed[0]["pv_rm"][m], rep_pv[m])
            diffs[f"sst_rm.{m}"] = _rel_diff(per_seed[0]["sst_rm"][m], rep_sst[m])
        max_rd = float(max(diffs.values()))
        passed = max_rd <= args.repeat_tol
        repeat_check.update({
            "seed": s0,
            "tolerance_rel": float(args.repeat_tol),
            "rel_diffs": diffs,
            "max_rel_diff": max_rd,
            "passed": bool(passed),
        })
        print(f"repeat_check seed={s0} max_rel_diff={max_rd:.6f} passed={passed}", flush=True)

    payload = {
        "schema": "scz.reproducibility_10seed.v1",
        "jaxfne_version": jaxfne_ver,
        "jax_backend": jax.default_backend(),
        "contrast": "H3_Red_S_PV_50_RateMatched minus H3_Red_S_SST_50_RateMatched (H1_DC_Step)",
        "seeds": seeds,
        "per_seed": per_seed,
        "paired_pv_minus_sst_summary": {
            m: _stats([r["pv_minus_sst"][m] for r in per_seed])
            for m in ("sup_deep_gamma_ratio", "r_gm40", "ssim_100", "r_ab", "S_E_hz", "M_E_hz", "S_PV_hz")
        },
        "repeat_check": repeat_check,
        "total_wall_s": round(time.time() - t_start, 2),
        "peak_rss_mib": round(float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0, 2),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"WROTE {args.out_json} total_wall_s={payload['total_wall_s']} peak_rss_mib={payload['peak_rss_mib']}", flush=True)
    if repeat_check.get("enabled") and not repeat_check.get("passed", False):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
