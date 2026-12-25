#!/usr/bin/env python3
"""Portable 10-seed reproducibility and +/-1% repeat-run check for LANSA on JaxFNE >= 0.5.19.

Evaluates the localized finite-LSA 5,000-neuron macaque V1 column (per-seed wiring,
n_iters=6 homeostatic calibration, 3D spatial decay sigma_xy=0.20 mm, intralaminar PV,
3D conduction delays, alpha_eph=1.0, rho_excl=0.030 mm) across 10 independent seeds
(default: 1001..1010) and repeats seed 1001 to verify per-seed repeat-run reproducibility
within +/-1% relative tolerance.

Usage:
    python works/lansa/info/reproduce_lansa_10seeds_0519.py \
        --out-json works/lansa/data/lansa_0519_10seed_reproducibility.json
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
    # Student t critical values for two-sided 95% CI (exact for df = 1..15)
    t_crit_map = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179}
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
        "values": [float(x) for x in arr],
    }


def _rel_diff(a: float, b: float) -> float:
    denom = max(abs(a), abs(b), 1e-12)
    return abs(a - b) / denom


def run_seed(seed: int, n_iters: int, idx_f_proto: np.ndarray) -> dict[str, float]:
    import jax
    from jomission.laminar import emergence_adex as em
    from run_lansa_p1_unified_circuit_and_ephaptic import _JIT_SCAN_P1_CACHE
    from run_lansa_p5_full_programme import calibrate_rate_matched_drive
    from run_lansa_p6_exact_spatial_and_ablation import build_p6_spec
    from run_lansa_p7_mechanistic_dissection import _exact_with_map_metrics
    from run_lansa_p8_scientific_closure import _simulate_4490, build_exact_lsa_4490_kernels

    t0 = time.time()
    spec, x, y, z = build_p6_spec(sigma_xy_mm=0.20, intralaminar_pv=True, delay_mode="3d", seed=seed)
    all_e, kernels, _, _ = build_exact_lsa_4490_kernels(x, y, z, spec, rho_excl_mm=0.030)
    n_e = tuple(int(spec["pop_slices"][f"{l}_E"].stop - spec["pop_slices"][f"{l}_E"].start) for l in em.LAYERS)
    ext = calibrate_rate_matched_drive(spec, n_iters=n_iters)
    i5, _, _, _ = _simulate_4490(spec, ext, all_e, seed, alpha_eph=1.0)
    scores = _exact_with_map_metrics(i5, kernels, n_e, idx_f_proto)["scores_exact"]
    out = {
        "seed": int(seed),
        "r_ab": float(scores["r_ab"]),
        "r_gm40": float(scores["r_gm40"]),
        "ssim_100": float(scores["ssim_100"]),
        "wall_s": round(time.time() - t0, 2),
    }
    del i5
    _JIT_SCAN_P1_CACHE.clear()
    jax.clear_caches()
    gc.collect()
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="LANSA 10-seed reproducibility on JaxFNE >= 0.5.19.")
    parser.add_argument("--seeds", type=str, default="1001,1002,1003,1004,1005,1006,1007,1008,1009,1010")
    parser.add_argument("--n-iters", type=int, default=6)
    parser.add_argument("--repeat-tol", type=float, default=0.01, help="Relative tolerance for repeat-run check (default 1%%).")
    parser.add_argument("--no-repeat-check", action="store_true")
    parser.add_argument("--out-json", type=pathlib.Path, default=REPO_ROOT / "works" / "lansa" / "data" / "lansa_0519_10seed_reproducibility.json")
    args = parser.parse_args()

    jaxfne_ver = importlib.metadata.version("jaxfne")
    if _parse_ver(jaxfne_ver) < (0, 5, 19):
        raise SystemExit(f"ERROR: requires jaxfne >= 0.5.19, got {jaxfne_ver}")

    import jax
    from run_lansa_realizability_audit_and_spiking_transfer import FREQS

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    f_w = np.fft.rfftfreq(1000, d=0.001)
    idx_f_proto = np.array([int(np.argmin(np.abs(f_w - fq))) for fq in FREQS], dtype=np.int64)

    t_start = time.time()
    per_seed: list[dict[str, float]] = []
    for s in seeds:
        rec = run_seed(s, args.n_iters, idx_f_proto)
        print(f"seed={s} r_ab={rec['r_ab']:.4f} r_gm40={rec['r_gm40']:.4f} ssim_100={rec['ssim_100']:.4f} wall_s={rec['wall_s']}", flush=True)
        per_seed.append(rec)

    repeat_check: dict[str, Any] = {"enabled": not args.no_repeat_check}
    if not args.no_repeat_check and seeds:
        rep_seed = seeds[0]
        rep = run_seed(rep_seed, args.n_iters, idx_f_proto)
        base = per_seed[0]
        diffs = {m: _rel_diff(base[m], rep[m]) for m in ("r_ab", "r_gm40", "ssim_100")}
        passed = all(d <= args.repeat_tol for d in diffs.values())
        repeat_check.update({
            "seed": rep_seed,
            "tolerance_rel": float(args.repeat_tol),
            "run1": base,
            "run2": rep,
            "max_rel_diff": float(max(diffs.values())),
            "rel_diffs": diffs,
            "passed": bool(passed),
        })
        print(f"repeat_check seed={rep_seed} max_rel_diff={repeat_check['max_rel_diff']:.6f} passed={passed}", flush=True)

    payload = {
        "schema": "lansa.reproducibility_10seed.v1",
        "jaxfne_version": jaxfne_ver,
        "jax_backend": jax.default_backend(),
        "config": {
            "n_neurons": 5000,
            "sigma_xy_mm": 0.20,
            "intralaminar_pv": True,
            "delay_mode": "3d",
            "alpha_eph": 1.0,
            "rho_excl_mm": 0.030,
            "n_iters": int(args.n_iters),
            "wiring": "per_seed",
        },
        "seeds": seeds,
        "per_seed": per_seed,
        "summary": {
            m: _stats([r[m] for r in per_seed])
            for m in ("r_ab", "r_gm40", "ssim_100")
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
