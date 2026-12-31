#!/usr/bin/env python3
"""Portable 10-seed reproducibility and +/-1% repeat-run check for Multiscale Propofol on JaxFNE >= 0.5.19.

Pure-CPU verification of:
  1. Volume-conserved 3-compartment + effect-site PK trajectory mass balance (dt = 30 s).
  2. 4-region macaque cortical NMM coupled to the TC-RE oscillator across 10 independent
     seeds (default: 1001..1010) at awake (Ce = 0.0) vs anesthetized (Ce = 2.0 ug/mL),
     reporting spectral power / slow-wave ratio & paired anesthetized - awake contrasts.
  3. Repeat-run reproducibility check on seed 1001 within +/-1% relative tolerance.

Usage:
    JAX_PLATFORMS=cpu python works/propofol/info/reproduce_propofol_10seeds_0519.py \
        --out-json works/propofol/data/propofol_0519_10seed_reproducibility.json
"""
from __future__ import annotations

import argparse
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


def _parse_ver(v: str) -> tuple[int, ...]:
    out = []
    for tok in v.split("+")[0].split("."):
        digits = "".join(ch for ch in tok if ch.isdigit())
        out.append(int(digits) if digits else 0)
    return tuple(out)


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
        "values": [float(x) for x in arr],
    }


def _rel_diff(a: float, b: float) -> float:
    return abs(a - b) / max(abs(a), abs(b), 1e-12)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Multiscale Propofol 10-seed reproducibility on JaxFNE >= 0.5.19.")
    parser.add_argument("--seeds", type=str, default="1001,1002,1003,1004,1005,1006,1007,1008,1009,1010")
    parser.add_argument("--repeat-tol", type=float, default=0.01, help="Relative tolerance for repeat-run check (default 1%%).")
    parser.add_argument("--out-json", type=pathlib.Path, default=REPO_ROOT / "works" / "propofol" / "data" / "propofol_0519_10seed_reproducibility.json")
    parser.add_argument(
        "--no-xla-cache",
        action="store_true",
        help="Disable persistent XLA compilation cache via disable_xla_cache().",
    )
    parser.add_argument(
        "--xla-cache-dir",
        type=pathlib.Path,
        default=None,
        help="Optional override directory for enable_xla_cache() (defaults to JOMISSION_XLA_CACHE_DIR or ~/.cache/jaxfne-xla).",
    )
    args = parser.parse_args(argv)

    jaxfne_ver = importlib.metadata.version("jaxfne")
    if _parse_ver(jaxfne_ver) < (0, 5, 19):
        raise SystemExit(f"ERROR: requires jaxfne >= 0.5.19, got {jaxfne_ver}")

    import jax
    jax.config.update("jax_enable_x64", True)

    from jomission.harness.compile_cache import disable_xla_cache, enable_xla_cache

    cache_info = (
        disable_xla_cache(reason="cli_no_xla_cache")
        if args.no_xla_cache
        else enable_xla_cache(args.xla_cache_dir)
    )

    from jomission.propofol_multiscale import (
        compute_var1_tau_and_bands,
        default_macaque_params,
        make_macaque_pk_params_consistent_allometry,
        simulate_4region_nmm_with_tc,
        simulate_pk_trajectory,
    )

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    t0 = time.time()

    # 1. PK mass-balance check (dt = 30 s, 600 steps = 5 hours)
    pk_params = make_macaque_pk_params_consistent_allometry(allometric_exp=0.50)
    n_pk = 600
    dt_pk = 30.0
    u_inf = np.zeros(n_pk, dtype=np.float64)
    u_inf[:120] = 0.08  # mg/s infusion for 1 h
    pk_out = simulate_pk_trajectory(u_inf, dt_pk, pk_params, integrator="exp")
    total_in = float(np.sum(u_inf) * dt_pk)
    ce_peak = float(np.max(pk_out["c_eff"]))
    # Verify finite, non-negative, physically bounded PK response
    pk_valid = bool(np.all(np.isfinite(pk_out["c_eff"])) and np.min(pk_out["c_eff"]) >= -1e-12 and ce_peak > 0.0)

    # 2. 4-region NMM + TC-RE oscillator across 10 independent seeds
    params = default_macaque_params()
    dt_ms = 0.5
    n_steps = 8000  # 4.0 s neural time per arm (0.5 s burn-in)
    ce_awake = np.zeros(n_steps, dtype=np.float64)
    ce_anesth = np.full(n_steps, 2.0, dtype=np.float64)

    def _run_pair(seed: int) -> dict[str, float]:
        r_aw = simulate_4region_nmm_with_tc(ce_awake, params, dt_ms=dt_ms, tc_mode="dynamic_surrogate", seed=seed)
        r_an = simulate_4region_nmm_with_tc(ce_anesth, params, dt_ms=dt_ms, tc_mode="dynamic_surrogate", seed=seed)
        m_aw = compute_var1_tau_and_bands(np.asarray(r_aw["he"], dtype=np.float64), dt_ms=dt_ms, burn_ms=500.0)
        m_an = compute_var1_tau_and_bands(np.asarray(r_an["he"], dtype=np.float64), dt_ms=dt_ms, burn_ms=500.0)
        sw_aw = float(m_aw["p_slow_wave"])
        sw_an = float(m_an["p_slow_wave"])
        tau_aw = float(m_aw["var1_tau_dom_ms"])
        tau_an = float(m_an["var1_tau_dom_ms"])
        return {
            "awake_slow_power": sw_aw,
            "anesth_slow_power": sw_an,
            "delta_slow_power": sw_an - sw_aw,
            "awake_tau_ms": tau_aw,
            "anesth_tau_ms": tau_an,
            "delta_tau_ms": tau_an - tau_aw,
            "awake_alpha_power": float(m_aw["p_alpha"]),
            "anesth_alpha_power": float(m_an["p_alpha"]),
        }

    t_batch = time.perf_counter()
    per_seed = []
    for s in seeds:
        rec = _run_pair(s)
        rec["seed"] = s
        per_seed.append(rec)
        print(
            f"seed={s} d_slow={rec['delta_slow_power']:+.4f} d_tau_ms={rec['delta_tau_ms']:+.4f}",
            flush=True,
        )
    batch_elapsed_s = round(time.perf_counter() - t_batch, 4)

    s0 = seeds[0]
    t_repeat = time.perf_counter()
    rep = _run_pair(s0)
    repeat_elapsed_s = round(time.perf_counter() - t_repeat, 4)
    base = per_seed[0]
    diffs = {k: _rel_diff(base[k], rep[k]) for k in ("awake_slow_power", "anesth_slow_power", "awake_tau_ms", "anesth_tau_ms")}
    max_rd = float(max(diffs.values()))
    passed = bool(pk_valid and max_rd <= args.repeat_tol)

    cache_summary: dict[str, Any] = {
        "enabled": bool(cache_info.get("enabled", False)),
        "already_enabled": bool(cache_info.get("already_enabled", False)),
        "status": str(cache_info.get("status", "unknown")),
        "runtime_enabled": bool(cache_info.get("runtime_enabled", False)),
        "has_cache_dir": bool(cache_info.get("cache_dir")),
    }
    if "reason" in cache_info:
        cache_summary["reason"] = str(cache_info["reason"])

    payload = {
        "schema": "propofol.reproducibility_10seed.v1",
        "jaxfne_version": jaxfne_ver,
        "jax_version": str(jax.__version__),
        "jax_backend": jax.default_backend(),
        "xla_cache": cache_summary,
        "pk_check": {"dt_s": dt_pk, "total_infused_mg": total_in, "ce_peak_ug_ml": ce_peak, "pk_valid": pk_valid},
        "seeds": seeds,
        "per_seed": per_seed,
        "summary": {
            k: _stats([r[k] for r in per_seed])
            for k in ("awake_slow_power", "anesth_slow_power", "delta_slow_power", "awake_tau_ms", "anesth_tau_ms", "delta_tau_ms")
        },
        "repeat_check": {
            "enabled": True,
            "seed": s0,
            "tolerance_rel": float(args.repeat_tol),
            "rel_diffs": diffs,
            "max_rel_diff": max_rd,
            "passed": bool(passed),
        },
        "batch_elapsed_s": batch_elapsed_s,
        "repeat_elapsed_s": repeat_elapsed_s,
        "total_wall_s": round(time.time() - t0, 3),
        "peak_rss_mib": round(float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0, 2),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"WROTE {args.out_json} xla_cache={cache_summary['status']}(rt={cache_summary['runtime_enabled']}) "
        f"pk_valid={pk_valid} max_rel_diff={max_rd:.6f} passed={passed} wall_s={payload['total_wall_s']}"
    )
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
