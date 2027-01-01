#!/usr/bin/env python3
"""Pure-CPU 10-seed jaxfne>=0.5.19 reproducibility check for Fixation-OGLO (7-area S6F).

Runs the canonical 7-area S6F arm (A7_S6F_A3_SOA1200) across 10 disjoint seeds
(default: 1001..1010) and performs an independent repeat-run check on seed 1001
verifying per-metric reproducibility within +/-1% relative tolerance.

Fail-closed seed guard blocks all reserved, retired, development, confirmation,
and sibling subproject seed banks. Zero empirical omission data is accessed.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import jax  # noqa: E402
import jaxfne  # noqa: E402

from jomission.fixation_hierarchy.hierarchy_7area import (  # noqa: E402
    OGLO_7AREA_DEV_8,
    Hierarchy7Config,
)
from jomission.fixation_oglo.oglo_5area import (  # noqa: E402
    OGLO5_CONF_SEEDS_8,
    OGLO5_DEV_SEEDS_8,
)
from jomission.fixation_oglo.oglo_7area_stage6c import _eval_stage6c_arm  # noqa: E402
from jomission.fixation_oglo.oglo_paradigm import (  # noqa: E402
    OGLO_CONF_SEEDS_8,
    OGLO_DEV_SEEDS_8,
)

DEFAULT_OUT = ROOT / "works" / "fixation-oglo" / "data" / "fixation_oglo_0519_10seed_reproducibility.json"

# Exact Student's t critical value for two-sided 95% CI with df = 9 (n = 10),
# plus fallback formula for other sample sizes.
_T_CRIT_95: dict[int, float] = {
    1: 12.706204736432095,
    2: 4.302652729696142,
    3: 3.182446305284263,
    4: 2.7764451051977987,
    5: 2.5705818366147395,
    6: 2.4469118487916806,
    7: 2.3646242510102993,
    8: 2.3060041350333704,
    9: 2.2621571627409915,
    10: 2.2281388519649385,
    11: 2.200985160082949,
    12: 2.1788128296634177,
}


def _parse_version(v: str) -> tuple[int, ...]:
    parts: list[int] = []
    for tok in v.split("."):
        digits = "".join(ch for ch in tok if ch.isdigit())
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts)


def _forbidden_seeds() -> set[int]:
    forbidden: set[int] = set()
    forbidden.update(OGLO_DEV_SEEDS_8)        # 3018..3025
    forbidden.update(OGLO_CONF_SEEDS_8)       # 3027..3034
    forbidden.update(OGLO5_DEV_SEEDS_8)       # 4018..4025
    forbidden.update(OGLO5_CONF_SEEDS_8)      # 4027..4034
    forbidden.update(OGLO_7AREA_DEV_8)        # 4050..4057
    forbidden.update(range(2018, 2043))       # retired/locked GLO seeds
    forbidden.update(range(12127, 12335))     # reserved subproject spec seeds
    return forbidden


def _validate_disjoint_seeds(seeds: list[int], *, min_seeds: int = 10) -> None:
    if len(seeds) < min_seeds:
        raise ValueError(f"Expected at least {min_seeds} seeds; got {len(seeds)}")
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"Duplicate seeds detected: {seeds}")
    overlap = sorted(set(seeds) & _forbidden_seeds())
    if overlap:
        raise ValueError(
            f"Forbidden reserved/dev/conf/spec seeds detected: {overlap}. "
            "Use strictly disjoint reproducibility seeds (e.g. 1001..1010)."
        )


def _configure_xla_cache(
    *, no_xla_cache: bool, xla_cache_dir: Path | str | None
) -> dict[str, Any]:
    """Configure opt-in XLA cache and return a path-free summary dict."""
    from jomission.harness.compile_cache import disable_xla_cache, enable_xla_cache

    cache_info = (
        disable_xla_cache(reason="cli_no_xla_cache")
        if no_xla_cache
        else enable_xla_cache(xla_cache_dir)
    )
    summary: dict[str, Any] = {
        "enabled": bool(cache_info.get("enabled", False)),
        "already_enabled": bool(cache_info.get("already_enabled", False)),
        "status": str(cache_info.get("status", "unknown")),
        "runtime_enabled": bool(cache_info.get("runtime_enabled", False)),
        "has_cache_dir": bool(cache_info.get("cache_dir")),
    }
    if "reason" in cache_info:
        summary["reason"] = str(cache_info["reason"])
    return summary


def _summary_stats(values: np.ndarray) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.size)
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0
    t_crit = _T_CRIT_95.get(n - 1, 1.96)
    ci_lo = mean - t_crit * se
    ci_hi = mean + t_crit * se
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "se": se,
        "ci95_low": float(ci_lo),
        "ci95_high": float(ci_hi),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "n_positive": int(np.sum(arr > 0.0)),
    }


def _s6f_a3_config() -> Hierarchy7Config:
    return Hierarchy7Config(
        dt_ms=5.0,
        n_feat=2,
        use_std=True,
        use_nmda=True,
        use_stf=True,
        use_context_pe=True,
        use_transition_predictor=True,
        use_dual_pathway_pe=True,
        use_dms_dynamic_gate=True,
        use_stf_aware_omit_v4=True,
        use_subcritical_wm_v5=True,
    )


def _strip_private(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="10-seed CPU reproducibility check for Fixation-OGLO 7-area S6F under jaxfne>=0.5.19."
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default="1001,1002,1003,1004,1005,1006,1007,1008,1009,1010",
        help="Comma-separated disjoint integer seeds (default: 1001..1010).",
    )
    parser.add_argument(
        "--tol-pct",
        type=float,
        default=1.0,
        help="Maximum allowed relative difference in percent for repeat-run check (default: 1%%).",
    )
    parser.add_argument(
        "--n-tr",
        type=int,
        default=30,
        help="Trials per block passed to _eval_stage6c_arm (default: 30).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help="Output JSON receipt path.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Allow fewer than 10 disjoint non-forbidden seeds for smoke/cache checks.",
    )
    parser.add_argument(
        "--no-xla-cache",
        action="store_true",
        help="Disable JAX persistent XLA compilation cache for this run.",
    )
    parser.add_argument(
        "--xla-cache-dir",
        type=Path,
        default=None,
        help="Optional override directory for JAX persistent XLA compilation cache.",
    )
    args = parser.parse_args(argv)

    t_wall = time.perf_counter()
    jaxfne_ver = str(getattr(jaxfne, "__version__", "0.0.0"))
    if _parse_version(jaxfne_ver) < (0, 5, 19):
        raise RuntimeError(f"Expected jaxfne>=0.5.19; got {jaxfne_ver}")

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    _validate_disjoint_seeds(seeds, min_seeds=1 if args.smoke else 10)
    if args.smoke and args.out.resolve() == DEFAULT_OUT.resolve():
        raise ValueError("Pass an explicit --out path when using --smoke.")

    cache_summary = _configure_xla_cache(
        no_xla_cache=bool(args.no_xla_cache),
        xla_cache_dir=args.xla_cache_dir,
    )

    tol_frac = float(args.tol_pct) / 100.0
    cfg = _s6f_a3_config()
    soa_ms = 1200.0

    t0 = time.perf_counter()
    batch = _eval_stage6c_arm(seeds, soa_ms, cfg, n_tr=int(args.n_tr))
    batch_elapsed_s = float(time.perf_counter() - t0)

    sel_vec = np.asarray(batch["_sel_vec"], dtype=np.float64)
    odel_vec = np.asarray(batch["_odel_vec"], dtype=np.float64)
    oid_vec = np.asarray(batch["_oid_vec"], dtype=np.float64)

    per_seed = [
        {
            "seed": int(s),
            "selectivity": float(sel_vec[i]),
            "pfc_o_temp_delay_hz": float(odel_vec[i]),
            "pfc_o_ident_hz": float(oid_vec[i]),
        }
        for i, s in enumerate(seeds)
    ]

    # Independent repeat-run check on the first seed (1001 by default)
    repeat_seed = int(seeds[0])
    t1 = time.perf_counter()
    run_1 = _eval_stage6c_arm([repeat_seed], soa_ms, cfg, n_tr=int(args.n_tr))
    first_sim_elapsed_s = float(time.perf_counter() - t1)
    t2 = time.perf_counter()
    run_2 = _eval_stage6c_arm([repeat_seed], soa_ms, cfg, n_tr=int(args.n_tr))
    repeat_single_elapsed_s = float(time.perf_counter() - t2)
    repeat_elapsed_s = first_sim_elapsed_s + repeat_single_elapsed_s

    metrics = (
        "t_hat_mean_s",
        "selectivity_mean",
        "pfc_o_temp_delay_hz_mean",
        "pfc_o_ident_hz_mean",
        "p4_intact_pfc_e_hz_mean",
    )
    rel_diffs: dict[str, float] = {}
    for k in metrics:
        a = float(run_1[k])
        b = float(run_2[k])
        rel_diffs[k] = float(abs(a - b) / max(abs(a), abs(b), 1e-12))
    max_rel_diff = max(rel_diffs.values())
    passed = bool(max_rel_diff <= tol_frac and batch["all_finite"] and run_1["all_finite"] and run_2["all_finite"])

    receipt: dict[str, Any] = {
        "schema": "fixation_oglo_0519_10seed_reproducibility_v1",
        "work": "fixation-oglo",
        "arm": "A7_S6F_A3_SOA1200",
        "soa_ms": soa_ms,
        "dt_ms": float(cfg.dt_ms),
        "n_tr": int(args.n_tr),
        "jaxfne_version": jaxfne_ver,
        "jax_version": str(jax.__version__),
        "platform": str(jax.default_backend()),
        "jax_platforms_env": os.environ.get("JAX_PLATFORMS", ""),
        "xla_cache": cache_summary,
        "empirical_omission_data_accessed": False,
        "use_is_stim_flag": False,
        "seeds": seeds,
        "batch_elapsed_s": batch_elapsed_s,
        "total_wall_s": float(time.perf_counter() - t_wall),
        "peak_rss_mib": round(
            float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0, 2
        ),
        "batch_metrics": _strip_private(batch),
        "summary": {
            "selectivity": _summary_stats(sel_vec),
            "pfc_o_temp_delay_hz": _summary_stats(odel_vec),
            "pfc_o_ident_hz": _summary_stats(oid_vec),
        },
        "per_seed": per_seed,
        "repeat_run_check": {
            "seed": repeat_seed,
            "tolerance_pct": float(args.tol_pct),
            "tolerance_frac": tol_frac,
            "elapsed_s": repeat_elapsed_s,
            "first_sim_elapsed_s": first_sim_elapsed_s,
            "repeat_elapsed_s": repeat_single_elapsed_s,
            "run_1": {k: float(run_1[k]) for k in metrics},
            "run_2": {k: float(run_2[k]) for k in metrics},
            "rel_diff": rel_diffs,
            "max_rel_diff": float(max_rel_diff),
            "passed": passed,
        },
        "all_finite": bool(batch["all_finite"] and run_1["all_finite"] and run_2["all_finite"]),
        "passed": passed,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        f"OGLO_0519_10SEED_DONE passed={passed} all_finite={receipt['all_finite']} "
        f"max_rel_diff={max_rel_diff:.6f} "
        f"t_hat={batch['t_hat_mean_s']:.6f}s "
        f"sel={batch['selectivity_mean']:.4f} ({receipt['summary']['selectivity']['n_positive']}/{len(seeds)}+) "
        f"o_del={batch['pfc_o_temp_delay_hz_mean']:.4f}Hz ({receipt['summary']['pfc_o_temp_delay_hz']['n_positive']}/{len(seeds)}+) "
        f"o_id={batch['pfc_o_ident_hz_mean']:.4f}Hz ({receipt['summary']['pfc_o_ident_hz']['n_positive']}/{len(seeds)}+) "
        f"elapsed={batch_elapsed_s + repeat_elapsed_s:.2f}s out={args.out}"
    )


if __name__ == "__main__":
    main()
