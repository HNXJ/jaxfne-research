#!/usr/bin/env python3
"""Pure-CPU 10-seed jaxfne>=0.5.19 reproducibility check for Integrated (dendritic_pharmacology_v4).

Evaluates Baseline, 5-HT2A, 5-HT1A, and Propofol across 10 disjoint seeds (default: 1001..1010)
using one compiled jax.jit per condition, records per-seed observables, 95% t-CIs (df=9),
paired direction counts, Kirchhoff error, Sarvas radial-MEG nullity, all 10 v4 checks, and
an independent repeat-run check on seed 1001 within +/-1% relative tolerance.

Fail-closed seed guard blocks all locked, retired, dev, and sibling subproject seed banks.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import jaxfne  # noqa: E402

from jaxfne.analysis import cross_to_self_power_ratio  # noqa: E402
from jaxfne.multiscale.observation import conserved_dipole_sources  # noqa: E402
from jomission.harness.compile_cache import (  # noqa: E402
    disable_xla_cache,
    enable_xla_cache,
)
from jomission.integrated.core import verify_radial_meg_nullity_and_eeg_sensitivity  # noqa: E402
from jomission.integrated.dendritic_laminar_circuit import BANDS_HZ, DendriticLaminarConfig  # noqa: E402
from jomission.integrated.dendritic_pharmacology_v4 import (  # noqa: E402
    ACTIVE_CONTACTS,
    _build_noncollinear_csd_phi_6d,
    _simulate_single_seed_v4,
)
from jomission.integrated.receptors_v3 import (  # noqa: E402
    ExtendedReceptorModulation,
    propofol_v2,
    serotonin_5ht1a_modulation,
    serotonin_5ht2a_modulation,
)

DEFAULT_OUT = ROOT / "works" / "integrated" / "data" / "integrated_0519_10seed_reproducibility.json"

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

_FORBIDDEN_RANGES: tuple[tuple[int, int], ...] = (
    (1377, 1377),
    (2018, 2042),
    (3018, 3034),
    (4018, 4057),
    (5018, 5034),
    (6018, 6034),
    (7027, 7034),
    (8027, 8034),
    (12127, 12334),
)


def _parse_version(v: str) -> tuple[int, ...]:
    parts: list[int] = []
    for tok in v.split("."):
        digits = "".join(ch for ch in tok if ch.isdigit())
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts)


def _validate_disjoint_seeds(seeds: list[int]) -> None:
    if len(seeds) < 10:
        raise ValueError(f"Expected at least 10 seeds; got {len(seeds)}")
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"Duplicate seeds detected: {seeds}")
    for s in seeds:
        sv = int(s)
        for lo, hi in _FORBIDDEN_RANGES:
            if lo <= sv <= hi:
                raise ValueError(f"Forbidden seed {sv} overlaps reserved range [{lo}..{hi}]")


def _summary_stats(values: np.ndarray) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.size)
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0
    t_crit = _T_CRIT_95.get(n - 1, 1.96)
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "se": se,
        "ci95_low": float(mean - t_crit * se),
        "ci95_high": float(mean + t_crit * se),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def _eval_condition_per_seed(
    jit_sim: Any,
    seeds: list[int],
    cfg: DendriticLaminarConfig,
    layer_masks: jax.Array,
) -> list[dict[str, Any]]:
    warmup_steps = int(round(cfg.warmup_ms / cfg.dt_ms))
    fs_hz = 1000.0 / cfg.dt_ms
    rows: list[dict[str, Any]] = []
    for sv in seeds:
        out = jit_sim(jax.random.PRNGKey(int(sv)))
        r_e = np.asarray(out["r_e"][warmup_steps:], dtype=np.float64)
        r_pv = np.asarray(out["r_pv"][warmup_steps:], dtype=np.float64)
        vd = np.asarray(out["v_d_mV"][warmup_steps:], dtype=np.float64)
        vs = np.asarray(out["v_s_mV"][warmup_steps:], dtype=np.float64)
        i_ax_sum = jnp.sum(out["i_ax_cell_nA"][warmup_steps:, :], axis=1)
        dip = conserved_dipole_sources(i_ax_sum, cfg.z_soma_m, cfg.z_dend_m)
        k_err = float(jnp.max(jnp.abs(dip["net_current_nA"])))
        dip_pow = float(np.mean(np.asarray(dip["dipole_Am"], dtype=np.float64) ** 2))

        phi_6d, freqs, pool_k_err = _build_noncollinear_csd_phi_6d(
            out["i_p0_cell_nA"][warmup_steps:, :],
            out["i_p1_cell_nA"][warmup_steps:, :],
            out["i_p2_cell_nA"][warmup_steps:, :],
            cfg,
            n_pools=8,
        )
        k_err = max(k_err, pool_k_err)
        band_masks = jnp.array(
            [((freqs >= lo) & (freqs < hi)).astype(np.float32) for lo, hi in BANDS_HZ.values()],
            dtype=jnp.float32,
        )
        c2s = cross_to_self_power_ratio(jnp.asarray(phi_6d), layer_masks, band_masks)
        m_arr = np.asarray(c2s["M"], dtype=np.float32)
        p_self = np.asarray(c2s["P_self"], dtype=np.float32)
        p_cross = np.asarray(c2s["P_cross"], dtype=np.float32)
        c2s_finite = bool(np.all(np.isfinite(m_arr)) and np.all(np.isfinite(p_self)) and np.all(np.isfinite(p_cross)))
        std_active_mean = float(np.mean(np.std(m_arr[list(ACTIVE_CONTACTS), :], axis=0)))
        rows.append({
            "seed": int(sv),
            "E_hz": float(np.mean(r_e) * fs_hz),
            "PV_hz": float(np.mean(r_pv) * fs_hz),
            "mean_v_d_mV": float(np.mean(vd)),
            "mean_v_s_mV": float(np.mean(vs)),
            "dipole_power_Am2": dip_pow,
            "kirchhoff_error_max_nA": k_err,
            "c2s_shape": list(m_arr.shape),
            "c2s_all_finite": c2s_finite,
            "c2s_std_active_contacts_mean": std_active_mean,
        })
    return rows


def _configure_xla_cache(
    *, no_xla_cache: bool, xla_cache_dir: Path | str | None
) -> dict[str, Any]:
    """Configure opt-in XLA cache and return a path-free summary dict."""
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


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="10-seed CPU reproducibility check for Integrated dendritic_pharmacology_v4 under jaxfne>=0.5.19."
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
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help="Output JSON receipt path.",
    )
    parser.add_argument(
        "--no-xla-cache",
        action="store_true",
        help="Disable persistent XLA compilation cache via disable_xla_cache().",
    )
    parser.add_argument(
        "--xla-cache-dir",
        type=Path,
        default=None,
        help="Optional override directory for enable_xla_cache() (defaults to JOMISSION_XLA_CACHE_DIR or ~/.cache/jaxfne-xla).",
    )
    args = parser.parse_args(argv)

    jaxfne_ver = str(getattr(jaxfne, "__version__", "0.0.0"))
    if _parse_version(jaxfne_ver) < (0, 5, 19):
        raise RuntimeError(f"Expected jaxfne>=0.5.19; got {jaxfne_ver}")

    cache_summary = _configure_xla_cache(
        no_xla_cache=bool(args.no_xla_cache),
        xla_cache_dir=args.xla_cache_dir,
    )

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    _validate_disjoint_seeds(seeds)
    tol_frac = float(args.tol_pct) / 100.0
    cfg = DendriticLaminarConfig()
    layer_masks = jnp.eye(cfg.n_csd_bins, dtype=jnp.float32)

    conditions: dict[str, ExtendedReceptorModulation] = {
        "Baseline": ExtendedReceptorModulation.identity("Baseline"),
        "5-HT2A": serotonin_5ht2a_modulation(1.0, label="5-HT2A"),
        "5-HT1A": serotonin_5ht1a_modulation(1.0, label="5-HT1A"),
        "Propofol": propofol_v2(5.0, label="Propofol"),
    }

    t0 = time.perf_counter()
    jit_sims: dict[str, Any] = {}
    cond_rows: dict[str, list[dict[str, Any]]] = {}
    for cname, mod in conditions.items():
        jit_fn = jax.jit(lambda key, m=mod: _simulate_single_seed_v4(key, cfg, m))
        jit_sims[cname] = jit_fn
        cond_rows[cname] = _eval_condition_per_seed(jit_fn, seeds, cfg, layer_masks)
    batch_elapsed_s = float(time.perf_counter() - t0)

    radial_check = verify_radial_meg_nullity_and_eeg_sensitivity()
    max_kirch = max(
        r["kirchhoff_error_max_nA"] for rows in cond_rows.values() for r in rows
    )
    all_c2s_finite = all(r["c2s_all_finite"] for rows in cond_rows.values() for r in rows)
    all_shapes_ok = all(
        r["c2s_shape"] == [cfg.n_csd_bins, 5] for rows in cond_rows.values() for r in rows
    )
    all_non_collinear = all(
        r["c2s_std_active_contacts_mean"] > 1e-3 for rows in cond_rows.values() for r in rows
    )
    all_finite = bool(
        all_c2s_finite
        and all(
            math.isfinite(r[k])
            for rows in cond_rows.values()
            for r in rows
            for k in ("E_hz", "PV_hz", "mean_v_d_mV", "mean_v_s_mV", "dipole_power_Am2", "kirchhoff_error_max_nA")
        )
    )

    base = cond_rows["Baseline"]
    ht2a = cond_rows["5-HT2A"]
    ht1a = cond_rows["5-HT1A"]
    prop = cond_rows["Propofol"]

    base_e = np.array([r["E_hz"] for r in base], dtype=np.float64)
    base_pv = np.array([r["PV_hz"] for r in base], dtype=np.float64)
    base_vd = np.array([r["mean_v_d_mV"] for r in base], dtype=np.float64)
    base_dip = np.array([r["dipole_power_Am2"] for r in base], dtype=np.float64)
    base_std_m = np.array([r["c2s_std_active_contacts_mean"] for r in base], dtype=np.float64)

    ht2a_dvd = np.array([ht2a[i]["mean_v_d_mV"] - base[i]["mean_v_d_mV"] for i in range(len(seeds))], dtype=np.float64)
    ht2a_ratio = np.array([ht2a[i]["dipole_power_Am2"] / base[i]["dipole_power_Am2"] for i in range(len(seeds))], dtype=np.float64)

    ht1a_e = np.array([r["E_hz"] for r in ht1a], dtype=np.float64)
    ht1a_ratio = np.array([ht1a[i]["dipole_power_Am2"] / base[i]["dipole_power_Am2"] for i in range(len(seeds))], dtype=np.float64)

    prop_ratio = np.array([prop[i]["dipole_power_Am2"] / base[i]["dipole_power_Am2"] for i in range(len(seeds))], dtype=np.float64)

    checks = {
        "kirchhoff_conservation_lt_1e12": bool(max_kirch < 1e-12),
        "sarvas_radial_meg_null_lt_1e15": bool(radial_check["max_abs_meg_radial_T_per_Am"] < 1e-15),
        "c2s_full_csd_float32_all_finite": bool(all_c2s_finite),
        "c2s_shape_9contacts_5bands": bool(all_shapes_ok),
        "physiological_baseline_rates": bool(4.0 <= float(np.mean(base_e)) <= 18.0 and 8.0 <= float(np.mean(base_pv)) <= 35.0),
        "non_collinear_m_across_contacts": bool(all_non_collinear),
        "5ht2a_boosts_apical_vd": bool(np.mean(ht2a_dvd) > 0.0),
        "5ht2a_boosts_dipole_power": bool(np.mean(ht2a_ratio) > 1.0),
        "5ht1a_suppresses_soma_no_collapse": bool(
            np.mean(ht1a_e) < np.mean(base_e) and np.mean(ht1a_e) >= 0.5 and np.mean(ht1a_ratio) < 1.0
        ),
        "propofol_suppresses_dipole_power": bool(np.mean(prop_ratio) < 1.0),
    }

    # Independent repeat-run check on seed 1001 for Baseline and Propofol
    repeat_seed = int(seeds[0])
    t1 = time.perf_counter()
    rep_base_1 = _eval_condition_per_seed(jit_sims["Baseline"], [repeat_seed], cfg, layer_masks)[0]
    rep_base_2 = _eval_condition_per_seed(jit_sims["Baseline"], [repeat_seed], cfg, layer_masks)[0]
    rep_prop_1 = _eval_condition_per_seed(jit_sims["Propofol"], [repeat_seed], cfg, layer_masks)[0]
    rep_prop_2 = _eval_condition_per_seed(jit_sims["Propofol"], [repeat_seed], cfg, layer_masks)[0]
    repeat_elapsed_s = float(time.perf_counter() - t1)

    rep_metrics = ("E_hz", "PV_hz", "mean_v_d_mV", "dipole_power_Am2", "c2s_std_active_contacts_mean")
    rel_diffs: dict[str, float] = {}
    for cname, r1, r2 in (("Baseline", rep_base_1, rep_base_2), ("Propofol", rep_prop_1, rep_prop_2)):
        for k in rep_metrics:
            a, b = float(r1[k]), float(r2[k])
            rel_diffs[f"{cname}.{k}"] = float(abs(a - b) / max(abs(a), abs(b), 1e-12))
    max_rel_diff = max(rel_diffs.values())

    passed = bool(all_finite and all(checks.values()) and max_rel_diff <= tol_frac)

    receipt: dict[str, Any] = {
        "schema": "integrated_0519_10seed_reproducibility_v1",
        "work": "integrated",
        "module": "jomission.integrated.dendritic_pharmacology_v4",
        "jaxfne_version": jaxfne_ver,
        "jax_version": str(jax.__version__),
        "platform": str(jax.default_backend()),
        "jax_platforms_env": os.environ.get("JAX_PLATFORMS", ""),
        "xla_cache": cache_summary,
        "empirical_omission_data_accessed": False,
        "seeds": seeds,
        "batch_elapsed_s": batch_elapsed_s,
        "max_kirchhoff_error_nA": float(max_kirch),
        "radial_meg_eeg_check": radial_check,
        "summary": {
            "Baseline_E_hz": _summary_stats(base_e),
            "Baseline_PV_hz": _summary_stats(base_pv),
            "Baseline_mean_v_d_mV": _summary_stats(base_vd),
            "Baseline_dipole_power_Am2": _summary_stats(base_dip),
            "Baseline_c2s_std_active_contacts_mean": _summary_stats(base_std_m),
            "5HT2A_delta_v_d_mV": {**_summary_stats(ht2a_dvd), "n_positive": int(np.sum(ht2a_dvd > 0.0))},
            "5HT2A_dipole_ratio": {**_summary_stats(ht2a_ratio), "n_gt_1": int(np.sum(ht2a_ratio > 1.0))},
            "5HT1A_E_hz": {**_summary_stats(ht1a_e), "n_lt_baseline": int(np.sum(ht1a_e < base_e))},
            "5HT1A_dipole_ratio": {**_summary_stats(ht1a_ratio), "n_lt_1": int(np.sum(ht1a_ratio < 1.0))},
            "Propofol_dipole_ratio": {**_summary_stats(prop_ratio), "n_lt_1": int(np.sum(prop_ratio < 1.0))},
        },
        "checks": checks,
        "conditions_per_seed": cond_rows,
        "repeat_run_check": {
            "seed": repeat_seed,
            "tolerance_pct": float(args.tol_pct),
            "tolerance_frac": tol_frac,
            "elapsed_s": repeat_elapsed_s,
            "Baseline_run_1": {k: float(rep_base_1[k]) for k in rep_metrics},
            "Baseline_run_2": {k: float(rep_base_2[k]) for k in rep_metrics},
            "Propofol_run_1": {k: float(rep_prop_1[k]) for k in rep_metrics},
            "Propofol_run_2": {k: float(rep_prop_2[k]) for k in rep_metrics},
            "rel_diff": rel_diffs,
            "max_rel_diff": float(max_rel_diff),
            "passed": bool(max_rel_diff <= tol_frac),
        },
        "all_finite": all_finite,
        "passed": passed,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        f"INTEGRATED_0519_10SEED_DONE passed={passed} checks={sum(checks.values())}/{len(checks)} "
        f"xla_cache={cache_summary['status']}(rt={cache_summary['runtime_enabled']}) "
        f"all_finite={all_finite} max_rel_diff={max_rel_diff:.6f} "
        f"E_base={float(np.mean(base_e)):.2f}Hz PV_base={float(np.mean(base_pv)):.2f}Hz "
        f"prop_ratio={float(np.mean(prop_ratio)):.4f} ({int(np.sum(prop_ratio < 1.0))}/{len(seeds)}<1) "
        f"elapsed={batch_elapsed_s + repeat_elapsed_s:.2f}s out={args.out}"
    )


if __name__ == "__main__":
    main()
