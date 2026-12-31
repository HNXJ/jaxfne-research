#!/usr/bin/env python3
"""Pure-CPU 10-seed jaxfne>=0.5.19 reproducibility check for Biophysical OED / Inverse MEG-EEG.

Runs the canonical 3-domain (sensory, motor, cognitive) Human MEG/EEG -> laminar spiking
MAP/LM inversion and allometry-scaled Human -> Macaque transfer across 10 disjoint seeds
(default: 1001..1010), plus an independent repeat-run check on seed 1001 verifying
per-metric reproducibility within +/-1% relative tolerance.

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

from jomission.harness.compile_cache import (  # noqa: E402
    disable_xla_cache,
    enable_xla_cache,
)
from jomission.integrated.inverse_meg_eeg_spiking import (  # noqa: E402
    DOMAINS,
    _add_snr_noise,
    _build_head_ops,
    _corr_r2_rmse,
    _extract_feature_vector,
    _linear_mne_baseline,
    _macaque_invasive_observables,
    build_domain_drive_schedule,
    build_species_biophysics,
    compute_modal_identifiability_fim,
    forward_laminar_observables,
    invert_meg_eeg_to_spiking,
    validate_inverse_meg_seeds,
    verify_single_unit_permutation_unidentifiability,
)

DEFAULT_OUT = ROOT / "works" / "biophys-oed" / "data" / "biophys_oed_0519_10seed_reproducibility.json"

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


def _validate_disjoint_seeds(seeds: list[int]) -> None:
    if len(seeds) < 10:
        raise ValueError(f"Expected at least 10 seeds; got {len(seeds)}")
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"Duplicate seeds detected: {seeds}")
    validate_inverse_meg_seeds(seeds)
    spec_overlap = sorted(set(seeds) & set(range(12127, 12335)))
    if spec_overlap:
        raise ValueError(f"Reserved subproject spec seeds detected: {spec_overlap}")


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


def _run_single_inverse(
    seed: int,
    dom: str,
    snr_db: float,
    dt_ms: float,
    gt_meg: np.ndarray,
    gt_eeg: np.ndarray,
    gt_e: np.ndarray,
    gt_pv: np.ndarray,
    gt_sst: np.ndarray,
    drive_t: np.ndarray,
    hum_head: dict[str, Any],
    hum_bio: Any,
    mac_bio: Any,
    gt_mac: dict[str, Any],
) -> dict[str, Any]:
    rng = np.random.default_rng(int(seed) + 17 * DOMAINS.index(dom))
    meg_n = _add_snr_noise(gt_meg, snr_db, rng)
    eeg_n = _add_snr_noise(gt_eeg, snr_db, rng)
    fm_n, fe_n = _extract_feature_vector(
        jnp.asarray(meg_n, dtype=jnp.float32),
        jnp.asarray(eeg_n, dtype=jnp.float32),
        dt_ms=dt_ms,
    )
    obs_joint = np.concatenate([np.asarray(fm_n), np.asarray(fe_n)], axis=0)
    inv = invert_meg_eeg_to_spiking(obs_joint, drive_t, hum_head, hum_bio, dt_ms=dt_ms)
    mne = _linear_mne_baseline(
        meg_n, eeg_n, hum_head, float(np.mean(gt_e)), float(np.mean(gt_pv)), float(np.mean(gt_sst))
    )
    pred_mac_scaled = _macaque_invasive_observables(inv["theta_hat"], drive_t, mac_bio, dt_ms=dt_ms)
    th_hat = np.asarray(inv["theta_hat"], dtype=np.float64)
    return {
        "seed": int(seed),
        "final_loss": float(inv["final_loss"]),
        "theta_hat": th_hat.tolist(),
        "theta_hat_l2": float(np.linalg.norm(th_hat)),
        "lm_e_r2": float(_corr_r2_rmse(inv["r_e_hat"], gt_e)["r2"]),
        "lm_pv_r2": float(_corr_r2_rmse(inv["r_pv_hat"], gt_pv)["r2"]),
        "lm_sst_r2": float(_corr_r2_rmse(inv["r_sst_hat"], gt_sst)["r2"]),
        "mne_e_r2": float(_corr_r2_rmse(mne["r_e"], gt_e)["r2"]),
        "mac_lfp_scaled_r2": float(_corr_r2_rmse(pred_mac_scaled["lfp_V"], gt_mac["lfp_V"])["r2"]),
        "kirchhoff_max_abs_net_nA": float(pred_mac_scaled["kirchhoff_max_abs_net_nA"]),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="10-seed CPU reproducibility check for Biophysical OED / Inverse MEG-EEG under jaxfne>=0.5.19."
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
        "--snr-db",
        type=float,
        default=10.0,
        help="Sensor SNR in dB (default: 10.0).",
    )
    parser.add_argument(
        "--dt-ms",
        type=float,
        default=2.0,
        help="Timestep in ms (default: 2.0).",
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

    cache_info = (
        disable_xla_cache(reason="cli_no_xla_cache")
        if args.no_xla_cache
        else enable_xla_cache(args.xla_cache_dir)
    )

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    _validate_disjoint_seeds(seeds)
    tol_frac = float(args.tol_pct) / 100.0
    snr_db = float(args.snr_db)
    dt_ms = float(args.dt_ms)

    t0 = time.perf_counter()
    hum_bio = build_species_biophysics("human", conductivity_s_per_m=0.33)
    mac_bio = build_species_biophysics("macaque", conductivity_s_per_m=0.33)
    hum_head = _build_head_ops(hum_bio)

    perm_proof = verify_single_unit_permutation_unidentifiability(seed=seeds[0])
    fim_summary = {
        dom: compute_modal_identifiability_fim(dom, dt_ms=dt_ms, radial_only=False)
        for dom in DOMAINS
    }

    domains_out: dict[str, Any] = {}
    all_finite = True
    cached_sensory: dict[str, Any] = {}
    for dom in DOMAINS:
        sched = build_domain_drive_schedule(dom, dt_ms=dt_ms)
        th_true = sched["theta_true"]
        drive_t = sched["drive_t"]
        gt_hum = forward_laminar_observables(
            jnp.asarray(th_true, dtype=jnp.float32),
            jnp.asarray(drive_t, dtype=jnp.float32),
            hum_head,
            hum_bio,
            dt_ms=dt_ms,
        )
        gt_mac = _macaque_invasive_observables(th_true, drive_t, mac_bio, dt_ms=dt_ms)
        gt_meg = np.asarray(gt_hum["meg_t"], dtype=np.float64)
        gt_eeg = np.asarray(gt_hum["eeg_t"], dtype=np.float64)
        gt_e = np.asarray(gt_hum["r_e"], dtype=np.float64)
        gt_pv = np.asarray(gt_hum["r_pv"], dtype=np.float64)
        gt_sst = np.asarray(gt_hum["r_sst"], dtype=np.float64)
        if dom == "sensory":
            cached_sensory = {
                "gt_meg": gt_meg,
                "gt_eeg": gt_eeg,
                "gt_e": gt_e,
                "gt_pv": gt_pv,
                "gt_sst": gt_sst,
                "drive_t": drive_t,
                "gt_mac": gt_mac,
            }

        per_seed = [
            _run_single_inverse(
                s, dom, snr_db, dt_ms, gt_meg, gt_eeg, gt_e, gt_pv, gt_sst,
                drive_t, hum_head, hum_bio, mac_bio, gt_mac,
            )
            for s in seeds
        ]
        for row in per_seed:
            vals = [row["final_loss"], row["theta_hat_l2"], row["lm_e_r2"], row["lm_pv_r2"],
                    row["lm_sst_r2"], row["mne_e_r2"], row["mac_lfp_scaled_r2"],
                    row["kirchhoff_max_abs_net_nA"]]
            if not all(math.isfinite(v) for v in vals):
                all_finite = False

        lm_e = np.array([r["lm_e_r2"] for r in per_seed], dtype=np.float64)
        lm_pv = np.array([r["lm_pv_r2"] for r in per_seed], dtype=np.float64)
        lm_sst = np.array([r["lm_sst_r2"] for r in per_seed], dtype=np.float64)
        mne_e = np.array([r["mne_e_r2"] for r in per_seed], dtype=np.float64)
        mac_lfp = np.array([r["mac_lfp_scaled_r2"] for r in per_seed], dtype=np.float64)
        kirch = np.array([r["kirchhoff_max_abs_net_nA"] for r in per_seed], dtype=np.float64)

        domains_out[dom] = {
            "summary": {
                "lm_e_r2": _summary_stats(lm_e),
                "lm_pv_r2": _summary_stats(lm_pv),
                "lm_sst_r2": _summary_stats(lm_sst),
                "mne_e_r2": _summary_stats(mne_e),
                "mac_lfp_scaled_r2": _summary_stats(mac_lfp),
                "kirchhoff_max_abs_net_nA": float(np.max(kirch)),
                "n_lm_gt_mne_e": int(np.sum(lm_e > mne_e)),
            },
            "per_seed": per_seed,
        }

    batch_elapsed_s = float(time.perf_counter() - t0)

    # Independent repeat-run check on seed 1001 (sensory domain)
    repeat_seed = int(seeds[0])
    t1 = time.perf_counter()
    r1 = _run_single_inverse(
        repeat_seed, "sensory", snr_db, dt_ms,
        cached_sensory["gt_meg"], cached_sensory["gt_eeg"],
        cached_sensory["gt_e"], cached_sensory["gt_pv"], cached_sensory["gt_sst"],
        cached_sensory["drive_t"], hum_head, hum_bio, mac_bio, cached_sensory["gt_mac"],
    )
    r2 = _run_single_inverse(
        repeat_seed, "sensory", snr_db, dt_ms,
        cached_sensory["gt_meg"], cached_sensory["gt_eeg"],
        cached_sensory["gt_e"], cached_sensory["gt_pv"], cached_sensory["gt_sst"],
        cached_sensory["drive_t"], hum_head, hum_bio, mac_bio, cached_sensory["gt_mac"],
    )
    repeat_elapsed_s = float(time.perf_counter() - t1)

    metrics = ("final_loss", "theta_hat_l2", "lm_e_r2", "lm_pv_r2", "lm_sst_r2", "mac_lfp_scaled_r2")
    rel_diffs: dict[str, float] = {}
    for k in metrics:
        a, b = float(r1[k]), float(r2[k])
        rel_diffs[k] = float(abs(a - b) / max(abs(a), abs(b), 1e-12))
    max_rel_diff = max(rel_diffs.values())

    perm_meg = float(perm_proof["max_abs_delta_meg_T"])
    perm_eeg = float(perm_proof["max_abs_delta_eeg_V"])
    passed = bool(
        all_finite
        and max_rel_diff <= tol_frac
        and perm_meg == 0.0
        and perm_eeg == 0.0
    )

    cache_summary: dict[str, Any] = {
        "enabled": bool(cache_info.get("enabled", False)),
        "already_enabled": bool(cache_info.get("already_enabled", False)),
        "status": str(cache_info.get("status", "unknown")),
        "runtime_enabled": bool(cache_info.get("runtime_enabled", False)),
        "has_cache_dir": bool(cache_info.get("cache_dir")),
    }
    if "reason" in cache_info:
        cache_summary["reason"] = str(cache_info["reason"])

    receipt: dict[str, Any] = {
        "schema": "biophys_oed_0519_10seed_reproducibility_v1",
        "work": "biophys-oed",
        "jaxfne_version": jaxfne_ver,
        "jax_version": str(jax.__version__),
        "platform": str(jax.default_backend()),
        "jax_platforms_env": os.environ.get("JAX_PLATFORMS", ""),
        "xla_cache": cache_summary,
        "empirical_omission_data_accessed": False,
        "snr_db": snr_db,
        "dt_ms": dt_ms,
        "seeds": seeds,
        "batch_elapsed_s": batch_elapsed_s,
        "permutation_nullity": perm_proof,
        "modal_fim_summary": fim_summary,
        "domains": domains_out,
        "repeat_run_check": {
            "seed": repeat_seed,
            "domain": "sensory",
            "tolerance_pct": float(args.tol_pct),
            "tolerance_frac": tol_frac,
            "elapsed_s": repeat_elapsed_s,
            "run_1": {k: float(r1[k]) for k in metrics},
            "run_2": {k: float(r2[k]) for k in metrics},
            "rel_diff": rel_diffs,
            "max_rel_diff": float(max_rel_diff),
            "passed": bool(max_rel_diff <= tol_frac),
        },
        "all_finite": all_finite,
        "passed": passed,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    sens = domains_out["sensory"]["summary"]
    print(
        f"BIOPHYS_OED_0519_10SEED_DONE passed={passed} all_finite={all_finite} "
        f"xla_cache={cache_summary['status']}(rt={cache_summary['runtime_enabled']}) "
        f"max_rel_diff={max_rel_diff:.6f} "
        f"perm_dMEG={perm_meg:.1e} perm_dEEG={perm_eeg:.1e} "
        f"sens_lm_e_r2={sens['lm_e_r2']['mean']:.4f} sens_mne_e_r2={sens['mne_e_r2']['mean']:.4f} "
        f"sens_lm_gt_mne={sens['n_lm_gt_mne_e']}/{len(seeds)} "
        f"mac_lfp_r2={sens['mac_lfp_scaled_r2']['mean']:.4f} "
        f"elapsed={batch_elapsed_s + repeat_elapsed_s:.2f}s out={args.out}"
    )


if __name__ == "__main__":
    main()
