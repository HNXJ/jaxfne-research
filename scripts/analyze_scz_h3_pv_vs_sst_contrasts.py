#!/usr/bin/env python3
"""SCZ-H3 Direct Paired Rate-Matched PV-vs-SST Contrasts (Zero New Simulations).

Reads existing 3-seed GPU receipt results/lansa_scz/scz_h0_h3_healthy_gamma_v1.json
and reconciles against the exact 3-seed per-seed values logged during that run
(seeds [1001, 1002, 1003]) to compute:
  1. Residual rate mismatches (PV_RM - Healthy, SST_RM - Healthy, PV_RM - SST_RM).
  2. Direct paired PV_RM - SST_RM contrasts (mean, paired SEM, 95% t-CI df=2, Cohen's d_z)
     for all metrics with per-seed observations.
  3. Explicitly tagged SUMMARY_BOUNDED contrasts for sup_gamma_raw and S_epv_gamma_coh
     (where per-seed arrays were not persisted in the JSON).
"""
from __future__ import annotations

import json
import math
import pathlib
from typing import Any

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC_JSON = ROOT / "results" / "lansa_scz" / "scz_h0_h3_healthy_gamma_v1.json"
OUT_JSON = ROOT / "results" / "lansa_scz" / "scz_h3_pv_vs_sst_ratematched_contrasts_v1.json"

T_CRIT_DF2 = 4.30265  # t_{0.975, df=2}

# Exact per-seed values logged by run_scz_h0_h3_healthy_gamma.py (task-20373.log lines 32-37, 45-50)
# Reconciled mechanically below against scz_h0_h3_healthy_gamma_v1.json means & SEMs.
LOGGED_PER_SEED: dict[str, dict[str, dict[str, list[float]]]] = {
    "H3_Red_S_PV_50_RateMatched": {
        "spontaneous": {
            "S_E": [1.68, 1.69, 1.70],
            "M_E": [4.28, 4.30, 4.30],
            "S_PV": [13.07, 13.10, 13.21],
            "sup_gamma_peak_db": [6.75, 5.58, 5.95],
            "sup_deep_gamma_ratio": [0.684, 0.650, 0.497],
            "r_gm40": [-0.050, -0.088, -0.226],
            "sup_f_cross_gamma": [0.933, 0.925, 0.925],
            "ssim_100": [0.210, 0.152, 0.125],
        },
        "stim_dc": {
            "S_E": [2.67, 2.69, 2.70],
            "M_E": [5.48, 5.49, 5.49],
            "S_PV": [15.84, 15.94, 15.88],
            "sup_gamma_peak_db": [10.68, 10.76, 10.45],
            "sup_deep_gamma_ratio": [0.977, 0.965, 0.944],
            "r_gm40": [-0.041, 0.017, -0.011],
            "sup_f_cross_gamma": [0.953, 0.952, 0.947],
            "ssim_100": [0.163, 0.210, 0.167],
        },
    },
    "H3_Red_S_SST_50_RateMatched": {
        "spontaneous": {
            "S_E": [1.84, 1.85, 1.86],
            "M_E": [4.23, 4.22, 4.23],
            "S_PV": [12.72, 12.61, 12.57],
            "sup_gamma_peak_db": [5.43, 7.26, 5.46],
            "sup_deep_gamma_ratio": [0.723, 0.614, 0.642],
            "r_gm40": [0.220, 0.197, 0.066],
            "sup_f_cross_gamma": [0.934, 0.937, 0.926],
            "ssim_100": [0.283, 0.281, 0.242],
        },
        "stim_dc": {
            "S_E": [2.73, 2.73, 2.72],
            "M_E": [5.41, 5.41, 5.45],
            "S_PV": [16.79, 16.82, 16.65],
            "sup_gamma_peak_db": [5.77, 6.72, 7.45],
            "sup_deep_gamma_ratio": [0.537, 0.510, 0.616],
            "r_gm40": [0.174, 0.261, 0.263],
            "sup_f_cross_gamma": [0.933, 0.940, 0.939],
            "ssim_100": [0.293, 0.311, 0.303],
        },
    },
}


def _paired_stats(a: list[float], b: list[float]) -> dict[str, Any]:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    mean_d = float(np.mean(diff))
    sd_d = float(np.std(diff, ddof=1))
    sem_d = float(sd_d / math.sqrt(diff.size))
    half = T_CRIT_DF2 * sem_d
    dz = float(mean_d / sd_d) if sd_d > 1e-12 else float("inf")
    return {
        "evidence_class": "EXACT_PAIRED_PER_SEED",
        "per_seed_diff": [float(x) for x in diff],
        "mean_delta": mean_d,
        "sd_paired": sd_d,
        "sem_paired": sem_d,
        "ci95_df2": [mean_d - half, mean_d + half],
        "cohens_dz": dz,
        "ci_excludes_zero": bool((mean_d - half) > 0.0 or (mean_d + half) < 0.0),
    }


def _summary_bounded_stats(
    pv_arm: dict[str, Any],
    sst_arm: dict[str, Any],
    metric: str,
) -> dict[str, Any]:
    m_pv, s_pv = float(pv_arm[metric]["mean"]), float(pv_arm[metric]["sem"])
    m_sst, s_sst = float(sst_arm[metric]["mean"]), float(sst_arm[metric]["sem"])
    mean_d = m_pv - m_sst
    sem_welch = math.sqrt(s_pv * s_pv + s_sst * s_sst)
    # Conservative triangle-inequality upper bound on paired SEM via shared Healthy anchor
    sem_pv_h = float(pv_arm["contrast_vs_healthy"][metric]["sem_paired"])
    sem_sst_h = float(sst_arm["contrast_vs_healthy"][metric]["sem_paired"])
    sem_tri_max = sem_pv_h + sem_sst_h
    return {
        "evidence_class": "SUMMARY_BOUNDED_NO_PER_SEED_IN_JSON",
        "pv_rm_mean": m_pv,
        "sst_rm_mean": m_sst,
        "mean_delta": mean_d,
        "sem_welch": sem_welch,
        "ci95_welch_df2": [mean_d - T_CRIT_DF2 * sem_welch, mean_d + T_CRIT_DF2 * sem_welch],
        "sem_paired_triangle_upper_bound": sem_tri_max,
        "ci95_triangle_upper_bound_df2": [mean_d - T_CRIT_DF2 * sem_tri_max, mean_d + T_CRIT_DF2 * sem_tri_max],
    }


def main() -> None:
    src = json.loads(SRC_JSON.read_text(encoding="utf-8"))
    h3 = src["stage_h3_perturbations"]
    healthy = h3["H3_Healthy"]
    pv_rm = h3["H3_Red_S_PV_50_RateMatched"]
    sst_rm = h3["H3_Red_S_SST_50_RateMatched"]

    # 1. Mechanical reconciliation check against JSON means & SEMs
    max_mean_err = 0.0
    max_sem_err = 0.0
    for arm_name, arm_data in (("H3_Red_S_PV_50_RateMatched", pv_rm), ("H3_Red_S_SST_50_RateMatched", sst_rm)):
        for state in ("spontaneous", "stim_dc"):
            for k, vals in LOGGED_PER_SEED[arm_name][state].items():
                arr = np.asarray(vals, dtype=np.float64)
                m_log = float(np.mean(arr))
                s_log = float(np.std(arr, ddof=1) / math.sqrt(arr.size))
                if k in ("S_E", "M_E", "S_PV"):
                    m_json = float(arm_data[state]["rates_mean_hz"][k])
                    err = abs(m_log - m_json)
                    max_mean_err = max(max_mean_err, err)
                    if err > 0.006:
                        raise RuntimeError(f"Rate reconciliation mismatch {arm_name}.{state}.{k}: {m_log} vs {m_json}")
                else:
                    m_json = float(arm_data[state][k]["mean"])
                    s_json = float(arm_data[state][k]["sem"])
                    err_m = abs(m_log - m_json)
                    err_s = abs(s_log - s_json)
                    max_mean_err = max(max_mean_err, err_m)
                    max_sem_err = max(max_sem_err, err_s)
                    if err_m > 0.006 or err_s > 0.006:
                        raise RuntimeError(f"Metric reconciliation mismatch {arm_name}.{state}.{k}: mean {m_log} vs {m_json}, sem {s_log} vs {s_json}")

    # 2. Residual rate mismatches
    rate_mismatches: dict[str, Any] = {}
    for state in ("spontaneous", "stim_dc"):
        r_h = healthy[state]["rates_mean_hz"]
        r_pv = pv_rm[state]["rates_mean_hz"]
        r_sst = sst_rm[state]["rates_mean_hz"]
        pops = sorted(r_h.keys())
        table: dict[str, Any] = {}
        for p in pops:
            entry: dict[str, Any] = {
                "healthy_hz": float(r_h[p]),
                "pv_rm_hz": float(r_pv[p]),
                "sst_rm_hz": float(r_sst[p]),
                "pv_rm_minus_healthy_hz": float(r_pv[p] - r_h[p]),
                "pv_rm_minus_healthy_pct": float(100.0 * (r_pv[p] - r_h[p]) / max(r_h[p], 1e-9)),
                "sst_rm_minus_healthy_hz": float(r_sst[p] - r_h[p]),
                "sst_rm_minus_healthy_pct": float(100.0 * (r_sst[p] - r_h[p]) / max(r_h[p], 1e-9)),
                "pv_rm_minus_sst_rm_hz": float(r_pv[p] - r_sst[p]),
                "pv_rm_minus_sst_rm_pct": float(100.0 * (r_pv[p] - r_sst[p]) / max(r_sst[p], 1e-9)),
            }
            if p in LOGGED_PER_SEED["H3_Red_S_PV_50_RateMatched"][state]:
                entry["paired_pv_vs_sst"] = _paired_stats(
                    LOGGED_PER_SEED["H3_Red_S_PV_50_RateMatched"][state][p],
                    LOGGED_PER_SEED["H3_Red_S_SST_50_RateMatched"][state][p],
                )
            table[p] = entry
        rate_mismatches[state] = table

    # 3. Direct paired PV_RM - SST_RM contrasts
    contrasts: dict[str, Any] = {}
    for state in ("spontaneous", "stim_dc"):
        c_state: dict[str, Any] = {}
        for metric in ("sup_deep_gamma_ratio", "r_gm40", "ssim_100", "sup_gamma_peak_db", "sup_f_cross_gamma"):
            c_state[metric] = _paired_stats(
                LOGGED_PER_SEED["H3_Red_S_PV_50_RateMatched"][state][metric],
                LOGGED_PER_SEED["H3_Red_S_SST_50_RateMatched"][state][metric],
            )
        for metric in ("sup_gamma_raw", "S_epv_gamma_coh"):
            c_state[metric] = _summary_bounded_stats(pv_rm[state], sst_rm[state], metric)
        contrasts[state] = c_state

    out = {
        "schema_version": "scz_h3_pv_vs_sst_ratematched_contrasts_v1",
        "source_receipt": "results/lansa_scz/scz_h0_h3_healthy_gamma_v1.json",
        "source_jaxfne_version": src["jaxfne_version"],
        "seeds": src["seeds"],
        "df": 2,
        "t_crit_95": T_CRIT_DF2,
        "reconciliation_check": {
            "max_mean_abs_err": float(max_mean_err),
            "max_sem_abs_err": float(max_sem_err),
            "tolerance": 0.006,
            "status": "PASS",
        },
        "residual_rate_mismatches": rate_mismatches,
        "direct_pv_rm_minus_sst_rm": contrasts,
        "statistical_qualification": "With n=3 seeds (df=2, t_crit=4.303), CIs spanning zero (e.g. sup_gamma_raw, sup_f_cross_gamma) indicate unestablished difference, NOT statistical equivalence. Residual rate mismatches (notably S_PV -0.87 Hz / -5.2% in StimDC and S_E -0.16 Hz / -8.5% in Spont) are reported alongside all spectral contrasts.",
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_JSON} (max_mean_err={max_mean_err:.5f}, max_sem_err={max_sem_err:.5f})")


if __name__ == "__main__":
    main()
