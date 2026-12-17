"""P0 existing-receipt analysis: RF geometry/drive confounds, paired jitter differences, and qualified dt CIs."""
from __future__ import annotations

import json
import math
import pathlib
from typing import Any

import numpy as np
from scipy import stats


def _paired_summary(a: list[float], b: list[float]) -> dict[str, Any]:
    """Paired difference (a - b) with SEM and exact t-based 95% CI."""
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    diff = arr_a - arr_b
    n = int(diff.size)
    mu = float(np.mean(diff))
    sem = float(np.std(diff, ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    t_crit = float(stats.t.ppf(0.975, df=max(n - 1, 1)))
    return {
        "mean": mu,
        "sem": sem,
        "n": n,
        "ci95_low": mu - t_crit * sem,
        "ci95_high": mu + t_crit * sem,
        "per_seed": [float(x) for x in diff],
    }


def compute_rf_geometry_and_drive(
    sigma_list: tuple[float, ...] = (0.015, 0.025, 0.040, 0.080),
    z_slots: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Compute Gaussian RF overlap, integrated drive, and peak drive for existing theta_h."""
    theta_12 = np.linspace(0.20, 0.88, 12, dtype=np.float64)
    delta_mu = float(theta_12[1] - theta_12[0])
    if z_slots is None:
        z_slots = {"p1": 0.327, "p2": 0.467, "p3": 0.530, "p4": 0.580}
    dz_p3_p4 = abs(float(z_slots["p4"]) - float(z_slots["p3"]))
    z_grid = np.linspace(0.20, 0.88, 1001, dtype=np.float64)

    by_sigma: dict[str, Any] = {}
    for sigma in sigma_list:
        rho_nn = float(math.exp(-(delta_mu ** 2) / (4.0 * (sigma ** 2))))
        rho_p3_p4 = float(math.exp(-(dz_p3_p4 ** 2) / (4.0 * (sigma ** 2))))
        h_grid = np.exp(-0.5 * ((z_grid[:, None] - theta_12[None, :]) / sigma) ** 2)
        sum_grid = np.sum(h_grid, axis=1)
        l2_grid = np.sum(h_grid ** 2, axis=1)
        peak_grid = np.max(h_grid, axis=1)

        slot_vals: dict[str, Any] = {}
        for snm, zv in z_slots.items():
            h_s = np.exp(-0.5 * ((float(zv) - theta_12) / sigma) ** 2)
            slot_vals[snm] = {
                "z_slow": float(zv),
                "sum_h_pre": float(np.sum(h_s)),
                "sum_h_sq": float(np.sum(h_s ** 2)),
                "peak_h_pre": float(np.max(h_s)),
            }

        by_sigma[f"sigma_{sigma:.3f}"] = {
            "sigma_h": float(sigma),
            "delta_mu": delta_mu,
            "nearest_neighbor_overlap_rho": rho_nn,
            "p3_to_p4_overlap_rho": rho_p3_p4,
            "mean_integrated_sum_h_over_range": float(np.mean(sum_grid)),
            "min_sum_h_over_range": float(np.min(sum_grid)),
            "max_sum_h_over_range": float(np.max(sum_grid)),
            "mean_l2_sum_h_sq_over_range": float(np.mean(l2_grid)),
            "mean_peak_h_over_range": float(np.mean(peak_grid)),
            "drive_ratio_vs_sigma0040": float(np.mean(sum_grid) / (math.sqrt(2.0 * math.pi) * 0.040 / delta_mu)),
            "by_observed_slot": slot_vals,
        }

    return {
        "n_basis_per_channel": 12,
        "theta_range": [0.20, 0.88],
        "delta_mu": delta_mu,
        "dz_p3_p4": dz_p3_p4,
        "by_sigma": by_sigma,
    }


def analyze_existing_receipts(
    uncert_rf_json: pathlib.Path,
    asym_json: pathlib.Path,
) -> dict[str, Any]:
    """Analyze existing Fixation-GLO receipts without launching new simulations."""
    d_urf = json.loads(uncert_rf_json.read_text(encoding="utf-8"))
    d_asym = json.loads(asym_json.read_text(encoding="utf-8"))

    # Observed z_slow at p1..p4 from M1_AAAA_dev in fixation_glo_dt025_and_asymmetry_v1.json
    prof = d_asym["part2_m1_m2_full_slot_asymmetry"]["spiking_v4_m_plastic"]["slot_profiles"]["M1_AAAA_dev"]
    z_slots = {s: float(prof[s]["states"]["z_slow_mean"]) for s in ("p1", "p2", "p3", "p4")}
    rf_geom = compute_rf_geometry_and_drive(z_slots=z_slots)

    # P0.2: Replace jitter ratios with paired absolute differences + 95% CIs
    grid = d_urf["part2_temporal_rf_overlap_and_jitter"]["grid"]
    paired_jitter: dict[str, Any] = {}
    for sk, row in grid.items():
        c0, c40, c80 = row["jitter_0ms"], row["jitter_40ms"], row["jitter_80ms"]
        sk_out: dict[str, Any] = {
            "p3_PFC_E_delta_40_minus_0": _paired_summary(
                c40["p3_PFC_E_AAAA_M1_minus_M2_hz"]["per_seed"],
                c0["p3_PFC_E_AAAA_M1_minus_M2_hz"]["per_seed"],
            ),
            "p3_PFC_E_delta_80_minus_0": _paired_summary(
                c80["p3_PFC_E_AAAA_M1_minus_M2_hz"]["per_seed"],
                c0["p3_PFC_E_AAAA_M1_minus_M2_hz"]["per_seed"],
            ),
        }
        for ar in ("PFC", "V4", "V1"):
            ar_out: dict[str, Any] = {}
            for mk in ("AAAA_p4_only_hz", "AAAA_p4_minus_p3_GO_hz", "AAAB_p4_only_hz", "AAAB_p4_minus_p3_GO_hz"):
                ar_out[mk] = {
                    "at_0ms_mean": float(c0[ar][mk]["mean"]),
                    "at_40ms_mean": float(c40[ar][mk]["mean"]),
                    "at_80ms_mean": float(c80[ar][mk]["mean"]),
                    "delta_40_minus_0": _paired_summary(c40[ar][mk]["per_seed"], c0[ar][mk]["per_seed"]),
                    "delta_80_minus_0": _paired_summary(c80[ar][mk]["per_seed"], c0[ar][mk]["per_seed"]),
                }
            sk_out[ar] = ar_out
        paired_jitter[sk] = sk_out

    # P0.3: Qualified dt=0.50 vs 0.25 ms paired 95% CIs (df=7)
    vd = d_urf["part1_go_uncertainty_dt05_dt025"]["variance_decomposition"]
    t_crit_7 = float(stats.t.ppf(0.975, df=7))
    qualified_dt: dict[str, Any] = {}
    for ar in ("PFC", "V4", "V1"):
        r = vd[ar]
        mu05 = float(r["dt_0.50ms_pooled_mean_hz"])
        mu025 = float(r["dt_0.25ms_pooled_mean_hz"])
        diff = float(r["paired_discretization_delta_025_minus_05_hz"])
        sem = float(r["paired_discretization_sem_hz"])
        qualified_dt[ar] = {
            "dt_0.50ms_mean_hz": mu05,
            "dt_0.25ms_mean_hz": mu025,
            "rel_change_025_vs_05": float((mu025 - mu05) / abs(mu05)),
            "paired_diff_hz": diff,
            "paired_sem_hz": sem,
            "ci95_low_hz": diff - t_crit_7 * sem,
            "ci95_high_hz": diff + t_crit_7 * sem,
            "qualitative_robustness_established": bool(mu05 > 0.0 and mu025 > 0.0),
            "quantitative_equivalence_established": False,
        }

    return {
        "schema_version": "fixation_glo_p0_rf_analysis_v1",
        "source_receipts": [uncert_rf_json.name, asym_json.name],
        "new_simulations_executed": False,
        "seed_2026_executed": False,
        "held_out_seed_2026_untouched": True,
        "oglo_omission_firewall_intact": True,
        "p0_1_rf_geometry_and_drive_confounds": rf_geom,
        "p0_2_paired_jitter_absolute_differences": paired_jitter,
        "p0_3_qualified_dt_robustness_cis": qualified_dt,
    }
