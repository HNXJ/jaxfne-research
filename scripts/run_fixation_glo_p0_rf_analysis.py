#!/usr/bin/env python3
"""Run P0 existing-receipt analysis for Fixation-GLO (zero new simulations)."""
from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jomission.fixation_boat.glo_p0_rf_analysis import analyze_existing_receipts  # noqa: E402

UNCERT_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_uncertainty_and_rf_tradeoff_v1.json"
ASYM_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_dt025_and_asymmetry_v1.json"
OUT_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_p0_rf_analysis_v1.json"


def main() -> None:
    out = analyze_existing_receipts(UNCERT_JSON, ASYM_JSON)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    print("=== P0.1 RF Geometry & Integrated Drive Confound ===", flush=True)
    for sk, row in out["p0_1_rf_geometry_and_drive_confounds"]["by_sigma"].items():
        print(
            f"  {sk}: rho_nn={row['nearest_neighbor_overlap_rho']:.3f}, rho_p3p4={row['p3_to_p4_overlap_rho']:.3f}, "
            f"mean_sum_h={row['mean_integrated_sum_h_over_range']:.3f} (ratio_vs_0.040={row['drive_ratio_vs_sigma0040']:.2f}x), "
            f"p4_sum_h={row['by_observed_slot']['p4']['sum_h_pre']:.3f}",
            flush=True,
        )

    print("=== P0.2 Paired Jitter Absolute Differences (PFC, 80ms - 0ms) ===", flush=True)
    for sk, row in out["p0_2_paired_jitter_absolute_differences"].items():
        a4 = row["PFC"]["AAAA_p4_only_hz"]["delta_80_minus_0"]
        b4 = row["PFC"]["AAAB_p4_only_hz"]["delta_80_minus_0"]
        ago = row["PFC"]["AAAA_p4_minus_p3_GO_hz"]["delta_80_minus_0"]
        p3 = row["p3_PFC_E_delta_80_minus_0"]
        print(
            f"  {sk}: AAAA_p4={a4['mean']:+.2f}±{a4['sem']:.2f} [{a4['ci95_low']:+.2f},{a4['ci95_high']:+.2f}] | "
            f"AAAB_p4={b4['mean']:+.2f}±{b4['sem']:.2f} | AAAA_GO={ago['mean']:+.2f}±{ago['sem']:.2f} | "
            f"p3_PFC={p3['mean']:+.2f}±{p3['sem']:.2f}",
            flush=True,
        )

    print("=== P0.3 Qualified dt=0.50 vs 0.25ms 95% CIs ===", flush=True)
    for ar, row in out["p0_3_qualified_dt_robustness_cis"].items():
        print(
            f"  {ar}: {row['dt_0.50ms_mean_hz']:+.3f} -> {row['dt_0.25ms_mean_hz']:+.3f} ({row['rel_change_025_vs_05']:+.1%}), "
            f"diff={row['paired_diff_hz']:+.3f} [{row['ci95_low_hz']:+.3f}, {row['ci95_high_hz']:+.3f}]",
            flush=True,
        )


if __name__ == "__main__":
    main()
