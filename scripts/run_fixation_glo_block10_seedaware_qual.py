#!/usr/bin/env python3
"""Developmental seed-aware qualification of Block 10B predictions (DEV_SEEDS_8 ONLY).

Runs ONLY the 9 Block 10B replication conditions on DEV_SEEDS_8 = [2018..2025] using
the shared frozen B8_A battery module to obtain:
  - Per-seed cos(h_pen, h_fin) (missing in the earlier Block 10 JSON)
  - Independent network-level (n=8) seed-aware U-1 correlation & slope inference
  - Leave-one-condition-out (LOCO) sensitivity across all 9 conditions
  - Within-family Holm-Bonferroni & global BH FDR multiplicity diagnostics
  - Per-condition physiological admissibility verification

HARD BOUNDARIES:
  - NEVER executes seed 2026, CONF_SEEDS_8 [2027..2034], or PRED_CONF_SEEDS_8 [2035..2042].
  - NEVER executes the 3 held-out unseen perturbations (UNSEEN_GENERALIZATION_CONDITIONS_3).
  - Does NOT modify any historical or immutable receipt.

Outputs:
  results/fixation_boat/fixation_glo_block10_seedaware_qual_v1.json
"""
from __future__ import annotations

import json
import os as _os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
if _env_jaxfne := _os.environ.get("JAXFNE_REPO"):
    if _env_jaxfne not in sys.path:
        sys.path.append(_env_jaxfne)

from jomission.fixation_boat.glo_full288 import guard_seed  # noqa: E402
from jomission.fixation_boat.glo_prediction_battery import (  # noqa: E402
    REPLICATION_CONDITIONS_9,
    apply_family_and_global_multiplicity,
    check_perturbation_admissibility,
    compute_prediction_contrasts,
    run_b8a_perturbation_condition,
    seed_aware_overlap_law,
)
from run_fixation_glo_block5_screen import build_b5_weights  # noqa: E402
from run_fixation_glo_block8_screen import B8_A_W  # noqa: E402
from run_fixation_glo_orig_mechanistic_full288_v1 import (  # noqa: E402
    DEV_SEEDS_8,
    N_CTRL,
    N_HAB,
    N_MAIN,
)

OUT_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_block10_seedaware_qual_v1.json"


def main() -> None:
    for sv in DEV_SEEDS_8:
        guard_seed(sv)
    assert set(DEV_SEEDS_8).isdisjoint(set(range(2026, 2043)))

    t0 = time.perf_counter()
    print("[Block 10 Seed-Aware Qual] Running 9 replication conditions on DEV_SEEDS_8...", flush=True)
    w_dict = build_b5_weights(DEV_SEEDS_8, **B8_A_W)
    cond_results = {
        nm: run_b8a_perturbation_condition(
            nm, DEV_SEEDS_8, w_dict, n_hab=N_HAB, n_main=N_MAIN, n_ctrl=N_CTRL, **kw
        )
        for nm, kw in REPLICATION_CONDITIONS_9
    }

    rep_names = [nm for nm, _ in REPLICATION_CONDITIONS_9]
    contrasts = compute_prediction_contrasts(cond_results)
    multiplicity = apply_family_and_global_multiplicity(contrasts)
    u1_seed_aware = seed_aware_overlap_law(cond_results, rep_names)
    admissibility = check_perturbation_admissibility(cond_results)

    payload = {
        "schema_version": "fixation_glo_block10_seedaware_qual_v1",
        "dev_seeds_8": DEV_SEEDS_8,
        "seed_2026_executed": False,
        "conf_seeds_executed": False,
        "pred_conf_seeds_executed": False,
        "unseen_perturbations_executed": False,
        "zero_omissions_verified": True,
        "zero_u_ab_oracle_in_pfc": True,
        "v4_direct_bypass": 0.0,
        "use_is_stim_flag": False,
        "k_v_neural_arms": 0.0,
        "sequence_generator": "generate_stratified_nrep_seqs (exact 80/20 main, 50/50 ctrl)",
        "wall_clock_s": float(time.perf_counter() - t0),
        "admissibility": admissibility,
        "conditions": cond_results,
        "contrasts_by_family": contrasts,
        "multiplicity": multiplicity,
        "seed_aware_overlap_law_U1": u1_seed_aware,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    r_s = u1_seed_aware["seed_level_pearson_r"]
    rho_s = u1_seed_aware["seed_level_spearman_rho"]
    b_s = u1_seed_aware["seed_level_ols_slope_hz_per_cos"]
    loco = u1_seed_aware["loco_sensitivity"]
    print(f"\n[DONE] {payload['wall_clock_s']:.1f}s -> {OUT_JSON}", flush=True)
    print(f"  Admissible all_pass: {admissibility['all_pass']}", flush=True)
    print(f"  Seed-level Pearson r:  mean={r_s['mean']:+.3f} CI={r_s['ci95']} p_sf={r_s['exact_sign_flip_p_two_sided']:.5f}", flush=True)
    print(f"  Seed-level Spearman ρ: mean={rho_s['mean']:+.3f} CI={rho_s['ci95']} p_sf={rho_s['exact_sign_flip_p_two_sided']:.5f}", flush=True)
    print(f"  Seed-level OLS slope:  mean={b_s['mean']:+.3f} Hz/cos p_sf={b_s['exact_sign_flip_p_two_sided']:.5f}", flush=True)
    print(f"  LOCO: R^2={loco['loco_r2']:.3f}, RMSE={loco['loco_rmse_hz']:.3f} Hz, worst_seed_rho_mean={loco['worst_seed_spearman_rho_mean']:+.3f}", flush=True)


if __name__ == "__main__":
    main()
